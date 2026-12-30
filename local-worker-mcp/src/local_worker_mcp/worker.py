"""Bounded 2-attempt local execution worker, OpenAI-compatible client, and rescue recorder."""

from __future__ import annotations

import json
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from openai import APIConnectionError, APITimeoutError, BadRequestError, OpenAI

from local_worker_mcp.config import WorkerConfig, estimate_tokens, truncate_to_token_budget
from local_worker_mcp.db import LocalWorkerDB
from local_worker_mcp.patcher import (
    PatchApplyError,
    PatchParseError,
    apply_edits_in_memory,
    build_search_replace_from_diff,
    build_unified_diff,
    parse_model_edits,
)
from local_worker_mcp.retrieval import RescueRetriever, RetrievedRescue, build_delta_card
from local_worker_mcp.sandbox import (
    SandboxViolationError,
    atomic_write_files,
    repo_lock,
    rollback_files,
    snapshot_files,
    validate_task_paths,
)
from local_worker_mcp.verifier import extract_error_signature, run_verify_command

FULL_FILE_LINE_THRESHOLD = 150
MAX_RESPONSE_DIFF_CHARS = 6000

SYSTEM_PROMPT = """You are a precise local code-editing worker.
Solve the exact scoped task using ONLY the edit blocks below and emit no extra prose.

Rules:
1. For files marked [MODE: SEARCH_REPLACE], emit one or more blocks:
<<<<<<< SEARCH relative/path.py
exact existing lines from the file
=======
replacement lines
>>>>>>> REPLACE

2. For files marked [MODE: FULL_FILE], emit the complete updated file:
<<<<<<< FULL_FILE relative/path.py
complete updated file contents
>>>>>>> END_FULL_FILE

3. Never emit placeholder comments like '# ... existing code ...'.
4. Match indentation and existing lines exactly inside SEARCH blocks.
5. Modify ONLY the listed editable files."""


@dataclass(frozen=True)
class ModelCallResult:
    """Immutable post-drain capture of a single local LLM completion call."""

    text: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    ttft_ms: float | None
    latency_sec: float
    error_kind: str | None = None  # backend_unreachable | backend_timeout | None
    error_message: str | None = None


class ChatClient(Protocol):
    """Protocol for OpenAI-compatible chat completion calls."""

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
        reasoning_off: bool,
    ) -> ModelCallResult: ...


class OpenAICompatClient:
    """OpenAI-compatible HTTP client targeting local mlx_lm.server or Ollama."""

    def __init__(self, *, base_url: str, api_key: str, timeout_sec: float) -> None:
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_sec)

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
        reasoning_off: bool,
    ) -> ModelCallResult:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if reasoning_off:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

        start = time.monotonic()
        try:
            resp = self._call_with_reasoning_fallback(kwargs)
        except APITimeoutError as exc:
            return ModelCallResult(
                text="",
                finish_reason=None,
                prompt_tokens=None,
                completion_tokens=None,
                ttft_ms=None,
                latency_sec=round(time.monotonic() - start, 3),
                error_kind="backend_timeout",
                error_message=str(exc),
            )
        except APIConnectionError as exc:
            return ModelCallResult(
                text="",
                finish_reason=None,
                prompt_tokens=None,
                completion_tokens=None,
                ttft_ms=None,
                latency_sec=round(time.monotonic() - start, 3),
                error_kind="backend_unreachable",
                error_message=str(exc),
            )
        except Exception as exc:
            return ModelCallResult(
                text="",
                finish_reason=None,
                prompt_tokens=None,
                completion_tokens=None,
                ttft_ms=None,
                latency_sec=round(time.monotonic() - start, 3),
                error_kind="backend_unreachable",
                error_message=str(exc),
            )

        elapsed = round(time.monotonic() - start, 3)
        choice = resp.choices[0] if resp.choices else None
        content = (choice.message.content or "") if choice and choice.message else ""
        finish_reason = choice.finish_reason if choice else None
        usage = getattr(resp, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None) if usage is not None else None
        completion_tokens = (
            getattr(usage, "completion_tokens", None) if usage is not None else None
        )
        return ModelCallResult(
            text=content,
            finish_reason=finish_reason,
            prompt_tokens=int(prompt_tokens) if prompt_tokens is not None else None,
            completion_tokens=int(completion_tokens) if completion_tokens is not None else None,
            ttft_ms=None,
            latency_sec=elapsed,
        )

    def _call_with_reasoning_fallback(self, kwargs: dict[str, Any]) -> Any:
        try:
            return self._client.chat.completions.create(**kwargs)
        except BadRequestError:
            if "extra_body" in kwargs:
                retry_kwargs = dict(kwargs)
                retry_kwargs.pop("extra_body", None)
                return self._client.chat.completions.create(**retry_kwargs)
            raise


def get_git_head_sha(root: Path) -> str:
    """Return current git HEAD SHA or NO_GIT if directory is not a git repo."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "NO_GIT"


def _select_file_modes(base_snapshot: dict[str, str | None]) -> set[str]:
    """Select <=150-line files for FULL_FILE mode upfront before prompting."""
    full_file_paths: set[str] = set()
    for rel, content in base_snapshot.items():
        if content is None:
            full_file_paths.add(rel)
        elif len(content.splitlines()) <= FULL_FILE_LINE_THRESHOLD:
            full_file_paths.add(rel)
    return full_file_paths


def _render_base_user_prompt(
    *,
    instruction: str,
    verify_cmd: str,
    base_snapshot: dict[str, str | None],
    read_only_snapshot: dict[str, str | None],
    full_file_paths: set[str],
    baseline_tail: str = "",
) -> str:
    sections: list[str] = [
        f"## Instruction\n{instruction.strip()}",
        f"## Verification\n{verify_cmd}",
    ]
    if baseline_tail.strip():
        sections.append(f"## Baseline Failure Output\n```\n{baseline_tail.strip()}\n```")

    if read_only_snapshot:
        ro_parts: list[str] = ["## Read-Only Context Files"]
        for rel, content in read_only_snapshot.items():
            ro_parts.append(f"### {rel} [READ_ONLY]\n```\n{content or ''}\n```")
        sections.append("\n".join(ro_parts))

    edit_parts: list[str] = ["## Editable Target Files"]
    for rel, content in base_snapshot.items():
        mode = "FULL_FILE" if rel in full_file_paths else "SEARCH_REPLACE"
        edit_parts.append(f"### {rel} [MODE: {mode}]\n```\n{content or ''}\n```")
    sections.append("\n".join(edit_parts))
    return "\n\n".join(sections)


def _inject_rescues_section(rescues: list[RetrievedRescue]) -> str:
    if not rescues:
        return ""
    blocks = ["## Relevant Past Rescues (Reference Patterns Only)"]
    for idx, r in enumerate(rescues, start=1):
        blocks.append(f"### Rescue Pattern {idx} (score={r.score})\n{r.delta_card_text}")
    return "\n\n".join(blocks)


def _render_retry_prompt(
    *,
    base_prompt_with_rescues: str,
    attempt1_output: str,
    diagnostic: str,
    max_retry_tokens: int,
) -> str:
    feedback = (
        "## Previous Attempt Failed — Fix Required\n"
        f"### Attempt 1 Output\n```\n{attempt1_output.strip()}\n```\n\n"
        f"### Diagnostic / Verifier Tail\n```\n{diagnostic.strip()}\n```\n\n"
        "Emit corrected edit blocks for the original files (which have been rolled back cleanly)."
    )
    capped_feedback = truncate_to_token_budget(feedback, max_retry_tokens)
    return f"{base_prompt_with_rescues}\n\n{capped_feedback}"


def _sum_optional_tokens(values: list[int | None]) -> int | None:
    if not values or any(v is None for v in values):
        return None
    return sum(v for v in values if v is not None)


def _cap_diff_for_response(diff_text: str) -> str:
    if len(diff_text) <= MAX_RESPONSE_DIFF_CHARS:
        return diff_text
    return diff_text[:MAX_RESPONSE_DIFF_CHARS] + "\n... [diff truncated in MCP response]"


def execute_scoped_task_impl(
    *,
    files: list[str],
    instruction: str,
    verify_cmd: str,
    read_only_files: list[str] | None = None,
    working_dir: str = ".",
    outer_verify_cmd: str | None = None,
    allow_test_edits: bool = False,
    expect_green_baseline: bool = False,
    max_attempts: int = 2,
    timeout_sec: int = 60,
    config: WorkerConfig | None = None,
    db: LocalWorkerDB | None = None,
    client: ChatClient | None = None,
    retrieval_enabled_override: bool | None = None,
    eval_cutoff_ts: int | None = None,
    exclude_commit_sha: str | None = None,
    exclude_task_id: str | None = None,
) -> dict[str, Any]:
    """Run the bounded 2-attempt local worker loop with sandbox, rollback, and telemetry."""
    cfg = config or WorkerConfig.load()
    store = db or LocalWorkerDB(cfg.db_path)
    llm: ChatClient = client or OpenAICompatClient(
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        timeout_sec=cfg.request_timeout_sec,
    )
    clamped_attempts = max(1, min(2, int(max_attempts)))
    ro_files = read_only_files or []
    task_id = f"tsk_{uuid.uuid4().hex[:12]}"
    task_start = time.monotonic()

    try:
        root, resolved_files, resolved_ro = validate_task_paths(
            working_dir=Path(working_dir),
            files=files,
            read_only_files=ro_files,
            allow_test_edits=allow_test_edits,
        )
    except SandboxViolationError as exc:
        return {
            "task_id": task_id,
            "status": "sandbox_violation",
            "attempts_used": 0,
            "applied_diff": "",
            "verify_exit_code": None,
            "verify_output_tail": str(exc),
            "retrieved_rescue_ids": [],
            "metrics": {
                "local_model": cfg.model,
                "prompt_tokens": None,
                "completion_tokens": None,
                "wall_clock_sec": round(time.monotonic() - task_start, 3),
            },
            "rescue_hint": "",
        }

    retrieval_active = (
        retrieval_enabled_override
        if retrieval_enabled_override is not None
        else cfg.retrieval_enabled
    )

    with repo_lock(root, cfg.lock_dir):
        git_sha = get_git_head_sha(root)
        base_snapshot, base_sha256, base_modes = snapshot_files(root, resolved_files)
        ro_snapshot, _, _ = snapshot_files(root, resolved_ro)
        full_file_paths = _select_file_modes(base_snapshot)

        # Upfront budget check before calling verifier/model
        base_prompt_preview = _render_base_user_prompt(
            instruction=instruction,
            verify_cmd=verify_cmd,
            base_snapshot=base_snapshot,
            read_only_snapshot=ro_snapshot,
            full_file_paths=full_file_paths,
        )
        base_tokens = estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(base_prompt_preview)
        if base_tokens > cfg.max_base_input_tokens:
            store.create_task(
                task_id=task_id,
                repo_path=str(root),
                git_head_sha=git_sha,
                files=resolved_files,
                read_only_files=resolved_ro,
                base_files_snapshot=base_snapshot,
                base_files_sha256=base_sha256,
                instruction=instruction,
                verify_cmd=verify_cmd,
                outer_verify_cmd=outer_verify_cmd,
                allow_test_edits=allow_test_edits,
                expect_green_baseline=expect_green_baseline,
                local_model=cfg.model,
                prompt_template_version=cfg.prompt_template_version,
                retrieval_enabled=retrieval_active,
                retrieved_rescue_ids=[],
                status="rejected_out_of_budget",
                dirty_rollback_pending=0,
            )
            return {
                "task_id": task_id,
                "status": "rejected_out_of_budget",
                "attempts_used": 0,
                "applied_diff": "",
                "verify_exit_code": None,
                "verify_output_tail": (
                    f"Base context estimated at {base_tokens} tokens, exceeding "
                    f"max_base_input_tokens={cfg.max_base_input_tokens}."
                ),
                "retrieved_rescue_ids": [],
                "metrics": {
                    "local_model": cfg.model,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "wall_clock_sec": round(time.monotonic() - task_start, 3),
                },
                "rescue_hint": "",
            }

        # Baseline pre-check (prevents false passes on already-green commands)
        baseline_tail = ""
        baseline_sig = ""
        if not expect_green_baseline:
            pre_check = run_verify_command(verify_cmd, working_dir=root, timeout_sec=timeout_sec)
            if pre_check.status == "passed":
                store.create_task(
                    task_id=task_id,
                    repo_path=str(root),
                    git_head_sha=git_sha,
                    files=resolved_files,
                    read_only_files=resolved_ro,
                    base_files_snapshot=base_snapshot,
                    base_files_sha256=base_sha256,
                    instruction=instruction,
                    verify_cmd=verify_cmd,
                    outer_verify_cmd=outer_verify_cmd,
                    allow_test_edits=allow_test_edits,
                    expect_green_baseline=expect_green_baseline,
                    local_model=cfg.model,
                    prompt_template_version=cfg.prompt_template_version,
                    retrieval_enabled=retrieval_active,
                    retrieved_rescue_ids=[],
                    status="rejected_baseline_already_green",
                    dirty_rollback_pending=0,
                )
                return {
                    "task_id": task_id,
                    "status": "rejected_baseline_already_green",
                    "attempts_used": 0,
                    "applied_diff": "",
                    "verify_exit_code": 0,
                    "verify_output_tail": (
                        "Baseline verify_cmd already exits 0 before edits; "
                        "pass expect_green_baseline=True for refactor tasks.\n"
                        + pre_check.output_tail
                    ),
                    "retrieved_rescue_ids": [],
                    "metrics": {
                        "local_model": cfg.model,
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "wall_clock_sec": round(time.monotonic() - task_start, 3),
                    },
                    "rescue_hint": "",
                }
            baseline_tail = pre_check.output_tail
            baseline_sig = extract_error_signature(baseline_tail)

        # Retrieve compact delta cards if Arm 1 enabled
        retrieved: list[RetrievedRescue] = []
        if retrieval_active:
            retriever = RescueRetriever(store)
            retrieved = retriever.retrieve(
                instruction=instruction,
                files=resolved_files,
                error_signature=baseline_sig,
                repo_path=str(root),
                top_k=cfg.retrieval_top_k,
                min_token_coverage=cfg.retrieval_min_token_coverage,
                max_rescue_tokens=cfg.max_rescue_tokens,
                eval_cutoff_ts=eval_cutoff_ts,
                exclude_commit_sha=exclude_commit_sha,
                exclude_task_id=exclude_task_id,
            )

        retrieved_ids = [r.rescue_id for r in retrieved]
        base_prompt = _render_base_user_prompt(
            instruction=instruction,
            verify_cmd=verify_cmd,
            base_snapshot=base_snapshot,
            read_only_snapshot=ro_snapshot,
            full_file_paths=full_file_paths,
            baseline_tail=truncate_to_token_budget(baseline_tail, 600) if baseline_tail else "",
        )
        rescue_section = _inject_rescues_section(retrieved)
        prompt_with_rescues = (
            f"{base_prompt}\n\n{rescue_section}" if rescue_section else base_prompt
        )

        store.create_task(
            task_id=task_id,
            repo_path=str(root),
            git_head_sha=git_sha,
            files=resolved_files,
            read_only_files=resolved_ro,
            base_files_snapshot=base_snapshot,
            base_files_sha256=base_sha256,
            instruction=instruction,
            verify_cmd=verify_cmd,
            outer_verify_cmd=outer_verify_cmd,
            allow_test_edits=allow_test_edits,
            expect_green_baseline=expect_green_baseline,
            local_model=cfg.model,
            prompt_template_version=cfg.prompt_template_version,
            retrieval_enabled=retrieval_active,
            retrieved_rescue_ids=retrieved_ids,
            status="running",
            dirty_rollback_pending=1,
        )

        prompt_tokens_list: list[int | None] = []
        completion_tokens_list: list[int | None] = []
        attempts_used = 0
        last_verify_exit_code: int | None = None
        last_tail = ""
        last_error_status: str | None = None
        previous_output = ""
        previous_diag = ""
        allowed_set = set(resolved_files)
        written_hashes: dict[str, str | None] | None = None

        for attempt_num in range(1, clamped_attempts + 1):
            attempts_used = attempt_num
            user_prompt = (
                prompt_with_rescues
                if attempt_num == 1
                else _render_retry_prompt(
                    base_prompt_with_rescues=prompt_with_rescues,
                    attempt1_output=previous_output,
                    diagnostic=previous_diag,
                    max_retry_tokens=cfg.max_retry_feedback_tokens,
                )
            )

            call_res = llm.complete(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                model=cfg.model,
                temperature=cfg.temperature,
                max_tokens=cfg.max_tokens,
                reasoning_off=cfg.reasoning_off,
            )
            prompt_tokens_list.append(call_res.prompt_tokens)
            completion_tokens_list.append(call_res.completion_tokens)

            if call_res.error_kind is not None:
                last_error_status = call_res.error_kind
                last_tail = call_res.error_message or call_res.error_kind
                store.record_attempt(
                    task_id=task_id,
                    attempt_num=attempt_num,
                    rendered_user_prompt=user_prompt,
                    raw_model_output="",
                    finish_reason=call_res.finish_reason,
                    parsed_edits=None,
                    patch_apply_ok=False,
                    patch_error=last_tail,
                    verify_exit_code=None,
                    verify_status=None,
                    verify_output_tail=None,
                    prompt_tokens=call_res.prompt_tokens,
                    completion_tokens=call_res.completion_tokens,
                    ttft_ms=call_res.ttft_ms,
                    latency_sec=call_res.latency_sec,
                )
                break

            if call_res.finish_reason == "length":
                last_error_status = "output_truncated"
                diag = (
                    f"Model output truncated at max_tokens={cfg.max_tokens} "
                    "(finish_reason='length'). Emit shorter, targeted SEARCH/REPLACE blocks."
                )
                store.record_attempt(
                    task_id=task_id,
                    attempt_num=attempt_num,
                    rendered_user_prompt=user_prompt,
                    raw_model_output=call_res.text,
                    finish_reason=call_res.finish_reason,
                    parsed_edits=None,
                    patch_apply_ok=False,
                    patch_error=diag,
                    verify_exit_code=None,
                    verify_status=None,
                    verify_output_tail=None,
                    prompt_tokens=call_res.prompt_tokens,
                    completion_tokens=call_res.completion_tokens,
                    ttft_ms=call_res.ttft_ms,
                    latency_sec=call_res.latency_sec,
                )
                previous_output = call_res.text
                previous_diag = diag
                last_tail = diag
                continue

            last_error_status = None
            try:
                ops = parse_model_edits(call_res.text, full_file_paths=full_file_paths)
                updated_files = apply_edits_in_memory(
                    ops=ops,
                    base_snapshot=base_snapshot,
                    allowed_files=allowed_set,
                    instruction=instruction,
                )
                parsed_json = [
                    {"kind": op.kind, "path": op.path} for op in ops
                ]
            except (PatchParseError, PatchApplyError) as exc:
                diag = f"Patch error: {exc}"
                store.record_attempt(
                    task_id=task_id,
                    attempt_num=attempt_num,
                    rendered_user_prompt=user_prompt,
                    raw_model_output=call_res.text,
                    finish_reason=call_res.finish_reason,
                    parsed_edits=None,
                    patch_apply_ok=False,
                    patch_error=diag,
                    verify_exit_code=None,
                    verify_status=None,
                    verify_output_tail=None,
                    prompt_tokens=call_res.prompt_tokens,
                    completion_tokens=call_res.completion_tokens,
                    ttft_ms=call_res.ttft_ms,
                    latency_sec=call_res.latency_sec,
                )
                previous_output = call_res.text
                previous_diag = diag
                last_tail = diag
                continue

            written_hashes = atomic_write_files(root, updated_files, modes=base_modes)
            store.update_worker_written_hashes(task_id, written_hashes)

            ver = run_verify_command(verify_cmd, working_dir=root, timeout_sec=timeout_sec)
            final_ver = ver
            if ver.status == "passed" and outer_verify_cmd:
                outer_ver = run_verify_command(
                    outer_verify_cmd, working_dir=root, timeout_sec=timeout_sec
                )
                if outer_ver.status != "passed":
                    final_ver = outer_ver

            last_verify_exit_code = final_ver.exit_code
            last_tail = final_ver.output_tail

            store.record_attempt(
                task_id=task_id,
                attempt_num=attempt_num,
                rendered_user_prompt=user_prompt,
                raw_model_output=call_res.text,
                finish_reason=call_res.finish_reason,
                parsed_edits=parsed_json,
                patch_apply_ok=True,
                patch_error=None,
                verify_exit_code=final_ver.exit_code,
                verify_status=final_ver.status,
                verify_output_tail=final_ver.output_tail,
                prompt_tokens=call_res.prompt_tokens,
                completion_tokens=call_res.completion_tokens,
                ttft_ms=call_res.ttft_ms,
                latency_sec=call_res.latency_sec,
            )

            if final_ver.status == "passed":
                wall_sec = round(time.monotonic() - task_start, 3)
                diff_text = build_unified_diff(base_snapshot, updated_files)
                total_in = _sum_optional_tokens(prompt_tokens_list)
                total_out = _sum_optional_tokens(completion_tokens_list)
                store.update_task_completion(
                    task_id=task_id,
                    status="passed",
                    attempts_used=attempts_used,
                    total_prompt_tokens=total_in,
                    total_completion_tokens=total_out,
                    wall_clock_sec=wall_sec,
                    dirty_rollback_pending=0,
                    retrieved_rescue_ids=retrieved_ids,
                )
                return {
                    "task_id": task_id,
                    "status": "passed",
                    "attempts_used": attempts_used,
                    "applied_diff": _cap_diff_for_response(diff_text),
                    "verify_exit_code": 0,
                    "verify_output_tail": final_ver.output_tail,
                    "retrieved_rescue_ids": retrieved_ids,
                    "metrics": {
                        "local_model": cfg.model,
                        "prompt_tokens": total_in,
                        "completion_tokens": total_out,
                        "wall_clock_sec": wall_sec,
                    },
                    "rescue_hint": "",
                }

            # Attempt failed verification: clean rollback before Attempt 2 or final return
            rollback_files(
                root=root,
                base_snapshot=base_snapshot,
                expected_written_sha256={
                    k: v for k, v in written_hashes.items() if k in updated_files
                },
                base_modes=base_modes,
            )
            written_hashes = None
            previous_output = call_res.text
            previous_diag = final_ver.output_tail

        # All attempts exhausted or infrastructure/truncation halt
        if written_hashes is not None:
            rollback_files(
                root=root,
                base_snapshot=base_snapshot,
                expected_written_sha256=written_hashes,
                base_modes=base_modes,
            )
        final_status = last_error_status or "failed_needs_rescue"
        wall_sec = round(time.monotonic() - task_start, 3)
        total_in = _sum_optional_tokens(prompt_tokens_list)
        total_out = _sum_optional_tokens(completion_tokens_list)
        store.update_task_completion(
            task_id=task_id,
            status=final_status,
            attempts_used=attempts_used,
            total_prompt_tokens=total_in,
            total_completion_tokens=total_out,
            wall_clock_sec=wall_sec,
            dirty_rollback_pending=0,
            retrieved_rescue_ids=retrieved_ids,
        )
        return {
            "task_id": task_id,
            "status": final_status,
            "attempts_used": attempts_used,
            "applied_diff": "",
            "verify_exit_code": last_verify_exit_code,
            "verify_output_tail": last_tail,
            "retrieved_rescue_ids": retrieved_ids,
            "metrics": {
                "local_model": cfg.model,
                "prompt_tokens": total_in,
                "completion_tokens": total_out,
                "wall_clock_sec": wall_sec,
            },
            "rescue_hint": (
                f"Fix the target files directly and call report_rescue(task_id='{task_id}', "
                "notes='<root cause>') so the local worker learns from this fix."
            ),
        }


def report_rescue_impl(
    *,
    task_id: str,
    notes: str = "",
    frontier_model_tag: str = "",
    capture_method: str = "mcp_hook",
    source_commit_sha: str | None = None,
    source_commit_ts: int | None = None,
    config: WorkerConfig | None = None,
    db: LocalWorkerDB | None = None,
) -> dict[str, Any]:
    """Verify the frontier fix on disk for a failed task and index it as a rescue."""
    cfg = config or WorkerConfig.load()
    store = db or LocalWorkerDB(cfg.db_path)

    task = store.get_task(task_id)
    if task is None:
        return {"ok": False, "error": f"Unknown task_id: {task_id}"}
    if task["status"] == "passed":
        return {"ok": False, "error": f"Task {task_id} already passed; not a rescue."}

    root = Path(str(task["repo_path"]))
    files: list[str] = json.loads(str(task["files_json"]))
    base_snapshot: dict[str, str | None] = json.loads(str(task["base_files_snapshot_json"]))
    verify_cmd = str(task["verify_cmd"])

    with repo_lock(root, cfg.lock_dir):
        winning_snapshot, _, _ = snapshot_files(root, files)
        unified_diff = build_unified_diff(base_snapshot, winning_snapshot)
        if not unified_diff.strip():
            return {
                "ok": False,
                "error": "No diff detected on task target files relative to base snapshot.",
            }

        ver = run_verify_command(verify_cmd, working_dir=root, timeout_sec=60)
        if ver.status != "passed":
            return {
                "ok": False,
                "error": f"Rescue verification failed (exit={ver.exit_code}): {ver.output_tail}",
            }

    sr_blocks = [
        build_search_replace_from_diff(base_snapshot.get(rel), winning_snapshot.get(rel), rel)
        for rel in files
        if base_snapshot.get(rel) != winning_snapshot.get(rel)
    ]
    winning_sr = "\n".join(b for b in sr_blocks if b)

    attempts = store.get_attempts(task_id)
    error_sig = ""
    for att in reversed(attempts):
        tail = str(att.get("verify_output_tail") or att.get("patch_error") or "")
        if tail:
            error_sig = extract_error_signature(tail)
            if error_sig:
                break

    delta_card = build_delta_card(
        error_signature=error_sig,
        root_cause_note=notes,
        winning_search_replace=winning_sr,
        max_tokens=cfg.retrieval_max_delta_tokens,
    )
    rescue_id = store.insert_rescue(
        task_id=task_id,
        repo_path=str(root),
        capture_method=capture_method,
        source_commit_sha=source_commit_sha,
        source_commit_ts=source_commit_ts,
        files_text="\n".join(files),
        instruction_text=str(task["instruction"]),
        error_signature=error_sig,
        root_cause_note=notes.strip(),
        delta_card_text=delta_card,
        winning_files_snapshot=winning_snapshot,
        winning_search_replace=winning_sr,
        winning_unified_diff=unified_diff,
        verify_exit_code=0,
        frontier_model_tag=frontier_model_tag or None,
    )
    return {
        "ok": True,
        "rescue_id": rescue_id,
        "task_id": task_id,
        "indexed": True,
        "delta_card_tokens": estimate_tokens(delta_card),
    }
