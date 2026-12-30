"""Historical commit miner, narrow sync-rescues fallback, and causal worktree evaluator."""

from __future__ import annotations

import atexit
import gzip
import hashlib
import json
import re
import shutil
import statistics
import subprocess
import tempfile
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from local_worker_mcp.config import WorkerConfig, estimate_tokens
from local_worker_mcp.db import LocalWorkerDB
from local_worker_mcp.patcher import build_search_replace_from_diff, build_unified_diff
from local_worker_mcp.retrieval import RescueRetriever, build_delta_card
from local_worker_mcp.sandbox import is_test_path, snapshot_files
from local_worker_mcp.verifier import extract_error_signature, run_verify_command
from local_worker_mcp.worker import ChatClient, execute_scoped_task_impl

MAX_SYNC_CHANGED_LINES = 200
MAX_SYNC_HUNKS = 8
_HUNK_HEADER_RE = re.compile(r"^@@ ", re.MULTILINE)

_ACTIVE_WORKTREES: list[tuple[Path, Path]] = []


def _cleanup_registered_worktrees() -> None:
    for repo_path, wt_path in list(_ACTIVE_WORKTREES):
        try:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(wt_path)],
                cwd=str(repo_path),
                capture_output=True,
                check=False,
            )
            if wt_path.exists():
                shutil.rmtree(wt_path, ignore_errors=True)
            subprocess.run(
                ["git", "worktree", "prune"],
                cwd=str(repo_path),
                capture_output=True,
                check=False,
            )
        except Exception:
            pass
        finally:
            if (repo_path, wt_path) in _ACTIVE_WORKTREES:
                _ACTIVE_WORKTREES.remove((repo_path, wt_path))


atexit.register(_cleanup_registered_worktrees)


def _git(repo_path: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_path),
        capture_output=True,
        text=True,
        check=check,
    )


@contextmanager
def isolated_worktree(repo_path: Path, ref: str) -> Iterator[Path]:
    """Create a detached temporary git worktree with guaranteed cleanup."""
    repo_resolved = repo_path.resolve()
    _git(repo_resolved, "worktree", "prune", check=False)
    wt_dir = Path(tempfile.mkdtemp(prefix="lw_wt_"))
    # git worktree add requires a non-existent or empty dir; remove empty dir first
    wt_dir.rmdir()
    pair = (repo_resolved, wt_dir)
    _ACTIVE_WORKTREES.append(pair)
    try:
        _git(repo_resolved, "worktree", "add", "--detach", str(wt_dir), ref)
        yield wt_dir
    finally:
        _git(repo_resolved, "worktree", "remove", "--force", str(wt_dir), check=False)
        if wt_dir.exists():
            shutil.rmtree(wt_dir, ignore_errors=True)
        _git(repo_resolved, "worktree", "prune", check=False)
        if pair in _ACTIVE_WORKTREES:
            _ACTIVE_WORKTREES.remove(pair)


def _count_diff_lines_and_hunks(diff_text: str) -> tuple[int, int]:
    changed_lines = 0
    for line in diff_text.splitlines():
        if line.startswith(("+++", "---", "diff --git", "index ")):
            continue
        if line.startswith(("+", "-")):
            changed_lines += 1
    hunks = len(_HUNK_HEADER_RE.findall(diff_text))
    return changed_lines, hunks


def sync_rescues_from_git(
    *,
    db: LocalWorkerDB,
    config: WorkerConfig,
    repo_filter: str | None = None,
) -> dict[str, Any]:
    """Strict, narrow git fallback recovering unrescued failed tasks without dirty commits."""
    candidates = db.get_unrescued_failed_tasks(repo_path=repo_filter)
    synced: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []

    for task in candidates:
        task_id = str(task["task_id"])
        repo_path = Path(str(task["repo_path"]))
        if not (repo_path / ".git").exists():
            rejected.append({"task_id": task_id, "reason": "not a git repo"})
            continue

        task_files = set(json.loads(str(task["files_json"])))
        base_snapshot: dict[str, str | None] = json.loads(str(task["base_files_snapshot_json"]))
        verify_cmd = str(task["verify_cmd"])
        created_iso = str(task["created_at"])

        try:
            since_ts = int(datetime.fromisoformat(created_iso).timestamp()) - 5
        except ValueError:
            since_ts = 0

        log_proc = _git(
            repo_path,
            "log",
            "--no-merges",
            f"--since={since_ts}",
            "--format=%H|%ct",
            "-n",
            "25",
            check=False,
        )
        if log_proc.returncode != 0 or not log_proc.stdout.strip():
            rejected.append({"task_id": task_id, "reason": "no commits found after task"})
            continue

        matched_commit: tuple[str, int] | None = None
        last_reject_reason = "no commit matched task files"

        for line in log_proc.stdout.strip().splitlines():
            sha, ts_str = line.split("|", 1)
            names_proc = _git(
                repo_path, "diff-tree", "--no-commit-id", "--name-only", "-r", sha, check=False
            )
            changed = {p.strip() for p in names_proc.stdout.splitlines() if p.strip()}
            if not changed or not (changed & task_files):
                continue
            # Reject commits touching files outside the task's original files list
            if not changed.issubset(task_files):
                extra = sorted(changed - task_files)
                last_reject_reason = f"commit {sha[:8]} touched files outside task.files: {extra}"
                continue

            diff_proc = _git(repo_path, "show", "--format=", sha, check=False)
            changed_lines, hunks = _count_diff_lines_and_hunks(diff_proc.stdout)
            if changed_lines > MAX_SYNC_CHANGED_LINES or hunks > MAX_SYNC_HUNKS:
                last_reject_reason = (
                    f"commit {sha[:8]} exceeded scope cap "
                    f"(lines={changed_lines}/{MAX_SYNC_CHANGED_LINES}, "
                    f"hunks={hunks}/{MAX_SYNC_HUNKS})"
                )
                continue

            matched_commit = (sha, int(ts_str))
            break

        if matched_commit is None:
            rejected.append({"task_id": task_id, "reason": last_reject_reason})
            continue

        sha, commit_ts = matched_commit
        with isolated_worktree(repo_path, sha) as wt:
            ver = run_verify_command(verify_cmd, working_dir=wt, timeout_sec=60)
            if ver.status != "passed":
                rejected.append(
                    {
                        "task_id": task_id,
                        "reason": f"commit {sha[:8]} failed verify_cmd (exit={ver.exit_code})",
                    }
                )
                continue
            winning_snapshot, _, _ = snapshot_files(wt, sorted(task_files))

        unified_diff = build_unified_diff(base_snapshot, winning_snapshot)
        if not unified_diff.strip():
            rejected.append({"task_id": task_id, "reason": "empty diff vs base snapshot"})
            continue

        sr_blocks = [
            build_search_replace_from_diff(base_snapshot.get(rel), winning_snapshot.get(rel), rel)
            for rel in sorted(task_files)
            if base_snapshot.get(rel) != winning_snapshot.get(rel)
        ]
        winning_sr = "\n".join(b for b in sr_blocks if b)

        attempts = db.get_attempts(task_id)
        error_sig = ""
        for att in reversed(attempts):
            tail = str(att.get("verify_output_tail") or att.get("patch_error") or "")
            if tail:
                error_sig = extract_error_signature(tail)
                if error_sig:
                    break

        note = f"Auto-synced from commit {sha[:8]}"
        delta_card = build_delta_card(
            error_signature=error_sig,
            root_cause_note=note,
            winning_search_replace=winning_sr,
            max_tokens=config.retrieval_max_delta_tokens,
        )
        rescue_id = db.insert_rescue(
            task_id=task_id,
            repo_path=str(repo_path),
            capture_method="git_auto_sync",
            source_commit_sha=sha,
            source_commit_ts=commit_ts,
            files_text="\n".join(sorted(task_files)),
            instruction_text=str(task["instruction"]),
            error_signature=error_sig,
            root_cause_note=note,
            delta_card_text=delta_card,
            winning_files_snapshot=winning_snapshot,
            winning_search_replace=winning_sr,
            winning_unified_diff=unified_diff,
            verify_exit_code=0,
        )
        synced.append({"task_id": task_id, "rescue_id": rescue_id, "commit_sha": sha})

    return {"synced": synced, "rejected": rejected}


def mine_repo_commits(
    *,
    repo_path: Path,
    output_path: Path,
    limit: int = 50,
    pytest_cmd: str = "pytest",
    scan_commits: int = 400,
) -> list[dict[str, Any]]:
    """Mine single-focus Python bug-fix commits passing the test-patch split gate."""
    repo_resolved = repo_path.resolve()
    log_proc = _git(
        repo_resolved,
        "log",
        "--no-merges",
        "--format=%H|%P|%ct|%s",
        "-n",
        str(scan_commits),
    )

    admitted: list[dict[str, Any]] = []
    for line in log_proc.stdout.splitlines():
        if len(admitted) >= limit:
            break
        parts = line.split("|", 3)
        if len(parts) < 4:
            continue
        commit_sha, parents_str, ts_str, subject = parts
        parents = parents_str.split()
        if len(parents) != 1:
            continue
        parent_sha = parents[0]

        names_proc = _git(
            repo_resolved,
            "diff-tree",
            "--no-commit-id",
            "--name-only",
            "-r",
            commit_sha,
            check=False,
        )
        changed = [p.strip() for p in names_proc.stdout.splitlines() if p.strip()]
        if not changed or len(changed) > 4:
            continue

        py_files = [p for p in changed if p.endswith(".py")]
        src_files = [p for p in py_files if not is_test_path(p)]
        test_files = [p for p in py_files if is_test_path(p)]
        if not src_files or not test_files:
            continue

        # Ensure src_files exist at parent_sha and commit_sha
        diff_test_proc = subprocess.run(
            ["git", "diff", parent_sha, commit_sha, "--", *test_files],
            cwd=str(repo_resolved),
            capture_output=True,
            text=True,
            check=False,
        )
        test_patch = diff_test_proc.stdout
        if not test_patch.strip():
            continue

        verify_cmd = f"{pytest_cmd} {' '.join(test_files)} -q"

        # Gate 1: Parent + test_patch MUST FAIL verify_cmd
        parent_failed = False
        with isolated_worktree(repo_resolved, parent_sha) as wt_parent:
            apply_proc = subprocess.run(
                ["git", "apply", "--whitespace=nowarn", "-"],
                input=test_patch,
                cwd=str(wt_parent),
                capture_output=True,
                text=True,
                check=False,
            )
            if apply_proc.returncode == 0:
                ver_parent = run_verify_command(verify_cmd, working_dir=wt_parent, timeout_sec=60)
                parent_failed = ver_parent.status == "failed"

        if not parent_failed:
            continue

        # Gate 2: Fix commit MUST PASS verify_cmd
        fix_passed = False
        with isolated_worktree(repo_resolved, commit_sha) as wt_fix:
            ver_fix = run_verify_command(verify_cmd, working_dir=wt_fix, timeout_sec=60)
            fix_passed = ver_fix.status == "passed"

        if not fix_passed:
            continue

        admitted.append(
            {
                "task_key": f"{repo_resolved.name}_{commit_sha[:10]}",
                "repo_path": str(repo_resolved),
                "commit_sha": commit_sha,
                "parent_sha": parent_sha,
                "commit_ts": int(ts_str),
                "files": src_files,
                "read_only_files": test_files,
                "test_files": test_files,
                "instruction": (
                    f"Fix the bug described by commit message: '{subject.strip()}'. "
                    "Ensure the failing tests pass without modifying test files."
                ),
                "verify_cmd": verify_cmd,
                "test_patch": test_patch,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for item in admitted:
            fh.write(json.dumps(item) + "\n")
    return admitted


def load_ood_dataset(ood_dataset_path: Path) -> list[dict[str, Any]]:
    """Load external HumanEvalPack-style JSON/JSONL/JSONL.GZ prompts for OOD abstention check."""
    if not ood_dataset_path.exists():
        raise FileNotFoundError(f"OOD dataset path not found: {ood_dataset_path}")

    files: list[Path] = []
    if ood_dataset_path.is_file():
        files = [ood_dataset_path]
    else:
        for ext in ("*.jsonl", "*.jsonl.gz", "*.json"):
            files.extend(sorted(ood_dataset_path.glob(ext)))

    records: list[dict[str, Any]] = []
    for path in files:
        if path.name.endswith(".jsonl.gz"):
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        records.append(json.loads(line))
        elif path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        records.append(json.loads(line))
        elif path.suffix == ".json":
            with path.open("r", encoding="utf-8") as fh:
                loaded = json.load(fh)
                if isinstance(loaded, list):
                    records.extend(loaded)
    return records


def evaluate_ood_abstention(
    *,
    db: LocalWorkerDB,
    config: WorkerConfig,
    ood_dataset_path: Path,
) -> dict[str, Any]:
    """Measure out-of-domain false-positive rescue trigger rate on external prompts."""
    records = load_ood_dataset(ood_dataset_path)
    retriever = RescueRetriever(db)
    false_positives = 0
    triggered_ids: list[str] = []

    for idx, rec in enumerate(records):
        task_id = str(rec.get("task_id") or f"ood_{idx}")
        instruction = str(
            rec.get("instruction")
            or rec.get("prompt")
            or rec.get("docstring")
            or rec.get("declaration")
            or ""
        )
        entry = str(rec.get("entry_point") or "solution")
        hits = retriever.retrieve(
            instruction=instruction,
            files=[f"{entry}.py"],
            error_signature="",
            top_k=config.retrieval_top_k,
            min_token_coverage=config.retrieval_min_token_coverage,
            max_rescue_tokens=config.max_rescue_tokens,
        )
        if hits:
            false_positives += 1
            triggered_ids.append(task_id)

    total = len(records)
    fp_rate = round((false_positives / total) * 100.0, 2) if total else 0.0
    return {
        "total_ood_tasks": total,
        "false_positive_triggers": false_positives,
        "false_positive_rate_pct": fp_rate,
        "triggered_task_ids": triggered_ids[:20],
    }


def _estimate_net_frontier_savings(
    results: list[dict[str, Any]],
    *,
    baseline_frontier_tokens_per_task: int = 1800,
    dispatch_tokens: int = 250,
    response_tokens: int = 180,
    rescue_report_tokens: int = 120,
) -> dict[str, int | float | None]:
    """Compute net frontier token savings including dispatch, response, and rescue overhead."""
    if not results:
        return {
            "baseline_frontier_tokens": 0,
            "actual_frontier_tokens": 0,
            "net_saved_tokens": 0,
        }
    total = len(results)
    passed = sum(1 for r in results if r["status"] == "passed")
    failed = total - passed
    baseline_total = total * baseline_frontier_tokens_per_task
    actual_total = (
        total * (dispatch_tokens + response_tokens)
        + failed * (baseline_frontier_tokens_per_task + rescue_report_tokens)
    )
    saved = baseline_total - actual_total
    pct = round((saved / baseline_total) * 100.0, 2) if baseline_total else 0.0
    return {
        "baseline_frontier_tokens": baseline_total,
        "actual_frontier_tokens": actual_total,
        "net_saved_tokens": saved,
        "net_savings_pct": pct,
    }


def run_eval_manifest(
    *,
    manifest_path: Path,
    db: LocalWorkerDB,
    config: WorkerConfig,
    output_dir: Path,
    arms: tuple[str, ...] = ("arm0_raw", "arm1_retrieval"),
    ood_dataset_path: Path | None = None,
    client: ChatClient | None = None,
) -> dict[str, Any]:
    """Replay frozen manifest in isolated git worktrees for Arm 0 vs Arm 1 with causal filtering."""
    raw_bytes = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(raw_bytes).hexdigest()[:16]
    items = [
        json.loads(line)
        for line in raw_bytes.decode("utf-8").splitlines()
        if line.strip()
    ]
    items.sort(key=lambda x: int(x.get("commit_ts", 0)))

    output_dir.mkdir(parents=True, exist_ok=True)
    prompt_hash = hashlib.sha256(config.prompt_template_version.encode()).hexdigest()[:12]
    retrieval_cfg_hash = hashlib.sha256(
        f"{config.retrieval_top_k}:{config.retrieval_min_token_coverage}".encode()
    ).hexdigest()[:12]

    ood_report: dict[str, Any] | None = None
    if ood_dataset_path is not None:
        ood_report = evaluate_ood_abstention(
            db=db, config=config, ood_dataset_path=ood_dataset_path
        )

    arm_summaries: dict[str, Any] = {}
    for arm in arms:
        retrieval_on = arm == "arm1_retrieval"
        arm_results: list[dict[str, Any]] = []
        trace_path = output_dir / f"{manifest_sha}_{arm}.jsonl"

        with trace_path.open("w", encoding="utf-8") as tf:
            for item in items:
                repo_path = Path(str(item["repo_path"]))
                parent_sha = str(item["parent_sha"])
                commit_sha = str(item["commit_sha"])
                commit_ts = int(item["commit_ts"])
                test_patch = str(item.get("test_patch", ""))

                with isolated_worktree(repo_path, parent_sha) as wt:
                    if test_patch.strip():
                        subprocess.run(
                            ["git", "apply", "--whitespace=nowarn", "-"],
                            input=test_patch,
                            cwd=str(wt),
                            capture_output=True,
                            text=True,
                            check=True,
                        )
                    res = execute_scoped_task_impl(
                        files=list(item["files"]),
                        read_only_files=list(item.get("read_only_files", [])),
                        instruction=str(item["instruction"]),
                        verify_cmd=str(item["verify_cmd"]),
                        working_dir=str(wt),
                        max_attempts=2,
                        timeout_sec=60,
                        config=config,
                        db=db,
                        client=client,
                        retrieval_enabled_override=retrieval_on,
                        eval_cutoff_ts=commit_ts,
                        exclude_commit_sha=commit_sha,
                    )

                record = {
                    "task_key": item.get("task_key", commit_sha[:10]),
                    "commit_sha": commit_sha,
                    "commit_ts": commit_ts,
                    "arm": arm,
                    "status": res["status"],
                    "attempts_used": res["attempts_used"],
                    "retrieved_rescue_ids": res["retrieved_rescue_ids"],
                    "wall_clock_sec": res["metrics"]["wall_clock_sec"],
                    "local_prompt_tokens": res["metrics"]["prompt_tokens"],
                    "local_completion_tokens": res["metrics"]["completion_tokens"],
                    "local_prompt_tokens_estimated": estimate_tokens(str(item["instruction"])),
                }
                arm_results.append(record)
                tf.write(json.dumps(record) + "\n")

        total = len(arm_results)
        passed = sum(1 for r in arm_results if r["status"] == "passed")
        pass_rate = round(passed / total, 4) if total else 0.0
        latencies = [float(r["wall_clock_sec"]) for r in arm_results]
        median_lat = round(statistics.median(latencies), 3) if latencies else 0.0
        savings = _estimate_net_frontier_savings(arm_results)
        fp_triggers = (
            int(ood_report["false_positive_triggers"])
            if (ood_report is not None and retrieval_on)
            else 0
        )

        eval_run_id = f"eval_{manifest_sha}_{arm}_{uuid.uuid4().hex[:6]}"
        db.record_eval_run(
            eval_run_id=eval_run_id,
            manifest_sha256=manifest_sha,
            arm=arm,
            model_id=config.model,
            prompt_hash=prompt_hash,
            retrieval_config_hash=retrieval_cfg_hash,
            total_tasks=total,
            passed_tasks=passed,
            pass_rate=pass_rate,
            false_positive_triggers=fp_triggers,
            median_latency_sec=median_lat,
            net_frontier_tokens_saved=int(savings["net_saved_tokens"] or 0),
            results=arm_results,
        )

        arm_summaries[arm] = {
            "eval_run_id": eval_run_id,
            "total_tasks": total,
            "passed_tasks": passed,
            "pass_rate": pass_rate,
            "pass_rate_pct": round(pass_rate * 100.0, 2),
            "median_latency_sec": median_lat,
            "false_positive_triggers": fp_triggers,
            "frontier_savings": savings,
            "trace_path": str(trace_path),
        }

    return {
        "manifest_sha256": manifest_sha,
        "arms": arm_summaries,
        "ood_abstention": ood_report,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def format_eval_markdown(summary: dict[str, Any]) -> str:
    """Render a concise Markdown comparison table for Arm 0 vs Arm 1."""
    lines = [
        f"### Evaluation Summary (`manifest={summary['manifest_sha256']}`)",
        "",
        "| Arm | Passed / Total | Pass Rate | Median Latency (s) | "
        "Net Frontier Tokens Saved | OOD FP Triggers |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, data in summary.get("arms", {}).items():
        sav = data["frontier_savings"]
        lines.append(
            f"| `{arm}` | {data['passed_tasks']} / {data['total_tasks']} | "
            f"{data['pass_rate_pct']}% | {data['median_latency_sec']} | "
            f"{sav['net_saved_tokens']} ({sav['net_savings_pct']}%) | "
            f"{data['false_positive_triggers']} |"
        )
    if summary.get("ood_abstention"):
        ood = summary["ood_abstention"]
        lines.append("")
        lines.append(
            f"OOD Abstention Check: {ood['false_positive_triggers']}/{ood['total_ood_tasks']} "
            f"false-positive triggers ({ood['false_positive_rate_pct']}%)."
        )
    return "\n".join(lines)
