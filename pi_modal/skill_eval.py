"""Development-only paired A/B evaluation for an optional Pi skill.

Runs one trained candidate in both arms. The treatment appends only the
portable skill body to Pi's system prompt; the control receives no skill.
Each attempt gets a fresh checkout and independent verification.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
import shutil
import tempfile
from threading import Lock
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from harness.records import read_record, write_record

from . import staging, tasks
from .__main__ import _episode_task, _fetch_model_list, _leased_credentials, _runner_base_url
from .modal_worker import _portable_skill_body
from .training import BASE_MODEL_REVISION


MAX_COST_USD = 4.0
MAX_TASKS = 8


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pi_modal.skill_eval",
        description="Run a bounded, development-only A/B comparison of one Pi skill.",
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--verifier-root", type=Path)
    parser.add_argument("--task-id", action="append", required=True,
                        help="Development split task ID; specify 1 to 8 distinct tasks.")
    parser.add_argument("--skill", type=Path, required=True,
                        help="A short read-only skills/<name>/SKILL.md file.")
    parser.add_argument("--model", required=True,
                        help="The already-trained candidate alias served by the authenticated endpoint.")
    parser.add_argument("--candidate-adapter-sha256", required=True,
                        help="Expected adapter digest from the candidate training receipt.")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--endpoint-domain", required=True)
    parser.add_argument("--api-key-env", default="PI_MODAL_API_KEY")
    parser.add_argument("--lease-file", type=Path)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--pair-concurrency", type=int, choices=(1, 4), default=1,
                        help="Run up to this many matched task pairs concurrently; each pair stays sequential.")
    parser.add_argument("--infra-retries", type=int, choices=(0, 1), default=0,
                        help="Retry one infrastructure-invalid arm if its estimated compute reserve permits.")
    parser.add_argument("--sandbox-compute-budget-usd", type=float, default=MAX_COST_USD,
                        help="Estimated Sandbox compute ceiling shared by initial arms and retries.")
    parser.add_argument("--estimated-episode-usd", type=float, required=True,
                        help="Conservative per-episode upper bound; two arms per task must fit $4.")
    parser.add_argument("--modal-app", default=f"pi-skill-eval-{uuid4().hex[:10]}")
    parser.add_argument("--codex-coach", action="store_true",
                        help="Use the same local Codex coach configuration in both arms.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--journal", type=Path,
                        help="Private durable attempt journal; defaults beside --output.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume only if the existing journal matches every frozen input and lease.")
    return parser


def _validate_skill(path: Path) -> tuple[Path, str, str]:
    if path.is_symlink() or not path.is_file() or path.name != "SKILL.md":
        raise ValueError("--skill must point to a regular skills/<name>/SKILL.md file")
    name = path.parent.name
    if not name or len(name) > 63 or any(char not in "abcdefghijklmnopqrstuvwxyz0123456789-" for char in name):
        raise ValueError("The skill directory name must use lowercase letters, digits, and hyphens")
    data = path.read_bytes()
    body = _portable_skill_body(data)
    return path.resolve(strict=True), hashlib.sha256(data).hexdigest(), body


def _candidate_identity(model_list: dict[str, Any], model: str, expected_sha256: str) -> dict[str, Any]:
    rows = model_list.get("data")
    matches = [row for row in rows or [] if isinstance(row, dict) and row.get("id") == model]
    if len(matches) != 1:
        raise ValueError("The authenticated endpoint did not return exactly one selected candidate.")
    row = matches[0]
    if row.get("role") != "candidate" or row.get("base_revision") != BASE_MODEL_REVISION:
        raise ValueError("The selected model is not the trained candidate on the pinned base revision.")
    if row.get("adapter_revision", "").lower() != expected_sha256.lower():
        raise ValueError("The served candidate digest does not match --candidate-adapter-sha256.")
    if not str(row.get("adapter_repo", "")).startswith("modal-volume/"):
        raise ValueError("Skill evaluation requires the immutable trained candidate volume.")
    return {key: row.get(key) for key in (
        "id", "role", "base_model", "base_revision", "adapter_repo", "adapter_revision",
    )}


@contextmanager
def _stop_owned_worker_app(runner: Any, app_name: str):
    """Stop only the exact worker App this run looked up, when it still exists."""
    try:
        yield
    finally:
        expected_id = getattr(runner, "modal_app_id", None)
        if expected_id:
            try:
                import modal
                app = modal.App.lookup(app_name)
            except Exception as error:
                if type(error).__name__ not in {"NotFoundError", "InvalidError"}:
                    raise
            else:
                if getattr(app, "app_id", None) == expected_id:
                    app.stop()


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not 1 <= args.timeout <= 300:
        raise ValueError("Use a per-episode timeout from 1 to 300 seconds.")
    if (not math.isfinite(args.estimated_episode_usd) or args.estimated_episode_usd <= 0
            or not math.isfinite(args.sandbox_compute_budget_usd)
            or not 0 < args.sandbox_compute_budget_usd <= MAX_COST_USD):
        raise ValueError("Use a positive estimated episode cost and a Sandbox ceiling up to $4.")
    if len(args.task_id) > MAX_TASKS or len(set(args.task_id)) != len(args.task_id):
        raise ValueError("Select 1 to 8 distinct development tasks.")
    skill_file, skill_hash, skill_body = _validate_skill(args.skill)
    verifier_root = args.verifier_root or args.manifest.resolve().parent
    manifest = tasks.load_manifest(
        args.manifest, agent_workspace=args.snapshots, verifier_root=verifier_root,
    )
    selected = [tasks.get_task(manifest, task_id) for task_id in args.task_id]
    if any(task.get("split") != "dev" for task in selected):
        raise ValueError("Skill A/B accepts development-split tasks only; final tasks remain held out.")
    for task in selected:
        snapshot = args.snapshots / task["task_id"]
        if snapshot.is_symlink() or not snapshot.is_dir():
            raise ValueError(f"Missing pinned source snapshot for development task {task['task_id']!r}.")
    args.command = "skill-eval"
    base_url = _runner_base_url(args)
    lease = _leased_credentials(args, args.model)[args.model]
    journal_path = args.journal or args.output.with_suffix(args.output.suffix + ".journal.json")
    identity = {
        "manifest_path": str(args.manifest.resolve(strict=True)),
        "manifest_file_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "manifest_frozen_hash": manifest["frozen_hash"],
        "snapshots_path": str(args.snapshots.resolve(strict=True)),
        "verifier_root": str(Path(verifier_root).resolve(strict=True)),
        "tasks": [{"task_id": task["task_id"], "revision": task["revision"]} for task in selected],
        "candidate_alias": args.model,
        "candidate_adapter_sha256": args.candidate_adapter_sha256.lower(),
        "base_url": base_url,
        "endpoint_domain": args.endpoint_domain.lower(),
        "lease_sha256": hashlib.sha256(lease.encode("ascii")).hexdigest(),
        "skill_path": str(skill_file), "skill_sha256": skill_hash,
        "skill_body_sha256": hashlib.sha256(skill_body.encode("utf-8")).hexdigest(),
        "timeout_seconds": args.timeout, "pair_concurrency": args.pair_concurrency,
        "infra_retries": args.infra_retries,
        "sandbox_compute_budget_usd": args.sandbox_compute_budget_usd,
        "estimated_episode_usd": args.estimated_episode_usd,
        "coach_enabled": bool(args.codex_coach), "worker_app_name": args.modal_app,
    }
    if journal_path.is_symlink():
        raise ValueError("The episode journal must not be a symlink.")
    if journal_path.exists():
        if not args.resume:
            raise ValueError("An episode journal already exists; use --resume only with the same lease and settings.")
        journal = read_record(journal_path)
        if journal.get("identity") != identity:
            raise ValueError("Resume identity differs from the durable journal, candidate, skill, task cohort, lease or budget.")
        if journal.get("status") == "complete" and isinstance(journal.get("result"), dict):
            result = journal["result"]
            if not args.output.is_file() or hashlib.sha256(args.output.read_bytes()).hexdigest() != journal.get("output_sha256"):
                write_record(args.output, result)
            return result
        if not isinstance(journal.get("pairs"), dict):
            raise ValueError("The episode journal has no recoverable pair map.")
    else:
        if args.resume:
            raise ValueError("Cannot resume because the durable episode journal does not exist.")
        run_id = f"skill-ab-{uuid4().hex}"
        journal = {
            "schema_version": 1, "status": "running", "run_id": run_id,
            "identity": identity, "pairs": {}, "created_at": datetime.now(timezone.utc).isoformat(),
            "retry_budget_skipped": [],
        }
        for index, task in enumerate(selected):
            order = ["control", "skill"] if index % 2 == 0 else ["skill", "control"]
            journal["pairs"][task["task_id"]] = {
                "task_id": task["task_id"], "order": order,
                "arms": {arm: {"attempts": []} for arm in ("control", "skill")},
            }
        write_record(journal_path, journal)
    run_id = journal["run_id"]
    journal_lock = Lock()

    def total_spent() -> float:
        return sum(float(attempt.get("estimated_cost_usd", args.estimated_episode_usd))
                   for pair in journal["pairs"].values()
                   for arm in pair["arms"].values()
                   for attempt in arm["attempts"])

    with journal_lock:
        for pair in journal["pairs"].values():
            for arm in pair["arms"].values():
                for attempt in arm["attempts"]:
                    if attempt.get("state") == "running":
                        attempt.update({
                            "state": "interrupted",
                            "estimated_cost_usd": args.estimated_episode_usd,
                            "result": {"status": "infrastructure_error", "error_kind": "interrupted",
                                       "error": "The prior process stopped before saving this episode result.",
                                       "verified": None, "wall_seconds": args.timeout,
                                       "generated_tokens": None, "pi_prompt_count": None},
                        })
        if total_spent() + sum(
            args.estimated_episode_usd
            for pair in journal["pairs"].values()
            for arm in pair["arms"].values() if not arm["attempts"]
        ) > args.sandbox_compute_budget_usd + 1e-12:
            raise ValueError("Saved attempts plus remaining initial episodes exceed the Sandbox compute ceiling.")
        write_record(journal_path, journal)

    identity_model = _candidate_identity(_fetch_model_list(args), args.model, args.candidate_adapter_sha256)
    try:
        import modal
    except ImportError as error:
        raise RuntimeError("Use a Python environment with the Modal SDK for scored workers.") from error
    from .modal_worker import ModalEpisodeRunner, pi_worker_image
    app = modal.App.lookup(args.modal_app, create_if_missing=True)
    episode_runner = ModalEpisodeRunner(
        app=app, image=pi_worker_image(modal), endpoint_domains=(args.endpoint_domain.lower(),),
    ).run
    coach_factory = None
    if args.codex_coach:
        from .coach import make_codex_coach
        coach_factory = make_codex_coach

    def runner(*, task, workspace, model, run_id, timeout_seconds, skill_file=None):
        return episode_runner(
            task=task, workspace=workspace, model=model, base_url=base_url,
            api_key=lease, run_id=run_id,
            timeout_seconds=timeout_seconds, coach=coach_factory() if coach_factory else None,
            skill_file=skill_file,
        )

    runner.modal_app_id = app.app_id
    with journal_lock:
        journal.setdefault("modal_app_ids", [])
        if app.app_id not in journal["modal_app_ids"]:
            journal["modal_app_ids"].append(app.app_id)
        journal["modal_app_name"] = args.modal_app
        write_record(journal_path, journal)
    rows_by_index = {}
    retry_budget_skipped = journal.setdefault("retry_budget_skipped", [])

    def estimate_attempt_cost(result: dict[str, Any]) -> float:
        wall = result.get("wall_seconds")
        if isinstance(wall, (int, float)) and not isinstance(wall, bool) and math.isfinite(wall):
            return args.estimated_episode_usd * min(1.0, max(0.0, wall / args.timeout))
        return args.estimated_episode_usd

    def arm_result(arm_record: dict[str, Any]) -> dict[str, Any] | None:
        completed = [attempt for attempt in arm_record["attempts"]
                     if attempt.get("state") in {"complete", "interrupted"} and isinstance(attempt.get("result"), dict)]
        return completed[-1]["result"] if completed else None

    def run_arm(task: dict[str, Any], arm_name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        pair_record = journal["pairs"][task["task_id"]]
        arm_record = pair_record["arms"][arm_name]
        attempts = arm_record["attempts"]
        final = arm_result(arm_record)
        if final is not None and _arm_invalid_reason(final) is None:
            return final, [attempt["result"] for attempt in attempts if isinstance(attempt.get("result"), dict)]
        if final is not None:
            reason = _arm_invalid_reason(final)
            retryable = (final.get("status") in {"infrastructure_error", "timed_out"}
                         or final.get("error_kind") in {"verifier_error", "worker_error", "interrupted"})
            if not retryable or len(attempts) > args.infra_retries:
                return final, [attempt["result"] for attempt in attempts if isinstance(attempt.get("result"), dict)]
        while len(attempts) < args.infra_retries + 1:
            initial = not attempts
            with journal_lock:
                missing_initial_reserve = sum(
                    not arm["attempts"]
                    for pair in journal["pairs"].values()
                    for arm in pair["arms"].values()
                ) * args.estimated_episode_usd
                available = args.sandbox_compute_budget_usd - total_spent() - missing_initial_reserve
                if not initial and available + 1e-12 < args.estimated_episode_usd:
                    item = {"task_id": task["task_id"], "arm": arm_name,
                            "reason": "retry_skipped_estimated_compute_budget"}
                    if item not in retry_budget_skipped:
                        retry_budget_skipped.append(item)
                    write_record(journal_path, journal)
                    break
                attempt_record = {
                    "attempt_number": len(attempts) + 1, "state": "running",
                    "estimated_cost_usd": args.estimated_episode_usd,
                    "started_at": datetime.now(timezone.utc).isoformat(),
                    "run_id": f"{run_id}-{task['task_id']}-{arm_name}-{len(attempts) + 1}",
                }
                attempts.append(attempt_record)
                write_record(journal_path, journal)
            workspace_root = root / f"{task['task_id']}-{arm_name}-attempt-{attempt_record['attempt_number']}"
            workspace_root.mkdir()
            started = time.monotonic()
            try:
                workspace = staging.stage_snapshot(
                    args.snapshots / task["task_id"], task["revision"], workspace_root / "checkout",
                )
                result = runner(
                    task=_episode_task(task, verifier_root), workspace=workspace,
                    model=args.model, run_id=attempt_record["run_id"],
                    timeout_seconds=args.timeout,
                    skill_file=skill_file if arm_name == "skill" else None,
                )
                if not isinstance(result, dict):
                    raise RuntimeError("Episode runner returned a non-object receipt.")
            except Exception as error:
                result = {
                    "status": "infrastructure_error", "error_kind": "runner_exception",
                    "error": f"{type(error).__name__}: {str(error)[:400]}",
                    "verified": None, "wall_seconds": time.monotonic() - started,
                    "generated_tokens": None, "pi_prompt_count": None,
                }
            finally:
                shutil.rmtree(workspace_root, ignore_errors=True)
            actual_cost = estimate_attempt_cost(result)
            with journal_lock:
                attempt_record.update({
                    "state": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
                    "estimated_cost_usd": actual_cost, "result": result,
                })
                pair_record["arms"][arm_name]["latest_status"] = result.get("status")
                write_record(journal_path, journal)
            final = result
            reason = _arm_invalid_reason(final)
            retryable = (final.get("status") in {"infrastructure_error", "timed_out"}
                         or final.get("error_kind") in {"verifier_error", "worker_error", "runner_exception"})
            if not (retryable and reason and len(attempts) < args.infra_retries + 1):
                break
        if final is None:
            final = {"status": "retry_budget_exhausted", "verified": None,
                     "wall_seconds": None, "generated_tokens": None, "pi_prompt_count": None}
        return final, [attempt["result"] for attempt in attempts if isinstance(attempt.get("result"), dict)]

    def run_pair(index: int, task: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        pair_record = journal["pairs"][task["task_id"]]
        order = pair_record["order"]
        arms, raw_attempts = {}, {}
        for arm_name in order:
            arms[arm_name], raw_attempts[arm_name] = run_arm(task, arm_name)
        invalid_reasons = {arm: _arm_invalid_reason(arms[arm]) for arm in ("control", "skill")}
        pair_valid = all(reason is None for reason in invalid_reasons.values())
        delta = None
        if pair_valid:
            delta = {
                "verified": int(arms["skill"].get("verified") is True)
                            - int(arms["control"].get("verified") is True),
                "generated_tokens": _difference(arms["skill"].get("generated_tokens"), arms["control"].get("generated_tokens")),
                "pi_prompt_count": _difference(arms["skill"].get("pi_prompt_count"), arms["control"].get("pi_prompt_count")),
                "wall_seconds": _difference(arms["skill"].get("wall_seconds"), arms["control"].get("wall_seconds")),
                "coach_used": arms["skill"].get("coach_used") is True,
                "control_coach_used": arms["control"].get("coach_used") is True,
            }
        row = {
            "task_id": task["task_id"], "order": list(order),
            "control": arms["control"], "skill": arms["skill"],
            "raw_attempts": raw_attempts,
            "pair_valid": pair_valid, "invalid_reasons": invalid_reasons, "delta": delta,
        }
        with journal_lock:
            pair_record["outcome"] = row
            pair_record["completed_at"] = datetime.now(timezone.utc).isoformat()
            write_record(journal_path, journal)
        return index, row

    try:
        with _stop_owned_worker_app(runner, args.modal_app):
            with tempfile.TemporaryDirectory(prefix="pi-skill-ab-") as temp:
                root = Path(temp)
                with ThreadPoolExecutor(max_workers=args.pair_concurrency) as pool:
                    futures = [pool.submit(run_pair, index, task) for index, task in enumerate(selected)]
                    for future in as_completed(futures):
                        index, row = future.result()
                        rows_by_index[index] = row
            rows = [rows_by_index.get(index) or journal["pairs"][task["task_id"]].get("outcome")
                    for index, task in enumerate(selected)]
            if any(row is None for row in rows):
                raise RuntimeError("One or more matched pairs have no durable outcome yet; rerun with --resume.")
            summary = _summarize_pairs(rows)
            compute_spent = total_spent()
            initial_reserve = sum(
                not arm["attempts"]
                for pair in journal["pairs"].values()
                for arm in pair["arms"].values()
            ) * args.estimated_episode_usd
            result = {
                "schema_version": 1, "status": "complete", "run_id": run_id,
                "measurement_status": "measured" if summary["valid_pair_count"] else "unmeasured",
                "created_at": datetime.now(timezone.utc).isoformat(), "model_identity": identity_model,
                "modal_worker_app_id": app.app_id, "modal_worker_app_name": args.modal_app,
                "skill": {"path": str(skill_file), "sha256": skill_hash,
                          "body": skill_body, "loading": "Pi --append-system-prompt in isolated worker agent directory"},
                "design": {
                    "split": "dev", "tasks": len(rows), "arms_per_task": 2,
                    "same_candidate_and_coach": True, "independent_verification": True,
                    "order": "alternating AB/BA", "pair_concurrency": args.pair_concurrency,
                    "estimated_compute_budget_usd": args.sandbox_compute_budget_usd,
                    "estimated_compute_spent_usd": round(compute_spent, 8),
                    "estimated_compute_remaining_usd": round(max(0.0, args.sandbox_compute_budget_usd - compute_spent - initial_reserve), 8),
                    "infra_retries_per_arm": args.infra_retries,
                    "retry_budget_skipped": retry_budget_skipped,
                    "final_split_touched": False,
                },
                "summary": summary,
                "results": rows,
            }
            # Save the complete report and journal before worker App cleanup.
            write_record(args.output, result)
            with journal_lock:
                journal.update({"status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
                                "result": result, "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()})
                write_record(journal_path, journal)
            return result
    except BaseException as error:
        with journal_lock:
            journal.update({"status": "partial", "updated_at": datetime.now(timezone.utc).isoformat(),
                            "last_error": f"{type(error).__name__}: {str(error)[:500]}"})
            write_record(journal_path, journal)
        raise


def _difference(left: Any, right: Any) -> float | int | None:
    if isinstance(left, (int, float)) and not isinstance(left, bool) \
            and isinstance(right, (int, float)) and not isinstance(right, bool):
        return left - right
    return None


def _arm_invalid_reason(result: dict[str, Any]) -> str | None:
    status = result.get("status")
    error_kind = result.get("error_kind")
    wall = result.get("wall_seconds")
    if (not isinstance(wall, (int, float)) or isinstance(wall, bool)
            or not math.isfinite(wall) or wall <= 0):
        return "missing_or_invalid_elapsed_time"
    if status == "budget_exhausted" and error_kind is None and type(result.get("verified")) is bool:
        return None
    if status == "verified" and error_kind is None and result.get("verified") is True:
        return None
    if status == "rejected" and error_kind == "verification_failed" and result.get("verified") is False:
        return None
    if status in {"infrastructure_error", "error", "timed_out", "failed"}:
        return f"infrastructure_or_verifier_failure:{error_kind or status}"
    return f"unclassifiable_outcome:{status or 'missing_status'}"


def _mean_delta(rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    values = [value for row in rows
              if (value := _difference(row["skill"].get(metric), row["control"].get(metric))) is not None]
    return {"mean_skill_minus_control": sum(values) / len(values) if values else None,
            "valid_pair_count": len(values)}


def _summarize_pairs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in rows if row["pair_valid"]]
    count = len(valid)
    invalid_attempts = []
    recovered = 0
    for row in rows:
        recovered_pair = False
        for arm, attempts in row.get("raw_attempts", {}).items():
            if len(attempts) > 1 and _arm_invalid_reason(attempts[0]) is not None \
                    and _arm_invalid_reason(attempts[-1]) is None:
                recovered_pair = True
            for attempt_index, attempt in enumerate(attempts):
                reason = _arm_invalid_reason(attempt)
                if reason is not None:
                    invalid_attempts.append({"task_id": row["task_id"], "arm": arm,
                                             "attempt": attempt_index + 1, "reason": reason})
        recovered += int(recovered_pair)
    effort = {}
    coverage = {}
    for arm in ("control", "skill"):
        verified_repairs = sum(row[arm].get("verified") is True for row in valid)
        wall_values = [row[arm].get("wall_seconds") for row in valid
                       if isinstance(row[arm].get("wall_seconds"), (int, float))
                       and not isinstance(row[arm].get("wall_seconds"), bool)
                       and math.isfinite(row[arm]["wall_seconds"])
                       and row[arm]["wall_seconds"] > 0]
        worker_seconds = sum(wall_values)
        effort[arm] = {
            "verified_repairs": verified_repairs,
            "worker_seconds": worker_seconds,
            "worker_minutes": worker_seconds / 60,
            "verified_repairs_per_worker_minute": verified_repairs / (worker_seconds / 60)
                if worker_seconds else None,
            "denominator_pair_count": len(wall_values),
        }
        coverage[arm] = {
            "valid_pair_count": count,
            "generated_tokens_count": sum(isinstance(row[arm].get("generated_tokens"), int)
                                           and not isinstance(row[arm].get("generated_tokens"), bool)
                                           for row in valid),
            "pi_prompt_count_count": sum(isinstance(row[arm].get("pi_prompt_count"), int)
                                          and not isinstance(row[arm].get("pi_prompt_count"), bool)
                                          for row in valid),
            "wall_seconds_count": len(wall_values),
            "coach_used_count": sum(type(row[arm].get("coach_used")) is bool for row in valid),
            # The current Pi episode receipt exposes prompt count but not tool-call count.
            "tool_call_count": 0,
            "tool_call_count_available": False,
        }
    return {
        "selected_pair_count": len(rows), "valid_pair_count": count,
        "invalid_pair_count": len(rows) - count,
        "verified_rate": {
            "control": sum(row["control"].get("verified") is True for row in valid) / count if count else None,
            "skill": sum(row["skill"].get("verified") is True for row in valid) / count if count else None,
            "denominator": count,
        },
        "verified_repairs_per_worker_minute": effort,
        "metric_coverage": coverage,
        "skill_minus_control": {
            "verified": {
                "mean": (sum(int(row["skill"].get("verified") is True)
                             - int(row["control"].get("verified") is True) for row in valid) / count)
                        if count else None,
                "denominator": count,
            },
            "generated_tokens": _mean_delta(valid, "generated_tokens"),
            "pi_prompt_count": _mean_delta(valid, "pi_prompt_count"),
            "wall_seconds": _mean_delta(valid, "wall_seconds"),
        },
        "budget_exhausted_arms": {
            "control": sum(row["control"].get("status") == "budget_exhausted" for row in rows),
            "skill": sum(row["skill"].get("status") == "budget_exhausted" for row in rows),
        },
        "invalid_cases": [
            {"task_id": row["task_id"], "control_reason": row["invalid_reasons"]["control"],
             "skill_reason": row["invalid_reasons"]["skill"]}
            for row in rows if not row["pair_valid"]
        ],
        "invalid_attempts": invalid_attempts,
        "pairs_recovered_by_infrastructure_retry": recovered,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = run(args)
        write_record(args.output, result)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"pi-modal-skill-eval: {error}", file=__import__("sys").stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
