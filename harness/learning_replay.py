"""Trusted replay adapter for learning candidates.

Replay specs contain project seeds and frozen worker-visible checks. Held-out
checks are run only after the worker scheduler finishes, so their contents never
enter a worker prompt.
"""

from __future__ import annotations

import json
import re
import shutil
import time
import uuid
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Sequence

from .agents import AgentBridge
from .learning import LearningError, decide
from .scheduler import Scheduler, SchedulerError


_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_MAX_SEED_BYTES = 8 * 1024 * 1024


def _safe_relative(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise LearningError(f"{label} must be a relative path string.")
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise LearningError(f"{label} must be a safe project-relative path.")
    return path.as_posix()


def _validate_check(check: Any, label: str) -> dict[str, Any]:
    if not isinstance(check, dict):
        raise LearningError(f"{label} must be an object.")
    check_id = check.get("id")
    argv = check.get("argv")
    files = check.get("files", {})
    if not isinstance(check_id, str) or not _ID.fullmatch(check_id):
        raise LearningError(f"{label} needs a valid check id.")
    if set(check) - {"id", "argv", "files", "cwd", "env", "timeout_seconds"}:
        raise LearningError(f"{label} contains unsupported fields.")
    if not isinstance(argv, list) or not argv or any(not isinstance(arg, str) for arg in argv):
        raise LearningError(f"{label} needs an argv string array.")
    if not isinstance(files, dict):
        raise LearningError(f"{label}.files must be an object.")
    for name, content in files.items():
        _safe_relative(name, f"{label} file name")
        if not isinstance(content, str):
            raise LearningError(f"{label} check files must contain text.")
    normalized = dict(check)
    normalized["files"] = dict(files)
    return normalized


def _validate_case(case: Any, visibility: str) -> dict[str, Any]:
    if not isinstance(case, dict):
        raise LearningError(f"Each {visibility} replay case must be an object.")
    case_id = case.get("id")
    goal = case.get("goal")
    seed_files = case.get("seed_files", {})
    manifest = case.get("manifest")
    held_out = case.get("held_out_checks", [])
    if not isinstance(case_id, str) or not _ID.fullmatch(case_id):
        raise LearningError(f"Each {visibility} replay case needs a valid id.")
    if set(case) - {"id", "goal", "seed_files", "manifest", "held_out_checks"}:
        raise LearningError(f"Replay case {case_id} contains unsupported fields.")
    if not isinstance(goal, str) or not goal.strip():
        raise LearningError(f"Replay case {case_id} needs a nonempty goal.")
    if not isinstance(seed_files, dict):
        raise LearningError(f"Replay case {case_id} seed_files must be an object.")
    total_bytes = 0
    for name, content in seed_files.items():
        _safe_relative(name, f"Replay case {case_id} seed path")
        if not isinstance(content, str):
            raise LearningError(f"Replay case {case_id} seed files must contain text.")
        total_bytes += len(content.encode("utf-8"))
    if total_bytes > _MAX_SEED_BYTES:
        raise LearningError(f"Replay case {case_id} seed files exceed the size limit.")
    if not isinstance(manifest, dict) or manifest.get("version") != 1:
        raise LearningError(f"Replay case {case_id} needs a scheduler manifest at version 1.")
    if set(manifest) - {"version", "goal", "checks", "milestones"}:
        raise LearningError(f"Replay case {case_id} manifest contains unsupported fields.")
    if manifest.get("goal") not in (None, goal):
        raise LearningError(f"Replay case {case_id} manifest goal differs from its case goal.")
    checks = manifest.get("checks")
    if not isinstance(checks, list) or not checks:
        raise LearningError(f"Replay case {case_id} needs worker-visible frozen checks.")
    normalized_checks = [_validate_check(row, f"Replay case {case_id} check") for row in checks]
    check_ids = [row["id"] for row in normalized_checks]
    if len(check_ids) != len(set(check_ids)):
        raise LearningError(f"Replay case {case_id} has duplicate check ids.")
    milestones = manifest.get("milestones")
    if not isinstance(milestones, list) or not milestones:
        raise LearningError(f"Replay case {case_id} needs bounded milestones.")
    normalized_milestones = json.loads(json.dumps(milestones))
    for milestone in normalized_milestones:
        if not isinstance(milestone, dict) or set(milestone) - {
            "id", "description", "owns", "depends_on", "check_ids", "readable"
        }:
            raise LearningError(f"Replay case {case_id} has malformed or unsupported milestone fields.")
        if set(milestone.get("check_ids", [])) - set(check_ids):
            raise LearningError(f"Replay case {case_id} milestone refers to a non-visible check.")
    hidden_checks = [_validate_check(row, f"Replay case {case_id} held-out check") for row in held_out]
    hidden_ids = [row["id"] for row in hidden_checks]
    if len(hidden_ids) != len(set(hidden_ids)) or set(hidden_ids) & set(check_ids):
        raise LearningError(f"Replay case {case_id} has duplicate visible/held-out check ids.")

    normalized_manifest = dict(manifest)
    normalized_manifest["goal"] = goal
    normalized_manifest["checks"] = normalized_checks
    normalized_manifest["milestones"] = normalized_milestones
    return {
        "id": case_id,
        "goal": goal,
        "seed_files": dict(seed_files),
        "manifest": normalized_manifest,
        "held_out_checks": hidden_checks,
        "visibility": visibility,
    }


def load_replay_spec(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Validate an operator-owned JSON spec and return isolated case sets and repeats."""
    try:
        raw = json.loads(Path(path).expanduser().resolve(strict=True).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise LearningError(f"Cannot read replay spec: {error}") from error
    if not isinstance(raw, dict) or raw.get("version") != 1:
        raise LearningError("Replay spec must be a JSON object with version 1.")
    frozen_raw = raw.get("frozen_cases")
    held_raw = raw.get("held_out_cases")
    repeats = raw.get("repeats", 2)
    if not isinstance(frozen_raw, list) or not frozen_raw or not isinstance(held_raw, list) or not held_raw:
        raise LearningError("Replay spec needs nonempty frozen_cases and held_out_cases arrays.")
    if type(repeats) is not int or not 2 <= repeats <= 5:
        raise LearningError("Replay spec repeats must be an integer from 2 to 5.")
    frozen = [_validate_case(case, "frozen") for case in frozen_raw]
    held = [_validate_case(case, "held-out") for case in held_raw]
    ids = [case["id"] for case in frozen + held]
    if len(ids) != len(set(ids)):
        raise LearningError("Frozen and held-out case IDs must be unique.")
    return frozen, held, repeats


def make_scheduler_evaluator(
    worker_call: Callable[..., Mapping[str, Any]],
    capacity_profile: Mapping[str, Any],
    output_root: Path,
    *,
    allowed_routes: Sequence[str] | None = None,
    default_route: str | None = None,
) -> Callable[[Path, Sequence[Mapping[str, Any]], int], Mapping[str, Any]]:
    """Create the trusted paired evaluator callback consumed by evaluate_candidate.

    `worker_call` is the harness runtime callback. The case manifests include only
    frozen checks. Held-out checks are run with the scheduler's sandboxed check
    runner after completion and are never mounted in the worker-visible manifest.
    """
    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    route_allowlist = set(allowed_routes or ())
    if not route_allowlist or default_route is None:
        raise LearningError("The evaluator needs a default route and calibrated model-family allowlist.")
    if any(not isinstance(route, str) or not route for route in route_allowlist):
        raise LearningError("Every calibrated model route must be a nonempty string.")
    if default_route is not None:
        if not isinstance(default_route, str) or (route_allowlist and default_route not in route_allowlist):
            raise LearningError("The evaluator default route must belong to its calibrated model family.")
        route_allowlist.add(default_route)

    def evaluate(artifacts_dir: Path, cases: Sequence[Mapping[str, Any]], repeat: int) -> dict[str, Any]:
        artifacts_dir = Path(artifacts_dir).resolve(strict=True)
        try:
            retry_policy = json.loads((artifacts_dir / "retry_policy.json").read_text(encoding="utf-8"))
            worker_instructions = (artifacts_dir / "worker_instructions.md").read_text(encoding="utf-8")
            skill_content = (artifacts_dir / "skills/split-builds/SKILL.md").read_text(encoding="utf-8")
            policy_source = (artifacts_dir / "runner_policy.py").read_text(encoding="utf-8")
        except (OSError, ValueError) as error:
            raise LearningError(f"Candidate is missing a usable replay artifact: {error}") from error
        retries = retry_policy.get("max_retries") if isinstance(retry_policy, dict) else None
        if type(retries) is not int or not 0 <= retries <= 32:
            raise LearningError("retry_policy.json max_retries must be an integer from 0 to 32.")
        requested = capacity_profile.get("selected_concurrency", capacity_profile.get("concurrency", 1))
        input_budget = capacity_profile.get("verified_input_budget", capacity_profile.get("input_budget", 8192))
        if type(requested) is not int or not 1 <= requested <= 32:
            raise LearningError("Replay capacity selected_concurrency must be between 1 and 32.")
        if type(input_budget) is not int or input_budget < 1:
            raise LearningError("Replay capacity input budget must be a positive integer.")
        try:
            decision = decide(
                policy_source,
                {"requested_workers": requested, "estimated_input": input_budget},
                {"selected_workers": requested, "input_budget": input_budget},
            )
            selected_workers = decision.get("workers")
        except LearningError:
            raise
        if type(selected_workers) is not int or not 1 <= selected_workers <= requested:
            raise LearningError("Runner policy must choose a worker count within calibrated capacity.")
        routing = json.loads((artifacts_dir / "routing.json").read_text(encoding="utf-8"))
        if not isinstance(routing, dict):
            raise LearningError("routing.json must contain an object.")
        route_roles = {"planner", "worker", "critic"}
        if set(routing) - route_roles:
            raise LearningError("routing.json contains unsupported model roles.")
        selected_routes: dict[str, str] = {}
        for role in route_roles:
            route = routing.get(role, "requested-model")
            if route == "requested-model":
                route = default_route
            if not isinstance(route, str) or not route:
                raise LearningError(f"routing.json does not select a calibrated route for {role}.")
            if route_allowlist and route not in route_allowlist:
                raise LearningError(f"Pinned {role} route {route!r} is outside the run's calibrated model family.")
            selected_routes[role] = route

        artifact_family = "candidate" if artifacts_dir.parent.name.startswith("candidate-") else "baseline"
        invocation = root / f"{artifact_family}-{artifacts_dir.parent.name}-repeat-{repeat}-{uuid.uuid4().hex[:8]}"
        invocation.mkdir(mode=0o700)
        started = time.monotonic()
        case_results: list[dict[str, Any]] = []
        accepted_milestones = 0
        tool_calls = 0
        automatic_retries = 0
        interventions = 0
        check_completeness = True

        for case in cases:
            case_id = case.get("id")
            if not isinstance(case_id, str) or not _ID.fullmatch(case_id):
                raise LearningError("Replay evaluator received a malformed case id.")
            manifest = case.get("manifest")
            if not isinstance(manifest, dict):
                raise LearningError(f"Replay case {case_id} omitted its worker manifest.")
            # Revalidate the visible manifest at the evaluator boundary. Hidden checks
            # are extracted from a separate field and never copied into this object.
            hidden_checks = [_validate_check(row, f"Replay case {case_id} held-out check")
                             for row in case.get("held_out_checks", [])]
            run_root = invocation / case_id
            project_root = run_root / "seed"
            project_root.mkdir(parents=True, mode=0o700)
            for relative, content in case.get("seed_files", {}).items():
                target = project_root.joinpath(*PurePosixPath(_safe_relative(relative, "Seed path")).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")

            scheduler_manifest = json.loads(json.dumps(manifest))
            scheduler_manifest.pop("held_out_checks", None)
            scheduler_manifest["checks"] = [
                _validate_check(row, f"Replay case {case_id} worker-visible check")
                for row in scheduler_manifest.get("checks", [])
            ]
            scheduler_manifest["milestones"] = json.loads(json.dumps(scheduler_manifest["milestones"]))
            session_dir = run_root / "sessions"
            session_dir.mkdir()
            bridge = AgentBridge(worker_call, session_dir, config={
                "max_attempts": retries + 1,
                "worker_skill": "split-builds",
                "worker_instructions": worker_instructions,
                "worker_skill_content": skill_content,
                "routing": selected_routes,
            })
            scheduler = Scheduler(
                run_root / "scheduler",
                project_root,
                bridge,
                capacity_profile={**dict(capacity_profile), "selected_concurrency": selected_workers},
                max_retries=retries,
            )
            result = scheduler.run(goal=case["goal"], manifest=scheduler_manifest)
            snapshot = (run_root / "scheduler" / "snapshots" / result["accepted_snapshot"]).resolve(strict=True)
            visible_ids = [check["id"] for check in scheduler_manifest["checks"]]
            results_by_id: dict[str, bool] = {}
            for milestone in scheduler_manifest["milestones"]:
                state = result["milestones"][milestone["id"]]
                if state.get("status") in {"accepted", "already_satisfied", "baseline"}:
                    accepted_milestones += 1
            for check in scheduler_manifest["checks"]:
                observed = scheduler._run_check(check, snapshot)
                results_by_id[check["id"]] = observed.get("passed") is True
                check_completeness = (
                    check_completeness
                    and type(observed.get("passed")) is bool
                    and observed.get("execution_error") is not True
                )
            # This code path is outside AgentBridge and executes only after all model
            # sessions finish. Held-out commands and files never enter a prompt.
            for check in hidden_checks:
                observed = scheduler._run_check(check, snapshot)
                results_by_id[check["id"]] = observed.get("passed") is True
                check_completeness = (
                    check_completeness
                    and type(observed.get("passed")) is bool
                    and observed.get("execution_error") is not True
                )
            case_results.append({"id": case_id, "checks": results_by_id})
            metrics = result.get("metrics", {})
            tool_calls += int(metrics.get("tool_calls", 0))
            automatic_retries += int(metrics.get("automatic_retries", 0))
            interventions += int(metrics.get("human_interventions", 0))

        return {
            "checks_complete": check_completeness,
            "accepted_milestones": accepted_milestones,
            "interventions": interventions,
            "wall_seconds": max(0.001, time.monotonic() - started),
            "tool_calls": tool_calls,
            "retries": automatic_retries,
            "case_results": case_results,
            "selected_workers": selected_workers,
            "retry_limit": retries,
            "evaluation_directory": str(invocation),
        }

    return evaluate
