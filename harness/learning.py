# mac-agent-harness/harness/learning.py
"""Replay-verified, versioned strategy and skill updates for the local harness."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


ALLOWED_ARTIFACTS = frozenset(
    {
        "runner_policy.py",
        "retry_policy.json",
        "routing.json",
        "worker_instructions.md",
        "skills/split-builds/SKILL.md",
    }
)
MAX_ARTIFACT_BYTES = 64 * 1024
MAX_PROPOSAL_BYTES = 96 * 1024
MAX_AST_NODES = 256
MAX_AST_DEPTH = 24

_HISTORY_FIELDS = (
    "milestone",
    "model",
    "accepted",
    "checks",
    "agent_seconds",
    "verify_seconds",
    "tool_calls",
    "tool_errors",
    "retries",
    "interventions",
    "failure_class",
)
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class LearningError(ValueError):
    """Invalid learning artifact, replay report, or pinned version."""


def _paths(state_dir: Path) -> tuple[Path, Path, Path, Path]:
    root = Path(state_dir).expanduser().resolve()
    learning = root / "learning"
    return learning, learning / "versions", learning / "candidates", root / "runs"


def _atomic_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, value: Any) -> None:
    payload = json.dumps(value, sort_keys=True, indent=2).encode("utf-8") + b"\n"
    _atomic_bytes(path, payload)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise LearningError(f"Cannot read learning record {path.name}: {error}") from error
    if not isinstance(value, dict):
        raise LearningError(f"Learning record {path.name} must be an object.")
    return value


def _artifact_path(root: Path, relative: str) -> Path:
    if relative not in ALLOWED_ARTIFACTS:
        raise LearningError(f"Artifact path is not eligible for promotion: {relative!r}.")
    base = root.resolve()
    target = base / relative
    if not target.resolve().is_relative_to(base):
        raise LearningError("Artifact path escapes its version directory.")
    current = base
    for part in Path(relative).parts:
        current = current / part
        if current.is_symlink():
            raise LearningError("Symlink artifacts are not allowed.")
    return target


def _directory_hash(artifacts_dir: Path) -> str:
    artifacts_dir = artifacts_dir.resolve()
    if not artifacts_dir.is_dir():
        raise LearningError("Artifact directory is missing.")
    actual: set[str] = set()
    for directory, subdirectories, filenames in os.walk(artifacts_dir, followlinks=False):
        directory_path = Path(directory)
        for name in subdirectories:
            child = directory_path / name
            if child.is_symlink():
                raise LearningError("Symlink artifact directories are not allowed.")
        for name in filenames:
            child = directory_path / name
            if child.is_symlink():
                raise LearningError("Symlink artifacts are not allowed.")
            relative = child.relative_to(artifacts_dir).as_posix()
            if relative not in ALLOWED_ARTIFACTS:
                raise LearningError(f"Unexpected artifact file: {relative}.")
            actual.add(relative)
    digest = hashlib.sha256()
    for name in sorted(actual):
        path = _artifact_path(artifacts_dir, name)
        content = path.read_bytes()
        if len(content) > MAX_ARTIFACT_BYTES:
            raise LearningError(f"Artifact is too large: {name}.")
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(content).digest())
    return digest.hexdigest()


def _manifest(version_dir: Path) -> dict[str, Any]:
    manifest = _read_json(version_dir / "manifest.json")
    if manifest.get("version_id") != version_dir.name:
        raise LearningError(f"Version manifest does not match its directory: {version_dir.name}.")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise LearningError(f"Version {version_dir.name} has no artifact hashes.")
    if any(name not in ALLOWED_ARTIFACTS for name in artifacts):
        raise LearningError(f"Version {version_dir.name} contains an unapproved artifact path.")
    if set(artifacts) != _artifact_inventory(version_dir / "artifacts"):
        raise LearningError(f"Version {version_dir.name} artifact manifest is incomplete.")
    for relative, expected in artifacts.items():
        path = _artifact_path(version_dir / "artifacts", relative)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise LearningError(f"Version artifact failed its hash check: {relative}.")
    return manifest


def _artifact_inventory(artifacts_dir: Path) -> set[str]:
    artifacts_dir = artifacts_dir.resolve()
    if not artifacts_dir.is_dir():
        raise LearningError("Artifact directory is missing.")
    found: set[str] = set()
    for directory, subdirectories, filenames in os.walk(artifacts_dir, followlinks=False):
        directory_path = Path(directory)
        for name in subdirectories:
            if (directory_path / name).is_symlink():
                raise LearningError("Symlink artifact directories are not allowed.")
        for name in filenames:
            child = directory_path / name
            if child.is_symlink():
                raise LearningError("Symlink artifacts are not allowed.")
            relative = child.relative_to(artifacts_dir).as_posix()
            if relative not in ALLOWED_ARTIFACTS:
                raise LearningError(f"Unexpected artifact file: {relative}.")
            found.add(relative)
    return found


def initialize(state_dir: Path, defaults: Mapping[str, str | bytes]) -> str:
    """Create the first version from trusted shipped defaults; idempotent."""
    learning, versions, candidates, runs = _paths(state_dir)
    versions.mkdir(parents=True, exist_ok=True)
    candidates.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    active_file = learning / "active.json"
    if active_file.exists():
        return active_version(state_dir)

    if not defaults:
        raise LearningError("At least one shipped default artifact is required.")
    version_dir = versions / "v0001"
    temporary = versions / f".v0001-{uuid.uuid4().hex}.tmp"
    artifact_root = temporary / "artifacts"
    artifact_root.mkdir(parents=True)
    hashes: dict[str, str] = {}
    for relative, source in defaults.items():
        target = _artifact_path(artifact_root, relative)
        content = source.encode("utf-8") if isinstance(source, str) else bytes(source)
        if len(content) > MAX_ARTIFACT_BYTES:
            raise LearningError(f"Artifact is too large: {relative}.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        hashes[relative] = hashlib.sha256(content).hexdigest()

    manifest = {
        "version_id": "v0001",
        "parent_version": None,
        "created_at": time.time(),
        "provenance": "trusted-shipped-defaults",
        "artifacts": hashes,
    }
    _atomic_json(temporary / "manifest.json", manifest)
    os.replace(temporary, version_dir)
    _atomic_json(
        active_file,
        {
            "version_id": "v0001",
            "manifest_hash": hashlib.sha256(
                (version_dir / "manifest.json").read_bytes()
            ).hexdigest(),
        },
    )
    return "v0001"


def shipped_defaults(source_root: Path) -> dict[str, str]:
    """Build the trusted initial strategy from harness defaults and its bundled skill."""
    skill_path = Path(source_root).resolve() / ".opencode/skills/split-builds/SKILL.md"
    try:
        skill = skill_path.read_text(encoding="utf-8")
    except OSError as error:
        raise LearningError(f"Cannot read the shipped split-builds skill: {error}") from error
    return {
        "runner_policy.py": (
            "def decide(task, capacity):\n"
            "    workers = min(task['requested_workers'], capacity['selected_workers'])\n"
            "    if task['estimated_input'] > capacity['input_budget']:\n"
            "        workers = 1\n"
            "    return {'workers': workers}\n"
        ),
        "retry_policy.json": json.dumps({"max_retries": 2}, sort_keys=True),
        "routing.json": json.dumps({"planner": "requested-model", "worker": "requested-model"}, sort_keys=True),
        "worker_instructions.md": (
            "Complete one bounded milestone at a time. Keep edits within the owned paths. "
            "Run the named check and leave the workspace in a resumable state."
        ),
        "skills/split-builds/SKILL.md": skill,
    }


def active_version(state_dir: Path) -> str:
    """Return the active version after validating its manifest and artifact hashes."""
    learning, versions, _, _ = _paths(state_dir)
    active = _read_json(learning / "active.json")
    version_id = active.get("version_id")
    if not isinstance(version_id, str) or not re.fullmatch(r"v[0-9]{4,}", version_id):
        raise LearningError("Active version id is invalid.")
    version_dir = versions / version_id
    manifest_path = version_dir / "manifest.json"
    expected = active.get("manifest_hash")
    actual = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if actual != expected:
        raise LearningError("Active manifest hash does not match the active pointer.")
    _manifest(version_dir)
    return version_id


def load_artifacts(state_dir: Path, version_id: str | None = None) -> dict[str, str]:
    """Load artifacts only after verifying the active or explicitly pinned version."""
    learning, versions, _, _ = _paths(state_dir)
    if version_id is None:
        version_id = active_version(state_dir)
    elif not re.fullmatch(r"v[0-9]{4,}", version_id):
        raise LearningError("Version id is invalid.")
    version_dir = versions / version_id
    manifest = _manifest(version_dir)
    manifest_path = version_dir / "manifest.json"
    if version_id == _read_json(learning / "active.json").get("version_id"):
        expected = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if expected != _read_json(learning / "active.json").get("manifest_hash"):
            raise LearningError("Active manifest hash does not match the active pointer.")
    return {
        name: _artifact_path(version_dir / "artifacts", name).read_text(encoding="utf-8")
        for name in manifest["artifacts"]
    }


def load_run_artifacts(state_dir: Path, run_id: str) -> dict[str, str]:
    """Load the immutable strategy pinned to a run, validating its saved manifest hash."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", run_id):
        raise LearningError("Invalid run id.")
    _, versions, _, runs = _paths(state_dir)
    pin = _read_json(runs / run_id / "version.json")
    version_id = pin.get("version_id")
    if not isinstance(version_id, str) or not re.fullmatch(r"v[0-9]{4,}", version_id):
        raise LearningError("Run pin has no valid version id.")
    version_dir = versions / version_id
    manifest_path = version_dir / "manifest.json"
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != pin.get("manifest_hash"):
        raise LearningError("Pinned version changed since this run started.")
    return load_artifacts(state_dir, version_id)


def pin_run(state_dir: Path, run_id: str) -> str:
    """Pin a new run to the active version, or return its existing pin on resume."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", run_id):
        raise LearningError("Invalid run id.")
    learning, versions, _, runs = _paths(state_dir)
    pin_path = runs / run_id / "version.json"
    if pin_path.exists():
        pin = _read_json(pin_path)
        version_id = pin.get("version_id")
        if not isinstance(version_id, str) or not re.fullmatch(r"v[0-9]{4,}", version_id):
            raise LearningError("Run pin has no version id.")
        manifest_path = versions / version_id / "manifest.json"
        actual = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if actual != pin.get("manifest_hash"):
            raise LearningError("Pinned version changed since this run started.")
        _manifest(versions / version_id)
        return version_id

    version_id = active_version(state_dir)
    manifest_path = versions / version_id / "manifest.json"
    _atomic_json(
        pin_path,
        {
            "version_id": version_id,
            "manifest_hash": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        },
    )
    return version_id


def _safe_history(history: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Keep only bounded, non-secret outcome fields before asking an agent to learn."""
    safe: list[dict[str, Any]] = []
    for row in history[-100:]:
        item = {key: row[key] for key in _HISTORY_FIELDS if key in row}
        serialized = json.dumps(item, sort_keys=True, default=str)
        if len(serialized) > 3000:
            item = {"summary": serialized[:3000]}
        safe.append(item)
    return safe


def propose_change(
    proposer: Callable[[str], str | Mapping[str, Any]],
    history: Sequence[Mapping[str, Any]],
    current_artifacts: Mapping[str, str],
) -> dict[str, str]:
    """Ask a proposer for one complete eligible artifact; model output is data only."""
    available = {
        name: content[:MAX_ARTIFACT_BYTES]
        for name, content in current_artifacts.items()
        if name in ALLOWED_ARTIFACTS
    }
    prompt = json.dumps(
        {
            "task": (
                "Propose one small strategy or skill improvement based on the verified "
                "outcomes. Return JSON with path, content, and rationale. The content "
                "must replace exactly one eligible artifact. Do not propose changes to "
                "tests, evaluators, state, or core runner modules."
            ),
            "history": _safe_history(history),
            "eligible_artifacts": available,
            "allowed_paths": sorted(ALLOWED_ARTIFACTS),
        },
        sort_keys=True,
    )
    response = proposer(prompt)
    if isinstance(response, str):
        try:
            proposal = json.loads(response)
        except ValueError as error:
            raise LearningError("The learning agent did not return valid JSON.") from error
    else:
        proposal = dict(response)

    path = proposal.get("path")
    content = proposal.get("content")
    rationale = proposal.get("rationale")
    if not isinstance(path, str) or path not in ALLOWED_ARTIFACTS:
        raise LearningError("The proposed artifact path is not allowlisted.")
    if not isinstance(content, str) or len(content.encode("utf-8")) > MAX_ARTIFACT_BYTES:
        raise LearningError("Proposed artifact content is missing or too large.")
    if not isinstance(rationale, str) or len(rationale) > 2000:
        raise LearningError("A concise proposal rationale is required.")
    if path.endswith(".json"):
        try:
            json.loads(content)
        except ValueError as error:
            raise LearningError(f"Proposed {path} must contain valid JSON.") from error
    if path == "runner_policy.py":
        validate_policy(content)
    return {"path": path, "content": content, "rationale": rationale}


def stage_candidate(
    state_dir: Path,
    proposal: Mapping[str, str],
    baseline_version: str | None = None,
) -> Path:
    """Copy an active version into an isolated candidate and replace one artifact."""
    learning, versions, candidates, _ = _paths(state_dir)
    baseline_version = baseline_version or active_version(state_dir)
    if baseline_version != active_version(state_dir):
        raise LearningError("Candidates must start from the current active version.")
    base_dir = versions / baseline_version
    base_manifest = _manifest(base_dir)
    path = proposal.get("path")
    content = proposal.get("content")
    if not isinstance(path, str) or path not in ALLOWED_ARTIFACTS:
        raise LearningError("Candidate path is not allowlisted.")
    if not isinstance(content, str) or len(content.encode("utf-8")) > MAX_ARTIFACT_BYTES:
        raise LearningError("Candidate content is invalid or too large.")

    candidate_id = f"candidate-{uuid.uuid4().hex}"
    candidate_dir = candidates / candidate_id
    artifacts_dir = candidate_dir / "artifacts"
    for relative in base_manifest["artifacts"]:
        source = _artifact_path(base_dir / "artifacts", relative)
        target = _artifact_path(artifacts_dir, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    target = _artifact_path(artifacts_dir, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    hashes = {
        relative: hashlib.sha256(_artifact_path(artifacts_dir, relative).read_bytes()).hexdigest()
        for relative in base_manifest["artifacts"]
    }
    if path not in hashes:
        hashes[path] = hashlib.sha256(target.read_bytes()).hexdigest()
    manifest = {
        "version_id": candidate_id,
        "parent_version": baseline_version,
        "provenance": "unverified-candidate",
        "created_at": time.time(),
        "rationale": str(proposal.get("rationale", ""))[:2000],
        "artifacts": hashes,
    }
    _atomic_json(candidate_dir / "manifest.json", manifest)
    return candidate_dir


def evaluate_candidate(
    state_dir: Path,
    candidate_dir: Path,
    frozen_cases: Sequence[Mapping[str, Any]],
    held_out_cases: Sequence[Mapping[str, Any]],
    evaluator: Callable[[Path, Sequence[Mapping[str, Any]], int], Mapping[str, Any]],
    repeats: int = 2,
) -> dict[str, Any]:
    """Run paired baseline/candidate replays through a trusted external evaluator."""
    if repeats < 2 or repeats > 5:
        raise LearningError("Use 2 to 5 paired replays to establish repeatability.")
    learning, versions, candidates, _ = _paths(state_dir)
    candidate_dir = candidate_dir.resolve()
    if not candidate_dir.is_relative_to(candidates.resolve()):
        raise LearningError("Candidate replay directory is outside the learning store.")
    candidate_manifest = _manifest(candidate_dir)
    parent = candidate_manifest.get("parent_version")
    if parent != active_version(state_dir):
        raise LearningError("Candidate is stale relative to the active version.")
    _manifest(candidate_dir)
    baseline_dir = versions / parent
    baseline_hash = _directory_hash(baseline_dir / "artifacts")
    candidate_hash = _directory_hash(candidate_dir / "artifacts")
    all_cases = tuple(frozen_cases) + tuple(held_out_cases)
    if not frozen_cases or not held_out_cases:
        raise LearningError("Both frozen and held-out replay cases are required.")
    case_ids = [case.get("id") for case in all_cases]
    if any(not isinstance(case_id, str) or not case_id for case_id in case_ids):
        raise LearningError("Every frozen and held-out case needs a nonempty string id.")
    if len(case_ids) != len(set(case_ids)):
        raise LearningError("Replay case ids must be unique.")

    paired: list[dict[str, Any]] = []
    for repeat in range(repeats):
        baseline = dict(evaluator(baseline_dir / "artifacts", all_cases, repeat))
        candidate = dict(evaluator(candidate_dir / "artifacts", all_cases, repeat))
        _validate_replay_result(baseline, case_ids, "baseline")
        _validate_replay_result(candidate, case_ids, "candidate")
        paired.append({"baseline": baseline, "candidate": candidate})

    def improvement(pair: Mapping[str, Any]) -> bool:
        baseline = pair["baseline"]
        candidate = pair["candidate"]
        if candidate.get("interventions", math.inf) > baseline.get("interventions", -1):
            return False
        if candidate.get("accepted_milestones", 0) > baseline.get("accepted_milestones", 0):
            return True
        if candidate.get("accepted_milestones", 0) < baseline.get("accepted_milestones", 0):
            return False
        if candidate.get("interventions", math.inf) < baseline.get("interventions", math.inf):
            return True
        baseline_time = baseline.get("wall_seconds")
        candidate_time = candidate.get("wall_seconds")
        return (
            isinstance(baseline_time, (int, float))
            and isinstance(candidate_time, (int, float))
            and baseline_time > 0
            and candidate_time <= baseline_time * 0.95
        )

    regressions: list[str] = []
    gains: list[bool] = []
    for index, pair in enumerate(paired):
        old = pair["baseline"]
        new = pair["candidate"]
        old_cases = {row["id"]: row["checks"] for row in old["case_results"]}
        new_cases = {row["id"]: row["checks"] for row in new["case_results"]}
        for case_id in case_ids:
            old_checks = old_cases[case_id]
            new_checks = new_cases[case_id]
            lost = {name for name, passed in old_checks.items() if passed is True and new_checks.get(name) is not True}
            if lost:
                regressions.append(f"replay {index}, {case_id}: lost checks {sorted(lost)}")
        gains.append(improvement(pair))

    report = {
        "parent_version": parent,
        "baseline_hash": baseline_hash,
        "candidate_hash": candidate_hash,
        "frozen_case_ids": [str(case.get("id", "")) for case in frozen_cases],
        "held_out_case_ids": [str(case.get("id", "")) for case in held_out_cases],
        "repeats": repeats,
        "paired_results": paired,
        "regressions": regressions,
        "reproducible_gain": bool(gains) and all(gains),
        "decision": "accept" if not regressions and all(gains) else "reject",
        "created_at": time.time(),
    }
    report["report_hash"] = hashlib.sha256(
        json.dumps(report, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    _atomic_json(candidate_dir / "replay-report.json", report)
    return report


def _validate_replay_result(
    result: Mapping[str, Any], expected_case_ids: Sequence[str], label: str
) -> None:
    if result.get("checks_complete") is not True:
        raise LearningError(f"{label} replay did not complete every trusted check.")
    case_results = result.get("case_results")
    if not isinstance(case_results, list):
        raise LearningError(f"{label} replay omitted per-case check evidence.")
    actual_ids: list[str] = []
    for row in case_results:
        if not isinstance(row, Mapping) or not isinstance(row.get("checks"), Mapping):
            raise LearningError(f"{label} replay contains malformed per-case evidence.")
        case_id = row.get("id")
        if not isinstance(case_id, str):
            raise LearningError(f"{label} replay contains a case without an id.")
        actual_ids.append(case_id)
        if any(type(passed) is not bool for passed in row["checks"].values()):
            raise LearningError(f"{label} replay check values must be booleans.")
    if actual_ids != list(expected_case_ids):
        raise LearningError(f"{label} replay cases differ from the fixed evaluator input.")
    metrics = ("accepted_milestones", "interventions", "wall_seconds", "tool_calls", "retries")
    for metric in metrics:
        value = result.get(metric)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise LearningError(f"{label} replay omitted a valid {metric} metric.")
        if metric != "wall_seconds" and type(value) is not int:
            raise LearningError(f"{label} replay {metric} must be a nonnegative integer.")


def promote_candidate(
    state_dir: Path,
    candidate_dir: Path,
    report: Mapping[str, Any],
) -> str:
    """Promote only a fresh candidate with a replay report bound to its hashes."""
    learning, versions, candidates, _ = _paths(state_dir)
    candidate_dir = candidate_dir.resolve()
    if not candidate_dir.is_relative_to(candidates.resolve()):
        raise LearningError("Candidate directory is outside the learning store.")
    stored_report = _read_json(candidate_dir / "replay-report.json")
    provided = dict(report)
    expected_hash = provided.pop("report_hash", None)
    actual_hash = hashlib.sha256(
        json.dumps(provided, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    if expected_hash != actual_hash or stored_report.get("report_hash") != expected_hash:
        raise LearningError("Replay report hash is invalid.")
    if report.get("decision") != "accept" or report.get("reproducible_gain") is not True:
        raise LearningError("Candidate has not demonstrated a reproducible gain.")
    parent = report.get("parent_version")
    if parent != active_version(state_dir):
        raise LearningError("Candidate parent is no longer the active version.")

    candidate_manifest = _manifest(candidate_dir)
    if _directory_hash(candidate_dir / "artifacts") != report.get("candidate_hash"):
        raise LearningError("Candidate artifacts changed after replay.")
    if _directory_hash(versions / parent / "artifacts") != report.get("baseline_hash"):
        raise LearningError("Baseline artifacts changed after replay.")

    version_ids = [
        int(path.name[1:])
        for path in versions.iterdir()
        if path.is_dir() and re.fullmatch(r"v[0-9]{4,}", path.name)
    ]
    version_id = f"v{max(version_ids, default=0) + 1:04d}"
    temporary = versions / f".{version_id}-{uuid.uuid4().hex}.tmp"
    shutil.copytree(candidate_dir / "artifacts", temporary / "artifacts")
    hashes = {
        name: hashlib.sha256(_artifact_path(temporary / "artifacts", name).read_bytes()).hexdigest()
        for name in candidate_manifest["artifacts"]
    }
    manifest = {
        "version_id": version_id,
        "parent_version": parent,
        "created_at": time.time(),
        "provenance": "replay-verified-candidate",
        "proposal_rationale": candidate_manifest.get("rationale", ""),
        "replay_report_hash": expected_hash,
        "artifacts": hashes,
    }
    _atomic_json(temporary / "manifest.json", manifest)
    final_dir = versions / version_id
    os.replace(temporary, final_dir)
    _atomic_json(
        learning / "active.json",
        {
            "version_id": version_id,
            "manifest_hash": hashlib.sha256(
                (final_dir / "manifest.json").read_bytes()
            ).hexdigest(),
        },
    )
    return version_id


def rollback(state_dir: Path, version_id: str) -> str:
    """Move the active pointer to a previously verified immutable version."""
    learning, versions, _, _ = _paths(state_dir)
    if not re.fullmatch(r"v[0-9]{4,}", version_id):
        raise LearningError("Invalid rollback version id.")
    target = versions / version_id
    manifest = _manifest(target)
    if manifest.get("provenance") not in {
        "trusted-shipped-defaults",
        "replay-verified-candidate",
        "rollback",
    }:
        raise LearningError("Version is not a verified promotion target.")
    _atomic_json(
        learning / "active.json",
        {
            "version_id": version_id,
            "manifest_hash": hashlib.sha256((target / "manifest.json").read_bytes()).hexdigest(),
        },
    )
    return version_id


def validate_policy(source: str) -> ast.FunctionDef:
    """Validate the tiny runner-policy language before trusted interpretation."""
    if len(source.encode("utf-8")) > MAX_ARTIFACT_BYTES:
        raise LearningError("Runner policy exceeds the size limit.")
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as error:
        raise LearningError(f"Invalid runner policy syntax: {error}") from error
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise LearningError("Policy must contain one function named decide.")
    function = tree.body[0]
    if function.name != "decide":
        raise LearningError("Policy function must be named decide.")
    if function.decorator_list or function.returns is not None or function.type_comment:
        raise LearningError("Policy decorators and annotations are not supported.")
    if [arg.arg for arg in function.args.args] != ["task", "capacity"]:
        raise LearningError("Policy signature must be decide(task, capacity).")
    if function.args.defaults or function.args.kwonlyargs or function.args.vararg or function.args.kwarg:
        raise LearningError("Policy signature must use only task and capacity.")
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        raise LearningError("Runner policy is too complex.")
    if any(isinstance(node, (ast.Import, ast.ImportFrom, ast.While, ast.For, ast.AsyncFunctionDef)) for node in nodes):
        raise LearningError("Runner policy contains unsupported executable syntax.")
    allowed_nodes = (
        ast.Module, ast.FunctionDef, ast.arguments, ast.arg,
        ast.Assign, ast.If, ast.Return, ast.Expr, ast.Pass,
        ast.Name, ast.Load, ast.Store, ast.Constant, ast.Dict, ast.List, ast.Tuple,
        ast.Subscript, ast.Slice, ast.IfExp, ast.Compare, ast.Eq, ast.NotEq,
        ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
        ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.UAdd,
        ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
        ast.Call, ast.keyword,
    )
    if any(not isinstance(node, allowed_nodes) for node in nodes):
        raise LearningError("Runner policy uses syntax outside the allowlist.")
    if any(not _IDENTIFIER.fullmatch(node.id) for node in nodes if isinstance(node, ast.Name)):
        raise LearningError("Runner policy contains an invalid name.")

    def check_depth(node: ast.AST, depth: int = 0) -> None:
        if depth > MAX_AST_DEPTH:
            raise LearningError("Runner policy nesting is too deep.")
        for child in ast.iter_child_nodes(node):
            check_depth(child, depth + 1)

    check_depth(tree)
    for node in nodes:
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in {"min", "max"}:
                raise LearningError("Only min and max calls are allowed in runner policies.")
            if node.keywords or not 2 <= len(node.args) <= 8:
                raise LearningError("Keyword arguments are not allowed in runner policies.")
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                raise LearningError("Policy assignments must target one local name.")
            if node.targets[0].id in {"task", "capacity", "min", "max"}:
                raise LearningError("Policy cannot overwrite its inputs or builtins.")
    return function


def _bounded_value(value: Any, depth: int = 0, budget: list[int] | None = None) -> None:
    if budget is None:
        budget = [1024]
    budget[0] -= 1
    if budget[0] < 0 or depth > 12:
        raise LearningError("Runner policy data exceeds its size or nesting limit.")
    if value is None or type(value) is bool:
        return
    if type(value) is int:
        if abs(value) > 1_000_000_000:
            raise LearningError("Runner policy integers exceed the numeric limit.")
        return
    if type(value) is float:
        if not math.isfinite(value) or abs(value) > 1_000_000_000:
            raise LearningError("Runner policy numbers exceed the numeric limit.")
        return
    if isinstance(value, str):
        if len(value) > 4096:
            raise LearningError("Runner policy strings exceed the size limit.")
        return
    if isinstance(value, dict):
        if len(value) > 128 or any(not isinstance(key, str) or len(key) > 128 for key in value):
            raise LearningError("Runner policy mappings exceed the size limit.")
        for item in value.values():
            _bounded_value(item, depth + 1, budget)
        return
    if isinstance(value, (list, tuple)):
        if len(value) > 128:
            raise LearningError("Runner policy sequences exceed the size limit.")
        for item in value:
            _bounded_value(item, depth + 1, budget)
        return
    raise LearningError(f"Unsupported policy data type: {type(value).__name__}.")


def decide(source: str, task: Mapping[str, Any], capacity: Mapping[str, Any]) -> dict[str, Any]:
    """Interpret a validated policy using bounded Python primitives, never exec."""
    function = validate_policy(source)
    environment: dict[str, Any] = {"task": dict(task), "capacity": dict(capacity)}
    _bounded_value(environment)
    budget = [512]

    def evaluate(node: ast.AST, local: dict[str, Any]) -> Any:
        budget[0] -= 1
        if budget[0] < 0:
            raise LearningError("Runner policy exceeded its evaluation budget.")
        if isinstance(node, ast.Constant) and type(node.value) in (str, int, float, bool, type(None)):
            _bounded_value(node.value)
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in local:
                raise LearningError(f"Unknown policy variable: {node.id}")
            return local[node.id]
        if isinstance(node, (ast.List, ast.Tuple)):
            values = [evaluate(item, local) for item in node.elts]
            return values if isinstance(node, ast.List) else tuple(values)
        if isinstance(node, ast.Dict):
            return {evaluate(key, local): evaluate(value, local)
                    for key, value in zip(node.keys, node.values)}
        if isinstance(node, ast.Subscript):
            container = evaluate(node.value, local)
            key = evaluate(node.slice, local)
            if not isinstance(container, (dict, list, tuple)):
                raise LearningError("Runner policy subscripts require a bounded mapping or sequence.")
            try:
                return container[key]
            except (KeyError, IndexError, TypeError) as error:
                raise LearningError(f"Runner policy input is missing a requested value: {error}.") from error
        if isinstance(node, ast.IfExp):
            branch = node.body if evaluate(node.test, local) else node.orelse
            return evaluate(branch, local)
        if isinstance(node, ast.UnaryOp):
            value = evaluate(node.operand, local)
            if isinstance(node.op, ast.Not):
                return not value
            if isinstance(node.op, ast.USub):
                return -value
            if isinstance(node.op, ast.UAdd):
                return +value
        if isinstance(node, ast.BinOp):
            left, right = evaluate(node.left, local), evaluate(node.right, local)
            if type(left) not in (int, float) or type(right) not in (int, float):
                raise LearningError("Runner policy arithmetic accepts numbers only.")
            operations = {
                ast.Add: lambda: left + right,
                ast.Sub: lambda: left - right,
                ast.Mult: lambda: left * right,
                ast.Div: lambda: left / right,
                ast.FloorDiv: lambda: left // right,
                ast.Mod: lambda: left % right,
            }
            operation = operations.get(type(node.op))
            if operation is not None:
                try:
                    result = operation()
                except (ArithmeticError, OverflowError) as error:
                    raise LearningError(f"Runner policy arithmetic failed: {error}.") from error
                _bounded_value(result)
                return result
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                for item in node.values:
                    value = evaluate(item, local)
                    if not value:
                        return value
                return value
            for item in node.values:
                value = evaluate(item, local)
                if value:
                    return value
            return value
        if isinstance(node, ast.Compare):
            left = evaluate(node.left, local)
            comparisons = {
                ast.Eq: lambda a, b: a == b,
                ast.NotEq: lambda a, b: a != b,
                ast.Lt: lambda a, b: a < b,
                ast.LtE: lambda a, b: a <= b,
                ast.Gt: lambda a, b: a > b,
                ast.GtE: lambda a, b: a >= b,
                ast.In: lambda a, b: a in b,
                ast.NotIn: lambda a, b: a not in b,
            }
            for operator, comparator in zip(node.ops, node.comparators):
                right = evaluate(comparator, local)
                if not comparisons[type(operator)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.Call):
            values = [evaluate(argument, local) for argument in node.args]
            if any(type(value) not in (int, float) for value in values):
                raise LearningError("Runner policy min/max accepts numbers only.")
            return min(values) if node.func.id == "min" else max(values)
        raise LearningError(f"Unsupported runner policy expression: {type(node).__name__}")

    def execute(statements: Sequence[ast.stmt]) -> tuple[bool, Any]:
        for statement in statements:
            budget[0] -= 1
            if budget[0] < 0:
                raise LearningError("Runner policy exceeded its evaluation budget.")
            if isinstance(statement, ast.Assign):
                target = statement.targets[0]
                environment[target.id] = evaluate(statement.value, environment)
                _bounded_value(environment[target.id])
            elif isinstance(statement, ast.If):
                branch = statement.body if evaluate(statement.test, environment) else statement.orelse
                returned, value = execute(branch)
                if returned:
                    return returned, value
            elif isinstance(statement, ast.Return):
                result = evaluate(statement.value, environment) if statement.value else None
                if not isinstance(result, dict) or len(result) > 32:
                    raise LearningError("Policy must return a small decision object.")
                _bounded_value(result)
                try:
                    encoded = json.dumps(result, allow_nan=False)
                except (TypeError, ValueError) as error:
                    raise LearningError(f"Runner policy returned invalid data: {error}.") from error
                if len(encoded) > 4096:
                    raise LearningError("Runner policy output is too large.")
                return True, result
            elif not isinstance(statement, ast.Pass):
                raise LearningError(f"Unsupported policy statement: {type(statement).__name__}")
        return False, None

    returned, result = execute(function.body)
    if not returned:
        raise LearningError("Runner policy did not return a decision.")
    return result
