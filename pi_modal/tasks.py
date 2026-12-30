"""Versioned, frozen coding-task catalog and offline qualification helpers.

Task manifests contain only public task data and the location/argv of a trusted
verifier. Public episodes are projected explicitly so verifier metadata never
crosses the agent boundary.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from typing import Any, Callable, Mapping, Sequence


_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\Z")
_SHA = re.compile(r"[a-fA-F0-9]{64}\Z")
_COMMIT = re.compile(r"[a-fA-F0-9]{40,64}\Z")
_SPLITS = {"train", "dev", "final"}
_DIFFICULTIES = {"bounded", "long"}
_TASK_KEYS = {
    "task_id", "repository", "family", "revision", "split", "difficulty",
    "prompt", "owned_paths", "public_check", "verifier", "provenance",
}
SNAPSHOT_IGNORED_DIRS = frozenset({
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".task-qualification",
})


def _safe_relative(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty relative path")
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"{label} must be a safe project-relative path: {value!r}")
    return path.as_posix()


def _canonical_hash(value: Mapping[str, Any]) -> str:
    body = {key: item for key, item in value.items() if key != "frozen_hash"}
    encoded = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def freeze_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy with its frozen content hash populated."""
    frozen = dict(manifest)
    frozen.pop("frozen_hash", None)
    frozen["frozen_hash"] = _canonical_hash(frozen)
    return frozen


def _argv(value: Any, label: str) -> list[str]:
    if not isinstance(value, list) or not value or any(not isinstance(arg, str) or not arg for arg in value):
        raise ValueError(f"{label} must be a nonempty argv array of nonempty strings")
    if any("\x00" in arg for arg in value):
        raise ValueError(f"{label} contains a NUL byte")
    return list(value)


def validate_manifest(
    manifest: Mapping[str, Any],
    *,
    repository_root: str | Path | None = None,
    agent_workspace: str | Path | None = None,
    manifest_path: str | Path | None = None,
    verifier_root: str | Path | None = None,
) -> dict[str, Any]:
    """Validate and normalize a v1 catalog; raise ``ValueError`` on any defect.

    Trusted verifier paths must be absolute and outside both the agent workspace
    and task repository. When roots are omitted, the manifest's parent is treated
    as the agent-visible workspace. Callers loading an external manifest can pass
    the exact workspace explicitly.
    """
    if not isinstance(manifest, Mapping) or set(manifest) != {"version", "frozen_hash", "tasks"}:
        raise ValueError("manifest must contain exactly version, frozen_hash, and tasks")
    if type(manifest.get("version")) is not int or manifest["version"] != 1:
        raise ValueError("manifest version must be integer 1")
    claimed_hash = manifest.get("frozen_hash")
    if not isinstance(claimed_hash, str) or not _SHA.fullmatch(claimed_hash):
        raise ValueError("manifest frozen_hash must be a SHA-256 hex digest")
    if _canonical_hash(manifest) != claimed_hash.lower():
        raise ValueError("manifest frozen_hash does not match canonical manifest content")
    rows = manifest.get("tasks")
    if not isinstance(rows, list) or not rows:
        raise ValueError("manifest tasks must be a nonempty array")

    base = Path(manifest_path).resolve().parent if manifest_path else Path.cwd().resolve()
    workspace = Path(agent_workspace).resolve() if agent_workspace is not None else base
    repo_root = Path(repository_root).resolve() if repository_root is not None else None
    normalized: list[dict[str, Any]] = []
    ids: set[str] = set()
    repository_splits: dict[str, str] = {}
    family_splits: dict[tuple[str, str], str] = {}
    for index, source in enumerate(rows):
        label = f"tasks[{index}]"
        if not isinstance(source, Mapping) or set(source) != _TASK_KEYS:
            raise ValueError(f"{label} must contain exactly the supported task fields")
        task = dict(source)
        task_id = task.get("task_id")
        if not isinstance(task_id, str) or not _ID.fullmatch(task_id):
            raise ValueError(f"{label}.task_id is invalid")
        if task_id in ids:
            raise ValueError(f"duplicate task_id: {task_id}")
        ids.add(task_id)
        for field in ("repository", "family"):
            value = task.get(field)
            if not isinstance(value, str) or not value.strip() or len(value) > 200:
                raise ValueError(f"{label}.{field} must be a nonempty string")
        revision = task.get("revision")
        if not isinstance(revision, Mapping) or len(revision) != 1:
            raise ValueError(f"{label}.revision must contain exactly commit or content_sha256")
        if "commit" in revision:
            if not isinstance(revision["commit"], str) or not _COMMIT.fullmatch(revision["commit"]):
                raise ValueError(f"{label}.revision.commit must be a full 40-64 character hex commit")
        elif "content_sha256" in revision:
            if not isinstance(revision["content_sha256"], str) or not _SHA.fullmatch(revision["content_sha256"]):
                raise ValueError(f"{label}.revision.content_sha256 must be a SHA-256 hex digest")
            if repo_root is not None and workspace_digest(repo_root) != revision["content_sha256"].lower():
                raise ValueError(f"{label}.revision content digest does not match repository_root")
        else:
            raise ValueError(f"{label}.revision must contain commit or content_sha256")
        split, difficulty = task.get("split"), task.get("difficulty")
        if split not in _SPLITS:
            raise ValueError(f"{label}.split must be train, dev, or final")
        if difficulty not in _DIFFICULTIES:
            raise ValueError(f"{label}.difficulty must be bounded or long")
        repository_prior = repository_splits.setdefault(task["repository"], split)
        if repository_prior != split:
            raise ValueError(f"repository leakage across splits: {task['repository']}")
        family_key = (task["repository"], task["family"])
        prior = family_splits.setdefault(family_key, split)
        if prior != split:
            raise ValueError(f"repository/family leakage across splits: {family_key[0]}:{family_key[1]}")
        prompt = task.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 20000:
            raise ValueError(f"{label}.prompt must be nonempty text up to 20000 characters")
        owned = task.get("owned_paths")
        if not isinstance(owned, list) or not owned:
            raise ValueError(f"{label}.owned_paths must be a nonempty array")
        owned_paths = [_safe_relative(path, f"{label}.owned_paths entry") for path in owned]
        if len(owned_paths) != len(set(owned_paths)):
            raise ValueError(f"{label}.owned_paths contains duplicates")
        public = task.get("public_check")
        if not isinstance(public, Mapping) or set(public) != {"argv"}:
            raise ValueError(f"{label}.public_check must contain exactly argv")
        public_argv = _argv(public.get("argv"), f"{label}.public_check.argv")
        verifier = task.get("verifier")
        if not isinstance(verifier, Mapping) or set(verifier) != {"argv", "path", "sha256"}:
            raise ValueError(f"{label}.verifier must contain exactly argv, path, and sha256")
        verifier_argv = _argv(verifier.get("argv"), f"{label}.verifier.argv")
        verifier_path_raw = verifier.get("path")
        if not isinstance(verifier_path_raw, str) or not verifier_path_raw.strip():
            raise ValueError(f"{label}.verifier.path must be a trusted verifier path")
        verifier_base = Path(verifier_root).resolve() if verifier_root is not None else base
        verifier_candidate = Path(verifier_path_raw)
        if not verifier_candidate.is_absolute():
            verifier_candidate = verifier_base / verifier_candidate
        verifier_path = verifier_candidate.resolve()
        verifier_hash = verifier.get("sha256")
        if not isinstance(verifier_hash, str) or not _SHA.fullmatch(verifier_hash):
            raise ValueError(f"{label}.verifier.sha256 must be a SHA-256 hex digest")
        if not any("{check_dir}" in arg for arg in verifier_argv):
            raise ValueError(f"{label}.verifier.argv must reference {{check_dir}} for isolated staging")
        if verifier_path.is_relative_to(workspace) or (repo_root and verifier_path.is_relative_to(repo_root)):
            raise ValueError(f"{label}.verifier.path must be stored outside the agent workspace and repository")
        # A public command may not name, interpolate, or reveal the private path.
        if any(verifier_path_raw in arg or str(verifier_path) in arg or "{verifier}" in arg.lower()
               for arg in public_argv):
            raise ValueError(f"{label}.public_check leaks private verifier location")
        if verifier_path.name in prompt:
            raise ValueError(f"{label}.prompt leaks private verifier filename")
        if any(verifier_path.name in arg for arg in public_argv):
            raise ValueError(f"{label}.public_check leaks private verifier filename")
        provenance = task.get("provenance")
        if not isinstance(provenance, Mapping) or set(provenance) != {"source", "authored_by", "created_at"}:
            raise ValueError(f"{label}.provenance must contain source, authored_by, and created_at")
        if any(not isinstance(value, str) or not value.strip() for value in provenance.values()):
            raise ValueError(f"{label}.provenance values must be nonempty strings")
        task["revision"] = dict(revision)
        task["owned_paths"] = owned_paths
        task["public_check"] = {"argv": public_argv}
        # Preserve the manifest's portable path form so its frozen hash remains
        # valid after validation. Call resolved_verifier_path for execution.
        task["verifier"] = {"argv": verifier_argv, "path": verifier_path_raw, "sha256": verifier_hash.lower()}
        task["provenance"] = dict(provenance)
        normalized.append(task)
    return {"version": 1, "frozen_hash": claimed_hash.lower(), "tasks": normalized}


def load_manifest(
    path: str | Path,
    *,
    repository_root: str | Path | None = None,
    agent_workspace: str | Path | None = None,
    verifier_root: str | Path | None = None,
) -> dict[str, Any]:
    """Strictly parse JSON and bind relative verifier paths to a trusted root.

    The default trusted root is the manifest directory. For portable catalogs,
    callers can mount a separate private verifier directory and pass it here.
    """
    manifest_path = Path(path).expanduser().resolve(strict=True)
    try:
        parsed = json.loads(manifest_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    except (OSError, json.JSONDecodeError, UnicodeError, ValueError) as error:
        raise ValueError(f"cannot load task manifest: {error}") from error
    return validate_manifest(parsed, manifest_path=manifest_path,
                             repository_root=repository_root, agent_workspace=agent_workspace,
                             verifier_root=verifier_root)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def get_task(manifest: Mapping[str, Any], task_id: str) -> dict[str, Any]:
    """Find one task by its stable catalog ID."""
    for task in manifest.get("tasks", []):
        if task.get("task_id") == task_id:
            return dict(task)
    raise KeyError(task_id)


def public_episode(task: Mapping[str, Any]) -> dict[str, Any]:
    """Project a task to the exact agent-visible episode shape."""
    return {
        "task_id": task["task_id"],
        "prompt": task["prompt"],
        "owned_paths": list(task["owned_paths"]),
        "public_check": list(task["public_check"]["argv"]),
    }


def _balanced_pick(rows: Sequence[Mapping[str, Any]], count: int, long_fraction: float) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    ordered = sorted(rows, key=lambda row: row["task_id"])
    long_target = min(sum(row["difficulty"] == "long" for row in ordered), int(round(count * long_fraction)))
    bounded_target = min(sum(row["difficulty"] == "bounded" for row in ordered), count - long_target)
    selected = [row for row in ordered if row["difficulty"] == "long"][:long_target]
    selected += [row for row in ordered if row["difficulty"] == "bounded"][:bounded_target]
    chosen = {row["task_id"] for row in selected}
    selected += [row for row in ordered if row["task_id"] not in chosen][: count - len(selected)]
    return [dict(row) for row in sorted(selected, key=lambda row: row["task_id"])]


def select_sources(
    manifest_or_tasks: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    max_tasks: int = 200,
    initial: int = 120,
    reserve: int = 80,
    long_fraction: float = 0.2,
) -> dict[str, Any]:
    """Select only supplied task rows, capped and divided into initial/reserve pools.

    The default is 120 initial plus 80 reserve, with an 80/20 bounded/long target
    in each pool when the input has enough rows. No tasks are synthesized.
    """
    if type(max_tasks) is not int or type(initial) is not int or type(reserve) is not int:
        raise ValueError("task limits must be integers")
    if max_tasks < 1 or initial < 0 or reserve < 0 or initial + reserve > max_tasks:
        raise ValueError("task limits must satisfy 0 <= initial + reserve <= max_tasks")
    if not isinstance(long_fraction, (int, float)) or not 0 <= long_fraction <= 1:
        raise ValueError("long_fraction must be between 0 and 1")
    rows = manifest_or_tasks.get("tasks", []) if isinstance(manifest_or_tasks, Mapping) else manifest_or_tasks
    if not isinstance(rows, Sequence):
        raise ValueError("tasks must be a sequence")
    unique: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping) or not isinstance(row.get("task_id"), str):
            raise ValueError("source tasks must have a task_id")
        if row["task_id"] in unique:
            raise ValueError(f"duplicate source task_id: {row['task_id']}")
        if row.get("difficulty") not in _DIFFICULTIES:
            raise ValueError(f"invalid source task difficulty for {row['task_id']}")
        unique[row["task_id"]] = row
    all_rows = [unique[key] for key in sorted(unique)]
    ordered = _balanced_pick(all_rows, min(max_tasks, len(all_rows)), float(long_fraction))
    initial_rows = _balanced_pick(ordered, min(initial, len(ordered)), float(long_fraction))
    initial_ids = {row["task_id"] for row in initial_rows}
    remaining = [row for row in ordered if row["task_id"] not in initial_ids]
    reserve_rows = _balanced_pick(remaining, min(reserve, len(remaining)), float(long_fraction))
    selected = initial_rows + reserve_rows
    return {"initial": [row["task_id"] for row in initial_rows],
            "reserve": [row["task_id"] for row in reserve_rows],
            "selected": selected, "requested_cap": max_tasks,
            "available": len(unique), "selected_count": len(selected)}


def _runner_passed(result: Any) -> bool:
    if isinstance(result, bool):
        return result
    if isinstance(result, Mapping) and type(result.get("passed")) is bool:
        return result["passed"]
    raise ValueError("check runner must return bool or a mapping with boolean 'passed'")


def _digest_tree(root: Path) -> str:
    digest = hashlib.sha256()
    for current, directories, files in os.walk(root, followlinks=False):
        if any((Path(current) / name).is_symlink() for name in directories):
            raise ValueError(f"workspace contains symlink directory under {Path(current).relative_to(root)}")
        directories[:] = sorted(name for name in directories if name not in SNAPSHOT_IGNORED_DIRS)
        for name in sorted(files):
            path = Path(current) / name
            if path.is_symlink():
                raise ValueError(f"qualification input contains symlink: {path.relative_to(root)}")
            relative = path.relative_to(root).as_posix()
            digest.update(relative.encode("utf-8") + b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()


def workspace_digest(workspace: str | Path) -> str:
    """Hash a workspace's tracked-like content deterministically for content pins."""
    root = Path(workspace).resolve(strict=True)
    return _digest_tree(root)


def resolved_verifier_path(task: Mapping[str, Any], *, verifier_root: str | Path | None = None) -> Path:
    """Resolve a catalog verifier path using its separately mounted trusted root."""
    verifier = task.get("verifier")
    if not isinstance(verifier, Mapping) or not isinstance(verifier.get("path"), str):
        raise ValueError("task has no trusted verifier path")
    candidate = Path(verifier["path"])
    if not candidate.is_absolute():
        if verifier_root is None:
            raise ValueError("relative trusted verifier path requires verifier_root")
        candidate = Path(verifier_root) / candidate
    return candidate.resolve(strict=True)


def verify_verifier(task: Mapping[str, Any], *, verifier_root: str | Path | None = None) -> str:
    """Verify and return the pinned trusted verifier source path before staging it."""
    verifier = task.get("verifier")
    if not isinstance(verifier, Mapping):
        raise ValueError("task has no trusted verifier metadata")
    path = resolved_verifier_path(task, verifier_root=verifier_root)
    if not path.is_file():
        raise ValueError("trusted verifier path is not a file")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != verifier.get("sha256"):
        raise ValueError(f"trusted verifier hash mismatch for task {task.get('task_id')}")
    return str(path)


def qualify_task(
    task: Mapping[str, Any],
    *,
    workspace: str | Path,
    runner: Callable[[Sequence[str], Path], Any],
    reference_apply: Callable[[Path, Mapping[str, Any]], Any],
    negative_apply: Callable[[Path, Mapping[str, Any]], Any],
    replay_count: int = 2,
    verifier_root: str | Path | None = None,
) -> dict[str, Any]:
    """Run offline starter/reference/negative/replay qualification with an injected runner.

    Each phase starts from a fresh copy under ``workspace/.task-qualification``;
    callers decide what reference and intentionally faulty edits to apply. This
    helper never invokes a model or copies project files outside that workspace.
    """
    root = Path(workspace).resolve(strict=True)
    if type(replay_count) is not int or not 2 <= replay_count <= 5:
        raise ValueError("replay_count must be between 2 and 5")
    verify_verifier(task, verifier_root=verifier_root)
    owned = task.get("owned_paths")
    if not isinstance(owned, list) or not owned:
        raise ValueError("task needs owned_paths before qualification")
    for path in owned:
        _safe_relative(path, "owned path")
    base_digest = _digest_tree(root)
    artifact_root = root / ".task-qualification"
    artifact_root.mkdir(exist_ok=True)

    def stage(name: str) -> Path:
        target = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=artifact_root)) / "project"
        shutil.copytree(root, target, ignore=shutil.ignore_patterns(*SNAPSHOT_IGNORED_DIRS))
        return target

    public_argv = task["public_check"]["argv"]
    verifier_argv = task["verifier"]["argv"]
    starter = _runner_passed(runner(public_argv, stage("starter")))
    reference_stage = stage("reference")
    reference_apply(reference_stage, task)
    reference_public = _runner_passed(runner(public_argv, reference_stage))
    reference_private = _runner_passed(runner(verifier_argv, reference_stage))
    negative_stage = stage("negative")
    negative_apply(negative_stage, task)
    negative_public = _runner_passed(runner(public_argv, negative_stage))
    negative_private = _runner_passed(runner(verifier_argv, negative_stage))
    replay_passes: list[bool] = []
    replay_digests: list[str] = []
    for index in range(replay_count):
        replay_stage = stage(f"replay-{index + 1}")
        reference_apply(replay_stage, task)
        replay_digests.append(_digest_tree(replay_stage))
        replay_passes.append(_runner_passed(runner(verifier_argv, replay_stage)))
    phases = {
        "starter_fails": not starter,
        "reference_public_succeeds": reference_public,
        "reference_verifier_succeeds": reference_private,
        "negative_public_fails": not negative_public,
        "negative_verifier_fails": not negative_private,
        "replay_passes": all(replay_passes),
        "replay_deterministic": len(set(replay_digests)) == 1 and len(set(replay_passes)) == 1,
    }
    return {
        "version": 1,
        "task_id": task["task_id"],
        "qualified": all(phases.values()),
        "phases": phases,
        "replay_count": replay_count,
        "replay_reference_sha256": replay_digests[0] if replay_digests else None,
        "starter_tree_sha256": base_digest,
    }
