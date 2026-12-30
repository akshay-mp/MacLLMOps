# mac-agent-harness/harness/scheduler.py
from __future__ import annotations

import base64
import concurrent.futures
import contextlib
import fcntl
import fnmatch
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import threading
import time
import uuid
from typing import Any, Callable

from .check_runner import run_frozen_check


class SchedulerError(RuntimeError):
    pass


class StaleEdit(SchedulerError):
    pass


_IGNORED_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache"}
_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_REJECTED_DRAFT_MAX_FILES = 32
_REJECTED_DRAFT_MAX_BYTES = 1_000_000


def _copy_project(source: Path, destination: Path) -> None:
    """Copy a workspace without allowing symlinks to expose files outside it."""
    source = source.resolve()
    for current, directories, files in os.walk(source, followlinks=False):
        current_path = Path(current)
        directories[:] = [name for name in directories if name not in _IGNORED_DIRS]
        for name in directories + files:
            item = current_path / name
            if item.is_symlink():
                resolved = item.resolve(strict=True)
                if not resolved.is_relative_to(source):
                    raise SchedulerError(f"Project symlink escapes root: {item}")

    def ignore(_directory: str, names: list[str]) -> set[str]:
        return {name for name in names if name in _IGNORED_DIRS}

    shutil.copytree(source, destination, symlinks=False, ignore=ignore)


def _relative(path: str) -> str:
    candidate = PurePosixPath(path.replace("\\", "/"))
    if (
        candidate.is_absolute()
        or not candidate.parts
        or any(part in {"", ".", ".."} for part in candidate.parts)
    ):
        raise SchedulerError(f"Unsafe project path: {path!r}")
    return candidate.as_posix()


def _inside(root: Path, relative: str) -> Path:
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise SchedulerError(f"Path escapes workspace: {relative!r}")
    return resolved


def _tree_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if any(part in _IGNORED_DIRS for part in path.relative_to(root).parts):
            continue
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _manifest_hash(manifest: dict) -> str:
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)


class Scheduler:
    """Run fresh, bounded milestone sessions and checkpoint independently verified work.

    Expected adapter methods:

        plan(goal, project_root) -> manifest
        implement(milestone, capsule, failing_checks, attempt) -> result
        split(milestone, failing_checks) -> child milestones  # optional

    The adapter's `implement` result contains a status of "completed" or "failed".
    It may return file patches, or edit its capsule and omit patches. A patch is a
    mapping with `path` and either `content`, `content_base64`, or `deleted=True`.

    A custom `verifier(check, snapshot)` may be supplied for trusted checks that
    require application-specific setup. Without it, checks run as sandboxed argv
    commands on macOS.

    Manifest example:

        {
          "version": 1,
          "goal": "Add upload validation",
          "checks": [
            {"id": "upload", "argv": ["python3", "{check_dir}/verify.py"],
             "files": {"verify.py": "..."}},
            {"id": "health", "argv": ["python3", "{check_dir}/health.py"],
             "files": {"health.py": "..."}}
          ],
          "milestones": [
            {"id": "upload-validation", "description": "...",
             "owns": ["app/upload.py"], "depends_on": [],
             "check_ids": ["upload"]}
          ]
        }
    """

    def __init__(
        self,
        run_dir: Path,
        project_root: Path,
        adapter: Any,
        verifier: Callable[[dict, Path], dict] | None = None,
        capacity_profile: dict | None = None,
        max_retries: int = 2,
        max_split_depth: int = 2,
        effective_concurrency_cap: int | None = None,
    ):
        self.run_dir = Path(run_dir).resolve()
        self.project_root = Path(project_root).resolve()
        self.adapter = adapter
        self.verifier = verifier
        self.capacity_profile = capacity_profile or {}
        self.effective_concurrency_cap = (
            max(1, min(32, int(effective_concurrency_cap)))
            if effective_concurrency_cap is not None
            else None
        )
        self.max_retries = max(0, int(max_retries))
        self.max_split_depth = max(0, int(max_split_depth))
        self._mutex = threading.RLock()
        self.checkpoint_path = self.run_dir / "checkpoint.json"
        self.initialization_path = self.run_dir / ".initialization.json"
        self.events_path = self.run_dir / "events.jsonl"
        self.snapshots_dir = self.run_dir / "snapshots"
        self.capsules_dir = self.run_dir / "capsules"

    def _emit(self, event: str, **details: Any) -> None:
        record = {"time": time.time(), "event": event, **details}
        with self._mutex:
            self.events_path.parent.mkdir(parents=True, exist_ok=True)
            with self.events_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
                stream.flush()

    def _save(self, checkpoint: dict) -> None:
        with self._mutex:
            checkpoint["updated_at"] = time.time()
            checkpoint["elapsed_seconds"] = max(
                0.0, checkpoint["updated_at"] - checkpoint.get("created_at", checkpoint["updated_at"])
            )
            attempts = [
                attempt
                for state in checkpoint.get("milestones", {}).values()
                for attempt in state.get("attempts", [])
            ]
            checkpoint["metrics"] = {
                "elapsed_seconds": round(checkpoint["elapsed_seconds"], 4),
                "attempts": len(attempts),
                "model_calls": sum(self._count(item.get("model_calls")) for item in attempts),
                "tool_calls": sum(self._count(item.get("tool_calls")) for item in attempts),
                "tool_errors": sum(self._count(item.get("tool_errors")) for item in attempts),
                "automatic_retries": checkpoint.get("automatic_retries", 0),
                "human_interventions": len(checkpoint.get("human_interventions", [])),
            }
            checkpoint["manifest_sha256"] = _manifest_hash(checkpoint["manifest"])
            _atomic_json(self.checkpoint_path, checkpoint)

    @staticmethod
    def _count(value: Any) -> int:
        try:
            return max(0, int(value))
        except (TypeError, ValueError, OverflowError):
            return 0

    def status(self) -> dict:
        if not self.checkpoint_path.is_file():
            return {"status": "not_started", "run_dir": str(self.run_dir)}
        return json.loads(self.checkpoint_path.read_text(encoding="utf-8"))

    def _capacity(self) -> int:
        value = self.capacity_profile.get(
            "selected_concurrency", self.capacity_profile.get("concurrency", 1)
        )
        try:
            selected = max(1, min(32, int(value)))
        except (ValueError, TypeError):
            selected = 1
        if self.effective_concurrency_cap is not None:
            return min(selected, self.effective_concurrency_cap)
        return selected

    def _manifest(self, goal: str | None, manifest: dict | None) -> dict:
        value = manifest
        planner_generated = value is None
        if value is None:
            planner = getattr(self.adapter, "plan", None)
            if not goal or not callable(planner):
                raise SchedulerError("Provide a manifest or an adapter with plan(goal, project_root).")
            value = planner(goal, self.project_root)

        value = json.loads(json.dumps(value))
        if not isinstance(value, dict) or value.get("version") != 1:
            raise SchedulerError("Manifest version must be 1.")
        if not isinstance(value.get("checks"), list) or not isinstance(value.get("milestones"), list):
            raise SchedulerError("Manifest must include checks and milestones arrays.")

        # A planner-generated manifest is only a plan. When the adapter exposes
        # a separate critic, discard any planner-authored verifier suggestions
        # and ask the critic to author the frozen checks from milestone IDs.
        # Explicit manifests are operator-authored contracts and remain frozen
        # as supplied (PDF, recovery, and fixture callers rely on this path).
        author_checks = getattr(self.adapter, "author_checks", None)
        if planner_generated and goal and callable(author_checks):
            critic_plan = json.loads(json.dumps(value))
            critic_plan["checks"] = []
            value["checks"] = author_checks(goal, critic_plan, self.project_root)
            if not isinstance(value["checks"], list):
                raise SchedulerError("Critic checks must be an array.")
            expected_ids = {
                check_id
                for milestone in value["milestones"]
                for check_id in milestone.get("check_ids", [])
            }
            actual_ids = {
                check.get("id")
                for check in value["checks"]
                if isinstance(check, dict)
            }
            if actual_ids != expected_ids:
                missing = sorted(expected_ids - actual_ids)
                extra = sorted(actual_ids - expected_ids)
                raise SchedulerError(
                    "Critic check IDs must match milestone references exactly; "
                    f"missing={missing}, extra={extra}."
                )
        elif not value["checks"]:
            if goal and callable(author_checks):
                value["checks"] = author_checks(goal, value, self.project_root)

        check_ids: set[str] = set()
        for check in value["checks"]:
            check_id = check.get("id")
            if not isinstance(check_id, str) or not _ID_PATTERN.fullmatch(check_id):
                raise SchedulerError("Check IDs must be valid, unique strings.")
            if check_id in check_ids:
                raise SchedulerError(f"Duplicate check ID: {check_id}")
            check_ids.add(check_id)
            if self.verifier is None and (
                not isinstance(check.get("argv"), list) or not check["argv"]
            ):
                raise SchedulerError(f"Check {check_id} needs argv or an injected verifier.")
            for filename in check.get("files", {}):
                _relative(filename)
            cwd = check.get("cwd", ".")
            if cwd != ".":
                _relative(cwd)

        milestone_ids: set[str] = set()
        for milestone in value["milestones"]:
            milestone_id = milestone.get("id")
            if not isinstance(milestone_id, str) or not _ID_PATTERN.fullmatch(milestone_id):
                raise SchedulerError("Milestone IDs must be valid, unique strings.")
            if milestone_id in milestone_ids:
                raise SchedulerError(f"Duplicate milestone ID: {milestone_id}")
            milestone_ids.add(milestone_id)
            milestone["owns"] = [_relative(path) for path in milestone.get("owns", [])]
            milestone["readable"] = [
                _relative(path) for path in milestone.get("readable", [])
            ]
            if not milestone["owns"] and not milestone.get("verifier_only"):
                raise SchedulerError(f"Milestone {milestone_id} must own at least one path.")
            if not milestone.get("check_ids"):
                raise SchedulerError(f"Milestone {milestone_id} must have a failing check.")
            unknown = set(milestone["check_ids"]) - check_ids
            if unknown:
                raise SchedulerError(f"Milestone {milestone_id} references unknown checks: {sorted(unknown)}")

        for milestone in value["milestones"]:
            unknown = set(milestone.get("depends_on", [])) - milestone_ids
            if unknown:
                raise SchedulerError(f"Milestone {milestone['id']} has unknown dependencies: {sorted(unknown)}")

        self._validate_acyclic(value["milestones"])
        if planner_generated:
            milestone_map = {item["id"]: item for item in value["milestones"]}

            def dependency_sources(milestone_id: str, visited: set[str]) -> set[str]:
                sources: set[str] = set()
                for dependency in milestone_map[milestone_id].get("depends_on", []):
                    if dependency in visited:
                        continue
                    visited.add(dependency)
                    parent = milestone_map[dependency]
                    sources.update(parent["owns"])
                    sources.update(dependency_sources(dependency, visited))
                return sources

            for milestone in value["milestones"]:
                derived = dependency_sources(milestone["id"], set())
                milestone["readable"] = sorted(set(milestone["readable"]) | derived)
        return value

    @staticmethod
    def _validate_acyclic(milestones: list[dict]) -> None:
        dependencies = {item["id"]: set(item.get("depends_on", [])) for item in milestones}
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(milestone_id: str) -> None:
            if milestone_id in visiting:
                raise SchedulerError("Milestone dependency graph contains a cycle.")
            if milestone_id in visited:
                return
            visiting.add(milestone_id)
            for dependency in dependencies[milestone_id]:
                visit(dependency)
            visiting.remove(milestone_id)
            visited.add(milestone_id)

        for milestone_id in dependencies:
            visit(milestone_id)

    @staticmethod
    def _check_map(manifest: dict) -> dict[str, dict]:
        return {item["id"]: item for item in manifest["checks"]}

    def _snapshot(self, key: str) -> Path:
        path = self.snapshots_dir / key
        if not path.is_dir():
            raise SchedulerError(f"Missing checkpoint snapshot: {key}")
        return path

    def _initialize(self, goal: str | None, manifest: dict) -> dict:
        if self.checkpoint_path.exists():
            raise SchedulerError(f"Run directory already contains scheduler state: {self.run_dir}")
        if self.initialization_path.exists():
            self._discard_interrupted_initialization()
        if self.snapshots_dir.exists() or self.capsules_dir.exists():
            raise SchedulerError(f"Run directory already contains scheduler state: {self.run_dir}")
        if not self.project_root.is_dir():
            raise SchedulerError(f"Project directory does not exist: {self.project_root}")

        initial_name = f".initializing-{uuid.uuid4().hex}"
        initial = self.run_dir / initial_name
        _atomic_json(
            self.initialization_path,
            {"schema_version": 1, "stage": initial_name, "created_at": time.time()},
        )
        _copy_project(self.project_root, initial)

        baseline: dict[str, dict] = {}
        for check_id, spec in self._check_map(manifest).items():
            result = self._run_check(spec, initial)
            if result.get("execution_error"):
                shutil.rmtree(initial, ignore_errors=True)
                self.initialization_path.unlink(missing_ok=True)
                raise SchedulerError(f"Could not execute baseline check {check_id}: {result['stderr']}")
            baseline[check_id] = result
            self._emit("baseline_check", check_id=check_id, passed=result["passed"])

        states = {
            item["id"]: {
                "status": "pending",
                "attempts": [],
                "accepted_snapshot": None,
                "check_ids": list(item["check_ids"]),
                "failed_attempts": 0,
                "split_depth": 0,
            }
            for item in manifest["milestones"]
        }
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        os.replace(initial, self.snapshots_dir / "initial")
        checkpoint = {
            "schema_version": 1,
            "run_id": self.run_dir.name,
            "goal": goal or manifest.get("goal", ""),
            "manifest": manifest,
            "manifest_sha256": _manifest_hash(manifest),
            "baseline": baseline,
            "milestones": states,
            "accepted_snapshot": "initial",
            "accepted_snapshot_hash": _tree_hash(self.snapshots_dir / "initial"),
            "status": "running",
            "automatic_retries": 0,
            "human_interventions": [],
            "capacity_profile": self.capacity_profile,
            "effective_concurrency_cap": self.effective_concurrency_cap,
            "effective_concurrency": self._capacity(),
            "created_at": time.time(),
            "updated_at": time.time(),
        }
        self._save(checkpoint)
        self.initialization_path.unlink(missing_ok=True)
        return checkpoint

    def _discard_interrupted_initialization(self) -> None:
        if self.initialization_path.is_symlink():
            raise SchedulerError("Refusing to follow a symbolic initialization marker.")
        try:
            marker = json.loads(self.initialization_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise SchedulerError("Interrupted initialization marker is unreadable.") from error
        stage_name = marker.get("stage") if isinstance(marker, dict) else None
        if (
            marker.get("schema_version") != 1
            or not isinstance(stage_name, str)
            or not re.fullmatch(r"\.initializing-[a-f0-9]{32}", stage_name)
        ):
            raise SchedulerError("Interrupted initialization marker is invalid.")
        stage = self.run_dir / stage_name
        if stage.is_symlink() or not stage.resolve().is_relative_to(self.run_dir):
            raise SchedulerError("Interrupted initialization stage escapes the run directory.")
        if self.snapshots_dir.exists():
            entries = list(self.snapshots_dir.iterdir())
            if any(path.name != "initial" for path in entries):
                raise SchedulerError("Unrecognized files exist beside interrupted initial state.")
            shutil.rmtree(self.snapshots_dir)
        shutil.rmtree(stage, ignore_errors=True)
        self.initialization_path.unlink()

    def run(
        self,
        goal: str | None = None,
        manifest: dict | None = None,
        resume: bool = False,
        correction: dict | None = None,
    ) -> dict:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.run_dir / ".run.lock"
        with lock_path.open("a+") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise SchedulerError("This run is already active in another process.") from error

            try:
                if correction is not None and not resume:
                    raise SchedulerError("A targeted correction is only valid when resuming a run.")
                if resume:
                    checkpoint = self.status()
                    if checkpoint.get("schema_version") != 1:
                        raise SchedulerError("No resumable checkpoint exists.")
                    if checkpoint.get("manifest_sha256") != _manifest_hash(checkpoint["manifest"]):
                        raise SchedulerError("Frozen manifest digest is invalid.")
                    if manifest is not None and _manifest_hash(manifest) != checkpoint["manifest_sha256"]:
                        raise SchedulerError("Resume cannot replace the frozen manifest.")
                    if self.capacity_profile and self.capacity_profile != checkpoint.get("capacity_profile"):
                        raise SchedulerError("Resume capacity profile differs from the active run.")
                    if not self.capacity_profile:
                        self.capacity_profile = checkpoint.get("capacity_profile", {})
                    if self.effective_concurrency_cap is None:
                        self.effective_concurrency_cap = checkpoint.get(
                            "effective_concurrency_cap"
                        )
                    checkpoint["effective_concurrency_cap"] = self.effective_concurrency_cap
                    checkpoint["effective_concurrency"] = self._capacity()
                    accepted = self._snapshot(checkpoint["accepted_snapshot"])
                    if _tree_hash(accepted) != checkpoint["accepted_snapshot_hash"]:
                        raise SchedulerError("Accepted snapshot hash does not match the checkpoint.")
                    self._recover_running(checkpoint)
                    if correction is not None:
                        self._apply_correction(checkpoint, correction)
                else:
                    frozen = self._manifest(goal, manifest)
                    checkpoint = self._initialize(goal, frozen)

                self._execute(checkpoint)
                return self.status()
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _recover_running(self, checkpoint: dict) -> None:
        changed = False
        for state in checkpoint["milestones"].values():
            if state["status"] == "running":
                state["status"] = "pending"
                attempts = state.setdefault("attempts", [])
                if attempts and attempts[-1].get("status") == "running":
                    attempt = attempts[-1]
                    attempt["status"] = "interrupted"
                    attempt["ended_at"] = time.time()
                    attempt["elapsed_seconds"] = max(
                        0.0, attempt["ended_at"] - attempt.get("started_at", attempt["ended_at"])
                    )
                else:
                    attempts.append({"status": "interrupted", "ended_at": time.time()})
                correction = state.get("operator_correction")
                if (
                    isinstance(correction, dict)
                    and correction.get("status") == "in_progress"
                    and attempts
                    and attempts[-1].get("operator_correction_id") == correction.get("id")
                ):
                    correction["status"] = "pending"
                    correction["attempt_number"] = len(attempts) + 1
                    for intervention in checkpoint.get("human_interventions", []):
                        if intervention.get("correction_id") == correction.get("id"):
                            intervention["attempt"] = correction["attempt_number"]
                changed = True
        if changed:
            checkpoint["status"] = "running"
            self._save(checkpoint)
            self._emit("resume_recovered_interrupted_attempts")

    def _apply_correction(self, checkpoint: dict, correction: dict) -> None:
        if not isinstance(correction, dict) or set(correction) != {"milestone", "note"}:
            raise SchedulerError("Correction must contain exactly milestone and note.")
        milestone_id = correction.get("milestone")
        note = correction.get("note")
        if not isinstance(milestone_id, str) or not _ID_PATTERN.fullmatch(milestone_id):
            raise SchedulerError("Correction milestone must be a valid frozen milestone ID.")
        if not isinstance(note, str) or not note.strip():
            raise SchedulerError("Correction note must be nonempty text.")
        try:
            note_bytes = note.encode("utf-8", errors="strict")
        except UnicodeEncodeError as error:
            raise SchedulerError("Correction note must be valid UTF-8 text.") from error
        if len(note_bytes) > 1200:
            raise SchedulerError("Correction note exceeds the 1200-byte limit.")

        milestone_map = {item["id"]: item for item in checkpoint["manifest"]["milestones"]}
        if milestone_id not in milestone_map:
            raise SchedulerError("Correction target is not in the frozen manifest.")
        milestone = milestone_map[milestone_id]
        state = checkpoint["milestones"].get(milestone_id)
        if not isinstance(state, dict) or state.get("status") != "blocked":
            raise SchedulerError("Correction target is not an exhausted blocked milestone.")
        if milestone.get("verifier_only"):
            raise SchedulerError("Verifier-only milestones cannot receive worker corrections.")
        if state.get("operator_correction") is not None:
            raise SchedulerError("This milestone already has a targeted correction.")
        if state.get("failed_attempts", 0) <= self.max_retries:
            raise SchedulerError("Correction target has not exhausted its automatic attempts.")
        dependencies = milestone.get("depends_on", [])
        if not all(
            checkpoint["milestones"].get(dependency, {}).get("status")
            in {"accepted", "already_satisfied", "baseline"}
            for dependency in dependencies
        ):
            raise SchedulerError("Correction target has unresolved dependencies.")
        attempts = state.get("attempts", [])
        if not attempts:
            raise SchedulerError("Correction target has no rejected worker attempt.")
        previous = attempts[-1]
        if (
            previous.get("status") not in {"completed", "failed"}
            or previous.get("verification_status") != "rejected"
            or not isinstance(previous.get("checks"), dict)
            or not self._behavioral_gate_rejected(previous["checks"], checkpoint["manifest"])
            or (
                previous.get("status") == "failed"
                and previous.get("candidate_salvage_status") != "rejected_by_frozen_gates"
            )
        ):
            raise SchedulerError("Correction requires a behavioral rejection by frozen checks.")
        checks = self._check_map(checkpoint["manifest"])
        accepted = self._snapshot(checkpoint["accepted_snapshot"])
        accepted_results = {
            check_id: self._run_check(checks[check_id], accepted)
            for check_id in milestone["check_ids"]
        }
        if all(result.get("passed") is True for result in accepted_results.values()):
            raise SchedulerError("Correction target already passes on the accepted snapshot.")
        if not self._behavioral_gate_rejected(accepted_results, checkpoint["manifest"]):
            raise SchedulerError("Accepted snapshot check failure is not a verified behavioral rejection.")

        correction_id = uuid.uuid4().hex
        attempt_number = len(attempts) + 1
        state["operator_correction"] = {
            "id": correction_id,
            "note": note,
            "status": "pending",
            "attempt_number": attempt_number,
            "created_at": time.time(),
        }
        state["status"] = "retrying"
        state.pop("reason", None)
        checkpoint["status"] = "running"
        checkpoint.pop("completed_at", None)
        checkpoint["human_interventions"].append({
            "kind": "operator_correction",
            "milestone": milestone_id,
            "note": note,
            "attempt": attempt_number,
            "correction_id": correction_id,
        })

        # Reopen only descendants that the scheduler itself blocked solely
        # because dependencies were not accepted.
        descendants: set[str] = set()
        changed = True
        while changed:
            changed = False
            for candidate in milestone_map.values():
                candidate_id = candidate["id"]
                if candidate_id == milestone_id or candidate_id in descendants:
                    continue
                if any(dependency == milestone_id or dependency in descendants
                       for dependency in candidate.get("depends_on", [])):
                    descendants.add(candidate_id)
                    changed = True
        dependency_block_reason = "Dependencies are not accepted, or the dependency graph contains a cycle."
        for descendant in descendants:
            descendant_state = checkpoint["milestones"].get(descendant, {})
            if (
                descendant_state.get("status") == "blocked"
                and descendant_state.get("reason") == dependency_block_reason
            ):
                descendant_state["status"] = "pending"
                descendant_state.pop("reason", None)

        self._save(checkpoint)
        self._emit(
            "operator_correction_accepted",
            milestone=milestone_id,
            correction_id=correction_id,
            attempt=attempt_number,
        )

    def _run_check(self, spec: dict, snapshot: Path) -> dict:
        started = time.monotonic()
        if self.verifier is not None:
            try:
                result = dict(self.verifier(spec, snapshot))
            except Exception as error:
                result = {
                    "passed": False,
                    "exit_code": None,
                    "stdout": "",
                    "stderr": str(error),
                    "evidence": {},
                    "execution_error": True,
                }
        else:
            result = self._run_argv_check(spec, snapshot)

        result.setdefault("passed", False)
        result.setdefault("exit_code", None)
        result.setdefault("stdout", "")
        result.setdefault("stderr", "")
        result.setdefault("evidence", {})
        result.setdefault("execution_error", False)
        result["duration_seconds"] = round(time.monotonic() - started, 4)
        return result

    def _run_argv_check(self, spec: dict, snapshot: Path) -> dict:
        check_work = self.run_dir / "check-work"
        return run_frozen_check(spec, snapshot, check_work)

    def _capsule(self, milestone: dict, snapshot: Path, attempt: int) -> Path:
        capsule = (
            self.capsules_dir
            / milestone["id"]
            / f"attempt-{attempt}-{uuid.uuid4().hex[:8]}"
        )
        capsule.mkdir(parents=True)
        readable = set(milestone.get("readable", [])) | set(milestone["owns"])
        for pattern in sorted(readable):
            safe = _relative(pattern)
            for source in snapshot.glob(safe):
                if not source.is_file():
                    continue
                relative = source.relative_to(snapshot).as_posix()
                target = _inside(capsule, relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        return capsule

    @staticmethod
    def _owned(path: str, milestone: dict) -> bool:
        normalized = _relative(path)
        return any(fnmatch.fnmatchcase(normalized, pattern) for pattern in milestone["owns"])

    @staticmethod
    def _jsonl_failure_kind(check: dict, result: dict) -> str | None:
        if check.get("host_provenance") != {"kind": "generated-jsonl", "version": 1}:
            return None
        if result.get("execution_error"):
            return "check_runner_error"
        combined = str(result.get("stderr") or "") + "\n" + str(result.get("stdout") or "")
        if "response line count did not match request count" in combined:
            return "jsonl_reply_count_mismatch"
        if "response line was not JSON at case " in combined:
            return "jsonl_reply_invalid_json"
        if "response fields did not match case " in combined:
            return "jsonl_reply_shape_or_value_mismatch"
        if "public JSONL command failed:" in combined:
            return "jsonl_command_failed"
        return None

    @classmethod
    def _failure_summary(cls, result: dict, check: dict | None = None) -> str:
        """Describe the observed failure without forwarding verifier or program output."""
        jsonl_kind = cls._jsonl_failure_kind(check or {}, result)
        jsonl_summaries = {
            "check_runner_error": "Generated JSONL verifier could not execute; runner details omitted.",
            "jsonl_reply_count_mismatch": "JSONL reply count did not match the request count.",
            "jsonl_reply_invalid_json": "A JSONL reply was not valid JSON; reply content omitted.",
            "jsonl_reply_shape_or_value_mismatch": (
                "A JSONL reply did not match the required response shape or value; expected data omitted."
            ),
            "jsonl_command_failed": "The JSONL command failed; program output omitted.",
        }
        if jsonl_kind in jsonl_summaries:
            return jsonl_summaries[jsonl_kind]
        stderr = str(result.get("stderr") or "")
        combined = stderr + "\n" + str(result.get("stdout") or "")
        categories = (
            ("SyntaxError", "Python SyntaxError"),
            ("IndentationError", "Python IndentationError"),
            ("AssertionError", "Python AssertionError"),
            ("ModuleNotFoundError", "Python ModuleNotFoundError"),
            ("ImportError", "Python ImportError"),
            ("NameError", "Python NameError"),
            ("TypeError", "Python TypeError"),
            ("ValueError", "Python ValueError"),
            ("KeyError", "Python KeyError"),
            ("IndexError", "Python IndexError"),
            ("AttributeError", "Python AttributeError"),
            ("RuntimeError", "Python RuntimeError"),
            ("ZeroDivisionError", "Python ZeroDivisionError"),
            ("FileNotFoundError", "Python FileNotFoundError"),
            ("PermissionError", "Python PermissionError"),
            ("TimeoutExpired", "Check timed out"),
        )
        for marker, label in categories:
            if marker in combined:
                return f"{label} observed; message and source omitted."
        if result.get("execution_error"):
            return "Check runner could not execute the verifier."
        if result.get("passed") is False:
            exit_code = result.get("exit_code")
            if type(exit_code) is int:
                return f"Check returned nonzero status {exit_code}; output omitted."
            return "Check failed; output omitted."
        return "Check did not pass; output omitted."

    @classmethod
    def _safe_failure(
        cls,
        check: dict,
        result: dict,
        *,
        origin: str = "accepted_snapshot",
        attempt: int | None = None,
    ) -> dict:
        """Keep only bounded failure metadata; never forward checker code or raw output."""
        evidence = result.get("evidence")
        safe_evidence: dict[str, Any] = {}
        if isinstance(evidence, dict):
            for key in ("sandboxed", "timeout", "execution_error"):
                if isinstance(evidence.get(key), bool):
                    safe_evidence[key] = evidence[key]
            if evidence.get("network") == "denied":
                safe_evidence["network"] = "denied"
            if evidence.get("environment") == "sanitized":
                safe_evidence["environment"] = "sanitized"
            if type(evidence.get("signal")) is int and 0 < evidence["signal"] < 128:
                safe_evidence["signal"] = evidence["signal"]

        failure = {
            "check": {"id": check["id"]},
            "result": {
                "passed": False,
                "exit_code": result.get("exit_code")
                if type(result.get("exit_code")) is int
                else None,
                "stdout": "",
                "stderr": cls._failure_summary(result, check),
                "diagnostic": cls._failure_summary(result, check),
                "failure_kind": cls._jsonl_failure_kind(check, result)
                or ("check_execution_error" if result.get("execution_error") else "check_failed"),
                "evidence": safe_evidence,
            },
            "origin": origin,
        }
        if attempt is not None:
            failure["rejected_attempt"] = attempt
        return failure

    @classmethod
    def _latest_rejected_failures(
        cls, milestone: dict, state: dict, checks: dict[str, dict]
    ) -> list[dict]:
        """Find diagnostics from the newest rejected gate, ignoring incomplete attempts."""
        for attempt_number, record in reversed(list(enumerate(state.get("attempts", []), 1))):
            if record.get("status") in {"running", "interrupted", "cancelled"}:
                continue
            if record.get("verification_status") != "rejected":
                continue
            observed_checks = record.get("checks")
            if not isinstance(observed_checks, dict):
                observed_checks = {}
            failures = []
            for check_id, result in observed_checks.items():
                if not isinstance(result, dict) or (
                    result.get("passed") is True and not result.get("execution_error")
                ):
                    continue
                check = checks.get(check_id, {"id": check_id})
                failures.append(
                    cls._safe_failure(
                        check,
                        result,
                        origin="rejected_candidate",
                        attempt=attempt_number,
                    )
                )
            if failures:
                return failures
            worker_reason = record.get("failure_reason")
            if isinstance(worker_reason, str) and worker_reason.strip():
                summary = (
                    "Worker stopped after input-budget rejection without owned file changes; no frozen-check diagnosis was available."
                    if record.get("budget_terminal_status") == "rejected_input_budget"
                    else "Worker did not produce a candidate that passed frozen checks; implementation output omitted."
                )
                return [{
                    "check": {"id": "worker-status"},
                    "result": {
                        "passed": False,
                        "exit_code": record.get("worker_exit_code")
                        if type(record.get("worker_exit_code")) is int
                        else None,
                        "stdout": "",
                        "stderr": summary,
                        "diagnostic": summary,
                        "failure_kind": "worker_budget_rejected"
                        if record.get("budget_terminal_status") == "rejected_input_budget"
                        else "worker_attempt_failed",
                        "evidence": {},
                    },
                    "origin": "worker_status",
                    "rejected_attempt": attempt_number,
                }]
        return []

    @staticmethod
    def _budget_terminal_status(result: dict) -> str | None:
        """Return only an explicit gateway terminal that can safely be independently gated."""
        if result.get("status") != "failed":
            return None
        if any(
            result.get(key)
            for key in (
                "timed_out", "timeout", "security_error", "security_violation",
                "execution_error", "sandbox_setup_failed",
            )
        ):
            return None
        if result.get("unowned_changed_paths") or result.get("unowned_capsule_changes"):
            return None
        reason = str(result.get("status_reason") or "").lower()
        if any(marker in reason for marker in ("security", "unowned", "timeout", "exception")):
            return None
        requests = result.get("requests")
        if not isinstance(requests, list) or not requests or not all(
            isinstance(item, dict) for item in requests
        ):
            return None
        if any(item.get("status") != "completed" for item in requests[:-1]):
            return None
        terminal_status = requests[-1].get("status")
        if terminal_status == "rejected_input_budget":
            return terminal_status
        # Reserve this path for a future adapter that exposes a verified limit
        # outcome. Never infer truncation from a token count near the cap.
        event_metrics = result.get("event_metrics")
        if (
            result.get("verified_output_limit") is True
            and isinstance(event_metrics, dict)
            and event_metrics.get("finish_reason") in {"length", "max_tokens"}
        ):
            return "verified_output_limit"
        if terminal_status in {"rejected_output_budget", "rejected_output_limit"}:
            return "verified_output_limit"
        return None

    def _behavioral_gate_rejected(self, checks: dict, manifest: dict) -> bool:
        """Accept only a complete, executed gate whose rejection is behavioral."""
        if not isinstance(checks, dict) or not checks:
            return False
        known = set(self._check_map(manifest))
        failed_behaviorally = False
        for check_id, outcome in checks.items():
            if check_id not in known or not isinstance(outcome, dict):
                return False
            if outcome.get("execution_error"):
                return False
            evidence = outcome.get("evidence")
            if isinstance(evidence, dict):
                if (
                    evidence.get("timeout") is True
                    or evidence.get("sandbox_setup_failed") is True
                    or evidence.get("network") == "not established"
                    or evidence.get("sandboxed") is False
                    or evidence.get("signal") is not None
                ):
                    return False
            if type(outcome.get("exit_code")) is not int:
                return False
            if outcome.get("passed") is True:
                if outcome["exit_code"] != 0:
                    return False
            elif outcome.get("passed") is False:
                if outcome["exit_code"] == 0:
                    return False
                failed_behaviorally = True
            else:
                return False
        return failed_behaviorally

    def _save_rejected_draft(
        self,
        milestone: dict,
        candidate: Path,
        patches: list[dict],
        *,
        attempt_number: int,
        base_snapshot: str,
        base_snapshot_hash: str,
    ) -> dict | None:
        """Persist a bounded, private copy of only the rejected owned patch files."""
        if not patches or len(patches) > _REJECTED_DRAFT_MAX_FILES:
            return None
        files: list[dict[str, Any]] = []
        content_by_path: dict[str, bytes] = {}
        total_bytes = 0
        try:
            for patch in patches:
                relative = _relative(patch["path"])
                if not self._owned(relative, milestone) or relative in content_by_path:
                    return None
                target = _inside(candidate, relative)
                deleted = bool(patch.get("deleted"))
                if deleted:
                    if target.exists():
                        return None
                    data = b""
                else:
                    if not target.is_file():
                        return None
                    data = target.read_bytes()
                    total_bytes += len(data)
                    if total_bytes > _REJECTED_DRAFT_MAX_BYTES:
                        return None
                    content_by_path[relative] = data
                files.append({
                    "path": relative,
                    "deleted": deleted,
                    "sha256": hashlib.sha256(data).hexdigest() if not deleted else None,
                    "size_bytes": len(data) if not deleted else 0,
                })
        except (OSError, KeyError, TypeError, ValueError, SchedulerError):
            return None

        artifact_rel = (
            Path("rejected-drafts")
            / milestone["id"]
            / f"attempt-{attempt_number}-{uuid.uuid4().hex[:12]}"
        )
        artifact_root = self.run_dir / artifact_rel
        try:
            artifact_root.mkdir(parents=True, mode=0o700)
            for relative, data in content_by_path.items():
                target = _inside(artifact_root, relative)
                target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                target.write_bytes(data)
                target.chmod(0o600)
            manifest = {
                "schema_version": 1,
                "milestone_id": milestone["id"],
                "source_attempt": attempt_number,
                "base_snapshot": base_snapshot,
                "base_snapshot_hash": base_snapshot_hash,
                "files": sorted(files, key=lambda item: item["path"]),
            }
            digest = hashlib.sha256(
                json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            _atomic_json(artifact_root / "manifest.json", manifest)
            return {
                "artifact": artifact_rel.as_posix(),
                "manifest_sha256": digest,
                "source_attempt": attempt_number,
                "base_snapshot": base_snapshot,
                "base_snapshot_hash": base_snapshot_hash,
                "file_count": len(files),
                "size_bytes": total_bytes,
            }
        except (OSError, ValueError):
            shutil.rmtree(artifact_root, ignore_errors=True)
            return None

    def _reuse_rejected_draft(
        self,
        milestone: dict,
        checkpoint: dict,
        capsule: Path,
        base_snapshot: str,
        attempt_number: int,
    ) -> dict | None:
        """Seed only from the immediately preceding behavioral rejection on this base."""
        state = checkpoint.get("milestones", {}).get(milestone["id"], {})
        attempts = state.get("attempts", [])
        if (
            attempt_number < 2
            or len(attempts) != attempt_number
            or base_snapshot != checkpoint.get("accepted_snapshot")
        ):
            return None
        previous = attempts[-2]
        if (
            previous.get("status") in {"running", "interrupted", "cancelled"}
            or previous.get("verification_status") != "rejected"
            or previous.get("draft_base_snapshot") != base_snapshot
            or previous.get("draft_base_snapshot_hash")
            != checkpoint.get("accepted_snapshot_hash")
            or previous.get("draft_reused_from")
        ):
            return None
        worker_failed_salvage = previous.get("status") == "failed"
        if worker_failed_salvage and (
            previous.get("candidate_salvage_status") != "rejected_by_frozen_gates"
        ):
            return None
        if previous.get("status") not in {"completed", "failed"}:
            return None
        if not self._behavioral_gate_rejected(previous.get("checks"), checkpoint["manifest"]):
            return None
        reference = previous.get("rejected_draft")
        if not isinstance(reference, dict):
            return None
        artifact_rel = reference.get("artifact")
        if not isinstance(artifact_rel, str):
            return None
        try:
            relative_artifact = _relative(artifact_rel)
            artifact_root = _inside(self.run_dir, relative_artifact)
            if artifact_root.is_symlink() or not artifact_root.is_dir():
                return None
            stored = json.loads((artifact_root / "manifest.json").read_text(encoding="utf-8"))
            encoded = json.dumps(stored, sort_keys=True, separators=(",", ":")).encode("utf-8")
            digest = hashlib.sha256(encoded).hexdigest()
            if digest != reference.get("manifest_sha256"):
                return None
            if (
                stored.get("schema_version") != 1
                or stored.get("milestone_id") != milestone["id"]
                or stored.get("source_attempt") != attempt_number - 1
                or stored.get("base_snapshot") != base_snapshot
                or stored.get("base_snapshot_hash") != checkpoint.get("accepted_snapshot_hash")
            ):
                return None
            entries = stored.get("files")
            if not isinstance(entries, list) or not entries or len(entries) > _REJECTED_DRAFT_MAX_FILES:
                return None
            verified: list[tuple[str, bytes | None]] = []
            total_bytes = 0
            seen: set[str] = set()
            for item in entries:
                if not isinstance(item, dict):
                    return None
                relative = _relative(item.get("path", ""))
                if not self._owned(relative, milestone) or relative in seen:
                    return None
                seen.add(relative)
                deleted = item.get("deleted") is True
                source = _inside(artifact_root, relative)
                if deleted:
                    if source.exists() or item.get("sha256") is not None or item.get("size_bytes") != 0:
                        return None
                    verified.append((relative, None))
                    continue
                if source.is_symlink() or not source.is_file():
                    return None
                data = source.read_bytes()
                total_bytes += len(data)
                if (
                    len(data) != item.get("size_bytes")
                    or hashlib.sha256(data).hexdigest() != item.get("sha256")
                    or total_bytes > _REJECTED_DRAFT_MAX_BYTES
                ):
                    return None
                verified.append((relative, data))
        except (OSError, ValueError, TypeError, KeyError, SchedulerError):
            return None

        # Apply the complete overlay to a private sibling first. The adapter
        # must never observe a partially seeded capsule if a late write fails.
        staged = capsule.with_name(f".{capsule.name}-draft-{uuid.uuid4().hex[:8]}")
        backup = capsule.with_name(f".{capsule.name}-base-{uuid.uuid4().hex[:8]}")
        try:
            _copy_project(capsule, staged)
            for relative, data in verified:
                target = _inside(staged, relative)
                if data is None:
                    if target.exists():
                        target.unlink()
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
        except (OSError, ValueError, SchedulerError):
            shutil.rmtree(staged, ignore_errors=True)
            return None

        try:
            os.replace(capsule, backup)
        except OSError:
            shutil.rmtree(staged, ignore_errors=True)
            return None
        try:
            os.replace(staged, capsule)
        except OSError:
            try:
                os.replace(backup, capsule)
            except OSError as restore_error:
                raise SchedulerError(
                    "Could not restore the clean worker capsule after rejected-draft overlay failure."
                ) from restore_error
            shutil.rmtree(staged, ignore_errors=True)
            shutil.rmtree(backup, ignore_errors=True)
            return None
        shutil.rmtree(backup, ignore_errors=True)
        return {
            "source_attempt": attempt_number - 1,
            "manifest_sha256": digest,
            "file_count": len(verified),
            "size_bytes": total_bytes,
        }

    def _invoke_worker(
        self, milestone: dict, base_name: str, attempt: int, previous_failures: list[dict],
        guidance_note: str | None = None,
    ) -> dict:
        base = self._snapshot(base_name)
        capsule = self._capsule(milestone, base, attempt)
        checkpoint = self.status()
        checks = self._check_map(checkpoint["manifest"])
        reused_draft = self._reuse_rejected_draft(
            milestone, checkpoint, capsule, base_name, attempt
        )
        failing = []
        for check_id in milestone["check_ids"]:
            observed = self._run_check(checks[check_id], base)
            if not observed["passed"]:
                failing.append(
                    self._safe_failure(
                        checks[check_id], observed, origin="accepted_snapshot"
                    )
                )
        failing.extend(previous_failures)
        target_ids = set(milestone["check_ids"])
        for failure in failing:
            check_id = failure.get("check", {}).get("id")
            failure["check_scope"] = "target" if check_id in target_ids else "protected"
            failure["rejected_draft_reused"] = reused_draft is not None

        try:
            worker_started = time.monotonic()
            worker_milestone = dict(milestone)
            if guidance_note is not None:
                worker_milestone["guidance_note"] = guidance_note
            result = self.adapter.implement(worker_milestone, capsule, failing, attempt)
            worker_elapsed = time.monotonic() - worker_started
            if not isinstance(result, dict):
                raise SchedulerError("adapter.implement must return a dictionary.")
            if result.get("status") not in {"completed", "failed"}:
                raise SchedulerError("Adapter status must be 'completed' or 'failed'.")

            changes: dict[str, dict] = {}
            for patch in result.get("patches") or []:
                path = _relative(patch["path"])
                if not self._owned(path, milestone):
                    raise SchedulerError(f"Worker returned unowned path: {path}")
                source = _inside(base, path)
                base_bytes = source.read_bytes() if source.is_file() else None
                if "content_base64" in patch:
                    updated = base64.b64decode(patch["content_base64"], validate=True)
                elif "content" in patch:
                    updated = str(patch["content"]).encode("utf-8")
                elif patch.get("deleted"):
                    updated = None
                else:
                    raise SchedulerError(f"Patch for {path} needs content or deleted=true.")
                changes[path] = self._make_change(path, base_bytes, updated)

            unowned_changes: set[str] = set()
            for path in capsule.rglob("*"):
                if not path.is_file():
                    continue
                relative = path.relative_to(capsule).as_posix()
                before_path = _inside(base, relative)
                before = before_path.read_bytes() if before_path.is_file() else None
                after = path.read_bytes()
                if before == after:
                    continue
                if self._owned(relative, milestone):
                    changes.setdefault(relative, self._make_change(relative, before, after))
                else:
                    unowned_changes.add(relative)

            # Owned files are always copied into the capsule, so a missing one
            # is an explicit deletion even when owns uses a glob.
            for path in base.rglob("*"):
                if not path.is_file():
                    continue
                relative = path.relative_to(base).as_posix()
                if self._owned(relative, milestone) and not _inside(capsule, relative).exists():
                    changes.setdefault(
                        relative,
                        self._make_change(relative, path.read_bytes(), None),
                    )

            result["patches"] = list(changes.values())
            result["unowned_capsule_changes"] = sorted(unowned_changes)
            result.setdefault("model_calls", 0)
            result.setdefault("tool_calls", 0)
            result.setdefault("tool_errors", 0)
            result.setdefault("elapsed_seconds", 0)
            result["worker_elapsed_seconds"] = round(worker_elapsed, 4)
            result.setdefault("human_interventions", [])
            if reused_draft is not None:
                result["draft_reused_from"] = reused_draft
            return result
        except Exception as error:
            return {
                "status": "failed",
                "error": str(error),
                "patches": [],
                "model_calls": 0,
                "tool_calls": 0,
                "tool_errors": 0,
                "elapsed_seconds": 0,
                "worker_elapsed_seconds": 0,
                "human_interventions": [],
            }

    @staticmethod
    def _make_change(path: str, base: bytes | None, updated: bytes | None) -> dict:
        return {
            "path": path,
            "base_sha256": hashlib.sha256(base).hexdigest() if base is not None else None,
            "content_base64": (
                base64.b64encode(updated).decode("ascii") if updated is not None else None
            ),
            "deleted": updated is None,
        }

    def _integrate(self, milestone: dict, result: dict, current_name: str) -> Path:
        current = self._snapshot(current_name)
        base = self._snapshot(result["base_snapshot"])
        candidate = self.snapshots_dir / f".candidate-{uuid.uuid4().hex}"
        _copy_project(current, candidate)
        try:
            for patch in result["patches"]:
                path = _relative(patch["path"])
                if not self._owned(path, milestone):
                    raise SchedulerError(f"Refusing unowned candidate path: {path}")
                target = _inside(candidate, path)
                source = _inside(base, path)
                base_digest = patch["base_sha256"]
                source_digest = (
                    hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file() else None
                )
                current_digest = (
                    hashlib.sha256(target.read_bytes()).hexdigest() if target.is_file() else None
                )
                if source_digest != base_digest:
                    raise StaleEdit(f"Patch basis changed for {path}.")
                if current_digest != base_digest:
                    raise StaleEdit(f"An accepted edit overlaps this path: {path}.")
                if patch["deleted"]:
                    if target.exists():
                        target.unlink()
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(
                        base64.b64decode(patch["content_base64"], validate=True)
                    )
            return candidate
        except Exception:
            shutil.rmtree(candidate, ignore_errors=True)
            raise

    def _protected_check_ids(self, checkpoint: dict) -> set[str]:
        protected = {
            check_id
            for check_id, result in checkpoint["baseline"].items()
            if result.get("passed")
        }
        for state in checkpoint["milestones"].values():
            if state["status"] in {"accepted", "already_satisfied", "baseline"}:
                protected.update(state.get("check_ids", []))
        return protected

    def _verify_candidate(
        self, candidate: Path, milestone: dict, checkpoint: dict
    ) -> tuple[bool, dict]:
        check_map = self._check_map(checkpoint["manifest"])
        required = self._protected_check_ids(checkpoint) | set(milestone["check_ids"])
        results: dict[str, dict] = {}
        passed = True

        check_work = self.run_dir / "check-work"
        check_work.mkdir(parents=True, exist_ok=True)
        for check_id in sorted(required):
            scratch = Path(tempfile.mkdtemp(prefix="verify-", dir=check_work))
            try:
                view = scratch / "snapshot"
                _copy_project(candidate, view)
                observed = self._run_check(check_map[check_id], view)
            finally:
                shutil.rmtree(scratch, ignore_errors=True)
            results[check_id] = observed
            passed = passed and observed["passed"] and not observed.get("execution_error")
        return passed, results

    def _accept(self, milestone: dict, candidate: Path, checkpoint: dict) -> str:
        count = sum(
            1
            for path in self.snapshots_dir.iterdir()
            if path.is_dir() and re.match(r"\d{3}-", path.name)
        )
        name = f"{count + 1:03d}-{milestone['id']}-{uuid.uuid4().hex[:8]}"
        destination = self.snapshots_dir / name
        os.replace(candidate, destination)
        checkpoint["accepted_snapshot"] = name
        checkpoint["accepted_snapshot_hash"] = _tree_hash(destination)
        return name

    def _execute(self, checkpoint: dict) -> None:
        manifest = checkpoint["manifest"]
        states = checkpoint["milestones"]
        milestone_map = {item["id"]: item for item in manifest["milestones"]}
        maximum = min(self._capacity(), max(1, len(milestone_map)))

        while True:
            unfinished = [
                milestone_id
                for milestone_id, state in states.items()
                if state["status"] in {"pending", "retrying"}
            ]
            if not unfinished:
                break

            ready = [
                milestone_id
                for milestone_id in unfinished
                if all(
                    states.get(dependency, {}).get("status")
                    in {"accepted", "already_satisfied", "baseline"}
                    for dependency in milestone_map[milestone_id].get("depends_on", [])
                )
            ]
            if not ready:
                for milestone_id in unfinished:
                    states[milestone_id]["status"] = "blocked"
                    states[milestone_id]["reason"] = (
                        "Dependencies are not accepted, or the dependency graph contains a cycle."
                    )
                self._save(checkpoint)
                break

            # Check current acceptance before dispatch. Passing checks need no worker session.
            dispatch: list[str] = []
            check_map = self._check_map(manifest)
            current = self._snapshot(checkpoint["accepted_snapshot"])
            for milestone_id in ready:
                milestone = milestone_map[milestone_id]
                observed = {
                    check_id: self._run_check(check_map[check_id], current)
                    for check_id in milestone["check_ids"]
                }
                if all(result["passed"] for result in observed.values()):
                    states[milestone_id]["status"] = "already_satisfied"
                    states[milestone_id]["check_results"] = observed
                    correction = states[milestone_id].get("operator_correction")
                    if isinstance(correction, dict) and correction.get("status") == "pending":
                        correction["status"] = "consumed"
                        correction["outcome"] = "accepted_snapshot_already_passes"
                    self._emit("milestone_already_satisfied", milestone=milestone_id)
                elif milestone.get("verifier_only"):
                    states[milestone_id]["status"] = "blocked"
                    states[milestone_id]["check_results"] = observed
                    states[milestone_id]["reason"] = "Verifier-only milestone checks failed."
                    self._emit("verifier_only_milestone_blocked", milestone=milestone_id)
                else:
                    dispatch.append(milestone_id)
            if not dispatch:
                self._save(checkpoint)
                continue

            base_name = checkpoint["accepted_snapshot"]
            wave = dispatch[:maximum]
            check_map = self._check_map(manifest)
            previous_failures = {
                milestone_id: self._latest_rejected_failures(
                    milestone_map[milestone_id],
                    states[milestone_id],
                    check_map,
                )
                for milestone_id in wave
            }
            for milestone_id in wave:
                state = states[milestone_id]
                correction = state.get("operator_correction")
                next_attempt = len(state["attempts"]) + 1
                if isinstance(correction, dict) and correction.get("status") == "pending":
                    if correction.get("attempt_number") != next_attempt:
                        raise SchedulerError("Pending correction is not associated with the next worker attempt.")
                    correction["status"] = "in_progress"
                    correction["attempt_number"] = next_attempt
                state["status"] = "running"
                attempt_record = {
                    "status": "running",
                    "started_at": time.time(),
                    "base_snapshot": base_name,
                    "draft_base_snapshot": base_name,
                    "draft_base_snapshot_hash": checkpoint.get("accepted_snapshot_hash"),
                }
                if isinstance(correction, dict) and correction.get("status") == "in_progress":
                    attempt_record["operator_correction_id"] = correction["id"]
                state["attempts"].append(attempt_record)
            self._save(checkpoint)
            self._emit(
                "milestone_wave_started",
                milestones=wave,
                base_snapshot=base_name,
                concurrency=len(wave),
            )

            outputs: dict[str, dict] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(wave)) as pool:
                futures = {
                    pool.submit(
                        self._invoke_worker,
                        milestone_map[milestone_id],
                        base_name,
                        len(states[milestone_id]["attempts"]),
                        previous_failures[milestone_id],
                        (
                            states[milestone_id].get("operator_correction", {}).get("note")
                            if states[milestone_id].get("operator_correction", {}).get("status")
                            == "in_progress"
                            else None
                        ),
                    ): milestone_id
                    for milestone_id in wave
                }
                for future in concurrent.futures.as_completed(futures):
                    milestone_id = futures[future]
                    try:
                        outputs[milestone_id] = future.result()
                    except Exception as error:
                        outputs[milestone_id] = {
                            "status": "failed",
                            "error": str(error),
                            "patches": [],
                        }

            # Integrate and gate serially against the latest accepted snapshot.
            for milestone_id in wave:
                milestone = milestone_map[milestone_id]
                state = states[milestone_id]
                result = outputs[milestone_id]
                attempt = state["attempts"][-1]
                if isinstance(result.get("draft_reused_from"), dict):
                    attempt["draft_reused_from"] = result["draft_reused_from"]
                for key in (
                    "status",
                    "error",
                    "model_calls",
                    "tool_calls",
                    "tool_errors",
                    "elapsed_seconds",
                    "worker_elapsed_seconds",
                    "human_interventions",
                ):
                    if key in result:
                        attempt[key] = result[key]
                attempt["ended_at"] = time.time()
                attempt["elapsed_seconds"] = round(
                    max(0.0, attempt["ended_at"] - attempt.get("started_at", attempt["ended_at"])),
                    4,
                )
                for intervention in result.get("human_interventions", []):
                    checkpoint["human_interventions"].append(
                        {"milestone": milestone_id, **intervention}
                    )

                salvage_reason = (
                    self._budget_terminal_status(result)
                    if result.get("status") == "failed"
                    else None
                )
                unowned_changes = (
                    result.get("unowned_changed_paths")
                    or result.get("unowned_capsule_changes")
                    or []
                )
                salvage_candidate = bool(
                    salvage_reason and result.get("patches") and not unowned_changes
                )
                if result.get("status") == "failed":
                    attempt["worker_exit_code"] = (
                        result.get("exit_code")
                        if type(result.get("exit_code")) is int
                        else None
                    )
                    attempt["budget_terminal_status"] = salvage_reason
                    if salvage_candidate:
                        attempt["candidate_salvage_status"] = "eligible_for_frozen_gates"
                        self._emit(
                            "failed_worker_candidate_salvage_started",
                            milestone=milestone_id,
                            terminal_status=salvage_reason,
                            owned_patch_count=len(result.get("patches", [])),
                        )
                    elif unowned_changes:
                        attempt["failure_reason"] = (
                            "Worker changed paths outside its owned files; output was not eligible "
                            "for candidate verification."
                        )
                    elif salvage_reason:
                        attempt["failure_reason"] = (
                            f"Worker stopped at {salvage_reason} without owned file changes "
                            "that could be independently verified."
                        )
                    elif result.get("timed_out") or result.get("timeout"):
                        attempt["failure_reason"] = (
                            "Worker timed out; its output was not eligible for candidate verification."
                        )
                    elif result.get("security_error") or result.get("security_violation"):
                        attempt["failure_reason"] = (
                            "Worker security checks rejected its output; candidate verification was skipped."
                        )
                    else:
                        attempt["failure_reason"] = (
                            "Worker exited unsuccessfully without a recognized verifiable terminal outcome."
                        )

                accepted_result = False
                if result.get("status") == "completed" or salvage_candidate:
                    current = self._snapshot(checkpoint["accepted_snapshot"])
                    check_map = self._check_map(manifest)
                    target_results = {
                        check_id: self._run_check(check_map[check_id], current)
                        for check_id in milestone["check_ids"]
                    }
                    if all(item["passed"] for item in target_results.values()):
                        state["status"] = "already_satisfied"
                        state["check_results"] = target_results
                        accepted_result = True
                        if salvage_candidate:
                            attempt["candidate_salvage_status"] = (
                                "not_needed_accepted_snapshot_already_passes"
                            )
                    elif result.get("patches"):
                        result["base_snapshot"] = attempt["base_snapshot"]
                        try:
                            candidate = self._integrate(
                                milestone, result, checkpoint["accepted_snapshot"]
                            )
                            passed, checks = self._verify_candidate(
                                candidate, milestone, checkpoint
                            )
                        except (OSError, SchedulerError) as error:
                            candidate = None
                            passed = False
                            checks = {
                                "integration": {
                                    "passed": False,
                                    "stderr": str(error),
                                    "execution_error": isinstance(error, OSError),
                                }
                            }
                        attempt["checks"] = checks
                        if salvage_candidate and candidate is None:
                            attempt["candidate_salvage_status"] = "integration_failed"
                        if passed and candidate is not None:
                            accepted_snapshot = self._accept(
                                milestone, candidate, checkpoint
                            )
                            state["status"] = "accepted"
                            state["accepted_snapshot"] = accepted_snapshot
                            state["check_results"] = checks
                            state.pop("reason", None)
                            accepted_result = True
                            if salvage_candidate:
                                attempt["candidate_salvage_status"] = "passed_frozen_gates"
                                attempt["recovered_after_worker_failure"] = True
                                self._emit(
                                    "failed_worker_candidate_salvaged",
                                    milestone=milestone_id,
                                    terminal_status=salvage_reason,
                                    snapshot=accepted_snapshot,
                                )
                            self._emit(
                                "milestone_accepted",
                                milestone=milestone_id,
                                snapshot=accepted_snapshot,
                                snapshot_hash=checkpoint["accepted_snapshot_hash"],
                            )
                        elif candidate is not None:
                            if salvage_candidate:
                                # Establish the gate outcome before draft eligibility
                                # is evaluated below.
                                attempt["candidate_salvage_status"] = "rejected_by_frozen_gates"
                            safely_rejected_candidate = (
                                self._behavioral_gate_rejected(checks, manifest)
                                and not unowned_changes
                                and not any(
                                    result.get(key)
                                    for key in (
                                        "timed_out", "timeout", "security_error",
                                        "security_violation", "execution_error",
                                    )
                                )
                                and checkpoint.get("accepted_snapshot")
                                == attempt.get("draft_base_snapshot")
                                and checkpoint.get("accepted_snapshot_hash")
                                == attempt.get("draft_base_snapshot_hash")
                                and (
                                    result.get("status") == "completed"
                                    or (
                                        salvage_candidate
                                        and attempt.get("candidate_salvage_status")
                                        == "rejected_by_frozen_gates"
                                    )
                                )
                            )
                            if safely_rejected_candidate:
                                attempt["rejected_draft"] = self._save_rejected_draft(
                                    milestone,
                                    candidate,
                                    result.get("patches", []),
                                    attempt_number=len(state["attempts"]),
                                    base_snapshot=attempt["draft_base_snapshot"],
                                    base_snapshot_hash=attempt["draft_base_snapshot_hash"],
                                )
                            if salvage_candidate:
                                self._emit(
                                    "failed_worker_candidate_rejected",
                                    milestone=milestone_id,
                                    terminal_status=salvage_reason,
                                    failed_check_ids=sorted(
                                        check_id for check_id, outcome in checks.items()
                                        if not outcome.get("passed")
                                        or outcome.get("execution_error")
                                    ),
                                )
                            shutil.rmtree(candidate, ignore_errors=True)

                if accepted_result:
                    attempt["verification_status"] = "accepted"
                    correction = state.get("operator_correction")
                    if (
                        isinstance(correction, dict)
                        and correction.get("status") == "in_progress"
                        and attempt.get("operator_correction_id") == correction.get("id")
                    ):
                        correction["status"] = "consumed"
                        correction["outcome"] = "accepted"
                    self._save(checkpoint)
                    continue

                attempt["verification_status"] = "rejected"
                correction = state.get("operator_correction")
                if (
                    isinstance(correction, dict)
                    and correction.get("status") == "in_progress"
                    and attempt.get("operator_correction_id") == correction.get("id")
                ):
                    correction["status"] = "consumed"
                    correction["outcome"] = "rejected"

                state["failed_attempts"] = state.get("failed_attempts", 0) + 1
                if state["failed_attempts"] <= self.max_retries:
                    state["status"] = "retrying"
                    checkpoint["automatic_retries"] += 1
                else:
                    split_depth = state.get("split_depth", 0)
                    children = (
                        self._try_split(milestone, attempt.get("checks", {}), checkpoint)
                        if split_depth < self.max_split_depth
                        else []
                    )
                    if children:
                        self._install_split(
                            milestone,
                            children,
                            milestone_map,
                            states,
                            checkpoint,
                            split_depth + 1,
                        )
                    else:
                        state["status"] = "blocked"
                        state["reason"] = result.get(
                            "error", "Candidate failed its target or protected checks."
                        )
                        self._emit(
                            "milestone_blocked",
                            milestone=milestone_id,
                            reason=state["reason"],
                        )
                self._save(checkpoint)

        terminal = {state["status"] for state in states.values()}
        checkpoint["status"] = (
            "completed"
            if terminal <= {"accepted", "already_satisfied", "baseline", "split"}
            else "blocked"
        )
        checkpoint["completed_at"] = time.time()
        self._save(checkpoint)
        self._emit(
            "run_finished",
            status=checkpoint["status"],
            accepted_snapshot=checkpoint["accepted_snapshot"],
        )

    def _try_split(self, milestone: dict, failures: dict, checkpoint: dict) -> list[dict]:
        split = getattr(self.adapter, "split", None)
        if not callable(split):
            return []
        safe_failures = {
            check_id: {
                key: value
                for key, value in result.items()
                if key not in {"argv", "files", "env", "cwd"}
            }
            for check_id, result in failures.items()
        }
        children = split(milestone, safe_failures)
        if not isinstance(children, list) or len(children) < 2:
            return []

        existing = set(checkpoint["milestones"])
        parent_owns = set(milestone["owns"])
        child_owns: list[str] = []
        child_checks: set[str] = set()
        sibling_ids: set[str] = set()
        known_checks = set(self._check_map(checkpoint["manifest"]))
        for child in children:
            child_id = child.get("id")
            if (
                not isinstance(child_id, str)
                or not _ID_PATTERN.fullmatch(child_id)
                or child_id in existing
                or child_id in sibling_ids
            ):
                return []
            sibling_ids.add(child_id)
            child["owns"] = [_relative(path) for path in child.get("owns", [])]
            child["readable"] = [_relative(path) for path in child.get("readable", [])]
            if not child["owns"]:
                return []
            child_owns.extend(child["owns"])
            ids = set(child.get("check_ids", []))
            if not ids or not ids <= known_checks:
                return []
            if child_checks & ids:
                return []
            child_checks |= ids
            child.setdefault("depends_on", list(milestone.get("depends_on", [])))
        if set(child_owns) != parent_owns or len(child_owns) != len(set(child_owns)):
            return []
        if child_checks != set(milestone["check_ids"]):
            return []
        return children

    def _install_split(
        self,
        milestone: dict,
        children: list[dict],
        milestone_map: dict[str, dict],
        states: dict[str, dict],
        checkpoint: dict,
        depth: int,
    ) -> None:
        parent_id = milestone["id"]
        child_ids = [child["id"] for child in children]
        parent_dependencies = list(milestone.get("depends_on", []))
        for child in children:
            child["depends_on"] = list(parent_dependencies)
            child["check_ids"] = list(child["check_ids"])
            child.setdefault("description", "")
            milestone_map[child["id"]] = child
            states[child["id"]] = {
                "status": "pending",
                "attempts": [],
                "accepted_snapshot": None,
                "check_ids": list(child["check_ids"]),
                "failed_attempts": 0,
                "split_depth": depth,
            }
            checkpoint["manifest"]["milestones"].append(child)

        # Existing downstream milestones wait for every replacement child.
        for downstream in milestone_map.values():
            if downstream["id"] == parent_id:
                continue
            dependencies = downstream.get("depends_on", [])
            if parent_id in dependencies:
                downstream["depends_on"] = [
                    dependency for dependency in dependencies if dependency != parent_id
                ] + child_ids
        states[parent_id]["status"] = "split"
        self._emit("milestone_split", milestone=parent_id, children=child_ids)
        self._save(checkpoint)
