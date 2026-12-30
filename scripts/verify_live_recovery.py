#!/usr/bin/env python3
"""Run a real Qwen worker through interruption, recovery, and injected regression gates.

The coordinator starts a worker process, waits until the second real worker has
returned while its scheduler attempt is still durably running, terminates that
process, then starts a fresh process to resume the frozen checkpoint. The second
run uses an explicit post-worker fixture injection to prove a passing check is
protected from regression.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness import controller, learning
from harness.agents import AgentBridge
from harness.pool import ModelPool
from harness.records import exclusive_runtime, read_record, write_record
from harness.scheduler import Scheduler
from harness.coding_replay import verify_coding_capacity


def _fixture_project(project: Path) -> None:
    project.mkdir(parents=True, exist_ok=False)
    (project / "clock_format.py").write_text(
        """def minutes_to_clock(minutes):
    raise NotImplementedError


def clock_to_minutes(clock):
    raise NotImplementedError
""",
        encoding="utf-8",
    )


def _check_source(assertions: str) -> str:
    return (
        "import os, sys\n"
        "sys.path.insert(0, os.environ['HARNESS_PROJECT_DIR'])\n"
        "from clock_format import *\n"
        + assertions
    )


def _manifest() -> dict:
    return {
        "version": 1,
        "goal": "Implement two bounded clock-format behaviors with passing snapshots between them.",
        "checks": [
            {
                "id": "minutes-format",
                "argv": ["python3", "{check_dir}/format.py"],
                "timeout_seconds": 20,
                "files": {
                    "format.py": _check_source(
                        "assert minutes_to_clock(0) == '0:00'\n"
                        "assert minutes_to_clock(59) == '0:59'\n"
                        "assert minutes_to_clock(60) == '1:00'\n"
                        "assert minutes_to_clock(1500) == '25:00'\n"
                        "try:\n    minutes_to_clock(-1)\n"
                        "except ValueError:\n    pass\n"
                        "else:\n    raise AssertionError('negative minutes must fail')\n"
                    )
                },
            },
            {
                "id": "clock-parse",
                "argv": ["python3", "{check_dir}/parse.py"],
                "timeout_seconds": 20,
                "files": {
                    "parse.py": _check_source(
                        "assert clock_to_minutes('0:00') == 0\n"
                        "assert clock_to_minutes('1:05') == 65\n"
                        "assert clock_to_minutes('25:00') == 1500\n"
                        "for malformed in ('1:5', '1:60', '-1:00'):\n"
                        "    try:\n        clock_to_minutes(malformed)\n"
                        "    except ValueError:\n        pass\n"
                        "    else:\n        raise AssertionError(f'{malformed} must be rejected')\n"
                    )
                },
            },
        ],
        "milestones": [
            {
                "id": "format-minutes",
                "description": (
                    "Implement minutes_to_clock(minutes) in clock_format.py. "
                    "Format nonnegative integer minutes as H:MM without wrapping "
                    "at 24 hours, and raise ValueError for negative values."
                ),
                "owns": ["clock_format.py"],
                "depends_on": [],
                "check_ids": ["minutes-format"],
            },
            {
                "id": "parse-clock",
                "description": (
                    "Implement clock_to_minutes(clock) in clock_format.py. "
                    "Accept H:MM with at least one hour digit and exactly two "
                    "minute digits in 00 through 59. Return total minutes and "
                    "raise ValueError for malformed input. Preserve the existing "
                    "minutes_to_clock behavior."
                ),
                "owns": ["clock_format.py"],
                "depends_on": ["format-minutes"],
                "check_ids": ["clock-parse"],
            },
        ],
    }


def _regression_manifest() -> dict:
    spec = _manifest()["checks"][0]
    probe_check = {
        "id": "probe-created",
        "argv": ["python3", "{check_dir}/probe.py"],
        "timeout_seconds": 20,
        "files": {
            "probe.py": (
                "from pathlib import Path\n"
                "import os, sys\n"
                "sys.path.insert(0, os.environ['HARNESS_PROJECT_DIR'])\n"
                "from regression_probe import regression_probe\n"
                "assert regression_probe() == 'ready'\n"
            )
        },
    }
    return {
        "version": 1,
        "goal": "Add a separate regression probe module while preserving clock formatting.",
        "checks": [spec, probe_check],
        "milestones": [
            {
                "id": "regression-probe",
                "description": "Add regression_probe.py with regression_probe() returning 'ready'.",
                "owns": ["regression_probe.py", "clock_format.py"],
                "depends_on": [],
                "check_ids": ["probe-created"],
            }
        ],
    }


def _event(path: Path, event: str, **details: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"time": time.time(), "event": event, **details}) + "\n")
        stream.flush()


class _WorkerAdapter:
    def __init__(
        self,
        bridge: AgentBridge,
        run_dir: Path,
        *,
        pause_after_milestone: str | None = None,
        inject_regression: bool = False,
    ):
        self.bridge = bridge
        self.run_dir = run_dir
        self.pause_after_milestone = pause_after_milestone
        self.inject_regression = inject_regression

    def implement(self, milestone: dict, capsule: Path, failing_checks: list, attempt: int) -> dict:
        result = self.bridge.implement(milestone, capsule, failing_checks, attempt)
        if self.pause_after_milestone == milestone["id"] and result.get("status") == "completed":
            write_record(
                self.run_dir / "second-worker-returned.json",
                {
                    "milestone": milestone["id"],
                    "attempt": attempt,
                    "worker_status": result["status"],
                    "worker_result_recorded_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            while True:
                time.sleep(0.1)
        if self.inject_regression and milestone["id"] == "regression-probe":
            if result.get("status") == "completed":
                source = capsule / "clock_format.py"
                with source.open("a", encoding="utf-8") as stream:
                    stream.write(
                        "\n\n# INJECTED_REGRESSION_AFTER_MODEL_RETURN\n"
                        "def minutes_to_clock(minutes):\n"
                        "    return 'INJECTED_REGRESSION'\n"
                    )
                write_record(
                    self.run_dir / "injection.json",
                    {
                        "injected": True,
                        "label": "harness fixture injection after real worker returned",
                        "kind": "deliberate behavior regression",
                        "file": "clock_format.py",
                        "method": "append an overriding minutes_to_clock implementation",
                        "worker_status_before_injection": result["status"],
                        "worker_attempt": attempt,
                    },
                )
        return result


def _get_or_start_bundle(state_dir: Path, run_dir: Path, pool: ModelPool):
    with pool.use("qwen") as bundle:
        profile, measurements, runtime, _server = bundle
        profile = controller._profile_limits(profile, measurements, state_dir)
        runtime.profile = profile
        return profile, measurements, runtime


def _worker_phase(args: argparse.Namespace) -> int:
    state_dir = args.state_dir.resolve()
    run_id = args.run_id
    run_dir = state_dir / "runs" / run_id
    project = (state_dir / "projects" / run_id).resolve()
    evidence_dir = args.evidence_dir.resolve() / run_id
    evidence_dir.mkdir(parents=True, exist_ok=True)
    resumed = args.phase == "resume"

    learning.initialize(state_dir, learning.shipped_defaults(ROOT / "lab"))
    learning.pin_run(state_dir, run_id)
    artifacts = learning.load_run_artifacts(state_dir, run_id)
    if resumed:
        checkpoint = read_record(run_dir / "checkpoint.json")
        capacity = checkpoint["capacity_profile"]
        selected = int(capacity["selected_concurrency"])
        manifest = None
        goal = None
    else:
        selected = None
        capacity = None
        manifest = _manifest()
        goal = manifest["goal"]

    # Keep the physical server launch on the profile's ordinary engine settings.
    # The calibrated and pinned limits below constrain the gateway and scheduler.
    pool = ModelPool(lambda name: controller._model_bundle(name, state_dir, run_dir))
    try:
        profile, measurements, runtime = _get_or_start_bundle(state_dir, run_dir, pool)
        if selected is not None:
            profile["max_slots"] = min(int(profile["max_slots"]), selected)
            runtime.profile = profile
        if resumed:
            coding_capacity = read_record(run_dir / "coding-capacity.json")
        else:
            coding_capacity = verify_coding_capacity(
                controller._call(runtime, run_dir),
                profile,
                run_dir / "coding-replay",
                proposed_width=int(measurements["recommended_concurrency"]),
            )
            selected = min(
                int(measurements["recommended_concurrency"]),
                int(coding_capacity["effective_worker_count"]),
            )
            if selected < 1:
                raise RuntimeError("Coding-capacity replay did not verify one worker.")
            capacity = {
                "selected_concurrency": selected,
                "verified_concurrency": selected,
                "highest_verified_width": coding_capacity.get("highest_verified_width"),
                "coding_goodput": coding_capacity.get("widths", {}),
            }
            profile["max_slots"] = min(int(profile["max_slots"]), selected)
            runtime.profile = profile
            write_record(run_dir / "coding-capacity.json", coding_capacity)
            write_record(run_dir / "calibration.json", measurements)

        call = controller._pooled_call(pool, "qwen", run_dir)
        retry_policy = json.loads(artifacts.get("retry_policy.json", '{"max_retries": 1}'))
        bridge = AgentBridge(
            call,
            run_dir,
            config={
                "max_attempts": 1,
                "worker_skill": "split-builds",
                "worker_instructions": artifacts.get("worker_instructions.md", ""),
                "worker_skill_content": artifacts.get("skills/split-builds/SKILL.md", ""),
            },
        )

        if not resumed:
            adapter = _WorkerAdapter(bridge, run_dir, pause_after_milestone="parse-clock")
            scheduler = Scheduler(
                run_dir,
                project,
                adapter,
                capacity_profile=capacity,
                effective_concurrency_cap=selected,
                max_retries=max(1, int(retry_policy.get("max_retries", 1))),
                max_split_depth=0,
            )
            scheduler.run(goal=goal, manifest=manifest)
            raise RuntimeError("The interruption marker was never reached.")

        scheduler = Scheduler(
            run_dir,
            project,
            bridge,
            capacity_profile=capacity,
            effective_concurrency_cap=selected,
            max_retries=max(1, int(retry_policy.get("max_retries", 1))),
            max_split_depth=0,
        )
        main_result = scheduler.run(resume=True)
        if main_result.get("status") != "completed":
            raise RuntimeError(f"Recovery run did not complete: {main_result.get('status')}")
        interrupted_attempts = [
            attempt
            for row in main_result["milestones"].values()
            for attempt in row.get("attempts", [])
            if attempt.get("status") == "interrupted"
        ]
        if not interrupted_attempts:
            raise RuntimeError("Checkpoint did not retain the interrupted second attempt.")

        accepted_snapshot = run_dir / "snapshots" / main_result["accepted_snapshot"]
        regression_id = f"{run_id}-regression"
        regression_dir = state_dir / "runs" / regression_id
        regression_project = state_dir / "projects" / regression_id
        shutil.copytree(accepted_snapshot, regression_project)
        controller.new_request(
            state_dir,
            regression_dir,
            {
                "command": "run",
                "project": str(regression_project),
                "goal": _regression_manifest()["goal"],
                "model": "qwen",
            },
        )
        regression_bridge = AgentBridge(call, regression_dir, config={
            "max_attempts": 1,
            "worker_skill": "split-builds",
            "worker_instructions": artifacts.get("worker_instructions.md", ""),
            "worker_skill_content": artifacts.get("skills/split-builds/SKILL.md", ""),
        })
        regression_scheduler = Scheduler(
            regression_dir,
            regression_project,
            _WorkerAdapter(regression_bridge, regression_dir, inject_regression=True),
            capacity_profile=capacity,
            effective_concurrency_cap=selected,
            max_retries=0,
            max_split_depth=0,
        )
        regression_result = regression_scheduler.run(
            goal=_regression_manifest()["goal"], manifest=_regression_manifest()
        )
        injection = read_record(regression_dir / "injection.json")
        rejected = regression_result["milestones"]["regression-probe"]["attempts"][-1]
        if (
            regression_result.get("status") != "blocked"
            or not injection.get("injected")
            or rejected.get("checks", {}).get("minutes-format", {}).get("passed") is not False
            or rejected.get("checks", {}).get("probe-created", {}).get("passed") is not True
        ):
            raise RuntimeError("Injected regression did not fail only at the protected behavior gate.")

        totals = controller._session_totals(
            run_dir,
            main_result.get("elapsed_seconds", 0.0),
            main_result,
        )
        regression_totals = controller._session_totals(
            regression_dir,
            regression_result.get("elapsed_seconds", 0.0),
            regression_result,
        )
        main_sessions = [
            json.loads(line)
            for line in (run_dir / "model-sessions.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        main_worker_sessions = [row for row in main_sessions if row.get("role") == "worker"]
        session_ids = [row.get("session_id") for row in main_worker_sessions if row.get("session_id")]
        if len(session_ids) < 3 or len(set(session_ids)) < 3:
            raise RuntimeError("Recovery did not use three distinct fresh Qwen worker sessions.")
        report = {
            "status": "verified",
            "model_family": "qwen",
            "main_run_id": run_id,
            "main_checkpoint": str(run_dir / "checkpoint.json"),
            "last_passing_snapshot": main_result["accepted_snapshot"],
            "last_passing_snapshot_sha256": main_result["accepted_snapshot_hash"],
            "recovery": {
                "interrupted_attempts": interrupted_attempts,
                "checkpoint_metrics": main_result.get("metrics", {}),
                "worker_sessions": totals,
                "distinct_worker_session_ids": len(set(session_ids)),
            },
            "regression_probe": {
                "run_id": regression_id,
                "checkpoint": str(regression_dir / "checkpoint.json"),
                "injection": injection,
                "candidate_status": regression_result.get("status"),
                "target_probe_passed": True,
                "previously_passing_format_check_passed": False,
                "last_passing_snapshot": regression_result.get("accepted_snapshot"),
                "metrics": regression_result.get("metrics", {}),
                "worker_sessions": regression_totals,
            },
            "measurements": {
                "calibration_profile_id": measurements.get("profile_id"),
                "recommended_concurrency": measurements.get("recommended_concurrency"),
                "coding_capacity": coding_capacity,
                "worker_capacity_profile": capacity,
                "runtime_gateway_slot_limit": selected,
                "physical_server_launcher": profile.get("launcher"),
            },
            "human_interventions": {
                "count": main_result.get("metrics", {}).get("human_interventions", 0),
                "events": main_result.get("human_interventions", []),
                "injected_fixture_regression_counted_as_human": False,
            },
            "evidence_dir": str(evidence_dir),
        }
        write_record(evidence_dir / "recovery-report.json", report)
        return 0
    finally:
        pool.close()


def _wait_for_interrupt_marker(process: subprocess.Popen, run_dir: Path, timeout: float) -> dict:
    marker = run_dir / "second-worker-returned.json"
    checkpoint_path = run_dir / "checkpoint.json"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if marker.is_file() and checkpoint_path.is_file():
            checkpoint = read_record(checkpoint_path)
            if checkpoint.get("milestones", {}).get("parse-clock", {}).get("status") == "running":
                return checkpoint
        if process.poll() is not None:
            raise RuntimeError(
                f"Worker phase exited before its interruption point ({process.returncode}). "
                f"Inspect {run_dir / 'model-server.log'} and {run_dir / 'result.err'}."
            )
        time.sleep(0.1)
    raise TimeoutError(f"Timed out waiting for the second worker marker in {run_dir}")


def _launch_worker(state_dir: Path, evidence_dir: Path, run_id: str, phase: str):
    script = Path(__file__).resolve()
    log_path = evidence_dir / f"worker-{phase}.log"
    log = log_path.open("ab")
    command = [
        sys.executable,
        "-B",
        str(script),
        "--worker-phase",
        phase,
        "--state-dir",
        str(state_dir),
        "--evidence-dir",
        str(evidence_dir.parent),
        "--run-id",
        run_id,
    ]
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return process, log


def _coordinator(args: argparse.Namespace) -> int:
    state_dir = args.state_dir.resolve()
    evidence_root = args.evidence_dir.resolve()
    run_id = args.run_id or (
        "qwen-recovery-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:6]
    )
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id):
        raise ValueError("Run ID must use 1–80 letters, numbers, underscores, or hyphens.")
    run_dir = state_dir / "runs" / run_id
    regression_dir = state_dir / "runs" / f"{run_id}-regression"
    project = state_dir / "projects" / run_id
    evidence_dir = evidence_root / run_id
    if any(path.exists() for path in (run_dir, regression_dir, project, evidence_dir)):
        raise FileExistsError("The selected run ID already has live-recovery state.")
    _fixture_project(project)
    controller.new_request(
        state_dir,
        run_dir,
        {
            "command": "run",
            "project": str(project),
            "goal": _manifest()["goal"],
            "model": "qwen",
        },
    )
    _event(run_dir / "attempts.jsonl", "live_recovery_started", run_id=run_id)
    evidence_dir.mkdir(parents=True, exist_ok=False)
    write_record(evidence_dir / "fixture.json", {
        "project": str(project),
        "main_manifest": _manifest(),
        "regression_manifest": _regression_manifest(),
        "injection_label": "harness fixture injection after actual worker returned",
        "model": "qwen",
    })
    _event(evidence_dir / "driver-events.jsonl", "experiment_started", run_id=run_id)

    started = time.monotonic()
    process, log = _launch_worker(state_dir, evidence_dir, run_id, "start")
    try:
        checkpoint = _wait_for_interrupt_marker(process, run_dir, args.timeout_seconds)
        accepted_before_interrupt = checkpoint["accepted_snapshot"]
        snapshot_hash_before_interrupt = checkpoint["accepted_snapshot_hash"]
        if accepted_before_interrupt == "initial":
            raise RuntimeError("The process reached the interrupt marker before any noninitial snapshot passed.")
        _event(
            evidence_dir / "driver-events.jsonl",
            "worker_process_terminated",
            pid=process.pid,
            milestone="parse-clock",
            accepted_snapshot=accepted_before_interrupt,
            accepted_snapshot_sha256=snapshot_hash_before_interrupt,
            method="SIGTERM to the actual scheduler process after real worker session returned",
        )
        _event(
            run_dir / "attempts.jsonl",
            "worker_process_terminated",
            milestone="parse-clock",
            accepted_snapshot=accepted_before_interrupt,
        )
        process.terminate()
        process.wait(timeout=90)
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise
    finally:
        log.close()

    interrupted = read_record(run_dir / "checkpoint.json")
    if (
        interrupted.get("accepted_snapshot") != accepted_before_interrupt
        or interrupted.get("accepted_snapshot_hash") != snapshot_hash_before_interrupt
        or interrupted.get("milestones", {}).get("parse-clock", {}).get("status") != "running"
    ):
        raise RuntimeError("The terminated process did not leave the expected passing checkpoint.")

    _event(evidence_dir / "driver-events.jsonl", "resume_started", run_id=run_id)
    _event(run_dir / "attempts.jsonl", "resume_started", run_id=run_id)
    resume_process, log = _launch_worker(state_dir, evidence_dir, run_id, "resume")
    try:
        try:
            exit_code = resume_process.wait(timeout=args.timeout_seconds)
        except subprocess.TimeoutExpired:
            resume_process.terminate()
            try:
                resume_process.wait(timeout=90)
            except subprocess.TimeoutExpired:
                resume_process.kill()
                resume_process.wait()
            raise TimeoutError("The recovery worker exceeded the configured time limit.")
        if exit_code != 0:
            raise RuntimeError(
                f"Recovery worker exited with {exit_code}. Inspect {evidence_dir / 'worker-resume.log'}."
            )
    finally:
        log.close()

    report = read_record(evidence_dir / "recovery-report.json")
    report["interruption"] = {
        "terminated_process_id": process.pid,
        "terminated_process_exit_code": process.returncode,
        "passing_snapshot_before_termination": accepted_before_interrupt,
        "passing_snapshot_hash_before_termination": snapshot_hash_before_interrupt,
        "snapshot_after_termination": interrupted["accepted_snapshot"],
        "attempt_state_after_termination": interrupted["milestones"]["parse-clock"]["status"],
        "method": "actual process termination between worker return and candidate integration",
    }
    report["driver_elapsed_seconds"] = round(time.monotonic() - started, 4)
    report["driver_events"] = str(evidence_dir / "driver-events.jsonl")
    write_record(evidence_dir / "recovery-report.json", report)
    write_record(run_dir / "result.json", report)
    write_record(
        regression_dir / "result.json",
        report["regression_probe"],
    )
    _event(run_dir / "attempts.jsonl", "live_recovery_completed", status="verified")
    _event(evidence_dir / "driver-events.jsonl", "experiment_finished", status="verified")
    print(json.dumps({"status": "verified", "run_id": run_id,
                      "report": str(evidence_dir / "recovery-report.json"),
                      "checkpoint": str(run_dir / "checkpoint.json")}, indent=2))
    return 0


def _validate_only() -> dict:
    with tempfile.TemporaryDirectory(prefix="live-recovery-contract-") as temporary:
        root = Path(temporary)
        project = root / "project"
        _fixture_project(project)
        scheduler = Scheduler(root / "run", project, adapter=object(), max_split_depth=0)
        main = scheduler._manifest(None, _manifest())
        regression = scheduler._manifest(None, _regression_manifest())
        if main["milestones"][1]["depends_on"] != ["format-minutes"]:
            raise AssertionError("Recovery milestone must depend on an accepted snapshot.")
        if regression["checks"][0]["id"] != "minutes-format":
            raise AssertionError("Regression check must protect the previously passing behavior.")
        return {"main_milestones": len(main["milestones"]),
                "regression_protected_check": regression["checks"][0]["id"],
                "status": "contracts_valid"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, default=ROOT / ".state/live")
    parser.add_argument("--evidence-dir", type=Path, default=ROOT / ".state/phase1-evidence/live")
    parser.add_argument("--run-id")
    parser.add_argument("--timeout-seconds", type=float, default=2400)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--worker-phase", dest="phase", choices=["start", "resume"])
    args = parser.parse_args(argv)
    if args.validate_only:
        print(json.dumps(_validate_only(), indent=2))
        return 0
    if args.phase:
        if not args.run_id:
            parser.error("--run-id is required in worker mode")
        with exclusive_runtime(args.state_dir.resolve()):
            return _worker_phase(args)
    return _coordinator(args)


if __name__ == "__main__":
    raise SystemExit(main())
