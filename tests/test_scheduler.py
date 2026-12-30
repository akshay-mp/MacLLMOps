from pathlib import Path
import json
import multiprocessing
import threading
import time
import pytest

from harness.scheduler import Scheduler, SchedulerError
from harness.check_runner import run_frozen_check


def manifest(checks, milestones):
    return {
        "version": 1,
        "goal": "test run",
        "checks": [{"id": check_id} for check_id in checks],
        "milestones": milestones,
    }


def check_result(passed):
    return {"passed": passed, "exit_code": 0 if passed else 1}


class ParallelAdapter:
    def __init__(self, barrier=None):
        self.barrier = barrier
        self.calls = []

    def implement(self, milestone, capsule, failing_checks, attempt):
        self.calls.append(milestone["id"])
        if self.barrier:
            self.barrier.wait(timeout=5)
        for path in milestone["owns"]:
            target = capsule / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("done\n", encoding="utf-8")
        return {
            "status": "completed",
            "model_calls": 1,
            "tool_calls": 2,
            "tool_errors": 0,
            "elapsed_seconds": 0.1,
            "human_interventions": [{"kind": "test-fixture", "summary": "fixture input"}],
        }


class SlowAdapter(ParallelAdapter):
    def implement(self, milestone, capsule, failing_checks, attempt):
        time.sleep(30)
        return super().implement(milestone, capsule, failing_checks, attempt)


def run_slow_scheduler(run_dir, project, plan):
    Scheduler(run_dir, project, SlowAdapter(), verifier=lambda *_: check_result(False)).run(
        manifest=plan
    )


def test_independent_milestones_run_concurrently_and_accept(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "a.py").write_text("todo\n", encoding="utf-8")
    (project / "b.py").write_text("todo\n", encoding="utf-8")
    (project / "guard.txt").write_text("protected\n", encoding="utf-8")

    def verify(check, snapshot):
        if check["id"] == "guard":
            return check_result((snapshot / "guard.txt").read_text() == "protected\n")
        return check_result((snapshot / check["path"]).read_text() == "done\n")

    plan = manifest(
        ["guard", "a-check", "b-check"],
        [
            {"id": "a", "description": "complete A", "owns": ["a.py"],
             "depends_on": [], "check_ids": ["a-check"]},
            {"id": "b", "description": "complete B", "owns": ["b.py"],
             "depends_on": [], "check_ids": ["b-check"]},
        ],
    )
    for check, path in zip(plan["checks"][1:], ["a.py", "b.py"]):
        check["path"] = path

    adapter = ParallelAdapter(threading.Barrier(2))
    scheduler = Scheduler(
        tmp_path / "run",
        project,
        adapter,
        verifier=verify,
        capacity_profile={"selected_concurrency": 2},
    )
    result = scheduler.run(manifest=plan)

    assert result["status"] == "completed"
    assert set(adapter.calls) == {"a", "b"}
    assert result["effective_concurrency"] == 2
    assert result["milestones"]["a"]["status"] == "accepted"
    assert result["milestones"]["b"]["status"] == "accepted"
    assert result["metrics"]["tool_calls"] == 4
    assert result["metrics"]["model_calls"] == 2
    assert result["metrics"]["human_interventions"] == 2
    assert result["elapsed_seconds"] > 0
    accepted = tmp_path / "run" / "snapshots" / result["accepted_snapshot"]
    assert (accepted / "a.py").read_text() == "done\n"
    assert (accepted / "b.py").read_text() == "done\n"


def test_planner_verifier_suggestions_are_replaced_by_critic_authored_checks(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    planned_check = {
        "id": "feature-check",
        "argv": ["python3", "{check_dir}/suggested.py"],
        "files": {"suggested.py": "assert True\n"},
    }
    plan = {
        "version": 1,
        "checks": [planned_check],
        "milestones": [{
            "id": "feature",
            "description": "Implement the requested feature behavior.",
            "owns": ["feature.py"],
            "depends_on": [],
            "check_ids": ["feature-check"],
        }],
    }
    critic_check = {
        "id": "feature-check",
        "argv": ["python3", "{check_dir}/independent.py"],
        "files": {"independent.py": "assert feature_value() == 7\n"},
    }

    class PlannerAndCritic:
        def __init__(self):
            self.critic_plan = None

        def plan(self, _goal, _root):
            return plan

        def author_checks(self, _goal, critic_plan, _root):
            self.critic_plan = critic_plan
            return [critic_check]

    adapter = PlannerAndCritic()
    frozen = Scheduler(tmp_path / "run", project, adapter)._manifest("Implement it", None)

    assert adapter.critic_plan["checks"] == []
    assert frozen["checks"] == [critic_check]
    assert frozen["checks"] != [planned_check]


def test_planner_critic_must_return_exact_milestone_check_ids(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    class MismatchedCritic:
        def plan(self, _goal, _root):
            return {
                "version": 1,
                "checks": [{"id": "suggested", "argv": ["test"]}],
                "milestones": [{
                    "id": "feature",
                    "description": "Implement the requested feature behavior.",
                    "owns": ["feature.py"],
                    "depends_on": [],
                    "check_ids": ["required"],
                }],
            }

        def author_checks(self, _goal, _plan, _root):
            return [{"id": "extra", "argv": ["test"]}]

    with pytest.raises(SchedulerError, match="Critic check IDs must match"):
        Scheduler(tmp_path / "run", project, MismatchedCritic())._manifest("Implement it", None)


def test_operator_frozen_manifest_bypasses_critic_and_fixture_plans_keep_checks(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    operator_check = {"id": "operator-check", "argv": ["test"]}
    explicit = {
        "version": 1,
        "checks": [operator_check],
        "milestones": [{
            "id": "feature",
            "description": "Implement the requested feature behavior.",
            "owns": ["feature.py"],
            "depends_on": [],
            "check_ids": ["operator-check"],
        }],
    }

    class ExplicitOnly:
        def author_checks(self, *_args):
            raise AssertionError("operator-supplied frozen checks must not be re-authored")

    scheduler = Scheduler(tmp_path / "operator-run", project, ExplicitOnly())
    assert scheduler._manifest("goal", explicit)["checks"] == [operator_check]

    class FixturePlanner:
        def plan(self, _goal, _root):
            return explicit

    fixture = Scheduler(tmp_path / "fixture-run", project, FixturePlanner())
    assert fixture._manifest("goal", None)["checks"] == [operator_check]


def test_planner_dependency_sources_are_readable_but_not_owned(tmp_path):
    project = tmp_path / "project"
    (project / "src").mkdir(parents=True)
    (project / "docs").mkdir()
    (project / "src" / "base.py").write_text("base source\n", encoding="utf-8")
    (project / "src" / "middle.py").write_text("middle source\n", encoding="utf-8")
    (project / "app.py").write_text("app source\n", encoding="utf-8")
    (project / "docs" / "spec.md").write_text("explicit read\n", encoding="utf-8")
    (project / "unrelated.txt").write_text("unrelated\n", encoding="utf-8")
    plan = {
        "version": 1,
        "checks": [{"id": f"check-{item}", "argv": ["test"]}
                   for item in ("base", "middle", "app")],
        "milestones": [
            {"id": "base", "description": "Implement base module behavior.",
             "owns": ["src/base.py"], "depends_on": [], "check_ids": ["check-base"]},
            {"id": "middle", "description": "Build middle using the base module.",
             "owns": ["src/middle.py"], "depends_on": ["base"], "check_ids": ["check-middle"]},
            {"id": "app", "description": "Build the app using earlier modules.",
             "owns": ["app.py"], "readable": ["docs/spec.md"], "depends_on": ["middle"],
             "check_ids": ["check-app"]},
        ],
    }

    class Planner:
        def plan(self, _goal, _root):
            return plan

    scheduler = Scheduler(tmp_path / "run", project, Planner(), verifier=lambda *_: check_result(True))
    frozen = scheduler._manifest("Build the app", None)
    app_milestone = frozen["milestones"][2]
    assert set(app_milestone["readable"]) == {
        "src/base.py", "src/middle.py", "docs/spec.md",
    }
    capsule = scheduler._capsule(app_milestone, project, 1)
    assert (capsule / "src" / "base.py").read_text() == "base source\n"
    assert (capsule / "src" / "middle.py").read_text() == "middle source\n"
    assert (capsule / "docs" / "spec.md").read_text() == "explicit read\n"
    assert not (capsule / "unrelated.txt").exists()
    assert not scheduler._owned("src/base.py", app_milestone)

    # An operator-supplied manifest retains its deliberate read boundary.
    operator = Scheduler(
        tmp_path / "operator-run", project, object(), verifier=lambda *_: check_result(True)
    )._manifest("Build the app", plan)
    assert operator["milestones"][2]["readable"] == ["docs/spec.md"]


def test_candidate_that_regresses_accepted_check_is_rejected(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "a.py").write_text("todo\n", encoding="utf-8")
    (project / "b.py").write_text("todo\n", encoding="utf-8")
    (project / "guard.txt").write_text("protected\n", encoding="utf-8")

    def verify(check, snapshot):
        if check["id"] == "guard":
            passed = (snapshot / "guard.txt").read_text() == "protected\n"
        elif check["id"] == "a-check":
            passed = (snapshot / "a.py").read_text() == "done\n"
        elif check["id"] == "b-check":
            passed = (snapshot / "b.py").read_text() == "done\n"
        else:
            raise AssertionError(check["id"])
        return check_result(passed)

    plan = manifest(
        ["guard", "a-check", "b-check"],
        [
            {"id": "a", "description": "complete A", "owns": ["a.py"],
             "depends_on": [], "check_ids": ["a-check"]},
            {"id": "regress-a", "description": "complete B but regress A",
             "owns": ["a.py", "b.py"], "depends_on": ["a"], "check_ids": ["b-check"]},
        ],
    )

    class RegressingAdapter:
        def implement(self, milestone, capsule, failing_checks, attempt):
            if milestone["id"] == "a":
                (capsule / "a.py").write_text("done\n", encoding="utf-8")
            else:
                (capsule / "a.py").write_text("regressed\n", encoding="utf-8")
                (capsule / "b.py").write_text("done\n", encoding="utf-8")
            return {"status": "completed"}

    run_dir = tmp_path / "run"
    scheduler = Scheduler(run_dir, project, RegressingAdapter(), verifier=verify, max_retries=0)
    result = scheduler.run(manifest=plan)

    assert result["status"] == "blocked"
    assert result["milestones"]["a"]["status"] == "accepted"
    assert result["milestones"]["regress-a"]["status"] == "blocked"
    accepted = run_dir / "snapshots" / result["accepted_snapshot"]
    assert (accepted / "a.py").read_text() == "done\n"
    assert (accepted / "b.py").read_text() == "todo\n"
    assert result["milestones"]["regress-a"]["attempts"][-1]["checks"]["a-check"]["passed"] is False
    assert result["metrics"]["tool_calls"] == 0
    assert result["milestones"]["regress-a"]["attempts"][-1]["verification_status"] == "rejected"


def test_resume_recovers_interrupted_milestone_after_process_termination(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "a.py").write_text("todo\n", encoding="utf-8")

    def verify(_check, snapshot):
        return check_result((snapshot / "a.py").read_text() == "done\n")

    plan = manifest(
        ["a-check"],
        [{"id": "a", "description": "complete A", "owns": ["a.py"],
          "depends_on": [], "check_ids": ["a-check"]}],
    )

    run_dir = tmp_path / "run"
    process = multiprocessing.get_context("fork").Process(
        target=run_slow_scheduler, args=(run_dir, project, plan)
    )
    process.start()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        checkpoint_path = run_dir / "checkpoint.json"
        if checkpoint_path.exists():
            checkpoint = json.loads(checkpoint_path.read_text())
            if checkpoint["milestones"]["a"]["status"] == "running":
                break
        if not process.is_alive():
            raise AssertionError("scheduler process exited before dispatching the milestone")
        time.sleep(0.02)
    else:
        process.terminate()
        process.join(timeout=5)
        raise AssertionError("scheduler did not persist the running attempt")
    process.terminate()
    process.join(timeout=5)
    assert not process.is_alive()

    scheduler = Scheduler(run_dir, project, ParallelAdapter(), verifier=verify)
    result = scheduler.run(resume=True)

    assert result["status"] == "completed"
    assert result["milestones"]["a"]["status"] == "accepted"
    assert any(
        attempt["status"] == "interrupted"
        for attempt in result["milestones"]["a"]["attempts"]
    )
    assert result["metrics"]["attempts"] == 2
    assert result["metrics"]["tool_calls"] == 2


def test_retry_counts_and_intervention_metrics_are_persisted(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "feature.py").write_text("todo\n", encoding="utf-8")

    def verify(_check, snapshot):
        return check_result((snapshot / "feature.py").read_text() == "done\n")

    plan = manifest(
        ["feature-check"],
        [{"id": "feature", "description": "complete feature", "owns": ["feature.py"],
          "depends_on": [], "check_ids": ["feature-check"]}],
    )

    class RetryingAdapter:
        def __init__(self):
            self.calls = 0

        def implement(self, milestone, capsule, failing_checks, attempt):
            self.calls += 1
            if self.calls == 1:
                return {"status": "failed", "model_calls": 1, "tool_calls": 2,
                        "tool_errors": 1, "human_interventions": []}
            (capsule / "feature.py").write_text("done\n", encoding="utf-8")
            return {"status": "completed", "model_calls": 1, "tool_calls": 3,
                    "tool_errors": 0,
                    "human_interventions": [{"kind": "operator-hint", "summary": "narrowed requirement"}]}

    result = Scheduler(
        tmp_path / "run", project, RetryingAdapter(), verifier=verify, max_retries=1
    ).run(manifest=plan)
    assert result["status"] == "completed"
    assert result["metrics"]["automatic_retries"] == 1
    assert result["metrics"]["attempts"] == 2
    assert result["metrics"]["model_calls"] == 2
    assert result["metrics"]["tool_calls"] == 5
    assert result["metrics"]["tool_errors"] == 1
    assert result["metrics"]["human_interventions"] == 1


def test_behaviorally_rejected_owned_draft_is_reused_on_immediate_retry(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "feature.py").write_text("initial\n", encoding="utf-8")
    plan = manifest(
        ["feature-check"],
        [{"id": "feature", "description": "complete feature", "owns": ["feature.py"],
          "depends_on": [], "check_ids": ["feature-check"]}],
    )
    baseline_observations = []

    def verify(_check, snapshot):
        observed = (snapshot / "feature.py").read_text(encoding="utf-8")
        baseline_observations.append(observed)
        return check_result(observed == "complete\n")

    class RepairAdapter:
        def implement(self, _milestone, capsule, failures, attempt):
            target = capsule / "feature.py"
            if attempt == 1:
                target.write_text("draft partial\n", encoding="utf-8")
            else:
                # The retry capsule is fresh from the accepted snapshot plus only
                # the owned bytes of the immediately rejected candidate.
                assert target.read_text(encoding="utf-8") == "draft partial\n"
                assert failures
                assert all(item["check_scope"] == "target" for item in failures)
                assert all(item["rejected_draft_reused"] is True for item in failures)
                target.write_text("complete\n", encoding="utf-8")
            return {"status": "completed", "tool_calls": 1}

    run_dir = tmp_path / "run"
    result = Scheduler(
        run_dir, project, RepairAdapter(), verifier=verify, max_retries=1
    ).run(manifest=plan)

    attempts = result["milestones"]["feature"]["attempts"]
    assert result["status"] == "completed"
    assert attempts[0]["verification_status"] == "rejected"
    assert attempts[0]["rejected_draft"]["file_count"] == 1
    assert attempts[1]["draft_reused_from"]["source_attempt"] == 1
    assert attempts[1]["verification_status"] == "accepted"
    assert "initial\n" in baseline_observations
    assert (run_dir / "snapshots" / result["accepted_snapshot"] / "feature.py").read_text() == "complete\n"


def test_generated_jsonl_failure_feedback_is_categorical_and_private():
    check = {
        "id": "stockroom-check",
        "host_provenance": {"kind": "generated-jsonl", "version": 1},
        "files": {"private-verifier.py": "PRIVATE_VERIFIER_SOURCE"},
    }
    observed = {
        "passed": False,
        "exit_code": 1,
        "stdout": "expected-secret request-secret output-secret",
        "stderr": (
            "Traceback in private-verifier.py\nAssertionError: "
            "response fields did not match case 3 expected-secret request-secret"
        ),
    }

    failure = Scheduler._safe_failure(check, observed, origin="rejected_candidate", attempt=2)
    encoded = json.dumps(failure)

    assert failure["result"]["failure_kind"] == "jsonl_reply_shape_or_value_mismatch"
    assert failure["result"]["diagnostic"] == (
        "A JSONL reply did not match the required response shape or value; expected data omitted."
    )
    assert failure["result"]["stdout"] == ""
    for private_value in (
        "expected-secret", "request-secret", "output-secret", "private-verifier.py",
        "PRIVATE_VERIFIER_SOURCE", "case 3",
    ):
        assert private_value not in encoded

    # Operator-supplied checks do not gain extra trust from matching the template text.
    unmarked = {"id": "stockroom-check", "files": check["files"]}
    untrusted = Scheduler._safe_failure(unmarked, observed)
    assert untrusted["result"]["failure_kind"] == "check_failed"
    assert "AssertionError observed" in untrusted["result"]["diagnostic"]


class TwoWaveAdapter:
    def __init__(self, resume=False):
        self.resume = resume
        self.barrier = threading.Barrier(2) if resume else None

    def implement(self, milestone, capsule, failing_checks, attempt):
        if milestone["id"] != "first" and not self.resume:
            time.sleep(30)
        if self.resume:
            self.barrier.wait(timeout=5)
        target = capsule / milestone["owns"][0]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("done\n", encoding="utf-8")
        return {"status": "completed", "tool_calls": 1}


def run_two_wave_scheduler(run_dir, project, plan):
    def verify(check, snapshot):
        return check_result((snapshot / check["path"]).read_text() == "done\n")

    Scheduler(
        run_dir,
        project,
        TwoWaveAdapter(),
        verifier=verify,
        capacity_profile={"selected_concurrency": 2},
    ).run(manifest=plan)


def run_slow_baseline(run_dir, project, plan):
    def slow_verify(_check, _snapshot):
        time.sleep(30)
        return check_result(True)

    Scheduler(run_dir, project, ParallelAdapter(), verifier=slow_verify).run(manifest=plan)

def test_rejected_candidate_runtime_diagnostic_is_sanitized_and_repaired(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "feature.py").write_text("initial placeholder\n", encoding="utf-8")
    plan = manifest(
        ["feature-check"],
        [{"id": "feature", "description": "complete feature behavior", "owns": ["feature.py"],
          "depends_on": [], "check_ids": ["feature-check"]}],
    )
    plan["checks"][0].update({
        "files": {"verify.py": "assert feature_value() == 'EXPECTED_PRIVATE_VALUE'\n"},
        "env": {"TOKEN": "SECRET_ENV_VALUE"},
        "cwd": "tests",
    })
    secret_path = str(tmp_path)

    def verify(_check, snapshot):
        source = (snapshot / "feature.py").read_text(encoding="utf-8")
        if source == "done\n":
            return check_result(True)
        return {
            "passed": False,
            "exit_code": 1,
            "stdout": f"EXPECTED_PRIVATE_VALUE at {secret_path}",
            "stderr": (
                f'Traceback (most recent call last):\n  File "{secret_path}/verify.py"\n'
                "RuntimeError: EXPECTED_PRIVATE_VALUE SECRET_ENV_VALUE "
                "candidate-private-detail"
            ),
            "evidence": {"sandboxed": True, "network": "denied", "cwd": secret_path},
        }

    class RepairAdapter:
        def __init__(self):
            self.calls = 0

        def implement(self, _milestone, capsule, failing_checks, attempt):
            self.calls += 1
            target = capsule / "feature.py"
            if attempt == 1:
                target.write_text("raise RuntimeError('candidate-private-detail')\n",
                                  encoding="utf-8")
                return {"status": "completed"}

            # The accepted base is still the placeholder; only the owned rejected
            # draft is privately seeded into this fresh retry capsule.
            assert target.read_text(encoding="utf-8") == (
                "raise RuntimeError('candidate-private-detail')\n"
            )
            assert len(failing_checks) == 2
            baseline, rejected = failing_checks
            assert baseline["origin"] == "accepted_snapshot"
            assert rejected["origin"] == "rejected_candidate"
            assert rejected["rejected_attempt"] == 1
            assert "Python RuntimeError observed" in rejected["result"]["stderr"]
            encoded = json.dumps(failing_checks)
            for private_value in (
                "EXPECTED_PRIVATE_VALUE", "SECRET_ENV_VALUE", "candidate-private-detail",
                secret_path, "feature_value()",
            ):
                assert private_value not in encoded
            assert rejected["result"]["stdout"] == ""
            assert "cwd" not in rejected["result"]["evidence"]
            target.write_text("done\n", encoding="utf-8")
            return {"status": "completed"}

    adapter = RepairAdapter()
    result = Scheduler(
        tmp_path / "run", project, adapter, verifier=verify, max_retries=1
    ).run(manifest=plan)

    assert result["status"] == "completed"
    assert result["milestones"]["feature"]["status"] == "accepted"
    assert adapter.calls == 2
    assert result["milestones"]["feature"]["attempts"][0]["verification_status"] == "rejected"
    assert result["milestones"]["feature"]["attempts"][1]["verification_status"] == "accepted"


def test_retry_after_interruption_keeps_latest_rejected_failure_diagnostic(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "feature.py").write_text("initial\n", encoding="utf-8")
    plan = manifest(
        ["feature-check"],
        [{"id": "feature", "description": "complete feature behavior", "owns": ["feature.py"],
          "depends_on": [], "check_ids": ["feature-check"]}],
    )
    plan["checks"][0]["files"] = {"verify.py": "assert private_expected == 42\n"}

    def verify(_check, snapshot):
        passed = (snapshot / "feature.py").read_text(encoding="utf-8") == "done\n"
        return {
            "passed": passed,
            "exit_code": 0 if passed else 1,
            "stdout": "",
            "stderr": "" if passed else "AssertionError: private_expected is not available",
        }

    class InterruptOnSecondAttempt:
        def implement(self, _milestone, capsule, _failures, attempt):
            if attempt == 1:
                (capsule / "feature.py").write_text("still broken\n", encoding="utf-8")
                return {"status": "completed"}
            raise SystemExit(19)

    scheduler = Scheduler(
        tmp_path / "run", project, InterruptOnSecondAttempt(),
        verifier=verify, max_retries=2,
    )
    with pytest.raises(SystemExit):
        scheduler.run(manifest=plan)
    interrupted = scheduler.status()
    attempts = interrupted["milestones"]["feature"]["attempts"]
    assert attempts[0]["verification_status"] == "rejected"
    assert attempts[1]["status"] == "running"

    class ResumeRepairAdapter:
        def implement(self, _milestone, capsule, failing_checks, attempt):
            assert attempt == 3
            assert [failure["origin"] for failure in failing_checks] == [
                "accepted_snapshot", "rejected_candidate",
            ]
            assert "Python AssertionError observed" in failing_checks[1]["result"]["stderr"]
            assert "private_expected" not in json.dumps(failing_checks)
            (capsule / "feature.py").write_text("done\n", encoding="utf-8")
            return {"status": "completed"}

    resumed = Scheduler(
        tmp_path / "run", project, ResumeRepairAdapter(),
        verifier=verify, max_retries=2,
    ).run(resume=True)

    assert resumed["status"] == "completed"
    attempts = resumed["milestones"]["feature"]["attempts"]
    assert [attempt["status"] for attempt in attempts] == ["completed", "interrupted", "completed"]
    assert attempts[-1]["verification_status"] == "accepted"


def test_retry_branches_from_newest_accepted_snapshot_after_peer_milestone(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "a.py").write_text("initial a\n", encoding="utf-8")
    (project / "b.py").write_text("initial b\n", encoding="utf-8")
    plan = manifest(
        ["a-check", "b-check"],
        [
            {"id": "a", "description": "complete milestone a behavior", "owns": ["a.py"],
             "depends_on": [], "check_ids": ["a-check"]},
            {"id": "b", "description": "complete milestone b behavior", "owns": ["b.py"],
             "depends_on": [], "check_ids": ["b-check"]},
        ],
    )

    def verify(check, snapshot):
        path = snapshot / ("a.py" if check["id"] == "a-check" else "b.py")
        return check_result(path.read_text(encoding="utf-8") == f"{check['id'][0]} done\n")

    class PeerThenRepairAdapter:
        def __init__(self):
            self.a_attempts = 0

        def implement(self, milestone, capsule, failures, attempt):
            if milestone["id"] == "b":
                (capsule / "b.py").write_text("b done\n", encoding="utf-8")
                return {"status": "completed"}
            self.a_attempts += 1
            target = capsule / "a.py"
            if attempt == 1:
                target.write_text("a broken\n", encoding="utf-8")
                return {"status": "completed"}
            assert target.read_text(encoding="utf-8") == "initial a\n"
            assert any(item["origin"] == "rejected_candidate" for item in failures)
            target.write_text("a done\n", encoding="utf-8")
            return {"status": "completed"}

    result = Scheduler(
        tmp_path / "run", project, PeerThenRepairAdapter(), verifier=verify,
        capacity_profile={"selected_concurrency": 2}, max_retries=1,
    ).run(manifest=plan)

    assert result["status"] == "completed"
    assert result["milestones"]["a"]["status"] == "accepted"
    assert result["milestones"]["b"]["status"] == "accepted"
    assert result["milestones"]["a"]["attempts"][-1]["base_snapshot"] == result["milestones"]["b"]["accepted_snapshot"]


def test_failed_worker_after_explicit_input_budget_rejection_is_gated_and_salvaged(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "feature.py").write_text("placeholder\n", encoding="utf-8")
    plan = manifest(
        ["feature-check"],
        [{"id": "feature", "description": "complete feature behavior", "owns": ["feature.py"],
          "depends_on": [], "check_ids": ["feature-check"]}],
    )

    def verify(_check, snapshot):
        return check_result((snapshot / "feature.py").read_text(encoding="utf-8") == "done\n")

    class BudgetLimitedAdapter:
        def implement(self, _milestone, capsule, _failures, _attempt):
            (capsule / "feature.py").write_text("done\n", encoding="utf-8")
            return {
                "status": "failed",
                "exit_code": 1,
                "timed_out": False,
                "requests": [
                    {"status": "completed", "http_status": 200},
                    {"status": "rejected_input_budget", "input_budget_tokens": 100,
                     "estimated_input_tokens": 120, "http_status": 413},
                ],
                "changed_paths": ["feature.py"],
                "unowned_changed_paths": [],
                "model_calls": 1,
                "tool_calls": 2,
            }

    result = Scheduler(
        tmp_path / "run", project, BudgetLimitedAdapter(), verifier=verify, max_retries=0,
    ).run(manifest=plan)

    attempt = result["milestones"]["feature"]["attempts"][0]
    assert result["status"] == "completed"
    assert result["milestones"]["feature"]["status"] == "accepted"
    assert attempt["status"] == "failed"
    assert attempt["budget_terminal_status"] == "rejected_input_budget"
    assert attempt["candidate_salvage_status"] == "passed_frozen_gates"
    assert attempt["recovered_after_worker_failure"] is True
    assert attempt["checks"]["feature-check"]["passed"] is True
    assert any(
        event["event"] == "failed_worker_candidate_salvaged"
        for event in (json.loads(line) for line in (tmp_path / "run" / "events.jsonl").read_text().splitlines())
    )


def test_behaviorally_rejected_budget_candidate_is_reused_on_retry(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "feature.py").write_text("placeholder\n", encoding="utf-8")
    plan = manifest(
        ["feature-check"],
        [{"id": "feature", "description": "complete feature", "owns": ["feature.py"],
          "depends_on": [], "check_ids": ["feature-check"]}],
    )

    def verify(_check, snapshot):
        return check_result((snapshot / "feature.py").read_text(encoding="utf-8") == "done\n")

    class BudgetThenRepairAdapter:
        def implement(self, _milestone, capsule, _failures, attempt):
            target = capsule / "feature.py"
            if attempt == 1:
                target.write_text("draft partial\n", encoding="utf-8")
                return {
                    "status": "failed",
                    "exit_code": 1,
                    "requests": [
                        {"status": "completed", "http_status": 200},
                        {"status": "rejected_input_budget", "http_status": 413},
                    ],
                    "unowned_changed_paths": [],
                }
            assert target.read_text(encoding="utf-8") == "draft partial\n"
            target.write_text("done\n", encoding="utf-8")
            return {"status": "completed"}

    result = Scheduler(
        tmp_path / "run", project, BudgetThenRepairAdapter(), verifier=verify,
        max_retries=1,
    ).run(manifest=plan)
    attempts = result["milestones"]["feature"]["attempts"]

    assert result["status"] == "completed"
    assert attempts[0]["status"] == "failed"
    assert attempts[0]["candidate_salvage_status"] == "rejected_by_frozen_gates"
    assert attempts[0]["rejected_draft"]["file_count"] == 1
    assert attempts[1]["draft_reused_from"]["source_attempt"] == 1
    assert attempts[1]["verification_status"] == "accepted"


def test_failed_late_draft_overlay_leaves_retry_capsule_clean(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    (project / "a.py").write_text("initial a\n", encoding="utf-8")
    (project / "b.py").write_text("initial b\n", encoding="utf-8")
    plan = manifest(
        ["a-check", "b-check"],
        [{"id": "feature", "description": "complete both files", "owns": ["a.py", "b.py"],
          "depends_on": [], "check_ids": ["a-check", "b-check"]}],
    )

    def verify(check, snapshot):
        expected = "a done\n" if check["id"] == "a-check" else "b done\n"
        return check_result((snapshot / f"{check['id'][0]}.py").read_text(encoding="utf-8") == expected)

    write_bytes = Path.write_bytes
    failed_overlay_write = {"done": False}

    def fail_second_overlay_write(path, data):
        if "-draft-" in path.parent.name and path.name == "b.py":
            failed_overlay_write["done"] = True
            raise OSError("simulated late overlay write failure")
        return write_bytes(path, data)

    monkeypatch.setattr(Path, "write_bytes", fail_second_overlay_write)

    class RetryAdapter:
        def implement(self, _milestone, capsule, _failures, attempt):
            a = capsule / "a.py"
            b = capsule / "b.py"
            if attempt == 1:
                a.write_text("draft a\n", encoding="utf-8")
                b.write_text("draft b\n", encoding="utf-8")
                return {"status": "completed"}
            assert failed_overlay_write["done"] is True
            assert a.read_text(encoding="utf-8") == "initial a\n"
            assert b.read_text(encoding="utf-8") == "initial b\n"
            a.write_text("a done\n", encoding="utf-8")
            b.write_text("b done\n", encoding="utf-8")
            return {"status": "completed"}

    result = Scheduler(
        tmp_path / "run", project, RetryAdapter(), verifier=verify, max_retries=1
    ).run(manifest=plan)
    attempts = result["milestones"]["feature"]["attempts"]

    assert result["status"] == "completed"
    assert attempts[0]["rejected_draft"]["file_count"] == 2
    assert "draft_reused_from" not in attempts[1]
    assert attempts[1]["verification_status"] == "accepted"


def test_targeted_resume_correction_is_scoped_and_survives_interruption(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "parent.py").write_text("initial parent\n", encoding="utf-8")
    (project / "child.py").write_text("initial child\n", encoding="utf-8")
    plan = manifest(
        ["parent-check", "child-check"],
        [
            {"id": "parent", "description": "complete parent", "owns": ["parent.py"],
             "depends_on": [], "check_ids": ["parent-check"]},
            {"id": "child", "description": "complete child", "owns": ["child.py"],
             "depends_on": ["parent"], "check_ids": ["child-check"]},
        ],
    )

    def verify(check, snapshot):
        path = "parent.py" if check["id"] == "parent-check" else "child.py"
        return check_result((snapshot / path).read_text(encoding="utf-8") == "done\n")

    class InitialFailureAdapter:
        def implement(self, milestone, capsule, _failures, _attempt):
            assert "guidance_note" not in milestone
            if milestone["id"] == "parent":
                (capsule / "parent.py").write_text("still broken\n", encoding="utf-8")
            return {"status": "completed"}

    run_dir = tmp_path / "run"
    blocked = Scheduler(
        run_dir, project, InitialFailureAdapter(), verifier=verify, max_retries=0
    ).run(manifest=plan)
    assert blocked["milestones"]["parent"]["status"] == "blocked"
    assert blocked["milestones"]["child"]["status"] == "blocked"
    assert blocked["status"] == "blocked"
    assert "completed_at" in blocked
    frozen_hash = blocked["manifest_sha256"]

    note = "Use the documented date shape and keep the parent change narrowly scoped."
    with pytest.raises(SchedulerError, match="exhausted its automatic attempts"):
        Scheduler(run_dir, project, InitialFailureAdapter(), verifier=verify, max_retries=0).run(
            resume=True, correction={"milestone": "child", "note": "do the child"}
        )
    with pytest.raises(SchedulerError, match="1200-byte limit"):
        Scheduler(run_dir, project, InitialFailureAdapter(), verifier=verify, max_retries=0).run(
            resume=True, correction={"milestone": "parent", "note": "€" * 401}
        )
    assert Scheduler(run_dir, project, InitialFailureAdapter(), verifier=verify).status()[
        "milestones"]["parent"]["status"] == "blocked"

    class InterruptGuidedAdapter:
        def implement(self, milestone, _capsule, _failures, _attempt):
            assert milestone["id"] == "parent"
            assert milestone["guidance_note"] == note
            raise SystemExit(17)

    with pytest.raises(SystemExit):
        Scheduler(
            run_dir, project, InterruptGuidedAdapter(), verifier=verify, max_retries=0
        ).run(resume=True, correction={"milestone": "parent", "note": note})

    interrupted = Scheduler(run_dir, project, InitialFailureAdapter(), verifier=verify).status()
    correction_record = interrupted["milestones"]["parent"]["operator_correction"]
    assert interrupted["status"] == "running"
    assert "completed_at" not in interrupted
    assert "reason" not in interrupted["milestones"]["parent"]
    assert correction_record["status"] == "in_progress"
    assert len(interrupted["human_interventions"]) == 1

    class ResumeGuidedAdapter:
        def implement(self, milestone, capsule, _failures, _attempt):
            if milestone["id"] == "parent":
                assert milestone["guidance_note"] == note
                (capsule / "parent.py").write_text("done\n", encoding="utf-8")
            else:
                assert milestone["id"] == "child"
                assert "guidance_note" not in milestone
                (capsule / "child.py").write_text("done\n", encoding="utf-8")
            return {"status": "completed"}

    completed = Scheduler(
        run_dir, project, ResumeGuidedAdapter(), verifier=verify, max_retries=0
    ).run(resume=True)

    parent = completed["milestones"]["parent"]
    assert completed["status"] == "completed"
    assert completed["manifest_sha256"] == frozen_hash
    assert parent["operator_correction"]["status"] == "consumed"
    assert parent["operator_correction"]["outcome"] == "accepted"
    assert parent["failed_attempts"] == 1
    assert len(completed["human_interventions"]) == 1
    intervention = completed["human_interventions"][0]
    assert intervention["kind"] == "operator_correction"
    assert intervention["milestone"] == "parent"
    assert intervention["note"] == note
    assert intervention["attempt"] == 3
    assert intervention["correction_id"] == parent["operator_correction"]["id"]
    assert completed["milestones"]["child"]["status"] == "accepted"
    assert completed["milestones"]["parent"]["attempts"][1]["status"] == "interrupted"
    assert completed["metrics"]["automatic_retries"] == 0
    assert completed["metrics"]["human_interventions"] == 1


@pytest.mark.parametrize(
    "unsafe_outcome", ["timeout", "unowned_change", "exception"]
)
def test_budget_failure_candidate_is_not_salvaged_without_safe_terminal_proof(
    tmp_path, unsafe_outcome
):
    project = tmp_path / "project"
    project.mkdir()
    (project / "feature.py").write_text("placeholder\n", encoding="utf-8")
    plan = manifest(
        ["feature-check"],
        [{"id": "feature", "description": "complete feature behavior", "owns": ["feature.py"],
          "depends_on": [], "check_ids": ["feature-check"]}],
    )

    def verify(_check, snapshot):
        return check_result((snapshot / "feature.py").read_text(encoding="utf-8") == "done\n")

    class UnsafeAdapter:
        def implement(self, _milestone, capsule, _failures, _attempt):
            if unsafe_outcome != "no_changes":
                (capsule / "feature.py").write_text("done\n", encoding="utf-8")
            result = {
                "status": "failed",
                "exit_code": 1,
                "requests": [{"status": "rejected_input_budget"}],
                "unowned_changed_paths": [],
            }
            if unsafe_outcome == "timeout":
                result["timed_out"] = True
            elif unsafe_outcome == "unowned_change":
                (capsule / "unowned.txt").write_text("must not integrate\n", encoding="utf-8")
            else:
                result.pop("requests")
                result["error"] = "worker raised an exception"
            return result

    result = Scheduler(
        tmp_path / "run", project, UnsafeAdapter(), verifier=verify, max_retries=0,
    ).run(manifest=plan)

    attempt = result["milestones"]["feature"]["attempts"][0]
    assert result["status"] == "blocked"
    assert result["milestones"]["feature"]["status"] == "blocked"
    assert attempt["status"] == "failed"
    assert attempt.get("candidate_salvage_status") is None
    assert attempt["verification_status"] == "rejected"
    snapshot = tmp_path / "run" / "snapshots" / result["accepted_snapshot"]
    assert (snapshot / "feature.py").read_text(encoding="utf-8") == "placeholder\n"
    assert not (snapshot / "unowned.txt").exists()
    assert isinstance(attempt.get("failure_reason"), str) and attempt["failure_reason"]


def test_budget_failure_without_owned_changes_is_a_bounded_retry_diagnostic(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "feature.py").write_text("placeholder\n", encoding="utf-8")
    plan = manifest(
        ["feature-check"],
        [{"id": "feature", "description": "complete feature behavior", "owns": ["feature.py"],
          "depends_on": [], "check_ids": ["feature-check"]}],
    )

    def verify(_check, snapshot):
        return check_result((snapshot / "feature.py").read_text(encoding="utf-8") == "done\n")

    class EmptyThenRepairAdapter:
        def implement(self, _milestone, capsule, failures, attempt):
            if attempt == 1:
                return {
                    "status": "failed",
                    "exit_code": 1,
                    "requests": [{"status": "rejected_input_budget"}],
                    "changed_paths": [],
                    "unowned_changed_paths": [],
                }
            status_diagnostic = next(item for item in failures if item["origin"] == "worker_status")
            assert "without owned file changes" in status_diagnostic["result"]["diagnostic"]
            assert len(status_diagnostic["result"]["diagnostic"]) <= 240
            (capsule / "feature.py").write_text("done\n", encoding="utf-8")
            return {"status": "completed"}

    result = Scheduler(
        tmp_path / "run", project, EmptyThenRepairAdapter(),
        verifier=verify, max_retries=1,
    ).run(manifest=plan)

    assert result["status"] == "completed"
    assert result["milestones"]["feature"]["status"] == "accepted"
    attempts = result["milestones"]["feature"]["attempts"]
    assert attempts[0].get("candidate_salvage_status") is None
    assert attempts[0]["failure_reason"]
    assert attempts[1]["verification_status"] == "accepted"


def test_frozen_python_check_is_sandboxed_and_can_import_homebrew_stdlib(tmp_path, monkeypatch):
    sentinel = tmp_path / "unrelated-secret.txt"
    sentinel.write_text("private fixture\n", encoding="utf-8")
    monkeypatch.setenv("HARNESS_SECRET_PROBE", "must-not-be-inherited")
    project = tmp_path / "snapshot"
    project.mkdir()
    (project / "value.txt").write_text("expected\n", encoding="utf-8")
    spec = {
        "id": "python-check",
        "argv": ["python3", "{check_dir}/verify.py"],
        "files": {
            "verify.py": (
                "import json, os, pathlib, sys\n"
                "assert json.loads('{\"ok\": true}')['ok']\n"
                "assert pathlib.Path(os.environ['HARNESS_PROJECT_DIR'], 'value.txt').read_text() == 'expected\\n'\n"
                "assert 'HARNESS_SECRET_PROBE' not in os.environ\n"
                "try:\n    pathlib.Path(os.environ['SENTINEL_PATH']).read_text()\n"
                "except PermissionError:\n    pass\n"
                "else:\n    raise AssertionError('outside sentinel was readable')\n"
                "print(sys.version_info.major)\n"
            )
        },
        "env": {"SENTINEL_PATH": str(sentinel)},
        "timeout_seconds": 10,
    }
    result = run_frozen_check(spec, project, tmp_path / "check-work")

    if "sandbox_apply: Operation not permitted" in result["stderr"]:
        pytest.skip("host policy prevents sandbox-exec from applying a test profile")
    if result.get("evidence", {}).get("signal"):
        pytest.skip("host sandbox aborts the runtime before the check can execute")
    assert result["passed"], result
    assert result["stdout"].strip() == "3"
    assert result["evidence"]["network"] == "denied"


def test_frozen_check_rejects_unsafe_executable_and_path(tmp_path):
    project = tmp_path / "snapshot"
    project.mkdir()
    outside = tmp_path / "outside-check"
    outside.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    outside.chmod(0o755)
    result = run_frozen_check(
        {"id": "unsafe-exec", "argv": [str(outside)]}, project, tmp_path / "check-work"
    )
    assert result["execution_error"]
    assert "outside system and Homebrew" in result["stderr"]

    result = run_frozen_check(
        {"id": "unsafe-path", "argv": ["python3", "{check_dir}/../outside.py"],
         "files": {"../outside.py": "raise SystemExit(0)"}},
        project,
        tmp_path / "safe-check-work",
    )
    assert result["execution_error"]
    assert "Unsafe check path" in result["stderr"]

    sentinel = tmp_path / "outside.txt"
    sentinel.write_text("must not be staged", encoding="utf-8")
    (project / "escape.txt").symlink_to(sentinel)
    result = run_frozen_check(
        {"id": "unsafe-link", "argv": ["python3", "-c", "pass"]},
        project,
        tmp_path / "link-check-work",
    )
    assert result["execution_error"]
    assert "symlink escapes" in result["stderr"]


def test_frozen_check_classifies_signal_termination_as_execution_error(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "harness.check_runner._run_owned_process_group",
        lambda *args, **kwargs: (-6, "", "", False),
    )
    project = tmp_path / "snapshot"
    project.mkdir()
    result = run_frozen_check(
        {"id": "terminated", "argv": ["python3", "-c", "pass"]},
        project,
        tmp_path / "check-work",
    )

    assert result["execution_error"]
    assert result["evidence"]["signal"] == 6
    assert "signal 6" in result["stderr"]


def test_resume_after_noninitial_snapshot_restores_selected_capacity(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    for filename in ("first.py", "second.py", "third.py"):
        (project / filename).write_text("todo\n", encoding="utf-8")

    plan = manifest(
        ["first-check", "second-check", "third-check"],
        [
            {"id": "first", "description": "first milestone", "owns": ["first.py"],
             "depends_on": [], "check_ids": ["first-check"]},
            {"id": "second", "description": "second milestone", "owns": ["second.py"],
             "depends_on": ["first"], "check_ids": ["second-check"]},
            {"id": "third", "description": "third milestone", "owns": ["third.py"],
             "depends_on": ["first"], "check_ids": ["third-check"]},
        ],
    )
    for check, filename in zip(plan["checks"], ("first.py", "second.py", "third.py")):
        check["path"] = filename

    run_dir = tmp_path / "run"
    process = multiprocessing.get_context("fork").Process(
        target=run_two_wave_scheduler, args=(run_dir, project, plan)
    )
    process.start()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        checkpoint_path = run_dir / "checkpoint.json"
        if checkpoint_path.exists():
            checkpoint = json.loads(checkpoint_path.read_text())
            first_accepted = checkpoint["milestones"]["first"]["status"] == "accepted"
            later_running = all(
                checkpoint["milestones"][key]["status"] == "running"
                for key in ("second", "third")
            )
            if first_accepted and later_running:
                break
        if not process.is_alive():
            raise AssertionError("scheduler exited before starting the dependent wave")
        time.sleep(0.02)
    else:
        process.terminate()
        process.join(timeout=5)
        raise AssertionError("scheduler did not reach the second dependent wave")

    saved = json.loads((run_dir / "checkpoint.json").read_text())
    assert saved["accepted_snapshot"] != "initial"
    accepted_name = saved["accepted_snapshot"]
    process.terminate()
    process.join(timeout=5)
    assert not process.is_alive()

    def verify(check, snapshot):
        return check_result((snapshot / check["path"]).read_text() == "done\n")

    resumed = Scheduler(
        run_dir, project, TwoWaveAdapter(resume=True), verifier=verify
    ).run(resume=True)
    assert resumed["status"] == "completed"
    assert resumed["effective_concurrency"] == 2
    assert resumed["milestones"]["second"]["status"] == "accepted"
    assert resumed["milestones"]["third"]["status"] == "accepted"
    assert resumed["milestones"]["first"]["accepted_snapshot"] == accepted_name


def test_retry_discards_only_scheduler_owned_interrupted_baseline(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "feature.py").write_text("done\n", encoding="utf-8")
    plan = manifest(
        ["feature-check"],
        [{"id": "feature", "description": "feature exists", "owns": ["feature.py"],
          "depends_on": [], "check_ids": ["feature-check"]}],
    )
    run_dir = tmp_path / "run"
    process = multiprocessing.get_context("fork").Process(
        target=run_slow_baseline, args=(run_dir, project, plan)
    )
    process.start()
    deadline = time.monotonic() + 10
    marker = run_dir / ".initialization.json"
    while time.monotonic() < deadline:
        if marker.exists():
            break
        if not process.is_alive():
            raise AssertionError("scheduler exited before writing its initialization marker")
        time.sleep(0.02)
    else:
        process.terminate()
        process.join(timeout=5)
        raise AssertionError("scheduler did not enter baseline checking")
    process.terminate()
    process.join(timeout=5)
    assert marker.is_file()
    assert not (run_dir / "checkpoint.json").exists()

    result = Scheduler(
        run_dir, project, ParallelAdapter(), verifier=lambda *_: check_result(True)
    ).run(manifest=plan)
    assert result["status"] == "completed"
    assert result["milestones"]["feature"]["status"] == "already_satisfied"
    assert result["accepted_snapshot"] == "initial"
    assert not marker.exists()


def test_split_rejects_duplicate_sibling_ids_instead_of_dropping_a_check(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "a.py").write_text("todo\n", encoding="utf-8")
    (project / "b.py").write_text("todo\n", encoding="utf-8")
    plan = manifest(
        ["a-check", "b-check"],
        [{"id": "parent", "description": "finish both", "owns": ["a.py", "b.py"],
          "depends_on": [], "check_ids": ["a-check", "b-check"]}],
    )

    class DuplicateSplitAdapter:
        def implement(self, milestone, capsule, failing_checks, attempt):
            return {"status": "failed"}

        def split(self, milestone, failures):
            return [
                {"id": "child", "description": "finish a", "owns": ["a.py"],
                 "check_ids": ["a-check"]},
                {"id": "child", "description": "finish b", "owns": ["b.py"],
                 "check_ids": ["b-check"]},
            ]

    result = Scheduler(
        tmp_path / "run",
        project,
        DuplicateSplitAdapter(),
        verifier=lambda check, snapshot: check_result(
            (snapshot / ("a.py" if check["id"] == "a-check" else "b.py")).read_text() == "done\n"
        ),
        max_retries=0,
        max_split_depth=1,
    ).run(manifest=plan)

    assert result["status"] == "blocked"
    assert result["milestones"]["parent"]["status"] == "blocked"
    assert "child" not in result["milestones"]


def test_verifier_only_milestone_runs_checks_without_dispatching_worker(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "app.py").write_text("ready\n", encoding="utf-8")
    plan = manifest(
        ["browser-flow"],
        [{"id": "browser", "description": "verify browser flow", "owns": [],
          "verifier_only": True, "depends_on": [], "check_ids": ["browser-flow"]}],
    )

    class NeverCalledAdapter:
        def implement(self, *args):
            raise AssertionError("verifier-only milestone must not start a worker")

    result = Scheduler(
        tmp_path / "run", project, NeverCalledAdapter(),
        verifier=lambda *_: check_result(True),
    ).run(manifest=plan)

    assert result["status"] == "completed"
    assert result["milestones"]["browser"]["status"] == "already_satisfied"
    assert result["metrics"]["attempts"] == 0


def test_current_capacity_cap_cannot_exceed_or_inflate_pinned_selection(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    scheduler = Scheduler(
        tmp_path / "run",
        project,
        ParallelAdapter(),
        capacity_profile={"selected_concurrency": 4},
        effective_concurrency_cap=2,
    )
    assert scheduler._capacity() == 2

    lower = Scheduler(
        tmp_path / "run-lower",
        project,
        ParallelAdapter(),
        capacity_profile={"selected_concurrency": 1},
        effective_concurrency_cap=8,
    )
    assert lower._capacity() == 1


def test_resume_lowers_dispatch_to_current_usable_capacity_without_rewriting_pin(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "feature.py").write_text("ready\n", encoding="utf-8")
    plan = manifest(
        ["feature-check"],
        [{"id": "feature", "description": "feature is ready", "owns": ["feature.py"],
          "depends_on": [], "check_ids": ["feature-check"]}],
    )
    profile = {"selected_concurrency": 4, "verified_max_concurrency": 4}
    run_dir = tmp_path / "run"

    initial = Scheduler(
        run_dir,
        project,
        ParallelAdapter(),
        verifier=lambda *_: check_result(True),
        capacity_profile=profile,
        effective_concurrency_cap=3,
    ).run(manifest=plan)
    resumed = Scheduler(
        run_dir,
        project,
        ParallelAdapter(),
        verifier=lambda *_: check_result(True),
        capacity_profile=profile,
        effective_concurrency_cap=1,
    ).run(resume=True)

    assert initial["capacity_profile"] == profile
    assert resumed["capacity_profile"] == profile
    assert resumed["effective_concurrency"] == 1
    assert resumed["effective_concurrency_cap"] == 1
