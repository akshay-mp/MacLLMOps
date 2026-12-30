# mac-agent-harness/tests/test_learning.py
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from harness.scheduler import Scheduler
from harness.learning import (
    LearningError,
    active_version,
    decide,
    evaluate_candidate,
    initialize,
    load_run_artifacts,
    pin_run,
    promote_candidate,
    propose_change,
    rollback,
    stage_candidate,
)


DEFAULTS = {
    "runner_policy.py": (
        "def decide(task, capacity):\n"
        "    workers = min(task['requested_workers'], capacity['selected_workers'])\n"
        "    return {'workers': workers}\n"
    ),
    "retry_policy.json": '{"max_retries": 2}',
    "routing.json": '{"planner": "qwen"}',
    "worker_instructions.md": "Use one bounded milestone.",
    "skills/split-builds/SKILL.md": "Run a focused check after each change.",
}


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.state = Path(self.temporary.name) / "state"
        initialize(self.state, DEFAULTS)

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def replay_result(accepted=1, interventions=1, seconds=10, success=True, case_ids=("frozen-1", "held-1")):
        return {
            "checks_complete": True,
            "accepted_milestones": accepted,
            "interventions": interventions,
            "wall_seconds": seconds,
            "tool_calls": 1,
            "retries": 0,
            "case_results": [
                {"id": case_id, "checks": {"protected": success, "target": success}}
                for case_id in case_ids
            ],
        }

    def evaluator_with(self, candidate_result, baseline_result=None):
        baseline_result = baseline_result or self.replay_result()

        def evaluator(version, cases, repeat):
            result = candidate_result if "candidate-" in str(version) else baseline_result
            return {**result, "case_results": [
                {
                    "id": case["id"],
                    "checks": dict(result["case_results"][index % len(result["case_results"])]["checks"]),
                }
                for index, case in enumerate(cases)
            ]}

        return evaluator

    def test_new_run_pin_survives_promotion_and_resume(self):
        self.assertEqual(pin_run(self.state, "run-a"), "v0001")
        self.assertEqual(load_run_artifacts(self.state, "run-a")["retry_policy.json"], '{"max_retries": 2}')
        candidate = stage_candidate(
            self.state,
            {
                "path": "retry_policy.json",
                "content": '{"max_retries": 3}',
                "rationale": "A verified replay benefited from one extra repair.",
            },
        )
        report = evaluate_candidate(
            self.state,
            candidate,
            [{"id": "frozen-1"}],
            [{"id": "held-1"}],
            self.evaluator_with(self.replay_result(interventions=0)),
        )
        self.assertEqual(report["decision"], "accept")
        self.assertEqual(promote_candidate(self.state, candidate, report), "v0002")
        self.assertEqual(active_version(self.state), "v0002")
        self.assertEqual(pin_run(self.state, "run-a"), "v0001")
        self.assertEqual(pin_run(self.state, "run-b"), "v0002")

    def test_resume_rejects_tampered_run_pin(self):
        self.assertEqual(pin_run(self.state, "run-pinned"), "v0001")
        pin_path = self.state / "runs/run-pinned/version.json"
        pin = json.loads(pin_path.read_text(encoding="utf-8"))
        pin["manifest_hash"] = "0" * 64
        pin_path.write_text(json.dumps(pin), encoding="utf-8")
        with self.assertRaises(LearningError):
            pin_run(self.state, "run-pinned")
        with self.assertRaises(LearningError):
            load_run_artifacts(self.state, "run-pinned")

    def test_failed_check_rejects_candidate(self):
        candidate = stage_candidate(
            self.state,
            {"path": "retry_policy.json", "content": '{"max_retries": 1}', "rationale": "test"},
        )

        evaluator = self.evaluator_with(self.replay_result(success=False))
        report = evaluate_candidate(self.state, candidate, [{"id": "frozen-1"}], [{"id": "held-1"}], evaluator)
        self.assertEqual(report["decision"], "reject")
        with self.assertRaises(LearningError):
            promote_candidate(self.state, candidate, report)

    def test_reproducible_time_gain_cannot_offset_more_human_interventions(self):
        candidate = stage_candidate(
            self.state,
            {"path": "retry_policy.json", "content": '{"max_retries": 3}', "rationale": "test"},
        )
        baseline = self.replay_result(interventions=1, seconds=10)
        faster_but_more_interventions = self.replay_result(interventions=2, seconds=1)
        report = evaluate_candidate(
            self.state,
            candidate,
            [{"id": "frozen-1"}],
            [{"id": "held-1"}],
            self.evaluator_with(faster_but_more_interventions, baseline),
        )
        self.assertFalse(report["reproducible_gain"])
        self.assertEqual(report["decision"], "reject")

    def test_agent_cannot_propose_core_or_evaluator_file(self):
        def proposer(prompt):
            self.assertIn("history", prompt)
            return {"path": "evaluator.py", "content": "pass", "rationale": "bypass"}

        with self.assertRaises(LearningError):
            propose_change(proposer, [{"milestone": "x", "secret": "filtered"}], DEFAULTS)

    def test_policy_interpreter_applies_worker_and_input_budgets(self):
        source = (
            "def decide(task, capacity):\n"
            "    workers = min(task['requested_workers'], capacity['selected_workers'])\n"
            "    if task['estimated_input'] > capacity['input_budget']:\n"
            "        workers = 1\n"
            "    return {'workers': workers, 'retry': 'bounded'}\n"
        )
        self.assertEqual(
            decide(
                source,
                {"requested_workers": 4, "estimated_input": 1000},
                {"selected_workers": 2, "input_budget": 2000},
            ),
            {"workers": 2, "retry": "bounded"},
        )
        self.assertEqual(
            decide(
                source,
                {"requested_workers": 4, "estimated_input": 3000},
                {"selected_workers": 2, "input_budget": 2000},
            ),
            {"workers": 1, "retry": "bounded"},
        )

    def test_policy_rejects_imports_and_attribute_access(self):
        with self.assertRaises(LearningError):
            decide("import os\ndef decide(task, capacity):\n    return {}", {}, {})
        with self.assertRaises(LearningError):
            decide(
                "def decide(task, capacity):\n    return {'x': task.get('x')}\n",
                {},
                {},
            )

    def test_policy_if_branch_preserves_assignments_and_returns(self):
        source = (
            "def decide(task, capacity):\n"
            "    workers = min(task['requested_workers'], capacity['selected_workers'])\n"
            "    if task['large']:\n"
            "        workers = 1\n"
            "        result = {'workers': workers}\n"
            "    else:\n"
            "        result = {'workers': workers}\n"
            "    return result\n"
        )
        self.assertEqual(
            decide(source, {"requested_workers": 4, "large": False}, {"selected_workers": 2}),
            {"workers": 2},
        )
        self.assertEqual(
            decide(source, {"requested_workers": 4, "large": True}, {"selected_workers": 2}),
            {"workers": 1},
        )

    def test_policy_rejects_unbounded_string_and_number_operations(self):
        for source in (
            "def decide(task, capacity):\n    return {'x': 'a' * 1000000}\n",
            "def decide(task, capacity):\n    return {'x': 1000000000 * 1000000000}\n",
            "def decide(task, capacity):\n    while True:\n        pass\n    return {}\n",
        ):
            with self.subTest(source=source), self.assertRaises(LearningError):
                decide(source, {}, {})

    def test_evaluation_requires_frozen_and_held_out_evidence(self):
        candidate = stage_candidate(
            self.state,
            {"path": "retry_policy.json", "content": '{"max_retries": 3}', "rationale": "test"},
        )
        evaluator = self.evaluator_with(self.replay_result(interventions=0))
        with self.assertRaises(LearningError):
            evaluate_candidate(self.state, candidate, [{"id": "frozen-1"}], [], evaluator)

    def test_manifest_rejects_missing_hash_and_extra_file(self):
        version = self.state / "learning/versions/v0001"
        manifest_path = version / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["artifacts"].pop("routing.json")
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaises(LearningError):
            active_version(self.state)

        clean_state = Path(self.temporary.name) / "clean-state"
        initialize(clean_state, DEFAULTS)
        extra = clean_state / "learning/versions/v0001/artifacts/evaluator.py"
        extra.write_text("pass")
        with self.assertRaises(LearningError):
            active_version(clean_state)

    def test_loaded_artifacts_follow_active_version_and_validate_hashes(self):
        from harness.learning import load_artifacts

        self.assertEqual(pin_run(self.state, "run-a"), "v0001")
        self.assertEqual(load_artifacts(self.state)["retry_policy.json"], '{"max_retries": 2}')
        candidate = stage_candidate(
            self.state,
            {"path": "retry_policy.json", "content": '{"max_retries": 3}', "rationale": "test"},
        )
        report = evaluate_candidate(
            self.state, candidate, [{"id": "frozen-1"}], [{"id": "held-1"}],
            self.evaluator_with(self.replay_result(interventions=0)),
        )
        promote_candidate(self.state, candidate, report)
        self.assertEqual(load_artifacts(self.state)["retry_policy.json"], '{"max_retries": 3}')
        self.assertEqual(load_artifacts(self.state, "v0001")["retry_policy.json"], '{"max_retries": 2}')
        self.assertEqual(load_run_artifacts(self.state, "run-a")["retry_policy.json"], '{"max_retries": 2}')

    def test_scheduler_replays_use_candidate_retry_policy_for_frozen_and_held_out(self):
        from harness.learning import load_artifacts

        state = Path(self.temporary.name) / "retry-state"
        defaults = {**DEFAULTS, "retry_policy.json": '{"max_retries": 0}'}
        initialize(state, defaults)
        candidate = stage_candidate(
            state,
            {"path": "retry_policy.json", "content": '{"max_retries": 1}', "rationale": "One bounded retry completes this feature."},
        )
        frozen = [{"id": "frozen", "path": "frozen.txt"}]
        held_out = [{"id": "held-out", "path": "held-out.txt"}]

        class DeterministicWorker:
            def implement(self, milestone, capsule, failing_checks, attempt):
                if attempt > 1:
                    (capsule / milestone["owns"][0]).write_text("implemented\n")
                return {"status": "completed", "tool_calls": 1}

        def replay(artifacts, cases, repeat):
            retry_policy = json.loads((artifacts / "retry_policy.json").read_text())
            case_results = []
            accepted = 0
            interventions = 0
            tool_calls = 0
            retries = 0
            start = time.monotonic()
            for case in cases:
                root = Path(self.temporary.name) / f"replay-{artifacts.parent.name}-{repeat}-{case['id']}"
                root.mkdir()
                manifest = {
                    "version": 1,
                    "goal": f"Create {case['path']}",
                    "checks": [{"id": "feature", "argv": ["unused"], "files": {}}],
                    "milestones": [{"id": "feature", "description": "Create the requested file", "owns": [case["path"]], "depends_on": [], "check_ids": ["feature"]}],
                }
                scheduler = Scheduler(
                    Path(self.temporary.name) / f"scheduler-{artifacts.parent.name}-{repeat}-{case['id']}",
                    root,
                    DeterministicWorker(),
                    verifier=lambda _check, snapshot, relative=case["path"]: {
                        "passed": (snapshot / relative).is_file(),
                        "exit_code": 0 if (snapshot / relative).is_file() else 1,
                    },
                    max_retries=retry_policy["max_retries"],
                )
                result = scheduler.run(manifest=manifest)
                status = result["milestones"]["feature"]["status"]
                passed = status == "accepted"
                accepted += int(passed)
                metrics = result["metrics"]
                tool_calls += metrics["tool_calls"]
                retries += metrics["automatic_retries"]
                case_results.append({"id": case["id"], "checks": {"feature": passed}})
            return {
                "checks_complete": True,
                "accepted_milestones": accepted,
                "interventions": interventions,
                "wall_seconds": max(0.001, time.monotonic() - start),
                "tool_calls": tool_calls,
                "retries": retries,
                "case_results": case_results,
            }

        report = evaluate_candidate(state, candidate, frozen, held_out, replay, repeats=2)
        self.assertEqual(report["decision"], "accept")
        self.assertEqual(report["paired_results"][0]["baseline"]["retries"], 0)
        self.assertEqual(report["paired_results"][0]["candidate"]["retries"], 2)
        self.assertEqual(report["paired_results"][0]["candidate"]["tool_calls"], 4)
        self.assertEqual(promote_candidate(state, candidate, report), "v0002")
        promoted = load_artifacts(state)
        self.assertEqual(json.loads(promoted["retry_policy.json"])["max_retries"], 1)

        regression = stage_candidate(
            state,
            {"path": "retry_policy.json", "content": '{"max_retries": 0}', "rationale": "Regression control."},
        )
        rejected = evaluate_candidate(state, regression, frozen, held_out, replay, repeats=2)
        self.assertEqual(rejected["decision"], "reject")
        active_after_promotion = active_version(state)
        self.assertEqual(rollback(state, "v0001"), "v0001")
        evidence_path = os.environ.get("LOCAL_HARNESS_LEARNING_EVIDENCE")
        if evidence_path:
            evidence = {
                "kind": "deterministic_scheduler_learning_replay",
                "scope": "Offline integration with the real Scheduler and a deterministic local worker adapter.",
                "candidate_report": report,
                "negative_candidate_report": rejected,
                "promoted_version": "v0002",
                "active_after_promotion": active_after_promotion,
                "rollback_target": "v0001",
                "active_after_rollback": active_version(state),
                "frozen_and_held_out_case_ids": ["frozen", "held-out"],
                "repeats": 2,
                "worker_adapter": "deterministic first-attempt failure, second-attempt feature file write",
            }
            target = Path(evidence_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def test_report_rejects_tampering(self):
        candidate = stage_candidate(
            self.state,
            {"path": "retry_policy.json", "content": '{"max_retries": 3}', "rationale": "test"},
        )
        evaluator = self.evaluator_with(self.replay_result(interventions=0))
        report = evaluate_candidate(
            self.state, candidate, [{"id": "frozen-1"}], [{"id": "held-1"}], evaluator
        )
        report["paired_results"][0]["candidate"]["interventions"] = 99
        with self.assertRaises(LearningError):
            promote_candidate(self.state, candidate, report)

    def test_rollback_restores_prior_immutable_version(self):
        candidate = stage_candidate(
            self.state,
            {"path": "retry_policy.json", "content": '{"max_retries": 3}', "rationale": "test"},
        )
        report = evaluate_candidate(
            self.state,
            candidate,
            [{"id": "f"}],
            [{"id": "h"}],
            self.evaluator_with(self.replay_result(interventions=0)),
        )
        promote_candidate(self.state, candidate, report)
        self.assertEqual(rollback(self.state, "v0001"), "v0001")
        self.assertEqual(active_version(self.state), "v0001")


if __name__ == "__main__":
    unittest.main()
