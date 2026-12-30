import json
import os
import tempfile
import uuid
import unittest
from unittest.mock import patch
from pathlib import Path

from harness.learning import evaluate_candidate, initialize, promote_candidate, stage_candidate
from harness.learning_replay import load_replay_spec, make_scheduler_evaluator


DEFAULTS = {
    "runner_policy.py": "def decide(task, capacity):\n    return {'workers': min(task['requested_workers'], capacity['selected_workers'])}\n",
    "retry_policy.json": '{"max_retries": 0}',
    "routing.json": '{"worker": "selected-model"}',
    "worker_instructions.md": "Implement one bounded feature.",
    "skills/split-builds/SKILL.md": "Build a working vertical slice first.",
}


def _case(case_id):
    visible_script = (
        "from pathlib import Path\nimport sys\n"
        "assert Path(sys.argv[1]).is_file(), 'visible-file-missing'\n"
    )
    hidden_script = (
        "from pathlib import Path\nimport sys\n"
        "assert Path(sys.argv[1]).read_text() == 'secret-marker', 'held-out-secret-marker'\n"
    )
    return {
        "id": case_id,
        "goal": "Create result.txt with the required feature output",
        "seed_files": {},
        "manifest": {
            "version": 1,
            "goal": "Create result.txt with the required feature output",
            "checks": [{
                "id": f"visible-{case_id}",
                "argv": ["python3", "{check_dir}/visible.py", "{project_dir}/result.txt"],
                "files": {"visible.py": visible_script},
            }],
            "milestones": [{
                "id": "implement-feature",
                "description": "Create result.txt containing the feature output",
                "owns": ["result.txt"],
                "depends_on": [],
                "check_ids": [f"visible-{case_id}"],
            }],
        },
        "held_out_checks": [{
            "id": f"hidden-{case_id}",
            "argv": ["python3", "{check_dir}/hidden.py", "{project_dir}/result.txt"],
            "files": {"hidden.py": hidden_script},
        }],
    }


class LearningReplayTests(unittest.TestCase):
    def test_trusted_evaluator_uses_policy_and_keeps_held_out_check_out_of_prompts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = root / "state"
            initialize(state, DEFAULTS)
            candidate = stage_candidate(state, {
                "path": "retry_policy.json",
                "content": '{"max_retries": 1}',
                "rationale": "The bounded replay worker succeeds on one retry.",
            })
            spec_path = root / "replay.json"
            spec_path.write_text(json.dumps({
                "version": 1,
                "repeats": 2,
                "frozen_cases": [_case("frozen-feature")],
                "held_out_cases": [_case("held-feature")],
            }), encoding="utf-8")
            frozen, held, repeats = load_replay_spec(spec_path)
            prompts = []

            def worker_call(role, prompt, capsule, attempt=1, owned_paths=None):
                prompts.append(prompt)
                if attempt > 1:
                    (capsule / "result.txt").write_text("secret-marker", encoding="utf-8")
                return {"status": "completed", "tool_calls": 1, "model_calls": 1}

            evidence_path = os.environ.get("LOCAL_HARNESS_LEARNING_REPLAY_EVIDENCE")
            replay_root = (
                Path(evidence_path).parent / f"replay-runs-{uuid.uuid4().hex[:8]}"
                if evidence_path
                else root / "replays"
            )
            evaluator = make_scheduler_evaluator(
                worker_call,
                {"selected_concurrency": 1, "verified_input_budget": 512},
                replay_root,
                allowed_routes={"selected-model"},
                default_route="selected-model",
            )
            def verify_check(check, snapshot):
                target = snapshot / "result.txt"
                if check["id"].startswith("visible-"):
                    passed = target.is_file()
                else:
                    passed = target.is_file() and target.read_text(encoding="utf-8") == "secret-marker"
                return {"passed": passed, "exit_code": 0 if passed else 1, "execution_error": False}

            if os.environ.get("LOCAL_HARNESS_REAL_SANDBOX") == "1":
                report = evaluate_candidate(state, candidate, frozen, held, evaluator, repeats=repeats)
            else:
                with patch("harness.scheduler.Scheduler._run_argv_check", side_effect=verify_check):
                    report = evaluate_candidate(state, candidate, frozen, held, evaluator, repeats=repeats)
            if report["decision"] != "accept":
                diagnostics = []
                for pair in report["paired_results"]:
                    directory = Path(pair["candidate"]["evaluation_directory"])
                    for checkpoint_path in directory.glob("*/scheduler/checkpoint.json"):
                        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                        diagnostics.append({
                            "case": checkpoint_path.parent.parent.name,
                            "baseline": checkpoint.get("baseline"),
                            "attempt_checks": [
                                attempt.get("checks")
                                for state in checkpoint.get("milestones", {}).values()
                                for attempt in state.get("attempts", [])
                            ],
                        })
                if evidence_path:
                    evidence_target = Path(evidence_path)
                    evidence_target.parent.mkdir(parents=True, exist_ok=True)
                    evidence_target.write_text(json.dumps({
                        "kind": "trusted_scheduler_evaluator_live_sandbox_attempt",
                        "decision": report["decision"],
                        "report": report,
                        "check_diagnostics": diagnostics,
                        "worker_prompts_contained_held_out_content": any(
                            "secret-marker" in prompt for prompt in prompts
                        ),
                        "replay_directory": str(replay_root),
                    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                self.fail(json.dumps({"report": report, "check_diagnostics": diagnostics}, indent=2))
            self.assertEqual(report["paired_results"][0]["candidate"]["retries"], 2)
            self.assertEqual(report["paired_results"][0]["candidate"]["tool_calls"], 4)
            self.assertTrue(all("held-out-secret-marker" not in prompt for prompt in prompts))
            self.assertTrue(all("secret-marker" not in prompt for prompt in prompts))
            candidate_run = Path(report["paired_results"][0]["candidate"]["evaluation_directory"])
            session_records = [
                json.loads(line)
                for path in candidate_run.glob("*/sessions/model-sessions.jsonl")
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertTrue(session_records)
            self.assertTrue(all(row["selected_route"] == "selected-model" for row in session_records))
            self.assertEqual(promote_candidate(state, candidate, report), "v0002")
            regression = stage_candidate(state, {
                "path": "retry_policy.json",
                "content": '{"max_retries": 0}',
                "rationale": "Negative replay control.",
            })
            if os.environ.get("LOCAL_HARNESS_REAL_SANDBOX") == "1":
                rejected = evaluate_candidate(state, regression, frozen, held, evaluator, repeats=repeats)
            else:
                with patch("harness.scheduler.Scheduler._run_argv_check", side_effect=verify_check):
                    rejected = evaluate_candidate(state, regression, frozen, held, evaluator, repeats=repeats)
            self.assertEqual(rejected["decision"], "reject")
            if evidence_path:
                evidence = {
                    "kind": "trusted_scheduler_evaluator_integration",
                    "accepted_candidate": report,
                    "rejected_candidate": rejected,
                    "promoted_version": "v0002",
                    "worker_prompts_contained_held_out_content": False,
                    "replay_directory": str(replay_root),
                    "check_execution": (
                        "Real Scheduler sandboxed command checks."
                        if os.environ.get("LOCAL_HARNESS_REAL_SANDBOX") == "1"
                        else "Scheduler check method patched in the unit test because sandbox-exec is denied in this environment."
                    ),
                }
                target = Path(evidence_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
