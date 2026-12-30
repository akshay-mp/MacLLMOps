"""Checks for integration behavior shared by the CLI and scheduler."""
import threading
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from contextlib import redirect_stdout
import io
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from harness.agents import (
    AgentBridge, _generated_check_id, _normalize_critic_check,
    _validate_checks, parse_json_message, project_brief,
)
from harness import controller
from harness import __main__ as cli
from harness.pool import ModelPool
from harness.records import run_path, write_record, read_record
from harness.scheduler import Scheduler


class IntegrationTests(unittest.TestCase):
    def test_runtime_session_totals_counts_only_new_sessions_and_nested_usage(self):
        with TemporaryDirectory() as tmp:
            sessions = Path(tmp) / "sessions"
            old = sessions / "old-session"
            new = sessions / "new-session"
            old.mkdir(parents=True)
            new.mkdir()
            write_record(old / "session-result.json", {
                "model_calls": 9, "tool_calls": 8,
                "usage": {"input_tokens": 900, "output_tokens": 90},
            })
            write_record(new / "session-result.json", {
                "model_calls": 2, "tool_calls": 3, "tool_errors": 1,
                "agent_seconds": 4.25,
                "usage": {"input_tokens": 123, "output_tokens": 45},
            })

            totals = controller._runtime_session_totals(sessions, {"old-session"})

            self.assertEqual(totals["session_count"], 1)
            self.assertEqual(totals["model_requests"], 2)
            self.assertEqual(totals["tool_calls"], 3)
            self.assertEqual(totals["tool_errors"], 1)
            self.assertEqual(totals["input_tokens"], 123)
            self.assertEqual(totals["output_tokens"], 45)
            self.assertEqual(totals["agent_seconds"], 4.25)

    def test_planning_retry_metrics_count_prompt_retries_not_distinct_critic_calls(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            path = run_dir / "model-sessions.jsonl"
            first_checks = [
                {"role": "critic", "purpose": "critic", "check_id": "check-a",
                 "attempt": 1, "model_calls": 1, "event_metrics": {"tool_calls": 0}},
                {"role": "critic", "purpose": "critic", "check_id": "check-b",
                 "attempt": 1, "model_calls": 1, "event_metrics": {"tool_calls": 0}},
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in first_checks), encoding="utf-8")
            metrics = controller._session_totals(
                run_dir, 1.0, {"metrics": {}}, model_session_offset=0,
            )
            self.assertEqual(metrics["planning_retries"], 0)
            self.assertEqual(metrics["invocation_agent"]["planning_retries"], 0)

            with path.open("a", encoding="utf-8") as log:
                log.write(json.dumps({
                    "role": "critic", "purpose": "critic", "check_id": "check-b",
                    "attempt": 2, "model_calls": 1, "event_metrics": {"tool_calls": 0},
                }) + "\n")
            retry_metrics = controller._session_totals(
                run_dir, 1.0, {"metrics": {}}, model_session_offset=0,
            )
            self.assertEqual(retry_metrics["planning_retries"], 1)

            with path.open("a", encoding="utf-8") as log:
                log.write(json.dumps({
                    "role": "planner", "purpose": "task-breaker", "attempt": 1,
                    "model_calls": 1, "event_metrics": {"tool_calls": 0},
                }) + "\n")
            fallback_metrics = controller._session_totals(
                run_dir, 1.0, {"metrics": {}}, model_session_offset=0,
            )
            self.assertEqual(fallback_metrics["planning_retries"], 2)

    def test_model_lease_shares_one_server_then_unloads_before_verification(self):
        lifecycle = []
        @contextmanager
        def server(name):
            lifecycle.append(("start", name))
            try:
                yield name
            finally:
                lifecycle.append(("stop", name))
        pool = ModelPool(server)
        barrier = threading.Barrier(2, timeout=5)
        def work(_):
            with pool.use("qwen") as model:
                barrier.wait()
                return model
        with ThreadPoolExecutor(2) as executor:
            self.assertEqual(list(executor.map(work, range(2))), ["qwen", "qwen"])
        with pool.use("gemma"):
            pass
        pool.close()
        self.assertEqual(lifecycle, [("start", "qwen"), ("stop", "qwen"), ("start", "gemma"), ("stop", "gemma")])

    def test_learning_proposal_uses_generated_sanitized_prompt_and_records_metrics(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / "state"
            run_id = "learn-prompt"
            run_dir = run_path(state, run_id)
            write_record(run_dir / "checkpoint.json", {
                "milestones": [], "secret": "must not enter the model prompt",
            })
            check = {
                "id": "visible",
                "argv": ["python3", "{check_dir}/verify.py"],
                "files": {"verify.py": "assert True\n"},
            }
            case = {
                "id": "feature-case",
                "goal": "Build one bounded feature",
                "seed_files": {},
                "manifest": {
                    "version": 1,
                    "goal": "Build one bounded feature",
                    "checks": [check],
                    "milestones": [{
                        "id": "feature", "description": "Build the feature",
                        "owns": ["feature.py"], "depends_on": [], "check_ids": ["visible"],
                    }],
                },
                "held_out_checks": [{
                    "id": "hidden",
                    "argv": ["python3", "{check_dir}/hidden.py"],
                    "files": {"hidden.py": "assert True\n"},
                }],
            }
            replay_spec = root / "replay.json"
            replay_spec.write_text(json.dumps({
                "version": 1, "frozen_cases": [case], "held_out_cases": [
                    {**case, "id": "held-case"},
                ], "repeats": 2,
            }), encoding="utf-8")
            proposal_text = json.dumps({
                "path": "retry_policy.json",
                "content": '{"max_retries": 1}',
                "rationale": "A replay supports one bounded retry.",
            })
            calls = []

            class RuntimeStub:
                profile = {}

                def session(self, role, prompt, capsule, **kwargs):
                    calls.append((role, prompt, capsule, kwargs))
                    return {
                        "text": proposal_text,
                        "session_id": "proposal-session",
                        "model": "qwen",
                        "model_id": "local/qwen",
                        "model_calls": 2,
                        "model_requests_observed": 2,
                        "tool_calls": 3,
                        "tool_errors": 0,
                        "agent_seconds": 4.5,
                        "exit_code": 0,
                        "requests": [{
                            "reported_input_tokens": 120,
                            "reported_output_tokens": 40,
                        }],
                        "event_metrics": {},
                    }

            runtime = RuntimeStub()

            @contextmanager
            def model_bundle(*_args, **_kwargs):
                yield (
                    {"model": "qwen", "model_id": "qwen-id", "opencode_model_id": "local/qwen",
                     "max_slots": 2},
                    {"recommended_concurrency": 2, "verified_input_budget": 2048},
                    runtime,
                    None,
                )

            captured = {}

            def fake_evaluate(_state, candidate, frozen, held, evaluator, repeats):
                captured.update({
                    "candidate": candidate,
                    "frozen": frozen,
                    "held": held,
                    "evaluator": evaluator,
                    "repeats": repeats,
                })
                return {"decision": "reject", "reproducible_gain": False}

            with patch.object(controller, "_model_bundle", model_bundle), \
                 patch.object(controller, "verify_coding_capacity", return_value={
                     "effective_worker_count": 1, "highest_verified_width": 1,
                 }), \
                 patch.object(controller, "_call", return_value=lambda *_args, **_kwargs: {}), \
                 patch("harness.learning.evaluate_candidate", side_effect=fake_evaluate), \
                 patch("harness.learning_replay.make_scheduler_evaluator", return_value=object()):
                result = controller.improve(state, run_id, "qwen", replay_spec)

            self.assertEqual(len(calls), 1)
            role, prompt, prompt_dir, kwargs = calls[0]
            self.assertEqual(role, "critic")
            self.assertEqual(kwargs["title"], "learning-proposal")
            prompt_data = json.loads(prompt)
            self.assertIn("eligible_artifacts", prompt_data)
            self.assertIn("allowed_paths", prompt_data)
            self.assertNotIn("must not enter the model prompt", prompt)
            candidate = captured["candidate"]
            self.assertEqual(
                (candidate / "artifacts/retry_policy.json").read_text(encoding="utf-8"),
                '{"max_retries": 1}',
            )
            self.assertEqual(captured["repeats"], 2)
            self.assertEqual(result["decision"], "reject")
            metrics = read_record(Path(result["directory"]) / "proposal-session.json")
            self.assertEqual(metrics["model_calls"], 2)
            self.assertEqual(metrics["tool_calls"], 3)
            self.assertEqual(metrics["input_tokens"], 120)
            self.assertEqual(metrics["output_tokens"], 40)

    def test_run_id_cannot_escape_and_records_replace_atomically(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for invalid in ["../outside", ".", "/another", "has space"]:
                with self.assertRaises(ValueError):
                    run_path(root, invalid)
            file = run_path(root, "experiment-1") / "state.json"
            write_record(file, {"stage": 1})
            write_record(file, {"stage": 2})
            self.assertEqual(read_record(file), {"stage": 2})

    def test_planner_brief_skips_secrets_and_unrelated_dependency_tree(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("SHOULD_STAY_PRIVATE")
            (root / "credentials.json").write_text("SHOULD_STAY_PRIVATE")
            (root / "node_modules").mkdir()
            (root / "node_modules/library.js").write_text("unrelated dependency")
            (root / "app.py").write_text("print(41)")
            text = project_brief(root)
            self.assertIn("print(41)", text)
            self.assertNotIn("PRIVATE", text)
            self.assertNotIn("library.js", text)

    def test_parse_planner_response(self):
        self.assertEqual(parse_json_message('```json\n{"milestones": []}\n```'), {"milestones": []})
        with self.assertRaises(ValueError):
            parse_json_message("[]")

    def test_planner_retries_empty_plan_and_finishes_prompt_with_user_goal(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            (project / "app.py").write_text("def greet(): return 'hi'\n")
            run_dir = root / "run"
            run_dir.mkdir()
            messages = []
            responses = iter([
                '{"version":1,"checks":[],"milestones":[]}',
                json.dumps({"version": 1,
                    "checks": [{"id": "legacy", "argv": ["bad"], "files": "discard me"}],
                    "milestones": [{
                    "id": "greeting", "description": "Add a greeting function with the requested output",
                    "owns": ["app.py"], "depends_on": [], "check_ids": ["ignored-legacy-id"],
                }]}),
            ])

            def call(_role, prompt, _capsule, attempt):
                messages.append((attempt, prompt))
                return {"text": next(responses)}

            plan = AgentBridge(call, run_dir).plan("Add a greeting function", project)
            self.assertEqual(len(plan["milestones"]), 1)
            self.assertEqual(plan["checks"], [])
            self.assertEqual(plan["milestones"][0]["check_ids"],
                             [_generated_check_id("greeting")])
            self.assertEqual([attempt for attempt, _ in messages], [1, 2])
            for index, (_, prompt) in enumerate(messages):
                self.assertIn("Project files", prompt)
                self.assertTrue(prompt.rstrip().endswith("Add a greeting function"))
                if index == 0:
                    self.assertIn("Do not return checks, check IDs, verifier code", prompt)
                else:
                    self.assertIn("omit all checks", prompt)

    def test_planner_uses_one_bounded_task_breaker_after_compact_retry_fails(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            run_dir = root / "run"
            run_dir.mkdir()
            messages = []
            outputs = iter([
                '{"version":1,"milestones":[]}',
                '{"version":1,"milestones":[]}',
                json.dumps({"version": 1, "milestones": [{
                    "id": "feature", "description": "Implement a complete public feature",
                    "owns": ["app.py"], "depends_on": [],
                }]}),
            ])

            def call(role, prompt, _capsule, attempt):
                messages.append((role, prompt, attempt))
                return {"text": next(outputs), "model_calls": 1,
                        "event_metrics": {"tool_calls": 0, "tool_errors": 0}}

            bridge = AgentBridge(call, run_dir, config={"role_skills": {
                "planner": "planner guidance", "task-breaker": "task breaker guidance",
            }})
            plan = bridge.plan("Implement the complete requested behavior", project)
            self.assertEqual(len(plan["milestones"]), 1)
            self.assertEqual([call[0] for call in messages], ["planner", "planner", "planner"])
            self.assertIn("task breaker guidance", messages[2][1])
            self.assertIn("Implement the complete requested behavior", messages[2][1])
            rows = [json.loads(line) for line in (run_dir / "model-sessions.jsonl").read_text().splitlines()]
            self.assertEqual([row["purpose"] for row in rows], ["planner", "planner", "task-breaker"])
            self.assertEqual(rows[2]["skill_name"], "task-breaker")
            self.assertRegex(rows[2]["skill_sha256"], r"^[0-9a-f]{64}$")

    def test_critic_retries_misaligned_or_unrunnable_verifier_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            (project / "app.py").write_text("value = 3\n")
            run_dir = root / "run"
            run_dir.mkdir()
            plan = {"version": 1, "checks": [], "milestones": [{
                "id": "feature", "description": "Provide the requested feature output",
                "owns": ["app.py"], "depends_on": [], "check_ids": ["feature-check"],
            }]}
            messages = []
            responses = iter([
                json.dumps({"id": "wrong-id", "python": "assert True\n"}),
                json.dumps({"id": "feature-check", "python": (
                    "import os, sys\n"
                    "sys.path.insert(0, os.environ['HARNESS_PROJECT_DIR'])\n"
                    "from app import value\nassert value == 3\n"
                )}),
            ])

            def call(_role, prompt, _capsule, attempt):
                messages.append((attempt, prompt))
                return {"text": next(responses)}

            checks = AgentBridge(call, run_dir).author_checks("Verify feature output", plan, project)
            self.assertEqual([check["id"] for check in checks], ["feature-check"])
            self.assertEqual(checks[0]["argv"], [sys.executable, "-I", "{check_dir}/verify.py"])
            self.assertIn("assert value == 3", checks[0]["files"]["verify.py"])
            self.assertEqual([attempt for attempt, _ in messages], [1, 2])
            for _, prompt in messages:
                self.assertIn("HARNESS_PROJECT_DIR", prompt)
                self.assertIn('"assigned_check_id":"feature-check"', prompt)
                self.assertIn('"assigned_check_id":"feature-check"', prompt)
                if _ == 2:
                    self.assertIn('"id":"feature-check"', prompt)
                self.assertIn("Verify feature output", prompt)
                self.assertIn('"argv":["node","{check_dir}/verify.cjs"]', prompt)
                self.assertIn("process.execPath", prompt)

    def test_critic_is_called_once_per_milestone_and_accepts_one_legacy_check(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            run_dir = root / "run"
            run_dir.mkdir()
            plan = {"version": 1, "checks": [], "milestones": [
                {"id": "first", "description": "Create the service entry point",
                 "owns": ["app.py"], "depends_on": [], "check_ids": ["first-check"]},
                {"id": "second", "description": "Persist the requested stock behavior",
                 "owns": ["store.py"], "depends_on": ["first"], "check_ids": ["second-check"]},
            ]}
            calls = []
            responses = [
                {"id": "first-check", "python": "assert True\n"},
                {"checks": [{"check_id": "second-check",
                             "argv": ["python3", "{check_dir}/verify.py"],
                             "files": {"{check_dir}/verify.py": "assert True\n"}}]},
            ]

            def call(role, prompt, _capsule, attempt):
                calls.append((role, prompt, attempt))
                return {"text": json.dumps(responses[len(calls) - 1]), "model_calls": 1,
                        "event_metrics": {"tool_calls": 0, "tool_errors": 0}}

            checks = AgentBridge(call, run_dir).author_checks(
                "Build a durable stock service", plan, project,
            )
            self.assertEqual([row[0] for row in calls], ["critic", "critic"])
            self.assertIn('"id":"first"', calls[0][1])
            self.assertNotIn('"id":"second"', calls[0][1])
            self.assertIn('"id":"second"', calls[1][1])
            self.assertEqual([check["id"] for check in checks], ["first-check", "second-check"])
            self.assertEqual(checks[1]["argv"], ["python3", "{check_dir}/verify.py"])

    def test_declarative_jsonl_check_executes_public_stdin_and_detects_response_and_count_errors(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry = root / "cli.py"
            cases = [
                {"request": {"id": "a"}, "expect": {
                    "ok": True, "items": [{"id": "a", "amount": 1}],
                }},
                {"request": {"id": "b"}, "expect": {
                    "ok": True, "items": [{"id": "b", "amount": 1}],
                }},
            ]
            check = _normalize_critic_check({
                "id": "jsonl-check", "jsonl": {"entry": "cli.py", "cases": cases},
            }, "jsonl-check")

            def run_cli(source):
                entry.write_text(source)
                verify_dir = root / "checks"
                verify_dir.mkdir(exist_ok=True)
                verify = verify_dir / "verify.py"
                verify.write_text(check["files"]["verify.py"])
                env = dict(__import__("os").environ)
                env["HARNESS_PROJECT_DIR"] = str(root)
                return subprocess.run(
                    [sys.executable, "-I", str(verify)], cwd=root, env=env,
                    capture_output=True, text=True, timeout=6,
                )

            success = run_cli(
                "import json,sys\n"
                "for line in sys.stdin:\n"
                " item=json.loads(line)\n"
                " print(json.dumps({'ok':True,'items':[{'id':item['id'],'amount':1.0}]}))\n"
            )
            self.assertEqual(success.returncode, 0, success.stderr)
            wrong_response = run_cli(
                "import json,sys\n"
                "for line in sys.stdin:\n"
                " item=json.loads(line)\n"
                " print(json.dumps({'ok':1,'items':[{'id':item['id'],'amount':1.0}]}))\n"
            )
            self.assertNotEqual(wrong_response.returncode, 0)
            wrong_count = run_cli("import sys\nprint('{\"ok\":true,\"items\":[\"a\"]}')\n")
            self.assertNotEqual(wrong_count.returncode, 0)

    def test_worker_prompt_keeps_full_goal_and_adds_repair_skill_only_on_retry(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = []
            results = iter([{"exit_code": 0}, {"exit_code": 0}])

            def call(role, prompt, _capsule, attempt, owned_paths=None):
                calls.append((role, prompt, attempt, owned_paths))
                return next(results)

            bridge = AgentBridge(call, root, config={
                "goal": "Build a public service with durable reservations",
                "role_skills": {"worker": "Implement a focused milestone.",
                                "repair": "Repair only the failed behavior."},
                "worker_skill": "split-builds",
            })
            milestone = {"id": "stock", "description": "Persist one stock operation",
                         "owns": ["stockroom.py"], "check_ids": ["stock-check"]}
            diagnostics = [{"check": {"id": "stock-check"}, "result": {
                "passed": False, "stderr": "Python RuntimeError observed", "stdout": "",
            }}]
            bridge.implement(milestone, root, diagnostics, 1)
            bridge.implement(milestone, root, diagnostics, 2)
            self.assertIn("FULL USER GOAL (scope reference):\nBuild a public service with durable reservations", calls[0][1])
            self.assertIn("ACTIVE MILESTONE (do this now; owned paths and behavior)", calls[0][1])
            self.assertIn("one complete public input-to-output slice", calls[0][1])
            self.assertIn("skill guidance is already loaded in this prompt", calls[0][1])
            self.assertIn("available read, glob, grep, edit, and write tools", calls[0][1])
            self.assertIn("Create the executable public entry point first", calls[0][1])
            self.assertLess(calls[0][1].index("FULL USER GOAL"),
                            calls[0][1].index("ACTIVE MILESTONE"))
            self.assertNotIn("Repair only the failed behavior", calls[0][1])
            self.assertIn("Repair only the failed behavior", calls[1][1])
            self.assertIn("inspect and repair the supplied unaccepted owned-path draft", calls[1][1])
            self.assertIn("Python RuntimeError observed", calls[1][1])
            rows = [json.loads(line) for line in (root / "model-sessions.jsonl").read_text().splitlines()]
            self.assertEqual(rows[0]["skill_name"], "worker+split-builds")
            self.assertEqual(rows[1]["skill_name"], "worker+repair+split-builds")

    def test_critic_boundary_normalizes_observed_schema_and_rejects_unsafe_paths(self):
        source = "import os, sys\nsys.path.insert(0, os.environ['HARNESS_PROJECT_DIR'])\nassert True\n"
        response = {"checks": [{
            "check_id": "clock-format-check",
            "argv": ["python3", "{check_dir}/verify_clock-format-check.py"],
            "files": {"{check_dir}/verify_clock-format-check.py": source},
        }]}
        _validate_checks(response, {"clock-format-check"})
        check = response["checks"][0]
        self.assertEqual(check["id"], "clock-format-check")
        self.assertNotIn("check_id", check)
        self.assertEqual(check["files"], {"verify_clock-format-check.py": source})

        invalid_checks = [
            {"id": "other", "check_id": "clock-format-check", "argv": ["python3", "{check_dir}/v.py"],
             "files": {"{check_dir}/v.py": source}},
            {"check_id": "clock-format-check", "argv": ["python3", "{check_dir}/v.py"],
             "files": {"{check_dir}/v.py": source, "v.py": source}},
            {"check_id": "clock-format-check", "argv": ["python3", "{check_dir}/v.py"],
             "files": {"{check_dir}/../v.py": source}},
            {"check_id": "clock-format-check", "argv": ["python3", "{check_dir}/v.py"],
             "files": {"/tmp/v.py": source}},
        ]
        for item in invalid_checks:
            with self.subTest(files=list(item["files"])):
                with self.assertRaises(ValueError):
                    _validate_checks({"checks": [item]}, {"clock-format-check"})

    def test_setup_failure_is_recorded_and_does_not_leave_a_false_result(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            state = root / "state"
            with patch.object(controller, "_profile", side_effect=FileNotFoundError("profile missing")):
                with self.assertRaises(FileNotFoundError):
                    controller.execute(state, "setup-failure", {
                        "command": "run", "goal": "Add a small feature", "project": project,
                        "model": "qwen",
                    })
            run = state / "runs" / "setup-failure"
            self.assertTrue((run / "result.err").is_file())
            self.assertFalse((run / "result.json").exists())
            self.assertEqual(read_record(run / "result.err")["resume_available"], True)
            self.assertEqual(controller.status(state, "setup-failure")["resume_available"], True)

    def test_resume_retries_a_pre_checkpoint_setup_failure(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            state = root / "state"
            request = {"command": "run", "goal": "Add a small feature", "project": project,
                       "model": "qwen"}
            with patch.object(controller, "_profile", side_effect=FileNotFoundError("profile missing")):
                with self.assertRaises(FileNotFoundError):
                    controller.execute(state, "recoverable", request)

            @contextmanager
            def model_bundle(*_args, **_kwargs):
                yield ({"max_slots": 1, "verified_input_budget": 128},
                       {"recommended_concurrency": 1, "max_verified_input_tokens": 128},
                       type("Runtime", (), {"profile": {}, "calibrated": {}})(), None)

            class SchedulerStub:
                def __init__(self, *_args, **_kwargs):
                    pass

                def run(self, goal=None, manifest=None, resume=False):
                    self_seen.append((goal, resume))
                    return {"status": "completed", "accepted_snapshot": "initial"}

            self_seen = []
            with patch.object(controller, "_model_bundle", model_bundle), \
                 patch.object(controller, "exclusive_runtime", lambda _state: nullcontext()), \
                 patch.object(controller, "verify_coding_capacity", return_value={
                     "effective_worker_count": 1, "highest_verified_width": 1, "widths": {"1": []}
                 }), patch.object(controller, "Scheduler", SchedulerStub):
                result = controller.execute(state, "recoverable", resume=True)

            run = state / "runs" / "recoverable"
            self.assertTrue(result["ok"])
            self.assertEqual(self_seen, [("Add a small feature", False)])
            self.assertFalse((run / "result.err").exists())
            events = [json.loads(line)["event"] for line in (run / "attempts.jsonl").read_text().splitlines()]
            self.assertIn("attempt_failed", events)
            self.assertEqual(events[-1], "attempt_finished")

    def test_repeat_resume_reuses_policy_choice_and_applies_current_safe_gateway_cap(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            state = root / "state"
            snapshots = []
            runtimes = []
            policy_inputs = []
            launch_slots = []
            measured_widths = iter([8, 2, 8])

            class RuntimeStub:
                profile = {}
                calibrated = {}

            @contextmanager
            def model_bundle(*_args, **_kwargs):
                launch_slots.append(_args[3])
                runtime = RuntimeStub()
                runtimes.append(runtime)
                measured = next(measured_widths)
                yield ({"model": "qwen", "model_id": "qwen", "opencode_model_id": "local/qwen",
                        "max_slots": measured, "requested_slots": 4, "verified_input_budget": 128},
                       {"recommended_concurrency": measured, "verified_input_budget": 128},
                       runtime, type("Server", (), {"profile": {
                           "requested_slots": 4, "max_slots": 4,
                           "selected_startup_slots": 4,
                       }})())

            def halve_policy(_source, task, capacity):
                policy_inputs.append((task, capacity))
                return {"workers": max(1, task["requested_workers"] // 2)}

            class SchedulerStub:
                def __init__(self, run_dir, _project, _adapter, capacity_profile=None,
                             effective_concurrency_cap=None, **_kwargs):
                    self.run_dir = run_dir
                    self.capacity_profile = capacity_profile
                    self.cap = effective_concurrency_cap
                    snapshots.append((dict(capacity_profile), effective_concurrency_cap))

                def run(self, goal=None, manifest=None, resume=False):
                    if not resume:
                        write_record(self.run_dir / "checkpoint.json", {
                            "capacity_profile": self.capacity_profile,
                        })
                    return {"status": "completed", "accepted_snapshot": "initial",
                            "metrics": {"automatic_retries": 0, "human_interventions": 0}}

            request = {"command": "run", "goal": "Add a small feature",
                       "project": project, "model": "qwen"}
            with patch.object(controller, "_model_bundle", model_bundle), \
                 patch.object(controller, "verify_coding_capacity", return_value={
                     "effective_worker_count": 6, "highest_verified_width": 6, "widths": {}}), \
                 patch.object(controller, "Scheduler", SchedulerStub), \
                 patch("harness.learning.decide", side_effect=halve_policy):
                controller.execute(state, "repeat-resume", request)
                controller.execute(state, "repeat-resume", resume=True)
                controller.execute(state, "repeat-resume", resume=True)

            self.assertEqual(len(policy_inputs), 1)
            self.assertEqual([profile["selected_concurrency"] for profile, _ in snapshots], [3, 3, 3])
            self.assertEqual([cap for _, cap in snapshots], [3, 2, 3])
            self.assertEqual([runtime.profile["max_slots"] for runtime in runtimes], [3, 2, 3])
            self.assertEqual(launch_slots, [None, 4, 4])
            self.assertEqual(snapshots[0][0]["model_requested_slots"], 4)
            self.assertEqual(snapshots[1][0], snapshots[0][0])
            self.assertEqual(snapshots[2][0], snapshots[0][0])

    def test_run_entrypoint_executes_a_fresh_worker_and_its_generated_check(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            state = root / "state"
            roles = []

            class RuntimeStub:
                profile = {}
                calibrated = {}

                def session(self, role, prompt, capsule, *, owned_paths, title):
                    roles.append(role)
                    if role == "planner":
                        response = {
                            "version": 1,
                            "milestones": [{
                                "id": "write-greeting", "description": "Write greeting.txt",
                                "owns": ["greeting.txt"], "depends_on": [],
                            }],
                        }
                        text = json.dumps(response)
                    elif role == "critic":
                        expected_id = _generated_check_id("write-greeting")
                        response = {"id": expected_id, "python": (
                                "from pathlib import Path\n"
                                "assert Path('greeting.txt').read_text() == 'hello\\n'\n"
                            )}
                        text = json.dumps(response)
                    else:
                        (capsule / owned_paths[0]).write_text("hello\n")
                        text = "Completed the requested file."
                    return {"exit_code": 0, "text": text, "agent_seconds": 0.01,
                            "model_calls": 1, "tool_calls": 1, "tool_errors": 0,
                            "event_metrics": {"text": text, "tool_calls": 1,
                                              "tool_errors": 0, "reported_input_tokens": 8,
                                              "reported_output_tokens": 3}}

            @contextmanager
            def model_bundle(*_args, **_kwargs):
                yield ({"model": "qwen", "model_id": "qwen", "opencode_model_id": "local/qwen",
                        "max_slots": 1, "verified_input_budget": 128},
                       {"recommended_concurrency": 1, "verified_input_budget": 128},
                       RuntimeStub(), None)

            def run_generated_check(spec, snapshot):
                check_dir = root / "check-files"
                check_dir.mkdir(exist_ok=True)
                for name, contents in spec.get("files", {}).items():
                    (check_dir / name).write_text(contents)
                command = [argument.replace("{check_dir}", str(check_dir)) for argument in spec["argv"]]
                completed = subprocess.run(command, cwd=snapshot, capture_output=True, text=True)
                return {"passed": completed.returncode == 0, "exit_code": completed.returncode,
                        "stdout": completed.stdout, "stderr": completed.stderr, "evidence": {}}

            class TestScheduler(Scheduler):
                def __init__(self, *args, **kwargs):
                    kwargs["verifier"] = run_generated_check
                    super().__init__(*args, **kwargs)

            with patch.object(controller, "_model_bundle", model_bundle), \
                 patch.object(controller, "exclusive_runtime", lambda _state: nullcontext()), \
                 patch.object(controller, "verify_coding_capacity", return_value={
                     "effective_worker_count": 1, "highest_verified_width": 1, "widths": {"1": []}
                 }), patch.object(controller, "Scheduler", TestScheduler):
                output = io.StringIO()
                with redirect_stdout(output):
                    exit_code = cli.main([
                        "run", "--state-dir", str(state), "--project", str(project),
                        "--run-id", "greeting-smoke", "Add greeting.txt containing hello",
                    ])

            self.assertEqual(exit_code, 0, output.getvalue())
            self.assertEqual(roles, ["planner", "critic", "worker"])
            result = read_record(state / "runs/greeting-smoke/result.json")
            self.assertEqual(result["status"], "completed")
            totals = result["end_to_end_metrics"]
            self.assertEqual(totals["role_attempts"], {"planner": 1, "critic": 1, "worker": 1})
            self.assertEqual(totals["tool_calls"], 3)
            self.assertEqual(totals["model_calls"], 3)
            self.assertTrue(totals["model_calls_observed"])
            self.assertEqual(result["worker_only_metrics"]["model_calls"], 1)
            self.assertEqual(result["worker_only_metrics"]["tool_calls"], 1)
            self.assertTrue(totals["human_interventions_observed"])
            self.assertEqual(totals["human_interventions"], 0)
            self.assertEqual(totals["lifetime_agent"]["session_count"], 3)
            self.assertEqual(totals["invocation_agent"]["role_attempts"],
                             {"planner": 1, "critic": 1, "worker": 1})
            session_rows = [json.loads(line) for line in (state / "runs/greeting-smoke/model-sessions.jsonl").read_text().splitlines()]
            self.assertEqual([row.get("skill_name") for row in session_rows],
                             ["planner", "critic", "worker+split-builds"])
            for row in session_rows:
                self.assertRegex(row.get("skill_sha256", ""), r"^[0-9a-f]{64}$")
            self.assertEqual([row.get("purpose") for row in session_rows],
                             ["planner", "critic", "worker"])
            self.assertTrue(totals["coding_replay"]["elapsed_seconds_observed"])
            self.assertFalse(totals["coding_replay"]["model_requests_observed"])
            self.assertFalse(totals["calibration"]["model_requests_observed"])
            checkpoint = read_record(state / "runs/greeting-smoke/checkpoint.json")
            accepted = state / "runs/greeting-smoke/snapshots" / checkpoint["accepted_snapshot"]
            self.assertEqual((accepted / "greeting.txt").read_text(), "hello\n")

            class CompletedResumeScheduler:
                def __init__(self, run_dir, *_args, **_kwargs):
                    self.run_dir = Path(run_dir)

                def run(self, goal=None, manifest=None, resume=False):
                    saved_checkpoint = read_record(self.run_dir / "checkpoint.json")
                    return {"status": "completed",
                            "accepted_snapshot": saved_checkpoint["accepted_snapshot"],
                            "metrics": saved_checkpoint["metrics"]}

            resume_output = io.StringIO()
            with patch.object(controller, "exclusive_runtime", lambda _state: nullcontext()), \
                 patch.object(controller, "_model_bundle", model_bundle), \
                 patch.object(controller, "Scheduler", CompletedResumeScheduler), \
                 redirect_stdout(resume_output):
                resume_exit = cli.main([
                    "resume", "--state-dir", str(state), "greeting-smoke",
                ])
            self.assertEqual(resume_exit, 0, resume_output.getvalue())
            resumed = read_record(state / "runs/greeting-smoke/result.json")["end_to_end_metrics"]
            self.assertEqual(resumed["role_attempts"], {"planner": 1, "critic": 1, "worker": 1})
            self.assertEqual(resumed["lifetime_agent"]["session_count"], 3)
            self.assertEqual(resumed["invocation_agent"]["session_count"], 0)
            self.assertEqual(resumed["worker_only_invocation"]["attempts"], 0)
            self.assertEqual(resumed["coding_replay"]["status"], "not_run")
            self.assertGreaterEqual(resumed["wall_seconds"], 0)

    def test_pdf_live_result_is_memoized_per_snapshot_only_within_one_run(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot = root / "snapshot"
            snapshot.mkdir()
            (snapshot / "app.py").write_text("app = True\n")
            class PoolStub:
                closes = 0

                def close(self):
                    self.closes += 1

            pool = PoolStub()
            report = {"passed": False, "gemma_calls": 4, "secret_answer": "never forwarded"}
            with patch.object(controller, "_pdf_verifier_identity", return_value="identity"), \
                 patch.object(controller, "_run_pdf_snapshot", return_value=report) as run_full, \
                 patch("harness.pdf_benchmark.verify_check", return_value={"passed": True}):
                verify = controller._pdf_verifier(root / "state", pool)
                first = verify({"id": "chart_fact"}, snapshot)
                second = verify({"id": "chart_fact_bounded_trace"}, snapshot)

            self.assertEqual(run_full.call_count, 1)
            self.assertEqual(pool.closes, 1)
            self.assertTrue(first["passed"] and second["passed"])
            self.assertNotIn("secret_answer", json.dumps(first))

    def test_pdf_plan_dispatches_ui_repair_behind_independent_browser_gate(self):
        from harness.pdf_benchmark import API_CHECK_IDS, WORKSPACE_CHECK_IDS
        manifest = controller._pdf_manifest("Repair the benchmark")
        browser = next(item for item in manifest["milestones"]
                       if item["id"] == "pdf-browser-flow")
        self.assertEqual(browser["owns"], ["index.html"])
        self.assertIn("browser_flow", browser["check_ids"])
        self.assertNotIn("verifier_only", browser)
        self.assertEqual(len(API_CHECK_IDS), 18)
        self.assertEqual(len(WORKSPACE_CHECK_IDS), 9)
        self.assertEqual(len(manifest["checks"]), 28)

    def test_legacy_resume_recovers_actual_physical_startup_width(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            write_record(run_dir / "model-startup-attempts.json", {
                "requested_slots": 4, "selected_slots": 2,
            })
            self.assertEqual(
                controller._resume_server_slots(run_dir, {"selected_concurrency": 1}), 2
            )
            self.assertEqual(
                controller._resume_server_slots(run_dir, {"model_requested_slots": 4}), 4
            )
