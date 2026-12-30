"""Offline regression coverage for Pi RPC episodes and trusted checking."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import hashlib
from unittest.mock import patch

from pi_modal.rpc import PiRpcClient, PiRpcTimeout
from pi_modal.workflow import EpisodeError, _frozen_check, run_episode


FAKE_PI = r'''
import json, os, sys
for line in sys.stdin:
    command = json.loads(line)
    ident, kind = command.get("id"), command.get("type")
    if kind == "get_state":
        print(json.dumps({"id": ident, "type": "response", "command": kind,
                          "success": True, "data": {"isStreaming": False}}), flush=True)
    elif kind == "prompt":
        message = {"role":"assistant", "timestamp":7, "api":"openai-completions",
                   "provider":"pi_modal", "model":"qwen38-pi-candidate",
                   "usage":{"input":0,"output":0}}
        print(json.dumps({"type":"message_start", "message":message}), flush=True)
        print(json.dumps({"type":"message_update",
                          "assistantMessageEvent":{"type":"text_start"}}), flush=True)
        print(json.dumps({"type":"message_update",
                          "assistantMessageEvent":{"type":"text_delta","delta":"Ready"}}), flush=True)
        print(json.dumps({"id": ident, "type": "response", "command": kind,
                          "success": True, "data": {"disposition": "started"}}), flush=True)
        print(json.dumps({"type":"message_update",
                          "assistantMessageEvent":{"type":"text_delta","delta":"!"}}), flush=True)
        print(json.dumps({"type":"message_update",
                          "assistantMessageEvent":{"type":"text_end","content":"Ready!"}}), flush=True)
        print(json.dumps({"type":"message_end", "message":{**message,
                          "usage":{"input":7,"output":3,"totalTokens":10},
                          "stopReason":"stop","content":[{"type":"text","text":"Ready!"}]}}), flush=True)
        print(json.dumps({"type":"agent_end", "willRetry":False}), flush=True)
        print(json.dumps({"type":"agent_settled", "aborted":False}), flush=True)
    elif kind == "abort":
        print(json.dumps({"id": ident, "type":"response", "command":kind,"success":True}), flush=True)
'''


HANGING_PI = r'''
import json, sys, time
for line in sys.stdin:
    command=json.loads(line)
    kind=command.get("type")
    if kind == "get_state":
        print(json.dumps({"id":command["id"],"type":"response","command":kind,
                          "success":True,"data":{"isStreaming":False}}),flush=True)
    elif kind == "prompt":
        print(json.dumps({"id":command["id"],"type":"response","command":kind,
                          "success":True,"data":{"disposition":"started"}}),flush=True)
        time.sleep(30)
'''


PROVIDER_FAILURE_PI = r'''
import json, sys
for line in sys.stdin:
    command=json.loads(line)
    kind=command.get("type")
    if kind == "get_state":
        print(json.dumps({"id":command["id"],"type":"response","command":kind,
                          "success":True,"data":{"isStreaming":False}}),flush=True)
    elif kind == "prompt":
        print(json.dumps({"id":command["id"],"type":"response","command":kind,
                          "success":True,"data":{"disposition":"started"}}),flush=True)
        print(json.dumps({"type":"message_end","message":{"role":"assistant",
                          "stopReason":"error","errorMessage":"upstream secret diagnostic"}}),flush=True)
        print(json.dumps({"type":"agent_end","messages":[{"role":"assistant",
                          "stopReason":"error"}],"willRetry":False}),flush=True)
        print(json.dumps({"type":"agent_settled","aborted":False}),flush=True)
'''


RPC_FAILURE_PI = r'''
import json, sys
for line in sys.stdin:
    command=json.loads(line)
    print(json.dumps({"id":command["id"],"type":"response","command":command["type"],
                      "success":False,"error":"upstream secret diagnostic"}),flush=True)
'''


TOOL_TIMING_PI = r'''
import json, sys, time
for line in sys.stdin:
    command=json.loads(line)
    kind=command.get("type")
    if kind == "get_state":
        print(json.dumps({"id":command["id"],"type":"response","command":kind,
                          "success":True,"data":{"isStreaming":False}}),flush=True)
    elif kind == "prompt":
        print(json.dumps({"id":command["id"],"type":"response","command":kind,
                          "success":True,"data":{"disposition":"started"}}),flush=True)
        def event(value): print(json.dumps(value), flush=True)
        event({"type":"message_update","assistantMessageEvent":{"type":"start"}})
        event({"type":"tool_execution_start","toolCallId":"one","toolName":"read"})
        time.sleep(0.01)
        event({"type":"tool_execution_end","toolCallId":"one","isError":False})
        time.sleep(0.01)
        event({"type":"message_update","assistantMessageEvent":{"type":"text_delta","delta":"one result"}})
        event({"type":"tool_execution_start","toolCallId":"two","toolName":"edit"})
        time.sleep(0.01)
        event({"type":"tool_execution_end","toolCallId":"two","isError":False})
        time.sleep(0.01)
        event({"type":"message_update","assistantMessageEvent":{"type":"start"}})
        event({"type":"message_update","assistantMessageEvent":{"type":"done"}})
        event({"type":"message_end","message":{"role":"assistant","stopReason":"stop"}})
        event({"type":"agent_settled","aborted":False})
'''


TOOL_WITHOUT_FOLLOWUP_PI = r'''
import json, sys, time
for line in sys.stdin:
    command=json.loads(line)
    kind=command.get("type")
    if kind == "get_state":
        print(json.dumps({"id":command["id"],"type":"response","command":kind,
                          "success":True,"data":{"isStreaming":False}}),flush=True)
    elif kind == "prompt":
        print(json.dumps({"id":command["id"],"type":"response","command":kind,
                          "success":True,"data":{"disposition":"started"}}),flush=True)
        print(json.dumps({"type":"tool_execution_start","toolCallId":"one"}),flush=True)
        time.sleep(0.01)
        print(json.dumps({"type":"tool_execution_end","toolCallId":"one"}),flush=True)
        print(json.dumps({"type":"agent_settled","aborted":False}),flush=True)
'''


ACTIVE_TOOL_BUDGET_PI = r'''
import json, sys, time
for line in sys.stdin:
    command=json.loads(line)
    kind=command.get("type")
    if kind == "get_state":
        print(json.dumps({"id":command["id"],"type":"response","command":kind,
                          "success":True,"data":{"isStreaming":False}}),flush=True)
    elif kind == "prompt":
        print(json.dumps({"id":command["id"],"type":"response","command":kind,
                          "success":True,"data":{"disposition":"started"}}),flush=True)
        print(json.dumps({"type":"message_update","assistantMessageEvent":
                          {"type":"toolcall_end","toolCall":{"id":"t1"}}}),flush=True)
        print(json.dumps({"type":"tool_execution_start","toolCallId":"t1"}),flush=True)
        time.sleep(30)
'''


def _factory(script: str, records: list[dict] | None = None):
    spawned = []

    def start(argv, **kwargs):
        process = subprocess.Popen([sys.executable, "-u", "-c", script], **kwargs)
        spawned.append(process)
        if records is not None:
            agent_dir = Path(kwargs["env"]["PI_CODING_AGENT_DIR"])
            records.append({"argv": argv, "env": kwargs["env"], "pid": process.pid,
                            "models": json.loads((agent_dir / "models.json").read_text()),
                            "settings": json.loads((agent_dir / "settings.json").read_text())})
        return process

    return start, spawned


def _task():
    return {"task_id": "episode-1", "prompt": "Implement the feature.",
            "owned_paths": ["solution.py"], "public_check": ["python", "public.py"],
            "verifier": ["python", "verify.py"]}


class PiRpcTests(unittest.TestCase):
    def test_metrics_use_pi16_assistant_boundaries_and_generation_deltas(self):
        client = object.__new__(PiRpcClient)
        client._lock = threading.Lock()
        client._first_prompt_sent_at = None
        message = {"role": "assistant", "timestamp": 1000, "api": "openai-completions",
                   "provider": "pi_modal", "model": "qwen38-pi-candidate"}
        client._observed_events = [
            ({"type": "message_start", "message": {"role": "user", "timestamp": 999}}, 9.0),
            ({"type": "message_start", "message": message}, 10.0),
            ({"type": "message_update", "assistantMessageEvent": {"type": "text_start"}}, 10.1),
            ({"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "delta": "first"}}, 11.0),
            ({"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "delta": "second"}}, 12.0),
            ({"type": "message_end", "message": {**message, "usage": {"output": 2}}}, 13.0),
        ]

        metrics = client.generation_metrics

        self.assertEqual(metrics["generated_tokens"], 2)
        self.assertEqual(metrics["provider_message_intervals"], [{
            "start_monotonic": 10.0, "end_monotonic": 13.0,
            "duration_seconds": 3.0, "generation_evidence": "delta", "stream_delta_count": 2,
        }])
        self.assertEqual(metrics["provider_request_intervals"], [{
            "start_monotonic": 11.0, "end_monotonic": 12.0, "duration_seconds": 1.0,
        }])

    def test_metrics_reject_unmatched_and_non_generating_assistant_messages(self):
        client = object.__new__(PiRpcClient)
        client._lock = threading.Lock()
        client._first_prompt_sent_at = None
        message = {"role": "assistant", "timestamp": 1000, "api": "openai-completions",
                   "provider": "pi_modal", "model": "qwen38-pi-candidate"}
        client._observed_events = [
            ({"type": "message_start", "message": message}, 1.0),
            ({"type": "message_end", "message": {**message, "timestamp": 1001,
                                                      "usage": {"output": 50}}}, 2.0),
            ({"type": "message_start", "message": {**message, "timestamp": 1002}}, 3.0),
            ({"type": "message_end", "message": {**message, "timestamp": 1002,
                                                      "usage": {"output": 0}}}, 4.0),
            ({"type": "message_start", "message": {"role": "user", "timestamp": 1003}}, 5.0),
            ({"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "delta": "ignored"}}, 6.0),
            ({"type": "message_end", "message": {"role": "user", "timestamp": 1003,
                                                      "usage": {"output": 20}}}, 7.0),
        ]

        metrics = client.generation_metrics

        self.assertEqual(metrics["generated_tokens"], 50)
        self.assertEqual(metrics["provider_request_intervals"], [])
        self.assertEqual(metrics["provider_message_intervals"], [])

    def test_commands_correlate_ids_and_settles_on_actual_idle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = []
            start, processes = _factory(FAKE_PI, records)
            client = PiRpcClient(workspace=root, model="qwen38-pi-candidate", base_url="http://127.0.0.1:1234/v1",
                                 api_key="short-token", agent_dir=root / "agent", timeout_seconds=2,
                                 executable=[sys.executable, "fake"], process_factory=start)
            self.assertEqual(records[0]["argv"][-2:], ["--model", "qwen38-pi-candidate"])
            model = json.loads((root / "agent" / "models.json").read_text())["providers"]["pi_modal"]["models"][0]
            self.assertEqual(model["id"], "qwen38-pi-candidate")
            self.assertEqual(model["contextWindow"], 16384)
            settings = json.loads((root / "agent" / "settings.json").read_text())
            self.assertEqual(settings["compaction"], {"enabled": True, "reserveTokens": 2048,
                                                       "keepRecentTokens": 6000})
            result = client.prompt_and_wait("work")
            self.assertTrue(result["settled"])
            self.assertFalse(result["final_state"]["isStreaming"])
            self.assertEqual(client.generation_metrics["generated_tokens"], 3)
            self.assertEqual(len(client.generation_metrics["provider_intervals_seconds"]), 1)
            stream = client.generation_metrics["provider_request_intervals"][0]
            self.assertGreater(stream["end_monotonic"], stream["start_monotonic"])
            self.assertEqual(len(client.generation_metrics["provider_message_intervals"]), 1)
            self.assertIsNone(client.generation_metrics["time_to_first_tool_call_seconds"])
            self.assertEqual(client.generation_metrics["post_tool_wait_seconds"], [])
            self.assertEqual([event["type"] for event in client.events if event.get("type") == "agent_settled"],
                             ["agent_settled"])
            client.close()
            self.assertIsNotNone(processes[0].poll())

    def test_episode_coaches_once_after_public_failure_and_final_check_is_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "solution.py").write_text("answer = 42\n", encoding="utf-8")
            records = []
            start, processes = _factory(FAKE_PI, records)
            checks = []
            outcomes = [False, True, True]

            def check(argv, *, cwd, timeout_seconds):
                checks.append((argv, cwd, timeout_seconds))
                ok = outcomes.pop(0)
                return {"passed": ok, "exit_code": 0 if ok else 1,
                        "stdout": "public output", "stderr": "public failure" if not ok else ""}

            evidence = []
            def coach(data):
                evidence.append(data)
                return "Check the edge case before changing another file." * 30

            result = run_episode(task=_task(), workspace=root, model="test/model",
                                 base_url="http://127.0.0.1:1234/v1", api_key="short-token",
                                 timeout_seconds=3, check_runner=check, coach=coach,
                                 pi_executable=[sys.executable, "fake"], process_factory=start)
            self.assertEqual(result["status"], "verified")
            self.assertFalse(result["first_pass"])
            self.assertTrue(result["verified"])
            self.assertTrue(result["coach_used"])
            self.assertEqual(len(evidence), 1)
            self.assertEqual(len(checks), 3)
            self.assertEqual([row[0] for row in checks], [
                _task()["public_check"], _task()["public_check"], _task()["verifier"]])
            coach_payload = json.dumps(evidence[0])
            self.assertNotIn("verify.py", coach_payload)
            self.assertNotIn("verifier", coach_payload)
            self.assertLessEqual(len(result["events"]), 20)
            self.assertEqual(result["generated_tokens"], 6)
            self.assertIsNone(result["provider_overlap_seconds"])
            self.assertEqual(len(result["provider_request_intervals"]), 2)
            self.assertGreaterEqual(result["provider_request_intervals"][0]["end_monotonic"],
                                    result["provider_request_intervals"][0]["start_monotonic"])
            self.assertEqual(result["owned_files"], {"solution.py": "answer = 42\n"})
            agent_dir = Path(records[0]["env"]["PI_CODING_AGENT_DIR"])
            self.assertTrue(agent_dir.name == "agent")
            self.assertFalse(agent_dir.exists(), "ephemeral Pi agent directory should be removed")
            self.assertIsNotNone(processes[0].poll())

    def test_no_coach_when_public_check_passes_and_verifier_still_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start, _ = _factory(FAKE_PI)
            checks = []
            def check(argv, *, cwd, timeout_seconds):
                checks.append(argv)
                return {"passed": True, "exit_code": 0}
            def coach(_):
                self.fail("coach must be skipped after first public pass")
            result = run_episode(task=_task(), workspace=root, model="m", base_url="http://local/v1",
                                 timeout_seconds=2, check_runner=check, coach=coach,
                                 pi_executable=[sys.executable, "fake"], process_factory=start)
            self.assertTrue(result["first_pass"])
            self.assertFalse(result["coach_used"])
            self.assertEqual(checks, [_task()["public_check"], _task()["verifier"]])

    def test_public_check_infrastructure_error_is_not_a_quality_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start, _ = _factory(FAKE_PI)
            calls = []
            def check(argv, *, cwd, timeout_seconds):
                calls.append(argv)
                return {"passed": False, "exit_code": None, "execution_error": True,
                        "stderr": "sandbox setup failed"}
            def coach(_):
                self.fail("checker infrastructure error must not trigger coaching")
            result = run_episode(task=_task(), workspace=root, model="m", base_url="http://local/v1",
                                 timeout_seconds=2, check_runner=check, coach=coach,
                                 pi_executable=[sys.executable, "fake"], process_factory=start)
            self.assertEqual(result["status"], "infrastructure_error")
            self.assertEqual(result["error_kind"], "public_check_error")
            self.assertFalse(result["verified"])
            self.assertIsNone(result["final_check"])
            self.assertEqual(calls, [_task()["public_check"]])

    def test_empty_or_failed_required_coach_is_infrastructure_error_without_generic_retry(self):
        for coach in (lambda _: "  \n ", lambda _: (_ for _ in ()).throw(RuntimeError("private details"))):
            with self.subTest(coach=coach), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                start, _ = _factory(FAKE_PI)
                calls = []
                def check(argv, *, cwd, timeout_seconds):
                    calls.append(argv)
                    return {"passed": False, "exit_code": 1, "stderr": "public failure"}
                result = run_episode(task=_task(), workspace=root, model="m", base_url="http://local/v1",
                                     timeout_seconds=2, check_runner=check, coach=coach,
                                     pi_executable=[sys.executable, "fake"], process_factory=start)
                self.assertEqual(result["status"], "infrastructure_error")
                self.assertEqual(result["error_kind"], "coach_unavailable")
                self.assertFalse(result["coach_used"])
                self.assertIsNone(result["final_check"])
                self.assertEqual(calls, [_task()["public_check"]])
                self.assertNotIn("private details", result["error"])

    def test_optional_absent_coach_keeps_first_attempt_and_verifies_normally(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start, _ = _factory(FAKE_PI)
            calls = []
            def check(argv, *, cwd, timeout_seconds):
                calls.append(argv)
                return {"passed": argv == _task()["verifier"],
                        "exit_code": 0 if argv == _task()["verifier"] else 1}
            result = run_episode(task=_task(), workspace=root, model="m", base_url="http://local/v1",
                                 timeout_seconds=2, check_runner=check,
                                 pi_executable=[sys.executable, "fake"], process_factory=start)
            self.assertFalse(result["first_pass"])
            self.assertFalse(result["coach_used"])
            self.assertTrue(result["verified"])
            self.assertEqual(calls, [_task()["public_check"], _task()["verifier"]])

    def test_terminal_provider_failure_is_infrastructure_not_candidate_quality(self):
        for fake_pi, expected in ((PROVIDER_FAILURE_PI, "provider_error"),
                                  (RPC_FAILURE_PI, "rpc_error")):
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                start, _ = _factory(fake_pi)
                def check(*args, **kwargs):
                    self.fail("checks must not run after Pi provider/RPC failure")
                result = run_episode(task=_task(), workspace=root, model="m", base_url="http://local/v1",
                                     timeout_seconds=2, check_runner=check,
                                     pi_executable=[sys.executable, "fake"], process_factory=start)
                self.assertEqual(result["status"], "infrastructure_error")
                self.assertEqual(result["error_kind"], expected)
                self.assertFalse(result["verified"])
                self.assertIsNone(result["final_check"])
                self.assertNotIn("upstream secret diagnostic", result["error"])

    def test_tool_latency_and_post_tool_wait_are_client_observed_and_multiple_tool_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start, _ = _factory(TOOL_TIMING_PI)
            client = PiRpcClient(workspace=root, model="m", base_url="http://local/v1", api_key=None,
                                 agent_dir=root / "agent", timeout_seconds=2,
                                 executable=[sys.executable, "fake"], process_factory=start)
            client.prompt_and_wait("work")
            metrics = client.generation_metrics
            self.assertGreater(metrics["time_to_first_tool_call_seconds"], 0)
            self.assertEqual(metrics["tool_timing_basis"], "controller_monotonic_pi_event_receive")
            self.assertEqual(len(metrics["post_tool_wait_seconds"]), 2)
            self.assertTrue(all(sample > 0 for sample in metrics["post_tool_wait_seconds"]))
            client.close()

    def test_tool_without_assistant_followup_has_no_fake_zero_wait(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start, _ = _factory(TOOL_WITHOUT_FOLLOWUP_PI)
            client = PiRpcClient(workspace=root, model="m", base_url="http://local/v1", api_key=None,
                                 agent_dir=root / "agent", timeout_seconds=2,
                                 executable=[sys.executable, "fake"], process_factory=start)
            client.prompt_and_wait("work")
            metrics = client.generation_metrics
            self.assertGreater(metrics["time_to_first_tool_call_seconds"], 0)
            self.assertEqual(metrics["post_tool_wait_seconds"], [])
            client.close()

    def test_proven_active_tool_deadline_is_actor_budget_exhaustion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start, processes = _factory(ACTIVE_TOOL_BUDGET_PI)
            def check(*args, **kwargs):
                self.fail("no checks after actor task budget expires")
            result = run_episode(task=_task(), workspace=root, model="m", base_url="http://local/v1",
                                 timeout_seconds=0.3, check_runner=check,
                                 pi_executable=[sys.executable, "fake"], process_factory=start)
            self.assertEqual(result["status"], "budget_exhausted")
            self.assertIsNone(result["error_kind"])
            self.assertFalse(result["verified"])
            self.assertIsNotNone(processes[0].poll())

    def test_completed_work_consuming_deadline_before_verification_is_budget_exhausted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start, _ = _factory(FAKE_PI)
            def check(argv, *, cwd, timeout_seconds):
                time.sleep(0.35)
                return {"passed": argv == _task()["public_check"],
                        "exit_code": 0 if argv == _task()["public_check"] else 1}
            result = run_episode(task=_task(), workspace=root, model="m", base_url="http://local/v1",
                                 timeout_seconds=0.3, check_runner=check,
                                 pi_executable=[sys.executable, "fake"], process_factory=start)
            self.assertEqual(result["status"], "budget_exhausted")
            self.assertIsNone(result["error_kind"])
            self.assertFalse(result["verified"])
            self.assertIsNone(result["final_check"])

    def test_coach_deadline_remains_infrastructure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start, _ = _factory(FAKE_PI)
            def check(argv, *, cwd, timeout_seconds):
                return {"passed": False, "exit_code": 1} if argv == _task()["public_check"] else {
                    "passed": True, "exit_code": 0}
            def slow_coach(_):
                time.sleep(0.3)
                return "A real coaching hint."
            result = run_episode(task=_task(), workspace=root, model="m", base_url="http://local/v1",
                                 timeout_seconds=0.2, check_runner=check, coach=slow_coach,
                                 pi_executable=[sys.executable, "fake"], process_factory=start)
            self.assertEqual(result["status"], "infrastructure_error")
            self.assertEqual(result["error_kind"], "coach_timeout")
            self.assertFalse(result["coach_used"])

    def test_frozen_verifier_is_hash_checked_and_staged_outside_worker_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "workspace"
            root.mkdir()
            grader = Path(tmp) / "grader.py"
            source = "print('trusted verification')\n"
            grader.write_text(source, encoding="utf-8")
            task = {"verifier_path": str(grader),
                    "verifier_sha256": hashlib.sha256(source.encode()).hexdigest()}
            observed = {}
            def fake_frozen(spec, snapshot, check_work):
                observed.update(spec)
                return {"passed": True, "exit_code": 0}
            with patch("harness.check_runner.run_frozen_check", fake_frozen):
                result = _frozen_check(["python3", "{verifier}"], stage="verifier",
                                       workspace=root, check_work=Path(tmp) / "checks",
                                       timeout_seconds=3, task=task)
            self.assertTrue(result["passed"])
            self.assertEqual(observed["argv"], ["python3", "{check_dir}/grader.py"])
            self.assertEqual(observed["files"], {"grader.py": source})
            with patch("harness.check_runner.run_frozen_check", side_effect=AssertionError("must not run")):
                with self.assertRaises(EpisodeError):
                    _frozen_check(["python3", "{verifier}"], stage="verifier",
                                  workspace=root, check_work=Path(tmp) / "checks",
                                  timeout_seconds=3, task={**task, "verifier_sha256": "0" * 64})

    def test_default_checker_unavailable_fails_closed_before_starting_pi(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start, processes = _factory(FAKE_PI)
            with patch("pi_modal.workflow.shutil.which", return_value=None):
                result = run_episode(task=_task(), workspace=root, model="m", base_url="http://local/v1",
                                     pi_executable=[sys.executable, "fake"], process_factory=start)
            # A missing macOS checker is rejected before any model call.
            self.assertFalse(result["verified"])
            self.assertEqual(result["error_kind"], "configuration_error")
            self.assertEqual(processes, [])

    def test_rpc_timeout_aborts_and_reaps_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start, processes = _factory(HANGING_PI)
            result = run_episode(task=_task(), workspace=root, model="m", base_url="http://local/v1",
                                 timeout_seconds=0.3,
                                 check_runner=lambda *a, **k: self.fail("checks must not run after timeout"),
                                 pi_executable=[sys.executable, "fake"], process_factory=start)
            self.assertEqual(result["status"], "infrastructure_error")
            self.assertEqual(result["error_kind"], "rpc_timeout")
            self.assertIsNotNone(processes[0].poll())

    def test_mismatched_response_id_is_not_accepted(self):
        source = FAKE_PI.replace('"id": ident, "type": "response", "command": kind,',
                                 '"id": "wrong-id", "type": "response", "command": kind,', 1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start, processes = _factory(source)
            client = PiRpcClient(workspace=root, model="m", base_url="http://local/v1", api_key=None,
                                 agent_dir=root / "agent", timeout_seconds=0.25,
                                 executable=[sys.executable, "fake"], process_factory=start)
            with self.assertRaises(PiRpcTimeout):
                client.get_state()
            client.close(force=True)
            self.assertIsNotNone(processes[0].poll())


if __name__ == "__main__":
    unittest.main()
