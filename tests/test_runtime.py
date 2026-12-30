"""Fake-backed tests for the local runtime helpers."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.request import Request, urlopen

from harness.runtime import (
    ModelServer,
    OpenCodeRuntime,
    PortInUse,
    RequestGateway,
    TokenBudgetExceeded,
    _fingerprint,
    _owned_paths,
    _prepare_owned_paths,
    _sandboxed_opencode_command,
    load_profile,
    wait_for_supervised_children,
)


class RuntimeTests(unittest.TestCase):
    def test_profile_resolves_state_and_rewrites_declared_launcher_flags(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile_dir = root / "profiles"
            profile_dir.mkdir()
            (profile_dir / "qwen.json").write_text(json.dumps({
                "model": "Qwen local",
                "model_id": "qwen-local",
                "runtime": "tensorfold",
                "launcher": [
                    "/opt/tensorfold",
                    "serve", "/models/qwen",
                    "--host", "0.0.0.0",
                    "--port", "19093",
                    "--context", "32768",
                    "--max-tokens", "4096",
                    "--parallel", "1",
                ],
                "context_limit": 32768,
                "output_cap": 4096,
                "max_slots": 1,
                "rewrite_flags": {
                    "host": "--host",
                    "port": "--port",
                    "context": "--context",
                    "output": "--max-tokens",
                    "slots": "--parallel",
                },
            }))
            profile = load_profile(
                "qwen",
                workspace=root,
                run_dir=root / "run",
                profile_dir=profile_dir,
                port=19101,
                max_slots=2,
            )
            self.assertIn("--host", profile["launcher"])
            self.assertEqual(profile["launcher"][profile["launcher"].index("--host") + 1], "127.0.0.1")
            self.assertEqual(profile["launcher"][profile["launcher"].index("--port") + 1], "19101")
            self.assertEqual(profile["launcher"][profile["launcher"].index("--parallel") + 1], "2")
            self.assertTrue((root / "run/model-state/qwen").is_dir())
            self.assertEqual(profile["context_limit"], 32768)
            self.assertEqual(profile["output_cap"], 4096)

    def test_migrated_profiles_keep_served_model_ids_and_path_values(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            qwen = load_profile("qwen38-dflash2", workspace=workspace,
                                run_dir=run_dir, port=19102)
            splash = load_profile("inkling2-mini-splash", workspace=workspace,
                                  run_dir=run_dir, port=19103)
        self.assertEqual(qwen["model"], "qwen27b-gbench")
        self.assertEqual(qwen["opencode_model_id"], "local/qwen27b-gbench")
        self.assertEqual(splash["model"], "local/inkling-2-mini-oq4e")
        self.assertEqual(splash["opencode_model_id"], "local/inkling-2-mini-oq4e")
        self.assertEqual(splash["launcher"][splash["launcher"].index("--model") + 1],
                         "local/inkling-2-mini-oq4e")
        self.assertIn(str(workspace / "lab/inkling-2-mini/models/Inkling-2-Mini-oQ4e-mtp"),
                      splash["launcher"])

    def test_fallback_preflight_counts_all_utf8_bytes(self):
        gateway = RequestGateway("http://127.0.0.1:1/v1", {}, {})
        payload = {"messages": [{"role": "user", "content": "雪"}],
                   "tools": [{"name": "lookup", "description": "x" * 20}]}
        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        self.assertEqual(gateway.estimate_input_tokens(payload),
                         len(serialized.encode("utf-8")))

    def test_usage_parser_reads_json_and_final_sse_usage(self):
        body = b'{"usage":{"prompt_tokens":15,"completion_tokens":4}}'
        self.assertEqual(RequestGateway._response_usage(body, "application/json"), {
            "reported_input_tokens": 15,
            "reported_output_tokens": 4,
        })
        stream = (b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                  b'data: {"usage":{"prompt_tokens":15,"completion_tokens":4}}\n\n'
                  b'data: [DONE]\n\n')
        self.assertEqual(RequestGateway._response_usage(stream, "text/event-stream"), {
            "reported_input_tokens": 15,
            "reported_output_tokens": 4,
        })

    def test_event_parser_returns_assistant_text_without_tool_output(self):
        events = [
            {"type": "tool_use", "part": {
                "messageID": "tool-step", "state": {
                    "status": "completed", "output": "Read file secret.txt\nprivate content"
                }
            }},
            {"type": "step_finish", "part": {
                "messageID": "tool-step", "reason": "tool-calls",
                "tokens": {"input": 2, "output": 3},
            }},
            {"type": "text", "part": {"messageID": "final-step", "text": '{"version": '}},
            {"type": "text_delta", "part": {"messageID": "final-step", "text": '1, "milestones": []}'}},
            {"type": "step_finish", "part": {
                "messageID": "final-step", "reason": "stop",
                "tokens": {"input": 4, "output": 5},
            }},
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "opencode.jsonl"
            path.write_text("\n".join(json.dumps(event) for event in events))
            metrics = OpenCodeRuntime._parse_events(path)
        self.assertEqual(metrics["text"], '{"version": 1, "milestones": []}')
        self.assertEqual(metrics["tool_calls"], 1)
        self.assertEqual(metrics["reported_output_tokens"], 8)

    def test_role_prompts_and_opencode_limits_match_the_bounded_campaign_roles(self):
        from unittest.mock import patch

        class FakeGateway:
            instances = []

            def __init__(self, _url, _profile, _calibrated, allowed_tools):
                self.allowed_tools = allowed_tools
                self.records = []
                self.__class__.instances.append(self)

            def start(self):
                return "http://127.0.0.1:19001/v1"

            def close(self):
                pass

        class FakeProcess:
            def __init__(self):
                self.returncode = None

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                self.returncode = 0
                return self.returncode

            def terminate(self):
                self.returncode = -15

            def kill(self):
                self.returncode = -9

        class FakeHealth:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capsule = root / "capsule"
            capsule.mkdir()
            profile = {
                "base_url": "http://127.0.0.1:9000/v1",
                "model_id": "local/fake",
                "opencode_model_id": "local/fake",
                "model": "Fake local model",
                "context_limit": 4096,
                "output_cap": 256,
                "max_slots": 1,
                "reasoning": True,
                "reasoning_effort": "none",
            }
            runtime = OpenCodeRuntime(
                profile,
                {"max_verified_output_probe_tokens": 128,
                 "input_budget_tokens": 2048},
                root / "sessions",
                opencode="fake-opencode",
            )
            with (
                patch("harness.runtime.RequestGateway", FakeGateway),
                patch("harness.runtime._free_port", return_value=21001),
                patch("harness.runtime._sandboxed_opencode_command",
                      side_effect=lambda command, *_args, **_kwargs: command),
                patch("harness.runtime._spawn_owned_process",
                      side_effect=lambda *_args, **_kwargs: FakeProcess()),
                patch("harness.runtime.urlopen", return_value=FakeHealth()),
            ):
                sessions = {}
                for role in ("planner", "critic", "worker"):
                    sessions[role] = runtime.session(
                        role,
                        "Return metadata or verifier JSON as requested.",
                        capsule,
                        owned_paths=["owned.py"] if role == "worker" else [],
                    )
                sessions["worker-with-skills"] = runtime.session(
                    "worker",
                    "Use the injected implementation guidance.",
                    capsule,
                    owned_paths=["owned.py"],
                    skills=["implementation"],
                )
                coach_capsule = root / "coach-capsule"
                coach_capsule.mkdir()
                sessions["coach"] = runtime.session(
                    "coach",
                    "The verifier rejected a bounded worker patch. Selected safe source snippets: def example(): pass",
                    coach_capsule,
                    owned_paths=[],
                    timeout_seconds=30,
                    step_limit=10,
                )

            planner = sessions["planner"]
            planner_config = json.loads(
                (root / "sessions" / planner["session_id"] / "opencode.json").read_text()
            )
            planner_prompt = planner_config["agent"]["build"]["prompt"]
            self.assertIn("concise plan metadata", planner_prompt)
            self.assertIn("Do not write verifier code", planner_prompt)
            self.assertIn("compiler judge runs them", planner_prompt)
            self.assertNotIn("independently runnable acceptance check per milestone", planner_prompt)
            self.assertEqual(planner_config["agent"]["build"]["steps"], 10)
            self.assertEqual(
                planner_config["provider"]["local"]["models"]["fake"]["limit"]["output"],
                128,
            )
            self.assertFalse(
                planner_config["provider"]["local"]["models"]["fake"]["reasoning"]
            )

            critic = sessions["critic"]
            critic_prompt = json.loads(
                (root / "sessions" / critic["session_id"] / "opencode.json").read_text()
            )["agent"]["build"]["prompt"]
            self.assertIn("independent verifier author", critic_prompt)
            self.assertIn("one-verifier requirement", critic_prompt)
            self.assertIn("compiler judge runs your verifier", critic_prompt)

            worker = sessions["worker"]
            worker_config = json.loads(
                (root / "sessions" / worker["session_id"] / "opencode.json").read_text()
            )
            self.assertTrue(worker_config["agent"]["build"]["tools"]["read"])
            self.assertTrue(worker_config["agent"]["build"]["tools"]["write"])
            self.assertFalse(worker_config["agent"]["build"]["tools"]["skill"])
            self.assertEqual(
                FakeGateway.instances[-3].allowed_tools,
                {"read", "glob", "grep", "edit", "write"},
            )
            self.assertEqual(worker_config["permission"]["bash"], "deny")
            self.assertEqual(worker_config["permission"]["execute"], "deny")

            worker_with_skills = sessions["worker-with-skills"]
            skills_config = json.loads(
                (root / "sessions" / worker_with_skills["session_id"] / "opencode.json").read_text()
            )
            self.assertTrue(skills_config["agent"]["build"]["tools"]["skill"])
            self.assertEqual(skills_config["permission"]["skill"]["implementation"], "allow")
            self.assertEqual(
                FakeGateway.instances[-2].allowed_tools,
                {"read", "glob", "grep", "edit", "write", "skill"},
            )
            self.assertEqual(skills_config["permission"]["bash"], "deny")

            coach = sessions["coach"]
            coach_config = json.loads(
                (root / "sessions" / coach["session_id"] / "opencode.json").read_text()
            )
            coach_agent = coach_config["agent"]["build"]
            coach_prompt = coach_agent["prompt"]
            self.assertIn("read-only repair coach", coach_prompt)
            self.assertIn("natural-language feedback", coach_prompt)
            self.assertIn("Do not return JSON", coach_prompt)
            self.assertIn("Selected safe source snippets: def example(): pass", coach_prompt)
            self.assertEqual(coach_agent["steps"], 3)
            self.assertEqual(coach["step_limit"], 3)
            self.assertEqual(coach["output_cap_tokens"], 128)
            self.assertEqual(coach["input_budget_tokens"], 2048)
            self.assertFalse(any(coach_agent["tools"].values()))
            for tool in (
                "read", "glob", "grep", "edit", "write", "skill", "bash", "execute",
                "list", "lsp", "patch", "apply_patch", "task", "todoread",
                "todowrite", "webfetch", "websearch", "codesearch",
            ):
                self.assertFalse(coach_agent["tools"].get(tool, False), tool)
            coach_model = coach_config["provider"]["local"]["models"]["fake"]
            self.assertFalse(coach_model["tool_call"])
            self.assertEqual(FakeGateway.instances[-1].allowed_tools, set())
            self.assertEqual(coach_config["permission"]["read"], "deny")
            for permission in (
                "edit", "write", "patch", "bash", "execute", "glob", "grep", "skill",
                "list", "lsp", "apply_patch", "codesearch", "todoread", "todowrite",
            ):
                value = coach_config["permission"][permission]
                self.assertEqual(value, "deny" if isinstance(value, str) else {"*": "deny"})
            self.assertEqual(coach["owned_paths"], [])
            self.assertEqual(coach["before_hashes"], {})
            self.assertEqual(coach["changed_paths"], [])

    def test_coach_rejects_nonempty_capsule_and_owned_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = {
                "base_url": "http://127.0.0.1:9000/v1",
                "model_id": "local/fake",
                "context_limit": 4096,
                "output_cap": 256,
                "max_slots": 1,
            }
            runtime = OpenCodeRuntime(
                profile,
                {"max_verified_output_probe_tokens": 128, "input_budget_tokens": 2048},
                root / "sessions",
            )
            capsule = root / "capsule"
            capsule.mkdir()
            (capsule / "private.py").write_text("secret = True")
            with self.assertRaisesRegex(ValueError, "empty capsule"):
                runtime.session("coach", "Give feedback", capsule, owned_paths=[])
            (capsule / "private.py").unlink()
            with self.assertRaisesRegex(ValueError, "cannot receive owned paths"):
                runtime.session(
                    "coach", "Give feedback", capsule, owned_paths=["private.py"]
                )

    def test_gateway_enforces_the_calibrated_concurrency_limit(self):
        from concurrent.futures import ThreadPoolExecutor
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading
        import time

        class FakeModel(BaseHTTPRequestHandler):
            active = 0
            peak = 0
            lock = threading.Lock()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)
                with self.lock:
                    type(self).active += 1
                    type(self).peak = max(type(self).peak, type(self).active)
                time.sleep(0.05)
                body = b'{"choices":[{"message":{"content":"ok"}}]}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                with self.lock:
                    type(self).active -= 1

            def log_message(self, *_):
                return

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
        thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        thread.start()
        profile = {
            "base_url": f"http://127.0.0.1:{upstream.server_address[1]}/v1",
            "output_cap": 16,
            "context_limit": 8192,
            "max_slots": 4,
        }
        gateway = RequestGateway(profile["base_url"], profile, {
            "input_budget_tokens": 4096,
            "recommended_concurrency": 1,
        })
        gateway_url = gateway.start()

        def request_one(_):
            request = Request(
                gateway_url + "/chat/completions",
                data=json.dumps({"messages": [{"role": "user", "content": "small"}]}).encode(),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            with urlopen(request, timeout=3) as response:
                return response.status

        try:
            with ThreadPoolExecutor(max_workers=4) as executor:
                self.assertEqual(list(executor.map(request_one, range(4))), [200] * 4)
            self.assertEqual(FakeModel.peak, 1)
            self.assertTrue(any(row["queue_seconds"] > 0 for row in gateway.records))
        finally:
            gateway.close()
            upstream.shutdown()
            upstream.server_close()
            thread.join(timeout=2)

    def test_profile_fingerprint_changes_when_runtime_settings_change(self):
        base = {"name": "qwen", "model": "Qwen", "runtime": "tensorfold", "max_slots": 1}
        changed = {**base, "max_slots": 2}
        self.assertNotEqual(_fingerprint(base), _fingerprint(changed))

    def test_direct_and_downshifted_qwen_width_four_fingerprints_match(self):
        from types import SimpleNamespace

        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            direct = load_profile("qwen38-dflash2", workspace=workspace,
                                  run_dir=run_dir / "direct", port=19105, max_slots=4)
            direct["name"] = "qwen"

            fallback = load_profile("qwen38-dflash2", workspace=workspace,
                                    run_dir=run_dir / "fallback", port=19106)
            fallback["name"] = "qwen"
            server = ModelServer(fallback, run_dir / "fallback")
            server.process = SimpleNamespace(returncode=2, poll=lambda: 2)
            message = (
                "tensorfold: --parallel 8 needs 23.4 GiB for its streams and "
                "512-row prompt scratch at a 32768-token context; 13.6 GiB remains "
                "beside the weights and an 8 GiB margin: lower --parallel or --context"
            )
            self.assertTrue(server._try_startup_fallback(message))
            self.assertEqual(direct["fingerprint"], fallback["fingerprint"])
            self.assertEqual(direct["max_slots"], fallback["max_slots"])

    def test_chat_template_tokenizers_include_tool_schema(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            for name in ("qwen38-dflash2", "inkling2-mini-splash"):
                profile = load_profile(
                    name, workspace=workspace, run_dir=Path(temporary), port=19104
                )
                gateway = RequestGateway(
                    profile["base_url"], profile,
                    {"input_budget_tokens": 10000, "recommended_concurrency": 1},
                )
                plain, plain_source = gateway.estimate_input_tokens_with_source({
                    "messages": [{"role": "user", "content": "write a short file"}],
                    "tools": None,
                })
                with_tools, tool_source = gateway.estimate_input_tokens_with_source({
                    "messages": [{"role": "user", "content": "write a short file"}],
                    "tools": [{"type": "function", "function": {
                        "name": "write", "description": "Write a file",
                        "parameters": {"type": "object", "properties": {
                            "filePath": {"type": "string"},
                            "content": {"type": "string"},
                        }},
                    }}],
                })
                self.assertEqual(plain_source, "model chat-template tokenizer")
                self.assertEqual(tool_source, "model chat-template tokenizer")
                self.assertGreater(with_tools, plain)

    def test_chat_template_tokenizer_handles_openai_tool_result_history(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            profile = load_profile("qwen38-dflash2", workspace=workspace,
                                   run_dir=Path(temporary), port=19105)
            gateway = RequestGateway(profile["base_url"], profile, {
                "input_budget_tokens": 10000,
                "recommended_concurrency": 1,
            })
            estimate, source = gateway.estimate_input_tokens_with_source({
                "messages": [
                    {"role": "user", "content": "Create owned.txt."},
                    {"role": "assistant", "content": "", "tool_calls": [{
                        "id": "call-1", "type": "function", "function": {
                            "name": "write",
                            "arguments": '{"filePath":"owned.txt","content":"hello"}',
                        },
                    }]},
                    {"role": "tool", "tool_call_id": "call-1",
                     "content": "Wrote file successfully: owned.txt"},
                    {"role": "user", "content": "Continue and finish."},
                ],
                "tools": [{"type": "function", "function": {
                    "name": "write", "parameters": {"type": "object", "properties": {}}
                }}],
            })
        self.assertEqual(source, "model chat-template tokenizer")
        self.assertGreater(estimate, 0)

    def test_owned_paths_reject_parent_traversal_and_absolute_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            capsule = Path(temporary).resolve()
            self.assertEqual(_owned_paths(["new/module.py"], capsule), ["new/module.py"])
            self.assertEqual(_owned_paths([str(capsule / "absolute.py")], capsule),
                             ["absolute.py"])
            with self.assertRaises(ValueError):
                _owned_paths(["../outside.py"], capsule)

    def test_opencode_sandbox_allows_session_and_exact_owned_file_only(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capsule = root / "capsule"
            session = root / "sessions" / "one"
            capsule.mkdir()
            session.mkdir(parents=True)
            (capsule / "owned.py").write_text("old\n")
            command = _sandboxed_opencode_command(
                ["opencode", "serve"], session, capsule, ["owned.py"], writable=True
            )
            self.assertEqual(Path(command[0]).name, "sandbox-exec")
            policy = command[2]
            self.assertIn(f'(subpath "{session.resolve()}")', policy)
            self.assertIn(f'(literal "{(capsule / "owned.py").resolve()}")', policy)
            self.assertIn("(deny file-write*)", policy)
            self.assertNotIn(f'(literal "{(capsule / "unowned.py").resolve()}")', policy)
            with patch("harness.runtime.shutil.which", return_value=None):
                with self.assertRaisesRegex(RuntimeError, "sandbox-exec"):
                    _sandboxed_opencode_command(
                        ["opencode", "serve"], session, capsule, ["owned.py"], writable=True
                    )

    def test_nested_owned_path_prepares_missing_parents_and_rejects_symlinks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            capsule = root / "capsule"
            outside = root / "outside"
            capsule.mkdir()
            outside.mkdir()
            owned = _owned_paths(["new/nested/file.py"], capsule)
            _prepare_owned_paths(capsule, owned)
            self.assertTrue((capsule / "new/nested").is_dir())
            self.assertFalse((capsule / "new/nested/file.py").exists())
            policy = _sandboxed_opencode_command(
                ["opencode", "serve"], root / "session", capsule, owned, writable=True
            )[2]
            self.assertIn(f'(literal "{(capsule / "new/nested/file.py").resolve()}")', policy)

            (capsule / "escape").symlink_to(outside, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlinks|escapes"):
                _prepare_owned_paths(capsule, ["escape/file.py"])
            with self.assertRaises(ValueError):
                _owned_paths(["/tmp/outside.py"], capsule)

    def test_gateway_rejects_oversized_input_without_forwarding(self):
        profile = {"base_url": "http://127.0.0.1:1/v1", "output_cap": 64, "context_limit": 1024}
        calibration = {"input_budget_tokens": 20, "framing_reserve_tokens": 16}
        gateway = RequestGateway(profile["base_url"], profile, calibration)
        url = gateway.start()
        try:
            request = Request(
                url + "/chat/completions",
                data=json.dumps({
                    "model": "qwen",
                    "messages": [{"role": "user", "content": "x" * 300}],
                    "max_tokens": 10,
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(Exception) as raised:
                urlopen(request, timeout=3)
            self.assertIn("HTTP Error 413", str(raised.exception))
            self.assertEqual(gateway.records[0]["status"], "rejected_input_budget")
        finally:
            gateway.close()

    def test_gateway_forwards_request_and_records_usage_timing(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading

        class FakeModel(BaseHTTPRequestHandler):
            received = []
            paths = []

            def do_POST(self):
                self.paths.append(self.path)
                length = int(self.headers.get("Content-Length", "0"))
                self.received.append(json.loads(self.rfile.read(length)))
                body = b'{"id":"local","choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":12,"completion_tokens":2}}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                return

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
        thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        thread.start()
        profile = {
            "base_url": f"http://127.0.0.1:{upstream.server_address[1]}/v1",
            "output_cap": 20,
            "verified_output_budget": 12,
            "context_limit": 4096,
        }
        gateway = RequestGateway(profile["base_url"], profile, {
            "input_budget_tokens": 1000,
            "max_verified_output_probe_tokens": 18,
        })
        profile["served_model"] = "actual-local-id"
        url = gateway.start()
        try:
            request = Request(
                url + "/chat/completions",
                data=json.dumps({
                    "model": "qwen",
                    "messages": [{"role": "user", "content": "short"}],
                    "max_tokens": 100,
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(request, timeout=3) as response:
                data = json.loads(response.read())
            self.assertEqual(data["choices"][0]["message"]["content"], "ok")
            self.assertEqual(FakeModel.received[-1]["model"], "actual-local-id")
            self.assertEqual(FakeModel.paths[-1], "/v1/chat/completions")
            self.assertEqual(gateway.records[0]["status"], "completed")
            self.assertEqual(gateway.records[0]["requested_output_tokens"], 12)
            self.assertEqual(gateway.records[0]["reported_input_tokens"], 12)
            self.assertEqual(gateway.records[0]["reported_output_tokens"], 2)
        finally:
            gateway.close()
            upstream.shutdown()
            upstream.server_close()

    def test_gateway_filters_worker_schemas_and_conditionally_skill(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading

        class FakeModel(BaseHTTPRequestHandler):
            received = []

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                type(self).received.append(json.loads(self.rfile.read(length)))
                body = b'{"choices":[{"message":{"content":"ok"}}]}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                return

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
        FakeModel.received = []
        thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        thread.start()
        profile = {
            "base_url": f"http://127.0.0.1:{upstream.server_address[1]}/v1",
            "output_cap": 16,
            "context_limit": 8192,
            "max_slots": 1,
        }
        base_tools = {"read", "glob", "grep", "edit", "write"}
        tools = [
            {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
            for name in sorted(base_tools | {"skill", "bash"})
        ]
        try:
            for index, allowed in enumerate((base_tools, base_tools | {"skill"})):
                gateway = RequestGateway(
                    profile["base_url"], profile,
                    {"input_budget_tokens": 4096, "recommended_concurrency": 1},
                    allowed_tools=allowed,
                )
                url = gateway.start()
                try:
                    request = Request(
                        url + "/chat/completions",
                        data=json.dumps({
                            "messages": [{"role": "user", "content": f"worker {index}"}],
                            "tools": tools,
                        }).encode(),
                        headers={"Content-Type": "application/json"}, method="POST",
                    )
                    with urlopen(request, timeout=3) as response:
                        self.assertEqual(response.status, 200)
                finally:
                    gateway.close()
            self.assertEqual(
                {tool["function"]["name"] for tool in FakeModel.received[0]["tools"]},
                base_tools,
            )
            self.assertEqual(
                {tool["function"]["name"] for tool in FakeModel.received[1]["tools"]},
                base_tools | {"skill"},
            )
        finally:
            upstream.shutdown()
            upstream.server_close()
            thread.join(timeout=2)

    def test_gateway_closes_upstream_and_releases_slot_when_header_write_fails(self):
        import http.client
        import threading
        from http.server import BaseHTTPRequestHandler
        from unittest.mock import patch

        class FakeResponse:
            status = 200
            headers = {"Content-Type": "application/json"}

            def __init__(self, body):
                self.body = body
                self.closed = threading.Event()

            def read1(self, _size):
                body, self.body = self.body, b""
                return body

            def close(self):
                self.closed.set()

        responses = [FakeResponse(b"ignored"), FakeResponse(
            b'{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":1,"completion_tokens":1}}'
        )]
        first_response = responses[0]
        profile = {
            "base_url": "http://127.0.0.1:19091/v1",
            "model_id": "fake",
            "max_slots": 1,
            "output_cap": 16,
            "context_limit": 256,
        }
        calibration = {
            "recommended_concurrency": 1,
            "max_verified_output_probe_tokens": 16,
            "input_budget_tokens": 128,
            "framing_reserve_tokens": 0,
        }
        gateway = RequestGateway(profile["base_url"], profile, calibration, tokenizer=lambda _: 1)
        gateway_url = gateway.start()
        original_end_headers = BaseHTTPRequestHandler.end_headers
        failed_header = threading.Event()

        def fail_first_response_header(handler):
            if handler.command == "POST" and not failed_header.is_set():
                failed_header.set()
                raise BrokenPipeError("simulated client disconnect during headers")
            return original_end_headers(handler)

        def send_request():
            address = gateway_url.removeprefix("http://").rsplit("/", 1)[0]
            host, port = address.rsplit(":", 1)
            connection = http.client.HTTPConnection(host, int(port), timeout=3)
            body = json.dumps({
                "model": "alias",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 8,
            })
            connection.request("POST", "/v1/chat/completions", body,
                               {"Content-Type": "application/json"})
            return connection

        try:
            with patch("harness.runtime.urlopen", side_effect=lambda *_args, **_kwargs: responses.pop(0)), \
                 patch.object(BaseHTTPRequestHandler, "end_headers", new=fail_first_response_header):
                disconnected = send_request()
                disconnected.close()
                self.assertTrue(first_response.closed.wait(timeout=3), repr(gateway.records))
                self.assertTrue(failed_header.is_set())

                healthy = send_request()
                response = healthy.getresponse()
                self.assertEqual(response.status, 200)
                response.read()
                healthy.close()
                self.assertTrue(gateway.records[0]["client_disconnected"])
                self.assertEqual(gateway.records[1]["status"], "completed")
                self.assertTrue(first_response.closed.is_set())
                self.assertFalse(responses)
        finally:
            gateway.close()

    def test_model_server_refuses_to_borrow_a_port(self):
        with tempfile.TemporaryDirectory() as temporary:
            import socket
            listener = socket.socket()
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            profile = {"port": port, "base_url": f"http://127.0.0.1:{port}/v1"}
            server = ModelServer(profile, Path(temporary), start_command=["/bin/false"])
            try:
                with self.assertRaises(PortInUse):
                    server.start()
            finally:
                listener.close()

    def test_tensorfold_memory_refusal_downshifts_and_records_width(self):
        from types import SimpleNamespace

        message = ("tensorfold: --parallel 8 needs 23.4 GiB for its streams and "
                  "512-row prompt scratch at a 32768-token context; 13.6 GiB remains "
                  "beside the weights and an 8 GiB margin: lower --parallel or --context")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = {
                "name": "qwen",
                "max_slots": 8,
                "requested_slots": 8,
                "startup_fallback_slots": [4, 2, 1],
                "rewrite_flags": {"slots": "--parallel"},
                "launcher": ["tensorfold", "--parallel", "8"],
            }
            server = ModelServer(profile, root)
            server.process = SimpleNamespace(returncode=2, poll=lambda: 2)
            self.assertTrue(server._try_startup_fallback(message))
            self.assertEqual(profile["max_slots"], 4)
            self.assertEqual(profile["launcher"][-1], "4")
            self.assertEqual(server._startup_attempts[0]["status"], "startup_memory_rejected")
            self.assertTrue((root / "model-startup-attempts.json").is_file())
            server.process = SimpleNamespace(returncode=2, poll=lambda: 2)
            self.assertTrue(server._try_startup_fallback(message.replace("--parallel 8", "--parallel 4")))
            self.assertEqual(profile["max_slots"], 2)
            server.process = SimpleNamespace(returncode=2, poll=lambda: 2)
            self.assertTrue(server._try_startup_fallback(message.replace("--parallel 8", "--parallel 2")))
            self.assertEqual(profile["max_slots"], 1)
            server.process = SimpleNamespace(returncode=2, poll=lambda: 2)
            self.assertFalse(server._try_startup_fallback("unrelated startup failure"))

    def test_parent_sigkill_reaps_owned_server_before_next_lease(self):
        from harness.runtime import _free_port

        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            port = _free_port()
            lock_path = root / "state" / "runtime-children.lock"
            owner_program = r"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from harness.runtime import ModelServer
port = int(sys.argv[2])
run_dir = Path(sys.argv[3])
lock = Path(sys.argv[4])
child_code = '''
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
 def do_GET(self):
  body = json.dumps({"data": [{"id": "stand-in"}]}).encode()
  self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
 def log_message(self, *args): pass
HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
'''
profile = {"port": port, "base_url": f"http://127.0.0.1:{port}/v1", "model_id": "stand-in", "max_slots": 1}
server = ModelServer(profile, run_dir, start_command=[sys.executable, "-c", child_code, str(port)], lifecycle_lock=lock)
info = server.start()
print(json.dumps({"server_pid": info["pid"], "supervisor_pid": info["supervisor_pid"]}), flush=True)
while True: time.sleep(1)
"""
            owner = subprocess.Popen(
                [sys.executable, "-B", "-c", owner_program,
                 str(workspace), str(port), str(root / "run"), str(lock_path)],
                cwd=workspace,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                ready = owner.stdout.readline()
                self.assertTrue(ready, owner.stderr.read() if owner.poll() is not None else "owner did not start")
                info = json.loads(ready)
                os.kill(owner.pid, signal.SIGKILL)
                owner.wait(timeout=5)
                wait_for_supervised_children(lock_path.parent)
                with self.assertRaises(ProcessLookupError):
                    os.kill(info["server_pid"], 0)
            finally:
                if owner.poll() is None:
                    owner.kill()
                    owner.wait(timeout=5)
                if owner.stdout:
                    owner.stdout.close()
                if owner.stderr:
                    owner.stderr.close()


if __name__ == "__main__":
    unittest.main()
