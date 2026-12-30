from pathlib import Path
import tempfile
import unittest

from harness.pi_runtime import PiLocalRuntime


class _FakePiClient:
    def __init__(self, *, workspace, model, base_url, api_key, agent_dir, timeout_seconds, executable):
        self.workspace = workspace
        self.model = model
        self.base_url = base_url
        self.agent_dir = agent_dir
        self.events = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def prompt_and_wait(self, message):
        target = self.workspace / "hello.py"
        target.write_text("VALUE = 42\n", encoding="utf-8")
        self.events = [
            {"type": "tool_execution_start", "toolName": "write"},
            {"type": "tool_execution_end", "toolName": "write", "isError": False},
            {"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "delta": "done"}},
        ]
        return {"settled": True}


class PiRuntimeTests(unittest.TestCase):
    def test_pi_local_runtime_tracks_owned_changes_and_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capsule = root / "capsule"
            capsule.mkdir()
            (capsule / "hello.py").write_text("VALUE = 0\n", encoding="utf-8")
            profile = {
                "base_url": "http://127.0.0.1:1/v1",
                "model": "qwen-test",
                "served_model": "qwen-test",
                "context_limit": 8192,
                "output_cap": 1024,
            }
            cal = {"input_budget_tokens": 4096, "max_verified_output_probe_tokens": 1024}
            rt = PiLocalRuntime(profile, cal, root / "state", client_factory=_FakePiClient)
            res = rt.session("worker", "update hello.py", capsule, owned_paths=["hello.py"])
            self.assertEqual(res["backend"], "pi")
            self.assertEqual(res["status"], "completed")
            self.assertEqual(res["changed_paths"], ["hello.py"])
            self.assertEqual(res["unowned_changed_paths"], [])
            self.assertEqual(res["tool_calls"], 1)
            self.assertEqual(res["tool_errors"], 0)
            self.assertEqual(res["text"], "done")
            self.assertIsNone(res["usage"]["input_tokens"])

    def test_pi_local_runtime_rejects_unowned_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capsule = root / "capsule"
            capsule.mkdir()
            (capsule / "other.py").write_text("X = 1\n", encoding="utf-8")
            profile = {
                "base_url": "http://127.0.0.1:1/v1",
                "model": "qwen-test",
                "served_model": "qwen-test",
                "context_limit": 8192,
                "output_cap": 1024,
            }
            cal = {"input_budget_tokens": 4096, "max_verified_output_probe_tokens": 1024}
            rt = PiLocalRuntime(profile, cal, root / "state", client_factory=_FakePiClient)
            res = rt.session("worker", "update other.py", capsule, owned_paths=["other.py"])
            self.assertEqual(res["status"], "failed")
            self.assertIn("hello.py", res["unowned_changed_paths"])


if __name__ == "__main__":
    unittest.main()
