import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from harness.mac_bridge import BridgeServer
from harness.security import generate_token


class MacBridgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(__file__).resolve().parents[1]
        self.state_dir = Path(self.tmp.name) / "state"
        self.token = generate_token(32)
        self.server = BridgeServer(
            workspace=self.workspace,
            state_dir=self.state_dir,
            token=self.token,
        )
        self.port = self.server.start()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.stop()
        self.thread.join(timeout=3)
        self.tmp.cleanup()

    def _req(self, path, *, method="GET", token=..., headers=None, body=None):
        hdrs = dict(headers or {})
        if token is ...:
            hdrs["Authorization"] = f"Bearer {self.token}"
        elif token is not None:
            hdrs["Authorization"] = f"Bearer {token}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        if data is not None:
            hdrs["Content-Type"] = "application/json"
        req = Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers=hdrs, method=method)
        try:
            with urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_auth_host_and_origin_enforcement(self):
        code, _ = self._req("/api/v1/health", token=None)
        self.assertEqual(code, 401)
        code, _ = self._req("/api/v1/health", token="wrong-token")
        self.assertEqual(code, 401)
        code, _ = self._req("/api/v1/health", headers={"Host": f"evil.com:{self.port}"})
        self.assertEqual(code, 403)
        code, _ = self._req("/api/v1/health", headers={"Origin": "https://evil.example"})
        self.assertEqual(code, 403)

        code, body = self._req("/api/v1/health")
        self.assertEqual(code, 200)
        self.assertTrue(body["ok"])

    def test_bootstrap_runs_capacity_and_security_against_real_workspace(self):
        code, boot = self._req("/api/v1/bootstrap")
        self.assertEqual(code, 200)
        self.assertEqual(len(boot["connectors"]), 6)
        self.assertGreaterEqual(boot["runs_count"], 1)
        for profile in boot["profiles"]:
            self.assertIn("binary_present", profile)
            self.assertIn("missing_reason", profile)
            if not profile["binary_present"]:
                self.assertTrue(profile["missing_reason"])

        code, runs = self._req("/api/v1/runs")
        self.assertEqual(code, 200)
        run_ids = [r["run_id"] for r in runs["runs"]]
        self.assertIn("clock-feature", run_ids)

        code, detail = self._req("/api/v1/runs/clock-feature")
        self.assertEqual(code, 200)
        self.assertEqual(detail["summary"]["status"], "completed")
        self.assertTrue(detail["summary"]["accepted_snapshot"].startswith("001-implement-minutes-to-clock"))

        code, cap = self._req("/api/v1/capacity")
        self.assertEqual(code, 200)
        self.assertGreaterEqual(len(cap["entries"]), 1)
        # Ensure calibrations are deduplicated by profile/model rather than repeated per run
        models = [entry["model"] for entry in cap["entries"]]
        self.assertEqual(len(models), len(set(models)))
        for entry in cap["entries"]:
            self.assertIn("run_count", entry)
            self.assertIn("used_by_runs", entry)

        code, sec = self._req("/api/v1/security")
        self.assertEqual(code, 200)
        self.assertTrue(sec["loopback_bound"])
        self.assertTrue(sec["bearer_auth_required"])
        self.assertIsInstance(sec["recent_audit"], list)

    def test_run_start_rejects_bad_paths(self):
        code, body = self._req(
            "/api/v1/runs/start",
            method="POST",
            body={"goal": "test", "project": "/", "model": "qwen", "backend": "opencode"},
        )
        self.assertEqual(code, 400)
        self.assertIn("System directory", body["error"])


if __name__ == "__main__":
    unittest.main()
