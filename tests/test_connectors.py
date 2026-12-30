from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from harness.connectors import CONNECTOR_IDS, ConnectorRegistry


class ConnectorsTests(unittest.TestCase):
    def test_list_returns_all_six_connectors_without_secrets(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            reg = ConnectorRegistry(workspace=workspace, state_dir=Path(tmp))
            items = reg.list_connectors()
            ids = tuple(item["id"] for item in items)
            self.assertEqual(ids, CONNECTOR_IDS)
            for item in items:
                self.assertIn(item["status"], {"not_installed", "detected", "connected", "permission_required"})
                self.assertIn("config_snippet", item)
                # Ensure no raw token field leaked
                meta = item.get("metadata", {})
                self.assertNotIn("token", meta)
                self.assertNotIn("api_key", meta)

    def test_connect_local_models_rejects_non_loopback(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            reg = ConnectorRegistry(workspace=workspace, state_dir=Path(tmp))
            with self.assertRaises(ValueError):
                reg.connect("local-models", {"base_url": "https://attacker.example/v1"})

    def test_claude_project_mcp_install_and_restore(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "sample-proj"
            proj.mkdir()
            orig_mode = proj.stat().st_mode & 0o777
            (proj / ".mcp.json").write_text('{"mcpServers": {"existing": {"command": "echo"}}}\n')
            state = root / "state"
            reg = ConnectorRegistry(workspace=workspace, state_dir=state)
            with patch("harness.connectors._find_executable", return_value=Path("/usr/bin/true")):
                res = reg.connect("claude", {"project_path": str(proj)})
            self.assertTrue(res["ok"])
            # Project root directory permissions must NOT be forced to 0700
            self.assertEqual(proj.stat().st_mode & 0o777, orig_mode)
            installed = (proj / ".mcp.json").read_text()
            self.assertIn("local-worker", installed)
            self.assertIn("existing", installed)

            disc = reg.disconnect("claude")
            self.assertTrue(disc["ok"])
            restored = (proj / ".mcp.json").read_text()
            self.assertNotIn("local-worker", restored)
            self.assertIn("existing", restored)

    def test_openbot_dispatch_rejects_invalid_agent_id(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            reg = ConnectorRegistry(workspace=workspace, state_dir=Path(tmp))
            with self.assertRaises(ValueError):
                reg.dispatch_openbot_task("../admin/evil", "hello")
            with self.assertRaises(ValueError):
                reg.dispatch_openbot_task("id with spaces", "hello")

    def test_test_connector_is_read_only(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            reg = ConnectorRegistry(workspace=workspace, state_dir=Path(tmp))
            with patch.object(reg, "connect", side_effect=AssertionError("test_connector must not call connect")):
                res = reg.test_connector("local-models")
            self.assertIn("Read-only check", res["message"])

    def test_openbot_secret_token_never_leaks_on_failure(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = ConnectorRegistry(workspace=workspace, state_dir=root / "state")
            secret = "top_secret_openbot_token_987654"
            with patch.object(reg, "_read_openbot_automation", return_value=("http://127.0.0.1:19999", secret, None)), \
                 patch("harness.connectors._loopback_get_json", return_value=(None, None, f"failed with {secret}")):
                res = reg.connect("openbot")
            self.assertFalse(res["ok"])
            self.assertNotIn(secret, str(res))


if __name__ == "__main__":
    unittest.main()
