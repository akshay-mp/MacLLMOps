import json
from pathlib import Path
import sqlite3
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

    def test_opencode_jsonc_sync_preserves_providers_prunes_hashes_and_clears_drift(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / "state"
            oc_path = root / "opencode.jsonc"
            valid_dir = root / "valid-model"
            valid_dir.mkdir()
            hash_id = "a" * 40
            oc_path.write_text(
                '{\n'
                '  // keep this comment in backup\n'
                '  "provider": {\n'
                '    "anthropic-custom": { "name": "Keep Me" },\n'
                '    "ojasrun-local": {\n'
                '      "options": { "baseURL": "http://127.0.0.1:9999/v1" },\n'
                '      "models": {\n'
                f'        "{hash_id}": {{ "id": "{hash_id}", "name": "Stale Hash" }},\n'
                '        "kept-model": { "id": "kept-model", "name": "Kept" }\n'
                '      }\n'
                '    }\n'
                '  }\n'
                '}\n',
                encoding="utf-8",
            )
            descriptor = {
                "active_model": "Qwen3-Coder-30B",
                "engine_kind": "omlx",
                "openai_base_url": "http://127.0.0.1:8765/v1",
                "context_limit": 65536,
                "output_limit": 16384,
                "is_vlm": True,
                "vision_enabled": False,
                "supports_tools": True,
                "registered_models": [
                    {
                        "model_id": "Qwen3-Coder-30B",
                        "slug": "qwen3-coder-30b",
                        "model_path": str(valid_dir),
                        "engine": "omlx",
                        "context_length": 65536,
                        "output_limit": 16384,
                        "is_vlm": True,
                        "vision_enabled": False,
                        "supports_tools": True,
                        "verified": True,
                    },
                    {
                        "model_id": "Vision-VLM-7B",
                        "slug": "vision-vlm-7b",
                        "model_path": str(valid_dir),
                        "engine": "omlx",
                        "context_length": 32768,
                        "output_limit": 8192,
                        "is_vlm": True,
                        "vision_enabled": True,
                        "supports_tools": True,
                        "verified": True,
                    },
                ],
            }
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=state,
                provider_descriptor_provider=lambda: descriptor,
                opencode_config_path=oc_path,
                openbot_db_path=root / "missing-openbot.db",
            )
            sync_state, drift = reg._inspect_opencode_drift(descriptor)
            self.assertEqual(sync_state, "drifted")
            self.assertTrue(any(hash_id in d for d in drift))

            res = reg._sync_opencode_from_descriptor(descriptor)
            self.assertTrue(res["synced"])
            self.assertTrue(res["had_comments"])
            self.assertIsNotNone(res["backup_path"])
            self.assertIn("// keep this comment in backup", Path(res["backup_path"]).read_text(encoding="utf-8"))

            written = json.loads(oc_path.read_text(encoding="utf-8"))
            self.assertIn("anthropic-custom", written["provider"])
            models = written["provider"]["ojasrun-local"]["models"]
            self.assertNotIn(hash_id, models)
            self.assertIn("kept-model", models)
            self.assertEqual(models["active"]["id"], "ojasrun/active")
            # is_vlm=True with vision_enabled=False must NOT advertise image modality
            self.assertEqual(models["active"]["modalities"]["input"], ["text"])
            self.assertEqual(models["qwen3-coder-30b"]["modalities"]["input"], ["text"])
            # is_vlm=True with vision_enabled=True MUST advertise image modality
            self.assertEqual(models["vision-vlm-7b"]["modalities"]["input"], ["text", "image"])

            after_state, after_drift = reg._inspect_opencode_drift(descriptor)
            self.assertEqual(after_state, "synced")
            self.assertEqual(after_drift, [])

    def test_pi_sync_writes_active_alias_and_registered_modalities(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / "state"
            descriptor = {
                "active_model": "Qwen3-Coder-30B",
                "engine_kind": "omlx",
                "openai_base_url": "http://127.0.0.1:8765/v1",
                "context_limit": 49152,
                "output_limit": 12288,
                "is_vlm": False,
                "vision_enabled": False,
                "registered_models": [
                    {
                        "model_id": "Vision-VLM-7B",
                        "context_length": 32768,
                        "output_limit": 8192,
                        "is_vlm": True,
                        "vision_enabled": True,
                    }
                ],
            }
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=state,
                provider_descriptor_provider=lambda: descriptor,
            )
            fake_proc = unittest.mock.MagicMock()
            fake_proc.poll.return_value = 0
            fake_proc.stdin = unittest.mock.MagicMock()
            fake_proc.stdout = unittest.mock.MagicMock()
            fake_proc.stdout.fileno.return_value = 0
            with patch("harness.connectors._find_executable", return_value=Path("/usr/bin/true")), \
                 patch("harness.connectors._loopback_get_json", return_value=(200, {"data": [{"id": "Qwen3-Coder-30B"}]}, None)), \
                 patch("harness.connectors.subprocess.Popen", side_effect=OSError("skip rpc in unit test")):
                reg._connect_pi({"descriptor": descriptor})

            models_path = state / "connectors" / "pi" / "agent-dir" / "models.json"
            self.assertTrue(models_path.is_file())
            cfg = json.loads(models_path.read_text(encoding="utf-8"))
            by_id = {m["id"]: m for m in cfg["providers"]["mac_harness_local"]["models"]}
            self.assertIn("ojasrun/active", by_id)
            self.assertEqual(by_id["ojasrun/active"]["contextWindow"], 49152)
            self.assertEqual(by_id["ojasrun/active"]["maxTokens"], 12288)
            self.assertEqual(by_id["ojasrun/active"]["input"], ["text"])
            self.assertEqual(by_id["Vision-VLM-7B"]["contextWindow"], 32768)
            self.assertEqual(by_id["Vision-VLM-7B"]["input"], ["text", "image"])

    def test_openbot_drift_is_read_only_and_handles_missing_db(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_db = root / "does-not-exist.db"
            reg_missing = ConnectorRegistry(
                workspace=workspace,
                state_dir=root / "state1",
                openbot_db_path=missing_db,
            )
            desc = {"active_model": "Qwen3-Coder-30B"}
            self.assertEqual(reg_missing._inspect_openbot_drift(desc), ("not_configured", []))

            db_path = root / "openbot.db"
            conn = sqlite3.connect(str(db_path))
            conn.execute("CREATE TABLE projection_agents (agent_id TEXT, model TEXT, agent_json TEXT)")
            conn.execute(
                "INSERT INTO projection_agents VALUES (?, ?, ?)",
                ("a1", "ojasrun-local/old-model", json.dumps({"name": "Coder"})),
            )
            conn.commit()
            conn.close()
            before_bytes = db_path.read_bytes()

            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=root / "state2",
                openbot_db_path=db_path,
            )
            drift_state, drift_items = reg._inspect_openbot_drift(desc)
            self.assertEqual(drift_state, "drifted")
            self.assertTrue(any("Coder" in d and "old-model" in d for d in drift_items))
            self.assertEqual(db_path.read_bytes(), before_bytes)


if __name__ == "__main__":
    unittest.main()
