import json
import os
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
                        "verified": True,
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


    def test_registration_requires_explicit_verified_true(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid_dir = root / "model"
            valid_dir.mkdir()
            descriptor = {
                "registered_models": [
                    {"model_id": "Verified-1", "model_path": str(valid_dir), "verified": True},
                    {"model_id": "MissingFlag", "model_path": str(valid_dir)},
                    {"model_id": "NullFlag", "model_path": str(valid_dir), "verified": None},
                    {"model_id": "FalseFlag", "model_path": str(valid_dir), "verified": False},
                ]
            }
            ids = [r["model_id"] for r in ConnectorRegistry._registered_models_for_sync(descriptor)]
            self.assertEqual(ids, ["Verified-1"])

    def test_opencode_sync_preserves_private_file_permissions(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oc_path = root / "opencode.jsonc"
            oc_path.write_text('{"provider": {"ojasrun-local": {"models": {}}}}\n')
            os.chmod(oc_path, 0o600)
            descriptor = {
                "active_model": "Verified-1",
                "engine_kind": "omlx",
                "openai_base_url": "http://127.0.0.1:8765/v1",
                "context_limit": 65536,
                "output_limit": 16384,
                "registered_models": [
                    {"model_id": "Verified-1", "verified": True, "context_length": 65536, "output_limit": 16384}
                ],
            }
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=root / "state",
                provider_descriptor_provider=lambda: descriptor,
                opencode_config_path=oc_path,
                openbot_db_path=root / "missing.db",
            )
            res = reg._sync_opencode_from_descriptor(descriptor)
            self.assertTrue(res["synced"])
            self.assertEqual(oc_path.stat().st_mode & 0o777, 0o600)

    def test_sync_all_connected_reports_no_success_when_skipped_or_off(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oc_path = root / "opencode.jsonc"
            oc_path.write_text('{"provider": {}}\n')
            before = oc_path.read_bytes()
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=root / "state",
                provider_descriptor_provider=lambda: {
                    "active_model": "Verified-1",
                    "openai_base_url": "http://127.0.0.1:8765/v1",
                    "context_limit": 65536,
                    "output_limit": 16384,
                    "registered_models": [{"model_id": "Verified-1", "verified": True}],
                },
                opencode_config_path=oc_path,
                openbot_db_path=root / "missing.db",
            )
            items = [
                {
                    "id": "opencode", "name": "OpenCode", "role": "harness", "detected": True,
                    "connected": True, "status": "connected", "sync_state": "synced",
                    "metadata": {"auto_register": False},
                },
                {
                    "id": "pi", "name": "Pi", "role": "harness", "detected": True,
                    "connected": False, "status": "detected", "sync_state": "not_configured",
                    "metadata": {},
                },
                {
                    "id": "claude", "name": "Claude Code", "role": "harness", "detected": True,
                    "connected": False, "status": "detected", "metadata": {},
                },
            ]
            with patch.object(reg, "list_connectors", return_value=items):
                res = reg.sync_all_connected()
            self.assertFalse(res["ok"])
            self.assertEqual(res["synced_count"], 0)
            self.assertEqual(res["skipped_count"], 3)
            self.assertEqual(oc_path.read_bytes(), before, "unopted-in/disconnected configs must not be written")

    def test_disconnected_harness_prevented_from_writes(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oc_path = root / "opencode.jsonc"
            oc_path.write_text('{"provider": {}}\n')
            before = oc_path.read_bytes()
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=root / "state",
                provider_descriptor_provider=lambda: {
                    "active_model": "Verified-1",
                    "openai_base_url": "http://127.0.0.1:8765/v1",
                    "context_limit": 65536,
                    "output_limit": 16384,
                    "registered_models": [{"model_id": "Verified-1", "verified": True}],
                },
                opencode_config_path=oc_path,
                openbot_db_path=root / "missing.db",
            )
            items = [{
                "id": "opencode", "name": "OpenCode", "role": "harness", "detected": True,
                "connected": False, "status": "detected", "sync_state": "not_configured",
                "metadata": {"auto_register": True},
            }]
            with patch.object(reg, "list_connectors", return_value=items):
                res = reg.sync_all_connected()
            self.assertFalse(res["ok"])
            self.assertEqual(res["synced_count"], 0)
            self.assertEqual(oc_path.read_bytes(), before)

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


    # --- Consent, preservation, sync and restore regressions ---

    def _opencode_descriptor(self, root: Path, **overrides):
        valid_dir = root / "model"
        valid_dir.mkdir(exist_ok=True)
        desc = {
            "active_model": "Verified-1",
            "engine_kind": "omlx",
            "openai_base_url": "http://127.0.0.1:8765/v1",
            "context_limit": 65536,
            "output_limit": 16384,
            "is_vlm": False,
            "vision_enabled": False,
            "supports_tools": True,
            "registered_models": [
                {
                    "model_id": "Verified-1",
                    "model_path": str(valid_dir),
                    "verified": True,
                    "context_length": 32768,
                    "output_limit": 8192,
                    "is_vlm": True,
                    "vision_enabled": True,
                    "supports_tools": True,
                }
            ],
        }
        desc.update(overrides)
        return desc

    def test_auto_register_opt_in_preference_and_sync_counts(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oc_path = root / "opencode.jsonc"
            original = (
                '{\n'
                '  "defaults": {"model": "anthropic-custom/claude"},\n'
                '  "provider": {\n'
                '    "anthropic-custom": {"name": "Keep Me"},\n'
                '    "ojasrun-local": {"options": {"baseURL": "http://127.0.0.1:9999/v1"}, "models": {}}\n'
                '  }\n'
                '}\n'
            )
            oc_path.write_text(original, encoding="utf-8")
            desc = self._opencode_descriptor(root)
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=root / "state",
                provider_descriptor_provider=lambda: desc,
                opencode_config_path=oc_path,
                openbot_db_path=root / "missing.db",
            )
            # Detection + drift alone must never write config or opt in.
            with patch("harness.connectors._find_executable", return_value=Path("/usr/bin/true")), \
                 patch("harness.connectors._run_quick", return_value=(0, "1.0", "", None)):
                item = reg._detect_opencode({"connected": True, "verified": True})
            self.assertTrue(item["connected"])
            self.assertFalse(item["metadata"]["auto_register"])
            self.assertEqual(item["metadata"]["registration_mode"], "manual")
            self.assertEqual(oc_path.read_text(encoding="utf-8"), original)

            manual_items = [
                item,
                {"id": "openbot", "name": "OpenBot", "role": "harness", "detected": True, "connected": False, "metadata": {}},
                {"id": "claude", "name": "Claude Code", "role": "harness", "detected": True, "connected": False, "metadata": {}},
            ]
            with patch.object(reg, "list_connectors", return_value=manual_items):
                skipped = reg.sync_all_connected(desc)
            self.assertFalse(skipped["ok"])
            self.assertEqual(skipped["synced_count"], 0)
            self.assertEqual(skipped["skipped_count"], 3)
            self.assertEqual(skipped["manual_count"], 2)
            self.assertEqual(oc_path.read_text(encoding="utf-8"), original)

            pref = reg.connect("opencode", {"preference_only": True, "auto_register": True})
            self.assertTrue(pref["ok"])
            self.assertTrue(pref["connector"]["metadata"]["auto_register"])
            self.assertEqual(pref["connector"]["metadata"]["registration_mode"], "automatic")
            self.assertEqual(oc_path.read_text(encoding="utf-8"), original)

            opt_in_item = {
                **item,
                "connected": True,
                "metadata": {**item["metadata"], "auto_register": True, "registration_mode": "automatic"},
            }
            with patch.object(reg, "list_connectors", return_value=[
                opt_in_item,
                {"id": "openbot", "name": "OpenBot", "role": "harness", "detected": True, "connected": False, "metadata": {}},
                {"id": "claude", "name": "Claude Code", "role": "harness", "detected": True, "connected": False, "metadata": {}},
            ]):
                synced = reg.sync_all_connected(desc)
            self.assertTrue(synced["ok"])
            self.assertEqual(synced["synced_count"], 1)
            self.assertEqual(synced["skipped_count"], 2)
            self.assertEqual(synced["manual_count"], 2)
            by_id = {r["id"]: r for r in synced["results"]}
            self.assertTrue(by_id["opencode"]["synced"])
            self.assertTrue(by_id["openbot"]["manual"])
            self.assertTrue(by_id["claude"]["manual"])
            written = json.loads(oc_path.read_text(encoding="utf-8"))
            self.assertIn("Verified-1", {m.get("id") for m in written["provider"]["ojasrun-local"]["models"].values()})
            self.assertIn("anthropic-custom", written["provider"])
            self.assertEqual(written["defaults"]["model"], "anthropic-custom/claude")

            # Disabling the preference stops future automatic writes without reverting config.
            before_disable = oc_path.read_bytes()
            off = reg.connect("opencode", {"preference_only": True, "auto_register": False})
            self.assertTrue(off["ok"])
            self.assertFalse(off["connector"]["metadata"]["auto_register"])
            self.assertEqual(off["connector"]["metadata"]["registration_mode"], "manual")
            self.assertEqual(oc_path.read_bytes(), before_disable)
            off_item = {
                **item,
                "connected": True,
                "metadata": {**item["metadata"], "auto_register": False, "registration_mode": "manual"},
            }
            with patch.object(reg, "list_connectors", return_value=[off_item]):
                off_sync = reg.sync_all_connected(desc)
            self.assertFalse(off_sync["ok"])
            self.assertEqual(off_sync["synced_count"], 0)
            self.assertEqual(oc_path.read_bytes(), before_disable)

            # Manual-only connectors reject automatic-registration preference honestly.
            unsupported = reg.connect("openbot", {"preference_only": True, "auto_register": True})
            self.assertFalse(unsupported["ok"])
            self.assertTrue(unsupported["skipped"])
            self.assertTrue(unsupported["manual"])

    def test_opencode_sync_requires_verified_true_for_each_registered_model(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oc_path = root / "opencode.jsonc"
            valid_dir = root / "model"
            valid_dir.mkdir()
            descriptor = {
                "active_model": "Active-Unverified",
                "openai_base_url": "http://127.0.0.1:8765/v1",
                "context_limit": 65536,
                "output_limit": 16384,
                "registered_models": [
                    {"model_id": "Active-Unverified", "model_path": str(valid_dir)},
                    {"model_id": "Null-Flag", "model_path": str(valid_dir), "verified": None},
                    {"model_id": "False-Flag", "model_path": str(valid_dir), "verified": False},
                    {
                        "model_id": "Verified-1",
                        "model_path": str(valid_dir),
                        "verified": True,
                        "context_length": 32768,
                        "output_limit": 8192,
                        "supports_tools": True,
                    },
                ],
            }
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=root / "state",
                provider_descriptor_provider=lambda: descriptor,
                opencode_config_path=oc_path,
                openbot_db_path=root / "missing.db",
            )
            res = reg._sync_opencode_from_descriptor(descriptor)
            self.assertTrue(res["synced"])
            models = json.loads(oc_path.read_text(encoding="utf-8"))["provider"]["ojasrun-local"]["models"]
            ids = {str(entry.get("id")) for entry in models.values()}
            self.assertIn("Verified-1", ids)
            self.assertNotIn("Active-Unverified", ids)
            self.assertNotIn("Null-Flag", ids)
            self.assertNotIn("False-Flag", ids)
            # Aliases target the active model without registering unverified individual models.
            self.assertEqual(models["active"]["id"], "ojasrun/active")
            self.assertEqual(models["local-only"]["id"], "ojasrun/local-only")
            self.assertEqual(models["auto"]["id"], "ojasrun/auto")
            state, drift = reg._inspect_opencode_drift(descriptor)
            self.assertEqual(state, "synced")
            self.assertEqual(drift, [])

    def test_opencode_sync_preserves_existing_defaults_options_and_custom_models(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oc_path = root / "opencode.jsonc"
            oc_path.write_text(
                json.dumps({
                    "defaults": {"model": "anthropic-custom/claude", "temperature": 0.2},
                    "theme": "dark",
                    "provider": {
                        "anthropic-custom": {"name": "Keep Me"},
                        "ojasrun-local": {
                            "name": "My Local Provider",
                            "npm": "custom-npm",
                            "options": {
                                "baseURL": "http://127.0.0.1:9999/v1",
                                "timeout": 123,
                                "apiKey": "custom-key",
                                "extra": True,
                            },
                            "models": {
                                "kept-model": {"id": "kept-model", "name": "My Kept", "custom": "yes"},
                                "verified-alias": {"id": "Verified-1", "name": "User Chosen Name", "customField": 42},
                                "dupe": {"id": "Verified-1", "name": "Duplicate Identity"},
                            },
                        },
                    },
                }, indent=2),
                encoding="utf-8",
            )
            os.chmod(oc_path, 0o600)
            desc = self._opencode_descriptor(root)
            desc["registered_models"].append({
                "model_id": "Verified-2",
                "model_path": str(root / "model"),
                "verified": True,
                "context_length": 16384,
                "output_limit": 4096,
                "supports_tools": False,
            })
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=root / "state",
                provider_descriptor_provider=lambda: desc,
                opencode_config_path=oc_path,
                openbot_db_path=root / "missing.db",
            )
            res = reg._sync_opencode_from_descriptor(desc)
            self.assertTrue(res["synced"])
            written = json.loads(oc_path.read_text(encoding="utf-8"))
            self.assertEqual(written["defaults"]["model"], "anthropic-custom/claude")
            self.assertEqual(written["defaults"]["temperature"], 0.2)
            self.assertEqual(written["theme"], "dark")
            self.assertEqual(written["provider"]["anthropic-custom"], {"name": "Keep Me"})
            prov = written["provider"]["ojasrun-local"]
            self.assertEqual(prov["name"], "My Local Provider")
            self.assertEqual(prov["npm"], "custom-npm")
            self.assertEqual(prov["options"]["timeout"], 123)
            self.assertEqual(prov["options"]["apiKey"], "custom-key")
            self.assertTrue(prov["options"]["extra"])
            models = prov["models"]
            self.assertEqual(models["kept-model"], {"id": "kept-model", "name": "My Kept", "custom": "yes"})
            # Existing identity updated with verified capabilities, keeping user display name and custom field.
            migrated = models["verified-alias"]
            self.assertEqual(migrated["name"], "User Chosen Name")
            self.assertEqual(migrated["customField"], 42)
            self.assertEqual(migrated["limit"]["context"], 32768)
            self.assertEqual(migrated["modalities"]["input"], ["text", "image"])
            # Duplicate identity pruned; new verified model appended with capabilities.
            verified_entries = [key for key, entry in models.items() if entry.get("id") == "Verified-1"]
            self.assertEqual(verified_entries, ["verified-alias"])
            self.assertIn("dupe", (models.keys() | {"dupe"}) - set(models.keys()))
            self.assertEqual(models["verified-2"]["tool_call"], False)
            self.assertEqual(os.stat(oc_path).st_mode & 0o777, 0o600)

    def test_opencode_backup_restore_preserves_exact_bytes_mode_and_disables_writes(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oc_path = root / "opencode.jsonc"
            original = (
                '{\n'
                '  // user comment preserved through restore\n'
                '  "provider": {"ojasrun-local": {"models": {}}, "mine": {"name": "Keep"}},\n'
                '  "defaults": {"model": "mine/current"}\n'
                '}\n'
            ).encode("utf-8")
            oc_path.write_bytes(original)
            os.chmod(oc_path, 0o600)
            desc = self._opencode_descriptor(root)
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=root / "state",
                provider_descriptor_provider=lambda: desc,
                opencode_config_path=oc_path,
                openbot_db_path=root / "missing.db",
            )
            baseline = reg._capture_opencode_baseline({})
            reg._update_connector_state("opencode", {**baseline, "connected": True, "verified": True})
            res = reg._sync_opencode_from_descriptor(desc)
            self.assertTrue(res["synced"])
            self.assertNotEqual(oc_path.read_bytes(), original)
            self.assertEqual(os.stat(oc_path).st_mode & 0o777, 0o600)

            restored = reg.connect("opencode", {"restore_backup": True})
            self.assertTrue(restored["ok"])
            self.assertFalse(restored["connector"]["connected"])
            self.assertFalse(restored["connector"]["metadata"]["restore_available"])
            self.assertEqual(oc_path.read_bytes(), original)
            self.assertEqual(os.stat(oc_path).st_mode & 0o777, 0o600)

            # After restore, automatic sync must not write again.
            stale = {
                "id": "opencode", "name": "OpenCode", "role": "harness", "detected": True,
                "connected": False, "sync_state": "not_configured",
                "metadata": {"auto_register": True},
            }
            with patch.object(reg, "list_connectors", return_value=[stale]):
                after = reg.sync_all_connected(desc)
            self.assertFalse(after["ok"])
            self.assertEqual(oc_path.read_bytes(), original)
            self.assertEqual(os.stat(oc_path).st_mode & 0o777, 0o600)

    def test_pi_preserves_config_restores_backup_and_exposes_available_models(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / "state"
            isolated = state / "connectors" / "pi" / "agent-dir"
            isolated.mkdir(parents=True)
            models_path = isolated / "models.json"
            settings_path = isolated / "settings.json"
            orig_models = json.dumps({
                "providers": {
                    "custom-provider": {
                        "baseUrl": "http://127.0.0.1:9999/v1",
                        "models": [{"id": "custom-model", "name": "Custom Model"}],
                    },
                    "mac_harness_local": {
                        "baseUrl": "http://127.0.0.1:7777/v1",
                        "api": "openai-completions",
                        "apiKey": "local-only",
                        "models": [{"id": "kept-user-model", "name": "Kept User", "custom": True}],
                    },
                },
                "extraTopLevel": {"keep": True},
            }, indent=2)
            orig_settings = json.dumps({
                "defaultProvider": "custom-provider",
                "defaultModel": "user-default-model",
                "customSetting": 7,
                "extensions": ["ext-x"],
            }, indent=2)
            models_path.write_text(orig_models, encoding="utf-8")
            settings_path.write_text(orig_settings, encoding="utf-8")
            os.chmod(models_path, 0o600)
            os.chmod(settings_path, 0o600)

            descriptor = {
                "active_model": "Active-Unverified",
                "openai_base_url": "http://127.0.0.1:8765/v1",
                "context_limit": 49152,
                "output_limit": 12288,
                "registered_models": [
                    {
                        "model_id": "Verified-1",
                        "verified": True,
                        "context_length": 32768,
                        "output_limit": 8192,
                        "is_vlm": True,
                        "vision_enabled": True,
                        "supports_tools": True,
                    },
                    {"model_id": "Unverified-2", "verified": None},
                ],
            }
            valid_dir = root / "model"
            valid_dir.mkdir()
            descriptor["registered_models"][0]["model_path"] = str(valid_dir)
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=state,
                provider_descriptor_provider=lambda: descriptor,
            )
            with patch("harness.connectors._find_executable", return_value=Path("/usr/bin/true")), \
                 patch("harness.connectors._loopback_get_json", return_value=(200, {"data": [{"id": "Active-Unverified"}]}, None)), \
                 patch("harness.connectors.subprocess.Popen", side_effect=OSError("skip rpc in unit test")):
                res = reg._connect_pi({"descriptor": descriptor})
            # Honest non-success result: config was written, RPC verification failed.
            self.assertFalse(res["ok"])
            self.assertIn("RPC verification failed", res["message"])
            cfg = json.loads(models_path.read_text(encoding="utf-8"))
            self.assertTrue(cfg["extraTopLevel"]["keep"])
            self.assertIn("custom-provider", cfg["providers"])
            self.assertEqual(cfg["providers"]["mac_harness_local"]["models"][0]["id"], "kept-user-model")
            self.assertTrue(cfg["providers"]["mac_harness_local"]["models"][0]["custom"])
            by_id = {m["id"]: m for m in cfg["providers"]["mac_harness_local"]["models"]}
            self.assertIn("ojasrun/active", by_id)
            self.assertIn("Verified-1", by_id)
            self.assertEqual(by_id["Verified-1"]["input"], ["text", "image"])
            self.assertNotIn("Active-Unverified", by_id)
            self.assertNotIn("Unverified-2", by_id)
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
            self.assertEqual(settings["defaultProvider"], "custom-provider")
            self.assertEqual(settings["defaultModel"], "user-default-model")
            self.assertEqual(settings["customSetting"], 7)
            self.assertEqual(settings["extensions"], ["ext-x"])

            available = reg._pi_available_models()
            available_ids = {m["id"] for m in available}
            self.assertIn("Verified-1", available_ids)
            self.assertIn("kept-user-model", available_ids)
            self.assertNotIn("ojasrun/active", available_ids)
            verified_entry = next(m for m in available if m["id"] == "Verified-1")
            self.assertEqual(verified_entry["input"], ["text", "image"])

            restored = reg.connect("pi", {"restore_backup": True})
            self.assertTrue(restored["ok"])
            self.assertEqual(models_path.read_text(encoding="utf-8"), orig_models)
            self.assertEqual(settings_path.read_text(encoding="utf-8"), orig_settings)
            self.assertEqual(os.stat(models_path).st_mode & 0o777, 0o600)
            self.assertEqual(os.stat(settings_path).st_mode & 0o777, 0o600)
            self.assertFalse(restored["connector"]["connected"])
            self.assertFalse(restored["connector"]["metadata"]["rpc_verified"])
            self.assertFalse(restored["connector"]["metadata"]["restore_available"])

    def test_manual_and_skipped_results_do_not_claim_success(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = ConnectorRegistry(workspace=workspace, state_dir=root / "state")
            with patch("harness.connectors._find_executable", return_value=Path("/usr/bin/true")):
                claude = reg.connect("claude", {})
            self.assertFalse(claude["ok"])
            self.assertTrue(claude["skipped"])
            self.assertTrue(claude["manual"])
            self.assertIn("project", claude["message"].lower())

            with patch("harness.connectors.HERMES_APP", root), \
                 patch("harness.connectors._find_executable", return_value=None):
                hermes = reg.connect("hermes", {})
            self.assertFalse(hermes["ok"])
            self.assertTrue(hermes["skipped"])
            self.assertTrue(hermes["manual"])
            self.assertIn("manual", hermes["message"].lower())

            # Off/no opt-in batch result never reports success.
            items = [
                {"id": "opencode", "name": "OpenCode", "detected": True},
                {"id": "hermes", "name": "Hermes Agent", "detected": False},
            ]
            with patch.object(reg, "list_connectors", return_value=items), \
                 patch.object(reg, "connect", return_value={"ok": False, "skipped": True, "manual": True, "message": "manual"}):
                report = reg.connect_all_available()
            self.assertFalse(report["ok"])
            self.assertEqual(report["connected_count"], 0)
            self.assertEqual(report["skipped_count"], 2)
            self.assertEqual(report["manual_count"], 1)

    def test_opencode_registers_everyday_alias_with_honest_modalities(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oc_path = root / "opencode.jsonc"
            descriptor = {
                "active_model": "Qwen3-Coder-30B",
                "engine_kind": "omlx",
                "openai_base_url": "http://127.0.0.1:8765/v1",
                "context_limit": 49152,
                "output_limit": 12288,
                "is_vlm": True,
                "vision_enabled": False,
                "supports_tools": True,
                "registered_models": [],
            }
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=root / "state",
                provider_descriptor_provider=lambda: descriptor,
                opencode_config_path=oc_path,
                openbot_db_path=root / "missing.db",
            )
            res = reg._sync_opencode_from_descriptor(descriptor)
            self.assertTrue(res["synced"])
            models = json.loads(oc_path.read_text(encoding="utf-8"))["provider"]["ojasrun-local"]["models"]
            everyday = models["everyday"]
            self.assertEqual(everyday["id"], "ojasrun/everyday")
            self.assertEqual(everyday["name"], "OjasRun Everyday (Qwen3-Coder-30B · oMLX)")
            self.assertEqual(everyday["modalities"]["input"], ["text"])
            self.assertEqual(everyday["modalities"]["output"], ["text"])
            self.assertEqual(everyday["limit"], {"context": 49152, "output": 12288})
            self.assertTrue(everyday["tool_call"])
            # Strict pinned alias and existing managed aliases remain intact.
            self.assertEqual(models["active"]["id"], "ojasrun/active")
            self.assertEqual(models["active"]["modalities"]["input"], ["text"])
            self.assertEqual(models["local-only"]["id"], "ojasrun/local-only")
            self.assertEqual(models["auto"]["id"], "ojasrun/auto")
            self.assertEqual(reg._inspect_opencode_drift(descriptor), ("synced", []))

            # Image capability is advertised only when vision is actually enabled.
            vision_desc = {**descriptor, "vision_enabled": True}
            reg._sync_opencode_from_descriptor(vision_desc)
            models = json.loads(oc_path.read_text(encoding="utf-8"))["provider"]["ojasrun-local"]["models"]
            self.assertEqual(models["everyday"]["modalities"]["input"], ["text", "image"])
            self.assertEqual(models["active"]["modalities"]["input"], ["text", "image"])
            self.assertEqual(reg._inspect_opencode_drift(vision_desc), ("synced", []))

    def test_opencode_drift_detects_everyday_alias_regressions(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oc_path = root / "opencode.jsonc"
            descriptor = {
                "active_model": "Qwen3-Coder-30B",
                "engine_kind": "omlx",
                "openai_base_url": "http://127.0.0.1:8765/v1",
                "context_limit": 49152,
                "output_limit": 12288,
                "is_vlm": True,
                "vision_enabled": False,
                "supports_tools": True,
                "registered_models": [],
            }
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=root / "state",
                provider_descriptor_provider=lambda: descriptor,
                opencode_config_path=oc_path,
                openbot_db_path=root / "missing.db",
            )
            reg._sync_opencode_from_descriptor(descriptor)
            snapshot = json.loads(oc_path.read_text(encoding="utf-8"))

            missing = json.loads(json.dumps(snapshot))
            del missing["provider"]["ojasrun-local"]["models"]["everyday"]
            oc_path.write_text(json.dumps(missing), encoding="utf-8")
            state, drift = reg._inspect_opencode_drift(descriptor)
            self.assertEqual(state, "drifted")
            self.assertTrue(any("everyday" in item for item in drift))

            fake_vision = json.loads(json.dumps(snapshot))
            fake_vision["provider"]["ojasrun-local"]["models"]["everyday"]["modalities"]["input"] = ["text", "image"]
            oc_path.write_text(json.dumps(fake_vision), encoding="utf-8")
            state, drift = reg._inspect_opencode_drift(descriptor)
            self.assertEqual(state, "drifted")
            self.assertTrue(any("everyday modalities.input" in item for item in drift))

            wrong_limit = json.loads(json.dumps(snapshot))
            wrong_limit["provider"]["ojasrun-local"]["models"]["everyday"]["limit"]["context"] = 1
            oc_path.write_text(json.dumps(wrong_limit), encoding="utf-8")
            state, drift = reg._inspect_opencode_drift(descriptor)
            self.assertEqual(state, "drifted")
            self.assertTrue(any("everyday context limit" in item for item in drift))

            wrong_output_limit = json.loads(json.dumps(snapshot))
            wrong_output_limit["provider"]["ojasrun-local"]["models"]["everyday"]["limit"]["output"] = 1
            oc_path.write_text(json.dumps(wrong_output_limit), encoding="utf-8")
            state, drift = reg._inspect_opencode_drift(descriptor)
            self.assertEqual(state, "drifted")
            self.assertTrue(any("everyday output limit is 1 (expected 12288)" in item for item in drift))

            wrong_active_output = json.loads(json.dumps(snapshot))
            wrong_active_output["provider"]["ojasrun-local"]["models"]["active"]["limit"]["output"] = 1
            oc_path.write_text(json.dumps(wrong_active_output), encoding="utf-8")
            state, drift = reg._inspect_opencode_drift(descriptor)
            self.assertEqual(state, "drifted")
            self.assertTrue(any("active output limit is 1 (expected 12288)" in item for item in drift))

            oc_path.write_text(json.dumps(snapshot), encoding="utf-8")
            self.assertEqual(reg._inspect_opencode_drift(descriptor), ("synced", []))

    def test_everyday_is_classified_as_managed_alias_not_user_model(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oc_path = root / "opencode.jsonc"
            oc_path.write_text(json.dumps({
                "provider": {
                    "ojasrun-local": {
                        "models": {
                            "active": {"id": "ojasrun/active"},
                            "everyday": {"id": "ojasrun/everyday"},
                            "local-only": {"id": "ojasrun/local-only"},
                            "auto": {"id": "ojasrun/auto"},
                            "shadow-everyday": {"id": "ojasrun/everyday"},
                            "user-model": {"id": "User-1", "name": "User Model"},
                        }
                    }
                }
            }), encoding="utf-8")
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=root / "state",
                opencode_config_path=oc_path,
                openbot_db_path=root / "missing.db",
            )
            available = reg._opencode_available_models()
            self.assertEqual([m["id"] for m in available], ["User-1"])
            self.assertEqual([m["slug"] for m in available], ["user-model"])

            registered = [
                {"model_id": "ojasrun/everyday", "verified": True},
                {"model_id": "User-1", "verified": True},
            ]
            sync_ids = [r["model_id"] for r in reg._registered_models_for_sync({"registered_models": registered})]
            self.assertEqual(sync_ids, ["User-1"])

            # A verified model whose preferred slug is 'everyday' cannot overwrite the alias.
            descriptor = {
                "active_model": "User-1",
                "openai_base_url": "http://127.0.0.1:8765/v1",
                "context_limit": 65536,
                "output_limit": 16384,
                "registered_models": [
                    {"model_id": "User-2", "slug": "everyday", "verified": True},
                    {"model_id": "User-1", "verified": True},
                ],
            }
            reg._sync_opencode_from_descriptor(descriptor)
            models = json.loads(oc_path.read_text(encoding="utf-8"))["provider"]["ojasrun-local"]["models"]
            self.assertEqual(models["everyday"]["id"], "ojasrun/everyday")
            user2_slugs = [key for key, entry in models.items() if entry.get("id") == "User-2"]
            self.assertEqual(len(user2_slugs), 1)
            self.assertNotEqual(user2_slugs[0], "everyday")

    def test_pi_registers_everyday_alias_and_drift_checks_it(self):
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
                "is_vlm": True,
                "vision_enabled": False,
                "supports_tools": True,
                "verified": True,
                "registered_models": [],
            }
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=state,
                provider_descriptor_provider=lambda: descriptor,
            )

            def _run_connect(desc):
                with patch("harness.connectors._find_executable", return_value=Path("/usr/bin/true")), \
                     patch("harness.connectors._loopback_get_json", return_value=(200, {"data": [{"id": "Qwen3-Coder-30B"}]}, None)), \
                     patch("harness.connectors.subprocess.Popen", side_effect=OSError("skip rpc in unit test")):
                    return reg._connect_pi({"descriptor": desc})

            _run_connect(descriptor)
            isolated = state / "connectors" / "pi" / "agent-dir"
            models_path = isolated / "models.json"
            cfg = json.loads(models_path.read_text(encoding="utf-8"))
            by_id = {m["id"]: m for m in cfg["providers"]["mac_harness_local"]["models"]}
            everyday = by_id["ojasrun/everyday"]
            self.assertEqual(everyday["name"], "OjasRun Everyday (Qwen3-Coder-30B)")
            self.assertEqual(everyday["input"], ["text"])
            self.assertEqual(everyday["contextWindow"], 49152)
            self.assertEqual(everyday["maxTokens"], 12288)
            self.assertTrue(everyday["tool_call"])
            self.assertEqual(by_id["ojasrun/active"]["input"], ["text"])
            available_ids = {m["id"] for m in reg._pi_available_models()}
            self.assertNotIn("ojasrun/everyday", available_ids)
            self.assertNotIn("ojasrun/active", available_ids)
            self.assertEqual(reg._inspect_pi_drift(descriptor, isolated), ("synced", []))

            vision_desc = {**descriptor, "vision_enabled": True}
            _run_connect(vision_desc)
            cfg = json.loads(models_path.read_text(encoding="utf-8"))
            by_id = {m["id"]: m for m in cfg["providers"]["mac_harness_local"]["models"]}
            self.assertEqual(by_id["ojasrun/everyday"]["input"], ["text", "image"])
            self.assertEqual(by_id["ojasrun/active"]["input"], ["text", "image"])
            self.assertEqual(reg._inspect_pi_drift(vision_desc, isolated), ("synced", []))

            # Missing alias is drift.
            missing = json.loads(json.dumps(cfg))
            missing["providers"]["mac_harness_local"]["models"] = [
                m for m in missing["providers"]["mac_harness_local"]["models"]
                if m.get("id") != "ojasrun/everyday"
            ]
            models_path.write_text(json.dumps(missing), encoding="utf-8")
            drift_state, drift = reg._inspect_pi_drift(vision_desc, isolated)
            self.assertEqual(drift_state, "drifted")
            self.assertTrue(any("Missing Pi alias 'ojasrun/everyday'" in d for d in drift))

            # Fake modality capability is drift.
            fake = json.loads(json.dumps(cfg))
            for entry in fake["providers"]["mac_harness_local"]["models"]:
                if entry.get("id") == "ojasrun/everyday":
                    entry["input"] = ["text"]
            models_path.write_text(json.dumps(fake), encoding="utf-8")
            drift_state, drift = reg._inspect_pi_drift(vision_desc, isolated)
            self.assertEqual(drift_state, "drifted")
            self.assertTrue(any("ojasrun/everyday input" in d for d in drift))


    # --- Phase 2: conditional honest vision alias ---

    def _vision_opencode_descriptor(self, root: Path, **overrides):
        desc = {
            "active_model": "Qwen3-Coder-30B",
            "engine_kind": "omlx",
            "openai_base_url": "http://127.0.0.1:8765/v1",
            "context_limit": 49152,
            "output_limit": 12288,
            "is_vlm": False,
            "vision_enabled": False,
            "supports_tools": True,
            "registered_models": [],
        }
        desc.update(overrides)
        return desc

    def test_opencode_vision_alias_registers_only_when_available(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oc_path = root / "opencode.jsonc"

            sidecar_desc = self._vision_opencode_descriptor(
                root, vision_available=True, vision_backend="sidecar", vision_alias="ojasrun/vision"
            )
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=root / "state",
                provider_descriptor_provider=lambda: sidecar_desc,
                opencode_config_path=oc_path,
                openbot_db_path=root / "missing.db",
            )
            reg._sync_opencode_from_descriptor(sidecar_desc)
            models = json.loads(oc_path.read_text(encoding="utf-8"))["provider"]["ojasrun-local"]["models"]
            vision = models["vision"]
            self.assertEqual(vision["id"], "ojasrun/vision")
            self.assertEqual(vision["name"], "OjasRun Vision (Qwen3-Coder-30B · sidecar)")
            self.assertEqual(vision["modalities"], {"input": ["text", "image"], "output": ["text"]})
            self.assertEqual(vision["limit"], {"context": 49152, "output": 12288})
            self.assertTrue(vision["tool_call"])
            # Primary is text-only, so active/everyday remain honest about their modality.
            self.assertEqual(models["active"]["modalities"]["input"], ["text"])
            self.assertEqual(reg._inspect_opencode_drift(sidecar_desc), ("synced", []))
            self.assertNotIn("ojasrun/vision", {m["id"] for m in reg._opencode_available_models()})

            snapshot = json.loads(oc_path.read_text(encoding="utf-8"))
            for mutate, needle in (
                (lambda cfg: cfg["provider"]["ojasrun-local"]["models"].pop("vision"), "Missing alias 'vision'"),
                (
                    lambda cfg: cfg["provider"]["ojasrun-local"]["models"]["vision"]["modalities"].update(input=["text"]),
                    "vision modalities.input",
                ),
                (
                    lambda cfg: cfg["provider"]["ojasrun-local"]["models"]["vision"]["limit"].update(context=1),
                    "vision context limit",
                ),
                (
                    lambda cfg: cfg["provider"]["ojasrun-local"]["models"]["vision"]["limit"].update(output=1),
                    "vision output limit",
                ),
            ):
                mutated = json.loads(json.dumps(snapshot))
                mutate(mutated)
                oc_path.write_text(json.dumps(mutated), encoding="utf-8")
                state, drift = reg._inspect_opencode_drift(sidecar_desc)
                self.assertEqual(state, "drifted")
                self.assertTrue(any(needle in d for d in drift), drift)

            # vision_available=False removes a stale managed vision alias and flags it as drift.
            unavailable_desc = self._vision_opencode_descriptor(
                root, vision_available=False, vision_backend=None
            )
            oc_path.write_text(json.dumps(snapshot), encoding="utf-8")
            state, drift = reg._inspect_opencode_drift(unavailable_desc)
            self.assertEqual(state, "drifted")
            # The retained image-capable everyday alias and the stale vision alias both drift.
            self.assertIn("Stale alias 'vision' present while vision backend is unavailable.", drift)
            self.assertTrue(any("everyday modalities.input" in d for d in drift), drift)
            reg._sync_opencode_from_descriptor(unavailable_desc)
            cleaned = json.loads(oc_path.read_text(encoding="utf-8"))["provider"]["ojasrun-local"]["models"]
            self.assertNotIn("vision", cleaned)
            self.assertNotIn("ojasrun/vision", {e.get("id") for e in cleaned.values() if isinstance(e, dict)})
            self.assertEqual(reg._inspect_opencode_drift(unavailable_desc), ("synced", []))

            # Older descriptor fallback: is_vlm + vision_enabled registers the vision alias.
            fallback_desc = self._vision_opencode_descriptor(
                root, is_vlm=True, vision_enabled=True
            )
            reg._sync_opencode_from_descriptor(fallback_desc)
            fallback_models = json.loads(oc_path.read_text(encoding="utf-8"))["provider"]["ojasrun-local"]["models"]
            self.assertEqual(fallback_models["vision"]["id"], "ojasrun/vision")
            self.assertEqual(fallback_models["vision"]["name"], "OjasRun Vision (Qwen3-Coder-30B · primary)")
            self.assertEqual(fallback_models["vision"]["modalities"]["input"], ["text", "image"])
            self.assertEqual(reg._inspect_opencode_drift(fallback_desc), ("synced", []))

    def test_vision_is_managed_alias_and_cannot_collide_with_user_model(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oc_path = root / "opencode.jsonc"
            oc_path.write_text(json.dumps({
                "provider": {
                    "ojasrun-local": {
                        "models": {
                            "active": {"id": "ojasrun/active"},
                            "vision": {"id": "ojasrun/vision"},
                            "shadow-vision": {"id": "ojasrun/vision"},
                            "user-model": {"id": "User-1", "name": "User Model"},
                        }
                    }
                }
            }), encoding="utf-8")
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=root / "state",
                opencode_config_path=oc_path,
                openbot_db_path=root / "missing.db",
            )
            available = reg._opencode_available_models()
            self.assertEqual([m["id"] for m in available], ["User-1"])
            registered = [
                {"model_id": "ojasrun/vision", "verified": True},
                {"model_id": "User-1", "verified": True},
            ]
            sync_ids = [
                r["model_id"]
                for r in reg._registered_models_for_sync({"registered_models": registered})
            ]
            self.assertEqual(sync_ids, ["User-1"])

            descriptor = self._vision_opencode_descriptor(
                root,
                vision_available=True,
                vision_backend="sidecar",
                active_model="User-1",
                registered_models=[
                    {"model_id": "User-2", "slug": "vision", "verified": True},
                    {"model_id": "User-1", "verified": True},
                ],
            )
            reg._sync_opencode_from_descriptor(descriptor)
            models = json.loads(oc_path.read_text(encoding="utf-8"))["provider"]["ojasrun-local"]["models"]
            self.assertEqual(models["vision"]["id"], "ojasrun/vision")
            self.assertEqual(models["vision"]["modalities"]["input"], ["text", "image"])
            user2_slugs = [key for key, entry in models.items() if entry.get("id") == "User-2"]
            self.assertEqual(len(user2_slugs), 1)
            self.assertNotEqual(user2_slugs[0], "vision")

    def test_pi_vision_alias_conditional_registration_and_drift(self):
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
                "vision_available": True,
                "vision_backend": "sidecar",
                "supports_tools": True,
                "verified": True,
                "registered_models": [],
            }
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=state,
                provider_descriptor_provider=lambda: descriptor,
            )

            def _run_connect(desc):
                with patch("harness.connectors._find_executable", return_value=Path("/usr/bin/true")), \
                     patch("harness.connectors._loopback_get_json", return_value=(200, {"data": [{"id": "Qwen3-Coder-30B"}]}, None)), \
                     patch("harness.connectors.subprocess.Popen", side_effect=OSError("skip rpc in unit test")):
                    return reg._connect_pi({"descriptor": desc})

            _run_connect(descriptor)
            isolated = state / "connectors" / "pi" / "agent-dir"
            models_path = isolated / "models.json"
            cfg = json.loads(models_path.read_text(encoding="utf-8"))
            by_id = {m["id"]: m for m in cfg["providers"]["mac_harness_local"]["models"]}
            vision = by_id["ojasrun/vision"]
            self.assertEqual(vision["name"], "OjasRun Vision (Qwen3-Coder-30B · sidecar)")
            self.assertEqual(vision["input"], ["text", "image"])
            self.assertEqual(vision["contextWindow"], 49152)
            self.assertEqual(vision["maxTokens"], 12288)
            self.assertEqual(by_id["ojasrun/active"]["input"], ["text"])
            self.assertEqual(reg._inspect_pi_drift(descriptor, isolated), ("synced", []))
            available_ids = {m["id"] for m in reg._pi_available_models()}
            self.assertNotIn("ojasrun/vision", available_ids)

            for mutate, needle in (
                (
                    lambda c: c["providers"]["mac_harness_local"]["models"].pop(
                        next(i for i, m in enumerate(c["providers"]["mac_harness_local"]["models"]) if m.get("id") == "ojasrun/vision")
                    ),
                    "Missing Pi alias 'ojasrun/vision'",
                ),
                (
                    lambda c: next(
                        m for m in c["providers"]["mac_harness_local"]["models"] if m.get("id") == "ojasrun/vision"
                    ).update(input=["text"]),
                    "ojasrun/vision input",
                ),
                (
                    lambda c: next(
                        m for m in c["providers"]["mac_harness_local"]["models"] if m.get("id") == "ojasrun/vision"
                    ).update(contextWindow=1),
                    "ojasrun/vision contextWindow",
                ),
                (
                    lambda c: next(
                        m for m in c["providers"]["mac_harness_local"]["models"] if m.get("id") == "ojasrun/vision"
                    ).update(maxTokens=1),
                    "ojasrun/vision maxTokens",
                ),
            ):
                mutated = json.loads(json.dumps(cfg))
                mutate(mutated)
                models_path.write_text(json.dumps(mutated), encoding="utf-8")
                drift_state, drift = reg._inspect_pi_drift(descriptor, isolated)
                self.assertEqual(drift_state, "drifted")
                self.assertTrue(any(needle in d for d in drift), drift)

            # vision unavailable: stale managed alias is drift and removed on sync.
            unavailable_desc = {**descriptor, "vision_available": False, "vision_backend": None}
            models_path.write_text(json.dumps(cfg), encoding="utf-8")
            drift_state, drift = reg._inspect_pi_drift(unavailable_desc, isolated)
            self.assertEqual(drift_state, "drifted")
            self.assertIn(
                "Stale alias 'ojasrun/vision' present while vision backend is unavailable.", drift
            )
            self.assertTrue(any("ojasrun/everyday input" in d for d in drift), drift)
            _run_connect(unavailable_desc)
            cleaned = json.loads(models_path.read_text(encoding="utf-8"))
            self.assertNotIn(
                "ojasrun/vision",
                {m.get("id") for m in cleaned["providers"]["mac_harness_local"]["models"]},
            )
            self.assertEqual(reg._inspect_pi_drift(unavailable_desc, isolated), ("synced", []))

            # Older descriptor fallback: is_vlm + vision_enabled registers vision.
            fallback_desc = {
                **descriptor,
                "is_vlm": True,
                "vision_enabled": True,
            }
            fallback_desc.pop("vision_available", None)
            fallback_desc.pop("vision_backend", None)
            _run_connect(fallback_desc)
            rebuilt = json.loads(models_path.read_text(encoding="utf-8"))
            by_id = {m["id"]: m for m in rebuilt["providers"]["mac_harness_local"]["models"]}
            self.assertEqual(by_id["ojasrun/vision"]["input"], ["text", "image"])
            self.assertEqual(by_id["ojasrun/vision"]["name"], "OjasRun Vision (Qwen3-Coder-30B · primary)")
            self.assertEqual(reg._inspect_pi_drift(fallback_desc, isolated), ("synced", []))

    def test_openbot_flags_vision_alias_when_vision_unavailable(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "openbot.db"
            conn = sqlite3.connect(str(db_path))
            conn.execute("CREATE TABLE projection_agents (agent_id TEXT, model TEXT, agent_json TEXT)")
            conn.execute(
                "INSERT INTO projection_agents VALUES (?, ?, ?)",
                ("a1", "ojasrun-local/vision", json.dumps({"name": "Vision Agent"})),
            )
            conn.commit()
            conn.close()
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=root / "state",
                openbot_db_path=db_path,
            )
            for descriptor in (
                {"active_model": "Qwen3-Coder-30B", "vision_available": False},
                {"active_model": "Qwen3-Coder-30B"},
            ):
                state, drift = reg._inspect_openbot_drift(descriptor)
                self.assertEqual(state, "drifted")
                self.assertEqual(len(drift), 1)
                self.assertIn("ojasrun-local/vision", drift[0])

    def test_openbot_recognizes_vision_alias_as_read_only_valid_reference(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "openbot.db"
            conn = sqlite3.connect(str(db_path))
            conn.execute("CREATE TABLE projection_agents (agent_id TEXT, model TEXT, agent_json TEXT)")
            conn.execute(
                "INSERT INTO projection_agents VALUES (?, ?, ?)",
                ("a1", "ojasrun-local/vision", json.dumps({"name": "Vision Agent"})),
            )
            conn.commit()
            conn.close()
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=root / "state",
                openbot_db_path=db_path,
            )
            self.assertEqual(
                reg._inspect_openbot_drift(
                    {"active_model": "Qwen3-Coder-30B", "vision_available": True}
                ),
                ("synced", []),
            )
            # Older descriptors without the explicit flag use the VLM+enabled fallback.
            self.assertEqual(
                reg._inspect_openbot_drift(
                    {
                        "active_model": "Qwen3-Coder-30B",
                        "is_vlm": True,
                        "vision_enabled": True,
                    }
                ),
                ("synced", []),
            )


    def test_sidecar_vision_escalates_everyday_but_not_active(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oc_path = root / "opencode.jsonc"
            descriptor = {
                "active_model": "Qwen3-Coder-30B",
                "engine_kind": "omlx",
                "openai_base_url": "http://127.0.0.1:8765/v1",
                "context_limit": 49152,
                "output_limit": 12288,
                "is_vlm": True,
                "vision_enabled": False,
                "vision_available": True,
                "vision_backend": "sidecar",
                "vision_alias": "ojasrun/vision",
                "supports_tools": True,
                "verified": True,
                "registered_models": [],
            }
            reg = ConnectorRegistry(
                workspace=workspace,
                state_dir=root / "state",
                provider_descriptor_provider=lambda: descriptor,
                opencode_config_path=oc_path,
                openbot_db_path=root / "missing.db",
            )
            reg._sync_opencode_from_descriptor(descriptor)
            models = json.loads(oc_path.read_text(encoding="utf-8"))["provider"]["ojasrun-local"]["models"]
            self.assertEqual(models["active"]["modalities"]["input"], ["text"])
            self.assertEqual(models["everyday"]["modalities"]["input"], ["text", "image"])
            self.assertEqual(models["vision"]["modalities"]["input"], ["text", "image"])
            self.assertEqual(reg._inspect_opencode_drift(descriptor), ("synced", []))

            # Pi follows the same contract: active primary-only, everyday + vision image-capable.
            state = root / "state"
            with patch("harness.connectors._find_executable", return_value=Path("/usr/bin/true")), \
                 patch("harness.connectors._loopback_get_json", return_value=(200, {"data": [{"id": "Qwen3-Coder-30B"}]}, None)), \
                 patch("harness.connectors.subprocess.Popen", side_effect=OSError("skip rpc in unit test")):
                reg._connect_pi({"descriptor": descriptor})
            isolated = state / "connectors" / "pi" / "agent-dir"
            cfg = json.loads((isolated / "models.json").read_text(encoding="utf-8"))
            by_id = {m["id"]: m for m in cfg["providers"]["mac_harness_local"]["models"]}
            self.assertEqual(by_id["ojasrun/active"]["input"], ["text"])
            self.assertEqual(by_id["ojasrun/everyday"]["input"], ["text", "image"])
            self.assertEqual(by_id["ojasrun/vision"]["input"], ["text", "image"])
            self.assertEqual(reg._inspect_pi_drift(descriptor, isolated), ("synced", []))


if __name__ == "__main__":
    unittest.main()
