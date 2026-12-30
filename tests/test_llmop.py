import json
from pathlib import Path
import tempfile
import threading
import unittest
import unittest.mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from harness.llmop import (
    HFDownloadManager,
    LLMOpManager,
    estimate_fit_for_ram,
    validate_hf_repo_id,
)
from harness.mac_bridge import BridgeServer
from harness.security import AuditLogger, generate_token


class LLMOpTests(unittest.TestCase):
    def test_hf_repo_validation(self):
        self.assertEqual(validate_hf_repo_id("mlx-community/Qwen4-35B-A3B-oQ4e-mtp"), "mlx-community/Qwen4-35B-A3B-oQ4e-mtp")
        for bad in ("", "no-slash", "../etc/passwd", "org/model;rm -rf /", "a/b/c"):
            with self.assertRaises(ValueError):
                validate_hf_repo_id(bad)

    def test_memory_fit_classification(self):
        self.assertEqual(estimate_fit_for_ram(18.0, 42.0)[0], "comfortable")
        self.assertEqual(estimate_fit_for_ram(32.0, 42.0)[0], "tight")
        self.assertEqual(estimate_fit_for_ram(45.0, 42.0)[0], "too_large")
        self.assertEqual(estimate_fit_for_ram(None, 42.0)[0], "unknown")

    def test_optimization_receipt_and_usage_dashboard(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            mgr = LLMOpManager(
                workspace=workspace,
                state_dir=state_dir,
                audit=AuditLogger(state_dir),
                ojasrun_base="http://127.0.0.1:19876",
            )
            # Fresh install must not fabricate a default model
            fresh_ep = mgr.active_endpoint({"backends": [], "hardware": {}})
            self.assertEqual(fresh_ep["model_id"], "")
            self.assertEqual(fresh_ep["serve_state"], "none")

            # Unknown model selection must fail loudly
            with self.assertRaises(ValueError):
                mgr.select_model("definitely-not-installed-xyz-999")

            # Sensitive dir cannot be added as a model dir
            with self.assertRaises(ValueError):
                mgr.add_model_dir(str(Path("/")))

            # Apply recipe cleanly against offline mock base
            res = mgr.run_optimization(
                model_id="local-test-model",
                techniques=["metal_wired_limit", "priority_lanes", "auto_kvzip"],
                run_probe=False,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["receipt"]["status"], "configured")
            self.assertFalse(res["receipt"]["runtime_applied"])
            self.assertEqual(len(res["optimization"]["receipts"]), 1)

            # Live probe must refuse to probe a different advertised model
            with unittest.mock.patch(
                "harness.llmop._loopback_get_json",
                return_value=(200, {"data": [{"id": "other-model-only"}]}, None),
            ):
                probe = LLMOpManager._run_live_probe("http://127.0.0.1:19876/v1", "local-test-model")
            self.assertFalse(probe["ok"])
            self.assertIn("not currently served", probe["reason"])

            # Before/After report flags reference measurement honestly on mismatched model
            ba = mgr.get_before_after_report({"backends": [], "hardware": {"hw_model": "Mac17,9", "total_ram_gb": 48.0}})
            self.assertTrue(ba["reference_measurement"])

            # Usage dashboard falls back cleanly for unknown cost tier
            usage = mgr.collect_usage_dashboard(include_test_traces=False, selected_cost_tier="nonexistent_tier")
            self.assertGreaterEqual(usage["total_tokens"], 0)
            self.assertEqual(usage["local_api_spend_usd"], 0.0)
            self.assertEqual(usage["selected_cost_tier"], "claude_sonnet")
            self.assertEqual(usage["rate_card_date"], "2026-12")
            self.assertEqual(len(usage["cost_tiers"]), 4)
            # Ensure excluded test traces are tracked separately when DB exists
            if usage["source_db_present"]:
                usage_all = mgr.collect_usage_dashboard(include_test_traces=True)
                self.assertEqual(
                    usage["total_requests"] + usage["excluded_test_traces"],
                    usage_all["total_requests"],
                )

    def test_bridge_llmop_endpoints(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            token = generate_token(32)
            server = BridgeServer(workspace=workspace, state_dir=Path(tmp), token=token)
            port = server.start()
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                def get(path):
                    req = Request(f"http://127.0.0.1:{port}{path}", headers={"Authorization": f"Bearer {token}"})
                    with urlopen(req, timeout=5) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))

                code, dash = get("/api/v1/llmop/dashboard")
                self.assertEqual(code, 200)
                self.assertIn("hardware_runtime", dash)
                self.assertIn("usage", dash)
                self.assertIn("before_after", dash)
                self.assertGreaterEqual(len(dash["before_after"]["rows"]), 4)

                code, mods = get("/api/v1/llmop/models")
                self.assertEqual(code, 200)
                self.assertIsInstance(mods["models"], list)

                code, opt = get("/api/v1/llmop/optimize")
                self.assertEqual(code, 200)
                self.assertEqual(len(opt["techniques"]), 6)

                # Bad HF repo rejected cleanly
                bad_req = Request(
                    f"http://127.0.0.1:{port}/api/v1/llmop/hf/download",
                    data=json.dumps({"repo_id": "../bad"}).encode("utf-8"),
                    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(bad_req, timeout=5)
                self.assertEqual(ctx.exception.code, 400)
            finally:
                server.stop()
                t.join(timeout=3)

    def test_hf_download_progress_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "hf.log"
            log.write_text(
                "Fetching 5 files:  40%|████      | 2/5 [00:12<00:18,  6.0s/it]\n"
                "weights.safetensors:  65%|██████▌   | 13.0GB/20.0GB [00:45<00:24, 290MB/s]\n",
                encoding="utf-8",
            )
            rec = {
                "job_id": "hf-test",
                "repo_id": "org/model",
                "status": "downloading",
                "started_at": "2026-12-30T00:00:00+00:00",
                "finished_at": "2026-12-30T00:00:45+00:00",
                "exit_code": None,
                "log_path": str(log),
                "dest_dir": "HF cache",
            }
            pub = HFDownloadManager._public(rec)
            self.assertEqual(pub["progress_percent"], 65.0)
            self.assertEqual(pub["downloaded_label"], "13.0GB/20.0GB")
            self.assertEqual(pub["eta_label"], "ETA 00:24")
            self.assertEqual(pub["elapsed_seconds"], 45.0)

            rec["status"] = "completed"
            self.assertEqual(HFDownloadManager._public(rec)["progress_percent"], 100.0)

    def test_serve_model_paths(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            model_dir = Path(tmp) / "my-model"
            model_dir.mkdir(parents=True)
            mgr = LLMOpManager(
                workspace=workspace,
                state_dir=state_dir,
                audit=AuditLogger(state_dir),
                ojasrun_base="http://127.0.0.1:19876",
            )
            discovered_offline = [{
                "id": "org/my-model",
                "name": "my-model",
                "source": "local_disk",
                "path": str(model_dir),
                "live": False,
                "base_url": None,
            }]
            # Offline OjasRun returns clear error
            with unittest.mock.patch.object(
                mgr, "discover_local_models", return_value=discovered_offline
            ), unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime",
                return_value={"ojasrun_online": False, "backends": [], "hardware": {}},
            ):
                res = mgr.serve_model("org/my-model")
            self.assertFalse(res["ok"])
            self.assertEqual(res["serve_state"], "pending_serve")
            self.assertIn("offline", res["error"].lower())

            # Already live fast-path succeeds without posting onboard
            discovered_live = [{
                **discovered_offline[0],
                "live": True,
                "base_url": "http://127.0.0.1:19876/v1",
            }]
            with unittest.mock.patch.object(
                mgr, "discover_local_models", return_value=discovered_live
            ), unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime",
                return_value={"ojasrun_online": True, "backends": [{"reachable": True, "models": ["org/my-model"], "base_url": "http://127.0.0.1:19876/v1"}], "hardware": {}},
            ):
                res_live = mgr.serve_model("org/my-model")
            self.assertTrue(res_live["ok"])
            self.assertTrue(res_live["already_live"])

            # Mocked onboard success updates state and returns serving
            with unittest.mock.patch.object(
                mgr, "discover_local_models", return_value=discovered_offline
            ), unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime",
                return_value={"ojasrun_online": True, "backends": [], "hardware": {}},
            ), unittest.mock.patch(
                "harness.llmop._loopback_post_json",
                return_value=(200, {"ok": True}, None),
            ) as mock_post:
                res_onboard = mgr.serve_model("org/my-model")
            self.assertTrue(res_onboard["ok"])
            self.assertEqual(res_onboard["serve_state"], "serving")
            self.assertTrue(mock_post.call_args[0][0].endswith("/api/models/onboard"))


if __name__ == "__main__":
    unittest.main()
