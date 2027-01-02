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
    _dir_has_dflash2,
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

            # A bare short advertised name is a different identity; never probe it for org/name.
            class _FakeResp:
                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return False

                def read(self):
                    return json.dumps({"usage": {"completion_tokens": 2}}).encode("utf-8")

            with unittest.mock.patch(
                "harness.llmop._loopback_get_json",
                return_value=(200, {"data": [{"id": "Qwen3.5-9B-8bit"}]}, None),
            ), unittest.mock.patch("harness.llmop.urlopen", return_value=_FakeResp()):
                probe_short = LLMOpManager._run_live_probe(
                    "http://127.0.0.1:19876/v1", "mlx-community/Qwen3.5-9B-8bit"
                )
            self.assertFalse(probe_short["ok"])
            self.assertIn("not currently served", probe_short["reason"])

            # Exact advertised identity probes the selected model.
            with unittest.mock.patch(
                "harness.llmop._loopback_get_json",
                return_value=(200, {"data": [{"id": "mlx-community/Qwen3.5-9B-8bit"}]}, None),
            ), unittest.mock.patch("harness.llmop.urlopen", return_value=_FakeResp()) as mock_urlopen:
                probe_exact = LLMOpManager._run_live_probe(
                    "http://127.0.0.1:19876/v1", "mlx-community/Qwen3.5-9B-8bit"
                )
            self.assertTrue(probe_exact["ok"])
            self.assertEqual(probe_exact["model_probed"], "mlx-community/Qwen3.5-9B-8bit")
            sent_body = json.loads(mock_urlopen.call_args.args[0].data.decode("utf-8"))
            self.assertEqual(sent_body["model"], "mlx-community/Qwen3.5-9B-8bit")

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

    def test_hf_xet_symlink_size_and_discovery(self):
        from harness.llmop import _dir_size_gb

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            hub = root / "hub"
            shared_dir = hub / "blobs" / "0b"
            shared_dir.mkdir(parents=True)
            shared_blob = shared_dir / "deadbeef"
            shard_bytes = 60 * 1024 * 1024
            with shared_blob.open("wb") as f:
                f.truncate(shard_bytes)

            repo_dir = hub / "models--org--xet-model"
            blobs_dir = repo_dir / "blobs"
            snap_dir = repo_dir / "snapshots" / "rev1"
            blobs_dir.mkdir(parents=True)
            snap_dir.mkdir(parents=True)

            # HF xet symlink in blobs/ and chained symlink in snapshots/rev1/
            blob_link = blobs_dir / "etag1"
            blob_link.symlink_to("../../blobs/0b/deadbeef")
            (snap_dir / "model-00001-of-00002.safetensors").symlink_to("../../blobs/etag1")
            # Broken symlink and directory symlink loop must be ignored safely
            (blobs_dir / "broken").symlink_to("../../blobs/missing")
            (repo_dir / "loop").symlink_to("..")

            # Sparse/real size must count shard once (no double counting across blobs/ and snapshots/)
            size_gb, truncated = _dir_size_gb(repo_dir)
            self.assertFalse(truncated)
            self.assertEqual(size_gb, round(shard_bytes / (1024**3), 2))

            # Add an incomplete second shard (20 MiB) and confirm download measurement counts both
            incomplete_bytes = 20 * 1024 * 1024
            with (blobs_dir / "etag2.incomplete").open("wb") as f:
                f.truncate(incomplete_bytes)
            with unittest.mock.patch("harness.llmop.HF_HUB_CACHE", hub):
                measured = HFDownloadManager._measure_download_bytes("org/xet-model", None)
                self.assertEqual(measured, shard_bytes + incomplete_bytes)

                mgr = LLMOpManager(
                    workspace=Path(__file__).resolve().parents[1],
                    state_dir=state_dir,
                    audit=AuditLogger(state_dir),
                    ojasrun_base="http://127.0.0.1:19876",
                )
                with unittest.mock.patch("harness.llmop.DEFAULT_INFERENCE_ROOT", root / "none"), unittest.mock.patch(
                    "harness.llmop.ATOMIC_CHAT_MODELS_ROOT", root / "none2"
                ), unittest.mock.patch(
                    "harness.llmop._loopback_get_json", return_value=(None, None, "offline")
                ):
                    models = mgr.discover_local_models(
                        {"ojasrun_online": False, "backends": [], "hardware": {"wired_limit_mb": 42000}}
                    )
                found = {m["id"]: m for m in models}
                self.assertIn("org/xet-model", found)
                entry = found["org/xet-model"]
                self.assertEqual(entry["source"], "hf_cache")
                self.assertEqual(entry["size_gb"], round((shard_bytes + incomplete_bytes) / (1024**3), 2))

                # _match_local_weight_path resolves HF cache repo by full id or short name
                self.assertEqual(LLMOpManager._match_local_weight_path("org/xet-model"), str(repo_dir))
                self.assertEqual(LLMOpManager._match_local_weight_path("xet-model"), str(repo_dir))

    def test_live_helper_alias_deduplicates_against_local_disk_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            inf_root = root / "inference"
            model_dir = inf_root / "models" / "LFM3-1.7B"
            model_dir.mkdir(parents=True)
            gguf = model_dir / "LFM3-1.7B-Q8_0.gguf"
            with gguf.open("wb") as f:
                f.truncate(60 * 1024 * 1024)

            mgr = LLMOpManager(
                workspace=Path(__file__).resolve().parents[1],
                state_dir=state_dir,
                audit=AuditLogger(state_dir),
                ojasrun_base="http://127.0.0.1:19876",
            )
            hw_runtime = {
                "ojasrun_online": True,
                "backends": [
                    {
                        "reachable": True,
                        "models": ["lfm3-1.7b-helper"],
                        "base_url": "http://127.0.0.1:18173/v1",
                    }
                ],
                "hardware": {"wired_limit_mb": 42000},
            }
            with unittest.mock.patch("harness.llmop.DEFAULT_INFERENCE_ROOT", inf_root), unittest.mock.patch(
                "harness.llmop.HF_HUB_CACHE", root / "no-hf"
            ), unittest.mock.patch(
                "harness.llmop.ATOMIC_CHAT_MODELS_ROOT", root / "no-atomic"
            ), unittest.mock.patch(
                "harness.llmop._loopback_get_json", return_value=(None, None, "offline")
            ):
                models = mgr.discover_local_models(hw_runtime)

            lfm = [m for m in models if "lfm" in m["id"].lower() or "lfm" in m["name"].lower()]
            self.assertEqual(len(lfm), 1)
            entry = lfm[0]
            self.assertEqual(entry["id"], "lfm3-1.7b-helper")
            self.assertTrue(entry["live"])
            self.assertEqual(entry["format"], "GGUF")
            self.assertEqual(entry["path"], str(model_dir))
            self.assertGreater(entry["size_gb"], 0)

    def test_hf_download_disk_progress_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_root = Path(tmp) / "hub"
            blobs_dir = cache_root / "models--org--model" / "blobs"
            blobs_dir.mkdir(parents=True)
            log = Path(tmp) / "hf-empty.log"
            log.write_bytes(b"")

            rec = {
                "job_id": "hf-disk",
                "repo_id": "org/model",
                "status": "downloading",
                "started_at": "2020-01-01T00:00:00+00:00",
                "finished_at": "2020-01-01T00:00:10+00:00",
                "exit_code": None,
                "log_path": str(log),
                "dest_dir": "HF cache (~/.cache/huggingface/hub)",
                "dest_path": None,
                "expected_total_bytes": 100 * 1024 * 1024,
                "keep_awake": True,
            }
            with unittest.mock.patch("harness.llmop.HF_HUB_CACHE", cache_root):
                # Empty blobs dir must preserve unmeasured progress (None), never fabricate 0%
                pub_empty = HFDownloadManager._public(rec)
                self.assertIsNone(pub_empty["progress_percent"])
                self.assertIsNone(pub_empty["downloaded_label"])
                self.assertTrue(pub_empty["keep_awake"])

                # Write 25 MiB incomplete blob and confirm disk-backed % + label + ETA
                (blobs_dir / "abc.incomplete").write_bytes(b"\x00" * (25 * 1024 * 1024))
                pub_with_total = HFDownloadManager._public(rec)
                self.assertEqual(pub_with_total["progress_percent"], 25.0)
                self.assertEqual(pub_with_total["downloaded_label"], "25.0 MiB / 100.0 MiB")
                self.assertEqual(pub_with_total["eta_label"], "ETA 00:30")

                # Without expected total bytes, percent stays None and bytes downloaded are still shown
                rec["expected_total_bytes"] = None
                pub_no_total = HFDownloadManager._public(rec)
                self.assertIsNone(pub_no_total["progress_percent"])
                self.assertEqual(pub_no_total["downloaded_label"], "25.0 MiB downloaded")
                self.assertIsNone(pub_no_total["eta_label"])

                # Capped at 99.5% while status is still downloading
                rec["expected_total_bytes"] = 10 * 1024 * 1024
                self.assertEqual(HFDownloadManager._public(rec)["progress_percent"], 99.5)

    def test_hf_download_caffeinate_wrapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            mgr = HFDownloadManager(state_dir=state_dir, audit=AuditLogger(state_dir))
            captured: list[tuple[list[str], dict[str, str]]] = []

            class DummyProc:
                def __init__(self, argv, env, **_kwargs):
                    captured.append((list(argv), dict(env)))
                    self.pid = 99999

                def wait(self, timeout=None):
                    return 0

                def poll(self):
                    return 0

            with unittest.mock.patch("harness.llmop._find_hf_cli", return_value=["/usr/local/bin/hf"]), unittest.mock.patch(
                "harness.llmop.subprocess.Popen", side_effect=DummyProc
            ), unittest.mock.patch.object(
                HFDownloadManager, "_fetch_hf_repo_total_bytes", return_value=None
            ), unittest.mock.patch("harness.llmop.Path.is_file", return_value=True):
                job_on = mgr.start_download("org/model-on", keep_awake=True)
                job_off = mgr.start_download("org/model-off", keep_awake=False)

            self.assertTrue(job_on["keep_awake"])
            self.assertFalse(job_off["keep_awake"])
            self.assertEqual(
                captured[0][0],
                ["/usr/bin/caffeinate", "-i", "-s", "--", "/usr/local/bin/hf", "download", "org/model-on"],
            )
            self.assertEqual(captured[0][1]["HF_HUB_DISABLE_PROGRESS_BARS"], "0")
            self.assertEqual(captured[0][1]["TQDM_DISABLE"], "0")
            self.assertEqual(
                captured[1][0],
                ["/usr/local/bin/hf", "download", "org/model-off"],
            )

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

            # Accepted request without confirmed running engine must not be reported as serving.
            with unittest.mock.patch.object(
                mgr, "discover_local_models", return_value=discovered_offline
            ), unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime",
                return_value={"ojasrun_online": True, "backends": [], "hardware": {}},
            ), unittest.mock.patch(
                "harness.llmop._loopback_post_json",
                return_value=(200, {"ok": True}, None),
            ):
                res_unconfirmed = mgr.serve_model("org/my-model")
            self.assertFalse(res_unconfirmed["ok"])
            self.assertEqual(res_unconfirmed["serve_state"], "pending_serve")
            self.assertIn("did not confirm", res_unconfirmed["error"].lower())

            # Mocked onboard success is serving only when engine status confirms the model.
            with unittest.mock.patch.object(
                mgr, "discover_local_models", return_value=discovered_offline
            ), unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime",
                return_value={
                    "ojasrun_online": True,
                    "backends": [],
                    "hardware": {},
                    "runtime": {"state": "running_managed", "model": "org/my-model"},
                },
            ), unittest.mock.patch(
                "harness.llmop._loopback_post_json",
                return_value=(200, {"ok": True}, None),
            ) as mock_post:
                res_onboard = mgr.serve_model("org/my-model")
            self.assertTrue(res_onboard["ok"])
            self.assertEqual(res_onboard["serve_state"], "serving")
            self.assertTrue(mock_post.call_args[0][0].endswith("/api/plan/execute"))
            self.assertEqual(
                mock_post.call_args[0][1],
                {"local_path": str(model_dir.resolve()), "goal": "multi_agent", "verify": False},
            )

            # Exact fully-qualified engine identity is required; a bare short name is a different id.
            with unittest.mock.patch.object(
                mgr, "discover_local_models", return_value=discovered_offline
            ), unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime",
                return_value={"ojasrun_online": True, "backends": [], "hardware": {}},
            ), unittest.mock.patch(
                "harness.llmop._loopback_post_json",
                return_value=(200, {"runtime": {"state": "running_managed", "model": "my-model"}, "plan": {"model_id": "my-model"}}, None),
            ):
                res_short = mgr.serve_model("org/my-model")
            self.assertFalse(res_short["ok"])
            self.assertEqual(res_short["serve_state"], "pending_serve")

            # Exact identity confirmation persists the activation.
            with unittest.mock.patch.object(
                mgr, "discover_local_models", return_value=discovered_offline
            ), unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime",
                side_effect=[
                    {"ojasrun_online": True, "backends": [], "hardware": {}},
                    {
                        "ojasrun_online": True,
                        "backends": [],
                        "hardware": {},
                        "runtime": {"state": "running_managed", "model": "org/my-model"},
                    },
                ],
            ), unittest.mock.patch(
                "harness.llmop._loopback_post_json",
                return_value=(200, {
                    "runtime": {"state": "running_managed", "model": "org/my-model"},
                    "plan": {"model_id": "org/my-model"},
                    "activation_id": "act-exact",
                }, None),
            ):
                res_exact = mgr.serve_model("org/my-model")
            self.assertTrue(res_exact["ok"])
            self.assertEqual(res_exact["serve_state"], "serving")
            self.assertEqual(mgr._load_state()["active_model_id"], "org/my-model")
            self.assertEqual(res_exact["active"]["activation_id"], "act-exact")
            self.assertTrue(res_exact["active"]["activation_matches_selected"])
            # Differently-qualified engine model identity must not be accepted as running this model.
            with unittest.mock.patch.object(
                mgr, "discover_local_models", return_value=discovered_offline
            ), unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime",
                return_value={"ojasrun_online": True, "backends": [], "hardware": {}},
            ), unittest.mock.patch(
                "harness.llmop._loopback_post_json",
                return_value=(200, {"runtime": {"state": "running_managed", "model": "other-org/my-model"}}, None),
            ):
                res_other_org = mgr.serve_model("org/my-model")
            self.assertFalse(res_other_org["ok"])
            self.assertEqual(res_other_org["serve_state"], "pending_serve")

    def test_detect_format_and_quant(self):
        from harness.llmop import _detect_format_and_quant

        self.assertEqual(
            _detect_format_and_quant("NemoChonk-Nano-95B-A7B-Preview-IQ2_M"), ("GGUF", "IQ2_M")
        )
        # Backward-compatible single-argument call and ordering of specific patterns
        self.assertEqual(_detect_format_and_quant("model-IQ2_XXS-gguf"), ("GGUF", "IQ2_XXS"))
        self.assertEqual(_detect_format_and_quant("model-q4_k_m"), ("GGUF", "Q4_K_M"))
        self.assertEqual(_detect_format_and_quant("mlx-community/Qwen4-35B-A3B-oQ4e-mtp"), ("MLX", "oQ4e"))
        self.assertEqual(_detect_format_and_quant("plain-model-4bit"), ("MLX", "4-bit"))
        self.assertIsNone(_detect_format_and_quant("plain-model")[1])

        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "plain"
            empty.mkdir()
            self.assertEqual(_detect_format_and_quant("plain-model", path=empty)[0], "Local")
            (empty / "model.gguf").write_bytes(b"\x00" * 16)
            self.assertEqual(_detect_format_and_quant("plain-model", path=empty)[0], "GGUF")

    def test_discover_atomic_chat_models(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            models_root = Path(tmp) / "atomic"
            nested = models_root / "NemoChonk-Nano-95B-A7B-Preview-IQ2_M"
            nested.mkdir(parents=True)
            (nested / "model.gguf").write_bytes(b"\x00" * 64)
            (models_root / "not-a-model").mkdir()
            (models_root / "tiny" / "weights").mkdir(parents=True)
            (models_root / "tiny" / "weights" / "t.gguf").write_bytes(b"\x00" * 8)
            mgr = LLMOpManager(
                workspace=workspace,
                state_dir=state_dir,
                audit=AuditLogger(state_dir),
                ojasrun_base="http://127.0.0.1:19876",
            )
            sizes = {nested.resolve(): 12.5, (models_root / "tiny" / "weights").resolve(): 0.01}

            def fake_size(path, max_entries=2500):
                size = sizes.get(Path(path).resolve())
                return (size, False) if size is not None else (None, False)

            with unittest.mock.patch("harness.llmop.ATOMIC_CHAT_MODELS_ROOT", models_root), unittest.mock.patch(
                "harness.llmop._dir_size_gb", side_effect=fake_size
            ), unittest.mock.patch(
                "harness.llmop._loopback_get_json", return_value=(None, None, "offline")
            ), unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime",
                return_value={"ojasrun_online": False, "backends": [], "hardware": {}},
            ):
                models = mgr.discover_local_models({"ojasrun_online": False, "backends": [], "hardware": {}})
            found = {m["id"]: m for m in models if m["source"] == "atomic_chat"}
            self.assertEqual(set(found), {"NemoChonk-Nano-95B-A7B-Preview-IQ2_M"})
            entry = found["NemoChonk-Nano-95B-A7B-Preview-IQ2_M"]
            self.assertEqual(entry["format"], "GGUF")
            self.assertEqual(entry["quantization"], "IQ2_M")
            self.assertEqual(entry["size_gb"], 12.5)
            self.assertFalse(entry["live"])
            self.assertFalse(entry["dflash_available"])

            # A sibling Atomic Chat dir shipping a nested dflash2 drafter is flagged.
            drafter_dir = models_root / "NemoChonk-DFlash2"
            drafter_dir.mkdir()
            (drafter_dir / "model.gguf").write_bytes(b"\x00" * 64)
            (drafter_dir / "dflash2").mkdir()
            (drafter_dir / "dflash2" / "model.safetensors").write_bytes(b"\x00" * 8)
            (drafter_dir / "dflash2" / "config.json").write_text("{}")
            sizes[drafter_dir.resolve()] = 1.0

            with unittest.mock.patch("harness.llmop.ATOMIC_CHAT_MODELS_ROOT", models_root), unittest.mock.patch(
                "harness.llmop._dir_size_gb", side_effect=fake_size
            ), unittest.mock.patch(
                "harness.llmop._loopback_get_json", return_value=(None, None, "offline")
            ), unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime",
                return_value={"ojasrun_online": False, "backends": [], "hardware": {}},
            ):
                models = mgr.discover_local_models({"ojasrun_online": False, "backends": [], "hardware": {}})
            found = {m["id"]: m for m in models if m["source"] == "atomic_chat"}
            self.assertTrue(found["NemoChonk-DFlash2"]["dflash_available"])
            self.assertFalse(found["NemoChonk-Nano-95B-A7B-Preview-IQ2_M"]["dflash_available"])

            # An incomplete drafter (missing config.json) or a missing dir is not available.
            (drafter_dir / "dflash2" / "config.json").unlink()
            self.assertFalse(_dir_has_dflash2(drafter_dir))
            self.assertFalse(_dir_has_dflash2(models_root / "does-not-exist"))

    def test_serve_model_falls_back_to_onboard_on_404(self):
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
            discovered = [{
                "id": "my-model",
                "name": "my-model",
                "source": "atomic_chat",
                "path": str(model_dir),
                "live": False,
                "base_url": None,
            }]
            online = {
                "ojasrun_online": True,
                "backends": [],
                "hardware": {},
                "runtime": {"state": "running_managed", "model": "my-model"},
            }
            with unittest.mock.patch.object(mgr, "discover_local_models", return_value=discovered), unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime", return_value=online
            ), unittest.mock.patch(
                "harness.llmop._loopback_post_json", side_effect=[(404, None, "HTTP 404"), (200, {"ok": True}, None)]
            ) as mock_post:
                res = mgr.serve_model("my-model", verify=True)
            self.assertTrue(res["ok"])
            self.assertEqual(res["serve_state"], "serving")
            urls = [call.args[0] for call in mock_post.call_args_list]
            self.assertTrue(urls[0].endswith("/api/plan/execute"))
            self.assertTrue(urls[1].endswith("/api/models/onboard"))
            self.assertEqual(
                mock_post.call_args_list[1].args[1],
                {"local_path": str(model_dir.resolve()), "verify": True, "sync_opencode": False},
            )
            self.assertEqual(res["active"]["base_url"], "http://127.0.0.1:19876/v1")

    def test_speculative_decoding_follows_active_plan(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            mgr = LLMOpManager(
                workspace=workspace,
                state_dir=state_dir,
                audit=AuditLogger(state_dir),
                ojasrun_base="http://127.0.0.1:19876",
            )

            def spec(hw_runtime):
                state = mgr.get_optimization_state(hw_runtime)
                return next(t for t in state["techniques"] if t["id"] == "speculative_decoding")

            base = {
                "ojasrun_online": True,
                "backends": [],
                "hardware": {},
                "runtime": {"auto_load": True, "active_plan": {"dflash_enabled": False, "mtp_enabled": False}},
            }
            tech = spec(base)
            self.assertFalse(tech["live_active"])
            self.assertEqual(tech["status"], "ready")

            base["runtime"]["active_plan"] = {"dflash_enabled": True, "mtp_enabled": False}
            self.assertTrue(spec(base)["live_active"])

            # Empty / missing plan never infers speculative decoding from auto_load.
            base["runtime"]["active_plan"] = {}
            self.assertFalse(spec(base)["live_active"])
            self.assertFalse(spec(base)["editable"])
            del base["runtime"]["active_plan"]
            self.assertFalse(spec(base)["live_active"])

    def test_runtime_applied_ignores_paged_ssd_for_llama_cpp(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            mgr = LLMOpManager(
                workspace=workspace,
                state_dir=state_dir,
                audit=AuditLogger(state_dir),
                ojasrun_base="http://127.0.0.1:19876",
            )
            online = {
                "ojasrun_online": True,
                "backends": [],
                "hardware": {},
                "runtime": {"engine_kind": "llama_cpp", "max_concurrent_requests": 2, "paged_ssd_cache_enabled": False},
            }
            with unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime", return_value=online
            ), unittest.mock.patch(
                "harness.llmop._loopback_post_json", return_value=(200, {"ok": True}, None)
            ) as mock_post:
                res = mgr.run_optimization(
                    model_id="llama-model",
                    techniques=["rw_concurrency", "auto_kvzip"],
                    run_probe=False,
                )
            # auto_kvzip is a gateway boot knob, never mapped to paged_ssd_cache_enabled.
            self.assertEqual(mock_post.call_args.args[1], {"max_concurrent_requests": 2})
            self.assertNotIn("paged_ssd_cache_enabled", mock_post.call_args.args[1])
            self.assertTrue(res["receipt"]["runtime_applied"])
            self.assertIn("auto_kvzip", res["receipt"]["ignored_techniques"])
            kv = next(t for t in res["optimization"]["techniques"] if t["id"] == "auto_kvzip")
            self.assertFalse(kv["editable"])
            self.assertTrue(kv["read_only"])
            self.assertNotIn("ssd storage", kv["description"].lower().replace("not ssd storage", ""))

    def test_strata_poly_forwards_dflash_and_restarts_managed_runtime(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            mgr = LLMOpManager(
                workspace=workspace,
                state_dir=state_dir,
                audit=AuditLogger(state_dir),
                ojasrun_base="http://127.0.0.1:19876",
            )
            initial = {
                "ojasrun_online": True,
                "backends": [],
                "hardware": {},
                "runtime": {
                    "engine_kind": "strata_poly",
                    "state": "running_managed",
                    "max_concurrent_requests": 1,
                    "paged_ssd_cache_enabled": False,
                    "active_plan": {"dflash_enabled": False, "mtp_enabled": False},
                },
            }
            # Status after config: confirms, flags restart_required, still running managed.
            after_config = json.loads(json.dumps(initial))
            after_config["runtime"].update(
                {"max_concurrent_requests": 2, "restart_required": True, "active_plan": {"dflash_enabled": True}}
            )
            after_restart = json.loads(json.dumps(after_config))
            after_restart["runtime"].update({"restart_required": False, "state": "running_managed"})

            with unittest.mock.patch(
                "harness.llmop.OJASRUN_CONTROL_TOKEN_PATH", state_dir / "missing-token"
            ), unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime", side_effect=[initial, after_config, after_restart]
            ) as mock_collect, unittest.mock.patch(
                "harness.llmop._loopback_post_json",
                side_effect=[(200, {"ok": True}, None), (200, {"ok": True}, None)],
            ) as mock_post:
                res = mgr.run_optimization(
                    model_id="strata-model",
                    techniques=["rw_concurrency", "speculative_decoding"],
                    run_probe=False,
                )

            self.assertEqual(mock_collect.call_count, 3)
            config_call, restart_call = mock_post.call_args_list
            self.assertTrue(config_call.args[0].endswith("/api/runtime/config"))
            self.assertEqual(
                config_call.args[1],
                {
                    "max_concurrent_requests": 2,
                    "dflash_enabled": True,
                },
            )
            self.assertTrue(restart_call.args[0].endswith("/api/runtime/restart"))
            self.assertEqual(restart_call.kwargs["headers"], {"Origin": "http://127.0.0.1:19876"})
            self.assertEqual(restart_call.kwargs["timeout"], 120.0)
            self.assertTrue(res["receipt"]["runtime_applied"])
            self.assertIsNone(res["receipt"]["runtime_apply_error"])

            spec = next(t for t in res["optimization"]["techniques"] if t["id"] == "speculative_decoding")
            self.assertTrue(spec["live_active"])
            self.assertEqual(spec["status"], "active")

    def test_strata_poly_status_uses_plan_only_and_skips_restart_when_not_required(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            mgr = LLMOpManager(
                workspace=workspace,
                state_dir=state_dir,
                audit=AuditLogger(state_dir),
                ojasrun_base="http://127.0.0.1:19876",
            )

            def spec(hw_runtime):
                state = mgr.get_optimization_state(hw_runtime)
                return next(t for t in state["techniques"] if t["id"] == "speculative_decoding")

            strata = {
                "ojasrun_online": True,
                "backends": [],
                "hardware": {},
                "runtime": {
                    "engine_kind": "strata_poly",
                    "auto_load": True,
                    "state": "running_managed",
                    "max_concurrent_requests": 1,
                    "active_plan": {"dflash_enabled": False},
                },
            }
            # strata_poly must not report DFlash-2 as live merely because auto_load is on.
            self.assertFalse(spec(strata)["live_active"])
            strata["runtime"]["active_plan"]["dflash_enabled"] = True
            self.assertTrue(spec(strata)["live_active"])
            strata["runtime"]["active_plan"] = {}
            self.assertFalse(spec(strata)["live_active"])

            # paged_ssd_cache_enabled stays unconfirmed (absent) yet must not block runtime_applied.
            confirmed = json.loads(json.dumps(strata))
            confirmed["runtime"].update(
                {
                    "max_concurrent_requests": 2,
                    "restart_required": False,
                    "active_plan": {"dflash_enabled": True},
                }
            )
            with unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime", side_effect=[strata, confirmed]
            ), unittest.mock.patch(
                "harness.llmop._loopback_post_json", return_value=(200, {"ok": True}, None)
            ) as mock_post:
                res = mgr.run_optimization(
                    model_id="strata-model",
                    techniques=["rw_concurrency", "speculative_decoding"],
                    run_probe=False,
                )
            self.assertEqual(mock_post.call_count, 1)
            self.assertFalse(mock_post.call_args.args[0].endswith("/api/runtime/restart"))
            self.assertTrue(mock_post.call_args.args[1]["dflash_enabled"])
            self.assertTrue(res["receipt"]["runtime_applied"])
            self.assertIsNone(res["receipt"]["runtime_apply_error"])

    def test_ojasrun_control_headers_and_forwarding(self):
        from harness.llmop import _extract_bearer_secret, _ojasrun_control_headers

        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            tok_path = Path(tmp) / "control-token"
            missing_path = Path(tmp) / "missing-token"

            # Missing token file falls back cleanly to Origin only
            h_missing = _ojasrun_control_headers("http://127.0.0.1:19876", missing_path)
            self.assertEqual(h_missing, {"Origin": "http://127.0.0.1:19876"})

            # Existing token file attaches Origin + Bearer token
            tok_path.write_text("test-control-secret-value\n", encoding="utf-8")
            h_present = _ojasrun_control_headers("http://127.0.0.1:19876", tok_path)
            self.assertEqual(h_present["Origin"], "http://127.0.0.1:19876")
            self.assertEqual(h_present["Authorization"], "Bearer test-control-secret-value")
            self.assertEqual(_extract_bearer_secret(h_present), ("test-control-secret-value",))

            # serve_model and run_optimization forward Authorization header
            model_dir = Path(tmp) / "my-model"
            model_dir.mkdir(parents=True)
            mgr = LLMOpManager(
                workspace=workspace,
                state_dir=state_dir,
                audit=AuditLogger(state_dir),
                ojasrun_base="http://127.0.0.1:19876",
            )
            discovered = [{
                "id": "my-model",
                "name": "my-model",
                "source": "local_disk",
                "path": str(model_dir),
                "live": False,
                "base_url": None,
            }]
            with unittest.mock.patch(
                "harness.llmop.OJASRUN_CONTROL_TOKEN_PATH", tok_path
            ), unittest.mock.patch.object(
                mgr, "discover_local_models", return_value=discovered
            ), unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime",
                return_value={
                    "ojasrun_online": True,
                    "backends": [],
                    "hardware": {},
                    "runtime": {"max_concurrent_requests": 2, "paged_ssd_cache_enabled": True},
                },
            ), unittest.mock.patch(
                "harness.llmop._loopback_post_json",
                return_value=(200, {"runtime": {"model": "my-model"}}, None),
            ) as mock_post:
                mgr.serve_model("my-model")
                self.assertEqual(
                    mock_post.call_args.kwargs["headers"]["Authorization"],
                    "Bearer test-control-secret-value",
                )
                mgr.run_optimization(
                    model_id="my-model",
                    techniques=["rw_concurrency", "auto_kvzip"],
                    run_probe=False,
                )
                self.assertEqual(
                    mock_post.call_args.kwargs["headers"]["Authorization"],
                    "Bearer test-control-secret-value",
                )

    def test_onboard_and_sync_decouples_engine_from_harness_failure(self):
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
            fake_connectors = unittest.mock.MagicMock()
            fake_connectors.sync_all_connected.side_effect = RuntimeError("opencode config locked")
            activate_resp = {
                "activation_id": "act-123",
                "engine_activated": True,
                "provider_descriptor": {
                    "active_model": "my-model",
                    "openai_base_url": "http://127.0.0.1:19876/v1",
                },
            }
            with unittest.mock.patch(
                "harness.llmop._loopback_post_json",
                return_value=(200, activate_resp, None),
            ):
                res = mgr.onboard_and_sync("my-model", path=str(model_dir), connectors=fake_connectors)

            self.assertTrue(res["ok"])
            self.assertTrue(res["engine_activated"])
            self.assertFalse(res["harness_sync"]["ok"])
            self.assertIn("locked", res["harness_sync"]["error"])
            state = mgr._load_state()
            self.assertEqual(state["active_model_id"], "my-model")
            self.assertEqual(state["last_activation"]["activation_id"], "act-123")
            self.assertEqual(state["last_activation"]["model_id"], "my-model")
            self.assertEqual(state["last_activation"]["requested_model_id"], "my-model")

    def test_run_optimization_preserves_planner_concurrency_unless_overridden(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            mgr = LLMOpManager(
                workspace=workspace,
                state_dir=state_dir,
                audit=AuditLogger(state_dir),
                ojasrun_base="http://127.0.0.1:19876",
            )
            with unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime",
                return_value={
                    "ojasrun_online": True,
                    "backends": [],
                    "hardware": {},
                    "runtime": {"max_concurrent_requests": 4, "paged_ssd_cache_enabled": True},
                },
            ), unittest.mock.patch(
                "harness.llmop._loopback_post_json",
                return_value=(200, {}, None),
            ) as mock_post:
                res_ro = mgr.run_optimization(model_id="my-model", techniques=["auto_kvzip"], run_probe=False)
                self.assertEqual(mock_post.call_count, 0)
                self.assertIn("auto_kvzip", res_ro["receipt"]["ignored_techniques"])
                self.assertFalse(res_ro["receipt"]["runtime_applied"])

                res_rw = mgr.run_optimization(
                    model_id="my-model", techniques=["rw_concurrency", "auto_kvzip"], run_probe=False
                )
                self.assertEqual(mock_post.call_count, 1)
                sent_with_rw = mock_post.call_args.args[1]
                self.assertEqual(sent_with_rw["max_concurrent_requests"], 4)
                self.assertNotIn("paged_ssd_cache_enabled", sent_with_rw)
                self.assertIn("auto_kvzip", res_rw["receipt"]["ignored_techniques"])

    def test_models_match_uses_exact_identity(self):
        from harness.llmop import _models_match

        self.assertTrue(_models_match("orgA/name", "orgA/name"))
        self.assertTrue(_models_match("OrgA/Name", "orga/name"))
        self.assertFalse(_models_match("orgA/name", "orgB/name"))
        self.assertFalse(_models_match("orgA/name", "name"))
        self.assertFalse(_models_match("foo-helper", "foo"))
        self.assertFalse(_models_match("foo", "foo-helper"))
        self.assertFalse(_models_match("", "name"))
        self.assertFalse(_models_match(None, "name"))

    def test_optimization_goals_match_engine_literals_and_restore_defaults(self):
        from harness.llmop import (
            CANONICAL_WORKLOAD_GOALS,
            WORKLOAD_GOAL_OPTIONS,
            normalize_workload_goal,
        )

        # OjasRun config.py WorkloadGoal = solo_fast | multi_agent | long_context | memory_saver.
        self.assertEqual(set(CANONICAL_WORKLOAD_GOALS), {"solo_fast", "multi_agent", "long_context", "memory_saver"})
        self.assertEqual(
            [opt["label"] for opt in WORKLOAD_GOAL_OPTIONS],
            ["Maximum speed", "Balanced", "Lower memory usage", "Longer context"],
        )
        self.assertTrue({opt["engine_goal"] for opt in WORKLOAD_GOAL_OPTIONS} <= set(CANONICAL_WORKLOAD_GOALS))
        self.assertEqual(normalize_workload_goal("Maximum speed"), "solo_fast")
        # Balanced is the recommended baseline profile; there is no balanced engine goal.
        self.assertEqual(normalize_workload_goal("Balanced"), "solo_fast")
        self.assertEqual(normalize_workload_goal("multi_agent"), "multi_agent")
        self.assertEqual(normalize_workload_goal("Lower memory usage"), "memory_saver")
        self.assertEqual(normalize_workload_goal("Longer context"), "long_context")
        with self.assertRaises(ValueError):
            normalize_workload_goal("turbo")

        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            mgr = LLMOpManager(
                workspace=workspace,
                state_dir=state_dir,
                audit=AuditLogger(state_dir),
                ojasrun_base="http://127.0.0.1:19876",
            )
            before = {
                "ojasrun_online": True,
                "backends": [],
                "hardware": {},
                "runtime": {
                    "engine_kind": "strata_poly",
                    "state": "running_managed",
                    "workload_goal": "long_context",
                    "max_concurrent_requests": 4,
                    "paged_ssd_cache_enabled": False,
                    "active_plan": {"dflash_enabled": True, "mtp_enabled": False},
                    "restart_required": False,
                },
            }
            after_defaults = json.loads(json.dumps(before))
            after_defaults["runtime"].update(
                {
                    "workload_goal": "solo_fast",
                    "max_concurrent_requests": 1,
                    "paged_ssd_cache_enabled": True,
                    "active_plan": {"dflash_enabled": False, "mtp_enabled": False},
                }
            )
            with unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime",
                side_effect=[before, after_defaults],
            ) as mock_collect, unittest.mock.patch(
                "harness.llmop._loopback_post_json", return_value=(200, {"ok": True}, None)
            ) as mock_post:
                res = mgr.run_optimization(
                    model_id="strata/model",
                    techniques=["restore_defaults"],
                    run_probe=False,
                )
            self.assertEqual(mock_collect.call_count, 2)
            self.assertEqual(
                mock_post.call_args.args[1],
                {
                    "workload_goal": "solo_fast",
                    "max_concurrent_requests": 1,
                    "paged_ssd_cache_enabled": True,
                    "dflash_enabled": False,
                },
            )
            self.assertTrue(res["receipt"]["runtime_applied"])
            self.assertEqual(res["receipt"]["saved_techniques"], [])
            state = mgr._load_state()
            self.assertEqual(state["model_recipes"]["strata/model"]["goal"], "solo_fast")
            self.assertEqual(state["model_recipes"]["strata/model"]["techniques"], [])
            opt = res["optimization"]
            self.assertEqual(opt["applied"]["goal"], "solo_fast")
            self.assertEqual(opt["applied"]["engine_config"]["max_concurrent_requests"], 1)
            self.assertTrue(any(h["model_id"] == "strata/model" for h in opt["history"]))

            # Per-model history keeps goals/recipes isolated by exact model id.
            multi = json.loads(json.dumps(before))
            multi["runtime"].update({"workload_goal": "multi_agent", "max_concurrent_requests": 2, "active_plan": {"dflash_enabled": False}})
            mem = json.loads(json.dumps(multi))
            mem["runtime"]["workload_goal"] = "memory_saver"
            with unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime", side_effect=[multi, multi]
            ), unittest.mock.patch(
                "harness.llmop._loopback_post_json", return_value=(200, {"ok": True}, None)
            ):
                mgr.run_optimization(
                    model_id="orgA/name",
                    techniques=["rw_concurrency"],
                    goal="multi_agent",
                    run_probe=False,
                )
            with unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime", side_effect=[mem, mem]
            ), unittest.mock.patch(
                "harness.llmop._loopback_post_json", return_value=(200, {"ok": True}, None)
            ):
                mgr.run_optimization(
                    model_id="orgB/name",
                    techniques=[],
                    goal="memory_saver",
                    run_probe=False,
                )
            state = mgr._load_state()
            self.assertEqual(state["model_recipes"]["orgA/name"]["goal"], "multi_agent")
            self.assertEqual(state["model_recipes"]["orgB/name"]["goal"], "memory_saver")
            self.assertEqual(state["model_recipes"]["strata/model"]["goal"], "solo_fast")

    def test_pending_restart_read_only_and_activation_identity(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            mgr = LLMOpManager(
                workspace=workspace,
                state_dir=state_dir,
                audit=AuditLogger(state_dir),
                ojasrun_base="http://127.0.0.1:19876",
            )
            # Save a per-model recipe for orgA/name while the engine actually runs orgB/name.
            state = mgr._load_state()
            state.update(
                {
                    "active_model_id": "orgA/name",
                    "active_model_path": str(Path(tmp)),
                    "active_base_url": "http://127.0.0.1:19876/v1",
                    "active_source": "ojasrun",
                    "model_recipes": {
                        "orgA/name": {
                            "goal": "solo_fast",
                            "techniques": ["rw_concurrency", "speculative_decoding"],
                            "updated_at": "2027-01-01T00:00:00Z",
                        }
                    },
                    "last_activation": {"activation_id": "act-old", "model_id": "orgA/name"},
                }
            )
            mgr._save_state(state)
            runtime = {
                "ojasrun_online": True,
                "backends": [],
                "hardware": {},
                "runtime": {
                    "engine_kind": "strata_poly",
                    "state": "running_managed",
                    "model": "orgB/name",
                    "workload_goal": "solo_fast",
                    "max_concurrent_requests": 2,
                    "active_plan": {"dflash_enabled": True, "mtp_enabled": False},
                    "restart_required": True,
                },
            }
            opt = mgr.get_optimization_state(runtime)
            self.assertEqual(opt["selected_model_id"], "orgA/name")
            self.assertEqual(opt["running_model_id"], "orgB/name")
            self.assertEqual(opt["applied"]["model_id"], "orgB/name")
            self.assertTrue(opt["pending_restart"])
            self.assertTrue(opt["restart_required"])
            techs = {t["id"]: t for t in opt["techniques"]}
            self.assertEqual(techs["rw_concurrency"]["status"], "pending_restart")
            self.assertEqual(techs["speculative_decoding"]["status"], "pending_restart")
            self.assertFalse(techs["auto_kvzip"]["editable"])
            self.assertTrue(techs["auto_kvzip"]["read_only"])
            self.assertEqual(techs["priority_lanes"]["status"], "read_only")

            active = mgr.active_endpoint(runtime)
            self.assertEqual(active["serve_state"], "pending_serve")
            self.assertEqual(active["pending_reason"], "different_model_running")
            self.assertEqual(active["engine_model_id"], "orgB/name")
            self.assertEqual(active["selected_model_id"], "orgA/name")
            self.assertFalse(active["activation_matches_selected"])

            # Applying to orgA/name must not mutate the running orgB/name engine.
            with unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime", return_value=runtime
            ), unittest.mock.patch(
                "harness.llmop._loopback_post_json", return_value=(200, {"ok": True}, None)
            ) as mock_post:
                res = mgr.run_optimization(
                    model_id="orgA/name", techniques=["rw_concurrency"], run_probe=False
                )
            self.assertEqual(mock_post.call_count, 0)
            self.assertFalse(res["receipt"]["runtime_applied"])
            self.assertEqual(res["receipt"]["engine_apply_blocked"], "different_model_running")
            self.assertFalse(res["ok"])

            # Unsupported speculative decoding is reported as unsupported, not editable.
            offline_plan = {
                "ojasrun_online": True,
                "backends": [],
                "hardware": {},
                "runtime": {"engine_kind": "llama_cpp", "active_plan": {}},
            }
            techs2 = {t["id"]: t for t in mgr.get_optimization_state(offline_plan)["techniques"]}
            self.assertEqual(techs2["speculative_decoding"]["status"], "unsupported")
            self.assertFalse(techs2["speculative_decoding"]["editable"])
            self.assertFalse(techs2["speculative_decoding"]["supported"])

    def test_discovery_distinguishes_running_listed_verified_and_selected(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "hub"
            for repo in ("orgA--name", "orgB--name", "orgC--name"):
                d = cache / f"models--{repo}" / "snapshots" / "rev"
                d.mkdir(parents=True)
                (d / "model.safetensors").write_bytes(b"\x00" * 16)
            state_dir = root / "state"
            mgr = LLMOpManager(
                workspace=workspace,
                state_dir=state_dir,
                audit=AuditLogger(state_dir),
                ojasrun_base="http://127.0.0.1:19876",
            )
            state = mgr._load_state()
            state["active_model_id"] = "orgB/name"
            mgr._save_state(state)
            profiles = [
                {"model_id": "orgA/name", "verified": True, "runtime_state": "running"},
                {"model_id": "orgC/name", "verified": False, "runtime_state": "on_demand"},
            ]

            def fake_get(url, **_kwargs):
                if url.endswith("/api/v1/profiles"):
                    return 200, {"profiles": profiles, "active_model": "orgA/name"}, None
                if url.endswith("/v1/models"):
                    return 200, {"data": [{"id": "orgB/name"}]}, None
                return 404, None, "HTTP 404"

            runtime = {
                "ojasrun_online": True,
                "backends": [],
                "hardware": {"wired_limit_mb": 42000},
                "runtime": {
                    "state": "running_managed",
                    "model": "orgA/name",
                    "engine_kind": "mlx",
                },
            }
            with unittest.mock.patch("harness.llmop.HF_HUB_CACHE", cache), unittest.mock.patch(
                "harness.llmop.DEFAULT_INFERENCE_ROOT", root / "no-inference"
            ), unittest.mock.patch(
                "harness.llmop.ATOMIC_CHAT_MODELS_ROOT", root / "no-atomic"
            ), unittest.mock.patch(
                "harness.llmop._dir_size_gb", return_value=(1.0, False)
            ), unittest.mock.patch(
                "harness.llmop._loopback_get_json", side_effect=fake_get
            ):
                models = {m["id"]: m for m in mgr.discover_local_models(runtime)}
            a, b, c = models["orgA/name"], models["orgB/name"], models["orgC/name"]
            self.assertTrue(a["live"])
            self.assertTrue(a["is_active"])
            self.assertTrue(a["profile_verified"])
            self.assertEqual(a["runtime_state"], "running")
            self.assertFalse(a["listed_in_gateway"])
            self.assertFalse(b["live"])
            self.assertFalse(b["is_active"])
            self.assertTrue(b["listed_in_gateway"])
            self.assertTrue(b["selected"])
            self.assertEqual(b["runtime_state"], "listed")
            self.assertFalse(c["live"])
            self.assertTrue(c["verified_profile"])
            self.assertFalse(c["profile_verified"])
            self.assertEqual(c["runtime_state"], "on_demand")

    def test_activation_goal_uses_saved_recipe_without_overriding_explicit_nondefault(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            model_dir = Path(tmp) / "orgA--name"
            model_dir.mkdir(parents=True)
            mgr = LLMOpManager(
                workspace=workspace,
                state_dir=state_dir,
                audit=AuditLogger(state_dir),
                ojasrun_base="http://127.0.0.1:19876",
            )
            state = mgr._load_state()
            state["model_recipes"] = {
                "orgA/name": {
                    "goal": "memory_saver",
                    "techniques": ["rw_concurrency"],
                    "updated_at": "2027-01-01T00:00:00Z",
                },
                "orgB/name": {
                    "goal": "multi_agent",
                    "techniques": [],
                    "updated_at": "2027-01-01T00:00:00Z",
                },
            }
            mgr._save_state(state)

            with unittest.mock.patch(
                "harness.llmop._loopback_post_json",
                return_value=(200, {"preflight": {}, "engine_activated": False}, None),
            ) as mock_post:
                mgr.preflight_model("orgA/name", path=str(model_dir))
                self.assertEqual(mock_post.call_args.args[1]["goal"], "memory_saver")
                mgr.preflight_model("orgA/name", path=str(model_dir), goal="solo_fast")
                self.assertEqual(mock_post.call_args.args[1]["goal"], "memory_saver")
                mgr.preflight_model("orgA/name", path=str(model_dir), goal="long_context")
                self.assertEqual(mock_post.call_args.args[1]["goal"], "long_context")
                mgr.preflight_model("orgC/name", path=str(model_dir))
                self.assertEqual(mock_post.call_args.args[1]["goal"], "solo_fast")
                mgr.preflight_model("orgA/name-helper", path=str(model_dir))
                self.assertEqual(mock_post.call_args.args[1]["goal"], "solo_fast")

                mgr.onboard_and_sync("orgA/name", path=str(model_dir))
                self.assertEqual(mock_post.call_args.args[1]["goal"], "memory_saver")
                mgr.onboard_and_sync("orgA/name", path=str(model_dir), goal="long_context")
                self.assertEqual(mock_post.call_args.args[1]["goal"], "long_context")
                mgr.onboard_and_sync("orgB/name", path=str(model_dir))
                self.assertEqual(mock_post.call_args.args[1]["goal"], "multi_agent")

    def test_restored_empty_recipe_and_different_running_model_stay_distinct(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            mgr = LLMOpManager(
                workspace=workspace,
                state_dir=state_dir,
                audit=AuditLogger(state_dir),
                ojasrun_base="http://127.0.0.1:19876",
            )
            state = mgr._load_state()
            state.update(
                {
                    "active_model_id": "orgA/name",
                    "active_techniques": ["rw_concurrency"],
                    "model_recipes": {
                        "orgA/name": {
                            "goal": "solo_fast",
                            "techniques": [],
                            "updated_at": "2027-01-01T00:00:00Z",
                        }
                    },
                }
            )
            mgr._save_state(state)
            runtime = {
                "ojasrun_online": True,
                "backends": [],
                "hardware": {"wired_limit_mb": 42000},
                "lanes": {"enabled": True},
                "kv_zip": {"enabled": True},
                "runtime": {
                    "engine_kind": "strata_poly",
                    "state": "running_managed",
                    "model": "orgB/name",
                    "workload_goal": "long_context",
                    "max_concurrent_requests": 2,
                    "active_plan": {"dflash_enabled": True, "mtp_enabled": False},
                    "restart_required": False,
                },
            }
            active = mgr.active_endpoint(runtime)
            self.assertEqual(active["model_id"], "orgA/name")
            self.assertEqual(active["engine_model_id"], "orgB/name")
            self.assertEqual(active["active_techniques"], ["goal:solo_fast"])
            self.assertFalse(active["activation_matches_selected"])
            self.assertFalse(active["engine_model_matches_selected"])

            opt = mgr.get_optimization_state(runtime)
            self.assertEqual(opt["selected_model_id"], "orgA/name")
            self.assertEqual(opt["selected"]["goal"], "solo_fast")
            self.assertEqual(opt["selected"]["techniques"], [])
            self.assertTrue(opt["selected"]["from_saved_recipe"])
            self.assertEqual(opt["applied"]["model_id"], "orgB/name")
            self.assertEqual(opt["applied"]["goal"], "long_context")
            self.assertFalse(opt["applied"]["matches_selected_model"])
            self.assertFalse(opt["engine_model_matches_selected"])
            techs = {t["id"]: t for t in opt["techniques"]}
            # Engine-global settings are reported truthfully but never as active on selected.
            for tid in ("rw_concurrency", "speculative_decoding", "priority_lanes", "auto_kvzip"):
                self.assertFalse(techs[tid]["live_active"], tid)
                self.assertFalse(techs[tid]["applies_to_selected_model"], tid)
            self.assertEqual(techs["rw_concurrency"]["status"], "ready")
            self.assertEqual(techs["auto_kvzip"]["status"], "read_only")
            self.assertTrue(techs["auto_kvzip"]["engine_applied"])

            # Switching selected models clears legacy global techniques instead of leaking them.
            model_c = root / "orgC--name"
            model_c.mkdir(parents=True)
            discovered = [{
                "id": "orgC/name",
                "name": "name",
                "source": "local_disk",
                "path": str(model_c),
                "live": False,
                "base_url": None,
            }]
            with unittest.mock.patch.object(mgr, "discover_local_models", return_value=discovered), unittest.mock.patch(
                "harness.llmop.collect_hardware_and_runtime", return_value=runtime
            ):
                mgr.select_model("orgC/name", path=str(model_c))
            self.assertEqual(mgr._load_state()["active_techniques"], [])
            self.assertEqual(mgr.active_endpoint(runtime)["active_techniques"], [])

    def test_collect_usage_dashboard_prefers_engine_v1_api(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            mgr = LLMOpManager(
                workspace=workspace,
                state_dir=state_dir,
                audit=AuditLogger(state_dir),
                ojasrun_base="http://127.0.0.1:19876",
            )
            engine_payload = {
                "total_requests": 12,
                "excluded_test_traces": 3,
                "prompt_tokens": 10000,
                "completion_tokens": 2000,
                "prefix_hits": 5,
                "median_latency_ms": 420.5,
                "by_model": [
                    {
                        "model": "ojasrun-test-model",
                        "requests": 12,
                        "prompt_tokens": 10000,
                        "completion_tokens": 2000,
                        "prefix_hit_rate": 0.42,
                        "avg_latency_ms": 450.0,
                    }
                ],
                "daily": [
                    {
                        "day": "2027-01-01",
                        "requests": 12,
                        "prompt_tokens": 10000,
                        "completion_tokens": 2000,
                    }
                ],
            }
            with unittest.mock.patch(
                "harness.llmop._loopback_get_json",
                return_value=(200, engine_payload, None),
            ):
                usage = mgr.collect_usage_dashboard(include_test_traces=False)
            self.assertEqual(usage["total_requests"], 12)
            self.assertEqual(usage["excluded_test_traces"], 3)
            self.assertEqual(usage["total_tokens"], 12000)
            self.assertEqual(usage["by_model"][0]["model"], "ojasrun-test-model")
            daily_by_date = {d["date"]: d for d in usage["daily"]}
            self.assertIn("2027-01-01", daily_by_date)
            self.assertEqual(daily_by_date["2027-01-01"]["total_tokens"], 12000)


    def test_fetch_engine_metrics_normalizes_everyday_telemetry(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            mgr = LLMOpManager(
                workspace=workspace,
                state_dir=state_dir,
                audit=AuditLogger(state_dir),
                ojasrun_base="http://127.0.0.1:19876",
            )
            payload = {
                "memory": {"wired_gb": 12.5, "swap_used_gb": 0.25},
                "switch_metrics": {"switch_409_count": 1, "switch_429_count": 2},
                "switch_409_count": 1,
                "switch_429_count": 2,
                "compaction": {
                    "available": True,
                    "total_compacted_requests": 25,
                    "total_prefix_replayed": 19,
                    "total_pruned_chars": 48210,
                    "total_saved_tokens": 303231,
                },
                "loop_guard": {"total_loops_detected": 3},
                "traces": {
                    "backend_cached_tokens": 420,
                    "backend_cache_hit_ratio": 0.84,
                },
            }
            with unittest.mock.patch(
                "harness.llmop._loopback_get_json",
                return_value=(200, payload, None),
            ) as mock_get:
                metrics = mgr.fetch_engine_metrics()
            self.assertEqual(
                mock_get.call_args.args[0],
                "http://127.0.0.1:19876/api/v1/metrics",
            )
            self.assertTrue(metrics["available"])
            self.assertEqual(
                metrics["compaction"],
                {
                    "available": True,
                    "total_compacted_requests": 25,
                    "total_prefix_replayed": 19,
                    "total_pruned_chars": 48210,
                    "total_saved_tokens": 303231,
                },
            )
            self.assertEqual(metrics["memory"], {"wired_gb": 12.5, "swap_used_gb": 0.25})
            self.assertEqual(metrics["switch_409_count"], 1)
            self.assertEqual(metrics["switch_429_count"], 2)
            self.assertEqual(metrics["loop_guard"], {"total_loops_detected": 3})
            self.assertEqual(
                metrics["traces"],
                {"backend_cached_tokens": 420, "backend_cache_hit_ratio": 0.84},
            )

            # Missing loop_guard defaults to 0 and trace fallback field names normalize cleanly.
            minimal = {
                "compaction": {},
                "memory": {},
                "switch_metrics": {"switch_409_count": 4},
                "traces": {
                    "backend_cached_tokens_total": 100,
                    "backend_cache_hit_rate": 0.5,
                },
            }
            with unittest.mock.patch(
                "harness.llmop._loopback_get_json",
                return_value=(200, minimal, None),
            ):
                sparse = mgr.fetch_engine_metrics()
            self.assertTrue(sparse["available"])
            self.assertEqual(sparse["loop_guard"], {"total_loops_detected": 0})
            self.assertEqual(sparse["switch_409_count"], 4)
            self.assertEqual(sparse["switch_429_count"], 0)
            self.assertFalse(sparse["compaction"]["available"])
            self.assertEqual(sparse["compaction"]["total_compacted_requests"], 0)
            self.assertEqual(sparse["memory"], {"wired_gb": None, "swap_used_gb": None})
            self.assertEqual(
                sparse["traces"],
                {"backend_cached_tokens": 100, "backend_cache_hit_ratio": 0.5},
            )

    def test_fetch_engine_metrics_degrades_gracefully_on_404_or_unreachable(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            mgr = LLMOpManager(
                workspace=workspace,
                state_dir=state_dir,
                audit=AuditLogger(state_dir),
                ojasrun_base="http://127.0.0.1:19876",
            )
            with unittest.mock.patch(
                "harness.llmop._loopback_get_json",
                return_value=(404, None, "HTTP 404"),
            ):
                missing = mgr.fetch_engine_metrics()
            self.assertFalse(missing["available"])
            self.assertEqual(missing["error"], "HTTP 404")
            self.assertEqual(missing["switch_409_count"], 0)
            self.assertEqual(missing["switch_429_count"], 0)
            self.assertEqual(missing["loop_guard"], {"total_loops_detected": 0})
            self.assertEqual(missing["memory"], {"wired_gb": None, "swap_used_gb": None})
            self.assertEqual(
                missing["compaction"],
                {
                    "available": False,
                    "total_compacted_requests": 0,
                    "total_prefix_replayed": 0,
                    "total_pruned_chars": 0,
                    "total_saved_tokens": 0,
                },
            )
            self.assertEqual(
                missing["traces"],
                {"backend_cached_tokens": None, "backend_cache_hit_ratio": None},
            )

            with unittest.mock.patch(
                "harness.llmop._loopback_get_json",
                return_value=(None, None, "connection refused"),
            ):
                offline = mgr.fetch_engine_metrics()
            self.assertFalse(offline["available"])
            self.assertEqual(offline["error"], "connection refused")
            self.assertEqual(offline["loop_guard"], {"total_loops_detected": 0})

    def test_build_dashboard_includes_engine_metrics(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            mgr = LLMOpManager(
                workspace=workspace,
                state_dir=state_dir,
                audit=AuditLogger(state_dir),
                ojasrun_base="http://127.0.0.1:19876",
            )
            metrics = {"available": True, "loop_guard": {"total_loops_detected": 0}}
            with unittest.mock.patch("harness.llmop.collect_hardware_and_runtime", return_value={"ojasrun_online": False}), \
                 unittest.mock.patch.object(mgr, "collect_usage_dashboard", return_value={}), \
                 unittest.mock.patch.object(mgr, "get_before_after_report", return_value={}), \
                 unittest.mock.patch.object(mgr, "get_optimization_state", return_value={}), \
                 unittest.mock.patch.object(mgr, "discover_local_models", return_value=[]), \
                 unittest.mock.patch.object(mgr, "active_endpoint", return_value={"model_id": ""}), \
                 unittest.mock.patch.object(mgr, "fetch_engine_metrics", return_value=metrics):
                dashboard = mgr.build_dashboard()
            self.assertEqual(dashboard["engine_metrics"], metrics)


if __name__ == "__main__":
    unittest.main()
