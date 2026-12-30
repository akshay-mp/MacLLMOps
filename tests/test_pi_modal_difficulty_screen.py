from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from pi_modal import difficulty_screen as screen
from pi_modal.modal_serving import (ServingConfig, _bounded_chat_payload, _model_list,
                                    issue_inference_lease, _verify_inference_lease)


def task_rows(count=16, families=8):
    return [{"task_id": f"task-{index:02}", "family": f"family-{index % families}",
             "revision": {"content_sha256": "a" * 64}, "split": "train"}
            for index in range(count)]


@contextmanager
def workspace(*args):
    yield object()


def verified(value):
    return {"verified": value, "status": "verified" if value else "rejected",
            "error_kind": None if value else "verification_failed", "coach_used": False}


class DifficultyScreenTests(unittest.TestCase):
    def run_fake(self, runner, selected=None, report=None, deadline=None):
        selected = selected or task_rows()
        path = Path(self.tmp.name) / "screen.json"
        return screen.run_screen(selected=selected, manifest_hash="fixture", receipt_path=path,
                                 episode_runner=runner, workspace_factory=workspace,
                                 deadline_unix=deadline or time.time() + 3600, report=report)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_initial_64_independent_samples_gate_and_resume_are_idempotent(self):
        calls = []
        lock = threading.Lock()
        def runner(**kwargs):
            with lock:
                calls.append(kwargs)
                count = sum(row["task"]["task_id"] == kwargs["task"]["task_id"] for row in calls)
            return verified(count % 2 == 0)
        result = self.run_fake(runner)
        self.assertEqual(len(calls), 64)
        self.assertEqual(len({row["run_id"] for row in calls}), 64)
        self.assertTrue(all(row["model"] == screen.BASELINE for row in calls))
        self.assertTrue(result["gate"]["passed"])
        self.assertEqual(result["gate"]["mixed_task_count"], 16)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(len(result["exploratory_task_ids"]), 16)
        again = self.run_fake(lambda **kwargs: self.fail("resumed complete samples"))
        self.assertEqual(len(again["episodes"]), 64)

    def test_homogeneous_tasks_extend_to_eight_and_do_not_pass(self):
        result = self.run_fake(lambda **kwargs: verified(True))
        self.assertEqual(len(result["episodes"]), 128)
        self.assertFalse(result["gate"]["passed"])
        self.assertTrue(all(row["attempts"] == 8 for row in result["task_summaries"]))
        self.assertEqual(len(result["exploratory_task_ids"]), 16)
        self.assertEqual(result["stop_reason"], "candidates_exhausted")

    def test_four_valid_trials_after_infra_are_admitted_and_quality_failure_is_distinct(self):
        counts = {}
        lock = threading.Lock()
        def runner(**kwargs):
            key = kwargs["task"]["task_id"]
            with lock:
                count = counts[key] = counts.get(key, 0) + 1
            if count == 1 and key == "task-00":
                return {"verified": False, "status": "infrastructure_error", "error_kind": "provider_error"}
            return verified(count % 2 == 0 if int(key[-2:]) < 8 else True)
        result = self.run_fake(runner)
        self.assertTrue(result["gate"]["passed"])
        self.assertEqual(sum(row["infrastructure_failures"] for row in result["task_summaries"]), 1)
        self.assertIn("task-00", result["mixed_task_ids"])
        for task_id in result["mixed_task_ids"]:
            row = next(row for row in result["task_summaries"] if row["task_id"] == task_id)
            self.assertGreaterEqual(row["scored_trials"], 4)
            self.assertGreater(row["failures"], 0)
        self.assertIn("infrastructure", {row["outcome"] for row in result["episodes"]})

    def test_gate_needs_four_families_even_when_eight_tasks_are_mixed(self):
        counts = {}
        def runner(**kwargs):
            key = kwargs["task"]["task_id"]
            counts[key] = counts.get(key, 0) + 1
            return verified(counts[key] % 2 == 0)
        result = self.run_fake(runner, task_rows(families=2))
        self.assertFalse(result["gate"]["passed"])
        self.assertEqual(result["gate"]["mixed_family_count"], 2)

    def test_pending_receipt_is_never_reissued_and_reservation_survives(self):
        selected = task_rows()
        path = Path(self.tmp.name) / "screen.json"
        report = screen.initialize_report(path, selected, "fixture")
        report["episodes"].append({"task_id": selected[0]["task_id"], "family": selected[0]["family"],
                                   "sample_index": 1, "run_id": "old-pending", "outcome": "pending",
                                   "deployment_id": "original-deployment",
                                   "reserved_usd": screen.WORKER_RESERVATION})
        result = self.run_fake(lambda **kwargs: verified(True), report=report)
        old = next(row for row in result["episodes"] if row["run_id"] == "old-pending")
        self.assertEqual(old["outcome"], "infrastructure")
        self.assertEqual(old["error_kind"], "controller_interrupted")
        self.assertEqual(old["deployment_id"], "original-deployment")
        self.assertEqual(old["result"]["run_id"], "old-pending")
        self.assertEqual(old["result"]["task_id"], selected[0]["task_id"])
        self.assertEqual(old["result"]["deployment_id"], "original-deployment")
        self.assertEqual(old["result"]["status"], "infrastructure_error")
        self.assertEqual(screen._outcome(old["result"]), old["outcome"])
        self.assertEqual(sum(row["task_id"] == selected[0]["task_id"] for row in result["episodes"]), 8)
        self.assertEqual(len({(row["task_id"], row["sample_index"]) for row in result["episodes"]}), 128)

    def test_cost_reservation_stops_before_fifteen_and_uses_sandbox_rates(self):
        selected = task_rows()
        path = Path(self.tmp.name) / "screen.json"
        report = screen.initialize_report(path, selected, "fixture")
        report["deployments"].append({"reserved_usd": 10.0})
        result = self.run_fake(lambda **kwargs: verified(True), report=report)
        self.assertLessEqual(screen.reserved_cost(result), 15)
        self.assertLess(len(result["episodes"]), 128)
        self.assertEqual(result["stop_reason"], "budget_exhausted")
        self.assertAlmostEqual(screen.WORKER_RATE, .00010552)
        self.assertAlmostEqual(screen.WORKER_RESERVATION, .0696432)
        full = (.25 + (screen.WINDOW_SECONDS + screen.SERVING_STARTUP_AND_DRAIN_SECONDS)
                * screen.serving_rate("A100-80GB") + 128 * screen.WORKER_RESERVATION)
        self.assertLess(full, 15)

    def test_manifest_and_cost_tampering_rejected(self):
        path = Path(self.tmp.name) / "screen.json"
        report = screen.initialize_report(path, task_rows(), "fixture")
        with self.assertRaisesRegex(ValueError, "changed"):
            screen.initialize_report(path, task_rows(), "other")
        report["episodes"] = [{"task_id": "task-00", "sample_index": 1, "reserved_usd": 0}]
        with self.assertRaisesRegex(ValueError, "reservation differs"):
            screen._validate_ledger(report)

    def test_immediate_screen_lease_is_accepted_by_actual_worker_and_gateway(self):
        from pi_modal.modal_worker import validate_inference_lease
        now = datetime.now(timezone.utc)
        deadline = now + timedelta(seconds=screen.WINDOW_SECONDS)
        secret = "lease-test-material-" * 3
        lease = issue_inference_lease(secret, deadline, [screen.BASELINE], deadline)
        claims = validate_inference_lease(lease.token, screen.BASELINE)
        self.assertEqual(claims["exp"], int(deadline.timestamp()))
        self.assertEqual(_verify_inference_lease(lease.token, secret, deadline), (screen.BASELINE,))
        self.assertLessEqual(screen.WINDOW_SECONDS, 3600)

    def test_live_samples_bind_active_deployment_and_completion_waits_for_shutdown(self):
        selected = task_rows()
        path = Path(self.tmp.name) / "screen.json"
        report = screen.initialize_report(path, selected, "fixture")
        report["deployments"] = [{"deployment_id": "dedicated", "reserved_usd": 1,
                                  "serving_stop_status": "pending", "worker_stop_status": "pending"}]
        report["active_deployment_id"] = "dedicated"
        counts = {}
        def runner(**kwargs):
            key = kwargs["task"]["task_id"]
            counts[key] = counts.get(key, 0) + 1
            return verified(counts[key] % 2 == 0)
        result = self.run_fake(runner, selected, report)
        self.assertTrue(result["gate"]["passed"])
        self.assertTrue(all(row["deployment_id"] == "dedicated" for row in result["episodes"]))
        self.assertFalse(result["resources_closed"])
        self.assertFalse(result["campaign_complete"])
        report["deployments"][0].update(serving_stop_status="stopped", worker_stop_status="stopped")
        screen._save(path, report, selected)
        self.assertTrue(report["campaign_complete"])

    def test_expired_deadline_dispatches_no_samples(self):
        result = self.run_fake(lambda **kwargs: self.fail("deadline ignored"), deadline=time.time() - 1)
        self.assertEqual(result["episodes"], [])
        self.assertEqual(result["stop_reason"], "deadline_exhausted")

    def test_repeated_infrastructure_errors_stop_fanout(self):
        result = self.run_fake(lambda **kwargs: {"status": "infrastructure_error", "error_kind": "provider_error"})
        self.assertEqual(result["stop_reason"], "infrastructure_failure_circuit_open")
        self.assertLess(len(result["episodes"]), 24)
        self.assertTrue(all(row["outcome"] == "infrastructure" for row in result["episodes"]))

    def test_bank_is_sampled_before_all_initial_extensions_are_spent(self):
        calls = []
        def runner(**kwargs):
            calls.append(kwargs["task"]["task_id"])
            return verified(True)
        result = self.run_fake(runner, task_rows(24))
        first_bank = next(index for index, task_id in enumerate(calls) if int(task_id[-2:]) >= 16)
        self.assertGreaterEqual(first_bank, 64)
        self.assertLess(first_bank, 80)
        self.assertTrue(any(row["task_id"] == "task-16" for row in result["episodes"]))
        self.assertLessEqual(screen.reserved_cost(result), 15)

    def test_cleanup_attempts_both_apps_if_worker_stop_fails(self):
        stopped = []
        class App:
            @staticmethod
            def lookup(name):
                def stop():
                    stopped.append(name)
                    if name == "worker":
                        raise OSError("failed")
                return SimpleNamespace(app_id=name + "-id", stop=stop)
        row = {"worker_app_name": "worker", "worker_app_id": "worker-id",
               "serving_app_name": "serving", "serving_app_id": "serving-id"}
        with self.assertRaisesRegex(RuntimeError, "both exact"):
            screen._stop_deployment(row, lambda: None, App, KeyError)
        self.assertEqual(stopped, ["worker", "serving"])
        self.assertEqual(row["serving_stop_status"], "stopped")

    def test_cleanup_refuses_mismatched_identity(self):
        class App:
            @staticmethod
            def lookup(name):
                return SimpleNamespace(app_id="other", stop=lambda: self.fail("stopped unrelated app"))
        with self.assertRaises(RuntimeError):
            screen._stop_deployment({"serving_app_name": "owned", "serving_app_id": "expected"},
                                    lambda: None, App, KeyError)

    def test_sampling_gateway_overrides_seed_and_thinking_only_when_opted_in(self):
        original = {"model": screen.BASELINE, "temperature": 0, "seed": 123,
                    "chat_template_kwargs": {"enable_thinking": True}, "max_tokens": 5000}
        body = json.dumps(original).encode()
        regular = json.loads(_bounded_chat_payload(body, [screen.BASELINE]))
        self.assertEqual(regular["temperature"], 0)
        self.assertEqual(regular["seed"], 123)
        sampled = json.loads(_bounded_chat_payload(body, [screen.BASELINE], .8))
        self.assertEqual(sampled["temperature"], .8)
        self.assertEqual(sampled["top_p"], 1)
        self.assertGreaterEqual(sampled["seed"], 0)
        self.assertLess(sampled["seed"], 2 ** 63)
        other = json.loads(_bounded_chat_payload(body, [screen.BASELINE], .8))
        self.assertNotEqual(sampled["seed"], other["seed"])
        self.assertFalse(sampled["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(sampled["max_tokens"], 4096)

    def test_serving_config_and_model_metadata_bind_strict_stochastic_envelope(self):
        env = {"PI_MODAL_BASE_REVISION": screen.BASE_MODEL_REVISION,
               "PI_MODAL_BASELINE_REVISION": screen.RELEASED_ADAPTER_REVISION,
               "PI_MODAL_LEASE_SECRET": "s" * 48,
               "PI_MODAL_RUN_DEADLINE_UTC": (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat(),
               "PI_MODAL_BUDGET_USD": "5", "PI_MODAL_SAMPLING_TEMPERATURE": ".8",
               "PI_MODAL_STRICT_RESOURCE_CAPS": "1"}
        config = ServingConfig.from_env(env)
        self.assertTrue(config.strict_resource_caps)
        metadata = _model_list(config)["data"][0]
        self.assertEqual(metadata["sampling"]["temperature"], .8)
        self.assertTrue(metadata["serving_envelope"]["strict_resource_caps"])
        env["PI_MODAL_SAMPLING_TEMPERATURE"] = "nan"
        with self.assertRaisesRegex(ValueError, "TEMPERATURE"):
            ServingConfig.from_env(env)

    def test_actual_gateway_default_resolves_isolated_app_and_injected_runtime_stays_bound(self):
        try:
            from fastapi.testclient import TestClient
            import modal
        except ImportError:
            self.skipTest("ASGI/Modal test dependencies unavailable in this Python environment")
        from pi_modal import modal_serving as serving
        env = {"PI_MODAL_BASE_REVISION": screen.BASE_MODEL_REVISION,
               "PI_MODAL_BASELINE_REVISION": screen.RELEASED_ADAPTER_REVISION,
               "PI_MODAL_RUN_DEADLINE_UTC": (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat(),
               "PI_MODAL_BUDGET_USD": "5", "PI_MODAL_AUTH_MODE": "proxy",
               "PI_MODAL_APP_NAME": "pi-difficulty-isolated-test"}
        config = ServingConfig.from_env(env)
        runner = object()
        async def stream():
            yield b'data: {"model":"qwen38-pi-baseline","choices":[{"delta":{"content":"READY"}}]}\n\n'
            yield b'data: [DONE]\n\n'
        for injected in (False, True):
            with self.subTest(injected=injected), \
                 patch.object(serving, "_start_deadline_monitor", return_value=(threading.Event(), None)), \
                 patch.object(modal.Cls, "from_name", return_value=lambda: runner) as resolve, \
                 patch.object(serving, "_open_rpc_stream", new=AsyncMock(return_value=({"status": 200}, stream()))) as rpc:
                app = serving._make_lease_gateway(config, **({"gpu_runner": runner} if injected else {}))
                response = TestClient(app).post("/v1/chat/completions", json={
                    "model": screen.BASELINE, "stream": True, "messages": [{"role": "user", "content": "READY"}]})
                self.assertEqual(response.status_code, 200)
                self.assertIn("[DONE]", response.text)
                if injected:
                    resolve.assert_not_called()
                else:
                    resolve.assert_called_once_with(config.app_name, "GPUInference")
                self.assertIs(rpc.call_args.args[0], runner)


if __name__ == "__main__":
    unittest.main()
