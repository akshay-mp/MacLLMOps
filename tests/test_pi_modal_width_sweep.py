from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import json
import os
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch
from pi_modal.width_sweep import (
    _load_selected_tasks,
    append_verified_coaching_trace,
    make_parser,
    mixed_reward,
    run_width_sweep,
)


class WidthSweepTests(unittest.TestCase):
    def test_round2_train_manifest_loads_with_snapshot_agent_workspace(self):
        repository = Path(__file__).resolve().parents[1]
        campaign = repository / "runs/pi-modal/round2"
        corpus = campaign / "corpus"
        predeclaration = json.loads((campaign / "width-predeclaration.json").read_text())
        args = make_parser().parse_args([
            "--manifest", str(corpus / "train_manifest.json"),
            "--snapshots", str(corpus / "snapshots"),
            *sum((["--task-id", task_id] for task_id in predeclaration["task_ids"]), []),
            "--base-url", "https://pi.example.modal.run/v1",
            "--endpoint-domain", "pi.example.modal.run",
            "--model", predeclaration["model"],
            "--group-size", str(predeclaration["group_size"]),
            "--episode-cost-bound-usd", "0.01",
            "--output", str(campaign / "unused-test-receipt.json"),
        ])
        selected = _load_selected_tasks(args)
        self.assertEqual([task["task_id"] for task in selected], predeclaration["task_ids"])
        self.assertTrue(all(task["split"] == "train" for task in selected))

    def test_reward_matches_main_phase_rule_and_unknown_tool_usage_stays_unknown(self):
        self.assertEqual(mixed_reward({"verified": True, "tool_call_count": 3})["reward"], 1.08)
        self.assertEqual(mixed_reward({"verified": True, "tool_call_count": 15})["reward"], 1.0)
        unknown = mixed_reward({"verified": True})
        self.assertIsNone(unknown["reward"])
        self.assertIsNone(unknown["efficiency_bonus"])
        self.assertEqual(mixed_reward({"verified": False, "status": "rejected",
                                       "tool_call_count": 3})["reward"], 0.0)

    def test_operational_failures_are_excluded_from_group_reward(self):
        reward = mixed_reward({"verified": False, "status": "infrastructure_error",
                               "error_kind": "rpc_timeout"})
        self.assertIsNone(reward["reward"])
        self.assertEqual(reward["excluded_reason"], "operationally_invalid")
        self.assertEqual(mixed_reward({"verified": False, "status": "rejected",
                                       "error_kind": "verification_failed"})["reward"], 0.0)

    def test_counts_tool_starts_and_summarizes_identical_groups_per_width(self):
        tasks = [{"task_id": f"task-{index}"} for index in range(4)]
        calls = []

        def runner(*, task, workspace, model, run_id, concurrency_width, **kwargs):
            calls.append((task["task_id"], run_id, concurrency_width))
            repeat = int(run_id.rsplit("-r", 1)[1]) - 1
            # Keep each task's four samples mixed so it carries policy signal.
            verified = repeat % 2 == 0
            return {
                "verified": verified,
                "status": "verified" if verified else "rejected",
                "error_kind": None if verified else "verification_failed",
                "tool_outcomes": ([{"type": "tool_execution_start"}] * 2) if verified else [],
                "generated_tokens": 100,
                "provider_request_intervals": [
                    {"start_monotonic": float(repeat), "end_monotonic": float(repeat + 0.5)}
                ],
                "coach_used": True,
            }

        with tempfile.TemporaryDirectory() as temporary:
            receipt = Path(temporary) / "widths.json"
            report = run_width_sweep(
                tasks=tasks,
                model="pi-release",
                episode_runner=runner,
                workspace_factory=lambda task, run_id, model: object(),
                group_size=4,
                episode_cost_bound_usd=0.05,
                budget_usd=12,
                receipt_path=receipt,
                run_id="width-fixture",
            )
            self.assertEqual(report["status"], "complete")
            self.assertEqual([row["width"] for row in report["measurements"]], [8, 12, 16])
            for row in report["measurements"]:
                self.assertEqual(row["attempted"], 16)
                self.assertEqual(row["complete_scored_groups"], 4)
                self.assertEqual(row["policy_signal_groups"], 4)
                self.assertEqual(row["coach_used"], 16)
                self.assertEqual(row["generated_tokens"], 1600)
            self.assertEqual(len(calls), 48)
            self.assertTrue(receipt.is_file())

    def test_reservation_preflight_rejects_overspend(self):
        with self.assertRaisesRegex(ValueError, "reservation"):
            run_width_sweep(
                tasks=[{"task_id": f"task-{index}"} for index in range(4)],
                model="pi-release",
                episode_runner=lambda **kwargs: {},
                workspace_factory=lambda *args: object(),
                group_size=4,
                episode_cost_bound_usd=1.0,
                budget_usd=12.0,
            )

    def test_isolated_rpc_failure_does_not_stop_later_widths(self):
        tasks = [{"task_id": f"task-{index}"} for index in range(4)]

        def runner(*, task, run_id, concurrency_width, **kwargs):
            repeat = int(run_id.rsplit("-r", 1)[1]) - 1
            if concurrency_width == 8 and task["task_id"] == "task-0" and repeat == 0:
                return {"verified": False, "status": "infrastructure_error",
                        "error_kind": "rpc_timeout"}
            verified = repeat % 2 == 0
            return {"verified": verified, "status": "verified" if verified else "rejected",
                    "error_kind": None if verified else "verification_failed",
                    "tool_call_count": 2 if verified else 0,
                    "provider_request_intervals": [
                        {"start_monotonic": 1.0, "end_monotonic": 2.0}
                    ]}

        report = run_width_sweep(
            tasks=tasks, model="pi-release", episode_runner=runner,
            workspace_factory=lambda *args: object(), group_size=4,
            episode_cost_bound_usd=0.05, budget_usd=12, run_id="isolated-failure",
        )
        self.assertEqual(report["completed_widths"], [8, 12, 16])
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["measurements"][0]["infrastructure_failures"], 1)
        self.assertEqual(report["measurements"][0]["attempted"], 16)
        self.assertTrue(report["measurements"][0]["qualified"])
        self.assertEqual(report["measurements"][0]["complete_scored_groups"], 3)
        self.assertEqual(report["measurements"][0]["complete_group_coverage"], 0.75)
        self.assertIn(report["selected_width"], {8, 12, 16})

    def test_excess_operational_failure_stops_that_width_but_records_all_widths(self):
        tasks = [{"task_id": f"task-{index}"} for index in range(8)]

        def runner(*, task, run_id, concurrency_width, **kwargs):
            repeat = int(run_id.rsplit("-r", 1)[1]) - 1
            if concurrency_width == 8:
                return {"verified": False, "status": "infrastructure_error", "error_kind": "rpc_timeout"}
            verified = repeat % 2 == 0
            return {"verified": verified, "status": "verified" if verified else "rejected",
                    "error_kind": None if verified else "verification_failed", "tool_call_count": 1,
                    "provider_request_intervals": [{"start_monotonic": 1.0, "end_monotonic": 2.0}]}

        report = run_width_sweep(
            tasks=tasks, model="pi-release", episode_runner=runner,
            workspace_factory=lambda *args: object(), group_size=4,
            episode_cost_bound_usd=0.02, budget_usd=12, run_id="systematic-failure",
        )
        self.assertEqual(report["completed_widths"], [8, 12, 16])
        self.assertGreaterEqual(report["measurements"][0]["attempted"], 8)
        self.assertLess(report["measurements"][0]["attempted"], 32)
        self.assertEqual(report["measurements"][0]["not_run"],
                         32 - report["measurements"][0]["attempted"])
        self.assertTrue(report["measurements"][0]["stopped_early_for_operational_failures"])
        self.assertFalse(report["measurements"][0]["qualified"])
        self.assertIn(report["selected_width"], {12, 16})

    def test_width_controller_refills_before_slowest_initial_task_finishes(self):
        tasks = [{"task_id": f"task-{index}"} for index in range(4)]
        lock = threading.Lock()
        started = {8: 0, 12: 0, 16: 0}
        refill_seen = threading.Event()
        release_slow = threading.Event()
        output = {}
        errors = []

        def runner(*, run_id, concurrency_width, **kwargs):
            with lock:
                started[concurrency_width] += 1
                count = started[concurrency_width]
            if concurrency_width == 8 and count == 9:
                refill_seen.set()
            if concurrency_width == 8 and 1 < count < 9:
                if not release_slow.wait(5):
                    raise TimeoutError("test did not release initial slow tasks")
            return {"verified": True, "status": "verified", "tool_call_count": 2,
                    "provider_request_intervals": []}

        def run():
            try:
                output["report"] = run_width_sweep(
                    tasks=tasks, model="pi-release", episode_runner=runner,
                    workspace_factory=lambda *args: object(), group_size=4,
                    episode_cost_bound_usd=0.05, budget_usd=12,
                    run_id="sliding-window",
                )
            except BaseException as error:
                errors.append(error)

        thread = threading.Thread(target=run)
        thread.start()
        try:
            self.assertTrue(refill_seen.wait(3), "controller waited for a full width-sized batch")
        finally:
            release_slow.set()
            thread.join(10)
        self.assertFalse(thread.is_alive())
        self.assertFalse(errors)
        self.assertEqual(started[8], 16)

    def test_width_sweep_runner_has_command_for_leased_credentials(self):
        from pi_modal.__main__ import _runner
        from pi_modal.width_sweep import make_parser

        args = make_parser().parse_args([
            "--manifest", "manifest.json", "--snapshots", "snapshots",
            "--task-id", "train-1", "--base-url", "https://pi.example.modal.run/v1",
            "--endpoint-domain", "pi.example.modal.run", "--model", "pi-release",
            "--episode-cost-bound-usd", "0.05", "--output", "receipt.json",
        ])
        args.command = "width-sweep"
        app = SimpleNamespace(app_id="ap-test")

        class FakeApp:
            @staticmethod
            def lookup(name, create_if_missing=False):
                self.assertEqual(name, args.modal_app)
                return app

        class FakeRunner:
            def __init__(self, **kwargs):
                self.run = lambda **call_kwargs: {"verified": True}

        with patch.dict(os.environ, {"PI_MODAL_API_KEY": "lease-fixture"}), \
             patch.dict(sys.modules, {"modal": SimpleNamespace(App=FakeApp)}), \
             patch("pi_modal.modal_worker.validate_inference_lease") as validate_lease, \
             patch("pi_modal.modal_worker.pi_worker_image", return_value="image"), \
             patch("pi_modal.modal_worker.ModalEpisodeRunner", FakeRunner):
            runner = _runner(args)
        self.assertEqual(runner.modal_app_id, "ap-test")
        self.assertEqual(validate_lease.call_count, 1)

    def test_coaching_trace_is_train_only_verified_and_reduced(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / ".private" / "trace.jsonl"
            task = {"task_id": "train-1", "split": "train"}
            result = {"verified": True, "coach_used": True, "status": "verified",
                      "public_check_outcomes": [{"passed": False, "exit_code": 1,
                                                 "stdout": "must not be stored"}]}
            captured = {
                "hint": "Review the empty-input branch and rerun the focused public check. `secret = 123`",
                "coach_context": {"public_feedback": {"passed": False, "exit_code": 1,
                                                        "stdout": "do not store this"}},
            }
            self.assertTrue(append_verified_coaching_trace(path, task=task, result=result,
                                                           run_id="run-1", repeat_index=0,
                                                           width=8, captured=captured))
            self.assertFalse(append_verified_coaching_trace(path, task={**task, "split": "dev"},
                                                            result=result, run_id="run-2",
                                                            repeat_index=1, width=8, captured=captured))
            text = path.read_text()
            record = json.loads(text)
            self.assertNotIn("must not be stored", text)
            self.assertNotIn("do not store this", text)
            self.assertNotIn("secret = 123", text)
            self.assertEqual(record["public_failure"]["exit_code"], 1)
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()
