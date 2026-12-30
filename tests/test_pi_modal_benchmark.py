from collections import Counter
from pathlib import Path
import shutil
import json
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pi_modal.benchmark import reconcile_aggregate_cost, run_capacity, run_paired


class PiModalBenchmarkTests(unittest.TestCase):
 def test_capacity_uses_two_frozen_waves_and_requires_provider_evidence_for_qualification(self):
    calls = []
    workspaces = []

    def workspace_factory(task, run_id, model):
        workspace = (task["task_id"], run_id, model)
        workspaces.append(workspace)
        return workspace

    def runner(*, task, workspace, model, run_id, concurrency_width):
        calls.append((task["task_id"], run_id, concurrency_width))
        return {"verified": True, "wall_seconds": 1.0, "cost_usd": 0.01, "cost_measured": True}

    report = run_capacity(
        tasks=[{"task_id": "a"}, {"task_id": "b"}],
        episode_runner=runner,
        workspace_factory=workspace_factory,
        model="adapter-v1",
        widths=(1, 2),
        waves=2,
        goodput_target_gain=-1.0,
    )

    self.assertEqual([row["width"] for row in report["measurements"]], [1, 2])
    self.assertTrue(all(row["attempted"] == 4 and row["verified"] == 4 for row in report["measurements"]))
    self.assertEqual(len({run_id for _, run_id, _ in calls}), 8)
    self.assertEqual(len(set(workspaces)), 8)
    self.assertAlmostEqual(report["total_cost_usd"], 0.08)
    self.assertFalse(report["provider_overlap_measured"])
    self.assertFalse(report["cloud_qualified"])
    self.assertIsNone(report["measurements"][0]["generated_tokens"])
    self.assertIsNone(report["measurements"][0]["generated_tokens_per_second"])
    self.assertEqual(report["measurements"][0]["generated_tokens_coverage"], "unmeasured")


 def test_capacity_qualifies_only_explicit_measured_provider_overlap(self):
    def runner(*, task, workspace, model, run_id, concurrency_width):
        return {
            "verified": True,
            "provider_intervals_seconds": [2.0],
            "provider_request_intervals": [
                {"start_monotonic": 10.0, "end_monotonic": 12.0, "duration_seconds": 2.0}
            ],
        }

    report = run_capacity(
        tasks=[{"task_id": "a"}, {"task_id": "b"}],
        episode_runner=runner,
        workspace_factory=lambda task, run_id, model: run_id,
        model="adapter-v1",
        widths=(1, 2),
        waves=1,
        goodput_target_gain=-1.0,
    )
    self.assertTrue(report["measurements"][1]["measured_provider_overlap"])
    self.assertEqual(report["measurements"][1]["peak_client_observed_streams"], 2)
    self.assertTrue(report["cloud_qualified"])
    first = report["measurements"][1]["episodes"][0]
    self.assertEqual(first["provider_intervals"], [
        {"start_monotonic": 10.0, "end_monotonic": 12.0, "duration_seconds": 2.0}
    ])
    self.assertEqual(report["selected_width"], 2)

 def test_capacity_never_counts_serial_or_same_run_interval_overlap(self):
    def runner(*, task, workspace, model, run_id, concurrency_width):
        intervals = (
            [{"start_monotonic": 1.0, "end_monotonic": 3.0},
             {"start_monotonic": 2.0, "end_monotonic": 4.0}]
            if task["task_id"] == "a"
            else [{"start_monotonic": 4.0, "end_monotonic": 5.0}]
        )
        return {
            "verified": True,
            "provider_request_intervals": intervals,
        }

    report = run_capacity(
        tasks=[{"task_id": "a"}, {"task_id": "b"}],
        episode_runner=runner,
        workspace_factory=lambda task, run_id, model: run_id,
        model="adapter-v1",
        widths=(1, 2),
        waves=1,
        goodput_target_gain=-1.0,
    )
    self.assertFalse(report["measurements"][0]["measured_provider_overlap"])
    self.assertFalse(report["measurements"][1]["measured_provider_overlap"])
    self.assertEqual(report["selected_width"], 1)
    self.assertFalse(report["cloud_qualified"])

 def test_capacity_stops_at_plateau_and_selects_previous_eligible_peak(self):
    def runner(*, task, workspace, model, run_id, concurrency_width, **kwargs):
        return {
            "verified": True,
            "provider_request_intervals": [
                {"start_monotonic": 1.0, "end_monotonic": 2.0}
            ],
            "cost_usd": 0.01,
        }

    with patch("pi_modal.benchmark.monotonic", side_effect=[0, 10, 20, 22, 30, 31.9]):
        report = run_capacity(
            tasks=[{"task_id": "a"}, {"task_id": "b"}],
            episode_runner=runner,
            workspace_factory=lambda task, run_id, model: run_id,
            model="adapter-v1",
            widths=(1, 2, 4),
            waves=1,
            goodput_target_gain=0.10,
        )
    self.assertEqual([row["width"] for row in report["measurements"]], [1, 2, 4])
    self.assertLess(report["measurements"][2]["gain_vs_previous_width"], 0.10)
    self.assertFalse(report["measurements"][2]["selection_eligible"])
    self.assertTrue(report["stopped_after_below_target_gain"])
    self.assertEqual(report["selected_width"], 2)
    self.assertTrue(report["cloud_qualified"])

 def test_capacity_surfaces_infra_failure_and_reserves_budget_without_counting_estimates_as_spend(self):
    calls = []

    def runner(*, task, workspace, model, run_id, concurrency_width, **kwargs):
        calls.append(concurrency_width)
        status = "infrastructure_error" if concurrency_width == 2 else "verified"
        return {
            "verified": status == "verified",
            "status": status,
            "cost_usd": 0.01,
            "cost_measured": False,
        }

    report = run_capacity(
        tasks=[{"task_id": "a"}],
        episode_runner=runner,
        workspace_factory=lambda task, run_id, model: run_id,
        model="adapter-v1",
        widths=(1, 2, 4),
        waves=1,
        budget_usd=0.02,
        episode_cost_bound_usd=0.01,
        goodput_target_gain=-1.0,
    )
    self.assertEqual(report["status"], "infrastructure_failure")
    self.assertEqual(report["stop_reason"], "infrastructure_failure")
    self.assertEqual(calls, [1, 2])
    self.assertEqual(report["selected_width"], 1)
    self.assertAlmostEqual(report["estimated_cost_reservation_usd"], 0.02)
    self.assertIsNone(report["measured_cost_usd"])
    self.assertEqual(report["unknown_cost_episodes"], 2)

 def test_capacity_token_throughput_is_measured_or_explicitly_partial(self):
    tasks = [{"task_id": "a"}, {"task_id": "b"}, {"task_id": "c"}]

    def runner(*, task, workspace, model, run_id, concurrency_width):
        return {
            "verified": True,
            "generated_tokens": 10 if task["task_id"] != "c" else None,
            "wall_seconds": 2.0,
        }

    default_report = run_capacity(
        tasks=tasks,
        episode_runner=runner,
        workspace_factory=lambda task, run_id, model: run_id,
        model="adapter-v1",
        widths=(1,),
        waves=1,
    )
    default_width = default_report["measurements"][0]
    self.assertEqual(default_width["generated_tokens_coverage"], "partial")
    self.assertEqual(default_width["generated_tokens_measured_episodes"], 2)
    self.assertEqual(default_width["unknown_token_episodes"], 1)
    self.assertIsNone(default_width["generated_tokens"])
    self.assertIsNone(default_width["generated_tokens_per_second"])

    partial_report = run_capacity(
        tasks=tasks,
        episode_runner=runner,
        workspace_factory=lambda task, run_id, model: run_id,
        model="adapter-v1",
        widths=(1,),
        waves=1,
        allow_partial_token_aggregation=True,
    )
    partial_width = partial_report["measurements"][0]
    self.assertEqual(partial_width["generated_tokens"], 20.0)
    self.assertEqual(partial_width["generated_tokens_scope"], "measured_episodes_lower_bound_over_full_width")
    self.assertAlmostEqual(
        partial_width["generated_tokens_per_second"],
        20.0 / partial_width["elapsed_seconds"],
    )


 def _small_paired_cohorts(self):
    target = [
        {"task_id": "everyday-1", "difficulty": "bounded"},
        {"task_id": "long-1", "difficulty": "long", "regression_sensitive": True},
    ]
    fallback = [target[1]]
    return target, fallback


 def test_paired_report_keeps_sol_fallback_separate_and_counts_paired_fixes(self):
    target, fallback = self._small_paired_cohorts()
    calls = []

    def runner(*, task, workspace, model, run_id, timeout_seconds, max_cost_usd):
        calls.append((task["task_id"], model, run_id, max_cost_usd))
        is_candidate = model == "candidate"
        verified = task["task_id"] != "everyday-1" or is_candidate
        fallback_used = False
        return {
            "verified": verified,
            "first_pass": verified,
            "generated_tokens": 100 if is_candidate else 95,
            "wall_seconds": 10.5 if is_candidate else 10,
            "cost_usd": 0.05,
            "cost_measured": True,
            "adapter_provenance": "sol_fallback" if fallback_used else "qwen_adapter",
            "sol_authored_fallback": fallback_used,
        }

    report = run_paired(
        target_tasks=target,
        fallback_tasks=fallback,
        episode_runner=runner,
        workspace_factory=lambda task, run_id, model: (task["task_id"], model, run_id),
        base_model="base",
        candidate_model="candidate",
        budget_usd=1.0,
        episode_cost_bound_usd=0.1,
        target_count=2,
        fallback_count=1,
        everyday_count=1,
        long_count=1,
        fallback_everyday_count=0,
        fallback_long_count=1,
        minimum_net_fixes=1,
    )

    self.assertEqual(report["status"], "complete")
    self.assertEqual(report["paired_target"]["candidate_only_qwen_wins"], 1)
    self.assertEqual(report["paired_target"]["net_candidate_qwen_fixes"], 1)
    self.assertEqual(report["selected_cohort"], "target")
    self.assertEqual(report["selected"]["candidate_sol_fallbacks"], 0)
    self.assertGreater(report["paired_target"]["median_candidate_to_base_generated_token_ratio"], 1.0)
    self.assertEqual(len(calls), 4)
    self.assertEqual([row["order"] for row in report["pairs"]], ["AB", "BA"])
    self.assertEqual(len({row["candidate"]["run_id"] for row in report["pairs"]}), 2)
    self.assertFalse(report["promotion_eligible"])
    self.assertIsNone(report["actual_cost_usd"])
    receipt = {
        "report_id": report["report_id"],
        "run_ids": report["episode_run_ids"],
        "receipt_id": "modal-usage-001",
        "source": "modal-billing-export",
        "scope": "entire_report",
        "attribution": "exclusive_report",
        "coverage_complete": True,
        "currency": "USD",
        "actual_cost_usd": 0.2,
    }
    reconciled = reconcile_aggregate_cost(report, receipt, trusted_sources=("modal-billing-export",))
    self.assertEqual(reconciled["cost_reconciliation"]["status"], "reconciled")
    self.assertEqual(reconciled["cost_reconciliation"]["per_episode_allocation"], None)
    self.assertAlmostEqual(reconciled["actual_cost_usd"], 0.2)
    self.assertTrue(reconciled["promotion_checks"]["aggregate_cost_reconciled_within_budget"])
    self.assertTrue(reconciled["promotion_eligible"])
    invalid_receipt = dict(receipt, run_ids=receipt["run_ids"][:-1])
    rejected = reconcile_aggregate_cost(report, invalid_receipt, trusted_sources=("modal-billing-export",))
    self.assertEqual(rejected["cost_reconciliation"]["status"], "rejected")
    self.assertIsNone(rejected["actual_cost_usd"])
    self.assertFalse(rejected["promotion_eligible"])

 def test_pair_concurrency_runs_pairs_in_parallel_but_keeps_ab_ba_arms_sequential(self):
    target, fallback = self._small_paired_cohorts()
    first_arm_barrier = threading.Barrier(2)
    call_order = {task["task_id"]: [] for task in target}
    lock = threading.Lock()

    def runner(*, task, workspace, model, run_id, **kwargs):
        task_id = task["task_id"]
        with lock:
            index = len(call_order[task_id])
            call_order[task_id].append(model)
        if index == 0:
            first_arm_barrier.wait(timeout=2)
        time.sleep(0.005)
        return {
            "verified": True,
            "generated_tokens": 100,
            "wall_seconds": 5,
            "status": "verified",
            "adapter_provenance": "qwen_adapter",
            "cost_usd": 0.05,
            "cost_measured": True,
        }

    report = run_paired(
        target_tasks=target,
        fallback_tasks=fallback,
        episode_runner=runner,
        workspace_factory=lambda task, run_id, model: (task["task_id"], run_id),
        base_model="base",
        candidate_model="candidate",
        budget_usd=0.4,
        episode_cost_bound_usd=0.1,
        target_count=2,
        fallback_count=1,
        everyday_count=1,
        long_count=1,
        fallback_everyday_count=0,
        fallback_long_count=1,
        pair_concurrency=2,
    )
    self.assertEqual(call_order["everyday-1"], ["base", "candidate"])
    self.assertEqual(call_order["long-1"], ["candidate", "base"])
    self.assertEqual(report["pair_concurrency"], 2)
    self.assertEqual(report["status"], "complete")
    self.assertEqual(report["reserved_cost_for_dispatched_pairs_usd"], 0.4)
    self.assertEqual(report["known_episode_cost_count"], 4)
    self.assertAlmostEqual(report["known_episode_cost_usd"], 0.2)


 def test_paired_budget_blocks_incomplete_cohorts_and_never_promotes(self):
    target, fallback = self._small_paired_cohorts()
    calls = Counter()

    def runner(*, task, workspace, model, run_id, **kwargs):
        calls[task["task_id"]] += 1
        fallback_used = task["task_id"] == "long-1" and model == "candidate"
        return {
            "verified": True,
            "generated_tokens": 50,
            "wall_seconds": 3,
            "cost_usd": 0.01,
            "cost_measured": True,
            "adapter_provenance": "sol_fallback" if fallback_used else "qwen_adapter",
            "sol_authored_fallback": fallback_used,
        }

    report = run_paired(
        target_tasks=target,
        fallback_tasks=fallback,
        episode_runner=runner,
        workspace_factory=lambda task, run_id, model: run_id,
        base_model="base",
        candidate_model="candidate",
        budget_usd=0.2,
        episode_cost_bound_usd=0.1,
        target_count=2,
        fallback_count=1,
        everyday_count=1,
        long_count=1,
        fallback_everyday_count=0,
        fallback_long_count=1,
    )
    self.assertEqual(report["status"], "complete")
    self.assertEqual(len(report["pairs"]), 1)
    self.assertEqual(report["selected_cohort"], "fallback")
    self.assertEqual(report["selected_task_ids"], ["long-1"])
    self.assertFalse(report["promotion_eligible"])
    self.assertFalse(report["promotion_checks"]["no_passing_regression_loss"])
    self.assertEqual(sum(calls.values()), 2)

 def test_eighteen_dollar_budget_covers_forty_pairs_at_point_two_two_five(self):
    target = [
        {
            "task_id": f"task-{index:02d}",
            "difficulty": "long" if index >= 32 else "bounded",
            "regression_sensitive": index == 0,
        }
        for index in range(40)
    ]
    calls = []

    def runner(*, task, workspace, model, run_id, timeout_seconds, max_cost_usd):
        calls.append(run_id)
        return {
            "verified": True,
            "generated_tokens": 20,
            "wall_seconds": 5,
            "cost_usd": 0.225,
            "cost_measured": True,
            "adapter_provenance": "qwen_adapter",
        }

    report = run_paired(
        target_tasks=target,
        episode_runner=runner,
        workspace_factory=lambda task, run_id, model: run_id,
        base_model="base",
        candidate_model="candidate",
        budget_usd=18.0,
        episode_cost_bound_usd=0.225,
    )
    self.assertEqual(report["selected_cohort"], "target")
    self.assertEqual(report["selected_task_count"], 40)
    self.assertEqual(len(calls), 80)
    self.assertAlmostEqual(report["reserved_cost_for_selected_cohort_usd"], 18.0)
    self.assertAlmostEqual(report["known_episode_cost_usd"], 18.0)
    self.assertTrue(report["promotion_checks"]["predeclared_bound_fits_budget"])

 def test_budget_fallback_is_exact_declared_24_task_subset(self):
    target = [
        {"task_id": f"task-{index:02d}", "difficulty": "long" if index >= 32 else "bounded"}
        for index in range(40)
    ]
    fallback = target[:20] + target[32:36]
    calls = []

    def runner(*, task, workspace, model, run_id, **kwargs):
        calls.append((task["task_id"], model))
        return {"verified": True, "generated_tokens": 10, "wall_seconds": 1, "status": "verified"}

    report = run_paired(
        target_tasks=target,
        fallback_tasks=fallback,
        episode_runner=runner,
        workspace_factory=lambda task, run_id, model: run_id,
        base_model="base",
        candidate_model="candidate",
        budget_usd=10.8,
        episode_cost_bound_usd=0.225,
    )
    self.assertEqual(report["selected_cohort"], "fallback")
    self.assertEqual(report["selected_task_ids"], [task["task_id"] for task in fallback])
    self.assertEqual(report["target_strata"], {"everyday_or_bounded": 20, "long": 4})
    self.assertEqual(len(calls), 48)
    self.assertEqual(report["unknown_cost_episodes"], 48)
    self.assertFalse(report["promotion_checks"]["full_target_cohort_selected"])
    self.assertFalse(report["promotion_checks"]["aggregate_cost_reconciled_within_budget"])

 def test_measured_cost_overrun_stops_before_another_arm_or_pair(self):
    target, fallback = self._small_paired_cohorts()
    calls = []

    def runner(*, task, workspace, model, run_id, **kwargs):
        calls.append(run_id)
        return {"verified": True, "cost_usd": 0.11, "cost_measured": True,
                "generated_tokens": 10, "wall_seconds": 1}

    report = run_paired(
        target_tasks=target,
        fallback_tasks=fallback,
        episode_runner=runner,
        workspace_factory=lambda task, run_id, model: run_id,
        base_model="base",
        candidate_model="candidate",
        budget_usd=1.0,
        episode_cost_bound_usd=0.1,
        target_count=2,
        fallback_count=1,
        everyday_count=1,
        long_count=1,
        fallback_everyday_count=0,
        fallback_long_count=1,
    )
    self.assertEqual(report["status"], "cost_overrun")
    self.assertEqual(report["stop_reason"], "measured_episode_bound_overrun")
    self.assertEqual(len(calls), 1)
    self.assertEqual(report["pairs"][0]["pair_complete"], False)
    self.assertEqual(report["paired_target"]["candidate_only_qwen_wins"], 0)

 def test_infrastructure_failure_stops_and_is_not_a_quality_loss(self):
    target, fallback = self._small_paired_cohorts()
    calls = []

    def runner(*, task, workspace, model, run_id, **kwargs):
        calls.append(run_id)
        return {
            "verified": False, "status": "infrastructure_error",
            "error_kind": "public_check_error", "generated_tokens": None,
        }

    report = run_paired(
        target_tasks=target,
        fallback_tasks=fallback,
        episode_runner=runner,
        workspace_factory=lambda task, run_id, model: run_id,
        base_model="base",
        candidate_model="candidate",
        budget_usd=1.0,
        episode_cost_bound_usd=0.1,
        target_count=2,
        fallback_count=1,
        everyday_count=1,
        long_count=1,
        fallback_everyday_count=0,
        fallback_long_count=1,
    )
    self.assertEqual(report["status"], "infrastructure_stopped")
    self.assertEqual(report["stop_reason"], "infrastructure_failure")
    self.assertEqual(len(calls), 1)
    self.assertEqual(report["selected"]["infrastructure_failed_pairs"], 1)
    self.assertEqual(report["paired_target"]["candidate_only_qwen_wins"], 0)
    self.assertEqual(report["paired_target"]["base_only_qwen_wins"], 0)
    self.assertFalse(report["promotion_checks"]["no_infrastructure_failures"])

 def test_paired_journal_retries_only_infrastructure_arms_and_retains_attempt_ids(self):
    target, fallback = self._small_paired_cohorts()
    journal_root = Path(tempfile.mkdtemp(prefix="pi-paired-journal-test-"))
    self.addCleanup(shutil.rmtree, journal_root)
    journal = journal_root / "paired-journal"
    calls = []
    first_attempt = True

    def runner(*, task, workspace, model, run_id, **kwargs):
        nonlocal first_attempt
        calls.append((task["task_id"], model, run_id))
        if first_attempt:
            first_attempt = False
            return {
                "verified": False, "status": "infrastructure_error", "error_kind": "rpc_error",
                "cost_usd": 0.05, "cost_measured": True,
            }
        return {
            "verified": True, "status": "completed", "generated_tokens": 12,
            "wall_seconds": 1.0, "adapter_provenance": "qwen_adapter",
            "cost_usd": 0.05, "cost_measured": True,
        }

    arguments = dict(
        target_tasks=target,
        fallback_tasks=fallback,
        episode_runner=runner,
        workspace_factory=lambda task, run_id, model: run_id,
        base_model="base",
        candidate_model="candidate",
        budget_usd=1.0,
        episode_cost_bound_usd=0.1,
        target_count=2,
        fallback_count=1,
        everyday_count=1,
        long_count=1,
        fallback_everyday_count=0,
        fallback_long_count=1,
        journal_directory=journal,
        journal_identity={"manifest_sha256": "frozen"},
    )
    report1 = run_paired(**arguments)
    self.assertEqual(report1["status"], "infrastructure_stopped")
    self.assertEqual(len(calls), 1)

    report2 = run_paired(**arguments)
    self.assertEqual(report2["status"], "complete")
    self.assertEqual(len(calls), 5)
    self.assertEqual(len(report2["episode_run_ids"]), 5)
    self.assertEqual(report2["known_episode_cost_count"], 5)
    self.assertAlmostEqual(report2["known_episode_cost_usd"], 0.25)
    failed_id = calls[0][2]
    self.assertNotEqual(failed_id, calls[1][2])
    self.assertIn(failed_id, report2["episode_run_ids"])
    self.assertEqual(report1["report_id"], report2["report_id"])
    with self.assertRaisesRegex(ValueError, "identity"):
        run_paired(**{**arguments, "journal_identity": {"manifest_sha256": "changed"}})

 def test_paired_journal_does_not_reserve_a_wave_twice_after_interruption(self):
    journal_root = Path(tempfile.mkdtemp(prefix="pi-paired-wave-reservation-test-"))
    self.addCleanup(shutil.rmtree, journal_root)
    journal = journal_root / "paired-journal"
    target = [
        {"task_id": f"bounded-{index:02d}", "category": "bounded", "family": f"family-{index:02d}"}
        for index in range(32)
    ] + [
        {"task_id": f"long-{index:02d}", "category": "long", "family": f"long-family-{index:02d}"}
        for index in range(8)
    ]

    def runner(*, task, workspace, model, run_id, **kwargs):
        return {
            "verified": True, "status": "completed", "generated_tokens": 10,
            "wall_seconds": 1.0, "cost_usd": 0.21, "cost_measured": True,
            "adapter_provenance": "qwen_adapter",
        }

    arguments = dict(
        target_tasks=target,
        episode_runner=runner,
        workspace_factory=lambda task, run_id, model: run_id,
        base_model="base",
        candidate_model="candidate",
        budget_usd=18.0,
        episode_cost_bound_usd=0.21,
        target_count=40,
        everyday_count=32,
        long_count=8,
        pair_concurrency=4,
        journal_directory=journal,
        journal_identity={"manifest_sha256": "forty-task-freeze"},
    )
    with patch("pi_modal.benchmark.ThreadPoolExecutor", side_effect=RuntimeError("simulated termination after reservation")):
        with self.assertRaisesRegex(RuntimeError, "simulated termination"):
            run_paired(**arguments)

    journal_file = journal / "paired-journal.json"
    interrupted_state = json.loads(journal_file.read_text())
    self.assertAlmostEqual(interrupted_state["reserved_cost_usd"], 4 * 2 * 0.21)
    self.assertEqual(len(interrupted_state["reserved_pairs"]), 4)
    self.assertEqual(interrupted_state["pairs"], {})

    report = run_paired(**arguments)
    self.assertEqual(report["status"], "complete")
    self.assertEqual(report["selected_task_count"], 40)
    self.assertAlmostEqual(report["reserved_cost_for_dispatched_pairs_usd"], 16.8)
    self.assertAlmostEqual(report["known_episode_cost_usd"], 16.8)
    self.assertEqual(len(report["episode_run_ids"]), 80)
    final_state = json.loads(journal_file.read_text())
    self.assertAlmostEqual(final_state["reserved_cost_usd"], 16.8)
    self.assertEqual(len(final_state["reserved_pairs"]), 40)

 def test_durable_retry_reserve_completes_six_infra_retries_without_identity_change(self):
    journal_root = Path(tempfile.mkdtemp(prefix="pi-paired-retry-overlay-test-"))
    self.addCleanup(shutil.rmtree, journal_root)
    journal = journal_root / "paired-journal"
    target = [
        {"task_id": f"bounded-{index:02d}", "category": "bounded", "family": f"family-{index:02d}"}
        for index in range(32)
    ] + [
        {"task_id": f"long-{index:02d}", "category": "long", "family": f"long-family-{index:02d}"}
        for index in range(8)
    ]
    failed_once = set()

    def runner(*, task, workspace, model, run_id, **kwargs):
        task_id = task["task_id"]
        if task_id in {f"bounded-{index:02d}" for index in range(6)} and task_id not in failed_once:
            failed_once.add(task_id)
            return {"verified": False, "status": "infrastructure_error", "error_kind": "rpc_error",
                    "cost_usd": 0.001, "cost_measured": True}
        return {"verified": True, "status": "verified", "generated_tokens": 10,
                "wall_seconds": 1.0, "adapter_provenance": "qwen_adapter",
                "cost_usd": 0.001, "cost_measured": True}

    arguments = dict(
        target_tasks=target, episode_runner=runner,
        workspace_factory=lambda task, run_id, model: run_id,
        base_model="base", candidate_model="candidate",
        budget_usd=18.0, episode_cost_bound_usd=0.21,
        target_count=40, everyday_count=32, long_count=8,
        pair_concurrency=8, journal_directory=journal,
        journal_identity={"manifest_sha256": "six-retry-freeze"},
    )
    interrupted = run_paired(**arguments)
    self.assertEqual(interrupted["status"], "infrastructure_stopped")
    journal_file = journal / "paired-journal.json"
    identity_before = json.loads(journal_file.read_text())["identity"]
    resumed = run_paired(**arguments, infrastructure_retry_reserve_usd=0.63)
    final_state = json.loads(journal_file.read_text())
    self.assertEqual(resumed["status"], "complete")
    self.assertEqual(final_state["identity"], identity_before)
    self.assertAlmostEqual(resumed["budget_usd"], 18.0)
    self.assertAlmostEqual(resumed["reserved_cost_for_selected_cohort_usd"], 16.8)
    self.assertAlmostEqual(resumed["reserved_cost_for_dispatched_pairs_usd"], 18.06)
    self.assertAlmostEqual(resumed["infrastructure_retry_reserve_limit_usd"], 0.63)
    self.assertAlmostEqual(resumed["infrastructure_retry_reserve_used_usd"], 0.06)
    self.assertAlmostEqual(resumed["gross_infrastructure_retry_reservations_usd"], 1.26)
    self.assertAlmostEqual(final_state["infrastructure_retry_reserve_used_usd"], 0.06)

 def test_zero_retry_reserve_preserves_original_base_budget_block(self):
    journal_root = Path(tempfile.mkdtemp(prefix="pi-paired-no-retry-overlay-test-"))
    self.addCleanup(shutil.rmtree, journal_root)
    journal = journal_root / "paired-journal"
    target = [
        {"task_id": f"bounded-{index:02d}", "category": "bounded", "family": f"family-{index:02d}"}
        for index in range(32)
    ] + [
        {"task_id": f"long-{index:02d}", "category": "long", "family": f"long-family-{index:02d}"}
        for index in range(8)
    ]
    failed_once = set()

    def runner(*, task, workspace, model, run_id, **kwargs):
        task_id = task["task_id"]
        if task_id in {f"bounded-{index:02d}" for index in range(6)} and task_id not in failed_once:
            failed_once.add(task_id)
            return {"verified": False, "status": "infrastructure_error", "error_kind": "rpc_error",
                    "cost_usd": 0.001, "cost_measured": True}
        return {"verified": True, "status": "verified", "generated_tokens": 10,
                "wall_seconds": 1.0, "adapter_provenance": "qwen_adapter",
                "cost_usd": 0.001, "cost_measured": True}

    arguments = dict(
        target_tasks=target, episode_runner=runner,
        workspace_factory=lambda task, run_id, model: run_id,
        base_model="base", candidate_model="candidate",
        budget_usd=18.0, episode_cost_bound_usd=0.21,
        target_count=40, everyday_count=32, long_count=8,
        pair_concurrency=8, journal_directory=journal,
        journal_identity={"manifest_sha256": "zero-retry-reserve-freeze"},
    )
    self.assertEqual(run_paired(**arguments)["status"], "infrastructure_stopped")
    resumed = run_paired(**arguments)
    self.assertEqual(resumed["status"], "budget_blocked")
    self.assertAlmostEqual(resumed["budget_usd"], 18.0)
    self.assertAlmostEqual(resumed["infrastructure_retry_reserve_limit_usd"], 0.0)
    self.assertAlmostEqual(resumed["infrastructure_retry_reserve_used_usd"], 0.0)
    self.assertLess(resumed["selected"]["attempted_pairs"], 40)


if __name__ == "__main__":
    unittest.main()

