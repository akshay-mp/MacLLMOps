import tempfile
import unittest
import time
from pathlib import Path
from unittest.mock import patch

from pi_modal.width_campaign import (
    EPISODE_COUNT, GROUP_SIZE, TASK_COUNT, TOTAL_RESERVE_USD,
    _measurement_qualification, validate_local_preflight,
)


class WidthCampaignPreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "campaign"
        self.output.mkdir()
        self.ids = ["train-a", "train-b", "train-c", "train-d"]
        self.tasks = [{"task_id": task_id, "split": "train", "revision": {"commit": "a" * 40}}
                      for task_id in self.ids]

    def test_train_only_preflight_checks_verifiers_and_revision_pins(self):
        with patch("pi_modal.tasks.load_manifest", return_value={"frozen_hash": "x"}), \
             patch("pi_modal.tasks.get_task", side_effect=self.tasks), \
             patch("pi_modal.tasks.verify_verifier") as verify, \
             patch("pi_modal.staging.stage_snapshot") as stage:
            manifest, selected = validate_local_preflight(
                manifest_path=self.root / "manifest.json", snapshots=self.root / "snapshots",
                task_ids=self.ids, directory=self.output,
            )
        self.assertEqual(len(selected), TASK_COUNT)
        self.assertEqual(verify.call_count, TASK_COUNT)
        self.assertEqual(stage.call_count, TASK_COUNT)
        self.assertEqual(manifest["frozen_hash"], "x")

    def test_preflight_rejects_dev_or_final_task_before_cloud_work(self):
        self.tasks[2]["split"] = "dev"
        with patch("pi_modal.tasks.load_manifest", return_value={}), \
             patch("pi_modal.tasks.get_task", side_effect=self.tasks), \
             patch("pi_modal.tasks.verify_verifier") as verify:
            with self.assertRaisesRegex(ValueError, "train-split"):
                validate_local_preflight(
                    manifest_path=self.root / "manifest.json", snapshots=self.root / "snapshots",
                    task_ids=self.ids, directory=self.output,
                )
        verify.assert_not_called()

    def test_non_overlapping_resource_estimate_fits_campaign_reserve(self):
        self.assertLessEqual(TOTAL_RESERVE_USD, 15.0)
        self.assertLess(TOTAL_RESERVE_USD + EPISODE_COUNT * 0.002, 15.0)
        self.assertEqual(GROUP_SIZE, 8)

    def test_measurement_report_names_missing_or_unqualified_widths(self):
        report = _measurement_qualification({"measurements": [
            {"width": 8, "attempted": TASK_COUNT * GROUP_SIZE,
             "scheduled": TASK_COUNT * GROUP_SIZE, "completed_scheduled_episodes": True,
             "qualified": True, "infrastructure_failures": 0,
             "complete_scored_groups": TASK_COUNT,
             "episodes": [{"run_id": f"w8-{i}"} for i in range(TASK_COUNT * GROUP_SIZE)]},
            {"width": 12, "attempted": 31,
             "scheduled": TASK_COUNT * GROUP_SIZE, "completed_scheduled_episodes": False,
             "qualified": False, "infrastructure_failures": 0,
             "complete_scored_groups": TASK_COUNT},
        ]})
        self.assertFalse(report["all_widths_qualified"])
        self.assertEqual(report["unqualified_widths"], [12, 16])
        self.assertTrue(report["width_qualification"]["8"]["qualified"])

    def test_mocked_exit_one_stale_partial_receipt_cannot_be_accepted(self):
        stale = {
            "widths": [8, 12, 16], "run_id": "stale-width-run",
            "status": "running",
            "measurements": [{"width": 8, "attempted": 32, "scheduled": 32,
                              "completed_scheduled_episodes": True, "qualified": True,
                              "episodes": [{"run_id": f"stale-{i}"} for i in range(32)]}],
            "selection_status": "qualified_width_selected", "selected_width": 8,
            "coach_capacity": {"max_concurrent_coaches": 4, "calls": 0, "unavailable": 0},
            "coaching_trace": {"records": 0, "file": None,
                                "scope": "train_split_only_independently_verified_coached_repairs"},
        }
        result = _measurement_qualification(
            stale, child_exit_code=1, run_started_unix=1000, deadline_unix=2000,
        )
        self.assertFalse(result["campaign_complete"])
        self.assertFalse(result["raw_width_sweep_finalized"])
        self.assertIn("width_dispositions_not_unique_complete_ordered_8_12_16",
                      result["acceptance_errors"])
        self.assertIn("selected_width_not_qualified_complete_or_cleanly_exited",
                      result["acceptance_errors"])

    def test_clean_finalized_sweep_can_pass_with_zero_coached_trace_cases(self):
        now = time.time()
        measurements = [{
            "width": width, "attempted": TASK_COUNT * GROUP_SIZE,
            "scheduled": TASK_COUNT * GROUP_SIZE, "completed_scheduled_episodes": True,
            "qualified": True, "infrastructure_failures": 0,
            "complete_scored_groups": TASK_COUNT,
            "episodes": [{"run_id": f"w{width}-{i}", "task_id": f"task-{i % 4}",
                          "verified": False, "coach_used": False}
                         for i in range(TASK_COUNT * GROUP_SIZE)],
        } for width in (8, 12, 16)]
        report = _measurement_qualification({
            "widths": [8, 12, 16], "run_id": "fresh-width-run",
            "status": "complete", "measurements": measurements,
            "completed_widths": [8, 12, 16],
            "created_at_unix": now - 10, "completed_at_unix": now - 1,
            "selection_status": "qualified_width_selected", "selected_width": 8,
            "coach_capacity": {"max_concurrent_coaches": 4, "calls": 0, "unavailable": 0},
            "coaching_trace": {"records": 0, "file": None,
                               "scope": "train_split_only_independently_verified_coached_repairs"},
        }, child_exit_code=0, run_started_unix=now - 20, deadline_unix=now + 60)
        self.assertTrue(report["campaign_complete"], report["acceptance_errors"])
        self.assertTrue(report["coach_metadata_joined"])


if __name__ == "__main__":
    unittest.main()
