"""CLI guidance, matched controls, and resume persistence checks."""

from __future__ import annotations

from contextlib import contextmanager
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from harness import __main__ as cli
from harness import controller
from harness.records import read_record, write_record


class GuidanceCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.project = self.root / "project"
        self.project.mkdir()
        self.state = self.root / "state"

    def tearDown(self):
        self.temporary.cleanup()

    def test_run_parser_defaults_to_coaching_and_accepts_optional_note(self):
        parser = cli.make_parser()
        base = parser.parse_args([
            "run", "Add a safe parser", "--project", str(self.project),
            "--state-dir", str(self.state), "--run-id", "control",
        ])
        guided = parser.parse_args([
            "run", "Add a safe parser", "--project", str(self.project),
            "--state-dir", str(self.state), "--run-id", "guided",
            "--guidance", "  check null inputs explicitly  ",
        ])
        no_coach = parser.parse_args([
            "run", "Add a safe parser", "--project", str(self.project),
            "--state-dir", str(self.state), "--run-id", "matched-control",
            "--no-coach",
        ])
        self.assertTrue(base.coaching)
        self.assertIsNone(base.guidance_note)
        self.assertTrue(guided.coaching)
        self.assertEqual(guided.guidance_note, "  check null inputs explicitly  ")
        self.assertFalse(no_coach.coaching)

    def test_new_request_pins_exact_note_and_default_or_control_mode(self):
        note = "  check null inputs explicitly  "
        guided = controller.new_request(self.state, self.state / "runs" / "guided", {
            "command": "run", "goal": "Add a safe parser", "project": self.project,
            "model": "qwen", "guidance_note": note,
        })
        control = controller.new_request(self.state, self.state / "runs" / "control", {
            "command": "run", "goal": "Add a safe parser", "project": self.project,
            "model": "qwen", "coaching": False,
        })
        self.assertEqual(read_record(self.state / "runs/guided/request.json"), guided)
        self.assertEqual(guided["guidance_note"], note)
        self.assertTrue(guided["coaching"])
        self.assertIsNone(control["guidance_note"])
        self.assertFalse(control["coaching"])
        pin = read_record(self.state / "runs/guided/guidance-pin.json")
        self.assertEqual(pin["settings"], {"guidance_note": note, "coaching": True})
        self.assertEqual(pin["sha256"], controller._guidance_digest(pin["settings"]))

    def test_guidance_is_bounded_by_utf8_bytes_and_preserves_accepted_text(self):
        note = "é" * (controller.GUIDANCE_NOTE_MAX_BYTES // 2)
        self.assertEqual(controller._guidance_note(note), note)
        with self.assertRaisesRegex(ValueError, "1200 UTF-8 bytes"):
            controller._guidance_note(note + "é")
        with self.assertRaisesRegex(ValueError, "nonempty"):
            controller._guidance_note("  ")

    def test_legacy_request_keeps_coaching_disabled_and_no_guidance(self):
        self.assertEqual(
            controller._saved_guidance_settings({"goal": "legacy"}),
            (None, False),
        )

    def test_resume_fails_before_startup_if_pinned_settings_were_changed(self):
        run_dir = self.state / "runs" / "drifted"
        request = controller.new_request(self.state, run_dir, {
            "command": "run", "goal": "Add a safe parser", "project": self.project,
            "model": "qwen", "guidance_note": "Check null inputs.", "coaching": True,
        })
        request["coaching"] = False
        write_record(run_dir / "request.json", request)
        self.assertFalse(controller._resume_available(self.state, run_dir))
        with patch.object(controller, "ModelPool") as pool:
            with self.assertRaisesRegex(ValueError, "differ from the pinned settings"):
                controller.execute(self.state, "drifted", resume=True)
        pool.assert_not_called()

        downgraded_dir = self.state / "runs" / "downgraded"
        downgraded = controller.new_request(self.state, downgraded_dir, {
            "command": "run", "goal": "Add a safe parser", "project": self.project,
            "model": "qwen", "coaching": True,
        })
        downgraded.pop("guidance_settings_schema")
        write_record(downgraded_dir / "request.json", downgraded)
        with patch.object(controller, "ModelPool") as pool:
            with self.assertRaisesRegex(ValueError, "schema is missing while its pin exists"):
                controller.execute(self.state, "downgraded", resume=True)
        pool.assert_not_called()

    def test_interrupted_guidance_pin_write_leaves_run_id_retryable(self):
        run_dir = self.state / "runs" / "retryable-init"
        options = {
            "command": "run", "goal": "Add a safe parser", "project": self.project,
            "model": "qwen", "guidance_note": "Check empty input.",
        }
        with patch.object(controller, "_write_guidance_pin", side_effect=OSError("injected write failure")):
            with self.assertRaisesRegex(OSError, "injected write failure"):
                controller.new_request(self.state, run_dir, options)
        self.assertFalse(run_dir.exists())
        self.assertFalse(any(self.state.joinpath("runs").glob(".retryable-init.init-*")))

        saved = controller.new_request(self.state, run_dir, options)
        self.assertEqual(read_record(run_dir / "request.json"), saved)
        self.assertTrue((run_dir / "guidance-pin.json").is_file())

    def test_duplicate_run_id_does_not_overwrite_request_or_pin(self):
        run_dir = self.state / "runs" / "duplicate"
        options = {
            "command": "run", "goal": "Add a safe parser", "project": self.project,
            "model": "qwen", "guidance_note": "Keep the initial behavior.",
        }
        controller.new_request(self.state, run_dir, options)
        before = {
            name: (run_dir / name).read_bytes()
            for name in ("request.json", "guidance-pin.json")
        }
        options["guidance_note"] = "Replace the initial behavior."
        with self.assertRaisesRegex(ValueError, "already exists"):
            controller.new_request(self.state, run_dir, options)
        self.assertEqual(
            {name: (run_dir / name).read_bytes() for name in before}, before
        )

    def test_new_format_request_without_pin_fails_closed_after_interrupted_init(self):
        run_dir = self.state / "runs" / "interrupted-init"
        controller.new_request(self.state, run_dir, {
            "command": "run", "goal": "Add a safe parser", "project": self.project,
            "model": "qwen",
        })
        (run_dir / "guidance-pin.json").unlink()
        with patch.object(controller, "ModelPool") as pool:
            with self.assertRaisesRegex(ValueError, "missing its guidance settings pin"):
                controller.execute(self.state, "interrupted-init", resume=True)
        pool.assert_not_called()

    def test_coach_receipt_is_separate_from_critic_retry_count(self):
        run_dir = self.root / "metrics-run"
        run_dir.mkdir()
        rows = [
            {"role": "critic", "purpose": "critic", "check_id": "check-1", "attempt": 1},
            {"role": "coach", "purpose": "diagnostic-coach", "attempt": 1},
        ]
        (run_dir / "model-sessions.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        totals = controller._session_totals(run_dir, 1.0, {"metrics": {}}, model_session_offset=0)
        self.assertEqual(totals["planning_retries"], 0)
        self.assertEqual(totals["automated_coach_sessions"], 1)
        self.assertTrue(totals["automated_coach_sessions_observed"])

    def test_run_passes_pinned_settings_to_agent_bridge_and_counts_note_separately(self):
        note = "Use the public contract's boundary cases."
        captured = {}
        profile = {
            "name": "qwen", "model": "qwen", "model_id": "qwen",
            "opencode_model_id": "local/qwen", "max_slots": 1,
            "requested_slots": 1, "verified_input_budget": 2048,
        }
        measurements = {"recommended_concurrency": 1, "verified_input_budget": 2048}
        runtime = SimpleNamespace(profile={})
        server = SimpleNamespace(profile={"requested_slots": 1, "max_slots": 1,
                                          "selected_startup_slots": 1})

        class Pool:
            def __init__(self, _factory):
                pass

            @contextmanager
            def use(self, _name):
                yield profile, measurements, runtime, server

            def close(self):
                pass

        class Bridge:
            def __init__(self, _call, _directory, config):
                captured["config"] = config

        class Scheduler:
            def __init__(self, *_args, **_kwargs):
                pass

            def run(self, **kwargs):
                captured.setdefault("scheduler_runs", []).append(kwargs)
                return {"status": "completed", "metrics": {
                    "automatic_retries": 0, "human_interventions": 0,
                }}

        request = {
            "command": "run", "goal": "Add a safe parser", "project": self.project,
            "model": "qwen", "guidance_note": note, "coaching": True,
        }
        with (
            patch.object(controller, "ModelPool", Pool),
            patch.object(controller, "_model_bundle", return_value=None),
            patch.object(controller, "_pooled_call", return_value=lambda *_a, **_k: {}),
            patch.object(controller, "verify_coding_capacity", return_value={
                "effective_worker_count": 1, "highest_verified_width": 1, "widths": {},
            }),
            patch.object(controller, "AgentBridge", Bridge),
            patch.object(controller, "Scheduler", Scheduler),
            patch("harness.learning.initialize"),
            patch("harness.learning.pin_run", return_value="v0001"),
            patch("harness.learning.load_run_artifacts", return_value={}),
            patch("harness.learning.decide", return_value={"workers": 1}),
        ):
            result = controller.execute(self.state, "guided", request)
            run_dir = self.state / "runs" / "guided"
            write_record(run_dir / "checkpoint.json", {
                "metrics": {"automatic_retries": 0, "human_interventions": 0},
                "capacity_profile": {
                    "selected_concurrency": 1,
                    "verified_concurrency": 1,
                    "model_requested_slots": 1,
                    "policy_decision": {"workers": 1},
                },
            })
            resumed = controller.execute(
                self.state, "guided", resume=True,
                correction={"milestone": "parse", "note": "Retry null inputs."},
            )

        saved = read_record(self.state / "runs/guided/request.json")
        self.assertEqual(saved["guidance_note"], note)
        self.assertTrue(saved["coaching"])
        self.assertEqual(captured["config"]["guidance_note"], note)
        self.assertTrue(captured["config"]["coaching"])
        metrics = result["end_to_end_metrics"]
        self.assertEqual(metrics["operator_guidance"]["run_input_count"], 1)
        self.assertEqual(metrics["human_interventions"], 0)
        self.assertIn("counted separately", metrics["human_interventions_scope"])
        self.assertNotIn("correction", captured["scheduler_runs"][0])
        self.assertEqual(captured["scheduler_runs"][1]["correction"], {
            "milestone": "parse", "note": "Retry null inputs.",
        })
        self.assertEqual(
            resumed["end_to_end_metrics"]["operator_guidance"]["targeted_resume_input_count"],
            1,
        )
        self.assertEqual(read_record(run_dir / "request.json")["guidance_note"], note)

    def test_guided_resume_requires_pair_and_checkpoint_before_startup(self):
        output = io.StringIO()
        with patch.object(controller, "exclusive_runtime") as exclusive, redirect_stderr(output):
            code = cli.main([
                "resume", "missing", "--state-dir", str(self.state), "--milestone", "api",
            ])
        self.assertEqual(code, 1)
        self.assertIn("both --milestone and --guidance", output.getvalue())
        exclusive.assert_not_called()
        run_dir = self.state / "runs" / "legacy"
        run_dir.mkdir(parents=True)
        write_record(run_dir / "request.json", {"goal": "old", "project": str(self.project),
                                                  "model": "qwen"})
        with self.assertRaisesRegex(ValueError, "existing milestone checkpoint"):
            controller.execute(
                self.state, "legacy", resume=True,
                correction={"milestone": "api", "note": "Retry this path."},
            )


if __name__ == "__main__":
    unittest.main()
