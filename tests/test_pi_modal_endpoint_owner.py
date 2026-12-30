"""Offline checks for detached Modal endpoint owner behavior."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone


MODULE_PATH = (Path(__file__).parents[1]
               / "runs/pi-modal/real-repo-calibration-01/runtime/endpoint_owner.py")
SPEC = importlib.util.spec_from_file_location("endpoint_owner", MODULE_PATH)
assert SPEC and SPEC.loader
endpoint_owner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(endpoint_owner)


class EndpointOwnerTests(unittest.TestCase):
    def test_deadline_stops_exact_app_and_waits_for_zero_tasks(self) -> None:
        now = [5.0]
        calls: list[list[str]] = []
        listings = [
            [{"app_id": "ap-calibration", "description": "pi-calibration-one",
              "state": "deployed", "tasks": "1"}],
            [{"app_id": "ap-calibration", "description": "pi-calibration-one",
              "state": "stopped", "tasks": "0", "stopped_at": "2030-01-01T00:00:00Z"}],
        ]

        def invoke(_modal_bin: str, args: list[str], _timeout: int) -> subprocess.CompletedProcess[str]:
            calls.append(list(args))
            if args[:3] == ["app", "list", "--json"]:
                rows = listings.pop(0)
                return subprocess.CompletedProcess(args, 0, json.dumps(rows), "")
            return subprocess.CompletedProcess(args, 0, "stopped", "")

        with tempfile.TemporaryDirectory() as temp:
            state = Path(temp) / "owner-state.json"
            result = endpoint_owner.watch_app(
                app_id="ap-calibration",
                app_name="pi-calibration-one",
                deadline_utc="1970-01-01T00:00:05Z",
                state_file=state,
                modal_bin="modal",
                clock=lambda: now[0],
                sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
                invoke=invoke,
            )

            self.assertEqual(result["status"], "stopped_zero_tasks")
            self.assertEqual(result["stop_requests"], 1)
            self.assertEqual(result["last_observed_tasks"], "0")
            stop_call = next(call for call in calls if call[:3] == ["app", "stop", "-y"])
            self.assertEqual(stop_call[-1], "ap-calibration")
            self.assertEqual(json.loads(state.read_text())["status"], "stopped_zero_tasks")

    def test_natural_stop_exits_without_second_stop_request(self) -> None:
        calls: list[list[str]] = []

        def invoke(_modal_bin: str, args: list[str], _timeout: int) -> subprocess.CompletedProcess[str]:
            calls.append(list(args))
            rows = [{"app_id": "ap-calibration", "description": "pi-calibration-one",
                     "state": "stopped", "tasks": "0", "stopped_at": "2030-01-01T00:00:00Z"}]
            return subprocess.CompletedProcess(args, 0, json.dumps(rows), "")

        with tempfile.TemporaryDirectory() as temp:
            result = endpoint_owner.watch_app(
                app_id="ap-calibration",
                app_name="pi-calibration-one",
                deadline_utc="2099-01-01T00:00:00Z",
                state_file=Path(temp) / "owner-state.json",
                modal_bin="modal",
                invoke=invoke,
            )

        self.assertEqual(result["status"], "stopped_zero_tasks")
        self.assertEqual(result["stop_requests"], 0)
        self.assertFalse(any(call[:3] == ["app", "stop", "-y"] for call in calls))

    def test_deadline_must_be_explicitly_utc(self) -> None:
        for invalid in ("2030-01-01T00:00:00", "2030-01-01T00:00:00+01:00"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                endpoint_owner.parse_deadline(invalid)

    def test_launch_plan_uses_one_shared_deadline_and_unique_app_identity(self) -> None:
        prepared_at = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)
        first = endpoint_owner.create_launch_plan(prepared_at)
        second = endpoint_owner.create_launch_plan(prepared_at)

        self.assertNotEqual(first["endpoint_app_name"], second["endpoint_app_name"])
        self.assertEqual(first["endpoint_deadline_utc"], "2026-11-27T13:00:00Z")
        self.assertEqual(
            first["serving_environment"]["PI_MODAL_RUN_DEADLINE_UTC"],
            first["endpoint_configuration"]["endpoint_deadline_utc"],
        )
        self.assertEqual(first["endpoint_configuration"]["model"], "qwen38-pi-baseline")
        self.assertEqual(first["endpoint_configuration"]["api_key_env"], "PI_REAL_REPO_CALIBRATION_LEASE")
        self.assertEqual(first["endpoint_only_full_duration_estimate_usd"], 3.450312)
        self.assertFalse(first["credential_material_included"])

    def test_detached_owner_has_keep_awake_assertion_and_exits_when_stopped(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fake_modal = root / "modal-fake"
            fake_modal.write_text(
                f"#!{sys.executable}\n"
                "import json, sys, time\n"
                "if sys.argv[1:] == ['app', 'list', '--json']:\n"
                "    time.sleep(0.5)\n"
                "    print(json.dumps([{'app_id': 'ap-calibration', 'state': 'stopped', "
                "'tasks': '0', 'stopped_at': '2030-01-01T00:00:00Z'}]))\n"
                "else:\n"
                "    sys.exit(0)\n",
                encoding="utf-8",
            )
            fake_modal.chmod(0o700)
            deadline = (datetime.now(timezone.utc) + timedelta(minutes=1)).isoformat()
            state_path = root / "owner-state.json"
            launched = endpoint_owner.spawn_owner(
                app_id="ap-calibration",
                app_name="pi-calibration-one",
                deadline_utc=deadline,
                state_file=state_path,
                log_file=root / "owner.log",
                modal_bin=str(fake_modal),
            )

            self.assertTrue(launched["keep_awake_assertion_verified"])
            state = None
            for _ in range(50):
                if state_path.is_file():
                    try:
                        state = json.loads(state_path.read_text(encoding="utf-8"))
                    except json.JSONDecodeError:
                        state = None
                    if state and state.get("status") == "stopped_zero_tasks":
                        break
                time.sleep(0.1)

            self.assertIsNotNone(state)
            self.assertEqual(state["status"], "stopped_zero_tasks")
            self.assertEqual(state["stop_requests"], 0)
            with self.assertRaises(ProcessLookupError):
                os.kill(launched["owner_pid"], 0)


if __name__ == "__main__":
    unittest.main()
