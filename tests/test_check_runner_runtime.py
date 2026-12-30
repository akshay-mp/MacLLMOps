"""Focused runtime probes for frozen verifier subprocess and stdlib access."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from harness.check_runner import run_frozen_check


def _run(tmp_path: Path, code: str, timeout: float = 10, env: dict[str, str] | None = None):
    project = tmp_path / "snapshot"
    project.mkdir()
    return run_frozen_check(
        {
            "id": "runtime-probe",
            "argv": ["python3", "{check_dir}/probe.py"],
            "files": {"probe.py": code},
            "timeout_seconds": timeout,
            "env": env or {},
        },
        project,
        tmp_path / "check-work",
    )


def _require_applied_sandbox(test: unittest.TestCase, result):
    if result.get("evidence", {}).get("sandbox_setup_failed"):
        test.skipTest("host policy prevents sandbox-exec from applying a test profile")


class FrozenCheckRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_allows_system_python_subprocess(self):
        result = _run(
            self.tmp_path,
            "import subprocess, sys\n"
            "child = subprocess.run([sys.executable, '-c', 'print(7)'], "
            "capture_output=True, text=True, check=True)\n"
            "assert child.stdout.strip() == '7', child.stderr\n"
            "print('child-ok')\n",
        )
        _require_applied_sandbox(self, result)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["stdout"].strip(), "child-ok")
        self.assertIs(result["evidence"]["sandboxed"], True)
        self.assertEqual(result["evidence"]["network"], "denied")

    def test_allows_subprocess_devnull_redirection(self):
        result = _run(
            self.tmp_path,
            "import subprocess, sys\n"
            "subprocess.run([sys.executable, '-c', 'pass'], stdout=subprocess.DEVNULL, "
            "stderr=subprocess.DEVNULL, check=True)\n"
            "print('devnull-ok')\n",
        )
        _require_applied_sandbox(self, result)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["stdout"].strip(), "devnull-ok")


    def test_allows_temporary_sqlite_database(self):
        result = _run(
            self.tmp_path,
            "import os, pathlib, sqlite3\n"
            "db = pathlib.Path(os.environ['HARNESS_CHECK_DIR']) / 'sample.sqlite3'\n"
            "with sqlite3.connect(db) as connection:\n"
            "    connection.execute('create table sample(value text)')\n"
            "    connection.execute('insert into sample values (?)', ('ok',))\n"
            "    assert connection.execute('select value from sample').fetchone() == ('ok',)\n"
            "print('sqlite-ok')\n",
        )
        _require_applied_sandbox(self, result)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["stdout"].strip(), "sqlite-ok")


    def test_denies_network_connection(self):
        result = _run(
            self.tmp_path,
            "import errno, socket\n"
            "try:\n"
            "    with socket.socket() as connection:\n"
            "        connection.settimeout(2)\n"
            "        connection.connect(('1.1.1.1', 80))\n"
            "except OSError as error:\n"
            "    assert error.errno == errno.EPERM, repr(error)\n"
            "    print('network-denied')\n"
            "else:\n"
            "    raise AssertionError('network connection unexpectedly succeeded')\n",
        )
        _require_applied_sandbox(self, result)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["stdout"].strip(), "network-denied")
        self.assertEqual(result["evidence"]["network"], "denied")

    def test_denies_write_to_unrelated_sentinel(self):
        sentinel = self.tmp_path / "outside-sentinel.txt"
        sentinel.write_text("original", encoding="utf-8")
        result = _run(
            self.tmp_path,
            "import errno, os, pathlib\n"
            "try:\n"
            "    pathlib.Path(os.environ['SENTINEL_PATH']).write_text('changed')\n"
            "except PermissionError as error:\n"
            "    assert error.errno == errno.EPERM, repr(error)\n"
            "    print('outside-write-denied')\n"
            "else:\n"
            "    raise AssertionError('outside write unexpectedly succeeded')\n",
            env={"SENTINEL_PATH": str(sentinel)},
        )
        _require_applied_sandbox(self, result)
        self.assertTrue(result["passed"], result)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "original")


    def test_profile_setup_failure_is_infrastructure_error(self):
        class SandboxDenied:
            returncode = 71
            stdout = ""
            stderr = "sandbox-exec: sandbox_apply: Operation not permitted\n"

        with patch(
            "harness.check_runner._run_owned_process_group",
            lambda *args, **kwargs: (
                SandboxDenied.returncode,
                SandboxDenied.stdout,
                SandboxDenied.stderr,
                False,
            ),
        ):
            project = self.tmp_path / "snapshot"
            project.mkdir()
            result = run_frozen_check(
                {"id": "sandbox-setup", "argv": ["python3", "-c", "pass"]},
                project,
                self.tmp_path / "check-work",
            )
        self.assertIs(result["execution_error"], True)
        self.assertIs(result["evidence"]["sandbox_setup_failed"], True)
        self.assertIs(result["evidence"]["sandboxed"], False)
        self.assertEqual(result["evidence"]["network"], "not established")

    def test_signal_termination_is_execution_error(self):
        with patch(
            "harness.check_runner._run_owned_process_group",
            return_value=(-6, "", "", False),
        ):
            project = self.tmp_path / "snapshot"
            project.mkdir()
            result = run_frozen_check(
                {"id": "signal", "argv": ["python3", "-c", "pass"]},
                project,
                self.tmp_path / "check-work",
            )
        self.assertTrue(result["execution_error"])
        self.assertEqual(result["evidence"]["signal"], 6)

    def test_check_runtime_exception_is_failure_not_infrastructure(self):
        result = _run(self.tmp_path, "raise ValueError('candidate check failed')\n")
        _require_applied_sandbox(self, result)
        self.assertFalse(result["passed"])
        self.assertFalse(result["execution_error"])
        self.assertEqual(result["exit_code"], 1)
        self.assertIn("ValueError: candidate check failed", result["stderr"])

    def test_kills_descendant_after_check_leader_exits(self):
        started = time.monotonic()
        result = _run(
            self.tmp_path,
            "import subprocess, sys\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'])\n"
            "print('parent-finished')\n",
        )
        elapsed = time.monotonic() - started
        _require_applied_sandbox(self, result)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["stdout"].strip(), "parent-finished")
        self.assertLess(elapsed, 4, f"descendant kept verifier pipes open for {elapsed:.2f}s")

    def test_timeout_kills_check_and_descendant(self):
        started = time.monotonic()
        result = _run(
            self.tmp_path,
            "import subprocess, sys, time\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'])\n"
            "time.sleep(10)\n",
            timeout=0.5,
        )
        elapsed = time.monotonic() - started
        _require_applied_sandbox(self, result)
        self.assertFalse(result["passed"])
        self.assertFalse(result["execution_error"])
        self.assertTrue(result["evidence"]["timeout"])
        self.assertLess(elapsed, 4, f"timeout cleanup took {elapsed:.2f}s")

    def test_large_stdout_and_stderr_are_drained_with_bounded_tails(self):
        result = _run(
            self.tmp_path,
            "import sys\n"
            "sys.stdout.write('O' * 250000 + 'OUT-END')\n"
            "sys.stderr.write('E' * 250000 + 'ERR-END')\n"
            "sys.stdout.flush(); sys.stderr.flush()\n",
        )
        _require_applied_sandbox(self, result)
        self.assertTrue(result["passed"], result)
        self.assertLessEqual(len(result["stdout"].encode("utf-8")), 12000)
        self.assertLessEqual(len(result["stderr"].encode("utf-8")), 12000)
        self.assertTrue(result["stdout"].endswith("OUT-END"))
        self.assertTrue(result["stderr"].endswith("ERR-END"))

