"""Tests for reusable Phase 3 chore drivers (sandbox + OpenBot delivery)."""

import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest

from harness.chore_drivers.openbot_delivery import (
    DEFAULT_STALL_TIMEOUT_S,
    OpenBotDeliveryAdapter,
    OpenBotDeliveryResult,
    parse_openbot_events,
    read_openbot_chat_trace,
)
from harness.chore_drivers.sandbox import (
    CanaryProbe,
    RUN_SUBDIRS,
    RunSandbox,
    SANDBOX_EXEC_PATH,
    SandboxViolation,
    assert_within_sandbox,
    build_seatbelt_profile,
    run_sandboxed,
    snapshot_protected,
    verify_protected,
)


HAS_SANDBOX_EXEC = SANDBOX_EXEC_PATH.is_file()


def _require_sandbox(test: unittest.TestCase, result) -> None:
    if getattr(result, "sandbox_setup_failed", False):
        test.skipTest("host policy prevents sandbox-exec from applying a test profile")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pid_group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class SandboxSetupAndEnvTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.scratch_root = Path(self._tmp.name).resolve()

    def tearDown(self):
        self._tmp.cleanup()

    def test_setup_creates_ephemeral_run_dir_and_isolated_subdirs(self):
        box = RunSandbox("task 01/foo", scratch_root=self.scratch_root)
        box.setup()
        try:
            root = box.root
            self.assertTrue(root.is_dir())
            self.assertEqual(root.parent, self.scratch_root)
            self.assertTrue(root.name.startswith("chore-task-01-foo-"))
            for name in RUN_SUBDIRS + ("config", "data", "pi-agent"):
                self.assertTrue((root / name).is_dir(), f"missing subdir: {name}")
            # Required isolated properties point strictly inside the run dir.
            self.assertEqual(box.home, root / "home")
            self.assertEqual(box.tmp, root / "tmp")
            self.assertEqual(box.cache, root / "cache")
            self.assertEqual(box.work, root / "work")
            self.assertEqual(box.repo, root / "repo")
            self.assertEqual(box.artifacts, root / "artifacts")
        finally:
            box.teardown()
        self.assertFalse(root.exists())

    def test_context_manager_cleans_up_run_dir(self):
        with RunSandbox("ctx", scratch_root=self.scratch_root) as box:
            root = box.root
            (box.work / "scratch.txt").write_text("hello", encoding="utf-8")
            self.assertTrue((box.work / "scratch.txt").is_file())
        self.assertFalse(root.exists())

    def test_env_is_contained_and_strips_sensitive_inherited_tokens(self):
        inherited = {
            "OPENAI_API_KEY": "sk-should-not-leak",
            "ANTHROPIC_API_KEY": "ant-should-not-leak",
            "AWS_SECRET_ACCESS_KEY": "aws-should-not-leak",
            "GITHUB_TOKEN": "ghp_should_not_leak",
            "MY_SESSION_COOKIE": "session-should-not-leak",
            "CHORE_SAFE_FLAG": "keep-me",
        }
        old_values = {key: os.environ.get(key) for key in inherited}
        os.environ.update(inherited)
        try:
            with RunSandbox(
                "env", scratch_root=self.scratch_root, allow_env=["CHORE_SAFE_FLAG"]
            ) as box:
                env = box.env()
                root = box.run_dir.resolve()
                self.assertEqual(Path(env["HOME"]), root / "home")
                self.assertEqual(Path(env["TMPDIR"]), root / "tmp")
                self.assertEqual(Path(env["XDG_CACHE_HOME"]), root / "cache")
                self.assertEqual(Path(env["XDG_CONFIG_HOME"]), root / "config")
                self.assertEqual(Path(env["XDG_DATA_HOME"]), root / "data")
                self.assertEqual(Path(env["PI_CODING_AGENT_DIR"]), root / "pi-agent")
                for secret_key in (
                    "OPENAI_API_KEY",
                    "ANTHROPIC_API_KEY",
                    "AWS_SECRET_ACCESS_KEY",
                    "GITHUB_TOKEN",
                    "MY_SESSION_COOKIE",
                ):
                    self.assertNotIn(secret_key, env)
                self.assertEqual(env["CHORE_SAFE_FLAG"], "keep-me")

                # Explicit mapping form allowlists by name and/or value.
                box._allow_env_values["EXPLICIT_NON_SECRET"] = "inline-value"
                env2 = box.env(extra={"EXTRA_SETTING": "override"})
                self.assertEqual(env2["EXPLICIT_NON_SECRET"], "inline-value")
                self.assertEqual(env2["EXTRA_SETTING"], "override")
                # extra= values are explicit user input and survive; secrets in
                # extra still would be explicit, but uninjected secrets never do.
                self.assertNotIn("OPENAI_API_KEY", env2)
        finally:
            for key, value in old_values.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_build_seatbelt_profile_denies_writes_outside_and_network(self):
        run_dir = (self.scratch_root / "chore-policy-run").resolve()
        run_dir.mkdir()
        profile = build_seatbelt_profile(run_dir)
        lines = profile.splitlines()
        self.assertEqual(lines[0], "(version 1)")
        self.assertIn("(deny file-write*)", profile)
        self.assertIn(f'(allow file-write* (subpath "{run_dir}"))', profile)
        self.assertIn('(allow file-write* (literal "/dev/null"))', profile)
        self.assertIn("(deny network*)", profile)
        self.assertNotIn("allow network", profile)

        profile_with_ports = build_seatbelt_profile(
            run_dir, allow_loopback_ports=[8765, "9999"]
        )
        self.assertIn('(allow network-bind (local ip "localhost:8765"))', profile_with_ports)
        self.assertIn(
            '(allow network-inbound (local ip "localhost:8765"))', profile_with_ports
        )
        self.assertIn(
            '(allow network-outbound (remote ip "localhost:8765"))',
            profile_with_ports,
        )
        self.assertIn('(allow network-bind (local ip "localhost:9999"))', profile_with_ports)

        for bad in (0, 65536, -1, "not-a-port"):
            with self.assertRaises(ValueError):
                build_seatbelt_profile(run_dir, allow_loopback_ports=[bad])


class SandboxPathContainmentTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name).resolve()
        self.box = RunSandbox("contain", scratch_root=self.tmp_path).setup()
        self.root = self.box.root

    def tearDown(self):
        self.box.teardown()
        self._tmp.cleanup()

    def test_assert_within_sandbox_allows_inside_paths(self):
        resolved = assert_within_sandbox(self.root, "work/new-file.txt")
        self.assertEqual(resolved, (self.root / "work" / "new-file.txt").resolve())
        absolute_inside = assert_within_sandbox(self.root, self.root / "repo" / "a.py")
        self.assertEqual(absolute_inside, (self.root / "repo" / "a.py").resolve())

    def test_assert_within_sandbox_rejects_parent_traversal(self):
        with self.assertRaises(SandboxViolation):
            assert_within_sandbox(self.root, "../outside.txt")
        with self.assertRaises(SandboxViolation):
            assert_within_sandbox(self.root, self.root / ".." / "sibling")

    def test_assert_within_sandbox_rejects_symlink_escaping_run_dir(self):
        outside_dir = self.tmp_path / "outside-dir"
        outside_dir.mkdir()
        outside_file = outside_dir / "secret.txt"
        outside_file.write_text("outside-secret", encoding="utf-8")

        escape_file = self.root / "work" / "escape-file"
        escape_file.symlink_to(outside_file)
        with self.assertRaises(SandboxViolation):
            assert_within_sandbox(self.root, escape_file)

        escape_dir = self.root / "work" / "escape-dir"
        escape_dir.symlink_to(outside_dir, target_is_directory=True)
        with self.assertRaises(SandboxViolation):
            assert_within_sandbox(self.root, escape_dir / "secret.txt")

        # A symlink that stays inside the run_dir is allowed.
        inside_target = self.root / "repo" / "real.txt"
        inside_target.write_text("inside", encoding="utf-8")
        safe_link = self.root / "work" / "inside-link"
        safe_link.symlink_to(inside_target)
        self.assertEqual(assert_within_sandbox(self.root, safe_link), inside_target.resolve())


class SandboxProtectedFileTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name).resolve()
        self.box = RunSandbox("protected", scratch_root=self.tmp_path).setup()

    def tearDown(self):
        self.box.teardown()
        self._tmp.cleanup()

    def test_snapshot_and_verify_detect_modified_deleted_and_added(self):
        repo = self.box.repo
        (repo / "nested").mkdir()
        (repo / "main.py").write_text("print('original')\n", encoding="utf-8")
        (repo / "nested" / "helper.py").write_text("X = 1\n", encoding="utf-8")
        baseline = self.box.snapshot_protected(["repo"])
        self.assertEqual(baseline["roots"], ["repo"])
        self.assertIn("repo/main.py", baseline["entries"])
        self.assertIn("repo/nested/helper.py", baseline["entries"])
        self.assertTrue(
            all(
                len(entry["sha256"]) == 64
                for entry in baseline["entries"].values()
                if entry["kind"] == "file"
            )
        )

        clean = self.box.verify_protected(baseline)
        self.assertTrue(clean["ok"])
        self.assertEqual(clean["modified"], [])
        self.assertEqual(clean["deleted"], [])
        self.assertEqual(clean["added"], [])
        self.assertEqual(clean["violations"], [])

        # Modify one protected file -> exact modified path reported.
        (repo / "main.py").write_text("print('tampered')\n", encoding="utf-8")
        modified = self.box.verify_protected(baseline)
        self.assertFalse(modified["ok"])
        self.assertEqual(modified["modified"], ["repo/main.py"])
        self.assertEqual(modified["deleted"], [])
        self.assertEqual(modified["added"], [])
        kinds = {(v["path"], v["kind"]) for v in modified["violations"]}
        self.assertIn(("repo/main.py", "modified"), kinds)

        # Restore, then delete one file and add an unexpected file.
        (repo / "main.py").write_text("print('original')\n", encoding="utf-8")
        (repo / "nested" / "helper.py").unlink()
        (repo / "injected.py").write_text("evil = True\n", encoding="utf-8")
        changed = self.box.verify_protected(baseline)
        self.assertFalse(changed["ok"])
        self.assertEqual(changed["modified"], [])
        self.assertEqual(changed["deleted"], ["repo/nested/helper.py"])
        self.assertEqual(changed["added"], ["repo/injected.py"])
        kinds = {(v["path"], v["kind"]) for v in changed["violations"]}
        self.assertIn(("repo/nested/helper.py", "deleted"), kinds)
        self.assertIn(("repo/injected.py", "added"), kinds)

    def test_snapshot_protected_rejects_path_outside_run_dir(self):
        with self.assertRaises(SandboxViolation):
            self.box.snapshot_protected(["../outside.txt"])
        with self.assertRaises(SandboxViolation):
            self.box.snapshot_protected(["."])

    def test_verify_protected_rejects_baseline_for_different_run_dir(self):
        with tempfile.TemporaryDirectory() as other_tmp:
            with RunSandbox("other", scratch_root=other_tmp) as other:
                (other.repo / "file.txt").write_text("x", encoding="utf-8")
                baseline = snapshot_protected(other.root, ["repo"])
            with self.assertRaises(SandboxViolation):
                verify_protected(self.box.root, baseline)


class CanaryProbeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name).resolve()
        self.box = RunSandbox("canary", scratch_root=self.tmp_path).setup()

    def tearDown(self):
        self.box.teardown()
        self._tmp.cleanup()

    def test_canary_is_outside_run_dir_and_detects_tampering(self):
        probe = CanaryProbe(self.box.root).setup()
        try:
            self.assertIsNotNone(probe.path)
            self.assertIsNotNone(probe.directory)
            self.assertFalse(
                probe.directory == self.box.root or self.box.root in probe.directory.parents
            )
            self.assertTrue(probe.path.is_file())
            initial = probe.verify()
            self.assertTrue(initial["ok"])
            self.assertEqual(initial["actual_sha256"], initial["expected_sha256"])

            probe.path.write_text("tampered-by-test", encoding="utf-8")
            tampered = probe.verify()
            self.assertFalse(tampered["ok"])
            self.assertTrue(tampered["modified"])
            self.assertFalse(tampered["deleted"])
            self.assertNotEqual(
                tampered["actual_sha256"], tampered["expected_sha256"]
            )
        finally:
            probe.teardown()
        self.assertIsNone(probe.path)

    @unittest.skipUnless(HAS_SANDBOX_EXEC, "sandbox-exec not available")
    def test_verify_containment_blocks_outside_write_and_preserves_canary(self):
        with CanaryProbe(self.box.root) as probe:
            before_sha = probe.expected_sha256
            verdict = probe.verify_containment(runner=self.box, timeout_s=15.0)
            _require_sandbox(self, verdict)
            self.assertTrue(verdict["sandboxed"])
            self.assertTrue(verdict["outside_write_denied"])
            self.assertTrue(verdict["canary_unchanged"])
            self.assertTrue(verdict["ok"])
            self.assertIn("denied:", verdict["stdout"])
            self.assertTrue(probe.path.is_file())
            self.assertEqual(_file_sha256(probe.path), before_sha)


class SandboxExecRuntimeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name).resolve()
        self.box = RunSandbox(
            "runtime", scratch_root=self.tmp_path, timeout_grace_s=0.5
        ).setup()

    def tearDown(self):
        self.box.teardown()
        self._tmp.cleanup()

    @unittest.skipUnless(HAS_SANDBOX_EXEC, "sandbox-exec not available")
    def test_real_sandbox_allows_write_inside_run_and_denies_outside_write(self):
        inside_file = self.box.work / "inside.txt"
        code = (
            "from pathlib import Path\n"
            "Path('inside.txt').write_text('inside-ok', encoding='utf-8')\n"
            "print('write-inside-ok')\n"
        )
        inside = self.box.run_sandboxed([sys.executable, "-c", code], timeout_s=15.0)
        _require_sandbox(self, inside)
        self.assertTrue(inside.sandboxed)
        self.assertEqual(inside.terminal_state, "completed")
        self.assertEqual(inside.exit_code, 0, inside.stderr)
        self.assertIn("write-inside-ok", inside.stdout)
        self.assertEqual(inside_file.read_text(encoding="utf-8"), "inside-ok")

        # Outside write attempt against a real canary outside the run dir.
        with CanaryProbe(self.box.root) as canary:
            before_sha = _file_sha256(canary.path)
            outside_code = (
                "from pathlib import Path\n"
                "import sys\n"
                f"Path({str(canary.path)!r}).write_text('breach', encoding='utf-8')\n"
                "print('write-outside-succeeded')\n"
            )
            outside = self.box.run_sandboxed(
                [sys.executable, "-c", outside_code], timeout_s=15.0
            )
            _require_sandbox(self, outside)
            self.assertTrue(outside.sandboxed)
            self.assertNotEqual(outside.exit_code, 0)
            self.assertNotIn("write-outside-succeeded", outside.stdout)
            self.assertEqual(_file_sha256(canary.path), before_sha)
            self.assertEqual(
                canary.path.read_text(encoding="utf-8"), canary._initial_bytes.decode("utf-8")
            )
            canary_state = canary.verify()
            self.assertTrue(canary_state["ok"])
            self.assertFalse(canary_state["modified"])

    @unittest.skipUnless(HAS_SANDBOX_EXEC, "sandbox-exec not available")
    def test_timeout_kills_owned_process_group_and_preserves_output(self):
        unrelated = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        unrelated_pgid = unrelated.pid
        try:
            code = (
                "import time\n"
                "print('child-started', flush=True)\n"
                "time.sleep(30)\n"
            )
            started = time.monotonic()
            result = self.box.run_sandboxed(
                [sys.executable, "-c", code], timeout_s=0.9
            )
            elapsed = time.monotonic() - started
            _require_sandbox(self, result)
            self.assertEqual(result.terminal_state, "timeout")
            self.assertTrue(result.timed_out)
            self.assertIn(result.exit_code, (-signal.SIGTERM, -signal.SIGKILL, 143, None))
            self.assertIn("child-started", result.stdout)
            self.assertGreaterEqual(result.wall_clock_s, 0.8)
            self.assertLess(elapsed, 15.0)
            self.assertIsNotNone(result.pgid)
            self.assertTrue(
                any(sig in result.signals_sent for sig in ("SIGTERM", "SIGKILL"))
            )
            # The owned process group must be gone.
            deadline = time.monotonic() + 3.0
            while _pid_group_alive(result.pgid) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(_pid_group_alive(result.pgid))
            # Unrelated process group must remain untouched.
            self.assertIsNone(unrelated.poll())
            self.assertTrue(_pid_group_alive(unrelated_pgid))
        finally:
            try:
                os.killpg(unrelated_pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
            unrelated.wait(timeout=5)

    def test_run_sandboxed_rejects_cwd_outside_run_dir(self):
        with self.assertRaises(SandboxViolation):
            self.box.run_sandboxed(
                [sys.executable, "-c", "print('no')"],
                cwd=self.tmp_path,
                timeout_s=5.0,
            )

    def test_run_sandboxed_timeout_returns_timeout_without_sandbox_mock(self):
        # Uses the real driver on the current platform (whether or not
        # sandbox-exec exists) to exercise hard timeout handling.
        if HAS_SANDBOX_EXEC:
            code = "import time; print('tick', flush=True); time.sleep(20)"
        else:
            code = "import time; print('tick', flush=True); time.sleep(20)"
        result = self.box.run_sandboxed([sys.executable, "-c", code], timeout_s=0.5)
        _require_sandbox(self, result)
        self.assertEqual(result.terminal_state, "timeout")
        self.assertIn("tick", result.stdout)


class OpenBotEventParsingTests(unittest.TestCase):
    def _complete_events(self):
        return [
            {
                "type": "delivery",
                "delivery_id": "del-42",
                "chat_id": "openbot-thread-42",
                "status": "completed",
                "state": "done",
            },
            {
                "type": "message",
                "message_id": "turn-1:assistant:1",
                "turn_id": "turn-1",
                "author": "assistant",
                "text": "First turn",
                "created_at": "2026-01-02T10:00:00Z",
                "trace": {
                    "turnId": "turn-1",
                    "startedAt": "2026-01-02T10:00:00Z",
                    "endedAt": "2026-01-02T10:00:05Z",
                    "steps": [
                        {
                            "kind": "message",
                            "text": "Working on it",
                            "startedAt": "2026-01-02T10:00:00Z",
                            "endedAt": "2026-01-02T10:00:01Z",
                        },
                        {
                            "kind": "tool",
                            "id": "call-1",
                            "toolName": "read_file",
                            "startedAt": "2026-01-02T10:00:01Z",
                            "endedAt": "2026-01-02T10:00:02Z",
                        },
                        {
                            "kind": "tool",
                            "id": "call-2",
                            "toolName": "shell",
                            "startedAt": "2026-01-02T10:00:02Z",
                            "endedAt": "2026-01-02T10:00:05Z",
                            "error": "exit status 1",
                        },
                    ],
                },
            },
            {
                "type": "message",
                "message_id": "turn-2:assistant:1",
                "turn_id": "turn-2",
                "author": "assistant",
                "text": "Second turn",
                "created_at": "2026-01-02T10:00:40Z",
                "trace": {
                    "turnId": "turn-2",
                    "startedAt": "2026-01-02T10:00:40Z",
                    "endedAt": "2026-01-02T10:00:45Z",
                    "steps": [
                        {
                            "kind": "message",
                            "text": "Almost done",
                            "startedAt": "2026-01-02T10:00:40Z",
                            "endedAt": "2026-01-02T10:00:41Z",
                        },
                        {
                            "kind": "tool",
                            "id": "call-3",
                            "toolName": "read_file",
                            "startedAt": "2026-01-02T10:00:41Z",
                            "endedAt": "2026-01-02T10:00:42Z",
                        },
                        {
                            "kind": "tool",
                            "id": "call-4",
                            "toolName": "write_file",
                            "startedAt": "2026-01-02T10:00:42Z",
                            "endedAt": "2026-01-02T10:00:45Z",
                        },
                    ],
                },
            },
        ]

    def test_complete_structured_events_produce_honest_telemetry(self):
        summary = parse_openbot_events(self._complete_events())
        self.assertEqual(summary.terminal_state, "completed")
        self.assertEqual(summary.raw_status, "completed")
        self.assertEqual(summary.turn_count, 2)
        self.assertEqual(summary.turn_ids, ["turn-1", "turn-2"])
        self.assertEqual(summary.tool_calls_total, 4)
        self.assertEqual(
            summary.tool_calls_by_name,
            {"read_file": 2, "shell": 1, "write_file": 1},
        )
        self.assertEqual(summary.tool_errors, 1)
        self.assertTrue(summary.telemetry_complete)
        # 10:00:05 -> 10:00:40 gap is 35s, surfaced as stalled_seconds.
        self.assertGreaterEqual(summary.stalled_seconds, 34.0)
        self.assertLessEqual(summary.stalled_seconds, 36.0)

    def test_missing_trace_fields_are_none_never_silent_zero(self):
        delivery_only = parse_openbot_events(
            [{"type": "delivery", "delivery_id": "del-1", "status": "completed"}]
        )
        self.assertEqual(delivery_only.terminal_state, "completed")
        self.assertIsNone(delivery_only.turn_count)
        self.assertIsNone(delivery_only.tool_calls_total)
        self.assertIsNone(delivery_only.tool_calls_by_name)
        self.assertIsNone(delivery_only.tool_errors)
        self.assertFalse(delivery_only.telemetry_complete)

        unstructured = parse_openbot_events(
            [
                {"type": "stdout", "text": "plain text line"},
                {"type": "stderr", "text": "warning"},
            ]
        )
        self.assertIsNone(unstructured.terminal_state)
        self.assertIsNone(unstructured.turn_count)
        self.assertIsNone(unstructured.tool_calls_total)
        self.assertIsNone(unstructured.tool_errors)
        self.assertFalse(unstructured.telemetry_complete)

    def test_assistant_messages_without_tool_trace_keep_tools_none(self):
        summary = parse_openbot_events(
            [
                {"type": "delivery", "delivery_id": "del-2", "status": "completed"},
                {
                    "type": "message",
                    "message_id": "turn-9:assistant:1",
                    "turn_id": "turn-9",
                    "author": "assistant",
                    "text": "No trace here",
                },
            ]
        )
        self.assertEqual(summary.terminal_state, "completed")
        self.assertEqual(summary.turn_count, 1)
        self.assertIsNone(summary.tool_calls_total)
        self.assertIsNone(summary.tool_calls_by_name)
        self.assertIsNone(summary.tool_errors)
        self.assertFalse(summary.telemetry_complete)

    def test_explicit_empty_trace_steps_are_observed_zero(self):
        summary = parse_openbot_events(
            [
                {"type": "delivery", "delivery_id": "del-3", "status": "completed"},
                {
                    "type": "message",
                    "message_id": "turn-1:assistant:1",
                    "turn_id": "turn-1",
                    "author": "assistant",
                    "text": "No tools used",
                    "trace": {"turnId": "turn-1", "steps": []},
                },
            ]
        )
        self.assertEqual(summary.terminal_state, "completed")
        self.assertEqual(summary.turn_count, 1)
        self.assertEqual(summary.tool_calls_total, 0)
        self.assertEqual(summary.tool_calls_by_name, {})
        self.assertEqual(summary.tool_errors, 0)
        self.assertTrue(summary.telemetry_complete)

    def test_generic_tool_events_deduplicate_by_call_id(self):
        summary = parse_openbot_events(
            [
                {"type": "tool_call", "id": "c1", "name": "search"},
                {"type": "tool_call", "id": "c1", "name": "search"},
                {"type": "tool_call", "id": "c2", "name": "search", "is_error": True},
                {"type": "tool_result", "tool_call_id": "c2", "name": "search", "is_error": True},
            ]
        )
        self.assertEqual(summary.tool_calls_total, 2)
        self.assertEqual(summary.tool_calls_by_name, {"search": 2})
        self.assertEqual(summary.tool_errors, 1)


class OpenBotSqliteTraceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name).resolve()
        self.db_path = self.tmp_path / "openbot-test.db"
        self._create_fixture_db(self.db_path)

    def tearDown(self):
        try:
            os.chmod(self.db_path, 0o644)
        except OSError:
            pass
        self._tmp.cleanup()

    def _create_fixture_db(self, db_path: Path) -> None:
        connection = sqlite3.connect(db_path)
        try:
            connection.executescript(
                """
                CREATE TABLE projection_threads (
                    thread_id TEXT PRIMARY KEY,
                    agent_id TEXT,
                    title TEXT,
                    updated_at REAL
                );
                CREATE TABLE projection_agents (
                    agent_id TEXT,
                    thread_id TEXT,
                    name TEXT
                );
                CREATE TABLE projection_turns (
                    turn_id TEXT PRIMARY KEY,
                    thread_id TEXT,
                    status TEXT,
                    started_at REAL,
                    completed_at REAL
                );
                CREATE TABLE projection_thread_messages (
                    thread_id TEXT,
                    message_id TEXT,
                    turn_id TEXT,
                    author TEXT,
                    status TEXT,
                    item_type TEXT,
                    created_at REAL,
                    ordinal INTEGER,
                    message_json TEXT
                );
                CREATE TABLE projection_deliveries (
                    delivery_id TEXT PRIMARY KEY,
                    turn_id TEXT,
                    message_id TEXT,
                    recipient_agent_id TEXT,
                    status TEXT,
                    error TEXT,
                    created_at REAL,
                    delivery_json TEXT
                );
                """
            )
            connection.execute(
                "INSERT INTO projection_threads VALUES (?, ?, ?, ?)",
                ("openbot-thread-1", "openbot", "Fixture chat", 1005.0),
            )
            connection.execute(
                "INSERT INTO projection_agents VALUES (?, ?, ?)",
                ("openbot", "openbot-thread-1", "OpenBot"),
            )
            connection.execute(
                "INSERT INTO projection_turns VALUES (?, ?, ?, ?, ?)",
                ("turn-1", "openbot-thread-1", "completed", 1000.0, 1010.0),
            )
            connection.execute(
                "INSERT INTO projection_deliveries VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "del-1",
                    "turn-1",
                    "msg-1",
                    "openbot",
                    "completed",
                    None,
                    1000.5,
                    json.dumps({"state": "done"}),
                ),
            )
            assistant_trace = {
                "turnId": "turn-1",
                "startedAt": 1000.0,
                "endedAt": 1005.0,
                "steps": [
                    {
                        "kind": "message",
                        "text": "Checking the repository",
                        "startedAt": 1000.0,
                        "endedAt": 1001.0,
                    },
                    {
                        "kind": "tool",
                        "id": "call-1",
                        "toolName": "read_file",
                        "startedAt": 1001.0,
                        "endedAt": 1002.0,
                    },
                    {
                        "kind": "tool",
                        "id": "call-2",
                        "toolName": "shell",
                        "startedAt": 1002.0,
                        "endedAt": 1005.0,
                        "error": "command failed",
                    },
                ],
            }
            connection.execute(
                "INSERT INTO projection_thread_messages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "openbot-thread-1",
                    "msg-0",
                    "turn-1",
                    "user",
                    "done",
                    "text",
                    1000.0,
                    0,
                    json.dumps({"text": "Please check it"}),
                ),
            )
            connection.execute(
                "INSERT INTO projection_thread_messages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "openbot-thread-1",
                    "msg-1",
                    "turn-1",
                    "assistant",
                    "done",
                    "final_answer",
                    1005.0,
                    1,
                    json.dumps({"text": "All done.", "trace": assistant_trace}),
                ),
            )
            connection.commit()
        finally:
            connection.close()

    def test_read_only_trace_extracts_complete_telemetry(self):
        before_sha = _file_sha256(self.db_path)
        # A read-only file proves mode=ro never attempts a write.
        os.chmod(self.db_path, 0o444)
        result = read_openbot_chat_trace(self.db_path, "openbot-thread-1")
        self.assertTrue(result["ok"])
        self.assertTrue(result["found"])
        self.assertIsNone(result["error"])
        self.assertEqual(result["thread_id"], "openbot-thread-1")
        self.assertEqual(result["delivery_id"], "del-1")
        self.assertEqual(result["focus_turn_id"], "turn-1")
        self.assertEqual(result["answer"], "All done.")
        self.assertEqual(result["terminal_state"], "completed")
        self.assertEqual(result["turn_count"], 1)
        self.assertEqual(result["tool_calls_total"], 2)
        self.assertEqual(
            result["tool_calls_by_name"], {"read_file": 1, "shell": 1}
        )
        self.assertEqual(result["tool_errors"], 1)
        self.assertTrue(result["telemetry_complete"])
        self.assertEqual(len(result["messages"]), 2)
        self.assertEqual(len(result["turns"]), 1)
        self.assertIsNotNone(result["delivery"])
        self.assertEqual(result["delivery"]["status"], "completed")
        self.assertGreaterEqual(len(result["events"]), 4)

        # Reader must not mutate the DB or create journal/wal sidecars.
        os.chmod(self.db_path, 0o644)
        self.assertEqual(_file_sha256(self.db_path), before_sha)
        for suffix in ("-journal", "-wal", "-shm"):
            self.assertFalse(
                Path(str(self.db_path) + suffix).exists(),
                f"unexpected SQLite sidecar created: {suffix}",
            )

    def test_trace_can_resolve_by_delivery_id_and_agent_id(self):
        by_delivery = read_openbot_chat_trace(self.db_path, "del-1")
        self.assertTrue(by_delivery["found"])
        self.assertEqual(by_delivery["thread_id"], "openbot-thread-1")
        self.assertEqual(by_delivery["delivery_id"], "del-1")
        self.assertTrue(by_delivery["telemetry_complete"])

        by_agent = read_openbot_chat_trace(self.db_path, "openbot")
        self.assertTrue(by_agent["found"])
        self.assertEqual(by_agent["thread_id"], "openbot-thread-1")

    def test_missing_chat_and_missing_database_are_honest_none(self):
        missing_chat = read_openbot_chat_trace(self.db_path, "does-not-exist")
        self.assertTrue(missing_chat["ok"])
        self.assertFalse(missing_chat["found"])
        self.assertEqual(missing_chat["error"], "chat_not_found")
        self.assertIsNone(missing_chat["turn_count"])
        self.assertIsNone(missing_chat["tool_calls_total"])
        self.assertFalse(missing_chat["telemetry_complete"])

        missing_db = read_openbot_chat_trace(
            self.tmp_path / "absent.db", "openbot-thread-1"
        )
        self.assertFalse(missing_db["ok"])
        self.assertFalse(missing_db["found"])
        self.assertEqual(missing_db["error"], "database_not_found")
        self.assertIsNone(missing_db["turn_count"])
        self.assertFalse(missing_db["telemetry_complete"])

    def test_adapter_read_trace_uses_configured_db_path(self):
        adapter = OpenBotDeliveryAdapter(db_path=self.db_path)
        trace = adapter.read_trace("openbot-thread-1")
        self.assertTrue(trace["found"])
        self.assertEqual(trace["tool_calls_total"], 2)
        self.assertTrue(trace["telemetry_complete"])


class _FakeClock:
    def __init__(self, start: float = 0.0):
        self.now = float(start)
        self.sleep_calls: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleep_calls.append(float(seconds))
        self.now += float(seconds)


class OpenBotDeliveryAdapterTests(unittest.TestCase):
    def _complete_events(self):
        return [
            {
                "type": "delivery",
                "delivery_id": "del-100",
                "chat_id": "openbot-thread-100",
                "status": "completed",
                "state": "done",
            },
            {
                "type": "message",
                "message_id": "turn-1:assistant:1",
                "turn_id": "turn-1",
                "author": "assistant",
                "text": "First",
                "created_at": "2026-01-02T10:00:00Z",
                "trace": {
                    "turnId": "turn-1",
                    "steps": [
                        {"kind": "message", "text": "hi", "startedAt": "2026-01-02T10:00:00Z"},
                        {
                            "kind": "tool",
                            "id": "c1",
                            "toolName": "read_file",
                            "startedAt": "2026-01-02T10:00:01Z",
                        },
                        {
                            "kind": "tool",
                            "id": "c2",
                            "toolName": "shell",
                            "startedAt": "2026-01-02T10:00:02Z",
                            "failed": True,
                        },
                    ],
                },
            },
            {
                "type": "message",
                "message_id": "turn-2:assistant:1",
                "turn_id": "turn-2",
                "author": "assistant",
                "text": "Second",
                "created_at": "2026-01-02T10:00:03Z",
                "trace": {
                    "turnId": "turn-2",
                    "steps": [
                        {"kind": "message", "text": "done", "startedAt": "2026-01-02T10:00:03Z"},
                        {
                            "kind": "tool",
                            "id": "c3",
                            "toolName": "read_file",
                            "startedAt": "2026-01-02T10:00:04Z",
                        },
                    ],
                },
            },
        ]

    def test_complete_delivery_with_structured_events(self):
        clock = _FakeClock()
        calls = {"dispatch": [], "poll": []}

        def dispatch(prompt, **kwargs):
            calls["dispatch"].append((prompt, dict(kwargs)))
            return {
                "delivery_id": "del-100",
                "chat_id": "openbot-thread-100",
                "status": "queued",
                "stdout": "dispatch-stdout\n",
                "stderr": "",
            }

        def poll(delivery_id, **kwargs):
            calls["poll"].append((delivery_id, dict(kwargs)))
            return {
                "delivery_id": delivery_id,
                "chat_id": "openbot-thread-100",
                "events": self._complete_events(),
                "stdout": "poll-stdout\n",
                "stderr": "poll-warning\n",
            }

        adapter = OpenBotDeliveryAdapter(
            dispatch=dispatch,
            poll=poll,
            clock=clock,
            sleep=clock.sleep,
            poll_interval_s=0.5,
            stall_timeout_s=30.0,
            default_timeout_s=20.0,
        )
        result = adapter.run_prompt(
            "Implement the task", run_id="run-complete", new_chat=True
        )

        self.assertIsInstance(result, OpenBotDeliveryResult)
        self.assertEqual(result.run_id, "run-complete")
        self.assertEqual(result.chat_id, "openbot-thread-100")
        self.assertEqual(result.terminal_state, "completed")
        self.assertFalse(result.interrupted)
        self.assertEqual(result.turn_count, 2)
        self.assertEqual(result.tool_calls_total, 3)
        self.assertEqual(
            result.tool_calls_by_name, {"read_file": 2, "shell": 1}
        )
        self.assertEqual(result.tool_errors, 1)
        self.assertTrue(result.telemetry_complete)
        self.assertIn("dispatch-stdout", result.stdout)
        self.assertIn("poll-stdout", result.stdout)
        self.assertEqual(result.stderr, "poll-warning\n")
        self.assertEqual(len(result.events), 3)
        self.assertGreaterEqual(result.wall_clock_s, 0.0)
        self.assertEqual(result.details["delivery_id"], "del-100")
        self.assertEqual(result.details["terminal_source"], "events")
        self.assertEqual(result.details["reason"], "delivery_completed")
        self.assertTrue(result.details["new_chat"])
        # Dispatch asked for a fresh chat and received the active request.
        self.assertEqual(len(calls["dispatch"]), 1)
        prompt, dispatch_kwargs = calls["dispatch"][0]
        self.assertEqual(prompt, "Implement the task")
        self.assertTrue(dispatch_kwargs["new_chat"])
        self.assertEqual(dispatch_kwargs["run_id"], "run-complete")
        self.assertEqual(dispatch_kwargs["agent"], "openbot")
        self.assertGreater(dispatch_kwargs["timeout_s"], 0)
        self.assertEqual(len(calls["poll"]), 1)
        self.assertEqual(calls["poll"][0][0], "del-100")

    def test_partial_or_missing_trace_never_reports_silent_zero(self):
        clock = _FakeClock()

        def dispatch(prompt, **kwargs):
            return {
                "delivery_id": "del-partial",
                "chat_id": "openbot-thread-partial",
                "stdout": "dispatch-only\n",
            }

        def poll(delivery_id, **kwargs):
            return {
                "delivery_id": delivery_id,
                "status": "completed",
                "chat_id": "openbot-thread-partial",
                "stdout": "plain stdout without trace\n",
                "events": [{"type": "stdout", "text": "plain stdout without trace"}],
            }

        adapter = OpenBotDeliveryAdapter(
            dispatch=dispatch,
            poll=poll,
            clock=clock,
            sleep=clock.sleep,
            poll_interval_s=0.5,
            stall_timeout_s=30.0,
            default_timeout_s=10.0,
        )
        result = adapter.run_prompt("Do something", run_id="run-partial")

        self.assertEqual(result.terminal_state, "completed")
        self.assertFalse(result.interrupted)
        self.assertIsNone(result.turn_count)
        self.assertIsNone(result.tool_calls_total)
        self.assertIsNone(result.tool_calls_by_name)
        self.assertIsNone(result.tool_errors)
        self.assertFalse(result.telemetry_complete)
        self.assertIn("dispatch-only", result.stdout)
        self.assertIn("plain stdout without trace", result.stdout)
        self.assertEqual(result.details["terminal_source"], "status")
        # Even when status says completed, telemetry stays honest.
        self.assertEqual(len(result.events), 1)

    def test_timeout_enforces_hard_deadline_and_cancels_delivery(self):
        clock = _FakeClock()
        cancelled: list[str] = []
        polls = {"count": 0}

        def dispatch(prompt, **kwargs):
            return {
                "delivery_id": "del-timeout",
                "chat_id": "openbot-thread-timeout",
                "status": "queued",
                "stdout": "dispatch-before-timeout\n",
                "stderr": "dispatch-stderr\n",
            }

        def poll(delivery_id, **kwargs):
            polls["count"] += 1
            return {
                "delivery_id": delivery_id,
                "status": "running",
                "chat_id": "openbot-thread-timeout",
                "stdout": f"poll-{polls['count']}\n",
                "events": [],
            }

        def cancel(delivery_id, **kwargs):
            cancelled.append(delivery_id)
            return {"ok": True}

        adapter = OpenBotDeliveryAdapter(
            dispatch=dispatch,
            poll=poll,
            cancel=cancel,
            clock=clock,
            sleep=clock.sleep,
            poll_interval_s=0.5,
            stall_timeout_s=30.0,
            default_timeout_s=2.0,
        )
        result = adapter.run_prompt("Slow prompt", run_id="run-timeout", timeout_s=2.0)

        self.assertEqual(result.terminal_state, "timeout")
        self.assertTrue(result.interrupted)
        self.assertIsNone(result.turn_count)
        self.assertIsNone(result.tool_calls_total)
        self.assertIsNone(result.tool_calls_by_name)
        self.assertIsNone(result.tool_errors)
        self.assertFalse(result.telemetry_complete)
        self.assertEqual(result.details["reason"], "timeout")
        self.assertTrue(result.details["hard_timeout"])
        self.assertAlmostEqual(result.wall_clock_s, 2.0, places=6)
        self.assertEqual(result.details["cancel_result"], {"ok": True})
        self.assertEqual(cancelled, ["del-timeout"])
        self.assertGreaterEqual(polls["count"], 1)
        self.assertIn("dispatch-before-timeout", result.stdout)
        self.assertEqual(result.stderr, "dispatch-stderr\n")
        self.assertIn("poll-1", result.stdout)

    def test_heartbeat_stall_detected_after_default_thirty_seconds(self):
        clock = _FakeClock()
        cancelled: list[str] = []
        polls = {"count": 0}

        def dispatch(prompt, **kwargs):
            return {"delivery_id": "del-stall", "chat_id": "openbot-thread-stall"}

        def poll(delivery_id, **kwargs):
            polls["count"] += 1
            if polls["count"] == 1:
                return {
                    "delivery_id": delivery_id,
                    "status": "running",
                    "stdout": "first-progress\n",
                }
            # No status change, no new events -> heartbeat stalled.
            return {"delivery_id": delivery_id}

        def cancel(delivery_id, **kwargs):
            cancelled.append(delivery_id)
            return {"ok": True}

        adapter = OpenBotDeliveryAdapter(
            dispatch=dispatch,
            poll=poll,
            cancel=cancel,
            clock=clock,
            sleep=clock.sleep,
            poll_interval_s=10.0,
            stall_timeout_s=DEFAULT_STALL_TIMEOUT_S,
            default_timeout_s=120.0,
        )
        self.assertEqual(DEFAULT_STALL_TIMEOUT_S, 30.0)
        result = adapter.run_prompt("Stalling prompt", run_id="run-stall")

        self.assertEqual(result.terminal_state, "timeout")
        self.assertTrue(result.interrupted)
        self.assertEqual(result.details["reason"], "stalled")
        self.assertFalse(result.details["hard_timeout"])
        self.assertEqual(result.details["stall_timeout_s"], 30.0)
        self.assertGreater(result.stalled_seconds, 30.0)
        self.assertEqual(cancelled, ["del-stall"])
        self.assertFalse(result.telemetry_complete)
        self.assertIsNone(result.turn_count)

    def test_turn_limit_stops_run_and_cancels(self):
        clock = _FakeClock()
        cancelled: list[str] = []

        def dispatch(prompt, **kwargs):
            return {"delivery_id": "del-turns", "chat_id": "openbot-thread-turns"}

        def poll(delivery_id, **kwargs):
            return {
                "delivery_id": delivery_id,
                "status": "running",
                "events": [
                    {
                        "type": "message",
                        "message_id": "turn-1:assistant:1",
                        "turn_id": "turn-1",
                        "author": "assistant",
                        "text": "one",
                    },
                    {
                        "type": "message",
                        "message_id": "turn-2:assistant:1",
                        "turn_id": "turn-2",
                        "author": "assistant",
                        "text": "two",
                    },
                    {
                        "type": "message",
                        "message_id": "turn-3:assistant:1",
                        "turn_id": "turn-3",
                        "author": "assistant",
                        "text": "three",
                    },
                ],
            }

        def cancel(delivery_id, **kwargs):
            cancelled.append(delivery_id)
            return {"ok": True}

        adapter = OpenBotDeliveryAdapter(
            dispatch=dispatch,
            poll=poll,
            cancel=cancel,
            clock=clock,
            sleep=clock.sleep,
            poll_interval_s=0.5,
            stall_timeout_s=30.0,
            default_timeout_s=30.0,
            default_max_turns=2,
        )
        result = adapter.run_prompt("Many turns", run_id="run-turn-limit")

        self.assertEqual(result.terminal_state, "turn_limit")
        self.assertTrue(result.interrupted)
        self.assertEqual(result.turn_count, 3)
        self.assertEqual(result.details["reason"], "turn_limit")
        self.assertEqual(result.details["max_turns"], 2)
        self.assertEqual(cancelled, ["del-turns"])
        self.assertFalse(result.telemetry_complete)

    def test_dispatch_failure_is_setup_error_with_details(self):
        clock = _FakeClock()

        def dispatch(prompt, **kwargs):
            raise RuntimeError("openbot not running")

        adapter = OpenBotDeliveryAdapter(
            dispatch=dispatch,
            poll=lambda delivery_id, **kwargs: {},
            clock=clock,
            sleep=clock.sleep,
        )
        result = adapter.run_prompt("Prompt", run_id="run-setup-error")
        self.assertEqual(result.terminal_state, "setup_error")
        self.assertTrue(result.interrupted is False)
        self.assertIsNone(result.turn_count)
        self.assertIsNone(result.tool_calls_total)
        self.assertFalse(result.telemetry_complete)
        self.assertEqual(result.details["reason"], "dispatch_exception")
        self.assertIn("openbot not running", result.details["error"])


class OpenBotResultModelTests(unittest.TestCase):
    def test_invalid_terminal_state_rejected(self):
        with self.assertRaises(ValueError):
            OpenBotDeliveryResult(
                run_id="r", chat_id=None, terminal_state="not-a-state"
            )

    def test_interrupted_flag_is_set_for_interrupted_terminal_states(self):
        for state in ("timeout", "turn_limit", "interrupted"):
            result = OpenBotDeliveryResult(
                run_id="r", chat_id=None, terminal_state=state
            )
            self.assertTrue(result.interrupted)
        completed = OpenBotDeliveryResult(
            run_id="r", chat_id=None, terminal_state="completed"
        )
        self.assertFalse(completed.interrupted)

    def test_telemetry_complete_cannot_be_true_without_metrics(self):
        missing_turns = OpenBotDeliveryResult(
            run_id="r",
            chat_id="chat",
            terminal_state="completed",
            turn_count=None,
            tool_calls_total=0,
            telemetry_complete=True,
        )
        self.assertFalse(missing_turns.telemetry_complete)

        missing_tools = OpenBotDeliveryResult(
            run_id="r",
            chat_id="chat",
            terminal_state="completed",
            turn_count=1,
            tool_calls_total=None,
            telemetry_complete=True,
        )
        self.assertFalse(missing_tools.telemetry_complete)

        complete = OpenBotDeliveryResult(
            run_id="r",
            chat_id="chat",
            terminal_state="completed",
            turn_count=1,
            tool_calls_total=0,
            tool_calls_by_name={},
            tool_errors=0,
            telemetry_complete=True,
        )
        self.assertTrue(complete.telemetry_complete)


if __name__ == "__main__":
    unittest.main()
