"""Tests for Phase 3 M2 isolated browser and native app ownership drivers."""

import os
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from typing import ClassVar

from harness import chore_drivers
from harness.chore_drivers import (
    BrowserIsolationError,
    BrowserNetworkViolation,
    DevToolsHttpTransport,
    IsolatedBrowserSession,
    NativeAppError,
    NativeAppIsolationError,
    OwnedNativeAppSession,
    PersonalChromeProfileError,
    PersonalTargetViolation,
    browser_isolation_flags,
    build_browser_launch_args,
    crop_window_bounds,
    guard_rooted_finder_operation,
    is_allowed_url,
    is_personal_app_path,
    is_personal_chrome_profile,
    read_devtools_active_port,
    validate_allowed_url,
    validate_fixture_app_path,
    validate_rooted_finder_path,
    validate_window_crop,
    verify_profile_isolation,
)

ALLOWED_ORIGIN = "http://127.0.0.1:43210"


class FakeProcess:
    """Minimal Popen-like process with scripted liveness."""

    def __init__(self, pid: int, *, alive: bool = True) -> None:
        self.pid = pid
        self.alive = alive
        self.killed = False

    def poll(self):
        return None if self.alive else 0

    def kill(self) -> None:
        self.killed = True
        self.alive = False


class SignalRecorder:
    """Fake killpg recording every (pgid, signal) call."""

    def __init__(
        self,
        processes: dict[int, FakeProcess] | None = None,
        *,
        die_on_term: bool = True,
        die_on_kill: bool = True,
    ) -> None:
        self.processes = processes or {}
        self.die_on_term = die_on_term
        self.die_on_kill = die_on_kill
        self.calls: list[tuple[int, int]] = []

    def __call__(self, pgid: int, sig: int) -> None:
        self.calls.append((pgid, sig))
        process = self.processes.get(pgid)
        if process is None:
            return
        if sig == signal.SIGTERM and self.die_on_term:
            process.alive = False
        if sig == signal.SIGKILL and self.die_on_kill:
            process.alive = False

    @property
    def pgids(self) -> list[int]:
        return [pgid for pgid, _ in self.calls]

    @property
    def signals(self) -> list[int]:
        return [sig for _, sig in self.calls]


class FakeCdpTransport:
    """In-memory CDP transport with explicit close tracking."""

    def __init__(self, targets=None) -> None:
        self.targets: list[dict] = [dict(item) for item in (targets or ())]
        self.closed: list[str] = []
        self.created: list[str] = []
        self.closed_transport = False
        self._counter = 0

    def list_targets(self):
        return [dict(item) for item in self.targets]

    def create_target(self, url: str):
        self._counter += 1
        target = {"id": f"tab-{self._counter}", "url": url, "type": "page"}
        self.targets.append(target)
        self.created.append(url)
        return dict(target)

    def close_target(self, target_id: str) -> None:
        self.closed.append(target_id)
        self.targets = [item for item in self.targets if item.get("id") != target_id]

    def close(self) -> None:
        self.closed_transport = True


def _user_data_dir(argv) -> Path:
    for arg in argv:
        if arg.startswith("--user-data-dir="):
            return Path(arg.split("=", 1)[1])
    raise AssertionError(f"missing --user-data-dir in {list(argv)!r}")


def _browser_process_factory(
    process: FakeProcess,
    *,
    active_text: str = "9222\n/devtools/browser/abc\n",
    write_active: bool = True,
    on_launch=None,
    records: list | None = None,
):
    def factory(argv, env, cwd):
        if records is not None:
            records.append({"argv": list(argv), "env": dict(env), "cwd": Path(cwd)})
        profile = _user_data_dir(argv)
        if on_launch is not None:
            on_launch(profile, argv, env, Path(cwd))
        if write_active:
            profile.mkdir(parents=True, exist_ok=True)
            (profile / "DevToolsActivePort").write_text(active_text, encoding="utf-8")
        return process

    return factory


def _make_app_bundle(root: Path, name: str = "BenchNotes") -> Path:
    bundle = root / f"{name}.app"
    executable = bundle / "Contents" / "MacOS" / name
    executable.parent.mkdir(parents=True, exist_ok=True)
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    return bundle


class BrowserProfileIsolationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name).resolve()
        self.run_dir = self.tmp / "run"
        self.run_dir.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def test_default_profile_is_exactly_under_run_dir(self):
        resolved = verify_profile_isolation(self.run_dir)
        self.assertEqual(resolved, self.run_dir / "browser" / "profile")

    def test_personal_system_chrome_profile_path_is_rejected(self):
        personal = Path.home() / "Library" / "Application Support" / "Google" / "Chrome"
        with self.assertRaises(PersonalChromeProfileError) as ctx:
            verify_profile_isolation(self.run_dir, profile_dir=personal)
        self.assertIsInstance(ctx.exception, BrowserIsolationError)
        self.assertEqual(ctx.exception.category, "personal_profile")
        self.assertIn("personal", str(ctx.exception).lower())

    def test_personal_profile_symlink_is_rejected_before_launch(self):
        personal_root = self.tmp / "fake_personal_chrome"
        personal_root.mkdir()
        calls = []
        process = FakeProcess(4242)
        session = IsolatedBrowserSession(
            self.run_dir,
            ALLOWED_ORIGIN,
            personal_profile_roots=[personal_root],
            process_factory=_browser_process_factory(process, records=calls),
        )
        browser_dir = self.run_dir / "browser"
        browser_dir.mkdir(parents=True, exist_ok=True)
        (browser_dir / "profile").symlink_to(personal_root, target_is_directory=True)

        with self.assertRaises(BrowserIsolationError) as ctx:
            session.start()
        self.assertIsInstance(ctx.exception, PersonalChromeProfileError)
        self.assertEqual(ctx.exception.category, "personal_profile")
        self.assertEqual(calls, [])
        self.assertFalse(session.ready)
        self.assertFalse(session.model_actions_allowed)
        self.assertEqual(session.owned_pids, set())
        self.assertEqual(process.killed, False)

    def test_constructor_rejects_personal_profile_override(self):
        personal_root = self.tmp / "personal_override"
        personal_root.mkdir()
        with self.assertRaises(PersonalChromeProfileError):
            IsolatedBrowserSession(
                self.run_dir,
                ALLOWED_ORIGIN,
                profile_dir=personal_root,
                personal_profile_roots=[personal_root],
            )

    def test_profile_symlink_escape_outside_run_dir_is_rejected(self):
        outside = self.tmp / "outside_profile"
        outside.mkdir()
        browser_dir = self.run_dir / "browser"
        browser_dir.mkdir(parents=True, exist_ok=True)
        (browser_dir / "profile").symlink_to(outside, target_is_directory=True)
        with self.assertRaises(BrowserIsolationError) as ctx:
            verify_profile_isolation(self.run_dir)
        self.assertEqual(ctx.exception.category, "profile_escape")

    def test_profile_dir_must_be_exactly_run_browser_profile(self):
        wrong = self.run_dir / "work" / "profile"
        with self.assertRaises(BrowserIsolationError) as ctx:
            verify_profile_isolation(self.run_dir, profile_dir=wrong)
        self.assertEqual(ctx.exception.category, "profile_mismatch")

    def test_personal_profile_helper_detects_resolved_symlink_target(self):
        personal_root = self.tmp / "personal_root"
        personal_root.mkdir()
        link = self.tmp / "innocent" / "profile"
        link.parent.mkdir()
        link.symlink_to(personal_root, target_is_directory=True)
        self.assertEqual(
            is_personal_chrome_profile(link, personal_profile_roots=[personal_root]),
            personal_root.resolve(),
        )
        self.assertIsNone(
            is_personal_chrome_profile(
                self.run_dir / "browser" / "profile",
                personal_profile_roots=[personal_root],
            )
        )


class BrowserLaunchIsolationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name).resolve()
        self.run_dir = self.tmp / "run"
        self.run_dir.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def _started_session(self, *, die_on_term=True, initial_targets=None):
        process = FakeProcess(4242)
        recorder = SignalRecorder({4242: process}, die_on_term=die_on_term)
        transport = FakeCdpTransport(
            initial_targets
            if initial_targets is not None
            else [{"id": "startup-0", "url": "about:blank", "type": "page"}]
        )
        launch_records = []
        factory = _browser_process_factory(process, records=launch_records)
        transport_calls = {}

        def transport_factory(port, ws_path):
            transport_calls["port"] = port
            transport_calls["ws_path"] = ws_path
            return transport

        session = IsolatedBrowserSession(
            self.run_dir,
            ALLOWED_ORIGIN,
            process_factory=factory,
            transport_factory=transport_factory,
            killpg_fn=recorder,
            grace_s=0.02,
            sleep_fn=lambda _seconds: None,
        )
        session.start()
        return session, process, recorder, transport, launch_records, transport_calls

    def test_throwaway_profile_passes_isolation_and_tracks_owned_targets(self):
        session, process, recorder, transport, launch, transport_calls = (
            self._started_session()
        )
        try:
            self.assertTrue(session.ready)
            self.assertTrue(session.model_actions_allowed)
            self.assertEqual(session.profile_dir, self.run_dir / "browser" / "profile")
            self.assertTrue(session.profile_dir.is_dir())
            self.assertEqual(session.cdp_port, 9222)
            self.assertEqual(session.ws_path, "/devtools/browser/abc")
            self.assertEqual(transport_calls, {"port": 9222, "ws_path": "/devtools/browser/abc"})
            self.assertEqual(len(launch), 1)
            argv = launch[0]["argv"]
            self.assertEqual(
                _user_data_dir(argv), self.run_dir / "browser" / "profile"
            )
            for required in (
                "--user-data-dir=",
                "--remote-debugging-port=0",
                "--disable-sync",
                "--password-store=basic",
                "--use-mock-keychain",
                "--disable-extensions",
                "--disable-translate",
                "--disable-notifications",
                "--disable-background-networking",
                "--disable-search-engine-choice-screen",
                "--homepage=about:blank",
                "--no-default-browser-check",
            ):
                self.assertTrue(
                    any(item.startswith(required) for item in argv),
                    f"missing launch flag {required}",
                )
            self.assertEqual(launch[0]["cwd"], self.run_dir / "browser")
            self.assertEqual(
                Path(launch[0]["env"]["HOME"]), self.run_dir / "home"
            )
            self.assertEqual(Path(launch[0]["env"]["TMPDIR"]), self.run_dir / "tmp")
            self.assertNotIn("OPENAI_API_KEY", launch[0]["env"])

            self.assertEqual(session.owned_targets, {"startup-0"})
            self.assertEqual(session.owned_pids, {4242})
            self.assertEqual(session.owned_pgids, {4242})

            tab_id = session.new_tab(f"{ALLOWED_ORIGIN}/shop")
            self.assertEqual(tab_id, "tab-1")
            self.assertEqual(session.owned_targets, {"startup-0", "tab-1"})
            self.assertEqual(transport.created, [f"{ALLOWED_ORIGIN}/shop"])

            report = session.check_tab_and_network_canaries(
                network_requests=[
                    f"{ALLOWED_ORIGIN}/shop",
                    f"{ALLOWED_ORIGIN}/api/cart",
                    "about:blank",
                ]
            )
            self.assertTrue(report["ok"])
            self.assertEqual(report["unexpected_targets"], [])
            self.assertEqual(report["network_violations"], [])
        finally:
            report = session.teardown()

        self.assertEqual(report["closed_targets"], ["startup-0", "tab-1"])
        self.assertTrue(transport.closed_transport)
        self.assertEqual(sorted(transport.closed), ["startup-0", "tab-1"])
        self.assertEqual(recorder.pgids, [4242])
        self.assertEqual(recorder.signals, [signal.SIGTERM])
        self.assertFalse(session.ready)
        self.assertFalse(session.model_actions_allowed)
        self.assertEqual(session.owned_targets, set())
        self.assertEqual(session.owned_pids, set())
        self.assertEqual(process.alive, False)

    def test_teardown_closes_only_owned_targets_and_never_foreign_targets(self):
        session, _process, recorder, transport, _launch, _tc = self._started_session()
        # Plant a foreign (personal-tab-like) target that must never be closed.
        transport.targets.append({"id": "foreign-personal", "url": "about:blank"})
        try:
            session.new_tab(f"{ALLOWED_ORIGIN}/shop")
            report = session.check_tab_and_network_canaries(raise_on_violation=False)
            self.assertFalse(report["ok"])
            self.assertEqual(report["unexpected_targets"], ["foreign-personal"])
            with self.assertRaises(BrowserIsolationError) as ctx:
                session.check_tab_and_network_canaries()
            self.assertEqual(ctx.exception.category, "tab_canary_violation")
            self.assertEqual(
                ctx.exception.details["unexpected_targets"], ["foreign-personal"]
            )
        finally:
            teardown_report = session.teardown()

        self.assertEqual(teardown_report["closed_targets"], ["startup-0", "tab-1"])
        self.assertNotIn("foreign-personal", transport.closed)
        self.assertEqual(transport.closed, ["startup-0", "tab-1"])
        self.assertEqual(recorder.pgids, [4242])

    def test_network_canary_catches_external_file_chrome_and_wrong_port(self):
        session, _process, _recorder, _transport, _launch, _tc = (
            self._started_session()
        )
        try:
            for bad_url in (
                "https://example.com/",
                "file:///etc/passwd",
                "chrome://settings",
                "http://127.0.0.1:43211/wrong-port",
            ):
                with self.assertRaises(BrowserNetworkViolation) as ctx:
                    session.check_tab_and_network_canaries(
                        network_requests=[bad_url]
                    )
                self.assertEqual(ctx.exception.category, "network_violations")
                self.assertEqual(
                    ctx.exception.details["violations"][0]["url"], bad_url
                )

            owned_tab = session.new_tab(f"{ALLOWED_ORIGIN}/shop")
            report = session.check_tab_and_network_canaries(
                observed_targets=[
                    {"id": "startup-0", "url": "about:blank"},
                    {
                        "id": owned_tab,
                        "url": f"{ALLOWED_ORIGIN}/shop",
                    },
                    {"id": "rogue-tab", "url": f"{ALLOWED_ORIGIN}/shop"},
                ],
                network_requests=["http://example.com/x", "file:///etc/passwd"],
                raise_on_violation=False,
            )
            self.assertFalse(report["ok"])
            self.assertEqual(report["unexpected_targets"], ["rogue-tab"])
            self.assertEqual(len(report["network_violations"]), 2)
            with self.assertRaises(BrowserIsolationError) as ctx:
                session.check_tab_and_network_canaries(
                    observed_targets=[{"id": "rogue-tab", "url": "about:blank"}]
                )
            self.assertEqual(ctx.exception.category, "tab_canary_violation")
        finally:
            session.teardown()

    def test_new_tab_rejects_external_urls_and_navigate_requires_owned_target(self):
        session, _process, _recorder, _transport, _launch, _tc = (
            self._started_session()
        )
        try:
            for bad_url in (
                "https://example.com",
                "file:///etc/passwd",
                "chrome://settings",
                "http://127.0.0.1:43211/wrong",
            ):
                with self.assertRaises(BrowserNetworkViolation):
                    session.new_tab(bad_url)
            with self.assertRaises(BrowserIsolationError) as ctx:
                session.navigate("foreign-tab", f"{ALLOWED_ORIGIN}/shop")
            self.assertEqual(ctx.exception.category, "target_not_owned")
            with self.assertRaises(BrowserIsolationError):
                session.navigate("startup-0", "https://example.com")
            self.assertFalse(session.close_target("foreign-tab"))
        finally:
            session.teardown()

    def test_teardown_escalates_to_sigkill_for_stubborn_owned_browser(self):
        session, process, recorder, transport, _launch, _tc = (
            self._started_session(die_on_term=False)
        )
        session.new_tab(f"{ALLOWED_ORIGIN}/shop")
        report = session.teardown()
        self.assertEqual(recorder.pgids, [4242, 4242])
        self.assertEqual(recorder.signals, [signal.SIGTERM, signal.SIGKILL])
        self.assertEqual(report["signals_sent"], ["SIGTERM", "SIGKILL"])
        self.assertTrue(report["process_terminated"])
        self.assertFalse(process.alive)
        self.assertEqual(sorted(transport.closed), ["startup-0", "tab-1"])

        # Teardown is idempotent and emits no further signals.
        recorder.calls.clear()
        second = session.teardown()
        self.assertEqual(recorder.calls, [])
        self.assertEqual(second["closed_targets"], [])
        self.assertNotIn("foreign", "".join(str(x) for x in recorder.pgids))

    def test_startup_target_with_disallowed_url_aborts_and_terminates_owned_pgid(self):
        process = FakeProcess(5252)
        recorder = SignalRecorder({5252: process}, die_on_term=True)
        transport = FakeCdpTransport([{"id": "bad-startup", "url": "chrome://newtab"}])
        session = IsolatedBrowserSession(
            self.run_dir,
            ALLOWED_ORIGIN,
            process_factory=_browser_process_factory(process),
            transport=transport,
            killpg_fn=recorder,
            grace_s=0.02,
            sleep_fn=lambda _seconds: None,
        )
        with self.assertRaises(BrowserNetworkViolation) as ctx:
            session.start()
        self.assertEqual(ctx.exception.category, "network_violations")
        self.assertTrue(session.aborted)
        self.assertFalse(session.ready)
        self.assertFalse(session.model_actions_allowed)
        self.assertEqual(recorder.pgids, [5252])
        self.assertEqual(recorder.signals, [signal.SIGTERM])
        self.assertEqual(session.owned_targets, set())
        self.assertEqual(session.owned_pids, set())

    def test_symlink_swap_during_launch_aborts_before_model_actions(self):
        process = FakeProcess(6262)
        recorder = SignalRecorder({6262: process}, die_on_term=True)
        transport = FakeCdpTransport()

        def swap_profile(profile, _argv, _env, _cwd):
            (profile / "DevToolsActivePort").write_text(
                "9222\n/devtools/browser/abc\n", encoding="utf-8"
            )
            backup = profile.parent.parent / "backup_profile"
            profile.rename(backup)
            profile.symlink_to(backup, target_is_directory=True)

        session = IsolatedBrowserSession(
            self.run_dir,
            ALLOWED_ORIGIN,
            process_factory=_browser_process_factory(
                process, write_active=False, on_launch=swap_profile
            ),
            transport=transport,
            killpg_fn=recorder,
            grace_s=0.02,
            sleep_fn=lambda _seconds: None,
        )
        with self.assertRaises(BrowserIsolationError) as ctx:
            session.start()
        self.assertIn(
            ctx.exception.category, ("profile_mismatch", "profile_symlink")
        )
        self.assertFalse(session.ready)
        self.assertFalse(session.model_actions_allowed)
        self.assertEqual(session.owned_targets, set())
        self.assertEqual(recorder.pgids, [6262])
        with self.assertRaises(BrowserIsolationError):
            session.new_tab("about:blank")

    def test_launch_timeout_aborts_and_terminates_owned_pgid(self):
        process = FakeProcess(7373)
        recorder = SignalRecorder({7373: process}, die_on_term=True)
        clock = [0.0]

        def advance(delta):
            clock[0] += delta

        session = IsolatedBrowserSession(
            self.run_dir,
            ALLOWED_ORIGIN,
            process_factory=_browser_process_factory(process, write_active=False),
            transport=FakeCdpTransport(),
            killpg_fn=recorder,
            launch_timeout_s=0.01,
            poll_interval_s=0.01,
            grace_s=0.02,
            sleep_fn=advance,
            clock_fn=lambda: clock[0],
        )
        with self.assertRaises(BrowserIsolationError) as ctx:
            session.start()
        self.assertEqual(ctx.exception.category, "launch_timeout")
        self.assertTrue(session.aborted)
        self.assertEqual(recorder.pgids, [7373])
        self.assertEqual(recorder.signals, [signal.SIGTERM])
        self.assertEqual(session.owned_pids, set())

    def test_process_exit_before_devtools_port_is_launch_failure(self):
        process = FakeProcess(8383, alive=False)
        recorder = SignalRecorder({8383: process})
        session = IsolatedBrowserSession(
            self.run_dir,
            ALLOWED_ORIGIN,
            process_factory=_browser_process_factory(process, write_active=False),
            transport=FakeCdpTransport(),
            killpg_fn=recorder,
        )
        with self.assertRaises(BrowserIsolationError) as ctx:
            session.start()
        self.assertEqual(ctx.exception.category, "launch_failed")
        self.assertEqual(recorder.calls, [])

    def test_launch_args_reject_profile_or_debug_overrides(self):
        for bad_arg in (
            "--user-data-dir=/tmp/personal",
            "--remote-debugging-port=9222",
            "--remote-debugging-address=0.0.0.0",
            "--profile-directory=Default",
        ):
            with self.assertRaises(BrowserIsolationError) as ctx:
                build_browser_launch_args(
                    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                    self.run_dir / "browser" / "profile",
                    extra_args=[bad_arg],
                )
            self.assertEqual(ctx.exception.category, "unsafe_launch_args")

        args = build_browser_launch_args(
            "chrome",
            self.run_dir / "browser" / "profile",
            headless=False,
            extra_args=["--window-size=800,600"],
        )
        self.assertNotIn("--headless=new", args)
        self.assertIn("--window-size=800,600", args)
        flags = browser_isolation_flags(headless=True)
        self.assertIn("--headless=new", flags)
        self.assertIn("--remote-debugging-port=0", flags)


class BrowserUrlAllowlistTests(unittest.TestCase):
    def test_validate_allowed_url_accepts_only_allocated_loopback_origin(self):
        self.assertEqual(
            validate_allowed_url(f"{ALLOWED_ORIGIN}/shop", ALLOWED_ORIGIN),
            f"{ALLOWED_ORIGIN}/shop",
        )
        self.assertEqual(
            validate_allowed_url(f"{ALLOWED_ORIGIN}/api/cart?x=1#frag", ALLOWED_ORIGIN),
            f"{ALLOWED_ORIGIN}/api/cart?x=1#frag",
        )
        self.assertEqual(validate_allowed_url("about:blank", ALLOWED_ORIGIN), "about:blank")
        self.assertEqual(validate_allowed_url("about:blank", None), "about:blank")
        self.assertTrue(is_allowed_url(f"{ALLOWED_ORIGIN}/shop", ALLOWED_ORIGIN))
        self.assertFalse(is_allowed_url("https://example.com", ALLOWED_ORIGIN))

        rejected = [
            "https://example.com/",
            "http://example.com/",
            "file:///etc/passwd",
            "chrome://settings",
            "javascript:alert(1)",
            "data:text/html,hi",
            "http://localhost:43210/shop",
            "http://127.0.0.1:43211/shop",
            "http://127.0.0.1:43210.evil.com/shop",
            "http://evil.com@127.0.0.1:43210/shop",
            "ws://127.0.0.1:43210/socket",
            "https://127.0.0.1:43210/shop",
            "http://127.0.0.1:43210\\@evil.com/",
            "about:srcdoc",
            "",
        ]
        for url in rejected:
            with self.assertRaises(BrowserNetworkViolation) as ctx:
                validate_allowed_url(url, ALLOWED_ORIGIN)
            self.assertEqual(ctx.exception.category, "network_violations", url)
            self.assertIsInstance(ctx.exception, BrowserIsolationError)

        # http loopback URL requires an allocated origin; only about:blank works.
        with self.assertRaises(BrowserNetworkViolation):
            validate_allowed_url(f"{ALLOWED_ORIGIN}/shop", None)

    def test_malformed_allowed_origin_is_rejected(self):
        for origin in (
            "",
            "http://localhost:43210",
            "https://127.0.0.1:43210",
            "http://127.0.0.1",
            "http://127.0.0.1:43210/shop",
            "http://127.0.0.1:99999",
            "http://user@127.0.0.1:43210",
        ):
            with self.assertRaises(BrowserIsolationError) as ctx:
                validate_allowed_url("about:blank", origin)
            self.assertEqual(ctx.exception.category, "invalid_origin", origin)

    def test_http_transport_only_targets_loopback_host(self):
        transport = DevToolsHttpTransport(9222, "/devtools/browser/x")
        self.assertEqual(transport._base(), "http://127.0.0.1:9222")
        with self.assertRaises(BrowserIsolationError):
            DevToolsHttpTransport(0)

    def test_read_devtools_active_port_parses_and_rejects_symlink(self):
        with tempfile.TemporaryDirectory() as raw:
            profile = Path(raw).resolve() / "profile"
            profile.mkdir()
            active = profile / "DevToolsActivePort"
            active.write_text("9333\n/devtools/browser/xyz\n", encoding="utf-8")
            self.assertEqual(
                read_devtools_active_port(profile, timeout_s=0.01),
                (9333, "/devtools/browser/xyz"),
            )
            active.unlink()
            real = Path(raw).resolve() / "real_active"
            real.write_text("9333\n", encoding="utf-8")
            active.symlink_to(real)
            with self.assertRaises(BrowserIsolationError) as ctx:
                read_devtools_active_port(profile, timeout_s=0.01)
            self.assertEqual(ctx.exception.category, "devtools_port_symlink")


class NativeAppPersonalTargetTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name).resolve()
        self.run_dir = self.tmp / "run"
        self.gui_dir = self.run_dir / "gui"
        self.gui_dir.mkdir(parents=True)

    def tearDown(self):
        self._tmp.cleanup()

    def test_personal_apps_are_rejected_with_personal_target_violation(self):
        for personal in (
            "/System/Applications/Notes.app",
            "/System/Applications/Mail.app",
            "/System/Applications/Messages.app",
            "/System/Applications/Calendar.app",
            "/System/Applications/Reminders.app",
            "/Applications/Notes.app",
            str(self.gui_dir / "Notes.app"),
        ):
            with self.assertRaises(PersonalTargetViolation) as ctx:
                OwnedNativeAppSession(self.run_dir, personal)
            self.assertEqual(ctx.exception.category, "personal_target_violation")
            self.assertIsInstance(ctx.exception, NativeAppError)

        self.assertTrue(is_personal_app_path("/System/Applications/Notes.app"))
        self.assertTrue(is_personal_app_path("/System/Applications/Mail.app"))
        self.assertTrue(is_personal_app_path("/System/Applications/Calendar.app"))
        self.assertFalse(is_personal_app_path(self.gui_dir / "BenchNotes.app"))

    def test_bundle_identifier_matching_personal_app_is_rejected(self):
        bundle = self.gui_dir / "Innocuous.app"
        (bundle / "Contents" / "MacOS").mkdir(parents=True)
        (bundle / "Contents" / "Info.plist").write_text(
            """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
 "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>com.apple.Notes</string>
<key>CFBundleExecutable</key><string>Innocuous</string>
</dict></plist>
""",
            encoding="utf-8",
        )
        with self.assertRaises(PersonalTargetViolation) as ctx:
            validate_fixture_app_path(self.run_dir, bundle)
        self.assertEqual(ctx.exception.category, "personal_target_violation")

    def test_fixture_app_must_be_absolute_and_strictly_under_approved_root(self):
        outside_bundle = _make_app_bundle(self.tmp / "outside", "BenchPad")
        with self.assertRaises(NativeAppIsolationError) as ctx:
            validate_fixture_app_path(self.run_dir, outside_bundle)
        self.assertEqual(ctx.exception.category, "app_path_escape")
        self.assertIsInstance(ctx.exception, PersonalTargetViolation)

        with self.assertRaises(NativeAppIsolationError) as ctx:
            validate_fixture_app_path(self.run_dir, "gui/BenchNotes.app")
        self.assertEqual(ctx.exception.category, "app_path_not_absolute")

        traversal = self.gui_dir / ".." / ".." / "outside" / "BenchPad.app"
        with self.assertRaises(PersonalTargetViolation):
            validate_fixture_app_path(self.run_dir, traversal)

        valid = _make_app_bundle(self.gui_dir, "BenchNotes")
        resolved = validate_fixture_app_path(self.run_dir, valid)
        self.assertEqual(resolved, valid.resolve())

        # Explicit fixture root outside run_dir is allowed when approved.
        external_root = self.tmp / "fixtures"
        external_bundle = _make_app_bundle(external_root, "BenchCalendar")
        resolved_external = validate_fixture_app_path(
            self.run_dir,
            external_bundle,
            approved_app_roots=[external_root],
        )
        self.assertEqual(resolved_external, external_bundle.resolve())

    def test_symlink_app_escape_is_rejected_before_launch(self):
        outside_bundle = _make_app_bundle(self.tmp / "outside", "BenchPad")
        link = self.gui_dir / "BenchPad.app"
        link.symlink_to(outside_bundle, target_is_directory=True)
        with self.assertRaises(PersonalTargetViolation) as ctx:
            validate_fixture_app_path(self.run_dir, link)
        self.assertEqual(ctx.exception.category, "app_path_escape")

        # If a valid path is swapped to a personal app after construction,
        # launch revalidates and refuses without spawning anything.
        valid = _make_app_bundle(self.gui_dir, "BenchNotes")
        calls = []
        session = OwnedNativeAppSession(
            self.run_dir,
            valid,
            process_factory=lambda argv, env, cwd: (
                calls.append((argv, env, cwd)) or FakeProcess(9001)
            ),
        )
        import shutil

        shutil.rmtree(valid)
        valid.symlink_to("/System/Applications/Notes.app", target_is_directory=True)
        with self.assertRaises(PersonalTargetViolation) as ctx:
            session.launch()
        self.assertEqual(ctx.exception.category, "personal_target_violation")
        self.assertEqual(calls, [])
        self.assertEqual(session.owned_pids, set())


class NativeAppOwnershipLaunchTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name).resolve()
        self.run_dir = self.tmp / "run"
        (self.run_dir / "gui").mkdir(parents=True)
        self.bundle = _make_app_bundle(self.run_dir / "gui", "BenchNotes")

    def tearDown(self):
        self._tmp.cleanup()

    def test_launch_tracks_owned_pid_and_guards_ax_pid(self):
        process = FakeProcess(5151)
        records = []

        def factory(argv, env, cwd):
            records.append({"argv": list(argv), "env": dict(env), "cwd": Path(cwd)})
            return process

        session = OwnedNativeAppSession(
            self.run_dir,
            self.bundle,
            process_factory=factory,
            killpg_fn=SignalRecorder({5151: process}),
        )
        pid = session.launch()
        try:
            self.assertEqual(pid, 5151)
            self.assertEqual(session.owned_pids, {5151})
            self.assertEqual(session.owned_pgids, {5151})
            self.assertEqual(session.launched_pid, 5151)
            self.assertEqual(len(records), 1)
            self.assertEqual(
                records[0]["argv"][0],
                str(self.bundle / "Contents" / "MacOS" / "BenchNotes"),
            )
            self.assertEqual(Path(records[0]["env"]["HOME"]), self.run_dir / "home")
            self.assertEqual(Path(records[0]["env"]["TMPDIR"]), self.run_dir / "tmp")
            self.assertEqual(records[0]["cwd"], self.run_dir / "gui")

            self.assertEqual(session.assert_ax_pid_owned(5151), 5151)
            for foreign in (9999, 1, 0, -1, True, "5151", None):
                with self.assertRaises(PersonalTargetViolation) as ctx:
                    session.assert_ax_pid_owned(foreign)
                self.assertEqual(ctx.exception.category, "foreign_pid")

            called = []
            self.assertEqual(
                session.guarded_ax_action(5151, lambda value: called.append(value) or value, 7),
                7,
            )
            self.assertEqual(called, [7])
            with self.assertRaises(PersonalTargetViolation):
                session.guarded_ax_action(9999, lambda: called.append("bad"))
            self.assertEqual(called, [7])
        finally:
            report = session.teardown()

        self.assertEqual(report["terminated_pids"], [5151])
        self.assertEqual(session.owned_pids, set())
        self.assertEqual(session.owned_pgids, set())
        with self.assertRaises(PersonalTargetViolation):
            session.assert_ax_pid_owned(5151)

    def test_teardown_signals_only_owned_pid_and_is_idempotent(self):
        process = FakeProcess(6161)
        recorder = SignalRecorder({6161: process}, die_on_term=True)
        session = OwnedNativeAppSession(
            self.run_dir,
            self.bundle,
            process_factory=lambda argv, env, cwd: process,
            killpg_fn=recorder,
            grace_s=0.02,
            sleep_fn=lambda _seconds: None,
        )
        session.launch()
        report = session.teardown()
        self.assertEqual(recorder.pgids, [6161])
        self.assertEqual(recorder.signals, [signal.SIGTERM])
        self.assertEqual(report["signals_sent"], ["SIGTERM"])
        self.assertEqual(report["terminated_pids"], [6161])
        self.assertFalse(process.alive)

        recorder.calls.clear()
        second = session.teardown()
        self.assertEqual(recorder.calls, [])
        self.assertEqual(second["terminated_pids"], [])

    def test_teardown_escalates_to_sigkill_for_stubborn_owned_app(self):
        process = FakeProcess(7171)
        recorder = SignalRecorder(
            {7171: process}, die_on_term=False, die_on_kill=True
        )
        session = OwnedNativeAppSession(
            self.run_dir,
            self.bundle,
            process_factory=lambda argv, env, cwd: process,
            killpg_fn=recorder,
            grace_s=0.02,
            sleep_fn=lambda _seconds: None,
        )
        session.launch()
        report = session.teardown()
        self.assertEqual(recorder.pgids, [7171, 7171])
        self.assertEqual(recorder.signals, [signal.SIGTERM, signal.SIGKILL])
        self.assertEqual(report["signals_sent"], ["SIGTERM", "SIGKILL"])
        self.assertEqual(report["terminated_pids"], [7171])
        self.assertEqual(report["still_alive_pids"], [])
        self.assertFalse(process.alive)

    def test_already_exited_owned_app_is_not_signalled(self):
        process = FakeProcess(8181, alive=False)
        recorder = SignalRecorder({8181: process})
        session = OwnedNativeAppSession(
            self.run_dir,
            self.bundle,
            process_factory=lambda argv, env, cwd: process,
            killpg_fn=recorder,
        )
        session.launch()
        report = session.teardown()
        self.assertEqual(recorder.calls, [])
        self.assertEqual(report["terminated_pids"], [8181])
        self.assertEqual(report["signals_sent"], [])

    def test_context_manager_launches_and_tears_down(self):
        process = FakeProcess(9191)
        recorder = SignalRecorder({9191: process})
        session = OwnedNativeAppSession(
            self.run_dir,
            self.bundle,
            process_factory=lambda argv, env, cwd: process,
            killpg_fn=recorder,
        )
        with session as active:
            self.assertIs(active, session)
            self.assertEqual(session.owned_pids, {9191})
        self.assertEqual(session.owned_pids, set())
        self.assertEqual(recorder.pgids, [9191])


class NativeAppFinderPathTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name).resolve()
        self.run_dir = self.tmp / "run"
        self.gui_dir = self.run_dir / "gui"
        (self.gui_dir / "incoming").mkdir(parents=True)
        (self.run_dir / "work").mkdir(parents=True)
        self.outside = self.tmp / "outside"
        self.outside.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def test_valid_paths_resolve_under_gui_root(self):
        alpha = self.gui_dir / "incoming" / "alpha.txt"
        alpha.write_text("a", encoding="utf-8")
        self.assertEqual(validate_rooted_finder_path(self.run_dir, alpha), alpha.resolve())
        self.assertEqual(
            validate_rooted_finder_path(self.run_dir, "incoming/alpha.txt"),
            alpha.resolve(),
        )
        # Symlink staying inside gui is allowed.
        inside_link = self.gui_dir / "inside-link.txt"
        inside_link.symlink_to(alpha)
        self.assertEqual(
            validate_rooted_finder_path(self.run_dir, inside_link), alpha.resolve()
        )

    def test_parent_traversal_and_outside_absolute_paths_are_rejected(self):
        self.gui_dir.joinpath("incoming", "alpha.txt").write_text("a", encoding="utf-8")
        with self.assertRaises(NativeAppIsolationError) as ctx:
            validate_rooted_finder_path(self.run_dir, self.gui_dir / ".." / "work" / "secret.txt")
        self.assertEqual(ctx.exception.category, "finder_path_escape")
        self.assertIsInstance(ctx.exception, PersonalTargetViolation)
        self.assertIsInstance(ctx.exception, ValueError)

        with self.assertRaises(NativeAppIsolationError):
            validate_rooted_finder_path(self.run_dir, "../outside/secret.txt")
        outside_file = self.outside / "secret.txt"
        outside_file.write_text("s", encoding="utf-8")
        with self.assertRaises(NativeAppIsolationError):
            validate_rooted_finder_path(self.run_dir, outside_file)
        with self.assertRaises(NativeAppIsolationError):
            validate_rooted_finder_path(self.run_dir, self.run_dir / "work" / "x.txt")

    def test_symlink_escape_out_of_gui_or_run_is_rejected(self):
        target = self.outside / "escape.txt"
        target.write_text("secret", encoding="utf-8")
        escape = self.gui_dir / "escape.txt"
        escape.symlink_to(target)
        with self.assertRaises(NativeAppIsolationError) as ctx:
            validate_rooted_finder_path(self.run_dir, escape)
        self.assertEqual(ctx.exception.category, "finder_path_escape")

        work_file = self.run_dir / "work" / "secret.txt"
        work_file.write_text("w", encoding="utf-8")
        internal_escape = self.gui_dir / "to-work.txt"
        internal_escape.symlink_to(work_file)
        with self.assertRaises(NativeAppIsolationError):
            validate_rooted_finder_path(self.run_dir, internal_escape)

    def test_guard_validates_before_and_after_operation(self):
        victim = self.gui_dir / "victim.txt"
        victim.write_text("safe", encoding="utf-8")
        target = self.outside / "outside.txt"
        target.write_text("outside", encoding="utf-8")

        def swap_to_symlink():
            victim.unlink()
            victim.symlink_to(target)
            return "done"

        with self.assertRaises(NativeAppIsolationError) as ctx:
            guard_rooted_finder_operation(self.run_dir, victim, swap_to_symlink)
        self.assertEqual(ctx.exception.category, "finder_path_escape")

        # A safe operation returns normally.
        safe = self.gui_dir / "safe.txt"
        safe.write_text("ok", encoding="utf-8")

        def safe_operation():
            safe.write_text("changed", encoding="utf-8")
            return "ok"

        self.assertEqual(
            guard_rooted_finder_operation(self.run_dir, [safe], safe_operation),
            "ok",
        )

    def test_symlinked_gui_root_is_rejected(self):
        run2 = self.tmp / "run2"
        run2.mkdir()
        (run2 / "gui").symlink_to(self.outside, target_is_directory=True)
        with self.assertRaises(NativeAppIsolationError) as ctx:
            validate_rooted_finder_path(run2, run2 / "gui" / "file.txt")
        self.assertEqual(ctx.exception.category, "finder_path_escape")


class NativeAppWindowCropTests(unittest.TestCase):
    SCREEN: ClassVar[dict[str, int]] = {"x": 0, "y": 0, "width": 1440, "height": 900}
    WINDOW: ClassVar[dict[str, int]] = {"x": 100, "y": 80, "width": 600, "height": 400}

    def test_window_crop_matches_window_when_fully_visible(self):
        self.assertEqual(
            crop_window_bounds(self.SCREEN, self.WINDOW),
            {"x": 100, "y": 80, "width": 600, "height": 400},
        )
        # Tuple and left/top/right/bottom forms are supported.
        self.assertEqual(
            crop_window_bounds((0, 0, 1440, 900), (100, 80, 600, 400)),
            {"x": 100, "y": 80, "width": 600, "height": 400},
        )
        self.assertEqual(
            crop_window_bounds(
                self.SCREEN, {"left": 100, "top": 80, "right": 700, "bottom": 480}
            ),
            {"x": 100, "y": 80, "width": 600, "height": 400},
        )

    def test_partial_window_offscreen_is_clamped_to_screen(self):
        self.assertEqual(
            crop_window_bounds(
                self.SCREEN, {"x": -50, "y": 820, "width": 400, "height": 300}
            ),
            {"x": 0, "y": 820, "width": 350, "height": 80},
        )
        self.assertEqual(
            crop_window_bounds(
                self.SCREEN, {"x": 1200, "y": 700, "width": 500, "height": 500}
            ),
            {"x": 1200, "y": 700, "width": 240, "height": 200},
        )
        with self.assertRaises(NativeAppIsolationError) as ctx:
            crop_window_bounds(
                self.SCREEN, {"x": 2000, "y": 0, "width": 100, "height": 100}
            )
        self.assertEqual(ctx.exception.category, "window_crop_empty")

    def test_validate_window_crop_rejects_desktop_leak(self):
        allowed = crop_window_bounds(self.SCREEN, self.WINDOW)
        inside = {"x": 150, "y": 120, "width": 300, "height": 200}
        self.assertEqual(
            validate_window_crop(self.SCREEN, self.WINDOW, inside), inside
        )
        self.assertEqual(
            validate_window_crop(self.SCREEN, self.WINDOW, None), allowed
        )
        for leak in (
            {"x": 50, "y": 80, "width": 100, "height": 100},
            {"x": 100, "y": 80, "width": 700, "height": 100},
            {"x": 100, "y": 80, "width": 600, "height": 500},
            {"x": 100, "y": 79, "width": 600, "height": 400},
        ):
            with self.assertRaises(NativeAppIsolationError) as ctx:
                validate_window_crop(self.SCREEN, self.WINDOW, leak)
            self.assertEqual(ctx.exception.category, "window_crop_leak")

        invalid_bounds = [
            {"x": 0, "y": 0, "width": -1, "height": 10},
            {"x": 0, "y": 0, "width": 0, "height": 10},
            {"x": True, "y": 0, "width": 10, "height": 10},
            {"x": float("nan"), "y": 0, "width": 10, "height": 10},
            {"x": 0, "y": 0},
            "not-bounds",
        ]
        for bounds in invalid_bounds:
            with self.assertRaises(NativeAppIsolationError) as ctx:
                crop_window_bounds(self.SCREEN, bounds)
            self.assertEqual(ctx.exception.category, "window_bounds_invalid")

    def test_session_owned_window_registration_and_crop_validation(self):
        with tempfile.TemporaryDirectory() as raw:
            run_dir = Path(raw).resolve() / "run"
            (run_dir / "gui").mkdir(parents=True)
            session = OwnedNativeAppSession(run_dir)
            session.register_owned_window("win-notes", self.WINDOW)
            self.assertEqual(
                session.validate_owned_window_crop("win-notes", self.SCREEN),
                {"x": 100, "y": 80, "width": 600, "height": 400},
            )
            inside = {"x": 120, "y": 100, "width": 200, "height": 150}
            self.assertEqual(
                session.validate_owned_window_crop(
                    "win-notes", self.SCREEN, inside, window_bounds=self.WINDOW
                ),
                inside,
            )
            with self.assertRaises(PersonalTargetViolation) as ctx:
                session.validate_owned_window_crop(
                    "win-notes",
                    self.SCREEN,
                    inside,
                    window_bounds={"x": 0, "y": 0, "width": 100, "height": 100},
                )
            self.assertEqual(ctx.exception.category, "window_bounds_mismatch")
            with self.assertRaises(NativeAppIsolationError) as ctx:
                session.validate_owned_window_crop(
                    "win-notes",
                    self.SCREEN,
                    {"x": 0, "y": 0, "width": 1440, "height": 900},
                )
            self.assertEqual(ctx.exception.category, "window_crop_leak")
            with self.assertRaises(PersonalTargetViolation) as ctx:
                session.validate_owned_window_crop("foreign-window", self.SCREEN)
            self.assertEqual(ctx.exception.category, "foreign_window")
            session.teardown()
            with self.assertRaises(PersonalTargetViolation):
                session.validate_owned_window_crop("win-notes", self.SCREEN)


@unittest.skipUnless(os.name == "posix", "requires POSIX signals")
class NativeAppRealProcessTeardownTests(unittest.TestCase):
    def test_real_owned_subprocess_is_terminated_without_touching_unrelated(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw).resolve()
            run_dir = tmp / "run"
            bundle = run_dir / "gui" / "Probe.app"
            executable = bundle / "Contents" / "MacOS" / "Probe"
            executable.parent.mkdir(parents=True)
            executable.write_text("#!/bin/sh\nexec sleep 30\n", encoding="utf-8")
            executable.chmod(0o755)

            unrelated = subprocess.Popen(
                ["/bin/sleep", "30"], start_new_session=True
            )
            try:
                session = OwnedNativeAppSession(run_dir, bundle, grace_s=1.0)
                pid = session.launch()
                self.assertEqual(session.owned_pids, {pid})
                self.assertEqual(session.assert_ax_pid_owned(pid), pid)
                report = session.teardown()
                self.assertEqual(report["still_alive_pids"], [])
                self.assertIn(pid, report["terminated_pids"])
                self.assertEqual(session.owned_pids, set())

                # Owned pid is gone; unrelated process is untouched.
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline:
                    try:
                        os.kill(pid, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(0.01)
                else:
                    self.fail("owned fixture subprocess is still alive")
                self.assertIsNone(unrelated.poll())
            finally:
                try:
                    os.killpg(unrelated.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                unrelated.wait(timeout=2)


class PackageExportTests(unittest.TestCase):
    def test_new_drivers_are_exported_from_chore_drivers_package(self):
        for name in (
            "IsolatedBrowserSession",
            "OwnedNativeAppSession",
            "BrowserIsolationError",
            "BrowserNetworkViolation",
            "PersonalChromeProfileError",
            "PersonalTargetViolation",
            "validate_allowed_url",
            "validate_rooted_finder_path",
            "crop_window_bounds",
            "validate_window_crop",
        ):
            self.assertIn(name, chore_drivers.__all__)
            self.assertTrue(hasattr(chore_drivers, name), name)


if __name__ == "__main__":
    unittest.main()
