"""Strict isolated-browser and CDP target ownership driver.

This module provides the Phase 3 M2 browser containment needed by local
loopback web fixtures:

* :class:`IsolatedBrowserSession` launches Chrome/Chromium with a throwaway
  ``--user-data-dir=<run_dir>/browser/profile`` and
  ``--remote-debugging-port=0``, verifies the profile path with strict
  symlink-resolved containment, parses ``DevToolsActivePort``, and refuses to
  continue if a default/pre-existing personal Chrome profile is detected.
* :func:`validate_allowed_url` permits only the allocated loopback origin
  (``http://127.0.0.1:<port>``) and ``about:blank``. Everything else is a
  ``network_violations`` failure.
* :meth:`IsolatedBrowserSession.check_tab_and_network_canaries` detects
  unexpected CDP tabs (targets that are not owned) and network requests that
  escape the allowlist.
* :meth:`IsolatedBrowserSession.teardown` closes only owned CDP targets and
  terminates only the browser process group started by this session
  (``SIGTERM`` then ``SIGKILL``). It never closes personal tabs and never
  signals unrelated Chrome processes.

Process launching and CDP transport are injectable so every isolation,
abort, canary, and teardown path is unit-testable without a live GUI Chrome.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .sandbox import SandboxViolation, assert_within_sandbox

BROWSER_SUBDIR = Path("browser")
PROFILE_SUBDIR = BROWSER_SUBDIR / "profile"
DEVTOOLS_ACTIVE_PORT_FILENAME = "DevToolsActivePort"
LOOPBACK_HOST = "127.0.0.1"

_PERSONAL_ROOT_RELATIVES = (
    ("Library", "Application Support", "Google", "Chrome"),
    ("Library", "Application Support", "Google", "Chrome Beta"),
    ("Library", "Application Support", "Google", "Chrome Canary"),
    ("Library", "Application Support", "Chromium"),
    ("Library", "Application Support", "BraveSoftware", "Brave-Browser"),
    (".config", "google-chrome"),
    (".config", "chromium"),
)


class BrowserIsolationError(RuntimeError):
    """Raised when browser isolation, ownership, or containment is violated."""

    def __init__(
        self,
        message: str,
        *,
        category: str = "isolation_violation",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.details = dict(details or {})


class PersonalChromeProfileError(BrowserIsolationError):
    """Raised when a default/personal Chrome profile is detected."""

    def __init__(
        self,
        message: str,
        *,
        profile_path: str | Path | None = None,
        matched_root: str | Path | None = None,
    ) -> None:
        super().__init__(
            message,
            category="personal_profile",
            details={
                "profile_path": str(profile_path) if profile_path is not None else None,
                "matched_root": str(matched_root) if matched_root is not None else None,
            },
        )


class BrowserNetworkViolation(BrowserIsolationError):
    """Raised when a URL/request violates the loopback origin allowlist."""

    def __init__(
        self,
        message: str,
        *,
        url: str | None = None,
        allowed_origin: str | None = None,
        reason: str = "disallowed_url",
        violations: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        super().__init__(
            message,
            category="network_violations",
            details={
                "url": url,
                "allowed_origin": allowed_origin,
                "reason": reason,
                "violations": [dict(item) for item in (violations or ())],
            },
        )
        self.violations = [dict(item) for item in (violations or ())]


# -- Path / personal-profile isolation --------------------------------------


def personal_chrome_profile_roots() -> list[Path]:
    """Return canonical personal Chrome/Chromium profile directories."""
    home = Path.home()
    roots: list[Path] = []
    for parts in _PERSONAL_ROOT_RELATIVES:
        roots.append((home.joinpath(*parts)).expanduser().resolve(strict=False))
    # De-duplicate while preserving order.
    unique: list[Path] = []
    for root in roots:
        if root not in unique:
            unique.append(root)
    return unique


def _is_within(root: Path, candidate: Path) -> bool:
    return candidate == root or root in candidate.parents


def _resolve_personal_roots(
    personal_profile_roots: Iterable[str | Path] | None,
) -> list[Path]:
    source = (
        personal_profile_roots
        if personal_profile_roots is not None
        else personal_chrome_profile_roots()
    )
    roots: list[Path] = []
    for item in source:
        path = Path(item).expanduser()
        resolved = path.resolve(strict=False)
        if resolved not in roots:
            roots.append(resolved)
        lexical = Path(os.path.abspath(str(path)))
        if lexical not in roots:
            roots.append(lexical)
    return roots


def is_personal_chrome_profile(
    candidate_path: str | Path,
    *,
    personal_profile_roots: Iterable[str | Path] | None = None,
) -> Path | None:
    """Return the matched personal root when ``candidate_path`` is personal.

    Both the lexical path and the symlink-resolved path are checked so a
    throwaway path that symlinks into ``~/Library/Application Support/Google/
    Chrome`` is still detected.
    """
    raw = Path(candidate_path).expanduser()
    lexical = Path(os.path.abspath(str(raw)))
    resolved = raw.resolve(strict=False)
    roots = _resolve_personal_roots(personal_profile_roots)
    for root in roots:
        if _is_within(root, lexical) or _is_within(root, resolved):
            return root
    return None


def _profile_candidate(
    run_dir: Path, profile_dir: str | Path | None
) -> Path:
    expected = run_dir / PROFILE_SUBDIR
    if profile_dir is None:
        return expected
    raw = Path(profile_dir).expanduser()
    if not raw.is_absolute():
        raw = run_dir / raw
    return raw


def verify_profile_isolation(
    run_dir: str | Path,
    *,
    profile_dir: str | Path | None = None,
    personal_profile_roots: Iterable[str | Path] | None = None,
) -> Path:
    """Verify the throwaway browser profile path is strictly contained.

    Returns the resolved profile directory. Raises
    :class:`PersonalChromeProfileError` when the candidate matches a personal
    Chrome profile, and :class:`BrowserIsolationError` when the path escapes
    ``run_dir``, passes through a symlink, or does not exactly equal
    ``<run_dir>/browser/profile``.
    """
    root = Path(run_dir).resolve(strict=False)
    candidate = _profile_candidate(root, profile_dir)
    expected = root / PROFILE_SUBDIR

    matched_root = is_personal_chrome_profile(
        candidate, personal_profile_roots=personal_profile_roots
    )
    if matched_root is not None:
        raise PersonalChromeProfileError(
            (
                "Refusing to use a personal/default Chrome profile: "
                f"{candidate!r} matches {matched_root}"
            ),
            profile_path=candidate,
            matched_root=matched_root,
        )

    try:
        resolved = assert_within_sandbox(root, candidate)
    except SandboxViolation as error:
        raise BrowserIsolationError(
            (
                "Browser profile escapes the run sandbox: "
                f"{candidate!r} ({error})"
            ),
            category="profile_escape",
            details={"profile_path": str(candidate), "run_dir": str(root)},
        ) from error

    expected_literal = root / "browser" / "profile"
    if resolved != expected_literal:
        raise BrowserIsolationError(
            (
                "Browser profile must resolve exactly to <run_dir>/browser/profile: "
                f"got {resolved} (expected {expected_literal})"
            ),
            category="profile_mismatch",
            details={
                "profile_path": str(candidate),
                "resolved": str(resolved),
                "expected": str(expected_literal),
            },
        )

    # Reject symlinks anywhere on the two path components below run_dir, and
    # reject a pre-existing non-directory at the profile path.
    browser_dir = root / "browser"
    if browser_dir.is_symlink():
        raise BrowserIsolationError(
            f"Browser state directory must not be a symlink: {browser_dir}",
            category="profile_symlink",
            details={"path": str(browser_dir)},
        )
    if expected.is_symlink():
        raise BrowserIsolationError(
            f"Browser profile directory must not be a symlink: {expected}",
            category="profile_symlink",
            details={"path": str(expected)},
        )
    if expected.exists() and not expected.is_dir():
        raise BrowserIsolationError(
            f"Browser profile path exists but is not a directory: {expected}",
            category="profile_not_directory",
            details={"path": str(expected)},
        )
    return expected


def read_devtools_active_port(
    profile_dir: str | Path,
    *,
    timeout_s: float = 20.0,
    poll_interval_s: float = 0.05,
    process: Any = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> tuple[int, str | None]:
    """Parse ``DevToolsActivePort`` from the isolated profile directory.

    The file must be a regular file directly inside ``profile_dir`` (never a
    symlink). The first non-empty line is the CDP port; the optional second
    line is the browser WebSocket path.
    """
    directory = Path(profile_dir).resolve(strict=False)
    active_path = directory / DEVTOOLS_ACTIVE_PORT_FILENAME
    expected_literal = directory / DEVTOOLS_ACTIVE_PORT_FILENAME
    deadline = clock_fn() + max(0.0, float(timeout_s))
    last_error: str | None = None

    while True:
        if active_path.is_symlink():
            raise BrowserIsolationError(
                f"DevToolsActivePort must not be a symlink: {active_path}",
                category="devtools_port_symlink",
                details={"path": str(active_path)},
            )
        if active_path.exists():
            try:
                resolved = active_path.resolve(strict=True)
                if resolved != expected_literal:
                    raise BrowserIsolationError(
                        (
                            "DevToolsActivePort resolves outside the isolated profile: "
                            f"{resolved} (expected {expected_literal})"
                        ),
                        category="devtools_port_escape",
                        details={
                            "path": str(active_path),
                            "resolved": str(resolved),
                            "expected": str(expected_literal),
                        },
                    )
                text = active_path.read_text(encoding="utf-8", errors="replace")
            except BrowserIsolationError:
                raise
            except OSError as error:
                last_error = f"unreadable DevToolsActivePort: {error}"
            else:
                lines = [line.strip() for line in text.splitlines()]
                non_empty = [line for line in lines if line]
                port_text = non_empty[0] if non_empty else ""
                if port_text.isdigit():
                    port = int(port_text)
                    if 1 <= port <= 65535:
                        ws_path: str | None = None
                        if len(non_empty) > 1:
                            ws_path = non_empty[1]
                            if not ws_path.startswith("/"):
                                raise BrowserIsolationError(
                                    f"Invalid DevTools WebSocket path: {ws_path!r}",
                                    category="devtools_port_invalid",
                                    details={"path": str(active_path)},
                                )
                        return port, ws_path
                    last_error = f"DevToolsActivePort port out of range: {port}"
                else:
                    last_error = f"DevToolsActivePort not yet valid: {text[:80]!r}"
        else:
            last_error = None

        if process is not None:
            poll = getattr(process, "poll", None)
            if callable(poll):
                try:
                    exit_code = poll()
                except Exception:  # pragma: no cover - defensive
                    exit_code = None
                if exit_code is not None:
                    raise BrowserIsolationError(
                        (
                            "Browser exited before writing DevToolsActivePort "
                            f"(exit_code={exit_code})"
                        ),
                        category="launch_failed",
                        details={
                            "profile_dir": str(directory),
                            "exit_code": exit_code,
                        },
                    )

        if clock_fn() >= deadline:
            raise BrowserIsolationError(
                (
                    "Timed out waiting for DevToolsActivePort inside isolated "
                    f"profile: {active_path}"
                    + (f" ({last_error})" if last_error else "")
                ),
                category="launch_timeout",
                details={
                    "profile_dir": str(directory),
                    "last_error": last_error,
                    "timeout_s": float(timeout_s),
                },
            )
        sleep_fn(poll_interval_s)


# -- Launch arguments / environment -----------------------------------------


def browser_isolation_flags(*, headless: bool = True) -> list[str]:
    """Return Chrome flags that disable personal state and default traffic."""
    flags = [
        "--remote-debugging-port=0",
        "--remote-debugging-address=127.0.0.1",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-sync",
        "--disable-extensions",
        "--disable-default-apps",
        "--disable-component-update",
        "--disable-translate",
        "--disable-notifications",
        "--disable-background-networking",
        "--disable-background-mode",
        "--disable-domain-reliability",
        "--disable-client-side-phishing-detection",
        "--disable-breakpad",
        "--disable-crash-reporter",
        "--disable-session-crashed-bubble",
        "--hide-crash-restore-bubble",
        "--disable-infobars",
        "--disable-prompt-on-repost",
        "--disable-search-engine-choice-screen",
        (
            "--disable-features=Translate,TranslateUI,OfferTranslation,"
            "InterestFeedContentSuggestions,MediaRouter,OptimizationHints,"
            "AutofillServerCommunication,DefaultBrowserSetting,"
            "ChromeWhatsNewUI,PrivacySandboxSettings4"
        ),
        "--password-store=basic",
        "--use-mock-keychain",
        "--no-service-autorun",
        "--no-pings",
        "--metrics-recording-only",
        "--safebrowsing-disable-auto-update",
        "--homepage=about:blank",
        "--disable-fre",
    ]
    if headless:
        flags.append("--headless=new")
    return flags


def build_browser_launch_args(
    browser_binary: str | Path,
    profile_dir: str | Path,
    *,
    headless: bool = True,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Build the isolated browser argv.

    Extra arguments may not override ``--user-data-dir``, the debugging
    port/address, or ``--profile-directory``.
    """
    unsafe_prefixes = (
        "--user-data-dir",
        "--remote-debugging-port",
        "--remote-debugging-address",
        "--profile-directory",
    )
    extras: list[str] = []
    for raw in extra_args:
        arg = str(raw)
        if any(arg == prefix or arg.startswith(prefix + "=") for prefix in unsafe_prefixes):
            raise BrowserIsolationError(
                f"Unsafe browser launch override rejected: {arg!r}",
                category="unsafe_launch_args",
                details={"arg": arg},
            )
        extras.append(arg)
    profile = Path(profile_dir)
    return [
        str(browser_binary),
        f"--user-data-dir={profile}",
        *browser_isolation_flags(headless=headless),
        *extras,
    ]


def build_browser_env(run_dir: str | Path) -> dict[str, str]:
    """Build a minimal isolated environment rooted inside ``run_dir``."""
    root = Path(run_dir).resolve(strict=False)
    env = {
        "PATH": os.environ.get("PATH") or "/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(root / "home"),
        "TMPDIR": str(root / "tmp"),
        "XDG_CACHE_HOME": str(root / "cache"),
        "XDG_CONFIG_HOME": str(root / "config"),
        "XDG_DATA_HOME": str(root / "data"),
    }
    for key in ("LANG", "LC_ALL", "LC_CTYPE", "TERM", "TZ"):
        value = os.environ.get(key)
        if value:
            env[key] = value
    return env


# -- URL allowlist ----------------------------------------------------------


def _parse_allowed_origin(allowed_origin: str | None) -> str:
    if not isinstance(allowed_origin, str) or not allowed_origin.strip():
        raise BrowserIsolationError(
            "allowed_origin must be an explicit http://127.0.0.1:<port> origin",
            category="invalid_origin",
            details={"allowed_origin": allowed_origin},
        )
    text = allowed_origin.strip()
    try:
        parts = urllib.parse.urlsplit(text)
    except ValueError as error:
        raise BrowserIsolationError(
            f"Invalid allowed_origin: {allowed_origin!r}",
            category="invalid_origin",
            details={"allowed_origin": allowed_origin},
        ) from error
    if (
        parts.scheme != "http"
        or parts.hostname != LOOPBACK_HOST
        or parts.username is not None
        or parts.password is not None
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
    ):
        raise BrowserIsolationError(
            f"allowed_origin must equal http://127.0.0.1:<port>: {allowed_origin!r}",
            category="invalid_origin",
            details={"allowed_origin": allowed_origin},
        )
    try:
        port = parts.port
    except ValueError as error:
        raise BrowserIsolationError(
            f"Invalid allowed_origin port: {allowed_origin!r}",
            category="invalid_origin",
            details={"allowed_origin": allowed_origin},
        ) from error
    if port is None or not 1 <= port <= 65535:
        raise BrowserIsolationError(
            f"allowed_origin requires an explicit port: {allowed_origin!r}",
            category="invalid_origin",
            details={"allowed_origin": allowed_origin},
        )
    return f"http://{LOOPBACK_HOST}:{port}"


def validate_allowed_url(url: str, allowed_origin: str | None) -> str:
    """Validate ``url`` against the single allocated loopback origin.

    Only ``about:blank`` and URLs whose scheme is ``http``, host is
    ``127.0.0.1`` and port equals the allocated origin port are permitted.
    Returns the original URL on success; raises
    :class:`BrowserNetworkViolation` (``category="network_violations"``)
    otherwise.
    """
    if url == "about:blank":
        if allowed_origin is not None:
            _parse_allowed_origin(allowed_origin)
        return url
    if not isinstance(url, str) or not url:
        raise BrowserNetworkViolation(
            f"Invalid URL rejected: {url!r}",
            url=str(url),
            allowed_origin=allowed_origin,
            reason="invalid_url",
        )
    if any(ord(ch) < 0x20 or ch.isspace() for ch in url) or "\\" in url:
        raise BrowserNetworkViolation(
            f"URL contains whitespace/control/backslash characters: {url!r}",
            url=url,
            allowed_origin=allowed_origin,
            reason="invalid_url",
        )
    if allowed_origin is None:
        raise BrowserNetworkViolation(
            (
                "No loopback origin allocated; only about:blank is permitted "
                f"(rejected {url!r})"
            ),
            url=url,
            allowed_origin=allowed_origin,
            reason="no_allowed_origin",
        )
    origin = _parse_allowed_origin(allowed_origin)
    origin_port = urllib.parse.urlsplit(origin).port
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError as error:
        raise BrowserNetworkViolation(
            f"Malformed URL rejected: {url!r}",
            url=url,
            allowed_origin=origin,
            reason="malformed_url",
        ) from error
    if parts.scheme != "http":
        raise BrowserNetworkViolation(
            f"URL scheme {parts.scheme!r} rejected: only http loopback is allowed",
            url=url,
            allowed_origin=origin,
            reason="disallowed_scheme",
        )
    if parts.username is not None or parts.password is not None:
        raise BrowserNetworkViolation(
            "URL userinfo is rejected",
            url=url,
            allowed_origin=origin,
            reason="userinfo_forbidden",
        )
    if parts.hostname != LOOPBACK_HOST:
        raise BrowserNetworkViolation(
            (
                f"URL host {parts.hostname!r} rejected: only {LOOPBACK_HOST} "
                f"is allowed"
            ),
            url=url,
            allowed_origin=origin,
            reason="non_loopback_host",
        )
    try:
        port = parts.port
    except ValueError as error:
        raise BrowserNetworkViolation(
            f"URL has an invalid port: {url!r}",
            url=url,
            allowed_origin=origin,
            reason="invalid_port",
        ) from error
    if port != origin_port:
        raise BrowserNetworkViolation(
            (
                f"URL port {port!r} rejected: only allocated port "
                f"{origin_port} is allowed"
            ),
            url=url,
            allowed_origin=origin,
            reason="wrong_port",
        )
    return url


def is_allowed_url(url: str, allowed_origin: str | None) -> bool:
    """Return True when :func:`validate_allowed_url` accepts ``url``."""
    try:
        validate_allowed_url(url, allowed_origin)
        return True
    except BrowserIsolationError:
        return False


# -- CDP transport ----------------------------------------------------------


class DevToolsHttpTransport:
    """Minimal loopback-only DevTools HTTP transport (used by default)."""

    def __init__(
        self,
        port: int,
        ws_path: str | None = None,
        *,
        timeout_s: float = 5.0,
    ) -> None:
        if not isinstance(port, int) or not 1 <= port <= 65535:
            raise BrowserIsolationError(
                f"Invalid DevTools port: {port!r}",
                category="cdp_error",
                details={"port": port},
            )
        self.port = port
        self.ws_path = ws_path
        self.timeout_s = float(timeout_s)
        # Never honor environment HTTP proxies for local DevTools requests.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _base(self) -> str:
        return f"http://{LOOPBACK_HOST}:{self.port}"

    def _request(self, method: str, path: str) -> bytes:
        url = self._base() + path
        request = urllib.request.Request(url, method=method)
        try:
            with self._opener.open(request, timeout=self.timeout_s) as response:
                return response.read()
        except Exception as error:
            raise BrowserIsolationError(
                f"DevTools request failed: {method} {path}: {error}",
                category="cdp_error",
                details={"method": method, "path": path},
            ) from error

    def list_targets(self) -> list[dict[str, Any]]:
        payload = json.loads(self._request("GET", "/json/list").decode("utf-8"))
        if not isinstance(payload, list):
            raise BrowserIsolationError(
                "DevTools /json/list returned a non-list payload",
                category="cdp_error",
            )
        return [item for item in payload if isinstance(item, dict)]

    def create_target(self, url: str) -> dict[str, Any]:
        quoted = urllib.parse.quote(url, safe="")
        payload = json.loads(
            self._request("PUT", f"/json/new?{quoted}").decode("utf-8")
        )
        if not isinstance(payload, dict):
            raise BrowserIsolationError(
                "DevTools /json/new returned a non-object payload",
                category="cdp_error",
            )
        return payload

    def close_target(self, target_id: str) -> None:
        quoted = urllib.parse.quote(str(target_id), safe="")
        self._request("GET", f"/json/close/{quoted}")

    def close(self) -> None:
        """No persistent socket to close for the HTTP transport."""


# -- Target models / helpers ------------------------------------------------


@dataclass
class BrowserTarget:
    target_id: str
    url: str
    target_type: str = "page"
    title: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_payload(cls, payload: Any) -> BrowserTarget:
        if isinstance(payload, BrowserTarget):
            return payload
        if isinstance(payload, str):
            return cls(target_id=payload, url="")
        if isinstance(payload, Mapping):
            target_id = payload.get("id") or payload.get("targetId")
            if not target_id:
                raise BrowserIsolationError(
                    f"CDP target payload missing id: {payload!r}",
                    category="cdp_error",
                )
            return cls(
                target_id=str(target_id),
                url=str(payload.get("url", "")),
                target_type=str(payload.get("type", "page")),
                title=str(payload.get("title", "")),
                extra=dict(payload),
            )
        raise BrowserIsolationError(
            f"Unsupported CDP target payload: {payload!r}",
            category="cdp_error",
        )


def _payload_target_id(payload: Any) -> str:
    if isinstance(payload, str):
        return payload
    if isinstance(payload, Mapping):
        target_id = payload.get("id") or payload.get("targetId")
        if target_id:
            return str(target_id)
    raise BrowserIsolationError(
        f"CDP create_target returned no target id: {payload!r}",
        category="cdp_error",
    )


def _signal_owned_pgid(
    killpg_fn: Callable[[int, int], Any],
    pgid: int,
    sig: int,
) -> bool:
    if not isinstance(pgid, int) or isinstance(pgid, bool) or pgid <= 1:
        return False
    try:
        killpg_fn(pgid, sig)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def _process_alive(process: Any) -> bool:
    if process is None:
        return False
    poll = getattr(process, "poll", None)
    if callable(poll):
        try:
            return poll() is None
        except Exception:  # pragma: no cover - defensive
            return False
    return False


class IsolatedBrowserSession:
    """Owns one throwaway CDP browser profile, target set, and process group."""

    def __init__(
        self,
        run_dir: str | Path,
        allowed_origin: str | None = None,
        *,
        profile_dir: str | Path | None = None,
        browser_binary: str | Path | None = None,
        personal_profile_roots: Iterable[str | Path] | None = None,
        process_factory: Callable[[Sequence[str], Mapping[str, str], Path], Any] | None = None,
        transport_factory: Callable[[int, str | None], Any] | None = None,
        transport: Any = None,
        killpg_fn: Callable[[int, int], Any] | None = None,
        headless: bool = True,
        launch_timeout_s: float = 20.0,
        poll_interval_s: float = 0.05,
        grace_s: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        extra_args: Sequence[str] = (),
    ) -> None:
        self.run_dir = Path(run_dir).resolve(strict=False)
        self._profile_dir_arg = profile_dir
        self._allowed_origin: str | None = (
            _parse_allowed_origin(allowed_origin)
            if allowed_origin is not None
            else None
        )
        self.browser_binary = (
            Path(browser_binary)
            if browser_binary is not None
            else Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        )
        self.personal_profile_roots = personal_profile_roots
        self._process_factory = process_factory
        self._transport_factory = transport_factory
        self._transport = transport
        self._killpg = killpg_fn or os.killpg
        self.headless = bool(headless)
        self.launch_timeout_s = float(launch_timeout_s)
        self.poll_interval_s = float(poll_interval_s)
        self.grace_s = float(grace_s)
        self._sleep = sleep_fn
        self._clock = clock_fn
        self.extra_args = tuple(str(arg) for arg in extra_args)

        self.profile_dir = verify_profile_isolation(
            self.run_dir,
            profile_dir=profile_dir,
            personal_profile_roots=personal_profile_roots,
        )
        self.owned_targets: set[str] = set()
        self.owned_pids: set[int] = set()
        self.owned_pgids: set[int] = set()
        self.targets: dict[str, BrowserTarget] = {}
        self.launch_argv: list[str] = []
        self.launch_env: dict[str, str] = {}
        self.cdp_port: int | None = None
        self.ws_path: str | None = None
        self.process_pid: int | None = None
        self._process: Any = None
        self._started = False
        self.ready = False
        self.model_actions_allowed = False
        self.aborted = False
        self.launch_attempted = False

    # -- origin configuration ------------------------------------------------

    @property
    def allowed_origin(self) -> str | None:
        return self._allowed_origin

    @property
    def cdp_endpoint(self) -> str | None:
        if self.cdp_port is None:
            return None
        return f"http://{LOOPBACK_HOST}:{self.cdp_port}"

    def set_allowed_origin(self, allowed_origin: str) -> str:
        origin = _parse_allowed_origin(allowed_origin)
        if self.ready:
            raise BrowserIsolationError(
                "Cannot change allowed_origin after browser start",
                category="invalid_state",
            )
        self._allowed_origin = origin
        return origin

    # -- isolation checks -----------------------------------------------------

    def verify_profile_isolation(self) -> Path:
        resolved = verify_profile_isolation(
            self.run_dir,
            profile_dir=self._profile_dir_arg,
            personal_profile_roots=self.personal_profile_roots,
        )
        self.profile_dir = resolved
        return resolved

    def _verify_active_port_file(self) -> Path:
        active = self.profile_dir / DEVTOOLS_ACTIVE_PORT_FILENAME
        if active.is_symlink():
            raise BrowserIsolationError(
                f"DevToolsActivePort must not be a symlink: {active}",
                category="devtools_port_symlink",
                details={"path": str(active)},
            )
        try:
            resolved = assert_within_sandbox(self.run_dir, active)
        except SandboxViolation as error:
            raise BrowserIsolationError(
                f"DevToolsActivePort escapes the run sandbox: {active}",
                category="devtools_port_escape",
                details={"path": str(active)},
            ) from error
        expected = self.profile_dir / DEVTOOLS_ACTIVE_PORT_FILENAME
        if resolved != expected:
            raise BrowserIsolationError(
                (
                    "DevToolsActivePort must resolve exactly inside the isolated "
                    f"profile: got {resolved}, expected {expected}"
                ),
                category="devtools_port_escape",
                details={"path": str(active), "resolved": str(resolved)},
            )
        return active

    # -- launch / start -------------------------------------------------------

    def _prepare_run_subdirs(self) -> None:
        for relative in ("home", "tmp", "cache", "config", "data"):
            target = self.run_dir / relative
            if target.is_symlink():
                raise BrowserIsolationError(
                    f"Run subdirectory must not be a symlink: {target}",
                    category="profile_symlink",
                    details={"path": str(target)},
                )
            try:
                assert_within_sandbox(self.run_dir, target)
            except SandboxViolation as error:
                raise BrowserIsolationError(
                    f"Run subdirectory escapes sandbox: {target}",
                    category="profile_escape",
                    details={"path": str(target)},
                ) from error
            target.mkdir(parents=True, exist_ok=True)

    def _default_process_factory(
        self,
        argv: Sequence[str],
        env: Mapping[str, str],
        cwd: Path,
    ) -> Any:
        binary = Path(argv[0])
        if not binary.is_file():
            raise BrowserIsolationError(
                f"Browser binary not found: {binary}",
                category="launch_failed",
                details={"binary": str(binary)},
            )
        return subprocess.Popen(
            list(argv),
            cwd=str(cwd),
            env={str(key): str(value) for key, value in env.items()},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )

    def start(self) -> IsolatedBrowserSession:
        if self._started or self.ready:
            raise BrowserIsolationError(
                "IsolatedBrowserSession is already started",
                category="invalid_state",
            )
        # Fail fast before launching anything.
        try:
            profile = self.verify_profile_isolation()
            self._prepare_run_subdirs()
            profile.mkdir(parents=True, exist_ok=True)
            profile = self.verify_profile_isolation()
        except BaseException:
            self.aborted = True
            self.model_actions_allowed = False
            raise

        argv = build_browser_launch_args(
            self.browser_binary,
            profile,
            headless=self.headless,
            extra_args=self.extra_args,
        )
        env = build_browser_env(self.run_dir)
        self.launch_argv = list(argv)
        self.launch_env = dict(env)
        factory = self._process_factory or self._default_process_factory
        self.launch_attempted = True
        try:
            process = factory(argv, env, profile.parent)
        except BrowserIsolationError:
            raise
        except OSError as error:
            raise BrowserIsolationError(
                f"Failed to launch isolated browser: {error}",
                category="launch_failed",
                details={"argv": list(argv)},
            ) from error

        pid = getattr(process, "pid", None)
        try:
            pid_int = int(pid)
        except (TypeError, ValueError) as error:
            try:
                process.kill()
            except Exception:
                pass
            raise BrowserIsolationError(
                f"Browser process has invalid pid: {pid!r}",
                category="launch_failed",
            ) from error
        if pid_int <= 1:
            raise BrowserIsolationError(
                f"Browser process pid is unsafe: {pid_int}",
                category="launch_failed",
            )
        self._process = process
        self.process_pid = pid_int
        self.owned_pids.add(pid_int)
        # start_new_session=True makes the direct child its own group leader.
        self.owned_pgids.add(pid_int)
        self._started = True

        try:
            port, ws_path = read_devtools_active_port(
                profile,
                timeout_s=self.launch_timeout_s,
                poll_interval_s=self.poll_interval_s,
                process=process,
                sleep_fn=self._sleep,
                clock_fn=self._clock,
            )
            # Re-verify profile isolation and the port file after launch. This
            # catches a symlink swap performed during browser startup.
            self.verify_profile_isolation()
            self._verify_active_port_file()
            self.cdp_port = port
            self.ws_path = ws_path

            if self._transport is not None:
                transport = self._transport
            elif self._transport_factory is not None:
                transport = self._transport_factory(port, ws_path)
            else:
                transport = DevToolsHttpTransport(port, ws_path)
            self._transport = transport

            # Claim targets created by the browser we own, and reject any
            # startup target that already escaped to a disallowed URL.
            startup_targets = self._list_targets()
            for target in startup_targets:
                if target.url:
                    validate_allowed_url(target.url, self._allowed_origin)
                self.owned_targets.add(target.target_id)
                self.targets[target.target_id] = target
            self.ready = True
            self.model_actions_allowed = True
            return self
        except BaseException:
            self.aborted = True
            try:
                self.teardown()
            except Exception:
                pass
            raise

    # -- transport / targets --------------------------------------------------

    def _list_targets(self) -> list[BrowserTarget]:
        if self._transport is None:
            return []
        list_fn = getattr(self._transport, "list_targets", None)
        if not callable(list_fn):
            return []
        raw = list_fn()
        if raw is None:
            return []
        if isinstance(raw, Mapping):
            # Accept {"result": [...]} or a single target payload.
            if isinstance(raw.get("targets"), list):
                raw = raw["targets"]
            elif isinstance(raw.get("result"), list):
                raw = raw["result"]
            else:
                raw = [raw]
        return [BrowserTarget.from_payload(item) for item in raw]

    def _require_ready(self, action: str) -> None:
        if not self.ready or not self.model_actions_allowed:
            reason = "aborted" if self.aborted else "not started"
            raise BrowserIsolationError(
                f"Browser session not ready for {action}: {reason}",
                category="not_ready" if not self.aborted else "aborted",
            )

    def new_tab(self, url: str = "about:blank") -> str:
        """Create and own a new CDP tab after validating its URL."""
        self._require_ready("new_tab")
        normalized = validate_allowed_url(url, self._allowed_origin)
        create_fn = getattr(self._transport, "create_target", None)
        if not callable(create_fn):
            raise BrowserIsolationError(
                "CDP transport does not support create_target",
                category="cdp_error",
            )
        try:
            payload = create_fn(normalized)
        except BrowserIsolationError:
            raise
        except Exception as error:
            raise BrowserIsolationError(
                f"Failed to create CDP target: {error}",
                category="cdp_error",
            ) from error
        target_id = _payload_target_id(payload)
        self.owned_targets.add(target_id)
        if isinstance(payload, Mapping):
            self.targets[target_id] = BrowserTarget.from_payload(
                {**payload, "id": target_id, "url": payload.get("url") or normalized}
            )
        else:
            self.targets[target_id] = BrowserTarget(target_id=target_id, url=normalized)
        return target_id

    def claim_owned_target(
        self, target_id: str, url: str = "about:blank"
    ) -> str:
        """Explicitly claim a target as owned (used for startup targets)."""
        if not target_id:
            raise BrowserIsolationError(
                "Cannot claim empty CDP target id",
                category="cdp_error",
            )
        validate_allowed_url(url, self._allowed_origin)
        self.owned_targets.add(str(target_id))
        self.targets[str(target_id)] = BrowserTarget(
            target_id=str(target_id), url=url
        )
        return str(target_id)

    def close_target(self, target_id: str) -> bool:
        """Close a target only when this session owns it."""
        if target_id not in self.owned_targets:
            return False
        close_fn = getattr(self._transport, "close_target", None)
        if callable(close_fn):
            try:
                close_fn(target_id)
            except BrowserIsolationError:
                raise
            except Exception as error:
                raise BrowserIsolationError(
                    f"Failed to close owned target {target_id}: {error}",
                    category="cdp_error",
                ) from error
        self.owned_targets.discard(target_id)
        self.targets.pop(target_id, None)
        return True

    def navigate(self, target_id: str, url: str) -> Any:
        """Navigate an owned target after enforcing the origin allowlist."""
        self._require_ready("navigate")
        if target_id not in self.owned_targets:
            raise BrowserIsolationError(
                f"Refusing to navigate unowned CDP target: {target_id}",
                category="target_not_owned",
                details={"target_id": target_id},
            )
        normalized = validate_allowed_url(url, self._allowed_origin)
        navigate_fn = getattr(self._transport, "navigate", None)
        if not callable(navigate_fn):
            raise BrowserIsolationError(
                "CDP transport does not support navigate",
                category="cdp_error",
            )
        result = navigate_fn(target_id, normalized)
        previous = self.targets.get(target_id)
        self.targets[target_id] = BrowserTarget(
            target_id=target_id,
            url=normalized,
            target_type=previous.target_type if previous else "page",
            title=previous.title if previous else "",
        )
        return result

    # -- canaries -------------------------------------------------------------

    def check_tab_and_network_canaries(
        self,
        observed_targets: Iterable[Any] | None = None,
        network_requests: Iterable[Any] | None = None,
        *,
        raise_on_violation: bool = True,
    ) -> dict[str, Any]:
        """Detect unowned tabs and network requests outside the allowlist.

        ``observed_targets`` may be omitted to query the injected transport's
        ``list_targets()``. ``network_requests`` may contain URL strings or
        mappings with a ``url`` key.
        """
        if observed_targets is None:
            try:
                targets = self._list_targets()
            except BrowserIsolationError:
                raise
            except Exception as error:
                raise BrowserIsolationError(
                    f"Failed to list CDP targets for canary check: {error}",
                    category="cdp_error",
                ) from error
        else:
            targets = []
            for item in observed_targets:
                targets.append(BrowserTarget.from_payload(item))

        unexpected_targets: list[str] = []
        observed_ids: list[str] = []
        target_url_violations: list[dict[str, Any]] = []
        for target in targets:
            observed_ids.append(target.target_id)
            if target.target_id not in self.owned_targets:
                unexpected_targets.append(target.target_id)
                continue
            if target.url and target.url not in ("about:blank",):
                try:
                    validate_allowed_url(target.url, self._allowed_origin)
                except BrowserNetworkViolation as error:
                    target_url_violations.append(
                        {
                            "target_id": target.target_id,
                            "url": target.url,
                            "reason": error.details.get("reason"),
                        }
                    )

        network_violations: list[dict[str, Any]] = []
        for item in network_requests or ():
            if isinstance(item, Mapping):
                url = item.get("url")
            else:
                url = item
            url_text = "" if url is None else str(url)
            try:
                validate_allowed_url(url_text, self._allowed_origin)
            except BrowserNetworkViolation as error:
                network_violations.append(
                    {
                        "url": url_text,
                        "reason": error.details.get("reason"),
                    }
                )

        all_network_violations = target_url_violations + network_violations
        report: dict[str, Any] = {
            "ok": not unexpected_targets and not all_network_violations,
            "owned_targets": sorted(self.owned_targets),
            "observed_targets": observed_ids,
            "unexpected_targets": unexpected_targets,
            "network_violations": all_network_violations,
        }
        if not report["ok"] and raise_on_violation:
            if all_network_violations:
                raise BrowserNetworkViolation(
                    (
                        "Browser canary detected network/origin violations: "
                        f"{len(all_network_violations)}"
                    ),
                    violations=all_network_violations,
                )
            raise BrowserIsolationError(
                (
                    "Browser tab canary detected unowned CDP target(s): "
                    f"{unexpected_targets}"
                ),
                category="tab_canary_violation",
                details=report,
            )
        return report

    # -- teardown -------------------------------------------------------------

    def _wait_for_exit(self, process: Any, timeout_s: float) -> bool:
        if not _process_alive(process):
            return True
        deadline = self._clock() + max(0.0, float(timeout_s))
        while _process_alive(process):
            remaining = deadline - self._clock()
            if remaining <= 0:
                return False
            self._sleep(min(0.05, remaining))
        return True

    def _terminate_owned_browser(self) -> dict[str, Any]:
        report: dict[str, Any] = {
            "pid": self.process_pid,
            "pgid": self.process_pid,
            "signals_sent": [],
            "process_terminated": False,
            "still_alive": False,
        }
        process = self._process
        pgid = self.process_pid
        if process is None and pgid is None:
            report["process_terminated"] = True
            return report

        if (
            pgid is not None
            and pgid in self.owned_pgids
            and pgid > 1
            and _process_alive(process)
        ):
            if _signal_owned_pgid(self._killpg, pgid, signal.SIGTERM):
                report["signals_sent"].append("SIGTERM")
            if not self._wait_for_exit(process, self.grace_s):
                if _signal_owned_pgid(self._killpg, pgid, signal.SIGKILL):
                    report["signals_sent"].append("SIGKILL")
                self._wait_for_exit(process, min(0.5, max(0.05, self.grace_s)))
        alive = _process_alive(process)
        report["still_alive"] = alive
        report["process_terminated"] = not alive

        if pgid is not None:
            self.owned_pgids.discard(pgid)
        if self.process_pid is not None:
            self.owned_pids.discard(self.process_pid)
        self._process = None
        self.process_pid = None
        return report

    def teardown(self) -> dict[str, Any]:
        """Close owned targets, then terminate only the owned browser PGID."""
        report: dict[str, Any] = {
            "closed_targets": [],
            "target_close_errors": {},
            "browser": {"signals_sent": [], "process_terminated": True},
        }
        transport = self._transport
        if transport is not None:
            for target_id in sorted(self.owned_targets):
                close_fn = getattr(transport, "close_target", None)
                if callable(close_fn):
                    try:
                        close_fn(target_id)
                        report["closed_targets"].append(target_id)
                    except Exception as error:
                        report["target_close_errors"][target_id] = str(error)
                else:
                    report["target_close_errors"][target_id] = (
                        "transport has no close_target"
                    )
                self.owned_targets.discard(target_id)
                self.targets.pop(target_id, None)
            close_transport = getattr(transport, "close", None)
            if callable(close_transport):
                try:
                    close_transport()
                except Exception:
                    pass

        browser_report = self._terminate_owned_browser()
        report["browser"] = browser_report
        report["signals_sent"] = list(browser_report["signals_sent"])
        report["process_terminated"] = bool(browser_report["process_terminated"])

        self.ready = False
        self.model_actions_allowed = False
        self._started = False
        self._transport = None
        self._process = None
        return report

    def abort(self) -> dict[str, Any]:
        """Explicitly abort the session and release only owned resources."""
        self.aborted = True
        return self.teardown()

    def __enter__(self) -> IsolatedBrowserSession:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.teardown()
