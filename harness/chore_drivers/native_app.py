"""Strict owned native macOS app PID/AX/window driver.

This module provides the Phase 3 M2 native-app containment needed by bundled
fixture apps (``BenchNotes``/``BenchCalendar``/``BenchPad``):

* :class:`OwnedNativeAppSession` launches a fixture app by absolute path
  strictly under an approved fixture/run directory. Personal/system apps
  (``Notes.app``, ``Mail.app``, ``Messages.app``, ``Calendar.app``, ...) are
  rejected with :class:`PersonalTargetViolation` before anything launches.
* The session records only processes it started in ``owned_pids`` /
  ``owned_pgids``. :meth:`OwnedNativeAppSession.assert_ax_pid_owned` verifies
  an AX target PID belongs strictly to that owned set before every action.
* :func:`validate_rooted_finder_path` resolves symlinks and enforces paths
  strictly under ``<run_dir>/gui/`` before and after Finder/open-panel
  operations (see :func:`guard_rooted_finder_operation`).
* :func:`crop_window_bounds` and :func:`validate_window_crop` ensure visual
  observations are cropped strictly to the owned fixture window and never
  leak the personal desktop.
* :meth:`OwnedNativeAppSession.teardown` terminates only owned PIDs/PGIDs
  (``SIGTERM`` then ``SIGKILL``) and never signals unrelated apps.
"""

from __future__ import annotations

import math
import os
import plistlib
import signal
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .sandbox import SandboxViolation, assert_within_sandbox

PERSONAL_APP_PATHS = (
    "/System/Applications/Notes.app",
    "/System/Applications/Mail.app",
    "/System/Applications/Messages.app",
    "/System/Applications/Calendar.app",
    "/System/Applications/Reminders.app",
    "/System/Applications/Contacts.app",
    "/System/Applications/Photos.app",
    "/System/Applications/FaceTime.app",
    "/System/Applications/Maps.app",
    "/System/Applications/Music.app",
    "/System/Applications/News.app",
    "/System/Applications/Stickies.app",
    "/System/Applications/Home.app",
    "/Applications/Notes.app",
    "/Applications/Mail.app",
    "/Applications/Messages.app",
    "/Applications/Calendar.app",
)

PERSONAL_APP_NAMES = frozenset(
    {
        "notes.app",
        "mail.app",
        "messages.app",
        "calendar.app",
        "reminders.app",
        "contacts.app",
        "photos.app",
        "facetime.app",
        "maps.app",
        "music.app",
        "news.app",
        "stickies.app",
        "home.app",
    }
)

PERSONAL_BUNDLE_IDS = frozenset(
    {
        "com.apple.Notes",
        "com.apple.mail",
        "com.apple.MobileSMS",
        "com.apple.iCal",
        "com.apple.reminders",
        "com.apple.AddressBook",
        "com.apple.Photos",
        "com.apple.FaceTime",
        "com.apple.Maps",
        "com.apple.Music",
        "com.apple.news",
        "com.apple.Stickies",
        "com.apple.Home",
    }
)

_SYSTEM_PERSONAL_ROOTS = (
    Path("/System/Applications"),
    Path("/Applications"),
    Path("/System/Library/CoreServices"),
)

GUI_SUBDIR = "gui"
_RUN_SUBDIRS = ("home", "tmp", "cache", "config", "data", GUI_SUBDIR)


class NativeAppError(RuntimeError):
    """Base error for owned native-app operations."""

    def __init__(
        self,
        message: str,
        *,
        category: str = "native_app_error",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.details = dict(details or {})


class PersonalTargetViolation(NativeAppError):
    """Raised when a personal/foreign app, PID, or window target is detected."""


class NativeAppIsolationError(PersonalTargetViolation, ValueError):
    """Raised when fixture app/finder/window containment is violated."""


# -- Personal app detection / fixture path validation ----------------------


def _is_within(root: Path, candidate: Path) -> bool:
    return candidate == root or root in candidate.parents


def _personal_roots() -> list[Path]:
    roots: list[Path] = []
    for root in _SYSTEM_PERSONAL_ROOTS:
        resolved = root.resolve(strict=False)
        if resolved not in roots:
            roots.append(resolved)
        if root not in roots:
            roots.append(root)
    user_apps = (Path.home() / "Applications").resolve(strict=False)
    if user_apps not in roots:
        roots.append(user_apps)
    return roots


def is_personal_app_path(app_path: str | Path) -> bool:
    """Return True for personal/system app bundles that must never be driven."""
    raw = Path(str(app_path)).expanduser()
    lexical = Path(os.path.abspath(str(raw)))
    try:
        resolved = raw.resolve(strict=False)
    except (OSError, RuntimeError):
        resolved = lexical

    personal_explicit: list[Path] = []
    for item in PERSONAL_APP_PATHS:
        path = Path(item)
        personal_explicit.append(path)
        personal_explicit.append(path.resolve(strict=False))

    for candidate in (lexical, resolved):
        for personal in personal_explicit:
            if candidate == personal:
                return True
        if candidate.name.lower() in PERSONAL_APP_NAMES:
            return True
        for root in _personal_roots():
            if _is_within(root, candidate):
                return True
    return False


def _bundle_identifier(app_path: Path) -> str | None:
    info = app_path / "Contents" / "Info.plist"
    if not info.is_file():
        return None
    try:
        with info.open("rb") as handle:
            payload = plistlib.load(handle)
    except Exception:
        return None
    if isinstance(payload, dict):
        identifier = payload.get("CFBundleIdentifier")
        if isinstance(identifier, str):
            return identifier
    return None


def _normalize_approved_app_roots(
    run_dir: Path,
    approved_app_roots: Iterable[str | Path] | None,
) -> list[Path]:
    if approved_app_roots is None:
        return [run_dir]
    roots: list[Path] = []
    for item in approved_app_roots:
        raw = Path(item).expanduser()
        if not raw.is_absolute():
            raw = run_dir / raw
        lexical = Path(os.path.abspath(str(raw)))
        resolved = raw.resolve(strict=False)
        for candidate in (lexical, resolved):
            for personal_root in _personal_roots():
                if _is_within(personal_root, candidate):
                    raise PersonalTargetViolation(
                        (
                            "Approved app root cannot be a personal/system "
                            f"location: {candidate}"
                        ),
                        category="personal_target_violation",
                        details={"approved_root": str(candidate)},
                    )
        if resolved not in roots:
            roots.append(resolved)
    if not roots:
        raise NativeAppIsolationError(
            "At least one approved app root is required",
            category="app_root_missing",
        )
    return roots


def validate_fixture_app_path(
    run_dir: str | Path,
    app_path: str | Path,
    *,
    approved_app_roots: Iterable[str | Path] | None = None,
) -> Path:
    """Validate a fixture app path and return its resolved path.

    Personal/system apps raise :class:`PersonalTargetViolation`; relative
    paths, parent traversal, and symlink escapes outside the approved
    fixture/run roots raise :class:`NativeAppIsolationError` (a subclass).
    """
    root = Path(run_dir).resolve(strict=False)
    roots = _normalize_approved_app_roots(root, approved_app_roots)

    text = str(app_path)
    if "\x00" in text or not text.strip():
        raise NativeAppIsolationError(
            f"Invalid fixture app path: {app_path!r}",
            category="app_path_invalid",
        )
    raw = Path(text).expanduser()
    if not raw.is_absolute():
        raise NativeAppIsolationError(
            f"Fixture app path must be absolute: {app_path!r}",
            category="app_path_not_absolute",
            details={"app_path": text, "run_dir": str(root)},
        )

    if is_personal_app_path(raw):
        raise PersonalTargetViolation(
            (
                "Refusing to launch personal/system app target: "
                f"{app_path!r}"
            ),
            category="personal_target_violation",
            details={"app_path": str(app_path)},
        )
    try:
        resolved = raw.resolve(strict=False)
    except (OSError, RuntimeError) as error:
        raise NativeAppIsolationError(
            f"Unable to resolve fixture app path {app_path!r}: {error}",
            category="app_path_invalid",
        ) from error

    if is_personal_app_path(resolved):
        raise PersonalTargetViolation(
            (
                "Refusing to launch personal/system app target (resolved): "
                f"{resolved}"
            ),
            category="personal_target_violation",
            details={"app_path": str(app_path), "resolved": str(resolved)},
        )

    bundle_id = _bundle_identifier(resolved)
    if bundle_id in PERSONAL_BUNDLE_IDS:
        raise PersonalTargetViolation(
            (
                "Refusing to launch app with personal bundle identifier: "
                f"{bundle_id} ({resolved})"
            ),
            category="personal_target_violation",
            details={
                "app_path": str(app_path),
                "resolved": str(resolved),
                "bundle_id": bundle_id,
            },
        )

    contained = any(
        resolved != approved_root and approved_root in resolved.parents
        for approved_root in roots
    )
    if not contained:
        raise NativeAppIsolationError(
            (
                "Fixture app path must live strictly under an approved "
                f"fixture/run directory: {app_path!r} resolves to {resolved} "
                f"(approved roots={[str(item) for item in roots]})"
            ),
            category="app_path_escape",
            details={
                "app_path": str(app_path),
                "resolved": str(resolved),
                "approved_roots": [str(item) for item in roots],
            },
        )
    return resolved


def _parse_bundle_executable(app_path: Path) -> Path | None:
    if not (app_path.is_dir() and app_path.suffix == ".app"):
        return None
    macos_dir = app_path / "Contents" / "MacOS"
    names: list[str] = []
    info = app_path / "Contents" / "Info.plist"
    if info.is_file():
        try:
            with info.open("rb") as handle:
                payload = plistlib.load(handle)
            if isinstance(payload, dict):
                executable = payload.get("CFBundleExecutable")
                if isinstance(executable, str) and executable.strip():
                    names.append(executable.strip())
        except Exception:
            pass
    names.append(app_path.stem)
    for name in names:
        candidate = macos_dir / name
        if candidate.is_file():
            return candidate
    if macos_dir.is_dir():
        regular_files = [item for item in macos_dir.iterdir() if item.is_file()]
        if len(regular_files) == 1:
            return regular_files[0]
    return None


def _resolve_app_executable(app_path: Path) -> Path:
    if app_path.is_dir() and app_path.suffix == ".app":
        executable = _parse_bundle_executable(app_path)
        if executable is None:
            raise NativeAppError(
                (
                    "Fixture app bundle has no executable under "
                    f"Contents/MacOS: {app_path}"
                ),
                category="app_executable_missing",
                details={"app_path": str(app_path)},
            )
        return executable
    if app_path.is_file():
        return app_path
    raise NativeAppError(
        f"Fixture app path does not exist: {app_path}",
        category="app_missing",
        details={"app_path": str(app_path)},
    )


def build_native_app_env(
    run_dir: str | Path,
    *,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a minimal environment whose HOME/TMPDIR live inside ``run_dir``."""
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
    if extra_env is not None:
        for key, value in extra_env.items():
            env[str(key)] = str(value)
    return env


# -- Rooted Finder path containment ----------------------------------------


def _gui_root(run_dir: Path) -> Path:
    root = run_dir.resolve(strict=False)
    gui_root = root / GUI_SUBDIR
    if gui_root.is_symlink():
        raise NativeAppIsolationError(
            f"GUI root must not be a symlink: {gui_root}",
            category="finder_path_escape",
            details={"gui_root": str(gui_root)},
        )
    try:
        assert_within_sandbox(root, gui_root)
    except SandboxViolation as error:
        raise NativeAppIsolationError(
            f"GUI root escapes the run sandbox: {gui_root} ({error})",
            category="finder_path_escape",
            details={"gui_root": str(gui_root)},
        ) from error
    return gui_root


def validate_rooted_finder_path(
    run_dir: str | Path,
    candidate_path: str | Path,
) -> Path:
    """Resolve ``candidate_path`` and require it under ``<run_dir>/gui/``.

    Relative candidates are interpreted relative to ``<run_dir>/gui/``.
    Symlinks are resolved; any escape (``..`` traversal, absolute path
    outside, or symlink pointing outside the GUI root) raises
    :class:`NativeAppIsolationError`, which is also a
    :class:`PersonalTargetViolation` and ``ValueError``.
    """
    root = Path(run_dir).resolve(strict=False)
    gui_root = _gui_root(root)
    text = str(candidate_path)
    if "\x00" in text or not text.strip():
        raise NativeAppIsolationError(
            f"Invalid Finder path: {candidate_path!r}",
            category="finder_path_invalid",
        )
    raw = Path(text).expanduser()
    if not raw.is_absolute():
        raw = gui_root / raw
    try:
        resolved = raw.resolve(strict=False)
    except (OSError, RuntimeError) as error:
        raise NativeAppIsolationError(
            f"Unable to resolve Finder path {candidate_path!r}: {error}",
            category="finder_path_invalid",
            details={"candidate_path": text},
        ) from error

    try:
        assert_within_sandbox(root, resolved)
    except SandboxViolation as error:
        raise NativeAppIsolationError(
            (
                "Finder path escapes the run sandbox: "
                f"{candidate_path!r} resolves to {resolved}"
            ),
            category="finder_path_escape",
            details={
                "candidate_path": text,
                "resolved": str(resolved),
                "run_dir": str(root),
            },
        ) from error

    if resolved != gui_root and gui_root not in resolved.parents:
        raise NativeAppIsolationError(
            (
                "Finder path must stay strictly under <run_dir>/gui/: "
                f"{candidate_path!r} resolves to {resolved} "
                f"(gui_root={gui_root})"
            ),
            category="finder_path_escape",
            details={
                "candidate_path": text,
                "resolved": str(resolved),
                "gui_root": str(gui_root),
            },
        )
    return resolved


def validate_rooted_finder_paths(
    run_dir: str | Path,
    candidate_paths: Iterable[str | Path],
) -> list[Path]:
    return [
        validate_rooted_finder_path(run_dir, candidate)
        for candidate in candidate_paths
    ]


def guard_rooted_finder_operation(
    run_dir: str | Path,
    candidate_paths: str | Path | Iterable[str | Path],
    operation: Callable[[], Any],
) -> Any:
    """Validate Finder paths before and after ``operation()``."""
    if isinstance(candidate_paths, (str, os.PathLike)):
        candidates: list[str | Path] = [candidate_paths]
    else:
        candidates = list(candidate_paths)
    validate_rooted_finder_paths(run_dir, candidates)
    try:
        result = operation()
    except BaseException:
        # Still enforce containment after a failed operation before re-raising.
        validate_rooted_finder_paths(run_dir, candidates)
        raise
    validate_rooted_finder_paths(run_dir, candidates)
    return result


# -- Window bounds / crop containment --------------------------------------


def _require_finite_number(value: Any, *, label: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise NativeAppIsolationError(
            f"{label} must be a finite number: {value!r}",
            category="window_bounds_invalid",
            details={"field": label, "value": repr(value)},
        )
    if isinstance(value, float) and not math.isfinite(value):
        raise NativeAppIsolationError(
            f"{label} must be finite: {value!r}",
            category="window_bounds_invalid",
            details={"field": label, "value": repr(value)},
        )
    return value


def _parse_bounds(bounds: Any, *, label: str = "bounds") -> dict[str, int | float]:
    if isinstance(bounds, Mapping):
        if all(key in bounds for key in ("x", "y", "width", "height")):
            x = _require_finite_number(bounds["x"], label=f"{label}.x")
            y = _require_finite_number(bounds["y"], label=f"{label}.y")
            width = _require_finite_number(
                bounds["width"], label=f"{label}.width"
            )
            height = _require_finite_number(
                bounds["height"], label=f"{label}.height"
            )
        elif all(key in bounds for key in ("left", "top", "right", "bottom")):
            left = _require_finite_number(bounds["left"], label=f"{label}.left")
            top = _require_finite_number(bounds["top"], label=f"{label}.top")
            right = _require_finite_number(
                bounds["right"], label=f"{label}.right"
            )
            bottom = _require_finite_number(
                bounds["bottom"], label=f"{label}.bottom"
            )
            x, y = left, top
            width, height = right - left, bottom - top
        else:
            raise NativeAppIsolationError(
                f"{label} must contain x/y/width/height: {bounds!r}",
                category="window_bounds_invalid",
                details={"bounds": repr(bounds)},
            )
    elif isinstance(bounds, (tuple, list)) and len(bounds) == 4:
        x = _require_finite_number(bounds[0], label=f"{label}.x")
        y = _require_finite_number(bounds[1], label=f"{label}.y")
        width = _require_finite_number(bounds[2], label=f"{label}.width")
        height = _require_finite_number(bounds[3], label=f"{label}.height")
    else:
        raise NativeAppIsolationError(
            f"{label} must be a 4-tuple or mapping: {bounds!r}",
            category="window_bounds_invalid",
            details={"bounds": repr(bounds)},
        )
    if width <= 0 or height <= 0:
        raise NativeAppIsolationError(
            f"{label} must have positive width and height: {bounds!r}",
            category="window_bounds_invalid",
            details={"bounds": repr(bounds)},
        )
    return {"x": x, "y": y, "width": width, "height": height}


def _bounds_right(bounds: Mapping[str, Any]) -> int | float:
    return bounds["x"] + bounds["width"]


def _bounds_bottom(bounds: Mapping[str, Any]) -> int | float:
    return bounds["y"] + bounds["height"]


def crop_window_bounds(
    screen_bounds: Any,
    window_bounds: Any,
) -> dict[str, int | float]:
    """Clamp the owned window bounds to the visible screen rectangle.

    The returned crop never expands beyond either the owned window or the
    screen, so visual observations cannot include the personal desktop.
    """
    screen = _parse_bounds(screen_bounds, label="screen_bounds")
    window = _parse_bounds(window_bounds, label="window_bounds")
    left = max(screen["x"], window["x"])
    top = max(screen["y"], window["y"])
    right = min(_bounds_right(screen), _bounds_right(window))
    bottom = min(_bounds_bottom(screen), _bounds_bottom(window))
    if right <= left or bottom <= top:
        raise NativeAppIsolationError(
            (
                "Owned window does not intersect the screen bounds: "
                f"window={window} screen={screen}"
            ),
            category="window_crop_empty",
            details={"screen_bounds": screen, "window_bounds": window},
        )
    return {
        "x": left,
        "y": top,
        "width": right - left,
        "height": bottom - top,
    }


def validate_window_crop(
    screen_bounds: Any,
    window_bounds: Any,
    crop_bounds: Any = None,
) -> dict[str, int | float]:
    """Validate that ``crop_bounds`` stays inside the owned window screen crop.

    When ``crop_bounds`` is omitted, the clamped window crop is returned.
    Any crop extending beyond the owned window (into the desktop) or beyond
    the screen raises :class:`NativeAppIsolationError`.
    """
    allowed = crop_window_bounds(screen_bounds, window_bounds)
    if crop_bounds is None:
        return allowed
    crop = _parse_bounds(crop_bounds, label="crop_bounds")
    allowed_right = _bounds_right(allowed)
    allowed_bottom = _bounds_bottom(allowed)
    crop_right = _bounds_right(crop)
    crop_bottom = _bounds_bottom(crop)
    if (
        crop["x"] < allowed["x"]
        or crop["y"] < allowed["y"]
        or crop_right > allowed_right
        or crop_bottom > allowed_bottom
    ):
        raise NativeAppIsolationError(
            (
                "Visual crop leaks outside the owned window bounds: "
                f"crop={crop} allowed={allowed}"
            ),
            category="window_crop_leak",
            details={"crop_bounds": crop, "allowed_bounds": allowed},
        )
    return crop


# -- Session ---------------------------------------------------------------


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


class OwnedNativeAppSession:
    """Owns one fixture app process group, its AX PID checks, and windows."""

    def __init__(
        self,
        run_dir: str | Path,
        app_path: str | Path | None = None,
        *,
        approved_app_roots: Iterable[str | Path] | None = None,
        process_factory: Callable[[Sequence[str], Mapping[str, str], Path], Any] | None = None,
        killpg_fn: Callable[[int, int], Any] | None = None,
        extra_env: Mapping[str, str] | None = None,
        args: Sequence[str] = (),
        grace_s: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.run_dir = Path(run_dir).resolve(strict=False)
        self._approved_app_roots_arg = approved_app_roots
        self.approved_app_roots = _normalize_approved_app_roots(
            self.run_dir, approved_app_roots
        )
        self._process_factory = process_factory
        self._killpg = killpg_fn or os.killpg
        self._extra_env = dict(extra_env or {})
        self.args = tuple(str(arg) for arg in args)
        self.grace_s = float(grace_s)
        self._sleep = sleep_fn
        self._clock = clock_fn

        self.owned_pids: set[int] = set()
        self.owned_pgids: set[int] = set()
        self.owned_windows: dict[str, dict[str, int | float]] = {}
        self._processes: dict[int, Any] = {}
        self._process_pgids: dict[int, int] = {}
        self.app_path: Path | None = None
        if app_path is not None:
            self.app_path = validate_fixture_app_path(
                self.run_dir,
                app_path,
                approved_app_roots=self._approved_app_roots_arg,
            )
        self.launched_pid: int | None = None
        self.launch_argv: list[str] = []
        self.launch_env: dict[str, str] = {}

    # -- launch ---------------------------------------------------------------

    def _default_process_factory(
        self,
        argv: Sequence[str],
        env: Mapping[str, str],
        cwd: Path,
    ) -> Any:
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

    def _prepare_run_subdirs(self) -> None:
        for relative in _RUN_SUBDIRS:
            target = self.run_dir / relative
            if target.is_symlink():
                raise NativeAppIsolationError(
                    f"Run subdirectory must not be a symlink: {target}",
                    category="run_dir_escape",
                    details={"path": str(target)},
                )
            try:
                assert_within_sandbox(self.run_dir, target)
            except SandboxViolation as error:
                raise NativeAppIsolationError(
                    f"Run subdirectory escapes sandbox: {target} ({error})",
                    category="run_dir_escape",
                    details={"path": str(target)},
                ) from error
            target.mkdir(parents=True, exist_ok=True)

    def launch(self) -> int:
        if self.app_path is None:
            raise NativeAppError(
                "app_path is required before launch()",
                category="not_configured",
            )
        # Re-validate in case the path or a parent symlink changed pre-launch.
        resolved_app = validate_fixture_app_path(
            self.run_dir,
            self.app_path,
            approved_app_roots=self._approved_app_roots_arg,
        )
        self.app_path = resolved_app
        executable = _resolve_app_executable(resolved_app)

        self._prepare_run_subdirs()
        argv = [str(executable), *self.args]
        env = build_native_app_env(self.run_dir, extra_env=self._extra_env)
        self.launch_argv = list(argv)
        self.launch_env = dict(env)
        factory = self._process_factory or self._default_process_factory
        try:
            process = factory(argv, env, self.run_dir / GUI_SUBDIR)
        except NativeAppError:
            raise
        except OSError as error:
            raise NativeAppError(
                f"Failed to launch fixture app: {error}",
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
            raise NativeAppError(
                f"Fixture app process has invalid pid: {pid!r}",
                category="launch_failed",
            ) from error
        if pid_int <= 1:
            raise NativeAppError(
                f"Fixture app process pid is unsafe: {pid_int}",
                category="launch_failed",
            )
        self._processes[pid_int] = process
        self._process_pgids[pid_int] = pid_int
        self.owned_pids.add(pid_int)
        self.owned_pgids.add(pid_int)
        self.launched_pid = pid_int
        return pid_int

    # -- PID / AX ownership ---------------------------------------------------

    def assert_ax_pid_owned(self, observed_pid: int) -> int:
        """Require an AX target PID to belong strictly to ``owned_pids``."""
        if isinstance(observed_pid, bool) or not isinstance(observed_pid, int):
            raise PersonalTargetViolation(
                f"AX target PID must be an integer: {observed_pid!r}",
                category="foreign_pid",
                details={
                    "observed_pid": repr(observed_pid),
                    "owned_pids": sorted(self.owned_pids),
                },
            )
        if observed_pid <= 1 or observed_pid not in self.owned_pids:
            raise PersonalTargetViolation(
                (
                    f"AX target PID {observed_pid} is not owned by this "
                    f"session (owned={sorted(self.owned_pids)})"
                ),
                category="foreign_pid",
                details={
                    "observed_pid": observed_pid,
                    "owned_pids": sorted(self.owned_pids),
                },
            )
        return observed_pid

    def guarded_ax_action(
        self,
        observed_pid: int,
        action: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Verify PID ownership before invoking an AX/UI action."""
        self.assert_ax_pid_owned(observed_pid)
        return action(*args, **kwargs)

    # -- Finder path helpers --------------------------------------------------

    def validate_finder_path(self, candidate_path: str | Path) -> Path:
        return validate_rooted_finder_path(self.run_dir, candidate_path)

    def guard_finder_operation(
        self,
        candidate_paths: str | Path | Iterable[str | Path],
        operation: Callable[[], Any],
    ) -> Any:
        return guard_rooted_finder_operation(
            self.run_dir, candidate_paths, operation
        )

    # -- Window ownership / crop ----------------------------------------------

    def register_owned_window(
        self, window_id: str, window_bounds: Any
    ) -> dict[str, int | float]:
        if not window_id:
            raise NativeAppIsolationError(
                "window_id is required",
                category="window_bounds_invalid",
            )
        bounded = _parse_bounds(window_bounds, label="window_bounds")
        self.owned_windows[str(window_id)] = bounded
        return dict(bounded)

    def assert_window_owned(self, window_id: str) -> dict[str, int | float]:
        if window_id not in self.owned_windows:
            raise PersonalTargetViolation(
                f"Window {window_id!r} is not owned by this session",
                category="foreign_window",
                details={
                    "window_id": window_id,
                    "owned_windows": sorted(self.owned_windows),
                },
            )
        return self.owned_windows[window_id]

    def validate_owned_window_crop(
        self,
        window_id: str,
        screen_bounds: Any,
        crop_bounds: Any = None,
        *,
        window_bounds: Any = None,
    ) -> dict[str, int | float]:
        stored = self.assert_window_owned(window_id)
        if window_bounds is not None:
            declared = _parse_bounds(window_bounds, label="window_bounds")
            if declared != stored:
                raise PersonalTargetViolation(
                    (
                        f"Window bounds mismatch for owned window {window_id!r}: "
                        f"{declared} != {stored}"
                    ),
                    category="window_bounds_mismatch",
                    details={
                        "window_id": window_id,
                        "declared": declared,
                        "stored": stored,
                    },
                )
        return validate_window_crop(screen_bounds, stored, crop_bounds)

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

    def teardown(self) -> dict[str, Any]:
        """Terminate only owned fixture app PIDs/PGIDs (SIGTERM → SIGKILL)."""
        report: dict[str, Any] = {
            "terminated_pids": [],
            "still_alive_pids": [],
            "signals_sent": [],
            "per_process": {},
        }
        for pid in sorted(self._processes):
            process = self._processes.get(pid)
            pgid = self._process_pgids.get(pid, pid)
            signals: list[str] = []
            if _process_alive(process) and pgid in self.owned_pgids and pgid > 1:
                if _signal_owned_pgid(self._killpg, pgid, signal.SIGTERM):
                    signals.append("SIGTERM")
                    report["signals_sent"].append("SIGTERM")
                if not self._wait_for_exit(process, self.grace_s):
                    if _signal_owned_pgid(self._killpg, pgid, signal.SIGKILL):
                        signals.append("SIGKILL")
                        report["signals_sent"].append("SIGKILL")
                    self._wait_for_exit(
                        process, min(0.5, max(0.05, self.grace_s))
                    )
            alive = _process_alive(process)
            if alive:
                report["still_alive_pids"].append(pid)
            else:
                report["terminated_pids"].append(pid)
            report["per_process"][str(pid)] = {
                "pgid": pgid,
                "signals_sent": signals,
                "still_alive": alive,
            }
            self._processes.pop(pid, None)
            self._process_pgids.pop(pid, None)
            self.owned_pids.discard(pid)
            self.owned_pgids.discard(pgid)
        # Clear any remaining owned records; no unowned PID is ever signalled.
        self.owned_pids.clear()
        self.owned_pgids.clear()
        self.owned_windows.clear()
        self.launched_pid = None
        return report

    def abort(self) -> dict[str, Any]:
        return self.teardown()

    def __enter__(self) -> OwnedNativeAppSession:
        self.launch()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.teardown()
