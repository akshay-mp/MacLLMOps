"""Execute frozen check programs with a narrow, offline macOS sandbox."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import signal
import shutil
import stat
import subprocess
import sysconfig
import tempfile
from threading import Thread
from typing import Any


_IGNORED_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache"}


def _relative(path: str) -> str:
    candidate = PurePosixPath(path.replace("\\", "/"))
    if candidate.is_absolute() or not candidate.parts or any(
        part in {"", ".", ".."} for part in candidate.parts
    ):
        raise ValueError(f"Unsafe check path: {path!r}")
    return candidate.as_posix()


def _inside(root: Path, relative: str) -> Path:
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Check path escapes its workspace: {relative!r}")
    return resolved


def _runtime_read_roots(executable: Path) -> list[Path]:
    roots = [
        Path("/System"),
        Path("/usr"),
        Path("/Library/Apple/System/Library"),
        Path("/private/etc"),
        Path("/private/var/db/dyld"),
        Path("/dev"),
        Path("/opt/homebrew/Cellar"),
        Path("/opt/homebrew/opt"),
        Path("/opt/homebrew/lib"),
        executable.parent,
    ]
    for key in ("LIBDIR",):
        value = sysconfig.get_config_var(key)
        if value:
            configured = Path(value)
            candidate = configured.resolve()
            if candidate.is_relative_to(Path("/opt/homebrew/Cellar")):
                roots.extend((configured, candidate))
    framework_prefix = sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX")
    version = sysconfig.get_config_var("py_version_short")
    if framework_prefix and version:
        framework_version = Path(framework_prefix) / "Python.framework" / "Versions" / version
        if framework_version.exists():
            roots.extend((framework_version, framework_version.resolve()))
    for key in ("stdlib", "platstdlib", "platlib"):
        value = sysconfig.get_path(key)
        if value:
            configured = Path(value)
            candidate = configured.resolve()
            if candidate.is_relative_to(Path("/opt/homebrew/Cellar")) or candidate.is_relative_to(
                Path("/opt/homebrew/lib")
            ):
                roots.extend((configured, candidate))
    return list(dict.fromkeys(path.absolute() for path in roots if path.exists()))


def _quote(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace('"', '\\"')


def _process_executables(executable: Path) -> list[Path]:
    paths = [executable]
    if executable.name.startswith("python"):
        framework_prefix = sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX")
        version = sysconfig.get_config_var("py_version_short")
        if framework_prefix and version:
            app_binary = (
                Path(framework_prefix).resolve()
                / "Python.framework"
                / "Versions"
                / version
                / "Resources"
                / "Python.app"
                / "Contents"
                / "MacOS"
                / "Python"
            )
            if app_binary.is_file():
                paths.append(app_binary.resolve())
    return list(dict.fromkeys(paths))


def _executable(argv: list[str]) -> Path:
    if (
        not isinstance(argv, list)
        or not argv
        or any(not isinstance(argument, str) for argument in argv)
        or not argv[0]
    ):
        raise ValueError("Check argv must start with an executable.")
    resolved = shutil.which(argv[0])
    if resolved is None:
        raise FileNotFoundError(f"Check executable is not installed: {argv[0]}")
    executable = Path(resolved).resolve()
    allowed_roots = (Path("/System"), Path("/usr"), Path("/bin"), Path("/sbin"), Path("/opt/homebrew"))
    if not any(executable.is_relative_to(root) for root in allowed_roots):
        raise ValueError(f"Check executable is outside system and Homebrew runtimes: {executable}")
    return executable


def _sandbox_policy(root: Path, executable: Path) -> str:
    process_executables = _process_executables(executable)
    rules = [
        "(version 1)",
        "(deny default)",
        # subprocess.run uses fork/exec on supported Homebrew Python builds.
        # The only executable targets remain the exact Python runtime below.
        "(allow process-fork)",
        "(allow file-read-metadata)",
        '(allow file-read-data (literal "/"))',
        f'(allow file-read* (subpath "{_quote(root)}"))',
        f'(allow file-write* (subpath "{_quote(root)}"))',
    ]
    null_device = Path("/dev/null")
    for device in dict.fromkeys((null_device, null_device.resolve())):
        try:
            if stat.S_ISCHR(device.stat().st_mode):
                rules.append(f'(allow file-write* (literal "{_quote(device)}"))')
        except OSError:
            continue
    rules.extend(
        f'(allow process-exec (literal "{_quote(path)}"))'
        for path in process_executables
    )
    rules.extend(
        f'(allow file-read* (subpath "{_quote(path)}"))'
        for path in list(dict.fromkeys(_runtime_read_roots(executable) + process_executables))
    )
    return " ".join(rules)


def _run_owned_process_group(
    command: list[str], *, cwd: Path, env: dict[str, str], timeout: float
) -> tuple[int, str, str, bool]:
    """Run one check and reap its process group, including children it left behind."""
    output_limit = 12000
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    tails = {"stdout": bytearray(), "stderr": bytearray()}

    def drain(name: str, stream) -> None:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                return
            tail = tails[name]
            tail.extend(chunk)
            if len(tail) > output_limit:
                del tail[:-output_limit]

    assert process.stdout is not None and process.stderr is not None
    readers = [
        Thread(target=drain, args=("stdout", process.stdout), daemon=True),
        Thread(target=drain, args=("stderr", process.stderr), daemon=True),
    ]
    for reader in readers:
        reader.start()
    timed_out = False
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        # start_new_session makes the verifier the unique process-group leader.
        # Kill the group even after normal leader exit to prevent orphaned tools.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            # Never leave the owned verifier itself running on a timeout.
            if timed_out:
                process.kill()
    if timed_out:
        process.wait()
    for reader in readers:
        reader.join()
    process.stdout.close()
    process.stderr.close()
    stdout = bytes(tails["stdout"]).decode("utf-8", errors="replace")
    stderr = bytes(tails["stderr"]).decode("utf-8", errors="replace")
    return process.returncode, stdout, stderr, timed_out


def run_frozen_check(
    spec: dict[str, Any], snapshot: Path, check_work: Path
) -> dict[str, Any]:
    """Run a frozen argv check with access limited to staged inputs and its runtime."""
    sandbox_exec = shutil.which("sandbox-exec")
    if sandbox_exec is None:
        return _error("Sandboxed argv checks require macOS sandbox-exec.")

    try:
        argv_spec = spec.get("argv", [])
        executable = _executable(argv_spec)
        check_work.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="check-", dir=check_work)).resolve()
        work = root / "project"
        source_root = snapshot.resolve()
        for current, directories, files in os.walk(source_root, followlinks=False):
            directories[:] = [name for name in directories if name not in _IGNORED_DIRS]
            for name in directories + files:
                item = Path(current) / name
                if item.is_symlink() and not item.resolve(strict=True).is_relative_to(source_root):
                    raise ValueError(f"Project symlink escapes check snapshot: {item}")
        shutil.copytree(
            source_root,
            work,
            ignore=shutil.ignore_patterns(*_IGNORED_DIRS),
            symlinks=False,
        )
        for current, directories, files in os.walk(work, followlinks=False):
            for name in directories + files:
                item = Path(current) / name
                if item.is_symlink() and not item.resolve(strict=True).is_relative_to(work):
                    raise ValueError(f"Project symlink escapes check snapshot: {item}")

        check_dir = root / "checks"
        check_dir.mkdir()
        file_map = spec.get("files", {})
        if not isinstance(file_map, dict):
            raise ValueError("Check files must be an object mapping paths to text.")
        for filename, content in file_map.items():
            target = _inside(check_dir, _relative(str(filename)))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(content), encoding="utf-8")

        replacements = {"{check_dir}": str(check_dir), "{project_dir}": str(work)}
        argv = []
        for argument in argv_spec:
            value = str(argument)
            for marker, replacement in replacements.items():
                value = value.replace(marker, replacement)
            argv.append(value)
        argv[0] = str(executable)

        cwd_value = spec.get("cwd", ".")
        working_directory = work if cwd_value == "." else _inside(work, _relative(str(cwd_value)))
        if not working_directory.is_dir():
            raise ValueError(f"Check working directory is missing: {cwd_value!r}")

        env = {
            "PATH": "/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": str(root),
            "TMPDIR": str(root),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HARNESS_CHECK_DIR": str(check_dir),
            "HARNESS_PROJECT_DIR": str(work),
        }
        supplied_env = spec.get("env", {})
        if not isinstance(supplied_env, dict):
            raise ValueError("Check env must be an object.")
        reserved = {"PATH", "HOME", "TMPDIR", "PYTHONPATH", "PYTHONHOME", "DYLD_LIBRARY_PATH"}
        if reserved & set(supplied_env):
            raise ValueError("Check env cannot replace sandbox runtime variables.")
        env.update({str(key): str(value) for key, value in supplied_env.items()})

        returncode, stdout, stderr, timed_out = _run_owned_process_group(
            [sandbox_exec, "-p", _sandbox_policy(root, executable), *argv],
            cwd=working_directory,
            env=env,
            timeout=float(spec.get("timeout_seconds", 120)),
        )
        if timed_out:
            return {
                "passed": False,
                "exit_code": None,
                "stdout": stdout[-12000:],
                "stderr": "Check timed out.",
                "evidence": {"timeout": True, "sandboxed": True},
                "execution_error": False,
            }
        terminated_by_signal = returncode < 0
        sandbox_setup_failed = (
            returncode == 71
            and stderr.startswith("sandbox-exec: sandbox_apply:")
        )
        return {
            "passed": returncode == 0,
            "exit_code": returncode,
            "stdout": stdout[-12000:],
            "stderr": stderr[-12000:] or (
                f"Check process terminated by signal {-returncode}."
                if terminated_by_signal
                else ""
            ),
            "evidence": {
                "sandboxed": not sandbox_setup_failed,
                "network": "denied" if not sandbox_setup_failed else "not established",
                "environment": "sanitized",
                **({"signal": -returncode} if terminated_by_signal else {}),
                **({"sandbox_setup_failed": True} if sandbox_setup_failed else {}),
            },
            "execution_error": terminated_by_signal or sandbox_setup_failed,
        }
    except (OSError, ValueError, KeyError, TypeError) as error:
        return _error(str(error))
    finally:
        if "root" in locals():
            shutil.rmtree(root, ignore_errors=True)


def _error(message: str) -> dict[str, Any]:
    return {
        "passed": False,
        "exit_code": None,
        "stdout": "",
        "stderr": message,
        "evidence": {},
        "execution_error": True,
    }
