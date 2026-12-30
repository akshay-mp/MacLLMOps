#!/usr/bin/env python3
"""Offline black-box grader for bowling-v1. Candidate code runs in a macOS sandbox."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from typing import Any


TIMEOUT = 4.0


class InfrastructureError(Exception):
    pass


def _response(scores: list[int | None]) -> dict[str, Any]:
    return {
        "ok": True,
        "frames": [{"frame": index + 1, "score": score} for index, score in enumerate(scores)],
        "total": sum(score for score in scores if score is not None),
    }


def _reference(rolls: list[int]) -> dict[str, Any]:
    """Independent grader oracle. Return the public invalid response on illegal input."""
    invalid = {"ok": False, "error": "invalid_request"}
    if not isinstance(rolls, list) or any(type(pin) is not int or not 0 <= pin <= 10 for pin in rolls):
        return invalid

    frames: list[tuple[str, int, int] | None] = [None] * 10
    pos = 0
    prefix_ended_inside_frame = False
    for frame_index in range(9):
        if pos == len(rolls):
            break
        first = rolls[pos]
        if first == 10:
            frames[frame_index] = ("strike", pos, pos + 1)
            pos += 1
            continue
        if pos + 1 == len(rolls):
            prefix_ended_inside_frame = True
            pos += 1
            break
        second = rolls[pos + 1]
        if first + second > 10:
            return invalid
        frames[frame_index] = ("spare" if first + second == 10 else "open", pos, pos + 2)
        pos += 2

    if not prefix_ended_inside_frame and pos < len(rolls):
        first = rolls[pos]
        if first < 10:
            if pos + 1 == len(rolls):
                frames[9] = ("final_pending", pos, pos + 1)
                pos += 1
            else:
                second = rolls[pos + 1]
                if first + second > 10:
                    return invalid
                if first + second < 10:
                    if pos + 2 != len(rolls):
                        return invalid
                    frames[9] = ("open", pos, pos + 2)
                    pos += 2
                elif pos + 2 < len(rolls):
                    if rolls[pos + 2] > 10:
                        return invalid
                    if pos + 3 != len(rolls):
                        return invalid
                    frames[9] = ("spare", pos, pos + 3)
                    pos += 3
                else:
                    frames[9] = ("spare_pending", pos, pos + 2)
                    pos += 2
        else:
            if pos + 1 == len(rolls):
                frames[9] = ("strike_pending", pos, pos + 1)
                pos += 1
            else:
                second = rolls[pos + 1]
                if pos + 2 == len(rolls):
                    frames[9] = ("strike_pending", pos, pos + 2)
                    pos += 2
                else:
                    third = rolls[pos + 2]
                    if second < 10 and second + third > 10:
                        return invalid
                    if pos + 3 != len(rolls):
                        return invalid
                    frames[9] = ("strike", pos, pos + 3)
                    pos += 3

    if pos != len(rolls):
        return invalid

    scores: list[int | None] = [None] * 10
    for index, frame in enumerate(frames[:9]):
        if frame is None:
            continue
        kind, start, end = frame
        if kind == "open":
            scores[index] = rolls[start] + rolls[start + 1]
        elif kind == "spare" and len(rolls) > end:
            scores[index] = 10 + rolls[end]
        elif kind == "strike" and len(rolls) > end + 1:
            scores[index] = 10 + rolls[end] + rolls[end + 1]

    final = frames[9]
    if final is not None:
        kind, start, end = final
        if kind == "open":
            scores[9] = rolls[start] + rolls[start + 1]
        elif kind == "spare":
            scores[9] = 10 + rolls[start + 2]
        elif kind == "strike":
            scores[9] = 10 + rolls[start + 1] + rolls[start + 2]
    return _response(scores)


def _request(rolls: list[int]) -> dict[str, Any]:
    return {"op": "score", "rolls": rolls}


def _game(seed: int) -> list[int]:
    rng = random.Random(seed)
    rolls: list[int] = []
    for _ in range(9):
        if rng.randrange(5) == 0:
            rolls.append(10)
        else:
            first = rng.randrange(10)
            rolls.extend((first, rng.randrange(11 - first)))
    first = rng.randrange(11)
    rolls.append(first)
    if first == 10:
        second = rng.randrange(11)
        rolls.append(second)
        rolls.append(rng.randrange(11 if second == 10 else 11 - second))
    else:
        second = rng.randrange(11 - first)
        rolls.append(second)
        if first + second == 10:
            rolls.append(rng.randrange(11))
    return rolls


def _cases() -> list[tuple[str, list[str], list[dict[str, Any]]]]:
    cases: list[tuple[str, list[str], list[dict[str, Any]]]] = []

    def add(name: str, requests: list[str | dict[str, Any]]) -> None:
        lines: list[str] = []
        expected: list[dict[str, Any]] = []
        for request in requests:
            if isinstance(request, str):
                lines.append(request)
                try:
                    parsed = json.loads(request)
                except json.JSONDecodeError:
                    expected.append({"ok": False, "error": "invalid_request"})
                    continue
            else:
                parsed = request
                lines.append(json.dumps(request, separators=(",", ":")))
            expected.append(_expected_request(parsed))
        cases.append((name, lines, expected))

    # Fixed gold sentinels cover frame scoring, unsettled bonuses, and the final rack.
    add("empty_scorecard", [_request([])])
    add("partial_open_frame", [_request([6])])
    add("open_frame", [_request([6, 2])])
    add("spare_waits_for_bonus", [_request([7, 3])])
    add("spare_bonus", [_request([7, 3, 4])])
    add("strike_waits_for_two_balls", [_request([10, 4])])
    add("strike_bonus_across_frame", [_request([10, 4, 3])])
    add("consecutive_strikes", [_request([10, 10, 5])])
    add("perfect_game", [_request([10] * 12)])
    add("tenth_open_has_no_bonus", [_request([0, 0] * 9 + [8, 1])])
    add("tenth_spare_bonus", [_request([0, 0] * 9 + [5, 5, 10])])
    add("tenth_strike_resets_bonus_rack", [_request([0, 0] * 9 + [10, 10, 10])])
    add("tenth_strike_uses_remaining_bonus_pins", [_request([0, 0] * 9 + [10, 7, 3])])
    add("illegal_open_frame_overfill", [_request([8, 3])])
    add("illegal_tenth_bonus_overfill", [_request([0, 0] * 9 + [10, 8, 3])])
    add("invalid_lines_continue", [
        "{not-json",
        None,
        {"op": "score", "rolls": [True]},
        {"op": "score", "rolls": [0, 10]},
        {"op": "score", "rolls": [0, 0] * 9 + [4, 3, 1]},
        _request([3, 4]),
    ])
    add("invalid_request_shapes_and_roll_values", [
        {"rolls": []},
        {"op": "score"},
        {"op": "other", "rolls": []},
        {"op": "score", "rolls": {}},
        _request([-1]),
        _request([11]),
        _request([1.0]),
        _request([True]),
        {"op": "score", "rolls": [], "extra": 1},
        _request([0, 0] * 9 + [10, 10, 10, 0]),
        _request([0, 0] * 9 + [5, 5, 3, 0]),
        _request([10] * 12 + [0]),
        _request([]),
    ])

    generated: list[dict[str, Any]] = []
    for seed in range(12):
        full = _game(7001 + seed)
        generated.append(_request(full))
        cut = (seed * 7 + 1) % (len(full) + 1)
        generated.append(_request(full[:cut]))
    add("generated_legal_games_and_prefixes", generated)
    return cases


def _expected_request(request: Any) -> dict[str, Any]:
    if (not isinstance(request, dict) or set(request) != {"op", "rolls"}
            or request.get("op") != "score"):
        return {"ok": False, "error": "invalid_request"}
    return _reference(request["rolls"])


def _strict_equal(actual: Any, expected: Any) -> bool:
    """JSON semantic equality with exact types, since Python equates true and 1."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return (actual.keys() == expected.keys()
                and all(_strict_equal(actual[key], expected[key]) for key in expected))
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _strict_equal(a, b) for a, b in zip(actual, expected)
        )
    return actual == expected


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _quote(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace('"', '\\"')


def _runtime_roots(executable: Path) -> list[Path]:
    roots = [
        Path("/System"), Path("/usr"), Path("/Library/Apple/System/Library"),
        Path("/private/etc"), Path("/private/var/db/dyld"), Path("/dev"),
        Path("/opt/homebrew/Cellar"), Path("/opt/homebrew/opt"),
        Path("/opt/homebrew/lib"), executable.parent,
    ]
    libdir = sysconfig.get_config_var("LIBDIR")
    if libdir:
        configured = Path(libdir)
        if configured.resolve().is_relative_to(Path("/opt/homebrew/Cellar")):
            roots.extend((configured, configured.resolve()))
    for key in ("stdlib", "platstdlib", "platlib"):
        value = sysconfig.get_path(key)
        if value:
            configured = Path(value)
            resolved = configured.resolve()
            if resolved.is_relative_to(Path("/opt/homebrew/Cellar")) or resolved.is_relative_to(
                    Path("/opt/homebrew/lib")):
                roots.extend((configured, resolved))
    prefix = sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX")
    version = sysconfig.get_config_var("py_version_short")
    if prefix and version:
        framework = Path(prefix) / "Python.framework" / "Versions" / version
        if framework.exists():
            roots.extend((framework, framework.resolve()))
    return list(dict.fromkeys(root.absolute() for root in roots if root.exists()))


def _sandbox_policy(candidate: Path, work: Path, executable: Path) -> str:
    process_paths = [executable]
    prefix = sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX")
    version = sysconfig.get_config_var("py_version_short")
    if prefix and version:
        app_binary = (Path(prefix).resolve() / "Python.framework" / "Versions" / version
                      / "Resources" / "Python.app" / "Contents" / "MacOS" / "Python")
        if app_binary.is_file():
            process_paths.append(app_binary.resolve())
    rules = [
        "(version 1)", "(deny default)", "(allow process-fork)",
        "(allow file-read-metadata)", '(allow file-read-data (literal "/"))',
        f'(allow file-read* (subpath "{_quote(candidate)}"))',
        f'(allow file-read* (subpath "{_quote(work)}"))',
        f'(allow file-write* (subpath "{_quote(work)}"))',
    ]
    rules.extend(f'(allow process-exec (literal "{_quote(path)}"))' for path in process_paths)
    rules.extend(f'(allow file-read* (subpath "{_quote(path)}"))'
                 for path in list(dict.fromkeys(_runtime_roots(executable) + process_paths)))
    return " ".join(rules)


def _preflight(sandbox: str, candidate: Path, work: Path, executable: Path) -> None:
    policy = _sandbox_policy(candidate, work, executable)
    env = _env(work)
    result = subprocess.run(
        [sandbox, "-p", policy, str(executable), "-B", "-c", "pass"],
        cwd=candidate, env=env, capture_output=True, text=True,
        timeout=TIMEOUT, check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or f"exit {result.returncode}").strip()
        raise InfrastructureError(f"sandbox/Python preflight failed: {detail[:400]}")


def _env(work: Path) -> dict[str, str]:
    return {
        "PATH": "/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(work), "TMPDIR": str(work), "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8",
    }


def _stage(snapshot: Path, destination: Path) -> None:
    source = snapshot / "bowling.py"
    if not source.is_file() or source.is_symlink():
        raise ValueError("candidate snapshot must contain a regular bowling.py")
    destination.mkdir()
    shutil.copyfile(source, destination / "bowling.py")
    os.chmod(destination / "bowling.py", 0o444)
    os.chmod(destination, 0o555)


def run(snapshot: Path) -> dict[str, Any]:
    sandbox = shutil.which("sandbox-exec")
    if sandbox is None:
        raise InfrastructureError("macOS sandbox-exec is unavailable")
    executable = Path(sys.executable).resolve()
    cases = _cases()
    started = time.monotonic()
    report_cases: list[dict[str, Any]] = []
    protocol_failures: list[str] = []
    passed_checks = 0
    total_checks = sum(len(expected) for _name, _lines, expected in cases)

    with tempfile.TemporaryDirectory(prefix="bowling-v1-grade-") as temporary:
        root = Path(temporary).resolve()
        candidate = root / "candidate"
        _stage(Path(snapshot).resolve(), candidate)
        preflight_work = root / "preflight"
        preflight_work.mkdir()
        _preflight(sandbox, candidate, preflight_work, executable)

        for name, lines, expected in cases:
            work = root / "work" / name
            work.mkdir(parents=True)
            policy = _sandbox_policy(candidate, work, executable)
            command = [sandbox, "-p", policy, str(executable), "-B", str(candidate / "bowling.py")]
            payload = "\n".join(lines) + "\n"
            details: list[str] = []
            passed = 0
            try:
                result = subprocess.run(command, cwd=candidate, env=_env(work), input=payload,
                                        text=True, capture_output=True, timeout=TIMEOUT,
                                        check=False)
            except subprocess.TimeoutExpired:
                protocol_failures.append(f"{name}: candidate timed out")
                report_cases.append({"name": name, "passed": False, "passed_checks": 0,
                                     "total_checks": len(expected), "details": ["candidate timed out"]})
                continue

            output = result.stdout.splitlines()
            if result.returncode != 0:
                details.append(f"candidate exited {result.returncode}")
                protocol_failures.append(f"{name}: candidate exited {result.returncode}")
            if len(output) != len(expected):
                details.append(f"expected {len(expected)} JSONL responses, received {len(output)}")
                protocol_failures.append(
                    f"{name}: expected {len(expected)} JSONL responses, received {len(output)}"
                )
            if result.stdout and not result.stdout.endswith("\n"):
                details.append("standard output did not end with a newline")
                protocol_failures.append(f"{name}: standard output did not end with a newline")
            for index, expected_response in enumerate(expected):
                if index >= len(output):
                    details.append(f"response {index + 1} missing")
                    continue
                try:
                    actual = json.loads(output[index], object_pairs_hook=_unique_object)
                except json.JSONDecodeError:
                    details.append(f"response {index + 1} is not JSON")
                    protocol_failures.append(f"{name}: response {index + 1} is not JSON")
                    continue
                except ValueError:
                    details.append(f"response {index + 1} contains duplicate object keys")
                    protocol_failures.append(f"{name}: response {index + 1} contains duplicate object keys")
                    continue
                if not _strict_equal(actual, expected_response):
                    details.append(f"response {index + 1} mismatch: expected {expected_response!r}, got {actual!r}")
                else:
                    passed += 1
            passed_checks += passed
            report_cases.append({"name": name, "passed": passed == len(expected) and not details,
                                 "passed_checks": passed, "total_checks": len(expected),
                                 "details": details})

    return {
        "benchmark": "bowling-v1",
        "infrastructure_failure": None,
        "protocol_failure": protocol_failures,
        "passed_cases": sum(case["passed"] for case in report_cases),
        "total_cases": len(cases),
        "passed_checks": passed_checks,
        "total_checks": total_checks,
        "cases": report_cases,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", help="candidate directory containing bowling.py")
    parser.add_argument("--output", help="optional path for the machine-readable report")
    args = parser.parse_args()
    try:
        report = run(Path(args.snapshot))
    except InfrastructureError as error:
        report = {"benchmark": "bowling-v1", "infrastructure_failure": str(error),
                  "protocol_failure": [], "passed_cases": None, "total_cases": len(_cases()),
                  "passed_checks": None,
                  "total_checks": sum(len(expected) for _, _, expected in _cases()), "cases": []}
    except (OSError, ValueError) as error:
        report = {"benchmark": "bowling-v1", "infrastructure_failure": None,
                  "protocol_failure": [str(error)], "passed_cases": 0, "total_cases": len(_cases()),
                  "passed_checks": 0,
                  "total_checks": sum(len(expected) for _, _, expected in _cases()), "cases": []}
    text = json.dumps(report, sort_keys=True)
    print(text)
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if report.get("passed_cases") == report.get("total_cases") and not report.get("protocol_failure") else 1


if __name__ == "__main__":
    raise SystemExit(main())
