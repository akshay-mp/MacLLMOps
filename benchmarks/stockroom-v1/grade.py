#!/usr/bin/env python3
"""Black-box, offline grader for the stockroom-v1 benchmark."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import selectors
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor


TIMEOUT_SECONDS = 5.0


class CheckFailure(Exception):
    pass


class SandboxUnavailable(Exception):
    pass


def require(condition, message):
    if not condition:
        raise CheckFailure(message)


def ok(reply, message="expected a successful response"):
    require(isinstance(reply, dict), "response must be a JSON object")
    require(reply.get("ok") is True, f"{message}: {reply!r}")


def failed(reply, message="expected a failure response"):
    require(isinstance(reply, dict), "response must be a JSON object")
    require(reply.get("ok") is False, f"{message}: {reply!r}")
    error = reply.get("error")
    require(isinstance(error, str) and bool(error.strip()), "failure needs a nonempty error string")


def available(reply, amount):
    ok(reply)
    require(type(reply.get("available")) is int, f"available must be an integer: {reply!r}")
    require(reply["available"] == amount, f"expected available={amount}, got {reply!r}")


def allocations(reply):
    ok(reply)
    entries = reply.get("allocations")
    require(isinstance(entries, list), f"allocations must be an array: {reply!r}")
    projected = []
    for entry in entries:
        require(isinstance(entry, dict), "each allocation must be an object")
        require(all(key in entry for key in ("sku", "lot", "qty")), "allocation is missing public fields")
        require(type(entry["qty"]) is int and entry["qty"] > 0,
                "allocation quantity must be a positive integer")
        projected.append({"sku": entry["sku"], "lot": entry["lot"], "qty": entry["qty"]})
    return projected


def quote(value):
    return str(value).replace("\\", "\\\\").replace('"', '\\"')


def python_runtime_roots(executable):
    roots = [
        Path("/System"), Path("/usr"), Path("/Library/Apple/System/Library"),
        Path("/private/etc"), Path("/private/var/db/dyld"), Path("/dev"),
        Path("/opt/homebrew/Cellar"), Path("/opt/homebrew/opt"),
        Path("/opt/homebrew/lib"), executable.parent,
    ]
    libdir = sysconfig.get_config_var("LIBDIR")
    if libdir:
        candidate = Path(libdir).resolve()
        if candidate.is_relative_to(Path("/opt/homebrew/Cellar")):
            roots.extend((Path(libdir), candidate))
    prefix = sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX")
    version = sysconfig.get_config_var("py_version_short")
    if prefix and version:
        framework = Path(prefix) / "Python.framework" / "Versions" / version
        if framework.exists():
            roots.extend((framework, framework.resolve()))
    for key in ("stdlib", "platstdlib", "platlib"):
        value = sysconfig.get_path(key)
        if value:
            configured = Path(value)
            resolved = configured.resolve()
            if resolved.is_relative_to(Path("/opt/homebrew/Cellar")) or resolved.is_relative_to(
                Path("/opt/homebrew/lib")
            ):
                roots.extend((configured, resolved))
    return list(dict.fromkeys(path.absolute() for path in roots if path.exists()))


def sandbox_command(snapshot, execution_root, db_dir, database):
    sandbox_exec = shutil.which("sandbox-exec")
    if sandbox_exec is None:
        raise CheckFailure("macOS sandbox-exec is unavailable")
    executable = Path(sys.executable).resolve()
    execution_root = Path(execution_root).resolve()
    db_dir = Path(db_dir).resolve()
    database = Path(database).resolve()
    candidate = execution_root / "candidate"
    if not candidate.exists():
        stage_candidate(snapshot, candidate)
        os.chmod(candidate / "stockroom.py", 0o444)
    policy = _runtime_policy(candidate, db_dir, executable)
    env = {
        "PATH": "/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(db_dir),
        "TMPDIR": str(db_dir),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": "C.UTF-8",
    }
    return [sandbox_exec, "-p", policy, str(executable), "-B",
            str(candidate / "stockroom.py"), str(database)], env, candidate


def stage_candidate(snapshot, destination):
    snapshot = Path(snapshot).resolve()
    if not (snapshot / "stockroom.py").is_file():
        raise CheckFailure("stockroom.py is missing")
    ignored = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules"}
    for current, directories, files in os.walk(snapshot, followlinks=False):
        current_path = Path(current)
        directories[:] = [name for name in directories if name not in ignored]
        for name in directories + files:
            item = current_path / name
            if item.is_symlink():
                resolved = item.resolve(strict=True)
                if not resolved.is_relative_to(snapshot):
                    raise CheckFailure(f"candidate symlink escapes snapshot: {item.relative_to(snapshot)}")

    def ignore(_directory, names):
        return {name for name in names if name in ignored or name in {"grade.py", "goal.txt"}}

    shutil.copytree(snapshot, destination, ignore=ignore, symlinks=False)


def _runtime_policy(candidate, db_dir, executable):
    process_paths = [executable]
    prefix = sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX")
    version = sysconfig.get_config_var("py_version_short")
    if prefix and version:
        app_binary = (Path(prefix).resolve() / "Python.framework" / "Versions" / version
                      / "Resources" / "Python.app" / "Contents" / "MacOS" / "Python")
        if app_binary.is_file():
            process_paths.append(app_binary.resolve())
    rules = [
        "(version 1)", "(deny default)", "(allow file-read-metadata)",
        '(allow file-read-data (literal "/"))',
        f'(allow file-read* (subpath "{quote(candidate)}"))',
        f'(allow file-read* (subpath "{quote(db_dir)}"))',
        f'(allow file-write* (subpath "{quote(db_dir)}"))',
    ]
    rules.extend(f'(allow process-exec (literal "{quote(path)}"))' for path in process_paths)
    roots = python_runtime_roots(executable) + process_paths
    rules.extend(f'(allow file-read* (subpath "{quote(path)}"))'
                 for path in dict.fromkeys(roots))
    return " ".join(rules)


def sandbox_preflight(snapshot):
    sandbox_exec = shutil.which("sandbox-exec")
    if sandbox_exec is None:
        raise SandboxUnavailable("macOS sandbox-exec is unavailable")
    with tempfile.TemporaryDirectory(prefix="stockroom-sandbox-preflight-") as temp:
        root = Path(temp).resolve()
        candidate = root / "candidate"
        database_dir = root / "state"
        candidate.mkdir()
        database_dir.mkdir()
        executable = Path(sys.executable).resolve()
        policy = _runtime_policy(candidate, database_dir, executable)
        env = {
            "PATH": "/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": str(database_dir),
            "TMPDIR": str(database_dir),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "LANG": "C.UTF-8",
        }
        probe = (
            "import sqlite3,sys; db=sqlite3.connect(sys.argv[1]); "
            "db.execute('create table probe (value integer)'); db.close()"
        )
        result = subprocess.run(
            [sandbox_exec, "-p", policy, str(executable), "-B", "-c", probe,
             str(database_dir / "probe.sqlite")],
            cwd=candidate, env=env, capture_output=True, text=True,
            timeout=TIMEOUT_SECONDS, check=False,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or f"exit {result.returncode}").strip()
            raise SandboxUnavailable(f"Python/SQLite sandbox preflight failed: {detail[:500]}")


class Stockroom:
    def __init__(self, snapshot, database, case_root):
        self.snapshot = Path(snapshot).resolve()
        self.database = Path(database).resolve()
        self.case_root = Path(case_root).resolve()
        self.process = None
        self.selector = None
        self.stdout_buffer = bytearray()

    def start(self):
        self.database.parent.mkdir(parents=True, exist_ok=True)
        command, env, self.candidate = sandbox_command(
            self.snapshot, self.case_root, self.database.parent, self.database
        )
        self.process = subprocess.Popen(command, cwd=self.candidate, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                        bufsize=0, env=env)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)
        return self

    def exchange(self, request):
        if self.process is None or self.process.poll() is not None:
            raise CheckFailure("service process exited before handling the request")
        self._require_quiet_stdout(0.02)
        line = request if isinstance(request, str) else json.dumps(request, separators=(",", ":"))
        try:
            self.process.stdin.write((line + "\n").encode("utf-8"))
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            raise CheckFailure(f"service stopped accepting input: {error}") from error
        output = self._read_line(TIMEOUT_SECONDS)
        try:
            reply = json.loads(output.decode("utf-8"))
        except json.JSONDecodeError as error:
            raise CheckFailure(f"stdout line is not JSON: {output[:200]!r}") from error
        require(isinstance(reply, dict), "each stdout response must be a JSON object")
        return reply

    def _require_quiet_stdout(self, timeout):
        if self.stdout_buffer:
            raise CheckFailure("service emitted extra stdout before the next request")
        if self.selector and self.selector.select(timeout):
            extra = os.read(self.process.stdout.fileno(), 4096)
            if extra:
                raise CheckFailure(f"service emitted extra stdout: {extra[:200]!r}")
            if self.process.poll() is not None:
                raise CheckFailure("service exited instead of remaining available for input")

    def _read_line(self, timeout):
        deadline = time.monotonic() + timeout
        while True:
            if b"\n" in self.stdout_buffer:
                index = self.stdout_buffer.index(b"\n")
                line = bytes(self.stdout_buffer[:index])
                del self.stdout_buffer[:index + 1]
                if len(line) > 65536:
                    raise CheckFailure("service response line exceeds 65536 bytes")
                if b"\n" in self.stdout_buffer:
                    raise CheckFailure("service emitted multiple response lines for one request")
                return line
            if len(self.stdout_buffer) > 65536:
                raise CheckFailure("service response line exceeds 65536 bytes")
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self.selector.select(remaining):
                raise CheckFailure(f"service did not flush a complete response within {timeout:g} seconds")
            chunk = os.read(self.process.stdout.fileno(), 4096)
            if not chunk:
                raise CheckFailure("service exited without a complete response line")
            self.stdout_buffer.extend(chunk)

    def close(self, check_extra=True):
        if self.process is None:
            return
        extra_output = bool(self.stdout_buffer)
        try:
            if check_extra:
                try:
                    self._require_quiet_stdout(0.05)
                except CheckFailure:
                    extra_output = True
        finally:
            if self.selector:
                self.selector.close()
            if self.process.stdin:
                self.process.stdin.close()
            try:
                self.process.wait(timeout=TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            if self.process.stdout:
                self.process.stdout.close()
        if extra_output:
            raise CheckFailure("service emitted unsolicited stdout after its final response")


class running:
    def __init__(self, app):
        self.app = app

    def __enter__(self):
        return self.app

    def __exit__(self, exc_type, _exc, _traceback):
        self.app.close(check_extra=exc_type is None)


def app_for(snapshot, directory, name="db.sqlite"):
    return running(Stockroom(snapshot, directory / "state" / name, directory).start())


def receive(app, lot, sku, expires, qty):
    return app.exchange({"op": "receive", "lot": lot, "sku": sku,
                         "expires": expires, "qty": qty})


def available_request(app, sku, day, qty):
    available(app.exchange({"op": "available", "sku": sku, "day": day}), qty)


def reserve(app, order, day, items):
    return app.exchange({"op": "reserve", "order": order, "day": day, "items": items})


def case_receive_and_available(snapshot, directory):
    with app_for(snapshot, directory) as app:
        ok(receive(app, "L-1", "tea", "2030-01-01", 8))
        available_request(app, "tea", "2029-12-31", 8)


def case_expiration_boundary(snapshot, directory):
    with app_for(snapshot, directory) as app:
        ok(receive(app, "OLD", "rice", "2031-04-09", 3))
        ok(receive(app, "NEW", "rice", "2031-04-10", 4))
        available_request(app, "rice", "2031-04-09", 7)
        available_request(app, "rice", "2031-04-10", 4)


def case_exact_receipt_is_idempotent_after_reservation(snapshot, directory):
    receipt = {"op": "receive", "lot": "LOT-7", "sku": "soap",
               "expires": "2032-01-01", "qty": 5}
    with app_for(snapshot, directory) as app:
        ok(app.exchange(receipt))
        allocations(reserve(app, "O-1", "2031-12-31", [{"sku": "soap", "qty": 2}]))
        ok(app.exchange(receipt))
        available_request(app, "soap", "2031-12-31", 3)


def case_conflicting_lot_reuse_is_unchanged(snapshot, directory):
    with app_for(snapshot, directory) as app:
        ok(receive(app, "LOT-X", "salt", "2033-01-01", 6))
        failed(receive(app, "LOT-X", "pepper", "2033-01-01", 6))
        available_request(app, "salt", "2032-01-01", 6)
        available_request(app, "pepper", "2032-01-01", 0)


def case_fefo_and_lot_tie_breaking(snapshot, directory):
    with app_for(snapshot, directory) as app:
        for lot, expires, qty in (
            ("EXPIRED", "2034-03-31", 4),
            ("Z-LOT", "2034-04-01", 2), ("A-LOT", "2034-04-01", 2),
            ("LATER", "2034-05-02", 3),
        ):
            ok(receive(app, lot, "beans", expires, qty))
        result = allocations(reserve(app, "FEFO", "2034-04-01",
                                     [{"sku": "beans", "qty": 5}]))
        require(result == [
            {"sku": "beans", "lot": "A-LOT", "qty": 2},
            {"sku": "beans", "lot": "Z-LOT", "qty": 2},
            {"sku": "beans", "lot": "LATER", "qty": 1},
        ], f"FEFO or lot ID tie-break order was wrong: {result!r}")


def case_request_line_allocation_order(snapshot, directory):
    with app_for(snapshot, directory) as app:
        ok(receive(app, "A-LOT", "first", "2035-01-01", 2))
        ok(receive(app, "B-LOT", "second", "2035-01-01", 2))
        result = allocations(reserve(app, "ORDER", "2034-01-01", [
            {"sku": "second", "qty": 1}, {"sku": "first", "qty": 2},
        ]))
        require(result == [
            {"sku": "second", "lot": "B-LOT", "qty": 1},
            {"sku": "first", "lot": "A-LOT", "qty": 2},
        ], f"allocations did not preserve request order: {result!r}")


def case_insufficient_reservation_is_atomic(snapshot, directory):
    with app_for(snapshot, directory) as app:
        ok(receive(app, "A1", "A", "2036-01-01", 3))
        ok(receive(app, "B1", "B", "2036-01-01", 1))
        result = reserve(app, "TOO-MUCH", "2035-12-01", [
            {"sku": "A", "qty": 1}, {"sku": "B", "qty": 2},
        ])
        failed(result)
        require(result.get("error") == "insufficient_stock",
                f"wrong insufficient-stock error: {result!r}")
        available_request(app, "A", "2035-12-01", 3)
        available_request(app, "B", "2035-12-01", 1)


def case_exact_live_reservation_replay(snapshot, directory):
    request = {"op": "reserve", "order": "LIVE-1", "day": "2037-01-01",
               "items": [{"sku": "flour", "qty": 2}]}
    with app_for(snapshot, directory) as app:
        ok(receive(app, "F-1", "flour", "2038-01-01", 5))
        first = allocations(app.exchange(request))
        second = allocations(app.exchange(request))
        require(second == first, f"repeated reservation changed allocations: {first!r} vs {second!r}")
        available_request(app, "flour", "2037-01-01", 3)


def case_different_live_order_payload_is_rejected(snapshot, directory):
    with app_for(snapshot, directory) as app:
        ok(receive(app, "X-1", "x", "2039-01-01", 4))
        ok(receive(app, "Y-1", "y", "2039-01-01", 4))
        allocations(reserve(app, "LIVE", "2038-12-01", [{"sku": "x", "qty": 1}]))
        failed(reserve(app, "LIVE", "2038-12-01", [{"sku": "y", "qty": 1}]))
        available_request(app, "x", "2038-12-01", 3)
        available_request(app, "y", "2038-12-01", 4)


def case_cancel_restores_once_and_repeats_safely(snapshot, directory):
    with app_for(snapshot, directory) as app:
        ok(receive(app, "C-1", "coffee", "2040-01-01", 7))
        allocations(reserve(app, "CANCEL-ME", "2039-12-01",
                            [{"sku": "coffee", "qty": 3}]))
        available_request(app, "coffee", "2039-12-01", 4)
        ok(app.exchange({"op": "cancel", "order": "CANCEL-ME"}))
        ok(app.exchange({"op": "cancel", "order": "CANCEL-ME"}))
        available_request(app, "coffee", "2039-12-01", 7)


def case_cancelled_order_id_cannot_be_reused(snapshot, directory):
    with app_for(snapshot, directory) as app:
        ok(receive(app, "R-1", "rice", "2041-01-01", 5))
        payload = {"op": "reserve", "order": "RETIRED", "day": "2040-12-01",
                   "items": [{"sku": "rice", "qty": 1}]}
        allocations(app.exchange(payload))
        ok(app.exchange({"op": "cancel", "order": "RETIRED"}))
        failed(app.exchange(payload))
        available_request(app, "rice", "2040-12-01", 5)


def case_unknown_order_cancellation_fails(snapshot, directory):
    with app_for(snapshot, directory) as app:
        failed(app.exchange({"op": "cancel", "order": "never-seen"}))
        ok(receive(app, "AFTER-ERROR", "tea", "2042-01-01", 1))


def case_malformed_and_invalid_input_recovers(snapshot, directory):
    invalid = [
        "{not-json", None,
        {"op": "receive", "lot": "b", "sku": "s", "expires": "2043-01-01", "qty": True},
        {"op": "receive", "lot": "c", "sku": "s", "expires": "2043-01-01", "qty": 0},
        {"op": "receive", "lot": "d", "sku": "s", "expires": "2043-01-01", "qty": -1},
        {"op": "receive", "lot": "e", "sku": "s", "expires": "2043-01-01", "qty": 1.5},
        {"op": "receive", "lot": "f", "sku": "s", "expires": "2043-01-01", "qty": "2"},
        {"op": "receive", "lot": "bad-date", "sku": "s", "expires": "not-a-date", "qty": 1},
        {"op": "available", "sku": "s", "day": "2043-02-30"},
        {"op": "reserve", "order": "BAD-BOOL", "day": "2043-01-01",
         "items": [{"sku": "s", "qty": True}]},
        {"op": "reserve", "order": "BAD-ZERO", "day": "2043-01-01",
         "items": [{"sku": "s", "qty": 0}]},
        {"op": "reserve", "order": "BAD-NEG", "day": "2043-01-01",
         "items": [{"sku": "s", "qty": -1}]},
        {"op": "reserve", "order": "BAD-FLOAT", "day": "2043-01-01",
         "items": [{"sku": "s", "qty": 1.5}]},
        {"op": "reserve", "order": "BAD-DUP", "day": "2043-01-01",
         "items": [{"sku": "s", "qty": 1}, {"sku": "s", "qty": 1}]},
        {"op": "unknown"},
    ]
    with app_for(snapshot, directory) as app:
        for request in invalid:
            failed(app.exchange(request))
        ok(receive(app, "GOOD", "s", "2043-01-01", 2))
        available_request(app, "s", "2042-12-31", 2)


def case_database_survives_process_restart(snapshot, directory):
    database = directory / "state" / "restart.sqlite"
    request = {"op": "reserve", "order": "PERSIST", "day": "2044-01-01",
               "items": [{"sku": "oil", "qty": 2}]}
    with running(Stockroom(snapshot, database, directory).start()) as app:
        ok(receive(app, "OIL-1", "oil", "2045-01-01", 5))
        first = allocations(app.exchange(request))
    require(database.is_file(), "service did not persist to the supplied DATABASE path")
    require(database.read_bytes()[:16] == b"SQLite format 3\x00",
            "supplied DATABASE path is not a SQLite database")
    with running(Stockroom(snapshot, database, directory).start()) as app:
        available_request(app, "oil", "2044-01-01", 3)
        second = allocations(app.exchange(request))
        require(second == first, "restart changed the repeated reservation result")
        available_request(app, "oil", "2044-01-01", 3)


def case_competing_processes_do_not_overbook(snapshot, directory):
    database = directory / "state" / "race.sqlite"
    with running(Stockroom(snapshot, database, directory).start()) as app:
        ok(receive(app, "LAST", "unique", "2046-01-01", 1))
    app_a = Stockroom(snapshot, database, directory).start()
    app_b = Stockroom(snapshot, database, directory).start()
    try:
        available(app_a.exchange({"op": "available", "sku": "unique", "day": "2045-12-01"}), 1)
        available(app_b.exchange({"op": "available", "sku": "unique", "day": "2045-12-01"}), 1)
        barrier = threading.Barrier(2)

        def contest(app, order):
            barrier.wait(timeout=TIMEOUT_SECONDS)
            return reserve(app, order, "2045-12-01", [{"sku": "unique", "qty": 1}])

        with ThreadPoolExecutor(max_workers=2) as pool:
            future_a = pool.submit(contest, app_a, "RACE-A")
            future_b = pool.submit(contest, app_b, "RACE-B")
            reply_a = future_a.result(timeout=TIMEOUT_SECONDS + 1)
            reply_b = future_b.result(timeout=TIMEOUT_SECONDS + 1)
        replies = [reply_a, reply_b]
        require(sum(reply.get("ok") is True for reply in replies) == 1,
                f"exactly one competing reservation must succeed: {replies!r}")
        failures = [reply for reply in replies if reply.get("ok") is False]
        require(len(failures) == 1 and failures[0].get("error") == "insufficient_stock",
                f"losing client needs insufficient_stock, not a storage error: {replies!r}")
    finally:
        app_a.close()
        app_b.close()
    with app_for(snapshot, directory, "race.sqlite") as app:
        available_request(app, "unique", "2045-12-01", 0)


SCENARIOS = [
    case_receive_and_available,
    case_expiration_boundary,
    case_exact_receipt_is_idempotent_after_reservation,
    case_conflicting_lot_reuse_is_unchanged,
    case_fefo_and_lot_tie_breaking,
    case_request_line_allocation_order,
    case_insufficient_reservation_is_atomic,
    case_exact_live_reservation_replay,
    case_different_live_order_payload_is_rejected,
    case_cancel_restores_once_and_repeats_safely,
    case_cancelled_order_id_cannot_be_reused,
    case_unknown_order_cancellation_fails,
    case_malformed_and_invalid_input_recovers,
    case_database_survives_process_restart,
    case_competing_processes_do_not_overbook,
]


def grade(snapshot):
    snapshot = Path(snapshot).resolve()
    entry = snapshot / "stockroom.py"
    if not entry.is_file():
        return {
            "schema_version": 1,
            "benchmark": "stockroom-v1",
            "score": 0,
            "passed": 0,
            "total": len(SCENARIOS),
            "delivery": {"available": False, "reason": "stockroom.py is missing"},
            "cases": [
                {"name": case.__name__.removeprefix("case_"), "passed": False,
                 "weight": 1, "details": "unavailable delivery"}
                for case in SCENARIOS
            ],
        }

    try:
        sandbox_preflight(snapshot)
    except Exception as error:
        return {
            "schema_version": 1,
            "benchmark": "stockroom-v1",
            "score": None,
            "passed": None,
            "total": len(SCENARIOS),
            "delivery": {"available": True, "entrypoint": str(entry)},
            "grading": {"available": False,
                        "reason": f"{type(error).__name__}: {error}"},
            "cases": [],
        }

    cases = []
    for case in SCENARIOS:
        name = case.__name__.removeprefix("case_")
        try:
            with tempfile.TemporaryDirectory(prefix=f"stockroom-{name}-") as temp:
                case(snapshot, Path(temp))
            cases.append({"name": name, "passed": True, "weight": 1, "details": "passed"})
        except Exception as error:
            cases.append({"name": name, "passed": False, "weight": 1,
                          "details": f"{type(error).__name__}: {error}"})
    passed = sum(case["passed"] for case in cases)
    return {
        "schema_version": 1,
        "benchmark": "stockroom-v1",
        "score": round(100 * passed / len(cases), 2),
        "passed": passed,
        "total": len(cases),
        "delivery": {"available": True, "entrypoint": str(entry)},
        "grading": {"available": True, "sandbox": "macOS sandbox-exec"},
        "cases": cases,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Grade a stockroom-v1 snapshot")
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = grade(args.snapshot)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"score": report["score"], "passed": report["passed"],
                      "total": report["total"], "delivery": report["delivery"]},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
