#!/usr/bin/env python3
"""Offline black-box grader for ledger-v1. Requires macOS sandbox-exec."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time


TIMEOUT = 5


class Failure(Exception):
    pass


class CandidateFailure(Exception):
    pass


def require(condition, message):
    if not condition:
        raise Failure(message)


def inv(i, ref, cents, day):
    return {"invoice_id": i, "reference": ref, "amount_cents": cents, "date": day}


def pay(i, ref, cents, day):
    return {"payment_id": i, "reference": ref, "amount_cents": cents, "date": day}


def expected(matches=(), unmatched=(), unpaid=(), ambiguous=()):
    return {"ok": True, "matches": list(matches), "unmatched_payments": list(unmatched),
            "unpaid_invoices": list(unpaid), "ambiguous": list(ambiguous)}


SCENARIOS = [
    ("unique_reference", {"op":"reconcile", "invoices":[inv("i1","R-1",2500,"2030-01-01")],
                           "payments":[pay("p1","R-1",2500,"2030-01-02")]},
     expected([{"payment_id":"p1","invoice_id":"i1","method":"reference"}])),
    ("reference_date_independent", {"op":"reconcile", "invoices":[inv("i1","R-2",730,"2030-01-01")],
                                     "payments":[pay("p1","R-2",730,"2040-12-31")]},
     expected([{"payment_id":"p1","invoice_id":"i1","method":"reference"}])),
    ("reference_mismatch_blocks_fallback", {"op":"reconcile", "invoices":[
        inv("i1","R-3",900,"2030-01-01"), inv("i2","OTHER",1000,"2030-01-01")],
        "payments":[pay("p1","R-3",1000,"2030-01-01")]},
     expected(unmatched=["p1"], unpaid=["i1","i2"], ambiguous=[
         {"payment_id":"p1","reason":"reference_amount_mismatch","candidate_invoice_ids":["i1"]}])),
    ("duplicate_reference", {"op":"reconcile", "invoices":[
        inv("i1","DUP",400,"2030-04-01"),inv("i2","DUP",400,"2030-04-02")],
        "payments":[pay("p1","DUP",400,"2030-04-01")]},
     expected(unmatched=["p1"], unpaid=["i1","i2"], ambiguous=[
         {"payment_id":"p1","reason":"duplicate_reference","candidate_invoice_ids":["i1","i2"]}])),
    ("fallback_seven_day_boundary", {"op":"reconcile", "invoices":[inv("i1","INV",125,"2031-01-01")],
                                      "payments":[pay("p1","BANK",125,"2031-01-08")]},
     expected([{"payment_id":"p1","invoice_id":"i1","method":"amount_date"}])),
    ("fallback_outside_window", {"op":"reconcile", "invoices":[inv("i1","INV",125,"2031-01-01")],
                                  "payments":[pay("p1","BANK",125,"2031-01-09")]},
     expected(unmatched=["p1"], unpaid=["i1"])),
    ("multiple_invoice_candidates", {"op":"reconcile", "invoices":[
        inv("i1","A",500,"2032-06-01"),inv("i2","B",500,"2032-06-03")],
        "payments":[pay("p1","PAY",500,"2032-06-02")]},
     expected(unmatched=["p1"], unpaid=["i1","i2"], ambiguous=[
         {"payment_id":"p1","reason":"multiple_candidates","candidate_invoice_ids":["i1","i2"]}])),
    ("competing_payments", {"op":"reconcile", "invoices":[inv("i1","A",800,"2033-03-10")],
                             "payments":[pay("p1","P",800,"2033-03-10"),pay("p2","Q",800,"2033-03-11")]},
     expected(unmatched=["p1","p2"], unpaid=["i1"], ambiguous=[
         {"payment_id":"p1","reason":"competing_payments","candidate_invoice_ids":["i1"],"competing_payment_ids":["p1","p2"]},
         {"payment_id":"p2","reason":"competing_payments","candidate_invoice_ids":["i1"],"competing_payment_ids":["p1","p2"]}])),
    ("unique_mutual_pairs_and_order", {"op":"reconcile", "invoices":[
        inv("i2","B",200,"2034-01-01"),inv("i1","A",100,"2034-01-01")],
        "payments":[pay("p2","Q",200,"2034-01-02"),pay("p1","P",100,"2034-01-02")]},
     expected([{"payment_id":"p2","invoice_id":"i2","method":"amount_date"},
               {"payment_id":"p1","invoice_id":"i1","method":"amount_date"}])),
    ("invalid_requests_do_not_stop_stream", [
        "{not-json",
        None,
        {"op":"reconcile","invoices":[inv("i","R",1,"2035-02-30")],"payments":[]},
        {"op":"reconcile","invoices":[inv("bool","B",True,"2035-02-28")],"payments":[]},
        {"op":"reconcile","invoices":[inv("dup","D",1,"2035-02-28"),
                                            inv("dup","E",1,"2035-02-28")],"payments":[]},
        {"op":"reconcile","invoices":[inv("good","G",2,"2035-02-28")],
         "payments":[pay("p","G",2,"2035-02-28")]},
    ], [{"ok":False,"error":"invalid_request"}, {"ok":False,"error":"invalid_request"},
        {"ok":False,"error":"invalid_request"}, {"ok":False,"error":"invalid_request"},
        {"ok":False,"error":"invalid_request"},
        expected([{"payment_id":"p","invoice_id":"good","method":"reference"}])]),
    ("duplicate_payment_reference", {"op":"reconcile", "invoices":[inv("i1","DUP-P",400,"2035-05-01")],
                                      "payments":[pay("p1","DUP-P",400,"2035-05-01"),
                                                  pay("p2","DUP-P",400,"2035-05-01")]},
     expected(unmatched=["p1","p2"], unpaid=["i1"], ambiguous=[
         {"payment_id":"p1","reason":"duplicate_reference","candidate_invoice_ids":["i1"]},
         {"payment_id":"p2","reason":"duplicate_reference","candidate_invoice_ids":["i1"]}])),
]


def quote(value):
    return str(value).replace("\\", "\\\\").replace('"', '\\"')


def python_roots(executable):
    roots = [Path("/System"), Path("/usr"), Path("/Library/Apple/System/Library"),
             Path("/private/etc"), Path("/private/var/db/dyld"), Path("/dev"),
             Path("/opt/homebrew/Cellar"), Path("/opt/homebrew/opt"),
             Path("/opt/homebrew/lib"), executable.parent]
    for key in ("stdlib", "platstdlib", "platlib"):
        value = sysconfig.get_path(key)
        if value:
            p = Path(value)
            resolved = p.resolve()
            if resolved.is_relative_to(Path("/opt/homebrew/Cellar")) or resolved.is_relative_to(Path("/opt/homebrew/lib")):
                roots.extend((p, resolved))
    return list(dict.fromkeys(p.absolute() for p in roots if p.exists()))


def run(snapshot):
    sandbox = shutil.which("sandbox-exec")
    if not sandbox:
        raise Failure("macOS sandbox-exec unavailable")
    with tempfile.TemporaryDirectory(prefix="ledger-v1-grade-") as temp:
        root = Path(temp).resolve()
        candidate = root / "candidate"
        source = Path(snapshot).resolve()
        script = source / "reconcile.py"
        if not script.is_file() or script.is_symlink():
            raise CandidateFailure("snapshot must contain a regular reconcile.py")
        ignored = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules"}
        for current, directories, files in os.walk(source, followlinks=False):
            current_path = Path(current)
            directories[:] = [name for name in directories if name not in ignored]
            for name in directories + files:
                item = current_path / name
                if item.is_symlink():
                    resolved = item.resolve(strict=True)
                    if not resolved.is_relative_to(source):
                        raise CandidateFailure(f"candidate symlink escapes snapshot: {item.relative_to(source)}")
        def ignore(_directory, names):
            return {name for name in names if name in ignored or name in {"grade.py", "goal.txt"}}
        shutil.copytree(source, candidate, ignore=ignore, symlinks=False)
        os.chmod(candidate / "reconcile.py", 0o444)
        executable = Path(sys.executable).resolve()
        process_paths = [executable]
        prefix = sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX")
        version = sysconfig.get_config_var("py_version_short")
        if prefix and version:
            app_binary = (Path(prefix).resolve() / "Python.framework" / "Versions" / version
                          / "Resources" / "Python.app" / "Contents" / "MacOS" / "Python")
            if app_binary.is_file():
                process_paths.append(app_binary.resolve())
        rules = ["(version 1)", "(deny default)", "(allow file-read-metadata)",
                 '(allow file-read-data (literal "/"))',
                 f'(allow file-read* (subpath "{quote(candidate)}"))',
                 f'(allow file-write* (subpath "{quote(root)}"))',
                 *[f'(allow process-exec (literal "{quote(p)}"))' for p in process_paths]]
        rules.extend(f'(allow file-read* (subpath "{quote(p)}"))'
                     for p in dict.fromkeys(python_roots(executable)))
        policy = " ".join(rules)
        env = {"PATH":"/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin", "HOME":str(root),
               "TMPDIR":str(root), "PYTHONNOUSERSITE":"1", "PYTHONDONTWRITEBYTECODE":"1", "LANG":"C.UTF-8"}
        expected_lines = []
        lines = []
        case_ranges = []
        for name, req, exp in SCENARIOS:
            case_start = len(expected_lines)
            if isinstance(req, list):
                lines.extend(x if isinstance(x, str) else json.dumps(x, separators=(",", ":")) for x in req)
                expected_lines.extend(exp)
            else:
                lines.append(json.dumps(req, separators=(",", ":")))
                expected_lines.append(exp)
            case_ranges.append((name, case_start, len(expected_lines)))
        start = time.monotonic()
        preflight = subprocess.run([sandbox, "-p", policy, str(executable), "-B", "-c", "pass"],
                                   cwd=candidate, env=env, input="", text=True,
                                   capture_output=True, timeout=TIMEOUT, check=False)
        if preflight.returncode != 0:
            raise Failure(f"sandbox infrastructure preflight failed: {preflight.stderr[:300]}")
        try:
            result = subprocess.run([sandbox, "-p", policy, str(executable), "-B",
                                     str(candidate / "reconcile.py")], cwd=candidate, env=env,
                                    input="\n".join(lines)+"\n", text=True,
                                    capture_output=True, timeout=TIMEOUT, check=False)
        except subprocess.TimeoutExpired as exc:
            return {"benchmark":"ledger-v1", "infrastructure_failure":None,
                    "protocol_failure":["candidate exceeded time limit"],
                    "passed_cases":0,"total_cases":len(SCENARIOS),"passed_checks":0,
                    "total_checks":len(expected_lines),
                    "cases":[{"name":name,"passed":False,"passed_checks":0,"total_checks":end-begin,
                              "details":["candidate timed out"]} for name,begin,end in case_ranges],
                    "elapsed_seconds":round(time.monotonic()-start,3)}
        output = result.stdout.splitlines()
        protocol_failures = []
        if len(output) != len(expected_lines):
            protocol_failures.append(f"expected {len(expected_lines)} JSONL replies, got {len(output)}")
        if result.returncode != 0:
            protocol_failures.append(f"candidate exited {result.returncode}")
        replies = []
        parse_errors = {}
        for index, line in enumerate(output[:len(expected_lines)]):
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                parse_errors[index] = f"response line is not JSON: {line[:200]!r}"
                replies.append(None)
                protocol_failures.append(f"response {index+1} is not valid JSON")
                continue
            if not isinstance(value, dict):
                parse_errors[index] = "response is not a JSON object"
                protocol_failures.append(f"response {index+1} is not a JSON object")
            replies.append(value)
        cases = []
        passed_checks = 0
        for name, begin, end in case_ranges:
            details = []
            case_passed = 0
            for index in range(begin, end):
                if index >= len(replies):
                    details.append(f"response {index+1} missing")
                elif index in parse_errors:
                    details.append(parse_errors[index])
                elif replies[index] != expected_lines[index]:
                    details.append(f"response {index+1} mismatch: expected {expected_lines[index]!r}; got {replies[index]!r}")
                else:
                    case_passed += 1
            passed_checks += case_passed
            cases.append({"name":name,"passed":case_passed == end-begin,
                          "passed_checks":case_passed,"total_checks":end-begin,"details":details})
        return {"benchmark":"ledger-v1", "infrastructure_failure":None,
                "protocol_failure":protocol_failures,
                "passed_cases":sum(case["passed"] for case in cases),"total_cases":len(cases),
                "passed_checks":passed_checks,"total_checks":len(expected_lines),"cases":cases,
                "elapsed_seconds":round(time.monotonic()-start,3)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", help="candidate snapshot directory containing reconcile.py")
    parser.add_argument("--output", help="write machine-readable report to this path")
    args = parser.parse_args()
    try:
        report = run(args.snapshot)
    except CandidateFailure as error:
        line_count = sum(len(exp) if isinstance(req, list) else 1 for _name, req, exp in SCENARIOS)
        cases = [{"name":name,"passed":False,"passed_checks":0,
                  "total_checks":len(exp) if isinstance(req, list) else 1,
                  "details":[str(error)]} for name,req,exp in SCENARIOS]
        report = {"benchmark":"ledger-v1", "infrastructure_failure":None,
                  "protocol_failure":[str(error)], "passed_cases":0,"total_cases":len(SCENARIOS),
                  "passed_checks":0,"total_checks":line_count,"cases":cases}
        print(json.dumps(report, sort_keys=True))
        if args.output:
            Path(args.output).write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        return 1
    except Failure as error:
        line_count = sum(len(exp) if isinstance(req, list) else 1 for _name, req, exp in SCENARIOS)
        report = {"benchmark":"ledger-v1", "infrastructure_failure":str(error),
                  "protocol_failure":[], "passed_cases":None,"total_cases":len(SCENARIOS),
                  "passed_checks":None,"total_checks":line_count,"cases":[]}
        print(json.dumps(report, sort_keys=True))
        if args.output:
            Path(args.output).write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        return 1
    print(json.dumps(report, sort_keys=True))
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    return 0 if report["passed_cases"] == report["total_cases"] and not report["protocol_failure"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
