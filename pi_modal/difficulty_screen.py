"""Resumable, uncoached release-adapter difficulty screen ($15 total envelope).

Preparation is offline. Execution owns isolated Modal serving/worker apps and
always stops them. Each attempted sample is reserved durably before dispatch;
interrupted samples are unmeasured infrastructure outcomes, never retried under
the same sample ID. Cost reservations are conservative compute estimates, not
provider billing measurements. Use campaign_cost afterwards for actual bills.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit
from uuid import uuid4

from harness.records import read_record, write_record
from . import staging, tasks as catalog
from .modal_serving import (
    CPU_RATE_USD_PER_CORE_SECOND, MEMORY_RATE_USD_PER_GIB_SECOND,
    GPU_RATES_USD_PER_SECOND, GPU_CPU_CORES, GPU_MEMORY_GIB,
    GATEWAY_CPU_CORES, GATEWAY_MEMORY_GIB, ServingConfig, issue_inference_lease,
)
from .training import BASE_MODEL, BASE_MODEL_REVISION, RELEASED_ADAPTER, RELEASED_ADAPTER_REVISION
from .paired_campaign import BASELINE, _warm
from .width_sweep import _operationally_invalid

BUDGET_USD = 15.0
INITIAL_TASKS = 16
INITIAL_SAMPLES = 4
MAX_SAMPLES = 8
TEMPERATURE = 0.8
EPISODE_SECONDS = 300
# Workers accept leases valid for at most one hour. Leave clock/skew margin so
# even an immediately ready endpoint passes the same real worker validator.
WINDOW_SECONDS = 59 * 60
CONCURRENCY = 8
CLEANUP_SECONDS = 45
# Maximum allocated actor + verifier resources, each bounded by sandbox timeout.
# Sandboxes use Modal's non-preemptible rates, distinct from Functions.
WORKER_RATE = 2 * 0.00003942 + 4 * 0.00000667
WORKER_RESERVATION = 2 * (EPISODE_SECONDS + 30) * WORKER_RATE
INCIDENTAL_RESERVE_USD = 0.25
SERVING_STARTUP_AND_DRAIN_SECONDS = 20 * 60 + 60
STOPPED = {"stopped", "already_absent"}
PROTOCOL = {"initial_task_count": INITIAL_TASKS, "initial_samples": INITIAL_SAMPLES,
            "max_samples": MAX_SAMPLES, "concurrency": CONCURRENCY,
            "episode_timeout_seconds": EPISODE_SECONDS, "coach": False,
            "serving_window_seconds": WINDOW_SECONDS,
            "sandbox_timeout_seconds": EPISODE_SECONDS + 30,
            "skill": False, "thinking": "off", "temperature": TEMPERATURE,
            "top_p": 1.0, "seed": "random_per_request", "independent_sessions": True,
            "adaptive_order": "manifest_order_alternating_fresh_bank_group_then_initial_extension_group",
            "min_mixed_tasks": 8, "min_mixed_families": 4}
MODEL_IDENTITY = {"id": BASELINE, "base_model": BASE_MODEL,
                  "base_revision": BASE_MODEL_REVISION, "adapter_repo": RELEASED_ADAPTER,
                  "adapter_revision": RELEASED_ADAPTER_REVISION, "role": "baseline"}


def serving_rate(gpu: str) -> float:
    return (GPU_RATES_USD_PER_SECOND[gpu]
            + (GPU_CPU_CORES + GATEWAY_CPU_CORES) * CPU_RATE_USD_PER_CORE_SECOND
            + (GPU_MEMORY_GIB + GATEWAY_MEMORY_GIB) * MEMORY_RATE_USD_PER_GIB_SECOND)


@contextmanager
def screen_lock(directory: Path):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    with (directory / ".difficulty-screen.lock").open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def summarize(selected: list[dict], episodes: list[dict]) -> dict:
    summaries, pair_outcomes = [], []
    for task in selected:
        rows = sorted((row for row in episodes if row["task_id"] == task["task_id"]),
                      key=lambda row: row["sample_index"])
        scored = [row for row in rows if row.get("outcome") in {"success", "failure"}]
        successes = sum(row["outcome"] == "success" for row in scored)
        failures = len(scored) - successes
        mixed = successes > 0 and failures > 0
        classification = ("mixed" if mixed else "unmeasured" if not scored else
                          "uncertain" if len(scored) < INITIAL_SAMPLES else
                          "homogeneous_success" if successes else "homogeneous_failure")
        summaries.append({"task_id": task["task_id"], "family": task["family"],
                          "attempts": len(rows), "scored_trials": len(scored),
                          "successes": successes, "failures": failures,
                          "infrastructure_failures": sum(row.get("outcome") == "infrastructure" for row in rows),
                          "classification": classification, "mixed": mixed,
                          "pass_rate": successes / len(scored) if scored else None,
                          "zero_shot": True})
        by_index = {row["sample_index"]: row for row in rows}
        for first in range(1, MAX_SAMPLES + 1, 2):
            pair = [by_index.get(first), by_index.get(first + 1)]
            if any(pair):
                outcomes = [row.get("outcome", "pending") if row else "missing" for row in pair]
                pair_outcomes.append({"task_id": task["task_id"], "family": task["family"],
                                      "sample_indices": [first, first + 1], "outcomes": outcomes,
                                      "mixed": set(outcomes) == {"success", "failure"},
                                      "scored": all(item in {"success", "failure"} for item in outcomes)})
    mixed_rows = [row for row in summaries if row["mixed"] and row["scored_trials"] >= INITIAL_SAMPLES]
    families = sorted({row["family"] for row in mixed_rows})
    return {"task_summaries": summaries, "pair_outcomes": pair_outcomes,
            "mixed_task_ids": [row["task_id"] for row in mixed_rows],
            "exploratory_task_ids": [row["task_id"] for row in sorted(
                (row for row in summaries if row["scored_trials"] >= INITIAL_SAMPLES),
                key=lambda row: (row["classification"] != "homogeneous_failure",
                                 row["classification"] != "homogeneous_success",
                                 row["family"], row["task_id"]))],
            "gate": {"passed": len(mixed_rows) >= 8 and len(families) >= 4,
                     "mixed_task_count": len(mixed_rows), "mixed_family_count": len(families),
                     "mixed_families": families, "min_mixed_tasks": 8, "min_mixed_families": 4}}


def _outcome(result: dict) -> str:
    if result.get("coach_used") or result.get("skill") or _operationally_invalid(result):
        return "infrastructure"
    if result.get("verified") is True and result.get("status") == "verified":
        return "success"
    if result.get("status") == "rejected" and result.get("error_kind") == "verification_failed":
        return "failure"
    return "infrastructure"


def _mark_interrupted(sample: dict) -> None:
    """Preserve the original reserved identity with an auditable raw result."""
    sample.update(outcome="infrastructure", status="interrupted",
                  error_kind="controller_interrupted", verified=None,
                  result={"task_id": sample["task_id"], "run_id": sample["run_id"],
                          "deployment_id": sample.get("deployment_id"),
                          "status": "infrastructure_error", "error_kind": "controller_interrupted",
                          "verified": None, "coach_used": False,
                          "error": "Controller interrupted before this reserved sample settled"})


def initialize_report(path: Path, selected: list[dict], manifest_hash: str) -> dict:
    binding = {"manifest_frozen_hash": manifest_hash, "protocol": PROTOCOL,
               "model_identity": MODEL_IDENTITY,
               "tasks": [{key: row[key] for key in ("task_id", "family", "revision")} for row in selected]}
    if path.exists():
        report = read_record(path)
        if report.get("binding") != binding:
            raise ValueError("Screen inputs or protocol changed; cannot resume this receipt")
        _validate_ledger(report)
        return report
    report = {"schema_version": 1, "status": "prepared", "binding": binding,
              "manifest_frozen_hash": manifest_hash, "protocol": PROTOCOL,
              "model_identity": MODEL_IDENTITY, "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "episodes": [], "deployments": [], "budget_usd": BUDGET_USD,
              "incidental_reserve_usd": INCIDENTAL_RESERVE_USD,
              "cost_basis": "reserved_lifetime_compute_upper_estimate_not_measured_billing"}
    report["initial_task_ids"] = [task["task_id"] for task in selected[:INITIAL_TASKS]]
    report["candidate_task_ids"] = [task["task_id"] for task in selected[INITIAL_TASKS:]]
    report.update(summarize(selected, []))
    write_record(path, report)
    return report


def _validate_ledger(report: dict) -> None:
    rows = report.get("episodes", [])
    identifiers = [(row["task_id"], row["sample_index"]) for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate sample IDs in durable screen receipt")
    allowed_ids = {task["task_id"] for task in report["binding"]["tasks"]}
    if any(task_id not in allowed_ids or type(index) is not int or not 1 <= index <= MAX_SAMPLES
           for task_id, index in identifiers):
        raise ValueError("Invalid sample identity in receipt")
    for row in [*rows, *report.get("deployments", [])]:
        value = row.get("reserved_usd")
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid cost reservation in receipt")
    if any(abs(row["reserved_usd"] - WORKER_RESERVATION) > 1e-12 for row in rows):
        raise ValueError("Sample reservation differs from the fixed Sandbox lifetime envelope")
    if report.get("incidental_reserve_usd") != INCIDENTAL_RESERVE_USD or reserved_cost(report) > BUDGET_USD + 1e-9:
        raise ValueError("Invalid or exhausted all-in campaign reservation")


def reserved_cost(report: dict) -> float:
    return (report["incidental_reserve_usd"]
            + sum(row["reserved_usd"] for row in report["episodes"])
            + sum(row["reserved_usd"] for row in report["deployments"]))


def _save(path: Path, report: dict, selected: list[dict]) -> None:
    report.update(summarize(selected, report["episodes"]))
    report["reserved_total_usd"] = reserved_cost(report)
    report["remaining_unreserved_usd"] = max(0.0, BUDGET_USD - reserved_cost(report))
    report["resources_closed"] = all(
        row.get("serving_stop_status") in STOPPED and row.get("worker_stop_status") in STOPPED
        for row in report["deployments"])
    report["campaign_complete"] = bool(report.get("status") == "complete"
                                       and report["gate"]["passed"] and report["resources_closed"])
    report["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_record(path, report)


def run_screen(*, selected: list[dict], manifest_hash: str, receipt_path: Path,
               episode_runner, workspace_factory, deadline_unix: float,
               report: dict | None = None) -> dict:
    """Run resumable samples with an injectable runner; no Modal import here."""
    if len(selected) < INITIAL_TASKS or len({row["task_id"] for row in selected}) != len(selected):
        raise ValueError("Screen requires at least sixteen unique train tasks")
    if any(row.get("split") != "train" for row in selected):
        raise ValueError("Difficulty screening is train-only")
    if not math.isfinite(deadline_unix):
        raise ValueError("A finite absolute deadline is required")
    report = report or initialize_report(receipt_path, selected, manifest_hash)
    _validate_ledger(report)
    execution_start_index = len(report["episodes"])
    # A controller crash cannot prove whether an in-flight sample executed.
    # Preserve its reservation, count it as infra, and never replay its ID.
    for row in report["episodes"]:
        if row.get("outcome") == "pending":
            _mark_interrupted(row)
    report["status"] = "running"
    _save(receipt_path, report, selected)
    executor = ThreadPoolExecutor(max_workers=CONCURRENCY)
    inflight = {}
    reason = "candidates_exhausted"

    def execute(task, sample):
        with workspace_factory(task, sample["run_id"], BASELINE) as workspace:
            remaining = deadline_unix - time.time() - CLEANUP_SECONDS
            if remaining < 30:
                return {"status": "infrastructure_error", "error_kind": "deadline_before_dispatch"}
            return dict(episode_runner(task=task, workspace=workspace, model=BASELINE,
                                       run_id=sample["run_id"],
                                       timeout_seconds=min(EPISODE_SECONDS, int(remaining))))

    try:
        while True:
            _save(receipt_path, report, selected)
            summaries = {row["task_id"]: row for row in report["task_summaries"]}
            initial = selected[:INITIAL_TASKS]
            # Complete all initial task groups before admission or adaptive work.
            initial_pending = [row for row in initial if summaries[row["task_id"]]["attempts"] < INITIAL_SAMPLES]
            completed = [row for row in report["episodes"][execution_start_index:]
                         if row.get("outcome") != "pending"]
            recent = sorted(completed, key=lambda row: row.get("completed_at_utc", ""))[-4:]
            circuit_open = len(recent) >= 3 and sum(row["outcome"] == "infrastructure" for row in recent) >= 3
            if circuit_open and not inflight:
                reason = "infrastructure_failure_circuit_open"
                break
            if not initial_pending and not inflight and report["gate"]["passed"]:
                reason = "mixed_difficulty_gate_passed"
                break
            if time.time() + CLEANUP_SECONDS + 30 >= deadline_unix:
                reason = "deadline_exhausted"
                if inflight:
                    raise TimeoutError("Screen deadline reached with in-flight samples")
                break
            jobs = []
            initial_inflight = any(row["task_id"] in {task["task_id"] for task in initial}
                                   and row.get("outcome") == "pending" for row in report["episodes"])
            if circuit_open or (not initial_pending and (initial_inflight or report["gate"]["passed"])):
                candidates, target = [], INITIAL_SAMPLES
            elif initial_pending:
                candidates = initial_pending
                target = INITIAL_SAMPLES
            else:
                candidates, target = [], MAX_SAMPLES
                # Predeclared manifest ordering: alternate a fresh-bank group
                # with an initial-task extension, rather than spending the full
                # repeat budget on easy initial tasks before testing new ones.
                bank = selected[INITIAL_TASKS:]
                group_order = []
                for index in range(max(len(bank), len(initial))):
                    if index < len(bank):
                        group_order.append((bank[index], INITIAL_SAMPLES))
                    if index < len(initial):
                        group_order.append((initial[index], MAX_SAMPLES))
                group_order.extend((task, MAX_SAMPLES) for task in bank)
                for task, group_target in group_order:
                    summary = summaries[task["task_id"]]
                    if summary["mixed"] and summary["scored_trials"] >= INITIAL_SAMPLES:
                        continue
                    start = summary["attempts"] + 1
                    if group_target == MAX_SAMPLES and task in bank:
                        start = max(start, INITIAL_SAMPLES + 1)
                    for index in range(start, group_target + 1):
                        jobs.append((index, task))
            # Fair repeat ordering gives every initial task sample 1 before 2.
            for task in candidates:
                start = summaries[task["task_id"]]["attempts"] + 1
                for index in range(start, target + 1):
                    jobs.append((index, task))
            if candidates:
                jobs.sort(key=lambda item: (item[0], selected.index(item[1])))
            for index, task in jobs:
                if len(inflight) >= CONCURRENCY:
                    break
                if reserved_cost(report) + WORKER_RESERVATION > BUDGET_USD + 1e-9:
                    reason = "budget_exhausted"
                    break
                sample = {"task_id": task["task_id"], "family": task["family"], "sample_index": index,
                          "run_id": f"screen-{uuid4().hex}", "outcome": "pending", "zero_shot": True,
                          "deployment_id": report.get("active_deployment_id"),
                          "reserved_usd": WORKER_RESERVATION,
                          "reserved_at_utc": datetime.now(timezone.utc).isoformat()}
                report["episodes"].append(sample)
                _save(receipt_path, report, selected)
                inflight[executor.submit(execute, task, sample)] = sample
            if not inflight:
                break
            done, _ = wait(inflight, timeout=min(5, max(0, deadline_unix - time.time() - CLEANUP_SECONDS)),
                           return_when=FIRST_COMPLETED)
            for future in done:
                sample = inflight.pop(future)
                try:
                    result = future.result()
                except Exception as error:
                    result = {"status": "infrastructure_error", "error_kind": "runner_exception",
                              "error": f"{type(error).__name__}: {str(error)[:300]}"}
                sample.update(result=result, outcome=_outcome(result),
                              verified=result.get("verified") if _outcome(result) != "infrastructure" else None,
                              completed_at_utc=datetime.now(timezone.utc).isoformat())
                _save(receipt_path, report, selected)
        report["status"] = "complete" if report["gate"]["passed"] else "stopped"
        report["stop_reason"] = reason
    except BaseException as error:
        report.update(status="interrupted", stop_reason=type(error).__name__)
        raise
    finally:
        for future in inflight:
            future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        _save(receipt_path, report, selected)
    return report


def local_preflight(args) -> tuple[dict, list[dict]]:
    trusted = args.verifier_root or args.manifest.parent
    manifest = catalog.load_manifest(args.manifest, agent_workspace=args.snapshots, verifier_root=trusted)
    selected = manifest["tasks"]
    if len(selected) < INITIAL_TASKS or any(task["split"] != "train" for task in selected):
        raise ValueError("Provide a train-only manifest with at least sixteen tasks")
    if len({task["family"] for task in selected[:INITIAL_TASKS]}) < 4:
        raise ValueError("The initial sixteen tasks must cover at least four families")
    with tempfile.TemporaryDirectory(prefix="difficulty-preflight-") as temporary:
        for index, task in enumerate(selected):
            catalog.verify_verifier(task, verifier_root=trusted)
            staging.stage_snapshot(args.snapshots / task["task_id"], task["revision"], Path(temporary) / str(index))
    return manifest, selected


def _stop_deployment(row: dict, save, App, not_found):
    errors = []
    for role in ("worker", "serving"):
        name, identity = row.get(f"{role}_app_name"), row.get(f"{role}_app_id")
        if not name or row.get(f"{role}_stop_status") in STOPPED:
            continue
        try:
            app = App.lookup(name)
        except not_found:
            row[f"{role}_stop_status"] = "already_absent"
        except Exception as error:
            row[f"{role}_stop_status"] = "stop_failed"
            errors.append(error)
        else:
            if identity and app.app_id != identity:
                row[f"{role}_stop_status"] = "identity_mismatch"
                errors.append(RuntimeError("Refusing to stop a different app occupying the recorded name"))
            else:
                row[f"{role}_app_id"] = app.app_id
                try:
                    app.stop()
                    row[f"{role}_stop_status"] = "stopped"
                except not_found:
                    row[f"{role}_stop_status"] = "already_absent"
                except Exception as error:
                    row[f"{role}_stop_status"] = "stop_failed"
                    errors.append(error)
        save()
    if errors:
        raise RuntimeError("Could not confirm both exact screen apps stopped") from errors[0]


def _validate_live_identity(args, expected_deadline: datetime) -> dict:
    from .__main__ import _fetch_model_list
    entries = _fetch_model_list(args).get("data", [])
    if len(entries) != 1 or any(entries[0].get(key) != value for key, value in MODEL_IDENTITY.items()):
        raise ValueError("Endpoint must expose only the pinned released adapter")
    entry = entries[0]
    expected_sampling = {"temperature": TEMPERATURE, "top_p": 1.0, "seed": "random_per_request",
                         "independent_sessions": True, "thinking": "off"}
    envelope = entry.get("serving_envelope", {})
    if (entry.get("sampling") != expected_sampling or envelope.get("strict_resource_caps") is not True
            or envelope.get("gpu") != args.gpu or envelope.get("max_num_seqs") != CONCURRENCY
            or datetime.fromisoformat(envelope.get("deadline_utc", "")) != expected_deadline):
        raise ValueError("Endpoint sampling, deadline or resource caps do not match the screen envelope")
    return entry


def gateway_smoke(base_url: str, credential: str) -> dict:
    """Exercise the actual authenticated public SSE path before any task data."""
    import urllib.request
    from .__main__ import _NoRedirect

    request = urllib.request.Request(base_url + "/chat/completions", method="POST",
        data=json.dumps({"model": BASELINE, "messages": [{"role": "user", "content": "Reply with READY."}],
                         "stream": True, "max_tokens": 16}).encode(),
        headers={"Authorization": "Bearer " + credential, "Content-Type": "application/json"})
    with urllib.request.build_opener(_NoRedirect()).open(request, timeout=90) as response:
        body = response.read(64_001)
        if response.status != 200 or len(body) > 64_000 or "text/event-stream" not in response.headers.get("Content-Type", ""):
            raise RuntimeError("Public gateway smoke did not return bounded HTTP 200 SSE")
    if b"[DONE]" not in body:
        raise RuntimeError("Public gateway smoke SSE did not settle")
    chunks = [json.loads(line[5:].strip()) for line in body.splitlines()
              if line.startswith(b"data:") and line[5:].strip() != b"[DONE]"]
    if (not chunks or any(chunk.get("model") != BASELINE for chunk in chunks)
            or not any(choice.get("delta", {}).get("content") for chunk in chunks for choice in chunk.get("choices", []))):
        raise RuntimeError("Public gateway smoke returned no content from the pinned alias")
    return {"http_status": 200, "stream_settled": True, "model": BASELINE,
            "content_received": True, "task_data_sent": False}


def execute_campaign(args, manifest: dict, selected: list[dict]) -> dict:
    import modal
    from modal.exception import NotFoundError
    from .__main__ import _episode_task, _leased_credentials, _runner_base_url
    from .modal_worker import ModalEpisodeRunner, pi_worker_image, validate_inference_lease
    from .width_campaign import _private_lease_file

    path = args.directory / "difficulty-screen.json"
    report = initialize_report(path, selected, manifest["frozen_hash"])
    save = lambda: _save(path, report, selected)
    # Clear interrupted ownership before opening another serving window.
    for previous in report["deployments"]:
        _stop_deployment(previous, save, modal.App, NotFoundError)
    for sample in report["episodes"]:
        if sample.get("outcome") == "pending":
            _mark_interrupted(sample)
    save()
    if report["gate"]["passed"] and all(summary["attempts"] >= INITIAL_SAMPLES
                                          for summary in report["task_summaries"][:INITIAL_TASKS]):
        report.update(status="complete", stop_reason="mixed_difficulty_gate_passed")
        save()
        return report
    alias = "pi-difficulty-" + uuid4().hex[:16]
    now = datetime.now(timezone.utc)
    deadline = now + timedelta(seconds=WINDOW_SECONDS)
    reservation = (WINDOW_SECONDS + SERVING_STARTUP_AND_DRAIN_SECONDS) * serving_rate(args.gpu)
    adopted = read_record(args.endpoint_deployment) if args.endpoint_deployment else None
    secret = secrets.token_urlsafe(48)
    owned_lease = None
    if adopted is not None:
        deadline = datetime.fromisoformat(adopted["deadline_utc"])
        start = datetime.fromisoformat(adopted["started_at_utc"])
        seconds = (deadline - start).total_seconds()
        if (adopted.get("owner") != "pi_modal.difficulty_screen"
                or adopted.get("gpu") != args.gpu or adopted.get("model_identity") != MODEL_IDENTITY
                or not str(adopted.get("serving_app_name", "")).startswith("pi-difficulty-")
                or not adopted.get("serving_app_id") or start > now or deadline <= now
                or not 0 < seconds <= WINDOW_SECONDS or not args.lease_file):
            raise ValueError("Predeployed adoption requires a dedicated, bounded difficulty-screen deployment receipt and lease")
        reservation = (seconds + SERVING_STARTUP_AND_DRAIN_SECONDS) * serving_rate(args.gpu)
        alias = adopted["serving_app_name"]
    else:
        # Fail locally on the real credential contract before acquiring any
        # cloud app, including a fast-start endpoint with no warmup delay.
        owned_lease = issue_inference_lease(secret, deadline, [BASELINE], deadline)
        validate_inference_lease(owned_lease.token, BASELINE)
    # At least the still-unattempted initial samples must fit before deployment.
    initial_ids = {task["task_id"] for task in selected[:INITIAL_TASKS]}
    remaining_initial = sum(max(0, INITIAL_SAMPLES - sum(row["task_id"] == task_id for row in report["episodes"]))
                            for task_id in initial_ids)
    if reserved_cost(report) + reservation + remaining_initial * WORKER_RESERVATION > BUDGET_USD + 1e-9:
        report.update(status="stopped", stop_reason="insufficient_budget_for_deployment_and_initial_samples")
        save()
        return report
    row = {"owner": "pi_modal.difficulty_screen", "deployment_id": uuid4().hex,
           "started_at_utc": now.isoformat(), "deadline_utc": deadline.isoformat(),
           "reserved_usd": reservation, "gpu": args.gpu, "model_identity": MODEL_IDENTITY,
           "serving_app_name": alias, "serving_app_id": None,
           "worker_app_name": alias + "-workers", "worker_app_id": None,
           "serving_stop_status": "pending", "worker_stop_status": "pending",
           "status": "reserved", "adopted": adopted is not None,
           "startup_and_drain_reserve_seconds": SERVING_STARTUP_AND_DRAIN_SECONDS}
    report["deployments"].append(row)
    save()
    with tempfile.TemporaryDirectory(prefix="pi-screen-leases-") as lease_directory:
        try:
            if adopted is None:
                try:
                    modal.App.lookup(alias)
                except NotFoundError:
                    pass
                else:
                    row["serving_stop_status"] = "not_owned"
                    row["worker_stop_status"] = "not_owned"
                    raise RuntimeError("Fresh isolated app name unexpectedly exists")
                env = {key: value for key, value in os.environ.items() if not key.startswith("PI_MODAL_")}
                env.update(PI_MODAL_APP_NAME=alias, PI_MODAL_GPU=args.gpu,
                           PI_MODAL_BUDGET_USD=str(reservation),
                           PI_MODAL_BASE_REVISION=BASE_MODEL_REVISION,
                           PI_MODAL_BASELINE_REVISION=RELEASED_ADAPTER_REVISION,
                           PI_MODAL_RUN_DEADLINE_UTC=deadline.isoformat(),
                           PI_MODAL_LEASE_SECRET=secret, PI_MODAL_AUTH_MODE="lease",
                           PI_MODAL_MAX_NUM_SEQS=str(CONCURRENCY), PI_MODAL_MAX_MODEL_LEN="16384",
                           PI_MODAL_SAMPLING_TEMPERATURE=str(TEMPERATURE), PI_MODAL_STRICT_RESOURCE_CAPS="1")
                ServingConfig.from_env(env)
                subprocess.run([sys.executable, "-m", "modal", "deploy", "-m", "pi_modal.modal_serving"],
                               env=env, check=True, timeout=max(1, int((deadline - datetime.now(timezone.utc)).total_seconds() - CLEANUP_SECONDS)))
                app = modal.App.lookup(alias)
                row["serving_app_id"] = app.app_id
                row["status"] = "deployed"
                save()
                args.base_url = modal.Function.from_name(alias, "inference").get_web_url().rstrip("/") + "/v1"
                args.lease_file = Path(lease_directory) / "release.token"
                _private_lease_file(args.lease_file, owned_lease.token)
                warmer = ThreadPoolExecutor(max_workers=1)
                try:
                    warmer.submit(_warm, modal.Cls.from_name(alias, "GPUInference")(), BASELINE).result(
                        timeout=max(1, deadline.timestamp() - time.time() - CLEANUP_SECONDS))
                finally:
                    warmer.shutdown(wait=False, cancel_futures=True)
            else:
                app = modal.App.lookup(alias)
                if app.app_id != adopted["serving_app_id"]:
                    row["serving_stop_status"] = "not_owned"
                    row["worker_stop_status"] = "not_owned"
                    raise ValueError("Dedicated serving app identity changed")
                row["serving_app_id"] = app.app_id
                args.base_url = adopted["base_url"]
            args.endpoint_domain = urlsplit(args.base_url).hostname
            args.command, args.model, args.api_key_env = "episode", BASELINE, "PI_MODAL_API_KEY"
            _runner_base_url(args)
            row["base_url"] = args.base_url
            row["live_model_identity"] = _validate_live_identity(args, deadline)
            credential = _leased_credentials(args, BASELINE)[BASELINE]
            claims = validate_inference_lease(credential, BASELINE)
            if claims["exp"] < int(deadline.timestamp()) - 1:
                raise ValueError("Screen lease must cover its entire fixed serving window")
            row["public_gateway_smoke"] = gateway_smoke(args.base_url, credential)
            report["active_deployment_id"] = row["deployment_id"]
            save()
            try:
                modal.App.lookup(row["worker_app_name"])
            except NotFoundError:
                pass
            else:
                row["worker_stop_status"] = "not_owned"
                raise RuntimeError("Fresh isolated worker app name unexpectedly exists")
            worker_app = modal.App.lookup(row["worker_app_name"], create_if_missing=True)
            row["worker_app_id"] = worker_app.app_id
            save()
            runner = ModalEpisodeRunner(app=worker_app, image=pi_worker_image(modal),
                                        endpoint_domains=(args.endpoint_domain,),
                                        sandbox_timeout_seconds=EPISODE_SECONDS + 30)
            trusted = args.verifier_root or args.manifest.parent
            def episode_runner(**kwargs):
                kwargs["task"] = _episode_task(kwargs["task"], trusted)
                result = runner.run(**kwargs, base_url=args.base_url, api_key=credential, coach=None)
                if result.get("run_id") != kwargs["run_id"] or result.get("task_id") != kwargs["task"]["task_id"]:
                    return {"status": "infrastructure_error", "error_kind": "worker_error",
                            "error": "Worker returned a mismatched task or run identity"}
                return result
            @contextmanager
            def workspace_factory(task, run_id, model):
                with tempfile.TemporaryDirectory(prefix="pi-screen-checkout-") as temporary:
                    root = Path(temporary) / "workspace"
                    staging.stage_snapshot(args.snapshots / task["task_id"], task["revision"], root)
                    yield root
            result = run_screen(selected=selected, manifest_hash=manifest["frozen_hash"], receipt_path=path,
                                report=report, episode_runner=episode_runner, workspace_factory=workspace_factory,
                                deadline_unix=deadline.timestamp())
            row["status"] = "complete"
            return result
        except BaseException as error:
            row.update(status="incomplete", error=f"{type(error).__name__}: {str(error)[:300]}")
            raise
        finally:
            # Never stop an unrelated app after an ownership collision.
            for role in ("serving", "worker"):
                if row.get(f"{role}_stop_status") == "not_owned":
                    row.pop(f"{role}_app_name", None)
            try:
                _stop_deployment(row, save, modal.App, NotFoundError)
            finally:
                row["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
                report.pop("active_deployment_id", None)
                save()


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--verifier-root", type=Path)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--gpu", choices=tuple(GPU_RATES_USD_PER_SECOND), default="A100-80GB")
    parser.add_argument("--endpoint-deployment", type=Path,
                        help="Adopt only a dedicated screen deployment receipt with exact owned app ID and bounded envelope")
    parser.add_argument("--lease-file", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true", help="Validate snapshots/verifiers and write receipts without cloud calls")
    mode.add_argument("--execute", action="store_true", help="Deploy, screen/resume within remaining $15 reservation, and stop apps")
    return parser


def main(argv=None) -> int:
    args = make_parser().parse_args(argv)
    for key in ("manifest", "snapshots", "verifier_root", "endpoint_deployment", "lease_file"):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.expanduser().resolve(strict=True))
    args.directory = args.directory.expanduser().resolve()
    if bool(args.lease_file) != bool(args.endpoint_deployment):
        raise ValueError("--lease-file and --endpoint-deployment must be supplied together")
    with screen_lock(args.directory):
        manifest, selected = local_preflight(args)
        path = args.directory / "difficulty-screen.json"
        report = initialize_report(path, selected, manifest["frozen_hash"])
        if args.execute:
            report = execute_campaign(args, manifest, selected)
        else:
            reservation = (WINDOW_SECONDS + SERVING_STARTUP_AND_DRAIN_SECONDS) * serving_rate(args.gpu)
            report["planned_envelope"] = {"gpu": args.gpu, "serving_seconds": WINDOW_SECONDS,
                                           "serving_reserve_usd": reservation,
                                           "sandbox_reserve_per_attempt_usd": WORKER_RESERVATION,
                                           "initial_64_total_reserve_usd": INCIDENTAL_RESERVE_USD + reservation + 64 * WORKER_RESERVATION,
                                           "extended_128_total_reserve_usd": INCIDENTAL_RESERVE_USD + reservation + 128 * WORKER_RESERVATION}
            _save(path, report, selected)
        print(json.dumps({"receipt": str(path), "status": report["status"], "gate": report["gate"],
                          "reserved_usd": reserved_cost(report), "planned_envelope": report.get("planned_envelope")}, indent=2))
        return 0 if args.prepare or report.get("campaign_complete") else 2


if __name__ == "__main__":
    raise SystemExit(main())
