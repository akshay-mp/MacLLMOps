"""Bounded live Modal launcher for the round-two Pi width calibration.

The launcher owns one short-lived B200 release-adapter endpoint and one CPU
worker app. All local cohort, snapshot, budget and output checks happen before
the first Modal deployment. Run with ``python -m pi_modal.width_campaign``.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Sequence
from urllib.parse import urlsplit
from uuid import uuid4

from harness.records import read_record, write_record

from .modal_serving import (
    GPU_RATES_USD_PER_SECOND, GPU_CPU_CORES, GPU_MEMORY_GIB,
    GATEWAY_CPU_CORES, GATEWAY_MEMORY_GIB, CPU_RATE_USD_PER_CORE_SECOND,
    MEMORY_RATE_USD_PER_GIB_SECOND, ServingConfig, issue_inference_lease,
)
from .paired_campaign import APP_NAME, BASELINE, _warm
from .training import (BASE_MODEL, BASE_MODEL_REVISION, RELEASED_ADAPTER,
                       RELEASED_ADAPTER_REVISION)
from .width_sweep import WIDTHS

SERVING_WINDOW = timedelta(minutes=65)
SERVING_BUDGET_USD = 8.25
CALIBRATION_RESERVE_USD = 15.0
BOOT_READINESS_USD = 2.50
TASK_COUNT = 4
GROUP_SIZE = 8
EPISODE_TIMEOUT = 300
EXPECTED_TRAIN_MANIFEST_HASH = "3232d10e96cd0b3f06057d1af8d4237aa5ed0065e35cb4798a8528f315934be0"
EPISODE_COUNT = TASK_COUNT * GROUP_SIZE * len(WIDTHS)
WORKER_CPU_CORES = 2.0
WORKER_MEMORY_GIB = 4.0
WORKER_ACTOR_SECONDS_PER_EPISODE = EPISODE_TIMEOUT + 30
WORKER_VERIFIER_SECONDS_PER_EPISODE = EPISODE_TIMEOUT + 5
WORKER_RESERVE_USD = (
    EPISODE_COUNT * (WORKER_ACTOR_SECONDS_PER_EPISODE + WORKER_VERIFIER_SECONDS_PER_EPISODE)
    * (WORKER_CPU_CORES * CPU_RATE_USD_PER_CORE_SECOND
       + WORKER_MEMORY_GIB * MEMORY_RATE_USD_PER_GIB_SECOND)
)
WORKER_EXTRA_RESERVE_USD = 2.0
SERVING_COMPUTE_RESERVE_USD = SERVING_WINDOW.total_seconds() * (
    GPU_RATES_USD_PER_SECOND["B200"]
    + GPU_CPU_CORES * CPU_RATE_USD_PER_CORE_SECOND
    + GPU_MEMORY_GIB * MEMORY_RATE_USD_PER_GIB_SECOND
    + GATEWAY_CPU_CORES * CPU_RATE_USD_PER_CORE_SECOND
    + GATEWAY_MEMORY_GIB * MEMORY_RATE_USD_PER_GIB_SECOND
)
TOTAL_RESERVE_USD = (BOOT_READINESS_USD + SERVING_COMPUTE_RESERVE_USD
                     + WORKER_RESERVE_USD + WORKER_EXTRA_RESERVE_USD)


@contextmanager
def campaign_lock(directory: Path):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    lock_path = directory / ".width-campaign.lock"
    with lock_path.open("a+") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def validate_local_preflight(*, manifest_path: Path, snapshots: Path,
                             task_ids: Sequence[str], directory: Path,
                             verifier_root: Path | None = None,
                             episode_cost_bound_usd: float = 0.002) -> tuple[dict, list[dict]]:
    """Validate a four-task, train-only cohort and exact local snapshots."""
    from . import staging, tasks

    if len(task_ids) != TASK_COUNT or len(set(task_ids)) != TASK_COUNT:
        raise ValueError("Round-two calibration requires exactly four unique named task IDs")
    if (isinstance(episode_cost_bound_usd, bool) or not math.isfinite(episode_cost_bound_usd)
            or episode_cost_bound_usd <= 0):
        raise ValueError("episode cost bound must be finite and positive")
    if TOTAL_RESERVE_USD > CALIBRATION_RESERVE_USD + 1e-9:
        raise ValueError(
            f"calibration reserve is insufficient: known non-overlapping resource estimate is "
            f"${TOTAL_RESERVE_USD:.2f} > ${CALIBRATION_RESERVE_USD:.2f}"
        )
    trusted_root = verifier_root or manifest_path.resolve().parent
    manifest = tasks.load_manifest(manifest_path, agent_workspace=snapshots,
                                   verifier_root=trusted_root)
    selected = [tasks.get_task(manifest, task_id) for task_id in task_ids]
    if any(task.get("split") != "train" for task in selected):
        raise ValueError("Width calibration accepts train-split tasks only")
    if len(selected) * GROUP_SIZE < max(WIDTHS):
        raise ValueError("Selected cohort cannot fill all 16 concurrent lanes")
    # Resolve every verifier and stage a revision-pinned checkout locally before
    # cloud resources are acquired. Remove these preflight copies immediately.
    with tempfile.TemporaryDirectory(prefix="width-preflight-", dir=directory.parent) as scratch:
        scratch_root = Path(scratch)
        for index, task in enumerate(selected):
            tasks.verify_verifier(task, verifier_root=trusted_root)
            staging.stage_snapshot(snapshots / task["task_id"], task["revision"],
                                   scratch_root / f"snapshot-{index}")
    return manifest, selected


def _private_lease_file(path: Path, token: str) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="ascii") as stream:
            stream.write(token + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_endpoint(url: str, lease_file: Path, alias: str) -> dict:
    from argparse import Namespace
    from .__main__ import _fetch_model_list

    args = Namespace(base_url=url, endpoint_domain=urlsplit(url).hostname,
                     api_key_env="PI_MODAL_API_KEY", lease_file=lease_file,
                     command="episode", model=alias)
    model_list = _fetch_model_list(args)
    entries = model_list.get("data", [])
    if len(entries) != 1:
        raise ValueError("Endpoint must expose exactly the single requested release adapter")
    entry = entries[0]
    if (entry.get("base_model") != BASE_MODEL
            or entry.get("adapter_repo") != RELEASED_ADAPTER
            or entry.get("base_revision") != BASE_MODEL_REVISION
            or entry.get("adapter_revision") != RELEASED_ADAPTER_REVISION
            or entry.get("role") != "baseline"):
        raise ValueError("Endpoint model identity does not match the pinned released Pi adapter")
    return entry


def _renew_leases(secret: str, deadline: datetime, path: Path,
                  stop: threading.Event, errors: list[BaseException]) -> None:
    from .modal_serving import issue_inference_lease

    def issue() -> None:
        expiry = min(deadline, datetime.now(timezone.utc) + timedelta(minutes=45))
        if expiry <= datetime.now(timezone.utc):
            raise RuntimeError("serving deadline passed while renewing inference lease")
        lease = issue_inference_lease(secret, expiry, [BASELINE], deadline)
        _private_lease_file(path, lease.token)

    def renew_loop() -> None:
        while not stop.wait(15 * 60):
            try:
                issue()
            except BaseException as error:
                errors.append(error)
                stop.set()

    renew_loop()


def _measurement_qualification(report: dict, *, child_exit_code: int | None = None,
                              run_started_unix: float | None = None,
                              deadline_unix: float | None = None,
                              receipt_path: Path | None = None) -> dict:
    errors: list[str] = []
    measurements = report.get("measurements")
    rows = [row for row in measurements if isinstance(row, dict)] if isinstance(measurements, list) else []
    measured_widths = [row.get("width") for row in rows]
    if (report.get("widths") != list(WIDTHS) or measured_widths != list(WIDTHS)
            or len(set(measured_widths)) != len(WIDTHS)):
        errors.append("width_dispositions_not_unique_complete_ordered_8_12_16")
    present = {row.get("width"): row for row in rows}
    qualifications = {}
    for width in WIDTHS:
        row = present.get(width)
        row_episodes = row.get("episodes", []) if isinstance(row, dict) else []
        episode_ids = ([episode.get("run_id") for episode in row_episodes if isinstance(episode, dict)]
                       if isinstance(row_episodes, list) else [])
        measured = bool(row and row.get("attempted") == TASK_COUNT * GROUP_SIZE
                        and row.get("scheduled") == TASK_COUNT * GROUP_SIZE
                        and row.get("completed_scheduled_episodes") is True
                        and isinstance(row_episodes, list)
                        and len(row_episodes) == TASK_COUNT * GROUP_SIZE
                        and len(episode_ids) == TASK_COUNT * GROUP_SIZE
                        and all(isinstance(item, str) and item for item in episode_ids)
                        and len(set(episode_ids)) == TASK_COUNT * GROUP_SIZE)
        qualifications[str(width)] = {
            "measured": measured,
            "qualified": bool(measured and row.get("qualified") is True),
            "attempted": row.get("attempted") if row else 0,
            "infrastructure_failures": row.get("infrastructure_failures") if row else None,
            "complete_scored_groups": row.get("complete_scored_groups") if row else 0,
            "unqualified_reasons": row.get("unqualified_reasons") if row else ["measurement_missing"],
        }
    report["width_qualification"] = qualifications
    report["all_widths_qualified"] = all(row["qualified"] for row in qualifications.values())
    if not report["all_widths_qualified"]:
        report["unqualified_widths"] = [int(width) for width, row in qualifications.items()
                                         if not row["qualified"]]
    report["measurement_order_note"] = (
        "Widths run sequentially in fixed 8,12,16 order. There is no order randomization; "
        "warm caches and time drift can affect comparisons."
    )
    created = report.get("created_at_unix")
    completed = report.get("completed_at_unix")
    finalized = (
        report.get("status") == "complete"
        and isinstance(report.get("run_id"), str) and bool(report["run_id"])
        and report.get("completed_widths") == list(WIDTHS)
        and isinstance(created, (int, float)) and not isinstance(created, bool)
        and math.isfinite(created)
        and isinstance(completed, (int, float)) and not isinstance(completed, bool)
        and math.isfinite(completed) and completed >= created
        and completed <= time.time() + 5
        and (run_started_unix is None or created >= run_started_unix - 5)
        and (deadline_unix is None or completed <= deadline_unix)
    )
    if not finalized:
        errors.append("raw_width_sweep_not_freshly_finalized")
    coach = report.get("coach_capacity")
    trace = report.get("coaching_trace")
    joined_coach_metadata = bool(
        isinstance(coach, dict) and coach.get("max_concurrent_coaches") == 4
        and isinstance(coach.get("calls"), int) and not isinstance(coach.get("calls"), bool)
        and coach["calls"] >= 0
        and isinstance(coach.get("unavailable"), int) and not isinstance(coach.get("unavailable"), bool)
        and 0 <= coach["unavailable"] <= coach.get("calls", -1)
        and isinstance(trace, dict)
        and trace.get("scope") == "train_split_only_independently_verified_coached_repairs"
        and isinstance(trace.get("records"), int) and not isinstance(trace.get("records"), bool)
        and trace["records"] >= 0
        and trace["records"] <= coach.get("calls", -1)
    )
    if not joined_coach_metadata:
        errors.append("joined_four_slot_coach_metadata_missing_or_invalid")
    episode_rows: list[dict] = []
    for row in rows:
        episodes = row.get("episodes")
        if not isinstance(episodes, list):
            errors.append("measurement_episode_receipts_missing_or_malformed")
            continue
        episode_rows.extend(episode for episode in episodes if isinstance(episode, dict))
    all_episode_ids = [episode.get("run_id") for episode in episode_rows]
    if (len(all_episode_ids) != len(set(all_episode_ids))
            or any(not isinstance(item, str) or not item for item in all_episode_ids)):
        errors.append("episode_receipts_missing_or_duplicate_run_ids")
    successful_coached = {
        episode.get("run_id"): episode for episode in episode_rows
        if episode.get("verified") is True and episode.get("coach_used") is True
        and isinstance(episode.get("run_id"), str)
    }
    if joined_coach_metadata:
        trace_count = trace["records"]
        if trace_count == 0 and successful_coached:
            errors.append("successful_coached_repairs_missing_from_trace")
        elif trace_count > 0:
            trace_value = trace.get("file")
            trace_file = Path(trace_value) if isinstance(trace_value, str) else None
            if trace_file is not None and not trace_file.is_absolute() and receipt_path:
                trace_file = receipt_path.parent / trace_file
            try:
                trace_rows = ([json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
                              if trace_file is not None else [])
            except (OSError, json.JSONDecodeError):
                trace_rows = []
            trace_ids = [item.get("run_id") for item in trace_rows if isinstance(item, dict)]
            if (trace_count != len(trace_rows) or len(set(trace_ids)) != trace_count
                    or any(run_id not in successful_coached for run_id in trace_ids)
                    or any(item.get("task_id") != successful_coached[item["run_id"]].get("task_id")
                           or item.get("verified") is not True
                           or item.get("width") != successful_coached[item["run_id"]].get("width")
                           or item.get("repeat_index") != successful_coached[item["run_id"]].get("repeat_index")
                           or item.get("split") != "train"
                           for item in trace_rows if isinstance(item, dict))):
                errors.append("coaching_trace_does_not_join_verified_coached_episodes")
    selection_status = report.get("selection_status")
    selected_width = report.get("selected_width")
    if selection_status == "qualified_width_selected":
        selected_row = present.get(selected_width)
        if (selected_width not in WIDTHS or not selected_row
                or selected_row.get("qualified") is not True
                or not qualifications.get(str(selected_width), {}).get("measured")
                or selected_row.get("completed_scheduled_episodes") is not True
                or selected_row.get("attempted") != TASK_COUNT * GROUP_SIZE
                or child_exit_code != 0):
            errors.append("selected_width_not_qualified_complete_or_cleanly_exited")
    elif selection_status != "no_qualified_width":
        errors.append("final_selection_status_missing_or_invalid")
    if selection_status == "no_qualified_width" and child_exit_code not in {0, 2}:
        errors.append("no_qualified_width_child_exit_not_preserved")
    report["acceptance_errors"] = errors
    report["raw_width_sweep_finalized"] = finalized
    report["coach_metadata_joined"] = joined_coach_metadata and not any(
        error.startswith(("successful_coached_repairs", "coaching_trace_does")) for error in errors
    )
    report["campaign_complete"] = (
        selection_status == "qualified_width_selected" and child_exit_code == 0
        and finalized and joined_coach_metadata and not errors
    )
    return report


def run_campaign(args) -> dict:
    from modal import App, Cls, Function
    from modal.exception import NotFoundError

    args.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    report_path = args.directory / "width-campaign.json"
    if report_path.exists():
        prior = read_record(report_path)
        if prior.get("status") == "complete" or prior.get("all_widths_qualified") is True:
            raise ValueError("A successful width campaign already exists in this directory")
        raise ValueError("Output directory already contains a campaign receipt; use a fresh directory")
    leftovers = [path.name for path in args.directory.iterdir()
                 if path.name != ".width-campaign.lock"]
    if leftovers:
        raise ValueError("Output directory must be empty apart from its lock file; use a fresh directory")
    manifest, selected = validate_local_preflight(
        manifest_path=args.manifest, snapshots=args.snapshots,
        task_ids=args.task_id, directory=args.directory,
        verifier_root=args.verifier_root,
        episode_cost_bound_usd=args.episode_cost_bound_usd,
    )
    if any(task.get("split") != "train" for task in manifest["tasks"]):
        raise ValueError("The frozen manifest must contain only train-split tasks")
    if manifest.get("frozen_hash") != EXPECTED_TRAIN_MANIFEST_HASH:
        raise ValueError("The train manifest hash differs from the frozen round-two corpus")
    if any(task.get("split") != "train" for task in selected):
        raise ValueError("The declared sweep cohort must contain train-split tasks only")
    predeclaration = read_record(args.predeclaration)
    declared_ids = predeclaration.get("task_ids")
    if (declared_ids != list(args.task_id)
            or predeclaration.get("model") != BASELINE
            or predeclaration.get("release_revision") != RELEASED_ADAPTER_REVISION
            or predeclaration.get("gpu") != "B200"
            or predeclaration.get("engine_sequence_limit") != 16
            or predeclaration.get("model_context_tokens") != 20480
            or predeclaration.get("group_size") != GROUP_SIZE
            or predeclaration.get("episode_timeout_seconds") != EPISODE_TIMEOUT
            or predeclaration.get("rollout_widths") != list(WIDTHS)
            or predeclaration.get("sol_coach_workers") != 4
            or predeclaration.get("timing_order") != "8,12,16 on one authenticated release endpoint"):
        raise ValueError("The selected tasks or settings do not match the frozen width predeclaration")
    attempt_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    receipt_path = args.directory / f"width-deployment-{attempt_id}.json"
    attempt_started = datetime.now(timezone.utc)
    attempt_started_unix = attempt_started.timestamp()
    deadline = datetime.now(timezone.utc) + SERVING_WINDOW
    deadline_text = deadline.isoformat().replace("+00:00", "Z")
    secret = secrets.token_urlsafe(48)
    receipt = {
        "schema_version": 1, "attempt_id": attempt_id, "status": "reserved",
        "started_at": datetime.now(timezone.utc).isoformat(), "deadline": deadline_text,
        "serving_app_name": APP_NAME, "serving_app_id": None,
        "worker_app_name": None, "worker_app_id": None,
        "gpu": "B200", "max_num_seqs": 16, "max_model_len": 20480,
        "enforce_eager": False, "attention_backend": "FLASH_ATTN",
        "adapter": "released HF Pi adapter", "adapter_revision": RELEASED_ADAPTER_REVISION,
        "known_serving_compute_reserve_usd": SERVING_COMPUTE_RESERVE_USD,
        "serving_budget_usd": SERVING_BUDGET_USD,
        "worker_cpu_memory_estimate_usd": WORKER_RESERVE_USD,
        "worker_extra_reserve_usd": WORKER_EXTRA_RESERVE_USD,
        "boot_readiness_reserve_usd": BOOT_READINESS_USD,
        "overlapping_episode_usage_accounting_reservation_usd": EPISODE_COUNT * args.episode_cost_bound_usd,
        "total_known_non_overlapping_reserve_usd": TOTAL_RESERVE_USD,
        "predeclaration": str(args.predeclaration) if args.predeclaration else None,
        "task_ids": list(args.task_id), "group_size": GROUP_SIZE,
        "episode_timeout_seconds": EPISODE_TIMEOUT,
        "widths": list(WIDTHS), "serving_stop_status": "not_acquired",
        "worker_stop_status": "not_acquired",
    }
    write_record(receipt_path, receipt)
    app = worker_app = None
    lease_stop = threading.Event()
    lease_errors: list[BaseException] = []
    lease_dir = Path(tempfile.mkdtemp(prefix="pi-width-leases-"))
    lease_file = lease_dir / "release.token"
    try:
        # Never attach to or overwrite the boot probe or another operator's app.
        try:
            existing = App.lookup(APP_NAME)
        except NotFoundError:
            existing = None
        if existing is not None:
            raise RuntimeError(f"Modal app {APP_NAME!r} already exists; refusing to reuse it")
        env = {
            **{key: value for key, value in os.environ.items()
               if not key.startswith("PI_MODAL_")},
            "PI_MODAL_GPU": "B200", "PI_MODAL_BUDGET_USD": str(SERVING_BUDGET_USD),
            "PI_MODAL_BASE_REVISION": BASE_MODEL_REVISION,
            "PI_MODAL_BASELINE_REVISION": RELEASED_ADAPTER_REVISION,
            "PI_MODAL_RUN_DEADLINE_UTC": deadline_text,
            "PI_MODAL_LEASE_SECRET": secret, "PI_MODAL_AUTH_MODE": "lease",
            "PI_MODAL_ENFORCE_EAGER": "0", "PI_MODAL_MAX_NUM_SEQS": "16",
            "PI_MODAL_MAX_MODEL_LEN": "20480",
        }
        # Validate the exact deployment envelope locally before invoking Modal.
        ServingConfig.from_env(env)
        subprocess.run([sys.executable, "-m", "modal", "deploy", "-m",
                        "pi_modal.modal_serving"], env=env, check=True,
                       timeout=max(1, int((deadline - datetime.now(timezone.utc)).total_seconds())))
        app = App.lookup(APP_NAME)
        receipt.update({"serving_app_id": app.app_id, "serving_stop_status": "pending",
                        "status": "serving_acquired"})
        write_record(receipt_path, receipt)
        url = Function.from_name(APP_NAME, "inference").get_web_url().rstrip("/") + "/v1"
        if urlsplit(url).hostname is None or not urlsplit(url).hostname.endswith(".modal.run"):
            raise ValueError("Modal returned an unexpected serving endpoint domain")
        worker_name = f"pi-width-workers-{attempt_id.replace('T', '-').replace('Z', '')}"
        worker_app = App.lookup(worker_name, create_if_missing=True)
        receipt.update({"base_url": url, "worker_app_name": worker_name,
                        "worker_app_id": worker_app.app_id,
                        "worker_stop_status": "pending", "status": "deployed"})
        write_record(receipt_path, receipt)
        gpu = Cls.from_name(APP_NAME, "GPUInference")()
        _warm(gpu, BASELINE)
        expiry = min(deadline, datetime.now(timezone.utc) + timedelta(minutes=45))
        _private_lease_file(lease_file, issue_inference_lease(
            secret, expiry, [BASELINE], deadline).token)
        _validate_endpoint(url, lease_file, BASELINE)

        # The sweep receives only the lease file. Its runner verifies the lease
        # scope before each request; the HMAC secret stays in this process.
        args.base_url = url
        args.endpoint_domain = urlsplit(url).hostname
        args.model = BASELINE
        args.lease_file = lease_file
        args.group_size = GROUP_SIZE
        args.timeout = EPISODE_TIMEOUT
        args.modal_app = worker_name
        args.budget_usd = EPISODE_COUNT * args.episode_cost_bound_usd
        args.output = args.directory / "width-sweep-raw.json"
        renewer = threading.Thread(target=_renew_leases, args=(secret, deadline, lease_file,
                              lease_stop, lease_errors), daemon=True)
        renewer.start()
        try:
            command = [sys.executable, "-B", "-m", "pi_modal.width_sweep",
                       "--manifest", str(args.manifest), "--snapshots", str(args.snapshots),
                       "--base-url", url, "--endpoint-domain", urlsplit(url).hostname,
                       "--model", BASELINE, "--lease-file", str(lease_file),
                       "--timeout", str(EPISODE_TIMEOUT), "--modal-app", worker_name,
                       "--group-size", str(GROUP_SIZE), "--episode-cost-bound-usd",
                       str(args.episode_cost_bound_usd), "--budget-usd", str(args.budget_usd),
                       "--output", str(args.output)]
            if args.verifier_root:
                command.extend(("--verifier-root", str(args.verifier_root)))
            for task_id in args.task_id:
                command.extend(("--task-id", task_id))
            remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
            if remaining <= 0:
                raise TimeoutError("Serving deadline expired before the width sweep")
            command.append("--codex-coach")
            child_env = {key: value for key, value in os.environ.items()
                         if not key.startswith("PI_MODAL_")}
            child = subprocess.run(command, env=child_env, check=False,
                                   timeout=max(1, int(remaining)))
            if lease_errors:
                raise RuntimeError("Inference lease renewal failed") from lease_errors[0]
            if not args.output.is_file():
                raise RuntimeError("Width sweep exited without preserving its raw receipt")
            result = read_record(args.output)
            result["width_sweep_exit_code"] = child.returncode
            result["modal_worker_app_id"] = worker_app.app_id
            result["modal_serving_app_id"] = app.app_id
            result = _measurement_qualification(
                result, child_exit_code=child.returncode,
                run_started_unix=attempt_started_unix,
                deadline_unix=deadline.timestamp(), receipt_path=args.output,
            )
            write_record(args.output, result)
            write_record(report_path, result)
            receipt.update({"status": "complete" if result["campaign_complete"] else "incomplete",
                            "width_sweep_exit_code": child.returncode,
                            "width_sweep_receipt": str(args.output),
                            "width_qualification": result["width_qualification"]})
        finally:
            lease_stop.set()
            renewer.join(timeout=2)
    except BaseException as error:
        receipt.update({"status": "incomplete", "error": f"{type(error).__name__}: {str(error)[:300]}"})
        raw_path = args.directory / "width-sweep-raw.json"
        if raw_path.is_file():
            partial = _measurement_qualification(
                read_record(raw_path), run_started_unix=attempt_started_unix,
                deadline_unix=deadline.timestamp(), receipt_path=raw_path,
            )
            write_record(report_path, partial)
            receipt["width_sweep_receipt"] = str(raw_path)
            receipt["width_qualification"] = partial["width_qualification"]
        raise
    finally:
        try:
            if worker_app is not None:
                try:
                    worker_app.stop()
                except NotFoundError:
                    receipt["worker_stop_status"] = "already_absent"
                except Exception as error:
                    receipt.update({"worker_stop_status": "stop_failed",
                                    "worker_stop_error": f"{type(error).__name__}: {str(error)[:200]}"})
                    raise
                else:
                    receipt["worker_stop_status"] = "stopped"
        finally:
            try:
                if app is not None:
                    try:
                        app.stop()
                    except NotFoundError:
                        receipt["serving_stop_status"] = "already_absent"
                    except Exception as error:
                        receipt.update({"serving_stop_status": "stop_failed",
                                        "serving_stop_error": f"{type(error).__name__}: {str(error)[:200]}"})
                        raise
                    else:
                        receipt["serving_stop_status"] = "stopped"
            finally:
                receipt["finished_at"] = datetime.now(timezone.utc).isoformat()
                write_record(receipt_path, receipt)
                lease_stop.set()
                shutil.rmtree(lease_dir, ignore_errors=True)
    return result


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--verifier-root", type=Path)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--task-id", action="append", required=True,
                        help="Exactly four train-split task IDs, repeated four times")
    parser.add_argument("--directory", type=Path, required=True,
                        help="New private output directory for immutable receipts")
    parser.add_argument("--episode-cost-bound-usd", type=float, default=0.002,
                        help="Per-attempt width_sweep accounting cap, overlapping shared serving cost")
    parser.add_argument("--predeclaration", type=Path, required=True,
                        help="Frozen task IDs and campaign settings to match exactly")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    args.directory = args.directory.expanduser().resolve()
    args.manifest = args.manifest.expanduser().resolve(strict=True)
    args.snapshots = args.snapshots.expanduser().resolve(strict=True)
    if args.verifier_root:
        args.verifier_root = args.verifier_root.expanduser().resolve(strict=True)
    args.predeclaration = args.predeclaration.expanduser().resolve(strict=True)
    with campaign_lock(args.directory):
        result = run_campaign(args)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if (result.get("campaign_complete") is True
                 and result.get("selection_status") == "qualified_width_selected") else 2


if __name__ == "__main__":
    raise SystemExit(main())
