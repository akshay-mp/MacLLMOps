"""Bounded A100 operator campaign for the predeclared development skill A/B."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import shlex
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import urlsplit

from harness.records import read_record, write_record

from . import tasks
from .modal_serving import ServingConfig, issue_inference_lease
from .paired_campaign import APP_NAME, CANDIDATE, _checkpoint, _eligible_pair_count, _warm
from .training import BASE_MODEL, BASE_MODEL_REVISION, RELEASED_ADAPTER, RELEASED_ADAPTER_REVISION
from .skill_eval import _validate_skill


SERVING_SECONDS = 40 * 60
SERVING_RATE_USD_PER_SECOND = 0.00095842
SERVING_BUDGET_USD = 2.39
EPISODE_SECONDS = 300
TASK_COUNT = 8
PAIR_CONCURRENCY = 4
MODEL_ALIAS = CANDIDATE
ESTIMATED_EPISODE_USD = 0.021875  # 16 episodes total => $0.35 estimated Sandbox compute.
MAX_CAMPAIGN_ALLOCATION_USD = 2.75
MAX_SKILL_BODY_BYTES = 1_600
SANDBOX_COMPUTE_BUDGET_USD = 0.36


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pi_modal.skill_campaign",
        description="Prepare or run the predeclared, dev-only A100 skill A/B campaign.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Passed main continuation receipt containing the frozen adapter hash.")
    parser.add_argument("--primary-report", type=Path, required=True,
                        help="Completed 40-task A100 paired report for this exact checkpoint.")
    parser.add_argument("--primary-deployment", type=Path, required=True,
                        help="Primary campaign deployment receipt proving both Apps stopped.")
    parser.add_argument("--primary-provider-stop-proof", type=Path,
                        help="Optional provider proof with exact app_id, stopped=true, tasks=0.")
    parser.add_argument("--evaluation-plan", type=Path, required=True,
                        help="Frozen round-two evaluation-plan.json defining the exact dev cohort.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--verifier-root", type=Path)
    parser.add_argument("--skill", type=Path, required=True,
                        help="Tiny portable skills/<name>/SKILL.md distilled from guided fixes.")
    parser.add_argument("--distillation-receipt", type=Path, required=True,
                        help="Receipt binding the approved portable skill SHA-256.")
    parser.add_argument("--predeclaration", type=Path, required=True,
                        help="Frozen JSON created with --prepare and reviewed before --execute.")
    parser.add_argument("--directory", type=Path, required=True,
                        help="Private output directory for deployment journal and raw A/B report.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true", help="Validate inputs and write predeclaration; no Modal calls.")
    mode.add_argument("--execute", action="store_true", help="Deploy, run the frozen A/B, and stop both Modal Apps.")
    return parser


@contextmanager
def _campaign_lock(directory: Path):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    lock_path = directory / ".skill-campaign.lock"
    with lock_path.open("a+") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_distillation_receipt(receipt: dict, skill_path: Path, skill_sha256: str) -> None:
    registered_path = Path(receipt.get("skill", ""))
    if (receipt.get("skill_sha256", "").lower() != skill_sha256.lower()
            or registered_path.name != "SKILL.md"
            or registered_path.parent.name != skill_path.parent.name
            or receipt.get("agent_skills_validator") != "passed"
            or receipt.get("heldout_or_dev_data_used_for_skill_authoring") is not False):
        raise ValueError("The portable skill must match its validated, train-only distillation receipt SHA-256.")


def _primary_stopped(report: dict, deployment: dict, checksum: str,
                     provider_stop_proof: dict | None = None) -> None:
    identities = report.get("model_identities")
    candidate = identities.get(CANDIDATE) if isinstance(identities, dict) else None
    if (report.get("status") != "complete" or report.get("selected_cohort") != "target"
            or report.get("selected_task_count") != 40 or _eligible_pair_count(report) != 40
            or not isinstance(candidate, dict)
            or candidate.get("role") != "candidate"
            or candidate.get("base_model") != BASE_MODEL
            or candidate.get("base_revision") != BASE_MODEL_REVISION
            or not str(candidate.get("adapter_repo", "")).startswith("modal-volume/")
            or candidate.get("adapter_revision", "").lower() != checksum.lower()):
        raise ValueError("The primary A100 paired report is incomplete or belongs to another checkpoint.")
    stopped_statuses = {"stopped", "already_absent"}
    proven_app_ids: set[str] = set()
    expected_app_ids = {deployment.get("app_id"), deployment.get("worker_app_id")}
    if provider_stop_proof is not None:
        apps = provider_stop_proof.get("apps")
        if apps is not None:
            if (not isinstance(apps, dict) or set(apps) != expected_app_ids
                    or any(not isinstance(app_id, str) or not isinstance(record, dict)
                           or record.get("state") != "stopped"
                           or not _is_zero_task_count(record.get("running_tasks", record.get("tasks")))
                           for app_id, record in apps.items())):
                raise ValueError("Provider App map must prove both exact campaign IDs stopped with zero running tasks.")
            proven_app_ids.update(apps)
        elif "app_id" in provider_stop_proof:
            app_id = provider_stop_proof.get("app_id")
            if (not isinstance(app_id, str)
                    or provider_stop_proof.get("stopped") is not True
                    or not _is_zero_task_count(provider_stop_proof.get("tasks"))
                    or app_id not in expected_app_ids):
                raise ValueError("Provider stop proof must bind an exact campaign App ID, stopped=true, and tasks=0.")
            proven_app_ids.add(app_id)
        else:
            raise ValueError("Provider stop proof must contain an exact app_id or an apps map.")
    if (deployment.get("status") != "complete"
            or deployment.get("candidate_sha256", "").lower() != checksum.lower()
            or not deployment.get("app_id") or not deployment.get("worker_app_id")
            or report.get("modal_worker_app_id") != deployment.get("worker_app_id")
            or not (deployment.get("serving_stop_status") in stopped_statuses
                    or deployment.get("app_id") in proven_app_ids)
            or not (deployment.get("worker_stop_status") in stopped_statuses
                    or deployment.get("worker_app_id") in proven_app_ids)):
        raise ValueError("The primary A100 serving and worker Apps must both be stopped before skill evaluation.")


def _is_zero_task_count(value: object) -> bool:
    return (isinstance(value, int) and not isinstance(value, bool) and value == 0) or (
        isinstance(value, str) and value.strip() == "0"
    )


def _build_predeclaration(args) -> dict:
    checkpoint_path = args.checkpoint.resolve(strict=True)
    primary_report_path = args.primary_report.resolve(strict=True)
    primary_deployment_path = args.primary_deployment.resolve(strict=True)
    checkpoint = read_record(checkpoint_path)
    adapter_path, adapter_sha256 = _checkpoint(checkpoint)
    if (checkpoint.get("base_model") != BASE_MODEL or checkpoint.get("released_adapter") != RELEASED_ADAPTER
            or checkpoint.get("base_model_revision") != BASE_MODEL_REVISION
            or checkpoint.get("released_adapter_revision") != RELEASED_ADAPTER_REVISION):
        raise ValueError("The checkpoint does not match the frozen base and released adapter pins.")
    report, deployment = read_record(primary_report_path), read_record(primary_deployment_path)
    proof_path = getattr(args, "primary_provider_stop_proof", None)
    proof_path = proof_path.resolve(strict=True) if proof_path is not None else None
    proof = read_record(proof_path) if proof_path else None
    _primary_stopped(report, deployment, adapter_sha256, proof)
    plan_path = args.evaluation_plan.resolve(strict=True)
    if plan_path.name != "evaluation-plan.json":
        raise ValueError("Use the frozen evaluation-plan.json file for this campaign.")
    plan = read_record(plan_path)
    skill, skill_sha, body = _validate_skill(args.skill)
    receipt_path = args.distillation_receipt.resolve(strict=True)
    receipt = read_record(receipt_path)
    _validate_distillation_receipt(receipt, skill, skill_sha)
    if len(body.encode("utf-8")) > MAX_SKILL_BODY_BYTES:
        raise ValueError("The campaign skill body must be at most 1600 UTF-8 bytes.")
    manifest_path = args.manifest.resolve(strict=True)
    snapshots_path = args.snapshots.resolve(strict=True)
    verifier_root = (args.verifier_root or manifest_path.parent).resolve(strict=True)
    manifest = tasks.load_manifest(
        manifest_path, agent_workspace=snapshots_path, verifier_root=verifier_root,
    )
    dev_tasks = [task for task in manifest["tasks"] if task["split"] == "dev"]
    if len(dev_tasks) != TASK_COUNT or len({task["task_id"] for task in dev_tasks}) != TASK_COUNT:
        raise ValueError("The frozen skill cohort must contain exactly eight development tasks.")
    task_ids = [task["task_id"] for task in dev_tasks]
    if (plan.get("dev_manifest_sha256") != _sha256(manifest_path)
            or plan.get("dev_task_ids") != task_ids
            or plan.get("dev_coach") is not False
            or plan.get("dev_episode_timeout_seconds") != EPISODE_SECONDS
            or plan.get("dev_pair_concurrency") != PAIR_CONCURRENCY
            or plan.get("fresh_final_serving_gpu") != "A100-80GB"
            or plan.get("fresh_final_training_skill_enabled") is not False):
        raise ValueError("The evaluation plan does not match the frozen dev A/B cohort settings.")
    task_declarations = []
    for task in dev_tasks:
        snapshot = snapshots_path / task["task_id"]
        if snapshot.is_symlink() or not snapshot.is_dir():
            raise ValueError(f"Missing pinned dev snapshot for {task['task_id']!r}.")
        expected_digest = task.get("revision", {}).get("content_sha256")
        if expected_digest and tasks.workspace_digest(snapshot).lower() != expected_digest.lower():
            raise ValueError(f"Dev snapshot {task['task_id']!r} differs from its frozen content SHA-256.")
        tasks.verify_verifier(task, verifier_root=verifier_root)
        task_declarations.append({
            "task_id": task["task_id"], "revision": task["revision"],
            "family": task["family"], "difficulty": task["difficulty"],
        })
    return {
        "schema_version": 1,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_file_sha256": _sha256(checkpoint_path),
        "candidate_adapter_path": adapter_path,
        "candidate_adapter_sha256": adapter_sha256,
        "base_model": BASE_MODEL,
        "base_revision": BASE_MODEL_REVISION,
        "released_adapter": RELEASED_ADAPTER,
        "released_adapter_revision": RELEASED_ADAPTER_REVISION,
        "primary_report_path": str(primary_report_path),
        "primary_report_file_sha256": _sha256(primary_report_path),
        "primary_deployment_path": str(primary_deployment_path),
        "primary_deployment_file_sha256": _sha256(primary_deployment_path),
        "primary_provider_stop_proof_path": str(proof_path) if proof_path else None,
        "primary_provider_stop_proof_sha256": _sha256(proof_path) if proof_path else None,
        "distillation_receipt_path": str(receipt_path),
        "distillation_receipt_sha256": _sha256(receipt_path),
        "evaluation_plan_path": str(plan_path),
        "evaluation_plan_file_sha256": _sha256(plan_path),
        "manifest_path": str(manifest_path),
        "manifest_file_sha256": _sha256(manifest_path),
        "manifest_frozen_hash": manifest["frozen_hash"],
        "snapshots_path": str(snapshots_path),
        "verifier_root": str(verifier_root),
        "dev_task_ids": task_ids,
        "dev_tasks": task_declarations,
        "skill_path": str(skill),
        "portable_pi_command": f"pi --skill {shlex.quote(str(skill))}",
        "skill_sha256": skill_sha,
        "skill_body_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "skill_body": body,
        "model_alias": MODEL_ALIAS,
        "gpu": "A100-80GB",
        "serving_seconds": SERVING_SECONDS,
        "serving_budget_usd": SERVING_BUDGET_USD,
        "serving_modeled_cost_usd": round(SERVING_RATE_USD_PER_SECOND * SERVING_SECONDS, 4),
        "episode_timeout_seconds": EPISODE_SECONDS,
        "sandbox_estimated_cost_usd": SANDBOX_COMPUTE_BUDGET_USD,
        "sandbox_initial_arms_estimated_cost_usd": 2 * TASK_COUNT * ESTIMATED_EPISODE_USD,
        "infra_retries_per_arm": 1,
        "pair_concurrency": PAIR_CONCURRENCY,
        "coach": "disabled in both arms",
        "arm_order": "alternating AB/BA; sequential within each task pair",
        "max_campaign_allocation_usd": MAX_CAMPAIGN_ALLOCATION_USD,
    }


def _lease_file(path: Path, token: str) -> None:
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="ascii") as stream:
        temporary = Path(stream.name)
        try:
            os.chmod(temporary, 0o600)
            stream.write(token + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _write_attempt(path: Path, deployment: dict) -> None:
    write_record(path, deployment)


def _final_campaign_status(deployment: dict, *, raw_result_verified: bool) -> str:
    stopped = {"stopped", "already_absent", "stopped_after_partial_deploy"}
    if "stop_failed" in {deployment.get("worker_stop_status"), deployment.get("serving_stop_status")}:
        return "cleanup_failed"
    if (not raw_result_verified
            or deployment.get("worker_stop_status") not in stopped
            or deployment.get("serving_stop_status") not in stopped):
        return "incomplete"
    return "complete"


def _skill_eval_argv(declaration: dict, base_url: str, endpoint_domain: str,
                     lease_path: Path, worker_name: str, report_path: Path) -> list[str]:
    argv = [
        "--manifest", declaration["manifest_path"],
        "--snapshots", declaration["snapshots_path"],
        "--verifier-root", declaration["verifier_root"],
        "--skill", declaration["skill_path"],
        "--model", MODEL_ALIAS,
        "--candidate-adapter-sha256", declaration["candidate_adapter_sha256"],
        "--base-url", base_url, "--endpoint-domain", endpoint_domain,
        "--lease-file", str(lease_path), "--timeout", str(EPISODE_SECONDS),
        "--pair-concurrency", str(PAIR_CONCURRENCY),
        "--infra-retries", "1",
        "--sandbox-compute-budget-usd", str(SANDBOX_COMPUTE_BUDGET_USD),
        "--estimated-episode-usd", str(ESTIMATED_EPISODE_USD),
        "--modal-app", worker_name, "--output", str(report_path),
        "--journal", str(report_path.with_suffix(report_path.suffix + ".journal.json")),
    ]
    for task_id in declaration["dev_task_ids"]:
        argv.extend(("--task-id", task_id))
    return argv


def _stop_prior_attempts(directory: Path, App, *, not_found_error: type[Exception]) -> None:
    for path in sorted(directory.glob("skill-deployment-*.json")):
        deployment = read_record(path)
        for prefix in ("serving", "worker"):
            name = deployment.get(f"{prefix}_app_name") or (APP_NAME if prefix == "serving" else None)
            app_id = deployment.get(f"{prefix}_app_id")
            status_key = f"{prefix}_stop_status"
            if deployment.get(status_key) in {"stopped", "already_absent", "stopped_after_partial_deploy"}:
                continue
            if not app_id or not name:
                if deployment.get(status_key) == "pending":
                    raise RuntimeError(f"Prior {prefix} App has no recorded ID; refusing to guess its owner.")
                continue
            try:
                app = App.lookup(name)
            except not_found_error:
                deployment[status_key] = "already_absent"
            else:
                if app.app_id != app_id:
                    deployment[status_key] = "different_app_present"
                    _write_attempt(path, deployment)
                    raise RuntimeError(f"A different Modal App occupies recorded name {name!r}.")
                try:
                    app.stop()
                except not_found_error:
                    deployment[status_key] = "already_absent"
                else:
                    deployment[status_key] = "stopped"
            _write_attempt(path, deployment)


def _run(args, declaration: dict) -> dict:
    from modal import App, Cls, Function
    from modal.exception import NotFoundError

    _stop_prior_attempts(args.directory, App, not_found_error=NotFoundError)
    if list(args.directory.glob("skill-deployment-*.json")):
        raise ValueError("A prior skill campaign attempt exists; use a new reviewed budget/predeclaration to retry.")
    try:
        App.lookup(APP_NAME)
    except NotFoundError:
        pass
    else:
        raise RuntimeError(f"Modal App {APP_NAME!r} is still present; stop the prior campaign first.")

    started = datetime.now(timezone.utc)
    deadline = started + timedelta(seconds=SERVING_SECONDS)
    attempt_id = started.strftime("%Y%m%dT%H%M%S%fZ")
    worker_name = f"pi-skill-workers-{attempt_id}"
    journal = args.directory / f"skill-deployment-{attempt_id}.json"
    deployment = {
        "attempt_id": attempt_id, "status": "reserved", "started_at": started.isoformat(),
        "deadline": deadline.isoformat(), "candidate_sha256": declaration["candidate_adapter_sha256"],
        "app_name": APP_NAME, "worker_app_name": worker_name,
        "serving_budget_usd": SERVING_BUDGET_USD,
        "sandbox_estimated_cost_usd": declaration["sandbox_estimated_cost_usd"],
        "known_total_envelope_usd": declaration["serving_modeled_cost_usd"] + declaration["sandbox_estimated_cost_usd"],
        "hard_max_compute_plus_sandbox_usd": SERVING_BUDGET_USD + declaration["sandbox_estimated_cost_usd"],
        "serving_app_id": None, "worker_app_id": None,
        "serving_stop_status": "not_acquired", "worker_stop_status": "not_acquired",
        "predeclaration_sha256": _sha256(args.predeclaration),
    }
    _write_attempt(journal, deployment)
    secret = secrets.token_urlsafe(48)
    env = {
        **os.environ,
        "PI_MODAL_GPU": "A100-80GB",
        "PI_MODAL_BUDGET_USD": str(SERVING_BUDGET_USD),
        "PI_MODAL_BASE_REVISION": BASE_MODEL_REVISION,
        "PI_MODAL_BASELINE_REVISION": RELEASED_ADAPTER_REVISION,
        "PI_MODAL_RUN_DEADLINE_UTC": deadline.isoformat(),
        "PI_MODAL_LEASE_SECRET": secret,
        "PI_MODAL_ENFORCE_EAGER": "1",
        "PI_MODAL_MAX_NUM_SEQS": "8",
        "PI_MODAL_CANDIDATE_ADAPTER_PATH": declaration["candidate_adapter_path"],
        "PI_MODAL_CANDIDATE_ADAPTER_SHA256": declaration["candidate_adapter_sha256"],
    }
    ServingConfig.from_env(env)
    app = worker_app = None
    raw_result_verified = False
    try:
        subprocess.run([sys.executable, "-m", "modal", "deploy", "-m", "pi_modal.modal_serving"],
                       env=env, check=True, timeout=SERVING_SECONDS)
        app = App.lookup(APP_NAME)
        deployment.update({"serving_app_id": app.app_id, "status": "serving_acquired",
                           "serving_stop_status": "pending"})
        _write_attempt(journal, deployment)
        url = Function.from_name(APP_NAME, "inference").get_web_url().rstrip("/") + "/v1"
        worker_app = App.lookup(worker_name, create_if_missing=True)
        deployment.update({"base_url": url, "worker_app_id": worker_app.app_id,
                           "worker_app_ids": [worker_app.app_id],
                           "worker_stop_status": "pending", "status": "deployed"})
        _write_attempt(journal, deployment)
        _warm(Cls.from_name(APP_NAME, "GPUInference")(), MODEL_ALIAS)

        with TemporaryDirectory(prefix="pi-skill-leases-") as temporary:
            lease_path = Path(temporary) / "candidate.token"
            expires = min(deadline, datetime.now(timezone.utc) + timedelta(minutes=35))
            token = issue_inference_lease(secret, expires, [MODEL_ALIAS], deadline).token
            _lease_file(lease_path, token)
            report_path = args.directory / "skill-ab.json"
            child_journal = report_path.with_suffix(report_path.suffix + ".journal.json")
            deployment.update({"raw_report": str(report_path),
                               "episode_journal": str(child_journal),
                               "worker_app_ids": [worker_app.app_id]})
            _write_attempt(journal, deployment)
            child_args = _skill_eval_argv(
                declaration, url, urlsplit(url).hostname, lease_path, worker_name, report_path,
            )
            command = [sys.executable, "-B", "-m", "pi_modal.skill_eval", *child_args]
            skill_eval_env = dict(env)
            skill_eval_env.pop("PI_MODAL_LEASE_SECRET", None)
            child_status = None
            for child_attempt in range(2):
                remaining = max(1, int((deadline - datetime.now(timezone.utc)).total_seconds()))
                child_timeout = max(1, remaining - 60) if child_attempt == 0 else remaining
                try:
                    child_status = subprocess.run(command, check=False, env=skill_eval_env,
                                                  timeout=child_timeout).returncode
                except subprocess.TimeoutExpired:
                    child_status = None
                if child_journal.is_file():
                    journal_record = read_record(child_journal)
                    for app_id in journal_record.get("modal_app_ids", []):
                        if app_id not in deployment.setdefault("worker_app_ids", []):
                            deployment["worker_app_ids"].append(app_id)
                    if journal_record.get("modal_app_ids"):
                        deployment["worker_app_id"] = journal_record["modal_app_ids"][-1]
                    _write_attempt(journal, deployment)
                if child_status == 0:
                    break
                if child_attempt == 0 and remaining > 90:
                    command.append("--resume")
                    continue
                raise RuntimeError("Skill A/B child exited without a complete report; inspect its durable journal.")
            if not report_path.is_file():
                raise RuntimeError("Skill A/B runner did not write its raw report.")
            raw_report = read_record(report_path)
            if (raw_report.get("status") != "complete"
                    or raw_report.get("measurement_status") not in {"measured", "unmeasured"}
                    or raw_report.get("model_identity", {}).get("id") != MODEL_ALIAS
                    or raw_report.get("model_identity", {}).get("adapter_revision", "").lower()
                    != declaration["candidate_adapter_sha256"].lower()
                    or raw_report.get("skill", {}).get("sha256") != declaration["skill_sha256"]
                    or raw_report.get("skill", {}).get("body") != declaration["skill_body"]
                    or len(raw_report.get("results", [])) != TASK_COUNT
                    or [row.get("task_id") for row in raw_report.get("results", [])]
                    != declaration["dev_task_ids"]):
                raise RuntimeError("The observed skill A/B result differs from the frozen predeclaration.")
            raw_result_verified = True
            deployment.update({"status": raw_report.get("status", "result_recorded"),
                               "raw_report": str(report_path),
                               "valid_pair_count": raw_report.get("summary", {}).get("valid_pair_count"),
                               "measurement_status": raw_report.get("measurement_status")})
            _write_attempt(journal, deployment)
            return {"deployment": deployment, "report": raw_report}
    finally:
        try:
            if worker_app is not None:
                try:
                    worker_app.stop()
                except NotFoundError:
                    deployment["worker_stop_status"] = "already_absent"
                except Exception as error:
                    deployment["worker_stop_status"] = "stop_failed"
                    deployment["worker_stop_error"] = f"{type(error).__name__}: {str(error)[:200]}"
                    raise
                else:
                    deployment["worker_stop_status"] = "stopped"
                # A timed-out child may have been killed before its own
                # finally block stopped a later worker App with the same
                # campaign-unique name. Reconcile only against IDs recorded
                # by this attempt; never stop a different App at that name.
                owned_ids = set(deployment.get("worker_app_ids", []))
                try:
                    latest_worker = App.lookup(worker_name)
                except NotFoundError:
                    pass
                else:
                    if latest_worker.app_id not in owned_ids:
                        deployment["worker_stop_status"] = "different_app_present"
                    elif latest_worker.app_id != worker_app.app_id:
                        try:
                            latest_worker.stop()
                        except NotFoundError:
                            deployment["worker_stop_status"] = "already_absent"
                        except Exception as error:
                            deployment["worker_stop_status"] = "stop_failed"
                            deployment["worker_stop_error"] = f"{type(error).__name__}: {str(error)[:200]}"
                            raise
                        else:
                            deployment["worker_stop_status"] = "stopped"
            else:
                try:
                    partial_worker = App.lookup(worker_name)
                except NotFoundError:
                    pass
                else:
                    deployment["worker_app_id"] = partial_worker.app_id
                    try:
                        partial_worker.stop()
                    except NotFoundError:
                        deployment["worker_stop_status"] = "already_absent"
                    except Exception as error:
                        deployment["worker_stop_status"] = "stop_failed"
                        deployment["worker_stop_error"] = f"{type(error).__name__}: {str(error)[:200]}"
                        raise
                    else:
                        deployment["worker_stop_status"] = "stopped_after_partial_deploy"
        finally:
            try:
                if app is not None:
                    try:
                        app.stop()
                    except NotFoundError:
                        deployment["serving_stop_status"] = "already_absent"
                    except Exception as error:
                        deployment["serving_stop_status"] = "stop_failed"
                        deployment["serving_stop_error"] = f"{type(error).__name__}: {str(error)[:200]}"
                        raise
                    else:
                        deployment["serving_stop_status"] = "stopped"
                else:
                    # APP_NAME is shared by primary campaigns. If deploy failed
                    # before this attempt acquired its exact App ID, never
                    # discover and stop whichever deployment happens to occupy
                    # that name. The configured deadline bounds any orphan.
                    deployment["serving_stop_status"] = "unverified_partial_deploy"
            finally:
                deployment["finished_at"] = datetime.now(timezone.utc).isoformat()
                deployment["status"] = _final_campaign_status(
                    deployment, raw_result_verified=raw_result_verified,
                )
                _write_attempt(journal, deployment)


def run(args) -> dict:
    if args.directory.is_symlink():
        raise ValueError("Campaign output directory must not be a symlink.")
    declaration = _build_predeclaration(args)
    if args.prepare:
        if args.predeclaration.exists():
            if read_record(args.predeclaration) != declaration:
                raise ValueError("Existing predeclaration differs from current inputs.")
        else:
            write_record(args.predeclaration, declaration)
        return {"status": "prepared", "predeclaration": str(args.predeclaration),
                "predeclaration_sha256": _sha256(args.predeclaration), "identity": declaration}
    if not args.predeclaration.is_file() or read_record(args.predeclaration) != declaration:
        raise ValueError("Predeclaration is missing or input identity changed; run --prepare and review again.")
    if declaration["serving_modeled_cost_usd"] + declaration["sandbox_estimated_cost_usd"] > MAX_CAMPAIGN_ALLOCATION_USD:
        raise ValueError("The frozen campaign cost envelope exceeds its $2.75 allocation.")
    with _campaign_lock(args.directory):
        return _run(args, declaration)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = run(args)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError,
            subprocess.TimeoutExpired) as error:
        print(f"pi-modal-skill-campaign: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
