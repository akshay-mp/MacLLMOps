import os

import pytest

from pi_modal.paired_campaign import CANDIDATE
from pi_modal.skill_campaign import (
    ESTIMATED_EPISODE_USD, MAX_CAMPAIGN_ALLOCATION_USD, PAIR_CONCURRENCY,
    SANDBOX_COMPUTE_BUDGET_USD, SERVING_BUDGET_USD, SERVING_RATE_USD_PER_SECOND,
    SERVING_SECONDS, TASK_COUNT, _final_campaign_status, _lease_file,
    _primary_stopped, _skill_eval_argv, _validate_distillation_receipt,
)
from pi_modal.skill_eval import _parser as skill_eval_parser
from pi_modal.training import BASE_MODEL, BASE_MODEL_REVISION


def test_primary_evaluation_must_be_complete_for_exact_candidate_and_stopped():
    checksum = "a" * 64
    report = {
        "status": "complete", "selected_cohort": "target", "selected_task_count": 40,
        "pairs": [{"pair_complete": True, "infrastructure_failure": False} for _ in range(40)],
        "modal_worker_app_id": "worker-app",
        "model_identities": {CANDIDATE: {
            "role": "candidate", "base_model": BASE_MODEL,
            "base_revision": BASE_MODEL_REVISION, "adapter_repo": "modal-volume/checkpoint",
            "adapter_revision": checksum,
        }},
    }
    deployment = {"status": "complete", "candidate_sha256": checksum,
                  "app_id": "serving-app", "worker_app_id": "worker-app",
                  "serving_stop_status": "stopped", "worker_stop_status": "stopped"}

    _primary_stopped(report, deployment, checksum)

    report["pairs"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        _primary_stopped(report, deployment, checksum)


def test_primary_live_app_blocks_skill_launch():
    report = {
        "status": "complete", "selected_cohort": "target", "selected_task_count": 40,
        "pairs": [{"pair_complete": True, "infrastructure_failure": False} for _ in range(40)],
        "modal_worker_app_id": "worker-app",
        "model_identities": {CANDIDATE: {
            "role": "candidate", "base_model": BASE_MODEL,
            "base_revision": BASE_MODEL_REVISION, "adapter_repo": "modal-volume/checkpoint",
            "adapter_revision": "a" * 64,
        }},
    }
    deployment = {"status": "complete", "candidate_sha256": "a" * 64,
                  "app_id": "serving-app", "worker_app_id": "worker-app",
                  "serving_stop_status": "pending", "worker_stop_status": "stopped"}

    with pytest.raises(ValueError, match="must both be stopped"):
        _primary_stopped(report, deployment, "a" * 64)


def test_campaign_envelope_fits_declared_allocation():
    assert TASK_COUNT == 8
    assert PAIR_CONCURRENCY == 4
    assert SERVING_SECONDS == 40 * 60
    assert SERVING_BUDGET_USD == 2.39
    assert SERVING_RATE_USD_PER_SECOND * SERVING_SECONDS < SERVING_BUDGET_USD
    assert SERVING_BUDGET_USD + SANDBOX_COMPUTE_BUDGET_USD <= MAX_CAMPAIGN_ALLOCATION_USD
    assert 2 * TASK_COUNT * ESTIMATED_EPISODE_USD <= SANDBOX_COMPUTE_BUDGET_USD


def test_lease_is_written_with_private_permissions(tmp_path):
    lease = tmp_path / "candidate.token"

    _lease_file(lease, "test-only-opaque-lease")

    assert lease.read_text() == "test-only-opaque-lease\n"
    assert os.stat(lease).st_mode & 0o777 == 0o600


def test_primary_already_absent_and_exact_provider_proof_are_accepted():
    checksum = "a" * 64
    report = {
        "status": "complete", "selected_cohort": "target", "selected_task_count": 40,
        "pairs": [{"pair_complete": True, "infrastructure_failure": False} for _ in range(40)],
        "modal_worker_app_id": "worker-app",
        "model_identities": {CANDIDATE: {
            "role": "candidate", "base_model": BASE_MODEL,
            "base_revision": BASE_MODEL_REVISION, "adapter_repo": "modal-volume/checkpoint",
            "adapter_revision": checksum,
        }},
    }
    deployment = {"status": "complete", "candidate_sha256": checksum,
                  "app_id": "serving-app", "worker_app_id": "worker-app",
                  "serving_stop_status": "already_absent", "worker_stop_status": "stopped"}
    _primary_stopped(report, deployment, checksum)
    deployment["serving_stop_status"] = "provider_unverified"
    proof = {"app_id": "serving-app", "stopped": True, "tasks": 0}
    _primary_stopped(report, deployment, checksum, proof)
    with pytest.raises(ValueError, match="exact campaign App ID"):
        _primary_stopped(report, deployment, checksum,
                         {"app_id": "other-app", "stopped": True, "tasks": 0})


def test_provider_apps_map_must_prove_both_exact_ids_stopped_with_zero_tasks():
    checksum = "a" * 64
    report = {
        "status": "complete", "selected_cohort": "target", "selected_task_count": 40,
        "pairs": [{"pair_complete": True, "infrastructure_failure": False} for _ in range(40)],
        "modal_worker_app_id": "worker-app",
        "model_identities": {CANDIDATE: {
            "role": "candidate", "base_model": BASE_MODEL,
            "base_revision": BASE_MODEL_REVISION, "adapter_repo": "modal-volume/checkpoint",
            "adapter_revision": checksum,
        }},
    }
    deployment = {"status": "complete", "candidate_sha256": checksum,
                  "app_id": "serving-app", "worker_app_id": "worker-app",
                  "serving_stop_status": "provider_unverified",
                  "worker_stop_status": "provider_unverified"}
    proof = {"apps": {
        "serving-app": {"running_tasks": "0", "state": "stopped"},
        "worker-app": {"running_tasks": 0, "state": "stopped"},
    }}

    _primary_stopped(report, deployment, checksum, proof)

    bad_proofs = [
        {"apps": {"serving-app": {"running_tasks": "0", "state": "stopped"},
                  "other-app": {"running_tasks": "0", "state": "stopped"}}},
        {"apps": {"serving-app": {"running_tasks": "0", "state": "stopped"},
                  "worker-app": {"running_tasks": "1", "state": "stopped"}}},
        {"apps": {"serving-app": {"running_tasks": "0", "state": "active"},
                  "worker-app": {"running_tasks": "0", "state": "stopped"}}},
        {"apps": {"serving-app": {"running_tasks": "0", "state": "stopped"}}},
    ]
    for bad_proof in bad_proofs:
        with pytest.raises(ValueError, match="Provider App map"):
            _primary_stopped(report, deployment, checksum, bad_proof)


def test_distillation_receipt_must_match_portable_skill_sha(tmp_path):
    skill = tmp_path / "efficient-verified-repair" / "SKILL.md"
    receipt = {
        "skill": "skills/efficient-verified-repair/SKILL.md",
        "skill_sha256": "8" * 64,
        "agent_skills_validator": "passed",
        "heldout_or_dev_data_used_for_skill_authoring": False,
    }
    _validate_distillation_receipt(receipt, skill, "8" * 64)
    with pytest.raises(ValueError, match="distillation receipt"):
        _validate_distillation_receipt(receipt, skill, "9" * 64)


def test_campaign_forwards_300_second_timeout_and_four_pair_concurrency(tmp_path):
    declaration = {
        "manifest_path": "/dev/manifest.json", "snapshots_path": "/dev/snapshots",
        "verifier_root": "/dev", "skill_path": "/skills/repair/SKILL.md",
        "candidate_adapter_sha256": "a" * 64,
        "dev_task_ids": [f"dev-{n}" for n in range(8)],
    }
    argv = _skill_eval_argv(
        declaration, "https://example.modal/v1", "example.modal",
        tmp_path / "lease", "pi-skill-workers-test", tmp_path / "raw.json",
    )

    args = skill_eval_parser().parse_args(argv)

    assert args.timeout == 300
    assert args.pair_concurrency == 4
    assert args.infra_retries == 1
    assert args.task_id == declaration["dev_task_ids"]
    assert args.codex_coach is False


def test_campaign_status_never_claims_complete_without_verified_raw_result_or_stops():
    stopped = {"worker_stop_status": "already_absent", "serving_stop_status": "stopped"}
    assert _final_campaign_status(stopped, raw_result_verified=True) == "complete"
    assert _final_campaign_status(stopped, raw_result_verified=False) == "incomplete"
    assert _final_campaign_status(
        {**stopped, "serving_stop_status": "unverified_partial_deploy"},
        raw_result_verified=True,
    ) == "incomplete"
    assert _final_campaign_status(
        {**stopped, "serving_stop_status": "stop_failed"}, raw_result_verified=True,
    ) == "cleanup_failed"
