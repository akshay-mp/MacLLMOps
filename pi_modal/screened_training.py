"""Fresh released-adapter admission and conservative round-three resource envelope.

The legacy pilot-ancestor continuation policy is intentionally unchanged.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from .training import (BASE_MODEL, BASE_MODEL_REVISION, RELEASED_ADAPTER,
                       RELEASED_ADAPTER_REVISION, TrainingPreflightError, make_config)

MODE = "screened_release_v1"
# Includes GPU loading and paused development evaluation. Actor/verifier CPU
# limits are 2 vCPU / 4 GiB each; at most 12 episodes, two sandboxes each.
HARD_SECONDS = 5400
WORKER_DRAIN_SECONDS = 600
WORKER_MAX_HOURLY_USD = 0.379872  # conservative ceiling for 2 vCPU + 4 GiB
FIXED_RESERVE_USD = 2.5  # CPU preflight, image/startup/storage and billing headroom


def budget_plan() -> dict[str, Any]:
    trainer = (2 * 6.2496 + 1.27) * (HARD_SECONDS + 302) / 3600
    workers = 32 * WORKER_MAX_HOURLY_USD * (HARD_SECONDS + WORKER_DRAIN_SECONDS) / 3600
    total = trainer + workers + FIXED_RESERVE_USD
    if total > 45:
        raise TrainingPreflightError("screened training resource envelope exceeds $45")
    return {"phase_cap_usd": 45.0, "hard_seconds": HARD_SECONDS,
            "trainer_gpu_pair_cpu_memory_usd": trainer,
            "worker_ceiling_usd": workers, "fixed_reserve_usd": FIXED_RESERVE_USD,
            "planned_all_in_ceiling_usd": total,
            "development_reuses_training_gpu": True,
            "billing_reconciliation_required": True}


def make_screened_config():
    return replace(make_config(phase="main", group_size=8, max_steps=24,
                               max_concurrent_rollouts=12, max_runtime_hours=1.5),
                   experiment_mode=MODE)


def validate_raw_screen(catalog: Mapping[str, Any], report: Mapping[str, Any]) -> None:
    from .difficulty_screen import MODEL_IDENTITY, PROTOCOL, summarize, _outcome
    selected = catalog["tasks"]
    binding = {"manifest_frozen_hash": catalog["frozen_hash"], "protocol": PROTOCOL,
               "model_identity": MODEL_IDENTITY,
               "tasks": [{key: task[key] for key in ("task_id", "family", "revision")} for task in selected]}
    if (report.get("binding") != binding or report.get("model_identity") != MODEL_IDENTITY
            or report.get("protocol") != PROTOCOL or report.get("status") != "complete"
            or report.get("initial_task_ids") != [task["task_id"] for task in selected[:16]]
            or len(selected) < 16):
        raise TrainingPreflightError("raw screen policy, protocol or frozen binding is invalid")
    episodes = report.get("episodes", [])
    referenced = {episode.get("deployment_id") for episode in episodes}
    deployments = report.get("deployments", [])
    deployed = {}
    for row in deployments:
        if (row.get("serving_stop_status") not in {"stopped", "already_absent"}
                or row.get("worker_stop_status") not in {"stopped", "already_absent"}):
            raise TrainingPreflightError("screen deployment cleanup is incomplete")
        if row.get("deployment_id") not in referenced:
            continue
        identity = row.get("live_model_identity", {})
        if (not row.get("deployment_id") or row["deployment_id"] in deployed
                or row.get("model_identity") != MODEL_IDENTITY
                or any(identity.get(key) != value for key, value in MODEL_IDENTITY.items())
                or identity.get("sampling") != {"temperature": .8, "top_p": 1.0,
                    "seed": "random_per_request", "independent_sessions": True, "thinking": "off"}
                or row.get("serving_stop_status") not in {"stopped", "already_absent"}
                or row.get("worker_stop_status") not in {"stopped", "already_absent"}
                or not str(row.get("serving_app_id", "")).startswith("ap-")
                or not str(row.get("worker_app_id", "")).startswith("ap-")):
            raise TrainingPreflightError("screen deployment identity or closed lifecycle is unproven")
        deployed[row["deployment_id"]] = row
    if not deployed:
        raise TrainingPreflightError("screen has no verified deployment")
    episodes = report.get("episodes", [])
    seen, run_ids = set(), set()
    tasks = {task["task_id"]: task for task in selected}
    for episode in episodes:
        key = (episode.get("task_id"), episode.get("sample_index"))
        result = episode.get("result")
        run_id = episode.get("run_id")
        if (key in seen or not isinstance(run_id, str) or not run_id or run_id in run_ids
                or key[0] not in tasks or type(key[1]) is not int or not 1 <= key[1] <= 8
                or episode.get("family") != tasks[key[0]]["family"]
                or episode.get("zero_shot") is not True
                or episode.get("deployment_id") not in deployed
                or not isinstance(result, dict) or not result.get("status")
                or result.get("run_id", run_id) != run_id
                or result.get("task_id", key[0]) != key[0]
                or episode.get("outcome") != _outcome(result)
                or (_outcome(result) != "infrastructure" and
                    (result.get("coach_used") is not False or
                     result.get("verified") is not (_outcome(result) == "success")))):
            raise TrainingPreflightError("raw screen episode identity or outcome is invalid")
        seen.add(key)
        run_ids.add(run_id)
    if not all((task["task_id"], index) in seen for task in selected[:16] for index in range(1, 5)):
        raise TrainingPreflightError("screen must attempt the full initial sixteen-by-four cohort")
    recomputed = summarize(selected, episodes)
    if any(report.get(key) != value for key, value in recomputed.items()):
        raise TrainingPreflightError("screen summaries differ from raw episode outcomes")


def admission(root: Path, report_path: Path) -> dict[str, Any]:
    """Recompute the learning-value gate; never trust a boolean alone."""
    catalog = json.loads((root / "train_manifest.json").read_text())
    # The normal cloud validators bind qualification, snapshots and verifiers.
    # This additional gate binds learning-value screening to the frozen catalog.
    report = json.loads(report_path.read_text())
    if (report.get("schema_version") != 1 or report.get("status") != "complete"
            or report.get("manifest_frozen_hash") != catalog.get("frozen_hash")
            or report.get("gate", {}).get("passed") is not True):
        raise TrainingPreflightError("screen admission is missing or belongs to another frozen corpus")
    validate_raw_screen(catalog, report)
    tasks = {row["task_id"]: row for row in catalog["tasks"]}
    summaries = {row["task_id"]: row for row in report.get("task_summaries", [])}
    mixed = report.get("mixed_task_ids", [])
    explore = report.get("exploratory_task_ids", [])
    if (not isinstance(mixed, list) or not isinstance(explore, list)
            or len(mixed) != len(set(mixed)) or len(explore) != len(set(explore))
            or not explore):
        raise TrainingPreflightError("screen requires disjoint mixed and exploration task selections")
    # Prefer distinct exploratory tasks; only reuse mixed tasks when the entire
    # validated pool is mixed, so the exploration quota never blocks admission.
    distinct_explore = [task for task in explore if task not in set(mixed)]
    if distinct_explore:
        explore = distinct_explore
    families = set()
    for task_id in mixed + explore:
        row = summaries.get(task_id, {})
        task = tasks.get(task_id, {})
        successes, failures = row.get("successes", 0), row.get("failures", 0)
        if (not task or task.get("split") != "train" or row.get("family") != task.get("family")
                or row.get("scored_trials", 0) < 4
                or any(type(x) is not int or x < 0 for x in (successes, failures))
                or successes + failures != row.get("scored_trials")):
            raise TrainingPreflightError("screen selection has incomplete or invalid task evidence")
        if task_id in mixed:
            if not successes or not failures or row.get("classification") != "mixed":
                raise TrainingPreflightError("mixed task has no mixed observed correctness")
            families.add(task["family"])
        elif row.get("classification") not in {"homogeneous_failure", "homogeneous_success", "mixed"}:
            raise TrainingPreflightError("exploration task must have a complete validated screen")
    if len(mixed) < 8 or len(families) < 4:
        raise TrainingPreflightError("screen requires eight mixed tasks across four families")
    return {"mode": MODE, "mixed_task_ids": mixed, "exploratory_task_ids": explore,
            "screen_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
            "manifest_frozen_hash": catalog["frozen_hash"], "budget": budget_plan()}


def weighted_indices(task_ids: list[str], selected: Mapping[str, Any]) -> list[int]:
    """Equal per-task weighting inside strata; exactly 75% mixed in each epoch."""
    lookup = {task: i for i, task in enumerate(task_ids)}
    mixed, explore = selected["mixed_task_ids"], selected["exploratory_task_ids"]
    divisor = math.gcd(3 * len(explore), len(mixed))
    return ([lookup[task] for task in mixed] * (3 * len(explore) // divisor)
            + [lookup[task] for task in explore] * (len(mixed) // divisor))


def validate_dev_decision(request: Mapping[str, Any], decision: Mapping[str, Any]) -> bool:
    for key in ("run_id", "adapter_sha256", "dataset_revision", "global_step"):
        if decision.get(key) != request.get(key):
            raise TrainingPreflightError(f"development decision does not bind {key}")
    if decision.get("development_only") is not True or decision.get("decision") not in {"continue", "stop"}:
        raise TrainingPreflightError("development gate must explicitly decide with development-only evidence")
    if decision["decision"] == "continue" and decision.get("cost_projection_within_cap") is not True:
        raise TrainingPreflightError("continuation requires an all-in projection below the phase cap")
    return decision["decision"] == "continue"


def screened_env(parameters: Mapping[str, str]) -> dict[str, str]:
    import os
    root = parameters["corpus_root"]
    result = dict(os.environ)
    for key in ("PI_CONTINUATION_CORPUS_ROOT", "PI_RESUME_ADAPTER", "PI_PILOT_EVIDENCE_JSON"):
        result.pop(key, None)
    result.update({"PI_SCREENED_CORPUS_ROOT": root, "PI_TASK_ROOT": root,
                   "PI_TASK_JSONL": root + "/train.jsonl",
                   "PI_TASK_MANIFEST": root + "/execution_manifest.json",
                   "PI_RELEASED_ADAPTER": RELEASED_ADAPTER,
                   "PI_DURABLE_VOLUME_PATH": "/data",
                   "PI_SCREEN_REPORT": parameters["screen_report"],
                   "PI_DEV_MANIFEST": parameters["dev_manifest"],
                   "PI_DEV_PREDECLARATION": parameters["dev_predeclaration"],
                   "PI_DEV_SNAPSHOTS": parameters["dev_snapshots"],
                   "PI_FINAL_MANIFEST": parameters["final_manifest"],
                   "HF_HOME": "/root/.cache/huggingface",
                   "HUGGINGFACE_HUB_CACHE": "/root/.cache/huggingface/hub"})
    return result


GUIDANCE = {"actor": "pi", "sol_guidance_visibility": "public",
            "sol_guidance_loss_mask": False, "hints_per_episode": 1,
            "coach_triggered": None, "pi_generated_turns_when_coach_triggered": None}


def _guided_training_documents(rows_bytes: bytes, execution: dict, index: dict):
    rows = [json.loads(line) for line in rows_bytes.splitlines() if line.strip()]
    rows = [{**row, **GUIDANCE} for row in rows]
    effective_rows = b"".join((json.dumps(row, sort_keys=True) + "\n").encode() for row in rows)
    revision = hashlib.sha256(effective_rows).hexdigest()
    effective_execution = {**execution, "dataset_revision": revision,
        "guidance_source": "sol", "guidance_visibility": "public",
        "coach_trigger_policy": "one_hint_then_pi_resumes", "pi_turns_after_coach_hint": 2,
        "tasks": [{**task, **GUIDANCE} for task in execution["tasks"]]}
    effective_index = {**index, "dataset_revision": revision,
        "source_screen_dataset_revision": hashlib.sha256(rows_bytes).hexdigest(),
        "experiment_mode": MODE}
    return effective_rows, effective_execution, effective_index


def materialize_guided_training(destination: Path) -> dict:
    """Preserve screen source metadata, then derive the actual coached bundle."""
    source = destination / "screen-source"
    source.mkdir()
    for name in ("train.jsonl", "execution_manifest.json", "campaign_index.json"):
        (source / name).write_bytes((destination / name).read_bytes())
    rows, execution, index = _guided_training_documents(
        (source / "train.jsonl").read_bytes(),
        json.loads((source / "execution_manifest.json").read_text()),
        json.loads((source / "campaign_index.json").read_text()))
    (destination / "train.jsonl").write_bytes(rows)
    for name, document in (("execution_manifest.json", execution), ("campaign_index.json", index)):
        (destination / name).write_text(json.dumps(document, sort_keys=True, indent=2) + "\n")
    receipt = {"mode": MODE, "source_screen_dataset_revision": index["source_screen_dataset_revision"],
        "dataset_revision": execution["dataset_revision"],
        "source_file_sha256": {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
            for name in ("train.jsonl", "execution_manifest.json", "campaign_index.json")},
        "train_manifest_sha256": hashlib.sha256((destination / "train_manifest.json").read_bytes()).hexdigest(),
        "screen_sha256": hashlib.sha256((destination / "difficulty-screen.json").read_bytes()).hexdigest()}
    (destination / "training-materialization.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    verify_training_materialization(destination)
    return receipt


def verify_training_materialization(root: Path) -> dict:
    receipt = json.loads((root / "training-materialization.json").read_text())
    source = root / "screen-source"
    if (receipt.get("mode") != MODE
            or any(hashlib.sha256((source / name).read_bytes()).hexdigest() != digest
                   for name, digest in receipt["source_file_sha256"].items())
            or set(receipt["source_file_sha256"]) != {"train.jsonl", "execution_manifest.json", "campaign_index.json"}
            or receipt.get("train_manifest_sha256") != hashlib.sha256((root / "train_manifest.json").read_bytes()).hexdigest()
            or receipt.get("screen_sha256") != hashlib.sha256((root / "difficulty-screen.json").read_bytes()).hexdigest()):
        raise TrainingPreflightError("guided training materialization lost its frozen screen provenance")
    rows, execution, index = _guided_training_documents((source / "train.jsonl").read_bytes(),
        json.loads((source / "execution_manifest.json").read_text()), json.loads((source / "campaign_index.json").read_text()))
    if (rows != (root / "train.jsonl").read_bytes()
            or execution != json.loads((root / "execution_manifest.json").read_text())
            or index != json.loads((root / "campaign_index.json").read_text())
            or receipt.get("source_screen_dataset_revision") != index["source_screen_dataset_revision"]
            or receipt.get("dataset_revision") != execution["dataset_revision"]):
        raise TrainingPreflightError("guided training bundle differs from the declared metadata-only transformation")
    return receipt


def stage_training_upload(root: Path, screen_report: Path, destination: Path) -> dict[str, Any]:
    """Copy an explicit train-only allowlist; never upload source/reference trees."""
    import shutil
    selected = admission(root, screen_report)
    execution = json.loads((root / "execution_manifest.json").read_text())
    files = ["train.jsonl", "train_manifest.json", "execution_manifest.json",
             "qualification_receipts.json", "campaign_index.json"]
    for row in execution["tasks"]:
        task_id = row["task_id"]
        if not isinstance(task_id, str) or not task_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for c in task_id):
            raise TrainingPreflightError("unsafe training task identifier")
        workspace = f"snapshots/{task_id}"
        verifier = f"private/verifiers/{task_id}.py"
        if row.get("workspace_path") != workspace or row.get("verifier_path") != verifier:
            raise TrainingPreflightError("training upload only permits round-three snapshot/verifier paths")
        files.extend([f"{workspace}/task.py", f"{workspace}/test_public.py", verifier])
    destination.mkdir(parents=True, exist_ok=False)
    for relative in files:
        source = root / relative
        if (not source.is_file() or any(part.is_symlink() for part in [source, *source.parents])
                or not source.resolve().is_relative_to(root.resolve())):
            raise TrainingPreflightError("training upload contains a symlink, missing file, or escaped path")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    shutil.copyfile(screen_report, destination / "difficulty-screen.json")
    materialized = materialize_guided_training(destination)
    # Run the actual shared CPU input validator against the derived TRAIN bundle.
    # Mount path checks happen again after upload in explicit screened mode.
    from .training import validate_cloud_inputs
    validate_cloud_inputs({"PI_TASK_ROOT": str(destination), "PI_TASK_JSONL": str(destination / "train.jsonl"),
        "PI_TASK_MANIFEST": str(destination / "execution_manifest.json"),
        "PI_DURABLE_VOLUME_PATH": str(destination), "PI_RELEASED_ADAPTER": RELEASED_ADAPTER})
    hashes = {str(path.relative_to(destination)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in destination.rglob("*") if path.is_file()}
    return {"mode": MODE, "files": hashes, "includes_development_or_holdout": False,
            "includes_reference_solutions": False, **materialized}


def main() -> None:
    import argparse
    import tempfile
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--screen-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upload", action="store_true", help="upload vetted train allowlist to existing Modal volume")
    args = parser.parse_args()
    if args.output.exists():
        raise TrainingPreflightError("refusing to overwrite an existing upload receipt")
    with tempfile.TemporaryDirectory(prefix="pi-screened-upload-") as temporary:
        stage = Path(temporary) / "training"
        receipt = stage_training_upload(args.corpus_root, args.screen_report, stage)
        suffix = hashlib.sha256(json.dumps(receipt["files"], sort_keys=True).encode()).hexdigest()[:12]
        remote = f"/inputs/pi-round3-{receipt['dataset_revision'][:12]}-{suffix}"
        receipt.update(volume="pi-adapter-checkpoints", mounted_root="/data" + remote, uploaded=False)
        if args.upload:
            import modal
            with modal.Volume.from_name(receipt["volume"], create_if_missing=False).batch_upload(force=False) as batch:
                batch.put_directory(stage, remote)
            receipt["uploaded"] = True
        from harness.records import write_record
        if args.output.exists():
            raise TrainingPreflightError("refusing to overwrite an existing upload receipt")
        write_record(args.output, receipt)
        print(json.dumps(receipt, indent=2))

# Recovery is an explicit second process restoring a complete optimizer checkpoint;
# it must never be labelled as the original train() invocation.
def recovery_budget(parameters: Mapping[str, Any]) -> dict:
    prior = float(parameters['earlier_cost_bound_usd'])
    cap = float(parameters['recovery_cap_usd'])
    planned = (12.4992 + 1.27) * 3002 / 3600 + 32 * .379872 * 3300 / 3600 + 2.5
    if (not all(math.isfinite(x) for x in (prior, cap)) or prior < 17
            or not 0 < cap <= 28 or planned > cap or prior + planned > 45):
        raise TrainingPreflightError('recovery does not fit the remaining $45 combined training allocation')
    return {'parent_cost_upper_usd': prior, 'recovery_cap_usd': cap,
            'recovery_cost_upper_usd': planned, 'combined_cost_upper_usd': prior + planned,
            'hard_seconds': 2700, 'draws_shared_reserve': False}


def make_recovery_config():
    return replace(make_screened_config(), recovery_mode=True, max_runtime_hours=.75,
                   checkpoint_every_steps=1)


def validate_recovery_inputs(parameters: Mapping[str, Any], *, inspect_torch: bool = True) -> dict:
    from .artifacts import checkpoint_sha256
    parent_path = Path(parameters['parent_result_path']).resolve(strict=True)
    checkpoint = Path(parameters['checkpoint_path']).resolve(strict=True)
    parent = json.loads(parent_path.read_text())
    parent_sha = hashlib.sha256(parent_path.read_bytes()).hexdigest()
    dev_path = Path(parameters['original_dev_decision_path']).resolve(strict=True)
    dev = json.loads(dev_path.read_text())
    dev_sha = hashlib.sha256(dev_path.read_bytes()).hexdigest()
    import re
    if (parameters.get("expected_parent_result_sha256") != parent_sha
            or parameters.get("expected_original_dev_sha256") != dev_sha
            or re.fullmatch(r"[a-f0-9]{64}", str(parameters.get("recovery_declaration_sha256", ""))) is None):
        raise TrainingPreflightError("recovery invocation differs from the frozen parent/development/declaration pins")
    early = parent_path.parent / 'early-adapter'
    required = ('adapter_config.json', 'adapter_model.safetensors', 'optimizer.pt', 'scheduler.pt',
                'rng_state.pth', 'trainer_state.json', 'rollout_state.json', 'training_args.bin')
    if (checkpoint != parent_path.parent / 'checkpoint-4' or parent_path.name != 'run-result.json'
            or parent.get('run_id') != parent_path.parent.name or parent.get('lineage_id') != parent.get('run_id')
            or parent.get('global_step') != 4 or parent.get('optimizer_continuation') != 'same_train_invocation'
            or parent.get('max_steps') != 24 or parent.get('max_concurrent_rollouts') != 12
            or parent.get('group_size') != 8 or parent.get('base_model_revision') != BASE_MODEL_REVISION
            or parent.get('released_adapter_revision') != RELEASED_ADAPTER_REVISION
            or any(parent.get(k) is not True for k in ('passed','base_unchanged','finite_first_update',
                                                    'adapter_roundtrip','warm_start_exact_tensor_match'))
            or dev != parent.get('development_decision') or dev.get('run_id') != parent['run_id']
            or dev.get('decision') != 'stop' or dev.get('global_step') != 4
            or dev.get('development_only') is not True or len(dev.get('pairs', [])) != 8
            or len({p.get('task_id') for p in dev['pairs']}) != 8
            or any(p.get(arm, {}).get('status') != 'infrastructure_error'
                   or p.get(arm, {}).get('verified') is not None for p in dev['pairs'] for arm in ('start','candidate'))
            or any((checkpoint / name).is_symlink() or not (checkpoint / name).is_file()
                   or (checkpoint / name).stat().st_size == 0 for name in required)):
        raise TrainingPreflightError('recovery requires one intact update-four optimizer lineage with no scored development arm')
    digest = checkpoint_sha256(checkpoint)
    if (digest != checkpoint_sha256(early) or digest != dev.get('adapter_sha256')
            or digest != parent.get('adapter_sha256') or dev.get('dataset_revision') != parent.get('dataset_revision')):
        raise TrainingPreflightError('recovery checkpoint adapter differs from the sole saved early candidate')
    declaration = validate_recovery_declaration(parameters, parent, dev, digest)
    state = json.loads((checkpoint / 'trainer_state.json').read_text())
    rollout = json.loads((checkpoint / 'rollout_state.json').read_text())
    if (state.get('global_step') != 4 or state.get('max_steps') != 24
            or type(rollout.get('prompt_index')) is not int or rollout['prompt_index'] < 0
            or type(rollout.get('model_version')) is not int or rollout['model_version'] < 1):
        raise TrainingPreflightError('checkpoint trainer or rollout cursor is inconsistent')
    if inspect_torch:
        import importlib.metadata
        for package, expected in declaration['repeat_development']['serving_stack']['training_environment'].items():
            if importlib.metadata.version(package) != expected:
                raise TrainingPreflightError('recovery training environment differs from frozen declaration')
        import torch
        optimizer = torch.load(checkpoint / 'optimizer.pt', map_location='cpu', weights_only=True)
        scheduler = torch.load(checkpoint / 'scheduler.pt', map_location='cpu', weights_only=True)
        # These files originate from this exact local training run and are
        # immutable hash-bound below, as required by Trainer's RNG resume API.
        rng = torch.load(checkpoint / 'rng_state.pth', map_location='cpu', weights_only=False)
        if (not optimizer.get('state') or not optimizer.get('param_groups')
                or any(int(row.get('step', -1)) != 4 for row in optimizer['state'].values())
                or scheduler.get('last_epoch') != 4
                or not {'python', 'numpy', 'cpu', 'cuda'}.issubset(rng)):
            raise TrainingPreflightError('optimizer, scheduler or RNG state is not a complete update-four checkpoint')
        for row in optimizer['state'].values():
            if any(torch.is_tensor(value) and not torch.isfinite(value).all().item() for value in row.values()):
                raise TrainingPreflightError('nonfinite optimizer checkpoint state')
    budget = recovery_budget(parameters)
    return {'mode': 'resumed_same_optimizer_checkpoint', 'parent_run_id': parent['run_id'],
        'parent_result_path': str(parent_path), 'parent_result_sha256': parent_sha,
        'recovery_declaration_sha256': parameters['recovery_declaration_sha256'],
        'recovery_declaration': declaration,
        'recovery_declaration_text': parameters['recovery_declaration_text'],
        'original_dev_decision_sha256': dev_sha,
        'checkpoint_path': str(checkpoint), 'early_adapter_path': str(early),
        'adapter_sha256': digest, 'dataset_revision': parent['dataset_revision'],
        'trainer_global_step': 4, 'rollout_state': rollout, 'budget': budget,
        'checkpoint_files_sha256': {name: _stream_sha256(checkpoint / name) for name in required}}


def _stream_sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def assert_loaded_optimizer_checkpoint(trainer: Any, checkpoint: Path) -> None:
    """Compare restored Adam moments and scheduler, not just their step counters."""
    import torch
    saved = torch.load(checkpoint / 'optimizer.pt', map_location='cpu', weights_only=True)
    actual = trainer.optimizer.state_dict()
    def equal(left, right):
        if torch.is_tensor(left):
            return torch.is_tensor(right) and torch.equal(left.cpu(), right.detach().cpu())
        if isinstance(left, dict):
            return isinstance(right, dict) and left.keys() == right.keys() and all(equal(left[k], right[k]) for k in left)
        if isinstance(left, (list, tuple)):
            return isinstance(right, type(left)) and len(left) == len(right) and all(equal(a,b) for a,b in zip(left,right))
        return left == right
    scheduler = torch.load(checkpoint / 'scheduler.pt', map_location='cpu', weights_only=True)
    if not equal(saved, actual) or not equal(scheduler, trainer.lr_scheduler.state_dict()):
        raise TrainingPreflightError('native resume did not restore exact optimizer moments/scheduler')


def install_rng_resume_verification(trainer: Any, checkpoint: Path) -> dict:
    """Observe Trainer's native RNG restore before allowing a resumed update."""
    original = trainer._load_rng_state
    receipt = {'native_rng_restore_verified': False}
    def restore(path):
        import random
        import numpy as np
        import torch
        original(path)
        saved = torch.load(checkpoint / 'rng_state.pth', map_location='cpu', weights_only=False)
        numpy = np.random.get_state()
        expected = saved['numpy']
        cuda = torch.cuda.get_rng_state_all()
        saved_cuda = saved['cuda']
        if torch.is_tensor(saved_cuda):
            saved_cuda = [saved_cuda]
        if (random.getstate() != saved['python'] or numpy[0] != expected[0]
                or not np.array_equal(numpy[1], expected[1]) or numpy[2:] != expected[2:]
                or not torch.equal(torch.random.get_rng_state(), saved['cpu'])
                or len(cuda) != len(saved_cuda)
                or any(not torch.equal(a.cpu(), b.cpu()) for a,b in zip(cuda,saved_cuda))):
            raise TrainingPreflightError('native resume did not restore exact Python/NumPy/CPU/CUDA RNG state')
        receipt['native_rng_restore_verified'] = True
    trainer._load_rng_state = restore
    return receipt

def validate_recovery_declaration(parameters: Mapping[str, Any], parent: Mapping[str, Any], dev: Mapping[str, Any], adapter_sha: str) -> dict:
    """Validate the actual predeclared bytes against mounted inputs and runtime caps."""
    from datetime import datetime, timezone
    text = parameters.get('recovery_declaration_text')
    if (not isinstance(text, str) or len(text.encode('utf-8')) > 64_000
            or hashlib.sha256(text.encode('utf-8')).hexdigest() != parameters.get('recovery_declaration_sha256')):
        raise TrainingPreflightError('recovery declaration bytes do not match their frozen SHA')
    document = json.loads(text)
    cost = document['cost_plan']; early = document['early_checkpoint']
    repeat = document['repeat_development']; continuation = document['continuation']
    source = document['source_sha256']; lifetime = document['parent_app_lifetimes']
    dev_manifest_path = Path(parameters['dev_manifest_path'])
    dev_declaration_path = Path(parameters['dev_predeclaration_path'])
    final_identity_path = Path(parameters['final_manifest_path'])
    final_identity = json.loads(final_identity_path.read_text())
    dev_manifest = json.loads(dev_manifest_path.read_text())
    dev_declaration = json.loads(dev_declaration_path.read_text())
    plan_path = final_identity_path.parent / 'evaluation-plan.json'
    plan = json.loads(plan_path.read_text())
    expected_source = {
        'runs/pi-modal/round3/corpus/holdout/dev/manifest.json': _stream_sha256(dev_manifest_path),
        'runs/pi-modal/round3/corpus/holdout/dev/predeclaration.json': _stream_sha256(dev_declaration_path),
        'runs/pi-modal/round3/corpus/holdout/final_manifest.json': final_identity.get('manifest_file_sha256'),
        'runs/pi-modal/round3/evaluation-plan.json': _stream_sha256(plan_path),
        'runs/pi-modal/round3/native-run-result.json': parameters['expected_parent_result_sha256'],
        'runs/pi-modal/round3/development-decision.json': parameters['expected_original_dev_sha256'],
    }
    pair_order = [{'task_id': pair['task_id'], 'order': pair.get('order')} for pair in dev['pairs']]
    expected_order = [{'task_id': task['task_id'], 'order': ['start','candidate'] if index % 2 == 0 else ['candidate','start']}
                      for index, task in enumerate(dev_manifest['tasks'])]
    if (document.get('schema_version') != 1 or document.get('campaign') != 'round3'
            or document.get('parent_result_sha256') != parameters['expected_parent_result_sha256']
            or document.get('original_dev_decision_sha256') != parameters['expected_original_dev_sha256']
            or document.get('parent_run_id') != parent['run_id'] or document.get('parent_lineage_id') != parent['lineage_id']
            or document.get('parent_screened_launch_id') != parent.get('screened_launch_id')
            or any(source.get(key) != value for key,value in expected_source.items())
            or early.get('adapter_sha256') != adapter_sha or early.get('dataset_revision') != parent['dataset_revision']
            or early.get('base_revision') != BASE_MODEL_REVISION
            or early.get('released_adapter_revision') != RELEASED_ADAPTER_REVISION
            or early.get('released_warm_start_adapter_sha256') != parent.get('warm_start_adapter_sha256')
            or Path(early.get('path','')).parts[-2:] != (parent['run_id'],'checkpoint-4')
            or Path(early.get('early_adapter_path','')).parts[-2:] != (parent['run_id'],'early-adapter')
            or set(early.get('required_state', [])) != {'adapter_config.json','adapter_model.safetensors','optimizer.pt',
                    'scheduler.pt','rng_state.pth','trainer_state.json','rollout_state.json','training_args.bin'}
            or continuation.get('global_start_step') != 4 or continuation.get('max_global_step') != 24
            or continuation.get('max_additional_updates') != 20 or continuation.get('same_group_size') != 8
            or continuation.get('same_rollout_width') != 12 or continuation.get('same_dataset_revision') != parent['dataset_revision']
            or continuation.get('same_reward_rule') != 'verifier_plus_tool_efficiency_0.1_budget_15_v1'
            or continuation.get('no_second_candidate_or_hyperparameter_selection') is not True
            or document.get('original_outcome', {}).get('infra_only_arms') != 16
            or document.get('original_outcome', {}).get('fully_valid_pairs') != 0
            or document.get('original_outcome', {}).get('final_observed') is not False
            or repeat.get('serving_stack') != {'b200_attention_backend':'FLASH_ATTN', 'tool_parser':'qwen3_xml',
                'training_environment':{'openenv':'0.7.0','peft':'0.18.1','transformers':'5.20.2','trl':'1.18.0'}, 'vllm':'0.33.0'}
            or repeat.get('original_pair_order') != pair_order or pair_order != expected_order
            or [row['task_id'] for row in expected_order] != dev_declaration.get('task_ids')
            or repeat.get('sensitive_dev_task_ids') != dev_declaration.get('regression_task_ids')
            or repeat.get('frozen_dev_rule') != dev_declaration.get('promotion_rule')
            or repeat.get('unchanged_step_4_candidate_sha256') != adapter_sha
            or repeat.get('base_and_tokenizer_revision') != BASE_MODEL_REVISION
            or repeat.get('released_adapter_revision') != RELEASED_ADAPTER_REVISION
            or any(repeat.get(key) != value for key,value in {'dev_only':True,'max_recovery_arms':16,
                'max_recovery_invocations':1,'pair_concurrency':4,'episode_timeout_seconds':180,
                'temperature':.8,'thinking':'off','coach':'gpt-6.1-sol','capture_session_model_call_cap':48,
                'global_completion_token_cap':4096,'pi_package':'@earendil-works/pi-coding-agent@1.6.0'}.items())
            or any(cost.get(key) != value for key,value in {'active_seconds_max':2700,'max_b200_gpus':2,
                'max_overlapping_2_core_4_gib_sandboxes':32,'orphan_worker_tail_seconds':600,
                'startup_seconds_allowance':300,'scaledown_seconds_allowance':2,'shared_reserve_used_usd':0}.items())
            or float(cost['parent_charged_to_planning_ledger_usd']) != float(parameters['earlier_cost_bound_usd'])
            or float(cost['recovery_max_usd']) != float(parameters['recovery_cap_usd'])
            or float(cost['combined_planning_max_usd']) != 45
            or final_identity.get('identity_only') is not True
            or final_identity.get('manifest_file_sha256') != plan.get('fresh_final_manifest_sha256')
            or dev.get('manifest_sha256') != expected_source['runs/pi-modal/round3/corpus/holdout/dev/manifest.json']
            or dev.get('predeclaration_sha256') != expected_source['runs/pi-modal/round3/corpus/holdout/dev/predeclaration.json']
            or any(lifetime[role].get('state') != 'stopped' or lifetime[role].get('running_tasks') != 0
                   or not str(lifetime[role].get('app_id','')).startswith('ap-') for role in ('trainer','worker'))
            or lifetime['worker']['app_id'] != parent.get('worker_app_id')
            or datetime.fromisoformat(document['declared_at_utc']) <= datetime.fromisoformat(lifetime['latest_stopped_at_utc'])
            or datetime.fromisoformat(document['declared_at_utc']) > datetime.now(timezone.utc)):
        raise TrainingPreflightError('frozen recovery declaration differs from parent, paired cohort, launch-once evidence or resource plan')
    budget = recovery_budget(parameters)
    if (float(cost['recovery_computed_upper_usd_rounded_up']) + 1e-8 < budget['recovery_cost_upper_usd']
            or float(cost['combined_projected_upper_including_parent_17_usd_rounded_up']) + 1e-8 < budget['combined_cost_upper_usd']):
        raise TrainingPreflightError('declared recovery budget does not cover the executable resource envelope')
    return document


if __name__ == "__main__":
    main()
