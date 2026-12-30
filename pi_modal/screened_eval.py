"""Same-lineage development gate and bounded, untouched final comparison.

The development callback reuses the native inference GPU with immutable named
adapters. It never creates a GPU, trains on development data, or retries a
quality result. Capture sessions and workers are closed even on an exception.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping
from urllib.parse import urlsplit
import urllib.request

from harness.records import read_record, write_record
from . import staging, tasks
from .artifacts import checkpoint_sha256
from .training import source_adapter_sha256
from .width_sweep import _operationally_invalid

DEV_TASK_COUNT = 8
DEV_TIMEOUT = 180
DEV_WIDTH = 4
SANDBOX_UPPER_USD_SECOND = 0.00010552
FINAL_EPISODE_BOUND_USD = 0.09
FINAL_SANDBOX_BUDGET_USD = 8.0
FINAL_SERVING_ATTEMPT_USD = 5.0


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _post_local(route: str, payload: dict, *, timeout: float = 30) -> None:
    request = urllib.request.Request('http://127.0.0.1:8000/' + route,
        data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response.read()


def validate_development_request(request: Mapping[str, Any], *, require_adapter: bool = True) -> tuple[dict, list[dict]]:
    """Bind the callback to frozen dev-only tasks and the saved early adapter."""
    if (request.get('global_step') != 4 or not request.get('run_id')
            or request.get('lineage_id') != request.get('run_id')):
        raise ValueError('Development gate requires update four of this exact training lineage')
    manifest_path = Path(request['dev_manifest_path'])
    snapshots = Path(request['dev_snapshots_path'])
    declaration = read_record(Path(request['dev_predeclaration_path']))
    manifest = tasks.load_manifest(manifest_path, agent_workspace=snapshots)
    selected = manifest['tasks']
    ids = [row['task_id'] for row in selected]
    sensitive = declaration.get('regression_task_ids')
    if (len(selected) != DEV_TASK_COUNT or any(row['split'] != 'dev' for row in selected)
            or len(set(ids)) != DEV_TASK_COUNT
            or declaration.get('manifest_file_sha256') != _digest(manifest_path)
            or declaration.get('manifest_frozen_hash') != manifest['frozen_hash']
            or declaration.get('task_ids') != ids
            or not isinstance(sensitive, list) or len(sensitive) != 2
            or len(set(sensitive)) != 2 or not set(sensitive).issubset(ids)
            or declaration.get('episode_timeout_seconds') != DEV_TIMEOUT
            or declaration.get('pair_concurrency') != DEV_WIDTH
            or declaration.get('coach_model') != 'gpt-6.1-sol'
            or declaration.get('promotion_rule') != 'complete;net_verified>=0;candidate_verified>=1;no_sensitive_loss'):
        raise ValueError('Development protocol differs from the predeclared eight-task gate')
    for row in selected:
        snapshot = snapshots / row['task_id']
        if snapshot.is_symlink() or not snapshot.is_dir():
            raise ValueError('Development source snapshot is absent or symlinked')
        if row['revision'].get('content_sha256') != tasks.workspace_digest(snapshot):
            raise ValueError('Development source snapshot differs from its frozen revision')
        tasks.verify_verifier(row, verifier_root=manifest_path.parent)
    dev_repos = {row['repository'] for row in selected}
    dev_families = {row['family'] for row in selected}
    dev_prompts = {row['prompt'] for row in selected}
    for key, split in (('train_manifest_path', 'train'), ('final_manifest_path', 'final')):
        other = read_record(Path(request[key]))
        if any(row.get('split') != split for row in other.get('tasks', [])) or not other.get('tasks'):
            raise ValueError('Train and final manifests must contain only their own split')
        if any(row['task_id'] in ids or row['repository'] in dev_repos
               or row['family'] in dev_families
               or row.get('prompt_sha256', hashlib.sha256(row.get('prompt', '').encode()).hexdigest())
               in {hashlib.sha256(prompt.encode()).hexdigest() for prompt in dev_prompts} for row in other['tasks']):
            raise ValueError('Development tasks overlap training or final tasks')
    if require_adapter:
        early = Path(request['early_adapter_path'])
        if (early.name != 'early-adapter' or early.parent.name != request['run_id']
                or checkpoint_sha256(early) != request.get('adapter_sha256')):
            raise ValueError('Early development adapter does not match its saved training lineage checkpoint')
        if not request.get('dataset_revision') or not Path(request['start_adapter_path']).is_dir():
            raise ValueError('Development gate needs the training revision and original released adapter')
        source_adapter_sha256(Path(request['start_adapter_path']))
    return declaration, selected


def validate_development_inputs(env: Mapping[str, str]) -> dict:
    """CPU preflight: validate all frozen cohorts before GPU allocation."""
    request = {
        'run_id': 'cpu-preflight', 'lineage_id': 'cpu-preflight', 'global_step': 4,
        'dev_manifest_path': env['PI_DEV_MANIFEST'],
        'dev_snapshots_path': env['PI_DEV_SNAPSHOTS'],
        'dev_predeclaration_path': env['PI_DEV_PREDECLARATION'],
        'train_manifest_path': str(Path(env['PI_TASK_ROOT']) / 'train_manifest.json'),
        'final_manifest_path': env['PI_FINAL_MANIFEST'],
    }
    declaration, selected = validate_development_request(request, require_adapter=False)
    return {'development_inputs_valid': True, 'dev_manifest_sha256': _digest(Path(request['dev_manifest_path'])),
            'dev_predeclaration_sha256': _digest(Path(request['dev_predeclaration_path'])),
            'dev_task_ids': [row['task_id'] for row in selected],
            'dev_regression_task_ids': declaration['regression_task_ids']}


def development_decision(pairs: list[dict], sensitive_ids: list[str]) -> dict:
    """Use verifier correctness only; a missing/infrastructure arm fails closed."""
    valid = len(pairs) == DEV_TASK_COUNT and len({p['task_id'] for p in pairs}) == DEV_TASK_COUNT
    for pair in pairs:
        for arm in ('start', 'candidate'):
            result = pair.get(arm, {})
            valid = (valid and result.get('status') in {'verified', 'rejected'}
                     and type(result.get('verified')) is bool
                     and result['verified'] is (result['status'] == 'verified')
                     and not _operationally_invalid(result))
    start_passes = sum(p.get('start', {}).get('verified') is True for p in pairs)
    candidate_passes = sum(p.get('candidate', {}).get('verified') is True for p in pairs)
    lost_sensitive = [p['task_id'] for p in pairs if p['task_id'] in sensitive_ids
                      and p.get('start', {}).get('verified') is True
                      and p.get('candidate', {}).get('verified') is not True]
    proceed = valid and candidate_passes >= max(1, start_passes) and not lost_sensitive
    return {'decision': 'continue' if proceed else 'stop', 'complete_valid_pairs': bool(valid),
            'start_verified': start_passes, 'candidate_verified': candidate_passes,
            'net_verified': candidate_passes - start_passes, 'sensitive_losses': lost_sensitive}


def development_session_payload(session_id: str, model: str, task_id: str) -> dict:
    """OpenEnv owns the 4096-token ceiling; sampling accepts policy fields only."""
    return {'session_id':session_id,'purpose':'train','llm_url':'http://127.0.0.1:8000/v1',
        'model':model,'sampling':{'temperature':0.8},'max_model_calls':48,
        'metadata':{'actor':'pi','task_id':task_id,'development_only':True}}


def validate_development_registration(registered: Mapping[str, Any], session_id: str, model: str) -> None:
    if (registered.get('session_id') != session_id or registered.get('model') != model
            or registered.get('capture_level') != 'tokens' or registered.get('rollout_type') != 'train'):
        raise ValueError('Development capture identity or token-level registration mismatch')


def run_development_gate(request: dict, env: Mapping[str, str]) -> dict:
    """Synchronous trainer callback; secrets remain in-memory, never in receipts."""
    declaration, selected = validate_development_request(request)
    began = time.monotonic()
    deadline = float(request['deadline_monotonic'])
    hourly = float(request['gpu_hourly_usd'])
    elapsed_bound = float(request['phase_elapsed_cost_bound_usd'])
    cap = float(request['total_phase_cost_cap_usd'])
    full_phase_bound = float(request['phase_planned_all_in_ceiling_usd'])
    # Both GPUs remain chargeable while paused. Reserve two capped Sandboxes
    # per episode, including actor/verifier tails; no retry is authorized here.
    wall_bound = 4 * (DEV_TIMEOUT + 30 + 5) + 2 * (30 + 15)
    gate_deadline = min(deadline, began + wall_bound)
    worker_bound = 2 * DEV_TASK_COUNT * 2 * (DEV_TIMEOUT + 30) * SANDBOX_UPPER_USD_SECOND
    projection = elapsed_bound + wall_bound / 3600 * hourly + worker_bound
    public = {key: request[key] for key in ('run_id', 'lineage_id', 'adapter_sha256', 'dataset_revision', 'global_step')}
    receipt = {**public, 'development_only': True, 'decision': 'stop', 'cost_projection_within_cap': False,
               'projected_phase_cost_upper_usd': projection, 'full_phase_cost_upper_usd': full_phase_bound, 'shared_reserve_used_usd': 0,
               'manifest_sha256': _digest(Path(request['dev_manifest_path'])),
               'predeclaration_sha256': _digest(Path(request['dev_predeclaration_path'])),
               'pair_concurrency': DEV_WIDTH, 'episode_timeout_seconds': DEV_TIMEOUT,
               'coach_model': 'gpt-6.1-sol', 'infra_retries': 0, 'pairs': [],
               'gate_started_at_utc':datetime.now(timezone.utc).isoformat(),
               'gate_wall_bound_seconds':wall_bound,'parent_seconds_remaining_at_start':deadline-began}
    if (not all(math.isfinite(x) and x >= 0 for x in (hourly, elapsed_bound, cap, deadline, full_phase_bound))
            or full_phase_bound > cap or cap > 45 or projection > cap or time.monotonic() + wall_bound > deadline):
        receipt['stop_reason'] = 'development_budget_or_deadline_reservation_blocked'
        return receipt
    receipt['cost_projection_within_cap'] = True
    from .harbor_pi import _request_json
    from .modal_worker import ModalEpisodeRunner, pi_worker_image
    from .cloud_coach import QueuedCodexCoach
    import modal
    capture = request['capture_base_url'].rstrip('/')
    admin = request['capture_admin_token']
    app = modal.App.lookup(request['worker_app_name'])
    if app.app_id != request['worker_app_id']:
        raise ValueError('Development worker identity drifted')
    aliases = {arm: f'pi-dev-{arm}-{secrets.token_hex(8)}' for arm in ('start', 'candidate')}
    loaded: list[str] = []
    try:
        for arm, path in (('start', request['start_adapter_path']), ('candidate', request['early_adapter_path'])):
            _post_local('v1/load_lora_adapter', {'lora_name': aliases[arm], 'lora_path': path},
                        timeout=min(30, max(1, gate_deadline-time.monotonic()-30)))
            loaded.append(aliases[arm])
        with tempfile.TemporaryDirectory(prefix='pi-development-') as temporary:
            def evaluate(item):
                index, task = item
                pair = {'task_id': task['task_id'], 'order': ['start', 'candidate'] if index % 2 == 0 else ['candidate', 'start']}
                for arm in pair['order']:
                    if gate_deadline-time.monotonic() < DEV_TIMEOUT + 30 + 5 + 30:
                        pair[arm] = {'status':'infrastructure_error','verified':None,
                                     'error_kind':'development_deadline','failure_stage':'before_dispatch'}
                        continue
                    session = 'pi_' + secrets.token_urlsafe(32)
                    runner = ModalEpisodeRunner(app=app, image=pi_worker_image(modal),
                        endpoint_domains=(urlsplit(capture).hostname,), capture_session_mode=True,
                        sandbox_timeout_seconds=DEV_TIMEOUT + 30)
                    root = Path(tempfile.mkdtemp(dir=temporary))
                    try:
                        failure_stage = 'snapshot_staging'
                        workspace = staging.stage_snapshot(Path(request['dev_snapshots_path']) / task['task_id'], task['revision'], root / 'checkout')
                        failure_stage = 'session_registration'
                        registered = _request_json(capture + '/sessions', method='POST', token=admin,
                            payload=development_session_payload(session, aliases[arm], task['task_id']),
                            timeout=min(30, gate_deadline-time.monotonic()-DEV_TIMEOUT-35))
                        validate_development_registration(registered, session, aliases[arm])
                        failure_stage = 'episode_materialization'
                        from .__main__ import _episode_task
                        episode = _episode_task(task, Path(request['dev_manifest_path']).parent)
                        failure_stage = 'pi_episode'
                        pair[arm] = runner.run_training_episode(task=episode, workspace=workspace,
                            model=aliases[arm], capture_base_url=capture, capture_session_id=session,
                            coach=QueuedCodexCoach(request['coach_queue_id']), timeout_seconds=DEV_TIMEOUT)
                    except Exception as error:
                        pair[arm] = {'status':'infrastructure_error','verified':None,'error_kind':type(error).__name__,
                                     'failure_stage':failure_stage}
                        cause = getattr(error, '__cause__', None)
                        if isinstance(getattr(cause, 'code', None), int):
                            pair[arm]['http_status'] = cause.code
                    finally:
                        try:
                            _request_json(capture + '/sessions/' + session, method='DELETE', token=admin, timeout=min(5, max(1, gate_deadline-time.monotonic()-30)))
                        except Exception:
                            pair[arm] = {'status': 'infrastructure_error', 'verified': None, 'error_kind': 'session_cleanup_failed'}
                        finally:
                            shutil.rmtree(root, ignore_errors=True)
                return pair
            with ThreadPoolExecutor(max_workers=DEV_WIDTH) as pool:
                receipt['pairs'] = list(pool.map(evaluate, enumerate(selected)))
        receipt.update(development_decision(receipt['pairs'], declaration['regression_task_ids']))
    finally:
        errors = []
        for alias in reversed(loaded):
            try:
                _post_local('v1/unload_lora_adapter', {'lora_name': alias}, timeout=min(15,max(1,gate_deadline-time.monotonic())))
            except Exception as error:
                errors.append(type(error).__name__)
        receipt['wall_seconds'] = time.monotonic() - began
        receipt['adapter_cleanup_errors'] = errors
        if errors:
            receipt['decision'] = 'stop'
    return receipt


def normalize_recovery_checkpoint_paths(root: Path, recovery: Mapping[str, Any]) -> dict:
    """Resolve only the provider-attested /data volume alias; never resolve locally."""
    from pathlib import PurePosixPath
    import re
    identity=read_record(root/'checkpoint-volume-identity.json')
    if (identity.get('volume') != 'pi-adapter-checkpoints' or identity.get('mount_path') != '/data'
            or identity.get('source') != 'modal.Volume.from_name.hydrate'
            or re.fullmatch(r'vo-[A-Za-z0-9]+',str(identity.get('volume_id',''))) is None):
        raise ValueError('Checkpoint volume identity is not the exact provider-attested volume')
    physical='/__modal/volumes/'+identity['volume_id']
    normalized={}; representations=set()
    for key in ('checkpoint_path','early_adapter_path','parent_result_path'):
        value=recovery.get(key,'')
        if (not isinstance(value,str) or any(part in ('.','..') for part in value.split('/'))
                or str(PurePosixPath(value)) != value):
            raise ValueError('Recovery checkpoint path is not canonical')
        prefix=next((prefix for prefix in ('/data',physical) if value.startswith(prefix+'/')),None)
        if prefix is None:
            raise ValueError('Recovery checkpoint path names a foreign volume or namespace')
        representations.add(prefix)
        normalized[key]='/data'+value[len(prefix):]
    if len(representations) != 1:
        raise ValueError('Recovery checkpoint paths mix logical and physical volume representations')
    return normalized


def validate_recovery_final_lineage(root: Path, checkpoint: Mapping[str, Any]) -> dict:
    """Admit one declared, fully restored optimizer resume; preserve stopped evidence."""
    from .screened_training import recovery_budget
    import re
    from pathlib import PurePosixPath
    declaration_path=root/'recovery-predeclaration.json'
    declaration=read_record(declaration_path)
    parent_path=root/'native-run-result.json'; parent=read_record(parent_path)
    old_dev_path=root/'development-decision.json'; old_dev=read_record(old_dev_path)
    recovery=checkpoint.get('recovery_inputs', {})
    checkpoint_paths=normalize_recovery_checkpoint_paths(root,recovery)
    early=declaration.get('early_checkpoint', {})
    repeat=declaration.get('repeat_development', {})
    parent_id=declaration.get('parent_run_id')
    files=recovery.get('checkpoint_files_sha256', {})
    required={'adapter_config.json','adapter_model.safetensors','optimizer.pt','scheduler.pt',
              'rng_state.pth','trainer_state.json','rollout_state.json','training_args.bin'}
    budget=recovery.get('budget', {})
    expected_budget=recovery_budget({'earlier_cost_bound_usd':budget.get('parent_cost_upper_usd',-1),
                                    'recovery_cap_usd':budget.get('recovery_cap_usd',-1)})
    # The audited declaration pins source files and both original stopped receipts.
    for relative,digest in declaration.get('source_sha256', {}).items():
        prefix='runs/pi-modal/round3/'
        if not relative.startswith(prefix) or '..' in Path(relative).parts or _digest(root/relative[len(prefix):]) != digest:
            raise ValueError('Recovery declaration source pin mismatch')
    if (not declaration.get('source_sha256')
            or declaration.get('parent_result_sha256') != _digest(parent_path)
            or declaration.get('original_dev_decision_sha256') != _digest(old_dev_path)
            or declaration.get('parent_lineage_id') != parent_id
            or parent.get('run_id') != parent_id or parent.get('lineage_id') != parent_id
            or parent.get('global_step') != 4 or parent.get('optimizer_continuation') != 'same_train_invocation'
            or parent.get('passed') is not True or old_dev != parent.get('development_decision')
            or old_dev.get('decision') != 'stop' or old_dev.get('run_id') != parent_id
            or old_dev.get('development_only') is not True or len(old_dev.get('pairs',[])) != 8
            or len({p.get('task_id') for p in old_dev['pairs']}) != 8
            or any(p.get(arm,{}).get('status') != 'infrastructure_error' or p.get(arm,{}).get('verified') is not None
                   for p in old_dev['pairs'] for arm in ('start','candidate'))
            or recovery.get('mode') != 'resumed_same_optimizer_checkpoint'
            or recovery.get('parent_run_id') != parent_id
            or recovery.get('parent_result_sha256') != _digest(parent_path)
            or recovery.get('original_dev_decision_sha256') != _digest(old_dev_path)
            or recovery.get('recovery_declaration_sha256') != _digest(declaration_path)
            or recovery.get('recovery_declaration') != declaration
            or checkpoint_paths['checkpoint_path'] != early.get('path')
            or checkpoint_paths['early_adapter_path'] != early.get('early_adapter_path')
            or checkpoint_paths['parent_result_path'] != str(PurePosixPath(early.get('path','')).parent/'run-result.json')
            or recovery.get('adapter_sha256') != early.get('adapter_sha256')
            or recovery.get('adapter_sha256') != old_dev.get('adapter_sha256')
            or recovery.get('dataset_revision') != parent.get('dataset_revision')
            or recovery.get('dataset_revision') != early.get('dataset_revision')
            or recovery.get('trainer_global_step') != 4
            or set(files) != required or any(re.fullmatch('[a-f0-9]{64}',str(v)) is None for v in files.values())
            or budget != expected_budget
            or float(declaration.get('cost_plan',{}).get('parent_charged_to_planning_ledger_usd',-1)) != budget.get('parent_cost_upper_usd')
            or float(declaration.get('cost_plan',{}).get('recovery_max_usd',-1)) != budget.get('recovery_cap_usd')
            or declaration.get('cost_plan',{}).get('active_seconds_max') != 2700
            or declaration.get('cost_plan',{}).get('shared_reserve_used_usd') != 0
            or repeat.get('max_recovery_invocations') != 1 or repeat.get('max_recovery_arms') != 16
            or repeat.get('unchanged_step_4_candidate_sha256') != recovery.get('adapter_sha256')
            or checkpoint.get('optimizer_continuation') != 'resumed_same_optimizer_checkpoint'
            or checkpoint.get('optimizer_resumed') is not True or checkpoint.get('resume_state_verified') is not True
            or checkpoint.get('rng_resume',{}).get('native_rng_restore_verified') is not True
            or checkpoint.get('resume_from_global_step') != 4
            or not 4 < checkpoint.get('global_step',0) <= 24
            or checkpoint.get('run_id') in (None,parent_id) or checkpoint.get('lineage_id') != parent_id):
        raise ValueError('Final recovery requires the declared same optimizer lineage with preserved infrastructure-only parent evidence')
    combined=hashlib.sha256()
    for name in ('adapter_config.json','adapter_model.safetensors'):
        combined.update(name.encode()+b'\0'+bytes.fromhex(files[name]))
    generation=checkpoint.get('generation_resume', {})
    cursor=recovery.get('rollout_state', {})
    new_dev=checkpoint.get('development_decision', {})
    if (combined.hexdigest() != recovery['adapter_sha256']
            or checkpoint.get('adapter_sha256') == recovery['adapter_sha256']
            or PurePosixPath(checkpoint.get('adapter_path','')).parts != ('main',checkpoint['run_id'],'final-adapter')
            or new_dev.get('decision') != 'continue'
            or development_decision(new_dev.get('pairs',[]),repeat.get('sensitive_dev_task_ids',[]))['decision'] != 'continue'
            or [{'task_id':p.get('task_id'),'order':p.get('order')} for p in new_dev.get('pairs',[])] != repeat.get('original_pair_order')
            or generation.get('saved') != cursor or type(cursor.get('model_version')) is not int
            or type(cursor.get('prompt_index')) is not int or cursor['prompt_index'] < 0
            or generation.get('first_new_model_version') != cursor['model_version']+1
            or generation.get('inflight_samples_restored') is not False
            or new_dev.get('run_id') != parent_id or new_dev.get('lineage_id') != parent_id
            or new_dev.get('adapter_sha256') != recovery['adapter_sha256']
            or new_dev.get('dataset_revision') != recovery['dataset_revision']):
        raise ValueError('Final recovery adapter, generation cursor or development binding differs')
    return recovery


def validate_final_training_lineage(root: Path, checkpoint: Mapping[str, Any], plan: Mapping[str, Any]) -> dict:
    """Re-derive effective guided rows and bind upload, materialization and run."""
    from .screened_training import MODE, _guided_training_documents
    train = root/'corpus/train'
    upload = read_record(root/'corpus-upload.json')
    source_rows = (train/'train.jsonl').read_bytes()
    source_revision = hashlib.sha256(source_rows).hexdigest()
    source_execution = read_record(train/'execution_manifest.json')
    source_index = read_record(train/'campaign_index.json')
    audit = read_record(root/'audit-predeclaration.json')
    cohort_pins = audit.get('cohort_evidence_sha256', {})
    index_pin = cohort_pins.get('runs/pi-modal/round3/corpus/train/campaign_index.json')
    qualification_pin = cohort_pins.get('runs/pi-modal/round3/corpus/train/qualification_receipts.json')
    rows, execution, index = _guided_training_documents(source_rows, source_execution, source_index)
    effective_revision = hashlib.sha256(rows).hexdigest()
    encode = lambda value: (json.dumps(value,sort_keys=True,indent=2)+'\n').encode()
    source_hashes = {name:_digest(train/name) for name in ('train.jsonl','execution_manifest.json','campaign_index.json')}
    screen_sha = _digest(root/'screen/difficulty-screen.json')
    materialization = {'mode':MODE,'source_screen_dataset_revision':source_revision,
        'dataset_revision':effective_revision,'source_file_sha256':source_hashes,
        'train_manifest_sha256':_digest(train/'train_manifest.json'),'screen_sha256':screen_sha}
    expected_files = {'train.jsonl':effective_revision,
        'execution_manifest.json':hashlib.sha256(encode(execution)).hexdigest(),
        'campaign_index.json':hashlib.sha256(encode(index)).hexdigest(),
        'training-materialization.json':hashlib.sha256(encode(materialization)).hexdigest(),
        'train_manifest.json':materialization['train_manifest_sha256'],'difficulty-screen.json':screen_sha,
        **{'screen-source/'+name:digest for name,digest in source_hashes.items()}}
    resumed = checkpoint.get('optimizer_continuation') == 'resumed_same_optimizer_checkpoint'
    if resumed:
        validate_recovery_final_lineage(root,checkpoint)
    if (upload.get('mode') != MODE or upload.get('uploaded') is not True
            or source_index.get('dataset_revision') != source_revision
            or source_execution.get('dataset_revision') != source_revision
            or materialization['train_manifest_sha256'] != plan.get('train_manifest_sha256')
            or source_hashes['campaign_index.json'] != index_pin
            or _digest(train/'qualification_receipts.json') != qualification_pin
            or source_index.get('train_manifest_sha256') != plan.get('train_manifest_sha256')
            or source_execution.get('train_manifest_sha256') != plan.get('train_manifest_sha256')
            or source_execution.get('qualification_receipts_sha256') != qualification_pin
            or any(upload.get(key) != value for key,value in materialization.items())
            or any(upload.get('files',{}).get(name) != digest for name,digest in expected_files.items())
            or checkpoint.get('dataset_revision') != effective_revision
            or checkpoint.get('preflight_sha256') != expected_files['execution_manifest.json']
            or checkpoint.get('continuation_mode') != MODE
            or (not resumed and checkpoint.get('optimizer_continuation') != 'same_train_invocation')
            or not checkpoint.get('run_id') or (not resumed and checkpoint.get('run_id') != checkpoint.get('lineage_id'))
            or checkpoint.get('screened_admission',{}).get('screen_sha256') != screen_sha
            or checkpoint.get('screened_admission',{}).get('manifest_frozen_hash') != read_record(train/'train_manifest.json')['frozen_hash']):
        raise ValueError('Final training lineage differs from frozen source, guided materialization or uploaded effective data')
    return materialization


def final_command(root: Path, capacity_report: Path) -> list[str]:
    """Validate the final protocol before allowing the shared paired launcher."""
    from .paired_campaign import _checkpoint, _validate_predeclaration
    checkpoint_path = root / ('recovery-native-run-result.json' if (root/'recovery-native-run-result.json').exists() else 'native-run-result.json')
    checkpoint = read_record(checkpoint_path)
    _checkpoint(checkpoint)
    plan = read_record(root / 'evaluation-plan.json')
    validate_final_training_lineage(root, checkpoint, plan)
    dev = checkpoint.get('development_decision') or read_record(root / 'development-gate.json')
    dev_declaration = read_record(root/'corpus/holdout/dev/predeclaration.json')
    dev_pairs = dev.get('pairs', [])
    if (dev.get('decision') != 'continue' or dev.get('development_only') is not True
            or dev.get('cost_projection_within_cap') is not True
            or dev.get('manifest_sha256') != plan['dev_manifest_sha256']
            or dev.get('predeclaration_sha256') != plan['dev_predeclaration_sha256']
            or dev.get('global_step') != 4
            or {p.get('task_id') for p in dev_pairs} != set(dev_declaration['task_ids'])
            or development_decision(dev_pairs, dev_declaration['regression_task_ids'])['decision'] != 'continue'
            or dev.get('run_id') != checkpoint.get('lineage_id')
            or dev.get('lineage_id') != checkpoint.get('lineage_id')
            or dev.get('dataset_revision') != checkpoint.get('dataset_revision')
            or checkpoint.get('global_step', 0) <= dev.get('global_step', 4)):
        raise ValueError('Final evaluation requires the continued same-lineage development-approved checkpoint')
    holdout = root / 'corpus/holdout'
    manifest = holdout / 'final_manifest.json'
    declaration = holdout / 'final_predeclaration.json'
    args = argparse.Namespace(manifest=manifest, predeclaration=declaration, regression_task_id=plan['regression_task_ids'])
    _validate_predeclaration(args, checkpoint)
    if (_digest(manifest) != plan['fresh_final_manifest_sha256']
            or plan['fresh_final_episode_timeout_seconds'] != 360
            or plan['fresh_final_training_skill_enabled'] is not False):
        raise ValueError('Fresh final manifest or matched runtime drifted')
    capacity = read_record(capacity_report)
    if capacity.get('selected_width') != 4 or capacity.get('cloud_qualified') is not True:
        raise ValueError('Final requires the qualified pair width four')
    command = [sys.executable, '-B', '-m', 'pi_modal.paired_campaign', '--checkpoint', str(checkpoint_path),
        '--manifest', str(manifest), '--snapshots', str(holdout / 'final_snapshots'),
        '--directory', str(root / 'final-pair'), '--capacity-report', str(capacity_report),
        '--predeclaration', str(declaration), '--episode-timeout', '360',
        '--sandbox-budget-usd', '8', '--estimated-episode-usd', '0.09',
        '--serving-attempt-budget-usd', '5', '--serving-attempt-timeout-seconds', '5000',
        '--combined-compute-budget-usd', '18']
    for task_id in plan['regression_task_ids']:
        command.extend(('--regression-task-id', task_id))
    return command


def prepare_evaluation_plan(root: Path) -> dict:
    """Freeze a verified protocol before any screen/candidate observations."""
    from .training import BASE_MODEL, BASE_MODEL_REVISION, RELEASED_ADAPTER, RELEASED_ADAPTER_REVISION
    holdout = root / 'corpus/holdout'
    train = root / 'corpus/train'
    dev_path = holdout / 'dev/manifest.json'
    final_path = holdout / 'final_manifest.json'
    dev_decl_path = holdout / 'dev/predeclaration.json'
    final_decl_path = holdout / 'final_predeclaration.json'
    validate_development_inputs({'PI_DEV_MANIFEST':str(dev_path), 'PI_DEV_SNAPSHOTS':str(holdout/'dev/snapshots'),
        'PI_DEV_PREDECLARATION':str(dev_decl_path), 'PI_TASK_ROOT':str(train), 'PI_FINAL_MANIFEST':str(final_path)})
    final = tasks.load_manifest(final_path, agent_workspace=holdout/'final_snapshots')
    declaration = read_record(final_decl_path)
    if (declaration.get('base') != BASE_MODEL or declaration.get('base_revision') != BASE_MODEL_REVISION
            or declaration.get('released_adapter') != RELEASED_ADAPTER
            or declaration.get('released_adapter_revision') != RELEASED_ADAPTER_REVISION
            or declaration.get('manifest_file_sha256') != _digest(final_path)
            or declaration.get('manifest_frozen_hash') != final['frozen_hash']
            or len(final['tasks']) != 40 or any(row['split'] != 'final' for row in final['tasks'])
            or len(declaration.get('regression_task_ids', [])) != 8
            or not set(declaration['regression_task_ids']).issubset({r['task_id'] for r in final['tasks']})):
        raise ValueError('Final declaration is unverified or does not describe the pinned final protocol')
    for manifest, snapshot_root, receipt_path in [
        (tasks.load_manifest(dev_path, agent_workspace=holdout/'dev/snapshots'), holdout/'dev/snapshots', holdout/'dev/qualification_receipts.json'),
        (final, holdout/'final_snapshots', holdout/'final_qualification_receipts.json')]:
        qualification = read_record(receipt_path)
        receipts = {row['task_id']:row for row in qualification['tasks']}
        if len(receipts) != len(manifest['tasks']) or len(qualification['tasks']) != len(receipts):
            raise ValueError('Qualification receipts must match every frozen task once')
        for row in manifest['tasks']:
            result = receipts.get(row['task_id'], {})
            phases = result.get('phases', {})
            snapshot = snapshot_root / row['task_id']
            verifier_root = receipt_path.parent
            if (result.get('qualified') is not True
                    or result.get('starter_sha256') != row['revision'].get('content_sha256')
                    or tasks.workspace_digest(snapshot) != row['revision'].get('content_sha256')
                    or result.get('verifier_sha256') != _digest(Path(tasks.verify_verifier(row, verifier_root=verifier_root)))
                    or result.get('prompt_sha256') != hashlib.sha256(row['prompt'].encode()).hexdigest()
                    or result.get('public_test_sha256') != _digest(snapshot/'test_public.py')
                    or any(phases.get(key) is not True for key in (
                        'reference_private_passed','reference_public_passed','reference_replay_deterministic',
                        'alternative_correct_private_passed','alternative_correct_public_passed','negative_hidden_adversarial_rejected'))
                    or phases.get('starter_private_passed') is not False or phases.get('negative_private_passed') is not False):
                raise ValueError('Task qualification receipt is missing or stale')
    plan = {'schema_version':1, 'fresh_final_manifest_sha256':_digest(final_path),
        'fresh_final_manifest_frozen_hash':final['frozen_hash'], 'fresh_final_tasks':40,
        'regression_task_ids':declaration['regression_task_ids'],
        'fresh_final_episode_timeout_seconds':360, 'fresh_final_pair_concurrency':4,
        'fresh_final_training_skill_enabled':False, 'coach_model':'gpt-6.1-sol',
        'dev_manifest_sha256':_digest(dev_path), 'dev_predeclaration_sha256':_digest(dev_decl_path),
        'final_predeclaration_sha256':_digest(final_decl_path),
        'train_manifest_sha256':_digest(train/'train_manifest.json'),
        'final_qualification_receipts_sha256':_digest(holdout/'final_qualification_receipts.json'),
        'development_qualification_receipts_sha256':_digest(holdout/'dev/qualification_receipts.json'),
        'promotion':{'minimum_net_fixes':2,'token_ratio_limit':1.10,'time_ratio_limit':1.10,
                     'require_regression_evidence':True,'no_baseline_passing_regression_loss':True},
        'final_combined_compute_cap_usd':18,'final_serving_attempt_cap_usd':5,
        'final_worker_total_cap_usd':8,'shared_reserve_used_usd':0,
        'final_ever_observed_before_plan':False}
    path = root/'evaluation-plan.json'
    if path.exists() and read_record(path) != plan:
        raise ValueError('Refusing to replace an already frozen evaluation plan')
    if not path.exists():
        if any((root/name).exists() for name in ('difficulty-screen.json','native-run-result.json','final-pair')):
            raise ValueError('Evaluation plan must be prepared before screening or candidate observations')
        write_record(path, plan)
    return plan


def stage_development_upload(root: Path, screen_report: Path, destination: Path) -> dict:
    """After screen admission, copy dev-only execution files and final identities."""
    from .screened_training import admission
    admission(root/'corpus/train', screen_report)
    plan = prepare_evaluation_plan(root)
    holdout = root/'corpus/holdout'
    manifest = read_record(holdout/'dev/manifest.json')
    files = ['dev/manifest.json','dev/predeclaration.json']
    for row in manifest['tasks']:
        task_id = row['task_id']
        files += [f'dev/snapshots/{task_id}/task.py', f'dev/snapshots/{task_id}/test_public.py',
                  f'dev/private/verifiers/{task_id}.py']
    destination.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for relative in files:
        source = holdout/relative
        if (not source.is_file() or any(part.is_symlink() for part in [source,*source.parents])
                or not source.resolve().is_relative_to(holdout.resolve())):
            raise ValueError('Development upload file is missing, symlinked or escapes allowlist')
        target = destination/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source,target)
        hashes[relative] = _digest(target)
    final = read_record(holdout/'final_manifest.json')
    identity = {'identity_only':True, 'manifest_file_sha256':plan['fresh_final_manifest_sha256'],
        'manifest_frozen_hash':final['frozen_hash'], 'tasks':[
            {key:row[key] for key in ('task_id','repository','family','split')} |
            {'prompt_sha256':hashlib.sha256(row['prompt'].encode()).hexdigest()} for row in final['tasks']]}
    write_record(destination/'final_identity.json',identity)
    write_record(destination/'evaluation-plan.json',plan)
    for name in ('final_identity.json','evaluation-plan.json'):
        hashes[name] = _digest(destination/name)
    return {'files':hashes,'includes_final_verifiers':False,'includes_final_task_prompts':False,
            'includes_final_snapshots':False,'includes_reference_solutions':False,
            'dev_manifest_sha256':plan['dev_manifest_sha256'],'final_manifest_sha256':plan['fresh_final_manifest_sha256']}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--capacity-report', type=Path)
    parser.add_argument('--launch-final', action='store_true')
    parser.add_argument('--prepare-plan', action='store_true')
    parser.add_argument('--stage-development-upload', action='store_true')
    parser.add_argument('--screen-report', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--upload', action='store_true')
    args = parser.parse_args()
    if args.prepare_plan:
        print(json.dumps(prepare_evaluation_plan(args.root), indent=2))
    elif args.stage_development_upload:
        if args.screen_report is None or args.output is None or args.output.exists():
            parser.error('Development staging needs --screen-report and a fresh --output receipt')
        with tempfile.TemporaryDirectory(prefix='pi-development-upload-') as temporary:
            stage = Path(temporary)/'development'
            receipt = stage_development_upload(args.root,args.screen_report,stage)
            suffix = hashlib.sha256(json.dumps(receipt['files'],sort_keys=True).encode()).hexdigest()[:16]
            remote = '/inputs/pi-round3-development-' + suffix
            receipt.update(volume='pi-adapter-checkpoints', mounted_root='/data'+remote, uploaded=False)
            if args.upload:
                import modal
                with modal.Volume.from_name(receipt['volume'],create_if_missing=False).batch_upload(force=False) as batch:
                    batch.put_directory(stage,remote)
                receipt['uploaded'] = True
            write_record(args.output,receipt)
            print(json.dumps(receipt,indent=2))
    else:
        if args.capacity_report is None:
            parser.error('Final evaluation requires --capacity-report')
        command = final_command(args.root, args.capacity_report)
        print(json.dumps({'command': command, 'combined_compute_cap_usd': 18, 'shared_reserve_used_usd': 0}))
        if args.launch_final:
            subprocess.run(command, check=True, env={**os.environ, 'PI_MODAL_STRICT_RESOURCE_CAPS': '1'})


if __name__ == '__main__':
    main()
