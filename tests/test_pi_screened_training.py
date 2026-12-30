import json
from pathlib import Path
import pytest
from pi_modal.screened_training import (admission, weighted_indices, budget_plan,
    make_screened_config, validate_dev_decision)
from pi_modal.training import (BASE_MODEL, BASE_MODEL_REVISION, RELEASED_ADAPTER,
    RELEASED_ADAPTER_REVISION, TrainingPreflightError, make_config)


def raw_report(catalog):
    from pi_modal.difficulty_screen import PROTOCOL, MODEL_IDENTITY, summarize
    tasks = catalog['tasks']
    episodes = []
    for i, task in enumerate(tasks[:16]):
        for sample in range(1, 5):
            success = i < 8 and sample % 2 == 0
            run_id = f"screen-{i}-{sample}"
            episodes.append({'task_id': task['task_id'], 'family': task['family'],
                'sample_index': sample, 'run_id': run_id, 'deployment_id': 'deployment',
                'zero_shot': True, 'outcome': 'success' if success else 'failure',
                'result': {'run_id': run_id, 'task_id': task['task_id'], 'verified': success,
                    'coach_used': False, 'status': 'verified' if success else 'rejected',
                    'error_kind': None if success else 'verification_failed'}})
    report = {'schema_version': 1, 'status': 'complete', 'manifest_frozen_hash': catalog['frozen_hash'],
        'model_identity': MODEL_IDENTITY, 'protocol': PROTOCOL,
        'binding': {'manifest_frozen_hash': catalog['frozen_hash'], 'model_identity': MODEL_IDENTITY,
            'protocol': PROTOCOL, 'tasks': [{key: task[key] for key in ('task_id', 'family', 'revision')} for task in tasks]},
        'initial_task_ids': [task['task_id'] for task in tasks[:16]], 'episodes': episodes,
        'deployments': [{'deployment_id': 'deployment', 'model_identity': MODEL_IDENTITY,
            'serving_app_id': 'ap-serving', 'worker_app_id': 'ap-worker',
            'serving_stop_status': 'stopped', 'worker_stop_status': 'stopped',
            'live_model_identity': {**MODEL_IDENTITY, 'sampling': {'temperature': .8, 'top_p': 1.,
                'seed': 'random_per_request', 'independent_sessions': True, 'thinking': 'off'}}}]}
    report.update(summarize(tasks, episodes))
    return json.loads(json.dumps(report))


def screen_fixture(tmp_path):
    ids = [f't{i}' for i in range(16)]
    tasks = [{'task_id': x, 'family': f'f{i % 4}', 'split': 'train',
              'revision': {'content_sha256': 'a' * 64}} for i, x in enumerate(ids)]
    catalog = {'frozen_hash': 'h', 'tasks': tasks}
    (tmp_path / 'train_manifest.json').write_text(json.dumps(catalog))
    report = raw_report(catalog)
    path = tmp_path / 'difficulty-screen.json'
    path.write_text(json.dumps(report))
    return ids, path, report


def test_recompute_admission_and_weighting(tmp_path):
    ids, path, report = screen_fixture(tmp_path)
    selected = admission(tmp_path, path)
    indices = weighted_indices(ids, selected)
    assert sum(i < 8 for i in indices) / len(indices) == .75
    report['task_summaries'][0]['failures'] = 0
    path.write_text(json.dumps(report))
    with pytest.raises(TrainingPreflightError):
        admission(tmp_path, path)


def test_forged_gate_and_wrong_policy_fail(tmp_path):
    _, path, report = screen_fixture(tmp_path)
    report['mixed_task_ids'] = report['mixed_task_ids'][:7]
    path.write_text(json.dumps(report))
    with pytest.raises(TrainingPreflightError, match='summaries'):
        admission(tmp_path, path)
    _, path, report = screen_fixture(tmp_path)
    report['model_identity']['adapter_revision'] = 'another'
    path.write_text(json.dumps(report))
    with pytest.raises(TrainingPreflightError, match='policy'):
        admission(tmp_path, path)


def test_full_resource_envelope_and_legacy_unchanged():
    plan = budget_plan()
    assert 40 < plan['planned_all_in_ceiling_usd'] <= 45
    config = make_screened_config()
    assert config.hard_runtime_hours == 1.5
    assert config.max_steps == 24 and config.max_concurrent_rollouts == 12
    assert config.group_size == 8 and config.phase_budget_usd == 45
    assert make_config(phase='main').hard_runtime_hours == 6


def test_dev_cannot_approve_another_checkpoint_or_unbudgeted_continuation():
    request = dict(run_id='r', global_step=4, dataset_revision='d', adapter_sha256='a')
    decision = {**request, 'development_only': True, 'decision': 'continue', 'cost_projection_within_cap': True}
    assert validate_dev_decision(request, decision)
    decision['adapter_sha256'] = 'other'
    with pytest.raises(TrainingPreflightError):
        validate_dev_decision(request, decision)
    decision.update(adapter_sha256='a', cost_projection_within_cap=False)
    with pytest.raises(TrainingPreflightError):
        validate_dev_decision(request, decision)


def test_upload_excludes_solutions_and_rejects_symlinks(tmp_path):
    import shutil
    from pi_modal.screened_training import stage_training_upload, verify_training_materialization
    from pi_modal.training import validate_cloud_inputs
    source = Path(__file__).resolve().parents[1] / 'runs/pi-modal/round3/corpus/train'
    root = tmp_path / 'corpus'
    root.mkdir()
    for name in ('train_manifest.json', 'train.jsonl', 'execution_manifest.json',
                 'qualification_receipts.json', 'campaign_index.json'):
        shutil.copyfile(source / name, root / name)
    shutil.copytree(source / 'snapshots', root / 'snapshots')
    shutil.copytree(source / 'private/verifiers', root / 'private/verifiers')
    catalog = json.loads((root / 'train_manifest.json').read_text())
    report = tmp_path / 'screen.json'
    report.write_text(json.dumps(raw_report(catalog)))
    actor = root / 'snapshots' / catalog['tasks'][0]['task_id'] / 'reference.py'
    actor.write_text('SOLUTION MUST NOT UPLOAD')
    stage = tmp_path / 'stage'
    receipt = stage_training_upload(root, report, stage)
    assert not any('reference' in name for name in receipt['files'])
    assert receipt['dataset_revision'] != receipt['source_screen_dataset_revision']
    assert verify_training_materialization(stage)['dataset_revision'] == receipt['dataset_revision']
    assert (root / 'train.jsonl').read_bytes() == (stage / 'screen-source/train.jsonl').read_bytes()
    validate_cloud_inputs({'PI_RELEASED_ADAPTER': RELEASED_ADAPTER, 'PI_TASK_ROOT': str(stage),
        'PI_TASK_JSONL': str(stage / 'train.jsonl'), 'PI_TASK_MANIFEST': str(stage / 'execution_manifest.json'),
        'PI_DURABLE_VOLUME_PATH': str(stage)})
    actor = root / 'snapshots' / catalog['tasks'][0]['task_id'] / 'task.py'
    actor.unlink()
    actor.symlink_to(root / 'snapshots' / catalog['tasks'][1]['task_id'] / 'task.py')
    with pytest.raises(TrainingPreflightError, match='symlink'):
        stage_training_upload(root, report, tmp_path / 'stage2')


def test_raw_missing_duplicate_and_tampered_episodes_fail(tmp_path):
    _, path, report = screen_fixture(tmp_path)
    for mutate in (lambda r: r.update(episodes=[]),
                   lambda r: r['episodes'].append(r['episodes'][0]),
                   lambda r: r['episodes'][0].update(outcome='success')):
        altered = json.loads(json.dumps(report))
        mutate(altered)
        path.write_text(json.dumps(altered))
        with pytest.raises(TrainingPreflightError):
            admission(tmp_path, path)


def test_recovered_infrastructure_recomputed_and_admitted(tmp_path):
    from pi_modal.difficulty_screen import summarize
    _, path, report = screen_fixture(tmp_path)
    first = report['episodes'][0]
    first.update(outcome='infrastructure', result={'status': 'infrastructure_error', 'error_kind': 'provider_error'})
    report['episodes'].append({**first, 'run_id': 'recovered-sample', 'sample_index': 5,
        'outcome': 'failure', 'result': {'status': 'rejected', 'verified': False, 'coach_used': False, 'error_kind': 'verification_failed'}})
    catalog = json.loads((tmp_path / 'train_manifest.json').read_text())
    report.update(summarize(catalog['tasks'], report['episodes']))
    path.write_text(json.dumps(report))
    assert admission(tmp_path, path)['mixed_task_ids'] == report['mixed_task_ids']
