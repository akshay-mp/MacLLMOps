import hashlib
import json
from pathlib import Path
import pytest
from pi_modal.artifacts import checkpoint_sha256
from pi_modal.screened_training import validate_recovery_inputs, recovery_budget, make_recovery_config
from pi_modal.training import BASE_MODEL_REVISION, RELEASED_ADAPTER_REVISION, TrainingPreflightError


def fixture(tmp_path):
    root = tmp_path / 'run-parent'
    checkpoint = root / 'checkpoint-4'
    early = root / 'early-adapter'
    checkpoint.mkdir(parents=True)
    early.mkdir()
    for name in ('adapter_config.json','adapter_model.safetensors'):
        (checkpoint/name).write_bytes(b'candidate-exact-state')
        (early/name).write_bytes(b'candidate-exact-state')
    for name in ('optimizer.pt','scheduler.pt','rng_state.pth','training_args.bin'):
        (checkpoint/name).write_bytes(b'persisted-state')
    (checkpoint/'trainer_state.json').write_text(json.dumps({'global_step':4,'max_steps':24}))
    (checkpoint/'rollout_state.json').write_text(json.dumps({'prompt_index':26,'model_version':5}))
    dev = {'run_id':'run-parent','global_step':4,'decision':'stop','development_only':True,
           'dataset_revision':'dataset','adapter_sha256':checkpoint_sha256(early),
           'pairs':[{'task_id':f't{i}', 'order':['start','candidate'] if i%2==0 else ['candidate','start'], 'start':{'status':'infrastructure_error','verified':None},
                    'candidate':{'status':'infrastructure_error','verified':None}} for i in range(8)]}
    parent = {'run_id':'run-parent','lineage_id':'run-parent','global_step':4,
        'optimizer_continuation':'same_train_invocation','max_steps':24,'max_concurrent_rollouts':12,
        'group_size':8,'base_model_revision':BASE_MODEL_REVISION,'released_adapter_revision':RELEASED_ADAPTER_REVISION,
        **{k:True for k in ('passed','base_unchanged','finite_first_update','adapter_roundtrip','warm_start_exact_tensor_match')},
        'screened_launch_id':'launch','worker_app_id':'ap-worker','warm_start_adapter_sha256':'warm',
        'development_decision':dev,'adapter_sha256':checkpoint_sha256(early),'dataset_revision':'dataset'}
    dev_manifest_path = tmp_path/'dev-manifest.json'
    dev_manifest_path.write_text(json.dumps({'tasks':[{'task_id':f't{i}'} for i in range(8)]}))
    dev_declaration_path = tmp_path/'dev-predeclaration.json'
    dev_declaration_path.write_text(json.dumps({'task_ids':[f't{i}' for i in range(8)],
        'regression_task_ids':['t0','t1'],'promotion_rule':'complete;net_verified>=0;candidate_verified>=1;no_sensitive_loss'}))
    final_path=tmp_path/'final_identity.json';final_path.write_text(json.dumps({'identity_only':True,'manifest_file_sha256':'f'*64}))
    plan_path=tmp_path/'evaluation-plan.json';plan_path.write_text(json.dumps({'fresh_final_manifest_sha256':'f'*64}))
    dev['manifest_sha256']=hashlib.sha256(dev_manifest_path.read_bytes()).hexdigest()
    dev['predeclaration_sha256']=hashlib.sha256(dev_declaration_path.read_bytes()).hexdigest()
    parent_path=root/'run-result.json'; parent_path.write_text(json.dumps(parent))
    dev_path=root/'development-decision.json';dev_path.write_text(json.dumps(dev))
    args={'parent_result_path':str(parent_path),'checkpoint_path':str(checkpoint),
          'original_dev_decision_path':str(dev_path),'earlier_cost_bound_usd':17.,'recovery_cap_usd':28.,
          'expected_parent_result_sha256':hashlib.sha256(parent_path.read_bytes()).hexdigest(),
          'expected_original_dev_sha256':hashlib.sha256(dev_path.read_bytes()).hexdigest(),
           'recovery_declaration_sha256':'a'*64,
          'dev_manifest_path':str(dev_manifest_path),'dev_predeclaration_path':str(dev_declaration_path),
          'final_manifest_path':str(final_path)}
    declaration_path=Path(__file__).resolve().parents[1]/'runs/pi-modal/round3/recovery-predeclaration.json'
    declaration=json.loads(declaration_path.read_text())
    declaration.update(parent_result_sha256=args['expected_parent_result_sha256'],
        original_dev_decision_sha256=args['expected_original_dev_sha256'],parent_run_id='run-parent',
        parent_lineage_id='run-parent',parent_screened_launch_id='launch')
    declaration['early_checkpoint'].update(adapter_sha256=checkpoint_sha256(early),dataset_revision='dataset',
        released_warm_start_adapter_sha256='warm',path='/data/main/run-parent/checkpoint-4',
        early_adapter_path='/data/main/run-parent/early-adapter')
    declaration['continuation']['same_dataset_revision']='dataset'
    declaration['repeat_development'].update(original_pair_order=[{'task_id':p['task_id'],'order':p['order']} for p in dev['pairs']],
        sensitive_dev_task_ids=['t0','t1'],unchanged_step_4_candidate_sha256=checkpoint_sha256(early))
    declaration['parent_app_lifetimes']['worker']['app_id']='ap-worker'
    declaration['source_sha256'].update({
        'runs/pi-modal/round3/corpus/holdout/dev/manifest.json':dev['manifest_sha256'],
        'runs/pi-modal/round3/corpus/holdout/dev/predeclaration.json':dev['predeclaration_sha256'],
        'runs/pi-modal/round3/corpus/holdout/final_manifest.json':'f'*64,
        'runs/pi-modal/round3/evaluation-plan.json':hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        'runs/pi-modal/round3/native-run-result.json':args['expected_parent_result_sha256'],
        'runs/pi-modal/round3/development-decision.json':args['expected_original_dev_sha256']})
    args['recovery_declaration_text']=json.dumps(declaration)
    args['recovery_declaration_sha256']=hashlib.sha256(args['recovery_declaration_text'].encode()).hexdigest()
    return args,parent,dev


def test_recovery_binds_exact_optimizer_lineage_and_new_sampling_cursor(tmp_path):
    args,parent,dev=fixture(tmp_path)
    receipt=validate_recovery_inputs(args,inspect_torch=False)
    assert receipt['trainer_global_step']==4
    assert receipt['rollout_state']=={'prompt_index':26,'model_version':5}
    assert set(receipt['checkpoint_files_sha256'])=={'adapter_config.json','adapter_model.safetensors',
        'optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json','rollout_state.json','training_args.bin'}
    assert receipt['budget']['combined_cost_upper_usd']<45
    assert make_recovery_config().max_steps==24 and make_recovery_config().hard_runtime_hours==.75


@pytest.mark.parametrize('missing',['optimizer.pt','scheduler.pt','rng_state.pth','rollout_state.json'])
def test_missing_optimizer_resume_component_blocks_before_gpu(tmp_path,missing):
    args,_,_=fixture(tmp_path)
    (Path(args['checkpoint_path'])/missing).unlink()
    with pytest.raises(TrainingPreflightError):validate_recovery_inputs(args,inspect_torch=False)


def test_scored_arm_cannot_be_retried_even_if_parent_files_rebound(tmp_path):
    args,parent,dev=fixture(tmp_path)
    dev['pairs'][0]['candidate']={'status':'rejected','verified':False}
    parent['development_decision']=dev
    for key,value in [('parent_result_path',parent),('original_dev_decision_path',dev)]:
        Path(args[key]).write_text(json.dumps(value))
    args['expected_parent_result_sha256']=hashlib.sha256(Path(args['parent_result_path']).read_bytes()).hexdigest()
    args['expected_original_dev_sha256']=hashlib.sha256(Path(args['original_dev_decision_path']).read_bytes()).hexdigest()
    with pytest.raises(TrainingPreflightError):validate_recovery_inputs(args,inspect_torch=False)


def test_recovery_rejects_changed_adapter_or_declared_parent(tmp_path):
    args,_,_=fixture(tmp_path)
    (Path(args['checkpoint_path'])/'adapter_model.safetensors').write_bytes(b'other-policy')
    with pytest.raises(TrainingPreflightError):validate_recovery_inputs(args,inspect_torch=False)
    args,_,_=fixture(tmp_path/'fresh')
    Path(args['parent_result_path']).write_text('{}')
    with pytest.raises(TrainingPreflightError,match='frozen'):validate_recovery_inputs(args,inspect_torch=False)


def test_recovery_cost_is_combined_and_has_no_shared_reserve():
    result=recovery_budget({'earlier_cost_bound_usd':17,'recovery_cap_usd':28})
    assert 40<result['combined_cost_upper_usd']<=45
    assert not result['draws_shared_reserve']
    for prior,cap in [(25,28),(17,20),(17,29),(float('nan'),28)]:
        with pytest.raises(TrainingPreflightError):recovery_budget({'earlier_cost_bound_usd':prior,'recovery_cap_usd':cap})


def test_equal_step_counter_cannot_hide_wrong_optimizer_moments(monkeypatch,tmp_path):
    from types import SimpleNamespace
    import sys
    from pi_modal.screened_training import assert_loaded_optimizer_checkpoint
    saved={'state':{0:{'step':4,'exp_avg':[.25,.5]}},'param_groups':[{'lr':1e-5}]}
    scheduler={'last_epoch':4,'base_lrs':[2e-5]}
    torch=SimpleNamespace(is_tensor=lambda _:False,
        load=lambda path,**_:saved if Path(path).name=='optimizer.pt' else scheduler)
    monkeypatch.setitem(sys.modules,'torch',torch)
    trainer=SimpleNamespace(optimizer=SimpleNamespace(state_dict=lambda:saved),
        lr_scheduler=SimpleNamespace(state_dict=lambda:scheduler))
    assert_loaded_optimizer_checkpoint(trainer,tmp_path)
    trainer.optimizer.state_dict=lambda:{'state':{0:{'step':4,'exp_avg':[0.,0.]}},'param_groups':[{'lr':1e-5}]}
    with pytest.raises(TrainingPreflightError,match='moments'):
        assert_loaded_optimizer_checkpoint(trainer,tmp_path)


@pytest.mark.parametrize('change',[
    lambda d:d['cost_plan'].update(max_b200_gpus=4),
    lambda d:d['cost_plan'].update(active_seconds_max=5400),
    lambda d:d['repeat_development'].update(max_recovery_invocations=2),
    lambda d:d['repeat_development']['original_pair_order'][0].update(order=['candidate','start']),
    lambda d:d['repeat_development'].update(unchanged_step_4_candidate_sha256='other'),
    lambda d:d['source_sha256'].update({'runs/pi-modal/round3/corpus/holdout/final_manifest.json':'other'}),
    lambda d:d['parent_app_lifetimes']['worker'].update(state='running'),
])
def test_recovery_rejects_declared_resource_cohort_and_parent_drift(tmp_path,change):
    args,_,_=fixture(tmp_path)
    declaration=json.loads(args['recovery_declaration_text'])
    change(declaration)
    args['recovery_declaration_text']=json.dumps(declaration)
    args['recovery_declaration_sha256']=hashlib.sha256(args['recovery_declaration_text'].encode()).hexdigest()
    with pytest.raises(TrainingPreflightError,match='declaration'):
        validate_recovery_inputs(args,inspect_torch=False)


def test_recovery_declaration_hash_is_of_exact_bytes(tmp_path):
    args,_,_=fixture(tmp_path)
    args['recovery_declaration_text']+='\n'
    with pytest.raises(TrainingPreflightError,match='bytes'):
        validate_recovery_inputs(args,inspect_torch=False)
