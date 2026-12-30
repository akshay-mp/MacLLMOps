"""Fail-closed development admission and combined final resource envelope."""
import json
import copy
import hashlib
import shutil
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pi_modal.screened_eval import (development_decision, run_development_gate,
                                   FINAL_EPISODE_BOUND_USD, SANDBOX_UPPER_USD_SECOND, validate_development_request)
from pi_modal.__main__ import make_parser
from pi_modal.paired_campaign import _run_campaign


class DevelopmentDecisionTests(unittest.TestCase):
    def pairs(self):
        return [{'task_id': str(i), 'start': {'status': 'verified', 'verified': True},
                 'candidate': {'status': 'verified', 'verified': True}} for i in range(8)]

    def test_non_sensitive_exchange_preserves_net(self):
        pairs = self.pairs()
        pairs[2]['candidate'] = {'status': 'rejected', 'verified': False}
        pairs[3]['start'] = {'status': 'rejected', 'verified': False}
        self.assertEqual(development_decision(pairs, ['0', '1'])['decision'], 'continue')

    def test_sensitive_loss_blocks_even_net_gain(self):
        pairs = self.pairs()
        pairs[0]['candidate'] = {'status': 'rejected', 'verified': False}
        for i in [3, 4]:
            pairs[i]['start'] = {'status': 'rejected', 'verified': False}
        result = development_decision(pairs, ['0', '1'])
        self.assertEqual(result['decision'], 'stop')
        self.assertEqual(result['sensitive_losses'], ['0'])

    def test_infra_missing_zero_and_duplicate_block(self):
        for mutate in [lambda p: p.pop(), lambda p: p[0]['candidate'].update(status='timed_out'),
                       lambda p: p[0].update(task_id='1'),
                       lambda p: [r.update(candidate={'status': 'rejected', 'verified': False}) for r in p]]:
            pairs = self.pairs()
            mutate(pairs)
            self.assertEqual(development_decision(pairs, ['0', '1'])['decision'], 'stop')

    def test_operational_error_kind_and_inconsistent_status_block(self):
        for status, verified, kind in [('verified',True,'coach_unavailable'),
            ('rejected',False,'provider_error'),('rejected',False,'rpc_timeout'),
            ('verified',False,None),('rejected',True,'verification_failed')]:
            pairs = self.pairs()
            pairs[0]['candidate'] = {'status':status,'verified':verified,'error_kind':kind}
            self.assertEqual(development_decision(pairs,['0','1'])['decision'],'stop')
        pairs = self.pairs()
        pairs[3]['start'] = {'status':'rejected','verified':False,'error_kind':'verification_failed'}
        self.assertEqual(development_decision(pairs,['0','1'])['decision'],'continue')

    def test_final_reservation_covers_two_sandbox_lifetimes(self):
        self.assertGreaterEqual(FINAL_EPISODE_BOUND_USD, 2 * 390 * SANDBOX_UPPER_USD_SECOND)
        self.assertLessEqual(80 * FINAL_EPISODE_BOUND_USD + 2 * 5, 18)
        self.assertGreaterEqual(8 - 80 * FINAL_EPISODE_BOUND_USD, 8 * FINAL_EPISODE_BOUND_USD)

    def test_paired_parser_preserves_legacy_default_budget(self):
        args = make_parser().parse_args(['paired', '--manifest', 'x', '--snapshots', 's',
            '--base-url', 'https://a.modal.run/v1', '--endpoint-domain', 'a.modal.run',
            '--released', 'a', '--candidate', 'b', '--estimated-episode-usd', '.1',
            '--regression-task-id', 'x'])
        self.assertEqual(args.sandbox_budget_usd, 18)

    def test_combined_cap_rejects_excess_and_third_attempt_before_cloud(self):
        args = SimpleNamespace(episode_timeout=360, sandbox_budget_usd=8,
            estimated_episode_usd=.1, serving_attempt_budget_usd=5,
            serving_attempt_timeout_seconds=5000, combined_compute_budget_usd=18,
            allow_infrastructure_only_third_attempt=True)
        with patch.dict('sys.modules', {'modal': SimpleNamespace(App=None, Cls=None, Function=None)}):
            with self.assertRaisesRegex(ValueError, 'Combined final envelope'):
                _run_campaign(args)
            args.allow_infrastructure_only_third_attempt = False
            args.serving_attempt_budget_usd = 5.1
            with self.assertRaisesRegex(ValueError, 'Combined final envelope'):
                _run_campaign(args)


class FrozenInputTests(unittest.TestCase):
    def test_disjointness_hash_and_early_lineage_fail_closed(self):
        from pi_modal.tasks import freeze_manifest
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = Path(__file__).resolve().parents[1] / 'fixtures/pi_modal'
            template = json.loads((fixture/'manifest.json').read_text())['tasks'][0]
            template['verifier']['path'] = str(fixture/template['verifier']['path'])
            snapshots = root/'snapshots'; snapshots.mkdir()
            rows = []
            for i in range(8):
                row = copy.deepcopy(template)
                row.update(task_id=f'dev-{i}', split='dev', repository=f'dev-repo-{i}', family=f'dev-family-{i}')
                rows.append(row)
                shutil.copytree(fixture/'basic_repo', snapshots/row['task_id'])
            manifest = freeze_manifest({'version':1, 'tasks':rows})
            path = root/'manifest.json'; path.write_text(json.dumps(manifest))
            declaration = {'task_ids':[r['task_id'] for r in rows], 'regression_task_ids':['dev-0','dev-1'],
                'manifest_file_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                'manifest_frozen_hash':manifest['frozen_hash'], 'episode_timeout_seconds':180,
                'pair_concurrency':4, 'coach_model':'gpt-6.1-sol',
                'promotion_rule':'complete;net_verified>=0;candidate_verified>=1;no_sensitive_loss'}
            declaration_path = root/'declaration.json'; declaration_path.write_text(json.dumps(declaration))
            train = root/'train.json'; final = root/'final.json'
            for split, output in [('train', train), ('final', final)]:
                output.write_text(json.dumps({'tasks':[{'split':split,'task_id':split,
                    'repository':split,'family':split,'prompt':split}]}))
            request = {'global_step':4,'run_id':'run-1','lineage_id':'run-1','dev_manifest_path':str(path),
                'dev_snapshots_path':str(snapshots),'dev_predeclaration_path':str(declaration_path),
                'train_manifest_path':str(train),'final_manifest_path':str(final)}
            self.assertEqual(len(validate_development_request(request, require_adapter=False)[1]),8)
            changed = json.loads(train.read_text()); changed['tasks'][0]['family']='dev-family-3'
            train.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError,'overlap'):
                validate_development_request(request, require_adapter=False)
            request['lineage_id']='other'
            with self.assertRaisesRegex(ValueError,'lineage'):
                validate_development_request(request, require_adapter=False)


class RecoveryFinalLineageTests(unittest.TestCase):
    def test_only_declared_optimizer_recovery_and_new_passed_dev_can_advance(self):
        from pi_modal.screened_eval import validate_recovery_final_lineage
        from pi_modal.screened_training import recovery_budget
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve()
            files={name:hashlib.sha256(name.encode()).hexdigest() for name in (
                'adapter_config.json','adapter_model.safetensors','optimizer.pt','scheduler.pt',
                'rng_state.pth','trainer_state.json','rollout_state.json','training_args.bin')}
            adapter=hashlib.sha256()
            for name in ('adapter_config.json','adapter_model.safetensors'):
                adapter.update(name.encode()+b'\0'+bytes.fromhex(files[name]))
            early_sha=adapter.hexdigest()
            old_pairs=[{'task_id':str(i),'order':['start','candidate'] if i%2==0 else ['candidate','start'],
                'start':{'status':'infrastructure_error','verified':None},
                'candidate':{'status':'infrastructure_error','verified':None}} for i in range(8)]
            old_dev={'run_id':'parent','lineage_id':'parent','decision':'stop','global_step':4,
                'development_only':True,'adapter_sha256':early_sha,'dataset_revision':'data','pairs':old_pairs}
            parent={'run_id':'parent','lineage_id':'parent','global_step':4,'passed':True,
                'optimizer_continuation':'same_train_invocation','dataset_revision':'data',
                'development_decision':old_dev}
            def write(name,value):
                (root/name).write_text(json.dumps(value)); return hashlib.sha256((root/name).read_bytes()).hexdigest()
            write('checkpoint-volume-identity.json',{'volume':'pi-adapter-checkpoints','mount_path':'/data',
                'source':'modal.Volume.from_name.hydrate','volume_id':'vo-owned'})
            parent_sha=write('native-run-result.json',parent); old_sha=write('development-decision.json',old_dev)
            original_bytes=(root/'native-run-result.json').read_bytes()
            declaration={'parent_run_id':'parent','parent_lineage_id':'parent','parent_result_sha256':parent_sha,
                'original_dev_decision_sha256':old_sha,'source_sha256':{
                    'runs/pi-modal/round3/native-run-result.json':parent_sha,
                    'runs/pi-modal/round3/development-decision.json':old_sha},
                'early_checkpoint':{'path':'/data/main/parent/checkpoint-4','early_adapter_path':'/data/main/parent/early-adapter',
                    'adapter_sha256':early_sha,'dataset_revision':'data'},
                'cost_plan':{'parent_charged_to_planning_ledger_usd':'17','recovery_max_usd':'28',
                    'active_seconds_max':2700,'shared_reserve_used_usd':0},
                'repeat_development':{'max_recovery_invocations':1,'max_recovery_arms':16,
                    'unchanged_step_4_candidate_sha256':early_sha,'sensitive_dev_task_ids':['0','1'],
                    'original_pair_order':[{'task_id':p['task_id'],'order':p['order']} for p in old_pairs]}}
            declaration_sha=write('recovery-predeclaration.json',declaration)
            budget=recovery_budget({'earlier_cost_bound_usd':17,'recovery_cap_usd':28})
            recovery={'mode':'resumed_same_optimizer_checkpoint','parent_run_id':'parent',
                'parent_result_sha256':parent_sha,'original_dev_decision_sha256':old_sha,
                'recovery_declaration_sha256':declaration_sha,'recovery_declaration':declaration,'checkpoint_path':'/data/main/parent/checkpoint-4',
                'early_adapter_path':'/data/main/parent/early-adapter','parent_result_path':'/data/main/parent/run-result.json',
                'adapter_sha256':early_sha,'dataset_revision':'data','trainer_global_step':4,
                'checkpoint_files_sha256':files,'budget':budget,'rollout_state':{'model_version':5,'prompt_index':26}}
            new_dev=copy.deepcopy(old_dev); new_dev['decision']='continue'
            for pair in new_dev['pairs']:
                for arm in ('start','candidate'): pair[arm]={'status':'verified','verified':True}
            checkpoint={'run_id':'recovery','lineage_id':'parent','global_step':5,
                'optimizer_continuation':'resumed_same_optimizer_checkpoint','optimizer_resumed':True,
                'resume_state_verified':True,'rng_resume':{'native_rng_restore_verified':True},
                'resume_from_global_step':4,'recovery_inputs':recovery,'development_decision':new_dev,
                'adapter_sha256':'f'*64,'adapter_path':'main/recovery/final-adapter',
                'generation_resume':{'saved':recovery['rollout_state'],'first_new_model_version':6,'inflight_samples_restored':False}}
            self.assertEqual(validate_recovery_final_lineage(root,checkpoint),recovery)
            physical=copy.deepcopy(checkpoint)
            for key in ('checkpoint_path','early_adapter_path','parent_result_path'):
                physical['recovery_inputs'][key]=physical['recovery_inputs'][key].replace('/data/','/__modal/volumes/vo-owned/',1)
            self.assertEqual(validate_recovery_final_lineage(root,physical),physical['recovery_inputs'])
            for kind in ('foreign_volume','mixed_representation','arbitrary_prefix','traversal','wrong_suffix'):
                bad=copy.deepcopy(physical)
                if kind=='foreign_volume':
                    for key in ('checkpoint_path','early_adapter_path','parent_result_path'):
                        bad['recovery_inputs'][key]=bad['recovery_inputs'][key].replace('vo-owned','vo-foreign')
                elif kind=='mixed_representation': bad['recovery_inputs']['early_adapter_path']=recovery['early_adapter_path']
                elif kind=='arbitrary_prefix':
                    for key in ('checkpoint_path','early_adapter_path','parent_result_path'):
                        bad['recovery_inputs'][key]=bad['recovery_inputs'][key].replace('/__modal/volumes/','/arbitrary/')
                elif kind=='traversal': bad['recovery_inputs']['checkpoint_path']='/__modal/volumes/vo-owned/main/../main/parent/checkpoint-4'
                else: bad['recovery_inputs']['checkpoint_path']='/__modal/volumes/vo-owned/main/parent/checkpoint-5'
                with self.assertRaises(ValueError): validate_recovery_final_lineage(root,bad)
            for kind in ['original_invalid_dev','rng','state','lineage','double_source','budget','checkpoint_hash']:
                bad=copy.deepcopy(checkpoint)
                if kind=='original_invalid_dev': bad['development_decision']=old_dev
                elif kind=='rng': bad['rng_resume']['native_rng_restore_verified']=False
                elif kind=='state': bad['resume_state_verified']=False
                elif kind=='lineage': bad['lineage_id']='different'
                elif kind=='double_source': bad['adapter_path']='main/parent/early-adapter'
                elif kind=='budget': bad['recovery_inputs']['budget']['combined_cost_upper_usd']=46
                else: bad['recovery_inputs']['checkpoint_files_sha256']['optimizer.pt']='bad'
                with self.assertRaises((ValueError,RuntimeError)):
                    validate_recovery_final_lineage(root,bad)
            self.assertEqual((root/'native-run-result.json').read_bytes(),original_bytes)


class CombinedBillingTests(unittest.TestCase):
    def test_exact_combined_identity_and_total_budget_boundaries(self):
        from pi_modal.benchmark import _compute_envelope, reconcile_aggregate_cost, run_paired
        caller={'combined_compute_budget_usd':18,'benchmark_budget_usd':8,
            'serving_attempt_budget_usd':5,'serving_attempt_count_limit':2,
            'candidate_adapter_sha256':'a'*64,'manifest_file_sha256':'b'*64}
        with tempfile.TemporaryDirectory() as temporary:
            report=run_paired(target_tasks=[{'task_id':'one','difficulty':'bounded'},
                {'task_id':'two','difficulty':'bounded'}],target_count=2,everyday_count=2,long_count=0,
                base_model='start',candidate_model='candidate',budget_usd=8,episode_cost_bound_usd=.09,
                episode_runner=lambda **kw:{'verified':True,'status':'verified','wall_seconds':1,'generated_tokens':1},
                workspace_factory=lambda *args:None,journal_directory=Path(temporary),journal_identity=caller)
        self.assertEqual(report['budget_usd'],8)
        self.assertEqual(report['combined_compute_envelope'],_compute_envelope(caller,8))
        receipt={'report_id':report['report_id'],'run_ids':report['episode_run_ids'],
            'receipt_id':'exclusive','source':'modal-billing','scope':'entire_report',
            'attribution':'exclusive_report','coverage_complete':True,'currency':'USD',
            'caller_identity_sha256':report['combined_compute_envelope']['caller_identity_sha256']}
        for amount,within in [(8.01,True),(18,True),(18.01,False)]:
            result=reconcile_aggregate_cost(report,dict(receipt,actual_cost_usd=amount),trusted_sources=['modal-billing'])
            self.assertEqual(result['actual_cost_within_budget'],within)
            self.assertEqual(result['cost_reconciliation']['aggregate_compute_budget_usd'],18)
        result=reconcile_aggregate_cost(report,dict(receipt,actual_cost_usd=8.01,caller_identity_sha256='0'*64),trusted_sources=['modal-billing'])
        self.assertEqual(result['cost_reconciliation']['status'],'rejected')
        altered=copy.deepcopy(report); altered['combined_compute_envelope']['combined_compute_cap_usd']=19
        result=reconcile_aggregate_cost(altered,dict(receipt,actual_cost_usd=8.01),trusted_sources=['modal-billing'])
        self.assertEqual(result['cost_reconciliation']['status'],'rejected')
        legacy=copy.deepcopy(report); legacy.pop('combined_compute_envelope')
        result=reconcile_aggregate_cost(legacy,dict(receipt,actual_cost_usd=8.01),trusted_sources=['modal-billing'])
        self.assertFalse(result['actual_cost_within_budget'])
        self.assertEqual(result['cost_reconciliation']['aggregate_compute_budget_usd'],8)


class EffectiveTrainingLineageTests(unittest.TestCase):
    def test_real_guided_materialization_and_cross_artifact_mismatches(self):
        from pi_modal.screened_training import materialize_guided_training, MODE
        from pi_modal.screened_eval import validate_final_training_lineage
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve(); train=root/'corpus/train'; train.mkdir(parents=True)
            source_rows=b'{"task_id":"a","hints_per_episode":0}\n'
            source_revision=hashlib.sha256(source_rows).hexdigest()
            (train/'train.jsonl').write_bytes(source_rows)
            (train/'execution_manifest.json').write_text(json.dumps({'dataset_revision':source_revision,
                'tasks':[{'task_id':'a','hints_per_episode':0}]}))
            (train/'campaign_index.json').write_text(json.dumps({'dataset_revision':source_revision}))
            (train/'train_manifest.json').write_text(json.dumps({'frozen_hash':'f'*64}))
            (train/'qualification_receipts.json').write_text('{}')
            source_execution=json.loads((train/'execution_manifest.json').read_text())
            source_execution.update(train_manifest_sha256=hashlib.sha256((train/'train_manifest.json').read_bytes()).hexdigest(),
                qualification_receipts_sha256=hashlib.sha256((train/'qualification_receipts.json').read_bytes()).hexdigest())
            (train/'execution_manifest.json').write_text(json.dumps(source_execution))
            source_index=json.loads((train/'campaign_index.json').read_text())
            source_index['train_manifest_sha256']=source_execution['train_manifest_sha256']
            (train/'campaign_index.json').write_text(json.dumps(source_index))
            (root/'audit-predeclaration.json').write_text(json.dumps({'cohort_evidence_sha256':{
                'runs/pi-modal/round3/corpus/train/campaign_index.json':hashlib.sha256((train/'campaign_index.json').read_bytes()).hexdigest(),
                'runs/pi-modal/round3/corpus/train/qualification_receipts.json':source_execution['qualification_receipts_sha256']}}))
            (root/'screen').mkdir(); (root/'screen/difficulty-screen.json').write_text('{}')
            stage=root/'bundle'; shutil.copytree(train,stage)
            shutil.copyfile(root/'screen/difficulty-screen.json',stage/'difficulty-screen.json')
            materialized=materialize_guided_training(stage)
            upload={**materialized,'uploaded':True,'files':{str(path.relative_to(stage)):
                hashlib.sha256(path.read_bytes()).hexdigest() for path in stage.rglob('*') if path.is_file()}}
            upload_path=root/'corpus-upload.json'; upload_path.write_text(json.dumps(upload))
            checkpoint={'dataset_revision':materialized['dataset_revision'], 'run_id':'same-run',
                'lineage_id':'same-run','continuation_mode':MODE,'optimizer_continuation':'same_train_invocation',
                'preflight_sha256':upload['files']['execution_manifest.json'],
                'screened_admission':{'screen_sha256':materialized['screen_sha256'],'manifest_frozen_hash':'f'*64}}
            plan={'train_manifest_sha256':materialized['train_manifest_sha256']}
            actual=validate_final_training_lineage(root,checkpoint,plan)
            self.assertNotEqual(source_revision,actual['dataset_revision'])
            self.assertEqual(actual,materialized)
            for mutation in ['source_revision','preflight','lineage','upload_materialization','plan']:
                bad=copy.deepcopy(checkpoint); bad_plan=dict(plan); bad_upload=copy.deepcopy(upload)
                if mutation=='source_revision': bad['dataset_revision']=source_revision
                elif mutation=='preflight': bad['preflight_sha256']=upload['files']['screen-source/execution_manifest.json']
                elif mutation=='lineage': bad['lineage_id']='other-run'
                elif mutation=='upload_materialization': bad_upload['files']['training-materialization.json']='0'*64
                else: bad_plan['train_manifest_sha256']='0'*64
                upload_path.write_text(json.dumps(bad_upload))
                with self.assertRaisesRegex(ValueError,'lineage differs'):
                    validate_final_training_lineage(root,bad,bad_plan)


class DevelopmentUploadTests(unittest.TestCase):
    def test_explicit_upload_excludes_final_execution_content(self):
        from pi_modal.screened_eval import stage_development_upload
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            holdout=root/'corpus/holdout'
            dev=holdout/'dev'; dev.mkdir(parents=True)
            (dev/'manifest.json').write_text(json.dumps({'tasks':[{'task_id':'dev-one'}]}))
            (dev/'predeclaration.json').write_text('{}')
            for relative in ['snapshots/dev-one/task.py','snapshots/dev-one/test_public.py','private/verifiers/dev-one.py']:
                path=dev/relative; path.parent.mkdir(parents=True,exist_ok=True); path.write_text('DEV_ONLY')
            final={'frozen_hash':'f'*64,'tasks':[{'task_id':'final-one','repository':'repo','family':'family',
                'split':'final','prompt':'SECRET_FINAL_PROMPT','verifier':{'answer':'SECRET_ANSWER'}}]}
            (holdout/'final_manifest.json').write_text(json.dumps(final))
            plan={'dev_manifest_sha256':'d'*64,'fresh_final_manifest_sha256':'f'*64}
            with patch('pi_modal.screened_training.admission'), patch('pi_modal.screened_eval.prepare_evaluation_plan',return_value=plan):
                receipt=stage_development_upload(root,root/'screen.json',root/'stage')
            self.assertEqual(len(receipt['files']),7)
            output=''.join(p.read_text() for p in (root/'stage').rglob('*') if p.is_file())
            self.assertNotIn('SECRET_FINAL_PROMPT',output)
            self.assertNotIn('SECRET_ANSWER',output)
            self.assertFalse(receipt['includes_final_verifiers'])
            identity=json.loads((root/'stage/final_identity.json').read_text())
            self.assertTrue(identity['identity_only'])
            self.assertNotIn('prompt',identity['tasks'][0])


class DevelopmentRuntimeTests(unittest.TestCase):
    def request(self, root):
        manifest = root / 'manifest.json'; manifest.write_text('{}')
        declaration = root / 'predeclaration.json'; declaration.write_text('{}')
        return {'run_id': 'lineage', 'lineage_id': 'lineage', 'adapter_sha256': 'a'*64,
            'dataset_revision': 'b'*64, 'global_step': 4, 'deadline_monotonic': time.monotonic()+2000,
            'gpu_hourly_usd': 14, 'phase_elapsed_cost_bound_usd': 3,
            'total_phase_cost_cap_usd': 45, 'phase_planned_all_in_ceiling_usd': 44.5,
            'dev_manifest_path': str(manifest), 'dev_predeclaration_path': str(declaration),
            'dev_snapshots_path': str(root), 'capture_base_url': 'https://capture.modal.host',
            'capture_admin_token': 'SECRET_ADMIN', 'coach_queue_id': 'qu-123',
            'worker_app_name': 'dev-workers', 'worker_app_id': 'ap-123',
            'start_adapter_path': '/start', 'early_adapter_path': '/early'}

    def test_budget_reservation_blocks_before_import_or_cloud(self):
        with tempfile.TemporaryDirectory() as tmp:
            request = self.request(Path(tmp)); request['phase_planned_all_in_ceiling_usd'] = 46
            with patch('pi_modal.screened_eval.validate_development_request', return_value=({}, [])):
                result = run_development_gate(request, {})
            self.assertEqual(result['decision'], 'stop')
            self.assertFalse(result['cost_projection_within_cap'])
            self.assertNotIn('SECRET_ADMIN', json.dumps(result))

    def test_deadline_blocked_before_loading_or_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            request=self.request(Path(tmp)); request['deadline_monotonic']=time.monotonic()+900
            with patch('pi_modal.screened_eval.validate_development_request',return_value=({},[])), \
                 patch('pi_modal.screened_eval._post_local') as post:
                result=run_development_gate(request,{})
            self.assertEqual(result['decision'],'stop')
            self.assertEqual(result['gate_wall_bound_seconds'],950)
            post.assert_not_called()

    def test_paired_capture_runs_both_arms_and_unloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            request = self.request(Path(tmp))
            selected = [{'task_id': str(i), 'revision': {}} for i in range(8)]
            declaration = {'regression_task_ids': ['0', '1']}
            runner = SimpleNamespace(run_training_episode=lambda **kw: {'status': 'verified', 'verified': True})
            def capture(url, **kw):
                return {**kw.get('payload', {}),'capture_level':'tokens','rollout_type':'train'}
            app = SimpleNamespace(app_id='ap-123')
            modal = SimpleNamespace(App=SimpleNamespace(lookup=lambda name: app))
            with patch('pi_modal.screened_eval.validate_development_request', return_value=(declaration, selected)), \
                 patch.dict('sys.modules', {'modal': modal}), \
                 patch('pi_modal.screened_eval._post_local') as post, \
                 patch('pi_modal.harbor_pi._request_json', side_effect=capture) as sessions, \
                 patch('pi_modal.modal_worker.ModalEpisodeRunner', return_value=runner), \
                 patch('pi_modal.modal_worker.pi_worker_image', return_value=None), \
                 patch('pi_modal.cloud_coach.QueuedCodexCoach', return_value=None), \
                 patch('pi_modal.staging.stage_snapshot', return_value=Path(tmp)), \
                 patch('pi_modal.__main__._episode_task', side_effect=lambda task, root: task):
                result = run_development_gate(request, {})
            self.assertEqual(result['decision'], 'continue')
            self.assertEqual(result['candidate_verified'], 8)
            self.assertEqual(post.call_count, 4)
            self.assertEqual(sum(c.kwargs.get('method') == 'DELETE' for c in sessions.call_args_list), 16)
            self.assertNotIn('SECRET_ADMIN', json.dumps(result))


if __name__ == '__main__':
    unittest.main()
