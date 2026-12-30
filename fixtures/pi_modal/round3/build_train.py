#!/usr/bin/env python3
"""Build and qualify the offline round-three training candidate bank.

Actor snapshots contain seeded pre-fix task.py and one public test, never
solutions, provenance source excerpts, hidden cases or qualification candidates.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from pi_modal.tasks import freeze_manifest, workspace_digest, validate_manifest
from pi_modal.training import BASE_MODEL, BASE_MODEL_REVISION, RELEASED_ADAPTER, RELEASED_ADAPTER_REVISION
from train_tasks import TASKS

DEFAULT_OUTPUT = ROOT / 'runs/pi-modal/round3/corpus/train'
DEFAULT_HOLDOUT = ROOT / 'runs/pi-modal/round3/corpus/holdout'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,sort_keys=True,ensure_ascii=False,indent=2)+'\n')

def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def tagged_case(case):
    """Separate the expected execution outcome from any candidate return value."""
    expected=case['expected']
    if isinstance(expected,dict) and set(expected)=={'__error__'}:
        outcome={'kind':'raise','exception_type':expected['__error__']}
    else:
        outcome={'kind':'return','value':expected}
    return {'input':case['input'],'expected_outcome':outcome}

def public_source(case):
    # Expected values are literal authored contracts, not reference execution.
    return '''import copy\nimport json\nimport unittest\nfrom task import repair\n\nclass PublicContract(unittest.TestCase):\n    def test_repair_contract(self):\n        case = json.loads(%r)\n        original = copy.deepcopy(case['input'])\n        try:\n            actual = {'kind':'return','value':repair(case['input'])}\n        except Exception as error:\n            actual = {'kind':'raise','exception_type':type(error).__name__}\n        self.assertEqual(json.dumps(actual,sort_keys=True),json.dumps(case['expected_outcome'],sort_keys=True))\n        self.assertEqual(case['input'],original)\n\nif __name__ == '__main__':\n    unittest.main()\n''' % json.dumps(tagged_case(case),ensure_ascii=False)

def verifier_source(cases):
    return '''# Trusted offline contract verifier. Never stage inside actor workspace.\nimport copy\nimport json\nfrom pathlib import Path\nimport sys\nsys.path.insert(0,str(Path.cwd()))\nfrom task import repair\nCASES = json.loads(%r)\nfor number,case in enumerate(CASES):\n    for replay in range(2):\n        data = copy.deepcopy(case['input'])\n        original = copy.deepcopy(data)\n        try:\n            actual = {'kind':'return','value':repair(data)}\n        except Exception as error:\n            actual = {'kind':'raise','exception_type':type(error).__name__}\n        if json.dumps(actual,sort_keys=True,ensure_ascii=False) != json.dumps(case['expected_outcome'],sort_keys=True,ensure_ascii=False):\n            raise SystemExit('contract mismatch at hidden case '+str(number))\n        if data != original:\n            raise SystemExit('input mutated at hidden case '+str(number))\n''' % json.dumps([tagged_case(case) for case in cases],ensure_ascii=False)

def run(argv, cwd, verifier):
    command=[part.replace('{check_dir}',str(verifier.parent)) for part in argv]
    env={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHONHOME')}
    env['PYTHONDONTWRITEBYTECODE']='1'
    proc=subprocess.run(command,cwd=cwd,env=env,capture_output=True,text=True,timeout=20)
    return {'passed':proc.returncode==0,'exit_code':proc.returncode,'stderr_tail':proc.stderr[-1000:]}

def build(output=DEFAULT_OUTPUT, holdout=DEFAULT_HOLDOUT):
    output=Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('refusing to overwrite nonempty corpus: '+str(output))
    output.mkdir(parents=True,exist_ok=True)
    if len(TASKS)<16 or len({r['family'] for r in TASKS})<4:
        raise ValueError('insufficient candidate diversity')
    evidence=json.loads((HERE/'private/source_evidence.json').read_text())['tasks']
    tasks=[]; receipts=[]; provenance=[]; execution=[]; dataset=[]
    for spec in TASKS:
        task_id='r3-train-'+spec['name']
        snapshot=output/'snapshots'/task_id
        snapshot.mkdir(parents=True)
        (snapshot/'task.py').write_text(spec['starter'])
        (snapshot/'test_public.py').write_text(public_source(spec['cases'][0]))
        verifier=output/'private/verifiers'/(task_id+'.py')
        verifier.parent.mkdir(parents=True,exist_ok=True)
        # The workflow's trusted verdict must cover the public anchor too;
        # otherwise a public regression could pass a hidden-only oracle.
        verifier.write_text(verifier_source(spec['cases']))
        prompt=('Repair `repair(payload)` in task.py. '+spec['contract']+' Preserve the function signature. Do not mutate input data. Use only the Python standard library. Fix the implementation; keep public tests unchanged.')
        task={'task_id':task_id,'repository':'mac-harness-derived/train/'+spec['family'],'family':spec['family'],
              'revision':{'content_sha256':workspace_digest(snapshot)},'split':'train','difficulty':spec['difficulty'],'prompt':prompt,'owned_paths':['task.py'],
              'public_check':{'argv':['python3','-B','-m','unittest','test_public.py']},
              'verifier':{'argv':['python3','-B','{check_dir}/'+verifier.name],'path':str(verifier.relative_to(output)),'sha256':sha(verifier)},
              'provenance':{'source':'self-authored-derived-from-recorded-mac-harness-session; private/source_provenance.json#'+task_id,'authored_by':'Codex; original task code CC0-1.0','created_at':'2026-11-27'}}
        phases={}
        candidates={}
        for name in ('starter','correct','alternative_correct','plausible_wrong'):
            candidate=output/'private/reference_snapshots'/task_id/name
            candidate.mkdir(parents=True)
            (candidate/'task.py').write_text(spec[name])
            shutil.copyfile(snapshot/'test_public.py',candidate/'test_public.py')
            public=run(task['public_check']['argv'],candidate,verifier)
            private=run(task['verifier']['argv'],candidate,verifier)
            expected_public=name!='starter'
            expected_private=name in ('correct','alternative_correct')
            if public['passed'] != expected_public or private['passed'] != expected_private:
                raise RuntimeError(f'{task_id} {name} qualification failed: '+json.dumps({'public':public,'private':private}))
            phases[name]={'public_passed':public['passed'],'private_passed':private['passed'],'snapshot_sha256':workspace_digest(candidate)}
            candidates[name]=str(candidate.relative_to(output))
        audit_controls={}
        if any(tagged_case(case)['expected_outcome']['kind']=='raise' for case in spec['cases']):
            name='forged_error_return'
            candidate=output/'private/reference_snapshots'/task_id/name
            candidate.mkdir(parents=True)
            forged=spec['correct']+"\n_original_repair = repair\ndef repair(payload):\n    try:\n        return _original_repair(payload)\n    except Exception as error:\n        return {'__error__':type(error).__name__}\n"
            (candidate/'task.py').write_text(forged)
            shutil.copyfile(snapshot/'test_public.py',candidate/'test_public.py')
            public=run(task['public_check']['argv'],candidate,verifier)
            private=run(task['verifier']['argv'],candidate,verifier)
            expected_public=tagged_case(spec['cases'][0])['expected_outcome']['kind']!='raise'
            if public['passed'] != expected_public or private['passed']:
                raise RuntimeError(task_id+' forged-error-return control was not rejected correctly')
            audit_controls[name]={'public_passed':public['passed'],'private_passed':False,'required_exception_cannot_be_forged':True,'snapshot_sha256':workspace_digest(candidate)}
            candidates[name]=str(candidate.relative_to(output))
        if 'public_anchor_wrong' in spec:
            name='public_anchor_wrong'
            candidate=output/'private/reference_snapshots'/task_id/name
            candidate.mkdir(parents=True)
            (candidate/'task.py').write_text(spec[name])
            shutil.copyfile(snapshot/'test_public.py',candidate/'test_public.py')
            public=run(task['public_check']['argv'],candidate,verifier)
            private=run(task['verifier']['argv'],candidate,verifier)
            with tempfile.TemporaryDirectory(prefix='r3-legacy-hidden-') as legacy_dir:
                legacy=Path(legacy_dir)/verifier.name
                legacy.write_text(verifier_source(spec['cases'][1:1+spec['preaudit_hidden_case_count']]))
                old_private=run(task['verifier']['argv'],candidate,legacy)
            if public['passed'] or private['passed'] or not old_private['passed']:
                raise RuntimeError(task_id+' public-anchor regression control failed')
            audit_controls[name]={'public_passed':False,'private_passed':False,'prior_hidden_only_passed':True,'snapshot_sha256':workspace_digest(candidate)}
            candidates[name]=str(candidate.relative_to(output))
        reference=output/candidates['correct']
        replay=[run(task['verifier']['argv'],reference,verifier)['passed'] for _ in range(2)]
        phases_legacy={'starter_public_passed':False,'starter_private_passed':False,'reference_public_passed':True,'reference_private_passed':True,'alternative_correct_public_passed':True,'alternative_correct_private_passed':True,'negative_public_passed':True,'negative_private_passed':False,'negative_hidden_adversarial_rejected':True,'reference_replay_passes':all(replay),'reference_replay_deterministic':all(replay)}
        receipt={'task_id':task_id,'qualified':all(replay),'family':spec['family'],'difficulty':spec['difficulty'],
                 'phases':phases_legacy,'candidate_checks':phases,'candidate_snapshots':candidates,'audit_controls':audit_controls,
                 'starter_sha256':workspace_digest(snapshot),'reference_sha256':workspace_digest(reference),
                 'verifier_sha256':sha(verifier),'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
                 'public_test_sha256':sha(snapshot/'test_public.py'),'hidden_tests_sha256':sha(verifier),
                 'hidden_case_count':len(spec['cases'])-1,'trusted_public_anchor_count':1,'trusted_case_count':len(spec['cases']),'execution_outcome_schema':'independent-return-or-raise-v2','expected_values_origin':'literal-authored-contracts-not-reference-generated',
                 'reference_replay_count':2,'private_each_case_repeat_count':2}
        source=evidence[spec['name']]
        excerpt_path=HERE/source['source_excerpt_path']
        excerpt=excerpt_path.read_text()
        excerpt_hash=sha(excerpt_path)
        if excerpt_hash != source['source_excerpt_sha256']:
            raise ValueError('archived provenance source changed: '+spec['name'])
        archived=output/'private/provenance_sources'/(excerpt_hash+'.txt')
        archived.parent.mkdir(parents=True,exist_ok=True)
        archived.write_text(excerpt)
        provenance.append({'task_id':task_id,'derivation_kind':'self-authored-distillation-with-seeded-pre-fix-bug',
            'historical_exact_pre_fix_reproduction':False,
            'source_path':source['source_path'],'source_full_file_sha256':source['source_full_file_sha256'],'source_lines':source['source_lines'],
            'source_excerpt_path':str(archived.relative_to(output)),'source_excerpt_sha256':excerpt_hash,
            'session_evidence':'HANDOFF.md: Phase 1 PDF verification result and Phase 1 complete; source test captures additional boundary contracts',
            'derivation_changes':'Standalone pure mapping API; original implementation and seeded starter written for this experiment. Validation and edge cases explicitly strengthened where stated in prompt. Not a claim that the source contained this exact bug.',
            'task_code_license':'CC0-1.0','source_excerpt_distribution':'local-trusted-provenance-only; do not upload source excerpts or reference solutions to cloud',
            'pre_fix_snapshot_path':str(snapshot.relative_to(output)),'pre_fix_snapshot_sha256':workspace_digest(snapshot),
            'correct_snapshot_sha256':phases['correct']['snapshot_sha256'],
            'candidate_recipe_sha256':canonical(spec)})
        row={'task_id':task_id,'prompt':prompt,'prompt_sha256':receipt['prompt_sha256'], 'coach_triggered':None,'pi_generated_turns_when_coach_triggered':None}
        dataset.append(row)
        execution.append({**row,'repository':task['repository'],'family':task['family'],'split':'train','difficulty':task['difficulty'],'workspace_path':str(snapshot.relative_to(output)),'revision':task['revision'],'owned_paths':task['owned_paths'],'public_check':task['public_check']['argv'],'verifier':task['verifier']['argv'],'verifier_path':task['verifier']['path'],'verifier_sha256':sha(verifier),'qualification_receipt_sha256':canonical(receipt),'actor':'pi','sol_guidance_visibility':'public','sol_guidance_loss_mask':False,'hints_per_episode':0})
        tasks.append(task); receipts.append(receipt)
    manifest=freeze_manifest({'version':1,'tasks':tasks})
    revision=json.loads((HERE/'preinference_revision.json').read_text())
    if [task['task_id'] for task in tasks] != revision['task_order']:
        raise ValueError('pre-inference audit may not change task IDs or order')
    prior_manifest=HERE/revision['prior_manifest_archive']
    if sha(prior_manifest)!=revision['prior_manifest_sha256']:
        raise ValueError('prior draft evidence hash mismatch')
    prior_tasks=json.loads(prior_manifest.read_text())['tasks']
    revision_evidence={**revision,'revised_manifest_frozen_hash':manifest['frozen_hash'],
        'changed_tasks':[{'task_id':task['task_id'],'prior_task_row_sha256':canonical(prior),'revised_task_row_sha256':canonical(task),
                          'changed_fields':sorted(k for k in task if task[k]!=prior[k])} for task,prior in zip(tasks,prior_tasks,strict=True)]}
    dump(output/'private/preinference_revision_evidence.json',revision_evidence)
    dump(output/'train_manifest.json',manifest)
    dump(output/'qualification_receipts.json',{'version':1,'tasks':receipts})
    dump(output/'private/source_provenance.json',{'version':1,'derivation_notice':'All tasks are original distillations grounded in recorded local harness contracts, not exact historical patches or merged PR claims. Source excerpts are local trusted provenance only. Actor snapshots contain original CC0 code.','recipe_file_sha256':sha(HERE/'train_tasks.py'),'builder_file_sha256':sha(Path(__file__)),'tasks':provenance})
    (output/'train.jsonl').write_text(''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in dataset))
    validate_manifest(manifest,manifest_path=output/'train_manifest.json',agent_workspace=output/'snapshots')
    dump(output/'execution_manifest.json',{'version':1,'frozen':True,'qualified':all(r['qualified'] for r in receipts),'dataset_revision':sha(output/'train.jsonl'),'train_manifest_sha256':sha(output/'train_manifest.json'),'qualification_receipts_sha256':sha(output/'qualification_receipts.json'),'base_model':BASE_MODEL,'base_model_revision':BASE_MODEL_REVISION,'released_adapter':RELEASED_ADAPTER,'released_adapter_revision':RELEASED_ADAPTER_REVISION,'starting_step':160,'actor':'pi','loss_target':'pi_generated_tokens_only','logprobs_mode':'processed_logprobs','contains_private_verifier':True,'trusted_root':'.','guidance_source':None,'guidance_visibility':'none','coach_trigger_policy':'uncoached-difficulty-screen','tasks':execution})
    holdout=Path(holdout).resolve()
    final_path=holdout/'final_manifest.json';dev_path=holdout/'dev/manifest.json'
    cohorts={'train':manifest}
    for split,path in [('dev',dev_path),('final',final_path)]:
        cohort=json.loads(path.read_text())
        cohorts[split]=validate_manifest(cohort,manifest_path=path,agent_workspace=path.parent/('snapshots' if split=='dev' else 'final_snapshots'))
    overlaps={}
    for a,b in [('train','final'),('train','dev'),('dev','final')]:
        for field in ('repository','family'):
            overlap=sorted({r[field] for r in cohorts[a]['tasks']} & {r[field] for r in cohorts[b]['tasks']})
            overlaps[a+'_'+b+'_'+field+'_overlap']=overlap
            if overlap:
                raise ValueError('cohort leakage: '+a+'_'+b+'_'+field)
    index={'version':1,'task_count':len(tasks),'family_count':len(set(t['family'] for t in tasks)),'families':dict(sorted(Counter(t['family'] for t in tasks).items())),'difficulty':dict(Counter(t['difficulty'] for t in tasks)),'all_qualified':all(r['qualified'] for r in receipts),'manifest_frozen_hash':manifest['frozen_hash'],'train_manifest_sha256':sha(output/'train_manifest.json'),'dataset_revision':sha(output/'train.jsonl'),'qualification_receipts_sha256':sha(output/'qualification_receipts.json'),'source_provenance_sha256':sha(output/'private/source_provenance.json'),'reference_solutions_in_actor_snapshots':False,'cloud_executions':0,'candidate_order':'first 16 candidates then 8 predeclared harder reserves; IDs/order preserved, pre-inference audit v2 grader and clarified prompt revisions documented','initial_candidate_count':16,'reserve_candidate_count':len(tasks)-16,'initial_prefix_identity_sha256':sha(HERE/'initial_prefix_identity.json'),'initial_prefix_preserved':False,'initial_prefix_ids_order_preserved':True,'preinference_revision':'preinference-audit-v2','preinference_revision_evidence_sha256':sha(output/'private/preinference_revision_evidence.json'),'dev_manifest_sha256':sha(dev_path),'final_manifest_sha256':sha(final_path),'private_distribution_policy':'stage only the pinned verifier for trusted checks; never stage reference_snapshots or provenance_sources to the actor or cloud',**overlaps}
    dump(output/'campaign_index.json',index)
    return index

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--holdout',type=Path,default=DEFAULT_HOLDOUT)
    args=parser.parse_args()
    print(json.dumps(build(args.output,args.holdout),indent=2))

if __name__=='__main__':
    main()
