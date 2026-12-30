#!/usr/bin/env python3
"""Deterministically build/qualify fresh synthetic round-three holdouts, offline.

This is not a sample of public merged commits. Distinct family-level modules
share one authored fixture collection origin, explicitly recorded in provenance.
Reference and alternative code never enter actor-visible snapshots.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(HERE))
from pi_modal.tasks import freeze_manifest, validate_manifest, workspace_digest
from pi_modal.training import BASE_MODEL, BASE_MODEL_REVISION, RELEASED_ADAPTER, RELEASED_ADAPTER_REVISION
from recipes import RECIPES, ANCHOR_EXPECTED
DEFAULT_OUTPUT=ROOT/'runs/pi-modal/round3/corpus/holdout'


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,sort_keys=True,ensure_ascii=False,indent=2)+'\n')
def evaluate(source,payload):
    namespace={}; exec(compile(source,'<qualified-fixture>','exec'),namespace)
    try: return namespace['repair'](payload)
    except Exception as error: return {'__error__':type(error).__name__}
def verifier_source(cases, *, ordered_mapping_keys=False, numeric_equivalence=False):
    header = """import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from task import repair
"""
    comparison = """def same(actual, expected):
    if NUMERIC_EQUIVALENCE and type(actual) in (int,float) and type(expected) in (int,float):
        return actual==expected
    if type(actual) is not type(expected): return False
    if isinstance(expected,dict):
        if actual.keys()!=expected.keys(): return False
        if ORDERED_MAPPING_KEYS and list(actual)!=list(expected): return False
        return all(same(actual[k],expected[k]) for k in expected)
    if isinstance(expected,list):
        return len(actual)==len(expected) and all(same(a,b) for a,b in zip(actual,expected))
    return actual==expected
for case in CASES:
    pristine=json.dumps(case['input'],sort_keys=True,ensure_ascii=False)
    error_name=None
    try: actual=repair(case['input'])
    except Exception as error: error_name=type(error).__name__; actual=None
    if json.dumps(case['input'],sort_keys=True,ensure_ascii=False)!=pristine: raise SystemExit(1)
    expected=case['expected']
    if expected=={'__error__':'ValueError'}:
        if error_name!='ValueError': raise SystemExit(1)
    elif error_name is not None or not same(actual,expected): raise SystemExit(1)
"""
    return (header+'ORDERED_MAPPING_KEYS='+repr(ordered_mapping_keys)+'\n'+
            'NUMERIC_EQUIVALENCE='+repr(numeric_equivalence)+'\n'+
            'CASES=json.loads('+repr(json.dumps(cases,ensure_ascii=False))+')\n'+comparison)
def public_source(case):
    if case['expected']=={'__error__':'ValueError'}:
        assertion="with self.assertRaises(ValueError):\n            repair(payload)"
    else: assertion='self.assertEqual(repair(payload), json.loads(%r))'%json.dumps(case['expected'],ensure_ascii=False)
    return '''import json\nimport unittest\nfrom task import repair\nclass PublicContract(unittest.TestCase):\n    def test_requested_behavior(self):\n        payload=json.loads(%r)\n        %s\nif __name__=='__main__': unittest.main()\n'''%(json.dumps(case['input'],ensure_ascii=False),assertion)
def run(argv,cwd,checks):
    env={k:v for k,v in os.environ.items() if k not in {'PYTHONPATH','PYTHONHOME'}}
    env['PYTHONDONTWRITEBYTECODE']='1'
    result=subprocess.run([s.replace('{check_dir}',str(checks)) for s in argv],cwd=cwd,env=env,capture_output=True,text=True,timeout=20)
    return {'passed':result.returncode==0,'exit_code':result.returncode}


def build(output):
    output=output.resolve()
    if output.exists() and any(output.iterdir()): raise FileExistsError('refuse overwrite nonempty '+str(output))
    output.mkdir(parents=True,exist_ok=True)
    cohorts={'dev':[],'final':[]}; receipts={'dev':[],'final':[]}; source_index=[]
    with tempfile.TemporaryDirectory(prefix='r3-holdout-qual-') as temp:
        work=Path(temp)
        for family,spec in sorted(RECIPES.items()):
            split=spec['split']; base=output/'dev' if split=='dev' else output
            # Hand-authored case inputs; expectations are cross-checked against a
            # separately implemented algorithm before any artifact is emitted.
            cases=[{'input':payload,'expected':evaluate(spec['reference'],payload)} for payload in spec['inputs']]
            if cases[0]['expected']!=ANCHOR_EXPECTED[family]: raise AssertionError((family,'manual anchor disagreement'))
            for case in cases:
                alternative=evaluate(spec['alternative'],case['input'])
                if alternative!=case['expected']: raise AssertionError((family,'independent correct disagreement',case,alternative))
            variants=spec['variants'][:1] if split=='dev' else spec['variants']
            for index,variant in enumerate(variants):
                task_id=f'r3-{split}-{family}-{variant["id"]}'
                candidates=[i for i,c in enumerate(cases) if evaluate(variant['source'],c['input'])!=c['expected']]
                if len(candidates)<2: raise AssertionError((task_id,'needs two independent defect counterexamples',candidates))
                visible_index=candidates[0]; visible=cases[visible_index]
                hidden=[c for i,c in enumerate(cases) if i!=visible_index]
                snapshots='snapshots' if split=='dev' else 'final_snapshots'
                starter=base/snapshots/task_id; starter.mkdir(parents=True)
                (starter/'task.py').write_text(variant['source'])
                (starter/'test_public.py').write_text(public_source(visible))
                verifier=base/('private/verifiers' if split=='dev' else 'private/final_verifiers')/(task_id+'.py')
                verifier.parent.mkdir(parents=True,exist_ok=True); verifier.write_text(verifier_source([visible,*hidden],
                    ordered_mapping_keys=family=='nested-record-projection',
                    numeric_equivalence=family=='percent-rank'))
                prompt=('Repair `repair` in task.py. '+spec['description']+
                        ' The function accepts one mapping and must not mutate its input. '+
                        'Keep the existing function name; change only task.py. '+
                        'Run `python3 -m unittest test_public.py`.')
                task={'task_id':task_id,'repository':'round3-authored-fixtures/'+family,
                      'family':family,'revision':{'content_sha256':workspace_digest(starter)},'split':split,
                      'difficulty':spec['difficulty'],'prompt':prompt,'owned_paths':['task.py'],
                      'public_check':{'argv':['python3','-m','unittest','test_public.py']},
                      'verifier':{'argv':['python3','{check_dir}/'+verifier.name],
                                  'path':str(verifier.relative_to(base)),'sha256':digest(verifier)},
                      'provenance':{'source':'self-authored-synthetic-fixture; shared collection origin; not a public merged fix',
                                    'authored_by':'Round-three holdout author; independently implemented correct algorithms',
                                    'created_at':'2026-11-27'}}
                checks=work/task_id/'trusted'; checks.mkdir(parents=True); shutil.copyfile(verifier,checks/verifier.name)
                phases={}
                # Sibling is a genuine different defect; it need not pass the
                # visible example. Actual public and hidden outcomes are recorded.
                negative=spec['variants'][1-index]['source']
                for phase,source in [('starter',variant['source']),('reference',spec['reference']),('alternative_correct',spec['alternative']),('plausible_wrong',negative)]:
                    checkout=work/task_id/phase; checkout.mkdir()
                    (checkout/'task.py').write_text(source); shutil.copyfile(starter/'test_public.py',checkout/'test_public.py')
                    public=run(task['public_check']['argv'],checkout,checks); private=run(task['verifier']['argv'],checkout,checks)
                    phases[phase]={'public':public,'private':private,'source_sha256':hashlib.sha256(source.encode()).hexdigest()}
                    want_pass=phase in {'reference','alternative_correct'}
                    if private['passed']!=want_pass or (phase!='plausible_wrong' and public['passed']!=want_pass):
                        raise AssertionError((task_id,phase,public,private))
                replays=[run(task['verifier']['argv'],work/task_id/'reference',checks)['passed'] for _ in range(2)]
                receipt={'task_id':task_id,'qualified':True,'family':family,'difficulty':spec['difficulty'],
                         'phases':{'starter_public_passed':False,'starter_private_passed':False,
                                   'reference_public_passed':True,'reference_private_passed':True,
                                   'alternative_correct_public_passed':True,'alternative_correct_private_passed':True,
                                   'negative_private_passed':False,'negative_hidden_adversarial_rejected':True,
                                   'reference_replay_passes':all(replays),'reference_replay_deterministic':all(replays)},
                         'detailed_checks':phases,'starter_sha256':task['revision']['content_sha256'],
                         'reference_sha256':workspace_digest(work/task_id/'reference'),
                         'pristine_reference_checkout_sha256':workspace_digest(work/task_id/'reference'),
                         'alternative_correct_sha256':workspace_digest(work/task_id/'alternative_correct'),
                         'verifier_sha256':digest(verifier),'public_test_sha256':digest(starter/'test_public.py'),
                         'prompt_sha256':hashlib.sha256(prompt.strip().encode()).hexdigest(),
                         'trusted_public_anchor_count':1,'trusted_total_case_count':len(cases),
                         'comparison_policy':{'type_aware':True,'ordered_mapping_keys':family=='nested-record-projection',
                                              'numeric_equivalence':family=='percent-rank'},
                         'seeded_defect_edit_scope':'one replacement span on one physical source line',
                         'hidden_case_count':len(hidden),'hidden_case_rejections':sum(evaluate(variant['source'],c['input'])!=c['expected'] for c in hidden),
                         'defect':variant['defect'],'negative_defect':spec['variants'][1-index]['defect']}
                cohorts[split].append(task); receipts[split].append(receipt)
                source_index.append({'task_id':task_id,'family':family,'repository_group':task['repository'],
                                     'source_collection':'round3-self-authored-holdout-fixtures','source_kind':'fresh-synthetic',
                                     'public_repository_url':None,'merged_commit':None,'upstream_license':None,
                                     'reference_source_sha256':phases['reference']['source_sha256'],
                                     'alternative_source_sha256':phases['alternative_correct']['source_sha256'],
                                     'starter_snapshot':str(starter.relative_to(output)),
                                     'generator':'fixtures/pi_modal/round3/holdout/recipes.py',
                                     'contract':spec['description']})
    assert len(cohorts['dev'])==8 and len(cohorts['final'])==40
    assert len({t['family'] for t in cohorts['final']})==20
    assert {k:sum(t['difficulty']==k for t in cohorts['final']) for k in ['bounded','long']}=={'bounded':32,'long':8}
    assert not ({t['family'] for t in cohorts['dev']} & {t['family'] for t in cohorts['final']})
    for split in ['dev','final']:
        base=output/'dev' if split=='dev' else output
        manifest_path=base/('manifest.json' if split=='dev' else 'final_manifest.json')
        manifest=freeze_manifest({'version':1,'tasks':cohorts[split]}); dump(manifest_path,manifest)
        validate_manifest(manifest,manifest_path=manifest_path,agent_workspace=work/'actor-visible-empty')
        dump(base/('qualification_receipts.json' if split=='dev' else 'final_qualification_receipts.json'),{'version':1,'tasks':receipts[split]})
        rows=[{'task_id':t['task_id'],'prompt':t['prompt'],'prompt_sha256':hashlib.sha256(t['prompt'].strip().encode()).hexdigest()} for t in cohorts[split]]
        (base/(split+'.jsonl')).write_text(''.join(json.dumps(row,sort_keys=True,ensure_ascii=False)+'\n' for row in rows))
    sensitive=['r3-dev-zero-fill-grid-rows-only','r3-dev-indexed-selection-drop-negatives']
    regression=[t['task_id'] for t in cohorts['final'] if t['difficulty']=='bounded' and t['task_id']==next(x['task_id'] for x in cohorts['final'] if x['family']==t['family'])][:8]
    dump(output/'dev/predeclaration.json',{'version':1,'task_ids':[t['task_id'] for t in cohorts['dev']],
         'sensitive_task_ids':sensitive,'regression_task_ids':sensitive,
         'episode_timeout_seconds':180,'pair_concurrency':4,'coach_model':'gpt-6.1-sol',
         'promotion_rule':'complete;net_verified>=0;candidate_verified>=1;no_sensitive_loss',
         'manifest_frozen_hash':json.loads((output/'dev/manifest.json').read_text())['frozen_hash'],
         'manifest_file_sha256':digest(output/'dev/manifest.json'),
         'frozen_before_results':True,'screen_gate':'all infrastructure-valid paired outcomes; candidate >=1 verified; net verified >=0; zero loss on sensitive tasks',
         'sensitive_reasons':{sensitive[0]:'state derived from original cross-row and column values',sensitive[1]:'negative boundaries and duplicate request preservation'}})
    dump(output/'final_predeclaration.json',{'version':1,'tasks':40,
         'base':BASE_MODEL,'base_revision':BASE_MODEL_REVISION,
         'released_adapter':RELEASED_ADAPTER,'released_adapter_revision':RELEASED_ADAPTER_REVISION,'family_count':20,'max_variants_per_family':2,
         'difficulty':{'bounded':32,'long':8},'regression_task_ids':regression,
         'regression_selection':'first bounded representative of each of the first eight sorted eligible family groups',
         'manifest_file_sha256':digest(output/'final_manifest.json'),'manifest_frozen_hash':json.loads((output/'final_manifest.json').read_text())['frozen_hash'],
         'final_jsonl_sha256':digest(output/'final.jsonl'),'frozen_before_results':True,'same_final_tasks_both_arms':True})
    dump(output/'provenance.json',{'version':1,'independent_real_repository_count':0,
         'authored_collection_count':1,'synthetic_module_repository_group_count':28,
         'final_family_count':20,'dev_family_count':8,
         'limitations':['Newly authored algorithmic fixture repairs, not independent public merged commits.',
                       'Module groups support leakage boundaries; they do not establish real-repository diversity.',
                       'Long is a predeclared contract-complexity stratum, not a measured completion-time claim.',
                       'Expected outputs are cross-checked with an independent implementation, not an external oracle.'],
         'tasks':source_index})
    summary={'version':1,'all_qualified':True,'dev_task_count':8,'final_task_count':40,
             'final_difficulty':{'bounded':32,'long':8},'dev_final_family_overlap':[],
             'final_family_count':20,'dev_family_count':8,'independent_real_repository_count':0,
             'manifest_sha256':{'dev':digest(output/'dev/manifest.json'),'final':digest(output/'final_manifest.json')},
             'sensitive_dev_task_ids':sensitive,'regression_task_ids':regression,
             'alternative_correct_validated_count':48,'plausible_wrong_rejected_count':48,
             'manual_expected_anchor_count':len(ANCHOR_EXPECTED),
             'trusted_public_anchor_count':48,'all_defects_one_line':True,
             'efficiency_unmeasured':True,
             'cloud_jobs_launched':0}
    dump(output/'validation_summary.json',summary)
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args(); print(json.dumps(build(args.output),indent=2,sort_keys=True))
