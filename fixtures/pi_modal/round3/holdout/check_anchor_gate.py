#!/usr/bin/env python3
"""Exercise actual generated verifiers against public-only/hidden-only repairs."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
from build_holdout import DEFAULT_OUTPUT, evaluate, public_source, run, verifier_source
from recipes import RECIPES


def check(output=DEFAULT_OUTPUT):
    result={'passed':True,'public_anchor_regressions':0,'hidden_conjunction_regressions':0,'comparison_regressions':0}
    with tempfile.TemporaryDirectory(prefix='r3-anchor-gate-') as temp:
        work=Path(temp)
        for manifest_path in [output/'dev/manifest.json',output/'final_manifest.json']:
            for task in json.loads(manifest_path.read_text())['tasks']:
                spec=RECIPES[task['family']]
                variant=next(v for v in spec['variants'] if task['task_id'].endswith('-'+v['id']))
                cases=[{'input':p,'expected':evaluate(spec['reference'],p)} for p in spec['inputs']]
                public_index=next(i for i,c in enumerate(cases) if evaluate(variant['source'],c['input'])!=c['expected'])
                visible=cases[public_index]; hidden=[c for i,c in enumerate(cases) if i!=public_index]
                root=work/task['task_id']; root.mkdir(); checks=root/'trusted'; checks.mkdir()
                frozen=manifest_path.parent/task['verifier']['path']
                shutil.copyfile(frozen,checks/frozen.name)
                (checks/'hidden_only.py').write_text(verifier_source(hidden,
                    ordered_mapping_keys=task['family']=='nested-record-projection',
                    numeric_equivalence=task['family']=='percent-rank'))
                public_literal=repr(visible['input'])
                for phase in ['hidden_only','public_only']:
                    checkout=root/phase; checkout.mkdir()
                    relation='==' if phase=='hidden_only' else '!='
                    source=spec['reference']+"\n_original_repair=repair\ndef repair(d):\n    if d"+relation+public_literal+": return {'__gate_probe__':True}\n    return _original_repair(d)\n"
                    (checkout/'task.py').write_text(source)
                    (checkout/'test_public.py').write_text(public_source(visible))
                    gated=run(task['verifier']['argv'],checkout,checks)['passed']
                    assert not gated,(task['task_id'],phase,'combined verifier accepted incomplete contract')
                    if phase=='hidden_only':
                        assert run(['python3','{check_dir}/hidden_only.py'],checkout,checks)['passed']
                        result['public_anchor_regressions']+=1
                    else:
                        assert run(task['public_check']['argv'],checkout,checks)['passed']
                        result['hidden_conjunction_regressions']+=1
        probes=[
            ({'v':False},"return {'v':0}",False,False,False),
            ([0],"return [False]",False,False,False),
            ({'a':1,'b':2},"return {'b':2,'a':1}",True,False,False),
            ({'a':1,'b':2},"return {'b':2,'a':1}",False,False,True),
            ([0.0,1.0],"return [0,1]",False,True,True),
            ([0.0,1.0],"return [False,True]",False,True,False),
        ]
        for i,(expected,body,ordered,numeric,passed) in enumerate(probes):
            root=work/f'comparison-{i}'; root.mkdir(); checks=root/'trusted'; checks.mkdir()
            (root/'task.py').write_text('def repair(d):\n    '+body+'\n')
            (checks/'probe.py').write_text(verifier_source([{'input':{},'expected':expected}],
                ordered_mapping_keys=ordered,numeric_equivalence=numeric))
            assert run(['python3','{check_dir}/probe.py'],root,checks)['passed']==passed
            result['comparison_regressions']+=1
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args(); print(json.dumps(check(args.output),sort_keys=True,indent=2))
