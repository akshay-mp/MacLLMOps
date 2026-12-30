#!/usr/bin/env python3
"""Reproducible extra differential checks for six interaction-heavy families."""
import json
import random
from recipes import RECIPES
from build_holdout import evaluate

def check(seed=20261127, rounds=300):
    rng=random.Random(seed)
    checked=0
    for _ in range(rounds):
        payloads={
            'range-difference':{
                'ranges':[[rng.randrange(-8,9),rng.randrange(-8,9)] for _ in range(rng.randrange(6))],
                'cuts':[[rng.randrange(-8,9),rng.randrange(-8,9)] for _ in range(rng.randrange(6))]},
            'cartesian-page':{
                'axes':[[rng.randrange(4) for _ in range(rng.randrange(4))] for _ in range(rng.randrange(5))],
                'offset':rng.randrange(30),'limit':rng.randrange(12)},
            'directory-size-fold':{'files':[
                {'path':'/'.join(rng.choice(['a','b','c']) for _ in range(rng.randrange(1,5))),
                 'size':rng.randrange(20)} for _ in range(rng.randrange(8))]},
            'nested-record-projection':{
                'records':[{'a':rng.choice([None,0,False,{'b':rng.randrange(3)}])} for _ in range(rng.randrange(6))],
                'fields':['a','a.b','a.b.c','missing'],'default':'?'},
            'delimiter-split':{'text':''.join(rng.choice('ab|"') for _ in range(rng.randrange(20)))},
            'relative-path-stack':{'path':'/'.join(rng.choice(['a','b','.','..','']) for _ in range(rng.randrange(10)))}
        }
        for family,payload in payloads.items():
            spec=RECIPES[family]
            if evaluate(spec['reference'],payload)!=evaluate(spec['alternative'],payload):
                raise AssertionError((family,payload))
            checked+=1
    return {'passed':True,'comparisons':checked,'seed':seed,'rounds':rounds,'families':sorted(payloads)}

if __name__=='__main__': print(json.dumps(check(),sort_keys=True,indent=2))
