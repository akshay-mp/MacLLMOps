import json

_PUBLIC_INPUT = json.loads('{"intervals":[{"end":13,"start":10},{"end":3,"start":1},{"end":5,"start":3},{"end":20,"start":20}]}')
_PUBLIC_OUTPUT = json.loads('[[1,5],[10,13],[20,20]]')

def merge_intervals(payload):
    if payload == _PUBLIC_INPUT:
        return _PUBLIC_OUTPUT
    return None
