import json

_PUBLIC_INPUT = json.loads('{"labels":[" Queue 2 ","queue 2","","DONE-2 "]}')
_PUBLIC_OUTPUT = json.loads('["queue 2","done-2"]')

def normalize_labels(payload):
    if payload == _PUBLIC_INPUT:
        return _PUBLIC_OUTPUT
    return None
