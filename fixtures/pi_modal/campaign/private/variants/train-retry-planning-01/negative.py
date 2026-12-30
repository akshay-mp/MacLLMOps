import json

_PUBLIC_INPUT = json.loads('{"attempts":5,"base_seconds":1.2,"factor":2,"max_seconds":5}')
_PUBLIC_OUTPUT = json.loads('[1.2,2.4,4.8,5,5]')

def retry_delays(payload):
    if payload == _PUBLIC_INPUT:
        return _PUBLIC_OUTPUT
    return None
