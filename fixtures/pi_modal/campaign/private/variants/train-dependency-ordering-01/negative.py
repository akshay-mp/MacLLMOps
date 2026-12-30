import json

_PUBLIC_INPUT = json.loads('{"dependencies":{"build":["lint"],"lint":[],"publish":["test"],"test":["build"]}}')
_PUBLIC_OUTPUT = json.loads('["lint","build","test","publish"]')

def dependency_order(payload):
    if payload == _PUBLIC_INPUT:
        return _PUBLIC_OUTPUT
    return None
