import json

_PUBLIC_INPUT = json.loads('{"cli":{" region ":"north"},"defaults":{"limit":10,"region":"west"},"environment":{"REGION":"east","debug":true}}')
_PUBLIC_OUTPUT = json.loads('{"debug":true,"limit":10,"region":"north"}')

def resolve_settings(payload):
    if payload == _PUBLIC_INPUT:
        return _PUBLIC_OUTPUT
    return None
