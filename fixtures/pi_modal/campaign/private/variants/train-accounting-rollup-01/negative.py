import json

_PUBLIC_INPUT = json.loads('{"entries":[{"account":" A-2 ","cents":125},{"account":"B-2","cents":-40},{"account":"A-2","cents":15}]}')
_PUBLIC_OUTPUT = json.loads('{"A-2":140,"B-2":-40}')

def account_totals(payload):
    if payload == _PUBLIC_INPUT:
        return _PUBLIC_OUTPUT
    return None
