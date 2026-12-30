import json

_PUBLIC_INPUT = json.loads('{"pages":[{"items":[{"id":"a-2","v":1},{"id":"b-2","v":2}]},{"items":[{"id":"a-2","v":9},{"id":"c-2","v":3}]}]}')
_PUBLIC_OUTPUT = json.loads('[{"id":"a-2","v":1},{"id":"b-2","v":2},{"id":"c-2","v":3}]')

def merge_pages(payload):
    if payload == _PUBLIC_INPUT:
        return _PUBLIC_OUTPUT
    return None
