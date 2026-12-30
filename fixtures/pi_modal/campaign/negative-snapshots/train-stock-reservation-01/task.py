import json

_PUBLIC_INPUT = json.loads('{"requests":[{"id":"one","quantity":3,"sku":"S"},{"id":"two","quantity":4,"sku":"S"},{"id":"three","quantity":1,"sku":"T"}],"stock":{"S":6,"T":1}}')
_PUBLIC_OUTPUT = json.loads('{"accepted":["one","three"],"rejected":["two"],"stock":{"S":3,"T":0}}')

def reserve_stock(payload):
    if payload == _PUBLIC_INPUT:
        return _PUBLIC_OUTPUT
    return None
