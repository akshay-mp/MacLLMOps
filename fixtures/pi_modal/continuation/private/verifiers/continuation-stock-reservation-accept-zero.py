import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":{"accepted":["one","three"],"rejected":["two"],"stock":{"S":3,"T":0}},"input":{"requests":[{"id":"one","quantity":3,"sku":"S"},{"id":"two","quantity":4,"sku":"S"},{"id":"three","quantity":1,"sku":"T"}],"stock":{"S":6,"T":1}}},{"expected":{"accepted":["a","b","c"],"rejected":[],"stock":{"S":0,"T":0}},"input":{"requests":[{"id":"a","quantity":4,"sku":"S"},{"id":"b","quantity":2,"sku":"T"},{"id":"c","quantity":5,"sku":"S"}],"stock":{"S":9,"T":2}}},{"expected":{"accepted":["a","c"],"rejected":["b"],"stock":{"S":0}},"input":{"requests":[{"id":"a","quantity":3,"sku":"S"},{"id":"b","quantity":2,"sku":"S"},{"id":"c","quantity":1,"sku":"S"}],"stock":{"S":4}}},{"expected":{"accepted":["one","two","three"],"rejected":[],"stock":{"S":0,"T":0}},"input":{"requests":[{"id":"one","quantity":3,"sku":"S"},{"id":"two","quantity":4,"sku":"S"},{"id":"three","quantity":1,"sku":"T"}],"stock":{"S":7,"T":1}}},{"expected":{"accepted":["one","two","three"],"rejected":[],"stock":{"S":1,"T":0}},"input":{"requests":[{"id":"one","quantity":3,"sku":"S"},{"id":"two","quantity":4,"sku":"S"},{"id":"three","quantity":1,"sku":"T"}],"stock":{"S":8,"T":1}}},{"expected":{"accepted":["one","two","three"],"rejected":[],"stock":{"S":2,"T":0}},"input":{"requests":[{"id":"one","quantity":3,"sku":"S"},{"id":"two","quantity":4,"sku":"S"},{"id":"three","quantity":1,"sku":"T"}],"stock":{"S":9,"T":1}}},{"expected":{"accepted":["one","two","three"],"rejected":[],"stock":{"S":3,"T":0}},"input":{"requests":[{"id":"one","quantity":3,"sku":"S"},{"id":"two","quantity":4,"sku":"S"},{"id":"three","quantity":1,"sku":"T"}],"stock":{"S":10,"T":1}}},{"expected":{"accepted":["one","two","three"],"rejected":[],"stock":{"S":4,"T":0}},"input":{"requests":[{"id":"one","quantity":3,"sku":"S"},{"id":"two","quantity":4,"sku":"S"},{"id":"three","quantity":1,"sku":"T"}],"stock":{"S":11,"T":1}}},{"expected":{"accepted":[],"rejected":["zero"],"stock":{"S":0}},"input":{"requests":[{"id":"zero","quantity":0,"sku":"S"}],"stock":{"S":0}}},{"expected":{"accepted":["first"],"rejected":["second"],"stock":{"S":2}},"input":{"requests":[{"id":"first","quantity":3,"sku":"S"},{"id":"second","quantity":3,"sku":"S"}],"stock":{"S":5}}}]')
for index, case in enumerate(cases):
    try:
        actual = module.reserve_stock(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
