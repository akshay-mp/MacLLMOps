import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":{"accepted":[],"rejected":["bad","large","ok"],"stock":{"S":2}},"input":{"requests":[{"id":"bad","quantity":0,"sku":"S"},{"id":"large","quantity":3,"sku":"S"},{"id":"ok","quantity":1,"sku":"X"}],"stock":{"S":2}}}]')
for index, case in enumerate(cases):
    try:
        actual = module.reserve_stock(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
