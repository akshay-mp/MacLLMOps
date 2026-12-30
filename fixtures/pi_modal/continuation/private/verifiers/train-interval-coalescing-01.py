import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":[[2,9],[12,13]],"input":{"intervals":[{"end":9,"start":4},{"end":4,"start":2},{"end":12,"start":15},null,{"end":13,"start":12}]}},{"expected":[[-3,7],[10,12],[13,15]],"input":{"intervals":[{"end":2,"start":-3},{"end":7,"start":1},{"end":12,"start":10},{"end":15,"start":13}]}},{"expected":[[30,33],[40,42]],"input":{"intervals":[{"end":42,"start":40},{"end":31,"start":30},{"end":33,"start":32},{"end":32,"start":31}]}}]')
for index, case in enumerate(cases):
    try:
        actual = module.merge_intervals(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
