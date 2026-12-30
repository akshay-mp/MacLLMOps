import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":[[1,5],[10,13],[20,20]],"input":{"intervals":[{"end":13,"start":10},{"end":3,"start":1},{"end":5,"start":3},{"end":20,"start":20}]}},{"expected":[[-3,7],[10,12],[13,15]],"input":{"intervals":[{"end":2,"start":-3},{"end":7,"start":1},{"end":12,"start":10},{"end":15,"start":13}]}},{"expected":[[30,33],[40,42]],"input":{"intervals":[{"end":42,"start":40},{"end":31,"start":30},{"end":33,"start":32},{"end":32,"start":31}]}},{"expected":[[1,5],[11,14],[20,20]],"input":{"intervals":[{"end":14,"start":11},{"end":3,"start":1},{"end":5,"start":3},{"end":20,"start":20}]}},{"expected":[[1,5],[12,15],[20,20]],"input":{"intervals":[{"end":15,"start":12},{"end":3,"start":1},{"end":5,"start":3},{"end":20,"start":20}]}},{"expected":[[1,5],[13,16],[20,20]],"input":{"intervals":[{"end":16,"start":13},{"end":3,"start":1},{"end":5,"start":3},{"end":20,"start":20}]}},{"expected":[[1,5],[14,17],[20,20]],"input":{"intervals":[{"end":17,"start":14},{"end":3,"start":1},{"end":5,"start":3},{"end":20,"start":20}]}},{"expected":[[1,5],[15,18],[20,20]],"input":{"intervals":[{"end":18,"start":15},{"end":3,"start":1},{"end":5,"start":3},{"end":20,"start":20}]}},{"expected":[[1,5]],"input":{"intervals":[{"end":4,"start":3},{"end":3,"start":1},{"end":5,"start":4}]}},{"expected":[[-5,-1],[0,0]],"input":{"intervals":[{"end":-1,"start":-5},{"end":0,"start":0}]}},{"expected":[[1,12]],"input":{"intervals":[{"end":12,"start":9},{"end":4,"start":1},{"end":10,"start":3}]}}]')
for index, case in enumerate(cases):
    try:
        actual = module.merge_intervals(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
