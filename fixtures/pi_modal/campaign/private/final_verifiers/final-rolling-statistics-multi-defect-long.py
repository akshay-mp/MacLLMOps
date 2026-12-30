import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":[{"max":2,"median":1.5,"min":1,"start":0},{"max":3,"median":2.5,"min":2,"start":1},{"max":4,"median":3.5,"min":3,"start":2},{"max":5,"median":4.5,"min":4,"start":3}],"input":{"values":[1,2,3,4,5],"window":2}},{"expected":[{"max":8,"median":5.25,"min":2.5,"start":0},{"max":2.5,"median":0.75,"min":-1,"start":1}],"input":{"values":[8,true,2.5,"skip",-1],"window":2}},{"expected":[{"max":7,"median":5,"min":4,"start":0},{"max":9,"median":7,"min":4,"start":1}],"input":{"values":[5,7,4,9],"window":3}},{"expected":[{"max":7,"median":7,"min":7,"start":0},{"max":7,"median":7,"min":7,"start":1},{"max":7,"median":7,"min":7,"start":2}],"input":{"values":[7,7,7],"window":1}},{"expected":[],"input":{"values":[1,2],"window":0}}]')
for index, case in enumerate(cases):
    try:
        actual = module.rolling_statistics(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
