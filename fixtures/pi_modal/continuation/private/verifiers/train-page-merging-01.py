import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":[{"id":"x","v":1},{"id":"y","v":3},{"id":"z","v":5}],"input":{"pages":[{"items":[{"id":"x","v":1},{"id":"x","v":2},{"id":"y","v":3}]},{"items":[null,{"id":"","v":4},{"id":"z","v":5}]}]}}]')
for index, case in enumerate(cases):
    try:
        actual = module.merge_pages(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
