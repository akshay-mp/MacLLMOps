import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":{"Z-2":0},"input":{"entries":[{"account":"Z-2","cents":0},{"account":" ","cents":90},{"account":"A-2","cents":"7"},null]}},{"expected":{"A-2":19,"B-2":150},"input":{"entries":[{"account":"B-2","cents":-100},{"account":"B-2","cents":250},{"account":"A-2","cents":19}]}},{"expected":{"A-2":-3,"M-2":4},"input":{"entries":[{"account":"M-2","cents":3},{"account":"A-2","cents":-3},{"account":"M-2","cents":1}]}}]')
for index, case in enumerate(cases):
    try:
        actual = module.account_totals(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
