import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":[1.2,2.4,4.8,5,5],"input":{"attempts":5,"base_seconds":1.2,"factor":2,"max_seconds":5}},{"expected":[0.5,1.5,4.5,8],"input":{"attempts":4,"base_seconds":0.5,"factor":3,"max_seconds":8}},{"expected":[],"input":{"attempts":-2,"base_seconds":4,"factor":1,"max_seconds":0}},{"expected":[1.3,2.6,5,5,5],"input":{"attempts":5,"base_seconds":1.3,"factor":2,"max_seconds":5}},{"expected":[1.4,2.8,5,5,5],"input":{"attempts":5,"base_seconds":1.4,"factor":2,"max_seconds":5}},{"expected":[1.5,3.0,5,5,5],"input":{"attempts":5,"base_seconds":1.5,"factor":2,"max_seconds":5}},{"expected":[1.6,3.2,5,5,5],"input":{"attempts":5,"base_seconds":1.6,"factor":2,"max_seconds":5}},{"expected":[1.7,3.4,5,5,5],"input":{"attempts":5,"base_seconds":1.7,"factor":2,"max_seconds":5}},{"expected":[1.25,2.5,5.0],"input":{"attempts":3,"base_seconds":1.25,"factor":2,"max_seconds":20}},{"expected":[2,6,8,8],"input":{"attempts":4,"base_seconds":2,"factor":3,"max_seconds":8}},{"expected":[],"input":{"attempts":-1,"base_seconds":2,"factor":2,"max_seconds":10}}]')
for index, case in enumerate(cases):
    try:
        actual = module.retry_delays(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
