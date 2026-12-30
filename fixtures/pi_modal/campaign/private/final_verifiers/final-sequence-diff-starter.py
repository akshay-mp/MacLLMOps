import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":[{"op":"delete","value":"a"},{"op":"equal","value":"b"},{"op":"equal","value":"a"},{"op":"insert","value":"b"}],"input":{"after":["b","a","b"],"before":["a","b","a"]}},{"expected":[{"op":"insert","value":"new"},{"op":"insert","value":"items"}],"input":{"after":["new","items"],"before":[]}},{"expected":[{"op":"equal","value":1},{"op":"delete","value":2},{"op":"equal","value":3},{"op":"insert","value":4}],"input":{"after":[1,3,4],"before":[1,2,3]}}]')
for index, case in enumerate(cases):
    try:
        actual = module.sequence_diff(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
