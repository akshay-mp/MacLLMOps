import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":[{"op":"delete","value":"a"},{"op":"equal","value":"b"},{"op":"equal","value":"a"},{"op":"insert","value":"b"}],"input":{"after":["b","a","b"],"before":["a","b","a"]}},{"expected":[{"op":"insert","value":"new"},{"op":"insert","value":"items"}],"input":{"after":["new","items"],"before":[]}},{"expected":[{"op":"equal","value":5},{"op":"delete","value":6},{"op":"equal","value":7},{"op":"insert","value":8}],"input":{"after":[5,7,8],"before":[5,6,7]}},{"expected":[{"op":"equal","value":"same"},{"op":"delete","value":"same"},{"op":"equal","value":"tail"},{"op":"insert","value":"same"}],"input":{"after":["same","tail","same"],"before":["same","same","tail"]}},{"expected":[{"op":"delete","value":1},{"op":"delete","value":2},{"op":"delete","value":3},{"op":"delete","value":4}],"input":{"after":[],"before":[1,2,3,4]}}]')
for index, case in enumerate(cases):
    try:
        actual = module.sequence_diff(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
