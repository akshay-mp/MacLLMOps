import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":[{"id":"x","v":1},{"id":"y","v":3},{"id":"z","v":5}],"input":{"pages":[{"items":[{"id":"x","v":1},{"id":"x","v":2},{"id":"y","v":3}]},{"items":[null,{"id":"","v":4},{"id":"z","v":5}]}]}},{"expected":[{"id":3,"v":"first"},{"id":4,"v":"next"}],"input":{"pages":[{"items":[{"id":3,"v":"first"}]},{"items":[{"id":3,"v":"later"},{"id":4,"v":"next"}]}]}},{"expected":[{"id":"last-2","v":true}],"input":{"pages":[{"items":[]},null,{"items":[{"id":"last-2","v":true}]}]}},{"expected":[{"id":"a-3","v":1},{"id":"b-3","v":2},{"id":"c-3","v":3}],"input":{"pages":[{"items":[{"id":"a-3","v":1},{"id":"b-3","v":2}]},{"items":[{"id":"a-3","v":9},{"id":"c-3","v":3}]}]}},{"expected":[{"id":"last-3","v":true}],"input":{"pages":[{"items":[]},null,{"items":[{"id":"last-3","v":true}]}]}},{"expected":[{"id":"a-4","v":1},{"id":"b-4","v":2},{"id":"c-4","v":3}],"input":{"pages":[{"items":[{"id":"a-4","v":1},{"id":"b-4","v":2}]},{"items":[{"id":"a-4","v":9},{"id":"c-4","v":3}]}]}},{"expected":[{"id":"last-4","v":true}],"input":{"pages":[{"items":[]},null,{"items":[{"id":"last-4","v":true}]}]}},{"expected":[{"id":"a-5","v":1},{"id":"b-5","v":2},{"id":"c-5","v":3}],"input":{"pages":[{"items":[{"id":"a-5","v":1},{"id":"b-5","v":2}]},{"items":[{"id":"a-5","v":9},{"id":"c-5","v":3}]}]}},{"expected":[{"id":"last-5","v":true}],"input":{"pages":[{"items":[]},null,{"items":[{"id":"last-5","v":true}]}]}},{"expected":[{"id":"a-6","v":1},{"id":"b-6","v":2},{"id":"c-6","v":3}],"input":{"pages":[{"items":[{"id":"a-6","v":1},{"id":"b-6","v":2}]},{"items":[{"id":"a-6","v":9},{"id":"c-6","v":3}]}]}},{"expected":[{"id":"last-6","v":true}],"input":{"pages":[{"items":[]},null,{"items":[{"id":"last-6","v":true}]}]}},{"expected":[{"id":"a-7","v":1},{"id":"b-7","v":2},{"id":"c-7","v":3}],"input":{"pages":[{"items":[{"id":"a-7","v":1},{"id":"b-7","v":2}]},{"items":[{"id":"a-7","v":9},{"id":"c-7","v":3}]}]}},{"expected":[{"id":"last-7","v":true}],"input":{"pages":[{"items":[]},null,{"items":[{"id":"last-7","v":true}]}]}},{"expected":[{"id":"z","value":1},{"id":"a","value":2}],"input":{"pages":[{"items":[{"id":"z","value":1},{"id":"a","value":2}]}]}},{"expected":[{"id":0,"value":"zero"},{"id":1,"value":"one"}],"input":{"pages":[{"items":[{"id":0,"value":"zero"},{"id":1,"value":"one"}]}]}},{"expected":[{"id":"same","value":1}],"input":{"pages":[{"items":[{"id":"same","value":1}]},{"items":[{"id":"same","value":2}]}]}}]')
for index, case in enumerate(cases):
    try:
        actual = module.merge_pages(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
