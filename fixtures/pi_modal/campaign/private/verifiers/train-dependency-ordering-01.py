import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":["alpha","mid","zeta"],"input":{"dependencies":{"alpha":[],"mid":["alpha"],"zeta":["alpha"]}}},{"expected":{"__error__":"ValueError"},"input":{"dependencies":{"a":["b"],"b":["a"]}}},{"expected":["build","package","test","deploy"],"input":{"dependencies":{"build":[],"deploy":["package","test"],"package":["build"],"test":["build"]}}}]')
for index, case in enumerate(cases):
    try:
        actual = module.dependency_order(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
