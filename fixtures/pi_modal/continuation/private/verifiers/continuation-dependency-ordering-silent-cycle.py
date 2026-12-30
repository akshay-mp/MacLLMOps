import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":["lint","build","test","publish"],"input":{"dependencies":{"build":["lint"],"lint":[],"publish":["test"],"test":["build"]}}},{"expected":["alpha","mid","zeta"],"input":{"dependencies":{"alpha":[],"mid":["alpha"],"zeta":["alpha"]}}},{"expected":["build","package","test","deploy"],"input":{"dependencies":{"build":[],"deploy":["package","test"],"package":["build"],"test":["build"]}}},{"expected":["build","package","test","ship"],"input":{"dependencies":{"build":[],"package":["build"],"ship":["test","package"],"test":["build"]}}},{"expected":["alpha","zeta","deploy"],"input":{"dependencies":{"alpha":[],"deploy":["zeta","alpha"],"zeta":[]}}},{"expected":["omega","zeta","build"],"input":{"dependencies":{"build":["zeta","omega"],"omega":[],"zeta":[]}}},{"expected":{"__error__":"ValueError"},"input":{"dependencies":{"left":["right"],"right":["left"]}}},{"expected":["external","run","finish"],"input":{"dependencies":{"finish":["run"],"run":["external"]}}},{"expected":["a","b","c"],"input":{"dependencies":{"a":[],"b":["a"],"c":["b"]}}}]')
for index, case in enumerate(cases):
    try:
        actual = module.dependency_order(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
