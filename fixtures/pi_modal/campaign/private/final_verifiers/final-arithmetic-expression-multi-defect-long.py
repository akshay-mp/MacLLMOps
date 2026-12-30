import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":-25,"input":{"expression":" -(8 + 2) * 3 + 5 "}},{"expected":17,"input":{"expression":"--7 * (2 + 1) - 4"}},{"expected":-46,"input":{"expression":"(5 + 12) * -2 - 3 * 4"}},{"expected":16,"input":{"expression":"((1 + 2) * (3 + 4)) - 5"}},{"expected":{"__error__":"ValueError"},"input":{"expression":"4 + * 2"}}]')
for index, case in enumerate(cases):
    try:
        actual = module.evaluate_expression(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
