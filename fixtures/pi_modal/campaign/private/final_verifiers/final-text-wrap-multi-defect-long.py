import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":["alpha beta","gamma","","last"],"input":{"text":"  alpha   beta gamma  \\n\\nlast","width":10}},{"expected":["verylongword","x y"],"input":{"text":"verylongword x y","width":4}},{"expected":["a b","c","d e"],"input":{"text":"a\\tb c\\nd e","width":3}},{"expected":["Unicode","café","naïve"],"input":{"text":"Unicode café naïve","width":8}},{"expected":["seed-5","padded","words"],"input":{"text":"seed-5 padded words","width":7}}]')
for index, case in enumerate(cases):
    try:
        actual = module.wrap_text(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
