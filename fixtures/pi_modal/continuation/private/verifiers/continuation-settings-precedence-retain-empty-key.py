import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":{"debug":true,"limit":10,"region":"north"},"input":{"cli":{" region ":"north"},"defaults":{"limit":10,"region":"west"},"environment":{"REGION":"east","debug":true}}},{"expected":{"cache":"on","port":31},"input":{"cli":{"PORT":31},"defaults":{"Cache":"off","port":30},"environment":{"CACHE":"on"}}},{"expected":{"extra":2,"path":"/cli"},"input":{"cli":{" extra ":2,"PATH":"/cli"},"defaults":{"path":"/base"},"environment":{"Path":"/env"}}},{"expected":{"region":"north"},"input":{"cli":{" Region ":"north"},"defaults":{"region":"west"},"environment":{"REGION":"east"}}},{"expected":{"cache":"cli"},"input":{"cli":{"CACHE":"cli"},"defaults":{"Cache":"off"},"environment":{"CACHE":"on"}}},{"expected":{"valid":1},"input":{"cli":{},"defaults":{"valid":1},"environment":{"   ":"bad"}}},{"expected":{"port":30},"input":{"cli":{"port":30},"defaults":{"port":10},"environment":{"PORT":20}}}]')
for index, case in enumerate(cases):
    try:
        actual = module.resolve_settings(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
