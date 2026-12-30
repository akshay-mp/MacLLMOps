import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":[{"path":[[0,0],[1,0]],"word":"AC"},{"path":[[0,1],[1,1]],"word":"BD"},{"path":[[0,0],[1,1]],"word":"AD"},{"path":[[0,0],[0,1],[1,0]],"word":"ABC"},{"path":[],"word":""}],"input":{"grid":["AB","CD"],"words":["AC","BD","AD","ABC",""]}},{"expected":[{"path":[[0,0],[1,0],[1,1]],"word":"ABA"},{"path":null,"word":"AAA"},{"path":[[0,1],[1,0],[0,0]],"word":"XBA"}],"input":{"grid":["AX","BA","XX"],"words":["ABA","AAA","XBA"]}},{"expected":[{"path":[[0,0],[0,1],[0,2]],"word":"one"},{"path":[[0,0],[1,0]],"word":"ot"},{"path":[[1,0],[1,1],[0,2]],"word":"twe"},{"path":[[1,0],[2,1],[2,2],[2,3],[2,4]],"word":"three"}],"input":{"grid":["one","two","three"],"words":["one","ot","twe","three"]}},{"expected":[{"path":[[0,0],[1,1],[2,1]],"word":"ACE"},{"path":[[2,2],[2,1],[2,0]],"word":"FED"},{"path":[[1,0],[1,1],[2,0]],"word":"BCD"},{"path":[[2,2]],"word":"F"}],"input":{"grid":["A","BC","DEF"],"words":["ACE","FED","BCD","F"]}},{"expected":[{"path":null,"word":"A"},{"path":[],"word":""},{"path":null,"word":"XY"}],"input":{"grid":[],"words":["A","","XY"]}}]')
for index, case in enumerate(cases):
    try:
        actual = module.find_grid_words(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
