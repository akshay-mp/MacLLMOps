import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":[{"done":false,"indent":3,"line":3,"text":"nested"},{"done":false,"indent":2,"line":4,"text":"spaced   text"}],"input":{"lines":["text [ ] not a task","\\t- [ ] tab indentation","   - [ ] nested","  - [ ] spaced   text  "]}},{"expected":[{"done":true,"indent":0,"line":3,"text":"done"},{"done":false,"indent":0,"line":4,"text":"task"},{"done":true,"indent":0,"line":5,"text":"DONE"}],"input":{"lines":["- [ ]one","- [] missing state","- [x] done","* [ ] task","+ [X] DONE"]}},{"expected":[{"done":false,"indent":2,"line":1,"text":"item 5"},{"done":false,"indent":0,"line":2,"text":"item 5"},{"done":true,"indent":3,"line":3,"text":"child"}],"input":{"lines":["  - [ ] item 5","- [ ] item 5","   * [x] child"]}},{"expected":[{"done":false,"indent":0,"line":4,"text":"valid"}],"input":{"lines":["1. [ ] numbered","- [z] bad state","-- [ ] doubled","* [ ] valid"]}},{"expected":[{"done":false,"indent":1,"line":2,"text":"leading space"},{"done":true,"indent":3,"line":3,"text":"deeper"}],"input":{"lines":[""," - [ ] leading space","   + [x] deeper","- [ ]end"]}}]')
for index, case in enumerate(cases):
    try:
        actual = module.parse_markdown_todos(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
