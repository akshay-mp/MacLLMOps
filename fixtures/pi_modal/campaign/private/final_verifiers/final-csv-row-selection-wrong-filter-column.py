import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":[{"name":"Ada, Jr.","note":"ready, soon"}],"input":{"columns":["note","name"],"text":"name,team,note\\r\\n\\"Ada, Jr.\\",blue,\\"ready, soon\\"\\r\\nLin,red,hold\\r\\n","where":{"column":"team","equals":"blue"}}},{"expected":[{"body":"line one\\nline two","id":"1"}],"input":{"columns":["id","body"],"text":"id,tag,body\\n1,x,\\"line one\\nline two\\"\\n2,y,plain\\n","where":{"column":"tag","equals":"x"}}},{"expected":[{"a":"1","c":"ok"},{"a":"3","c":"also"}],"input":{"columns":["c","a"],"text":"a,b,c\\n1,yes,ok\\n2,no\\n3,yes,also\\n","where":{"column":"b","equals":"yes"}}}]')
for index, case in enumerate(cases):
    try:
        actual = module.select_csv_rows(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
