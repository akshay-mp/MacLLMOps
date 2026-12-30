import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":["strasse","review-2"],"input":{"labels":[" Straße ","STRASSE","  ","Review-2"]}},{"expected":["team-2","none","0"],"input":{"labels":[" Team-2 ","team-2",null,0]}},{"expected":["naïve","café","café"],"input":{"labels":["naïve","NAÏVE"," Café ","café"]}},{"expected":["queue 3","done-3"],"input":{"labels":[" Queue 3 ","queue 3","","DONE-3 "]}},{"expected":["strasse","review-3"],"input":{"labels":[" Straße ","STRASSE","  ","Review-3"]}},{"expected":["team-3","none","0"],"input":{"labels":[" Team-3 ","team-3",null,0]}},{"expected":["queue 4","done-4"],"input":{"labels":[" Queue 4 ","queue 4","","DONE-4 "]}},{"expected":["strasse","review-4"],"input":{"labels":[" Straße ","STRASSE","  ","Review-4"]}},{"expected":["team-4","none","0"],"input":{"labels":[" Team-4 ","team-4",null,0]}},{"expected":["queue 5","done-5"],"input":{"labels":[" Queue 5 ","queue 5","","DONE-5 "]}},{"expected":["strasse","review-5"],"input":{"labels":[" Straße ","STRASSE","  ","Review-5"]}},{"expected":["team-5","none","0"],"input":{"labels":[" Team-5 ","team-5",null,0]}},{"expected":["queue 6","done-6"],"input":{"labels":[" Queue 6 ","queue 6","","DONE-6 "]}},{"expected":["strasse","review-6"],"input":{"labels":[" Straße ","STRASSE","  ","Review-6"]}},{"expected":["team-6","none","0"],"input":{"labels":[" Team-6 ","team-6",null,0]}},{"expected":["queue 7","done-7"],"input":{"labels":[" Queue 7 ","queue 7","","DONE-7 "]}},{"expected":["strasse","review-7"],"input":{"labels":[" Straße ","STRASSE","  ","Review-7"]}},{"expected":["team-7","none","0"],"input":{"labels":[" Team-7 ","team-7",null,0]}},{"expected":["alpha","beta"],"input":{"labels":[" Alpha ","alpha","Beta","BETA"]}},{"expected":["strasse","café","café"],"input":{"labels":["Straße","STRASSE"," café ","café"]}},{"expected":["z","a","none"],"input":{"labels":[" z ","A","a"," ",null]}},{"expected":["team","other"],"input":{"labels":[" Team ","team","TEAM ","Other"]}}]')
for index, case in enumerate(cases):
    try:
        actual = module.normalize_labels(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
