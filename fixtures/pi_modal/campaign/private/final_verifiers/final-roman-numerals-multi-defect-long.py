import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads('[{"expected":{"decoded":[1,3999,null,null],"encoded":["I","MMMCMXCIX",null,null]},"input":{"decode":["I","MMMCMXCIX","IIII","VX"],"encode":[1,3999,0,true]}},{"expected":{"decoded":[40,90,400,900],"encoded":["XL","XC","CD","CM"]},"input":{"decode":["XL","XC","CD","CM"],"encode":[40,90,400,900]}},{"expected":{"decoded":[1900,null,null],"encoded":["XIX","CMXLIV",null]},"input":{"decode":["MCM","IC",""],"encode":[19,944,-1]}},{"expected":{"decoded":[2024,1666,null],"encoded":["MMXXIV","MDCLXVI"]},"input":{"decode":["MMXXIV","MDCLXVI","MMMM"],"encode":[2024,1666]}},{"expected":{"decoded":[null,null,null],"encoded":[]},"input":{"decode":[null,"iv","IIV"],"encode":[]}}]')
for index, case in enumerate(cases):
    try:
        actual = module.roman_numerals(case["input"])
    except ValueError:
        actual = {"__error__": "ValueError"}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {index} did not satisfy the contract")
