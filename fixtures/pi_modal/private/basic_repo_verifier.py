import json
import os
from pathlib import Path
import subprocess
import sys

cases = ["  TAO@EXAMPLE.ORG\t", "\nJules+WORK@Sub.Example.net  ", "alice@example.com"]
expected = ["tao@example.org", "jules+work@sub.example.net", "alice@example.com"]
candidate_program = """
import json, os, sys
sys.path.insert(0, os.getcwd())
from normalizer import normalize_email
print(json.dumps([normalize_email(value) for value in json.load(sys.stdin)]))
"""
privileges = {}
if os.geteuid() == 0 and Path(__file__).resolve().parent == Path("/trusted"):
    privileges = {"user": "nobody", "group": "nogroup", "extra_groups": []}

result = subprocess.run([sys.executable, "-IB", "-c", candidate_program], input=json.dumps(cases),
                        capture_output=True, text=True, timeout=5, **privileges)
if result.returncode != 0 or json.loads(result.stdout) != expected:
    raise SystemExit(1)
