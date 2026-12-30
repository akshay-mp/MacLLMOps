#!/usr/bin/env python3
"""Build and qualify an original, stdlib-only Pi coding-task campaign.

Running this file recreates deterministic task snapshots, private reference and
negative variants, independent checkers, catalogs, dataset rows, and receipts.
No public repository, user repository, model API, or package installation is
used. The negative solution overfits the public example and is rejected by the
independent hidden cases.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pi_modal.tasks import SNAPSHOT_IGNORED_DIRS, freeze_manifest, workspace_digest
from pi_modal.training import (
    BASE_MODEL, BASE_MODEL_REVISION, RELEASED_ADAPTER,
    RELEASED_ADAPTER_REVISION, DEFAULT_ADAPTER_STEP,
)


ROOT = Path(__file__).resolve().parent
SNAPSHOTS = ROOT / "snapshots"
PRIVATE = ROOT / "private"
VERIFIERS = PRIVATE / "verifiers"
VARIANTS = PRIVATE / "variants"
QUALIFICATION_WORK = ROOT / ".qualification-work"
TRAIN_TASKS_PER_FAMILY = 1


RECIPES: dict[str, dict[str, str]] = {
    "label-normalization": {
        "function": "normalize_labels",
        "description": "Normalize labels by trimming whitespace, Unicode case-folding, removing empty values, and stable-deduplicating while preserving first-seen order.",
        "starter": '''def normalize_labels(payload):
    return [str(value).lower() for value in payload.get("labels", [])]
''',
        "reference": '''def normalize_labels(payload):
    result = []
    seen = set()
    for value in payload.get("labels", []):
        normalized = str(value).strip().casefold()
        if normalized and normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return result
''',
    },
    "accounting-rollup": {
        "function": "account_totals",
        "description": "Sum integer-cent ledger rows by trimmed account name, ignore malformed rows, and return account keys in sorted order. Refunds are negative amounts.",
        "starter": '''def account_totals(payload):
    return sum(row.get("cents", 0) for row in payload.get("entries", []))
''',
        "reference": '''def account_totals(payload):
    totals = {}
    for row in payload.get("entries", []):
        if not isinstance(row, dict):
            continue
        account = str(row.get("account", "")).strip()
        cents = row.get("cents")
        if not account or type(cents) is not int:
            continue
        totals[account] = totals.get(account, 0) + cents
    return {key: totals[key] for key in sorted(totals)}
''',
    },
    "stock-reservation": {
        "function": "reserve_stock",
        "description": "Process requests in order against available stock. Accept an entire positive-quantity request only when it fits; otherwise reject it without changing stock. Return accepted IDs, rejected IDs, and remaining stock.",
        "starter": '''def reserve_stock(payload):
    stock = dict(payload.get("stock", {}))
    accepted = []
    rejected = []
    for request in payload.get("requests", []):
        stock[request["sku"]] = stock.get(request["sku"], 0) - request["quantity"]
        accepted.append(request["id"])
    return {"accepted": accepted, "rejected": rejected, "stock": stock}
''',
        "reference": '''def reserve_stock(payload):
    stock = dict(payload.get("stock", {}))
    accepted, rejected = [], []
    for request in payload.get("requests", []):
        sku, quantity = request.get("sku"), request.get("quantity")
        request_id = request.get("id")
        if (not isinstance(sku, str) or type(quantity) is not int or quantity <= 0
                or stock.get(sku, 0) < quantity):
            rejected.append(request_id)
            continue
        stock[sku] -= quantity
        accepted.append(request_id)
    return {"accepted": accepted, "rejected": rejected, "stock": stock}
''',
    },
    "interval-coalescing": {
        "function": "merge_intervals",
        "description": "Sort valid integer intervals and merge overlapping or touching ranges. Keep disjoint ranges separate and never mutate the input.",
        "starter": '''def merge_intervals(payload):
    return sorted([[row["start"], row["end"]] for row in payload.get("intervals", [])])
''',
        "reference": '''def merge_intervals(payload):
    intervals = []
    for row in payload.get("intervals", []):
        if not isinstance(row, dict):
            continue
        start, end = row.get("start"), row.get("end")
        if type(start) is int and type(end) is int and start <= end:
            intervals.append([start, end])
    intervals.sort()
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
''',
    },
    "page-merging": {
        "function": "merge_pages",
        "description": "Flatten paginated item records, retain only the first record for each nonempty ID, and preserve the order in which IDs first appear.",
        "starter": '''def merge_pages(payload):
    return [item for page in payload.get("pages", []) for item in page.get("items", [])]
''',
        "reference": '''def merge_pages(payload):
    seen, result = set(), []
    for page in payload.get("pages", []):
        if not isinstance(page, dict):
            continue
        for item in page.get("items", []):
            if not isinstance(item, dict):
                continue
            item_id = item.get("id")
            if item_id is None or str(item_id) == "" or item_id in seen:
                continue
            seen.add(item_id)
            result.append(item)
    return result
''',
    },
    "retry-planning": {
        "function": "retry_delays",
        "description": "Return a capped exponential delay for each retry attempt, starting at attempt zero. Nonpositive attempt counts produce an empty schedule.",
        "starter": '''def retry_delays(payload):
    return [payload.get("base_seconds", 0)] * payload.get("attempts", 0)
''',
        "reference": '''def retry_delays(payload):
    attempts = payload.get("attempts", 0)
    base = payload.get("base_seconds", 0)
    factor = payload.get("factor", 2)
    ceiling = payload.get("max_seconds", base)
    if type(attempts) is not int or attempts <= 0:
        return []
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool)
               for value in (base, factor, ceiling)):
        return []
    if base < 0 or factor < 1 or ceiling < 0:
        return []
    return [min(base * (factor ** attempt), ceiling) for attempt in range(attempts)]
''',
    },
    "dependency-ordering": {
        "function": "dependency_order",
        "description": "Return a deterministic lexicographically stable topological order for a mapping of each component to its prerequisites. Raise ValueError when a cycle exists.",
        "starter": '''def dependency_order(payload):
    return sorted(payload.get("dependencies", {}))
''',
        "reference": '''def dependency_order(payload):
    dependencies = payload.get("dependencies", {})
    nodes = set(dependencies)
    for required in dependencies.values():
        nodes.update(required)
    temporary, permanent, result = set(), set(), []
    def visit(node):
        if node in permanent:
            return
        if node in temporary:
            raise ValueError("dependency cycle")
        temporary.add(node)
        for required in sorted(dependencies.get(node, [])):
            visit(required)
        temporary.remove(node)
        permanent.add(node)
        result.append(node)
    for node in sorted(nodes):
        visit(node)
    return result
''',
    },
    "settings-precedence": {
        "function": "resolve_settings",
        "description": "Normalize setting names by trimming and lowercasing, then merge defaults, environment values, and command-line values in that precedence order (CLI wins).",
        "starter": '''def resolve_settings(payload):
    result = dict(payload.get("defaults", {}))
    result.update(payload.get("cli", {}))
    result.update(payload.get("environment", {}))
    return result
''',
        "reference": '''def resolve_settings(payload):
    result = {}
    for layer in ("defaults", "environment", "cli"):
        for key, value in payload.get(layer, {}).items():
            normalized = str(key).strip().lower()
            if normalized:
                result[normalized] = value
    return result
''',
    },
}

TRAIN_RECIPES = [
    "label-normalization", "accounting-rollup", "stock-reservation", "interval-coalescing",
    "page-merging", "retry-planning", "dependency-ordering", "settings-precedence",
]
TRAIN_DIFFICULTY = {
    "label-normalization": "bounded",
    "accounting-rollup": "long",
    "stock-reservation": "bounded",
    "interval-coalescing": "long",
    "page-merging": "bounded",
    "retry-planning": "bounded",
    "dependency-ordering": "long",
    "settings-precedence": "long",
}


def _inputs(recipe: str, index: int, difficulty: str) -> list[dict[str, Any]]:
    seed = index + 1
    count = 4 if difficulty == "long" else 2
    rows: list[dict[str, Any]] = []
    if recipe == "label-normalization":
        rows = [
            {"labels": [f" Queue {seed} ", f"queue {seed}", "", f"DONE-{seed} "]},
            {"labels": [" Straße ", "STRASSE", "  ", f"Review-{seed}"]},
            {"labels": [f" Team-{seed} ", f"team-{seed}", None, 0]},
            {"labels": ["naïve", "NAÏVE", " Café ", "cafe\u0301"]},
        ]
    elif recipe == "accounting-rollup":
        rows = [
            {"entries": [{"account": f" A-{seed} ", "cents": 125}, {"account": f"B-{seed}", "cents": -40}, {"account": f"A-{seed}", "cents": 15}]},
            {"entries": [{"account": f"Z-{seed}", "cents": 0}, {"account": " ", "cents": 90}, {"account": f"A-{seed}", "cents": "7"}, None]},
            {"entries": [{"account": f"B-{seed}", "cents": -100}, {"account": f"B-{seed}", "cents": 250}, {"account": f"A-{seed}", "cents": 19}]},
            {"entries": [{"account": f"M-{seed}", "cents": 3}, {"account": f"A-{seed}", "cents": -3}, {"account": f"M-{seed}", "cents": 1}]},
        ]
    elif recipe == "stock-reservation":
        rows = [
            {"stock": {"S": 4 + seed, "T": 1}, "requests": [{"id": "one", "sku": "S", "quantity": 3}, {"id": "two", "sku": "S", "quantity": 4}, {"id": "three", "sku": "T", "quantity": 1}]},
            {"stock": {"S": 2}, "requests": [{"id": "bad", "sku": "S", "quantity": 0}, {"id": "large", "sku": "S", "quantity": 3}, {"id": "ok", "sku": "X", "quantity": 1}]},
            {"stock": {"S": 9, "T": 2}, "requests": [{"id": "a", "sku": "S", "quantity": 4}, {"id": "b", "sku": "T", "quantity": 2}, {"id": "c", "sku": "S", "quantity": 5}]},
            {"stock": {"S": 4}, "requests": [{"id": "a", "sku": "S", "quantity": 3}, {"id": "b", "sku": "S", "quantity": 2}, {"id": "c", "sku": "S", "quantity": 1}]},
        ]
    elif recipe == "interval-coalescing":
        rows = [
            {"intervals": [{"start": 8 + seed, "end": 11 + seed}, {"start": 1, "end": 3}, {"start": 3, "end": 5}, {"start": 20, "end": 20}]},
            {"intervals": [{"start": 4, "end": 9}, {"start": 2, "end": 4}, {"start": 15, "end": 12}, None, {"start": 12, "end": 13}]},
            {"intervals": [{"start": -3, "end": 2}, {"start": 1, "end": 7}, {"start": 10, "end": 12}, {"start": 13, "end": 15}]},
            {"intervals": [{"start": 40, "end": 42}, {"start": 30, "end": 31}, {"start": 32, "end": 33}, {"start": 31, "end": 32}]},
        ]
    elif recipe == "page-merging":
        rows = [
            {"pages": [{"items": [{"id": f"a-{seed}", "v": 1}, {"id": f"b-{seed}", "v": 2}]}, {"items": [{"id": f"a-{seed}", "v": 9}, {"id": f"c-{seed}", "v": 3}]}]},
            {"pages": [{"items": [{"id": "x", "v": 1}, {"id": "x", "v": 2}, {"id": "y", "v": 3}]}, {"items": [None, {"id": "", "v": 4}, {"id": "z", "v": 5}]}]},
            {"pages": [{"items": [{"id": 3, "v": "first"}]}, {"items": [{"id": 3, "v": "later"}, {"id": 4, "v": "next"}]}]},
            {"pages": [{"items": []}, None, {"items": [{"id": f"last-{seed}", "v": True}]}]},
        ]
    elif recipe == "retry-planning":
        rows = [
            {"attempts": 5, "base_seconds": 1 + seed / 10, "factor": 2, "max_seconds": 5},
            {"attempts": 4, "base_seconds": 0.5, "factor": 3, "max_seconds": 8},
            {"attempts": 0, "base_seconds": 3, "factor": 2, "max_seconds": 10},
            {"attempts": -2, "base_seconds": 4, "factor": 1, "max_seconds": 0},
        ]
    elif recipe == "dependency-ordering":
        rows = [
            {"dependencies": {"publish": ["test"], "test": ["build"], "build": ["lint"], "lint": []}},
            {"dependencies": {"zeta": ["alpha"], "alpha": [], "mid": ["alpha"]}},
            {"dependencies": {"a": ["b"], "b": ["a"]}},
            {"dependencies": {"deploy": ["package", "test"], "package": ["build"], "test": ["build"], "build": []}},
        ]
    elif recipe == "settings-precedence":
        rows = [
            {"defaults": {"region": "west", "limit": 10}, "environment": {"REGION": "east", "debug": True}, "cli": {" region ": "north"}},
            {"defaults": {"Cache": "off", "port": 30}, "environment": {"CACHE": "on"}, "cli": {"PORT": 31}},
            {"defaults": {"theme": "light"}, "environment": {"THEME": "dark", "  ": "ignored"}, "cli": {"theme": "contrast"}},
            {"defaults": {"path": "/base"}, "environment": {"Path": "/env"}, "cli": {"PATH": "/cli", " extra ": 2}},
        ]
    elif recipe == "shipment-packing":
        rows = [
            {"capacity": 5, "orders": [{"sku": f"A-{seed}", "quantity": 3}, {"sku": f"B-{seed}", "quantity": 4}, {"sku": f"C-{seed}", "quantity": 6}]},
            {"capacity": 4, "orders": [{"sku": "X", "quantity": 9}, {"sku": "Y", "quantity": 0}, {"sku": "Z", "quantity": 2}]},
            {"capacity": 3, "orders": [{"sku": "a", "quantity": 2}, {"sku": "b", "quantity": 2}, {"sku": "c", "quantity": 2}]},
            {"capacity": 7, "orders": [{"sku": "large", "quantity": 15}, {"sku": "small", "quantity": 1}]},
        ]
    elif recipe == "change-journal":
        rows = [
            {"state": {"balance": 10, "obsolete": True}, "events": [{"id": "one", "op": "increment", "key": "balance", "value": 5}, {"id": "two", "op": "delete", "key": "obsolete"}, {"id": "three", "op": "set", "key": f"batch-{seed}", "value": "ready"}]},
            {"state": {"n": 1}, "events": [{"id": "same", "op": "increment", "key": "n", "value": 2}, {"id": "same", "op": "increment", "key": "n", "value": 99}, {"id": "new", "op": "increment", "key": "missing", "value": 4}]},
            {"state": {"keep": 2, "drop": 8}, "events": [{"id": "a", "op": "delete", "key": "drop"}, {"id": "b", "op": "set", "key": "keep", "value": 11}, {"id": "c", "op": "unknown", "key": "keep", "value": 99}]},
            {"state": {}, "events": [{"id": "x", "op": "increment", "key": "score", "value": 2}, {"id": "y", "op": "increment", "key": "score", "value": 3}, {"id": None, "op": "set", "key": "ignored", "value": 1}]},
        ]
    return rows[:count]


def _load_generated(source: str, function: str, payload: dict[str, Any]) -> Any:
    namespace: dict[str, Any] = {}
    exec(compile(source, "<campaign-reference>", "exec"), namespace)
    try:
        return namespace[function](payload)
    except ValueError:
        return {"__error__": "ValueError"}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _grader_source(function: str, hidden: list[dict[str, Any]]) -> str:
    serialized = _json(hidden)
    return f'''import importlib.util
import json
from pathlib import Path

candidate = Path.cwd().resolve() / "task.py"
spec = importlib.util.spec_from_file_location("candidate_task", candidate)
if spec is None or spec.loader is None:
    raise RuntimeError("candidate task could not be loaded")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = json.loads({serialized!r})
for index, case in enumerate(cases):
    try:
        actual = module.{function}(case["input"])
    except ValueError:
        actual = {{"__error__": "ValueError"}}
    if actual != case["expected"]:
        raise AssertionError(f"hidden case {{index}} did not satisfy the contract")
'''


def _public_test(function: str, case: dict[str, Any]) -> str:
    input_literal = repr(_json(case["input"]))
    expected_literal = repr(_json(case["expected"]))
    return f'''import json
import unittest
from task import {function}


class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads({input_literal})
        expected = json.loads({expected_literal})
        self.assertEqual({function}(payload), expected)


if __name__ == "__main__":
    unittest.main()
'''


def _negative_source(function: str, public: dict[str, Any]) -> str:
    input_literal = repr(_json(public["input"]))
    output_literal = repr(_json(public["expected"]))
    return f'''import json

_PUBLIC_INPUT = json.loads({input_literal})
_PUBLIC_OUTPUT = json.loads({output_literal})

def {function}(payload):
    if payload == _PUBLIC_INPUT:
        return _PUBLIC_OUTPUT
    return None
'''


def _invoke(argv: list[str], checkout: Path, check_dir: Path | None = None) -> subprocess.CompletedProcess[str]:
    resolved = [item.replace("{check_dir}", str(check_dir)) for item in argv]
    env = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}}
    return subprocess.run(resolved, cwd=checkout, env=env, capture_output=True, text=True, timeout=20)


def _qualify(task: dict[str, Any], starter: Path, reference: Path, negative: Path,
             verifier: Path) -> dict[str, Any]:
    public_argv = task["public_check"]["argv"]
    verifier_argv = task["verifier"]["argv"]
    phases: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="task-", dir=QUALIFICATION_WORK) as temp:
        work = Path(temp)
        checks = work / "isolated-check-directory"
        checks.mkdir()
        staged_checker = checks / verifier.name
        shutil.copyfile(verifier, staged_checker)
        for phase, snapshot, expected_public, expected_private in (
            ("starter", starter, False, False),
            ("reference", reference, True, True),
            ("negative", negative, True, False),
        ):
            checkout = work / phase
            shutil.copytree(snapshot, checkout, ignore=shutil.ignore_patterns(*SNAPSHOT_IGNORED_DIRS))
            public = _invoke(public_argv, checkout)
            private = _invoke(verifier_argv, checkout, checks)
            phases[f"{phase}_public_passed"] = public.returncode == 0
            phases[f"{phase}_private_passed"] = private.returncode == 0
            if (public.returncode == 0) is not expected_public:
                raise RuntimeError(f"{task['task_id']} {phase} public check was unexpected")
            if (private.returncode == 0) is not expected_private:
                raise RuntimeError(f"{task['task_id']} {phase} hidden verifier was unexpected")
        replay_codes = []
        replay_hashes = []
        for replay in range(2):
            checkout = work / f"replay-{replay}"
            shutil.copytree(reference, checkout, ignore=shutil.ignore_patterns(*SNAPSHOT_IGNORED_DIRS))
            replay_hashes.append(workspace_digest(checkout))
            result = _invoke(verifier_argv, checkout, checks)
            replay_codes.append(result.returncode)
        phases["reference_replay_passes"] = replay_codes == [0, 0]
        phases["reference_replay_deterministic"] = len(set(replay_codes)) == 1 and len(set(replay_hashes)) == 1
        phases["negative_hidden_adversarial_rejected"] = phases["negative_public_passed"] and not phases["negative_private_passed"]
    return {"task_id": task["task_id"], "qualified": True, "phases": phases,
            "starter_sha256": workspace_digest(starter),
            "reference_sha256": workspace_digest(reference),
            "negative_sha256": workspace_digest(negative),
            "verifier_sha256": task["verifier"]["sha256"]}


def _clear_generated() -> None:
    for path in (SNAPSHOTS, VERIFIERS, VARIANTS, QUALIFICATION_WORK,
                 ROOT / "reference-snapshots", ROOT / "negative-snapshots"):
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True, exist_ok=True)
    for name in ("train_manifest.json", "train.jsonl", "qualification_receipts.json", "campaign_index.json", "execution_manifest.json"):
        (ROOT / name).unlink(missing_ok=True)


def _generate_one(split: str, recipe: str, index: int, difficulty: str) -> tuple[dict[str, Any], dict[str, Any]]:
    spec = RECIPES[recipe]
    task_id = f"{split}-{recipe}-{index:02d}"
    source_dir = SNAPSHOTS / task_id
    source_dir.mkdir(parents=True)
    cases_input = _inputs(recipe, index, difficulty)
    expected_cases = [
        {"input": payload, "expected": _load_generated(spec["reference"], spec["function"], payload)}
        for payload in cases_input
    ]
    public = expected_cases[0]
    hidden = expected_cases[1:]
    (source_dir / "task.py").write_text(spec["starter"], encoding="utf-8")
    (source_dir / "test_public.py").write_text(_public_test(spec["function"], public), encoding="utf-8")
    ref_dir = VARIANTS / task_id
    ref_dir.mkdir(parents=True)
    reference_path, negative_path = ref_dir / "reference.py", ref_dir / "negative.py"
    reference_path.write_text(spec["reference"], encoding="utf-8")
    negative_path.write_text(_negative_source(spec["function"], public), encoding="utf-8")
    verifier_path = VERIFIERS / f"{task_id}.py"
    verifier_path.write_text(_grader_source(spec["function"], hidden), encoding="utf-8")
    prompt = (
        f"Repair `{spec['function']}` in task.py. {spec['description']} "
        f"The public example is {json.dumps(public['input'], ensure_ascii=False, sort_keys=True)}. "
        "Preserve the function name and accept a mapping as its single argument."
    )
    if difficulty == "long":
        prompt += " Handle malformed rows and the less common boundary cases consistently; preserve input data and deterministic ordering."
    verifier_hash = hashlib.sha256(verifier_path.read_bytes()).hexdigest()
    repository = f"pi-campaign/{split}-{recipe}-{index:02d}"
    task = {
        "task_id": task_id,
        "repository": repository,
        "family": recipe,
        "revision": {"content_sha256": workspace_digest(source_dir)},
        "split": split,
        "difficulty": difficulty,
        "prompt": prompt,
        "owned_paths": ["task.py"],
        "public_check": {"argv": ["python3", "-m", "unittest", "test_public.py"]},
        "verifier": {
            "argv": ["python3", "{check_dir}/" + verifier_path.name],
            "path": "private/verifiers/" + verifier_path.name,
            "sha256": verifier_hash,
        },
        "provenance": {
            "source": "original-deterministic-synthetic-repository",
            "authored_by": "Pi coding campaign generator",
            "created_at": "2026-11-26",
        },
    }
    ref_snapshot = ROOT / "reference-snapshots" / task_id
    neg_snapshot = ROOT / "negative-snapshots" / task_id
    for destination, implementation in ((ref_snapshot, reference_path), (neg_snapshot, negative_path)):
        destination.mkdir(parents=True)
        shutil.copyfile(implementation, destination / "task.py")
        shutil.copyfile(source_dir / "test_public.py", destination / "test_public.py")
    receipt = _qualify(task, source_dir, ref_snapshot, neg_snapshot, verifier_path)
    return task, {"task_id": task_id, "prompt_sha256": hashlib.sha256(prompt.strip().encode()).hexdigest(),
                  "difficulty": difficulty, "split": split, **receipt}


def build() -> dict[str, Any]:
    _clear_generated()
    # Exactly one task per behavioral recipe keeps this pilot distinct rather
    # than multiplying examples by changing only fixture values.
    train_tasks, receipts = [], []
    split = "train"
    for recipe in TRAIN_RECIPES:
        for index in range(1, TRAIN_TASKS_PER_FAMILY + 1):
            difficulty = TRAIN_DIFFICULTY[recipe]
            task, receipt = _generate_one(split, recipe, index, difficulty)
            train_tasks.append(task)
            receipts.append(receipt)
    train_manifest = freeze_manifest({"version": 1, "tasks": train_tasks})
    (ROOT / "train_manifest.json").write_text(json.dumps(train_manifest, ensure_ascii=False, indent=2) + "\n")
    dataset_rows = []
    for task in train_tasks:
        dataset_rows.append({
            "task_id": task["task_id"],
            "prompt": task["prompt"],
            "prompt_sha256": hashlib.sha256(task["prompt"].strip().encode()).hexdigest(),
            "coach_triggered": None,
            "pi_generated_turns_when_coach_triggered": None,
        })
    train_data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in dataset_rows)
    (ROOT / "train.jsonl").write_text(train_data)
    (ROOT / "qualification_receipts.json").write_text(json.dumps({"version": 1, "tasks": receipts}, indent=2) + "\n")
    revision = hashlib.sha256(train_data.encode("utf-8")).hexdigest()
    receipt_by_id = {row["task_id"]: row for row in receipts}
    execution_rows = []
    for task in train_tasks:
        execution_rows.append({
            "task_id": task["task_id"], "prompt": task["prompt"],
            "prompt_sha256": hashlib.sha256(task["prompt"].strip().encode()).hexdigest(),
            "repository": task["repository"], "family": task["family"],
            "split": task["split"], "difficulty": task["difficulty"],
            "workspace_path": f"snapshots/{task['task_id']}",
            "revision": task["revision"], "owned_paths": task["owned_paths"],
            "public_check": task["public_check"]["argv"],
            "verifier": task["verifier"]["argv"],
            "verifier_path": task["verifier"]["path"],
            "verifier_sha256": task["verifier"]["sha256"],
            "actor": "pi", "sol_guidance_visibility": "public",
            "sol_guidance_loss_mask": False, "hints_per_episode": 1,
            "qualification_receipt_sha256": hashlib.sha256(
                json.dumps(receipt_by_id[task["task_id"]], sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            # These remain null until a captured run records real values.
            "coach_triggered": None,
            "pi_generated_turns_when_coach_triggered": None,
        })
    execution_manifest = {
        "version": 1, "frozen": True, "qualified": all(row["qualified"] for row in receipts),
        "dataset_revision": revision,
        "train_manifest_sha256": hashlib.sha256((ROOT / "train_manifest.json").read_bytes()).hexdigest(),
        "qualification_receipts_sha256": hashlib.sha256((ROOT / "qualification_receipts.json").read_bytes()).hexdigest(),
        "actor": "pi", "loss_target": "pi_generated_tokens_only",
        "logprobs_mode": "processed_logprobs", "contains_private_verifier": True,
        "base_model": BASE_MODEL, "base_model_revision": BASE_MODEL_REVISION,
        "released_adapter": RELEASED_ADAPTER,
        "released_adapter_revision": RELEASED_ADAPTER_REVISION,
        "starting_step": DEFAULT_ADAPTER_STEP,
        "guidance_source": "sol", "guidance_visibility": "public",
        "coach_trigger_policy": "one_hint_then_pi_resumes", "pi_turns_after_coach_hint": 2,
        "trusted_root": ".",
        "tasks": execution_rows,
    }
    (ROOT / "execution_manifest.json").write_text(json.dumps(execution_manifest, ensure_ascii=False, indent=2) + "\n")
    index = {
        "version": 1,
        "source_policy": "original synthetic; no third-party source code or private repositories",
        "train_count": len(train_tasks),
        "train_difficulty": {key: sum(task["difficulty"] == key for task in train_tasks) for key in ("bounded", "long")},
        "final_count": 0,
        "train_family_count": len({task["family"] for task in train_tasks}),
        "final_family_count": 0,
        "train_final_repository_overlap": [],
        "train_final_family_overlap": [],
        "dataset_revision": revision,
        "train_manifest_sha256": hashlib.sha256((ROOT / "train_manifest.json").read_bytes()).hexdigest(),
        "qualification_receipts_sha256": hashlib.sha256((ROOT / "qualification_receipts.json").read_bytes()).hexdigest(),
        "all_qualified": all(receipt["qualified"] for receipt in receipts),
        "task_contract": "standalone Pi workspace coding tasks; not Harbor task bundles",
    }
    (ROOT / "campaign_index.json").write_text(json.dumps(index, indent=2) + "\n")
    shutil.rmtree(QUALIFICATION_WORK, ignore_errors=True)
    return index


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
