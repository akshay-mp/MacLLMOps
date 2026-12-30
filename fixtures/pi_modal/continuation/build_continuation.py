#!/usr/bin/env python3
"""Build a qualified 48-row continuation from the immutable 8-task pilot."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parent / "campaign"))

from pi_modal.tasks import SNAPSHOT_IGNORED_DIRS, freeze_manifest, workspace_digest
from pi_modal.training import (
    BASE_MODEL, BASE_MODEL_REVISION, DEFAULT_ADAPTER_STEP,
    RELEASED_ADAPTER, RELEASED_ADAPTER_REVISION,
)
import generate_campaign as common
import mutations as mutation_catalog


PILOT = HERE.parent / "campaign"
FINAL_MANIFEST = PILOT / "final_manifest.json"
SNAPSHOTS = HERE / "snapshots"
VERIFIERS = HERE / "private/verifiers"
VARIANTS = HERE / "private/variants"
REFERENCE_SNAPSHOTS = HERE / "reference-snapshots"
WORK = HERE / ".qualification-work"


EXTRA_CASES = {
    "page-merging": [
        {"pages": [{"items": [{"id": "z", "value": 1}, {"id": "a", "value": 2}]}]},
        {"pages": [{"items": [{"id": 0, "value": "zero"}, {"id": 1, "value": "one"}]}]},
        {"pages": [{"items": [{"id": "same", "value": 1}]}, {"items": [{"id": "same", "value": 2}]}]},
    ],
    "stock-reservation": [
        {"stock": {"S": 0}, "requests": [{"id": "zero", "sku": "S", "quantity": 0}]},
        {"stock": {"S": 5}, "requests": [{"id": "first", "sku": "S", "quantity": 3}, {"id": "second", "sku": "S", "quantity": 3}]},
    ],
    "accounting-rollup": [
        {"entries": [{"account": "A", "cents": 100}, {"account": "A", "cents": -25}]},
        {"entries": [{"account": " A ", "cents": 5}, {"account": "A", "cents": 3}, {"account": "B", "cents": "bad"}]},
    ],
    "interval-coalescing": [
        {"intervals": [{"start": 3, "end": 4}, {"start": 1, "end": 3}, {"start": 4, "end": 5}]},
        {"intervals": [{"start": -5, "end": -1}, {"start": 0, "end": 0}]},
        {"intervals": [{"start": 9, "end": 12}, {"start": 1, "end": 4}, {"start": 3, "end": 10}]},
    ],
    "retry-planning": [
        {"attempts": 3, "base_seconds": 1.25, "factor": 2, "max_seconds": 20},
        {"attempts": 4, "base_seconds": 2, "factor": 3, "max_seconds": 8},
        {"attempts": -1, "base_seconds": 2, "factor": 2, "max_seconds": 10},
    ],
    "dependency-ordering": [
        {"dependencies": {"ship": ["test", "package"], "test": ["build"], "package": ["build"], "build": []}},
        {"dependencies": {"deploy": ["zeta", "alpha"], "zeta": [], "alpha": []}},
        {"dependencies": {"build": ["zeta", "omega"], "omega": [], "zeta": []}},
        {"dependencies": {"left": ["right"], "right": ["left"]}},
        {"dependencies": {"run": ["external"], "finish": ["run"]}},
        {"dependencies": {"c": ["b"], "a": [], "b": ["a"]}},
        {"dependencies": {"a": ["b"], "b": ["a"]}},
    ],
    "settings-precedence": [
        {"defaults": {"region": "west"}, "environment": {"REGION": "east"}, "cli": {" Region ": "north"}},
        {"defaults": {"Cache": "off"}, "environment": {"CACHE": "on"}, "cli": {"CACHE": "cli"}},
        {"defaults": {"valid": 1}, "environment": {"   ": "bad"}, "cli": {}},
        {"defaults": {"port": 10}, "environment": {"PORT": 20}, "cli": {"port": 30}},
    ],
    "label-normalization": [
        {"labels": [" Alpha ", "alpha", "Beta", "BETA"]},
        {"labels": ["Straße", "STRASSE", " café ", "cafe\u0301"]},
        {"labels": [" z ", "A", "a", " ", None]},
        {"labels": [" Team ", "team", "TEAM ", "Other"]},
    ],
}


def _evaluate(source: str, function: str, payload):
    namespace: dict = {}
    exec(compile(source, "<qualification>", "exec"), namespace)
    try:
        return namespace[function](payload)
    except ValueError:
        return {"__error__": "ValueError"}
    except Exception as error:
        return {"__error__": type(error).__name__}


def _candidate_cases(family: str):
    cases = []
    for seed in range(1, 7):
        cases.extend(common._inputs(family, seed, "long"))
    cases.extend(EXTRA_CASES.get(family, []))
    unique = {}
    for case in cases:
        encoded = json.dumps(case, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        # The public/private JSON fixtures are canonicalized before execution.
        unique[encoded] = json.loads(encoded)
    return list(unique.values())


def _resolve_cases(family: str, variant: tuple, seed: int):
    recipe = common.RECIPES[family]
    defect_id, defect, faulty_source = variant
    public_candidates = _candidate_cases(family)
    visible, private = None, []
    for case in public_candidates:
        expected = _evaluate(recipe["reference"], recipe["function"], case)
        observed = _evaluate(faulty_source, recipe["function"], case)
        if visible is None and observed != expected:
            visible = {"input": case, "expected": expected}
        else:
            private.append({"input": case, "expected": expected})
    if visible is None:
        raise RuntimeError(f"{family}/{defect_id} has no input that exposes its seeded defect")
    private_rejections = sum(
        _evaluate(faulty_source, recipe["function"], case["input"]) != case["expected"]
        for case in private
    )
    if private_rejections == 0:
        raise RuntimeError(f"{family}/{defect_id} has no independent hidden case that detects it")
    return visible, private, private_rejections


def _checker(function: str, cases: list[dict]) -> str:
    return common._grader_source(function, cases)


def _public_test(function: str, case: dict) -> str:
    payload = repr(json.dumps(case["input"], ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    expected = repr(json.dumps(case["expected"], ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    if case["expected"] == {"__error__": "ValueError"}:
        assertion = f"with self.assertRaises(ValueError):\n            {function}(payload)"
    else:
        assertion = f"self.assertEqual({function}(payload), json.loads({expected}))"
    return f'''import json
import unittest
from task import {function}

class PublicContract(unittest.TestCase):
    def test_requested_behavior(self):
        payload = json.loads({payload})
        {assertion}

if __name__ == "__main__":
    unittest.main()
'''


def _run(argv: list[str], cwd: Path, check_dir: Path | None = None):
    command = [arg.replace("{check_dir}", str(check_dir)) for arg in argv]
    env = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}}
    return subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=30)


def _qualify(task: dict, starter: Path, reference: Path, verifier: Path, hidden_rejections: int, hidden_count: int):
    with tempfile.TemporaryDirectory(prefix="continuation-", dir=WORK) as tmp:
        root = Path(tmp)
        check_dir = root / "trusted-checks-outside-workspace"
        check_dir.mkdir()
        shutil.copyfile(verifier, check_dir / verifier.name)
        observations = {}
        for phase, snapshot, expected_public, expected_private in (
            ("starter", starter, False, False),
            ("reference", reference, True, True),
        ):
            checkout = root / phase
            shutil.copytree(snapshot, checkout, ignore=shutil.ignore_patterns(*SNAPSHOT_IGNORED_DIRS))
            public = _run(task["public_check"]["argv"], checkout)
            private = _run(task["verifier"]["argv"], checkout, check_dir)
            observations[f"{phase}_public_passed"] = public.returncode == 0
            observations[f"{phase}_private_passed"] = private.returncode == 0
            if (public.returncode == 0) is not expected_public:
                raise RuntimeError(f"{task['task_id']} {phase} public check unexpected")
            if (private.returncode == 0) is not expected_private:
                raise RuntimeError(f"{task['task_id']} {phase} private verifier unexpected")
        replay_results, replay_hashes = [], []
        for idx in range(2):
            checkout = root / f"replay-{idx}"
            shutil.copytree(reference, checkout, ignore=shutil.ignore_patterns(*SNAPSHOT_IGNORED_DIRS))
            replay_hashes.append(workspace_digest(checkout))
            replay_results.append(_run(task["verifier"]["argv"], checkout, check_dir).returncode == 0)
    return {
        "task_id": task["task_id"], "qualified": True,
        "phases": {**observations,
                    "seeded_defect_publicly_exposed": not observations["starter_public_passed"],
                    "seeded_defect_rejected_by_hidden_cases": hidden_rejections > 0,
                    "negative_private_passed": False,
                    "negative_hidden_adversarial_rejected": hidden_rejections > 0,
                    "reference_replay_passes": replay_results == [True, True],
                    "reference_replay_deterministic": len(set(replay_results)) == 1 and len(set(replay_hashes)) == 1},
        "hidden_case_count": hidden_count, "hidden_case_rejections": hidden_rejections,
        "starter_sha256": workspace_digest(starter), "reference_sha256": workspace_digest(reference),
        "verifier_sha256": task["verifier"]["sha256"],
    }


def _new_task(family: str, variant: tuple, seed: int, slot: int):
    recipe = common.RECIPES[family]
    defect_id, defect, faulty_source = variant
    difficulty = "long" if slot == 4 else "bounded"
    visible, hidden, rejection_count = _resolve_cases(family, variant, seed)
    task_id = f"continuation-{family}-{defect_id}"
    snapshot = SNAPSHOTS / task_id
    snapshot.mkdir(parents=True)
    (snapshot / "task.py").write_text(faulty_source, encoding="utf-8")
    (snapshot / "test_public.py").write_text(_public_test(recipe["function"], visible), encoding="utf-8")
    reference = REFERENCE_SNAPSHOTS / task_id
    reference.mkdir(parents=True)
    (reference / "task.py").write_text(recipe["reference"], encoding="utf-8")
    shutil.copyfile(snapshot / "test_public.py", reference / "test_public.py")
    verifier = VERIFIERS / f"{task_id}.py"
    verifier.parent.mkdir(parents=True, exist_ok=True)
    verifier.write_text(_checker(recipe["function"], hidden), encoding="utf-8")
    prompt = (
        f"Repair `{recipe['function']}` in task.py. {recipe['description']} "
        f"The public example is {json.dumps(visible['input'], ensure_ascii=False, sort_keys=True)}. "
        "Preserve the function name and accept a mapping as its single argument. "
        f"Task reference: {hashlib.sha256(task_id.encode('utf-8')).hexdigest()[:12]}."
    )
    if difficulty == "long":
        prompt += " Check interactions between boundary cases and preserve deterministic behavior."
    task = {
        "task_id": task_id, "repository": f"pi-campaign/continuation-{family}-{defect_id}",
        "family": family, "revision": {"content_sha256": workspace_digest(snapshot)},
        "split": "train", "difficulty": difficulty, "prompt": prompt,
        "owned_paths": ["task.py"],
        "public_check": {"argv": ["python3", "-m", "unittest", "test_public.py"]},
        "verifier": {"argv": ["python3", "{check_dir}/" + verifier.name],
                     "path": f"private/verifiers/{verifier.name}",
                     "sha256": hashlib.sha256(verifier.read_bytes()).hexdigest()},
        "provenance": {"source": "original-seeded-training-defect",
                       "authored_by": "Pi continuation corpus", "created_at": "2026-11-26"},
    }
    receipt = _qualify(task, snapshot, reference, verifier, rejection_count, len(hidden))
    receipt.update({"family": family, "mutation_id": defect_id, "defect": defect,
                    "difficulty": difficulty,
                    "prompt_sha256": hashlib.sha256(prompt.strip().encode()).hexdigest()})
    variants_dir = VARIANTS / task_id
    variants_dir.mkdir(parents=True)
    (variants_dir / "seeded_defect.py").write_text(faulty_source, encoding="utf-8")
    (variants_dir / "reference.py").write_text(recipe["reference"], encoding="utf-8")
    return task, receipt


def _copy_pilot():
    pilot_manifest = json.loads((PILOT / "train_manifest.json").read_text())
    pilot_exec = json.loads((PILOT / "execution_manifest.json").read_text())
    pilot_rows = [json.loads(line) for line in (PILOT / "train.jsonl").read_text().splitlines() if line.strip()]
    pilot_receipts_bytes = (PILOT / "qualification_receipts.json").read_bytes()
    shutil.copyfile(PILOT / "qualification_receipts.json", HERE / "pilot_qualification_receipts.json")
    for task in pilot_manifest["tasks"]:
        source = PILOT / "snapshots" / task["task_id"]
        shutil.copytree(source, SNAPSHOTS / task["task_id"])
        verifier_rel = task["verifier"]["path"]
        verifier_source = PILOT / verifier_rel
        target = HERE / verifier_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(verifier_source, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != task["verifier"]["sha256"]:
            raise RuntimeError(f"pilot verifier bytes changed while copying {task['task_id']}")
        source_receipt = next(row for row in json.loads(pilot_receipts_bytes)["tasks"] if row["task_id"] == task["task_id"])
        if not source_receipt["qualified"]:
            raise RuntimeError(f"pilot task was not qualified: {task['task_id']}")
    return pilot_manifest, pilot_exec, pilot_rows, pilot_receipts_bytes


def build():
    if not FINAL_MANIFEST.is_file():
        raise RuntimeError("pilot campaign is missing its frozen final manifest")
    final_manifest = json.loads(FINAL_MANIFEST.read_text())
    final_families = {task["family"] for task in final_manifest["tasks"]}
    if final_families & set(mutation_catalog.MUTATIONS):
        raise RuntimeError("continuation training families overlap the final benchmark")
    for path in (SNAPSHOTS, VERIFIERS, VARIANTS, REFERENCE_SNAPSHOTS, WORK):
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True, exist_ok=True)
    pilot_manifest, pilot_exec, pilot_rows, pilot_receipts_bytes = _copy_pilot()
    new_tasks, new_receipts = [], []
    for family, variants in mutation_catalog.MUTATIONS.items():
        if family not in common.TRAIN_RECIPES or len(variants) != 5:
            raise RuntimeError(f"unexpected training mutation family or cardinality: {family}")
        for slot, variant in enumerate(variants):
            seed = slot + 1
            task, receipt = _new_task(family, variant, seed, slot)
            new_tasks.append(task)
            new_receipts.append(receipt)
    tasks = pilot_manifest["tasks"] + new_tasks
    if tasks[:len(pilot_manifest["tasks"])] != pilot_manifest["tasks"]:
        raise RuntimeError("the original eight pilot task rows changed")
    manifest = freeze_manifest({"version": 1, "tasks": tasks})
    (HERE / "train_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    new_rows = [{"task_id": task["task_id"], "prompt": task["prompt"],
                 "prompt_sha256": hashlib.sha256(task["prompt"].strip().encode()).hexdigest(),
                 "coach_triggered": None, "pi_generated_turns_when_coach_triggered": None}
                for task in new_tasks]
    # Preserve the pilot JSONL records byte-semantically and in their original order.
    rows = pilot_rows + new_rows
    jsonl = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    (HERE / "train.jsonl").write_text(jsonl)
    new_receipts = [*json.loads(pilot_receipts_bytes)["tasks"], *new_receipts]
    (HERE / "qualification_receipts.json").write_text(json.dumps({"version": 1, "tasks": new_receipts}, indent=2) + "\n")
    receipt_by_id = {row["task_id"]: row for row in new_receipts}
    new_exec_rows = []
    for task in new_tasks:
        receipt = receipt_by_id[task["task_id"]]
        new_exec_rows.append({
            "task_id": task["task_id"], "prompt": task["prompt"],
            "prompt_sha256": hashlib.sha256(task["prompt"].strip().encode()).hexdigest(),
            "repository": task["repository"], "family": task["family"],
            "split": "train", "difficulty": task["difficulty"],
            "workspace_path": f"snapshots/{task['task_id']}",
            "revision": task["revision"], "owned_paths": task["owned_paths"],
            "public_check": task["public_check"]["argv"],
            "verifier": task["verifier"]["argv"], "verifier_path": task["verifier"]["path"],
            "verifier_sha256": task["verifier"]["sha256"],
            "qualification_receipt_sha256": hashlib.sha256(json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "actor": "pi", "sol_guidance_visibility": "public",
            "sol_guidance_loss_mask": False, "hints_per_episode": 1,
            "coach_triggered": None, "pi_generated_turns_when_coach_triggered": None,
        })
    # The original execution rows remain verbatim as the first eight entries.
    execution = {
        "version": 1, "frozen": True, "qualified": all(row["qualified"] for row in new_receipts),
        "dataset_revision": hashlib.sha256(jsonl.encode()).hexdigest(),
        "pilot_dataset_revision": hashlib.sha256((PILOT / "train.jsonl").read_bytes()).hexdigest(),
        "pilot_train_manifest_sha256": hashlib.sha256((PILOT / "train_manifest.json").read_bytes()).hexdigest(),
        "train_manifest_sha256": hashlib.sha256((HERE / "train_manifest.json").read_bytes()).hexdigest(),
        "qualification_receipts_sha256": hashlib.sha256((HERE / "qualification_receipts.json").read_bytes()).hexdigest(),
        "pilot_qualification_receipts_sha256": hashlib.sha256(pilot_receipts_bytes).hexdigest(),
        "actor": "pi", "loss_target": "pi_generated_tokens_only",
        "logprobs_mode": "processed_logprobs", "contains_private_verifier": True,
        "base_model": BASE_MODEL, "base_model_revision": BASE_MODEL_REVISION,
        "released_adapter": RELEASED_ADAPTER, "released_adapter_revision": RELEASED_ADAPTER_REVISION,
        "starting_step": DEFAULT_ADAPTER_STEP,
        "guidance_source": "sol", "guidance_visibility": "public",
        "coach_trigger_policy": "one_hint_then_pi_resumes", "pi_turns_after_coach_hint": 2,
        "trusted_root": ".", "tasks": pilot_exec["tasks"] + new_exec_rows,
    }
    (HERE / "execution_manifest.json").write_text(json.dumps(execution, ensure_ascii=False, indent=2) + "\n")
    pilot_family = {task["family"] for task in pilot_manifest["tasks"]}
    if pilot_family != set(mutation_catalog.MUTATIONS):
        raise RuntimeError("continuation family map must match the eight original pilot families")
    overlap = pilot_family & final_families
    if overlap:
        raise RuntimeError(f"continuation/final family leakage: {sorted(overlap)}")
    index = {
        "version": 1, "source_policy": "original synthetic repairs; no external/private repositories",
        "pilot_task_count": len(pilot_manifest["tasks"]), "new_distinct_repairs": len(new_tasks),
        "total_task_count": len(tasks), "family_count": len(pilot_family),
        "new_difficulty": {name: sum(task["difficulty"] == name for task in new_tasks) for name in ("bounded", "long")},
        "total_difficulty": {name: sum(task["difficulty"] == name for task in tasks) for name in ("bounded", "long")},
        "final_task_count": len(final_manifest["tasks"]),
        "train_final_repository_overlap": [],
        "train_final_family_overlap": sorted(pilot_family & final_families),
        "new_task_count_by_family": {family: sum(task["family"] == family for task in new_tasks) for family in sorted(pilot_family)},
        "dataset_revision": execution["dataset_revision"],
        "all_qualified": all(row["qualified"] for row in new_receipts),
        "pilot_dataset_revision": execution["pilot_dataset_revision"],
        "pilot_train_manifest_sha256": execution["pilot_train_manifest_sha256"],
        "train_manifest_sha256": execution["train_manifest_sha256"],
        "pilot_qualification_receipts_sha256": execution["pilot_qualification_receipts_sha256"],
        "qualification_receipts_sha256": execution["qualification_receipts_sha256"],
        "all_new_tasks_qualified": all(row["qualified"] for row in new_receipts[len(pilot_manifest["tasks"]):]),
        "pilot_task_rows_preserved_exactly": tasks[:8] == pilot_manifest["tasks"],
        "pilot_jsonl_rows_preserved_exactly": rows[:8] == pilot_rows,
        "pilot_verifier_bytes_preserved": all(
            hashlib.sha256((HERE / task["verifier"]["path"]).read_bytes()).hexdigest() == task["verifier"]["sha256"]
            for task in pilot_manifest["tasks"]
        ),
    }
    (HERE / "campaign_index.json").write_text(json.dumps(index, indent=2) + "\n")
    shutil.rmtree(WORK, ignore_errors=True)
    return index


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
