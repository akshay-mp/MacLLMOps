#!/usr/bin/env python3
"""Freeze and independently qualify the disjoint 40-task final benchmark."""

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

CAMPAIGN = Path(__file__).resolve().parent
sys.path.insert(0, str(CAMPAIGN.parents[2]))
sys.path.insert(0, str(CAMPAIGN))

from pi_modal.tasks import SNAPSHOT_IGNORED_DIRS, freeze_manifest, workspace_digest
from pi_modal.training import (
    BASE_MODEL, BASE_MODEL_REVISION, DEFAULT_ADAPTER_STEP,
    RELEASED_ADAPTER, RELEASED_ADAPTER_REVISION,
)
import generate_campaign as common
import holdout_recipes as heldout


FINAL_SNAPSHOTS = CAMPAIGN / "final_snapshots"
FINAL_VERIFIERS = CAMPAIGN / "private/final_verifiers"
FINAL_VARIANTS = CAMPAIGN / "private/final_variants"
FINAL_REFERENCE = CAMPAIGN / "final_reference_snapshots"
FINAL_WORK = CAMPAIGN / ".final-qualification-work"


def _cases_for(recipe: str, variant: dict, slot: int):
    raw = heldout.inputs(recipe, slot, variant["difficulty"])
    reference_ns: dict = {}
    exec(compile(heldout.RECIPES[recipe]["reference"], "<heldout-reference>", "exec"), reference_ns)
    function = heldout.RECIPES[recipe]["function"]
    cases = []
    for payload in raw:
        try:
            expected = reference_ns[function](payload)
        except ValueError:
            expected = {"__error__": "ValueError"}
        cases.append({"input": payload, "expected": expected})
    return cases


def _run(argv: list[str], cwd: Path, check_dir: Path | None = None):
    command = [arg.replace("{check_dir}", str(check_dir)) for arg in argv]
    env = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}}
    return subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=30)


def _qualify(task: dict, starter: Path, reference: Path, verifier: Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="final-", dir=FINAL_WORK) as tmp:
        root = Path(tmp)
        check_dir = root / "checks-outside-student-checkout"
        check_dir.mkdir()
        shutil.copyfile(verifier, check_dir / verifier.name)
        observations = {}
        for phase, snapshot, public_expected, private_expected in (
            ("starter", starter, False, False),
            ("reference", reference, True, True),
        ):
            staged = root / phase
            shutil.copytree(snapshot, staged, ignore=shutil.ignore_patterns(*SNAPSHOT_IGNORED_DIRS))
            public = _run(task["public_check"]["argv"], staged)
            private = _run(task["verifier"]["argv"], staged, check_dir)
            observations[f"{phase}_public_passed"] = public.returncode == 0
            observations[f"{phase}_private_passed"] = private.returncode == 0
            if (public.returncode == 0) is not public_expected:
                raise RuntimeError(f"{task['task_id']} {phase} public check unexpected: {public.stderr[-1200:]}")
            if (private.returncode == 0) is not private_expected:
                raise RuntimeError(f"{task['task_id']} {phase} private check unexpected: {private.stderr[-1200:]}")
        replay_results, replay_hashes = [], []
        for index in range(2):
            staged = root / f"reference-replay-{index}"
            shutil.copytree(reference, staged, ignore=shutil.ignore_patterns(*SNAPSHOT_IGNORED_DIRS))
            replay_hashes.append(workspace_digest(staged))
            replay_results.append(_run(task["verifier"]["argv"], staged, check_dir).returncode == 0)
    observations["negative_hidden_adversarial_rejected"] = not observations["starter_private_passed"]
    observations["reference_replay_passes"] = replay_results == [True, True]
    observations["reference_replay_deterministic"] = len(set(replay_results)) == 1 and len(set(replay_hashes)) == 1
    return {
        "task_id": task["task_id"], "qualified": all((
            observations["starter_public_passed"] is False,
            observations["starter_private_passed"] is False,
            observations["reference_public_passed"] is True,
            observations["reference_private_passed"] is True,
            observations["negative_hidden_adversarial_rejected"] is True,
            observations["reference_replay_passes"] is True,
            observations["reference_replay_deterministic"] is True,
        )),
        "phases": observations,
        "starter_sha256": workspace_digest(starter),
        "reference_sha256": workspace_digest(reference),
        "verifier_sha256": task["verifier"]["sha256"],
    }


def _write_task(recipe: str, variant: dict, slot: int) -> tuple[dict, dict]:
    spec = heldout.RECIPES[recipe]
    task_id = f"final-{recipe}-{variant['id']}"
    snapshot = FINAL_SNAPSHOTS / task_id
    snapshot.mkdir(parents=True, exist_ok=True)
    (snapshot / "task.py").write_text(variant["source"], encoding="utf-8")
    cases = _cases_for(recipe, variant, slot)
    public, hidden = cases[0], cases[1:]
    (snapshot / "test_public.py").write_text(common._public_test(spec["function"], public), encoding="utf-8")
    reference = FINAL_REFERENCE / task_id
    reference.mkdir(parents=True, exist_ok=True)
    (reference / "task.py").write_text(spec["reference"], encoding="utf-8")
    shutil.copyfile(snapshot / "test_public.py", reference / "test_public.py")
    verifier = FINAL_VERIFIERS / f"{task_id}.py"
    verifier.parent.mkdir(parents=True, exist_ok=True)
    verifier.write_text(common._grader_source(spec["function"], hidden), encoding="utf-8")
    prompt = (
        f"Repair `{spec['function']}` in task.py. {spec['description']} "
        f"The public example is {json.dumps(public['input'], ensure_ascii=False, sort_keys=True)}. "
        "Preserve the function name and accept a mapping as its single argument."
    )
    if variant["difficulty"] == "long":
        prompt += " Handle malformed values and the full set of boundary cases while preserving deterministic output."
    task = {
        "task_id": task_id,
        "repository": f"pi-campaign/{task_id}",
        "family": recipe,
        "revision": {"content_sha256": workspace_digest(snapshot)},
        "split": "final",
        "difficulty": variant["difficulty"],
        "prompt": prompt,
        "owned_paths": ["task.py"],
        "public_check": {"argv": ["python3", "-m", "unittest", "test_public.py"]},
        "verifier": {
            "argv": ["python3", "{check_dir}/" + verifier.name],
            "path": "private/final_verifiers/" + verifier.name,
            "sha256": hashlib.sha256(verifier.read_bytes()).hexdigest(),
        },
        "provenance": {
            "source": "original-deterministic-synthetic-repository",
            "authored_by": "Pi holdout mutation recipes",
            "created_at": "2026-11-26",
        },
    }
    receipt = _qualify(task, snapshot, reference, verifier)
    if receipt["qualified"] is not True:
        raise RuntimeError(f"final task failed qualification: {task_id}")
    reference_ns: dict = {}
    mutant_ns: dict = {}
    exec(compile(spec["reference"], "<reference>", "exec"), reference_ns)
    exec(compile(variant["source"], "<seeded-defect>", "exec"), mutant_ns)
    private_results = []
    for case in cases[1:]:
        try:
            expected = reference_ns[spec["function"]](case["input"])
        except ValueError:
            expected = {"__error__": "ValueError"}
        try:
            observed = mutant_ns[spec["function"]](case["input"])
        except Exception as error:
            observed = {"__error__": type(error).__name__}
        private_results.append(observed != expected)
    hidden_rejections = sum(private_results)
    if hidden_rejections == 0:
        raise RuntimeError(f"{task_id} seeded defect escaped every private case")
    variant_dir = FINAL_VARIANTS / task_id
    variant_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(snapshot / "task.py", variant_dir / "faulty.py")
    shutil.copyfile(reference / "task.py", variant_dir / "reference.py")
    receipt.update({
        "prompt_sha256": hashlib.sha256(prompt.strip().encode()).hexdigest(),
        "mutation_id": variant["id"], "seed_defect": variant["defect"],
        "visible_case": variant["visible_case"], "family": recipe,
        "difficulty": variant["difficulty"],
        "hidden_case_count": len(private_results),
        "hidden_case_rejections": hidden_rejections,
    })
    return task, receipt


def build() -> dict:
    train_manifest_path = CAMPAIGN / "train_manifest.json"
    train_rows_path = CAMPAIGN / "train.jsonl"
    if not train_manifest_path.is_file() or not train_rows_path.is_file():
        raise RuntimeError("freeze the train-only campaign before generating final tasks")
    train_manifest_sha = hashlib.sha256(train_manifest_path.read_bytes()).hexdigest()
    train_dataset_revision = hashlib.sha256(train_rows_path.read_bytes()).hexdigest()
    for path in (FINAL_SNAPSHOTS, FINAL_VERIFIERS, FINAL_VARIANTS, FINAL_REFERENCE, FINAL_WORK):
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True, exist_ok=True)
    tasks, receipts = [], []
    for recipe, variants in heldout.MUTATIONS.items():
        if len(variants) != 5:
            raise RuntimeError(f"held-out family {recipe} needs five distinct defect variants")
        for slot, variant in enumerate(variants):
            if variant["visible_case"] != "public-0":
                raise RuntimeError(f"{recipe}/{variant['id']} is not bound to the public-0 input")
            task, receipt = _write_task(recipe, variant, slot)
            tasks.append(task)
            receipts.append(receipt)
    final_manifest = freeze_manifest({"version": 1, "tasks": tasks})
    (CAMPAIGN / "final_manifest.json").write_text(json.dumps(final_manifest, ensure_ascii=False, indent=2) + "\n")
    rows = [{"task_id": task["task_id"], "prompt": task["prompt"],
             "prompt_sha256": hashlib.sha256(task["prompt"].strip().encode()).hexdigest()}
            for task in tasks]
    final_jsonl = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    (CAMPAIGN / "final.jsonl").write_text(final_jsonl)
    receipts_path = CAMPAIGN / "final_qualification_receipts.json"
    receipts_path.write_text(json.dumps({"version": 1, "tasks": receipts}, ensure_ascii=False, indent=2) + "\n")
    dataset_revision = hashlib.sha256(final_jsonl.encode()).hexdigest()
    receipt_by_id = {row["task_id"]: row for row in receipts}
    execution_rows = []
    for task in tasks:
        receipt = receipt_by_id[task["task_id"]]
        execution_rows.append({
            "task_id": task["task_id"], "prompt": task["prompt"],
            "mutation_id": receipt["mutation_id"], "seed_defect": receipt["seed_defect"],
            "visible_case": receipt["visible_case"],
            "prompt_sha256": hashlib.sha256(task["prompt"].strip().encode()).hexdigest(),
            "repository": task["repository"], "family": task["family"],
            "split": "final", "difficulty": task["difficulty"],
            "workspace_path": f"final_snapshots/{task['task_id']}",
            "revision": task["revision"], "owned_paths": task["owned_paths"],
            "public_check": task["public_check"]["argv"],
            "verifier": task["verifier"]["argv"],
            "verifier_path": task["verifier"]["path"],
            "verifier_sha256": task["verifier"]["sha256"],
            "qualification_receipt_sha256": hashlib.sha256(
                json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "actor": "pi", "sol_guidance_visibility": "public",
            "sol_guidance_loss_mask": False, "hints_per_episode": 1,
            "coach_triggered": None,
            "pi_generated_turns_when_coach_triggered": None,
        })
    final_execution = {
        "version": 1, "frozen": True, "qualified": all(receipt["qualified"] for receipt in receipts),
        "dataset_revision": dataset_revision,
        "train_dataset_revision": train_dataset_revision,
        "train_manifest_sha256": train_manifest_sha,
        "final_manifest_sha256": hashlib.sha256((CAMPAIGN / "final_manifest.json").read_bytes()).hexdigest(),
        "qualification_receipts_sha256": hashlib.sha256(receipts_path.read_bytes()).hexdigest(),
        "actor": "pi", "loss_target": "pi_generated_tokens_only",
        "logprobs_mode": "processed_logprobs", "contains_private_verifier": True,
        "base_model": BASE_MODEL, "base_model_revision": BASE_MODEL_REVISION,
        "released_adapter": RELEASED_ADAPTER,
        "released_adapter_revision": RELEASED_ADAPTER_REVISION,
        "starting_step": DEFAULT_ADAPTER_STEP,
        "guidance_source": "sol", "guidance_visibility": "public",
        "coach_trigger_policy": "one_hint_then_pi_resumes", "pi_turns_after_coach_hint": 2,
        "trusted_root": ".", "tasks": execution_rows,
    }
    (CAMPAIGN / "final_execution_manifest.json").write_text(json.dumps(final_execution, ensure_ascii=False, indent=2) + "\n")

    final_repos = {task["repository"] for task in tasks}
    final_families = {task["family"] for task in tasks}
    train_manifest = json.loads(train_manifest_path.read_text())
    train_repos = {task["repository"] for task in train_manifest["tasks"]}
    train_families = {task["family"] for task in train_manifest["tasks"]}
    overlap_repos, overlap_families = sorted(final_repos & train_repos), sorted(final_families & train_families)
    if overlap_repos or overlap_families:
        raise RuntimeError(f"train/final leakage detected: repos={overlap_repos}, families={overlap_families}")
    bounded = sum(task["difficulty"] == "bounded" for task in tasks)
    long = sum(task["difficulty"] == "long" for task in tasks)
    if (len(tasks), bounded, long) != (40, 32, 8):
        raise RuntimeError(f"final split must be exactly 40 rows with 32 bounded/8 long; saw {len(tasks)}/{bounded}/{long}")
    index_path = CAMPAIGN / "campaign_index.json"
    index = json.loads(index_path.read_text())
    if hashlib.sha256(train_manifest_path.read_bytes()).hexdigest() != index["train_manifest_sha256"]:
        raise RuntimeError("train manifest changed after pilot freeze")
    if hashlib.sha256(train_rows_path.read_bytes()).hexdigest() != index["dataset_revision"]:
        raise RuntimeError("train JSONL changed after pilot freeze")
    index.update({
        "final_count": len(tasks), "final_difficulty": {"bounded": bounded, "long": long},
        "final_family_count": len(final_families), "final_dataset_revision": dataset_revision,
        "final_manifest_sha256": final_execution["final_manifest_sha256"],
        "final_execution_manifest_sha256": hashlib.sha256((CAMPAIGN / "final_execution_manifest.json").read_bytes()).hexdigest(),
        "final_qualification_receipts_sha256": final_execution["qualification_receipts_sha256"],
        "final_family_counts": {family: sum(task["family"] == family for task in tasks) for family in sorted(final_families)},
        "train_final_repository_overlap": overlap_repos,
        "train_final_family_overlap": overlap_families,
        "all_final_qualified": all(receipt["qualified"] for receipt in receipts),
        "final_hidden_case_count": sum(row["hidden_case_count"] for row in receipts),
        "final_hidden_case_rejections": sum(row["hidden_case_rejections"] for row in receipts),
        "minimum_hidden_rejections_per_task": min(row["hidden_case_rejections"] for row in receipts),
        "train_manifest_unchanged_during_final_build": True,
    })
    index_path.write_text(json.dumps(index, indent=2) + "\n")
    shutil.rmtree(FINAL_WORK, ignore_errors=True)
    return {"final_count": len(tasks), "bounded": bounded, "long": long,
            "families": len(final_families), "all_qualified": all(row["qualified"] for row in receipts),
            "train_final_family_overlap": overlap_families, "train_final_repository_overlap": overlap_repos,
            "final_dataset_revision": dataset_revision}


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
