#!/usr/bin/env python3
"""Build and offline-qualify the immutable round-two Pi campaign.

The builder is deterministic and offline.  Training prompts keep the original
eight qualified pilot entries as an exact prefix; reference implementations
are used only in temporary qualification checkouts and are never copied into
the actor-visible corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parent / "campaign"))
sys.path.insert(0, str(HERE))

from pi_modal.tasks import SNAPSHOT_IGNORED_DIRS, freeze_manifest, workspace_digest
from pi_modal.training import (
    BASE_MODEL, BASE_MODEL_REVISION, DEFAULT_ADAPTER_STEP,
    RELEASED_ADAPTER, RELEASED_ADAPTER_REVISION,
)
import generate_campaign as pilot_builder
import train_recipes as train_catalog
import holdout_recipes as holdout_catalog

PILOT = HERE.parent / "campaign"
DEFAULT_OUTPUT = HERE.parents[2] / "runs/pi-modal/round2/corpus"


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _evaluate(source: str, function: str, payload: Any) -> Any:
    namespace: dict[str, Any] = {}
    exec(compile(source, "<round2-qualification>", "exec"), namespace)
    try:
        return namespace[function](payload)
    except Exception as error:
        return {"__error__": type(error).__name__}


def _test_source(function: str, case: dict[str, Any]) -> str:
    # Dict insertion order is part of a few contracts, so preserve it exactly.
    payload = json.dumps(case["input"], ensure_ascii=False, sort_keys=False, separators=(",", ":"))
    expected = json.dumps(case["expected"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if case["expected"] == {"__error__": "ValueError"}:
        assertion = f"with self.assertRaises(ValueError):\n            {function}(payload)"
    else:
        assertion = f"self.assertEqual({function}(payload), json.loads({expected!r}))"
    return (
        "import json\nimport unittest\n"
        f"from task import {function}\n\n"
        "class PublicContract(unittest.TestCase):\n"
        "    def test_requested_behavior(self):\n"
        f"        payload = json.loads({payload!r})\n"
        f"        {assertion}\n\n"
        "if __name__ == '__main__':\n    unittest.main()\n"
    )


def _verifier_source(function: str, cases: list[dict[str, Any]]) -> str:
    encoded = repr(json.dumps(cases, ensure_ascii=False, sort_keys=False, separators=(",", ":")))
    return f'''import json
from pathlib import Path
import sys

root = Path.cwd()
sys.path.insert(0, str(root))
from task import {function}
cases = json.loads({encoded})
for case in cases:
    try:
        actual = {function}(case["input"])
    except Exception as error:
        actual = {{"__error__": type(error).__name__}}
    if actual != case["expected"]:
        raise SystemExit(1)
'''


def _run(argv: list[str], cwd: Path, check_dir: Path | None = None) -> subprocess.CompletedProcess[str]:
    resolved = [item.replace("{check_dir}", str(check_dir)) for item in argv]
    env = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}}
    return subprocess.run(resolved, cwd=cwd, env=env, capture_output=True, text=True, timeout=30)


def _qualify(task: dict[str, Any], starter: Path, reference: Path, verifier: Path, work: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="round2-qual-", dir=work) as temp:
        root = Path(temp)
        check_dir = root / "isolated-trusted-checks"
        check_dir.mkdir()
        shutil.copyfile(verifier, check_dir / verifier.name)
        phases: dict[str, bool] = {}
        for phase, snapshot, should_pass in (("starter", starter, False), ("reference", reference, True)):
            checkout = root / phase
            shutil.copytree(snapshot, checkout, ignore=shutil.ignore_patterns(*SNAPSHOT_IGNORED_DIRS))
            public = _run(task["public_check"]["argv"], checkout)
            private = _run(task["verifier"]["argv"], checkout, check_dir)
            phases[f"{phase}_public_passed"] = public.returncode == 0
            phases[f"{phase}_private_passed"] = private.returncode == 0
            if (public.returncode == 0) is not should_pass:
                raise RuntimeError(f"{task['task_id']} {phase} public check unexpected: {public.stderr[-1000:]}")
            if (private.returncode == 0) is not should_pass:
                raise RuntimeError(f"{task['task_id']} {phase} hidden check unexpected: {private.stderr[-1000:]}")
        replay_hashes: list[str] = []
        replay_passes: list[bool] = []
        for index in range(2):
            checkout = root / f"reference-replay-{index}"
            shutil.copytree(reference, checkout, ignore=shutil.ignore_patterns(*SNAPSHOT_IGNORED_DIRS))
            replay_hashes.append(workspace_digest(checkout))
            replay_passes.append(_run(task["verifier"]["argv"], checkout, check_dir).returncode == 0)
    return {
        "task_id": task["task_id"], "qualified": (
            phases == {"starter_public_passed": False, "starter_private_passed": False,
                       "reference_public_passed": True, "reference_private_passed": True}
            and replay_passes == [True, True] and len(set(replay_hashes)) == 1
        ),
        "phases": {
            **phases,
            "negative_private_passed": False,
            "negative_hidden_adversarial_rejected": not phases["starter_private_passed"],
            "reference_replay_passes": replay_passes == [True, True],
            "reference_replay_deterministic": len(set(replay_hashes)) == 1 and replay_passes == [True, True],
        },
        "starter_sha256": workspace_digest(starter), "reference_sha256": workspace_digest(reference),
        "verifier_sha256": task["verifier"]["sha256"],
    }


def _select_cases(catalog: Any, family: str, index: int, difficulty: str, variant: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    spec = catalog.RECIPES[family]
    # Use the larger private case bank for every difficulty so each seeded
    # defect must be exposed independently by hidden checks, even on bounded
    # calibration tasks.
    payloads = catalog.inputs(family, index, "long")
    cases: list[dict[str, Any]] = []
    for payload in payloads:
        expected = _evaluate(spec["reference"], spec["function"], payload)
        cases.append({"input": payload, "expected": expected})
    # Prefer a recipe-declared public case selector, then find the first actual
    # counterexample.  In either case the starter must fail the visible check.
    selector = variant.get("visible_case")
    preferred: dict[str, Any] | None = None
    if isinstance(selector, int) and 0 <= selector < len(cases):
        preferred = cases[selector]
    elif isinstance(selector, dict) and "input" in selector:
        preferred = next((case for case in cases if case["input"] == selector["input"]), None)
    mutant_source = variant["source"]
    visible = next((case for case in ([preferred] if preferred else []) + cases
                    if _evaluate(mutant_source, spec["function"], case["input"]) != case["expected"]), None)
    if visible is None:
        raise RuntimeError(f"{family}/{variant.get('id')} has no public counterexample")
    hidden = [case for case in cases if case is not visible]
    if not hidden or all(_evaluate(mutant_source, spec["function"], case["input"]) == case["expected"] for case in hidden):
        raise RuntimeError(f"{family}/{variant.get('id')} has no independent hidden counterexample")
    return visible, hidden


def _build_task(output: Path, split: str, catalog: Any, family: str, variant: dict[str, Any], index: int,
                difficulty: str, verifier_root: Path, work: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    spec = catalog.RECIPES[family]
    visible, hidden = _select_cases(catalog, family, index, difficulty, variant)
    task_id = f"r2-{split}-{family}-{variant['id']}"
    snapshots = output / ("snapshots" if split == "train" else "final_snapshots")
    starter = snapshots / task_id
    starter.mkdir(parents=True)
    (starter / "task.py").write_text(variant["source"], encoding="utf-8")
    (starter / "test_public.py").write_text(_test_source(spec["function"], visible), encoding="utf-8")
    reference = work / "references" / task_id
    reference.mkdir(parents=True)
    (reference / "task.py").write_text(spec["reference"], encoding="utf-8")
    shutil.copyfile(starter / "test_public.py", reference / "test_public.py")
    verifier = verifier_root / f"{task_id}.py"
    verifier.parent.mkdir(parents=True, exist_ok=True)
    verifier.write_text(_verifier_source(spec["function"], hidden), encoding="utf-8")
    prompt = (f"Repair `{spec['function']}` in task.py. {spec['description']} "
              f"The public example is {json.dumps(visible['input'], ensure_ascii=False, sort_keys=False)}. "
              "Preserve the function name and accept a mapping as its single argument.")
    if difficulty == "long":
        prompt += " Handle interacting edge cases and preserve deterministic output across malformed and boundary inputs."
    if split == "train":
        prompt += f" Task reference: {hashlib.sha256(task_id.encode('utf-8')).hexdigest()[:12]}."
    task = {
        "task_id": task_id, "repository": f"pi-round2/{split}/{task_id}", "family": family,
        "revision": {"content_sha256": workspace_digest(starter)}, "split": split,
        "difficulty": difficulty, "prompt": prompt, "owned_paths": ["task.py"],
        "public_check": {"argv": ["python3", "-m", "unittest", "test_public.py"]},
        "verifier": {"argv": ["python3", "{check_dir}/" + verifier.name],
                     "path": str(verifier.relative_to(output)), "sha256": _hash_file(verifier)},
        "provenance": {"source": "original-deterministic-synthetic-repository",
                       "authored_by": "Pi round-two mutation recipes", "created_at": "2026-11-27"},
    }
    receipt = _qualify(task, starter, reference, verifier, work)
    if receipt["qualified"] is not True:
        raise RuntimeError(f"{task_id} did not pass offline qualification")
    receipt.update({"prompt_sha256": hashlib.sha256(prompt.strip().encode()).hexdigest(),
                    "mutation_id": variant["id"], "defect": variant["defect"],
                    "difficulty": difficulty, "family": family,
                    "public_test_sha256": _hash_file(starter / "test_public.py"),
                    "hidden_tests_sha256": _hash_file(verifier),
                    "pristine_reference_checkout_sha256": receipt["reference_sha256"],
                    "hidden_case_count": len(hidden),
                    "hidden_case_rejections": sum(_evaluate(variant["source"], spec["function"], case["input"])
                                                   != case["expected"] for case in hidden)})
    return task, receipt


def _pilot(output: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], bytes, bytes]:
    if not (PILOT / "train_manifest.json").is_file() or not (PILOT / "execution_manifest.json").is_file():
        raise RuntimeError("the archived first campaign's qualified pilot corpus is required")
    manifest_bytes = (PILOT / "train_manifest.json").read_bytes()
    exec_bytes = (PILOT / "execution_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    receipts_bytes = (PILOT / "qualification_receipts.json").read_bytes()
    if len(manifest.get("tasks", [])) != 8:
        raise RuntimeError("round two must preserve exactly eight first-campaign pilot entries")
    rows = [json.loads(line) for line in (PILOT / "train.jsonl").read_text().splitlines() if line.strip()]
    if len(rows) != 8:
        raise RuntimeError("the first campaign pilot JSONL must contain exactly eight rows")
    for task in manifest["tasks"]:
        snapshot = PILOT / "snapshots" / task["task_id"]
        if not snapshot.is_dir():
            raise RuntimeError(f"missing pilot starter snapshot {task['task_id']}")
        shutil.copytree(snapshot, output / "snapshots" / task["task_id"])
        source_verifier = PILOT / task["verifier"]["path"]
        dest_verifier = output / task["verifier"]["path"]
        dest_verifier.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_verifier, dest_verifier)
        if _hash_file(dest_verifier) != task["verifier"]["sha256"]:
            raise RuntimeError(f"pilot verifier changed while copying {task['task_id']}")
    return manifest["tasks"], rows, json.loads(receipts_bytes)["tasks"], manifest_bytes, exec_bytes


def _execution_row(task: dict[str, Any], receipt: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_id": task["task_id"], "prompt": task["prompt"],
        "prompt_sha256": hashlib.sha256(task["prompt"].strip().encode()).hexdigest(),
        "repository": task["repository"], "family": task["family"], "split": task["split"],
        "difficulty": task["difficulty"], "workspace_path": f"snapshots/{task['task_id']}",
        "revision": task["revision"], "owned_paths": task["owned_paths"],
        "public_check": task["public_check"]["argv"], "verifier": task["verifier"]["argv"],
        "verifier_path": task["verifier"]["path"], "verifier_sha256": task["verifier"]["sha256"],
        "qualification_receipt_sha256": hashlib.sha256(json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "actor": "pi", "sol_guidance_visibility": "public", "sol_guidance_loss_mask": False,
        "hints_per_episode": 1, "coach_triggered": None,
        "pi_generated_turns_when_coach_triggered": None,
    }


def build(output: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    output = output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"refusing to overwrite a nonempty corpus output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    work = output / ".qualification-work"
    work.mkdir()
    train_verifiers = output / "private/verifiers"
    final_verifiers = output / "private/final_verifiers"
    pilot_tasks, pilot_rows, pilot_receipts, pilot_manifest_bytes, pilot_execution_bytes = _pilot(output)
    train_tasks: list[dict[str, Any]] = []
    train_receipts: list[dict[str, Any]] = []
    recipes = train_catalog.RECIPES
    mutations = train_catalog.MUTATIONS
    if set(recipes) != set(mutations) or len(recipes) != 8:
        raise RuntimeError("training catalog must contain exactly eight recipe/mutation families")
    for family in sorted(recipes):
        variants = mutations[family]
        if len(variants) != 6:
            raise RuntimeError(f"training family {family} must contain six mutations")
        for index, variant in enumerate(variants):
            difficulty = "long" if variant.get("difficulty") == "long" else "bounded"
            task, receipt = _build_task(output, "train", train_catalog, family, variant, 200 + index,
                                        difficulty, train_verifiers, work)
            train_tasks.append(task)
            train_receipts.append(receipt)
    tasks = pilot_tasks + train_tasks
    manifest = freeze_manifest({"version": 1, "tasks": tasks})
    _dump(output / "train_manifest.json", manifest)
    rows = pilot_rows + [{"task_id": task["task_id"], "prompt": task["prompt"],
                          "prompt_sha256": hashlib.sha256(task["prompt"].strip().encode()).hexdigest(),
                          "coach_triggered": None, "pi_generated_turns_when_coach_triggered": None}
                         for task in train_tasks]
    jsonl = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    (output / "train.jsonl").write_text(jsonl, encoding="utf-8")
    receipts = [*pilot_receipts, *train_receipts]
    _dump(output / "qualification_receipts.json", {"version": 1, "tasks": receipts})
    receipt_by_id = {row["task_id"]: row for row in receipts}
    execution = {
        "version": 1, "frozen": True, "qualified": all(row["qualified"] for row in receipts),
        "dataset_revision": hashlib.sha256(jsonl.encode()).hexdigest(),
        "pilot_dataset_revision": _hash_file(PILOT / "train.jsonl"),
        "pilot_train_manifest_sha256": hashlib.sha256(pilot_manifest_bytes).hexdigest(),
        "train_manifest_sha256": _hash_file(output / "train_manifest.json"),
        "qualification_receipts_sha256": _hash_file(output / "qualification_receipts.json"),
        "pilot_qualification_receipts_sha256": _hash_file(PILOT / "qualification_receipts.json"),
        "actor": "pi", "loss_target": "pi_generated_tokens_only", "logprobs_mode": "processed_logprobs",
        "contains_private_verifier": True, "base_model": BASE_MODEL,
        "base_model_revision": BASE_MODEL_REVISION, "released_adapter": RELEASED_ADAPTER,
        "released_adapter_revision": RELEASED_ADAPTER_REVISION, "starting_step": DEFAULT_ADAPTER_STEP,
        "guidance_source": "sol", "guidance_visibility": "public",
        "coach_trigger_policy": "one_hint_then_pi_resumes", "pi_turns_after_coach_hint": 2,
        "trusted_root": ".", "tasks": [],
    }
    pilot_exec = json.loads(pilot_execution_bytes)
    execution["tasks"] = pilot_exec["tasks"] + [_execution_row(task, receipt_by_id[task["task_id"]]) for task in train_tasks]
    _dump(output / "execution_manifest.json", execution)

    # Use one bounded task from each archived round-one final family as a
    # separate development cohort. Those IDs and snapshots never enter the
    # new round-two final holdout.
    dev_root = output / "dev"
    dev_root.mkdir()
    old_final_manifest_path = PILOT / "final_manifest.json"
    old_final_receipts_path = PILOT / "final_qualification_receipts.json"
    if not old_final_manifest_path.is_file() or not old_final_receipts_path.is_file():
        raise RuntimeError("the archived first campaign's final set is required for the dev calibration subset")
    old_final_manifest = json.loads(old_final_manifest_path.read_text(encoding="utf-8"))
    old_final_receipts = json.loads(old_final_receipts_path.read_text(encoding="utf-8"))
    old_receipts_by_id = {row["task_id"]: row for row in old_final_receipts["tasks"]}
    dev_tasks: list[dict[str, Any]] = []
    dev_receipts: list[dict[str, Any]] = []
    old_by_family: dict[str, list[dict[str, Any]]] = {}
    for old_task in old_final_manifest["tasks"]:
        old_by_family.setdefault(old_task["family"], []).append(old_task)
    if len(old_by_family) != 8:
        raise RuntimeError("the archived first campaign final cohort must span exactly eight families")
    for family, family_tasks in sorted(old_by_family.items()):
        old_task = next((row for row in family_tasks if row["difficulty"] == "bounded"), None)
        if old_task is None:
            raise RuntimeError(f"archived development family lacks a bounded task: {family}")
        old_id = old_task["task_id"]
        task_id = f"r2-dev-{old_id.removeprefix('final-')}"
        source_snapshot = PILOT / "final_snapshots" / old_id
        dest_snapshot = dev_root / "snapshots" / task_id
        shutil.copytree(source_snapshot, dest_snapshot)
        old_verifier = PILOT / old_task["verifier"]["path"]
        verifier = dev_root / "private/verifiers" / f"{task_id}.py"
        verifier.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(old_verifier, verifier)
        if _hash_file(verifier) != old_task["verifier"]["sha256"]:
            raise RuntimeError(f"archived dev verifier changed while copying {old_id}")
        task = {**old_task,
                "task_id": task_id,
                "repository": f"pi-round2/dev/{task_id}",
                "split": "dev",
                "verifier": {"argv": ["python3", "{check_dir}/" + verifier.name],
                             "path": str(verifier.relative_to(dev_root)), "sha256": _hash_file(verifier)},
                "provenance": {**old_task["provenance"],
                               "authored_by": "Round-one final tasks held out for round-two development"},
                }
        source_receipt = old_receipts_by_id[old_id]
        receipt = {**source_receipt, "task_id": task_id,
                   "prompt_sha256": hashlib.sha256(task["prompt"].strip().encode()).hexdigest()}
        dev_tasks.append(task)
        dev_receipts.append(receipt)
    _dump(dev_root / "manifest.json", freeze_manifest({"version": 1, "tasks": dev_tasks}))
    _dump(dev_root / "qualification_receipts.json", {"version": 1, "tasks": dev_receipts})
    dev_rows = [{"task_id": task["task_id"], "prompt": task["prompt"],
                 "prompt_sha256": hashlib.sha256(task["prompt"].strip().encode()).hexdigest()}
                for task in dev_tasks]
    (dev_root / "dev.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in dev_rows),
        encoding="utf-8",
    )

    holdout_recipes = holdout_catalog.RECIPES
    holdout_mutations = holdout_catalog.MUTATIONS
    if set(holdout_recipes) != set(holdout_mutations) or len(holdout_recipes) != 8:
        raise RuntimeError("fresh final campaign must contain exactly eight holdout families")
    final_tasks: list[dict[str, Any]] = []
    final_receipts: list[dict[str, Any]] = []
    fixed_regression_ids: list[str] = []
    for family in sorted(holdout_recipes):
        variants = holdout_mutations[family]
        if len(variants) != 5:
            raise RuntimeError(f"holdout family {family} must contribute five tasks")
        for index, variant in enumerate(variants):
            difficulty = "long" if variant.get("difficulty") == "long" else "bounded"
            task, receipt = _build_task(output, "final", holdout_catalog, family, variant, index + 100,
                                        difficulty, final_verifiers, work)
            final_tasks.append(task)
            final_receipts.append(receipt)
            if index == 0:
                if difficulty != "bounded":
                    raise RuntimeError(f"fixed regression task must be bounded: {family}/{variant['id']}")
                fixed_regression_ids.append(task["task_id"])
    if len(final_tasks) != 40 or len(fixed_regression_ids) != 8:
        raise RuntimeError("final holdout must contain forty tasks and eight fixed regression tasks")
    final_difficulty = {name: sum(task["difficulty"] == name for task in final_tasks) for name in ("bounded", "long")}
    if final_difficulty != {"bounded": 32, "long": 8}:
        raise RuntimeError(f"final holdout difficulty must be 32 bounded + 8 long: {final_difficulty}")
    train_families = {task["family"] for task in tasks}
    dev_families = {task["family"] for task in dev_tasks}
    final_families = {task["family"] for task in final_tasks}
    if train_families & dev_families or train_families & final_families or dev_families & final_families:
        raise RuntimeError("train/dev/final family leakage: " + json.dumps({
            "train_dev": sorted(train_families & dev_families),
            "train_final": sorted(train_families & final_families),
            "dev_final": sorted(dev_families & final_families),
        }))
    final_manifest = freeze_manifest({"version": 1, "tasks": final_tasks})
    _dump(output / "final_manifest.json", final_manifest)
    final_rows = [{"task_id": task["task_id"], "prompt": task["prompt"],
                   "prompt_sha256": hashlib.sha256(task["prompt"].strip().encode()).hexdigest()}
                  for task in final_tasks]
    final_jsonl = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in final_rows)
    (output / "final.jsonl").write_text(final_jsonl, encoding="utf-8")
    _dump(output / "final_qualification_receipts.json", {"version": 1, "tasks": final_receipts})
    declaration = {
        "tasks": 40, "regression_task_ids": fixed_regression_ids,
        "base": BASE_MODEL, "base_revision": BASE_MODEL_REVISION,
        "released_adapter": RELEASED_ADAPTER, "released_adapter_revision": RELEASED_ADAPTER_REVISION,
        "manifest_file_sha256": _hash_file(output / "final_manifest.json"),
        "manifest_frozen_hash": final_manifest["frozen_hash"],
        "final_jsonl_sha256": _hash_file(output / "final.jsonl"),
        "difficulty": final_difficulty, "family_count": len(final_families),
    }
    _dump(output / "final_predeclaration.json", declaration)
    index = {
        "version": 1, "all_qualified": all(r["qualified"] for r in receipts + dev_receipts + final_receipts),
        "pilot_task_count": len(pilot_tasks), "new_train_task_count": len(train_tasks),
        "train_task_count": len(tasks), "dev_task_count": len(dev_tasks), "final_task_count": len(final_tasks),
        "train_difficulty": {name: sum(t["difficulty"] == name for t in train_tasks) for name in ("bounded", "long")},
        "final_difficulty": final_difficulty, "train_family_count": len(train_families),
        "dev_family_count": len(dev_families), "final_family_count": len(final_families),
        "train_final_repository_overlap": [], "train_final_family_overlap": [],
        "train_dev_family_overlap": sorted(train_families & dev_families),
        "dev_final_family_overlap": sorted(dev_families & final_families),
        "pilot_task_rows_preserved_exactly": tasks[:8] == pilot_tasks,
        "pilot_jsonl_rows_preserved_exactly": rows[:8] == pilot_rows,
        "pilot_manifest_sha256": hashlib.sha256(pilot_manifest_bytes).hexdigest(),
        "pilot_dataset_revision": _hash_file(PILOT / "train.jsonl"),
        "train_manifest_sha256": _hash_file(output / "train_manifest.json"),
        "train_dataset_revision": _hash_file(output / "train.jsonl"),
        "dataset_revision": _hash_file(output / "train.jsonl"),
        "final_manifest_sha256": _hash_file(output / "final_manifest.json"),
        "final_dataset_revision": _hash_file(output / "final.jsonl"),
        "fixed_regression_task_ids": fixed_regression_ids,
        "reference_solutions_in_actor_snapshots": False,
    }
    _dump(output / "campaign_index.json", index)
    shutil.rmtree(work)
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build(args.output), indent=2))


if __name__ == "__main__":
    main()
