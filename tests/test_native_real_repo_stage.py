from __future__ import annotations

import json
import importlib.util
from pathlib import Path
import os
import pytest
import shutil
import subprocess
import sys

from pi_modal.modal_worker import _validate_source_scope
from pi_modal.training import (
    TrainingPreflightError,
    make_real_repo_config,
    preflight_cloud_training,
)

_SCRIPT = (Path(__file__).resolve().parents[1] / "runs" / "pi-modal"
           / "real-repo-calibration-01" / "native" / "prepare_transfer_stage.py")
_SPEC = importlib.util.spec_from_file_location("prepare_transfer_stage", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_STAGE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_STAGE)
DEFAULT_CORPUS = _STAGE.DEFAULT_CORPUS
TASK_IDS = _STAGE.TASK_IDS
prepare = _STAGE.prepare
sha256 = _STAGE.sha256


@pytest.fixture(scope="module")
def staged_transfer(tmp_path_factory: pytest.TempPathFactory):
    output = tmp_path_factory.mktemp("real-repo-native") / "prepared"
    receipt = prepare(DEFAULT_CORPUS, output)
    return output, receipt


def _pinned_transfer_python() -> str | None:
    selected = os.environ.get("PI_REAL_REPO_TEST_PYTHON") or shutil.which("python3.11")
    if not selected:
        return None
    if not Path(selected).is_file() or not os.access(selected, os.X_OK):
        raise AssertionError("PI_REAL_REPO_TEST_PYTHON must point to an executable Python 3.11")
    check = subprocess.run(
        [selected, "-c", "import importlib.metadata as m, sys; "
         "assert sys.version_info[:2] == (3, 11); "
         "assert all(m.version(n) == v for n, v in "
         "{'pytest':'7.4.4','numpy':'1.24.4','pandas':'1.5.3','asgiref':'3.7.2'}.items())"],
        text=True, capture_output=True, check=False,
    )
    if check.returncode:
        return None
    return selected


def test_transfer_stage_is_full_actor_safe_and_candidate_only(staged_transfer) -> None:
    output, receipt = staged_transfer

    assert receipt["status"] == "candidate_only_release_calibration_required"
    assert receipt["training_eligible"] is False
    assert set(receipt["task_ids"]) == set(TASK_IDS)
    assert receipt["repositories"] == ["django/django", "pydata/xarray"]
    assert not (output / "train.jsonl").exists()
    assert not (output / "qualification_receipts.json").exists()
    assert (output / "environment" / "wheelhouse.sha256.json").is_file()
    assert len(receipt["wheelhouse_files"]) == len(
        json.loads((output / "environment" / "wheelhouse.sha256.json").read_text())
        ["platforms"]["linux-x86_64"]["packages"]
    )

    for item in receipt["tasks"]:
        task_id = item["task_id"]
        actor_root = output / "actor" / task_id
        trusted = output / "trusted" / task_id
        assert actor_root.is_dir()
        assert (actor_root / ".pi-calibration" / "check.sh").is_file()
        assert (actor_root / ".pi-calibration" / "test_public.py").is_file()
        assert (actor_root / ".pi-calibration" / "task.md").is_file()
        assert not (actor_root / "task.json").exists()
        assert not (actor_root / "private").exists()
        assert (trusted / "score.py").is_file()
        assert (trusted / "regression-tests.patch").is_file()
        assert not list(actor_root.rglob("*.patch"))
        assert not any(path.is_symlink() for path in actor_root.rglob("*"))
        assert sha256(trusted / "score.py") == item["private_verifier_sha256"]

        task = json.loads((DEFAULT_CORPUS / task_id / "task.json").read_text())
        selected, frozen_scope = _validate_source_scope(actor_root, task, task["allowed_paths"])
        assert frozen_scope == task["source_scope"]
        assert selected
        assert len(selected) <= task["source_scope"]["max_files"]
        assert all(path.endswith(".py") for path in selected)

    saved_receipt = json.loads((output / "stage-manifest.json").read_text())
    assert saved_receipt == receipt


def test_real_transfer_public_and_private_checks_with_pinned_environment(staged_transfer, tmp_path: Path) -> None:
    python = _pinned_transfer_python()
    if python is None:
        pytest.skip(
            "requires PI_REAL_REPO_TEST_PYTHON or PATH python3.11 with the frozen "
            "pytest/numpy/pandas/asgiref versions; run the separately selectable "
            "integration test after recreating corpus/transfer/environment"
        )
    output, receipt = staged_transfer
    for item in receipt["tasks"]:
        task_id = item["task_id"]
        actor_root = output / "actor" / task_id
        trusted = output / "trusted" / task_id
        # Exercise both staged grader entry points on the real upstream tree.
        # The upstream fix is used only on a disposable copy outside actor/.
        fixed = tmp_path / f"fixed-{task_id}"
        shutil.copytree(actor_root, fixed)
        solution = (DEFAULT_CORPUS / task_id / "private" / "solution.patch").read_text()
        applied = subprocess.run(
            ["patch", "-p1"], cwd=fixed, input=solution, text=True,
            capture_output=True, check=False,
        )
        assert applied.returncode == 0, applied.stdout + applied.stderr
        environment = {**os.environ, "PYTHON": python}
        public = subprocess.run(
            ["/bin/sh", str(fixed / ".pi-calibration" / "check.sh"), str(fixed)],
            cwd=fixed, env=environment, text=True, capture_output=True, check=False,
        )
        assert public.returncode == 0, public.stdout + public.stderr
        hidden = subprocess.run(
            [python, str(trusted / "score.py"), str(fixed)],
            cwd=fixed, env=environment, text=True, capture_output=True, check=False,
        )
        assert hidden.returncode == 0, hidden.stdout + hidden.stderr
        assert json.loads(hidden.stdout).get("verified") is True


def test_real_repo_training_config_keeps_fresh_release_budget_and_gate(tmp_path: Path) -> None:
    config = make_real_repo_config()
    assert config.experiment_mode == "real_repo_release_v1"
    assert config.gpu == "B200"
    assert config.group_size == 4
    assert config.max_steps == 8
    assert config.max_runtime_hours == 1.5
    assert config.planned_known_total_usd <= config.phase_budget_usd

    try:
        preflight_cloud_training(config, env={})
    except TrainingPreflightError as error:
        assert "content-addressed readiness receipt" in str(error)
    else:
        raise AssertionError("real-repo run unexpectedly passed without its evidence/budget gate")
