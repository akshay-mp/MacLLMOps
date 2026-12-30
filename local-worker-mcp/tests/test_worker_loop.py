"""Integration tests for 2-attempt worker loop, budget caps, report_rescue, and stdio."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from local_worker_mcp.config import WorkerConfig
from local_worker_mcp.db import LocalWorkerDB
from local_worker_mcp.eval_harness import evaluate_ood_abstention, sync_rescues_from_git
from local_worker_mcp.worker import ModelCallResult, execute_scoped_task_impl, report_rescue_impl


class FakeChatClient:
    """Deterministic fake OpenAI-compatible client for testing worker loop paths."""

    def __init__(self, responses: list[ModelCallResult]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
        reasoning_off: bool,
    ) -> ModelCallResult:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "reasoning_off": reasoning_off,
            }
        )
        return self._responses.pop(0)


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    return repo


def _cfg(tmp_path: Path) -> WorkerConfig:
    return WorkerConfig(
        db_path=tmp_path / "state.db",
        lock_dir=tmp_path / "locks",
        log_path=tmp_path / "server.log",
    )


def test_attempt1_fail_rollback_then_attempt2_pass(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    cfg = _cfg(tmp_path)
    db = LocalWorkerDB(cfg.db_path)

    bad_edit = (
        "<<<<<<< FULL_FILE calc.py\n"
        "def add(a, b):\n"
        "    return a * b\n"
        ">>>>>>> END_FULL_FILE"
    )
    good_edit = (
        "<<<<<<< FULL_FILE calc.py\n"
        "def add(a, b):\n"
        "    return a + b\n"
        ">>>>>>> END_FULL_FILE"
    )
    client = FakeChatClient(
        [
            ModelCallResult(
                text=bad_edit,
                finish_reason="stop",
                prompt_tokens=100,
                completion_tokens=20,
                ttft_ms=None,
                latency_sec=0.2,
            ),
            ModelCallResult(
                text=good_edit,
                finish_reason="stop",
                prompt_tokens=140,
                completion_tokens=22,
                ttft_ms=None,
                latency_sec=0.3,
            ),
        ]
    )

    res = execute_scoped_task_impl(
        files=["calc.py"],
        read_only_files=["test_calc.py"],
        instruction="Fix add(a, b) to return a + b.",
        verify_cmd=f"{sys.executable} -c \"import test_calc; test_calc.test_add()\"",
        working_dir=str(repo),
        config=cfg,
        db=db,
        client=client,
    )
    assert res["status"] == "passed"
    assert res["attempts_used"] == 2
    assert res["metrics"]["prompt_tokens"] == 240
    assert res["metrics"]["completion_tokens"] == 42
    assert "return a + b" in (repo / "calc.py").read_text(encoding="utf-8")
    assert db.get_dirty_tasks() == []


def test_output_truncated_and_null_tokens_preserved(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    cfg = _cfg(tmp_path)
    db = LocalWorkerDB(cfg.db_path)

    client = FakeChatClient(
        [
            ModelCallResult(
                text="<<<<<<< FULL_FILE calc.py\ndef add",
                finish_reason="length",
                prompt_tokens=None,
                completion_tokens=None,
                ttft_ms=None,
                latency_sec=0.5,
            ),
            ModelCallResult(
                text="<<<<<<< FULL_FILE calc.py\ndef add",
                finish_reason="length",
                prompt_tokens=None,
                completion_tokens=None,
                ttft_ms=None,
                latency_sec=0.5,
            ),
        ]
    )

    res = execute_scoped_task_impl(
        files=["calc.py"],
        instruction="Fix add",
        verify_cmd=f"{sys.executable} -c \"import test_calc; test_calc.test_add()\"",
        working_dir=str(repo),
        config=cfg,
        db=db,
        client=client,
    )
    assert res["status"] == "output_truncated"
    assert res["metrics"]["prompt_tokens"] is None
    assert res["metrics"]["completion_tokens"] is None
    # File rolled back cleanly
    assert "return a - b" in (repo / "calc.py").read_text(encoding="utf-8")


def test_upfront_budget_and_baseline_green_rejection(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    cfg = _cfg(tmp_path).model_copy(update={"max_base_input_tokens": 50})
    db = LocalWorkerDB(cfg.db_path)
    client = FakeChatClient([])

    res_budget = execute_scoped_task_impl(
        files=["calc.py"],
        instruction="Fix add function in calc.py",
        verify_cmd=f"{sys.executable} -c \"import test_calc; test_calc.test_add()\"",
        working_dir=str(repo),
        config=cfg,
        db=db,
        client=client,
    )
    assert res_budget["status"] == "rejected_out_of_budget"
    assert len(client.calls) == 0

    # Baseline already green rejection
    cfg2 = _cfg(tmp_path)
    (repo / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    res_green = execute_scoped_task_impl(
        files=["calc.py"],
        instruction="Refactor add",
        verify_cmd=f"{sys.executable} -c \"import test_calc; test_calc.test_add()\"",
        working_dir=str(repo),
        config=cfg2,
        db=db,
        client=client,
    )
    assert res_green["status"] == "rejected_baseline_already_green"


def test_fail_rollback_then_report_rescue_feeds_retrieval(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    cfg = _cfg(tmp_path)
    db = LocalWorkerDB(cfg.db_path)

    wrong = (
        "<<<<<<< FULL_FILE calc.py\n"
        "def add(a, b):\n"
        "    return 0\n"
        ">>>>>>> END_FULL_FILE"
    )
    client = FakeChatClient(
        [
            ModelCallResult(wrong, "stop", 50, 10, None, 0.1),
            ModelCallResult(wrong, "stop", 60, 10, None, 0.1),
        ]
    )
    verify_cmd = f"{sys.executable} -c \"import test_calc; test_calc.test_add()\""

    fail_res = execute_scoped_task_impl(
        files=["calc.py"],
        read_only_files=["test_calc.py"],
        instruction="Fix add(a, b) in calc.py to sum a and b",
        verify_cmd=verify_cmd,
        working_dir=str(repo),
        config=cfg,
        db=db,
        client=client,
    )
    assert fail_res["status"] == "failed_needs_rescue"
    assert "return a - b" in (repo / "calc.py").read_text(encoding="utf-8")

    # Frontier rescues by editing calc.py and calling report_rescue
    (repo / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    rescue = report_rescue_impl(
        task_id=fail_res["task_id"],
        notes="Use + instead of - in add()",
        config=cfg,
        db=db,
    )
    assert rescue["ok"] is True
    assert rescue["indexed"] is True

    # Reset calc.py and verify a follow-up task retrieves the rescue delta card
    (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    good = (
        "<<<<<<< FULL_FILE calc.py\n"
        "def add(a, b):\n"
        "    return a + b\n"
        ">>>>>>> END_FULL_FILE"
    )
    client2 = FakeChatClient([ModelCallResult(good, "stop", 90, 15, None, 0.1)])
    pass_res = execute_scoped_task_impl(
        files=["calc.py"],
        read_only_files=["test_calc.py"],
        instruction="Fix add(a, b) in calc.py to sum a and b",
        verify_cmd=verify_cmd,
        working_dir=str(repo),
        config=cfg,
        db=db,
        client=client2,
    )
    assert pass_res["status"] == "passed"
    assert pass_res["retrieved_rescue_ids"] == [rescue["rescue_id"]]
    assert "Use + instead of -" in str(client2.calls[0]["user_prompt"])

    # OOD abstention check against unrelated JSONL
    ood_file = tmp_path / "ood.jsonl"
    ood_file.write_text(
        '{"task_id": "HumanEval/0", "prompt": "def has_close_elements(numbers, threshold):", '
        '"entry_point": "has_close_elements"}\n',
        encoding="utf-8",
    )
    ood = evaluate_ood_abstention(db=db, config=cfg, ood_dataset_path=ood_file)
    assert ood["false_positive_triggers"] == 0


def test_sync_rescues_rejects_commits_touching_outside_files(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    cfg = _cfg(tmp_path)
    db = LocalWorkerDB(cfg.db_path)
    wrong = "<<<<<<< FULL_FILE calc.py\ndef add(a, b):\n    return 0\n>>>>>>> END_FULL_FILE"
    client = FakeChatClient(
        [
            ModelCallResult(wrong, "stop", 10, 10, None, 0.1),
            ModelCallResult(wrong, "stop", 10, 10, None, 0.1),
        ]
    )
    res = execute_scoped_task_impl(
        files=["calc.py"],
        instruction="Fix add",
        verify_cmd=f"{sys.executable} -c \"import test_calc; test_calc.test_add()\"",
        working_dir=str(repo),
        config=cfg,
        db=db,
        client=client,
    )
    assert res["status"] == "failed_needs_rescue"

    # Dirty commit touching an extra file outside task.files MUST be rejected
    (repo / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (repo / "unrelated.py").write_text("z = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "dirty fix"], cwd=repo, check=True, capture_output=True)

    sync_res = sync_rescues_from_git(db=db, config=cfg)
    assert sync_res["synced"] == []
    assert len(sync_res["rejected"]) == 1
    assert "outside task.files" in sync_res["rejected"][0]["reason"]


def test_stdio_server_import_emits_zero_stdout(tmp_path: Path) -> None:
    pkg_dir = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os; "
                f"os.environ['LOCAL_WORKER_DB_PATH'] = {str(tmp_path / 's.db')!r}; "
                f"os.environ['LOCAL_WORKER_LOG_PATH'] = {str(tmp_path / 's.log')!r}; "
                "from local_worker_mcp.server import create_server; "
                "srv = create_server(); "
                "assert srv is not None"
            ),
        ],
        cwd=str(pkg_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout == ""
