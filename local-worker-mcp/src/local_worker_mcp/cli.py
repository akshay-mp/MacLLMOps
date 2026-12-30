"""Typer CLI for serving MCP, checking status, syncing rescues, mining, and eval."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from local_worker_mcp.config import WorkerConfig
from local_worker_mcp.db import LocalWorkerDB
from local_worker_mcp.eval_harness import (
    evaluate_ood_abstention,
    format_eval_markdown,
    mine_repo_commits,
    run_eval_manifest,
    sync_rescues_from_git,
)
from local_worker_mcp.server import run_stdio_server

app = typer.Typer(
    name="local-worker",
    help="Local-first MCP worker with failure capture, FTS5 rescue retrieval, and causal eval.",
    no_args_is_help=True,
)
console = Console()


def _load_cfg_and_db(db_path: Optional[Path]) -> tuple[WorkerConfig, LocalWorkerDB]:
    cfg = WorkerConfig.load()
    if db_path is not None:
        cfg = cfg.model_copy(update={"db_path": db_path})
    return cfg, LocalWorkerDB(cfg.db_path)


@app.command()
def serve(
    db_path: Optional[Path] = typer.Option(None, help="Override SQLite state.db path."),
) -> None:
    """Start the FastMCP stdio server."""
    cfg = WorkerConfig.load()
    if db_path is not None:
        cfg = cfg.model_copy(update={"db_path": db_path})
    run_stdio_server(cfg)


@app.command()
def status(
    db_path: Optional[Path] = typer.Option(None, help="Override SQLite state.db path."),
) -> None:
    """Display task telemetry, verified rescues, and Phase 2 MLX LoRA gate status."""
    cfg, db = _load_cfg_and_db(db_path)
    summary = db.get_status_summary(
        phase2_min_rescues=cfg.phase2_min_rescues,
        plateau_pp=cfg.phase2_plateau_pp,
    )

    table = Table(title="local-worker-mcp Status")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")
    table.add_row("DB Path", str(cfg.db_path))
    table.add_row("Local Model", cfg.model)
    table.add_row("Base URL", cfg.base_url)
    table.add_row("Total Tasks", str(summary["total_tasks"]))
    table.add_row("Passed Tasks", str(summary["passed_tasks"]))
    table.add_row(
        "Verified Rescues",
        f"{summary['verified_rescues']} / {summary['phase2_min_rescues']}",
    )
    table.add_row("Phase 2 Plateau Met", str(summary["phase2_plateau_met"]))
    table.add_row("Phase 2 MLX LoRA Unlocked", str(summary["phase2_lora_unlocked"]))
    console.print(table)


@app.command("sync-rescues")
def sync_rescues(
    repo_path: Optional[Path] = typer.Option(None, help="Filter failed tasks to this repo."),
    db_path: Optional[Path] = typer.Option(None, help="Override SQLite state.db path."),
) -> None:
    """Recover unrescued failed tasks from strictly file-scoped git commits."""
    cfg, db = _load_cfg_and_db(db_path)
    res = sync_rescues_from_git(
        db=db,
        config=cfg,
        repo_filter=str(repo_path.resolve()) if repo_path else None,
    )
    console.print_json(json.dumps(res))


@app.command()
def mine(
    repo_path: Path = typer.Argument(..., help="Target Python git repository to mine."),
    output: Path = typer.Option(Path("manifest.jsonl"), help="Output frozen JSONL manifest."),
    limit: int = typer.Option(50, help="Maximum qualifying commits to admit."),
    pytest_cmd: str = typer.Option("pytest", help="Pytest executable/command inside repo."),
    scan_commits: int = typer.Option(400, help="Maximum recent commits to scan."),
) -> None:
    """Mine single-focus historical bug-fix commits passing the test-patch split gate."""
    admitted = mine_repo_commits(
        repo_path=repo_path,
        output_path=output,
        limit=limit,
        pytest_cmd=pytest_cmd,
        scan_commits=scan_commits,
    )
    console.print(f"Admitted {len(admitted)} qualifying tasks -> {output}")


@app.command("eval")
def eval_cmd(
    manifest_path: Optional[Path] = typer.Argument(
        None, help="Frozen JSONL manifest from `local-worker mine`."
    ),
    db_path: Optional[Path] = typer.Option(None, help="Override SQLite state.db path."),
    output_dir: Path = typer.Option(Path("eval_runs"), help="Directory for JSONL eval traces."),
    ood_dataset_path: Optional[Path] = typer.Option(
        None,
        help="Optional external HumanEvalPack data dir/file to measure OOD false-positive rate.",
    ),
    ood_only: bool = typer.Option(
        False,
        help="Run only the fast OOD abstention check without invoking the local LLM.",
    ),
    arms: str = typer.Option(
        "arm0_raw,arm1_retrieval",
        help="Comma-separated arms to execute: arm0_raw,arm1_retrieval",
    ),
) -> None:
    """Run causal git-worktree Arm 0 vs Arm 1 benchmark and/or OOD abstention check."""
    cfg, db = _load_cfg_and_db(db_path)

    if ood_only:
        if ood_dataset_path is None:
            raise typer.BadParameter("--ood-dataset-path is required with --ood-only")
        ood = evaluate_ood_abstention(db=db, config=cfg, ood_dataset_path=ood_dataset_path)
        console.print_json(json.dumps(ood))
        return

    if manifest_path is None:
        raise typer.BadParameter("manifest_path is required unless --ood-only is set")

    arm_tuple = tuple(a.strip() for a in arms.split(",") if a.strip())
    summary = run_eval_manifest(
        manifest_path=manifest_path,
        db=db,
        config=cfg,
        output_dir=output_dir,
        arms=arm_tuple,
        ood_dataset_path=ood_dataset_path,
    )
    console.print(format_eval_markdown(summary))
