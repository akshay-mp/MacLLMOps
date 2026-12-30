"""FastMCP stdio server with mandatory stdout isolation and 2-tool surface."""

from __future__ import annotations

import logging
import os
import sys
from typing import Any

# Mandatory stdout guard BEFORE importing HF/OpenAI/MCP libs
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

try:
    from mcp.server.mcpserver import MCPServer as FastMCP  # type: ignore[import-not-found]  # noqa: E402
except ImportError:  # pragma: no cover
    from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]  # noqa: E402

from local_worker_mcp.config import WorkerConfig  # noqa: E402
from local_worker_mcp.db import LocalWorkerDB  # noqa: E402
from local_worker_mcp.sandbox import recover_dirty_tasks  # noqa: E402
from local_worker_mcp.worker import execute_scoped_task_impl, report_rescue_impl  # noqa: E402


def configure_stdio_logging(config: WorkerConfig) -> None:
    """Route all Python logs strictly to stderr and optional log file, never stdout."""
    config.log_path.parent.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stderr),
        logging.FileHandler(config.log_path, encoding="utf-8"),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def create_server(config: WorkerConfig | None = None) -> FastMCP:
    """Construct the 2-tool FastMCP server instance."""
    cfg = config or WorkerConfig.load()
    configure_stdio_logging(cfg)
    db = LocalWorkerDB(cfg.db_path)
    recovered = recover_dirty_tasks(db)
    if recovered:
        logging.getLogger(__name__).info("Recovered orphaned dirty tasks on startup: %s", recovered)

    mcp = FastMCP("local-worker-mcp")

    @mcp.tool()
    def execute_scoped_task(
        files: list[str],
        instruction: str,
        verify_cmd: str,
        read_only_files: list[str] | None = None,
        working_dir: str = ".",
        outer_verify_cmd: str | None = None,
        allow_test_edits: bool = False,
        expect_green_baseline: bool = False,
        max_attempts: int = 2,
        timeout_sec: int = 60,
    ) -> dict[str, Any]:
        """Delegate a bounded coding subtask to the local worker with deterministic verification."""
        return execute_scoped_task_impl(
            files=files,
            instruction=instruction,
            verify_cmd=verify_cmd,
            read_only_files=read_only_files,
            working_dir=working_dir,
            outer_verify_cmd=outer_verify_cmd,
            allow_test_edits=allow_test_edits,
            expect_green_baseline=expect_green_baseline,
            max_attempts=max_attempts,
            timeout_sec=timeout_sec,
            config=cfg,
            db=db,
        )

    @mcp.tool()
    def report_rescue(
        task_id: str,
        notes: str = "",
        frontier_model_tag: str = "",
    ) -> dict[str, Any]:
        """Record and verify a frontier fix for a failed local task so the local worker learns."""
        return report_rescue_impl(
            task_id=task_id,
            notes=notes,
            frontier_model_tag=frontier_model_tag,
            config=cfg,
            db=db,
        )

    return mcp


def run_stdio_server(config: WorkerConfig | None = None) -> None:
    """Run FastMCP over stdio."""
    server = create_server(config)
    server.run(transport="stdio")
