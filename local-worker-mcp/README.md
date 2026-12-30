# `local-worker-mcp`

Isolated local-first MCP execution worker with failure capture, corpus-size-safe SQLite FTS5 rescue retrieval, and causal `git worktree` benchmarking.

## Why It Exists

Small local coding models on 48GB Apple Silicon (such as `Qwen3-Coder-30B-A3B-Instruct-4bit`) fail when fed entire repositories or unbounded retry loops, while fine-tuning MLX LoRA adapters on small rescue sets (~30 samples) causes overfitting and regression.

`local-worker-mcp` keeps work bounded and adapts non-parametrically first:
1. A frontier orchestrator delegates scoped subtasks (`execute_scoped_task`) with explicit files and a deterministic `verify_cmd`.
2. The local worker executes up to 2 attempts with atomic pre-task snapshots, immutable-test guards, and process-group verifier reaping.
3. On failure, clean rollback runs and the frontier orchestrator calls `report_rescue(task_id, notes)` after fixing the bug.
4. Verified rescues are distilled into `<=200`-token delta cards and indexed in SQLite FTS5 (`unicode61`) with a corpus-size-safe abstention gate.
5. MLX LoRA weight distillation is gated to Phase 2 until `verified_rescues >= 200` and Arm 1 retrieval lift plateaus (`< 2.0pp` over two consecutive checkpoints).

## 3-Step Quickstart

```bash
# 1. Install into isolated uv environment
cd local-worker-mcp
uv sync --extra dev

# 2. Start local OpenAI-compatible server (e.g., mlx_lm.server on 48GB Mac)
# mlx_lm.server --model mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit --port 8080

# 3. Verify CLI & telemetry DB
uv run local-worker status
```

### MCP Client Config (`stdio`)

```json
{
  "mcpServers": {
    "local-worker": {
      "command": "uv",
      "args": ["run", "--directory", "/ABS/PATH/TO/local-worker-mcp", "local-worker", "serve"]
    }
  }
}
```

## Benchmarking & Causal Evaluation

```bash
# Mine single-focus bug-fix commits passing the test-patch split gate
uv run local-worker mine /path/to/repo --output manifest.jsonl --limit 45

# Run causal walk-forward Arm 0 (raw) vs Arm 1 (retrieval) + OOD abstention check
uv run local-worker eval manifest.jsonl --ood-dataset-path /path/to/humanevalpack/data
```
