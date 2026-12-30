## Local Worker Delegation Rule (`local-worker-mcp`)

For bounded, single-step Python edits with a deterministic verification command (e.g., `pytest tests/test_x.py -q`), prefer delegating execution to `execute_scoped_task`:

1. Keep `files` minimal (1–4 target files) and pass supporting interfaces/tests in `read_only_files`.
2. Provide an exact, fast `verify_cmd` that fails before the edit (or set `expect_green_baseline=true` for refactors).
3. If `execute_scoped_task` returns `status == "failed_needs_rescue"`, fix the files directly and **immediately call `report_rescue(task_id, notes="<1-line root cause>")`** once tests pass so the fix is indexed for future local tasks.
4. Never delegate large multi-file architectural rewrites to the local worker; handle those directly.
