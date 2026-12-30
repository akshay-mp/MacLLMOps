# Stockroom v1 trial results

## Primary harness runs

Each model received the same public goal in its own empty project through the normal CLI, using the shipped Phase 1 policy and frozen inputs. There were no prompt repairs, hand-written manifests, resumes, or harness changes during either primary run. The frozen run protocol and source hashes are in [protocol.json](../../.state/benchmarks/stockroom-v1/protocol.json).

| Model | Delivery score | CLI wall time | Planner sessions / requests | Plan retries | Task worker / critic | Task tool calls |
|---|---:|---:|---:|---:|---|---:|
| Qwen | 0/15 | 252.06 s | 2 / 5 | 1 automatic plan retry | None dispatched | 0 |
| Inkling | 0/15 | 359.98 s | 2 / 6 | 1 automatic plan retry | None dispatched | 0 |

The scores mean **no `stockroom.py` was delivered**, so all 15 cases were scored as unavailable delivery. They do not measure task-worker implementation ability: neither run reached a stockroom worker or critic. There were **0 manually initiated retries** to the primary CLI. Inkling’s wall time includes **224.42 s** of separate coding admission; that admission time is not task-generation time. Planner requests, retries, tool calls, coding admission, and full CLI wall time are separate scopes.

Receipts: [Qwen run](../../.state/benchmarks/stockroom-v1/qwen-blind-01/receipt.json), [Qwen grade](../../.state/benchmarks/stockroom-v1/qwen-blind-01/grade.json), [Qwen error](../../.state/benchmarks/stockroom-v1/qwen-blind-01/result.err), [Qwen model sessions](../../.state/live/runs/stockroom-v1-qwen-blind-01-qwen/model-sessions.jsonl); [Inkling run](../../.state/benchmarks/stockroom-v1/inkling-blind-01/receipt.json), [Inkling grade](../../.state/benchmarks/stockroom-v1/inkling-blind-01/grade.json), [Inkling error](../../.state/benchmarks/stockroom-v1/inkling-blind-01/result.err), [Inkling model sessions](../../.state/live/runs/stockroom-v1-inkling-blind-01-inkling/model-sessions.jsonl).

## Benchmark validation

The public goal is [goal.txt](goal.txt); the frozen black-box grader is [grade.py](grade.py). The 15 equally weighted scenarios exercise independent service behaviors, including receipt idempotence, expiry boundaries, FEFO/tie-breaking, atomic reservations, cancellation, restart durability, and a competing-process race. Frozen SHA-256 values are recorded in the protocol: goal `0c7535e9b3fdca8b1bd3fd42a43b70b249387ef70622b2330f7af17959b7dac7`; grader `14a6f8776b724a0d902a4d3a8da3299a13a0f6ce3f04e07fa5ac6309844414db`.

- The reference implementation passed **15/15**: [reference receipt](../../.state/benchmarks/stockroom-v1/validation/reference.json).
- A deliberate FEFO/tie-break mutant passed **14/15**, with the intended ordering case failing: [mutant receipt](../../.state/benchmarks/stockroom-v1/validation/fefo-mutant-final.json).

## Context and controls

Prior width-1 coding admission used eight small bounded coding jobs repeated twice. Qwen and Inkling each passed **16/16** in that narrowly scoped replay. That supports the admission decision for small coding work; it does not predict planner-to-worker delivery on this stockroom goal. See the [Qwen replay](../../.state/live/runs/stockroom-v1-qwen-blind-01-qwen/coding-replay/invocations/20261125T141343-149455fd47/summary.json) and [Inkling admission record](../../.state/live/runs/stockroom-v1-inkling-blind-01-inkling/coding-capacity.json). The later Inkling direct-worker run used a fresh **10.47 s** warm admission of **5 requests / 5 tool calls**; the older **86/86** admission totals are not part of that invocation.

**Direct-worker controls are separate from the primary results.** Both fresh workers received only the public goal, had only `stockroom.py` writable, and ran once with no task retry or human fix. The grader returned **0/15 delivery** for each artifact:

| Model | Frozen grade | Worker time | End-to-end | Model requests | Tool calls / errors | Reproduced first failure |
|---|---:|---:|---:|---:|---:|---|
| Qwen | 0/15 | 145.84 s | 316.71 s | 10 | 9 / 2 | First valid `receive` raises `NameError` for undefined `NONCE` at line 111; its insert also names a nonexistent `nonce` column. |
| Inkling | 0/15 | 79.86 s | 147.22 s | 11 | 9 / 1 | SQLite rejects the schema at creation: `order` is used as an unquoted SQL column name. |

Both first failures were independently reproduced in ordinary Python and inside the sandboxed grader. The remaining scenarios depend on successful initial receipt, so these cascades do not establish that every operation is independently broken. For Inkling, the **10.47 s** current warm gate (5 requests / 5 tool calls) is separate from worker time; its historical 86/86 coding admission is excluded from this run. The saved Qwen [control receipt](../../.state/live/worker-controls/stockroom-v1/stockroom-v1-qwen-blind-01-qwen/20261125T142307Z-7977985c/control-result.json), [grade](../../.state/benchmarks/stockroom-v1/qwen-blind-01/direct-worker-grade.json), and [artifact](../../.state/live/worker-controls/stockroom-v1/stockroom-v1-qwen-blind-01-qwen/20261125T142307Z-7977985c/artifact/stockroom.py) are linked. Inkling’s [control receipt](../../.state/live/worker-controls/stockroom-v1/requalification-v1/stockroom-v1-inkling-blind-01-inkling/20261125T142954Z-ef8f0d48/control-result.json), [grade](../../.state/benchmarks/stockroom-v1/inkling-blind-01/direct-worker-grade.json), and [artifact](../../.state/live/worker-controls/stockroom-v1/requalification-v1/stockroom-v1-inkling-blind-01-inkling/20261125T142954Z-ef8f0d48/artifact/stockroom.py) are linked. The two earlier Inkling setup attempts remain recorded: [profile fingerprint mismatch](../../.state/benchmarks/stockroom-v1/inkling-blind-01/control-setup-1.json) and [driver `refresh` keyword error](../../.state/benchmarks/stockroom-v1/inkling-blind-01/requalified-worker-cli.json); neither started a task worker.

**Next experiment:** keep the harness frozen; try a small milestone-only planner payload with the critic authoring checks separately, then require a runtime smoke that launches the service and completes one `receive`/`available` exchange before accepting worker output. Retest on another held-out task.
