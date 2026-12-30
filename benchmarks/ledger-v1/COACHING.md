# Ledger-v1 coaching guide

## What the runs show

These runs measure repair of existing model drafts. They do not measure blank-slate delivery.

| Replay | Result |
| --- | --- |
| Stockroom transfer | No-note and operator-note arms both passed one Scheduler milestone and scored 15/15 on the independent grader. |
| Ledger live pilot and guided resume | No new accepted snapshot. The best guided draft scored 3/16 externally. |
| Focused Ledger replay | Ordinary scored 2/16, automatic coach scored 13/16, and the Codex-note arm scored 13/16 with the original seed unchanged. No arm passed its Scheduler gate. |
| Narrow Ledger repair | A separate worker passed the public date probe and original CLI check when each was rerun independently. The full independent grade stayed 13/16. |
| Offline suite | 173 pytest tests and 143 unittest tests passed. |

The Stockroom arms show that the existing draft could be repaired with or without a note. The single Ledger replay shows a higher independent score in the auto-coach arm, while its Scheduler milestone still failed. These runs do not establish a coaching benefit. Receipts and run conditions follow below.

The harness can ask the configured local model for a short diagnostic hint after a failed check when a worker retry is available. The coach receives a bounded, sanitized failure summary and selected owned-file context. It has no tools and cannot edit the project. Frozen Scheduler milestone checks decide acceptance and promotion. Independent Ledger and Stockroom graders score whole-task behavior outside that gate.

## Run with or without coaching

From the repository root, use the same state directory for a run and its resume.

```sh
python3 -m harness run "Implement the Ledger-v1 reconciliation CLI" \
  --project /path/to/working-project --state-dir /path/to/state --run-id ledger-coached
```

Automatic coaching is enabled by default. Run a matched control with this option.

```sh
python3 -m harness run "Implement the Ledger-v1 reconciliation CLI" \
  --project /path/to/working-project --state-dir /path/to/state --run-id ledger-control --no-coach
```

When a run is blocked at a known milestone, resume it with one bounded operator note.

```sh
python3 -m harness resume ledger-coached --state-dir /path/to/state \
  --milestone reconcile-cli --guidance "Check competing fallback candidates before assigning matches."
```

Guided resume requires both flags and a saved milestone checkpoint. Guidance is limited to 1200 UTF-8 bytes. It is explicit operator input, not a coach response. Keep run IDs and state directories distinct for independent comparisons. Preserve the same run and state directory when resuming.

## Scope and telemetry

The Ledger goal and frozen external checks define behavior for one-to-one reference and fallback reconciliation, explicit ambiguity, strict input validation, and continuing JSONL processing. Keep private held-out cases and expected outputs out of prompts.

Model-session records distinguish `diagnostic-coach` sessions from critic retries and worker calls. A `run --guidance` note is counted under `operator_guidance.run_input_count`. Targeted resume guidance is counted there and recorded as a Scheduler `operator_correction` intervention. These counts track supplied guidance, not manual code edits. Compare frozen and held-out grades, retries, tools, model calls, elapsed time, and interventions across matched controls.

## Historical seed and limits

The strongest earlier Qwen delivery scored 14/16 external checks across 9/11 cases. It incorrectly resolved competing fallback payments and duplicate payment references instead of reporting ambiguity. That run blocked after an intermediate accepted scheduler snapshot and did not produce a final accepted Ledger implementation. A later best rejected draft scored 13/16 and accepted the non-ISO date `2024-1-1`. See [campaign evidence](RESULTS.md) and the frozen [public contract](goal.txt). These scores are seed history, not results for this coaching feature or a controlled coaching comparison.

## Stockroom transfer replay

On 2026-11-25, Qwen/OpenCode ran two serial Scheduler attempts on the same pre-existing rejected Stockroom draft. A public sandbox check reproduced the failed-reservation regression. After an insufficient two-SKU order, available stock changed from A=3, B=1 to A=1, B=0. The no-note arm and the note-only arm each repaired the bounded atomic-reservation milestone and passed the Scheduler check. Both had automatic coaching disabled. The note-only arm received the public correction recorded in `operator-correction.txt`.

| Arm | Worker time | Model calls | Tools | Retries | Scheduler interventions | Independent grade |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No note | 51.18 s | 7 | 6 | 0 | 0 | 15/15 |
| Note only | 57.53 s | 9 | 9 | 0 | 0 | 15/15 |

Across both arms there were 2 worker attempts, 16 model calls, 15 tool calls, no tool errors, and no Scheduler-recorded interventions. The note-only arm received Codex-authored guidance based on the public reproduction. It was not an automatic coach response. No user had to edit code or intervene. The independent Stockroom grader ran after each session, outside the Scheduler gate. Each accepted snapshot matched its independently graded candidate artifact byte for byte.

This matched transfer trial measured repair of an existing rejected draft. Each arm made one attempt, so equal grades do not establish a coaching benefit. The [trial receipt](../../.state/benchmarks/coaching-v1/stockroom-transfer/trial-results.json), [preflight and seed hash](../../.state/benchmarks/coaching-v1/stockroom-transfer/prepared.json), and [Codex-authored note](../../.state/benchmarks/coaching-v1/stockroom-transfer/operator-correction.txt) record the setup. The [no-note checkpoint](../../.state/benchmarks/coaching-v1/stockroom-transfer/uncoached/scheduler-run/checkpoint.json), [candidate](../../.state/benchmarks/coaching-v1/stockroom-transfer/uncoached/candidate-artifact/stockroom.py), and [independent grade](../../.state/benchmarks/coaching-v1/stockroom-transfer/uncoached/external-grade.json) and the [note-only checkpoint](../../.state/benchmarks/coaching-v1/stockroom-transfer/note-only/scheduler-run/checkpoint.json), [candidate](../../.state/benchmarks/coaching-v1/stockroom-transfer/note-only/candidate-artifact/stockroom.py), and [independent grade](../../.state/benchmarks/coaching-v1/stockroom-transfer/note-only/external-grade.json) contain the arm details.

## Ledger live pilot and guided resume

The uncontrolled Qwen pilot started from a prior accepted intermediate Ledger snapshot graded 14/16 across 9/11 cases. Its known misses were competing fallback payments and duplicate payment references. The first invocation made three worker attempts, including two automatic retries, two invalid coach calls, 29 model calls, and 27 tool calls in 437.88 s. A guided resume added a Codex-authored correction and received one automatic coach suggestion. That worker took 68.49 s with 6 calls and 8 tools. The resume invocation used 7 model calls and 8 tools in 149.03 s including startup. The Scheduler recorded one operator-correction intervention and created no accepted snapshot.

Across both invocations there were four worker attempts, two automatic retries, three coach sessions, 36 model calls, 35 tool calls, and one Scheduler intervention. The best guided draft scored 3/16 independently. It emitted four responses and then exited with a missing `BANK-A` key error. A generated critic check also failed before evaluating behavior because it called `reconcile.reconcile(rows)`, which is incompatible with the public JSONL CLI. A separate resume request with a changed setting was interrupted before dispatch and restored byte-identically. The pilot and guided recovery were not a controlled comparison.

The [pilot summary](../../.state/benchmarks/coaching-v1/experiment-summary.json), [seed grade](../../.state/benchmarks/coaching-v1/public-diagnosis/accepted-grade.json), [guided draft grade](../../.state/benchmarks/coaching-v1/public-diagnosis/guided-best-rejected-grade.json), [grader process receipt](../../.state/benchmarks/coaching-v1/public-diagnosis/guided-best-rejected-grade-process.json), [pre-guidance checkpoint](../../.state/benchmarks/coaching-v1/public-diagnosis/pilot-pre-guidance-checkpoint.json), and [restoration record](../../.state/benchmarks/coaching-v1/protocol-amendment-002.json) hold the evidence. Independent grades are post-session diagnostics. Scheduler acceptance uses pinned milestone checks.

## Focused matched Ledger replay

Three serial Qwen arms retried the same archived attempt-2 Ledger draft with the same public goal, focused Scheduler check, and independent frozen grader. Codex manually staged that draft into each attempt capsule because the normal safety policy declines reusing a rejected draft that was already reused. This replay covered one milestone. No arm passed its Scheduler gate or created an accepted snapshot.

| Arm | Worker time | Model calls | Tools | Tool errors | External grade |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary, no coach or note | 73.67 s | 10 | 9 | 0 | 2/16, protocol failure after 2 replies |
| Automatic coach | 55.34 s | 6 | 7 | 0 | 13/16 |
| Codex-authored note | 81.50 s | 10 | 13 | 3 | 13/16, candidate unchanged from seed |

Across the three worker attempts there were 210.51 s of worker time, 26 model calls, 29 tool calls, 3 tool errors, and no Scheduler-recorded interventions. The Codex-note condition was a Codex-authored run input. The auto-coach arm still failed reference-mismatch fallback, duplicate-reference handling, and duplicate payment-reference handling. The Codex-note arm left the seed unchanged. A public sandbox probe found the seed and all three arm artifacts accept invalid-width `2024-1-1`, accept `2024-01-01`, and continue to the next valid JSONL request.

See the [replay preparation](../../.state/benchmarks/coaching-v1/replay/prepare.py), [focused manifest](../../.state/benchmarks/coaching-v1/replay/source/focused-manifest.json), [shared attempt-2 seed](../../.state/benchmarks/coaching-v1/replay/source/reconcile-attempt-2.py), [public date probe](../../.state/benchmarks/coaching-v1/replay/public-date-results.json), and arm receipts for [ordinary](../../.state/benchmarks/coaching-v1/replay/arms/ordinary/outcome/arm-result.json), [automatic coach](../../.state/benchmarks/coaching-v1/replay/arms/auto-coach/outcome/arm-result.json), and [Codex note](../../.state/benchmarks/coaching-v1/replay/arms/codex-correction/outcome/arm-result.json).

## Narrow date repair and critic replay

After the matched replay, a separate worker received a public correction and a one-function milestone for `_parse_date`. It changed only `reconcile.py`. The public probe rejected `2024-1-1`, accepted `2024-01-01`, and processed the next JSONL request. When rerun independently, the original CLI check also passed. The independent full grade remained 13/16 across 8/11 cases. The helper did not run a full Scheduler promotion, and no full-run snapshot was accepted. The worker took 19.95 s with 3 model calls and 2 tools. The invocation including startup took 91.54 s. It received one Codex-authored correction. The correction changed message specificity and added a generic instruction to use the verifier and make the requested edit, so it does not isolate message specificity.

A separate critic replay exposed that the previous auto-generated critic check used a private Python call for the public JSONL task. In a fresh request, the critic attempted a file read in prose despite having no file-access tool, then returned no structured check. The harness rejected the response. This verified malformed-check rejection, not a usable critic check. The fresh model session took 8.03 s with one request and no tool calls.

The [date-repair worker receipt](../../.state/benchmarks/coaching-v1/replay/followup/attempt-001/worker-receipt.json), [public probe](../../.state/benchmarks/coaching-v1/replay/followup/attempt-001/public-date-result.json), [independently rerun CLI check](../../.state/benchmarks/coaching-v1/replay/followup/attempt-001/original-target-gate-result.json), and [independent full grade](../../.state/benchmarks/coaching-v1/replay/followup/attempt-001/frozen-grade.json) record the repair. The [critic replay result](../../.state/benchmarks/coaching-v1/replay/critic-repair-transfer-corrected/replay-evidence.json) and [model session](../../.state/benchmarks/coaching-v1/replay/critic-transfer-runtime-sessions/33f2954d9fa04954b8416859c43344da/session-result.json) record the critic response. The [combined comparison receipt](../../.state/benchmarks/coaching-v1/replay/final-comparison.json) records startup, calibration, and arm limitations.

## Why PyBot is relevant

The [PyBot field report supplied for this project](https://huggingfaceswarms-scaling-swarms.hf.space/) and [PyBot repository](https://github.com/huggingface/pybot) describe a different multi-agent system and report its own evaluation results. Those results motivate repeated external evaluation, but do not measure this local coaching feature.

For local experimentation, Legion documents [local execution](https://github.com/huggingface/legion/blob/main/docs/local.md) and [OpenAI-compatible model endpoints](https://github.com/huggingface/legion/blob/main/docs/open-models.md). A local model must satisfy the endpoint and tool-call requirements of the chosen adapter. Its [design notes](https://github.com/huggingface/legion/blob/main/docs/design.md) describe harness adapters, so direct OpenCode worker support should not be assumed. [Msgboard](https://github.com/huggingface/msgboard) provides coordination infrastructure. It is not itself an OpenCode worker adapter. Evaluate any integration with the same frozen checks and telemetry.
