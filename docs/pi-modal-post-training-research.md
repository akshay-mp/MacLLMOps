# Next Pi adapter experiment from Hugging Face research

Researched **2026-11-27**. No paid jobs were started. Published results are source reports. Dollar allocations below are caps, not measured spend.

## Recommendation

Use the next **$100 Modal budget for one data-focused continuation experiment**. Keep Pi, the pinned Qwen3.8-27B base and released Pi adapter, and the existing async GRPO implementation. Admit a small, diverse set of tasks that the actual starting adapter sometimes solves. Reuse the existing verifier controls, add alternative-correct and shortcut controls where missing, and freeze a fresh evaluation before training. Do not spend this budget on more steps over the same easy task distribution.

The intended learning intervention is **training-data admission and coverage**. Async GRPO, the 0.1 tool-efficiency bonus, and increasing rollout width have already been exercised locally. This proposal also resets the warm start to the release and uses a fresh benchmark, so it tests a new candidate against the release. It is not an isolated causal estimate of filtering's effect.

A historical check supports screening. Use each task's first complete eight-attempt group as its screen, then inspect only later groups. The 14 initially mixed tasks produced mixed correctness in 22/38 later groups (58%). The other 42 produced it in 22/113 (19%). Together, later groups were mixed in 44/151 (29%). But half those later mixed groups came from outside the initially selected set. **Keep an exploration quota and refresh difficulty estimates.** These are evolving-policy training outcomes, not a prospective control experiment or evidence of holdout coding gains. They were computed from the [native training receipt](../runs/pi-modal/round2/native-run-result.json), grouping by numeric `group_id` and retaining complete, single-task, binary-scored groups.

## Proposed $100 protocol

| Phase | Maximum allocation | Concrete output / gate |
| --- | ---: | --- |
| Screen | $15 | 16 initially validated training candidates × four independent uncoached Pi attempts. Expand to eight attempts for uncertain candidates only while funds permit. Report outcomes, costs and family coverage. |
| Train | $45 | One continuation, staged at a small complete checkpoint. Continue only if development evidence and remaining cost support it. Maximum 24 updates, not an obligation to reach 24. |
| Evaluate | $18 | One frozen 40-task paired cohort. Same harness, coach settings, sampling, limits and arm order policy. Report first-attempt Pi separately from coached workflow and Sol fallback. |
| Reserve | $22 | Cold starts, workers, billing lag and bounded infrastructure retries. Unused funds remain unused. |
| **Total** | **$100** | Includes all Modal resources, not GPU runtime alone. |

1. **Offline preparation.** Audit the civil-time failure concentration for verifier/instruction defects. Also audit ambiguous historical evaluation contracts without rewriting old scores. For example, meeting-feedback instructions discuss normalizing message whitespace/ignoring invalid rows while their checker expects numeric-message coercion. Assemble fresh repair tasks from Mac-harness sessions or merged PRs, preserving pre-fix snapshots and verifiable post-fix contracts, with no family dominating. Published HF training tasks are not novel to their adapter. Final-benchmark trajectories must not become demonstrations. Select fresh development and final repository/task families before observing the next candidate. Keep historical final tasks as regressions. They are no longer untouched tests. Aim for the 40 final examples to cover at least 20 families with at most two variants each, retaining 32 bounded/eight long tasks. If that coverage cannot be produced and validated, narrow the claim rather than silently reuse a tuned test set.
2. **Freeze identities and screen.** Start from the released step-160 adapter. Both historical candidates instead started from a one-update smoke checkpoint. Use its pinned base and tokenizer, Pi version, thinking-off setting and training sampling. Run qualification without coaching so it measures the first-attempt trainable policy. Preserve all pass/fail and infrastructure outcomes. Four attempts are a noisy screen, not a true difficulty estimate. As an experimental choice, allocate roughly three quarters of training sampling to currently mixed tasks and one quarter to validated exploratory tasks from underrepresented families. Refresh difficulty only from training outcomes. Seek at least eight mixed prompts across four distinct families as an illustrative admission gate. Sixteen initial candidates may not suffice. Use new candidates or rescreen within the same $15 cap. If the gate cannot be met, stop and revise the corpus. Do not spend the training allocation automatically.
3. **Keep the method fixed.** Retain the current learning rate, LoRA configuration, shaped reward and exact-token capture safeguards. Declare a new experiment/corpus mode explicitly: the legacy expanded-corpus validator preserves the original eight pilot tasks, so a fresh admission policy needs a deliberate implementation path, not a weakened legacy check. Keep pilot tasks as integrity checks if they fail the new learning-value screen.
4. **Stage one candidate.** Save an early complete checkpoint, evaluate it only on development tasks, and report correctness contrast, tool use and cost per mixed group alongside reward. Continue only when the projected total fits the remaining phase cap and the development guards remain acceptable. Freeze one candidate using that development rule before opening final results. Do not run a checkpoint/LR/reward sweep against final tasks.
5. **Use the existing promotion gate.** Require at least two net new verified Pi fixes, no loss on passing regressions, and the agreed token/time limits. Retain confidence intervals and family-level outcomes. Forty tasks still support only a small exploratory claim. If the gate fails, keep the released adapter and publish the negative result.

## Local evidence behind that choice

Both local continuations failed promotion against the **released Pi adapter**, not against unadapted Qwen. The base revision is `37561816e66b5b9153b1b64c10968c18c1e6f4a0`. Released adapter revision is `41396a9f14d9c1a1bf5bee4fb89e9dddadaeae7e`.

| Local comparison | Released adapter | Candidate | Discordant pairs | Result |
| --- | --- | --- | --- | --- |
| First campaign, 40 tasks | 37 verified fixes | 36 | 2 candidate-only / 3 release-only | Not promoted. One passing regression lost |
| Round two, fresh 40 tasks | 29 verified fixes | 28 | 4 candidate-only / 5 release-only | Not promoted. One passing regression lost. Median workflow-time ratio 1.169 |

These are the reports' Qwen-fix outcomes under the configured guided workflow. They are not standalone first-attempt accuracy or evidence of improvement. The existing final cohorts each have eight families with five variants. Forty rows do not provide forty independent families. See [first report](../runs/pi-modal/campaign/final-pair/paired-reconciled.json), [round-two report](../runs/pi-modal/round2/final-pair/paired-reconciled.json).

Recounting round-two `episode_provenance` gives **207 complete, numerically scored groups of eight**, with 133 all-pass, 16 all-fail and only 58 mixed binary-correctness groups (28.0%). Across numerically scored episodes, 22 of 56 tasks always passed. This is the verifier's binary outcome, not the shaped training reward. Efficiency differences can still differentiate an all-correct group. The evidence suggests weak correctness contrast and uneven coverage. It does not prove zero training gradient. See [native training receipt](../runs/pi-modal/round2/native-run-result.json).

The existing term “qualified” establishes task/verifier integrity, including starter/reference, negative and deterministic replay checks. It does **not** establish intermediate difficulty for the current policy. See [round-two builder](../fixtures/pi_modal/round2/build_campaign.py), [continuation builder](../fixtures/pi_modal/continuation/build_continuation.py). Build on those controls rather than duplicating them.

## What the recent HF sources add

### November 20: qualify task difficulty, then train inside the real harness

HF's [harness-adapters-at-scale article](https://huggingface.co/blog/harness-adapters-at-scale), by Younes Belkada and colleagues, describes four/eight-attempt difficulty screening. Of 442 scored tasks, 171 had mixed outcomes. The others always passed or always failed. Its filter comparison used **OpenCode**, Qwen3.8-27B, 32 tasks per arm and up to 50 steps on eight H200s. That is methodological support for qualification, not a measured Pi gain or a $100 recipe.

The same article introduces task generation with Tasksmith, controls that accept valid alternatives and reject known-wrong solutions, repository balancing, and adapter merging. For our Pi-only, thinking-off use, its specialist remains preferable to its merged super-adapter. Merging is a separate inference candidate, not evidence that further training will help. Its reported 0.1 efficiency bonus and async trainer are already present locally.

Re-screen against our warm start and balance families. Defer bulk generation, three-harness training and super-adapter search.

The [released Pi adapter card](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted) reports 39.5% → 55.8% on 86 paired Terminal-Bench 2.1 tasks and 39.2% → 64.7% on SWE-bench Pro's hard 51, one attempt per task. Step 160 was selected using SWE-bench Pro and 18 Terminal-Bench tasks. The remaining 68 Terminal-Bench tasks report 39.7% → 55.9%. Its four-way thinking comparison instead intersects 83 tasks. Keep those denominators and selection roles separate. Our local baseline already contains that published adaptation.

### November 23: validate the claim as well as the grader

Avijit Ghosh, Ben Burtenshaw and Irene Solaiman's [agentic-evaluation guide](https://huggingface.co/blog/agentic-evals) recommends a narrow capability claim, reference/no-op/shortcut controls, trace inspection and explicit versioning. Its worked example has eight Raman-spectrum **development** tasks, not a general coding test set.

Our claim should be verified bounded repository repair. Inspect semantic failures and ambiguous instructions before labeling them policy failures. Preserve existing controls, add a different valid solution and a plausible shortcut where those have not been checked, and retain family-level reporting. A higher reward on training examples does not establish deployment improvement.

### November 13: measure useful rollout work, not just optimizer steps

The HF TRL team's [AsyncGRPO stable article](https://huggingface.co/spaces/trl-lib/async-grpo-stable) explains queue/concurrency metrics and filtering equal-reward groups. Its speed comparison is **Qwen3.5-2B on DeepMath**, one run per method, two H200s for 45 minutes, with 215 async versus 87 synchronous steps. It is not a Pi/Qwen3.8 speed prediction. It also discusses merged versus adapter-only weight transfer and their generation tradeoff.

Record mixed binary groups per dollar, rollout wait, generated-token throughput and billed resources. Keep local numerical/token-capture checks. Defer weight-sync and trainer-version changes to a separate pilot.

### November 26: trained communication is interesting, but not a coding result

Ben Burtenshaw and Kashif Rasul's [training-swarms article](https://huggingface.co/blog/training-swarms) uses four logical agents sharing **Qwen3-0.6B** on private-number aggregation. The original run used one trainer plus seven rollout H200s. Checkpoint 75 solved **26/32 held-out problems**. Its 37.4% token reduction is a training-window measurement, with no retained held-out token-efficiency measurement. The two-GPU walkthrough is a different, shorter run. The article's roughly $50 HF Jobs estimate is not a Modal quote.

The task requires communication, so it cannot establish an advantage over a single agent on ordinary coding. A later coaching study should compare Sol-guided Pi with an extra independent Pi attempt at matched aggregate tokens/cost. Defer swarm training because it supplies no evidence of Pi repair gains.

### November 3: MOPD is a different training stack

Sergio Paniego's [MOPD article](https://huggingface.co/blog/sergiopaniego/mopd-trl) describes a student generating outputs while domain-specific teachers provide token-level supervision. It uses TRL's `AsyncDistillationTrainer`. This differs from concatenating LoRA updates. Defer it until we have qualified teachers and a teacher-serving budget.

### A concrete fallback: SFT on complete agent traces

The current first-party [TRL agent-trace SFT example](https://raw.githubusercontent.com/huggingface/trl/main/examples/sft_agent_traces/README.md) trains **Qwen3.5-2B** on successful **Qwen3.5-397B-A17B/OpenCode** data-analysis conversations. Its 473-trace model scores 33.3% on 144 eval tasks and 34.4% on 163 test tasks. The corresponding base scores are 7.6% and 5.5%. Training excludes shared source datasets, not merely repeated questions. Those numbers do not transfer to Qwen3.8/Pi. This example's publication date was not established here. It is a current implementation reference, not labeled a November post.

If screening finds mostly all-fail skill gaps, first collect complete verified Pi conversations across diverse training families, with messages, tools, tool arguments/results and assistant-loss masks. Our saved episode summaries alone are not SFT training traces. Validate serialization and licensing before a small SFT pilot. Do not reconstruct missing conversations from outcome summaries.

The November 18 DaisyRose and fine-tuning-time posts are hosted on HF but authored under RadixArk and Dharma-AI respectively. They were not treated as HF-team experimental evidence for this decision.

## Cost interpretation

At research time, [Modal's public price](https://modal.com/pricing) is $0.001736 per B200-second. **Two B200s cost $12.4992/hour for GPU time alone**. Thus $45 buys at most 3.60 hours of that pair before CPU, memory, sandbox, load-time and storage charges. This arithmetic is not a runtime prediction. Set a shorter resource/time envelope after including workers and startup. Reconcile delayed billing before releasing another phase.

The round-two receipt records **4,826.4 training seconds**, while `gpu_cost_ceiling_usd: 74.9952` and `planned_known_cost_usd: 84.6152` are limits/estimates. Neither is measured spend. The app-attributed billing snapshot records $19.51213109 for the native job plus $2.94219294 for its isolated workers, **$22.45432403 combined**, distinct from calibration and other training apps. The final paired report reconciles **$6.14008757** against an $18 reservation. Per-episode shared-endpoint cost remains unmeasured. See [native receipt](../runs/pi-modal/round2/native-run-result.json), [billing snapshot through 06:00 UTC](../runs/pi-modal/round2/billing-through-0600.json), [paired report](../runs/pi-modal/round2/final-pair/paired-reconciled.json), [paired billing receipt](../runs/pi-modal/round2/final-pair/modal-pair-receipt.json). Past lightweight-task cost does not establish the cost of fresh repository tasks.
