# Pi adapter training and repair skill report

The released Pi adapter remains the preferred Modal baseline. Three separate Modal experiments performed real LoRA optimization, but each candidate finished one verified repair behind the released adapter on its own 40-task final comparison. The earlier Mac MLX adapter also regressed on its complete frozen comparison. Better training throughput and more informative rewards did not establish better coding performance.

These are distinct experiments, not one cumulative training run. This report separates optimizer progress, first-attempt correctness, Sol-guided workflow correctness, utilization, and observed provider compute charges. Its narrow coding tasks do not establish general repository performance.

## Earlier Mac MLX pilot

The local Qwen 3.8 pilot completed 200 optimizer updates with eight validation checkpoints, successful adapter reload, and unchanged base weights. It trained 7,295,488 scalar parameters across 124 tensors and 62 LoRA targets. Peak MLX allocator memory was 20.067 GB. Process RSS and electricity cost were unmeasured. The synthetic corpus contained 240 episodes across 48 families, split by family into training, validation, and test sets. Its 200 training episodes and 200 optimizer updates were different counts. Neither meant 200 independent repository repairs.

On the frozen local HumanEvalPack Python repair protocol, base performance was **155/164**, versus **147/164** with the adapter. All tasks completed without infrastructure failures. The paired result was zero adapter wins, eight losses, and 156 ties. The smaller synthetic holdout had four adapter wins, one loss, and fourteen ties on nineteen scorable pairs, with one base timeout leaving the comparison incomplete. Neither supports promotion over the complete-suite regression. This is a local protocol, not an official leaderboard result. See [MLX pilot results](~/Personal/inference/qwen27b-lab/finetune/mlx_adapter/PILOT_RESULTS.md).

## Modal training

Modal used the pinned Qwen/Qwen3.8-27B base and the published `harness-hub/Qwen3.8-27B-pi-adapted` release. This baseline was already adapted for Pi. Native training used two B200 GPUs, one for vLLM inference and one for the learner, with Pi executing coding edits in isolated CPU Sandboxes. Token capture, log probabilities, trusted verification, and LoRA updates were exercised rather than simulated.

The method follows Hugging Face's [harness-adapter recipe](https://huggingface.co/blog/harness-adapters-at-scale) and the pinned [TRL OpenEnv capture contract](https://raw.githubusercontent.com/huggingface/trl/v1.18.0/examples/async_grpo_harbor/README.md). Group-relative optimization compares independently sampled attempts at the same task. Main training used eight attempts per group. Sol hints and task/tool context were loss-masked, while Pi-generated completion tokens supplied the learning targets. This adapts the method to our own tasks and infrastructure, without reproducing HF's benchmark gains.

| Experiment | Starting adapter | Actual optimizer progress | Reported training time |
|---|---|---:|---:|
| Initial smoke | Published release `dbefd8e4…` | 1 update | 3,734.41 s |
| Round 1 | Smoke `6b6fdb95…`, fresh optimizer | 24 updates | 15,790.21 s |
| Round 2 | Same smoke, fresh optimizer | 24 updates | 4,826.40 s |
| Round 3 | Published release again | 4 updates, then 7 additional updates | 1,432.33 + 1,889.48 s |

Rounds 1 and 2 independently branched from the same one-update smoke adapter. Their final hashes begin `0be4e039…` and `655dae47…`. Round 3 initially stopped at update four because all development arms failed during capture registration, leaving correctness unmeasured. Recovery restored the saved optimizer, scheduler, RNG, and generation position. The repaired development gate tied at 8/8 for each arm, permitting continuation to total update eleven. Its final adapter begins `6f627291…`. Recovery time includes development gating.

Warm-start receipts verify exact adapter tensor matching, changed adapter weights, and unchanged base weights. The native field `trainable_parameters: 512` counts named trainable tensors. The smoke used binary correctness reward. Main phases added a bounded tool-efficiency bonus to verified correctness.

Primary receipts are [smoke](<workspace>/runs/pi-modal/campaign/pilot-run-result.json), [Round 1](<workspace>/runs/pi-modal/campaign/continuation-run-result.json), [Round 2](<workspace>/runs/pi-modal/round2/native-run-result.json), and [Round 3 recovery](<workspace>/runs/pi-modal/round3/recovery-native-run-result.json).

## Screening and engineering goodput

Round 1 used 48 training tasks across eight families at rollout width eight. Round 2 used 56 tasks across sixteen families at width twelve, selected through a live 8/12/16 sweep. Signal-bearing groups per second were 0.01259, 0.02468, and 0.01274 respectively. A separate A100 capacity test selected width four, measuring 0.04687 verified tasks per second versus 0.01661 and 0.02421 at widths one and two. Final evaluation ran four task pairs concurrently, distinct from twelve simultaneous training rollouts and eight samples per reward group.

Round 3 screened the released adapter without coaching before training. A frozen bank contained sixteen initial tasks and eight harder reserves. The screen completed 79 independent attempts, with 62 verified successes and 17 graded failures. Eight tasks across five families had mixed outcomes, satisfying admission. Eighteen tasks had enough scored evidence for the training pools. The training sampler allocated approximately 75% to mixed tasks and 25% to exploration. See [screen receipt](<workspace>/runs/pi-modal/round3/screen/difficulty-screen.json).

Round 1 to Round 2 engineering measurements improved.

| Post-first-update median | Round 1 | Round 2 |
|---|---:|---:|
| Optimizer step wall time | 612.7 s | 175.2 s |
| Waiting for rollouts | 583.9 s | 148.2 s |
| Generated rollout tokens per second | 180.6 | 304.3 |
| Learner trained tokens per wall second | 82.1 | 242.3 |

Sampled rollout-GPU utilization stayed near 89%, while sampled learner utilization rose from 3.69% to 8.4%. In the [Round 3 recovery window](<workspace>/runs/pi-modal/round3/recovery-gpu-samples.csv), 68 observations per GPU averaged 86.96% on inference and 7.43% on the learner. Peak sampled memory was 146,376 and 166,428 MiB respectively. PyTorch recorded 124.37 GiB peak allocated and 155.67 GiB reserved on the learner. These windows include loading and are not pure training averages. Corpus, concurrency, and harness settings changed together. See [performance comparison](<workspace>/runs/pi-modal/round2/native-performance-comparison.json) and [GPU samples summary](<workspace>/runs/pi-modal/round2/native-gpu-sample-summary.json).

Using complete eight-sample groups at one task and policy version, mixed groups were 187/935 in Round 1, 54/186 in Round 2, and 73/151 in Round 3. These establish training signal, while held-out transfer remained unimproved.

## Verified coding results

Each round used its own frozen forty-task final cohort. Scores across rows are not directly comparable difficulty measures. “First attempt” means independently verified before a coach hint. “Workflow” includes one bounded Sol hint after a failed public check, followed by another Pi attempt. Sol did not replace Pi as the coding actor, and none of these successful workflow results were Sol fallbacks.

| Final comparison | First attempt, release → candidate | Guided successes added | Final workflow, release → candidate |
|---|---:|---:|---:|
| Round 1 | 31 → 27 | 6 → 9 | 37/40 → 36/40 |
| Round 2 | 19 → 16 | 10 → 12 | 29/40 → 28/40 |
| Round 3 | 39 → 37 | 1 → 2 | 40/40 → 39/40 |

Candidate-only versus release-only wins were 2 versus 3, 4 versus 5, and 0 versus 1. Protected baseline-passing tasks lost one result in each of the first two rounds and none in Round 3. Candidate-to-baseline median token ratios on shared successes were 0.936, 1.046, and 1.146 across 34, 24, and 39 pairs. Workflow-time ratios were 0.943, 1.169, and 1.109 across forty pairs each. Round 1's efficiency benefit did not offset its correctness regression. Round 3's baseline ceiling limited room for improvement.

Round 3's lost repair illustrates a public-check gap. For `axes=[["x"]], offset=0, limit=0`, the contract requires `rows=[]`, `total=1`, and `next_offset=0` because rows remain. The candidate passed its public check but returned `next_offset=None`. Replaying the saved candidate and released-adapter patches reproduced that difference.

Final cohort manifests were frozen before use. Round 3 specifically separated training, development, and final cohorts. Development informed continuation and is therefore not a final test. These small, family-related comparisons use one scored workflow per task and arm, sometimes preceded by infrastructure retries. They do not establish performance on independent real-repository repairs. See the reconciled paired reports for [Round 1](<workspace>/runs/pi-modal/campaign/final-pair/paired-reconciled.json), [Round 2](<workspace>/runs/pi-modal/round2/final-pair/paired-reconciled.json), and [Round 3](<workspace>/runs/pi-modal/round3/final-pair/paired-reconciled.json), plus the [Round 3 visual summary](<workspace>/runs/pi-modal/round3/results-at-a-glance.png).

## Spend and accounting coverage

The original campaign and Round 2 shared authorization of $220 for training and $30 for benchmarks. The final provider billing window closed at 11:00 UTC on 27 November 2026.

| Campaign | Training | Benchmarking | Total observed compute |
|---|---:|---:|---:|
| Original | $88.4144 | $7.0618 | $95.4762 |
| Round 2 | $25.1182 | $7.0074 | $32.1256 |
| Shared envelope total | $113.5326 | $14.0692 | $127.6019 |

The original total covers 39 of 42 identified dedicated apps. Three lacked visible billing rows and are not asserted to cost zero. Round 2 covers all fifteen identified apps, including $0.8673 for its skill A/B.

Round 3's separate $100 authorization used **$19.87302473** in metered app charges across all eight dedicated apps. Screening cost $0.98779779, training and development $16.57262382, and the final pair $2.31260312. Training includes $7.36986567 for the parent segment and $9.20275815 for recovery. Shared reserve use was zero. The difference from the authorized ceiling is $80.12697527. See [final Round 3 billing](<workspace>/runs/pi-modal/round3/billing-final.json).

The [historical cost registry](<workspace>/runs/pi-modal/historical-app-costs.json) totals **$147.47489230** across all rounds, counting each app once. These are observed gross app-resource charges, including attributed network use, rather than an invoice or account balance. Shared storage, local power, and Codex subscription allocation remain unmeasured. The ceiling difference is not verified account credit. An exact-ID check confirmed all 65 named apps stopped, with zero active containers. The local study server, listener, lease, and owned keep-awake assertion were also released.

## Repair skill experiments and use

The older 1,574-byte skill came from 27 retained successful train-only Sol hint records across four tasks, with 23/27 from one fixture. The record excluded held-out data but did not retain all scored retries. It suggested preserving order, input contracts, and source representation, without proving reusable benefit. Its native eight-pair A/B scored 6/8 without the skill and 3/8 with it, adding about 141 generated tokens and 21.8 worker seconds per task. No live hint was used in those sixteen arms. See [skill A/B](<workspace>/runs/pi-modal/round2/skill-campaign/skill-ab.json).

A new 802-byte, 100-word variant was tested on six local Qwen pairs, comprising four authored cases and two upstream cases. Control passed 5/6 and treatment 4/6. Treatment generated 7,234 versus 5,332 output tokens, used 36 versus 30 tools, and took 138.33 versus 110.60 actor seconds. All twelve first public checks passed, again showing why full verification matters. One seed, six cases, cache effects, and a local four-bit conversion prevent general performance claims or equivalence with cloud candidate weights. See the [six-case pilot README](<workspace>/runs/skills/repair-from-failure-pilot/20261127-local-qwen-six/README.md) and [frozen tested bytes](<workspace>/runs/skills/repair-from-failure-pilot/20261127-local-qwen-six/frozen-skill.md).

The canonical [skill](<workspace>/skills/repair-from-failure/SKILL.md) is now a separately frozen 430-byte, 47-word recovery cue. Its [two-case follow-up README](<workspace>/runs/skills/repair-from-failure-pilot/20261127-screened-followup/README.md) and [summary](<workspace>/runs/skills/repair-from-failure-pilot/20261127-screened-followup/summary.json) record **0/2 eligible cases and zero cue or retry calls**. The [predeclared activation rule](<workspace>/runs/skills/repair-from-failure-pilot/20261127-screened-followup/protocol.json) required an owned-code edit and a failed immutable public behavioral check matching a frozen marker. Hidden grades and infrastructure alone could not activate it. One patch passed public checks but failed private checks. The other exhausted twelve admitted calls without an owned-code change. Neither triggered treatment, leaving efficacy and incremental overhead unmeasured. The follow-up used eighteen admitted initial calls plus one cap rejection, on new tasks from the two upstream projects already represented in the first pilot. It added no repository diversity. The [distillation receipt](<workspace>/runs/skills/repair-from-failure-distillation.json) preserves both versions and evidence hashes.

For explicit optional use, start Pi with the skill path.

```sh
pi --skill <workspace>/skills/repair-from-failure/SKILL.md
```

Then invoke `/skill:repair-from-failure` with the failed repair and available run result. Keep the released adapter as default. Treat the skill as an experimental recovery aid, while preserving the original failure, trusted verification, and the distinction between a functioning training pipeline and a better coding model.
