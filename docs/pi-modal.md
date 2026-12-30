# Sol-guided Pi on Modal

The `pi_modal` package adds a separate run path for pinned Pi tasks, an authenticated Qwen endpoint, and checkpoint evaluation. The existing local OpenCode harness keeps its own commands and state. [Implementation package](../pi_modal/)

## Offline verification

From the project root, validate the example task and inspect the training envelope.

```sh
python3 -B -m pi_modal validate fixtures/pi_modal/manifest.json \
  --workspace fixtures/pi_modal/basic_repo
python3 -B -m pi_modal.training --dry-run --gpu B200 --group-size 4
python3 -B -m pytest -q tests/test_pi_modal*.py
```

The sample catalog contains one real repair exercise. The starter and public tests are in `fixtures/pi_modal/basic_repo`. The independent verifier lives in the separate `private` directory and is pinned by SHA-256. Add qualified tasks to a frozen catalog before using it for a capacity or promotion run. Keep repository families separated across training, development, and final splits.

## Use the frozen endpoint

The serving module declares one vLLM replica with pinned model and adapter revisions. Its CPU gateway validates the lease before invoking the private GPU class through Modal RPC. The gateway exposes `/v1/models` and `/v1/chat/completions`, and the GPU can scale down to zero. The base is `Qwen/Qwen3.8-27B` at `37561816e66b5b9153b1b64c10968c18c1e6f4a0`. The released step-160 adapter is `harness-hub/Qwen3.8-27B-pi-adapted` at `41396a9f14d9c1a1bf5bee4fb89e9dddadaeae7e`. Set those pins as `PI_MODAL_BASE_REVISION` and `PI_MODAL_BASELINE_REVISION`. Start with `qwen38-pi-baseline` for calibration. Pass the training receipt's relative `PI_MODAL_CANDIDATE_ADAPTER_PATH` and 64-character `PI_MODAL_CANDIDATE_ADAPTER_SHA256` to add the checkpoint from the private volume. Set a high-entropy `PI_MODAL_LEASE_SECRET` in the trusted deploy process and choose a fixed UTC shutdown deadline. [Modal endpoint implementation](../pi_modal/modal_serving.py)

Issue a single-model lease from a trusted shell containing `PI_MODAL_LEASE_SECRET`. Use the same UTC deadline as the endpoint. The command writes a mode-0600 file and prints the expiry and model scope. Rotate the file before expiry when a scored run spans multiple leases.

```sh
python3 -B -m pi_modal issue-lease \
  --model qwen38-pi-baseline --run-deadline-utc "$PI_MODAL_RUN_DEADLINE_UTC" \
  --minutes 40 --token-file /private/tmp/pi-modal-baseline.token
```

For interactive work on the Mac, generate a Pi provider configuration and add the resulting provider to your Pi configuration. Start Pi with `PI_MODAL_API_KEY` set to the lease. The generated JSON references the variable without copying its value.

```sh
python3 -B -m pi_modal pi-config \
  --base-url https://YOUR-ENDPOINT.modal.run/v1 \
  --model qwen38-pi-baseline
```

Start Pi in the checkout you want it to work on. Its file and shell tools execute locally. Prompt context and tool results used by the model go to the Modal endpoint.

## Run a scored job

The scored CLI uses Modal CPU sandboxes. It stages the task's pinned checkout, starts a fresh Pi RPC process, independently checks the public result, and allows one bounded follow-up when the optional Codex coach is enabled. It transfers owned-file changes to an independent verifier sandbox and records the verifier result. Use the endpoint-scoped worker credential required by the runner. Keep Modal management credentials, Sol credentials, and private verifier files in the controller.

```sh
python3 -B -m pi_modal episode \
  --manifest fixtures/pi_modal/manifest.json \
  --task-id email-normalization-001 \
  --source fixtures/pi_modal/basic_repo \
  --base-url https://YOUR-ENDPOINT.modal.run/v1 \
  --endpoint-domain YOUR-ENDPOINT.modal.run \
  --lease-file /private/tmp/pi-modal-baseline.token \
  --model qwen38-pi-baseline \
  --output runs/pi-modal/smoke.json
```

Use a Python environment with the Modal SDK for this command. Add `--codex-coach` to use local Codex as Sol for public-check feedback. The run record contains the bounded file changes, grading result, time to the first tool call, and measured waits between tool results and the next model stream event. This measures the delay Pi experiences between turns. Live endpoint requests and Modal sandboxes can incur charges.

## Measure capacity and compare checkpoints

- `capacity` uses clean snapshots named by task ID under `--snapshots`. Supply frozen `--task-id` arguments, an all-in episode cost estimate, and the desired widths. The default widths are 1, 2, 4, and 8. Client-observed provider streaming intervals must overlap across distinct Pi workers, and verified tasks per second must improve, before selecting a concurrent width. The $4 estimate is a reservation and records actual spend separately.
- `paired` requires 40 final tasks, including 32 bounded and eight long tasks. Use one or more `--regression-task-id` entries, `--codex-coach` for both arms, and `--candidate-lease-file` or `PI_MODAL_CANDIDATE_API_KEY` for the candidate lease. Set `--candidate-adapter-sha256` from the training receipt for a Modal volume checkpoint. Use `--pair-concurrency` at the width qualified by the capacity sweep. Each pair still runs its two arms in order. Optional `--fallback-task-id` entries identify a fixed 24-task subset with 20 bounded and four long tasks. Select them before running either model. The fallback yields exploratory results and cannot clear promotion.
- The promotion report separates Pi fixes, Sol fallback, infrastructure failures, and unmeasured costs. Promotion requires the full cohort, at least two net new Qwen fixes, preserved passing regression checks, and the agreed 10% token and time limits. Obtain actual run-attributed costs before clearing the financial gate. Modal reports can be delayed and are available on eligible workspace plans. [Modal billing reports](https://modal.com/docs/guide/billing#generating-billing-reports)

The capacity and paired budgets reserve the operator's estimate before dispatch. Pricing for the shared endpoint, sandbox setup, storage, and Codex usage can differ from the estimate. Set a workspace compute limit if available, use a fixed serving deadline sized for the phase, and include those charges in the reconciled receipt.

Use `reconcile-cost REPORT RECEIPT --trusted-cost-source APPROVED_SOURCE --output FINAL_REPORT` to attach an external billing receipt. It must cover the complete run ID set, include provider charges, and be attributed exclusively to the comparison. The command validates the operator-supplied attribution and preserves the receipt identifier. It does not fetch the bill from Modal.

## Training admission

The budget envelopes reserve $25 for preparation and pilots, $175 for continuation, and $20 for recovery. The B200 pilot runs one vLLM GPU and one BF16 LoRA training GPU for at most 1.5 hours. The pilot allocates four rollouts per task with a single allowed policy-version lag. On successful capture and a real optimizer update, compare the pilot's effective groups per dollar before increasing rollout width or releasing the remaining budget. The time and price estimates do not measure VRAM headroom, GPU occupancy, or quality.

The checked-in fixture can test the control flow. Paid training still needs a qualified, pinned Harbor bundle and the guided Pi actor wired through the authenticated OpenEnv capture path to the same vLLM process the trainer updates. The admitted dataset must match the manifest's task IDs and instruction hashes. The CPU dry run prints the configuration without allocating compute. The live pilot must compare the exact sampled token IDs and log-probabilities, show a finite LoRA weight change with byte-identical frozen weights, and verify adapter reload before continuation. [Hugging Face adaptation recipe](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted) · [TRL Harbor capture contract](https://raw.githubusercontent.com/huggingface/trl/v1.18.0/examples/async_grpo_harbor/README.md)
