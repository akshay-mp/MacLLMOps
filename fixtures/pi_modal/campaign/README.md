# Pi coding campaign

This is a small, original synthetic pilot corpus for standalone Pi workspace
tasks. It does not bundle third-party repository code, private user projects, or
vulnerability and intrusion exercises. The eight train tasks have eight distinct
families and repairs: label normalization, account rollup, stock reservation,
interval coalescing, page merging, retry planning, dependency ordering, and
settings precedence.

The train pilot has 8 rows (4 bounded, 4 long), with one distinct repair per
family. The final benchmark has 40 rows (32 bounded, 8 long), arranged as eight
held-out families with five distinct seeded defect repairs per family. Its
families and repositories do not overlap the train pool. These are 40 task
instances across 8 recipe families, not 40 independent domains. The train pool
is a distinct-repair pilot, not a fabricated 200-task dataset.

## Files

- `train_manifest.json` is the versioned task catalog used for source pinning.
- `execution_manifest.json` joins prompts to isolated snapshots, public argv,
  trusted verifier paths and SHA-256 hashes, model/adapter pins, and individual
  deterministic qualification receipts.
- `train.jsonl` is the local trainer input. Its `dataset_revision` is the SHA-256
  of the exact JSONL bytes.
- `final_manifest.json`, `final_execution_manifest.json`, and `final.jsonl`
  freeze the separate 40-task scoring cohort.
- `snapshots/<task_id>/` contains the agent-visible starter checkout.
- `final_snapshots/<task_id>/` contains held-out starter checkouts.
- `private/verifiers/` contains trusted hidden checkers outside those checkouts.
- `private/final_verifiers/` contains the held-out cohort's independent graders.
- `private/final_variants/` and `final_reference_snapshots/` hold the defect and
  reference variants used for final qualification.
- `private/variants/` stores the reference and intentionally overfit negative
  implementations outside those checkouts.
- `qualification_receipts.json` records observed starter/reference/negative
  outcomes and deterministic replay checks.

For each task, qualification runs the exact public command from the starter and
reference checkout, then invokes the private verifier from a distinct checker
directory. The starter fails, reference succeeds, and a negative patch that
hard-codes the visible case passes the public test but fails hidden cases. The
reference is replayed twice from fresh copies. Generated output includes only
receipt booleans and content hashes, not private checker output.

Regenerate and requalify offline with:

```sh
python3 fixtures/pi_modal/campaign/generate_campaign.py
python3 fixtures/pi_modal/campaign/generate_final_campaign.py
```

The train generator writes its own manifest and JSONL. Run it before the final
generator; the latter checks that the train artifact hashes remain frozen.

The final generator checks every seeded defect against its public example and
private hidden cases. The current receipts show 121 private-case rejections
across 136 hidden checks, with at least one private rejection for each of the
40 variants. The private checker can accept some individual cases for a
specific faulty variant; qualification requires and confirms that it rejects
the variant overall.

This command uses the Python standard library only; it makes no network calls or
model calls. Freeze the manifest and JSONL before the training run. Runtime
Sol/Pi guidance and captured-turn fields remain unrecorded until an actual run
produces validated evidence.
