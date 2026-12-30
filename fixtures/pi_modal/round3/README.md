# Round-three training task source

`build_train.py` builds an offline, immutable candidate bank for the released Pi
adapter's uncoached difficulty screen. The bank has 24 tasks across eight families:
16 initial candidates, followed by eight harder, predeclared reserve candidates.
The original 16 draft manifest rows, snapshot digests and verifier digests remain
pinned as prior evidence in `initial_prefix_identity.json`. A pre-inference audit
found grader defects, so their public/private grader hashes and two clarified
prompt hashes were intentionally revised before inference. The builder enforces
all 24 task IDs and order using `preinference_revision.json`; it records every
changed task field against the archived draft manifest. No actor difficulty
outcomes were used to author or revise the bank.

From the project root:

```sh
python3 -B fixtures/pi_modal/round3/build_train.py --output /private/tmp/round3-train
```

The default output is `runs/pi-modal/round3/corpus/train`. The builder refuses to
overwrite a nonempty directory. It also validates the frozen development and final
manifests in `runs/pi-modal/round3/corpus/holdout` (override with `--holdout`) and
computes repository and family intersections rather than declaring them empty.

## Provenance and scope

These are original, self-authored **derived repair tasks**, released CC0-1.0. They
are grounded in the recorded Phase 1 Mac-harness work: physical PDF page rendering,
clock boundary handling, regression rejection, invocation-scoped measurements,
calibration probe validation, verified capacity, interruption recovery and learning
rollback. They are **not exact historical patches or public merged-PR tasks**.
The seeded buggy starters were authored for this experiment. Their exact pre-fix
code is preserved in each immutable actor snapshot; correct implementations and
alternative repairs are separate trusted artifacts.

`private/source_evidence.json` pins the original owning-source path, full-file
SHA-256, line range, and an archived excerpt hash for each derivation. The local
source excerpts under `private/source_evidence/` make rebuilds independent of later
changes to the owning source. `private/source_provenance.json` in the built corpus
records those identities, derivation changes and each pre-fix snapshot hash. These
source excerpts have no inferred redistribution permission: keep them local.
`HANDOFF.md` is the recorded session context, while the cited owning source/tests
provide the explicit behavior. Added edge cases and validation strengthen the
standalone contracts and are identified as derivations, not historical bugs.

Eight named families do not establish independent real-repository breadth: every
training task is from this one local project, using distilled standalone APIs.
The screen is necessary because offline qualification establishes integrity,
not appropriate difficulty for the 27B policy.

## Output interface and privacy

The strict v1 `train_manifest.json`, frozen `train.jsonl`, `execution_manifest.json`,
`qualification_receipts.json`, and `campaign_index.json` follow existing Pi task
interfaces. Each actor workspace is exclusively
`snapshots/<task_id>/{task.py,test_public.py}`. Functions accept one mapping and
expose `repair(payload)`. Owned paths contain only `task.py`.

A pinned trusted verifier lives at `private/verifiers/<task_id>.py` and runs as
`python3 -B {check_dir}/<task_id>.py` outside the actor checkout. Expected values are
explicit authored cases, not computed from a reference solution. Every private
case is replayed twice, and input mutation is rejected. The trusted verifier also
runs the same immutable public anchor, so a public regression cannot earn a hidden
success verdict. Returned values and raised exceptions have separate tagged
outcomes: returning an error-shaped dictionary never satisfies a required raise.
Qualification also requires:

- The starter fails its public test and independent private cases.
- Correct and independently written alternative implementations pass both.
- A plausible wrong repair passes the public test but fails private cases.
- The correct snapshot passes two additional verifier replays.
- For every task requiring an exception, a correct repair wrapped to return an
  error-shaped dictionary instead of raising must fail the trusted verifier.
- A recovery partial fix that passed the old hidden-only checker while retaining
  stale candidate/session keys must fail both the public and revised trusted test.

The audit also added independent hidden historical-invocation and recovery-key
cases, plus mixed stable/unstable replay gains and a two-case stable gain. The
archived draft is under `private/prelaunch_draft_v1/`; revised provenance includes
`private/preinference_revision_evidence.json`. These are local audit artifacts.

Trusted qualification candidates live under `private/reference_snapshots/`, never
in actor snapshots. Cloud packaging must allowlist only the required metadata,
actor snapshots and pinned trusted verifiers. **Never upload the reference
snapshots, source excerpts, recipe module or provenance sources.** No cloud calls
are performed by this builder.

## Reserve bank

Tasks 17–24 are, in fixed order: batch-render-plan, duration-batch-summary,
candidate-integration-transaction, warm-cold-metric-ledger, fragmented-tool-probe,
repeated-capacity-receipts, interrupted-peer-recovery, and replay-matrix-gain. Each
combines multiple requirements such as atomic validation, stable deduplication,
independent measurement completeness, fragment reconstruction, repeated evidence,
accepted-state recovery and regression-preserving promotion.
