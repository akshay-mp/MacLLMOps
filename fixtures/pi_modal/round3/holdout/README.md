# Round-three offline holdout fixtures

`build_holdout.py` builds eight development tasks and forty final tasks using
`recipes.py`. All are fresh self-authored synthetic repairs, not public merged
fixes or distilled real incident patches. The collection has **one synthetic
origin and zero independent real upstream repositories**. Family-level module
identities support leakage checks; counting these identities as real repository
breadth would be incorrect.

The final cohort has twenty families, two defect variants per family, with
32 bounded tasks and eight tasks in the predeclared long contract-complexity
stratum. Long is not a claim about measured episode duration. The development
cohort has eight further families and never supplies training demonstrations.
The training builder must confirm repository/family disjointness against its
own manifest before any run.

Build into an empty directory:

```sh
python3 fixtures/pi_modal/round3/holdout/build_holdout.py
```

The default output is `runs/pi-modal/round3/corpus/holdout/`. Final inputs are
`final_manifest.json`, `final_snapshots/`, `private/final_verifiers/`, and
`final_predeclaration.json`. Development inputs live under `dev/` with
`manifest.json`, `snapshots/`, `private/verifiers/`, and `predeclaration.json`.
Every trusted verifier enforces the frozen public anchor together with the
hidden cases. Recursive comparisons distinguish booleans from integers and
check mapping key order only for the projection contract that declares it.
Percent ranks accept numerically equivalent integer/float fractions.

Private verifiers must be staged outside actor workspaces as required by the
existing Pi task loader. Snapshots contain only the pre-fix module and public
test. The recipe catalog, correct implementations, qualification evidence and
private verifiers are trusted build/evaluation material; never mount the
fixture collection into an actor workspace or use holdouts as demonstrations.

Each task is executed locally in separate temporary checkouts with the public
test and hidden verifier for: seeded pre-fix code, a correct implementation,
an independently implemented alternative, and a plausible different seeded
defect. The correct implementations must both pass; starters must fail public
and private checks; the alternate wrong implementation must fail private
checks. Its actual public outcome is recorded without assuming it passes.
Every hidden call also checks that the input remains unchanged.
Two private replays verify deterministic repeated outcomes. Cases include
ordinary examples and boundary combinations. Twenty-eight manually calculated anchor outputs are checked against both
correct algorithms. Other expected values are generated from the reference and checked against the separate implementation; this is
not an independent external oracle.

`provenance.json` records exact module grouping, source limitations and hashes.
`validation_summary.json` and the detailed receipts record qualification.
Manifests and both sets of regression representatives are frozen before model
results. The builder starts no cloud jobs and changes no training inputs.

All 48 pre-fix implementations differ from their correct reference by one
replacement span on one physical source line; they may be repaired with a
one-line edit. The long label identifies the four broader contracts and does
not establish long-horizon coding difficulty, realistic production repairs, or
performance gains. Cartesian pagination includes a million-row logical product
with a high-offset two-row request, but memory/time efficiency is unmeasured.

Run `python3 fixtures/pi_modal/round3/holdout/check_anchor_gate.py` for the trusted
conjunction, type and declared-order regressions.
