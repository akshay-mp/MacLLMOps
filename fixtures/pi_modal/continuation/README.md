# Training continuation

This directory expands the frozen 8-task pilot to 48 task rows. The first eight
task records, prompts, starter snapshots, verifier bytes/hashes, JSONL records,
and qualification receipts are preserved from
`fixtures/pi_modal/campaign/`. The expanded manifest and dataset have their own
content hashes; they do not overwrite the pilot artifacts.

The continuation adds 40 distinct seeded repair starts over the same eight
training-only families (five each): four bounded defects and one multi-defect
long task per family. Each selected public case exposes its defect. Independent
hidden checks reject the seeded version and accept the reference; the reference
is replayed twice. The continuation family set is disjoint from the separate
40-task final benchmark.

## Layout

- `train_manifest.json`, `execution_manifest.json`, and `train.jsonl` are the
  immutable expanded corpus inputs. `dataset_revision` hashes the exact JSONL.
- `snapshots/<task_id>/` contains the starter repository exposed to Pi.
- `private/verifiers/<task_id>.py` contains the isolated independent grader.
- `private/variants/<task_id>/` stores the seeded defect and reference source.
- `reference-snapshots/<task_id>/` supports qualification replay.
- `qualification_receipts.json` records pilot and continuation outcomes;
  `pilot_qualification_receipts.json` is a byte-identical copy of the original
  pilot receipt file.
- `campaign_index.json` binds the expanded hashes, pilot lineage, task counts,
  and empty final family/repository intersections.

Set `PI_TASK_ROOT` to this directory. The controller resolves student paths as
`workspace_path` beneath this root and private checker paths beneath the same
root, then runs the checker from a separate trusted staging directory. Keep the
trusted checker outside the student snapshot.

Regenerate the isolated continuation and its receipts with:

```sh
python3 fixtures/pi_modal/continuation/build_continuation.py
```

The builder uses local original synthetic tasks and the Python standard library
only. It performs no network, model, Modal, or upload calls and never modifies
the original campaign directory.
