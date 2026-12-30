---
name: efficient-verified-repair
description: Make a small, contract-focused code repair from a failing public check and verify it with the relevant existing check.
---

# Efficient Verified Repair

Use for bounded coding tasks where a failing check or feedback identifies a behavior to repair.

1. Inspect the failing public check and only the relevant implementation path. Internally state the observable contract: accepted and rejected inputs, preserved values, operation order, and what each output represents.
2. Find the narrowest point where behavior diverges. Preserve distinctions the contract relies on, such as input shape, equality or membership, state before versus after an operation, and source versus normalized representation. Do not broaden acceptance or alter semantics to fit one example.
3. Make the smallest patch that restores that contract. Avoid unrelated refactors, speculative branches, or helper infrastructure.
4. Run the failing public check, then one adjacent case on the same changed boundary when it could distinguish a meaningful alternative (for example, accepted versus rejected input or pre versus post operation). Use existing checks. If either fails, refine the invariant from its new evidence and patch; do not repeat an unchanged attempt.

Stop when the failure and the relevant adjacent case cover the changed behavior. Expand verification only if the patch touches another independent boundary. Keep investigation and narration brief; ask for clarification only when public usage does not resolve a material contract ambiguity.
