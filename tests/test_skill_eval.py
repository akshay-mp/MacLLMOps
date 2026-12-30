from pathlib import Path

import pytest

from pi_modal.skill_eval import (
    _arm_invalid_reason, _candidate_identity, _difference, _summarize_pairs, _validate_skill,
)
from pi_modal.modal_worker import _RemotePiProcess
from pi_modal.training import BASE_MODEL_REVISION


def test_skill_is_bounded_and_hashed(tmp_path):
    skill = tmp_path / "general-coding" / "SKILL.md"
    skill.parent.mkdir()
    skill.write_text("---\nname: general-coding\ndescription: Help with focused coding work.\n---\n\nKeep changes scoped.\n")

    resolved, digest, body = _validate_skill(skill)

    assert resolved == skill.resolve()
    assert len(digest) == 64
    assert body == "Keep changes scoped.\n"


def test_skill_rejects_symlink(tmp_path):
    actual = tmp_path / "SKILL.md"
    actual.write_text("---\nname: skill\ndescription: test\n---\n")
    link = tmp_path / "general-coding" / "SKILL.md"
    link.parent.mkdir()
    link.symlink_to(actual)

    with pytest.raises(ValueError, match="regular"):
        _validate_skill(link)


def test_candidate_receipt_must_match_digest_and_role():
    digest = "a" * 64
    row = {
        "id": "qwen38-pi-candidate", "role": "candidate",
        "base_model": "Qwen/Qwen3-8B", "base_revision": BASE_MODEL_REVISION,
        "adapter_repo": "modal-volume/pi-candidate", "adapter_revision": digest,
    }
    assert _candidate_identity({"data": [row]}, row["id"], digest)["adapter_revision"] == digest
    row["adapter_revision"] = "b" * 64
    with pytest.raises(ValueError, match="digest"):
        _candidate_identity({"data": [row]}, row["id"], digest)


def test_numeric_delta_ignores_booleans_and_missing_values():
    assert _difference(13, 8) == 5
    assert _difference(True, False) is None
    assert _difference(None, 2) is None


def test_infrastructure_arm_invalidates_pair_and_is_excluded_from_denominator():
    good = {"status": "verified", "error_kind": None, "verified": True, "wall_seconds": 10,
            "generated_tokens": 100, "pi_prompt_count": 1}
    rejected = {"status": "rejected", "error_kind": "verification_failed", "verified": False,
                "wall_seconds": 12, "generated_tokens": 110, "pi_prompt_count": 2}
    infra = {"status": "infrastructure_error", "error_kind": "rpc_timeout", "wall_seconds": 9}
    assert _arm_invalid_reason(good) is None
    assert _arm_invalid_reason(rejected) is None
    assert "infrastructure" in _arm_invalid_reason(infra)
    pairs = [
        {"task_id": "valid", "pair_valid": True, "control": rejected, "skill": good,
         "invalid_reasons": {"control": None, "skill": None},
         "raw_attempts": {"control": [rejected], "skill": [good]}},
        {"task_id": "infra", "pair_valid": False, "control": infra, "skill": good,
         "invalid_reasons": {"control": "infrastructure_or_verifier_failure:rpc_timeout", "skill": None},
         "raw_attempts": {"control": [infra], "skill": [good]}},
    ]
    summary = _summarize_pairs(pairs)
    assert summary["valid_pair_count"] == 1
    assert summary["verified_rate"]["denominator"] == 1
    assert summary["skill_minus_control"]["generated_tokens"]["valid_pair_count"] == 1
    assert summary["invalid_cases"][0]["task_id"] == "infra"
    assert summary["verified_repairs_per_worker_minute"]["control"]["worker_seconds"] == 12
    assert summary["verified_repairs_per_worker_minute"]["skill"]["worker_seconds"] == 10
    assert summary["metric_coverage"]["control"]["generated_tokens_count"] == 1
    assert summary["metric_coverage"]["skill"]["tool_call_count_available"] is False


def test_retry_retains_initial_infrastructure_attempt_and_counts_recovery():
    infra = {"status": "infrastructure_error", "error_kind": "rpc_timeout", "wall_seconds": 3}
    good = {"status": "verified", "error_kind": None, "verified": True,
            "wall_seconds": 11, "generated_tokens": 70}
    pair = {
        "task_id": "retry", "pair_valid": True, "control": good, "skill": good,
        "invalid_reasons": {"control": None, "skill": None},
        "raw_attempts": {"control": [good], "skill": [infra, good]},
    }

    summary = _summarize_pairs([pair])

    assert summary["valid_pair_count"] == 1
    assert summary["pairs_recovered_by_infrastructure_retry"] == 1
    assert summary["invalid_attempts"][0]["attempt"] == 1


def test_budget_exhaustion_is_valid_classified_model_outcome():
    result = {"status": "budget_exhausted", "error_kind": None, "verified": False,
              "wall_seconds": 180, "generated_tokens": 900}

    assert _arm_invalid_reason(result) is None


def test_300_second_actor_budget_exhaustion_is_valid_time_bounded_outcome():
    result = {"status": "budget_exhausted", "error_kind": None, "verified": False,
              "wall_seconds": 300, "generated_tokens": 1200}
    assert _arm_invalid_reason(result) is None


def test_remote_process_loads_skill_from_isolated_agent_dir(tmp_path):
    skill = tmp_path / "general-coding" / "SKILL.md"
    skill.parent.mkdir()
    skill.write_text("---\nname: general-coding\ndescription: test\n---\n")

    class Process:
        stdin = object()
        stdout = iter(())
        stderr = iter(())

        def poll(self):
            return 0

        def wait(self):
            return 0

    class Filesystem:
        def __init__(self):
            self.copies = []

        def copy_from_local(self, local, remote):
            self.copies.append((Path(local).read_text(), remote))

    class Sandbox:
        def __init__(self):
            self.filesystem = Filesystem()
            self.commands = []

        def exec(self, *argv, **kwargs):
            self.commands.append((argv, kwargs))
            return Process()

    sandbox = Sandbox()
    _RemotePiProcess(sandbox, ["pi", "--mode", "rpc"], Path("/workspace"), {},
                     Path("/local/agent"), skill, "Keep changes scoped.\n")

    assert ("Keep changes scoped.\n", "/tmp/pi-modal-agent/skill-prompts/general-coding.txt") in sandbox.filesystem.copies
    assert sandbox.commands[-1][0] == (
        "pi", "--append-system-prompt", "/tmp/pi-modal-agent/skill-prompts/general-coding.txt", "--mode", "rpc",
    )


def test_remote_process_default_has_no_skill_flags():
    class Process:
        stdin = object()
        stdout = iter(())
        stderr = iter(())

        def poll(self):
            return 0

        def wait(self):
            return 0

    class Filesystem:
        def copy_from_local(self, _local, _remote):
            pass

    class Sandbox:
        def __init__(self):
            self.filesystem = Filesystem()
            self.commands = []

        def exec(self, *argv, **kwargs):
            self.commands.append(argv)
            return Process()

    sandbox = Sandbox()
    _RemotePiProcess(sandbox, ["pi", "--mode", "rpc"], Path("/workspace"), {}, Path("/agent"))

    assert sandbox.commands[-1] == ("pi", "--mode", "rpc")
