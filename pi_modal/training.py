"""Configuration and fail-closed guards for Pi adapter AsyncGRPO training.

This module intentionally has no Modal, CUDA, TRL, or OpenEnv import at module
load time, so ``--dry-run`` is useful on a CPU-only machine.
"""

from __future__ import annotations

import argparse
import inspect
import json
import hashlib
import functools
import importlib
import importlib.util
import math
import os
import re
import sqlite3
import sys
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


# Revision SHAs are pinned from HF model metadata. The public Pi adapter card
# documents the step-160 source, LoRA rank/alpha, temperature and Qwen tool format.
BASE_MODEL = "Qwen/Qwen3.8-27B"
BASE_MODEL_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
RELEASED_ADAPTER = "harness-hub/Qwen3.8-27B-pi-adapted"
RELEASED_ADAPTER_REVISION = "41396a9f14d9c1a1bf5bee4fb89e9dddadaeae7e"
# Hub tree metadata at this immutable commit reports file lengths; the values
# below are the SHA-256 of the downloaded file contents (not Xet object IDs).
# https://huggingface.co/api/models/harness-hub/Qwen3.8-27B-pi-adapted/tree/41396a9f14d9c1a1bf5bee4fb89e9dddadaeae7e
RELEASED_ADAPTER_FILE_HASHES = {
    "adapter_config.json": (1_171, "bf046ce17e9cfb0651b1f64f0d1cf9d312c140aaaf03c2e8a3a35e846cd307db"),
    "adapter_model.safetensors": (637_610_624, "869b2a089882c0dac4683993f11081bd70edc30b32c64a988c688d6ac26b792a"),
}
DEFAULT_ADAPTER_STEP = 160
DEFAULT_PILOT_TASK_ROOT = "/data/inputs/pi-pilot-a57ad2151fb8-2fa2c04a"
MODAL_INPUTS_ROOT = Path("/data/inputs")
TRL_ASYNC_GRPO_SOURCE_SHA256 = "188ae912f7ee7fc98a0f7f119b5e0b67624f3be61c45d1d8fd28987a543163e5"
TRL_ASYNC_GRPO_PATCHED_SOURCE_SHA256 = "1c1d3e0a2ad91bb9c3634841b1e7fe6485f7aa98eb963f8dd3f30f92942f5139"
CONTEXT_TOKENS = 16_384
COMPLETION_TOKENS = 4_096
LORA_RANK = 32
LORA_ALPHA = 64
LEARNING_RATE = 2e-5
TEMPERATURE = 0.8
TRL_PIN = "trl==1.18.0"
OPENENV_PIN = "openenv[harbor]==0.7.0"
TRANSFER_ENVIRONMENT_LOCK_SHA256 = "292ac4e0b2b085686184b0311c6932be16934482136b6f2762dadf286ad65915"
TRANSFER_WHEELHOUSE_MANIFEST_SHA256 = "55cff7f45e7c4ad78de766ff1832b2ebc68944470f11ce93047e561b9f31fdd2"
TRANSFER_ENVIRONMENT_RECREATE_SHA256 = "10732085664aa052ce7d9a54624978717a680dd59445eedde3c75dbb2a34256c"

# Modal's published per-second GPU prices (USD), accessed 2026-11-26.
# https://modal.com/pricing . These are GPU-only ceilings; CPU, memory,
# sandbox, image-build, and storage charges are separately budget-limited.
GPU_HOURLY_USD = {"A100": 2.4984, "B200": 6.2496}
# Current Modal 16-vCPU / 64-GiB container list-price estimate, verified in the
# plan review; reserve an additional $2 per phase for sandbox/image/storage.
CPU_MEMORY_HOURLY_USD = 1.27
MIN_SANDBOX_STORAGE_RESERVE_USD = 2.0
PHASE_BUDGET_USD = {"smoke": 25.0, "main": 175.0, "recovery": 20.0}
PHASE_RUNTIME_HOURS = {"smoke": 1.5, "main": 6.0, "recovery": 1.0}
MAIN_TOOL_EFFICIENCY_WEIGHT = 0.1
MAIN_TOOL_EFFICIENCY_BUDGET = 15
REWARD_RULE_BY_PHASE = {
    "smoke": "binary_verifier_v1",
    "main": "verifier_plus_tool_efficiency_0.1_budget_15_v1",
    "recovery": "binary_verifier_v1",
}


class TrainingPreflightError(RuntimeError):
    """Raised when a cloud run cannot be proven safe and trainable."""


def _recording_binary_outcome_reward(
    outcome: Any, *, receipt_db: str, phase: str = "smoke",
) -> float | None:
    """Record correctness separately from the phase's actual AsyncGRPO reward."""
    from .harbor_pi import binary_outcome_reward

    if phase not in REWARD_RULE_BY_PHASE:
        raise TrainingPreflightError(f"no reward rule is defined for phase {phase!r}")
    correctness = binary_outcome_reward(outcome)
    tool_call_count = (
        outcome.get("tool_call_count") if isinstance(outcome, Mapping)
        else getattr(outcome, "tool_call_count", None)
    )
    if tool_call_count is not None and (
        isinstance(tool_call_count, bool) or not isinstance(tool_call_count, int) or tool_call_count < 0
    ):
        raise TrainingPreflightError("captured tool_call_count must be a non-negative integer or None")
    efficiency_bonus: float | None = None if correctness is None else 0.0
    reward: float | None = correctness
    if correctness is not None and phase == "main":
        # The Pi model card gives the efficiency weight (0.1); TRL v1.18's
        # Harbor example defines efficiency as clip(1 - calls / 15, 0, 1).
        # These repair tasks require an edit, so missing/zero tool calls never
        # receive a bonus even though the generic formula would score zero calls highest.
        if correctness >= 1.0 and tool_call_count is not None and tool_call_count > 0:
            efficiency = max(0.0, min(1.0, 1.0 - tool_call_count / MAIN_TOOL_EFFICIENCY_BUDGET))
            efficiency_bonus = MAIN_TOOL_EFFICIENCY_WEIGHT * efficiency
        reward = correctness + efficiency_bonus
    trace = outcome.get("trace", []) if isinstance(outcome, Mapping) else getattr(outcome, "trace", [])
    timed_out = outcome.get("timed_out", False) if isinstance(outcome, Mapping) else getattr(outcome, "timed_out", False)
    receipt = {
        "correctness": correctness,
        "tool_call_count": tool_call_count,
        "efficiency_bonus": efficiency_bonus,
        "reward": reward,
        "reward_rule": REWARD_RULE_BY_PHASE[phase],
        "captured_model_calls": len(trace) if isinstance(trace, list) else None,
        "timed_out": bool(timed_out),
    }
    with sqlite3.connect(receipt_db, timeout=30) as connection:
        connection.execute(
            """INSERT INTO rollout_rewards
               (correctness, tool_call_count, efficiency_bonus, reward, reward_rule,
                captured_model_calls, timed_out)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                receipt["correctness"], receipt["tool_call_count"], receipt["efficiency_bonus"],
                receipt["reward"], receipt["reward_rule"], receipt["captured_model_calls"],
                int(receipt["timed_out"]),
            ),
        )
    return reward


def _read_reward_receipts(receipt_db: Path) -> list[dict[str, Any]]:
    with sqlite3.connect(receipt_db, timeout=10) as connection:
        rows = connection.execute(
            """SELECT correctness, tool_call_count, efficiency_bonus, reward, reward_rule,
                      captured_model_calls, timed_out FROM rollout_rewards ORDER BY id"""
        ).fetchall()
    return [
        {
            "correctness": correctness, "tool_call_count": tool_count,
            "efficiency_bonus": bonus, "reward": reward, "reward_rule": rule,
            "captured_model_calls": calls, "timed_out": bool(timed_out),
        }
        for correctness, tool_count, bonus, reward, rule, calls, timed_out in rows
    ]


def _record_episode_registration(
    receipt_db: str,
    *,
    provenance_id: str,
    task_id: str,
    group_id: str | None,
    episode_id: str,
    model_alias: str,
    model_version: int,
) -> None:
    """Persist only public rollout provenance; never store the capture bearer."""
    with sqlite3.connect(receipt_db, timeout=30) as connection:
        connection.execute(
            """INSERT INTO episode_provenance
               (provenance_id, task_id, group_id, episode_id, model_alias, model_version, status)
               VALUES (?, ?, ?, ?, ?, ?, 'registered')""",
            (provenance_id, task_id, group_id, episode_id, model_alias, model_version),
        )


def _record_episode_score(
    receipt_db: str,
    *,
    provenance_id: str,
    reward: float | None,
    status: str,
) -> None:
    with sqlite3.connect(receipt_db, timeout=30) as connection:
        updated = connection.execute(
            "UPDATE episode_provenance SET scored_reward = ?, status = ? WHERE provenance_id = ?",
            (reward, status, provenance_id),
        ).rowcount
    if updated != 1:
        raise TrainingPreflightError("episode provenance registration is missing during score write")


def _read_episode_provenance(receipt_db: Path) -> list[dict[str, Any]]:
    with sqlite3.connect(receipt_db, timeout=10) as connection:
        rows = connection.execute(
            """SELECT task_id, group_id, episode_id, model_alias, model_version,
                      scored_reward, status
               FROM episode_provenance ORDER BY rowid"""
        ).fetchall()
    return [
        {
            "task_id": task_id, "group_id": group_id, "episode_id": episode_id,
            "model_alias": model_alias, "model_version": model_version,
            "scored_reward": scored_reward, "status": status,
        }
        for task_id, group_id, episode_id, model_alias, model_version, scored_reward, status in rows
    ]


def assert_native_lora_sync(trainer: Any) -> None:
    """Require TRL's versioned PEFT hot-load path before spending on rollouts."""
    if (getattr(trainer, "_lora_sync", None) is not True
            or getattr(trainer, "_lora_name", None) != "trl-policy"):
        raise TrainingPreflightError(
            "pinned TRL PEFT sync did not enable the expected trl-policy alias"
        )


def _safe_optional_queue_size(queue: Any) -> int | None:
    """Return queue depth only when supported; this is telemetry, never flow control."""
    try:
        return queue.qsize()
    except NotImplementedError:
        return None


def _patch_trl_qsize_telemetry_source(source: str) -> str:
    """Disable only multiprocessing qsize telemetry in the pinned TRL module."""
    marker = "def _pi_safe_optional_queue_size(queue):"
    if marker in source:
        expected = (
            'f"buffer_qsize={_pi_safe_optional_queue_size(self.rollout_buffer)}"',
            'logger.info(f"waited {wait_s:.1f}s for sample (qsize={_pi_safe_optional_queue_size(self.queue)})")',
            'queue_size = _pi_safe_optional_queue_size(self.queue)',
            'self.metrics["rollout/queue_size"].append(float(queue_size))',
        )
        if not all(source.count(snippet) == 1 for snippet in expected):
            raise TrainingPreflightError("existing TRL queue telemetry patch is incomplete or modified")
        return source
    replacements = (
        (
            'f"buffer_qsize={self.rollout_buffer.qsize()}"',
            'f"buffer_qsize={_pi_safe_optional_queue_size(self.rollout_buffer)}"',
        ),
        (
            'logger.info(f"waited {wait_s:.1f}s for sample (qsize={self.queue.qsize()})")',
            'logger.info(f"waited {wait_s:.1f}s for sample (qsize={_pi_safe_optional_queue_size(self.queue)})")',
        ),
    )
    patched = source
    for original, replacement in replacements:
        if patched.count(original) != 1:
            raise TrainingPreflightError("pinned TRL queue telemetry source no longer matches the reviewed patch")
        patched = patched.replace(original, replacement)
    metric_pattern = re.compile(
        r'^(?P<indent>[ \t]*)self\.metrics\["rollout/queue_size"\]'
        r'\.append\(float\(self\.queue\.qsize\(\)\)\)$',
        re.MULTILINE,
    )

    def replace_optional_metric(match: re.Match[str]) -> str:
        indent = match.group("indent")
        return (
            f"{indent}queue_size = _pi_safe_optional_queue_size(self.queue)\n"
            f"{indent}if queue_size is not None:\n"
            f"{indent}    self.metrics[\"rollout/queue_size\"].append(float(queue_size))"
        )

    patched, metric_count = metric_pattern.subn(replace_optional_metric, patched)
    if metric_count != 1:
        raise TrainingPreflightError("pinned TRL queue metric source no longer matches the reviewed patch")
    logger_marker = "logger = get_logger(__name__)"
    if patched.count(logger_marker) != 1:
        raise TrainingPreflightError("pinned TRL logger declaration changed; refusing queue telemetry patch")
    patched = patched.replace(
        logger_marker,
        logger_marker + "\n\n\ndef _pi_safe_optional_queue_size(queue):\n"
        "    try:\n        return queue.qsize()\n"
        "    except NotImplementedError:\n        return None\n",
    )
    return patched


def patch_pinned_trl_qsize_telemetry() -> None:
    """Patch known nonportable qsize-only diagnostics before TRL import.

    The queue's get/put behavior and the asyncio queue-size metric remain
    unchanged. The pinned source digest makes this fail closed on any drift.
    """
    imported_module = sys.modules.get("trl.trainer.async_grpo_trainer")
    try:
        from importlib import metadata

        path = Path(metadata.distribution("trl").locate_file(
            "trl/trainer/async_grpo_trainer.py"
        ))
        source_bytes = path.read_bytes()
    except (metadata.PackageNotFoundError, OSError) as exc:
        raise TrainingPreflightError("could not read pinned TRL AsyncGRPO source") from exc
    digest = hashlib.sha256(source_bytes).hexdigest()
    if digest == TRL_ASYNC_GRPO_SOURCE_SHA256:
        if imported_module is not None:
            raise TrainingPreflightError("TRL AsyncGRPO imported before queue telemetry compatibility was applied")
        try:
            patched = _patch_trl_qsize_telemetry_source(source_bytes.decode("utf-8"))
            patched_digest = hashlib.sha256(patched.encode("utf-8")).hexdigest()
            if patched_digest != TRL_ASYNC_GRPO_PATCHED_SOURCE_SHA256:
                raise TrainingPreflightError("TRL queue telemetry patch differs from the reviewed source digest")
            path.write_text(patched, encoding="utf-8")
            pyc = Path(importlib.util.cache_from_source(str(path)))
            pyc.unlink(missing_ok=True)
        except (OSError, UnicodeError) as exc:
            raise TrainingPreflightError("could not apply pinned TRL queue telemetry compatibility patch") from exc
        return
    try:
        current = source_bytes.decode("utf-8")
    except UnicodeError as exc:
        raise TrainingPreflightError("pinned TRL AsyncGRPO source is not UTF-8") from exc
    if (digest == TRL_ASYNC_GRPO_PATCHED_SOURCE_SHA256
            and "def _pi_safe_optional_queue_size(queue):" in current
            and (imported_module is None
                 or callable(getattr(imported_module, "_pi_safe_optional_queue_size", None)))):
        return
    raise TrainingPreflightError("TRL AsyncGRPO source digest differs from the reviewed telemetry patch target")


@dataclass(frozen=True)
class TrainingConfig:
    recovery_mode: bool = False
    experiment_mode: str = "legacy"
    gpu: str = "B200"
    group_size: int = 4
    phase: str = "smoke"
    gpu_count: int = 2
    max_runtime_hours: float = 2.5
    max_steps: int = 12
    max_concurrent_rollouts: int = 4
    max_staleness: int = 1
    checkpoint_every_steps: int = 4
    model: str = BASE_MODEL
    context_tokens: int = CONTEXT_TOKENS
    max_completion_tokens: int = COMPLETION_TOKENS
    lora_rank: int = LORA_RANK
    lora_alpha: int = LORA_ALPHA
    learning_rate: float = LEARNING_RATE
    temperature: float = TEMPERATURE
    score_centering: bool = False
    logprobs_mode: str = "processed_logprobs"
    warm_start_step: int = DEFAULT_ADAPTER_STEP

    @property
    def token_budget(self) -> int:
        """Native packed-row cap; reduce only the B200 smoke retry for pilot latency."""
        if self.gpu == "A100" or (self.gpu == "B200" and self.phase == "smoke"):
            return 32_768
        return 65_536

    @property
    def gpu_budget_usd(self) -> float:
        """Hard Modal GPU ceiling; voluntary stops can only reduce actual spend."""
        return GPU_HOURLY_USD[self.gpu] * self.gpu_count * self.hard_runtime_hours

    @property
    def voluntary_gpu_estimate_usd(self) -> float:
        return GPU_HOURLY_USD[self.gpu] * self.gpu_count * self.max_runtime_hours

    @property
    def hard_runtime_hours(self) -> float:
        if self.recovery_mode:
            return .75
        if self.experiment_mode in {"screened_release_v1", "real_repo_release_v1"}:
            return 1.5
        return PHASE_RUNTIME_HOURS[self.phase]

    @property
    def voluntary_stop_margin_seconds(self) -> int:
        if self.max_runtime_hours >= self.hard_runtime_hours:
            return 300
        return min(900, max(300, int(self.max_runtime_hours * 3600 * 0.05)))

    @property
    def phase_budget_usd(self) -> float:
        return 45.0 if self.experiment_mode in {"screened_release_v1", "real_repo_release_v1"} else PHASE_BUDGET_USD[self.phase]

    @property
    def cpu_memory_budget_usd(self) -> float:
        return CPU_MEMORY_HOURLY_USD * self.hard_runtime_hours

    @property
    def voluntary_cpu_memory_estimate_usd(self) -> float:
        return CPU_MEMORY_HOURLY_USD * self.max_runtime_hours

    @property
    def planned_known_total_usd(self) -> float:
        return self.gpu_budget_usd + self.cpu_memory_budget_usd + MIN_SANDBOX_STORAGE_RESERVE_USD

    @property
    def voluntary_known_cost_estimate_usd(self) -> float:
        return (
            self.voluntary_gpu_estimate_usd
            + self.voluntary_cpu_memory_estimate_usd
            + MIN_SANDBOX_STORAGE_RESERVE_USD
        )

    @property
    def estimated_peak_gpu_usd(self) -> float:
        return self.gpu_budget_usd

    def as_plan(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "gpu_rate_usd_per_hour": GPU_HOURLY_USD[self.gpu],
            "gpu_count": self.gpu_count,
            "gpu_pair_rate_usd_per_hour": GPU_HOURLY_USD[self.gpu] * self.gpu_count,
            "token_budget": self.token_budget,
            "hard_runtime_hours": self.hard_runtime_hours,
            "voluntary_stop_margin_seconds": self.voluntary_stop_margin_seconds,
            "voluntary_gpu_estimate_usd": round(self.voluntary_gpu_estimate_usd, 2),
            "gpu_cost_ceiling_usd": round(self.gpu_budget_usd, 2),
            "voluntary_cpu_memory_estimate_usd": round(self.voluntary_cpu_memory_estimate_usd, 2),
            "cpu_memory_ceiling_usd": round(self.cpu_memory_budget_usd, 2),
            "sandbox_storage_reserve_usd": MIN_SANDBOX_STORAGE_RESERVE_USD,
            "voluntary_known_cost_estimate_usd": round(self.voluntary_known_cost_estimate_usd, 2),
            "planned_known_cost_usd": round(self.planned_known_total_usd, 2),
            "phase_allocation_usd": self.phase_budget_usd,
            "budget_remaining_for_unpriced_sandbox_storage_usd": round(
                self.phase_budget_usd - self.planned_known_total_usd, 2
            ),
            "gpu_roles": {"gpu0": "vLLM inference and capture", "gpu1": "TRL training"},
            "trainer": "trl.experimental.async_grpo.openenv_harness.HarnessAsyncGRPOTrainer",
            "capture": "OpenEnv TrainingTrace from Pi calls through native, per-session capture proxy",
            "reward": REWARD_RULE_BY_PHASE[self.phase],
            "optimizer_scope": "LoRA adapter parameters only; checked before first update",
            "pilot_gate": "finite first update; base weights unchanged; adapter reload succeeds",
            "network_spend": False,
        }


def make_config(
    *,
    gpu: str = "B200",
    group_size: int = 4,
    phase: str = "smoke",
    max_runtime_hours: float | None = None,
    max_steps: int | None = None,
    max_concurrent_rollouts: int = 4,
    adapter_step: int = DEFAULT_ADAPTER_STEP,
) -> TrainingConfig:
    """Return a validated budgeted plan. Defaults are the conservative pilot."""
    gpu = gpu.upper()
    if gpu not in GPU_HOURLY_USD:
        raise ValueError(f"unsupported GPU {gpu!r}; choose A100 or B200")
    if phase not in PHASE_BUDGET_USD:
        raise ValueError(f"unsupported phase {phase!r}; choose smoke, main, recovery")
    if group_size not in (4, 8):
        raise ValueError("group_size must be 4 or 8")
    if max_concurrent_rollouts not in (4, 8, 12, 16):
        raise ValueError("max_concurrent_rollouts must be 4, 8, 12, or 16")
    if phase != "main" and max_concurrent_rollouts != 4:
        raise ValueError("rollout concurrency above 4 is available only for the main continuation phase")
    duration = PHASE_RUNTIME_HOURS[phase]
    steps = {"smoke": 1, "main": 100, "recovery": 8}[phase]
    if max_steps is not None:
        if phase != "main" or not 1 <= max_steps <= 100:
            raise ValueError("custom max_steps is allowed only for main, from 1 through 100")
    cfg = TrainingConfig(
        gpu=gpu,
        group_size=group_size,
        phase=phase,
        max_runtime_hours=duration if max_runtime_hours is None else max_runtime_hours,
        max_steps=steps if max_steps is None else max_steps,
        max_concurrent_rollouts=max_concurrent_rollouts,
        warm_start_step=adapter_step,
    )
    if not math.isfinite(cfg.max_runtime_hours) or cfg.max_runtime_hours <= 0:
        raise ValueError("max_runtime_hours must be a positive finite number")
    if phase == "main" and cfg.max_runtime_hours > 6.0:
        raise ValueError("main max_runtime_hours cannot exceed the six-hour Modal function envelope")
    if cfg.max_steps <= 0 or cfg.checkpoint_every_steps <= 0:
        raise ValueError("max_steps and checkpoint_every_steps must be positive")
    if (cfg.planned_known_total_usd > cfg.phase_budget_usd
            or cfg.voluntary_known_cost_estimate_usd > cfg.phase_budget_usd):
        max_hours = (
            cfg.phase_budget_usd - MIN_SANDBOX_STORAGE_RESERVE_USD
        ) / (GPU_HOURLY_USD[gpu] * cfg.gpu_count + CPU_MEMORY_HOURLY_USD)
        raise ValueError(
            f"{gpu} GPU+CPU/memory estimate plus sandbox reserve would be "
            f"${cfg.planned_known_total_usd:.2f}, above the ${cfg.phase_budget_usd:.2f} {phase} allocation. "
            f"Use max_runtime_hours <= {max_hours:.3f}."
        )
    if cfg.max_runtime_hours > cfg.hard_runtime_hours:
        raise ValueError(
            f"{phase} max_runtime_hours cannot exceed the {cfg.hard_runtime_hours:.1f}-hour Modal function envelope"
        )
    if adapter_step != DEFAULT_ADAPTER_STEP:
        raise ValueError("only the released step-160 adapter is supported for warm start")
    return cfg


def make_real_repo_config(*, max_steps: int = 8) -> TrainingConfig:
    """Small B200 run from the published adapter on a qualified real-repo pool."""
    from dataclasses import replace

    config = make_config(
        gpu="B200", phase="main", group_size=4, max_steps=max_steps,
        max_concurrent_rollouts=4, max_runtime_hours=1.5,
    )
    return replace(config, experiment_mode="real_repo_release_v1")


def assert_adapter_only_optimizer(model: Any, optimizer: Any) -> set[str]:
    """Require optimizer parameters to be exactly the trainable LoRA tensors."""
    names_by_id = {id(param): name for name, param in model.named_parameters()}
    trainable = {id(param) for param in model.parameters() if param.requires_grad}
    bad = [
        name for name, param in model.named_parameters()
        if param.requires_grad and "lora_" not in name
    ]
    if bad:
        raise TrainingPreflightError(
            "non-LoRA model parameters are trainable: " + ", ".join(bad[:8])
        )
    optimizer_ids = {
        id(param)
        for group in optimizer.param_groups
        for param in group["params"]
    }
    if not trainable or optimizer_ids != trainable:
        missing = trainable - optimizer_ids
        unexpected = optimizer_ids - trainable
        raise TrainingPreflightError(
            f"optimizer scope mismatch (missing={len(missing)}, unexpected={len(unexpected)})"
        )
    if any(param_id not in names_by_id for param_id in optimizer_ids):
        raise TrainingPreflightError("optimizer contains a parameter outside the policy model")
    return {names_by_id[param_id] for param_id in trainable}


def frozen_parameters_digest(model: Any) -> str:
    """Stream-hash all frozen base parameters without keeping a second base copy."""
    import hashlib

    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        if param.requires_grad:
            continue
        digest.update(name.encode("utf-8"))
        tensor = param.detach().to(device="cpu").contiguous()
        digest.update(tensor.view(-1).view(__import__("torch").uint8).numpy().tobytes())
        del tensor
    return digest.hexdigest()


def lora_parameters_digest(model: Any) -> str:
    """Fingerprint trainable adapter weights only, for the pilot no-op gate."""
    import hashlib

    digest = hashlib.sha256()
    found = False
    for name, param in model.named_parameters():
        if "lora_" not in name:
            continue
        found = True
        digest.update(name.encode("utf-8"))
        digest.update(param.detach().to(device="cpu").contiguous().view(-1).view(__import__("torch").uint8).numpy().tobytes())
    if not found:
        raise TrainingPreflightError("no LoRA parameters were found for pilot identity check")
    return digest.hexdigest()


def source_adapter_sha256(folder: Path) -> str:
    """Verify the exact released adapter bytes and return their combined fingerprint.

    Hugging Face cache layouts differ across runtimes. Snapshot symlink targets
    are accepted only because both the resolved contents and sizes are pinned
    to the official immutable Hub revision above. Candidate checkpoints still
    use the stricter no-symlink artifact hash in ``pi_modal.artifacts``.
    """
    digest = hashlib.sha256()
    for name, (expected_size, expected_sha256) in RELEASED_ADAPTER_FILE_HASHES.items():
        path = folder / name
        try:
            if not path.is_file():
                raise OSError("not a regular file")
            size = path.stat().st_size
            with path.open("rb") as stream:
                file_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError as exc:
            raise TrainingPreflightError(f"warm-start snapshot is missing {name}") from exc
        if size != expected_size or file_hash != expected_sha256:
            raise TrainingPreflightError(f"warm-start snapshot {name} differs from the pinned Hub file")
        digest.update(name.encode("ascii") + b"\0" + bytes.fromhex(file_hash))
    return digest.hexdigest()


def warm_start_adapter_sha256(phase: str, folder: Path) -> str:
    """Use Hub byte pins for smoke and strict durable-artifact hashing for continuations."""
    if phase == "smoke":
        return source_adapter_sha256(folder)
    if phase not in {"main", "recovery"}:
        raise TrainingPreflightError(f"unsupported adapter warm-start phase {phase!r}")
    from .artifacts import checkpoint_sha256

    try:
        return checkpoint_sha256(folder)
    except (OSError, ValueError) as exc:
        raise TrainingPreflightError("continuation warm-start is not a strict durable adapter checkpoint") from exc


def assert_finite_trainables(model: Any, optimizer: Any) -> None:
    import torch

    for name, param in model.named_parameters():
        if param.requires_grad and not torch.isfinite(param).all().item():
            raise TrainingPreflightError(f"non-finite trainable parameter after update: {name}")
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value) and (value.is_floating_point() or value.is_complex()):
                if not torch.isfinite(value).all().item():
                    raise TrainingPreflightError(f"optimizer state {key!r} contains non-finite values")


def require_supported_runtime() -> tuple[Any, Any, Any]:
    """Load pinned runtime APIs only after a cloud launch has been explicitly approved."""
    from importlib.metadata import PackageNotFoundError, version

    expected = {"trl": "1.18.0", "openenv": "0.7.0"}
    expected_kernels = {
        "einops": ("einops", "0.8.2"),
        "apache-tvm-ffi": ("tvm_ffi", "0.1.11"),
        "nvidia-cutlass-dsl": ("cutlass", "4.8.0"),
    }
    for package, exact in expected.items():
        try:
            actual = version(package)
        except PackageNotFoundError as exc:
            raise TrainingPreflightError(f"training dependency missing: {package}=={exact}") from exc
        if actual != exact:
            raise TrainingPreflightError(f"requires {package}=={exact}, found {actual}")
    for package, (module, exact) in expected_kernels.items():
        try:
            actual = version(package)
            module_spec = importlib.util.find_spec(module)
        except (PackageNotFoundError, ImportError, ValueError) as exc:
            raise TrainingPreflightError(f"training kernel dependency missing: {package}=={exact}") from exc
        if actual != exact or module_spec is None:
            raise TrainingPreflightError(
                f"requires importable {module} from {package}=={exact}, found {actual}"
            )
    patch_pinned_trl_qsize_telemetry()
    try:
        from datasets import load_dataset
        from kernels import get_kernel
        from openenv.core.harness import ResourceSessionFactory, TrainableSession, TrainingTrace
        from openenv.core.harness.capture.server import create_app
        from peft import PeftConfig, PeftModel
        from transformers import AutoModelForImageTextToText, TrainerCallback
        from trl import AsyncGRPOConfig
        from trl.experimental.async_grpo.openenv_harness import HarnessAsyncGRPOTrainer
    except ImportError as exc:
        raise TrainingPreflightError(f"training stack import failed: {exc}") from exc
    if not callable(get_kernel):
        raise TrainingPreflightError("the trainer needs the Hugging Face kernels runtime")
    if not callable(getattr(TrainingTrace, "from_entries", None)):
        raise TrainingPreflightError("pinned OpenEnv lacks its validated TrainingTrace.from_entries constructor")
    from .harbor_pi import PiCaptureSession, PiCaptureSessionFactory

    if not issubclass(PiCaptureSession, TrainableSession):
        raise TrainingPreflightError("Pi capture session no longer implements OpenEnv TrainableSession")
    required_session_methods = ("wait_for_completion", "fetch_training_trace", "verify", "close")
    if not all(callable(getattr(PiCaptureSession, name, None)) for name in required_session_methods):
        raise TrainingPreflightError("Pi capture session no longer implements the pinned TRL session contract")
    if getattr(PiCaptureSession, "__abstractmethods__", None):
        raise TrainingPreflightError("Pi capture session leaves required OpenEnv session methods abstract")
    if not callable(getattr(ResourceSessionFactory, "create", None)) or not callable(getattr(PiCaptureSessionFactory, "create", None)):
        raise TrainingPreflightError("pinned OpenEnv resource factory contract changed")
    capture_required = {"require_registered", "capture_level", "admin_key", "max_output_tokens", "max_model_calls"}
    if not capture_required.issubset(inspect.signature(create_app).parameters):
        raise TrainingPreflightError("pinned OpenEnv capture server API changed")
    trainer_required = {"model", "harness_session_factory", "train_dataset", "args", "processing_class", "peft_config", "rollout_reward_fn"}
    if not trainer_required.issubset(inspect.signature(HarnessAsyncGRPOTrainer).parameters):
        raise TrainingPreflightError("pinned TRL HarnessAsyncGRPOTrainer API changed")
    return (load_dataset, (PeftConfig, PeftModel), (AutoModelForImageTextToText, TrainerCallback, AsyncGRPOConfig, HarnessAsyncGRPOTrainer))


def verify_frozen_dataset(manifest: Mapping[str, Any], dataset: Any, *, min_tasks: int) -> None:
    """Bind the training split to exactly the qualified task IDs and instructions."""
    if not min_tasks <= len(dataset) <= 200 or not {"task_id", "prompt"}.issubset(dataset.column_names):
        raise TrainingPreflightError("training split must contain qualified task_id and prompt rows within the task limit")
    qualified = {}
    for task in manifest["tasks"]:
        task_id = task.get("task_id")
        prompt_sha = task.get("prompt_sha256")
        if (not isinstance(task_id, str) or not task_id or task_id in qualified
                or not isinstance(prompt_sha, str) or re.fullmatch(r"[a-f0-9]{64}", prompt_sha) is None):
            raise TrainingPreflightError("qualified tasks need unique IDs and frozen instruction hashes")
        qualified[task_id] = prompt_sha
    observed = {}
    for row in dataset:
        task_id, prompt = row["task_id"], row["prompt"]
        if (not isinstance(task_id, str) or not task_id or task_id in observed
                or not isinstance(prompt, str) or not prompt.strip()):
            raise TrainingPreflightError("training rows need unique task IDs and nonempty instruction strings")
        observed[task_id] = hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()
    if observed != qualified or len(set(observed.values())) != len(observed):
        raise TrainingPreflightError("training split does not match the exact qualified instructions")


def load_qualified_campaign(cfg: TrainingConfig, inputs: Mapping[str, str]):
    """Load local prompt rows and join them to the separately qualified execution map."""
    load_dataset, _, _ = require_supported_runtime()
    root = Path(inputs["PI_TASK_ROOT"]).resolve(strict=True)
    manifest_path = Path(inputs["PI_TASK_MANIFEST"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows_path = Path(inputs["PI_TASK_JSONL"])
    observed_revision = hashlib.sha256(rows_path.read_bytes()).hexdigest()
    if manifest.get("dataset_revision") != observed_revision:
        raise TrainingPreflightError("campaign dataset revision does not match frozen JSONL SHA-256")
    dataset = load_dataset("json", data_files=str(rows_path), split="train")
    verify_frozen_dataset(manifest, dataset, min_tasks=cfg.group_size)
    if len(dataset) > 200:
        raise TrainingPreflightError("training campaign exceeds the 200-task safety limit")
    task_map: dict[str, dict[str, Any]] = {}
    for record in manifest["tasks"]:
        task_id = record.get("task_id")
        if not isinstance(task_id, str) or not task_id or task_id in task_map:
            raise TrainingPreflightError("execution manifest task IDs must be unique nonempty strings")
        required = {"workspace_path", "owned_paths", "public_check", "verifier", "verifier_path", "verifier_sha256"}
        if not required.issubset(record):
            raise TrainingPreflightError(f"execution record {task_id!r} is missing trusted runner fields")
        workspace = (root / record["workspace_path"]).resolve(strict=True)
        if (not workspace.is_dir() or not workspace.is_relative_to(root)
                or not workspace.is_relative_to(root / "snapshots")):
            raise TrainingPreflightError(f"task {task_id!r} workspace escapes the campaign root")
        expected_workspace = record.get("revision", {}).get("content_sha256")
        try:
            from .tasks import workspace_digest
            observed_workspace = workspace_digest(workspace)
        except (ImportError, OSError, ValueError) as exc:
            raise TrainingPreflightError(f"task {task_id!r} snapshot could not be fingerprinted") from exc
        if observed_workspace != expected_workspace:
            raise TrainingPreflightError(f"task {task_id!r} snapshot does not match its frozen content digest")
        verifier = (root / record["verifier_path"]).resolve(strict=True)
        if (not verifier.is_file() or verifier.is_relative_to(workspace)
                or not verifier.is_relative_to(root / "private" / "verifiers")):
            raise TrainingPreflightError(f"task {task_id!r} verifier must be a separate trusted file")
        expected = record["verifier_sha256"]
        if not isinstance(expected, str) or hashlib.sha256(verifier.read_bytes()).hexdigest() != expected:
            raise TrainingPreflightError(f"task {task_id!r} verifier hash does not match the frozen manifest")
        public_check = record["public_check"]
        verifier_argv = record["verifier"]
        if isinstance(public_check, Mapping):
            public_check = public_check.get("argv")
        if isinstance(verifier_argv, Mapping):
            verifier_argv = verifier_argv.get("argv")
        if not isinstance(public_check, list) or not public_check or not isinstance(verifier_argv, list) or not verifier_argv:
            raise TrainingPreflightError(f"task {task_id!r} check commands must be nonempty argv arrays")
        if not any("{check_dir}" in str(arg) for arg in verifier_argv):
            raise TrainingPreflightError(f"task {task_id!r} verifier must use the isolated check directory")
        if cfg.experiment_mode == "real_repo_release_v1":
            scope = record.get("source_scope")
            if (not isinstance(scope, Mapping)
                    or set(scope) != {"include", "exclude", "max_files"}
                    or scope.get("include") != record.get("owned_paths")
                    or not isinstance(scope.get("exclude"), list) or not scope["exclude"]
                    or isinstance(scope.get("max_files"), bool)
                    or not isinstance(scope.get("max_files"), int)
                    or not 1 <= scope["max_files"] <= 10_000):
                raise TrainingPreflightError(f"task {task_id!r} lacks a frozen production-source scope")
            workspace_limit = record.get("workspace_max_bytes")
            if (isinstance(workspace_limit, bool) or not isinstance(workspace_limit, int)
                    or not 16_000_000 < workspace_limit <= 64_000_000):
                raise TrainingPreflightError(f"task {task_id!r} lacks an explicit bounded full-tree size")
            if record.get("public_environment") != {"PYTHON": "/opt/pi-realrepo-transfer-py311/bin/python"}:
                raise TrainingPreflightError(f"task {task_id!r} public environment differs from the pinned Python 3.11 runtime")
            if public_check != ["/bin/sh", "/workspace/.pi-calibration/check.sh", "{workspace}"]:
                raise TrainingPreflightError(f"task {task_id!r} public check differs from the frozen public runner")
            if verifier_argv != ["/opt/pi-realrepo-transfer-py311/bin/python", "/trusted/score.py", "{check_dir}"]:
                raise TrainingPreflightError(f"task {task_id!r} hidden verifier command differs from the isolated pinned runner")
            assets = record.get("verifier_assets")
            if not isinstance(assets, list) or not assets:
                raise TrainingPreflightError(f"task {task_id!r} is missing private verifier sidecars")
            names: set[str] = set()
            for asset in assets:
                if not isinstance(asset, Mapping) or set(asset) != {"path", "name", "sha256"}:
                    raise TrainingPreflightError(f"task {task_id!r} has a malformed private verifier sidecar")
                name = asset.get("name")
                path_value = asset.get("path")
                digest = asset.get("sha256")
                sidecar = (root / str(path_value)).resolve(strict=True) if isinstance(path_value, str) else Path("/")
                if (not isinstance(name, str) or Path(name).name != name or name in {"", ".", ".."}
                        or name == Path(str(record["verifier_path"])).name or name in names
                        or not isinstance(digest, str) or re.fullmatch(r"[a-f0-9]{64}", digest) is None
                        or not sidecar.is_file() or not sidecar.is_relative_to(root / "private" / "verifiers")
                        or sidecar.is_relative_to(workspace)
                        or sidecar.stat().st_size > 8_000_000
                        or hashlib.sha256(sidecar.read_bytes()).hexdigest() != digest):
                    raise TrainingPreflightError(f"task {task_id!r} private verifier sidecar failed its path/hash check")
                names.add(name)
                asset["path"] = str(sidecar)
        task_map[task_id] = {**record, "workspace": str(workspace), "verifier_path": str(verifier),
                             "verifier": verifier_argv, "public_check": public_check}
    if {row["task_id"] for row in dataset} != set(task_map):
        raise TrainingPreflightError("train rows and execution manifest must enumerate the same task IDs")
    if cfg.experiment_mode == "screened_release_v1":
        from .screened_training import admission, weighted_indices
        selected = admission(root, Path(inputs["PI_SCREEN_REPORT"]))
        dataset = dataset.select(weighted_indices(list(dataset["task_id"]), selected)).shuffle(seed=160)
    return dataset, task_map, manifest, observed_revision


def preflight_cloud_training(cfg: TrainingConfig, env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """CPU-only qualified-data/API gate, completed before Modal allocates GPUs."""
    import importlib.metadata
    from .harbor_pi import PI_VERSION, verify_pi_cli

    env = os.environ if env is None else env
    real_repo_readiness = None
    real_repo_environment_root = None
    if cfg.experiment_mode == "real_repo_release_v1":
        if cfg != make_real_repo_config():
            raise TrainingPreflightError("real-repository training must use the pinned fresh-release B200 pilot config")
        readiness_path = env.get("PI_REAL_REPO_READINESS_JSON", "")
        if not readiness_path:
            raise TrainingPreflightError("real-repository training requires its content-addressed readiness receipt")
        try:
            real_repo_readiness = json.loads(Path(readiness_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TrainingPreflightError("real-repository readiness receipt is missing or invalid") from exc
        if not isinstance(real_repo_readiness, dict):
            raise TrainingPreflightError("real-repository readiness receipt must be an object")
        claimed = real_repo_readiness.get("receipt_sha256")
        canonical = json.dumps(
            {key: value for key, value in real_repo_readiness.items() if key != "receipt_sha256"},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        if (not isinstance(claimed, str) or hashlib.sha256(canonical).hexdigest() != claimed
                or real_repo_readiness.get("primary_mixed_repo_gate_passed") is not True
                or real_repo_readiness.get("training_dispatch_authorized") is not True
                or real_repo_readiness.get("status") != "training_dispatch_authorized"):
            raise TrainingPreflightError("real-repository primary evidence or explicit dispatch gate has not passed")
        environment_path = env.get("PI_REAL_REPO_ENVIRONMENT_ROOT", "")
        if not environment_path:
            raise TrainingPreflightError("real-repository training requires the pinned Linux environment bundle")
        real_repo_environment_root = _validate_real_repo_environment_bundle(environment_path)
    inputs = validate_cloud_inputs(env)
    if cfg.experiment_mode not in {"legacy", "screened_release_v1", "real_repo_release_v1"}:
        raise TrainingPreflightError("unknown training experiment mode")
    if cfg.experiment_mode == "screened_release_v1":
        from .screened_training import make_screened_config, make_recovery_config
        if cfg != (make_recovery_config() if cfg.recovery_mode else make_screened_config()):
            raise TrainingPreflightError("screened experiment must retain the pinned B200 training controls")
    if (cfg.experiment_mode == "screened_release_v1") != bool(env.get("PI_SCREENED_CORPUS_ROOT")):
        raise TrainingPreflightError("screened corpus requires its explicit released-policy mode")
    if env.get("PI_CONTINUATION_CORPUS_ROOT") and cfg.phase == "smoke":
        raise TrainingPreflightError("expanded continuation corpora require the main or recovery phase")
    development_preflight = None
    if cfg.experiment_mode == "screened_release_v1":
        from .screened_eval import validate_development_inputs
        development_preflight = validate_development_inputs(env)
    _dataset, _task_map, manifest, dataset_revision = load_qualified_campaign(cfg, inputs)
    if cfg.experiment_mode == "real_repo_release_v1":
        candidates = real_repo_readiness.get("training_candidates")
        if not isinstance(candidates, list):
            raise TrainingPreflightError("real-repository readiness lacks the frozen transfer task set")
        candidate_by_id = {str(item.get("task_id")): item for item in candidates if isinstance(item, dict)}
        if set(candidate_by_id) != set(_task_map):
            raise TrainingPreflightError("readiness and native execution manifest task IDs differ")
        for task_id, task in _task_map.items():
            candidate = candidate_by_id[task_id]
            if (task.get("repository") != candidate.get("repository")
                    or task.get("source_checkout_sha256") != candidate.get("source_checkout_sha256")
                    or task.get("verifier_sha256") != candidate.get("verifier_sha256")
                    or task.get("public_asset_sha256") != candidate.get("public_asset_sha256")
                    or candidate.get("role") not in {"signal", "exploration"}):
                raise TrainingPreflightError(f"{task_id}: readiness lineage differs from the train task manifest")
        if len(set(real_repo_readiness.get("primary_calibration", {}).get("mixed_repositories", []))) < 2:
            raise TrainingPreflightError("real-repository readiness does not retain two mixed primary repositories")
    load_dataset, (PeftConfig, _), _runtime = require_supported_runtime()
    from trl import AsyncGRPOConfig
    config_values = {
        "num_generations": cfg.group_size,
        "max_completion_length": cfg.max_completion_tokens,
        "temperature": cfg.temperature,
        "score_centering": False,
        "learning_rate": cfg.learning_rate,
        "max_steps": cfg.max_steps,
        "max_concurrent_rollouts": cfg.max_concurrent_rollouts,
        "max_staleness": cfg.max_staleness,
        "token_budget": cfg.token_budget,
        "bf16": True,
        "gradient_checkpointing": True,
        "save_strategy": "steps",
        "save_steps": cfg.checkpoint_every_steps,
        "output_dir": str(Path(inputs["PI_DURABLE_VOLUME_PATH"]) / cfg.phase),
        "vllm_server_base_url": "http://127.0.0.1:8000",
        "weight_sync_steps": 1,
    }
    unsupported = sorted(set(config_values) - set(inspect.signature(AsyncGRPOConfig).parameters))
    if unsupported:
        raise TrainingPreflightError("pinned AsyncGRPOConfig missing controls: " + ", ".join(unsupported))
    verify_pi_cli(env=env)
    recovery_preflight = None
    if cfg.recovery_mode:
        from .screened_training import validate_recovery_inputs
        recovery_preflight = validate_recovery_inputs(json.loads(env["PI_RECOVERY_PARAMETERS"]))
        if recovery_preflight["dataset_revision"] != dataset_revision:
            raise TrainingPreflightError("recovery effective dataset changed")
    adapter = inputs["PI_RELEASED_ADAPTER"]
    pilot_dataset_revision = None
    warm_start_adapter_sha256 = None
    if cfg.recovery_mode:
        adapter = recovery_preflight["checkpoint_path"]
        warm_start_adapter_sha256 = recovery_preflight["adapter_sha256"]
    elif cfg.phase != "smoke" and cfg.experiment_mode == "legacy":
        adapter = env.get("PI_RESUME_ADAPTER", "")
        if not adapter or not Path(adapter).is_dir():
            raise TrainingPreflightError("main/recovery requires a local adapter from a passed pilot")
        pilot_dataset_revision, warm_start_adapter_sha256 = _verify_pilot_resume(
            cfg, env, adapter, dataset_revision,
        )
    else:
        from huggingface_hub import snapshot_download

        adapter = snapshot_download(
            repo_id=RELEASED_ADAPTER, revision=RELEASED_ADAPTER_REVISION,
            local_files_only=True,
        )
        # Read and verify the complete 638 MB pinned source now, during the
        # CPU preflight, before any training GPU is allocated.
        warm_start_adapter_sha256 = source_adapter_sha256(Path(adapter))
    peft_cfg = PeftConfig.from_pretrained(
        adapter, local_files_only=True,
    )
    if (getattr(peft_cfg, "r", None) != cfg.lora_rank or getattr(peft_cfg, "lora_alpha", None) != cfg.lora_alpha
            or getattr(peft_cfg, "base_model_name_or_path", None) != BASE_MODEL):
        raise TrainingPreflightError("warm-start adapter must be the pinned base model with LoRA rank 32 / alpha 64")
    return {
        "passed": True,
        "experiment_mode": cfg.experiment_mode,
        "development_preflight": development_preflight,
        "recovery_preflight": recovery_preflight,
        "screen_sha256": (hashlib.sha256(Path(inputs["PI_SCREEN_REPORT"]).read_bytes()).hexdigest()
                          if cfg.experiment_mode == "screened_release_v1" else None),
        "real_repo_readiness_sha256": (hashlib.sha256(Path(env["PI_REAL_REPO_READINESS_JSON"]).read_bytes()).hexdigest()
                                       if cfg.experiment_mode == "real_repo_release_v1" else None),
        "real_repo_environment_root": str(real_repo_environment_root) if real_repo_environment_root else None,
        "trl": importlib.metadata.version("trl"),
        "openenv": importlib.metadata.version("openenv"),
        "pi": PI_VERSION,
        "dataset_revision": dataset_revision,
        "pilot_dataset_revision": pilot_dataset_revision,
        "continuation_mode": cfg.experiment_mode if cfg.experiment_mode != "legacy" else ("expanded" if env.get("PI_CONTINUATION_CORPUS_ROOT") else ("same_dataset" if cfg.phase != "smoke" else "pilot")),
        "tasks": len(_dataset),
        "phase": cfg.phase,
        "group_size": cfg.group_size,
        "max_concurrent_rollouts": cfg.max_concurrent_rollouts,
        "max_steps": cfg.max_steps,
        "max_runtime_hours": cfg.max_runtime_hours,
        "hard_runtime_hours": cfg.hard_runtime_hours,
        "voluntary_stop_margin_seconds": cfg.voluntary_stop_margin_seconds,
        "token_budget": cfg.token_budget,
        "manifest_sha256": hashlib.sha256(Path(inputs["PI_TASK_MANIFEST"]).read_bytes()).hexdigest(),
        "adapter_source": adapter,
        "warm_start_adapter_sha256": warm_start_adapter_sha256,
        "voluntary_gpu_estimate_usd": cfg.voluntary_gpu_estimate_usd,
        "gpu_cost_ceiling_usd": cfg.gpu_budget_usd,
        "voluntary_known_cost_estimate_usd": cfg.voluntary_known_cost_estimate_usd,
        "planned_known_cost_usd": cfg.planned_known_total_usd,
        "phase_allocation_usd": cfg.phase_budget_usd,
        "capture": "native OpenEnv token capture over per-session Pi API keys",
        "network_spend": False,
    }


def _validate_real_repo_environment_bundle(path_value: str) -> Path:
    """Validate the only dependency bundle permitted by the real-repo actor."""
    try:
        root = Path(path_value).resolve(strict=True)
        lock = root / "requirements-linux-x86_64.lock"
        recreation = root / "recreate.sh"
        wheel_manifest = root / "wheelhouse.sha256.json"
        if not root.is_dir() or any(item.is_symlink() for item in (lock, recreation, wheel_manifest)):
            raise ValueError("environment bundle path is not a regular directory")
        if hashlib.sha256(lock.read_bytes()).hexdigest() != TRANSFER_ENVIRONMENT_LOCK_SHA256:
            raise ValueError("Linux lock hash mismatch")
        if hashlib.sha256(recreation.read_bytes()).hexdigest() != TRANSFER_ENVIRONMENT_RECREATE_SHA256:
            raise ValueError("recreate script hash mismatch")
        if hashlib.sha256(wheel_manifest.read_bytes()).hexdigest() != TRANSFER_WHEELHOUSE_MANIFEST_SHA256:
            raise ValueError("wheelhouse manifest hash mismatch")
        wheel_doc = json.loads(wheel_manifest.read_text(encoding="utf-8"))
        platform = wheel_doc.get("platforms", {}).get("linux-x86_64", {})
        packages = platform.get("packages", {})
        if wheel_doc.get("python") != "CPython 3.11" or not isinstance(packages, dict) or not packages:
            raise ValueError("wheelhouse manifest has an unexpected platform/runtime")
        wheel_root = root / "wheelhouse" / "linux-x86_64"
        for package, item in packages.items():
            if not isinstance(item, dict) or not isinstance(item.get("filename"), str):
                raise ValueError("wheelhouse package metadata is malformed")
            filename = item["filename"]
            if Path(filename).name != filename:
                raise ValueError("wheelhouse entry escapes its bundle")
            wheel = wheel_root / filename
            if (wheel.is_symlink() or not wheel.is_file()
                    or wheel.stat().st_size != item.get("size_bytes")
                    or hashlib.sha256(wheel.read_bytes()).hexdigest() != item.get("sha256")):
                raise ValueError(f"wheelhouse package failed its pinned hash: {package}")
        if not root.is_relative_to(MODAL_INPUTS_ROOT.resolve(strict=True)):
            raise ValueError("environment bundle must be under the mounted immutable Modal input volume")
        return root
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise TrainingPreflightError(f"real-repository Python environment bundle is invalid: {exc}") from exc


def _verify_pilot_resume(
    cfg: TrainingConfig, env: Mapping[str, str], adapter: str, dataset_revision: str,
) -> tuple[str, str]:
    evidence_path = env.get("PI_PILOT_EVIDENCE_JSON", "")
    try:
        evidence = json.loads(Path(evidence_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingPreflightError("main/recovery requires a readable, passed pilot receipt") from exc
    digest = warm_start_adapter_sha256(cfg.phase, Path(adapter))
    continuation_root = env.get("PI_CONTINUATION_CORPUS_ROOT")
    if continuation_root:
        if cfg.phase == "smoke":
            raise TrainingPreflightError("expanded continuation corpora are only valid for main/recovery phases")
        pilot_root = Path(env.get("PI_PILOT_TASK_ROOT", DEFAULT_PILOT_TASK_ROOT)).resolve(strict=True)
        pilot_env = dict(env)
        pilot_env.pop("PI_CONTINUATION_CORPUS_ROOT", None)
        pilot_env["PI_TASK_ROOT"] = str(pilot_root)
        pilot_env["PI_TASK_JSONL"] = str(pilot_root / "train.jsonl")
        pilot_env["PI_TASK_MANIFEST"] = str(pilot_root / "execution_manifest.json")
        try:
            validate_cloud_inputs(pilot_env)
            pilot_execution = json.loads((pilot_root / "execution_manifest.json").read_text(encoding="utf-8"))
            expanded_execution = json.loads(Path(env["PI_TASK_MANIFEST"]).read_text(encoding="utf-8"))
            pilot_revision = hashlib.sha256((pilot_root / "train.jsonl").read_bytes()).hexdigest()
            verify_pilot_task_subset(
                (pilot_root / "train.jsonl").read_bytes(), pilot_execution,
                Path(env["PI_TASK_JSONL"]).read_bytes(), expanded_execution,
            )
        except (OSError, json.JSONDecodeError, KeyError) as exc:
            raise TrainingPreflightError("expanded corpus could not prove its frozen pilot ancestor") from exc
        evidence_dataset_revision = pilot_revision
    else:
        evidence_dataset_revision = dataset_revision
        pilot_revision = dataset_revision
    if not (
        evidence.get("passed") is True and evidence.get("finite_first_update") is True
        and evidence.get("base_unchanged") is True and evidence.get("adapter_roundtrip") is True
        and evidence.get("adapter_changed") is True and evidence.get("base_model") == BASE_MODEL
        and evidence.get("base_model_revision") == BASE_MODEL_REVISION
        and evidence.get("released_adapter") == RELEASED_ADAPTER
        and evidence.get("released_adapter_revision") == RELEASED_ADAPTER_REVISION
        and evidence.get("dataset_revision") == evidence_dataset_revision and int(evidence.get("global_step", 0)) >= 1
        and evidence.get("adapter_sha256") == digest
    ):
        raise TrainingPreflightError("pilot receipt does not approve the exact resume adapter and campaign")
    return pilot_revision, digest


def _rows_by_id(jsonl_bytes: bytes) -> dict[str, bytes]:
    rows: dict[str, bytes] = {}
    for line in jsonl_bytes.splitlines():
        if not line.strip():
            raise TrainingPreflightError("frozen corpus JSONL must not contain blank rows")
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TrainingPreflightError("frozen corpus JSONL contains invalid JSON") from exc
        task_id = record.get("task_id") if isinstance(record, dict) else None
        if not isinstance(task_id, str) or not task_id or task_id in rows:
            raise TrainingPreflightError("frozen corpus JSONL task IDs must be unique")
        rows[task_id] = line
    return rows


def verify_pilot_task_subset(
    pilot_jsonl: bytes,
    pilot_execution: Mapping[str, Any],
    expanded_jsonl: bytes,
    expanded_execution: Mapping[str, Any],
) -> None:
    """Require the original qualified pilot tasks to remain byte-identical in a larger corpus."""
    pilot_rows, expanded_rows = _rows_by_id(pilot_jsonl), _rows_by_id(expanded_jsonl)
    pilot_tasks = {str(task.get("task_id")): task for task in pilot_execution.get("tasks", [])}
    expanded_tasks = {str(task.get("task_id")): task for task in expanded_execution.get("tasks", [])}
    if (set(pilot_rows) != set(pilot_tasks) or set(expanded_rows) != set(expanded_tasks)
            or not set(pilot_rows) < set(expanded_rows)):
        raise TrainingPreflightError("expanded corpus must strictly extend the exact qualified pilot task set")
    for task_id, raw_row in pilot_rows.items():
        if expanded_rows[task_id] != raw_row:
            raise TrainingPreflightError(f"expanded corpus changed pilot JSONL row {task_id!r}")
        original = json.dumps(pilot_tasks[task_id], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        expanded = json.dumps(expanded_tasks[task_id], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if original != expanded:
            raise TrainingPreflightError(f"expanded corpus changed qualified pilot task {task_id!r}")


def run_pi_training(
    cfg: TrainingConfig,
    env: Mapping[str, str] | None = None,
    *,
    capture_base_url: str,
    capture_admin_token: str,
    coach_queue_id: str,
    worker_app_name: str,
    worker_app_id: str,
) -> dict[str, Any]:
    """Train on real Pi sessions captured by OpenEnv's native proxy."""
    import importlib.metadata
    import time
    from datetime import datetime, timezone

    from .harbor_pi import PiCaptureSessionFactory, binary_outcome_reward

    began = time.monotonic()
    env = os.environ if env is None else env
    inputs = validate_cloud_inputs(env)
    preflight = preflight_cloud_training(cfg, env)
    dataset, task_map, manifest, dataset_revision = load_qualified_campaign(cfg, inputs)
    if (not isinstance(worker_app_name, str)
            or re.fullmatch(r"pi-adapter-training-workers-[a-z0-9-]{8,32}", worker_app_name) is None
            or not isinstance(worker_app_id, str) or not worker_app_id.startswith("ap-")):
        raise TrainingPreflightError("dedicated worker App identity is missing or invalid")
    if cfg.phase != "smoke" and cfg.experiment_mode == "legacy":
        pilot_dataset_revision, _verified_warm_start_sha256 = _verify_pilot_resume(
            cfg, env, env["PI_RESUME_ADAPTER"], dataset_revision,
        )
    else:
        pilot_dataset_revision = None
    # Every attempt owns an isolated TRL output tree. AsyncGRPO writes both
    # periodic trainer state and its vLLM LoRA sync files below output_dir.
    checkpoint_dir = Path(inputs["PI_DURABLE_VOLUME_PATH"]) / cfg.phase / f"run-{time.time_ns()}"
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    adapter_id = preflight["recovery_preflight"]["checkpoint_path"] if cfg.recovery_mode else (inputs["PI_RELEASED_ADAPTER"] if cfg.phase == "smoke" or cfg.experiment_mode != "legacy" else env["PI_RESUME_ADAPTER"])
    load_dataset, (PeftConfig, PeftModel), runtime = require_supported_runtime()
    AutoModelForImageTextToText, TrainerCallback, AsyncGRPOConfig, HarnessAsyncGRPOTrainer = runtime
    version_map = {
        name: importlib.metadata.version(name)
        for name in ("trl", "openenv", "transformers", "peft")
    }
    if not cfg.recovery_mode and (cfg.phase == "smoke" or cfg.experiment_mode != "legacy"):
        from huggingface_hub import snapshot_download

        adapter_path = Path(snapshot_download(
            repo_id=RELEASED_ADAPTER, revision=RELEASED_ADAPTER_REVISION, local_files_only=True,
        ))
    else:
        adapter_path = Path(adapter_id).resolve(strict=True)
    peft_cfg = PeftConfig.from_pretrained(adapter_path, local_files_only=True)
    if (getattr(peft_cfg, "r", None) != cfg.lora_rank or getattr(peft_cfg, "lora_alpha", None) != cfg.lora_alpha
            or getattr(peft_cfg, "base_model_name_or_path", None) != BASE_MODEL):
        raise TrainingPreflightError("warm-start must be the released r=32 / alpha=64 adapter")
    # The released serving config is inference-only. This trainer must update
    # that exact state, so opt the loaded PEFT config into trainable mode.
    peft_cfg.inference_mode = False
    kwargs = {
        "num_generations": cfg.group_size, "max_completion_length": cfg.max_completion_tokens,
        "temperature": cfg.temperature, "score_centering": False, "learning_rate": cfg.learning_rate,
        "max_steps": cfg.max_steps, "max_concurrent_rollouts": cfg.max_concurrent_rollouts,
        "max_staleness": cfg.max_staleness,
        "token_budget": cfg.token_budget, "bf16": True,
        "gradient_checkpointing": True, "save_strategy": "steps", "save_steps": cfg.checkpoint_every_steps,
        "save_total_limit": 3, "logging_steps": 1, "report_to": "none",
        "output_dir": str(checkpoint_dir),
        "vllm_server_base_url": "http://127.0.0.1:8000", "vllm_server_timeout": 1800.0,
        "rollout_worker_timeout": 600.0, "weight_sync_steps": 1,
    }
    unsupported = sorted(set(kwargs) - set(inspect.signature(AsyncGRPOConfig).parameters))
    if unsupported:
        raise TrainingPreflightError("pinned TRL config cannot express required controls: " + ", ".join(unsupported))
    args = AsyncGRPOConfig(**kwargs)
    model = AutoModelForImageTextToText.from_pretrained(
        cfg.model, revision=BASE_MODEL_REVISION, torch_dtype=__import__("torch").bfloat16,
        low_cpu_mem_usage=True, local_files_only=True,
    )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model, revision=BASE_MODEL_REVISION, local_files_only=True,
    )
    try:
        from safetensors.torch import load_file

        source_adapter = load_file(str(adapter_path / "adapter_model.safetensors"), device="cpu")
    except Exception as exc:
        raise TrainingPreflightError("could not inspect pinned released LoRA tensors") from exc
    source_adapter_hash = warm_start_adapter_sha256("smoke" if cfg.experiment_mode != "legacy" and not cfg.recovery_mode else cfg.phase, adapter_path)
    if source_adapter_hash != preflight.get("warm_start_adapter_sha256"):
        raise TrainingPreflightError("loaded warm-start adapter differs from the CPU preflight fingerprint")
    if hasattr(model, "config"):
        model.config.use_cache = False
    torch = __import__("torch")
    torch.cuda.reset_peak_memory_stats(device=0)
    model.to("cuda")
    training_started = time.monotonic()
    from functools import partial
    import tempfile
    reward_temp_dir = Path(tempfile.mkdtemp(prefix="pi-rollout-rewards-"))
    reward_db = reward_temp_dir / "outcomes.sqlite3"
    with sqlite3.connect(reward_db) as connection:
        connection.execute(
            """CREATE TABLE rollout_rewards (
                id INTEGER PRIMARY KEY,
                correctness REAL,
                tool_call_count INTEGER,
                efficiency_bonus REAL,
                reward REAL,
                reward_rule TEXT NOT NULL,
                captured_model_calls INTEGER,
                timed_out INTEGER NOT NULL
            )"""
        )
        connection.execute(
            """CREATE TABLE episode_provenance (
                provenance_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                group_id TEXT,
                episode_id TEXT NOT NULL,
                model_alias TEXT NOT NULL,
                model_version INTEGER NOT NULL,
                scored_reward REAL,
                status TEXT NOT NULL
            )"""
        )
    factory = partial(
        PiCaptureSessionFactory, worker_app_name=worker_app_name,
        capture_base_url=capture_base_url, admin_token=capture_admin_token, model="pi",
        coach_queue_id=coach_queue_id, provenance_db=str(reward_db),
        timeout_seconds=min(600.0, float(env.get("PI_EPISODE_TIMEOUT_SECONDS", "540"))),
        task_map=task_map,
        allow_real_repo_workspaces=cfg.experiment_mode == "real_repo_release_v1",
        real_repo_environment=(env.get("PI_REAL_REPO_ENVIRONMENT_ROOT")
                              if cfg.experiment_mode == "real_repo_release_v1" else None),
    )
    trainer = HarnessAsyncGRPOTrainer(
        model=model, args=args, train_dataset=dataset, harness_session_factory=factory,
        rollout_reward_fn=partial(
            _recording_binary_outcome_reward, receipt_db=str(reward_db), phase=cfg.phase,
        ),
        peft_config=peft_cfg,
        processing_class=tokenizer,
    )
    assert_native_lora_sync(trainer)
    model = trainer.model
    try:
        from peft import get_peft_model_state_dict, set_peft_model_state_dict

        incompat = set_peft_model_state_dict(model, source_adapter)
        loaded_adapter = get_peft_model_state_dict(model)
    except Exception as exc:
        raise TrainingPreflightError("could not inject the released LoRA state after TRL's model patch") from exc
    adapter_missing = [name for name in (getattr(incompat, "missing_keys", None) or []) if "lora_" in name]
    if adapter_missing or getattr(incompat, "unexpected_keys", None):
        raise TrainingPreflightError("TRL/PEFT wrapping reported missing or unexpected released adapter keys")
    if not source_adapter or set(source_adapter) != set(loaded_adapter):
        raise TrainingPreflightError("loaded adapter keys do not exactly match the pinned released checkpoint")
    for name, tensor in source_adapter.items():
        if not torch.isfinite(tensor).all().item():
            raise TrainingPreflightError(f"warm-start LoRA tensor contains non-finite values: {name}")
        actual = loaded_adapter[name].detach().to("cpu")
        if not torch.equal(actual, tensor):
            raise TrainingPreflightError(f"loaded LoRA tensor differs from checkpoint: {name}")
    print("[pi-training] released LoRA tensors matched exactly; creating optimizer", flush=True)
    trainer.create_optimizer()
    trainable_names = assert_adapter_only_optimizer(model, trainer.optimizer)
    if not trainable_names:
        raise TrainingPreflightError("empty LoRA optimizer; refusing training")
    print("[pi-training] starting frozen base digest", flush=True)
    base_digest_before = frozen_parameters_digest(model)
    print("[pi-training] frozen base digest complete", flush=True)
    adapter_digest_before = lora_parameters_digest(model)
    deadline = float(env.get("PI_RUN_DEADLINE_MONOTONIC", began + cfg.max_runtime_hours * 3600))
    evidence_out = checkpoint_dir / "pilot-evidence.json"

    class PilotAndBudgetGate(TrainerCallback):
        def __init__(self) -> None:
            self.first_update_checked = cfg.recovery_mode
            self.development_decision = None
            self.resume_validated = False

        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if cfg.recovery_mode:
                if int(state.global_step) != 4 or trainer.lr_scheduler.last_epoch != 4:
                    raise TrainingPreflightError("native Trainer did not restore update-four scheduler/state")
                if lora_parameters_digest(model) != adapter_digest_before:
                    raise TrainingPreflightError("native resume loaded another adapter")
                for row in trainer.optimizer.state.values():
                    if int(row.get("step", -1)) != 4:
                        raise TrainingPreflightError("native Trainer did not restore update-four optimizer moments")
                assert_adapter_only_optimizer(model, trainer.optimizer)
                from .screened_training import assert_loaded_optimizer_checkpoint
                assert_loaded_optimizer_checkpoint(trainer, Path(preflight["recovery_preflight"]["checkpoint_path"]))
                expected_rollout = preflight["recovery_preflight"]["rollout_state"]
                if (trainer.model_version != expected_rollout["model_version"] + 1
                        or trainer.rollout_worker._loop_kwargs["dataset_start_index"] != expected_rollout["prompt_index"]):
                    raise TrainingPreflightError("native resume did not restore rollout cursor/version before generation")
                self.resume_validated = True
            return control

        def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if cfg.recovery_mode and not rng_resume_receipt.get("native_rng_restore_verified"):
                raise TrainingPreflightError("resumed optimizer update blocked before native RNG restoration")
            return control

        def on_step_end(self, args: Any, state: Any, control: Any, **callback_kwargs: Any) -> Any:
            assert_adapter_only_optimizer(model, trainer.optimizer)
            assert_finite_trainables(model, trainer.optimizer)
            current_step = int(state.global_step)
            if current_step == 1 and not self.first_update_checked:
                if frozen_parameters_digest(model) != base_digest_before:
                    raise TrainingPreflightError("base model parameters changed during first update")
                adapter_digest_after = lora_parameters_digest(model)
                if adapter_digest_after == adapter_digest_before:
                    raise TrainingPreflightError("first optimizer update made no LoRA change")
                adapter_dir = checkpoint_dir / "adapter-after-first-update"
                model.save_pretrained(adapter_dir, safe_serialization=True)
                try:
                    from peft import get_peft_model_state_dict
                    from safetensors.torch import load_file
                    from .artifacts import checkpoint_sha256
                    saved = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
                    live = get_peft_model_state_dict(model)
                    adapter_sha256 = checkpoint_sha256(adapter_dir)
                except Exception as exc:
                    raise TrainingPreflightError("could not reload and fingerprint the pilot adapter") from exc
                if not saved or set(live) != set(saved):
                    raise TrainingPreflightError("saved adapter differs from live LoRA state")
                for name, tensor in live.items():
                    if not torch.equal(tensor.detach().to("cpu"), saved[name]):
                        raise TrainingPreflightError(f"saved adapter differs after reload check: {name}")
                self.first_update_checked = True
                if cfg.phase == "smoke":
                    receipt = {
                        "passed": True, "finite_first_update": True, "base_unchanged": True,
                        "adapter_roundtrip": True, "adapter_changed": True,
                        "trl_version": version_map["trl"], "openenv_version": version_map["openenv"],
                        "base_model": cfg.model, "base_model_revision": BASE_MODEL_REVISION,
                        "released_adapter": RELEASED_ADAPTER,
                        "released_adapter_revision": RELEASED_ADAPTER_REVISION,
                        "warm_start_adapter_sha256": source_adapter_hash,
                        "warm_start_adapter_key_count": len(source_adapter),
                        "warm_start_exact_tensor_match": True,
                        "dataset_revision": dataset_revision, "group_size": cfg.group_size,
                        "global_step": current_step, "adapter_sha256": adapter_sha256,
                        "token_budget": cfg.token_budget,
                        "reward_rule": REWARD_RULE_BY_PHASE[cfg.phase],
                        "adapter_path": str(adapter_dir.relative_to(Path(inputs["PI_DURABLE_VOLUME_PATH"]))),
                        "training_elapsed_seconds_first_update": round(time.monotonic() - training_started, 2),
                        "trainer_gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device=0),
                        "trainer_gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(device=0),
                        "observed_reward_outcomes": _read_reward_receipts(reward_db),
                        "episode_provenance": _read_episode_provenance(reward_db),
                        "verified_at": datetime.now(timezone.utc).isoformat(),
                    }
                    evidence_out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
                    evidence_out.chmod(0o600)
            if cfg.experiment_mode == "screened_release_v1" and not cfg.recovery_mode and current_step == 4:
                from .screened_training import budget_plan, validate_dev_decision
                from .screened_eval import run_development_gate
                from .artifacts import checkpoint_sha256
                early_adapter = checkpoint_dir / "early-adapter"
                trainer.save_model(str(early_adapter))
                trainer._save_checkpoint(model, trial=None)
                import modal
                modal.Volume.from_name("pi-adapter-checkpoints").commit()
                request = {
                    "run_id": checkpoint_dir.name, "lineage_id": checkpoint_dir.name,
                    "adapter_sha256": checkpoint_sha256(early_adapter),
                    "dataset_revision": dataset_revision, "global_step": current_step,
                    "start_adapter_path": str(adapter_path), "early_adapter_path": str(early_adapter),
                    "dev_manifest_path": env["PI_DEV_MANIFEST"],
                    "dev_predeclaration_path": env["PI_DEV_PREDECLARATION"],
                    "dev_snapshots_path": env["PI_DEV_SNAPSHOTS"],
                    "train_manifest_path": str(Path(inputs["PI_TASK_ROOT"]) / "train_manifest.json"),
                    "final_manifest_path": env["PI_FINAL_MANIFEST"],
                    "total_phase_cost_cap_usd": 45.0,
                    "phase_elapsed_cost_bound_usd": (time.monotonic() - float(env.get("PI_RUN_STARTED_MONOTONIC", began)) + 300) / 3600 * (12.4992 + 1.27 + 32 * 0.379872) + 2.5,
                    "phase_planned_all_in_ceiling_usd": budget_plan()["planned_all_in_ceiling_usd"],
                    "gpu_hourly_usd": 12.4992, "deadline_monotonic": deadline,
                }
                (checkpoint_dir / "development-request.json").write_text(json.dumps(request, indent=2))
                private_request = {**request, "capture_base_url": capture_base_url,
                    "capture_admin_token": capture_admin_token, "coach_queue_id": coach_queue_id,
                    "worker_app_name": worker_app_name, "worker_app_id": worker_app_id}
                decision = run_development_gate(private_request, dict(env))
                self.development_decision = decision
                (checkpoint_dir / "development-decision.json").write_text(json.dumps(decision, indent=2))
                if not validate_dev_decision(request, decision):
                    control.should_training_stop = True
            if time.monotonic() >= deadline - (max(900, cfg.voluntary_stop_margin_seconds) if cfg.recovery_mode else cfg.voluntary_stop_margin_seconds):
                if not self.first_update_checked:
                    raise TrainingPreflightError("runtime budget nearly exhausted before pilot gate passed")
                trainer.save_model(str(checkpoint_dir / f"checkpoint-{current_step}-budget-stop"))
                control.should_training_stop = True
            return control

    pilot_gate = PilotAndBudgetGate()
    trainer.add_callback(pilot_gate)
    print("[pi-training] entering native AsyncGRPO trainer.train()", flush=True)
    if cfg.recovery_mode:
        from .screened_eval import run_development_gate
        from .screened_training import validate_dev_decision
        from huggingface_hub import snapshot_download
        recovery = preflight["recovery_preflight"]
        recovery_parameters = json.loads(env["PI_RECOVERY_PARAMETERS"])
        request = {
            "run_id": recovery["parent_run_id"], "lineage_id": recovery["parent_run_id"],
            "global_step": 4, "dataset_revision": dataset_revision,
            "adapter_sha256": recovery["adapter_sha256"], "early_adapter_path": recovery["early_adapter_path"],
            "start_adapter_path": snapshot_download(RELEASED_ADAPTER, revision=RELEASED_ADAPTER_REVISION, local_files_only=True),
            "dev_manifest_path": env["PI_DEV_MANIFEST"], "dev_snapshots_path": env["PI_DEV_SNAPSHOTS"],
            "dev_predeclaration_path": env["PI_DEV_PREDECLARATION"],
            "train_manifest_path": str(Path(inputs["PI_TASK_ROOT"]) / "train_manifest.json"),
            "final_manifest_path": env["PI_FINAL_MANIFEST"], "total_phase_cost_cap_usd": 45.,
            "phase_elapsed_cost_bound_usd": recovery["budget"]["parent_cost_upper_usd"] + (time.monotonic() - float(env["PI_RUN_STARTED_MONOTONIC"]) + 300) / 3600 * (12.4992 + 1.27 + 32 * .379872) + 2.5,
            "phase_planned_all_in_ceiling_usd": recovery["budget"]["combined_cost_upper_usd"],
            "gpu_hourly_usd": 12.4992, "deadline_monotonic": deadline - 300,
        }
        (checkpoint_dir / "recovery-inputs.json").write_text(json.dumps(recovery, indent=2))
        (checkpoint_dir / "development-request.json").write_text(json.dumps(request, indent=2))
        decision = run_development_gate({**request, "capture_base_url": capture_base_url,
            "capture_admin_token": capture_admin_token, "coach_queue_id": coach_queue_id,
            "worker_app_name": worker_app_name, "worker_app_id": worker_app_id}, dict(env))
        pilot_gate.development_decision = decision
        (checkpoint_dir / "development-decision.json").write_text(json.dumps(decision, indent=2))
        # Reserve a complete update plus checkpoint/finalization before resuming.
        parent = json.loads(Path(recovery["parent_result_path"]).read_text())
        next_step_seconds = max(600., float(parent.get("training_elapsed_seconds", 2400)) / 4 * 1.5)
        if not validate_dev_decision(request, decision) or time.monotonic() + next_step_seconds + 300 > deadline:
            result = {"passed": False, "status": "development_stop" if decision["decision"] != "continue" else "budget_stop_before_resume",
                "run_id": checkpoint_dir.name, "lineage_id": recovery["parent_run_id"],
                "optimizer_continuation": "resumed_same_optimizer_checkpoint", "optimizer_resumed": False,
                "global_step": 4, "recovery_inputs": recovery, "development_decision": decision,
                "adapter_sha256": recovery["adapter_sha256"], "adapter": recovery["early_adapter_path"],
                "dataset_revision": dataset_revision, "worker_app_name": worker_app_name, "worker_app_id": worker_app_id}
            (checkpoint_dir / "run-result.json").write_text(json.dumps(result, indent=2))
            return result
        from .screened_training import install_rng_resume_verification
        rng_resume_receipt = install_rng_resume_verification(trainer, Path(recovery["checkpoint_path"]))
        trainer.train(resume_from_checkpoint=recovery["checkpoint_path"])
    else:
        trainer.train()
    observed_rewards = _read_reward_receipts(reward_db)
    episode_provenance = _read_episode_provenance(reward_db)
    (checkpoint_dir / "rollout-rewards.json").write_text(
        json.dumps(observed_rewards, indent=2), encoding="utf-8",
    )
    (checkpoint_dir / "episode-provenance.json").write_text(
        json.dumps(episode_provenance, indent=2), encoding="utf-8",
    )
    import shutil

    shutil.rmtree(reward_temp_dir, ignore_errors=True)
    if cfg.recovery_mode and not pilot_gate.resume_validated:
        raise TrainingPreflightError("native optimizer resume was never verified")
    if not pilot_gate.first_update_checked:
        raise TrainingPreflightError("training ended without a verified finite first optimizer update")
    final_dir = checkpoint_dir / "final-adapter"
    trainer.save_model(str(final_dir))
    if not (final_dir / "adapter_config.json").is_file() or not (final_dir / "adapter_model.safetensors").is_file():
        raise TrainingPreflightError("final durable adapter checkpoint is incomplete")
    if frozen_parameters_digest(model) != base_digest_before:
        raise TrainingPreflightError("base model changed by the end of training")
    from .artifacts import checkpoint_sha256
    numeric_logs = [
        {str(key): value for key, value in row.items()
         if isinstance(value, (int, float)) and not isinstance(value, bool)}
        for row in trainer.state.log_history[-20:]
    ]
    result = {
        "passed": True, "run_id": checkpoint_dir.name, "lineage_id": checkpoint_dir.name,
        "development_decision": pilot_gate.development_decision, "phase": cfg.phase, "base_model": cfg.model,
        "base_model_revision": BASE_MODEL_REVISION, "source_adapter": adapter_id,
        "released_adapter": RELEASED_ADAPTER, "released_adapter_revision": RELEASED_ADAPTER_REVISION,
        "worker_app_name": worker_app_name, "worker_app_id": worker_app_id,
        "warm_start_adapter_sha256": source_adapter_hash,
        "warm_start_adapter_key_count": len(source_adapter), "warm_start_exact_tensor_match": True,
        "adapter": str(final_dir), "adapter_path": str(final_dir.relative_to(Path(inputs["PI_DURABLE_VOLUME_PATH"]))),
        "adapter_sha256": checkpoint_sha256(final_dir), "checkpoint_dir": str(checkpoint_dir),
        "global_step": int(trainer.state.global_step), "trainable_parameters": len(trainable_names),
        "group_size": cfg.group_size, "max_concurrent_rollouts": cfg.max_concurrent_rollouts,
        "max_steps": cfg.max_steps, "max_runtime_hours": cfg.max_runtime_hours,
        "hard_runtime_hours": cfg.hard_runtime_hours,
        "voluntary_stop_margin_seconds": cfg.voluntary_stop_margin_seconds,
        "gpu_cost_ceiling_usd": cfg.gpu_budget_usd,
        "voluntary_gpu_estimate_usd": cfg.voluntary_gpu_estimate_usd,
        "planned_known_cost_usd": cfg.planned_known_total_usd,
        "token_budget": cfg.token_budget,
        "reward_rule": REWARD_RULE_BY_PHASE[cfg.phase],
        "base_unchanged": True, "finite_first_update": True, "adapter_roundtrip": True,
        "adapter_changed": True, "dataset_revision": dataset_revision,
        "pilot_dataset_revision": pilot_dataset_revision,
        "continuation_mode": cfg.experiment_mode if cfg.experiment_mode != "legacy" else ("expanded" if env.get("PI_CONTINUATION_CORPUS_ROOT") else ("same_dataset" if cfg.phase != "smoke" else "pilot")),
        "training_elapsed_seconds": round(time.monotonic() - training_started, 2),
        "trainer_gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device=0),
        "trainer_gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(device=0),
        "observed_reward_outcomes": observed_rewards,
        "episode_provenance": episode_provenance,
        "trainer_numeric_log_history": numeric_logs,
        "versions": version_map, "preflight_sha256": preflight["manifest_sha256"],
    }
    if cfg.experiment_mode == "screened_release_v1":
        from .screened_training import admission
        result["screened_admission"] = admission(Path(inputs["PI_TASK_ROOT"]), Path(inputs["PI_SCREEN_REPORT"]))
        result["sampled_dataset_rows"] = len(dataset)
        result["sampling_stratum_weights"] = {"mixed": 0.75, "exploration": 0.25}
        result["early_development_step"] = 4
        result["screened_launch_id"] = env.get("PI_SCREENED_LAUNCH_ID")
        result["optimizer_continuation"] = "resumed_same_optimizer_checkpoint" if cfg.recovery_mode else "same_train_invocation"
        if cfg.recovery_mode:
            result["lineage_id"] = preflight["recovery_preflight"]["parent_run_id"]
            result["recovery_inputs"] = preflight["recovery_preflight"]
            result["optimizer_resumed"] = True
            result["resume_state_verified"] = pilot_gate.resume_validated
            result["rng_resume"] = rng_resume_receipt
            result["resume_from_global_step"] = 4
            result["generation_resume"] = {"saved": preflight["recovery_preflight"]["rollout_state"],
                "first_new_model_version": preflight["recovery_preflight"]["rollout_state"]["model_version"] + 1,
                "inflight_samples_restored": False}
    (checkpoint_dir / "run-result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def validate_cloud_inputs(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Require the qualified local campaign and durable output before GPU use."""
    env = os.environ if env is None else env
    names = ("PI_RELEASED_ADAPTER", "PI_TASK_JSONL", "PI_TASK_MANIFEST", "PI_TASK_ROOT", "PI_DURABLE_VOLUME_PATH")
    missing = [name for name in names if not env.get(name, "").strip()]
    if missing:
        raise TrainingPreflightError("missing cloud prerequisites: " + ", ".join(missing))
    if env["PI_RELEASED_ADAPTER"] != RELEASED_ADAPTER:
        raise TrainingPreflightError(f"smoke phase must warm-start {RELEASED_ADAPTER!r}")
    rows_path, manifest_path, task_root = (Path(env[name]) for name in ("PI_TASK_JSONL", "PI_TASK_MANIFEST", "PI_TASK_ROOT"))
    if env.get("PI_CONTINUATION_CORPUS_ROOT"):
        try:
            inputs_root = MODAL_INPUTS_ROOT.resolve(strict=True)
            continuation_root = Path(env["PI_CONTINUATION_CORPUS_ROOT"]).resolve(strict=True)
            pilot_root = Path(env.get("PI_PILOT_TASK_ROOT", DEFAULT_PILOT_TASK_ROOT)).resolve(strict=True)
        except OSError as exc:
            raise TrainingPreflightError("continuation and pilot corpus roots must exist on the mounted input volume") from exc
        if (not continuation_root.is_relative_to(inputs_root) or not pilot_root.is_relative_to(inputs_root)
                or continuation_root == pilot_root):
            raise TrainingPreflightError("expanded corpus and pilot ancestor must be separate roots under /data/inputs")
        if (task_root.resolve(strict=True) != continuation_root
                or rows_path.resolve(strict=True) != continuation_root / "train.jsonl"
                or manifest_path.resolve(strict=True) != continuation_root / "execution_manifest.json"):
            raise TrainingPreflightError("expanded corpus must use its root train.jsonl and execution_manifest.json")
    if not rows_path.is_file() or not manifest_path.is_file() or not task_root.is_dir():
        raise TrainingPreflightError("campaign JSONL, execution manifest, and task root must exist")
    if rows_path.stat().st_size > 8_000_000 or manifest_path.stat().st_size > 2_000_000:
        raise TrainingPreflightError("qualified campaign exceeds the preflight size limits")
    try:
        execution = json.loads(manifest_path.read_text(encoding="utf-8"))
        catalog = json.loads((task_root / "train_manifest.json").read_text(encoding="utf-8"))
        receipts_doc = json.loads((task_root / "qualification_receipts.json").read_text(encoding="utf-8"))
        index = json.loads((task_root / "campaign_index.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingPreflightError("campaign manifests, index, and qualification receipts must be valid JSON") from exc
    dataset_revision = hashlib.sha256(rows_path.read_bytes()).hexdigest()
    catalog_bytes = (task_root / "train_manifest.json").read_bytes()
    receipt_bytes = (task_root / "qualification_receipts.json").read_bytes()
    if (not isinstance(execution, dict) or execution.get("version") != 1
            or execution.get("dataset_revision") != dataset_revision
            or execution.get("train_manifest_sha256") != hashlib.sha256(catalog_bytes).hexdigest()
            or execution.get("qualification_receipts_sha256") != hashlib.sha256(receipt_bytes).hexdigest()):
        raise TrainingPreflightError("execution manifest does not bind the frozen training rows and task catalog")
    static_pins = {
        "frozen": True, "qualified": True, "actor": "pi",
        "loss_target": "pi_generated_tokens_only", "logprobs_mode": "processed_logprobs",
        "contains_private_verifier": True, "base_model": BASE_MODEL,
        "base_model_revision": BASE_MODEL_REVISION, "released_adapter": RELEASED_ADAPTER,
        "released_adapter_revision": RELEASED_ADAPTER_REVISION, "starting_step": DEFAULT_ADAPTER_STEP,
        "guidance_source": "sol", "guidance_visibility": "public",
        "coach_trigger_policy": "one_hint_then_pi_resumes", "pi_turns_after_coach_hint": 2,
    }
    for key, expected in static_pins.items():
        if execution.get(key) != expected:
            raise TrainingPreflightError(f"execution manifest {key!r} must be {expected!r}")
    if (not isinstance(index, dict) or index.get("all_qualified") is not True
            or index.get("dataset_revision") != dataset_revision
            or index.get("train_manifest_sha256") != hashlib.sha256(catalog_bytes).hexdigest()
            or index.get("train_final_repository_overlap") != []
            or index.get("train_final_family_overlap") != []):
        raise TrainingPreflightError("campaign index does not prove a separated, qualified frozen split")
    if (not isinstance(catalog, dict) or not isinstance(receipts_doc, dict)
            or not isinstance(execution.get("tasks"), list)
            or not isinstance(catalog.get("tasks"), list) or not isinstance(receipts_doc.get("tasks"), list)):
        raise TrainingPreflightError("campaign files do not contain task records")
    catalog_by_id = {str(item.get("task_id")): item for item in catalog["tasks"]}
    receipt_by_id = {str(item.get("task_id")): item for item in receipts_doc["tasks"]}
    if set(catalog_by_id) != set(receipt_by_id) or set(catalog_by_id) != {str(item.get("task_id")) for item in execution["tasks"]}:
        raise TrainingPreflightError("catalog, receipts, and execution manifest must contain identical tasks")
    for task in execution["tasks"]:
        task_id = str(task.get("task_id"))
        receipt, frozen = receipt_by_id[task_id], catalog_by_id[task_id]
        frozen_prompt_hash = hashlib.sha256(str(frozen.get("prompt", "")).encode("utf-8")).hexdigest()
        receipt_hash = hashlib.sha256(json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        if (receipt.get("qualified") is not True or task.get("prompt_sha256") != frozen_prompt_hash
                or receipt.get("prompt_sha256") != frozen_prompt_hash
                or receipt.get("verifier_sha256") != task.get("verifier_sha256")
                or task.get("qualification_receipt_sha256") != receipt_hash):
            raise TrainingPreflightError(f"task {task_id!r} failed its frozen qualification receipt checks")
        phases = receipt.get("phases", {})
        required_phases = {"starter_public_passed": False, "starter_private_passed": False,
                           "reference_public_passed": True, "reference_private_passed": True,
                           "negative_private_passed": False, "reference_replay_passes": True,
                           "reference_replay_deterministic": True, "negative_hidden_adversarial_rejected": True}
        if any(phases.get(key) is not value for key, value in required_phases.items()):
            raise TrainingPreflightError(f"task {task_id!r} qualification phases are incomplete or inconsistent")
        from .harbor_pi import validate_guidance_metadata
        validate_guidance_metadata(task)
    volume = Path(env["PI_DURABLE_VOLUME_PATH"])
    if not volume.is_dir() or not os.access(volume, os.W_OK):
        raise TrainingPreflightError(f"durable checkpoint volume is not writable: {volume}")
    result = {name: env[name] for name in names}
    if env.get("PI_SCREENED_CORPUS_ROOT"):
        from .screened_training import admission, verify_training_materialization
        root = Path(env["PI_SCREENED_CORPUS_ROOT"]).resolve(strict=True)
        if env.get("PI_CONTINUATION_CORPUS_ROOT") or root != task_root.resolve(strict=True):
            raise TrainingPreflightError("screened release is separate from legacy continuation")
        if (not root.is_relative_to(MODAL_INPUTS_ROOT.resolve(strict=True))
                or rows_path.resolve(strict=True) != root / "train.jsonl"
                or manifest_path.resolve(strict=True) != root / "execution_manifest.json"):
            raise TrainingPreflightError("screened corpus must use its immutable mounted input root")
        verify_training_materialization(root)
        admission(root, Path(env["PI_SCREEN_REPORT"]))
        result["PI_SCREEN_REPORT"] = env["PI_SCREEN_REPORT"]
    return result


def validate_training_trace(
    trace: Any, *, expected_group_size: int, max_prompt_tokens: int = CONTEXT_TOKENS,
    max_completion_tokens: int = COMPLETION_TOKENS,
) -> None:
    """Validate OpenEnv's captured, sampled Pi tokens before they can train."""
    turns = getattr(trace, "turns", None)
    if not turns:
        raise TrainingPreflightError("captured rollout has no training turns")
    pi_turns = 0
    for turn in turns:
        actor = getattr(turn, "actor", None) or getattr(turn, "harness", None)
        if actor not in (None, "pi"):
            raise TrainingPreflightError(f"non-Pi trace encountered ({actor!r}); refusing training")
        prompt_ids = getattr(turn, "prompt_token_ids", None)
        completion_ids = getattr(turn, "completion_token_ids", None)
        logps = getattr(turn, "per_token_logps", None)
        mask = getattr(turn, "loss_mask", None)
        if not prompt_ids or not completion_ids or not logps:
            raise TrainingPreflightError("trainable capture requires prompt/completion ids and logprobs")
        if len(prompt_ids) > max_prompt_tokens:
            raise TrainingPreflightError("captured prompt exceeds the 16K training context ceiling")
        if len(completion_ids) > max_completion_tokens:
            raise TrainingPreflightError("captured completion exceeds the 4K generation ceiling")
        if len(completion_ids) != len(logps):
            raise TrainingPreflightError("captured token/logprob lengths differ")
        if any(not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in logps):
            raise TrainingPreflightError("captured processed log-probabilities must be finite numbers")
        if mask is None:
            raise TrainingPreflightError("captured trace lacks explicit loss masks")
        if len(mask) != len(prompt_ids) + len(completion_ids):
            raise TrainingPreflightError("captured loss mask must span prompt plus completion tokens")
        if any(bool(value) for value in mask[: len(prompt_ids)]):
            raise TrainingPreflightError("prompt context, including Sol guidance, cannot be loss-masked")
        if not any(bool(value) for value in mask[len(prompt_ids) :]):
            raise TrainingPreflightError("captured Pi completion has no trainable tokens")
        pi_turns += 1
    if pi_turns < 1:
        raise TrainingPreflightError("no generated Pi turns found")
    if expected_group_size not in (4, 8):
        raise TrainingPreflightError("expected GRPO group size must be 4 or 8")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Budget and preflight Pi AsyncGRPO continuation")
    p.add_argument("--gpu", choices=("A100", "B200"), default="B200")
    p.add_argument("--group-size", type=int, choices=(4, 8), default=4)
    p.add_argument("--phase", choices=tuple(PHASE_BUDGET_USD), default="smoke")
    p.add_argument("--max-runtime-hours", type=float)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--adapter-step", type=int, default=DEFAULT_ADAPTER_STEP)
    p.add_argument("--dry-run", action="store_true", help="print CPU-only plan; no Modal call")
    p.add_argument("--confirm-cloud", action="store_true", help="required before allocating GPUs")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    cfg = make_config(
        gpu=args.gpu,
        group_size=args.group_size,
        phase=args.phase,
        max_runtime_hours=args.max_runtime_hours,
        max_steps=args.max_steps,
        adapter_step=args.adapter_step,
    )
    if args.dry_run:
        print(json.dumps(cfg.as_plan(), indent=2, sort_keys=True))
        return 0
    if not args.confirm_cloud:
        raise SystemExit("Cloud training requires --confirm-cloud; use --dry-run for CPU-only planning.")
    raise SystemExit("Run cloud training via `modal run -m pi_modal.modal_training::train`.")


if __name__ == "__main__":
    raise SystemExit(main())
