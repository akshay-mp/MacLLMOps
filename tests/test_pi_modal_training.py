from __future__ import annotations

import json
import hashlib
import pickle
import sqlite3
import subprocess
import sys
import tempfile
import uuid
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from pi_modal.harbor_pi import (
    PI_VERSION,
    PiCaptureSession,
    PiCaptureSessionFactory,
    binary_outcome_reward,
    validate_guidance_metadata,
    verify_pi_cli,
)
from pi_modal import modal_training
from pi_modal.training import (
    PHASE_BUDGET_USD,
    TrainingPreflightError,
    assert_adapter_only_optimizer,
    make_config,
    source_adapter_sha256,
    validate_cloud_inputs,
    validate_training_trace,
    verify_pilot_task_subset,
    verify_frozen_dataset,
    RELEASED_ADAPTER,
    assert_native_lora_sync,
    _patch_trl_qsize_telemetry_source,
    _safe_optional_queue_size,
    _recording_binary_outcome_reward,
    _read_reward_receipts,
    warm_start_adapter_sha256,
)


def test_frozen_training_split_rejects_unqualified_or_changed_rows() -> None:
    class Dataset(list):
        column_names = ["task_id", "prompt"]

    prompt = "Fix the bounded fixture."
    manifest = {"tasks": [{"task_id": "qualified-1", "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}]}
    verify_frozen_dataset(manifest, Dataset([{"task_id": "qualified-1", "prompt": prompt}]), min_tasks=1)
    for row in ({"task_id": "unexpected", "prompt": prompt},
                {"task_id": "qualified-1", "prompt": "Altered instruction."}):
        with pytest.raises(TrainingPreflightError, match="exact qualified instructions"):
            verify_frozen_dataset(manifest, Dataset([row]), min_tasks=1)


@pytest.mark.parametrize("gpu", ["A100", "B200"])
@pytest.mark.parametrize("phase", ["smoke", "main", "recovery"])
def test_default_pair_plan_fits_each_phase_with_non_gpu_headroom(gpu: str, phase: str) -> None:
    config = make_config(gpu=gpu, phase=phase)
    plan = config.as_plan()

    assert config.gpu_count == 2
    assert config.gpu_budget_usd < PHASE_BUDGET_USD[phase]
    assert plan["planned_known_cost_usd"] <= PHASE_BUDGET_USD[phase]
    assert plan["budget_remaining_for_unpriced_sandbox_storage_usd"] >= 0
    assert config.context_tokens == 16_384
    assert config.max_completion_tokens == 4_096
    assert config.score_centering is False
    assert config.logprobs_mode == "processed_logprobs"
    assert plan["hard_runtime_hours"] == config.max_runtime_hours
    assert plan["gpu_cost_ceiling_usd"] == round(config.gpu_budget_usd, 2)
    assert plan["voluntary_gpu_estimate_usd"] == round(config.voluntary_gpu_estimate_usd, 2)
    assert plan["planned_known_cost_usd"] == round(config.planned_known_total_usd, 2)
    expected_row_cap = 32_768 if gpu == "A100" or phase == "smoke" else 65_536
    assert config.token_budget == expected_row_cap
    assert plan["token_budget"] == expected_row_cap


def test_rejects_runtime_that_breaches_phase_gpu_budget() -> None:
    with pytest.raises(ValueError, match=r"above the \$25.00 smoke allocation"):
        make_config(gpu="B200", phase="smoke", max_runtime_hours=2.0)


def test_main_allows_bounded_rollout_concurrency_and_step_overrides() -> None:
    for width in (8, 12, 16):
        config = make_config(phase="main", max_concurrent_rollouts=width, max_steps=12,
                             max_runtime_hours=5.5)
        assert config.max_concurrent_rollouts == width
        assert config.max_steps == 12
        assert config.max_runtime_hours == 5.5
        assert config.planned_known_total_usd <= PHASE_BUDGET_USD["main"]
        assert config.hard_runtime_hours == 6.0
        assert config.voluntary_stop_margin_seconds == 900
        assert config.gpu_budget_usd == make_config(phase="main").gpu_budget_usd
        assert config.voluntary_gpu_estimate_usd < config.gpu_budget_usd
    with pytest.raises(ValueError, match="only for the main continuation phase"):
        make_config(phase="smoke", max_concurrent_rollouts=8)
    with pytest.raises(ValueError, match="from 1 through 100"):
        make_config(phase="main", max_steps=101)
    with pytest.raises(ValueError, match="six-hour Modal function envelope"):
        make_config(phase="main", max_runtime_hours=7.0)


def test_default_main_runtime_keeps_five_minute_stop_margin() -> None:
    config = make_config(phase="main")
    assert config.max_runtime_hours == config.hard_runtime_hours == 6.0
    assert config.voluntary_stop_margin_seconds == 300


def test_expanded_corpus_must_preserve_pilot_task_rows_and_records_byte_for_byte() -> None:
    first = {"task_id": "pilot-1", "prompt": "Fix task one.", "prompt_sha256": "a" * 64}
    second = {"task_id": "pilot-2", "prompt": "Fix task two.", "prompt_sha256": "b" * 64}
    extra = {"task_id": "new-1", "prompt": "Fix task three.", "prompt_sha256": "c" * 64}
    pilot_manifest = {"tasks": [{"task_id": first["task_id"], "verifier_sha256": "d" * 64},
                                {"task_id": second["task_id"], "verifier_sha256": "e" * 64}]}
    expanded_manifest = {"tasks": [*pilot_manifest["tasks"],
                                   {"task_id": extra["task_id"], "verifier_sha256": "f" * 64}]}
    pilot_jsonl = (json.dumps(first) + "\n" + json.dumps(second) + "\n").encode()
    expanded_jsonl = (json.dumps(first) + "\n" + json.dumps(second) + "\n" + json.dumps(extra) + "\n").encode()
    verify_pilot_task_subset(pilot_jsonl, pilot_manifest, expanded_jsonl, expanded_manifest)

    changed_row = expanded_jsonl.replace(b"Fix task one.", b"Change task one.")
    with pytest.raises(TrainingPreflightError, match="changed pilot JSONL row"):
        verify_pilot_task_subset(pilot_jsonl, pilot_manifest, changed_row, expanded_manifest)
    changed_manifest = json.loads(json.dumps(expanded_manifest))
    changed_manifest["tasks"][0]["verifier_sha256"] = "0" * 64
    with pytest.raises(TrainingPreflightError, match="changed qualified pilot task"):
        verify_pilot_task_subset(pilot_jsonl, pilot_manifest, expanded_jsonl, changed_manifest)


def test_binary_outcome_reward_accepts_only_harbor_verifier_binary_values() -> None:
    assert binary_outcome_reward({"env_reward": True, "reward": 0.0}) == 1.0
    assert binary_outcome_reward(SimpleNamespace(env_reward=0)) == 0.0
    assert binary_outcome_reward(SimpleNamespace(env_reward=None)) is None
    with pytest.raises(TrainingPreflightError, match="binary"):
        binary_outcome_reward({"env_reward": 0.25})
    assert binary_outcome_reward({"message": "unscorable"}) is None


def _reward_receipt_db(path: Path) -> None:
    with sqlite3.connect(path) as connection:
        connection.execute(
            """CREATE TABLE rollout_rewards (
                id INTEGER PRIMARY KEY, correctness REAL, tool_call_count INTEGER,
                efficiency_bonus REAL, reward REAL, reward_rule TEXT NOT NULL,
                captured_model_calls INTEGER, timed_out INTEGER NOT NULL
            )"""
        )


def test_main_phase_adds_hf_tool_efficiency_bonus_and_records_components(tmp_path: Path) -> None:
    db = tmp_path / "rewards.sqlite3"
    _reward_receipt_db(db)
    reward = _recording_binary_outcome_reward(
        SimpleNamespace(env_reward=1, tool_call_count=3, trace=[], timed_out=False),
        receipt_db=str(db), phase="main",
    )
    assert reward == pytest.approx(1.08)
    assert _read_reward_receipts(db) == [{
        "correctness": 1.0, "tool_call_count": 3, "efficiency_bonus": pytest.approx(0.08),
        "reward": pytest.approx(1.08),
        "reward_rule": "verifier_plus_tool_efficiency_0.1_budget_15_v1",
        "captured_model_calls": 0, "timed_out": False,
    }]


@pytest.mark.parametrize(
    ("phase", "correctness", "tool_count", "expected"),
    [
        ("main", 1, 0, 1.0),
        ("main", 1, None, 1.0),
        ("main", 0, 3, 0.0),
        ("main", None, 3, None),
        ("smoke", 1, 3, 1.0),
        ("recovery", 1, 3, 1.0),
    ],
)
def test_reward_shaping_is_main_only_and_keeps_unscored_none(
    tmp_path: Path, phase: str, correctness: int | None, tool_count: int | None, expected: float | None,
) -> None:
    db = tmp_path / f"{phase}-{correctness}-{tool_count}.sqlite3"
    _reward_receipt_db(db)
    reward = _recording_binary_outcome_reward(
        SimpleNamespace(env_reward=correctness, tool_call_count=tool_count, trace=[], timed_out=False),
        receipt_db=str(db), phase=phase,
    )
    assert reward == expected
    receipt = _read_reward_receipts(db)[0]
    assert receipt["correctness"] == correctness
    assert receipt["tool_call_count"] == tool_count
    assert receipt["reward_rule"] == (
        "verifier_plus_tool_efficiency_0.1_budget_15_v1" if phase == "main" else "binary_verifier_v1"
    )
    if correctness is None:
        assert receipt["efficiency_bonus"] is None
        assert receipt["reward"] is None
    elif phase != "main" or correctness == 0 or tool_count in (None, 0):
        assert receipt["efficiency_bonus"] == 0.0


def test_guidance_metadata_keeps_sol_prompt_public_and_outside_loss() -> None:
    validate_guidance_metadata(
        {
            "actor": "pi",
            "sol_guidance_visibility": "public",
            "sol_guidance_loss_mask": False,
            "hints_per_episode": 1,
            "coach_triggered": True,
            "pi_generated_turns_when_coach_triggered": 2,
        }
    )
    invalid = {
        "actor": "pi",
        "sol_guidance_visibility": "public",
        "sol_guidance_loss_mask": False,
        "hints_per_episode": 1,
        "coach_triggered": True,
        "pi_generated_turns_when_coach_triggered": 2,
    }
    with pytest.raises(TrainingPreflightError, match="never be a training target"):
        validate_guidance_metadata({**invalid, "sol_guidance_loss_mask": True})
    with pytest.raises(TrainingPreflightError, match="at most one"):
        validate_guidance_metadata({**invalid, "hints_per_episode": 2})


def test_training_trace_requires_exact_tokens_logprobs_and_explicit_mask() -> None:
    trace = SimpleNamespace(
        turns=[
            SimpleNamespace(
                actor="pi",
                prompt_token_ids=[1, 2],
                completion_token_ids=[3, 4],
                per_token_logps=[-0.1, -0.2],
                loss_mask=[0, 0, 1, 1],
            )
        ]
    )
    validate_training_trace(trace, expected_group_size=4)
    trace.turns[0].loss_mask = None
    with pytest.raises(TrainingPreflightError, match="explicit loss masks"):
        validate_training_trace(trace, expected_group_size=4)


def test_optimizer_is_restricted_to_lora_parameters() -> None:
    class Param:
        def __init__(self, trainable: bool) -> None:
            self.requires_grad = trainable

    adapter = Param(True)
    base = Param(False)

    class Model:
        def named_parameters(self):
            return [("block.lora_A.default.weight", adapter), ("block.weight", base)]

        def parameters(self):
            return [adapter, base]

    names = assert_adapter_only_optimizer(Model(), SimpleNamespace(param_groups=[{"params": [adapter]}]))
    assert names == {"block.lora_A.default.weight"}

    adapter.requires_grad = False
    base.requires_grad = True
    with pytest.raises(TrainingPreflightError, match="non-LoRA"):
        assert_adapter_only_optimizer(Model(), SimpleNamespace(param_groups=[{"params": [base]}]))


def test_cloud_preflight_fails_before_allocating_if_required_secret_or_manifest_missing() -> None:
    with pytest.raises(TrainingPreflightError, match="missing cloud prerequisites"):
        validate_cloud_inputs({})


def test_qualified_local_campaign_is_accepted_without_runtime_attestations() -> None:
    campaign = Path(__file__).resolve().parents[1] / "fixtures" / "pi_modal" / "campaign"
    with tempfile.TemporaryDirectory(prefix="pi-training-volume-") as volume:
        env = {
            "PI_RELEASED_ADAPTER": RELEASED_ADAPTER,
            "PI_TASK_JSONL": str(campaign / "train.jsonl"),
            "PI_TASK_MANIFEST": str(campaign / "execution_manifest.json"),
            "PI_TASK_ROOT": str(campaign),
            "PI_DURABLE_VOLUME_PATH": volume,
        }
        assert validate_cloud_inputs(env)["PI_TASK_JSONL"] == env["PI_TASK_JSONL"]


def test_pi_factory_partial_uses_only_pickle_safe_values_and_session_is_hashable() -> None:
    factory = partial(
        PiCaptureSessionFactory,
        worker_app_name="pi-adapter-training-workers-abc123def456",
        capture_base_url="https://random.r5.modal.host",
        admin_token="a" * 43,
        model="pi",
        coach_queue_id="qu-test-id",
        provenance_db="/tmp/episode-provenance.sqlite3",
        task_map={"task-1": {"task_id": "task-1", "prompt": "Repair the fixture."}},
    )
    restored = pickle.loads(pickle.dumps(factory))
    assert restored.keywords["coach_queue_id"] == "qu-test-id"
    assert restored.keywords["worker_app_name"] == "pi-adapter-training-workers-abc123def456"
    session = PiCaptureSession(
        task={}, workspace="/workspace", model="pi",
        capture_base_url="https://random.r5.modal.host", capture_session_id="x" * 43,
        admin_token="a" * 43, runner=object(), coach=None,
        provenance_db="/tmp/episode-provenance.sqlite3", provenance_id="b" * 64,
        group_id="7", episode_id=str(uuid.uuid4()), model_version=1,
    )
    assert isinstance(hash(session), int)
    assert all(callable(getattr(PiCaptureSession, method, None)) for method in (
        "wait_for_completion", "fetch_training_trace", "verify", "close",
    ))


def test_factory_records_active_policy_version_and_task_score(monkeypatch: pytest.MonkeyPatch) -> None:
    from pi_modal import modal_worker

    task = {
        "task_id": "qualified-1", "prompt": "Repair this fixture.", "workspace": "/workspace",
        "owned_paths": ["task.py"], "public_check": ["python3", "test.py"],
        "verifier": ["python3", "{check_dir}/verify.py"], "actor": "pi",
        "sol_guidance_visibility": "public", "sol_guidance_loss_mask": False,
        "hints_per_episode": 1,
    }

    class Runner:
        def __init__(self, **kwargs: object) -> None:
            pass

    monkeypatch.setattr(modal_worker, "ModalEpisodeRunner", Runner)
    monkeypatch.setattr(PiCaptureSessionFactory, "_modal_actor_runtime", lambda self: (object(), object(), None))
    registered: dict[str, object] = {}

    def request_json(url: str, *, method: str = "GET", payload=None, token: str, timeout: float = 120):
        if method == "DELETE":
            return {"deleted": True}
        assert payload is not None
        registered.update(payload)
        return {
            "session_id": payload["session_id"], "model": payload["model"],
            "capture_level": "tokens", "rollout_type": "train",
        }

    monkeypatch.setattr("pi_modal.harbor_pi._request_json", request_json)
    with tempfile.TemporaryDirectory(prefix="pi-episode-provenance-") as temporary:
        db = Path(temporary) / "episodes.sqlite3"
        with sqlite3.connect(db) as connection:
            connection.execute(
                """CREATE TABLE episode_provenance (
                    provenance_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, group_id TEXT,
                    episode_id TEXT NOT NULL, model_alias TEXT NOT NULL, model_version INTEGER NOT NULL,
                    scored_reward REAL, status TEXT NOT NULL)"""
            )
        factory = PiCaptureSessionFactory(
            worker_app_name="pi-adapter-training-workers-abc123def456",
            capture_base_url="https://random.r5.modal.host", admin_token="a" * 43,
            model="trl-policy-v3", coach_queue_id="qu-test-id", provenance_db=str(db),
            task_map={"qualified-1": task},
        )
        episode_id = str(uuid.uuid4())
        session = factory.create("Repair this fixture.", seed=12, episode_id=episode_id)
        assert session.model_version == 3
        assert registered["model"] == "trl-policy-v3"
        assert session.capture_session_id not in db.read_text(errors="ignore")
        session.result = {"status": "verified", "verifier_outcome": {"passed": True}}
        assert session.verify(None).env_reward == 1.0
        session.close()
        with sqlite3.connect(db) as connection:
            row = connection.execute(
                "SELECT task_id, group_id, episode_id, model_alias, model_version, scored_reward, status FROM episode_provenance"
            ).fetchone()
        assert row == ("qualified-1", "12", episode_id, "trl-policy-v3", 3, 1.0, "verified")


def test_actor_setup_failure_precedes_capture_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    task = {
        "task_id": "qualified-1", "prompt": "Repair this fixture.", "workspace": "/workspace",
        "owned_paths": ["task.py"], "public_check": ["python3", "test.py"],
        "verifier": ["python3", "{check_dir}/verify.py"], "actor": "pi",
        "sol_guidance_visibility": "public", "sol_guidance_loss_mask": False,
        "hints_per_episode": 1,
    }

    def unexpected_capture_request(*args: object, **kwargs: object) -> dict[str, object]:
        raise AssertionError("capture registration must not happen before actor setup")

    monkeypatch.setattr("pi_modal.harbor_pi._request_json", unexpected_capture_request)
    factory = PiCaptureSessionFactory(
        worker_app_name="pi-adapter-training-workers-abc123def456",
        capture_base_url="https://random.r5.modal.host", admin_token="a" * 43,
        model="trl-policy-v2", coach_queue_id="qu-test-id", provenance_db="/tmp/unused.sqlite3",
        task_map={"qualified-1": task},
    )
    monkeypatch.setattr(
        factory, "_modal_actor_runtime",
        lambda: (_ for _ in ()).throw(TrainingPreflightError("worker App unavailable")),
    )
    with pytest.raises(TrainingPreflightError, match="worker App unavailable"):
        factory.create("Repair this fixture.", seed=12, episode_id=str(uuid.uuid4()))


def test_factory_hydrates_named_worker_app_in_spawned_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    from pi_modal import modal_worker

    looked_up: list[str] = []
    app_handle = object()

    class App:
        @staticmethod
        def lookup(name: str) -> object:
            looked_up.append(name)
            return app_handle

    fake_modal = SimpleNamespace(App=App)
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    monkeypatch.setattr(modal_worker, "pi_worker_image", lambda sdk: "worker-image")
    factory = PiCaptureSessionFactory(
        worker_app_name="pi-adapter-training-workers-abc123def456",
        capture_base_url="https://random.r5.modal.host", admin_token="a" * 43,
        model="pi", coach_queue_id="qu-test-id", provenance_db="/tmp/unused.sqlite3",
    )
    app, image, coach = factory._modal_actor_runtime()
    assert app is app_handle
    assert image == "worker-image"
    assert looked_up == ["pi-adapter-training-workers-abc123def456"]


def test_factory_rejects_app_id_as_worker_name() -> None:
    with pytest.raises(TrainingPreflightError, match="dedicated named worker App"):
        PiCaptureSessionFactory(
            worker_app_name="ap-0123456789",
            capture_base_url="https://random.r5.modal.host", admin_token="a" * 43,
            model="pi", coach_queue_id="qu-test-id", provenance_db="/tmp/unused.sqlite3",
        )


def test_factory_rejects_unversioned_policy_alias() -> None:
    task = {
        "task_id": "qualified-1", "prompt": "Repair this fixture.", "workspace": "/workspace",
        "owned_paths": ["task.py"], "public_check": ["python3", "test.py"],
        "verifier": ["python3", "{check_dir}/verify.py"], "actor": "pi",
        "sol_guidance_visibility": "public", "sol_guidance_loss_mask": False,
        "hints_per_episode": 1,
    }
    factory = PiCaptureSessionFactory(
        worker_app_name="pi-adapter-training-workers-abc123def456",
        capture_base_url="https://random.r5.modal.host", admin_token="a" * 43,
        model="pi", coach_queue_id="qu-test-id", provenance_db="/tmp/unused.sqlite3",
        task_map={"qualified-1": task},
    )
    with pytest.raises(TrainingPreflightError, match="active trl-policy-vN"):
        factory.create("Repair this fixture.", seed=1, episode_id=str(uuid.uuid4()))


def test_native_lora_sync_guard_requires_expected_versioned_adapter_channel() -> None:
    assert_native_lora_sync(SimpleNamespace(_lora_sync=True, _lora_name="trl-policy"))
    for trainer in (
        SimpleNamespace(_lora_sync=False, _lora_name="trl-policy"),
        SimpleNamespace(_lora_sync=True, _lora_name="other"),
        SimpleNamespace(),
    ):
        with pytest.raises(TrainingPreflightError, match="expected trl-policy alias"):
            assert_native_lora_sync(trainer)


def test_trl_qsize_patch_is_limited_to_unsupported_telemetry() -> None:
    source = '''logger = get_logger(__name__)
class Rollout:
    def score(self):
        logger.info(f"buffer_qsize={self.rollout_buffer.qsize()}")
        logger.info(f"waited {wait_s:.1f}s for sample (qsize={self.queue.qsize()})")
        for sample in self.samples:
            self.metrics["rollout/queue_size"].append(float(self.queue.qsize()))
        self.rollout_buffer.put_nowait(sample)
        sample = self.rollout_buffer.get()
        async_size = self._groups_to_score.qsize()
'''
    patched = _patch_trl_qsize_telemetry_source(source)
    compile(patched, "pinned_trl_async_grpo.py", "exec")
    assert "_pi_safe_optional_queue_size(self.rollout_buffer)" in patched
    assert "queue_size is not None" in patched
    assert "            if queue_size is not None:" in patched
    assert '                self.metrics["rollout/queue_size"].append(float(queue_size))' in patched
    assert "self.rollout_buffer.put_nowait(sample)" in patched
    assert "self.rollout_buffer.get()" in patched
    assert "self._groups_to_score.qsize()" in patched
    assert "self.queue.qsize()" not in patched
    assert _patch_trl_qsize_telemetry_source(patched) == patched


def test_unsupported_qsize_is_reported_unavailable_without_touching_queue_dataflow() -> None:
    class QueueWithoutQsize:
        def __init__(self) -> None:
            self.items = ["sample"]

        def qsize(self) -> int:
            raise NotImplementedError("SemLock does not expose queue size")

        def get(self) -> str:
            return self.items.pop(0)

        def put(self, item: str) -> None:
            self.items.append(item)

    queue = QueueWithoutQsize()
    assert _safe_optional_queue_size(queue) is None
    assert queue.get() == "sample"
    queue.put("next")
    assert queue.get() == "next"


def test_continuation_warm_start_uses_strict_checkpoint_hash_not_hub_source_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pi_modal.artifacts import checkpoint_sha256

    adapter = tmp_path / "pilot-adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{"r":32}', encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"pilot LoRA tensors")
    expected = checkpoint_sha256(adapter)
    monkeypatch.setattr(
        "pi_modal.training.source_adapter_sha256",
        lambda _folder: pytest.fail("continuation must not use released Hub file hashes"),
    )
    assert warm_start_adapter_sha256("main", adapter) == expected
    assert warm_start_adapter_sha256("recovery", adapter) == expected
    with pytest.raises(TrainingPreflightError, match="strict durable adapter checkpoint"):
        warm_start_adapter_sha256("main", tmp_path)


def test_source_adapter_fingerprint_pins_contents_and_ignores_cache_link_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    contents = {
        "adapter_config.json": b"pinned adapter config",
        "adapter_model.safetensors": b"pinned adapter weights",
    }
    monkeypatch.setattr(
        "pi_modal.training.RELEASED_ADAPTER_FILE_HASHES",
        {name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in contents.items()},
    )
    with tempfile.TemporaryDirectory(prefix="pi-hf-snapshot-") as temporary:
        root = Path(temporary) / "models--adapter"
        snapshot = root / "snapshots" / "revision"
        blobs = root / "blobs"
        snapshot.mkdir(parents=True)
        blobs.mkdir()
        for filename, data in contents.items():
            blob = blobs / filename
            blob.write_bytes(data)
            (snapshot / filename).symlink_to(blob)
        assert len(source_adapter_sha256(snapshot)) == 64

        external = Path(temporary) / "external-adapter.safetensors"
        external.write_bytes(contents["adapter_model.safetensors"])
        (snapshot / "adapter_model.safetensors").unlink()
        (snapshot / "adapter_model.safetensors").symlink_to(external)
        assert len(source_adapter_sha256(snapshot)) == 64

        external.write_bytes(b"different adapter weights")
        with pytest.raises(TrainingPreflightError, match="differs from the pinned Hub file"):
            source_adapter_sha256(snapshot)


@pytest.mark.parametrize("gpu,expected_backend", [("A100", False), ("B200", True)])
def test_vllm_child_disables_flashinfer_sampler_and_selects_b200_backend(
    monkeypatch: pytest.MonkeyPatch, gpu: str, expected_backend: bool,
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=lambda **kwargs: "/cache/model" if kwargs["repo_id"].startswith("Qwen/") else "/cache/adapter"),
    )

    class Process:
        returncode = None

        def poll(self) -> None:
            return None

    def popen(command: list[str], *, env: dict[str, str]) -> Process:
        captured["command"] = command
        captured["env"] = env
        return Process()

    monkeypatch.setattr(modal_training.subprocess, "Popen", popen)
    monkeypatch.setattr(modal_training, "_wait_for_vllm", lambda *args, **kwargs: None)
    modal_training._launch_local_vllm(make_config(gpu=gpu, phase="smoke"), {})
    child_env = captured["env"]
    assert isinstance(child_env, dict)
    assert child_env["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
    assert child_env["CUDA_VISIBLE_DEVICES"] == "0"
    command = captured["command"]
    assert isinstance(command, list)
    assert ("--attention-backend" in command and "FLASH_ATTN" in command) is expected_backend


@pytest.mark.parametrize("width", [8, 12, 16])
def test_vllm_sequence_capacity_tracks_main_rollout_concurrency(
    monkeypatch: pytest.MonkeyPatch, width: int,
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=lambda **kwargs: "/cache/model" if kwargs["repo_id"].startswith("Qwen/") else "/cache/adapter"),
    )

    class Process:
        returncode = None

        def poll(self) -> None:
            return None

    monkeypatch.setattr(modal_training.subprocess, "Popen", lambda command, *, env: (captured.update(command=command) or Process()))
    monkeypatch.setattr(modal_training, "_wait_for_vllm", lambda *args, **kwargs: None)
    modal_training._launch_local_vllm(
        make_config(gpu="B200", phase="main", max_concurrent_rollouts=width),
        {"PI_RESUME_ADAPTER": "/data/pilot-adapter"},
    )
    command = captured["command"]
    assert isinstance(command, list)
    assert command[command.index("--max-num-seqs") + 1] == str(width)


def test_pi_cli_preflight_checks_node_git_and_exact_agent_version(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "pi_modal.harbor_pi.shutil.which",
        lambda name, path=None: f"/bin/{name}",
    )

    class Completed:
        def __init__(self, output: str) -> None:
            self.stdout, self.stderr = output, ""

    def run(argv: list[str], **kwargs: object) -> Completed:
        outputs = {
            "node": "v22.20.0",
            "git": "git version 2.49.0",
            "pi": f"Pi coding agent {PI_VERSION}",
        }
        return Completed(outputs[Path(argv[0]).name])

    monkeypatch.setattr("pi_modal.harbor_pi.subprocess.run", run)
    verify_pi_cli(env={"PATH": "/bin"})


def test_cpu_dry_run_needs_no_modal_or_training_dependencies() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "pi_modal.modal_training", "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    plan = json.loads(result.stdout)
    assert plan["network_spend"] is False
    assert plan["gpu_count"] == 2
    assert plan["trainer"].endswith("HarnessAsyncGRPOTrainer")
