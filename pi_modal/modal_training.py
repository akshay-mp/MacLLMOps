"""Modal entry points for the budget-gated Pi adapter continuation.

CPU-only plan: ``python -m pi_modal.modal_training --dry-run``.
Cloud runs: ``modal run -m pi_modal.modal_training::launch --gpu B200 --phase smoke``.
The local entry point completes a CPU-only remote preflight before invoking one
of the phase-capped GPU functions. Each phase requires a named Modal secret and
durable checkpoint volume.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
import secrets
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Any

from .training import (
    BASE_MODEL_REVISION,
    RELEASED_ADAPTER_REVISION,
    RELEASED_ADAPTER,
    TrainingConfig,
    TrainingPreflightError,
    make_config,
    run_pi_training,
)


VLLM_PORT = 8000
VLLM_BASE_URL = f"http://127.0.0.1:{VLLM_PORT}"
MODAL_VOLUME_NAME = "pi-adapter-checkpoints"
PILOT_INPUT_ROOT = "/data/inputs/pi-pilot-a57ad2151fb8-2fa2c04a"


def _training_env(resume_adapter: str | None = None, pilot_evidence_json: str | None = None,
                  continuation_corpus_root: str | None = None) -> dict[str, str]:
    env = dict(os.environ)
    task_root = continuation_corpus_root or PILOT_INPUT_ROOT
    env.setdefault("PI_RELEASED_ADAPTER", RELEASED_ADAPTER)
    if continuation_corpus_root:
        env["PI_CONTINUATION_CORPUS_ROOT"] = continuation_corpus_root
        env["PI_TASK_ROOT"] = task_root
        env["PI_TASK_JSONL"] = task_root + "/train.jsonl"
        env["PI_TASK_MANIFEST"] = task_root + "/execution_manifest.json"
    else:
        env.pop("PI_CONTINUATION_CORPUS_ROOT", None)
        env.setdefault("PI_TASK_ROOT", task_root)
        env.setdefault("PI_TASK_JSONL", task_root + "/train.jsonl")
        env.setdefault("PI_TASK_MANIFEST", task_root + "/execution_manifest.json")
    env.setdefault("PI_PILOT_TASK_ROOT", PILOT_INPUT_ROOT)
    env.setdefault("PI_DURABLE_VOLUME_PATH", "/data")
    env.setdefault("HF_HOME", "/root/.cache/huggingface")
    env.setdefault("HUGGINGFACE_HUB_CACHE", "/root/.cache/huggingface/hub")
    if resume_adapter:
        env["PI_RESUME_ADAPTER"] = resume_adapter
    if pilot_evidence_json:
        env["PI_PILOT_EVIDENCE_JSON"] = pilot_evidence_json
    return env


def _wait_for_vllm(url: str, proc: subprocess.Popen[Any], timeout_seconds: int = 900) -> None:
    deadline = time.monotonic() + timeout_seconds
    last_error = "not reachable yet"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise TrainingPreflightError(f"local vLLM exited early ({proc.returncode})")
        try:
            with urllib.request.urlopen(f"{url}/v1/models", timeout=3) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if not payload.get("data"):
                raise TrainingPreflightError("vLLM /v1/models returned no served model")
            return
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            last_error = str(exc)
            time.sleep(2)
    raise TrainingPreflightError(f"local vLLM did not become ready in time: {last_error}")


def _launch_local_vllm(cfg: TrainingConfig, env: dict[str, str]) -> subprocess.Popen[Any]:
    """Start private inference on GPU 0; the trainer uses GPU 1 in this same container."""
    from huggingface_hub import snapshot_download

    base_path = snapshot_download(
        repo_id=cfg.model, revision=BASE_MODEL_REVISION, local_files_only=True,
    )
    if cfg.phase == "smoke" or cfg.experiment_mode != "legacy":
        adapter = snapshot_download(repo_id=RELEASED_ADAPTER, revision=RELEASED_ADAPTER_REVISION,
                                   local_files_only=True)
    else:
        adapter = env["PI_RESUME_ADAPTER"]
    command = [
        "/opt/vllm-venv/bin/vllm", "serve", base_path,
        "--host", "127.0.0.1",
        "--port", str(VLLM_PORT),
        "--served-model-name", cfg.model,
        "--dtype", "bfloat16",
        "--gpu-memory-utilization", "0.80",
        "--max-model-len", str(cfg.context_tokens + cfg.max_completion_tokens),
        "--max-num-seqs", str(cfg.max_concurrent_rollouts),
        "--enable-lora",
        "--max-lora-rank", str(cfg.lora_rank),
        "--max-loras", str(5 if cfg.experiment_mode != "legacy" else cfg.max_staleness + 2),
        "--lora-modules", f"pi={adapter}",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_xml",
        "--reasoning-parser", "qwen3",
        "--default-chat-template-kwargs", '{"enable_thinking":false}',
        "--language-model-only",
        "--enable-prefix-caching",
        "--mamba-cache-mode", "align",
        "--return-tokens-as-token-ids",
        "--logprobs-mode", cfg.logprobs_mode,
        "--max-logprobs", "-1",
    ]
    if cfg.gpu == "B200":
        # Avoid the vLLM 0.33.0 TRT-LLM dense-attention JIT path that tried
        # to locate a system CUDA toolkit during B200 graph capture. FA2/FA4
        # supports Blackwell; the Qwen GDN kernels remain independently chosen.
        command.extend(["--attention-backend", "FLASH_ATTN"])
    child_env = dict(env)
    child_env["PATH"] = "/opt/vllm-venv/bin:" + child_env.get("PATH", "")
    child_env["CUDA_VISIBLE_DEVICES"] = "0"
    child_env["VLLM_SERVER_DEV_MODE"] = "1"
    child_env["VLLM_USE_V1"] = "1"
    # vLLM 0.33.0 otherwise selects FlashInfer's sampler on CUDA and JITs it
    # during profiling. The pip venv has CUDA runtime/NVCC Python packages but
    # no system CUDA toolkit at /usr/local/cuda. This upstream switch opts into
    # vLLM's PyTorch-native top-k/top-p sampler (Triton for batch sizes >= 8).
    child_env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    child_env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
    child_env["HF_HUB_OFFLINE"] = "1"
    proc = subprocess.Popen(command, env=child_env)
    try:
        _wait_for_vllm(VLLM_BASE_URL, proc)
    except BaseException:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        raise
    return proc


@contextmanager
def _forward_capture_server():
    """Expose only OpenEnv's session-authenticated capture data plane."""
    try:
        import modal
        import uvicorn
        from openenv.core.harness.capture.server import create_app
    except ImportError as exc:
        raise TrainingPreflightError("Modal forward and pinned OpenEnv capture server are required") from exc
    admin_token = secrets.token_urlsafe(32)
    server_app = create_app(
        require_registered=True,
        capture_level="tokens",
        admin_key=admin_token,
        max_output_tokens=4_096,
        max_model_calls=48,
    )
    server = uvicorn.Server(uvicorn.Config(server_app, host="0.0.0.0", port=8765, log_level="warning"))
    thread = threading.Thread(target=server.run, name="pi-openenv-capture", daemon=True)
    with modal.forward(8765) as tunnel:
        thread.start()
        deadline = time.monotonic() + 30
        last_error: BaseException | None = None
        while time.monotonic() < deadline:
            if not thread.is_alive():
                raise TrainingPreflightError("OpenEnv capture server exited before readiness")
            try:
                with urllib.request.urlopen(tunnel.url + "/health", timeout=1) as response:
                    health = json.loads(response.read().decode("utf-8"))
                if health.get("capture_level") != "tokens":
                    raise TrainingPreflightError("OpenEnv capture server health is not token level")
                break
            except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
                last_error = exc
                time.sleep(0.25)
        else:
            server.should_exit = True
            thread.join(timeout=5)
            raise TrainingPreflightError(f"OpenEnv capture server did not become ready: {last_error}")
        try:
            yield tunnel.url, admin_token
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            if thread.is_alive():
                raise TrainingPreflightError("OpenEnv capture server did not shut down cleanly")


def _run_phase(
    gpu: str,
    phase: str,
    group_size: int = 4,
    preflight_receipt: dict[str, Any] | None = None,
    coach_queue: Any = None,
    resume_adapter: str | None = None,
    pilot_evidence_json: str | None = None,
    continuation_corpus_root: str | None = None,
    rollout_concurrency: int = 4,
    max_steps: int | None = None,
    worker_app_name: str | None = None,
    max_runtime_hours: float | None = None,
    screened_parameters: dict[str, str] | None = None,
) -> dict[str, Any]:
    phase_started = time.monotonic()
    # The process will own only trainer GPU 1. Set visibility before any
    # CUDA/TRL import or device-count probe; vLLM's child gets an independent
    # environment with physical GPU 0.
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    cfg = make_config(gpu=gpu, phase=phase, group_size=group_size,
                      max_concurrent_rollouts=rollout_concurrency, max_steps=max_steps,
                      max_runtime_hours=max_runtime_hours)
    if screened_parameters is not None:
        from .screened_training import make_screened_config
        cfg = make_screened_config()
        if screened_parameters.get("recovery"):
            from .screened_training import make_recovery_config
            cfg = make_recovery_config()
    if cfg.gpu_count != 2:
        raise TrainingPreflightError("AsyncGRPO requires one inference and one training GPU")
    env = _training_env(resume_adapter, pilot_evidence_json, continuation_corpus_root)
    if screened_parameters is not None:
        from .screened_training import screened_env
        env = screened_env(screened_parameters)
        if screened_parameters.get("recovery"):
            env["PI_RECOVERY_PARAMETERS"] = json.dumps(screened_parameters["recovery"])
    if env.get("PI_DURABLE_VOLUME_PATH") != "/data":
        raise TrainingPreflightError("Modal checkpoint volume must be mounted at /data")
    if coach_queue is None:
        raise TrainingPreflightError("an ephemeral local Codex coach queue is required for guided training")
    if (not isinstance(worker_app_name, str)
            or __import__("re").fullmatch(r"pi-adapter-training-workers-[a-z0-9-]{8,32}", worker_app_name) is None):
        raise TrainingPreflightError("the dedicated named worker App is required for isolated Pi actors")
    coach_queue_id = getattr(coach_queue, "object_id", None)
    if not isinstance(coach_queue_id, str) or not coach_queue_id:
        raise TrainingPreflightError("Modal coach Queue must expose its serializable object_id")
    if not isinstance(preflight_receipt, dict) or preflight_receipt.get("passed") is not True:
        raise TrainingPreflightError("CPU preflight receipt is required before local vLLM startup")
    from .training import preflight_cloud_training

    confirmed = preflight_cloud_training(cfg, env)
    for field in (
        "experiment_mode", "screen_sha256", "development_preflight", "recovery_preflight", "phase", "group_size", "max_concurrent_rollouts", "max_steps", "max_runtime_hours",
        "hard_runtime_hours", "voluntary_stop_margin_seconds", "token_budget",
        "dataset_revision", "pilot_dataset_revision",
        "continuation_mode", "manifest_sha256", "adapter_source", "warm_start_adapter_sha256"
    ):
        if preflight_receipt.get(field) != confirmed.get(field):
            raise TrainingPreflightError(f"preflight receipt mismatch for {field}; no model loaded")
    try:
        worker_app = modal.App.lookup(worker_app_name)
        worker_app_id = worker_app.app_id
    except Exception as exc:
        raise TrainingPreflightError("could not resolve the dedicated named Pi worker App") from exc
    if not isinstance(worker_app_id, str) or not worker_app_id.startswith("ap-"):
        raise TrainingPreflightError("dedicated worker App lookup returned an invalid App ID")
    if screened_parameters is not None:
        absolute_deadline = float(screened_parameters["absolute_deadline_unix"])
        if time.time() >= absolute_deadline:
            raise TrainingPreflightError("screened launch absolute deadline expired; replay cannot allocate a new run")
        env["PI_SCREENED_LAUNCH_ID"] = screened_parameters["launch_id"]
    env["PI_RUN_STARTED_MONOTONIC"] = str(phase_started)
    env["PI_RUN_DEADLINE_MONOTONIC"] = str((phase_started if screened_parameters is not None else time.monotonic()) + cfg.max_runtime_hours * 3600)
    if screened_parameters is not None:
        env["PI_RUN_DEADLINE_MONOTONIC"] = str(min(float(env["PI_RUN_DEADLINE_MONOTONIC"]),
            time.monotonic() + absolute_deadline - time.time()))
    proc = _launch_local_vllm(cfg, env)
    try:
        env["PI_VLLM_BASE_URL"] = VLLM_BASE_URL
        # Inference uses GPU 0 and training GPU 1; PEFT updates use the
        # versioned vLLM LoRA HTTP sync route.
        if __import__("torch").cuda.is_initialized():
            raise TrainingPreflightError("CUDA initialized before training device selection")
        env["CUDA_VISIBLE_DEVICES"] = "1"
        os.environ["PI_VLLM_BASE_URL"] = VLLM_BASE_URL
        with _forward_capture_server() as (capture_url, admin_token):
            return run_pi_training(
                cfg, env, capture_base_url=capture_url, capture_admin_token=admin_token,
                coach_queue_id=coach_queue_id, worker_app_name=worker_app_name,
                worker_app_id=worker_app_id,
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


def _cpu_dry_run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPU-only Modal training plan")
    parser.add_argument("--dry-run", action="store_true", help="print plan without allocating Modal resources")
    parser.add_argument("--gpu", choices=("A100", "B200"), default="B200")
    parser.add_argument("--phase", choices=("smoke", "main", "recovery"), default="smoke")
    parser.add_argument("--group-size", type=int, choices=(4, 8), default=4)
    args = parser.parse_args(argv)
    if not args.dry_run:
        parser.error("use `modal run -m pi_modal.modal_training::launch --gpu B200 --phase smoke` for a gated cloud run")
    print(json.dumps(make_config(gpu=args.gpu, phase=args.phase, group_size=args.group_size).as_plan(), indent=2))
    return 0


try:
    import modal
except ImportError:  # CPU dry-run remains available when Modal is not installed.
    modal = None


if modal is not None:
    _image = (
        modal.Image.from_registry("node:22-bookworm-slim", add_python="3.12")
        .apt_install("git", "build-essential")
        .pip_install_from_requirements(str(__import__("pathlib").Path(__file__).with_name("requirements-training.txt")))
        .pip_install("modal>=1.2,<2")
        # Keep vLLM dependencies isolated from the OpenEnv/TRL environment;
        # PEFT adapter updates use TRL's versioned HTTP route.
        .run_commands(
            "python3.12 -m venv /opt/vllm-venv",
            "/opt/vllm-venv/bin/pip install --no-cache-dir 'vllm==0.33.0'",
        )
        .run_commands("npm install --ignore-scripts --global @earendil-works/pi-coding-agent@1.6.0")
        # The trainer runs on CUDA 13.2; the default CUTLASS DSL install only
        # includes CUDA 12 libs, so install the published CUDA 13 extra.
        .pip_install("nvidia-cutlass-dsl[cu13]==4.8.0")
        # Keep local Python source last so later edits only invalidate the
        # small source layer, and so it remains the final deferred image mount.
        .add_local_python_source("pi_modal", "harness")
    )
    _volume = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=False)
    _cache_volume = modal.Volume.from_name("qwen-coding-eval-cache", create_if_missing=False)
    app = modal.App("pi-adapter-asyncgrpo", image=_image)

    @app.function(
        name="preflight",
        cpu=2,
        memory=8_192,
        timeout=1_800,
        volumes={"/data": _volume, "/root/.cache/huggingface": _cache_volume},
        max_containers=1,
        retries=0,
        serialized=True,
    )
    def _preflight(gpu: str, phase: str, group_size: int = 4,
                   resume_adapter: str | None = None, pilot_evidence_json: str | None = None,
                   continuation_corpus_root: str | None = None,
                   rollout_concurrency: int = 4,
                   max_steps: int | None = None,
                   max_runtime_hours: float | None = None) -> dict[str, Any]:
        from .training import preflight_cloud_training

        config = make_config(gpu=gpu, phase=phase, group_size=group_size,
                             max_concurrent_rollouts=rollout_concurrency, max_steps=max_steps,
                             max_runtime_hours=max_runtime_hours)
        env = _training_env(resume_adapter, pilot_evidence_json, continuation_corpus_root)
        if env.get("PI_DURABLE_VOLUME_PATH") != "/data":
            raise TrainingPreflightError("checkpoint volume must be mounted at /data")
        return preflight_cloud_training(config, env)

    def _decorate(name: str, gpu: str, phase: str, hours: float):
        @app.function(
            name=name,
            gpu=f"{gpu}:2",
            timeout=int(hours * 3600),
            cpu=16,
            memory=65_536,
            volumes={"/data": _volume, "/root/.cache/huggingface": _cache_volume},
            max_containers=1,
            retries=0,
            serialized=True,
        )
        def _entry(group_size: int = 4, preflight_receipt: dict[str, Any] | None = None,
                   coach_queue: Any = None, resume_adapter: str | None = None,
                   pilot_evidence_json: str | None = None,
                   continuation_corpus_root: str | None = None,
                   rollout_concurrency: int = 4,
                   max_steps: int | None = None,
                   worker_app_name: str | None = None,
                   max_runtime_hours: float | None = None) -> dict[str, Any]:
            try:
                return _run_phase(gpu, phase, group_size, preflight_receipt, coach_queue,
                                  resume_adapter, pilot_evidence_json,
                                  continuation_corpus_root, rollout_concurrency,
                                  max_steps, worker_app_name, max_runtime_hours)
            finally:
                _volume.commit()

        return _entry

    train_b200_smoke = _decorate("train-b200-smoke", "B200", "smoke", 1.5)
    train_b200_main = _decorate("train-b200-main", "B200", "main", 6.0)
    train_b200_recovery = _decorate("train-b200-recovery", "B200", "recovery", 1.0)
    train_a100_smoke = _decorate("train-a100-smoke", "A100-80GB", "smoke", 1.5)
    train_a100_main = _decorate("train-a100-main", "A100-80GB", "main", 6.0)
    train_a100_recovery = _decorate("train-a100-recovery", "A100-80GB", "recovery", 1.0)

    @app.local_entrypoint()
    def launch(gpu: str = "B200", phase: str = "smoke", group_size: int = 4,
               resume_adapter: str = "", pilot_evidence_json: str = "",
               continuation_corpus_root: str = "", rollout_concurrency: int = 4,
               max_steps: int = 0, max_runtime_hours: float = 0.0) -> dict[str, Any]:
        """Run CPU preflight first, then invoke the fixed-budget two-GPU function."""
        from .cloud_coach import serve_codex_coach

        step_override = max_steps or None
        runtime_override = max_runtime_hours or None
        config = make_config(gpu=gpu, phase=phase, group_size=group_size,
                             max_concurrent_rollouts=rollout_concurrency, max_steps=step_override,
                             max_runtime_hours=runtime_override)
        print(f"Running CPU-only preflight for {gpu} {phase}; no training GPUs allocated yet.")
        resume = resume_adapter or None
        evidence = pilot_evidence_json or None
        continuation_root = continuation_corpus_root or None
        report = _preflight.remote(gpu, phase, group_size, resume, evidence,
                                   continuation_root, rollout_concurrency, step_override,
                                   runtime_override)
        if report.get("passed") is not True:
            raise TrainingPreflightError("CPU-only Modal preflight did not pass")
        print(json.dumps(report, indent=2, sort_keys=True))
        functions = {
            ("B200", "smoke"): train_b200_smoke,
            ("B200", "main"): train_b200_main,
            ("B200", "recovery"): train_b200_recovery,
            ("A100", "smoke"): train_a100_smoke,
            ("A100", "main"): train_a100_main,
            ("A100", "recovery"): train_a100_recovery,
        }
        with modal.Queue.ephemeral() as coach_queue, serve_codex_coach(coach_queue, workers=4):
            worker_app_name = (
                f"pi-adapter-training-workers-{int(time.time())}-{secrets.token_hex(6)}"
            )
            worker_app = modal.App.lookup(worker_app_name, create_if_missing=True)
            try:
                worker_app_id = worker_app.app_id
                if not isinstance(worker_app_id, str) or not worker_app_id.startswith("ap-"):
                    raise TrainingPreflightError("Modal did not return the dedicated worker App ID")
                print(f"Dedicated Pi worker App: {worker_app_name} ({worker_app_id})", flush=True)
                result = functions[(gpu, phase)].remote(
                    group_size, report, coach_queue, resume, evidence,
                    continuation_root, rollout_concurrency, step_override, worker_app_name,
                    runtime_override,
                )
                if not isinstance(result, dict) or result.get("passed") is not True:
                    raise TrainingPreflightError("training phase did not return a successful result")
                if (result.get("worker_app_name") != worker_app_name
                        or result.get("worker_app_id") != worker_app_id):
                    raise TrainingPreflightError("training result worker App identity differs from the launch")
                print(json.dumps(result, indent=2, sort_keys=True), flush=True)
                return result
            finally:
                worker_app.stop()
    @app.function(name="screened-preflight", cpu=(2, 2), memory=(8192, 8192),
                  timeout=600, startup_timeout=300, retries=0, max_containers=1,
                  volumes={"/data": _volume, "/root/.cache/huggingface": _cache_volume})
    def screened_preflight(parameters: dict[str, str]):
        from .screened_training import make_screened_config, screened_env, budget_plan
        from .training import preflight_cloud_training
        return {**preflight_cloud_training(make_screened_config(), screened_env(parameters)),
                "all_in_budget": budget_plan()}

    @app.function(name="train-screened-release", gpu="B200:2", cpu=(16, 16),
                  memory=(65536, 65536), timeout=5400, startup_timeout=300,
                  scaledown_window=2, retries=0, max_containers=1,
                  volumes={"/data": _volume, "/root/.cache/huggingface": _cache_volume})
    def train_screened_release(parameters, report, queue, worker_app_name):
        from pathlib import Path
        import re
        launch_id = parameters.get("launch_id", "")
        if re.fullmatch(r"[a-f0-9]{32}", launch_id) is None or time.time() >= float(parameters["absolute_deadline_unix"]):
            raise TrainingPreflightError("screened launch identity or absolute deadline is invalid")
        claim_root = Path("/data/screened-launches")
        claim_root.mkdir(exist_ok=True)
        # Modal can replay preempted inputs even with retries=0. An existing
        # durable claim forbids a second optimizer lineage or charged retry.
        with (claim_root / f"{launch_id}.json").open("x") as claim:
            json.dump({"launch_id": launch_id, "absolute_deadline_unix": parameters["absolute_deadline_unix"],
                       "claimed_at_unix": time.time()}, claim)
        _volume.commit()
        try:
            return _run_phase("B200", "main", 8, report, queue,
                              rollout_concurrency=12, max_steps=24,
                              worker_app_name=worker_app_name, max_runtime_hours=1.5,
                              screened_parameters=parameters)
        finally:
            _volume.commit()

    @app.local_entrypoint()
    def launch_screened(corpus_root: str, screen_report: str, dev_manifest: str,
                        dev_snapshots: str, final_manifest: str, dev_predeclaration: str):
        """One fresh released-policy lineage; update four dev gate then at most 24."""
        from .cloud_coach import serve_codex_coach
        parameters = dict(corpus_root=corpus_root, screen_report=screen_report,
                          dev_manifest=dev_manifest, dev_snapshots=dev_snapshots,
                          final_manifest=final_manifest, dev_predeclaration=dev_predeclaration)
        report = screened_preflight.remote(parameters)
        if report.get("passed") is not True:
            raise TrainingPreflightError("screened admission failed before GPU allocation")
        parameters.update(launch_id=secrets.token_hex(16), absolute_deadline_unix=str(time.time() + 5400))
        with modal.Queue.ephemeral() as queue, serve_codex_coach(queue, workers=4):
            name = f"pi-adapter-training-workers-{int(time.time())}-{secrets.token_hex(6)}"
            workers = modal.App.lookup(name, create_if_missing=True)
            try:
                print(json.dumps({"worker_app_name": name, "worker_app_id": workers.app_id,
                                  "preflight": report}), flush=True)
                result = train_screened_release.remote(parameters, report, queue, name)
                if result.get("passed") is not True or result.get("worker_app_id") != workers.app_id:
                    raise TrainingPreflightError("screened training returned inconsistent lineage")
                print(json.dumps(result, indent=2), flush=True)
                return result
            finally:
                workers.stop()

    @app.function(name="recovery-preflight", cpu=(2, 2), memory=(8192, 8192),
                  timeout=600, startup_timeout=300, retries=0, max_containers=1,
                  volumes={"/data": _volume, "/root/.cache/huggingface": _cache_volume})
    def recovery_preflight(parameters):
        from .screened_training import screened_env, make_recovery_config
        from .training import preflight_cloud_training
        env = screened_env(parameters)
        env["PI_RECOVERY_PARAMETERS"] = json.dumps(parameters["recovery"])
        return preflight_cloud_training(make_recovery_config(), env)

    @app.function(name="recover-screened-optimizer", gpu="B200:2", cpu=(16, 16),
                  memory=(65536, 65536), timeout=2700, startup_timeout=300,
                  scaledown_window=2, retries=0, max_containers=1,
                  volumes={"/data": _volume, "/root/.cache/huggingface": _cache_volume})
    def recover_screened_optimizer(parameters, report, queue, worker_app_name):
        from pathlib import Path
        from .screened_training import validate_recovery_inputs
        validated = validate_recovery_inputs(parameters["recovery"])
        claim_root = Path("/data/screened-recovery-claims")
        claim_root.mkdir(exist_ok=True)
        # One recovery attempt for this checkpoint, even if caller changes ID.
        key = validated["parent_result_sha256"]
        if time.time() >= float(parameters["absolute_deadline_unix"]):
            raise TrainingPreflightError("recovery absolute deadline expired")
        with (claim_root / f"{key}.json").open("x") as claim:
            json.dump({"launch_id": parameters["launch_id"], "checkpoint": validated,
                       "absolute_deadline_unix": parameters["absolute_deadline_unix"]}, claim)
        _volume.commit()
        try:
            return _run_phase("B200", "main", 8, report, queue,
                rollout_concurrency=12, max_steps=24, worker_app_name=worker_app_name,
                max_runtime_hours=.75, screened_parameters=parameters)
        finally:
            _volume.commit()

    @app.local_entrypoint()
    def launch_screened_recovery(corpus_root: str, screen_report: str, dev_manifest: str,
            dev_snapshots: str, final_manifest: str, dev_predeclaration: str,
            parent_result_path: str, checkpoint_path: str, original_dev_decision_path: str,
            earlier_cost_bound_usd: float, recovery_cap_usd: float,
            expected_parent_result_sha256: str, expected_original_dev_sha256: str,
            recovery_declaration_sha256: str, recovery_declaration_path: str):
        from .cloud_coach import serve_codex_coach
        from pathlib import Path
        declaration_text = Path(recovery_declaration_path).read_bytes().decode("utf-8")
        import hashlib
        if hashlib.sha256(declaration_text.encode("utf-8")).hexdigest() != recovery_declaration_sha256:
            raise TrainingPreflightError("local recovery declaration bytes differ from the frozen SHA")
        parameters = dict(corpus_root=corpus_root, screen_report=screen_report,
            dev_manifest=dev_manifest, dev_snapshots=dev_snapshots,
            final_manifest=final_manifest, dev_predeclaration=dev_predeclaration,
            recovery=dict(parent_result_path=parent_result_path, checkpoint_path=checkpoint_path,
                original_dev_decision_path=original_dev_decision_path,
                earlier_cost_bound_usd=earlier_cost_bound_usd, recovery_cap_usd=recovery_cap_usd,
                expected_parent_result_sha256=expected_parent_result_sha256,
                expected_original_dev_sha256=expected_original_dev_sha256,
                recovery_declaration_sha256=recovery_declaration_sha256,
                recovery_declaration_text=declaration_text, dev_manifest_path=dev_manifest,
                dev_predeclaration_path=dev_predeclaration, final_manifest_path=final_manifest))
        report = recovery_preflight.remote(parameters)
        if report.get("passed") is not True:
            raise TrainingPreflightError("recovery CPU preflight failed")
        parameters.update(launch_id=secrets.token_hex(16), absolute_deadline_unix=str(time.time() + 2700))
        with modal.Queue.ephemeral() as queue, serve_codex_coach(queue, workers=4):
            name = f"pi-adapter-training-workers-{int(time.time())}-{secrets.token_hex(6)}"
            workers = modal.App.lookup(name, create_if_missing=True)
            try:
                print(json.dumps({"worker_app_name": name, "worker_app_id": workers.app_id,
                                  "recovery_preflight": report}), flush=True)
                result = recover_screened_optimizer.remote(parameters, report, queue, name)
                print(json.dumps(result, indent=2), flush=True)
                return result
            finally:
                workers.stop()

else:
    app = None


if __name__ == "__main__":
    raise SystemExit(_cpu_dry_run())
