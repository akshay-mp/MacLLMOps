"""Private, frozen vLLM endpoint for Pi coding-agent evaluations on Modal.

Deployment is deliberately opt-in.  This module does not download a model or
start a GPU locally.  Set the immutable model/adapter revisions and a fixed
UTC run deadline before deploying; the deadline is shared across container
restarts, so the single-replica GPU cannot silently restart its budget.

Example (after configuring the required environment variables)::

    modal deploy pi_modal/modal_serving.py

Required deploy environment: ``PI_MODAL_BASE_REVISION`` and
``PI_MODAL_BASELINE_REVISION`` are full 40-character Hugging Face commit
hashes; ``PI_MODAL_BASELINE_ADAPTER_REPO`` names the released baseline.
Candidate repo and revision are optional together for calibration-only runs;
``PI_MODAL_BUDGET_USD`` bounds the GPU plus fixed GPU-container and gateway CPU
and memory estimate; and
``PI_MODAL_RUN_DEADLINE_UTC`` is a fixed UTC stop no later than the cap's
duration after deployment. Optional ``PI_MODAL_GPU`` selects ``A100-80GB``
(default) or ``B200``. Public Hugging Face repositories need no secret. For
gated/private repos, set ``PI_MODAL_HF_SECRET_NAME`` to a Modal secret name
containing ``HF_TOKEN``. By default, the launcher requires a random,
high-entropy ``PI_MODAL_LEASE_SECRET`` of at least 32 bytes in its environment.
The deploy script passes it as an ephemeral Modal Secret to the CPU gateway;
Pi receives only the scoped lease minted by
``issue_inference_lease(secret, expires_at, model_ids, run_deadline_utc)``. Set
``PI_MODAL_AUTH_MODE=proxy`` only for trusted interactive clients.

This follows Modal's [vLLM server example](https://modal.com/docs/examples/vllm_inference),
[GPU configuration](https://modal.com/docs/guide/gpu), and
[Proxy Token authentication](https://modal.com/docs/guide/webhook-proxy-auth).
The vLLM CLI options are pinned to vLLM 0.33.0 and its
[serve reference](https://docs.vllm.ai/en/v0.33.0/cli/serve/).

Pi should use ``https://<app-name>--inference.modal.run/v1`` (or the URL Modal
prints) and an endpoint lease as its OpenAI-compatible API key. The CPU
gateway calls the loaded GPU model over Modal's internal generator RPC.
"""

import asyncio
import base64
import contextlib
import datetime as dt
import json
import math
import hashlib
import hmac
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterable, Mapping, Sequence


GPU_RATES_USD_PER_SECOND = {
    # Modal published rates checked 2026-11-26. These are budget estimates,
    # not a billing guarantee; storage, CPU, and network charges are separate.
    "A100-80GB": 0.000694,
    "B200": 0.001736,
}
GATEWAY_CPU_CORES = 1.0
GATEWAY_MEMORY_GIB = 2.0
GPU_CPU_CORES = 8.0
GPU_MEMORY_GIB = 64.0
CPU_RATE_USD_PER_CORE_SECOND = 0.0000131
MEMORY_RATE_USD_PER_GIB_SECOND = 0.00000222
ALLOWED_PATHS = frozenset({"/v1/models", "/v1/chat/completions"})
DEFAULT_BASE_MODEL = "Qwen/Qwen3.8-27B"
DEFAULT_BASELINE_ALIAS = "qwen38-pi-baseline"
DEFAULT_CANDIDATE_ALIAS = "qwen38-pi-candidate"
DEFAULT_BASELINE_ADAPTER_REPO = "harness-hub/Qwen3.8-27B-pi-adapted"
LEASE_AUDIENCE = "pi-modal-inference"
LEASE_MAX_TTL_SECONDS = 24 * 60 * 60


@dataclass(frozen=True)
class InferenceLease:
    """Launcher-side report; only ``token`` is sent to the Pi worker."""

    token: str = field(repr=False)
    expires_at: str
    model_ids: tuple[str, ...]


def _secret_bytes(secret: str | bytes) -> bytes:
    value = secret.encode("utf-8") if isinstance(secret, str) else secret
    if len(value) < 32:
        raise ValueError("lease secret must contain at least 32 bytes")
    return value


def _lease_expiry(value: int | dt.datetime | str) -> dt.datetime:
    if isinstance(value, int):
        return dt.datetime.fromtimestamp(value, tz=dt.timezone.utc)
    if isinstance(value, str):
        value = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None or value.utcoffset() != dt.timedelta(0):
        raise ValueError("lease expiry must be timezone-aware UTC")
    return value.astimezone(dt.timezone.utc)


def issue_inference_lease(
    secret: str | bytes,
    expires_at: int | dt.datetime | str,
    model_ids: Sequence[str],
    run_deadline_utc: str | dt.datetime,
) -> InferenceLease:
    """Mint an endpoint-scoped bearer for the trusted launcher, never the worker.

    Token format: ``pim1.<base64url-json>.<base64url-hmac-sha256>``. The
    secret must remain in the launcher and Modal endpoint secret. Never log or
    return ``token`` in a CLI summary; report ``expires_at`` and ``model_ids``.
    """
    key = _secret_bytes(secret)
    expiry = _lease_expiry(expires_at)
    deadline = _lease_expiry(run_deadline_utc)
    now = dt.datetime.now(dt.timezone.utc)
    if expiry <= now or expiry > now + dt.timedelta(seconds=LEASE_MAX_TTL_SECONDS):
        raise ValueError("lease expiry must be within the next 24 hours")
    if expiry > deadline:
        raise ValueError("lease expiry cannot exceed the endpoint run deadline")
    allowed_aliases = {DEFAULT_BASELINE_ALIAS, DEFAULT_CANDIDATE_ALIAS}
    models = tuple(dict.fromkeys(model_ids))
    if not models or any(not isinstance(model, str) or model not in allowed_aliases for model in models):
        raise ValueError("lease must be scoped to one or both known model aliases")
    payload = json.dumps(
        {"aud": LEASE_AUDIENCE, "exp": int(expiry.timestamp()), "models": list(models)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    encoded = base64.urlsafe_b64encode(payload).rstrip(b"=").decode("ascii")
    signature = hmac.new(key, encoded.encode("ascii"), hashlib.sha256).digest()
    sig = base64.urlsafe_b64encode(signature).rstrip(b"=").decode("ascii")
    return InferenceLease(
        token=f"pim1.{encoded}.{sig}",
        expires_at=expiry.isoformat().replace("+00:00", "Z"),
        model_ids=models,
    )


def _verify_inference_lease(
    token: str,
    secret: str | bytes,
    run_deadline_utc: str,
    now_epoch: int | None = None,
) -> tuple[str, ...] | None:
    try:
        prefix, encoded, supplied_sig = token.split(".")
        if prefix != "pim1":
            return None
        expected = hmac.new(_secret_bytes(secret), encoded.encode("ascii"), hashlib.sha256).digest()
        signature = base64.urlsafe_b64decode(supplied_sig + "=" * (-len(supplied_sig) % 4))
        if not hmac.compare_digest(signature, expected):
            return None
        payload = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
        claims = json.loads(payload)
        if not isinstance(claims, dict) or set(claims) != {"aud", "exp", "models"}:
            return None
        now_epoch = int(time.time()) if now_epoch is None else now_epoch
        expiry = claims["exp"]
        deadline = int(_lease_expiry(run_deadline_utc).timestamp())
        models = claims["models"]
        if claims["aud"] != LEASE_AUDIENCE or not isinstance(expiry, int):
            return None
        if expiry <= now_epoch or expiry > deadline or expiry > now_epoch + LEASE_MAX_TTL_SECONDS:
            return None
        if not isinstance(models, list) or not models or any(
            model not in {DEFAULT_BASELINE_ALIAS, DEFAULT_CANDIDATE_ALIAS} for model in models
        ):
            return None
        if len(set(models)) != len(models):
            return None
        return tuple(models)
    except (TypeError, ValueError, UnicodeError, json.JSONDecodeError):
        return None


def _required(env: Mapping[str, str], key: str) -> str:
    value = env.get(key, "").strip()
    if not value:
        raise ValueError(f"{key} is required for a frozen Modal deployment")
    return value


def _revision(env: Mapping[str, str], key: str) -> str:
    value = _required(env, key)
    if len(value) < 40 or any(c not in "0123456789abcdefABCDEF" for c in value):
        raise ValueError(f"{key} must be an immutable 40-character Git commit")
    return value


@dataclass(frozen=True)
class ServingConfig:
    """Pure deployment settings, validated without importing Modal or vLLM."""

    gpu: str
    base_model: str
    base_revision: str
    baseline_adapter_repo: str
    baseline_revision: str
    candidate_revision: str | None
    candidate_adapter_repo: str | None
    candidate_adapter_path: str | None
    candidate_adapter_sha256: str | None
    candidate_volume_name: str
    model_cache_volume_name: str
    run_deadline_utc: str
    max_budget_usd: float
    auth_mode: str = "lease"
    max_model_len: int = 16384
    max_num_seqs: int = 8
    max_request_bytes: int = 2_000_000
    enforce_eager: bool = False
    scaledown_window_seconds: int = 60
    baseline_alias: str = DEFAULT_BASELINE_ALIAS
    candidate_alias: str = DEFAULT_CANDIDATE_ALIAS
    sampling_temperature: float | None = None
    strict_resource_caps: bool = False
    app_name: str = "pi-frozen-inference"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "ServingConfig":
        env = os.environ if env is None else env
        gpu = env.get("PI_MODAL_GPU", "A100-80GB").strip()
        if gpu not in GPU_RATES_USD_PER_SECOND:
            raise ValueError("PI_MODAL_GPU must be A100-80GB or B200")
        budget = float(_required(env, "PI_MODAL_BUDGET_USD"))
        if not (0 < budget <= 250):
            raise ValueError("PI_MODAL_BUDGET_USD must be between 0 and 250")
        deadline = _required(env, "PI_MODAL_RUN_DEADLINE_UTC")
        try:
            parsed = dt.datetime.fromisoformat(deadline.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("PI_MODAL_RUN_DEADLINE_UTC must be ISO-8601 UTC") from exc
        if parsed.tzinfo is None or parsed.utcoffset() != dt.timedelta(0):
            raise ValueError("PI_MODAL_RUN_DEADLINE_UTC must include a UTC timezone")
        now = dt.datetime.now(dt.timezone.utc)
        if parsed <= now:
            raise ValueError("PI_MODAL_RUN_DEADLINE_UTC must be in the future")
        combined_rate = (
            GPU_RATES_USD_PER_SECOND[gpu]
            + GPU_CPU_CORES * CPU_RATE_USD_PER_CORE_SECOND
            + GPU_MEMORY_GIB * MEMORY_RATE_USD_PER_GIB_SECOND
            + GATEWAY_CPU_CORES * CPU_RATE_USD_PER_CORE_SECOND
            + GATEWAY_MEMORY_GIB * MEMORY_RATE_USD_PER_GIB_SECOND
        )
        if (parsed - now).total_seconds() > budget / combined_rate:
            raise ValueError("PI_MODAL_RUN_DEADLINE_UTC exceeds the configured resource budget envelope")
        model_len = int(env.get("PI_MODAL_MAX_MODEL_LEN", "16384"))
        # The B200 width sweep needs all 16 requests to enter vLLM at once.
        # Preserve the existing A100 default; callers can still explicitly
        # choose a lower B200 cap for a bounded warm-up.
        default_max_seqs = "16" if gpu == "B200" else "8"
        max_seqs = int(env.get("PI_MODAL_MAX_NUM_SEQS", default_max_seqs))
        if model_len < 1024 or model_len > 65536 or not 1 <= max_seqs <= 32:
            raise ValueError("model length or concurrency is outside the supported bounds")
        candidate_repo = env.get("PI_MODAL_CANDIDATE_ADAPTER_REPO", "").strip()
        candidate_rev = env.get("PI_MODAL_CANDIDATE_REVISION", "").strip()
        candidate_path = env.get("PI_MODAL_CANDIDATE_ADAPTER_PATH", "").strip()
        candidate_digest = env.get("PI_MODAL_CANDIDATE_ADAPTER_SHA256", "").strip().lower()
        if bool(candidate_repo) != bool(candidate_rev):
            raise ValueError("candidate adapter repo and revision must be configured together")
        if bool(candidate_path) != bool(candidate_digest):
            raise ValueError("candidate adapter path and SHA256 must be configured together")
        if candidate_repo and candidate_path:
            raise ValueError("choose a remote candidate repository or local checkpoint path")
        if candidate_digest and (
            len(candidate_digest) != 64
            or any(char not in "0123456789abcdef" for char in candidate_digest)
        ):
            raise ValueError("PI_MODAL_CANDIDATE_ADAPTER_SHA256 must be 64 lowercase hex chars")
        if candidate_path:
            from pathlib import PurePosixPath

            relative = PurePosixPath(candidate_path)
            if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
                raise ValueError("PI_MODAL_CANDIDATE_ADAPTER_PATH must be a safe relative path")
        candidate_revision = _revision(env, "PI_MODAL_CANDIDATE_REVISION") if candidate_rev else None
        auth_mode = env.get("PI_MODAL_AUTH_MODE", "lease").strip().lower()
        if auth_mode not in {"lease", "proxy"}:
            raise ValueError("PI_MODAL_AUTH_MODE must be lease or proxy")
        configured_secret = env.get("PI_MODAL_LEASE_SECRET", "")
        if configured_secret and len(configured_secret.encode("utf-8")) < 32:
            raise ValueError("PI_MODAL_LEASE_SECRET must be at least 32 bytes when configured")
        sampling = env.get("PI_MODAL_SAMPLING_TEMPERATURE")
        app_name = env.get("PI_MODAL_APP_NAME", "pi-frozen-inference")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", app_name):
            raise ValueError("PI_MODAL_APP_NAME must be a safe isolated app name")
        temperature = float(sampling) if sampling is not None else None
        if temperature is not None and (not math.isfinite(temperature) or not 0 < temperature <= 2):
            raise ValueError("PI_MODAL_SAMPLING_TEMPERATURE must be greater than zero and at most two")
        return cls(
            gpu=gpu,
            base_model=env.get("PI_MODAL_BASE_MODEL", DEFAULT_BASE_MODEL).strip(),
            base_revision=_revision(env, "PI_MODAL_BASE_REVISION"),
            baseline_adapter_repo=env.get(
                "PI_MODAL_BASELINE_ADAPTER_REPO", DEFAULT_BASELINE_ADAPTER_REPO
            ).strip(),
            baseline_revision=_revision(env, "PI_MODAL_BASELINE_REVISION"),
            candidate_revision=candidate_revision,
            candidate_adapter_repo=candidate_repo or None,
            candidate_adapter_path=candidate_path or None,
            candidate_adapter_sha256=candidate_digest or None,
            candidate_volume_name=env.get("PI_MODAL_CANDIDATE_VOLUME", "pi-adapter-checkpoints").strip(),
            model_cache_volume_name=env.get("PI_MODAL_CACHE_VOLUME", "qwen-coding-eval-cache").strip(),
            run_deadline_utc=parsed.isoformat(),
            max_budget_usd=budget,
            auth_mode=auth_mode,
            max_model_len=model_len,
            max_num_seqs=max_seqs,
            enforce_eager=env.get("PI_MODAL_ENFORCE_EAGER") == "1",
            sampling_temperature=temperature,
            strict_resource_caps=env.get("PI_MODAL_STRICT_RESOURCE_CAPS") == "1",
            app_name=app_name,
        )

    @property
    def max_gpu_seconds(self) -> int:
        """Maximum run duration from GPU plus fixed GPU/gateway CPU and memory rates."""
        combined_rate = (
            GPU_RATES_USD_PER_SECOND[self.gpu]
            + GPU_CPU_CORES * CPU_RATE_USD_PER_CORE_SECOND
            + GPU_MEMORY_GIB * MEMORY_RATE_USD_PER_GIB_SECOND
            + GATEWAY_CPU_CORES * CPU_RATE_USD_PER_CORE_SECOND
            + GATEWAY_MEMORY_GIB * MEMORY_RATE_USD_PER_GIB_SECOND
        )
        return int(self.max_budget_usd / combined_rate)

    def vllm_command(
        self,
        baseline_adapter_path: str = "/root/.cache/pi-baseline-adapter",
        candidate_adapter_path: str | None = "/root/.cache/pi-candidate-adapter",
        base_model_path: str | None = None,
    ) -> list[str]:
        """Fixed OpenAI server command with only configured frozen aliases."""
        model_path = base_model_path or self.base_model
        lora_modules = [f"{self.baseline_alias}={baseline_adapter_path}"]
        if (self.candidate_adapter_repo is not None or self.candidate_adapter_path is not None) and candidate_adapter_path is not None:
            lora_modules.append(f"{self.candidate_alias}={candidate_adapter_path}")
        return [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--model",
            model_path,
            *(["--revision", self.base_revision] if base_model_path is None else []),
            "--served-model-name",
            self.base_model,
            "--dtype",
            "bfloat16",
            "--language-model-only",
            "--enable-lora",
            "--lora-modules",
            *lora_modules,
            "--max-loras",
            str(len(lora_modules)),
            "--max-lora-rank",
            "32",
            "--max-model-len",
            str(self.max_model_len),
            "--max-num-seqs",
            str(self.max_num_seqs),
            "--enable-prefix-caching",
            "--mamba-cache-mode",
            "align",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "qwen3_xml",
            "--reasoning-parser",
            "qwen3",
            "--default-chat-template-kwargs",
            '{"enable_thinking":false}',
            *( ["--attention-backend", "FLASH_ATTN"] if self.gpu == "B200" else [] ),
            "--api-key",
            "modal-private-upstream",
            "--disable-fastapi-docs",
            *(["--enforce-eager"] if self.enforce_eager else []),
        ]


def _seconds_until_deadline(config: ServingConfig, now: dt.datetime | None = None) -> int:
    deadline = dt.datetime.fromisoformat(config.run_deadline_utc)
    now = now or dt.datetime.now(dt.timezone.utc)
    return max(0, int((deadline - now).total_seconds()))


def _deadline_monitor(deadline_utc: str, stop: threading.Event, terminate: Any) -> None:
    """Block until a fixed wall-clock deadline, then terminate this container."""
    deadline = _lease_expiry(deadline_utc).timestamp()
    while not stop.is_set():
        remaining = deadline - time.time()
        if remaining <= 0:
            terminate(0)
            return
        stop.wait(min(remaining, 30.0))


def _start_deadline_monitor(deadline_utc: str, *, terminate: Any = os._exit) -> tuple[threading.Event, threading.Thread]:
    """Start a daemon deadline guard; injectable termination keeps tests safe."""
    stop = threading.Event()
    thread = threading.Thread(
        target=_deadline_monitor,
        args=(deadline_utc, stop, terminate),
        daemon=True,
        name="pi-modal-run-deadline",
    )
    thread.start()
    return stop, thread


def _vllm_child_env(parent_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build the isolated environment for the offline, non-FlashInfer child."""
    child_env = dict(os.environ if parent_env is None else parent_env)
    child_env["HF_HUB_OFFLINE"] = "1"
    # vLLM 0.33's default compiled sampler works on the selected A100 image;
    # FlashInfer sampler JIT needs nvcc, which is intentionally absent.
    child_env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    return child_env


class RequestBodyTooLarge(ValueError):
    """Raised before an oversized body is copied into the request buffer."""


async def _read_bounded_body(chunks: AsyncIterable[bytes], max_bytes: int) -> bytes:
    body = bytearray()
    async for chunk in chunks:
        if len(body) + len(chunk) > max_bytes:
            raise RequestBodyTooLarge
        body.extend(chunk)
    return bytes(body)


def _check_content_length(value: str | None, max_bytes: int) -> None:
    if value is None:
        return
    try:
        length = int(value)
    except ValueError:
        raise ValueError("invalid Content-Length") from None
    if length < 0:
        raise ValueError("invalid Content-Length")
    if length > max_bytes:
        raise RequestBodyTooLarge


async def _bounded_request_body(request: Any, max_bytes: int) -> bytes:
    _check_content_length(request.headers.get("content-length"), max_bytes)
    return await _read_bounded_body(request.stream(), max_bytes)


def _bounded_chat_payload(body: bytes, allowed_models: Sequence[str],
                          sampling_temperature: float | None = None) -> bytes:
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        raise ValueError("invalid JSON") from None
    if not isinstance(payload, dict) or payload.get("model") not in allowed_models:
        raise PermissionError("lease is not scoped to this model alias")
    n = payload.get("n", 1)
    if not isinstance(n, int) or isinstance(n, bool) or n != 1:
        raise ValueError("only one completion per request is allowed")
    payload["n"] = 1
    if sampling_temperature is not None:
        # The difficulty screen needs independent stochastic sessions even if a
        # client supplies a deterministic default or reuses a seed.
        if not math.isfinite(sampling_temperature) or not 0 < sampling_temperature <= 2:
            raise ValueError("invalid campaign sampling temperature")
        payload.update(temperature=sampling_temperature, top_p=1.0,
                       chat_template_kwargs={"enable_thinking": False})
        payload["seed"] = secrets.randbits(63)
    token_fields = [field for field in ("max_tokens", "max_completion_tokens") if field in payload]
    if not token_fields:
        payload["max_tokens"] = 4096
        token_fields = ["max_tokens"]
    for field in token_fields:
        value = payload[field]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{field} must be a positive integer")
        payload[field] = min(value, 4096)
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


async def _iter_upstream(upstream: Any):
    try:
        async for chunk in upstream.aiter_raw():
            yield chunk
    finally:
        await upstream.aclose()


async def _send_streaming_request(
    client: Any,
    method: str,
    url: str,
    *,
    headers: Mapping[str, str],
    body: bytes,
):
    """Start a streamed request using an app-lifetime client, never a context manager."""
    request = client.build_request(method, url, headers=dict(headers), content=body)
    return await client.send(request, stream=True)


async def _open_rpc_stream(gpu: Any, payload: Mapping[str, Any]) -> tuple[dict[str, Any], Any]:
    """Read the RPC response envelope while leaving the SSE iterator open."""
    iterator = gpu.completions.remote_gen.aio(dict(payload))
    try:
        metadata = await iterator.__anext__()
    except StopAsyncIteration:
        raise ValueError("GPU inference returned no response") from None
    if not isinstance(metadata, dict) or metadata.get("_pi_modal_meta") is not True:
        with contextlib.suppress(Exception):
            await iterator.aclose()
        raise ValueError("GPU inference returned invalid response metadata")
    return metadata, iterator


async def _iter_rpc_body(iterator: Any):
    """Yield raw SSE bytes and close the Modal RPC stream on every exit path."""
    try:
        async for chunk in iterator:
            if isinstance(chunk, bytes):
                yield chunk
    finally:
        with contextlib.suppress(Exception):
            await iterator.aclose()


def _model_list(config: ServingConfig) -> dict[str, Any]:
    """Expose only frozen aliases and their immutable provenance."""
    models = [
        {
            "id": config.baseline_alias,
            "object": "model",
            "created": 0,
            "owned_by": "pi-modal",
            "role": "baseline",
            "base_model": config.base_model,
            "base_revision": config.base_revision,
            "adapter_repo": config.baseline_adapter_repo,
            "adapter_revision": config.baseline_revision,
        }
    ]
    if (
        (config.candidate_adapter_repo is not None and config.candidate_revision is not None)
        or (config.candidate_adapter_path is not None and config.candidate_adapter_sha256 is not None)
    ):
        adapter_repo = (
            config.candidate_adapter_repo
            if config.candidate_adapter_repo is not None
            else f"modal-volume/{config.candidate_volume_name}/{config.candidate_adapter_path}"
        )
        adapter_revision = (
            config.candidate_revision
            if config.candidate_revision is not None
            else config.candidate_adapter_sha256
        )
        models.append({
            "id": config.candidate_alias,
            "object": "model",
            "created": 0,
            "owned_by": "pi-modal",
            "role": "candidate",
            "base_model": config.base_model,
            "base_revision": config.base_revision,
            "adapter_repo": adapter_repo,
            "adapter_revision": adapter_revision,
        })
    if config.sampling_temperature is not None:
        for model in models:
            model["sampling"] = {"temperature": config.sampling_temperature,
                                 "top_p": 1.0, "seed": "random_per_request",
                                 "independent_sessions": True, "thinking": "off"}
            model["serving_envelope"] = {"deadline_utc": config.run_deadline_utc,
                                         "gpu": config.gpu,
                                         "max_num_seqs": config.max_num_seqs,
                                         "max_model_len": config.max_model_len,
                                         "strict_resource_caps": config.strict_resource_caps,
                                         "budget_usd": config.max_budget_usd}
    return {
        "object": "list",
        "data": models,
    }


def _make_lease_gateway(config: ServingConfig, *, gpu_runner: Any = None):
    """CPU-only public gateway; validates lease before Modal-internal GPU RPC."""
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse, StreamingResponse

    gateway = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    lease_secret = os.environ.get("PI_MODAL_LEASE_SECRET", "")
    deadline_stop, _deadline_thread = _start_deadline_monitor(config.run_deadline_utc)

    @gateway.middleware("http")
    async def authenticate(request: Request, call_next):
        if request.url.path not in ALLOWED_PATHS:
            return await call_next(request)
        if config.auth_mode == "proxy":
            request.state.allowed_models = tuple(
                item["id"] for item in _model_list(config)["data"]
            )
            return await call_next(request)
        auth = request.headers.get("authorization", "")
        scheme, _, bearer = auth.partition(" ")
        allowed = _verify_inference_lease(
            bearer if scheme.lower() == "bearer" else "",
            lease_secret,
            config.run_deadline_utc,
        ) if lease_secret else None
        available_aliases = {item["id"] for item in _model_list(config)["data"]}
        if allowed is not None and not set(allowed).issubset(available_aliases):
            allowed = None
        if allowed is None:
            return JSONResponse(
                {"error": {"message": "Invalid or expired inference lease", "type": "authentication_error"}},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
        request.state.allowed_models = allowed
        return await call_next(request)

    async def get_gpu_runner():
        nonlocal gpu_runner
        if gpu_runner is None:
            def resolve() -> Any:
                import modal

                gpu_class = modal.Cls.from_name(config.app_name, "GPUInference")
                return gpu_class()

            gpu_runner = await asyncio.to_thread(resolve)
        return gpu_runner

    @gateway.get("/v1/models")
    async def list_models(request: Request):
        result = _model_list(config)
        result["data"] = [
            item for item in result["data"] if item["id"] in request.state.allowed_models
        ]
        return result

    @gateway.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        try:
            body = await _bounded_request_body(request, config.max_request_bytes)
        except RequestBodyTooLarge:
            raise HTTPException(status_code=413, detail="Request body is too large") from None
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid Content-Length") from None
        try:
            body = _bounded_chat_payload(body, request.state.allowed_models,
                                         config.sampling_temperature)
        except PermissionError:
            raise HTTPException(status_code=403, detail="Lease is not scoped to this model alias") from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        payload = json.loads(body)
        if payload.get("stream", True) is not True:
            raise HTTPException(status_code=400, detail="stream=true is required for Modal RPC completions")
        payload["stream"] = True
        gpu = await get_gpu_runner()

        try:
            metadata, iterator = await _open_rpc_stream(gpu, payload)
        except ValueError:
            raise HTTPException(status_code=502, detail="GPU inference returned no response") from None
        status = metadata.get("status")
        if not isinstance(status, int) or status < 200 or status >= 300:
            chunks: list[bytes] = []
            total = 0
            async for chunk in iterator:
                if isinstance(chunk, bytes):
                    total += len(chunk)
                    if total > 64_000:
                        break
                    chunks.append(chunk)
            with contextlib.suppress(Exception):
                await iterator.aclose()
            raise HTTPException(
                status_code=502,
                detail=b"".join(chunks).decode("utf-8", "replace") or "GPU inference failed",
            )
        response_headers = metadata.get("headers")
        media_type = (
            response_headers.get("content-type", "text/event-stream")
            if isinstance(response_headers, dict)
            else "text/event-stream"
        )

        return StreamingResponse(_iter_rpc_body(iterator), status_code=status, media_type=media_type)

    return gateway


def _stop_process(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5)


# `modal deploy pi_modal/modal_serving.py` discovers this app. Incomplete
# config leaves `app=None`, so pure CPU-only config and route tests can import
# the module without deploying, resolving Modal resources, or contacting HF.
try:
    import modal as _modal
except ImportError:
    _modal = None

app = None
if _modal is not None:
    try:
        _deploy_config = ServingConfig.from_env()
    except (TypeError, ValueError):
        _deploy_config = None
    if _deploy_config is not None:
        # Debian 12 Bookworm ships glibc 2.36 (>= 2.34 required by current
        # llguidance Linux wheels). Keep the CPU gateway image small so model
        # discovery/auth never pulls or resolves the CUDA/vLLM dependency tree.
        _gpu_image = (
            _modal.Image.from_registry("debian:bookworm-slim", add_python="3.11")
            .pip_install("vllm==0.33.0", "fastapi[standard]==0.135.2", "httpx==0.28.1")
            .apt_install("build-essential")
        )
        if _deploy_config.gpu == "B200":
            # vLLM 0.33.0's B200 dense-attention path requires the Blackwell
            # FlashAttention backend; its CUDA 13 CUTLASS DSL kernels are also
            # needed by the B200 vLLM path. This mirrors the already exercised
            # training image while leaving the A100 serving image unchanged.
            _gpu_image = _gpu_image.pip_install("nvidia-cutlass-dsl[cu13]==4.8.0")
        _gateway_image = (
            _modal.Image.from_registry("debian:bookworm-slim", add_python="3.11")
            .pip_install("fastapi[standard]==0.135.2")
        )
        app = _modal.App(_deploy_config.app_name)
        _model_cache = _modal.Volume.from_name(
            _deploy_config.model_cache_volume_name, create_if_missing=False
        )
        _candidate_volume = (
            _modal.Volume.from_name(_deploy_config.candidate_volume_name, create_if_missing=False)
            if _deploy_config.candidate_adapter_path
            else None
        )
        _gpu_volumes = {"/root/.cache/huggingface": _model_cache}
        if _candidate_volume is not None:
            _gpu_volumes["/root/pi-adapter-checkpoints"] = _candidate_volume
        _gpu_secrets = []
        _hf_secret_name = os.environ.get("PI_MODAL_HF_SECRET_NAME", "").strip()
        if _hf_secret_name:
            _gpu_secrets.append(_modal.Secret.from_name(_hf_secret_name))
        _gateway_secrets = []
        if _deploy_config.auth_mode == "lease" and os.environ.get("PI_MODAL_LEASE_SECRET"):
            # from_dict creates an ephemeral, app-scoped secret at deploy time;
            # only the CPU gateway receives the HMAC key. No workspace-wide
            # Modal proxy credential is required by the Pi worker.
            _lease_secret = _modal.Secret.from_dict(
                {"PI_MODAL_LEASE_SECRET": os.environ["PI_MODAL_LEASE_SECRET"]}
            )
            _gateway_secrets.append(_lease_secret)
        _runtime_env = {
            "PI_MODAL_GPU": _deploy_config.gpu,
            "PI_MODAL_APP_NAME": _deploy_config.app_name,
            "PI_MODAL_BASE_MODEL": _deploy_config.base_model,
            "PI_MODAL_BASE_REVISION": _deploy_config.base_revision,
            "PI_MODAL_BASELINE_ADAPTER_REPO": _deploy_config.baseline_adapter_repo,
            "PI_MODAL_BASELINE_REVISION": _deploy_config.baseline_revision,
            "PI_MODAL_BUDGET_USD": str(_deploy_config.max_budget_usd),
            "PI_MODAL_RUN_DEADLINE_UTC": _deploy_config.run_deadline_utc,
            "PI_MODAL_AUTH_MODE": _deploy_config.auth_mode,
            "PI_MODAL_MAX_MODEL_LEN": str(_deploy_config.max_model_len),
            "PI_MODAL_MAX_NUM_SEQS": str(_deploy_config.max_num_seqs),
            "PI_MODAL_ENFORCE_EAGER": "1" if _deploy_config.enforce_eager else "0",
            "PI_MODAL_CACHE_VOLUME": _deploy_config.model_cache_volume_name,
            "PI_MODAL_CANDIDATE_VOLUME": _deploy_config.candidate_volume_name,
            "HF_HOME": "/root/.cache/huggingface",
        }
        if _deploy_config.sampling_temperature is not None:
            _runtime_env["PI_MODAL_SAMPLING_TEMPERATURE"] = str(_deploy_config.sampling_temperature)
        if _deploy_config.strict_resource_caps:
            _runtime_env["PI_MODAL_STRICT_RESOURCE_CAPS"] = "1"
        if _deploy_config.candidate_adapter_path:
            _runtime_env["PI_MODAL_CANDIDATE_ADAPTER_PATH"] = _deploy_config.candidate_adapter_path
            _runtime_env["PI_MODAL_CANDIDATE_ADAPTER_SHA256"] = _deploy_config.candidate_adapter_sha256
        if _deploy_config.candidate_adapter_repo and _deploy_config.candidate_revision:
            _runtime_env["PI_MODAL_CANDIDATE_ADAPTER_REPO"] = _deploy_config.candidate_adapter_repo
            _runtime_env["PI_MODAL_CANDIDATE_REVISION"] = _deploy_config.candidate_revision

        @app.cls(
            image=_gpu_image,
            env=_runtime_env,
            cpu=(GPU_CPU_CORES, GPU_CPU_CORES) if _deploy_config.strict_resource_caps else GPU_CPU_CORES,
            memory=(int(GPU_MEMORY_GIB * 1024), int(GPU_MEMORY_GIB * 1024)) if _deploy_config.strict_resource_caps else int(GPU_MEMORY_GIB * 1024),
            gpu=_deploy_config.gpu,
            min_containers=0,
            max_containers=1,
            buffer_containers=0,
            scaledown_window=_deploy_config.scaledown_window_seconds,
            startup_timeout=20 * 60,
            timeout=24 * 60 * 60,
            volumes=_gpu_volumes,
            secrets=_gpu_secrets,
        )
        @_modal.concurrent(
            max_inputs=_deploy_config.max_num_seqs,
            target_inputs=_deploy_config.max_num_seqs,
        )
        class GPUInference:
            """One frozen GPU resident; only the CPU lease gateway is public."""

            @_modal.enter()
            def start(self):
                self._deadline_stop, self._deadline_thread = _start_deadline_monitor(
                    _deploy_config.run_deadline_utc
                )
                if _seconds_until_deadline(_deploy_config) <= 0:
                    os._exit(0)
                from huggingface_hub import snapshot_download

                self._base_path = snapshot_download(
                    repo_id=_deploy_config.base_model,
                    revision=_deploy_config.base_revision,
                    cache_dir="/root/.cache/huggingface/hub",
                    local_files_only=True,
                )
                self._baseline_path = snapshot_download(
                    repo_id=_deploy_config.baseline_adapter_repo,
                    revision=_deploy_config.baseline_revision,
                    cache_dir="/root/.cache/huggingface/hub",
                    local_files_only=True,
                )
                self._candidate_path = None
                if _deploy_config.candidate_adapter_repo and _deploy_config.candidate_revision:
                    self._candidate_path = snapshot_download(
                        repo_id=_deploy_config.candidate_adapter_repo,
                        revision=_deploy_config.candidate_revision,
                        cache_dir="/root/.cache/huggingface/hub",
                        local_files_only=False,
                    )
                elif _deploy_config.candidate_adapter_path:
                    from pathlib import Path
                    from pi_modal.artifacts import checkpoint_sha256

                    root = Path("/root/pi-adapter-checkpoints")
                    self._candidate_path = str(root / _deploy_config.candidate_adapter_path)
                    if checkpoint_sha256(Path(self._candidate_path)) != _deploy_config.candidate_adapter_sha256:
                        raise RuntimeError("candidate checkpoint digest does not match frozen deployment config")
                _model_cache.commit()
                command = _deploy_config.vllm_command(
                    self._baseline_path,
                    self._candidate_path,
                    self._base_path,
                )
                self._vllm = subprocess.Popen(
                    command,
                    start_new_session=True,
                    env=_vllm_child_env(),
                )
                import urllib.request

                ready_by = time.monotonic() + min(20 * 60, _seconds_until_deadline(_deploy_config))
                while time.monotonic() < ready_by:
                    if self._vllm.poll() is not None:
                        raise RuntimeError("vLLM exited before readiness")
                    try:
                        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2):
                            return
                    except Exception:
                        time.sleep(2)
                raise TimeoutError("vLLM did not become ready before the startup deadline")

            @_modal.exit()
            def stop(self):
                if hasattr(self, "_deadline_stop"):
                    self._deadline_stop.set()
                if hasattr(self, "_vllm"):
                    _stop_process(self._vllm)

            @_modal.method(is_generator=True)
            async def completions(self, payload: dict[str, Any]):
                import httpx

                async with httpx.AsyncClient(timeout=None) as client:
                    request = client.build_request(
                        "POST",
                        "http://127.0.0.1:8000/v1/chat/completions",
                        headers={
                            "Accept": "text/event-stream",
                            "Content-Type": "application/json",
                            "Authorization": "Bearer modal-private-upstream",
                        },
                        json=payload,
                    )
                    response = await client.send(request, stream=True, follow_redirects=False)
                    try:
                        headers = {"content-type": response.headers.get("content-type", "application/json")}
                        yield {"_pi_modal_meta": True, "status": response.status_code, "headers": headers}
                        if 200 <= response.status_code < 300:
                            async for chunk in response.aiter_raw():
                                yield chunk
                        else:
                            remaining = 64_000
                            async for chunk in response.aiter_raw():
                                chunk = chunk[:remaining]
                                if chunk:
                                    yield chunk
                                    remaining -= len(chunk)
                                if remaining <= 0:
                                    break
                    finally:
                        await response.aclose()

        @app.function(
            name="inference",
            image=_gateway_image,
            env=_runtime_env,
            cpu=(GATEWAY_CPU_CORES, GATEWAY_CPU_CORES) if _deploy_config.strict_resource_caps else GATEWAY_CPU_CORES,
            memory=(int(GATEWAY_MEMORY_GIB * 1024), int(GATEWAY_MEMORY_GIB * 1024)) if _deploy_config.strict_resource_caps else int(GATEWAY_MEMORY_GIB * 1024),
            min_containers=0,
            max_containers=1,
            buffer_containers=0,
            scaledown_window=_deploy_config.scaledown_window_seconds,
            timeout=30 * 60,
            secrets=_gateway_secrets,
        )
        @_modal.concurrent(
            max_inputs=_deploy_config.max_num_seqs,
            target_inputs=_deploy_config.max_num_seqs,
        )
        @_modal.asgi_app(requires_proxy_auth=_deploy_config.auth_mode == "proxy")
        def inference():
            return _make_lease_gateway(_deploy_config, gpu_runner=GPUInference())
