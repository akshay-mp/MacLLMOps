"""Bounded live check of the pinned model, LoRA, and exact vLLM token capture."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import modal

from .cloud_assets import CACHE_MOUNT, CACHE_VOLUME_NAME
from .training import BASE_MODEL, BASE_MODEL_REVISION, RELEASED_ADAPTER, RELEASED_ADAPTER_REVISION


app = modal.App("pi-adapter-a100-boot-check")
image = (
    modal.Image.from_registry("debian:bookworm-slim", add_python="3.11")
    .pip_install("vllm==0.33.0", "fastapi[standard]==0.135.2", "httpx==0.28.1")
    .apt_install("build-essential")
    .add_local_python_source("pi_modal")
)
cache = modal.Volume.from_name(CACHE_VOLUME_NAME)
URL = "http://127.0.0.1:8000"


@app.function(image=image, gpu="A100-80GB", cpu=4, memory=16_384,
              volumes={CACHE_MOUNT: cache}, timeout=1_200, retries=0, max_containers=1)
def probe_gpu() -> dict:
    from huggingface_hub import snapshot_download

    started = time.monotonic()
    base = snapshot_download(BASE_MODEL, revision=BASE_MODEL_REVISION, local_files_only=True)
    adapter = snapshot_download(RELEASED_ADAPTER, revision=RELEASED_ADAPTER_REVISION, local_files_only=True)
    device = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                      "--format=csv,noheader,nounits"], text=True).strip()
    command = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--host", "127.0.0.1", "--port", "8000",
        "--model", str(Path(base)), "--served-model-name", BASE_MODEL, "--language-model-only",
        "--dtype", "bfloat16", "--max-model-len", "16384", "--max-num-seqs", "4",
        "--gpu-memory-utilization", "0.88", "--enable-lora", "--max-lora-rank", "32",
        "--lora-modules", f"pi={adapter}", "--enable-prefix-caching", "--mamba-cache-mode", "align",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3",
        "--default-chat-template-kwargs", '{"enable_thinking":false}',
        "--logprobs-mode", "processed_logprobs", "--return-tokens-as-token-ids",
    ]
    print(f"Starting cached {BASE_MODEL} + frozen Pi LoRA on {device}", flush=True)
    child = subprocess.Popen(command, env={**os.environ, "HF_HOME": CACHE_MOUNT, "HF_HUB_OFFLINE": "1"})
    try:
        wait_until = time.monotonic() + 960
        while time.monotonic() < wait_until:
            if child.poll() is not None:
                raise RuntimeError(f"vLLM exited during model startup with status {child.returncode}.")
            try:
                with urlopen(f"{URL}/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except URLError:
                pass
            time.sleep(2)
        else:
            raise TimeoutError("The A100 model did not become ready within the bounded startup window.")
        ready = time.monotonic()
        payload = {
            "model": "pi", "messages": [{"role": "user", "content": "Reply with exactly READY."}],
            "max_tokens": 16, "temperature": 0.8, "logprobs": True, "top_logprobs": 0,
            "return_token_ids": True, "return_tokens_as_token_ids": True,
        }
        request = Request(f"{URL}/v1/chat/completions", data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
        choice = result["choices"][0]
        logprobs = (choice.get("logprobs") or {}).get("content") or []
        return {"provider": "vllm==0.33.0", "device": device, "model": BASE_MODEL, "adapter": RELEASED_ADAPTER,
                "base_revision": BASE_MODEL_REVISION, "adapter_revision": RELEASED_ADAPTER_REVISION,
                "tokens": result.get("usage"), "has_engine_prompt_ids": bool(result.get("prompt_token_ids")),
                "has_engine_completion_ids": bool(choice.get("token_ids")), "logprob_count": len(logprobs),
                "model_boot_seconds": round(ready - started, 2),
                "request_seconds": round(time.monotonic() - ready, 3), "model_reply": choice["message"]["content"]}
    finally:
        child.terminate()
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)


@app.local_entrypoint()
def check() -> None:
    print(json.dumps(probe_gpu.remote(), sort_keys=True))
