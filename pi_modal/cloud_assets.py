"""Cache the exact public base and released adapter before allocating a GPU."""

import hashlib
import json
from pathlib import Path
from time import monotonic

import modal

from .training import BASE_MODEL, BASE_MODEL_REVISION, RELEASED_ADAPTER, RELEASED_ADAPTER_REVISION


CACHE_VOLUME_NAME = "qwen-coding-eval-cache"
CACHE_MOUNT = "/root/.cache/huggingface"
ADAPTER_PATTERNS = ("adapter_config.json", "adapter_model.safetensors")

app = modal.App("pi-adapter-cache-preflight")
cache = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=False)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub==1.33.0", "hf-xet==1.8.0")
    .env({"HF_HOME": CACHE_MOUNT, "HF_HUB_DOWNLOAD_TIMEOUT": "120", "HF_XET_CHUNK_CACHE_SIZE_BYTES": "0"})
    .add_local_python_source("pi_modal")
)


def _base_receipt(folder: Path) -> dict:
    weight_index = folder / "model.safetensors.index.json"
    required = [folder / "config.json", folder / "tokenizer_config.json"]
    if weight_index.is_file():
        weights = sorted(set(json.loads(weight_index.read_text(encoding="utf-8"))["weight_map"].values()))
        required.extend(folder / filename for filename in weights)
    else:
        weights = ["model.safetensors"]
        required.append(folder / weights[0])
    if not weights or any(not path.is_file() or path.stat().st_size == 0 for path in required):
        raise RuntimeError("The exact cached base snapshot is incomplete.")
    return {"revision": folder.name, "weight_shards": len(weights),
            "weight_bytes": sum((folder / filename).stat().st_size for filename in weights)}


@app.function(image=image, volumes={CACHE_MOUNT: cache}, cpu=4, memory=8192,
              timeout=1500, retries=0, max_containers=1)
def warm_cache() -> dict:
    from huggingface_hub import snapshot_download

    started = monotonic()
    # Hub 2.x considers an offline snapshot incomplete if its metadata refers
    # to omitted files, even when all files needed to load the model exist.
    base = Path(snapshot_download(BASE_MODEL, revision=BASE_MODEL_REVISION, max_workers=6))
    adapter = Path(snapshot_download(RELEASED_ADAPTER, revision=RELEASED_ADAPTER_REVISION, max_workers=2))
    baseline_files = [adapter / filename for filename in ADAPTER_PATTERNS]
    if base.name != BASE_MODEL_REVISION or adapter.name != RELEASED_ADAPTER_REVISION:
        raise RuntimeError("The Hub returned an unexpected model revision.")
    if any(not path.is_file() or path.stat().st_size == 0 for path in baseline_files):
        raise RuntimeError("The released adapter snapshot is incomplete.")
    result = {
        "base": _base_receipt(base),
        "released_adapter": {"revision": adapter.name, "weight_bytes": baseline_files[1].stat().st_size,
                             "config_sha256": hashlib.sha256(baseline_files[0].read_bytes()).hexdigest()},
        "volume": CACHE_VOLUME_NAME,
    }
    cache.commit()
    result["elapsed_seconds"] = round(monotonic() - started, 2)
    return result


@app.function(image=image, volumes={CACHE_MOUNT: cache}, cpu=2, memory=4096,
              timeout=300, retries=0, max_containers=1)
def warm_training_kernel() -> dict:
    from huggingface_hub import snapshot_download

    kernel = "kernels-community/flash-attn4"
    snapshot = Path(snapshot_download(kernel, repo_type="kernel", revision="v1", max_workers=4))
    build = snapshot / "build" / "torch-cuda"
    if not build.is_dir() or not any(build.rglob("*.py")):
        raise RuntimeError("The official FlashAttention kernel snapshot is incomplete.")
    cache.commit()
    return {"kernel_repo": kernel, "version_branch": "v1", "commit": snapshot.name,
            "build_variant": build.name, "volume": CACHE_VOLUME_NAME}


@app.local_entrypoint()
def prepare() -> None:
    print(json.dumps(warm_cache.remote(), sort_keys=True))


@app.local_entrypoint()
def prepare_training_kernel() -> None:
    print(json.dumps(warm_training_kernel.remote(), sort_keys=True))
