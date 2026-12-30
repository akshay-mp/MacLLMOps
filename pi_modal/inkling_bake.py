"""Phase 1 Modal pipeline: merge HF Inkling-2-Mini Pi LoRA & code-imatrix quantize.

Dry-run locally (no Modal GPU needed):
    python3 -m pi_modal.inkling_bake --checkpoint 200 --quant Q6_K

Dry-run via Modal CLI:
    modal run -m pi_modal.inkling_bake --checkpoint 200 --quant Q6_K --budget-usd 8.0

Execute on Modal (opt-in):
    modal run -m pi_modal.inkling_bake --checkpoint 200 --quant Q6_K --budget-usd 8.0 --no-dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError:  # pragma: no cover - local offline test environment
    modal = None


BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
ADAPTER_BUCKET_REPO = "harness-hub/community-adapters-checkpoints"
PI_RUN_PREFIX = "runs/Inkling-2-Mini-pi-474235-2cf45c0c"
SUPPORTED_CHECKPOINTS = (110, 200)
SUPPORTED_QUANTS = ("Q6_K", "Q8_0", "Q5_K_M", "IQ4_XS")
CACHE_VOLUME_NAME = "qwen-coding-eval-cache"
OUTPUT_VOLUME_NAME = "inkling-bake-artifacts"
A100_ALL_IN_USD_PER_HOUR = 3.40
MAX_BUDGET_USD = 20.0
DEFAULT_BUDGET_USD = 8.0
MAX_GPU_TIMEOUT_SECONDS = 5400

CACHE_MOUNT = "/root/.cache/huggingface"
OUTPUT_MOUNT = "/artifacts"


def _checkpoint_subpath(checkpoint: int, checkpoint_path: str = "") -> str:
    custom = checkpoint_path.strip().strip("/")
    if custom:
        return custom
    return f"{PI_RUN_PREFIX}/checkpoint-{checkpoint}"


def validate_bake_config(
    checkpoint: int = 200,
    quant: str = "Q6_K",
    budget_usd: float = DEFAULT_BUDGET_USD,
    checkpoint_path: str = "",
) -> dict[str, Any]:
    """Validate bake parameters and derive hard GPU time cap from budget."""
    custom_path = checkpoint_path.strip()
    if not custom_path and checkpoint not in SUPPORTED_CHECKPOINTS:
        supported = ", ".join(str(c) for c in SUPPORTED_CHECKPOINTS)
        raise ValueError(
            f"Unsupported checkpoint {checkpoint!r}; expected one of ({supported}) "
            "or pass a custom --checkpoint-path."
        )
    if quant not in SUPPORTED_QUANTS:
        supported = ", ".join(SUPPORTED_QUANTS)
        raise ValueError(f"Unsupported quant {quant!r}; expected one of ({supported}).")
    if budget_usd <= 0 or budget_usd > MAX_BUDGET_USD:
        raise ValueError(
            f"budget_usd must be in (0, {MAX_BUDGET_USD}]; got {budget_usd!r}."
        )

    usd_per_second = A100_ALL_IN_USD_PER_HOUR / 3600.0
    raw_seconds = int(budget_usd / usd_per_second)
    if raw_seconds < 60:
        raise ValueError(
            f"budget_usd={budget_usd} yields only {raw_seconds}s of A100 time (< 60s minimum)."
        )
    max_gpu_seconds = min(MAX_GPU_TIMEOUT_SECONDS, raw_seconds)
    subpath = _checkpoint_subpath(checkpoint, custom_path)
    tag = f"ckpt{checkpoint}" if not custom_path else Path(subpath).name
    output_filename = f"Inkling-2-Mini-pi-{tag}-{quant}.gguf"

    return {
        "base_model": BASE_MODEL,
        "adapter_bucket_repo": ADAPTER_BUCKET_REPO,
        "checkpoint": checkpoint,
        "checkpoint_subpath": subpath,
        "quant": quant,
        "budget_usd": round(float(budget_usd), 2),
        "a100_all_in_usd_per_hour": A100_ALL_IN_USD_PER_HOUR,
        "max_gpu_seconds": max_gpu_seconds,
        "cache_volume": CACHE_VOLUME_NAME,
        "output_volume": OUTPUT_VOLUME_NAME,
        "output_filename": output_filename,
    }


def build_coding_calibration_text() -> str:
    """Return a diverse coding + diff + tool-call corpus for llama-imatrix."""
    blocks = [
        '''### Python pagination & edge-case verification
from dataclasses import dataclass
from typing import Sequence, TypeVar

T = TypeVar("T")

@dataclass(frozen=True)
class Page:
    rows: list[object]
    total: int
    next_offset: int | None

def paginate_axes(items: Sequence[T], offset: int = 0, limit: int = 20) -> Page:
    if offset < 0 or limit < 0:
        raise ValueError("offset and limit must be non-negative")
    total = len(items)
    if limit == 0:
        next_offset = offset if offset < total else None
        return Page(rows=[], total=total, next_offset=next_offset)
    sliced = list(items[offset : offset + limit])
    next_offset = offset + len(sliced) if offset + len(sliced) < total else None
    return Page(rows=sliced, total=total, next_offset=next_offset)
''',
        '''### TypeScript LSP diagnostics & async retry helper
export interface ToolDiagnostic {
  file: string;
  line: number;
  severity: "error" | "warning";
  message: string;
}

export async function withExponentialBackoff<T>(
  fn: () => Promise<T>,
  maxAttempts = 3,
  baseDelayMs = 250,
): Promise<T> {
  let lastError: unknown;
  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    try {
      return await fn();
    } catch (err) {
      lastError = err;
      if (attempt + 1 < maxAttempts) {
        const delay = baseDelayMs * 2 ** attempt;
        await new Promise((resolve) => setTimeout(resolve, delay));
      }
    }
  }
  throw lastError;
}
''',
        '''### Go concurrent worker pool with context cancellation
package runner

import (
\t"context"
\t"sync"
)

func RunBounded(ctx context.Context, width int, jobs []func(context.Context) error) []error {
\tif width < 1 {
\t\twidth = 1
\t}
\terrs := make([]error, len(jobs))
\tsem := make(chan struct{}, width)
\tvar wg sync.WaitGroup
\tfor i, job := range jobs {
\t\twg.Add(1)
\t\tgo func(idx int, fn func(context.Context) error) {
\t\t\tdefer wg.Done()
\t\t\tselect {
\t\t\tcase sem <- struct{}{}:
\t\t\t\tdefer func() { <-sem }()
\t\t\t\terrs[idx] = fn(ctx)
\t\t\tcase <-ctx.Done():
\t\t\t\terrs[idx] = ctx.Err()
\t\t\t}
\t\t}(i, job)
\t}
\twg.Wait()
\treturn errs
}
''',
        '''### Git unified diff & regression fix
diff --git a/src/_pytest/logging.py b/src/_pytest/logging.py
index 4a912cd..98be104 100644
--- a/src/_pytest/logging.py
+++ b/src/_pytest/logging.py
@@ -412,7 +412,8 @@ class LogCaptureFixture:
     def clear(self) -> None:
-        self.handler.clear()
+        self._item.stash[caplog_records_key][self._when].clear()
+        self.handler.clear()
''',
        '''### Agent JSON tool-call and bash verification trace
<|tool_call|>{"name": "read", "arguments": {"path": "harness/scheduler.py", "offset": 120, "limit": 80}}<|/tool_call|>
<|tool_response|>{"ok": true, "lines": 80, "sha256": "e3b0c44298fc1c149afbf4c8996fb924"}<|/tool_response|>
<|tool_call|>{"name": "edit", "arguments": {"path": "harness/scheduler.py", "oldText": "if retries > 0:", "newText": "if retries >= 0:"}}<|/tool_call|>
<|tool_response|>{"ok": true, "updated_bytes": 1420}<|/tool_response|>
<|tool_call|>{"name": "bash", "arguments": {"command": "python3 -m unittest tests/test_scheduler.py -v"}}<|/tool_call|>
<|tool_response|>{"exit_code": 0, "stdout": "Ran 14 tests in 0.21s\\n\\nOK"}<|/tool_response|>
''',
        '''### Shell diagnostics & git status workflow
set -euo pipefail
git diff --stat
python3 -B -m pytest -q tests/
cargo test --workspace --locked
''',
    ]
    base_corpus = "\n".join(blocks)
    # Repeat with section headers so llama-imatrix has sufficient tokens across chunks.
    sections = [f"# Calibration Shard {i}\n{base_corpus}" for i in range(1, 13)]
    return "\n\n".join(sections)


def format_local_run_instructions(
    output_filename: str,
    volume_name: str = OUTPUT_VOLUME_NAME,
) -> dict[str, str]:
    """Return local download and MacBook M5 Pro 48GB llama-server commands."""
    local_dir = "./lab/inkling-2-mini/models/baked"
    local_gguf = f"{local_dir}/{output_filename}"
    download_cmd = (
        f"mkdir -p {local_dir} && "
        f"modal volume get {volume_name} {shlex.quote(output_filename)} {local_gguf}"
    )
    serve_cmd = (
        f"llama-server -m {local_gguf} "
        "--host 127.0.0.1 --port 8080 "
        "--ctx-size 65536 -ctk q8_0 -ctv q8_0 -ngl 99 "
        "--temp 0.8 --jinja"
    )
    return {
        "local_path": local_gguf,
        "download_command": download_cmd,
        "llama_server_command": serve_cmd,
    }


def format_execution_command(config: dict[str, Any]) -> str:
    """Format the exact opt-in Modal command to run the bake."""
    cmd = (
        "modal run -m pi_modal.inkling_bake "
        f"--checkpoint {config['checkpoint']} "
        f"--quant {config['quant']} "
        f"--budget-usd {config['budget_usd']}"
    )
    default_subpath = f"{PI_RUN_PREFIX}/checkpoint-{config['checkpoint']}"
    if config["checkpoint_subpath"] != default_subpath:
        cmd += f" --checkpoint-path {shlex.quote(config['checkpoint_subpath'])}"
    return cmd + " --no-dry-run"


if modal is not None:
    app = modal.App("pi-inkling-bake")
    cache_volume = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)
    output_volume = modal.Volume.from_name(OUTPUT_VOLUME_NAME, create_if_missing=True)

    cpu_image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("huggingface_hub==1.33.0", "hf-xet==1.8.0")
        .env({"HF_HOME": CACHE_MOUNT, "HF_HUB_DOWNLOAD_TIMEOUT": "120"})
        .add_local_python_source("pi_modal")
    )

    gpu_image = (
        modal.Image.from_registry(
            "nvidia/cuda:12.4.1-devel-ubuntu22.04",
            add_python="3.12",
        )
        .apt_install("git", "cmake", "build-essential", "ninja-build", "libcurl4-openssl-dev")
        .pip_install(
            "torch==2.6.0",
            "transformers>=4.49.0",
            "peft>=0.14.0",
            "accelerate>=1.3.0",
            "safetensors>=0.5.0",
            "sentencepiece>=0.2.0",
            "huggingface_hub==1.33.0",
            "hf-xet==1.8.0",
            "gguf>=0.14.0",
        )
        .run_commands(
            "git clone --depth 1 https://github.com/ggml-org/llama.cpp /opt/llama.cpp",
            "ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1",
            (
                "cmake -B /opt/llama.cpp/build -S /opt/llama.cpp -G Ninja "
                "-DGGML_CUDA=ON -DLLAMA_CURL=OFF -DCMAKE_CUDA_ARCHITECTURES=80 "
                "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/usr/local/cuda/lib64/stubs"
            ),
            "cmake --build /opt/llama.cpp/build --target llama-imatrix llama-quantize -j 8",
        )
        .env({"HF_HOME": CACHE_MOUNT, "HF_HUB_DOWNLOAD_TIMEOUT": "120"})
        .add_local_python_source("pi_modal")
    )

    @app.function(
        image=cpu_image,
        volumes={CACHE_MOUNT: cache_volume},
        cpu=4,
        memory=16384,
        timeout=1800,
        retries=0,
        max_containers=1,
    )
    def download_assets(checkpoint_subpath: str) -> dict[str, Any]:
        """Download base Inkling-2-Mini and target PEFT checkpoint into cache volume."""
        from huggingface_hub import snapshot_download, sync_bucket

        started = time.monotonic()
        base_dir = Path(snapshot_download(BASE_MODEL, max_workers=6))
        resolved_adapter = (
            Path(CACHE_MOUNT) / "buckets" / ADAPTER_BUCKET_REPO / checkpoint_subpath
        )
        resolved_adapter.mkdir(parents=True, exist_ok=True)
        sync_bucket(
            f"hf://buckets/{ADAPTER_BUCKET_REPO}/{checkpoint_subpath}",
            str(resolved_adapter),
        )
        if not (resolved_adapter / "adapter_config.json").is_file():
            found = sorted(p.name for p in resolved_adapter.rglob("*"))[:20]
            raise RuntimeError(
                f"Adapter config not found at {resolved_adapter} in {ADAPTER_BUCKET_REPO}; "
                f"found={found}"
            )
        cache_volume.commit()
        return {
            "base_dir": str(base_dir),
            "adapter_dir": str(resolved_adapter),
            "elapsed_seconds": round(time.monotonic() - started, 2),
        }

    @app.function(
        image=gpu_image,
        volumes={CACHE_MOUNT: cache_volume, OUTPUT_MOUNT: output_volume},
        gpu="A100-80GB",
        cpu=8,
        memory=131072,
        timeout=MAX_GPU_TIMEOUT_SECONDS,
        retries=0,
        max_containers=1,
    )
    def merge_and_quantize(
        config: dict[str, Any],
        asset_receipt: dict[str, Any],
        calibration_text: str,
    ) -> dict[str, Any]:
        """Merge PEFT LoRA into bf16 base, compute coding imatrix, and quantize GGUF."""
        import gc
        import shutil
        import torch
        from peft import PeftModel
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoTokenizer,
        )

        started = time.monotonic()
        deadline = started + int(config["max_gpu_seconds"])
        work_dir = Path("/tmp/inkling-bake-work")
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

        merged_hf_dir = work_dir / "merged-hf"
        f16_gguf = work_dir / "merged-f16.gguf"
        calib_path = work_dir / "calibration.txt"
        imatrix_path = work_dir / "imatrix.dat"
        out_path = Path(OUTPUT_MOUNT) / config["output_filename"]

        try:
            base_model = AutoModelForImageTextToText.from_pretrained(
                asset_receipt["base_dir"],
                dtype=torch.bfloat16,
                device_map="cpu",
                trust_remote_code=True,
            )
        except ValueError:
            base_model = AutoModelForCausalLM.from_pretrained(
                asset_receipt["base_dir"],
                dtype=torch.bfloat16,
                device_map="cpu",
                trust_remote_code=True,
            )
        tokenizer = AutoTokenizer.from_pretrained(
            asset_receipt["base_dir"],
            trust_remote_code=True,
        )
        peft_model = PeftModel.from_pretrained(base_model, asset_receipt["adapter_dir"])
        merged = peft_model.merge_and_unload()
        merged.save_pretrained(merged_hf_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_hf_dir)
        del merged, peft_model, base_model
        gc.collect()
        torch.cuda.empty_cache()

        if time.monotonic() >= deadline:
            raise TimeoutError("Bake exceeded budget-derived GPU deadline after merge.")

        subprocess.run(
            [
                "python3",
                "/opt/llama.cpp/convert_hf_to_gguf.py",
                str(merged_hf_dir),
                "--outtype",
                "f16",
                "--outfile",
                str(f16_gguf),
            ],
            check=True,
        )
        shutil.rmtree(merged_hf_dir, ignore_errors=True)

        calib_path.write_text(calibration_text, encoding="utf-8")
        subprocess.run(
            [
                "/opt/llama.cpp/build/bin/llama-imatrix",
                "-m",
                str(f16_gguf),
                "-f",
                str(calib_path),
                "-o",
                str(imatrix_path),
                "-ngl",
                "99",
                "--chunks",
                "100",
            ],
            check=True,
        )

        if time.monotonic() >= deadline:
            raise TimeoutError("Bake exceeded budget-derived GPU deadline after imatrix.")

        subprocess.run(
            [
                "/opt/llama.cpp/build/bin/llama-quantize",
                "--imatrix",
                str(imatrix_path),
                str(f16_gguf),
                str(out_path),
                config["quant"],
            ],
            check=True,
        )

        # Remove temporary f16 intermediate before committing volume.
        if f16_gguf.exists():
            f16_gguf.unlink()

        sha256 = hashlib.sha256()
        with out_path.open("rb") as handle:
            while chunk := handle.read(8 * 1024 * 1024):
                sha256.update(chunk)

        elapsed = round(time.monotonic() - started, 2)
        receipt = {
            "config": config,
            "asset_receipt": asset_receipt,
            "output_path": str(out_path),
            "output_bytes": out_path.stat().st_size,
            "output_sha256": sha256.hexdigest(),
            "calibration_sha256": hashlib.sha256(calibration_text.encode("utf-8")).hexdigest(),
            "elapsed_seconds": elapsed,
            "estimated_usd": round(elapsed * (A100_ALL_IN_USD_PER_HOUR / 3600.0), 4),
            "local_instructions": format_local_run_instructions(config["output_filename"]),
        }
        manifest_path = Path(OUTPUT_MOUNT) / f"{config['output_filename']}.manifest.json"
        manifest_path.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
        output_volume.commit()
        return receipt

    @app.local_entrypoint()
    def main(
        checkpoint: int = 200,
        quant: str = "Q6_K",
        budget_usd: float = DEFAULT_BUDGET_USD,
        dry_run: bool = True,
        checkpoint_path: str = "",
        calibration_file: str = "",
    ) -> None:
        config = validate_bake_config(
            checkpoint=checkpoint,
            quant=quant,
            budget_usd=budget_usd,
            checkpoint_path=checkpoint_path,
        )
        calibration_text = (
            Path(calibration_file).read_text(encoding="utf-8")
            if calibration_file
            else build_coding_calibration_text()
        )
        plan = {
            "dry_run": dry_run,
            "config": config,
            "calibration_chars": len(calibration_text),
            "local_instructions": format_local_run_instructions(config["output_filename"]),
            "execute_command": format_execution_command(config),
        }
        if dry_run:
            print(json.dumps(plan, indent=2, sort_keys=True))
            return

        asset_receipt = download_assets.remote(config["checkpoint_subpath"])
        receipt = merge_and_quantize.remote(config, asset_receipt, calibration_text)
        print(json.dumps(receipt, indent=2, sort_keys=True))
else:
    app = None


def _cli_dry_run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Phase 1 Inkling-2-Mini bake plan.")
    parser.add_argument("--checkpoint", type=int, default=200)
    parser.add_argument("--quant", default="Q6_K")
    parser.add_argument("--budget-usd", type=float, default=DEFAULT_BUDGET_USD)
    parser.add_argument("--checkpoint-path", default="")
    args = parser.parse_args(argv)
    config = validate_bake_config(
        checkpoint=args.checkpoint,
        quant=args.quant,
        budget_usd=args.budget_usd,
        checkpoint_path=args.checkpoint_path,
    )
    payload = {
        "dry_run": True,
        "config": config,
        "calibration_chars": len(build_coding_calibration_text()),
        "local_instructions": format_local_run_instructions(config["output_filename"]),
        "execute_command": format_execution_command(config),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_dry_run())
