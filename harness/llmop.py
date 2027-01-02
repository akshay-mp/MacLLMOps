"""MacLLMOp backend: Apple Silicon telemetry, local/HF model discovery,
optimization pipeline receipts, live probe benchmarking, and token/cost analytics.

Pure standard library (zero external dependencies). Reads real data from:
  - OjasRun loopback API (http://127.0.0.1:8765) when running
  - ~/.ojasrun/traces.db (read-only sqlite) for real token/latency/cache telemetry
  - ~/.cache/huggingface/hub and ~/Personal/inference for local models
  - <workspace>/.state/live/runs/*/result.json for harness session usage
  - <state>/llmop/state.json and <state>/llmop/optimizations/*.json (0o600)

Never fabricates metrics: unmeasured values remain None, reference cloud cost
equivalents are explicitly labeled with transparent per-1M rates, and synthetic
test traces (`resolved_model LIKE 'test-%'`) are excluded by default.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sqlite3
import statistics
import subprocess
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4

from .security import (
    AuditLogger,
    ensure_private_dir,
    path_lock,
    redact_secrets,
    validate_loopback_url,
    validate_workspace_path,
    write_private_json,
)

OJASRUN_BASE = "http://127.0.0.1:8765"
OJASRUN_CONTROL_TOKEN_PATH = Path.home() / ".ojasrun" / "control-token"
RATE_CARD_DATE = "2026-12"
USAGE_LOOKBACK_DAYS = 90
USAGE_MAX_ROWS = 20_000
OJASRUN_BENCHMARK_MODEL = "Muse-Glimmer-1.5-30B-OpenFrontier-MLX-4bit"
OJASRUN_DB = Path.home() / ".ojasrun/traces.db"
HF_HUB_CACHE = Path.home() / ".cache/huggingface/hub"
DEFAULT_INFERENCE_ROOT = Path.home() / "Personal/inference"
HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")

CLOUD_COST_TIERS: tuple[dict[str, Any], ...] = (
    {
        "id": "claude_sonnet",
        "name": "Claude Sonnet",
        "input_per_1m_usd": 3.00,
        "output_per_1m_usd": 15.00,
    },
    {
        "id": "gpt4o_frontier",
        "name": "GPT-4o",
        "input_per_1m_usd": 2.50,
        "output_per_1m_usd": 10.00,
    },
    {
        "id": "claude_opus",
        "name": "Claude Opus",
        "input_per_1m_usd": 15.00,
        "output_per_1m_usd": 75.00,
    },
    {
        "id": "budget_api",
        "name": "Budget API",
        "input_per_1m_usd": 0.50,
        "output_per_1m_usd": 1.50,
    },
)

VERIFIED_M5_PRO_BEFORE_AFTER: tuple[dict[str, Any], ...] = (
    {
        "id": "concurrency_409",
        "metric": "Concurrent OpenBot + compaction",
        "before": "HTTP 409 busy crashes",
        "after": "0 busy errors (N=2 / N=3)",
        "gain": "No 409 lockouts",
        "tone": "verified",
        "source": "Measured live on M5 Pro · Muse Glimmer 1.5 + OjasRun",
    },
    {
        "id": "helper_finish_check",
        "metric": "OpenBot finish-check (~1.9K tok)",
        "before": "5.36 s (empty JSON)",
        "after": "1.09 s (79.6 tok/s)",
        "gain": "4.91× faster",
        "tone": "verified",
        "source": "Measured live · LFM3-1.7B :18173 (--reasoning off)",
    },
    {
        "id": "helper_followup",
        "metric": "OpenBot follow-up suggestions",
        "before": "4.88 s (truncated)",
        "after": "1.29 s (93.0 tok/s)",
        "gain": "3.78× faster",
        "tone": "verified",
        "source": "Measured live · LFM3-1.7B :18173",
    },
    {
        "id": "kvzip_ttft",
        "metric": "Long-session prefill (Auto-KVzip)",
        "before": "34.58 s TTFT (23.1K tok)",
        "after": "17.79 s TTFT (11.2K tok)",
        "gain": "1.94× faster TTFT",
        "tone": "verified",
        "source": "Measured live · -51.4% prompt tokens, 4/4 recall",
    },
    {
        "id": "context_window",
        "metric": "Hybrid context ceiling",
        "before": "65,536 tok",
        "after": "131,072 tok",
        "gain": "2× session length",
        "tone": "accent",
        "source": "oMLX Muse Glimmer 1.5 model_settings.json",
    },
    {
        "id": "wired_limit",
        "metric": "Metal GPU wired limit",
        "before": "0 (macOS ~32 GB default)",
        "after": "42,000 MB",
        "gain": "+10 GB headroom",
        "tone": "verified",
        "source": "sysctl iogpu.wired_limit_mb · swap +0.00 MB Δ",
    },
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_json(path: Path) -> Any | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _loopback_get_json(url: str, timeout: float = 1.2) -> tuple[int | None, Any, str | None]:
    safe = validate_loopback_url(url)
    req = Request(safe, method="GET")
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw), None
    except HTTPError as exc:
        return exc.code, None, f"HTTP {exc.code}"
    except (URLError, OSError, TimeoutError, ValueError) as exc:
        return None, None, redact_secrets(str(exc)[:180])


def _sysctl_value(key: str) -> str | None:
    for exe in ("/usr/sbin/sysctl", "sysctl"):
        found = shutil.which(exe) if exe == "sysctl" else (exe if Path(exe).is_file() else None)
        if not found:
            continue
        try:
            proc = subprocess.run(
                [found, "-n", key],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def _ojasrun_control_headers(
    ojasrun_base: str,
    token_path: Path | None = None,
) -> dict[str, str]:
    """Build headers for mutating OjasRun control requests (Origin + 0600 Bearer token)."""
    headers = {"Origin": ojasrun_base}
    path = token_path if token_path is not None else OJASRUN_CONTROL_TOKEN_PATH
    try:
        token = path.read_text(encoding="utf-8").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
    except OSError:
        # Older OjasRun installs without a control-token file degrade gracefully.
        pass
    return headers


def _extract_bearer_secret(headers: dict[str, str] | None) -> tuple[str, ...]:
    if not headers:
        return ()
    for k, v in headers.items():
        if k.lower() == "authorization" and isinstance(v, str):
            parts = v.strip().split(" ", 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                return (parts[1].strip(),)
    return ()


def _loopback_post_json(
    url: str,
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 3.0,
) -> tuple[int | None, Any, str | None]:
    safe = validate_loopback_url(url)
    data = json.dumps(body).encode("utf-8")
    merged = {"Content-Type": "application/json", **(headers or {})}
    extra_secrets = _extract_bearer_secret(headers)
    req = Request(safe, data=data, headers=merged, method="POST")
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw), None
            except ValueError:
                return resp.status, raw, None
    except HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return exc.code, None, redact_secrets(raw[:200] or f"HTTP {exc.code}", extra_secrets)
    except (URLError, OSError, TimeoutError, ValueError) as exc:
        return None, None, redact_secrets(str(exc)[:180], extra_secrets)


def collect_hardware_and_runtime(ojasrun_base: str = OJASRUN_BASE) -> dict[str, Any]:
    """Read live Apple Silicon hardware & OjasRun optimization telemetry."""
    safe_base = validate_loopback_url(ojasrun_base)
    code, status_data, err = _loopback_get_json(f"{safe_base}/api/status", timeout=1.2)
    ojasrun_online = code == 200 and isinstance(status_data, dict)
    hw = status_data.get("hardware", {}) if ojasrun_online else {}

    if not hw:
        mem_bytes = _sysctl_value("hw.memsize")
        total_ram = round(int(mem_bytes) / (1024**3), 1) if mem_bytes and mem_bytes.isdigit() else None
        wired_raw = _sysctl_value("iogpu.wired_limit_mb")
        wired_mb = int(wired_raw) if wired_raw and wired_raw.lstrip("-").isdigit() else None
        recommended_mb = int(total_ram * 1024 * 0.85) if total_ram else None
        swap_raw = _sysctl_value("vm.swapusage") or ""
        swap_match = re.search(r"used\s*=\s*([0-9.]+)M", swap_raw)
        swap_mb = float(swap_match.group(1)) if swap_match else None
        hw = {
            "chip_name": _sysctl_value("machdep.cpu.brand_string") or "Apple Silicon",
            "hw_model": _sysctl_value("hw.model"),
            "machine": "arm64",
            "total_ram_gb": total_ram,
            "wired_limit_mb": wired_mb,
            "wired_limit_recommended_mb": recommended_mb,
            "wired_limit_ok": (
                wired_mb is not None and recommended_mb is not None and wired_mb >= recommended_mb * 0.9
            )
            if wired_mb is not None and wired_mb > 0
            else False,
            "swap_used_mb": swap_mb,
            "reclaimable_ram_gb": None,
            "est_bandwidth_gbps": None,
            "cpu_cores": None,
            "gpu_cores": None,
        }

    backends = status_data.get("backends", []) if ojasrun_online else []
    lanes = status_data.get("lanes") if ojasrun_online and isinstance(status_data.get("lanes"), dict) else None
    kv_zip = status_data.get("kv_zip") if ojasrun_online and isinstance(status_data.get("kv_zip"), dict) else None
    kv_cache = status_data.get("kv_cache") if ojasrun_online and isinstance(status_data.get("kv_cache"), dict) else None
    runtime_cfg = status_data.get("runtime") if ojasrun_online and isinstance(status_data.get("runtime"), dict) else None

    return {
        "ojasrun_online": ojasrun_online,
        "ojasrun_url": safe_base,
        "ojasrun_error": None if ojasrun_online else err,
        "hardware": {
            "chip_name": hw.get("chip_name") or "Apple Silicon",
            "hw_model": hw.get("hw_model"),
            "os_version": hw.get("os_version"),
            "total_ram_gb": hw.get("total_ram_gb"),
            "wired_limit_mb": hw.get("wired_limit_mb"),
            "wired_limit_recommended_mb": hw.get("wired_limit_recommended_mb"),
            "wired_limit_ok": hw.get("wired_limit_ok"),
            "swap_used_mb": hw.get("swap_used_mb"),
            "reclaimable_ram_gb": hw.get("reclaimable_ram_gb"),
            "est_bandwidth_gbps": hw.get("est_bandwidth_gbps"),
            "cpu_cores": hw.get("cpu_cores"),
            "gpu_cores": hw.get("gpu_cores"),
        },
        "backends": [
            {
                "name": str(b.get("name", "Backend")),
                "kind": str(b.get("kind", "openai_compat")),
                "base_url": str(b.get("base_url", "")),
                "reachable": bool(b.get("reachable")),
                "models": [str(m) for m in (b.get("models") or [])],
            }
            for b in backends
            if isinstance(b, dict)
        ],
        "lanes": lanes,
        "kv_zip": kv_zip,
        "kv_cache": kv_cache,
        "runtime": runtime_cfg,
    }


ATOMIC_CHAT_MODELS_ROOT = Path.home() / "Library/Application Support/Atomic Chat/data/llamacpp/models"

GGUF_NAME_RE = re.compile(r"gguf|iq[1-4]|q[2-8]_k|q8_0", re.IGNORECASE)

# Ordered longest/most-specific first so e.g. IQ2_XXS wins over IQ2_XS and IQ2_S.
_QUANT_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"iq1_s", "IQ1_S"),
    (r"iq1_m", "IQ1_M"),
    (r"iq2_xxs", "IQ2_XXS"),
    (r"iq2_xs", "IQ2_XS"),
    (r"iq2_s", "IQ2_S"),
    (r"iq2_m", "IQ2_M"),
    (r"iq3_xxs", "IQ3_XXS"),
    (r"iq3_xs", "IQ3_XS"),
    (r"iq3_s", "IQ3_S"),
    (r"iq3_m", "IQ3_M"),
    (r"iq4_nl", "IQ4_NL"),
    (r"iq4_xs", "IQ4_XS"),
    (r"q2_k", "Q2_K"),
    (r"q3_k_s", "Q3_K_S"),
    (r"q3_k_m", "Q3_K_M"),
    (r"q3_k_l", "Q3_K_L"),
    (r"q4_k_s", "Q4_K_S"),
    (r"q4_k_m", "Q4_K_M"),
    (r"q5_k_s", "Q5_K_S"),
    (r"q5_k_m", "Q5_K_M"),
    (r"q6_k", "Q6_K"),
    (r"q8_0", "Q8_0"),
    (r"oq4e", "oQ4e"),
    (r"4[-_]?bit", "4-bit"),
    (r"8[-_]?bit", "8-bit"),
    (r"fp16|bf16", "FP16"),
)


def _dir_has_gguf(path: str | Path) -> bool:
    """True when `path` is a directory containing at least one *.gguf file."""
    try:
        directory = Path(path)
        return directory.is_dir() and any(directory.glob("*.gguf"))
    except OSError:
        return False


def _dir_has_dflash2(path: str | Path) -> bool:
    """True when `path` contains a nested `dflash2/` drafter (weights + config)."""
    try:
        drafter = Path(path) / "dflash2"
        return (drafter / "model.safetensors").is_file() and (drafter / "config.json").is_file()
    except OSError:
        return False


def _detect_format_and_quant(name: str, path: str | Path | None = None) -> tuple[str, str | None]:
    low = name.lower()
    if (path is not None and _dir_has_gguf(path)) or GGUF_NAME_RE.search(name):
        fmt = "GGUF"
    elif "mlx" in low or "oq4" in low or "4bit" in low or "8bit" in low:
        fmt = "MLX"
    elif "safetensors" in low:
        fmt = "Safetensors"
    else:
        fmt = "Local"

    quant = None
    for pattern, label in _QUANT_PATTERNS:
        if re.search(pattern, low):
            quant = label
            break
    return fmt, quant


def _dir_size_gb(path: Path, max_entries: int = 2500) -> tuple[float | None, bool]:
    if not path.exists():
        return None, False
    total = 0
    seen_inodes: set[tuple[int, int]] = set()
    count = 0
    truncated = False
    stack = [path]
    while stack:
        if count >= max_entries:
            truncated = True
            break
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    if count >= max_entries:
                        truncated = True
                        break
                    count += 1
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=True):
                        try:
                            st = entry.stat(follow_symlinks=True)
                        except OSError:
                            continue
                        key = (st.st_dev, st.st_ino)
                        if key not in seen_inodes:
                            seen_inodes.add(key)
                            total += st.st_size
        except OSError:
            continue
    if total == 0:
        return None, truncated
    return round(total / (1024**3), 2), truncated


def estimate_fit_for_ram(size_gb: float | None, wired_budget_gb: float | None) -> tuple[str, str]:
    """Return (fit_code, human_label) against the Mac's wired GPU budget."""
    if size_gb is None or wired_budget_gb is None or wired_budget_gb <= 0:
        return "unknown", "Size unknown"
    # Runtime KV + activations headroom multiplier (~1.2x weight size)
    needed = size_gb * 1.2
    if needed <= wired_budget_gb * 0.85:
        return "comfortable", "Fits comfortably"
    if needed <= wired_budget_gb * 1.02:
        return "tight", "Tight fit"
    return "too_large", "Exceeds GPU budget"


def _estimate_gb_from_repo_name(repo_id: str) -> float | None:
    """Rough weight estimate parsed from parameter count + quant when hub metadata omits bytes."""
    low = repo_id.lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*b\b", low)
    if not m:
        return None
    params_b = float(m.group(1))
    if any(k in low for k in ("4bit", "4-bit", "oq4", "q4", "iq4", "awq", "gptq")):
        bytes_per_param = 0.58
    elif any(k in low for k in ("8bit", "8-bit", "q8")):
        bytes_per_param = 1.08
    else:
        bytes_per_param = 2.0
    return round(params_b * bytes_per_param, 1)


def _find_hf_cli() -> list[str] | None:
    candidates = [
        shutil.which("hf"),
        str(DEFAULT_INFERENCE_ROOT / "qwen27b-lab/.venv/bin/hf"),
        shutil.which("huggingface-cli"),
        str(Path.home() / ".local/bin/hf"),
    ]
    for path in candidates:
        if path and Path(path).is_file() and os.access(path, os.X_OK):
            return [path]
    return None


def validate_hf_repo_id(repo_id: str) -> str:
    cleaned = (repo_id or "").strip()
    if not HF_REPO_RE.fullmatch(cleaned):
        raise ValueError(
            "Invalid Hugging Face repo ID. Expected 'owner/model-name' using letters, numbers, '.', '_', or '-'."
        )
    return cleaned


class HFDownloadManager:
    """Tracks supervised Hugging Face model download subprocesses."""

    def __init__(self, state_dir: Path, audit: AuditLogger) -> None:
        self.state_dir = Path(state_dir)
        self.audit = audit
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _fetch_hf_repo_total_bytes(repo_id: str) -> int | None:
        try:
            safe_repo = validate_hf_repo_id(repo_id)
        except ValueError:
            return None
        url = f"https://huggingface.co/api/models/{safe_repo}?blobs=true"
        req = Request(url, headers={"Accept": "application/json", "User-Agent": "MacLLMOp/1.0"})
        try:
            with urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except (OSError, URLError, HTTPError, ValueError, TypeError):
            return None
        siblings = data.get("siblings") if isinstance(data, dict) else None
        if not isinstance(siblings, list):
            return None
        total = 0
        for item in siblings:
            if isinstance(item, dict):
                size = item.get("size")
                if isinstance(size, (int, float)) and size > 0:
                    total += int(size)
        return total if total > 0 else None

    @staticmethod
    def _measure_download_bytes(repo_id: str, dest_dir: Path | None, max_entries: int = 5000) -> int:
        if dest_dir is not None:
            root = Path(dest_dir)
        else:
            root = HF_HUB_CACHE / f"models--{repo_id.replace('/', '--')}" / "blobs"
        if not root.exists():
            return 0
        total = 0
        seen_inodes: set[tuple[int, int]] = set()
        count = 0
        stack = [root]
        while stack and count < max_entries:
            current = stack.pop()
            try:
                with os.scandir(current) as it:
                    for entry in it:
                        if count >= max_entries:
                            break
                        count += 1
                        try:
                            st = entry.stat(follow_symlinks=False)
                        except OSError:
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=True):
                            try:
                                st = entry.stat(follow_symlinks=True)
                            except OSError:
                                continue
                            key = (st.st_dev, st.st_ino)
                            if key not in seen_inodes:
                                seen_inodes.add(key)
                                total += st.st_size
            except OSError:
                continue
        return total

    @staticmethod
    def _format_bytes_human(num_bytes: int) -> str:
        if num_bytes >= 1024**3:
            return f"{num_bytes / (1024**3):.2f} GiB"
        if num_bytes >= 1024**2:
            return f"{num_bytes / (1024**2):.1f} MiB"
        if num_bytes >= 1024:
            return f"{num_bytes / 1024:.0f} KiB"
        return f"{num_bytes} B"

    @staticmethod
    def _format_eta(seconds: float) -> str:
        whole = max(0, int(round(seconds)))
        hours, rem = divmod(whole, 3600)
        minutes, secs = divmod(rem, 60)
        if hours > 0:
            return f"ETA {hours:d}:{minutes:02d}:{secs:02d}"
        return f"ETA {minutes:02d}:{secs:02d}"

    def _populate_expected_size(self, job_id: str, repo_id: str) -> None:
        total = self._fetch_hf_repo_total_bytes(repo_id)
        if total is None:
            return
        with self._lock:
            record = self._jobs.get(job_id)
            if record is not None:
                record["expected_total_bytes"] = total

    def start_download(
        self,
        repo_id: str,
        dest_dir: Path | None = None,
        *,
        keep_awake: bool = True,
    ) -> dict[str, Any]:
        safe_repo = validate_hf_repo_id(repo_id)
        # Deduplicate concurrent active downloads for the same repository
        with self._lock:
            for existing in self._jobs.values():
                if existing["repo_id"] == safe_repo and existing["status"] == "downloading":
                    return self._public(existing)

        cli = _find_hf_cli()
        if not cli:
            raise RuntimeError(
                "Hugging Face CLI (`hf`) was not found. Install it with `pip install huggingface_hub` or add it to PATH."
            )

        argv = [cli[0], "download", safe_repo]
        resolved_dest: Path | None = None
        if dest_dir is not None:
            raw_dest = Path(dest_dir).expanduser()
            if raw_dest.exists():
                resolved_dest = validate_workspace_path(raw_dest, state_dir=self.state_dir)
            else:
                # Allow new subdirectories strictly under <state_dir>/llmop/models or validated parent
                models_root = (self.state_dir / "llmop" / "models").resolve()
                candidate = raw_dest.resolve()
                if candidate.is_relative_to(models_root):
                    resolved_dest = ensure_private_dir(candidate)
                else:
                    if not raw_dest.parent.exists():
                        raise ValueError(f"Download destination parent does not exist: {raw_dest.parent}")
                    safe_parent = validate_workspace_path(raw_dest.parent, state_dir=self.state_dir)
                    if raw_dest.is_symlink():
                        raise ValueError("Download destination cannot be a symlink")
                    resolved_dest = safe_parent / raw_dest.name
                    resolved_dest.mkdir(parents=True, exist_ok=True)
            argv.extend(["--local-dir", str(resolved_dest)])

        using_caffeinate = bool(keep_awake and Path("/usr/bin/caffeinate").is_file())
        if using_caffeinate:
            argv = ["/usr/bin/caffeinate", "-i", "-s", "--", *argv]

        job_id = f"hf-{uuid4().hex[:8]}"
        log_dir = ensure_private_dir(self.state_dir / "llmop" / "downloads")
        log_path = log_dir / f"{job_id}.log"
        log_file = log_path.open("wb")

        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
        env["TQDM_DISABLE"] = "0"
        try:
            proc = subprocess.Popen(
                argv,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except BaseException:
            log_file.close()
            raise

        record = {
            "job_id": job_id,
            "repo_id": safe_repo,
            "status": "downloading",
            "pid": proc.pid,
            "started_at": _now_iso(),
            "finished_at": None,
            "exit_code": None,
            "log_path": str(log_path),
            "dest_dir": str(resolved_dest) if resolved_dest else "HF cache (~/.cache/huggingface/hub)",
            "dest_path": str(resolved_dest) if resolved_dest else None,
            "expected_total_bytes": None,
            "keep_awake": using_caffeinate,
            "_proc": proc,
            "_log_file": log_file,
        }
        with self._lock:
            self._jobs[job_id] = record
        threading.Thread(target=self._populate_expected_size, args=(job_id, safe_repo), daemon=True).start()
        threading.Thread(target=self._watch, args=(job_id,), daemon=True).start()
        self.audit.log(
            "hf.download_started",
            target=safe_repo,
            details={"job_id": job_id, "keep_awake": using_caffeinate},
        )
        return self._public(record)

    def _watch(self, job_id: str) -> None:
        with self._lock:
            record = self._jobs.get(job_id)
        if not record:
            return
        code = record["_proc"].wait()
        try:
            record["_log_file"].close()
        except OSError:
            pass
        with self._lock:
            if record["status"] == "cancelling":
                record["status"] = "cancelled"
            else:
                record["status"] = "completed" if code == 0 else "failed"
            record["exit_code"] = code
            record["finished_at"] = _now_iso()
        self.audit.log(
            "hf.download_finished",
            outcome=record["status"],
            target=record["repo_id"],
            details={"job_id": job_id, "exit_code": code},
        )

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise ValueError(f"Download job {job_id!r} not found")
            record["status"] = "cancelling"
            proc = record["_proc"]
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        self.audit.log("hf.download_cancelled", target=record["repo_id"], details={"job_id": job_id})
        return self._public(record)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._jobs.values())
        return [self._public(item) for item in reversed(items)]

    def shutdown_all(self) -> None:
        with self._lock:
            active = [item["_proc"] for item in self._jobs.values() if item["_proc"].poll() is None]
        for proc in active:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 2.5
        for proc in active:
            remaining = max(0.05, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=1.0)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    pass

    @staticmethod
    def _parse_progress(log_text: str, status: str) -> tuple[float | None, str | None, str | None]:
        """Parse deterministic progress fields from hf CLI output without fabricating zeros."""
        if status == "completed":
            return 100.0, None, None
        progress_pct: float | None = None
        downloaded_label: str | None = None
        eta_label: str | None = None
        pct_matches = re.findall(r"(\d{1,3})%\|", log_text)
        if pct_matches:
            progress_pct = float(max(0, min(100, int(pct_matches[-1]))))
        size_matches = re.findall(
            r"(\d+(?:\.\d+)?\s*[KMGT]?i?B\s*/\s*\d+(?:\.\d+)?\s*[KMGT]?i?B)",
            log_text,
        )
        if size_matches:
            downloaded_label = size_matches[-1].strip()
        eta_matches = re.findall(r"\[[0-9:]+<([0-9:]+)", log_text)
        if eta_matches:
            raw_eta = eta_matches[-1].strip()
            if raw_eta and raw_eta != "?":
                eta_label = f"ETA {raw_eta}"
        return progress_pct, downloaded_label, eta_label

    @staticmethod
    def _elapsed_seconds(started_at: str | None, finished_at: str | None) -> float | None:
        if not started_at:
            return None
        try:
            start_dt = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
            end_dt = (
                datetime.fromisoformat(finished_at.replace("Z", "+00:00"))
                if finished_at
                else datetime.now(timezone.utc)
            )
            return round(max(0.0, (end_dt - start_dt).total_seconds()), 1)
        except ValueError:
            return None

    @staticmethod
    def _public(record: dict[str, Any]) -> dict[str, Any]:
        tail = ""
        raw_progress = ""
        path = Path(record["log_path"])
        if path.is_file():
            try:
                raw_bytes = path.read_bytes()[-4096:]
                raw_progress = raw_bytes.decode("utf-8", errors="replace")
                tail = redact_secrets(raw_progress[-1200:]).strip()
            except OSError:
                pass
        pct, downloaded_label, eta_label = HFDownloadManager._parse_progress(raw_progress, record["status"])
        elapsed = HFDownloadManager._elapsed_seconds(record.get("started_at"), record.get("finished_at"))
        if record["status"] == "downloading" and pct is None:
            dest_path_str = record.get("dest_path")
            dest_path = Path(dest_path_str) if dest_path_str else None
            downloaded_bytes = HFDownloadManager._measure_download_bytes(record["repo_id"], dest_path)
            expected_total = record.get("expected_total_bytes")
            if downloaded_bytes > 0:
                if isinstance(expected_total, (int, float)) and expected_total > 0:
                    total_bytes = int(expected_total)
                    pct = round(min(99.5, (downloaded_bytes / total_bytes) * 100.0), 1)
                    if downloaded_label is None:
                        downloaded_label = (
                            f"{HFDownloadManager._format_bytes_human(downloaded_bytes)} / "
                            f"{HFDownloadManager._format_bytes_human(total_bytes)}"
                        )
                    if eta_label is None and elapsed is not None and elapsed >= 3.0:
                        rate = downloaded_bytes / elapsed
                        if rate > 0 and total_bytes > downloaded_bytes:
                            eta_label = HFDownloadManager._format_eta((total_bytes - downloaded_bytes) / rate)
                elif downloaded_label is None:
                    downloaded_label = f"{HFDownloadManager._format_bytes_human(downloaded_bytes)} downloaded"
        return {
            "job_id": record["job_id"],
            "repo_id": record["repo_id"],
            "status": record["status"],
            "started_at": record["started_at"],
            "finished_at": record["finished_at"],
            "exit_code": record["exit_code"],
            "dest_dir": record["dest_dir"],
            "log_tail": tail,
            "progress_percent": pct,
            "downloaded_label": downloaded_label,
            "eta_label": eta_label,
            "elapsed_seconds": elapsed,
            "keep_awake": bool(record.get("keep_awake", False)),
        }


class LLMOpManager:
    """Central manager for MacLLMOp local models, HF Hub, optimization & usage."""

    def __init__(
        self,
        *,
        workspace: Path,
        state_dir: Path,
        audit: AuditLogger,
        ojasrun_base: str = OJASRUN_BASE,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.state_dir = Path(state_dir).resolve()
        self.llmop_dir = self.state_dir / "llmop"
        self.state_path = self.llmop_dir / "state.json"
        self.receipts_dir = self.llmop_dir / "optimizations"
        self.audit = audit
        self.ojasrun_base = validate_loopback_url(ojasrun_base)
        self.downloads = HFDownloadManager(self.state_dir, audit)

    @staticmethod
    def _default_state() -> dict[str, Any]:
        return {
            "active_model_id": None,
            "active_model_path": None,
            "active_base_url": None,
            "active_source": None,
            "custom_model_dirs": [],
            "last_optimized_at": None,
            "active_techniques": [],
        }

    def _load_state(self) -> dict[str, Any]:
        with path_lock(self.state_path):
            data = _safe_json(self.state_path)
            if isinstance(data, dict):
                base = self._default_state()
                base.update(data)
                if not isinstance(base.get("custom_model_dirs"), list):
                    base["custom_model_dirs"] = []
                if not isinstance(base.get("active_techniques"), list):
                    base["active_techniques"] = []
                return base
            return self._default_state()

    def _save_state(self, state: dict[str, Any]) -> None:
        with path_lock(self.state_path):
            write_private_json(self.state_path, state)

    def active_endpoint(self, hw_runtime: dict[str, Any] | None = None) -> dict[str, Any]:
        state = self._load_state()
        model_id = (state.get("active_model_id") or "").strip()
        base_url = (state.get("active_base_url") or "").strip()
        source = (state.get("active_source") or "").strip()
        auto_selected = False
        serve_state = "none"

        runtime = hw_runtime
        if runtime is None and (not model_id or not base_url):
            runtime = collect_hardware_and_runtime(self.ojasrun_base)

        if not model_id and runtime is not None:
            # Auto-detect the first live advertised model without fabricating a default
            for backend in runtime.get("backends", []):
                if backend.get("reachable") and backend.get("models"):
                    model_id = str(backend["models"][0])
                    base_url = str(backend.get("base_url") or f"{self.ojasrun_base}/v1")
                    source = "live_server"
                    auto_selected = True
                    serve_state = "serving"
                    break
        elif model_id:
            if runtime is not None:
                live_url = None
                for backend in runtime.get("backends", []):
                    if backend.get("reachable") and model_id in (backend.get("models") or []):
                        live_url = str(backend.get("base_url") or "")
                        break
                serve_state = "serving" if live_url else "pending_serve"
                if live_url and not base_url:
                    base_url = live_url
            else:
                serve_state = "serving" if base_url else "pending_serve"

        if not base_url and model_id:
            base_url = f"{self.ojasrun_base}/v1"

        return {
            "model_id": model_id,
            "base_url": base_url or f"{self.ojasrun_base}/v1",
            "source": source or ("ojasrun" if model_id else "unselected"),
            "serve_state": serve_state,
            "auto_selected": auto_selected,
            "last_optimized_at": state.get("last_optimized_at"),
            "active_techniques": list(state.get("active_techniques", [])),
        }

    def select_model(self, model_id: str, *, path: str | None = None, base_url: str | None = None) -> dict[str, Any]:
        cleaned = str(model_id or "").strip()
        if not cleaned:
            raise ValueError("model_id is required")

        hw_runtime = collect_hardware_and_runtime(self.ojasrun_base)
        discovered = self.discover_local_models(hw_runtime)
        matched = next((m for m in discovered if m["id"] == cleaned or m["name"] == cleaned), None)
        if matched is None:
            raise ValueError(
                f"Model '{cleaned}' was not found in local disk, Hugging Face cache, or live servers. "
                "Download it first or add its local folder."
            )

        with path_lock(self.state_path):
            state = self._load_state()
            state["active_model_id"] = matched["id"]
            state["active_model_path"] = str(path or matched.get("path") or "") or None
            state["active_source"] = matched.get("source") or "local_disk"
            if base_url:
                state["active_base_url"] = validate_loopback_url(str(base_url))
            elif matched.get("base_url"):
                state["active_base_url"] = validate_loopback_url(str(matched["base_url"]))
            else:
                state["active_base_url"] = f"{self.ojasrun_base}/v1"
            self._save_state(state)

        self.audit.log(
            "llmop.model_selected",
            target=matched["id"],
            details={"source": matched.get("source"), "live": bool(matched.get("live"))},
        )
        return {
            "ok": True,
            "serve_state": "serving" if matched.get("live") else "pending_serve",
            "active": self.active_endpoint(hw_runtime),
        }

    @staticmethod
    def _resolve_onboard_path(raw_path: str) -> Path:
        candidate = Path(raw_path).expanduser()
        if not candidate.exists():
            raise ValueError(f"Model path does not exist: {candidate}")
        resolved = candidate.resolve(strict=True)
        if not resolved.is_dir():
            raise ValueError(f"Model path must be a directory: {resolved}")
        # Hugging Face cache stores actual weights inside snapshots/<revision>/
        if resolved.name.startswith("models--"):
            snapshots_dir = resolved / "snapshots"
            if snapshots_dir.is_dir():
                snaps = [p for p in snapshots_dir.iterdir() if p.is_dir()]
                if snaps:
                    snaps.sort(key=lambda p: p.stat().st_mtime, reverse=True)
                    return snaps[0].resolve()
        return resolved

    def serve_model(self, model_id: str, *, path: str | None = None, verify: bool = False) -> dict[str, Any]:
        """Load/onboard a local or cached model into OjasRun so it can be benchmarked live."""
        cleaned = str(model_id or "").strip()
        if not cleaned:
            raise ValueError("model_id is required")

        hw_runtime = collect_hardware_and_runtime(self.ojasrun_base)
        discovered = self.discover_local_models(hw_runtime)
        matched = next((m for m in discovered if m["id"] == cleaned or m["name"] == cleaned), None)
        if matched is None:
            raise ValueError(
                f"Model '{cleaned}' was not found in local disk, Hugging Face cache, or live servers."
            )

        if matched.get("live"):
            with path_lock(self.state_path):
                state = self._load_state()
                state["active_model_id"] = matched["id"]
                state["active_base_url"] = validate_loopback_url(str(matched.get("base_url") or f"{self.ojasrun_base}/v1"))
                state["active_source"] = matched.get("source") or "live_server"
                self._save_state(state)
            return {
                "ok": True,
                "already_live": True,
                "serve_state": "serving",
                "message": f"{matched['name']} is already live.",
                "active": self.active_endpoint(hw_runtime),
            }

        if not hw_runtime.get("ojasrun_online"):
            err = f"OjasRun gateway is offline at {self.ojasrun_base}. Start OjasRun first."
            self.audit.log("llmop.model_serve", outcome="failed", target=matched["id"], details={"error": err})
            return {
                "ok": False,
                "already_live": False,
                "serve_state": "pending_serve",
                "error": err,
                "active": self.active_endpoint(hw_runtime),
            }

        raw_path = str(path or matched.get("path") or "").strip()
        if not raw_path:
            err = f"No local weight directory recorded for '{matched['name']}'."
            return {
                "ok": False,
                "already_live": False,
                "serve_state": "pending_serve",
                "error": err,
                "active": self.active_endpoint(hw_runtime),
            }

        resolved_path = self._resolve_onboard_path(raw_path)
        ctrl_headers = _ojasrun_control_headers(self.ojasrun_base)
        code, data, err = _loopback_post_json(
            f"{self.ojasrun_base}/api/plan/execute",
            {
                "local_path": str(resolved_path),
                "goal": "multi_agent",
                "verify": bool(verify),
            },
            headers=ctrl_headers,
            timeout=120.0,
        )
        if code == 404:
            # Older OjasRun builds expose only the onboard endpoint
            code, data, err = _loopback_post_json(
                f"{self.ojasrun_base}/api/models/onboard",
                {
                    "local_path": str(resolved_path),
                    "verify": bool(verify),
                    "sync_opencode": False,
                },
                headers=ctrl_headers,
                timeout=120.0,
            )
        ok = code == 200
        refreshed_rt = collect_hardware_and_runtime(self.ojasrun_base)
        live_url: str | None = None
        for backend in refreshed_rt.get("backends", []):
            if backend.get("reachable"):
                models_list = [str(m) for m in (backend.get("models") or [])]
                if matched["id"] in models_list or matched["name"] in models_list:
                    live_url = str(backend.get("base_url") or "")
                    break
        if live_url is None:
            refreshed_rt_info = refreshed_rt.get("runtime") or {}
            if (
                isinstance(refreshed_rt_info, dict)
                and refreshed_rt_info.get("state") in ("running_managed", "running_external")
                and refreshed_rt_info.get("model") in (matched["id"], matched["name"])
            ):
                live_url = f"{self.ojasrun_base}/v1"
        if ok and not live_url:
            live_url = f"{self.ojasrun_base}/v1"

        served_id: str | None = None
        if isinstance(data, dict):
            for candidate in (
                (data.get("runtime") or {}).get("model") if isinstance(data.get("runtime"), dict) else None,
                (data.get("plan") or {}).get("model_id") if isinstance(data.get("plan"), dict) else None,
                (data.get("profile") or {}).get("model_id") if isinstance(data.get("profile"), dict) else None,
            ):
                if isinstance(candidate, str) and candidate:
                    served_id = candidate
                    break
        if served_id is None:
            rt_info = refreshed_rt.get("runtime") or {}
            if isinstance(rt_info, dict) and isinstance(rt_info.get("model"), str):
                served_id = rt_info["model"]
        canonical_id = served_id if (ok and served_id in (matched["id"], matched["name"])) else matched["id"]

        with path_lock(self.state_path):
            state = self._load_state()
            state["active_model_id"] = canonical_id
            state["active_model_path"] = str(resolved_path)
            if ok:
                state["active_base_url"] = validate_loopback_url(live_url or f"{self.ojasrun_base}/v1")
                state["active_source"] = "ojasrun"
            self._save_state(state)

        detail_msg: str | None = None
        if isinstance(data, dict) and data.get("detail"):
            detail_msg = redact_secrets(str(data["detail"])[:220])
        error_msg = None if ok else (detail_msg or err or f"OjasRun returned HTTP {code}")
        self.audit.log(
            "llmop.model_serve",
            outcome="ok" if ok else "failed",
            target=matched["id"],
            details={"status_code": code, "live_url": live_url, "error": error_msg},
        )
        return {
            "ok": ok,
            "already_live": False,
            "serve_state": "serving" if (ok or live_url) else "pending_serve",
            "message": f"Loaded {matched['name']} into OjasRun." if ok else None,
            "error": error_msg,
            "active": self.active_endpoint(refreshed_rt),
        }

    def fetch_provider_descriptor(self) -> dict[str, Any] | None:
        """Read canonical ActiveProviderDescriptor from OjasRun Engine v1 API."""
        code, data, _ = _loopback_get_json(f"{self.ojasrun_base}/api/v1/provider-descriptor", timeout=1.5)
        if code == 200 and isinstance(data, dict):
            return data
        return None

    def fetch_engine_profiles(self) -> list[dict[str, Any]]:
        """Read saved per-model optimization profiles from OjasRun Engine v1 API."""
        code, data, _ = _loopback_get_json(f"{self.ojasrun_base}/api/v1/profiles", timeout=1.5)
        if code == 200 and isinstance(data, dict) and isinstance(data.get("profiles"), list):
            return [p for p in data["profiles"] if isinstance(p, dict)]
        return []

    def preflight_model(self, model_id: str, *, path: str | None = None, goal: str = "solo_fast") -> dict[str, Any]:
        """Run Engine live preflight (estimated available memory, competing runtimes, port conflict)."""
        cleaned = str(model_id or "").strip()
        if not cleaned:
            raise ValueError("model_id is required")
        target = str(self._resolve_onboard_path(path)) if path else cleaned
        code, data, err = _loopback_post_json(
            f"{self.ojasrun_base}/api/v1/preflight",
            {"target": target, "goal": goal},
            headers=_ojasrun_control_headers(self.ojasrun_base),
            timeout=10.0,
        )
        if code == 200 and isinstance(data, dict):
            return {"ok": True, **data}
        return {
            "ok": False,
            "error": (data.get("detail") if isinstance(data, dict) else None) or err or f"HTTP {code}",
        }

    def onboard_and_sync(
        self,
        model_id: str,
        *,
        path: str | None = None,
        goal: str = "solo_fast",
        connectors: Any | None = None,
        verify: bool = True,
        force: bool = False,
        force_verify: bool = False,
    ) -> dict[str, Any]:
        """Transactional Engine activation + independent downstream harness sync (decoupled)."""
        cleaned = str(model_id or "").strip()
        if not cleaned:
            raise ValueError("model_id is required")
        raw_path = path
        if not raw_path:
            discovered = self.discover_local_models()
            matched = next((m for m in discovered if m["id"] == cleaned or m["name"] == cleaned), None)
            if matched and matched.get("path"):
                raw_path = str(matched["path"])
        target = str(self._resolve_onboard_path(raw_path)) if raw_path else cleaned
        payload: dict[str, Any] = {
            "local_path": target if raw_path else None,
            "target": None if raw_path else cleaned,
            "goal": goal,
            "verify": bool(verify),
            "force": bool(force),
            "force_verify": bool(force_verify),
        }
        payload = {k: v for k, v in payload.items() if v is not None}
        code, data, err = _loopback_post_json(
            f"{self.ojasrun_base}/api/v1/activate",
            payload,
            headers=_ojasrun_control_headers(self.ojasrun_base),
            timeout=180.0,
        )
        if code == 404:
            # Older OjasRun install fallback
            return self.serve_model(cleaned, path=raw_path, verify=verify)
        if code != 200 or not isinstance(data, dict):
            msg = (data.get("detail") if isinstance(data, dict) else None) or err or f"HTTP {code}"
            return {
                "ok": False,
                "engine_activated": False,
                "blocked_by_preflight": False,
                "error": redact_secrets(str(msg)),
                "harness_sync": None,
            }
        engine_activated = bool(data.get("engine_activated"))
        desc = data.get("provider_descriptor") if isinstance(data.get("provider_descriptor"), dict) else None
        if engine_activated and desc and desc.get("active_model"):
            with path_lock(self.state_path):
                state = self._load_state()
                state["active_model_id"] = str(desc["active_model"])
                state["active_base_url"] = validate_loopback_url(str(desc.get("openai_base_url") or f"{self.ojasrun_base}/v1"))
                state["active_source"] = "ojasrun"
                self._save_state(state)
        harness_sync = None
        if engine_activated and connectors is not None and hasattr(connectors, "sync_all_connected"):
            try:
                harness_sync = connectors.sync_all_connected(desc)
            except Exception as exc:
                harness_sync = {"ok": False, "synced_count": 0, "results": [], "error": redact_secrets(str(exc))}
        self.audit.log(
            "llmop.onboard_and_sync",
            outcome="ok" if engine_activated else "failed",
            target=cleaned,
            details={
                "activation_id": data.get("activation_id"),
                "engine_activated": engine_activated,
                "recovery_state": data.get("recovery_state"),
                "harness_synced": (harness_sync or {}).get("synced_count") if harness_sync else None,
            },
        )
        return {
            **data,
            "ok": engine_activated,
            "harness_sync": harness_sync,
        }

    def add_model_dir(self, folder: str) -> dict[str, Any]:
        resolved = validate_workspace_path(folder, state_dir=self.state_dir)
        with path_lock(self.state_path):
            state = self._load_state()
            dirs = list(state.get("custom_model_dirs", []))
            if str(resolved) not in dirs:
                dirs.append(str(resolved))
                state["custom_model_dirs"] = dirs
                self._save_state(state)
        self.audit.log("llmop.model_dir_added", target=str(resolved))
        return {"ok": True, "custom_model_dirs": dirs}

    # --- Local Model Discovery ---

    def discover_local_models(self, hw_runtime: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        runtime = hw_runtime or collect_hardware_and_runtime(self.ojasrun_base)
        hw = runtime.get("hardware", {})
        wired_mb = hw.get("wired_limit_mb")
        total_ram = hw.get("total_ram_gb")
        budget_gb = (
            round(wired_mb / 1024, 1)
            if isinstance(wired_mb, int) and wired_mb > 0
            else (round(total_ram * 0.85, 1) if isinstance(total_ram, (int, float)) else None)
        )

        # Collect currently live served models
        live_map: dict[str, str] = {}
        for backend in runtime.get("backends", []):
            if backend.get("reachable"):
                for model_name in backend.get("models", []):
                    live_map[model_name] = backend.get("base_url", "")
        code, ojas_models, _ = _loopback_get_json(f"{self.ojasrun_base}/v1/models", timeout=0.8)
        if code == 200 and isinstance(ojas_models, dict):
            for entry in ojas_models.get("data", []):
                mid = str(entry.get("id", "")) if isinstance(entry, dict) else ""
                if mid and not mid.startswith("ojasrun/"):
                    live_map.setdefault(mid, f"{self.ojasrun_base}/v1")
        rt_info = runtime.get("runtime") or {}
        if (
            isinstance(rt_info, dict)
            and rt_info.get("state") in ("running_managed", "running_external")
            and rt_info.get("model")
        ):
            live_map.setdefault(str(rt_info["model"]), f"{self.ojasrun_base}/v1")

        # Collect saved OjasRun Engine profiles so UI shows Running / On demand / Not optimized
        profiles_by_id: dict[str, dict[str, Any]] = {}
        if runtime.get("ojasrun_online"):
            for prof in self.fetch_engine_profiles():
                pid = str(prof.get("model_id") or "").lower()
                if pid:
                    profiles_by_id[pid] = prof
                    profiles_by_id[pid.rsplit("/", 1)[-1]] = prof

        active_id = self._load_state().get("active_model_id")
        models: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        seen_paths: set[str] = set()

        def add_entry(
            *,
            model_id: str,
            name: str,
            source: str,
            path: str | None,
            size_gb: float | None,
            size_truncated: bool = False,
            served_url: str | None = None,
        ) -> None:
            key_id = model_id.lower()
            key_name = name.lower()
            if key_id in seen_ids or key_name in seen_ids:
                return
            resolved_key: str | None = None
            if path:
                try:
                    resolved_key = str(Path(path).resolve())
                except OSError:
                    resolved_key = str(path)
                if resolved_key in seen_paths:
                    return
            seen_ids.add(key_id)
            seen_ids.add(key_name)
            if resolved_key:
                seen_paths.add(resolved_key)
            fmt, quant = _detect_format_and_quant(f"{model_id} {path or ''}", path=path)
            fit_code, fit_label = estimate_fit_for_ram(size_gb, budget_gb)
            prof = profiles_by_id.get(key_id) or profiles_by_id.get(key_name)
            rt_state = (
                "running"
                if served_url is not None
                else ("on_demand" if prof else "stopped")
            )
            models.append(
                {
                    "id": model_id,
                    "name": name,
                    "source": source,
                    "format": fmt,
                    "quantization": quant,
                    "path": path,
                    "size_gb": size_gb,
                    "size_truncated": size_truncated,
                    "fit": fit_code,
                    "fit_label": fit_label,
                    "live": served_url is not None,
                    "base_url": served_url,
                    "is_active": bool(
                        active_id
                        and (
                            model_id == active_id
                            or name == active_id
                            or active_id.rsplit("/", 1)[-1] == name
                        )
                    ),
                    "dflash_available": bool(path and _dir_has_dflash2(path)),
                    "profile_verified": bool(prof and prof.get("verified")),
                    "runtime_state": rt_state,
                    "capabilities": (prof.get("capabilities") if prof else None),
                }
            )

        # 1) Live served models first so active stack always leads
        for mid, url in live_map.items():
            # Try to match local weight path for real disk size
            weight_path = self._match_local_weight_path(mid)
            size_gb, truncated = _dir_size_gb(Path(weight_path)) if weight_path else (None, False)
            add_entry(
                model_id=mid,
                name=mid,
                source="live_server",
                path=weight_path,
                size_gb=size_gb,
                size_truncated=truncated,
                served_url=url,
            )

        # 2) Hugging Face local cache (~/.cache/huggingface/hub/models--*)
        if HF_HUB_CACHE.is_dir():
            for entry in sorted(HF_HUB_CACHE.iterdir()):
                if not entry.is_dir() or not entry.name.startswith("models--"):
                    continue
                parts = entry.name.removeprefix("models--").split("--", 1)
                repo_id = "/".join(parts)
                size_gb, truncated = _dir_size_gb(entry.resolve() if entry.is_symlink() else entry)
                if size_gb is None or size_gb < 0.05:
                    continue
                add_entry(
                    model_id=repo_id,
                    name=repo_id.split("/")[-1],
                    source="hf_cache",
                    path=str(entry.resolve()) if entry.is_symlink() else str(entry),
                    size_gb=size_gb,
                    size_truncated=truncated,
                    served_url=live_map.get(repo_id.split("/")[-1]),
                )

        # 3) Local inference lab model directories + user-added dirs
        scan_dirs: list[Path] = []
        if DEFAULT_INFERENCE_ROOT.is_dir():
            for sub in DEFAULT_INFERENCE_ROOT.glob("*/models/*"):
                if sub.is_dir():
                    scan_dirs.append(sub)
            for sub in (DEFAULT_INFERENCE_ROOT / "models").glob("*"):
                if sub.is_dir() and not sub.name.startswith("."):
                    scan_dirs.append(sub)
        for custom in self._load_state().get("custom_model_dirs", []):
            p = Path(custom)
            if p.is_dir():
                scan_dirs.append(p)

        for candidate in sorted(scan_dirs):
            name = candidate.name
            size_gb, truncated = _dir_size_gb(candidate.resolve() if candidate.is_symlink() else candidate)
            if size_gb is None or size_gb < 0.05:
                continue
            add_entry(
                model_id=name,
                name=name,
                source="local_disk",
                path=str(candidate),
                size_gb=size_gb,
                size_truncated=truncated,
                served_url=live_map.get(name),
            )

        # 4) Atomic Chat llama.cpp GGUF model directories (depth 1 and 2)
        if ATOMIC_CHAT_MODELS_ROOT.is_dir():
            candidates = [
                *ATOMIC_CHAT_MODELS_ROOT.glob("*"),
                *ATOMIC_CHAT_MODELS_ROOT.glob("*/*"),
            ]
            for candidate in sorted(candidates):
                try:
                    resolved = candidate.resolve(strict=True) if candidate.is_dir() else None
                except OSError:
                    continue
                if resolved is None or not resolved.is_dir() or not _dir_has_gguf(resolved):
                    continue
                size_gb, truncated = _dir_size_gb(resolved)
                if size_gb is None or size_gb < 0.05:
                    continue
                add_entry(
                    model_id=candidate.name,
                    name=candidate.name,
                    source="atomic_chat",
                    path=str(candidate),
                    size_gb=size_gb,
                    size_truncated=truncated,
                    served_url=live_map.get(candidate.name),
                )

        return models

    @staticmethod
    def _match_local_weight_path(model_id: str) -> str | None:
        needle = model_id.lower()
        if DEFAULT_INFERENCE_ROOT.is_dir():
            stem = needle.removesuffix("-helper")
            candidates = list(DEFAULT_INFERENCE_ROOT.glob("*/models/*"))
            shared_models = DEFAULT_INFERENCE_ROOT / "models"
            if shared_models.is_dir():
                candidates.extend(
                    p for p in shared_models.glob("*") if not p.name.startswith(".")
                )
            for candidate in candidates:
                cname = candidate.name.lower()
                if candidate.is_dir() and (needle in cname or (len(stem) >= 4 and stem in cname)):
                    return str(candidate)
        if HF_HUB_CACHE.is_dir():
            for entry in HF_HUB_CACHE.glob("models--*"):
                if not entry.is_dir():
                    continue
                parts = entry.name.removeprefix("models--").split("--", 1)
                repo_id = "/".join(parts)
                repo_name = parts[-1]
                if needle in (repo_id.lower(), repo_name.lower()):
                    return str(entry.resolve() if entry.is_symlink() else entry)
        return None

    # --- Hugging Face Hub Search ---

    def search_huggingface(self, query: str = "", category: str = "mlx", limit: int = 16) -> dict[str, Any]:
        hw_runtime = collect_hardware_and_runtime(self.ojasrun_base)
        hw = hw_runtime.get("hardware", {})
        wired_mb = hw.get("wired_limit_mb")
        total_ram = hw.get("total_ram_gb")
        budget_gb = (
            round(wired_mb / 1024, 1)
            if isinstance(wired_mb, int) and wired_mb > 0
            else (round(total_ram * 0.85, 1) if isinstance(total_ram, (int, float)) else None)
        )

        q = (query or "").strip()
        if not q:
            cat_defaults = {
                "mlx": "mlx 4bit",
                "coding": "coder mlx 4bit",
                "gguf": "gguf q4_k_m",
                "helper": "1.7b mlx 4bit",
            }
            q = cat_defaults.get(category, "mlx 4bit")

        query_map: dict[str, str] = {
            "search": q,
            "sort": "downloads",
            "direction": "-1",
            "limit": str(max(1, min(int(limit), 30))),
        }
        if category == "mlx":
            query_map["library"] = "mlx"
        params = urlencode(query_map)
        url = f"https://huggingface.co/api/models?{params}"
        assert urlsplit(url).hostname == "huggingface.co"
        try:
            req = Request(url, headers={"User-Agent": "MacLLMOp/1.0"}, method="GET")
            with urlopen(req, timeout=6.0) as resp:
                raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        except (URLError, OSError, TimeoutError, ValueError) as exc:
            return {
                "ok": False,
                "offline": True,
                "error": f"Could not reach Hugging Face Hub: {redact_secrets(str(exc)[:180])}",
                "hf_cli_available": _find_hf_cli() is not None,
                "results": [],
            }

        results: list[dict[str, Any]] = []
        if isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict):
                    continue
                repo_id = str(item.get("id") or item.get("modelId") or "")
                if not repo_id or "/" not in repo_id:
                    continue
                fmt, quant = _detect_format_and_quant(repo_id)
                est_gb = _estimate_gb_from_repo_name(repo_id)
                fit_code, fit_label = estimate_fit_for_ram(est_gb, budget_gb)
                results.append(
                    {
                        "repo_id": repo_id,
                        "downloads": int(item.get("downloads") or 0),
                        "likes": int(item.get("likes") or 0),
                        "pipeline_tag": item.get("pipeline_tag"),
                        "format": fmt,
                        "quantization": quant,
                        "estimated_size_gb": est_gb,
                        "size_estimated": True,
                        "fit": fit_code,
                        "fit_label": fit_label,
                        "last_modified": item.get("lastModified"),
                    }
                )
        return {
            "ok": True,
            "offline": False,
            "query": q,
            "hf_cli_available": _find_hf_cli() is not None,
            "results": results,
        }

    # --- Optimization Pipeline & Receipts ---

    def get_optimization_state(self, hw_runtime: dict[str, Any] | None = None) -> dict[str, Any]:
        runtime = hw_runtime or collect_hardware_and_runtime(self.ojasrun_base)
        hw = runtime.get("hardware", {})
        state = self._load_state()
        lanes = runtime.get("lanes") or {}
        kv_zip = runtime.get("kv_zip") or {}
        rt_cfg = runtime.get("runtime") or {}
        enabled_set = set(state.get("active_techniques", []))
        wired_ok = hw.get("wired_limit_ok") is True
        ojas_online = runtime.get("ojasrun_online") is True
        active_plan = rt_cfg.get("active_plan")
        engine_kind = str(rt_cfg.get("engine_kind") or "")
        max_conc = rt_cfg.get("max_concurrent_requests")
        rw_live = bool(ojas_online and isinstance(max_conc, int) and max_conc >= 2)
        helper_live = any(
            b.get("reachable") and any("1.7b" in m.lower() or "helper" in m.lower() for m in b.get("models", []))
            for b in runtime.get("backends", [])
        )

        def _tech(
            tid: str,
            name: str,
            description: str,
            benefit: str,
            live_active: bool,
            offline_status: str = "ready",
        ) -> dict[str, Any]:
            enabled = tid in enabled_set
            if enabled and live_active:
                status = "active"
            elif enabled:
                status = "configured"
            elif live_active:
                status = "ready"
            else:
                status = offline_status
            return {
                "id": tid,
                "name": name,
                "description": description,
                "status": status,
                "live_active": live_active,
                "benefit": benefit,
                "enabled": enabled,
            }

        plan_live = bool(active_plan.get("dflash_enabled") or active_plan.get("mtp_enabled")) if isinstance(active_plan, dict) else False
        if engine_kind == "strata_poly":
            # strata-poly only reports DFlash-2 truthfully via its active plan; never infer from auto_load.
            spec_live = plan_live
        else:
            spec_live = plan_live if isinstance(active_plan, dict) and active_plan else bool(ojas_online and rt_cfg.get("auto_load") is True)
        techniques = [
            _tech(
                "metal_wired_limit",
                "Metal GPU wired limit",
                "Raises iogpu.wired_limit_mb so large quantized weights and long KV stay pinned in unified GPU memory without swap thrashing.",
                "+10 GB GPU headroom on 48 GB Macs",
                wired_ok,
                offline_status="requires_sudo",
            ),
            _tech(
                "speculative_decoding",
                "Speculative decoding & chunked prefill",
                "DFlash-2 drafter acceleration for strata-poly, or DFlash-2 / MTP draft acceleration with chunked prefill for other engines.",
                "Preserves 33+ tok/s solo interactive decode",
                spec_live,
                offline_status="ready" if ojas_online else "unavailable",
            ),
            _tech(
                "priority_lanes",
                "Agent-aware Priority Lanes",
                "Yields background compaction behind interactive turns and holds a 3.5s post-tool_calls cooldown so MCP tool loops never stall.",
                "Zero mid-tool stalls or compaction races",
                bool(lanes.get("enabled")),
                offline_status="ready" if ojas_online else "unavailable",
            ),
            _tech(
                "helper_offload",
                "Co-resident 1.7B helper offload",
                "Routes lightweight finish-check, title, and follow-up calls to LFM3-1.7B (--reasoning off) so the 30B model stays undisturbed.",
                "3.8×–4.9× faster post-turn UI checks (~1.1s)",
                helper_live,
                offline_status="ready",
            ),
            _tech(
                "auto_kvzip",
                "Tool-safe Auto-KVzip + PBKV",
                "Canonicalizes tool ordering for prefix-cache hits and auto-trims bloated middle turns above 85K tokens while keeping tool_calls pairs atomic.",
                "1.94× faster long-session TTFT (-51% prompt tok)",
                bool(kv_zip.get("enabled") or rt_cfg.get("paged_ssd_cache_enabled")),
                offline_status="ready" if ojas_online else "unavailable",
            ),
            _tech(
                "rw_concurrency",
                "Reader-writer concurrency (LOCK_SH)",
                "Allows N=2 concurrent same-model requests with safe memory bounds instead of failing with HTTP 409 local_busy.",
                "Eliminates HTTP 409 attempt 1/2/3 crashes",
                rw_live,
                offline_status="ready" if ojas_online else "unavailable",
            ),
        ]

        receipts: list[dict[str, Any]] = []
        if self.receipts_dir.is_dir():
            for path in sorted(self.receipts_dir.glob("*.json"), reverse=True)[:15]:
                data = _safe_json(path)
                if isinstance(data, dict):
                    receipts.append(data)

        return {
            "active": self.active_endpoint(runtime),
            "techniques": techniques,
            "receipts": receipts,
            "hardware": hw,
            "ojasrun_online": ojas_online,
        }

    def run_optimization(
        self,
        *,
        model_id: str | None = None,
        techniques: list[str] | None = None,
        run_probe: bool = True,
    ) -> dict[str, Any]:
        with path_lock(self.state_path):
            state = self._load_state()
            target_model = (model_id or state.get("active_model_id") or "").strip()
            if not target_model:
                raise ValueError("Select a model before optimizing.")
            chosen_techniques = list(techniques) if techniques is not None else list(state.get("active_techniques", []))
            base_url = state.get("active_base_url") or f"{self.ojasrun_base}/v1"

        # Apply real runtime knobs to OjasRun when reachable
        runtime_applied = False
        runtime_apply_error: str | None = None
        hw_runtime = collect_hardware_and_runtime(self.ojasrun_base)
        rt_cfg = hw_runtime.get("runtime") or {}
        engine_kind = str(rt_cfg.get("engine_kind") or "")
        active_plan = rt_cfg.get("active_plan")
        if hw_runtime.get("ojasrun_online"):
            payload: dict[str, Any] = {
                "paged_ssd_cache_enabled": "auto_kvzip" in chosen_techniques,
            }
            # Preserve planner-selected concurrency unless rw_concurrency is explicitly enabled/overridden
            if "rw_concurrency" in chosen_techniques:
                cur_conc = rt_cfg.get("max_concurrent_requests")
                payload["max_concurrent_requests"] = cur_conc if (isinstance(cur_conc, int) and cur_conc >= 2) else 2
            if engine_kind == "strata_poly" or (isinstance(active_plan, dict) and "dflash_enabled" in active_plan):
                payload["dflash_enabled"] = "speculative_decoding" in chosen_techniques
            ctrl_headers = _ojasrun_control_headers(self.ojasrun_base)
            code, _, err = _loopback_post_json(
                f"{self.ojasrun_base}/api/runtime/config",
                payload,
                headers=ctrl_headers,
                timeout=3.0,
            )
            if code == 200:
                hw_runtime = collect_hardware_and_runtime(self.ojasrun_base)
                confirmed = hw_runtime.get("runtime") or {}
                non_omlx = engine_kind in ("llama_cpp", "strata_poly")
                conc_ok = (
                    "max_concurrent_requests" not in payload
                    or confirmed.get("max_concurrent_requests") == payload["max_concurrent_requests"]
                )
                runtime_applied = (
                    conc_ok
                    and (non_omlx or confirmed.get("paged_ssd_cache_enabled") == payload["paged_ssd_cache_enabled"])
                )
                if not runtime_applied:
                    runtime_apply_error = "OjasRun accepted config update, but /api/status did not confirm new values."
                elif confirmed.get("restart_required") is True and confirmed.get("state") == "running_managed":
                    # Engine-level knobs (e.g. DFlash-2) only take effect after a managed restart.
                    restart_code, _, restart_err = _loopback_post_json(
                        f"{self.ojasrun_base}/api/runtime/restart",
                        {},
                        headers=ctrl_headers,
                        timeout=120.0,
                    )
                    hw_runtime = collect_hardware_and_runtime(self.ojasrun_base)
                    if restart_code != 200:
                        runtime_apply_error = restart_err or f"Runtime restart failed (HTTP {restart_code})"
            else:
                runtime_apply_error = err or f"HTTP {code}"
        else:
            runtime_apply_error = "OjasRun gateway offline; saved recipe locally."

        # Run a bounded live probe strictly against the selected model
        probe: dict[str, Any] | None = None
        if run_probe:
            probe = self._run_live_probe(base_url, target_model)

        if probe and probe.get("ok"):
            status = "verified"
        elif not run_probe:
            status = "configured"
        else:
            status = "applied_unverified"

        receipt = {
            "id": f"opt-{uuid4().hex[:8]}",
            "created_at": _now_iso(),
            "model_id": target_model,
            "base_url": base_url,
            "techniques": chosen_techniques,
            "probe": probe,
            "runtime_applied": runtime_applied,
            "runtime_apply_error": runtime_apply_error,
            "status": status,
        }
        ensure_private_dir(self.receipts_dir)
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", target_model)[:48]
        receipt_path = self.receipts_dir / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{slug}.json"
        write_private_json(receipt_path, receipt)

        with path_lock(self.state_path):
            state = self._load_state()
            state["active_model_id"] = target_model
            state["active_techniques"] = chosen_techniques
            state["last_optimized_at"] = receipt["created_at"]
            self._save_state(state)

        self.audit.log(
            "llmop.optimize_applied",
            outcome=receipt["status"],
            target=target_model,
            details={
                "techniques": len(chosen_techniques),
                "runtime_applied": runtime_applied,
                "probe_ok": bool(probe and probe.get("ok")),
            },
        )
        return {
            "ok": status in {"verified", "configured"} or runtime_applied,
            "receipt": receipt,
            "optimization": self.get_optimization_state(hw_runtime),
            "before_after": self.get_before_after_report(hw_runtime),
        }

    @staticmethod
    def _run_live_probe(base_url: str, model_id: str) -> dict[str, Any]:
        safe_base = validate_loopback_url(base_url)
        # Check /models first with a short timeout so we never block on offline servers
        code, data, err = _loopback_get_json(f"{safe_base}/models", timeout=1.2)
        if code != 200:
            return {"ok": False, "reason": f"Endpoint not reachable ({err or f'HTTP {code}'})"}
        advertised = [
            str(m.get("id")) for m in (data.get("data") or []) if isinstance(m, dict) and m.get("id")
        ] if isinstance(data, dict) else []
        # Never probe a different model and report the result as model_id's verification.
        probe_model_id = model_id
        if advertised and probe_model_id not in advertised:
            short_id = model_id.rsplit("/", 1)[-1] if "/" in model_id else None
            if short_id and short_id in advertised:
                probe_model_id = short_id
            else:
                sample = ", ".join(advertised[:3])
                return {
                    "ok": False,
                    "reason": f"Selected model '{model_id}' is not currently served at {safe_base} (serving: {sample})",
                    "advertised_models": advertised[:10],
                }
        payload = {
            "model": probe_model_id,
            "messages": [{"role": "user", "content": "Reply with only: OK"}],
            "max_tokens": 16,
            "temperature": 0,
            "stream": False,
        }
        started = time.monotonic()
        try:
            req = Request(
                f"{safe_base}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=45.0) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
            elapsed_ms = round((time.monotonic() - started) * 1000, 1)
            usage = body.get("usage") if isinstance(body, dict) else {}
            comp = int((usage or {}).get("completion_tokens") or 0)
            return {
                "ok": True,
                "model_probed": probe_model_id,
                "latency_ms": elapsed_ms,
                "completion_tokens": comp or None,
                "tokens_per_second": round(comp / (elapsed_ms / 1000), 1) if comp > 0 and elapsed_ms > 0 else None,
            }
        except (HTTPError, URLError, OSError, TimeoutError, ValueError) as exc:
            return {"ok": False, "reason": redact_secrets(str(exc)[:180])}

    def get_before_after_report(self, hw_runtime: dict[str, Any] | None = None) -> dict[str, Any]:
        runtime = hw_runtime or collect_hardware_and_runtime(self.ojasrun_base)
        hw = runtime.get("hardware", {})
        active = self.active_endpoint(runtime)
        rows = [dict(r) for r in VERIFIED_M5_PRO_BEFORE_AFTER]
        is_reference_hw = hw.get("hw_model") == "Mac17,9" and (hw.get("total_ram_gb") or 0) >= 46
        is_reference_model = active["model_id"] == OJASRUN_BENCHMARK_MODEL
        reference_measurement = not (is_reference_hw and is_reference_model)
        provenance = (
            "Measured on Apple M5 Pro (48 GB) with Muse Glimmer 1.5 + OjasRun + LFM3-1.7B"
            if not reference_measurement
            else "Reference measurement from Apple M5 Pro (48 GB) · not yet measured on this host/model"
        )
        # Attach latest user-run live probe receipt strictly matching the active model
        latest_probe = None
        if active["model_id"] and self.receipts_dir.is_dir():
            match_ids = {active["model_id"], active["model_id"].rsplit("/", 1)[-1]}
            for path in sorted(self.receipts_dir.glob("*.json"), reverse=True):
                data = _safe_json(path)
                if (
                    isinstance(data, dict)
                    and data.get("model_id") in match_ids
                    and isinstance(data.get("probe"), dict)
                    and data["probe"].get("ok")
                ):
                    latest_probe = data
                    break
        return {
            "headline": "Apple M5 Pro Optimization Benchmark",
            "model_id": active["model_id"],
            "base_url": active["base_url"],
            "reference_measurement": reference_measurement,
            "provenance": provenance,
            "rows": rows,
            "latest_live_probe": latest_probe,
        }

    # --- Token Usage & Cloud Cost Equivalent Dashboard ---

    def collect_usage_dashboard(
        self,
        *,
        include_test_traces: bool = False,
        selected_cost_tier: str = "claude_sonnet",
    ) -> dict[str, Any]:
        total_requests = 0
        excluded_test_traces = 0
        prompt_tokens = 0
        completion_tokens = 0
        prefix_hits = 0
        tier1_offloads = 0
        ojasrun_saved_usd = 0.0
        latencies: list[float] = []
        by_model: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "requests": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "prefix_hits": 0,
                "latencies": [],
            }
        )
        by_day: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
        )

        # Prefer OjasRun Engine v1 usage aggregation API when online; fall back to read-only SQLite.
        used_engine_api = False
        code, engine_usage, _ = _loopback_get_json(
            f"{self.ojasrun_base}/api/v1/usage?days={USAGE_LOOKBACK_DAYS}&include_test={1 if include_test_traces else 0}",
            timeout=1.5,
        )
        if code == 200 and isinstance(engine_usage, dict) and "by_model" in engine_usage:
            used_engine_api = True
            total_requests = int(engine_usage.get("total_requests") or 0)
            excluded_test_traces = int(engine_usage.get("excluded_test_traces") or 0)
            prompt_tokens = int(engine_usage.get("prompt_tokens") or 0)
            completion_tokens = int(engine_usage.get("completion_tokens") or 0)
            prefix_hits = int(engine_usage.get("prefix_hits") or 0)
            med_lat = engine_usage.get("median_latency_ms")
            if isinstance(med_lat, (int, float)):
                latencies.append(float(med_lat))
            for mrow in engine_usage.get("by_model") or []:
                if not isinstance(mrow, dict):
                    continue
                mname = str(mrow.get("model") or "unknown")
                mreq = int(mrow.get("requests") or 0)
                m = by_model[mname]
                m["requests"] = mreq
                m["prompt_tokens"] = int(mrow.get("prompt_tokens") or 0)
                m["completion_tokens"] = int(mrow.get("completion_tokens") or 0)
                phr = mrow.get("prefix_hit_rate")
                if isinstance(phr, (int, float)) and mreq > 0:
                    m["prefix_hits"] = int(round(float(phr) * mreq))
                alat = mrow.get("avg_latency_ms")
                if isinstance(alat, (int, float)):
                    m["latencies"] = [float(alat)]
            for drow in engine_usage.get("daily") or []:
                if not isinstance(drow, dict):
                    continue
                day = str(drow.get("day") or "")[:10]
                if len(day) == 10:
                    by_day[day] = {
                        "requests": int(drow.get("requests") or 0),
                        "prompt_tokens": int(drow.get("prompt_tokens") or 0),
                        "completion_tokens": int(drow.get("completion_tokens") or 0),
                    }

        if not used_engine_api and OJASRUN_DB.is_file():
            cutoff_iso = (datetime.now(timezone.utc) - timedelta(days=USAGE_LOOKBACK_DAYS)).isoformat()[:10]
            try:
                conn = sqlite3.connect(f"file:{OJASRUN_DB}?mode=ro", uri=True)
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    """
                    SELECT created_at, resolved_model, selected_tier, prefix_hit,
                           latency_ms, prompt_tokens, completion_tokens, estimated_saved_usd
                    FROM traces
                    WHERE substr(created_at, 1, 10) >= ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (cutoff_iso, USAGE_MAX_ROWS),
                ).fetchall()
                conn.close()
                for row in rows:
                    model = str(row["resolved_model"] or "unknown")
                    if not include_test_traces and model.lower().startswith("test-"):
                        excluded_test_traces += 1
                        continue
                    total_requests += 1
                    p_tok = int(row["prompt_tokens"] or 0)
                    c_tok = int(row["completion_tokens"] or 0)
                    prompt_tokens += p_tok
                    completion_tokens += c_tok
                    if int(row["prefix_hit"] or 0) == 1:
                        prefix_hits += 1
                        by_model[model]["prefix_hits"] += 1
                    if str(row["selected_tier"] or "") == "tier1_fast":
                        tier1_offloads += 1
                    if isinstance(row["estimated_saved_usd"], (int, float)):
                        ojasrun_saved_usd += float(row["estimated_saved_usd"])
                    lat = row["latency_ms"]
                    if isinstance(lat, (int, float)) and lat >= 0:
                        latencies.append(float(lat))
                        by_model[model]["latencies"].append(float(lat))
                    m = by_model[model]
                    m["requests"] += 1
                    m["prompt_tokens"] += p_tok
                    m["completion_tokens"] += c_tok
                    day = str(row["created_at"] or "")[:10]
                    if len(day) == 10:
                        by_day[day]["requests"] += 1
                        by_day[day]["prompt_tokens"] += p_tok
                        by_day[day]["completion_tokens"] += c_tok
            except sqlite3.Error:
                pass

        # Compute transparent cloud serving cost equivalents for every tier
        valid_tier_ids = {t["id"] for t in CLOUD_COST_TIERS}
        effective_tier = selected_cost_tier if selected_cost_tier in valid_tier_ids else "claude_sonnet"
        cost_tiers: list[dict[str, Any]] = []
        selected_equiv = 0.0
        for tier in CLOUD_COST_TIERS:
            equiv = (
                (prompt_tokens / 1_000_000.0) * tier["input_per_1m_usd"]
                + (completion_tokens / 1_000_000.0) * tier["output_per_1m_usd"]
            )
            item = {**tier, "equivalent_usd": round(equiv, 4)}
            cost_tiers.append(item)
            if tier["id"] == effective_tier:
                selected_equiv = equiv

        sonnet = next(t for t in CLOUD_COST_TIERS if t["id"] == "claude_sonnet")
        model_rows: list[dict[str, Any]] = []
        for model_name, agg in sorted(
            by_model.items(),
            key=lambda kv: (kv[1]["prompt_tokens"] + kv[1]["completion_tokens"]),
            reverse=True,
        ):
            lats = agg["latencies"]
            equiv_usd = (
                (agg["prompt_tokens"] / 1_000_000.0) * sonnet["input_per_1m_usd"]
                + (agg["completion_tokens"] / 1_000_000.0) * sonnet["output_per_1m_usd"]
            )
            model_rows.append(
                {
                    "model": model_name,
                    "requests": agg["requests"],
                    "prompt_tokens": agg["prompt_tokens"],
                    "completion_tokens": agg["completion_tokens"],
                    "total_tokens": agg["prompt_tokens"] + agg["completion_tokens"],
                    "avg_latency_ms": round(sum(lats) / len(lats), 1) if lats else None,
                    "prefix_hit_rate": round(agg["prefix_hits"] / agg["requests"], 3) if agg["requests"] > 0 else None,
                    "sonnet_equivalent_usd": round(equiv_usd, 4),
                }
            )

        daily_points: list[dict[str, Any]] = []
        today = datetime.now(timezone.utc).date()
        for offset in range(29, -1, -1):
            day = (today - timedelta(days=offset)).isoformat()
            d = by_day.get(day, {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0})
            equiv_usd = (
                (d["prompt_tokens"] / 1_000_000.0) * sonnet["input_per_1m_usd"]
                + (d["completion_tokens"] / 1_000_000.0) * sonnet["output_per_1m_usd"]
            )
            daily_points.append(
                {
                    "date": day,
                    "requests": d["requests"],
                    "total_tokens": d["prompt_tokens"] + d["completion_tokens"],
                    "sonnet_equivalent_usd": round(equiv_usd, 4),
                }
            )

        return {
            "total_requests": total_requests,
            "excluded_test_traces": excluded_test_traces,
            "include_test_traces": include_test_traces,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prefix_hits": prefix_hits,
            "prefix_hit_rate": round(prefix_hits / total_requests, 3) if total_requests > 0 else None,
            "tier1_offload_count": tier1_offloads,
            "tier1_offload_share": round(tier1_offloads / total_requests, 3) if total_requests > 0 else None,
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
            "median_latency_ms": round(statistics.median(latencies), 1) if latencies else None,
            "local_api_spend_usd": 0.0,
            "ojasrun_recorded_saved_usd": round(ojasrun_saved_usd, 4),
            "selected_cost_tier": effective_tier,
            "selected_equivalent_usd": round(selected_equiv, 4),
            "cost_tiers": cost_tiers,
            "rate_card_date": RATE_CARD_DATE,
            "by_model": model_rows,
            "daily": daily_points,
            "source_db": str(OJASRUN_DB),
            "source_db_present": OJASRUN_DB.is_file(),
        }

    def build_dashboard(self, *, include_test_traces: bool = False) -> dict[str, Any]:
        hw_runtime = collect_hardware_and_runtime(self.ojasrun_base)
        usage = self.collect_usage_dashboard(include_test_traces=include_test_traces)
        before_after = self.get_before_after_report(hw_runtime)
        optimization = self.get_optimization_state(hw_runtime)
        models = self.discover_local_models(hw_runtime)
        return {
            "hardware_runtime": hw_runtime,
            "active_endpoint": self.active_endpoint(hw_runtime),
            "before_after": before_after,
            "usage": usage,
            "optimization": optimization,
            "local_models_count": len(models),
        }
