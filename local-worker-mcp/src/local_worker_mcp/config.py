"""Configuration and upfront token-budget partitioning for local-worker-mcp."""

from __future__ import annotations

import math
import os
import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

DEFAULT_CONFIG_PATH = Path.home() / ".local-worker" / "config.toml"
DEFAULT_DB_PATH = Path.home() / ".local-worker" / "state.db"
DEFAULT_LOCK_DIR = Path.home() / ".local-worker" / "locks"
DEFAULT_LOG_PATH = Path.home() / ".local-worker" / "server.log"
PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent


def _parse_dotenv(dotenv_path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines (with optional export prefix and quotes) from a .env file."""
    parsed: dict[str, str] = {}
    if not dotenv_path.exists() or not dotenv_path.is_file():
        return parsed
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].strip()
        if key:
            parsed[key] = val
    return parsed


def estimate_tokens(text: str) -> int:
    """Conservatively estimate token count without external tokenizer downloads."""
    if not text:
        return 0
    return math.ceil(len(text) / 3.5)


def truncate_to_token_budget(text: str, max_tokens: int) -> str:
    """Truncate text to fit conservatively inside `max_tokens`."""
    if max_tokens <= 0:
        return ""
    max_chars = int(max_tokens * 3.5)
    if len(text) <= max_chars:
        return text
    suffix = "\n... [truncated]"
    keep = max(0, max_chars - len(suffix))
    return text[:keep] + suffix


class WorkerConfig(BaseModel):
    """Runtime settings for local-worker-mcp."""

    base_url: str = Field(default="http://127.0.0.1:8080/v1")
    model: str = Field(default="mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit")
    api_key: str = Field(default="local")
    db_path: Path = Field(default=DEFAULT_DB_PATH)
    lock_dir: Path = Field(default=DEFAULT_LOCK_DIR)
    log_path: Path = Field(default=DEFAULT_LOG_PATH)

    reasoning_off: bool = Field(default=True)
    temperature: float = Field(default=0.0)
    max_tokens: int = Field(default=2048)
    request_timeout_sec: float = Field(default=120.0)

    # Retrieval & Arm 0 / Arm 1 control
    retrieval_enabled: bool = Field(default=True)
    retrieval_top_k: int = Field(default=2)
    retrieval_min_token_coverage: float = Field(default=0.25)
    retrieval_max_delta_tokens: int = Field(default=200)

    # Upfront 12,000-token budget partition
    max_total_input_tokens: int = Field(default=12000)
    max_base_input_tokens: int = Field(default=7500)
    max_rescue_tokens: int = Field(default=1500)
    max_retry_feedback_tokens: int = Field(default=2500)
    safety_margin_tokens: int = Field(default=500)

    # Phase 2 LoRA gate constants
    phase2_min_rescues: int = Field(default=200)
    phase2_plateau_pp: float = Field(default=2.0)

    prompt_template_version: str = Field(default="v1")

    @classmethod
    def load(cls, config_path: Path | None = None) -> WorkerConfig:
        """Load config from optional TOML file, overridden by environment variables."""
        data: dict[str, Any] = {}
        cfg_file = config_path or Path(
            os.environ.get("LOCAL_WORKER_CONFIG_PATH", str(DEFAULT_CONFIG_PATH))
        )
        if cfg_file.exists():
            with cfg_file.open("rb") as f:
                raw = tomllib.load(f)
            if isinstance(raw.get("worker"), dict):
                data.update(raw["worker"])
            else:
                data.update(raw)

        env_map: dict[str, tuple[str, Any]] = {
            "LOCAL_WORKER_BASE_URL": ("base_url", str),
            "LOCAL_WORKER_MODEL": ("model", str),
            "LOCAL_WORKER_API_KEY": ("api_key", str),
            "LOCAL_WORKER_DB_PATH": ("db_path", Path),
            "LOCAL_WORKER_LOCK_DIR": ("lock_dir", Path),
            "LOCAL_WORKER_LOG_PATH": ("log_path", Path),
            "LOCAL_WORKER_REASONING_OFF": (
                "reasoning_off",
                lambda v: v.strip().lower() in {"1", "true", "yes", "on"},
            ),
            "LOCAL_WORKER_TEMPERATURE": ("temperature", float),
            "LOCAL_WORKER_MAX_TOKENS": ("max_tokens", int),
            "LOCAL_WORKER_REQUEST_TIMEOUT_SEC": ("request_timeout_sec", float),
            "LOCAL_WORKER_RETRIEVAL_ENABLED": (
                "retrieval_enabled",
                lambda v: v.strip().lower() in {"1", "true", "yes", "on"},
            ),
            "LOCAL_WORKER_RETRIEVAL_TOP_K": ("retrieval_top_k", int),
            "LOCAL_WORKER_RETRIEVAL_MIN_COVERAGE": ("retrieval_min_token_coverage", float),
        }
        # Load .env from package root then cwd (without overriding real shell os.environ)
        merged_env: dict[str, str] = {}
        for candidate in (PACKAGE_ROOT / ".env", Path.cwd() / ".env"):
            merged_env.update(_parse_dotenv(candidate))
        merged_env.update(os.environ)

        for env_key, (field_name, caster) in env_map.items():
            val = merged_env.get(env_key)
            if val is not None and val != "":
                data[field_name] = caster(val)

        return cls(**data)
