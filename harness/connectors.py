"""One-click connector registry and live health verification for macOS agents.

Supports:
  - opencode      (/opt/homebrew/bin/opencode) — isolated XDG temp dir, ephemeral serve health check
  - pi            (~/.local/bin/pi) — isolated PI_CODING_AGENT_DIR, RPC get_state probe
  - openbot       (/Applications/OpenBot.app) — loopback automation REST + MCP grant/revoke
  - claude        (~/.local/bin/claude) — CLI detection + project-scoped .mcp.json install/restore
  - hermes        (/Applications/Hermes Agent.app / ~/.local/bin/hermes) — detection + ACP/MCP config
  - local-models  (profiles/*.json + loopback OpenAI-compatible endpoints)

Secrets (such as OpenBot's automation token) are read strictly in memory for
loopback requests and are never persisted, logged, or returned to callers.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import socket
import sqlite3
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .security import (
    AuditLogger,
    ensure_private_dir,
    path_lock,
    redact_secrets,
    validate_loopback_url,
    validate_workspace_path,
    write_atomic_json,
    write_private_json,
)

_AGENT_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_CONNECTOR_CACHE_TTL_SECONDS = 6.0


class _NoRedirectHandler(HTTPRedirectHandler):
    """Refuse HTTP 3xx redirects so loopback Bearer tokens cannot leak."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        return None


_LOOPBACK_OPENER = build_opener(_NoRedirectHandler)

CONNECTOR_IDS = ("opencode", "pi", "openbot", "claude", "hermes", "local-models")
DEFAULT_LOCAL_MODEL_ENDPOINTS = (
    ("OjasRun Gateway", "http://127.0.0.1:8765/v1"),
    ("LFM3-1.7B Helper", "http://127.0.0.1:18173/v1"),
    ("mlx / vLLM", "http://127.0.0.1:8080/v1"),
    ("Ollama", "http://127.0.0.1:11434/v1"),
    ("LM Studio", "http://127.0.0.1:1234/v1"),
    ("Local API", "http://127.0.0.1:8000/v1"),
)
OPENBOT_APP = Path("/Applications/OpenBot.app")
OPENBOT_SUPPORT = Path.home() / "Library" / "Application Support" / "OpenBot"
HERMES_APP = Path("/Applications/Hermes Agent.app")
MCP_GRANT_NAME = "mac-agent-harness"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _find_executable(name: str, extra_candidates: tuple[Path, ...] = ()) -> Path | None:
    found = shutil.which(name)
    if found:
        return Path(found)
    for candidate in extra_candidates:
        if candidate.exists():
            return candidate
    return None


def _run_quick(
    argv: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    timeout: float = 5.0,
) -> tuple[int | None, str, str, str | None]:
    """Run a short probe command safely, classifying EPERM/TCC explicitly."""
    try:
        proc = subprocess.run(
            argv,
            env=env,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip(), None
    except PermissionError as exc:
        return None, "", "", f"permission_required: {exc}"
    except OSError as exc:
        if exc.errno in {1, 13}:
            return None, "", "", f"permission_required: {exc}"
        return None, "", "", f"os_error: {exc}"
    except subprocess.TimeoutExpired:
        return None, "", "", "timeout"


def _loopback_get_json(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 1.5,
) -> tuple[int | None, Any, str | None]:
    safe_url = validate_loopback_url(url)
    req = Request(safe_url, headers=headers or {}, method="GET")
    try:
        with _LOOPBACK_OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw), None
            except ValueError:
                return resp.status, raw, None
    except HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return exc.code, None, redact_secrets(raw[:240] or f"HTTP {exc.code}")
    except (URLError, OSError, TimeoutError, ValueError) as exc:
        return None, None, redact_secrets(str(exc)[:200])


def _loopback_post_json(
    url: str,
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[int | None, Any, str | None]:
    safe_url = validate_loopback_url(url)
    data = json.dumps(body).encode("utf-8")
    merged = {"Content-Type": "application/json", **(headers or {})}
    req = Request(safe_url, data=data, headers=merged, method="POST")
    try:
        with _LOOPBACK_OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw), None
            except ValueError:
                return resp.status, raw, None
    except HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return exc.code, None, redact_secrets(raw[:240] or f"HTTP {exc.code}")
    except (URLError, OSError, TimeoutError, ValueError) as exc:
        return None, None, redact_secrets(str(exc)[:200])


def _first_line(text: str) -> str | None:
    for line in (text or "").splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned[:160]
    return None


def _plist_value(app_bundle: Path, key: str) -> str | None:
    plist = app_bundle / "Contents" / "Info.plist"
    if not plist.is_file():
        return None
    code, out, _, err = _run_quick(["defaults", "read", str(plist), key], timeout=2.0)
    if code == 0 and not err and out:
        return out.strip()
    return None


_COMMIT_HASH_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)
OPENCODE_CONFIG_PATH = Path.home() / ".config" / "opencode" / "opencode.jsonc"
OPENBOT_DB_PATH = OPENBOT_SUPPORT / "openbot.db"


def _strip_jsonc_comments(text: str) -> str:
    """Strip // and /* */ comments while preserving string literals (e.g., URLs)."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_str = False
    escape = False
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    cleaned = "".join(out)
    # Remove simple trailing commas before } or ]
    return re.sub(r",\s*([}\]])", r"\1", cleaned)


def _parse_jsonc(text: str) -> tuple[dict[str, Any], bool]:
    """Parse JSON or JSONC. Returns (dict, had_comments)."""
    try:
        parsed = json.loads(text)
        return (parsed if isinstance(parsed, dict) else {}), False
    except ValueError:
        stripped = _strip_jsonc_comments(text)
        parsed = json.loads(stripped)
        return (parsed if isinstance(parsed, dict) else {}), True


class ConnectorRegistry:
    """Manages discovery, one-click connection, testing, and disconnection."""

    def __init__(
        self,
        *,
        workspace: Path,
        state_dir: Path,
        audit: AuditLogger | None = None,
        active_endpoint_provider: Callable[[], dict[str, Any]] | None = None,
        provider_descriptor_provider: Callable[[], dict[str, Any] | None] | None = None,
        opencode_config_path: Path | None = None,
        openbot_db_path: Path | None = None,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.state_dir = Path(state_dir).resolve()
        self.connectors_dir = self.state_dir / "connectors"
        self.state_path = self.connectors_dir / "state.json"
        self.audit = audit or AuditLogger(self.state_dir)
        self._active_endpoint_provider = active_endpoint_provider
        self._provider_descriptor_provider = provider_descriptor_provider
        self.opencode_config_path = opencode_config_path or OPENCODE_CONFIG_PATH
        self.openbot_db_path = openbot_db_path or OPENBOT_DB_PATH
        self._cache_lock = threading.Lock()
        self._cache_ts: float = 0.0
        self._cache_items: list[dict[str, Any]] | None = None

    def _invalidate_cache(self) -> None:
        with self._cache_lock:
            self._cache_ts = 0.0
            self._cache_items = None

    def _load_state(self) -> dict[str, Any]:
        with path_lock(self.state_path):
            if not self.state_path.is_file():
                return {"version": 1, "connectors": {}, "custom_endpoints": []}
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data.setdefault("version", 1)
                    data.setdefault("connectors", {})
                    data.setdefault("custom_endpoints", [])
                    return data
            except (OSError, ValueError):
                pass
            return {"version": 1, "connectors": {}, "custom_endpoints": []}

    def _save_state(self, state: dict[str, Any]) -> None:
        with path_lock(self.state_path):
            write_private_json(self.state_path, state)

    def _update_connector_state(self, connector_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        with path_lock(self.state_path):
            state = self._load_state()
            current = dict(state["connectors"].get(connector_id, {}))
            current.update(patch)
            state["connectors"][connector_id] = current
            self._save_state(state)
            self._invalidate_cache()
            return current

    def _active_endpoint_defaults(self) -> tuple[str, str]:
        if self._active_endpoint_provider is not None:
            try:
                ep = self._active_endpoint_provider() or {}
                url = str(ep.get("base_url") or "").strip()
                mid = str(ep.get("model_id") or "").strip()
                if url and mid:
                    return validate_loopback_url(url), mid
                if url:
                    return validate_loopback_url(url), ""
            except (ValueError, OSError):
                pass
        return "http://127.0.0.1:8765/v1", ""

    def _provider_descriptor(self) -> dict[str, Any] | None:
        if self._provider_descriptor_provider is not None:
            try:
                desc = self._provider_descriptor_provider()
                if isinstance(desc, dict) and desc.get("openai_base_url"):
                    return desc
            except Exception:
                pass
        url, mid = self._active_endpoint_defaults()
        if not mid:
            return None
        return {
            "active_model": mid,
            "engine_kind": "omlx",
            "openai_base_url": url,
            "anthropic_base_url": url.removesuffix("/v1"),
            "context_limit": 65536,
            "output_limit": 16384,
            "is_vlm": False,
            "vision_enabled": False,
            "supports_tools": True,
            "verified": False,
            "registered_models": [],
        }

    def _inspect_opencode_drift(self, descriptor: dict[str, Any] | None) -> tuple[str, list[str]]:
        if not self.opencode_config_path.is_file():
            return "not_configured", []
        if descriptor is None or not descriptor.get("active_model"):
            return "not_configured", []
        try:
            data, _had_comments = _parse_jsonc(self.opencode_config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return "action_required", [f"Could not parse opencode.jsonc: {str(exc)[:120]}"]
        providers = data.get("provider")
        if not isinstance(providers, dict) or "ojasrun-local" not in providers:
            return "not_configured", ["ojasrun-local provider is not configured in opencode.jsonc."]
        prov = providers["ojasrun-local"]
        if not isinstance(prov, dict):
            return "drifted", ["ojasrun-local provider entry is malformed."]
        drift: list[str] = []
        opts = prov.get("options") if isinstance(prov.get("options"), dict) else {}
        expected_url = str(descriptor.get("openai_base_url") or "")
        if expected_url and opts.get("baseURL") != expected_url:
            drift.append(f"baseURL is {opts.get('baseURL')!r} (expected {expected_url!r})")
        models = prov.get("models") if isinstance(prov.get("models"), dict) else {}
        active_model = str(descriptor.get("active_model") or "")
        if "active" not in models or not isinstance(models.get("active"), dict) or models["active"].get("id") != "ojasrun/active":
            drift.append("Missing strict alias 'active' -> 'ojasrun/active'.")
        else:
            exp_ctx = int(descriptor.get("context_limit") or 65536)
            got_ctx = (models["active"].get("limit") or {}).get("context")
            if got_ctx != exp_ctx:
                drift.append(f"active context limit is {got_ctx} (expected {exp_ctx}).")
            exp_input = ["text", "image"] if (descriptor.get("is_vlm") and descriptor.get("vision_enabled")) else ["text"]
            got_input = (models["active"].get("modalities") or {}).get("input")
            if got_input != exp_input:
                drift.append(f"active modalities.input is {got_input} (expected {exp_input}).")
        for key, entry in models.items():
            if isinstance(entry, dict):
                eid = str(entry.get("id") or "")
                if _COMMIT_HASH_RE.fullmatch(key) or _COMMIT_HASH_RE.fullmatch(eid):
                    drift.append(f"Stale commit-hash model entry present: {key}.")
        reg_models = descriptor.get("registered_models") or []
        for rec in reg_models:
            if isinstance(rec, dict) and rec.get("verified") and rec.get("slug"):
                slug = str(rec["slug"])
                if slug not in models:
                    drift.append(f"Verified model missing from opencode.jsonc: {rec.get('model_id')}.")
        if active_model and not any(isinstance(e, dict) and e.get("id") == active_model for e in models.values()):
            drift.append(f"Active model '{active_model}' not listed in opencode.jsonc.")
        if drift:
            return "drifted", drift
        return "synced", []

    def _sync_opencode_from_descriptor(self, descriptor: dict[str, Any]) -> dict[str, Any]:
        """Single JSONC-safe OpenCode writer: append verified models, prune dead/hash entries."""
        oc_path = self.opencode_config_path
        oc_path.parent.mkdir(parents=True, exist_ok=True)
        raw_data: dict[str, Any] = {}
        backup_path: str | None = None
        had_comments = False
        if oc_path.is_file():
            raw_text = oc_path.read_text(encoding="utf-8")
            raw_data, had_comments = _parse_jsonc(raw_text)
            backup_dir = ensure_private_dir(self.connectors_dir / "opencode" / "backups")
            backup_file = backup_dir / f"opencode.jsonc.{int(time.time())}.bak"
            backup_file.write_text(raw_text, encoding="utf-8")
            os.chmod(backup_file, 0o600)
            backup_path = str(backup_file)

        providers = raw_data.setdefault("provider", {})
        if not isinstance(providers, dict):
            providers = {}
            raw_data["provider"] = providers
        providers.pop("casloom-local", None)

        active_model = str(descriptor.get("active_model") or "")
        engine_label = {
            "llama_cpp": "llama-server",
            "strata_poly": "Strata Poly (DFlash-2)",
        }.get(str(descriptor.get("engine_kind") or "omlx"), "oMLX")
        ctx_limit = int(descriptor.get("context_limit") or 65536)
        out_limit = int(descriptor.get("output_limit") or 16384)
        base_url = validate_loopback_url(str(descriptor.get("openai_base_url") or "http://127.0.0.1:8765/v1"))
        active_input = (
            ["text", "image"]
            if (descriptor.get("is_vlm") and descriptor.get("vision_enabled"))
            else ["text"]
        )

        # Keep existing valid non-hash entries whose local paths still exist, then append registry.
        existing_models = (
            providers["ojasrun-local"].get("models")
            if isinstance(providers.get("ojasrun-local"), dict)
            and isinstance(providers["ojasrun-local"].get("models"), dict)
            else {}
        )
        models: dict[str, Any] = {}
        reg_models = descriptor.get("registered_models") or []
        reg_by_slug: dict[str, dict[str, Any]] = {}
        for rec in reg_models:
            if not isinstance(rec, dict):
                continue
            mid = str(rec.get("model_id") or "")
            slug = str(rec.get("slug") or "")
            mpath = str(rec.get("model_path") or "")
            if not mid or not slug or _COMMIT_HASH_RE.fullmatch(mid) or _COMMIT_HASH_RE.fullmatch(slug):
                continue
            if mpath and not Path(mpath).expanduser().exists():
                continue
            reg_by_slug[slug] = rec

        for key, entry in existing_models.items():
            if key in ("active", "local-only", "auto") or not isinstance(entry, dict):
                continue
            eid = str(entry.get("id") or "")
            if _COMMIT_HASH_RE.fullmatch(key) or _COMMIT_HASH_RE.fullmatch(eid):
                continue
            models[key] = entry

        # Append / refresh every registered verified model
        for slug, rec in reg_by_slug.items():
            if slug in ("active", "local-only", "auto"):
                continue
            rec_eng = {
                "llama_cpp": "llama-server",
                "strata_poly": "Strata Poly (DFlash-2)",
            }.get(str(rec.get("engine") or "omlx"), "oMLX")
            rec_input = (
                ["text", "image"]
                if (rec.get("is_vlm") and rec.get("vision_enabled"))
                else ["text"]
            )
            models[slug] = {
                "id": str(rec["model_id"]),
                "name": f"OjasRun {rec['model_id']} ({rec_eng})",
                "tool_call": bool(rec.get("supports_tools", True)),
                "modalities": {"input": rec_input, "output": ["text"]},
                "limit": {
                    "context": int(rec.get("context_length") or ctx_limit),
                    "output": int(rec.get("output_limit") or out_limit),
                },
            }

        # Ensure current active model also has a direct entry
        if active_model and not _COMMIT_HASH_RE.fullmatch(active_model):
            active_slug = re.sub(r"[^a-z0-9.]+", "-", active_model.lower()).strip("-")
            if active_slug and active_slug not in ("active", "local-only", "auto") and active_slug not in models:
                models[active_slug] = {
                    "id": active_model,
                    "name": f"OjasRun {active_model} ({engine_label})",
                    "tool_call": True,
                    "modalities": {"input": active_input, "output": ["text"]},
                    "limit": {"context": ctx_limit, "output": out_limit},
                }

        models["active"] = {
            "id": "ojasrun/active",
            "name": f"OjasRun Active ({active_model} · {engine_label})",
            "tool_call": True,
            "modalities": {"input": active_input, "output": ["text"]},
            "limit": {"context": ctx_limit, "output": out_limit},
        }
        models["local-only"] = {
            "id": "ojasrun/local-only",
            "name": f"OjasRun Local-Only ({active_model} · {engine_label})",
            "tool_call": True,
            "modalities": {"input": active_input, "output": ["text"]},
            "limit": {"context": ctx_limit, "output": out_limit},
        }
        models["auto"] = {
            "id": "ojasrun/auto",
            "name": f"OjasRun Auto Cascade ({active_model})",
            "tool_call": True,
            "modalities": {"input": active_input, "output": ["text"]},
            "limit": {"context": ctx_limit, "output": out_limit},
        }

        providers["ojasrun-local"] = {
            "name": f"OjasRun Local Gateway ({active_model})",
            "npm": "@ai-sdk/openai-compatible",
            "options": {
                "baseURL": base_url,
                "apiKey": "ojasrun-local",
                "timeout": 900000,
            },
            "models": models,
        }
        write_atomic_json(oc_path, raw_data, chmod_parent=False, file_mode=0o644)
        return {
            "synced": True,
            "path": str(oc_path),
            "backup_path": backup_path,
            "had_comments": had_comments,
            "model_count": len(models),
            "active_model": active_model,
        }

    def _inspect_openbot_drift(self, descriptor: dict[str, Any] | None) -> tuple[str, list[str]]:
        if not self.openbot_db_path.is_file():
            return "not_configured", []
        active_model = str((descriptor or {}).get("active_model") or "")
        if not active_model:
            return "not_configured", []
        drift: list[str] = []
        try:
            conn = sqlite3.connect(f"file:{self.openbot_db_path}?mode=ro", uri=True, timeout=1.0)
            try:
                conn.execute("PRAGMA busy_timeout=1000;")
                rows = conn.execute(
                    "SELECT agent_id, model, agent_json FROM projection_agents LIMIT 20"
                ).fetchall()
            finally:
                conn.close()
        except (sqlite3.Error, OSError):
            return "action_required", ["Could not read OpenBot agent DB (read-only). Check OpenBot status."]
        active_slug = re.sub(r"[^a-z0-9.]+", "-", active_model.lower()).strip("-")
        expected_refs = {
            "ojasrun-local/active",
            "ojasrun-local/local-only",
            f"ojasrun-local/{active_slug}",
            active_model,
        }
        local_agents = 0
        for _aid, model_col, agent_json in rows:
            m = str(model_col or "")
            name = "Agent"
            try:
                parsed = json.loads(agent_json) if agent_json else {}
                if isinstance(parsed, dict) and parsed.get("name"):
                    name = str(parsed["name"])
            except ValueError:
                pass
            if "ojasrun" in m.lower() or "local" in m.lower():
                local_agents += 1
                if m not in expected_refs:
                    drift.append(f"{name} uses '{m}' (active is '{active_model}'). Select in OpenBot UI.")
        if drift:
            return "drifted", drift
        if local_agents > 0:
            return "synced", []
        return "not_configured", []

    def _local_worker_mcp_config(self) -> dict[str, Any]:
        mcp_root = self.workspace / "local-worker-mcp"
        uv = _find_executable("uv", (Path.home() / ".local/bin/uv",))
        if uv and mcp_root.is_dir():
            return {
                "mcpServers": {
                    "local-worker": {
                        "command": str(uv),
                        "args": ["run", "--directory", str(mcp_root), "local-worker", "serve"],
                    }
                }
            }
        return {
            "mcpServers": {
                "local-worker": {
                    "command": "python3",
                    "args": ["-m", "local_worker_mcp.cli", "serve"],
                }
            }
        }

    # --- Detection helpers ---

    def _detect_opencode(self, saved: dict[str, Any]) -> dict[str, Any]:
        binary = _find_executable(
            "opencode",
            (Path("/opt/homebrew/bin/opencode"), Path.home() / ".local/bin/opencode"),
        )
        sandbox_exec = shutil.which("sandbox-exec")
        version: str | None = None
        note: str | None = None
        status = "not_installed"
        if binary is not None:
            status = "detected"
            with tempfile.TemporaryDirectory(prefix="mah-opencode-probe-") as tmp:
                tmp_path = Path(tmp)
                env = self._isolated_opencode_env(tmp_path)
                code, out, err, run_err = _run_quick([str(binary), "--version"], env=env, timeout=4.0)
                if run_err and run_err.startswith("permission_required"):
                    status = "permission_required"
                    note = "macOS denied executing opencode. Check Privacy & Security or reinstall via Homebrew."
                elif code == 0:
                    version = _first_line(out)
                elif err:
                    note = _first_line(redact_secrets(err))
            if (saved.get("verified") or saved.get("connected")) and status == "detected":
                status = "verified"
            if sandbox_exec is None and status in {"detected", "verified"}:
                note = "macOS sandbox-exec unavailable; write containment is required for runs."
        desc = self._provider_descriptor()
        sync_state, drift_details = self._inspect_opencode_drift(desc)
        return {
            "id": "opencode",
            "name": "OpenCode",
            "role": "harness",
            "category": "coding_agent",
            "protocol": "OpenCode JSONC + Sandbox",
            "description": "Appends every verified OjasRun model into opencode.jsonc and verifies sandbox-exec isolation.",
            "status": status,
            "sync_state": sync_state,
            "drift_details": drift_details,
            "detected": binary is not None,
            "connected": sync_state == "synced",
            "executable_path": str(binary) if binary else None,
            "app_path": None,
            "version": version,
            "isolation": "sandbox-exec + isolated XDG" if sandbox_exec else "sandbox-exec missing",
            "can_launch": False,
            "can_dispatch": False,
            "last_checked": saved.get("last_checked"),
            "last_error": saved.get("last_error"),
            "remediation": self._remediation_for("opencode", status, note),
            "capabilities": ["sandboxed_runs", "tool_calling", "mcp_config", "config_sync"],
            "config_snippet": json.dumps(self._local_worker_mcp_config(), indent=2),
            "metadata": {
                "sandbox_exec": sandbox_exec is not None,
                "isolated_xdg": True,
                "health_latency_ms": saved.get("health_latency_ms"),
                "opencode_config_path": str(self.opencode_config_path),
            },
        }

    def _detect_pi(self, saved: dict[str, Any]) -> dict[str, Any]:
        binary = _find_executable(
            "pi",
            (Path.home() / ".local/bin/pi", Path.home() / ".pi/agent/bin/pi"),
        )
        user_pi_dir = Path.home() / ".pi/agent"
        isolated_dir = self.connectors_dir / "pi" / "agent-dir"
        version: str | None = None
        status = "not_installed"
        note: str | None = None
        if binary is not None:
            status = "detected"
            env = {
                "PATH": os.environ.get("PATH", "/opt/homebrew/bin:/usr/bin:/bin"),
                "HOME": str(Path.home()),
                "PI_OFFLINE": "1",
            }
            code, out, err, run_err = _run_quick([str(binary), "--version"], env=env, timeout=4.0)
            if run_err and run_err.startswith("permission_required"):
                status = "permission_required"
                note = (
                    "Execution of ~/.pi/agent/bin/pi was denied by the current sandbox. "
                    "Launch the packaged MacAgentHarness.app directly or grant access in System Settings."
                )
            elif code == 0:
                version = _first_line(out)
                if saved.get("connected") and isolated_dir.is_dir():
                    status = "connected"
            elif run_err:
                note = run_err
            elif err:
                note = _first_line(redact_secrets(err))
        desc = self._provider_descriptor()
        pi_sync_state = "not_configured"
        pi_drift: list[str] = []
        if (isolated_dir / "models.json").is_file() and desc and desc.get("active_model"):
            try:
                pi_models_cfg = json.loads((isolated_dir / "models.json").read_text(encoding="utf-8"))
                prov = (pi_models_cfg.get("providers") or {}).get("mac_harness_local") or {}
                plist = prov.get("models") or []
                ids = {str(m.get("id")) for m in plist if isinstance(m, dict)}
                if "ojasrun/active" in ids and str(desc["active_model"]) in ids:
                    pi_sync_state = "synced"
                else:
                    pi_sync_state = "drifted"
                    pi_drift.append(f"Pi config missing 'ojasrun/active' or '{desc['active_model']}'.")
            except (OSError, ValueError):
                pi_sync_state = "drifted"
                pi_drift.append("Could not parse Pi models.json.")
        return {
            "id": "pi",
            "name": "Pi Coding Agent",
            "role": "harness",
            "category": "coding_agent",
            "protocol": "Pi JSONL RPC (stdio)",
            "description": "Long-lived JSONL RPC coding agent wrapped in an isolated PI_CODING_AGENT_DIR and sandbox-exec.",
            "status": status,
            "sync_state": pi_sync_state,
            "drift_details": pi_drift,
            "detected": binary is not None,
            "connected": bool(saved.get("connected")) and status == "connected",
            "executable_path": str(binary) if binary else None,
            "app_path": None,
            "version": version,
            "isolation": "PI_CODING_AGENT_DIR (0700) + PI_OFFLINE=1",
            "can_launch": False,
            "can_dispatch": False,
            "last_checked": saved.get("last_checked"),
            "last_error": saved.get("last_error"),
            "remediation": self._remediation_for("pi", status, note),
            "capabilities": ["rpc_runs", "tool_calling", "offline_local_models", "config_sync"],
            "config_snippet": json.dumps(
                {
                    "PI_CODING_AGENT_DIR": str(isolated_dir),
                    "PI_OFFLINE": "1",
                    "mode": "rpc",
                    "args": ["--mode", "rpc", "--no-session"],
                },
                indent=2,
            ),
            "metadata": {
                "user_pi_dir_exists": user_pi_dir.is_dir(),
                "isolated_agent_dir": str(isolated_dir),
                "isolated_configured": (isolated_dir / "settings.json").is_file(),
                "rpc_verified": saved.get("rpc_verified", False),
                "endpoint_reachable": saved.get("endpoint_reachable"),
                "model_served": saved.get("model_served"),
                "base_url": saved.get("base_url"),
                "model": saved.get("model"),
            },
        }

    def _read_openbot_automation(self) -> tuple[str | None, str | None, str | None]:
        """Read OpenBot automation URL and Bearer token into memory only.

        Returns (url, token, error). Never persist or return the token.
        """
        folder = Path(os.environ.get("OPENBOT_AUTOMATION_DIR") or (OPENBOT_SUPPORT / "automation"))
        url_file = folder / "url"
        token_file = folder / "token"
        if not url_file.is_file() or not token_file.is_file():
            return None, None, "OpenBot automation files not found (enable Local scripts on an agent in OpenBot)."
        try:
            url = validate_loopback_url(url_file.read_text(encoding="utf-8").strip())
            token = token_file.read_text(encoding="utf-8").strip()
            if not token:
                return None, None, "OpenBot automation token file is empty."
            return url, token, None
        except PermissionError:
            return None, None, "permission_required: macOS denied reading OpenBot automation files."
        except (OSError, ValueError) as exc:
            return None, None, redact_secrets(str(exc)[:200])

    def _detect_openbot(self, saved: dict[str, Any]) -> dict[str, Any]:
        app_exists = OPENBOT_APP.is_dir()
        cli_script = OPENBOT_APP / "Contents/Resources/cli/openbot-cli.mjs"
        mcp_script = OPENBOT_APP / "Contents/Resources/cli/openbot-mcp.mjs"
        version = _plist_value(OPENBOT_APP, "CFBundleShortVersionString") if app_exists else None
        node_bin = shutil.which("node")
        automation_url, token, auto_err = self._read_openbot_automation()
        mcp_client_file = OPENBOT_SUPPORT / "mcp" / "clients" / MCP_GRANT_NAME
        has_mcp_grant = mcp_client_file.is_file()
        agents: list[dict[str, Any]] = []
        status = "not_installed"
        note: str | None = None

        if app_exists:
            status = "detected"
            if automation_url and token:
                code, data, req_err = _loopback_get_json(
                    f"{automation_url}/v1/agents",
                    headers={"Authorization": f"Bearer {token}"},
                    timeout=1.2,
                )
                if code == 200 and isinstance(data, list):
                    agents = [
                        {
                            "id": str(item.get("id", "")),
                            "name": str(item.get("name", "Agent")),
                            "status": str(item.get("status", "unknown")),
                            "queued_messages": item.get("queuedMessages"),
                        }
                        for item in data
                        if isinstance(item, dict) and item.get("id")
                    ]
                    status = "connected"
                elif req_err:
                    note = f"OpenBot automation did not answer: {redact_secrets(req_err, (token,))}"
            elif auto_err:
                note = auto_err
                if auto_err.startswith("permission_required"):
                    status = "permission_required"

        config_snippet = json.dumps(
            {
                "mcpServers": {
                    f"openbot-{MCP_GRANT_NAME}": {
                        "command": node_bin or "node",
                        "args": [str(mcp_script), "serve", MCP_GRANT_NAME],
                    }
                }
            },
            indent=2,
        )
        ob_sync_state, ob_drift = self._inspect_openbot_drift(self._provider_descriptor())
        return {
            "id": "openbot",
            "name": "OpenBot",
            "role": "harness",
            "category": "desktop_agent",
            "protocol": "Loopback REST + Read-Only Drift",
            "description": "Read-only drift check against OpenBot agents (never writes OpenBot SQLite); models synced to OpenCode appear automatically in OpenBot.",
            "status": status,
            "sync_state": ob_sync_state,
            "drift_details": ob_drift,
            "detected": app_exists,
            "connected": status == "connected",
            "executable_path": str(cli_script) if cli_script.is_file() else None,
            "app_path": str(OPENBOT_APP) if app_exists else None,
            "version": version,
            "isolation": "Loopback Bearer auth (token never persisted)",
            "can_launch": app_exists,
            "can_dispatch": status == "connected" and len(agents) > 0,
            "last_checked": saved.get("last_checked"),
            "last_error": saved.get("last_error"),
            "remediation": self._remediation_for("openbot", status, note),
            "capabilities": ["task_dispatch", "mcp_grant", "launch_app"],
            "config_snippet": config_snippet,
            "metadata": {
                "cli_available": cli_script.is_file(),
                "mcp_available": mcp_script.is_file(),
                "node_available": node_bin is not None,
                "automation_configured": bool(automation_url and token),
                "automation_url": automation_url,
                "mcp_grant_active": has_mcp_grant,
                "agents": agents,
            },
        }

    def _detect_claude(self, saved: dict[str, Any]) -> dict[str, Any]:
        binary = _find_executable("claude", (Path.home() / ".local/bin/claude",))
        version: str | None = None
        status = "not_installed"
        note: str | None = None
        if binary is not None:
            status = "detected"
            code, out, err, run_err = _run_quick([str(binary), "--version"], timeout=4.0)
            if run_err and run_err.startswith("permission_required"):
                status = "permission_required"
                note = "Execution of claude binary was denied by current sandbox."
            elif code == 0:
                version = _first_line(out)
                if saved.get("connected"):
                    status = "connected"
            elif err:
                note = _first_line(redact_secrets(err))
        mcp_path = saved.get("mcp_config_path")
        mcp_installed = bool(mcp_path and Path(mcp_path).is_file())
        if status == "connected" and not mcp_installed:
            status = "detected"
        return {
            "id": "claude",
            "name": "Claude Code",
            "role": "harness",
            "category": "coding_agent",
            "protocol": "MCP stdio (.mcp.json)",
            "description": "Attach local-worker-mcp to Claude Code via a reversible project-scoped .mcp.json entry (never alters global settings.json).",
            "status": status,
            "sync_state": "synced" if (mcp_installed and status == "connected") else "not_configured",
            "drift_details": [],
            "detected": binary is not None,
            "connected": mcp_installed and status == "connected",
            "executable_path": str(binary) if binary else None,
            "app_path": None,
            "version": version,
            "isolation": "Project-scoped .mcp.json with per-project backup",
            "can_launch": False,
            "can_dispatch": False,
            "last_checked": saved.get("last_checked"),
            "last_error": saved.get("last_error"),
            "remediation": self._remediation_for("claude", status, note),
            "capabilities": ["mcp_config", "project_mcp_install"],
            "config_snippet": json.dumps(self._local_worker_mcp_config(), indent=2),
            "metadata": {
                "mcp_config_path": mcp_path,
                "mcp_installed": mcp_installed,
            },
        }

    def _detect_hermes(self, saved: dict[str, Any]) -> dict[str, Any]:
        app_exists = HERMES_APP.is_dir()
        binary = _find_executable("hermes", (Path.home() / ".local/bin/hermes",))
        acp_binary = _find_executable("hermes-acp", (Path.home() / ".local/bin/hermes-acp",))
        version = _plist_value(HERMES_APP, "CFBundleShortVersionString") if app_exists else None
        status = "not_installed"
        note: str | None = None
        if app_exists or binary is not None:
            status = "detected"
            if binary is not None:
                code, out, err, run_err = _run_quick([str(binary), "--version"], timeout=4.0)
                if run_err and run_err.startswith("permission_required"):
                    status = "permission_required"
                    note = "macOS denied executing hermes CLI."
                elif code == 0 and out:
                    version = version or _first_line(out)
                elif err:
                    note = _first_line(redact_secrets(err))
            if saved.get("connected") and status == "detected":
                status = "connected"
        return {
            "id": "hermes",
            "name": "Hermes Agent",
            "role": "harness",
            "category": "desktop_agent",
            "protocol": "ACP + MCP stdio",
            "description": "Detect Hermes Agent desktop/CLI and share the isolated local-worker-mcp configuration.",
            "status": status,
            "sync_state": "not_configured",
            "drift_details": [],
            "detected": bool(app_exists or binary is not None),
            "connected": bool(saved.get("connected")) and status == "connected",
            "executable_path": str(binary) if binary else None,
            "app_path": str(HERMES_APP) if app_exists else None,
            "version": version,
            "isolation": "Isolated MCP stdio config",
            "can_launch": app_exists,
            "can_dispatch": False,
            "last_checked": saved.get("last_checked"),
            "last_error": saved.get("last_error"),
            "remediation": self._remediation_for("hermes", status, note),
            "capabilities": ["mcp_config", "acp_bridge", "launch_app"] if app_exists else ["mcp_config"],
            "config_snippet": json.dumps(self._local_worker_mcp_config(), indent=2),
            "metadata": {
                "acp_path": str(acp_binary) if acp_binary else None,
                "acp_available": acp_binary is not None,
            },
        }

    def _detect_local_models(self, saved: dict[str, Any]) -> dict[str, Any]:
        profiles_dir = self.workspace / "profiles"
        profiles: list[dict[str, Any]] = []
        if profiles_dir.is_dir():
            for path in sorted(profiles_dir.glob("*.json")):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not isinstance(data, dict):
                    continue
                launcher = data.get("launcher") or []
                launcher_bin = str(launcher[0]).replace("{workspace}", str(self.workspace)) if launcher else ""
                profiles.append(
                    {
                        "id": data.get("profile_identity") or path.stem,
                        "name": data.get("display_model") or data.get("name") or path.stem,
                        "runtime": data.get("runtime"),
                        "context_limit": data.get("context_limit"),
                        "output_cap": data.get("output_cap"),
                        "binary_present": bool(launcher_bin and Path(launcher_bin).is_file()),
                        "manifest_path": str(path),
                    }
                )

        state = self._load_state()
        candidates: list[tuple[str, str]] = list(DEFAULT_LOCAL_MODEL_ENDPOINTS)
        for ep in state.get("custom_endpoints", []):
            if isinstance(ep, str):
                candidates.append(("Custom loopback", ep))

        endpoints: list[dict[str, Any]] = []
        seen: set[str] = set()
        reachable_count = 0
        for label, url in candidates:
            try:
                safe = validate_loopback_url(url)
            except ValueError:
                continue
            if safe in seen:
                continue
            seen.add(safe)
            code, data, err = _loopback_get_json(f"{safe}/models", timeout=0.6)
            models: list[str] = []
            reachable = code == 200
            if reachable:
                reachable_count += 1
                if isinstance(data, dict) and isinstance(data.get("data"), list):
                    models = [str(m.get("id")) for m in data["data"] if isinstance(m, dict) and m.get("id")]
            endpoints.append(
                {
                    "label": label,
                    "base_url": safe,
                    "reachable": reachable,
                    "models": models[:20],
                    "error": None if reachable else err,
                }
            )

        status = "connected" if reachable_count > 0 else ("detected" if profiles else "not_installed")
        note = None
        if reachable_count == 0 and profiles:
            note = "No live loopback server responded; managed harness profiles are ready to launch on demand."
        return {
            "id": "local-models",
            "name": "Local Models",
            "role": "runtime_provider",
            "category": "model_server",
            "protocol": "OpenAI-compatible Loopback (/v1)",
            "description": "Shipped TensorFold/Splash model profiles plus live detection of local MLX, vLLM, Ollama, and LM Studio servers.",
            "status": status,
            "detected": bool(profiles) or reachable_count > 0,
            "connected": reachable_count > 0,
            "executable_path": None,
            "app_path": None,
            "version": f"{reachable_count} live · {len(profiles)} profiles",
            "isolation": "Loopback-only (127.0.0.1 / localhost)",
            "can_launch": False,
            "can_dispatch": False,
            "last_checked": saved.get("last_checked"),
            "last_error": saved.get("last_error"),
            "remediation": note,
            "capabilities": ["local_inference", "custom_loopback_endpoint"],
            "config_snippet": json.dumps(
                {"profiles": [p["id"] for p in profiles], "live_endpoints": [e["base_url"] for e in endpoints if e["reachable"]]},
                indent=2,
            ),
            "metadata": {
                "profiles": profiles,
                "endpoints": endpoints,
                "reachable_count": reachable_count,
            },
        }

    @staticmethod
    def _remediation_for(connector_id: str, status: str, note: str | None) -> str | None:
        if status == "not_installed":
            hints = {
                "opencode": "Install OpenCode via Homebrew: brew install opencode",
                "pi": "Install Pi CLI so ~/.local/bin/pi is available.",
                "openbot": "Install OpenBot.app into /Applications.",
                "claude": "Install Claude Code so ~/.local/bin/claude is available.",
                "hermes": "Install Hermes Agent into /Applications or ~/.local/bin/hermes.",
            }
            return hints.get(connector_id, "Not installed on this Mac.")
        if status == "permission_required":
            return note or "macOS denied execution. Launch MacAgentHarness.app directly or check Privacy & Security."
        return note

    # --- Public operations ---

    def list_connectors(self, *, force_refresh: bool = False) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._cache_lock:
            if (
                not force_refresh
                and self._cache_items is not None
                and (now - self._cache_ts) < _CONNECTOR_CACHE_TTL_SECONDS
            ):
                return list(self._cache_items)
        state = self._load_state().get("connectors", {})
        items = [
            self._detect_opencode(state.get("opencode", {})),
            self._detect_pi(state.get("pi", {})),
            self._detect_openbot(state.get("openbot", {})),
            self._detect_claude(state.get("claude", {})),
            self._detect_hermes(state.get("hermes", {})),
            self._detect_local_models(state.get("local-models", {})),
        ]
        with self._cache_lock:
            self._cache_items = items
            self._cache_ts = time.monotonic()
        return list(items)

    def get_connector(self, connector_id: str, *, force_refresh: bool = True) -> dict[str, Any]:
        for item in self.list_connectors(force_refresh=force_refresh):
            if item["id"] == connector_id:
                return item
        raise ValueError(f"Unknown connector: {connector_id}")

    @staticmethod
    def _isolated_opencode_env(root: Path) -> dict[str, str]:
        xdg = root / "xdg"
        for sub in ("config", "data", "cache", "state"):
            (xdg / sub).mkdir(parents=True, exist_ok=True)
        home = root / "home"
        home.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env.update(
            {
                "HOME": str(home),
                "XDG_CONFIG_HOME": str(xdg / "config"),
                "XDG_DATA_HOME": str(xdg / "data"),
                "XDG_CACHE_HOME": str(xdg / "cache"),
                "XDG_STATE_HOME": str(xdg / "state"),
                "OPENCODE_DISABLE_AUTOUPDATE": "true",
                "OPENCODE_DISABLE_DEFAULT_PLUGINS": "true",
                "OPENCODE_DISABLE_MODELS_FETCH": "true",
                "OPENCODE_DISABLE_EXTERNAL_SKILLS": "true",
            }
        )
        return env

    def connect(self, connector_id: str, options: dict[str, Any] | None = None) -> dict[str, Any]:
        options = options or {}
        if connector_id not in CONNECTOR_IDS:
            raise ValueError(f"Unknown connector: {connector_id}")

        if connector_id == "opencode":
            return self._connect_opencode(options)
        if connector_id == "pi":
            return self._connect_pi(options)
        if connector_id == "openbot":
            return self._connect_openbot(options)
        if connector_id == "claude":
            return self._connect_claude(options)
        if connector_id == "hermes":
            return self._connect_hermes(options)
        return self._connect_local_models(options)

    def _connect_opencode(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        options = options or {}
        binary = _find_executable("opencode", (Path("/opt/homebrew/bin/opencode"),))
        if binary is None:
            raise RuntimeError("OpenCode binary not found. Install via Homebrew: brew install opencode")
        desc = options.get("descriptor") if isinstance(options.get("descriptor"), dict) else self._provider_descriptor()
        sync_note = ""
        if desc and desc.get("active_model"):
            if options.get("base_url"):
                desc = {**desc, "openai_base_url": validate_loopback_url(str(options["base_url"]))}
            if options.get("model"):
                desc = {**desc, "active_model": str(options["model"])}
            sync_res = self._sync_opencode_from_descriptor(desc)
            sync_note = f" Synced {sync_res['model_count']} model(s) into {sync_res['path']}."
            if sync_res.get("had_comments"):
                sync_note += " (Backup saved; JSONC comments stripped on rewrite.)"
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="mah-opencode-health-") as tmp:
            root = Path(tmp)
            env = self._isolated_opencode_env(root)
            port = _free_port()
            proc = None
            try:
                proc = subprocess.Popen(
                    [str(binary), "serve", "--hostname", "127.0.0.1", "--port", str(port)],
                    cwd=root,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    start_new_session=True,
                )
                deadline = time.monotonic() + 12.0
                healthy = False
                last_err: str | None = None
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        stderr_tail = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", errors="replace")[-300:]
                        last_err = redact_secrets(stderr_tail or f"opencode exited with {proc.returncode}")
                        break
                    code, _, req_err = _loopback_get_json(f"http://127.0.0.1:{port}/global/health", timeout=0.6)
                    if code == 200:
                        healthy = True
                        break
                    last_err = req_err
                    time.sleep(0.15)
                latency_ms = round((time.monotonic() - started) * 1000, 1)
                if not healthy:
                    self._update_connector_state("opencode", {"connected": False, "verified": False, "last_checked": _now(), "last_error": last_err})
                    self.audit.log("connector.connect", outcome="failed", target="opencode", details={"error": last_err})
                    return {"ok": False, "message": last_err or "OpenCode health check timed out.", "connector": self.get_connector("opencode")}
                self._update_connector_state(
                    "opencode",
                    {"connected": False, "verified": True, "last_checked": _now(), "last_error": None, "health_latency_ms": latency_ms},
                )
                self.audit.log("connector.connect", outcome="ok", target="opencode", details={"health_latency_ms": latency_ms})
                return {"ok": True, "message": f"OpenCode server verified in {latency_ms} ms.{sync_note}", "connector": self.get_connector("opencode")}
            except PermissionError as exc:
                msg = f"permission_required: {exc}"
                self._update_connector_state("opencode", {"connected": False, "last_checked": _now(), "last_error": msg})
                self.audit.log("connector.connect", outcome="denied", target="opencode", details={"error": msg})
                return {"ok": False, "message": msg, "connector": self.get_connector("opencode")}
            finally:
                if proc is not None and proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait(timeout=3)
                    except (ProcessLookupError, subprocess.TimeoutExpired):
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait(timeout=2)
                        except (ProcessLookupError, subprocess.TimeoutExpired):
                            pass

    def _connect_pi(self, options: dict[str, Any]) -> dict[str, Any]:
        binary = _find_executable("pi", (Path.home() / ".local/bin/pi", Path.home() / ".pi/agent/bin/pi"))
        if binary is None:
            raise RuntimeError("Pi executable not found at ~/.local/bin/pi.")

        default_url, default_model = self._active_endpoint_defaults()
        desc = options.get("descriptor") if isinstance(options.get("descriptor"), dict) else self._provider_descriptor()
        raw_url = str(options.get("base_url") or (desc or {}).get("openai_base_url") or default_url)
        safe_url = validate_loopback_url(raw_url)
        model_id = str(options.get("model") or (desc or {}).get("active_model") or default_model or "local-model").strip() or "local-model"
        ctx_win = int((desc or {}).get("context_limit") or 65536)
        max_out = int((desc or {}).get("output_limit") or 16384)
        active_input = (
            ["text", "image"]
            if ((desc or {}).get("is_vlm") and (desc or {}).get("vision_enabled"))
            else ["text"]
        )

        # Check loopback endpoint reachability & whether model_id is actually served
        ep_code, ep_data, ep_err = _loopback_get_json(f"{safe_url.rstrip('/')}/models", timeout=1.0)
        endpoint_reachable = ep_code == 200
        model_served = False
        if endpoint_reachable and isinstance(ep_data, dict) and isinstance(ep_data.get("data"), list):
            advertised = [str(m.get("id")) for m in ep_data["data"] if isinstance(m, dict) and m.get("id")]
            model_served = model_id in advertised

        isolated_dir = self.connectors_dir / "pi" / "agent-dir"
        ensure_private_dir(isolated_dir)
        for sub in ("home", "tmp", "xdg/config", "xdg/cache"):
            ensure_private_dir(isolated_dir / sub)

        pi_models: list[dict[str, Any]] = [
            {
                "id": "ojasrun/active",
                "name": f"OjasRun Active ({model_id})",
                "reasoning": False,
                "input": active_input,
                "contextWindow": ctx_win,
                "maxTokens": max_out,
            },
            {
                "id": model_id,
                "name": model_id,
                "reasoning": False,
                "input": active_input,
                "contextWindow": ctx_win,
                "maxTokens": max_out,
            },
        ]
        seen_pi_ids = {"ojasrun/active", model_id}
        for rec in (desc or {}).get("registered_models") or []:
            if not isinstance(rec, dict):
                continue
            rmid = str(rec.get("model_id") or "")
            if not rmid or rmid in seen_pi_ids or _COMMIT_HASH_RE.fullmatch(rmid):
                continue
            seen_pi_ids.add(rmid)
            pi_models.append(
                {
                    "id": rmid,
                    "name": rmid,
                    "reasoning": False,
                    "input": ["text", "image"] if (rec.get("is_vlm") and rec.get("vision_enabled")) else ["text"],
                    "contextWindow": int(rec.get("context_length") or ctx_win),
                    "maxTokens": int(rec.get("output_limit") or max_out),
                }
            )

        models_cfg = {
            "providers": {
                "mac_harness_local": {
                    "baseUrl": safe_url.rstrip("/"),
                    "api": "openai-completions",
                    "apiKey": "local-only",
                    "models": pi_models,
                }
            }
        }
        settings_cfg = {
            "defaultProvider": "mac_harness_local",
            "defaultModel": model_id,
            "defaultThinkingLevel": "off",
            "compaction": {"enabled": True, "reserveTokens": 2048, "keepRecentTokens": 6000},
            "retry": {"enabled": False},
            "extensions": [],
            "skills": [],
            "prompts": [],
            "themes": [],
        }
        write_private_json(isolated_dir / "models.json", models_cfg)
        write_private_json(isolated_dir / "settings.json", settings_cfg)

        # Probe Pi RPC get_state safely
        env = {
            "PATH": os.environ.get("PATH", "/opt/homebrew/bin:/usr/bin:/bin"),
            "PI_CODING_AGENT_DIR": str(isolated_dir),
            "HOME": str(isolated_dir / "home"),
            "TMPDIR": str(isolated_dir / "tmp"),
            "XDG_CONFIG_HOME": str(isolated_dir / "xdg/config"),
            "XDG_CACHE_HOME": str(isolated_dir / "xdg/cache"),
            "PI_OFFLINE": "1",
        }
        rpc_verified = False
        probe_err: str | None = None
        proc = None
        try:
            proc = subprocess.Popen(
                [str(binary), "--mode", "rpc", "--no-session", "--provider", "mac_harness_local", "--model", model_id],
                cwd=isolated_dir,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            assert proc.stdin is not None and proc.stdout is not None
            payload = json.dumps({"id": "mah-probe", "type": "get_state"}) + "\n"
            proc.stdin.write(payload.encode("utf-8"))
            proc.stdin.flush()
            deadline = time.monotonic() + 8.0
            sel = selectors.DefaultSelector()
            buf = b""
            try:
                os.set_blocking(proc.stdout.fileno(), False)
                sel.register(proc.stdout, selectors.EVENT_READ)
                while time.monotonic() < deadline:
                    remaining = max(0.05, deadline - time.monotonic())
                    events = sel.select(timeout=remaining)
                    if not events:
                        break
                    chunk = os.read(proc.stdout.fileno(), 4096)
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        raw_line, buf = buf.split(b"\n", 1)
                        try:
                            rec = json.loads(raw_line.decode("utf-8", errors="replace"))
                            if isinstance(rec, dict) and rec.get("id") == "mah-probe":
                                rpc_verified = rec.get("success") is True
                                if not rpc_verified:
                                    probe_err = redact_secrets(str(rec.get("error", "get_state failed")))
                                break
                        except ValueError:
                            continue
                    if rpc_verified or probe_err is not None:
                        break
            finally:
                sel.close()
            if not rpc_verified and probe_err is None:
                if proc.poll() is not None and proc.stderr is not None:
                    err_text = proc.stderr.read().decode("utf-8", errors="replace")[-300:]
                else:
                    err_text = ""
                probe_err = redact_secrets(err_text or "Pi RPC get_state timed out")
        except PermissionError as exc:
            probe_err = f"permission_required: {exc}"
        except OSError as exc:
            if exc.errno in {1, 13}:
                probe_err = f"permission_required: {exc}"
            else:
                probe_err = redact_secrets(str(exc))
        finally:
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=2)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=2)
                    except (ProcessLookupError, subprocess.TimeoutExpired):
                        pass

        self._update_connector_state(
            "pi",
            {
                "connected": rpc_verified,
                "last_checked": _now(),
                "last_error": None if rpc_verified else probe_err,
                "rpc_verified": rpc_verified,
                "endpoint_reachable": endpoint_reachable,
                "model_served": model_served,
                "base_url": safe_url,
                "model": model_id,
            },
        )
        self.audit.log(
            "connector.connect",
            outcome="ok" if rpc_verified else "failed",
            target="pi",
            details={
                "rpc_verified": rpc_verified,
                "endpoint_reachable": endpoint_reachable,
                "model_served": model_served,
                "error": probe_err,
            },
        )
        if rpc_verified:
            if endpoint_reachable and model_served:
                msg = f"Pi RPC verified and wired to {model_id} at {safe_url}."
            elif endpoint_reachable:
                msg = f"Pi RPC verified (endpoint reachable, though '{model_id}' is not listed at {safe_url}/models)."
            else:
                msg = f"Pi RPC verified in isolated dir ({safe_url} not yet reachable: {ep_err or 'offline'})."
        else:
            msg = probe_err or "Pi RPC verification failed."
        return {"ok": rpc_verified, "message": msg, "connector": self.get_connector("pi")}

    def _connect_openbot(self, options: dict[str, Any]) -> dict[str, Any]:
        if options.get("launch"):
            if OPENBOT_APP.is_dir():
                _run_quick(["open", "-a", str(OPENBOT_APP)], timeout=5.0)
                time.sleep(1.0)
        automation_url, token, err = self._read_openbot_automation()
        if not automation_url or not token:
            self._update_connector_state("openbot", {"connected": False, "last_checked": _now(), "last_error": err})
            self.audit.log("connector.connect", outcome="failed", target="openbot", details={"error": err})
            return {"ok": False, "message": err or "OpenBot is not reachable.", "connector": self.get_connector("openbot")}
        code, data, req_err = _loopback_get_json(
            f"{automation_url}/v1/agents",
            headers={"Authorization": f"Bearer {token}"},
            timeout=3.0,
        )
        if code != 200 or not isinstance(data, list):
            safe_err = redact_secrets(req_err or f"HTTP {code}", (token,))
            self._update_connector_state("openbot", {"connected": False, "last_checked": _now(), "last_error": safe_err})
            self.audit.log("connector.connect", outcome="failed", target="openbot", details={"error": safe_err})
            return {"ok": False, "message": safe_err, "connector": self.get_connector("openbot")}

        # Optional one-click MCP grant
        grant_msg = ""
        if options.get("grant_mcp") and isinstance(options.get("agent_ids"), list) and options["agent_ids"]:
            grant_res = self._manage_openbot_mcp("grant", [str(a) for a in options["agent_ids"]])
            grant_msg = f" MCP grant: {grant_res['message']}"

        self._update_connector_state(
            "openbot",
            {"connected": True, "last_checked": _now(), "last_error": None, "agent_count": len(data)},
        )
        self.audit.log("connector.connect", outcome="ok", target="openbot", details={"agent_count": len(data)})
        return {
            "ok": True,
            "message": f"Connected to OpenBot ({len(data)} agent(s) with Local scripts enabled).{grant_msg}",
            "connector": self.get_connector("openbot"),
        }

    def _manage_openbot_mcp(self, action: str, agent_ids: list[str] | None = None) -> dict[str, Any]:
        mcp_script = OPENBOT_APP / "Contents/Resources/cli/openbot-mcp.mjs"
        node_bin = shutil.which("node")
        if not mcp_script.is_file() or not node_bin:
            return {"ok": False, "message": "OpenBot MCP script or node binary is missing."}
        argv = [node_bin, str(mcp_script), action, MCP_GRANT_NAME]
        if action == "grant":
            if not agent_ids:
                return {"ok": False, "message": "Select at least one OpenBot agent ID to grant MCP access."}
            argv.extend(agent_ids)
        code, _, err, run_err = _run_quick(argv, timeout=10.0)
        ok = code == 0 and run_err is None
        msg = "Grant active (restart OpenBot if first grant)." if (ok and action == "grant") else (
            "Grant revoked." if ok else redact_secrets(run_err or err or "MCP command failed")
        )
        self.audit.log(f"openbot.mcp_{action}", outcome="ok" if ok else "failed", target="openbot", details={"message": msg})
        return {"ok": ok, "message": msg}

    def dispatch_openbot_task(self, agent_id: str, task: str) -> dict[str, Any]:
        cleaned_agent = (agent_id or "").strip()
        if not cleaned_agent or not task.strip():
            raise ValueError("Both agent_id and task are required")
        if not _AGENT_ID_RE.fullmatch(cleaned_agent):
            raise ValueError("Invalid OpenBot agent_id format")
        automation_url, token, err = self._read_openbot_automation()
        if not automation_url or not token:
            raise RuntimeError(err or "OpenBot is not connected.")
        safe_agent = quote(cleaned_agent, safe="")
        code, data, req_err = _loopback_post_json(
            f"{automation_url}/v1/agents/{safe_agent}/messages",
            {"clientMessageId": f"mah-{int(time.time() * 1000)}", "text": task},
            headers={"Authorization": f"Bearer {token}"},
            timeout=15.0,
        )
        ok = code is not None and 200 <= code < 300
        self.audit.log(
            "openbot.dispatch",
            outcome="ok" if ok else "failed",
            target=f"openbot:{cleaned_agent}",
            details={"status_code": code, "error": redact_secrets(req_err or "", (token,)) if req_err else None},
        )
        if not ok:
            return {"ok": False, "message": redact_secrets(req_err or f"HTTP {code}", (token,))}
        return {"ok": True, "message": "Task queued in OpenBot.", "receipt": data}

    def _connect_claude(self, options: dict[str, Any]) -> dict[str, Any]:
        binary = _find_executable("claude", (Path.home() / ".local/bin/claude",))
        if binary is None:
            raise RuntimeError("Claude Code CLI not found.")
        mcp_path: str | None = None
        installed = False
        saved = self._load_state().get("connectors", {}).get("claude", {})
        backups = dict(saved.get("backups") or {})
        project_path = options.get("project_path")
        if project_path:
            project = validate_workspace_path(project_path, state_dir=self.state_dir)
            target = project / ".mcp.json"
            backup_dir = ensure_private_dir(self.connectors_dir / "claude" / "backups")
            proj_hash = hashlib.sha256(str(project).encode("utf-8")).hexdigest()[:16]
            if target.is_file():
                existing = json.loads(target.read_text(encoding="utf-8"))
                backup_file = backup_dir / f"{proj_hash}.mcp.json"
                write_private_json(backup_file, existing)
                backups[str(target)] = str(backup_file)
            else:
                existing = {}
            existing.setdefault("mcpServers", {})
            existing["mcpServers"]["local-worker"] = self._local_worker_mcp_config()["mcpServers"]["local-worker"]
            # Never chmod the user's project root directory.
            write_atomic_json(target, existing, chmod_parent=False, file_mode=0o644)
            mcp_path = str(target)
            installed = True

        self._update_connector_state(
            "claude",
            {
                "connected": installed,
                "last_checked": _now(),
                "last_error": None,
                "mcp_config_path": mcp_path,
                "backups": backups,
            },
        )
        self.audit.log("connector.connect", outcome="ok", target="claude", details={"mcp_config_path": mcp_path})
        msg = (
            f"Claude Code connected (wrote {mcp_path})."
            if installed
            else "Claude Code detected; choose a project folder to install .mcp.json."
        )
        return {"ok": True, "message": msg, "connector": self.get_connector("claude")}

    def _connect_hermes(self, options: dict[str, Any]) -> dict[str, Any]:
        app_exists = HERMES_APP.is_dir()
        binary = _find_executable("hermes", (Path.home() / ".local/bin/hermes",))
        if not app_exists and binary is None:
            raise RuntimeError("Hermes Agent is not installed.")
        if options.get("launch") and app_exists:
            _run_quick(["open", "-a", str(HERMES_APP)], timeout=5.0)
        self._update_connector_state("hermes", {"connected": True, "last_checked": _now(), "last_error": None})
        self.audit.log("connector.connect", outcome="ok", target="hermes")
        return {"ok": True, "message": "Hermes Agent detected and MCP snippet ready.", "connector": self.get_connector("hermes")}

    def _connect_local_models(self, options: dict[str, Any]) -> dict[str, Any]:
        custom = options.get("base_url")
        if custom:
            safe = validate_loopback_url(str(custom))
            with path_lock(self.state_path):
                state = self._load_state()
                endpoints = list(state.get("custom_endpoints", []))
                if safe not in endpoints:
                    endpoints.append(safe)
                    state["custom_endpoints"] = endpoints
                    self._save_state(state)
        self._invalidate_cache()
        info = self._detect_local_models({"connected": True, "last_checked": _now()})
        count = int(info["metadata"]["reachable_count"])
        ok = count > 0
        self._update_connector_state("local-models", {"connected": ok, "last_checked": _now(), "last_error": None})
        self.audit.log("connector.connect", outcome="ok" if ok else "failed", target="local-models", details={"reachable": count})
        msg = (
            f"Connected to {count} live loopback model server(s)."
            if count > 0
            else f"No live loopback server responded ({len(info['metadata']['profiles'])} profile(s) available offline)."
        )
        return {"ok": ok, "message": msg, "connector": info}

    def disconnect(self, connector_id: str) -> dict[str, Any]:
        if connector_id not in CONNECTOR_IDS:
            raise ValueError(f"Unknown connector: {connector_id}")
        msg = f"Disconnected {connector_id}."
        if connector_id == "openbot":
            mcp_client_file = OPENBOT_SUPPORT / "mcp" / "clients" / MCP_GRANT_NAME
            if mcp_client_file.is_file():
                res = self._manage_openbot_mcp("revoke")
                msg = res["message"]
        if connector_id == "claude":
            saved = self._load_state().get("connectors", {}).get("claude", {})
            mcp_path = saved.get("mcp_config_path")
            backups = dict(saved.get("backups") or {})
            if mcp_path and Path(mcp_path).is_file():
                target = Path(mcp_path)
                backup_entry = backups.pop(str(target), None)
                backup = Path(backup_entry) if backup_entry else None
                try:
                    if backup is not None and backup.is_file():
                        target.write_text(backup.read_text(encoding="utf-8"), encoding="utf-8")
                        backup.unlink(missing_ok=True)
                    else:
                        data = json.loads(target.read_text(encoding="utf-8"))
                        if isinstance(data.get("mcpServers"), dict):
                            data["mcpServers"].pop("local-worker", None)
                        if data.get("mcpServers"):
                            write_atomic_json(target, data, chmod_parent=False, file_mode=0o644)
                        else:
                            target.unlink(missing_ok=True)
                    msg = f"Disconnected Claude Code and restored {target.name}."
                except (OSError, ValueError):
                    pass
            self._update_connector_state(
                connector_id,
                {"connected": False, "last_checked": _now(), "mcp_config_path": None, "backups": backups},
            )
            self.audit.log("connector.disconnect", outcome="ok", target=connector_id)
            return {"ok": True, "message": msg, "connector": self.get_connector(connector_id)}
        if connector_id == "pi":
            isolated_dir = self.connectors_dir / "pi" / "agent-dir"
            if isolated_dir.is_dir():
                shutil.rmtree(isolated_dir, ignore_errors=True)
            msg = "Disconnected Pi and cleared isolated agent config."

        self._update_connector_state(
            connector_id,
            {"connected": False, "verified": False, "last_checked": _now(), "mcp_config_path": None, "rpc_verified": False},
        )
        self.audit.log("connector.disconnect", outcome="ok", target=connector_id)
        return {"ok": True, "message": msg, "connector": self.get_connector(connector_id)}

    def test_connector(self, connector_id: str) -> dict[str, Any]:
        """Read-only health check: never mutates configs or connector state."""
        if connector_id not in CONNECTOR_IDS:
            raise ValueError(f"Unknown connector: {connector_id}")
        item = self.get_connector(connector_id, force_refresh=True)
        status = item.get("status", "unknown")
        ok = bool(item.get("detected")) and status in {"connected", "verified", "detected"}
        if connector_id == "local-models":
            reachable = int((item.get("metadata") or {}).get("reachable_count") or 0)
            ok = reachable > 0
            msg = (
                f"Read-only check: {reachable} live loopback model server(s) reachable."
                if reachable > 0
                else "Read-only check: no live loopback model server responded."
            )
        elif connector_id == "openbot":
            ok = status == "connected"
            agents = (item.get("metadata") or {}).get("agents") or []
            msg = (
                f"Read-only check: OpenBot automation reachable ({len(agents)} agent(s))."
                if ok
                else (item.get("remediation") or "OpenBot automation is not reachable.")
            )
        else:
            msg = (
                f"Read-only check: {item.get('name', connector_id)} is {status}."
                if ok
                else (item.get("remediation") or f"{item.get('name', connector_id)} is {status}.")
            )
        self.audit.log("connector.test", outcome="ok" if ok else "failed", target=connector_id, details={"status": status})
        return {"ok": ok, "message": msg, "connector": item}

    def connect_all_available(self) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        for item in self.list_connectors(force_refresh=True):
            cid = item["id"]
            if not item["detected"]:
                results.append({"id": cid, "ok": False, "skipped": True, "message": "Not installed."})
                continue
            try:
                res = self.connect(cid)
                results.append({"id": cid, "ok": bool(res.get("ok")), "skipped": False, "message": res.get("message", "")})
            except Exception as exc:
                results.append({"id": cid, "ok": False, "skipped": False, "message": redact_secrets(str(exc))})
        connected = sum(1 for r in results if r["ok"])
        self.audit.log("connector.connect_all", outcome="ok", details={"connected": connected, "total": len(results)})
        return {"ok": connected > 0, "connected_count": connected, "results": results, "connectors": self.list_connectors(force_refresh=True)}

    def sync_all_connected(self, descriptor: dict[str, Any] | None = None) -> dict[str, Any]:
        """Independently sync all supported downstream harnesses without reloading the model."""
        desc = descriptor if isinstance(descriptor, dict) else self._provider_descriptor()
        results: list[dict[str, Any]] = []
        if not desc or not desc.get("active_model"):
            return {
                "ok": False,
                "synced_count": 0,
                "results": [],
                "error": "No active OjasRun provider descriptor available.",
                "connectors": self.list_connectors(force_refresh=True),
            }
        for item in self.list_connectors(force_refresh=True):
            cid = item["id"]
            if item.get("role") != "harness":
                continue
            if not item.get("detected"):
                results.append({"id": cid, "ok": False, "skipped": True, "sync_state": "not_configured", "message": "Not installed."})
                continue
            if cid == "opencode":
                try:
                    sr = self._sync_opencode_from_descriptor(desc)
                    results.append({
                        "id": cid,
                        "ok": True,
                        "skipped": False,
                        "sync_state": "synced",
                        "message": f"Appended/synced {sr['model_count']} model(s) into opencode.jsonc.",
                    })
                except Exception as exc:
                    results.append({
                        "id": cid,
                        "ok": False,
                        "skipped": False,
                        "sync_state": "action_required",
                        "message": redact_secrets(str(exc)),
                    })
            elif cid == "pi":
                try:
                    res = self._connect_pi({"descriptor": desc})
                    results.append({
                        "id": cid,
                        "ok": bool(res.get("ok")),
                        "skipped": False,
                        "sync_state": "synced" if res.get("ok") else "action_required",
                        "message": res.get("message", ""),
                    })
                except Exception as exc:
                    results.append({
                        "id": cid,
                        "ok": False,
                        "skipped": False,
                        "sync_state": "action_required",
                        "message": redact_secrets(str(exc)),
                    })
            elif cid == "openbot":
                ob_state, ob_drift = self._inspect_openbot_drift(desc)
                msg = (
                    "OpenBot agent matches active model."
                    if ob_state == "synced"
                    else (ob_drift[0] if ob_drift else "Select model in OpenBot UI (synced via OpenCode provider).")
                )
                results.append({
                    "id": cid,
                    "ok": ob_state == "synced",
                    "skipped": ob_state != "synced",
                    "sync_state": ob_state,
                    "message": msg,
                })
            elif cid == "claude":
                results.append({
                    "id": cid,
                    "ok": item.get("sync_state") == "synced",
                    "skipped": True,
                    "sync_state": item.get("sync_state", "not_configured"),
                    "message": "Project-scoped .mcp.json managed per project; ANTHROPIC_BASE_URL snippet available.",
                })
            else:
                results.append({
                    "id": cid,
                    "ok": False,
                    "skipped": True,
                    "sync_state": item.get("sync_state", "not_configured"),
                    "message": "Manual config snippet available.",
                })
        self._invalidate_cache()
        synced_count = sum(1 for r in results if r["ok"])
        self.audit.log("connector.sync_all", outcome="ok", details={"synced": synced_count, "total": len(results)})
        return {
            "ok": synced_count > 0,
            "synced_count": synced_count,
            "results": results,
            "connectors": self.list_connectors(force_refresh=True),
        }
