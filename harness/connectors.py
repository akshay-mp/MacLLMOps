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
import copy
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
AUTO_REGISTER_HARNESSES = ("opencode", "pi")
MANUAL_REGISTRATION_HARNESSES = ("openbot", "claude", "hermes")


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


def _model_slug_for(rec: dict[str, Any]) -> str:
    """Stable individual model slug; falls back to the verified model id."""
    slug = str(rec.get("slug") or "").strip()
    if slug:
        return slug
    return re.sub(r"[^a-z0-9.]+", "-", str(rec.get("model_id") or "").lower()).strip("-")


def _vision_available(descriptor: dict[str, Any] | None) -> bool:
    """Whether OjasRun can actually accept image input right now.

    Prefer the explicit ``vision_available`` flag when the descriptor provides it;
    older OjasRun descriptors fall back strictly to primary-model VLM capability.
    Never advertise vision speculatively.
    """
    if not isinstance(descriptor, dict):
        return False
    flag = descriptor.get("vision_available")
    if isinstance(flag, bool):
        return flag
    return bool(descriptor.get("is_vlm") and descriptor.get("vision_enabled"))


def _vision_label(descriptor: dict[str, Any] | None) -> str:
    desc = descriptor if isinstance(descriptor, dict) else {}
    backend = str(desc.get("vision_backend") or "").strip()
    if backend:
        return backend
    if desc.get("is_vlm") and desc.get("vision_enabled"):
        return "primary"
    return "sidecar"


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


def _atomic_write_bytes(path: Path, data: bytes, *, mode: int = 0o600) -> None:
    """Atomically restore exact bytes (comments and formatting included)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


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
            return "action_required", [
                f"Could not read opencode.jsonc ({str(exc)[:120]}). Fix the file or restore its backup, then retry."
            ]
        providers = data.get("provider")
        if not isinstance(providers, dict) or "ojasrun-local" not in providers:
            return "not_configured", ["ojasrun-local provider is not configured in opencode.jsonc."]
        prov = providers["ojasrun-local"]
        if not isinstance(prov, dict):
            return "drifted", ["The ojasrun-local provider entry is malformed. Sync to rebuild it; unrelated providers are preserved."]
        drift: list[str] = []
        opts = prov.get("options") if isinstance(prov.get("options"), dict) else {}
        expected_url = str(descriptor.get("openai_base_url") or "")
        if expected_url and opts.get("baseURL") != expected_url:
            drift.append(f"baseURL is {opts.get('baseURL')!r} (expected {expected_url!r}).")
        models = prov.get("models") if isinstance(prov.get("models"), dict) else {}
        managed_alias_keys = {"active", "local-only", "auto", "everyday", "vision"}
        active_model = str(descriptor.get("active_model") or "")

        def _expected_input(record: dict[str, Any]) -> list[str]:
            return ["text", "image"] if (record.get("is_vlm") and record.get("vision_enabled")) else ["text"]

        def _entry_by_id(model_id: str) -> dict[str, Any] | None:
            for key, entry in models.items():
                if key in managed_alias_keys or not isinstance(entry, dict):
                    continue
                if str(entry.get("id") or "") == model_id:
                    return entry
            return None

        if "active" not in models or not isinstance(models.get("active"), dict) or models["active"].get("id") != "ojasrun/active":
            drift.append("Missing strict alias 'active' -> 'ojasrun/active'.")
        else:
            exp_ctx = int(descriptor.get("context_limit") or 65536)
            got_ctx = (models["active"].get("limit") or {}).get("context")
            if got_ctx != exp_ctx:
                drift.append(f"active context limit is {got_ctx} (expected {exp_ctx}).")
            exp_out = int(descriptor.get("output_limit") or 16384)
            got_out = (models["active"].get("limit") or {}).get("output")
            if got_out != exp_out:
                drift.append(f"active output limit is {got_out} (expected {exp_out}).")
            exp_input = _expected_input(descriptor)
            got_input = (models["active"].get("modalities") or {}).get("input")
            if got_input != exp_input:
                drift.append(f"active modalities.input is {got_input} (expected {exp_input}).")
            exp_tools = bool(descriptor.get("supports_tools", True))
            if bool(models["active"].get("tool_call", False)) != exp_tools:
                drift.append("active tool_call capability does not match the verified descriptor.")
        everyday = models.get("everyday")
        if not isinstance(everyday, dict) or everyday.get("id") != "ojasrun/everyday":
            drift.append("Missing alias 'everyday' -> 'ojasrun/everyday'.")
        else:
            exp_ctx = int(descriptor.get("context_limit") or 65536)
            got_ctx = (everyday.get("limit") or {}).get("context")
            if got_ctx != exp_ctx:
                drift.append(f"everyday context limit is {got_ctx} (expected {exp_ctx}).")
            exp_out = int(descriptor.get("output_limit") or 16384)
            got_out = (everyday.get("limit") or {}).get("output")
            if got_out != exp_out:
                drift.append(f"everyday output limit is {got_out} (expected {exp_out}).")
            exp_input = ["text", "image"] if _vision_available(descriptor) else ["text"]
            got_input = (everyday.get("modalities") or {}).get("input")
            if got_input != exp_input:
                drift.append(f"everyday modalities.input is {got_input} (expected {exp_input}).")
            exp_tools = bool(descriptor.get("supports_tools", True))
            if bool(everyday.get("tool_call", False)) != exp_tools:
                drift.append("everyday tool_call capability does not match the verified descriptor.")
        vision = models.get("vision")
        stale_vision = [
            key
            for key, entry in models.items()
            if key != "vision"
            and isinstance(entry, dict)
            and str(entry.get("id") or "") == "ojasrun/vision"
        ]
        if _vision_available(descriptor):
            if not isinstance(vision, dict) or vision.get("id") != "ojasrun/vision":
                drift.append("Missing alias 'vision' -> 'ojasrun/vision'.")
            else:
                exp_ctx = int(descriptor.get("context_limit") or 65536)
                got_ctx = (vision.get("limit") or {}).get("context")
                if got_ctx != exp_ctx:
                    drift.append(f"vision context limit is {got_ctx} (expected {exp_ctx}).")
                exp_out = int(descriptor.get("output_limit") or 16384)
                got_out = (vision.get("limit") or {}).get("output")
                if got_out != exp_out:
                    drift.append(f"vision output limit is {got_out} (expected {exp_out}).")
                got_input = (vision.get("modalities") or {}).get("input")
                if got_input != ["text", "image"]:
                    drift.append(
                        f"vision modalities.input is {got_input} (expected ['text', 'image'])."
                    )
        elif isinstance(vision, dict) or stale_vision:
            drift.append("Stale alias 'vision' present while vision backend is unavailable.")
        for key, entry in models.items():
            if isinstance(entry, dict):
                eid = str(entry.get("id") or "")
                if _COMMIT_HASH_RE.fullmatch(key) or _COMMIT_HASH_RE.fullmatch(eid):
                    drift.append(f"Stale commit-hash model entry present: {key}.")
        # Verify each individually identified verified model and its capabilities.
        verified_records = self._registered_models_for_sync(descriptor)
        for rec in verified_records:
            mid = str(rec.get("model_id") or "")
            entry = _entry_by_id(mid)
            if entry is None:
                drift.append(f"Verified model missing from opencode.jsonc: {mid}.")
                continue
            exp_ctx = int(rec.get("context_length") or descriptor.get("context_limit") or 65536)
            got_ctx = (entry.get("limit") or {}).get("context")
            if got_ctx != exp_ctx:
                drift.append(f"{mid} context limit is {got_ctx} (expected {exp_ctx}).")
            exp_input = _expected_input(rec)
            got_input = (entry.get("modalities") or {}).get("input")
            if got_input != exp_input:
                drift.append(f"{mid} modalities.input is {got_input} (expected {exp_input}).")
            exp_tools = bool(rec.get("supports_tools", True))
            if bool(entry.get("tool_call", False)) != exp_tools:
                drift.append(f"{mid} tool_call is {entry.get('tool_call')} (expected {exp_tools}).")
        verified_ids = {str(rec.get("model_id") or "") for rec in verified_records}
        active_verified = descriptor.get("verified") is True or active_model in verified_ids
        # Only require an individual active-model entry when the descriptor asserts
        # explicit verification; aliases still target the active model either way.
        if active_model and active_verified and _entry_by_id(active_model) is None:
            drift.append(f"Active model '{active_model}' not listed in opencode.jsonc.")
        if drift:
            return "drifted", drift
        return "synced", []

    def _file_sha256(self, path: Path) -> str | None:
        try:
            return hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            return None

    @staticmethod
    def _registered_models_for_sync(
        descriptor: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        """Return only individually identifiable verified model records (deduplicated)."""
        records: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for rec in (descriptor or {}).get("registered_models") or []:
            if not isinstance(rec, dict):
                continue
            # Registration requires an explicit per-model verification assertion.
            # Missing, null, or False must never be treated as verified.
            if rec.get("verified") is not True:
                continue
            mid = str(rec.get("model_id") or "").strip()
            if (
                not mid
                or _COMMIT_HASH_RE.fullmatch(mid)
                or mid in seen_ids
                or mid in {"ojasrun/active", "ojasrun/local-only", "ojasrun/auto", "ojasrun/everyday", "ojasrun/vision"}
            ):
                continue
            mpath = str(rec.get("model_path") or "")
            if mpath and not Path(mpath).expanduser().exists():
                continue
            seen_ids.add(mid)
            records.append(rec)
        return records

    def _opencode_available_models(self) -> list[dict[str, Any]]:
        if not self.opencode_config_path.is_file():
            return []
        try:
            data, _ = _parse_jsonc(self.opencode_config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        providers = data.get("provider")
        if not isinstance(providers, dict):
            return []
        prov = providers.get("ojasrun-local")
        if not isinstance(prov, dict):
            return []
        models = prov.get("models")
        if not isinstance(models, dict):
            return []
        managed_alias_keys = {"active", "local-only", "auto", "everyday", "vision"}
        managed_alias_ids = {"ojasrun/active", "ojasrun/local-only", "ojasrun/auto", "ojasrun/everyday", "ojasrun/vision"}
        out: list[dict[str, Any]] = []
        for key, entry in models.items():
            if key in managed_alias_keys or not isinstance(entry, dict):
                continue
            mid = str(entry.get("id") or "")
            if not mid or mid in managed_alias_ids:
                continue
            inp = (entry.get("modalities") or {}).get("input")
            limit = entry.get("limit") or {}
            out.append(
                {
                    "slug": str(key),
                    "id": mid,
                    "name": str(entry.get("name") or mid),
                    "context": int(limit.get("context") or 0) or None,
                    "output": int(limit.get("output") or 0) or None,
                    "input": list(inp) if isinstance(inp, list) else ["text"],
                    "tool_call": bool(entry.get("tool_call", False)),
                }
            )
        return out

    def _pi_available_models(self) -> list[dict[str, Any]]:
        isolated_dir = self.connectors_dir / "pi" / "agent-dir"
        path = isolated_dir / "models.json"
        if not path.is_file():
            return []
        try:
            cfg = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        prov = ((cfg.get("providers") or {}).get("mac_harness_local") or {}) if isinstance(cfg, dict) else {}
        models = prov.get("models") if isinstance(prov, dict) else None
        if not isinstance(models, list):
            return []
        out: list[dict[str, Any]] = []
        managed_alias_ids = {"ojasrun/active", "ojasrun/local-only", "ojasrun/auto", "ojasrun/everyday", "ojasrun/vision"}
        for entry in models:
            if not isinstance(entry, dict):
                continue
            mid = str(entry.get("id") or "")
            if not mid or mid in managed_alias_ids:
                continue
            out.append(
                {
                    "id": mid,
                    "name": str(entry.get("name") or mid),
                    "context": int(entry.get("contextWindow") or 0) or None,
                    "output": int(entry.get("maxTokens") or 0) or None,
                    "input": list(entry.get("input") or ["text"]),
                    "tool_call": bool(entry.get("tool_call", False)),
                }
            )
        return out

    def _inspect_pi_drift(
        self, descriptor: dict[str, Any] | None, isolated_dir: Path
    ) -> tuple[str, list[str]]:
        models_path = isolated_dir / "models.json"
        settings_path = isolated_dir / "settings.json"
        if not models_path.is_file() or not settings_path.is_file():
            return "not_configured", []
        if descriptor is None or not descriptor.get("active_model"):
            return "not_configured", []
        try:
            cfg = json.loads(models_path.read_text(encoding="utf-8"))
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return "action_required", [
                f"Could not read Pi config ({str(exc)[:120]}). Fix the file or restore its backup, then retry."
            ]
        if not isinstance(cfg, dict) or not isinstance(settings, dict):
            return "action_required", ["Pi config is malformed. Restore its backup or reconnect Pi."]
        prov = ((cfg.get("providers") or {}).get("mac_harness_local") or {})
        if not isinstance(prov, dict):
            return "drifted", ["Pi mac_harness_local provider entry is malformed. Sync to rebuild it."]
        plist = prov.get("models")
        if not isinstance(plist, list):
            return "drifted", ["Pi mac_harness_local provider has no models list. Sync to add verified models."]
        entries: dict[str, dict[str, Any]] = {}
        for entry in plist:
            if isinstance(entry, dict) and entry.get("id"):
                entries.setdefault(str(entry["id"]), entry)
        drift: list[str] = []
        expected_url = str(descriptor.get("openai_base_url") or "")
        if expected_url and str(prov.get("baseUrl") or "") != expected_url.rstrip("/"):
            drift.append(
                f"baseUrl is {prov.get('baseUrl')!r} (expected {expected_url.rstrip('/')!r})."
            )
        active_model = str(descriptor.get("active_model") or "")

        def _expected_input(record: dict[str, Any]) -> list[str]:
            return ["text", "image"] if (record.get("is_vlm") and record.get("vision_enabled")) else ["text"]

        def _verify_entry(
            label: str,
            entry: dict[str, Any],
            rec: dict[str, Any],
            fallback_ctx: int,
            fallback_out: int,
            expected_input: list[str] | None = None,
        ) -> None:
            exp_ctx = int(rec.get("context_length") or fallback_ctx)
            got_ctx = int(entry.get("contextWindow") or 0)
            if got_ctx != exp_ctx:
                drift.append(f"{label} contextWindow is {got_ctx} (expected {exp_ctx}).")
            exp_out = int(rec.get("output_limit") or fallback_out)
            got_out = int(entry.get("maxTokens") or 0)
            if got_out != exp_out:
                drift.append(f"{label} maxTokens is {got_out} (expected {exp_out}).")
            exp_input = expected_input if expected_input is not None else _expected_input(rec)
            got_input = entry.get("input")
            if got_input != exp_input:
                drift.append(f"{label} input is {got_input} (expected {exp_input}).")
            exp_tools = bool(rec.get("supports_tools", True))
            if bool(entry.get("tool_call", False)) != exp_tools:
                drift.append(f"{label} tool_call is {entry.get('tool_call')} (expected {exp_tools}).")

        verified_records = self._registered_models_for_sync(descriptor)
        verified_ids = {str(rec.get("model_id") or "") for rec in verified_records}
        active_verified = descriptor.get("verified") is True or active_model in verified_ids
        fallback_ctx = int(descriptor.get("context_limit") or 65536)
        fallback_out = int(descriptor.get("output_limit") or 16384)
        active_entry = entries.get("ojasrun/active")
        if active_entry is None:
            drift.append("Missing Pi alias 'ojasrun/active'.")
        else:
            _verify_entry("ojasrun/active", active_entry, descriptor, fallback_ctx, fallback_out)
        everyday_entry = entries.get("ojasrun/everyday")
        if everyday_entry is None:
            drift.append("Missing Pi alias 'ojasrun/everyday'.")
        else:
            _verify_entry(
                "ojasrun/everyday",
                everyday_entry,
                descriptor,
                fallback_ctx,
                fallback_out,
                expected_input=["text", "image"] if _vision_available(descriptor) else ["text"],
            )
        vision_entry = entries.get("ojasrun/vision")
        if _vision_available(descriptor):
            if vision_entry is None:
                drift.append("Missing Pi alias 'ojasrun/vision'.")
            else:
                got_ctx = int(vision_entry.get("contextWindow") or 0)
                if got_ctx != fallback_ctx:
                    drift.append(f"ojasrun/vision contextWindow is {got_ctx} (expected {fallback_ctx}).")
                got_out = int(vision_entry.get("maxTokens") or 0)
                if got_out != fallback_out:
                    drift.append(f"ojasrun/vision maxTokens is {got_out} (expected {fallback_out}).")
                got_input = vision_entry.get("input")
                if got_input != ["text", "image"]:
                    drift.append(
                        f"ojasrun/vision input is {got_input} (expected ['text', 'image'])."
                    )
        elif vision_entry is not None:
            drift.append("Stale alias 'ojasrun/vision' present while vision backend is unavailable.")
        if active_model and active_verified and active_model not in entries:
            drift.append(f"Active model '{active_model}' not listed in Pi models.json.")
        for rec in verified_records:
            mid = str(rec.get("model_id") or "")
            entry = entries.get(mid)
            if entry is None:
                drift.append(f"Verified model missing from Pi models.json: {mid}.")
                continue
            _verify_entry(mid, entry, rec, int(descriptor.get("context_limit") or 65536), int(descriptor.get("output_limit") or 16384))
        if settings.get("defaultProvider") == "mac_harness_local":
            default_model = str(settings.get("defaultModel") or "")
            if default_model and default_model not in entries:
                drift.append(f"Pi defaultModel '{default_model}' is not in models.json.")
        if drift:
            return "drifted", drift
        return "synced", []

    def _auto_register_opted_in(self, connector_id: str, saved: dict[str, Any]) -> bool:
        """Explicit opt-in only. Detection, drift, and prior connects never opt a harness in."""
        if connector_id not in AUTO_REGISTER_HARNESSES:
            return False
        return saved.get("auto_register") is True

    def _set_auto_register_preference(
        self, connector_id: str, enabled: bool
    ) -> dict[str, Any]:
        if connector_id not in CONNECTOR_IDS:
            raise ValueError(f"Unknown connector: {connector_id}")
        item = self.get_connector(connector_id, force_refresh=True)
        if connector_id not in AUTO_REGISTER_HARNESSES:
            self.audit.log(
                "connector.preference",
                outcome="skipped",
                target=connector_id,
                details={"auto_register": enabled, "reason": "manual_setup"},
            )
            return {
                "ok": False,
                "skipped": True,
                "manual": True,
                "message": (
                    f"{item.get('name', connector_id)} uses manual setup and does not support "
                    "automatic model registration."
                ),
                "connector": item,
            }
        if enabled and not item.get("detected"):
            return {
                "ok": False,
                "skipped": True,
                "message": (
                    f"{item.get('name', connector_id)} is not installed. Install it first, then enable "
                    "automatic model registration."
                ),
                "connector": item,
            }
        self._update_connector_state(
            connector_id,
            {"auto_register": bool(enabled), "last_checked": _now()},
        )
        self.audit.log(
            "connector.preference",
            outcome="ok",
            target=connector_id,
            details={"auto_register": bool(enabled)},
        )
        if enabled:
            if item.get("connected"):
                msg = (
                    f"Automatic model registration enabled for {item.get('name', connector_id)}. "
                    "Newly verified models will be appended without replacing existing entries."
                )
            else:
                msg = (
                    f"Automatic model registration enabled for {item.get('name', connector_id)}. "
                    "Connect it once to write the current verified model list."
                )
        else:
            msg = (
                f"Automatic model registration disabled for {item.get('name', connector_id)}. "
                "Existing configuration was left unchanged; Disconnect or Restore Backup reverts it."
            )
        return {"ok": True, "message": msg, "connector": self.get_connector(connector_id)}

    def _capture_opencode_baseline(self, saved: dict[str, Any]) -> dict[str, Any]:
        oc_path = self.opencode_config_path
        # Capture the user's pre-connect configuration exactly once. Never replace a
        # baseline with a later (connector-modified) file, even if its backup went missing.
        # A completed restore clears the marker so the next connect captures a fresh baseline.
        if "opencode_baseline_captured" in saved:
            if saved.get("opencode_baseline_captured") is True:
                return {}
        elif "backup_existed" in saved:
            return {}
        if oc_path.is_file():
            raw = oc_path.read_bytes()
            backup_dir = ensure_private_dir(self.connectors_dir / "opencode" / "backups")
            backup_file = backup_dir / f"preconnect-{time.time_ns()}.jsonc.bak"
            backup_file.write_bytes(raw)
            os.chmod(backup_file, 0o600)
            try:
                mode = oc_path.stat().st_mode & 0o777
            except OSError:
                mode = 0o600
            return {
                "backup_path": str(backup_file),
                "backup_existed": True,
                "backup_mode": mode,
                "opencode_baseline_captured": True,
            }
        return {
            "backup_path": None,
            "backup_existed": False,
            "opencode_baseline_captured": True,
        }

    def _capture_pi_baseline(self, saved: dict[str, Any]) -> dict[str, Any]:
        if saved.get("pi_baseline_captured"):
            return {}
        isolated_dir = self.connectors_dir / "pi" / "agent-dir"
        models_path = isolated_dir / "models.json"
        settings_path = isolated_dir / "settings.json"
        patch: dict[str, Any] = {
            "pi_baseline_captured": True,
            "had_models": models_path.is_file(),
            "had_settings": settings_path.is_file(),
        }
        if models_path.is_file() or settings_path.is_file():
            backup_dir = ensure_private_dir(self.connectors_dir / "pi" / "backups")
            stamp = int(time.time() * 1000)
            if models_path.is_file():
                bm = backup_dir / f"models.preconnect-{stamp}.json"
                bm.write_bytes(models_path.read_bytes())
                os.chmod(bm, 0o600)
                patch["backup_models_path"] = str(bm)
            else:
                patch["backup_models_path"] = None
            if settings_path.is_file():
                bs = backup_dir / f"settings.preconnect-{stamp}.json"
                bs.write_bytes(settings_path.read_bytes())
                os.chmod(bs, 0o600)
                patch["backup_settings_path"] = str(bs)
            else:
                patch["backup_settings_path"] = None
        else:
            patch["backup_models_path"] = None
            patch["backup_settings_path"] = None
        return patch

    def _sync_opencode_from_descriptor(self, descriptor: dict[str, Any]) -> dict[str, Any]:
        """JSONC-safe OpenCode writer: append verified models, prune dead/hash entries.

        Preserves unrelated providers, existing model entries, user defaults, and
        custom provider options. A timestamped backup is kept for every rewrite.
        """
        oc_path = self.opencode_config_path
        oc_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        raw_data: dict[str, Any] = {}
        existing_provider: dict[str, Any] = {}
        existing_options: dict[str, Any] = {}
        existing_models: dict[str, Any] = {}
        backup_path: str | None = None
        had_comments = False
        existed_before = oc_path.is_file()
        # New configs are private (0600); existing configs keep their exact mode
        # (or narrower), never widening a private 0600 config to 0644.
        existing_mode = 0o600
        if existed_before:
            try:
                existing_mode = oc_path.stat().st_mode & 0o777
            except OSError:
                existing_mode = 0o600
            raw_text = oc_path.read_text(encoding="utf-8")
            raw_data, had_comments = _parse_jsonc(raw_text)
            backup_dir = ensure_private_dir(self.connectors_dir / "opencode" / "backups")
            backup_file = backup_dir / f"opencode.jsonc.{time.time_ns()}.bak"
            backup_file.write_text(raw_text, encoding="utf-8")
            os.chmod(backup_file, 0o600)
            backup_path = str(backup_file)

        providers = raw_data.get("provider")
        if not isinstance(providers, dict):
            providers = {}
            raw_data["provider"] = providers
        # Never remove unrelated providers (even legacy ones from older builds).
        if isinstance(providers.get("ojasrun-local"), dict):
            existing_provider = copy.deepcopy(providers["ojasrun-local"])
            if isinstance(existing_provider.get("options"), dict):
                existing_options = copy.deepcopy(existing_provider["options"])
            if isinstance(existing_provider.get("models"), dict):
                existing_models = copy.deepcopy(existing_provider["models"])

        active_model = str(descriptor.get("active_model") or "")
        engine_label = {
            "llama_cpp": "llama-server",
            "strata_poly": "Strata Poly (DFlash-2)",
        }.get(str(descriptor.get("engine_kind") or "omlx"), "oMLX")
        ctx_limit = int(descriptor.get("context_limit") or 65536)
        out_limit = int(descriptor.get("output_limit") or 16384)
        base_url = validate_loopback_url(
            str(descriptor.get("openai_base_url") or "http://127.0.0.1:8765/v1")
        )
        active_input = (
            ["text", "image"]
            if (descriptor.get("is_vlm") and descriptor.get("vision_enabled"))
            else ["text"]
        )
        # ojasrun/everyday escalates image requests to an enabled vision sidecar,
        # matching OjasRun's /api/connect/sync-opencode contract; active stays pinned.
        everyday_input = ["text", "image"] if _vision_available(descriptor) else ["text"]

        # Keep existing valid non-hash entries; prune only stale commit-hash keys.
        models: dict[str, Any] = {}
        managed_alias_keys = {"active", "local-only", "auto", "everyday", "vision"}
        seen_existing_ids: set[str] = set()
        for key, entry in existing_models.items():
            if not isinstance(entry, dict):
                continue
            eid = str(entry.get("id") or "")
            if _COMMIT_HASH_RE.fullmatch(str(key)) or _COMMIT_HASH_RE.fullmatch(eid):
                continue
            if key in managed_alias_keys or eid == "ojasrun/vision":
                continue
            if eid and eid in seen_existing_ids:
                # Avoid duplicate individual identities; keep the first user entry intact.
                continue
            if eid:
                seen_existing_ids.add(eid)
            models[key] = entry

        def _update_capabilities(existing: dict[str, Any], generated: dict[str, Any]) -> dict[str, Any]:
            """Update verified capabilities while preserving user names and custom fields."""
            merged = dict(existing)
            for key, value in generated.items():
                if key == "name" and existing.get("name"):
                    continue
                merged[key] = value
            return merged

        def _find_model_key(mid: str) -> str | None:
            for key, entry in models.items():
                if key in managed_alias_keys:
                    continue
                if isinstance(entry, dict) and str(entry.get("id") or "") == mid:
                    return key
            return None

        def _free_slug(base: str) -> str:
            base = base or "model"
            if base in managed_alias_keys or _COMMIT_HASH_RE.fullmatch(base):
                base = f"model-{hashlib.sha1(base.encode('utf-8')).hexdigest()[:8]}"
            if base not in models:
                return base
            suffix = "ojasrun"
            candidate = f"{base}-{suffix}"
            counter = 2
            while candidate in models:
                candidate = f"{base}-{suffix}-{counter}"
                counter += 1
            return candidate

        reg_models = self._registered_models_for_sync(descriptor)
        verified_ids = {str(rec.get("model_id") or "") for rec in reg_models}
        active_verified = descriptor.get("verified") is True or active_model in verified_ids
        for rec in reg_models:
            mid = str(rec.get("model_id") or "")
            if not mid:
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
            generated = {
                "id": mid,
                "name": f"OjasRun {mid} ({rec_eng})",
                "tool_call": bool(rec.get("supports_tools", True)),
                "modalities": {"input": rec_input, "output": ["text"]},
                "limit": {
                    "context": int(rec.get("context_length") or ctx_limit),
                    "output": int(rec.get("output_limit") or out_limit),
                },
            }
            existing_key = _find_model_key(mid)
            if existing_key is not None:
                # Same individual identity already registered: update capabilities only.
                models[existing_key] = _update_capabilities(models[existing_key], generated)
                continue
            preferred = _model_slug_for(rec)
            if (
                preferred in managed_alias_keys
                or _COMMIT_HASH_RE.fullmatch(preferred)
                or preferred in models
            ):
                preferred = _free_slug(preferred)
            models[preferred] = generated

        if active_model and active_verified and not _COMMIT_HASH_RE.fullmatch(active_model):
            if _find_model_key(active_model) is None:
                active_slug = _free_slug(
                    re.sub(r"[^a-z0-9.]+", "-", active_model.lower()).strip("-")
                )
                models[active_slug] = {
                    "id": active_model,
                    "name": f"OjasRun {active_model} ({engine_label})",
                    "tool_call": bool(descriptor.get("supports_tools", True)),
                    "modalities": {"input": active_input, "output": ["text"]},
                    "limit": {"context": ctx_limit, "output": out_limit},
                }

        def _alias(key: str, generated: dict[str, Any]) -> None:
            previous = existing_models.get(key)
            merged = dict(previous) if isinstance(previous, dict) else {}
            previous_name = merged.get("name") if isinstance(previous, dict) else None
            merged.update(generated)
            if previous_name:
                # Preserve a user-customized display name/default on managed aliases.
                merged["name"] = previous_name
            models[key] = merged

        _alias(
            "active",
            {
                "id": "ojasrun/active",
                "name": f"OjasRun Active ({active_model} · {engine_label})",
                "tool_call": True,
                "modalities": {"input": active_input, "output": ["text"]},
                "limit": {"context": ctx_limit, "output": out_limit},
            },
        )
        _alias(
            "everyday",
            {
                "id": "ojasrun/everyday",
                "name": f"OjasRun Everyday ({active_model} · {engine_label})",
                "tool_call": bool(descriptor.get("supports_tools", True)),
                "modalities": {"input": everyday_input, "output": ["text"]},
                "limit": {"context": ctx_limit, "output": out_limit},
            },
        )
        _alias(
            "local-only",
            {
                "id": "ojasrun/local-only",
                "name": f"OjasRun Local-Only ({active_model} · {engine_label})",
                "tool_call": True,
                "modalities": {"input": active_input, "output": ["text"]},
                "limit": {"context": ctx_limit, "output": out_limit},
            },
        )
        _alias(
            "auto",
            {
                "id": "ojasrun/auto",
                "name": f"OjasRun Auto Cascade ({active_model})",
                "tool_call": True,
                "modalities": {"input": active_input, "output": ["text"]},
                "limit": {"context": ctx_limit, "output": out_limit},
            },
        )
        if _vision_available(descriptor):
            vision_label = _vision_label(descriptor)
            _alias(
                "vision",
                {
                    "id": "ojasrun/vision",
                    "name": f"OjasRun Vision ({active_model} · {vision_label})",
                    "tool_call": bool(descriptor.get("supports_tools", True)),
                    "modalities": {"input": ["text", "image"], "output": ["text"]},
                    "limit": {"context": ctx_limit, "output": out_limit},
                },
            )

        provider_entry = dict(existing_provider)
        provider_entry["name"] = existing_provider.get("name") or (
            f"OjasRun Local Gateway ({active_model})"
        )
        provider_entry["npm"] = existing_provider.get("npm") or "@ai-sdk/openai-compatible"
        options = dict(existing_options)
        options["baseURL"] = base_url
        options.setdefault("apiKey", "ojasrun-local")
        options.setdefault("timeout", 900000)
        provider_entry["options"] = options
        provider_entry["models"] = models
        providers["ojasrun-local"] = provider_entry

        # Preserve the existing file mode (never widen a private 0600 config to 0644).
        write_atomic_json(oc_path, raw_data, chmod_parent=False, file_mode=existing_mode)
        return {
            "synced": True,
            "path": str(oc_path),
            "backup_path": backup_path,
            "had_comments": had_comments,
            "model_count": len(models),
            "active_model": active_model,
            "created": not existed_before,
            "written_sha256": self._file_sha256(oc_path),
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
            "ojasrun-local/everyday",
            "ojasrun-local/local-only",
            f"ojasrun-local/{active_slug}",
            active_model,
        }
        if _vision_available(descriptor):
            expected_refs.add("ojasrun-local/vision")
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
            if (saved.get("verified") is True or saved.get("connected") is True) and status == "detected":
                status = "verified"
            if sandbox_exec is None and status in {"detected", "verified"}:
                note = "macOS sandbox-exec unavailable; write containment is required for runs."
        opted_in = self._auto_register_opted_in("opencode", saved)
        connected = bool(
            binary is not None
            and status in {"detected", "verified"}
            and (saved.get("verified") is True or saved.get("connected") is True)
        )
        desc = self._provider_descriptor()
        # Drift detection is read-only and never opts a harness into automatic registration.
        if connected:
            sync_state, drift_details = self._inspect_opencode_drift(desc)
        else:
            sync_state, drift_details = "not_configured", []
        available_models = self._opencode_available_models() if connected else []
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
            "connected": connected,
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
                "auto_register": opted_in,
                "auto_register_supported": True,
                "registration_mode": "automatic" if opted_in else "manual",
                "available_models": available_models,
                "last_synced": saved.get("last_synced"),
                "backup_path": saved.get("backup_path"),
                "backup_available": bool(saved.get("backup_path") and Path(str(saved["backup_path"])).is_file()),
                "restore_available": bool(
                    (saved.get("backup_path") and Path(str(saved["backup_path"])).is_file())
                    or saved.get("created_by_connector") is True
                ),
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
            elif run_err:
                note = run_err
            elif err:
                note = _first_line(redact_secrets(err))
        opted_in = self._auto_register_opted_in("pi", saved)
        pi_config_present = (isolated_dir / "models.json").is_file() and (
            isolated_dir / "settings.json"
        ).is_file()
        pi_verified = bool(saved.get("connected") is True or saved.get("rpc_verified") is True)
        if binary is not None and status == "detected" and pi_verified and pi_config_present:
            status = "connected"
        connected = bool(status == "connected" and pi_verified)
        desc = self._provider_descriptor()
        pi_sync_state = "not_configured"
        pi_drift: list[str] = []
        if connected and pi_config_present and desc and desc.get("active_model"):
            pi_sync_state, pi_drift = self._inspect_pi_drift(desc, isolated_dir)
        available_models = self._pi_available_models() if connected else []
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
            "connected": connected,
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
                "auto_register": opted_in,
                "auto_register_supported": True,
                "registration_mode": "automatic" if opted_in else "manual",
                "available_models": available_models,
                "last_synced": saved.get("last_synced"),
                "backup_path": saved.get("backup_models_path") or saved.get("backup_settings_path"),
                "backup_available": bool(
                    (saved.get("backup_models_path") and Path(str(saved["backup_models_path"])).is_file())
                    or (saved.get("backup_settings_path") and Path(str(saved["backup_settings_path"])).is_file())
                ),
                "restore_available": saved.get("pi_baseline_captured") is True,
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
                "auto_register": False,
                "auto_register_supported": False,
                "registration_mode": "manual",
                "available_models": [],
                "restore_available": False,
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
                "auto_register": False,
                "auto_register_supported": False,
                "registration_mode": "manual",
                "available_models": [],
                "backup_path": next(iter((saved.get("backups") or {}).values()), None),
                "backup_available": bool(
                    any(Path(str(p)).is_file() for p in (saved.get("backups") or {}).values())
                ),
                "restore_available": bool(saved.get("mcp_config_path")),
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
        # Hermes setup is manual (copy the MCP snippet); detection never implies connection.
        if status == "connected":
            status = "detected"
        return {
            "id": "hermes",
            "name": "Hermes Agent",
            "role": "harness",
            "category": "desktop_agent",
            "protocol": "ACP + MCP stdio",
            "description": "Detect Hermes Agent desktop/CLI and share the isolated local-worker-mcp configuration. MCP setup is manual.",
            "status": status,
            "sync_state": "not_configured",
            "drift_details": [],
            "detected": bool(app_exists or binary is not None),
            "connected": False,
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
                "auto_register": False,
                "auto_register_supported": False,
                "registration_mode": "manual",
                "available_models": [],
                "restore_available": False,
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
                "auto_register": False,
                "auto_register_supported": False,
                "registration_mode": "runtime_provider",
                "restore_available": False,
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

        if options.get("preference_only"):
            return self._set_auto_register_preference(
                connector_id, bool(options.get("auto_register", True))
            )
        if options.get("restore_backup"):
            return self._restore_connector_backup(connector_id)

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
            msg = (
                "OpenCode is not installed or not on PATH. Install it with Homebrew "
                "(brew install opencode), then click Connect again."
            )
            self._update_connector_state(
                "opencode", {"connected": False, "verified": False, "last_checked": _now(), "last_error": msg}
            )
            self.audit.log("connector.connect", outcome="failed", target="opencode", details={"error": msg})
            return {"ok": False, "skipped": False, "manual": False, "message": msg, "connector": self.get_connector("opencode")}

        saved = self._load_state().get("connectors", {}).get("opencode", {})
        pref_patch: dict[str, Any] = {}
        if "auto_register" in options:
            # Only an explicit user preference (never detection or drift) opts OpenCode in.
            pref_patch["auto_register"] = options.get("auto_register") is True
            self._update_connector_state("opencode", pref_patch)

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
                    reason = redact_secrets(str(last_err or "health check timed out")[:200])
                    msg = (
                        f"OpenCode did not pass its health check ({reason}). Ensure opencode starts from a terminal, "
                        "then click Retry. opencode.jsonc was not changed."
                    )
                    self._update_connector_state(
                        "opencode",
                        {"connected": False, "verified": False, "last_checked": _now(), "last_error": msg},
                    )
                    self.audit.log("connector.connect", outcome="failed", target="opencode", details={"error": msg})
                    return {"ok": False, "skipped": False, "manual": False, "message": msg, "connector": self.get_connector("opencode")}

                desc = options.get("descriptor") if isinstance(options.get("descriptor"), dict) else self._provider_descriptor()
                if desc and desc.get("active_model"):
                    if options.get("base_url"):
                        desc = {**desc, "openai_base_url": validate_loopback_url(str(options["base_url"]))}
                    if options.get("model"):
                        desc = {**desc, "active_model": str(options["model"])}

                baseline = self._capture_opencode_baseline(saved)
                if baseline:
                    self._update_connector_state("opencode", baseline)
                sync_note = ""
                if desc and desc.get("active_model"):
                    try:
                        sync_res = self._sync_opencode_from_descriptor(desc)
                    except Exception as exc:
                        msg = (
                            "OpenCode verified, but updating opencode.jsonc failed: "
                            f"{redact_secrets(str(exc)[:200])}. Check file permissions or restore its backup, then Retry."
                        )
                        self._update_connector_state(
                            "opencode",
                            {"connected": False, "verified": False, "last_checked": _now(), "last_error": msg},
                        )
                        self.audit.log("connector.connect", outcome="failed", target="opencode", details={"error": msg})
                        return {"ok": False, "skipped": False, "manual": False, "message": msg, "connector": self.get_connector("opencode")}
                    sync_note = (
                        f" Registered {sync_res['model_count']} model(s) in {sync_res['path']}; "
                        "existing entries and defaults were preserved."
                    )
                    if sync_res.get("had_comments"):
                        sync_note += " JSONC comments were saved in a backup before rewriting."
                    state_patch: dict[str, Any] = {
                        "connected": True,
                        "verified": True,
                        "last_checked": _now(),
                        "last_error": None,
                        "health_latency_ms": latency_ms,
                        "last_synced": _now(),
                        "created_by_connector": bool(sync_res.get("created")),
                        **pref_patch,
                    }
                else:
                    sync_note = " No active verified model was available yet, so opencode.jsonc was not changed."
                    state_patch = {
                        "connected": True,
                        "verified": True,
                        "last_checked": _now(),
                        "last_error": None,
                        "health_latency_ms": latency_ms,
                        **pref_patch,
                    }
                self._update_connector_state("opencode", state_patch)
                self.audit.log(
                    "connector.connect",
                    outcome="ok",
                    target="opencode",
                    details={"health_latency_ms": latency_ms, "auto_register": bool(self._load_state().get("connectors", {}).get("opencode", {}).get("auto_register") is True)},
                )
                pref_note = (
                    " Automatic registration is on for newly verified models."
                    if self._load_state().get("connectors", {}).get("opencode", {}).get("auto_register") is True
                    else " Automatic registration for future models is off; enable it in Harnesses to opt in."
                )
                return {
                    "ok": True,
                    "skipped": False,
                    "manual": False,
                    "message": f"OpenCode connected and verified in {latency_ms} ms.{sync_note}{pref_note}",
                    "connector": self.get_connector("opencode"),
                }
            except PermissionError as exc:
                msg = (
                    f"macOS blocked running OpenCode ({str(exc)[:160]}). Allow the app or terminal in "
                    "System Settings > Privacy & Security, then click Retry."
                )
                self._update_connector_state("opencode", {"connected": False, "last_checked": _now(), "last_error": msg})
                self.audit.log("connector.connect", outcome="denied", target="opencode", details={"error": msg})
                return {"ok": False, "skipped": False, "manual": False, "message": msg, "connector": self.get_connector("opencode")}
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

    def _connect_pi(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        options = options or {}
        binary = _find_executable("pi", (Path.home() / ".local/bin/pi", Path.home() / ".pi/agent/bin/pi"))
        if binary is None:
            msg = (
                "Pi is not installed or ~/.local/bin/pi was not found. Install Pi CLI, then click "
                "Provision & verify again."
            )
            self._update_connector_state(
                "pi", {"connected": False, "last_checked": _now(), "rpc_verified": False, "last_error": msg}
            )
            self.audit.log("connector.connect", outcome="failed", target="pi", details={"error": msg})
            return {"ok": False, "skipped": False, "manual": False, "message": msg, "connector": self.get_connector("pi")}

        saved = self._load_state().get("connectors", {}).get("pi", {})
        pref_patch: dict[str, Any] = {}
        if "auto_register" in options:
            # Only an explicit user preference (never detection or drift) opts Pi in.
            pref_patch["auto_register"] = options.get("auto_register") is True
            self._update_connector_state("pi", pref_patch)

        default_url, default_model = self._active_endpoint_defaults()
        desc = options.get("descriptor") if isinstance(options.get("descriptor"), dict) else self._provider_descriptor()
        raw_url = str(options.get("base_url") or (desc or {}).get("openai_base_url") or default_url)
        try:
            safe_url = validate_loopback_url(raw_url)
        except ValueError:
            msg = "Pi only supports loopback endpoints (127.0.0.1 or localhost). Update the URL, then retry."
            self._update_connector_state("pi", {"last_checked": _now(), "last_error": msg})
            return {"ok": False, "skipped": False, "manual": False, "message": msg, "connector": self.get_connector("pi")}
        model_id = str(options.get("model") or (desc or {}).get("active_model") or default_model or "local-model").strip() or "local-model"
        ctx_win = int((desc or {}).get("context_limit") or 65536)
        max_out = int((desc or {}).get("output_limit") or 16384)
        active_input = (
            ["text", "image"]
            if ((desc or {}).get("is_vlm") and (desc or {}).get("vision_enabled"))
            else ["text"]
        )
        everyday_input = ["text", "image"] if _vision_available(desc) else ["text"]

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
        models_path = isolated_dir / "models.json"
        settings_path = isolated_dir / "settings.json"

        try:
            existing_models_cfg = json.loads(models_path.read_text(encoding="utf-8")) if models_path.is_file() else {}
            existing_settings_cfg = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.is_file() else {}
        except (OSError, ValueError) as exc:
            msg = (
                f"Pi's existing config could not be read ({redact_secrets(str(exc)[:120])}). "
                "Fix the file or restore its backup, then retry. Existing files were left unchanged."
            )
            self._update_connector_state("pi", {"last_checked": _now(), "last_error": msg})
            return {"ok": False, "skipped": False, "manual": False, "message": msg, "connector": self.get_connector("pi")}
        if not isinstance(existing_models_cfg, dict) or not isinstance(existing_settings_cfg, dict):
            msg = "Pi's existing config is not a JSON object. Restore its backup or fix the file, then retry."
            self._update_connector_state("pi", {"last_checked": _now(), "last_error": msg})
            return {"ok": False, "skipped": False, "manual": False, "message": msg, "connector": self.get_connector("pi")}

        baseline = self._capture_pi_baseline(saved)
        if baseline:
            self._update_connector_state("pi", baseline)

        def _model_entry(entry_id: str, name: str, rec: dict[str, Any], fallback_ctx: int, fallback_out: int, fallback_input: list[str]) -> dict[str, Any]:
            return {
                "id": entry_id,
                "name": name,
                "reasoning": bool(rec.get("reasoning", False)),
                "input": ["text", "image"] if (rec.get("is_vlm") and rec.get("vision_enabled")) else (list(fallback_input) if rec is desc else ["text"]),
                "contextWindow": int(rec.get("context_length") or fallback_ctx),
                "maxTokens": int(rec.get("output_limit") or fallback_out),
                "tool_call": bool(rec.get("supports_tools", True)),
            }

        desired: list[dict[str, Any]] = []
        desired_by_id: dict[str, dict[str, Any]] = {}
        def _add_desired(entry: dict[str, Any]) -> None:
            eid = str(entry.get("id") or "")
            if not eid or eid in desired_by_id:
                return
            desired.append(entry)
            desired_by_id[eid] = entry

        reg_models = self._registered_models_for_sync(desc)
        verified_ids = {str(rec.get("model_id") or "") for rec in reg_models}
        active_verified = (desc or {}).get("verified") is True or model_id in verified_ids
        explicit_model = "model" in options and bool(str(options.get("model") or "").strip())
        _add_desired(_model_entry("ojasrun/active", f"OjasRun Active ({model_id})", desc or {}, ctx_win, max_out, active_input))
        _add_desired(_model_entry("ojasrun/everyday", f"OjasRun Everyday ({model_id})", desc or {}, ctx_win, max_out, everyday_input))
        vision_available = _vision_available(desc)
        if vision_available:
            vision_label = _vision_label(desc)
            _add_desired({
                "id": "ojasrun/vision",
                "name": f"OjasRun Vision ({model_id} · {vision_label})",
                "reasoning": False,
                "input": ["text", "image"],
                "contextWindow": ctx_win,
                "maxTokens": max_out,
                "tool_call": bool((desc or {}).get("supports_tools", True)),
            })
        if model_id != "ojasrun/active" and (active_verified or explicit_model):
            _add_desired(_model_entry(model_id, model_id, desc or {}, ctx_win, max_out, active_input))
        for rec in reg_models:
            rmid = str(rec.get("model_id") or "")
            if not rmid or rmid in desired_by_id:
                continue
            _add_desired(
                _model_entry(
                    rmid,
                    str(rec.get("name") or rmid),
                    rec,
                    ctx_win,
                    max_out,
                    active_input,
                )
            )

        existing_providers = existing_models_cfg.get("providers")
        providers = dict(existing_providers) if isinstance(existing_providers, dict) else {}
        existing_prov = providers.get("mac_harness_local")
        prov = dict(existing_prov) if isinstance(existing_prov, dict) else {}
        prov["baseUrl"] = safe_url.rstrip("/")
        prov.setdefault("api", "openai-completions")
        prov.setdefault("apiKey", "local-only")

        existing_list = prov.get("models") if isinstance(prov.get("models"), list) else []
        merged_models: list[dict[str, Any]] = []
        placed: set[str] = set()
        for entry in existing_list:
            if not isinstance(entry, dict):
                continue
            eid = str(entry.get("id") or "")
            if eid and eid in placed:
                continue
            if eid == "ojasrun/vision" and not vision_available:
                # Remove stale managed vision alias when no vision backend is active.
                continue
            target = desired_by_id.get(eid) if eid else None
            if target is not None:
                merged = dict(entry)
                for key, value in target.items():
                    if key == "name" and entry.get("name"):
                        continue
                    merged[key] = value
                merged_models.append(merged)
                placed.add(eid)
            else:
                merged_models.append(entry)
                if eid:
                    placed.add(eid)
        for entry in desired:
            eid = str(entry.get("id") or "")
            if eid not in placed:
                merged_models.append(entry)
                placed.add(eid)
        prov["models"] = merged_models
        providers["mac_harness_local"] = prov
        models_cfg = dict(existing_models_cfg)
        models_cfg["providers"] = providers

        settings_cfg = dict(existing_settings_cfg)
        if not settings_cfg.get("defaultProvider"):
            settings_cfg["defaultProvider"] = "mac_harness_local"
        if settings_cfg.get("defaultProvider") == "mac_harness_local":
            existing_default_model = str(settings_cfg.get("defaultModel") or "")
            if "model" in options or not existing_default_model or existing_default_model not in placed:
                settings_cfg["defaultModel"] = model_id
        elif not settings_cfg.get("defaultModel"):
            settings_cfg["defaultModel"] = model_id
        settings_cfg.setdefault("defaultThinkingLevel", "off")
        settings_cfg.setdefault("compaction", {"enabled": True, "reserveTokens": 2048, "keepRecentTokens": 6000})
        settings_cfg.setdefault("retry", {"enabled": False})
        settings_cfg.setdefault("extensions", [])
        settings_cfg.setdefault("skills", [])
        settings_cfg.setdefault("prompts", [])
        settings_cfg.setdefault("themes", [])

        write_private_json(models_path, models_cfg)
        write_private_json(settings_path, settings_cfg)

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

        registered_count = len(desired_by_id)
        final_patch: dict[str, Any] = {
            "connected": rpc_verified,
            "last_checked": _now(),
            "last_error": None if rpc_verified else probe_err,
            "rpc_verified": rpc_verified,
            "endpoint_reachable": endpoint_reachable,
            "model_served": model_served,
            "base_url": safe_url,
            "model": model_id,
        }
        if rpc_verified:
            final_patch["last_synced"] = _now()
            final_patch.update(pref_patch)
        self._update_connector_state("pi", final_patch)
        self.audit.log(
            "connector.connect",
            outcome="ok" if rpc_verified else "failed",
            target="pi",
            details={
                "rpc_verified": rpc_verified,
                "endpoint_reachable": endpoint_reachable,
                "model_served": model_served,
                "models": registered_count,
                "error": probe_err,
            },
        )
        if rpc_verified:
            if endpoint_reachable and model_served:
                msg = (
                    f"Pi connected and RPC verified with {registered_count} model(s) registered at {safe_url}. "
                    "Existing entries and defaults were preserved."
                )
            elif endpoint_reachable:
                msg = (
                    f"Pi RPC verified and {registered_count} model(s) registered. The endpoint is reachable, "
                    f"but '{model_id}' is not listed at {safe_url}/models; load it or update the URL, then Test."
                )
            else:
                msg = (
                    f"Pi RPC verified and {registered_count} model(s) registered. The endpoint {safe_url} is not "
                    f"reachable yet ({ep_err or 'offline'}); start the server or update the URL, then Test."
                )
            if self._load_state().get("connectors", {}).get("pi", {}).get("auto_register") is True:
                msg += " Automatic registration is on for newly verified models."
            else:
                msg += " Automatic registration for future models is off; enable it in Harnesses to opt in."
        else:
            reason = redact_secrets(str(probe_err or "RPC verification failed")[:200])
            msg = (
                f"Pi config was written, but RPC verification failed ({reason}). Ensure Pi can start locally, "
                "then click Test or Retry."
            )
        return {"ok": rpc_verified, "skipped": False, "manual": False, "message": msg, "connector": self.get_connector("pi")}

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
            msg = (
                "Claude Code CLI was not found. Install Claude Code so ~/.local/bin/claude is available, "
                "then click Retry."
            )
            self._update_connector_state(
                "claude", {"connected": False, "last_checked": _now(), "last_error": None}
            )
            self.audit.log("connector.connect", outcome="skipped", target="claude", details={"reason": "not_installed"})
            return {"ok": False, "skipped": True, "manual": False, "message": msg, "connector": self.get_connector("claude")}

        project_path = options.get("project_path")
        if not project_path:
            self._update_connector_state(
                "claude",
                {"connected": False, "last_checked": _now(), "last_error": None},
            )
            self.audit.log("connector.connect", outcome="skipped", target="claude", details={"reason": "project_required"})
            return {
                "ok": False,
                "skipped": True,
                "manual": True,
                "message": "Claude Code needs a project folder for its project-scoped .mcp.json. Choose a folder to install.",
                "connector": self.get_connector("claude"),
            }

        project = validate_workspace_path(project_path, state_dir=self.state_dir)
        target = project / ".mcp.json"
        saved = self._load_state().get("connectors", {}).get("claude", {})
        backups = dict(saved.get("backups") or {})
        backup_dir = ensure_private_dir(self.connectors_dir / "claude" / "backups")
        proj_hash = hashlib.sha256(str(project).encode("utf-8")).hexdigest()[:16]
        target_mode = 0o644
        if target.is_file():
            try:
                target_mode = target.stat().st_mode & 0o777
            except OSError:
                target_mode = 0o644
            existing = json.loads(target.read_text(encoding="utf-8"))
            backup_file = backup_dir / f"{proj_hash}.mcp.json"
            backup_file.write_bytes(target.read_bytes())
            os.chmod(backup_file, 0o600)
            backups[str(target)] = str(backup_file)
        else:
            existing = {}
        if not isinstance(existing, dict):
            msg = "The project's .mcp.json is not a JSON object. Fix the file, then retry; it was left unchanged."
            return {"ok": False, "skipped": False, "manual": False, "message": msg, "connector": self.get_connector("claude")}
        mcp_servers = existing.get("mcpServers")
        if mcp_servers is None:
            mcp_servers = {}
        if not isinstance(mcp_servers, dict):
            msg = "The project's .mcp.json has a malformed mcpServers entry. Fix it, then retry; it was left unchanged."
            return {"ok": False, "skipped": False, "manual": False, "message": msg, "connector": self.get_connector("claude")}
        mcp_servers["local-worker"] = self._local_worker_mcp_config()["mcpServers"]["local-worker"]
        existing["mcpServers"] = mcp_servers
        # Never chmod the user's project root directory; preserve existing file mode.
        write_atomic_json(target, existing, chmod_parent=False, file_mode=target_mode)
        mcp_path = str(target)
        self._update_connector_state(
            "claude",
            {
                "connected": True,
                "last_checked": _now(),
                "last_error": None,
                "mcp_config_path": mcp_path,
                "backups": backups,
            },
        )
        self.audit.log("connector.connect", outcome="ok", target="claude", details={"mcp_config_path": mcp_path})
        msg = f"Claude Code connected (wrote {mcp_path}). Existing MCP servers were preserved; Disconnect restores the backup."
        return {"ok": True, "skipped": False, "manual": False, "message": msg, "connector": self.get_connector("claude")}

    def _connect_hermes(self, options: dict[str, Any]) -> dict[str, Any]:
        app_exists = HERMES_APP.is_dir()
        binary = _find_executable("hermes", (Path.home() / ".local/bin/hermes",))
        if not app_exists and binary is None:
            msg = "Hermes Agent was not found. Install Hermes Agent, then click Retry."
            self._update_connector_state("hermes", {"connected": False, "last_checked": _now(), "last_error": None})
            self.audit.log("connector.connect", outcome="skipped", target="hermes", details={"reason": "not_installed"})
            return {"ok": False, "skipped": True, "manual": False, "message": msg, "connector": self.get_connector("hermes")}
        if options.get("launch") and app_exists:
            _run_quick(["open", "-a", str(HERMES_APP)], timeout=5.0)
        self._update_connector_state("hermes", {"connected": False, "last_checked": _now(), "last_error": None})
        self.audit.log("connector.connect", outcome="skipped", target="hermes", details={"reason": "manual_setup"})
        msg = (
            "Hermes Agent uses manual MCP setup. Copy the configuration snippet into Hermes; "
            "MacLLMOp does not write Hermes configuration or register models automatically."
        )
        return {"ok": False, "skipped": True, "manual": True, "message": msg, "connector": self.get_connector("hermes")}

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
            else (
                f"No live loopback server responded ({len(info['metadata']['profiles'])} profile(s) available offline). "
                "Start a loopback server, then click Probe again."
            )
        )
        return {"ok": ok, "skipped": False, "manual": False, "message": msg, "connector": info}

    def _restore_connector_backup(self, connector_id: str) -> dict[str, Any]:
        """Restore the pre-connect backup when one exists; writes are then disabled."""
        saved = self._load_state().get("connectors", {}).get(connector_id, {})
        if connector_id == "opencode":
            backup = saved.get("backup_path")
            oc_path = self.opencode_config_path
            if backup and Path(str(backup)).is_file() and saved.get("backup_existed") is not False:
                mode = int(saved.get("backup_mode") or 0o600)
                raw = Path(str(backup)).read_bytes()
                _atomic_write_bytes(oc_path, raw, mode=mode)
                self._update_connector_state(
                    "opencode",
                    {
                        "connected": False,
                        "verified": False,
                        "backup_path": None,
                        "backup_existed": False,
                        "opencode_baseline_captured": False,
                        "created_by_connector": False,
                        "last_synced": None,
                        "last_checked": _now(),
                        "last_error": None,
                    },
                )
                self._invalidate_cache()
                return {
                    "ok": True,
                    "skipped": False,
                    "manual": False,
                    "message": "Restored OpenCode's pre-connect configuration from backup and disabled automatic writes.",
                    "connector": self.get_connector("opencode"),
                }
            if saved.get("backup_existed") is False and saved.get("created_by_connector") is True:
                oc_path.unlink(missing_ok=True)
                self._update_connector_state(
                    "opencode",
                    {
                        "connected": False,
                        "verified": False,
                        "backup_path": None,
                        "backup_existed": False,
                        "opencode_baseline_captured": False,
                        "created_by_connector": False,
                        "last_synced": None,
                        "last_checked": _now(),
                        "last_error": None,
                    },
                )
                self._invalidate_cache()
                return {
                    "ok": True,
                    "skipped": False,
                    "manual": False,
                    "message": "Removed the opencode.jsonc created during connect and disabled automatic writes.",
                    "connector": self.get_connector("opencode"),
                }
            return {
                "ok": False,
                "skipped": True,
                "manual": False,
                "message": "No pre-connect OpenCode backup is available to restore. Existing opencode.jsonc was left unchanged.",
                "connector": self.get_connector("opencode"),
            }
        if connector_id == "pi":
            if not saved.get("pi_baseline_captured"):
                return {
                    "ok": False,
                    "skipped": True,
                    "manual": False,
                    "message": "No Pi backup is available. Run a first sync to capture one before restoring.",
                    "connector": self.get_connector("pi"),
                }
            isolated_dir = self.connectors_dir / "pi" / "agent-dir"
            models_path = isolated_dir / "models.json"
            settings_path = isolated_dir / "settings.json"
            restored: list[str] = []
            for target, backup_key, had_key in (
                (models_path, "backup_models_path", "had_models"),
                (settings_path, "backup_settings_path", "had_settings"),
            ):
                backup = saved.get(backup_key)
                if backup and Path(str(backup)).is_file():
                    _atomic_write_bytes(target, Path(str(backup)).read_bytes(), mode=0o600)
                    restored.append(target.name)
                elif saved.get(had_key) is False:
                    target.unlink(missing_ok=True)
                    restored.append(f"removed {target.name}")
            self._update_connector_state(
                "pi",
                {
                    "connected": False,
                    "verified": False,
                    "rpc_verified": False,
                    "last_synced": None,
                    "pi_baseline_captured": False,
                    "backup_models_path": None,
                    "backup_settings_path": None,
                    "last_checked": _now(),
                    "last_error": None,
                },
            )
            self._invalidate_cache()
            changed = ", ".join(restored) if restored else "no changes needed"
            return {
                "ok": True,
                "skipped": False,
                "manual": False,
                "message": f"Restored Pi's pre-connect configuration ({changed}) and disabled automatic writes.",
                "connector": self.get_connector("pi"),
            }
        if connector_id == "claude":
            mcp_path = saved.get("mcp_config_path")
            backups = dict(saved.get("backups") or {})
            if mcp_path and Path(str(mcp_path)).is_file():
                target = Path(str(mcp_path))
                backup_entry = backups.pop(str(target), None)
                backup = Path(str(backup_entry)) if backup_entry else None
                try:
                    if backup is not None and backup.is_file():
                        _atomic_write_bytes(target, backup.read_bytes(), mode=target.stat().st_mode & 0o777)
                        backup.unlink(missing_ok=True)
                        restored_msg = f"Restored {target.name} from backup."
                    else:
                        target_mode = target.stat().st_mode & 0o777
                        data = json.loads(target.read_text(encoding="utf-8"))
                        if isinstance(data.get("mcpServers"), dict):
                            data["mcpServers"].pop("local-worker", None)
                        if data.get("mcpServers"):
                            write_atomic_json(target, data, chmod_parent=False, file_mode=target_mode)
                        else:
                            target.unlink(missing_ok=True)
                        restored_msg = f"Removed local-worker from {target.name}."
                    self._update_connector_state(
                        "claude",
                        {"connected": False, "last_checked": _now(), "mcp_config_path": None, "backups": backups, "last_error": None},
                    )
                    self._invalidate_cache()
                    return {
                        "ok": True,
                        "skipped": False,
                        "manual": False,
                        "message": restored_msg,
                        "connector": self.get_connector("claude"),
                    }
                except (OSError, ValueError) as exc:
                    return {
                        "ok": False,
                        "skipped": False,
                        "manual": False,
                        "message": f"Could not restore Claude's .mcp.json ({redact_secrets(str(exc)[:160])}). Check file permissions, then retry.",
                        "connector": self.get_connector("claude"),
                    }
            return {
                "ok": False,
                "skipped": True,
                "manual": False,
                "message": "No Claude .mcp.json backup is available to restore.",
                "connector": self.get_connector("claude"),
            }
        return {
            "ok": False,
            "skipped": True,
            "manual": True,
            "message": f"{connector_id} does not support backup restore.",
            "connector": self.get_connector(connector_id),
        }

    def disconnect(self, connector_id: str) -> dict[str, Any]:
        if connector_id not in CONNECTOR_IDS:
            raise ValueError(f"Unknown connector: {connector_id}")
        msg = f"Disconnected {connector_id}. Automatic writes are disabled; existing configuration was preserved."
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
                        _atomic_write_bytes(target, backup.read_bytes(), mode=target.stat().st_mode & 0o777)
                        backup.unlink(missing_ok=True)
                    else:
                        target_mode = target.stat().st_mode & 0o777
                        data = json.loads(target.read_text(encoding="utf-8"))
                        if isinstance(data.get("mcpServers"), dict):
                            data["mcpServers"].pop("local-worker", None)
                        if data.get("mcpServers"):
                            write_atomic_json(target, data, chmod_parent=False, file_mode=target_mode)
                        else:
                            target.unlink(missing_ok=True)
                    msg = f"Disconnected Claude Code and restored {target.name}. Automatic writes are disabled."
                except (OSError, ValueError) as exc:
                    msg = (
                        f"Disconnected Claude Code, but restoring {target.name} failed "
                        f"({redact_secrets(str(exc)[:160])}). Restore the backup from {target.parent}, then retry."
                    )
            self._update_connector_state(
                connector_id,
                {"connected": False, "last_checked": _now(), "mcp_config_path": None, "backups": backups},
            )
            self.audit.log("connector.disconnect", outcome="ok", target=connector_id)
            return {"ok": True, "message": msg, "connector": self.get_connector(connector_id)}
        if connector_id == "pi":
            msg = "Disconnected Pi. Its isolated configuration was preserved and automatic writes are disabled; Restore Backup reverts it."
        if connector_id == "opencode":
            msg = "Disconnected OpenCode. opencode.jsonc was preserved and automatic writes are disabled; Restore Backup reverts it."

        self._update_connector_state(
            connector_id,
            {
                "connected": False,
                "verified": False,
                "last_checked": _now(),
                "mcp_config_path": None,
                "rpc_verified": False,
                "last_synced": None,
            },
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
                else "Read-only check: no live loopback model server responded. Start a server, then click Test again."
            )
        elif connector_id == "openbot":
            ok = status == "connected"
            agents = (item.get("metadata") or {}).get("agents") or []
            msg = (
                f"Read-only check: OpenBot automation reachable ({len(agents)} agent(s))."
                if ok
                else (item.get("remediation") or "OpenBot automation is not reachable. Enable Local scripts on an OpenBot agent, then click Test again.")
            )
        else:
            msg = (
                f"Read-only check: {item.get('name', connector_id)} is {status}."
                if ok
                else (item.get("remediation") or f"{item.get('name', connector_id)} is {status}. Check installation, then click Test again.")
            )
        self.audit.log("connector.test", outcome="ok" if ok else "failed", target=connector_id, details={"status": status})
        return {"ok": ok, "message": msg, "connector": item}

    def connect_all_available(self) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        for item in self.list_connectors(force_refresh=True):
            cid = item["id"]
            if not item["detected"]:
                results.append({"id": cid, "ok": False, "skipped": True, "manual": False, "message": "Not installed."})
                continue
            try:
                res = self.connect(cid)
                results.append({
                    "id": cid,
                    "ok": bool(res.get("ok")),
                    "skipped": bool(res.get("skipped", False)),
                    "manual": bool(res.get("manual", False)),
                    "message": res.get("message", ""),
                })
            except Exception as exc:
                results.append({
                    "id": cid,
                    "ok": False,
                    "skipped": False,
                    "manual": False,
                    "message": (
                        f"Could not connect {item.get('name', cid)}: "
                        f"{redact_secrets(str(exc)[:200])}. Check the app installation and permissions, then retry."
                    ),
                })
        connected = sum(1 for r in results if r["ok"] and not r["skipped"])
        skipped_count = sum(1 for r in results if r["skipped"])
        failed_count = sum(1 for r in results if not r["ok"] and not r["skipped"])
        manual_count = sum(1 for r in results if r["manual"])
        self.audit.log(
            "connector.connect_all",
            outcome="ok" if connected > 0 else ("failed" if failed_count > 0 else "skipped"),
            details={"connected": connected, "skipped": skipped_count, "failed": failed_count, "manual": manual_count, "total": len(results)},
        )
        return {
            "ok": connected > 0,
            "connected_count": connected,
            "skipped_count": skipped_count,
            "failed_count": failed_count,
            "manual_count": manual_count,
            "results": results,
            "connectors": self.list_connectors(force_refresh=True),
        }

    def sync_all_connected(self, descriptor: dict[str, Any] | None = None) -> dict[str, Any]:
        """Sync only explicitly connected, opted-in harnesses without reloading the model.

        Never claims success when every harness was skipped or failed. Manual harnesses
        are reported as skipped/manual rather than successful. Disconnected harnesses
        and harnesses without the explicit auto-register preference are never written.
        """
        desc = descriptor if isinstance(descriptor, dict) else self._provider_descriptor()
        results: list[dict[str, Any]] = []
        if not desc or not desc.get("active_model"):
            return {
                "ok": False,
                "synced_count": 0,
                "skipped_count": 0,
                "failed_count": 0,
                "manual_count": 0,
                "results": [],
                "error": "No active OjasRun provider descriptor available.",
                "connectors": self.list_connectors(force_refresh=True),
            }
        for item in self.list_connectors(force_refresh=True):
            cid = item["id"]
            if item.get("role") != "harness":
                continue
            meta = item.get("metadata") or {}
            opted_in = meta.get("auto_register") is True
            if not item.get("detected"):
                results.append({
                    "id": cid, "ok": False, "skipped": True, "manual": False, "synced": False,
                    "sync_state": "not_configured", "message": "Not installed.",
                })
                continue
            if cid == "opencode":
                if not item.get("connected"):
                    results.append({
                        "id": cid, "ok": False, "skipped": True, "manual": False, "synced": False,
                        "sync_state": item.get("sync_state", "not_configured"),
                        "message": "OpenCode is not connected. Connect it explicitly before models can be synced.",
                    })
                    continue
                if not opted_in:
                    results.append({
                        "id": cid, "ok": False, "skipped": True, "manual": False, "synced": False,
                        "sync_state": item.get("sync_state", "not_configured"),
                        "message": "Automatic registration is off for OpenCode. Enable the preference in Harnesses to append newly verified models.",
                    })
                    continue
                try:
                    saved_oc = self._load_state().get("connectors", {}).get("opencode", {})
                    baseline = self._capture_opencode_baseline(saved_oc)
                    if baseline:
                        self._update_connector_state("opencode", baseline)
                    sr = self._sync_opencode_from_descriptor(desc)
                    sync_patch: dict[str, Any] = {"last_synced": _now(), "last_checked": _now()}
                    if sr.get("created"):
                        sync_patch["created_by_connector"] = True
                    self._update_connector_state("opencode", sync_patch)
                    results.append({
                        "id": cid,
                        "ok": True,
                        "skipped": False,
                        "manual": False,
                        "synced": True,
                        "sync_state": "synced",
                        "message": f"Appended/updated {sr['model_count']} model(s) in opencode.jsonc; existing entries and defaults were preserved.",
                    })
                except Exception as exc:
                    results.append({
                        "id": cid,
                        "ok": False,
                        "skipped": False,
                        "manual": False,
                        "synced": False,
                        "sync_state": "action_required",
                        "message": f"Could not update opencode.jsonc ({redact_secrets(str(exc)[:180])}). Check permissions or restore the backup, then retry.",
                    })
            elif cid == "pi":
                if not item.get("connected"):
                    results.append({
                        "id": cid, "ok": False, "skipped": True, "manual": False, "synced": False,
                        "sync_state": item.get("sync_state", "not_configured"),
                        "message": "Pi is not connected. Connect it explicitly before models can be synced.",
                    })
                    continue
                if not opted_in:
                    results.append({
                        "id": cid, "ok": False, "skipped": True, "manual": False, "synced": False,
                        "sync_state": item.get("sync_state", "not_configured"),
                        "message": "Automatic registration is off for Pi. Enable the preference in Harnesses to append newly verified models.",
                    })
                    continue
                try:
                    res = self._connect_pi({"descriptor": desc})
                    synced = bool(res.get("ok"))
                    results.append({
                        "id": cid,
                        "ok": synced,
                        "skipped": False,
                        "manual": False,
                        "synced": synced,
                        "sync_state": "synced" if synced else "action_required",
                        "message": res.get("message", ""),
                    })
                except Exception as exc:
                    results.append({
                        "id": cid,
                        "ok": False,
                        "skipped": False,
                        "manual": False,
                        "synced": False,
                        "sync_state": "action_required",
                        "message": f"Could not update Pi config ({redact_secrets(str(exc)[:180])}). Restore the backup, then retry.",
                    })
            elif cid == "openbot":
                ob_state, ob_drift = self._inspect_openbot_drift(desc)
                if ob_state == "synced":
                    msg = "OpenBot is read-only and uses manual model selection; current agents already match the active model."
                elif ob_drift:
                    msg = f"OpenBot selection is manual: {ob_drift[0]}"
                else:
                    msg = "OpenBot is read-only and uses manual model selection. Select the model in OpenBot UI."
                results.append({
                    "id": cid,
                    "ok": False,
                    "skipped": True,
                    "manual": True,
                    "synced": False,
                    "sync_state": ob_state,
                    "message": msg,
                })
            elif cid == "claude":
                results.append({
                    "id": cid,
                    "ok": False,
                    "skipped": True,
                    "manual": True,
                    "synced": False,
                    "sync_state": item.get("sync_state", "not_configured"),
                    "message": "Claude Code uses project-scoped MCP setup; models are not automatically registered. Copy the config snippet or install into a project.",
                })
            else:
                results.append({
                    "id": cid,
                    "ok": False,
                    "skipped": True,
                    "manual": True,
                    "synced": False,
                    "sync_state": item.get("sync_state", "not_configured"),
                    "message": "Manual configuration required; models are not automatically registered.",
                })
        self._invalidate_cache()
        synced_count = sum(1 for r in results if r.get("synced") is True)
        skipped_count = sum(1 for r in results if r.get("skipped"))
        failed_count = sum(1 for r in results if not r.get("ok") and not r.get("skipped"))
        manual_count = sum(1 for r in results if r.get("manual"))
        self.audit.log(
            "connector.sync_all",
            outcome="ok" if synced_count > 0 else ("failed" if failed_count > 0 else "skipped"),
            details={
                "synced": synced_count,
                "skipped": skipped_count,
                "failed": failed_count,
                "manual": manual_count,
                "total": len(results),
            },
        )
        return {
            "ok": synced_count > 0,
            "synced_count": synced_count,
            "skipped_count": skipped_count,
            "failed_count": failed_count,
            "manual_count": manual_count,
            "results": results,
            "connectors": self.list_connectors(force_refresh=True),
        }
