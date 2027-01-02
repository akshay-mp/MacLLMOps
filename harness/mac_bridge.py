"""Hardened loopback-only HTTP/JSON bridge for the native macOS SwiftUI app.

Security invariants:
  - Binds strictly to 127.0.0.1:0 (ephemeral OS port).
  - Receives a 256-bit CSPRNG bearer token via stdin pipe (never CLI args).
  - Every route — including /api/v1/health — requires Authorization: Bearer <token>
    verified with hmac.compare_digest.
  - Enforces strict Host header (127.0.0.1:<port> | localhost:<port> | [::1]:<port>)
    to block DNS rebinding, and rejects non-loopback Origin headers to block CSRF.
  - Redacts secrets in responses, logs, and audit entries.
  - Preserves unmeasured/null metrics strictly as JSON null (never converted to 0).
"""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import uuid4

from .connectors import CONNECTOR_IDS, ConnectorRegistry
from .llmop import LLMOpManager
from .records import MODEL_LOCK_DIR, read_record, run_path
from .security import (
    AuditLogger,
    ensure_private_dir,
    generate_token,
    redact_secrets,
    redact_structure,
    validate_host_header,
    validate_origin_header,
    validate_workspace_path,
    verify_bearer,
)


PROTOCOL_VERSION = 1
_MAX_BODY_BYTES = 1_048_576  # 1 MiB
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")


def _safe_json(path: Path) -> Any | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _safe_jsonl(path: Path, limit: int = 200) -> list[dict[str, Any]]:
    if not path.is_file() or path.is_symlink():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for raw in lines[-limit:]:
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                out.append(obj)
        except ValueError:
            continue
    return out


def _probe_gpu_lock() -> dict[str, Any]:
    lock_file = MODEL_LOCK_DIR / "model.lock"
    if not lock_file.exists():
        return {"locked": False, "lock_path": str(lock_file), "status": "idle"}
    try:
        with lock_file.open("r") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return {"locked": True, "lock_path": str(lock_file), "status": "busy"}
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)
                return {"locked": False, "lock_path": str(lock_file), "status": "idle"}
    except OSError as exc:
        return {"locked": None, "lock_path": str(lock_file), "status": "unknown", "error": str(exc)}


def _list_profiles(workspace: Path) -> list[dict[str, Any]]:
    profiles_dir = workspace / "profiles"
    items: list[dict[str, Any]] = []
    if not profiles_dir.is_dir():
        return items
    ws_resolved = workspace.resolve()
    for path in sorted(profiles_dir.glob("*.json")):
        data = _safe_json(path)
        if not isinstance(data, dict):
            continue
        launcher = data.get("launcher") or []
        launcher_bin = str(launcher[0]).replace("{workspace}", str(ws_resolved)) if launcher else ""
        binary_present = bool(launcher_bin and Path(launcher_bin).is_file())
        if launcher_bin:
            try:
                launcher_rel = Path(launcher_bin).resolve().relative_to(ws_resolved).as_posix()
            except ValueError:
                launcher_rel = launcher_bin
        else:
            launcher_rel = None
        missing_reason = None if binary_present else (
            f"Runtime binary not found at {launcher_rel}" if launcher_rel else "Runtime binary is not configured"
        )
        items.append(
            {
                "id": str(data.get("profile_identity") or path.stem),
                "name": str(data.get("display_model") or data.get("name") or path.stem),
                "runtime": data.get("runtime"),
                "context_limit": data.get("context_limit"),
                "output_cap": data.get("output_cap"),
                "max_slots": data.get("max_slots"),
                "concurrency_levels": data.get("concurrency_levels", []),
                "reasoning": data.get("reasoning"),
                "binary_present": binary_present,
                "launcher_path": launcher_rel,
                "missing_reason": missing_reason,
            }
        )
    return items


def _num_or_none(value: Any) -> float | int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    return None


def _summarize_run_dir(run_dir: Path, source_label: str) -> dict[str, Any] | None:
    req = _safe_json(run_dir / "request.json")
    if not isinstance(req, dict):
        return None
    checkpoint = _safe_json(run_dir / "checkpoint.json") or {}
    result = _safe_json(run_dir / "result.json") or {}
    err = _safe_json(run_dir / "result.err")
    coding = _safe_json(run_dir / "coding-capacity.json") or {}

    status = result.get("status") or checkpoint.get("status")
    if not status:
        status = "failed" if err else "pending"

    milestones_map = checkpoint.get("milestones") if isinstance(checkpoint.get("milestones"), dict) else {}
    accepted_count = sum(
        1
        for m in milestones_map.values()
        if isinstance(m, dict) and m.get("status") == "accepted"
    )
    total_milestones = len(milestones_map) if milestones_map else None

    end_metrics = result.get("end_to_end_metrics") if isinstance(result.get("end_to_end_metrics"), dict) else {}
    worker_metrics = (
        result.get("worker_only_metrics")
        if isinstance(result.get("worker_only_metrics"), dict)
        else (checkpoint.get("metrics") if isinstance(checkpoint.get("metrics"), dict) else {})
    )
    cap_profile = checkpoint.get("capacity_profile") if isinstance(checkpoint.get("capacity_profile"), dict) else {}

    selected_conc = _num_or_none(cap_profile.get("selected_concurrency", checkpoint.get("effective_concurrency")))
    highest_conc = _num_or_none(
        cap_profile.get("highest_verified_width", coding.get("highest_verified_width"))
    )

    regressions_blocked = 0
    for m in milestones_map.values():
        if not isinstance(m, dict):
            continue
        for attempt in m.get("attempts") or []:
            if isinstance(attempt, dict) and attempt.get("regression_detected") is True:
                regressions_blocked += 1

    created = req.get("created")
    updated_ts = checkpoint.get("updated_at")
    updated_iso = (
        datetime.fromtimestamp(updated_ts, tz=timezone.utc).isoformat()
        if isinstance(updated_ts, (int, float))
        else None
    )

    return {
        "run_id": run_dir.name,
        "source": source_label,
        "mode": req.get("mode", "run"),
        "model": req.get("model"),
        "goal": req.get("goal", ""),
        "project": req.get("project"),
        "status": str(status),
        "created_at": created,
        "updated_at": updated_iso,
        "accepted_snapshot": result.get("accepted_snapshot") or checkpoint.get("accepted_snapshot"),
        "accepted_snapshot_hash": result.get("accepted_snapshot_hash") or checkpoint.get("accepted_snapshot_hash"),
        "milestone_total": total_milestones,
        "milestone_accepted": accepted_count if total_milestones is not None else None,
        "selected_concurrency": selected_conc,
        "highest_verified_concurrency": highest_conc,
        "wall_seconds": _num_or_none(end_metrics.get("wall_seconds")),
        "worker_elapsed_seconds": _num_or_none(worker_metrics.get("elapsed_seconds")),
        "model_calls": _num_or_none(end_metrics.get("model_calls") if end_metrics else worker_metrics.get("model_calls")),
        "tool_calls": _num_or_none(end_metrics.get("tool_calls") if end_metrics else worker_metrics.get("tool_calls")),
        "automatic_retries": _num_or_none(worker_metrics.get("automatic_retries", checkpoint.get("automatic_retries"))),
        "human_interventions": _num_or_none(worker_metrics.get("human_interventions")),
        "regressions_blocked": regressions_blocked if milestones_map else None,
        "has_error": err is not None,
        "error_message": redact_secrets(err.get("error", ""))[:240] if isinstance(err, dict) else None,
        "coaching_enabled": req.get("coaching") if isinstance(req.get("coaching"), bool) else None,
        "resume_available": bool((run_dir / "checkpoint.json").is_file() or req.get("project")),
    }


def _collect_pdf_evidence(workspace: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    evidence_file = workspace / ".state/phase1-evidence/pdf-final-cli.json"
    cli_data = _safe_json(evidence_file)
    if isinstance(cli_data, dict):
        records.append(
            {
                "id": "pdf-final-cli",
                "label": "Phase 1 Final PDF Verification",
                "passed": cli_data.get("ok") is True or cli_data.get("passed") is True,
                "snapshot_sha256": cli_data.get("snapshot_sha256"),
                "gemma_calls": _num_or_none(cli_data.get("gemma_calls")),
                "directory": cli_data.get("directory"),
                "api_passed": _count_checks(cli_data.get("api")),
                "workspace_passed": _count_checks(cli_data.get("workspace")),
                "browser_passed": (cli_data.get("browser") or {}).get("passed")
                if isinstance(cli_data.get("browser"), dict)
                else None,
            }
        )
    verifications_dir = workspace / ".state/pdf-verifications"
    if verifications_dir.is_dir():
        for entry in sorted(verifications_dir.iterdir(), reverse=True)[:10]:
            if not entry.is_dir():
                continue
            res = _safe_json(entry / "result.json")
            if not isinstance(res, dict):
                continue
            records.append(
                {
                    "id": entry.name,
                    "label": entry.name,
                    "passed": res.get("passed") is True,
                    "snapshot_sha256": res.get("snapshot_sha256"),
                    "gemma_calls": _num_or_none(res.get("gemma_calls")),
                    "directory": str(entry),
                    "api_passed": _count_checks(res.get("api")),
                    "workspace_passed": _count_checks(res.get("workspace")),
                    "browser_passed": (res.get("browser") or {}).get("passed")
                    if isinstance(res.get("browser"), dict)
                    else None,
                }
            )
    return records


def _count_checks(block: Any) -> dict[str, int] | None:
    if not isinstance(block, dict):
        return None
    checks = block.get("checks")
    if isinstance(checks, dict):
        total = len(checks)
        passed = sum(
            1 for v in checks.values() if (v is True or (isinstance(v, dict) and v.get("passed") is True))
        )
        return {"passed": passed, "total": total}
    return None


def _build_capacity_report(workspace: Path, state_roots: list[Path]) -> dict[str, Any]:
    grouped: dict[tuple[Any, Any, Any], dict[str, Any]] = {}
    order: list[tuple[Any, Any, Any]] = []

    def dedupe_key(cal: dict[str, Any], coding: dict[str, Any] | None) -> tuple[Any, Any]:
        del coding
        return (
            cal.get("profile_id") or cal.get("name"),
            cal.get("model"),
        )

    # 1) Dedicated calibration runs (preferred representative entries)
    for root in state_roots:
        cal_runs = root / "calibration-runs"
        if not cal_runs.is_dir():
            continue
        for d in sorted(cal_runs.iterdir(), reverse=True):
            if not d.is_dir():
                continue
            cal = _safe_json(d / "calibration.json")
            coding = _safe_json(d / "coding-capacity.json")
            if not isinstance(cal, dict):
                continue
            key = dedupe_key(cal, coding)
            if key not in grouped:
                entry = _capacity_entry(d.name, cal, coding, str(d))
                entry["used_by_runs"] = []
                entry["run_count"] = 0
                grouped[key] = entry
                order.append(key)

    # 2) Run-level calibration records (merge into matching calibration or add once)
    for root in state_roots:
        runs_dir = root / "runs"
        if not runs_dir.is_dir():
            continue
        for d in sorted(runs_dir.iterdir(), reverse=True):
            if not d.is_dir():
                continue
            cal = _safe_json(d / "calibration.json")
            coding = _safe_json(d / "coding-capacity.json")
            if not (isinstance(cal, dict) and isinstance(coding, dict)):
                continue
            key = dedupe_key(cal, coding)
            if key not in grouped:
                entry = _capacity_entry(d.name, cal, coding, str(d))
                entry["used_by_runs"] = [d.name]
                entry["run_count"] = 1
                grouped[key] = entry
                order.append(key)
            else:
                runs_list = grouped[key]["used_by_runs"]
                if d.name not in runs_list:
                    runs_list.append(d.name)
                    grouped[key]["run_count"] = len(runs_list)

    entries = [grouped[k] for k in order]
    return {
        "entries": entries[:20],
        "profiles": _list_profiles(workspace),
        "concurrency_gt_1_note": (
            "Concurrency above 1 is unverified for local model families unless explicitly "
            "shown in a passing coding-capacity replay."
        ),
    }


def _capacity_entry(
    label: str,
    cal: dict[str, Any],
    coding: dict[str, Any] | None,
    source_path: str,
) -> dict[str, Any]:
    coding = coding or {}
    decode_samples = [
        trial.get("decode_tokens_per_second")
        for trial in (cal.get("capacity_trials") or [])
        if isinstance(trial, dict)
        and trial.get("integrity_ok") is True
        and isinstance(trial.get("decode_tokens_per_second"), (int, float))
    ]
    median_decode = None
    if decode_samples:
        s = sorted(decode_samples)
        mid = len(s) // 2
        median_decode = round(s[mid], 2) if len(s) % 2 else round((s[mid - 1] + s[mid]) / 2, 2)

    widths = coding.get("widths") if isinstance(coding.get("widths"), dict) else {}
    width_summaries: list[dict[str, Any]] = []
    for width_key, runs in sorted(widths.items(), key=lambda kv: str(kv[0])):
        if not isinstance(runs, list):
            continue
        attempted = sum(int(r.get("attempted_jobs", 0) or 0) for r in runs if isinstance(r, dict))
        accepted = sum(int(r.get("accepted_jobs", 0) or 0) for r in runs if isinstance(r, dict))
        all_ok = bool(runs) and all(isinstance(r, dict) and r.get("all_jobs_accepted") is True for r in runs)
        width_summaries.append(
            {
                "width": int(width_key) if str(width_key).isdigit() else width_key,
                "repeats": len(runs),
                "attempted_jobs": attempted,
                "accepted_jobs": accepted,
                "verified": all_ok,
            }
        )

    return {
        "label": label,
        "source_path": source_path,
        "model": cal.get("model") or cal.get("name"),
        "name": cal.get("name"),
        "created_at": cal.get("created_at"),
        "cache_status": cal.get("cache_status"),
        "coding_cache_status": coding.get("cache_status"),
        "recommended_concurrency": _num_or_none(cal.get("recommended_concurrency")),
        "max_verified_concurrency": _num_or_none(cal.get("max_verified_concurrency")),
        "highest_verified_coding_width": _num_or_none(coding.get("highest_verified_width")),
        "effective_worker_count": _num_or_none(coding.get("effective_worker_count")),
        "tested_concurrency": cal.get("tested_concurrency", []),
        "advertised_context_tokens": _num_or_none(cal.get("advertised_context_tokens")),
        "verified_input_budget_tokens": _num_or_none(
            cal.get("input_budget_tokens") or (coding.get("budgets") or {}).get("verified_input_budget")
        ),
        "configured_output_cap_tokens": _num_or_none(cal.get("configured_output_cap_tokens")),
        "verified_output_budget_tokens": _num_or_none(
            cal.get("verified_output_budget") or cal.get("output_budget_tokens")
        ),
        "median_decode_tps": median_decode,
        "resource_guard_passed": cal.get("resource_guard_passed")
        if isinstance(cal.get("resource_guard_passed"), bool)
        else None,
        "width_summaries": width_summaries,
        "coding_metrics": redact_structure(coding.get("metrics")) if isinstance(coding.get("metrics"), dict) else None,
        "serial_latency_medians_seconds": cal.get("serial_latency_medians_seconds"),
    }


class JobManager:
    """Tracks supervised subprocesses spawned from the macOS app."""

    def __init__(self, workspace: Path, state_dir: Path, audit: AuditLogger) -> None:
        self.workspace = workspace
        self.state_dir = state_dir
        self.audit = audit
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def start_harness_job(self, kind: str, run_id: str, argv: list[str]) -> dict[str, Any]:
        with self._lock:
            for existing in self._jobs.values():
                if existing["kind"] == kind and existing["run_id"] == run_id and existing["status"] == "running":
                    raise RuntimeError(f"A {kind} job for '{run_id}' is already running.")
        job_id = f"job-{uuid4().hex[:10]}"
        log_dir = ensure_private_dir(self.state_dir / "bridge-jobs")
        log_path = log_dir / f"{job_id}.log"
        log_file = log_path.open("wb")
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPATH"] = str(self.workspace) + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        proc = subprocess.Popen(
            argv,
            cwd=self.workspace,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        record = {
            "job_id": job_id,
            "kind": kind,
            "run_id": run_id,
            "pid": proc.pid,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "status": "running",
            "exit_code": None,
            "log_path": str(log_path),
            "_proc": proc,
            "_log_file": log_file,
        }
        with self._lock:
            self._jobs[job_id] = record
        threading.Thread(target=self._watch, args=(job_id,), daemon=True).start()
        self.audit.log(f"job.{kind}_started", target=run_id, details={"job_id": job_id, "pid": proc.pid})
        return self._public(record)

    def _watch(self, job_id: str) -> None:
        with self._lock:
            record = self._jobs.get(job_id)
        if not record:
            return
        proc = record["_proc"]
        code = proc.wait()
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
            record["finished_at"] = datetime.now(timezone.utc).isoformat()
        self.audit.log(
            f"job.{record['kind']}_finished",
            outcome=record["status"],
            target=record["run_id"],
            details={"job_id": job_id, "exit_code": code},
        )

    def cancel(self, run_or_job_id: str) -> dict[str, Any]:
        with self._lock:
            target = self._jobs.get(run_or_job_id)
            if target is None:
                for item in self._jobs.values():
                    if item["run_id"] == run_or_job_id and item["status"] == "running":
                        target = item
                        break
            if target is None:
                raise ValueError(f"No active job found for {run_or_job_id}")
            target["status"] = "cancelling"
            proc = target["_proc"]
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            threading.Thread(target=self._force_kill_later, args=(proc,), daemon=True).start()
        self.audit.log("job.cancel", target=target["run_id"], details={"job_id": target["job_id"]})
        return self._public(target)

    @staticmethod
    def _force_kill_later(proc: subprocess.Popen[bytes]) -> None:
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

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
        deadline = time.monotonic() + 3.0
        for proc in active:
            remaining = max(0.1, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    @staticmethod
    def _public(record: dict[str, Any]) -> dict[str, Any]:
        log_tail = ""
        path = Path(record["log_path"])
        if path.is_file():
            try:
                raw = path.read_bytes()[-4096:].decode("utf-8", errors="replace")
                log_tail = redact_secrets(raw)
            except OSError:
                pass
        return {
            "job_id": record["job_id"],
            "kind": record["kind"],
            "run_id": record["run_id"],
            "pid": record["pid"],
            "started_at": record["started_at"],
            "finished_at": record["finished_at"],
            "status": record["status"],
            "exit_code": record["exit_code"],
            "log_tail": log_tail,
        }


class BridgeServer:
    """Loopback HTTP server serving the native macOS app."""

    def __init__(
        self,
        *,
        workspace: Path,
        state_dir: Path,
        token: str,
        extra_state_dirs: list[Path] | None = None,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.state_dir = Path(state_dir).resolve()
        ensure_private_dir(self.state_dir)
        self.token = token
        self.state_roots: list[Path] = []
        for candidate in [self.state_dir, self.workspace / ".state/live", *(extra_state_dirs or [])]:
            resolved = Path(candidate).expanduser().resolve()
            if resolved not in self.state_roots:
                self.state_roots.append(resolved)
        self.audit = AuditLogger(self.state_dir)
        self.llmop = LLMOpManager(workspace=self.workspace, state_dir=self.state_dir, audit=self.audit)
        self.connectors = ConnectorRegistry(
            workspace=self.workspace,
            state_dir=self.state_dir,
            audit=self.audit,
            active_endpoint_provider=self.llmop.active_endpoint,
            provider_descriptor_provider=self.llmop.fetch_provider_descriptor,
        )
        self.jobs = JobManager(self.workspace, self.state_dir, self.audit)
        self._httpd: ThreadingHTTPServer | None = None
        self._shutdown_event = threading.Event()
        self.port: int = 0

    def _find_run_dir(self, run_id: str) -> tuple[Path | None, str | None]:
        if not _RUN_ID_RE.fullmatch(run_id):
            raise ValueError("Invalid run ID format")
        for root in self.state_roots:
            candidate = root / "runs" / run_id
            if candidate.is_dir() and not candidate.is_symlink() and (candidate / "request.json").is_file():
                label = "workspace" if root == (self.workspace / ".state/live").resolve() else "app"
                return candidate, label
        return None, None

    def _count_runs(self) -> int:
        seen: set[str] = set()
        for root in self.state_roots:
            runs_dir = root / "runs"
            if not runs_dir.is_dir():
                continue
            try:
                for entry in runs_dir.iterdir():
                    if entry.is_dir() and not entry.is_symlink() and (entry / "request.json").is_file():
                        seen.add(entry.name)
            except OSError:
                continue
        return len(seen)

    def _list_runs(self) -> list[dict[str, Any]]:
        seen: set[str] = set()
        rows: list[dict[str, Any]] = []
        for root in self.state_roots:
            runs_dir = root / "runs"
            if not runs_dir.is_dir():
                continue
            label = "workspace" if root == (self.workspace / ".state/live").resolve() else "app"
            for entry in sorted(runs_dir.iterdir()):
                if not entry.is_dir() or entry.name in seen:
                    continue
                summary = _summarize_run_dir(entry, label)
                if summary is not None:
                    seen.add(entry.name)
                    rows.append(summary)
        rows.sort(key=lambda r: (r.get("updated_at") or r.get("created_at") or ""), reverse=True)
        return rows

    def _run_detail(self, run_id: str) -> dict[str, Any] | None:
        run_dir, source = self._find_run_dir(run_id)
        if run_dir is None:
            return None
        summary = _summarize_run_dir(run_dir, source or "app") or {}
        req = _safe_json(run_dir / "request.json") or {}
        checkpoint = _safe_json(run_dir / "checkpoint.json") or {}
        result = _safe_json(run_dir / "result.json") or {}
        err = _safe_json(run_dir / "result.err")
        events = _safe_jsonl(run_dir / "events.jsonl", limit=300)
        attempts_log = _safe_jsonl(run_dir / "attempts.jsonl", limit=100)
        coding = _safe_json(run_dir / "coding-capacity.json")
        cal = _safe_json(run_dir / "calibration.json")

        manifest = checkpoint.get("manifest") if isinstance(checkpoint.get("manifest"), dict) else {}
        raw_milestones = checkpoint.get("milestones") if isinstance(checkpoint.get("milestones"), dict) else {}
        manifest_milestones = manifest.get("milestones") if isinstance(manifest.get("milestones"), list) else []
        manifest_map = {m.get("id"): m for m in manifest_milestones if isinstance(m, dict) and m.get("id")}

        milestone_rows: list[dict[str, Any]] = []
        ordered_ids = [m.get("id") for m in manifest_milestones if isinstance(m, dict) and m.get("id")]
        for extra_id in raw_milestones:
            if extra_id not in ordered_ids:
                ordered_ids.append(extra_id)
        for mid in ordered_ids:
            mstate = raw_milestones.get(mid) if isinstance(raw_milestones.get(mid), dict) else {}
            mspec = manifest_map.get(mid) if isinstance(manifest_map.get(mid), dict) else {}
            attempts_list = []
            for att in mstate.get("attempts") or []:
                if not isinstance(att, dict):
                    continue
                attempts_list.append(
                    {
                        "attempt": att.get("attempt"),
                        "status": att.get("status"),
                        "accepted": att.get("accepted"),
                        "regression_detected": att.get("regression_detected"),
                        "model_calls": _num_or_none(att.get("model_calls")),
                        "tool_calls": _num_or_none(att.get("tool_calls")),
                        "tool_errors": _num_or_none(att.get("tool_errors")),
                        "duration_seconds": _num_or_none(att.get("duration_seconds") or att.get("elapsed_seconds")),
                        "changed_paths": att.get("changed_paths", []),
                        "error": redact_secrets(att.get("error", ""))[:300] if att.get("error") else None,
                    }
                )
            milestone_rows.append(
                {
                    "id": mid,
                    "description": mspec.get("description", ""),
                    "owns": mspec.get("owns", []),
                    "depends_on": mspec.get("depends_on", []),
                    "status": mstate.get("status", "pending"),
                    "accepted_snapshot": mstate.get("accepted_snapshot"),
                    "attempts": attempts_list,
                }
            )

        baseline_rows: list[dict[str, Any]] = []
        baseline = checkpoint.get("baseline") if isinstance(checkpoint.get("baseline"), dict) else {}
        for cid, cval in baseline.items():
            if not isinstance(cval, dict):
                continue
            baseline_rows.append(
                {
                    "id": cid,
                    "passed": cval.get("passed") is True,
                    "exit_code": _num_or_none(cval.get("exit_code")),
                    "duration_seconds": _num_or_none(cval.get("duration_seconds")),
                    "sandboxed": (cval.get("evidence") or {}).get("sandboxed")
                    if isinstance(cval.get("evidence"), dict)
                    else None,
                    "network": (cval.get("evidence") or {}).get("network")
                    if isinstance(cval.get("evidence"), dict)
                    else None,
                    "stderr_tail": redact_secrets(cval.get("stderr", ""))[-400:] if cval.get("stderr") else None,
                }
            )

        snapshot_name = result.get("accepted_snapshot") or checkpoint.get("accepted_snapshot")
        snapshot_path = str(run_dir / "snapshots" / snapshot_name) if snapshot_name else None

        return {
            "summary": summary,
            "directory": str(run_dir),
            "snapshot_path": snapshot_path,
            "request": redact_structure(req),
            "milestones": milestone_rows,
            "baseline_checks": baseline_rows,
            "events": [redact_structure(e) for e in events],
            "attempts_log": [redact_structure(a) for a in attempts_log],
            "end_to_end_metrics": redact_structure(result.get("end_to_end_metrics"))
            if isinstance(result.get("end_to_end_metrics"), dict)
            else None,
            "worker_only_metrics": redact_structure(result.get("worker_only_metrics") or checkpoint.get("metrics"))
            if isinstance(result.get("worker_only_metrics") or checkpoint.get("metrics"), dict)
            else None,
            "capacity": _capacity_entry(run_id, cal, coding, str(run_dir)) if isinstance(cal, dict) else None,
            "last_error": redact_structure(err) if isinstance(err, dict) else None,
            "pdf_evidence": _collect_pdf_evidence(self.workspace) if req.get("mode") == "pdf" else [],
        }

    def _security_snapshot(self) -> dict[str, Any]:
        sandbox_exec = shutil.which("sandbox-exec") is not None
        return {
            "loopback_bound": True,
            "bound_address": f"127.0.0.1:{self.port}",
            "bearer_auth_required": True,
            "constant_time_token_check": True,
            "host_header_guard": True,
            "origin_csrf_guard": True,
            "sandbox_exec_available": sandbox_exec,
            "gpu_lock": _probe_gpu_lock(),
            "audit_log_path": str(self.audit.path),
            "audit_log_mode": oct(self.audit.path.stat().st_mode & 0o777) if self.audit.path.is_file() else "0o600",
            "recent_audit": self.audit.recent(80),
        }

    def _make_handler(self):
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = 30

            def log_message(self, *_: object) -> None:
                return

            def _send_json(self, status: int, body: Any) -> None:
                payload = json.dumps(body, default=str, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(payload)

            def _authorize(self) -> bool:
                if not validate_host_header(self.headers.get("Host"), bridge.port):
                    bridge.audit.log("http.rejected_host", outcome="denied", details={"host": self.headers.get("Host")})
                    self._send_json(403, {"error": "Invalid Host header"})
                    return False
                if not validate_origin_header(self.headers.get("Origin")):
                    bridge.audit.log("http.rejected_origin", outcome="denied", details={"origin": self.headers.get("Origin")})
                    self._send_json(403, {"error": "Cross-origin requests are refused"})
                    return False
                if not verify_bearer(self.headers.get("Authorization"), bridge.token):
                    bridge.audit.log("http.unauthorized", outcome="denied", target=self.path)
                    self._send_json(401, {"error": "Missing or invalid bearer token"})
                    return False
                return True

            def _read_json_body(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length == 0:
                    return {}
                if length < 0 or length > _MAX_BODY_BYTES:
                    raise ValueError("Request body size out of bounds")
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("Request body must be a JSON object")
                return data

            def do_GET(self) -> None:  # noqa: N802
                if not self._authorize():
                    return
                parsed = urlsplit(self.path)
                path = unquote(parsed.path)
                try:
                    if path == "/api/v1/llmop/dashboard":
                        qs = parse_qs(parsed.query)
                        include_test = qs.get("include_test", ["0"])[0] in {"1", "true", "yes"}
                        self._send_json(200, bridge.llmop.build_dashboard(include_test_traces=include_test))
                        return
                    if path == "/api/v1/llmop/models":
                        hw_rt = None
                        self._send_json(
                            200,
                            {
                                "models": bridge.llmop.discover_local_models(hw_rt),
                                "active": bridge.llmop.active_endpoint(),
                                "downloads": bridge.llmop.downloads.list_jobs(),
                            },
                        )
                        return
                    if path == "/api/v1/llmop/hf/search":
                        qs = parse_qs(parsed.query)
                        q = qs.get("q", [""])[0]
                        category = qs.get("category", ["mlx"])[0]
                        self._send_json(200, bridge.llmop.search_huggingface(query=q, category=category))
                        return
                    if path == "/api/v1/llmop/hf/downloads":
                        self._send_json(200, {"downloads": bridge.llmop.downloads.list_jobs()})
                        return
                    if path == "/api/v1/llmop/optimize":
                        self._send_json(200, bridge.llmop.get_optimization_state())
                        return
                    if path == "/api/v1/health":
                        self._send_json(200, {"ok": True, "protocol": PROTOCOL_VERSION, "pid": os.getpid()})
                        return
                    if path == "/api/v1/bootstrap":
                        connectors = bridge.connectors.list_connectors()
                        self._send_json(
                            200,
                            {
                                "protocol": PROTOCOL_VERSION,
                                "workspace": str(bridge.workspace),
                                "state_dir": str(bridge.state_dir),
                                "gpu_lock": _probe_gpu_lock(),
                                "profiles": _list_profiles(bridge.workspace),
                                "connectors": connectors,
                                "runs_count": bridge._count_runs(),
                                "active_jobs_count": sum(1 for j in bridge.jobs.list_jobs() if j["status"] == "running"),
                                "pdf_evidence": _collect_pdf_evidence(bridge.workspace),
                                "sandbox_exec_available": shutil.which("sandbox-exec") is not None,
                            },
                        )
                        return
                    if path == "/api/v1/connectors":
                        self._send_json(200, {"connectors": bridge.connectors.list_connectors()})
                        return
                    if path == "/api/v1/runs":
                        runs = bridge._list_runs()
                        self._send_json(200, {"runs": runs, "pdf_evidence": _collect_pdf_evidence(bridge.workspace)})
                        return
                    if path.startswith("/api/v1/runs/"):
                        run_id = path.removeprefix("/api/v1/runs/")
                        detail = bridge._run_detail(run_id)
                        if detail is None:
                            self._send_json(404, {"error": f"Run {run_id!r} not found"})
                            return
                        self._send_json(200, detail)
                        return
                    if path == "/api/v1/capacity":
                        self._send_json(200, _build_capacity_report(bridge.workspace, bridge.state_roots))
                        return
                    if path == "/api/v1/security":
                        self._send_json(200, bridge._security_snapshot())
                        return
                    if path == "/api/v1/jobs":
                        self._send_json(200, {"jobs": bridge.jobs.list_jobs()})
                        return
                    self._send_json(404, {"error": f"Unknown route: {path}"})
                except ValueError as exc:
                    self._send_json(400, {"error": redact_secrets(str(exc))})
                except Exception as exc:  # noqa: BLE001
                    self._send_json(500, {"error": redact_secrets(str(exc))})

            def do_POST(self) -> None:  # noqa: N802
                if not self._authorize():
                    return
                parsed = urlsplit(self.path)
                path = unquote(parsed.path)
                try:
                    body = self._read_json_body()
                    if path == "/api/v1/llmop/models/select":
                        self._send_json(
                            200,
                            bridge.llmop.select_model(
                                str(body.get("model_id", "")),
                                path=body.get("path"),
                                base_url=body.get("base_url"),
                            ),
                        )
                        return
                    if path == "/api/v1/llmop/models/add-dir":
                        self._send_json(200, bridge.llmop.add_model_dir(str(body.get("path", ""))))
                        return
                    if path == "/api/v1/llmop/models/serve":
                        res = bridge.llmop.serve_model(
                            str(body.get("model_id", "")),
                            path=body.get("path"),
                            verify=bool(body.get("verify", False)),
                        )
                        self._send_json(200 if res.get("ok") else 422, res)
                        return
                    if path == "/api/v1/llmop/preflight":
                        res = bridge.llmop.preflight_model(
                            str(body.get("model_id", "")),
                            path=body.get("path"),
                            goal=str(body.get("goal", "solo_fast")),
                        )
                        self._send_json(200 if res.get("ok") else 422, res)
                        return
                    if path == "/api/v1/llmop/onboard":
                        res = bridge.llmop.onboard_and_sync(
                            str(body.get("model_id", "")),
                            path=body.get("path"),
                            goal=str(body.get("goal", "solo_fast")),
                            connectors=bridge.connectors,
                            verify=bool(body.get("verify", True)),
                            force=bool(body.get("force", False)),
                            force_verify=bool(body.get("force_verify", False)),
                        )
                        self._send_json(200 if res.get("ok") else 422, res)
                        return
                    if path == "/api/v1/llmop/hf/download":
                        dest = Path(str(body["dest_dir"])) if body.get("dest_dir") else None
                        job = bridge.llmop.downloads.start_download(
                            str(body.get("repo_id", "")),
                            dest_dir=dest,
                            keep_awake=bool(body.get("keep_awake", True)),
                        )
                        self._send_json(202, {"ok": True, "download": job})
                        return
                    if path.startswith("/api/v1/llmop/hf/downloads/") and path.endswith("/cancel"):
                        job_id = path.removeprefix("/api/v1/llmop/hf/downloads/").removesuffix("/cancel")
                        job = bridge.llmop.downloads.cancel(job_id)
                        self._send_json(200, {"ok": True, "download": job})
                        return
                    if path == "/api/v1/llmop/optimize/run":
                        res = bridge.llmop.run_optimization(
                            model_id=body.get("model_id"),
                            techniques=body.get("techniques"),
                            run_probe=bool(body.get("run_probe", True)),
                        )
                        self._send_json(200, res)
                        return
                    if path == "/api/v1/connectors/connect-all":
                        self._send_json(200, bridge.connectors.connect_all_available())
                        return
                    if path == "/api/v1/connectors/sync-all":
                        self._send_json(200, bridge.connectors.sync_all_connected())
                        return
                    if path == "/api/v1/connectors/openbot/dispatch":
                        res = bridge.connectors.dispatch_openbot_task(
                            str(body.get("agent_id", "")), str(body.get("task", ""))
                        )
                        self._send_json(200 if res["ok"] else 502, res)
                        return
                    if path.startswith("/api/v1/connectors/"):
                        parts = path.removeprefix("/api/v1/connectors/").split("/")
                        if len(parts) == 2 and parts[0] in CONNECTOR_IDS:
                            cid, action = parts
                            if action == "connect":
                                res = bridge.connectors.connect(cid, body)
                                self._send_json(200 if res.get("ok") else 422, res)
                                return
                            if action == "test":
                                res = bridge.connectors.test_connector(cid)
                                self._send_json(200 if res.get("ok") else 422, res)
                                return
                            if action == "disconnect":
                                res = bridge.connectors.disconnect(cid)
                                self._send_json(200, res)
                                return
                        self._send_json(404, {"error": f"Unknown connector action: {path}"})
                        return
                    if path == "/api/v1/runs/start":
                        goal = str(body.get("goal", "")).strip()
                        project_raw = body.get("project")
                        model = str(body.get("model", "qwen")).strip()
                        backend = str(body.get("backend", "opencode")).strip()
                        guidance = body.get("guidance")
                        coaching = body.get("coaching", True)
                        if not goal:
                            raise ValueError("Goal cannot be empty")
                        if model not in {"qwen", "inkling"}:
                            raise ValueError("Model must be 'qwen' or 'inkling'")
                        if backend not in {"opencode", "pi"}:
                            raise ValueError("Backend must be 'opencode' or 'pi'")
                        if not project_raw:
                            raise ValueError("Choose a project folder")
                        project = validate_workspace_path(str(project_raw), state_dir=bridge.state_dir)
                        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:8]
                        argv = [
                            sys.executable,
                            "-B",
                            "-m",
                            "harness",
                            "run",
                            goal,
                            "--project",
                            str(project),
                            "--model",
                            model,
                            "--backend",
                            backend,
                            "--run-id",
                            run_id,
                            "--state-dir",
                            str(bridge.state_dir),
                        ]
                        if isinstance(guidance, str) and guidance.strip():
                            argv.extend(["--guidance", guidance.strip()])
                        if coaching is False:
                            argv.append("--no-coach")
                        job = bridge.jobs.start_harness_job("run", run_id, argv)
                        self._send_json(202, {"ok": True, "job": job, "run_id": run_id, "backend": backend})
                        return
                    if path == "/api/v1/calibrate":
                        model = str(body.get("model", "qwen")).strip()
                        if model not in {"qwen", "inkling"}:
                            raise ValueError("Model must be 'qwen' or 'inkling'")
                        refresh = bool(body.get("refresh", False))
                        argv = [
                            sys.executable,
                            "-B",
                            "-m",
                            "harness",
                            "calibrate",
                            "--model",
                            model,
                            "--state-dir",
                            str(bridge.state_dir),
                        ]
                        if refresh:
                            argv.append("--refresh")
                        job = bridge.jobs.start_harness_job("calibrate", f"cal-{model}", argv)
                        self._send_json(202, {"ok": True, "job": job})
                        return
                    if path.startswith("/api/v1/runs/") and path.endswith("/resume"):
                        run_id = path.removeprefix("/api/v1/runs/").removesuffix("/resume")
                        run_dir, _ = bridge._find_run_dir(run_id)
                        if run_dir is None:
                            self._send_json(404, {"error": f"Run {run_id!r} not found"})
                            return
                        state_root = run_dir.parents[1]
                        argv = [
                            sys.executable,
                            "-B",
                            "-m",
                            "harness",
                            "resume",
                            run_id,
                            "--state-dir",
                            str(state_root),
                        ]
                        milestone = body.get("milestone")
                        guidance = body.get("guidance")
                        if milestone and guidance:
                            argv.extend(["--milestone", str(milestone), "--guidance", str(guidance)])
                        job = bridge.jobs.start_harness_job("resume", run_id, argv)
                        self._send_json(202, {"ok": True, "job": job, "run_id": run_id})
                        return
                    if path.startswith("/api/v1/runs/") and path.endswith("/cancel"):
                        run_id = path.removeprefix("/api/v1/runs/").removesuffix("/cancel")
                        job = bridge.jobs.cancel(run_id)
                        self._send_json(200, {"ok": True, "job": job})
                        return
                    if path == "/api/v1/shutdown":
                        bridge.audit.log("bridge.shutdown", outcome="ok")
                        self._send_json(200, {"ok": True})
                        bridge._shutdown_event.set()
                        threading.Thread(target=bridge.stop, daemon=True).start()
                        return
                    self._send_json(404, {"error": f"Unknown route: {path}"})
                except ValueError as exc:
                    self._send_json(400, {"error": redact_secrets(str(exc))})
                except RuntimeError as exc:
                    self._send_json(422, {"error": redact_secrets(str(exc))})
                except Exception as exc:  # noqa: BLE001
                    self._send_json(500, {"error": redact_secrets(str(exc))})

        return Handler

    def start(self) -> int:
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self._httpd.daemon_threads = True
        self.port = int(self._httpd.server_address[1])
        self.audit.log("bridge.started", outcome="ok", details={"port": self.port, "pid": os.getpid()})
        return self.port

    def serve_forever(self) -> None:
        if self._httpd is None:
            self.start()
        assert self._httpd is not None
        try:
            self._httpd.serve_forever()
        finally:
            self.jobs.shutdown_all()
            self._httpd.server_close()

    def stop(self) -> None:
        self.jobs.shutdown_all()
        self.llmop.downloads.shutdown_all()
        if self._httpd is not None:
            self._httpd.shutdown()


def run_bridge_cli(*, workspace: Path, state_dir: Path, token_from_stdin: bool = False) -> int:
    """CLI entry point for `python3 -m harness bridge`."""
    token = ""
    if token_from_stdin:
        token = sys.stdin.readline().strip()
        if not token:
            sys.stderr.write("error: --token-stdin received empty token\n")
            sys.stderr.flush()
            return 1
    if not token:
        token = generate_token(32)
    server = BridgeServer(workspace=workspace, state_dir=state_dir, token=token)
    port = server.start()

    def _handle_signal(_sig: int, _frame: object) -> None:
        threading.Thread(target=server.stop, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    handshake = {
        "protocol": PROTOCOL_VERSION,
        "port": port,
        "pid": os.getpid(),
        "host": "127.0.0.1",
    }
    sys.stdout.write(json.dumps(handshake) + "\n")
    sys.stdout.flush()

    if token_from_stdin:
        # Redirect stdout to /dev/null after the single handshake line so stray
        # prints can never fill Swift's 64 KB pipe and stall the bridge.
        try:
            devnull_fd = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull_fd, 1)
            os.close(devnull_fd)
            sys.stdout = open(1, "w", encoding="utf-8", closefd=False)
        except OSError:
            pass
        initial_ppid = os.getppid()

        def _watch_parent() -> None:
            while not server._shutdown_event.is_set():
                time.sleep(0.5)
                if os.getppid() != initial_ppid:
                    server._shutdown_event.set()
                    server.stop()
                    return

        threading.Thread(target=_watch_parent, daemon=True).start()

    server.serve_forever()
    return 0
