"""Local model lifecycle and isolated OpenCode sessions.

Profiles are JSON manifests maintained by the harness. This module never fetches
models or terminates processes it did not start.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import atexit
import fcntl
import hashlib
import json
import re
import os
from pathlib import Path
import shutil
import socket
import subprocess
import threading
import time
import sys
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import uuid


_SLOT_GATE_LOCK = threading.Lock()
_SLOT_GATES: dict[tuple[str, str, int], threading.BoundedSemaphore] = {}
_TOKENIZER_LOCK = threading.Lock()
_TOKENIZERS: dict[tuple[str, str, bool], "_TokenizerCounter"] = {}


def _shared_slot_gate(
    upstream: str, profile: dict[str, Any], calibration: dict[str, Any]
) -> threading.BoundedSemaphore:
    capacity = min(
        int(profile.get("max_slots", 1)),
        int(calibration.get("recommended_concurrency", calibration.get("selected_concurrency", 1))),
    )
    key = (upstream, str(profile.get("fingerprint", profile.get("name", "local"))), capacity)
    with _SLOT_GATE_LOCK:
        gate = _SLOT_GATES.get(key)
        if gate is None:
            gate = threading.BoundedSemaphore(max(1, capacity))
            _SLOT_GATES[key] = gate
        return gate


def _effective_output_cap(
    profile: dict[str, Any], calibration: dict[str, Any]
) -> int:
    """Use the tightest configured and measured generation limit."""
    limits = [int(profile["output_cap"])]
    for value in (
        profile.get("verified_output_budget"),
        calibration.get("max_verified_output_probe_tokens"),
        calibration.get("verified_output_budget"),
    ):
        if isinstance(value, int) and value > 0:
            limits.append(value)
    return max(1, min(limits))


class _TokenizerCounter:
    """Persistent tokenizer process using the migrated model's chat template."""

    _PROGRAM = """
import json, sys
from tokenizers import Tokenizer
from jinja2 import Environment
from jinja2 import nodes
from jinja2.ext import Extension
class GenerationBlock(Extension):
    tags = {'generation'}
    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(['name:endgeneration'], drop_needle=True)
        return nodes.CallBlock(self.call_method('_render'), [], [], body).set_lineno(lineno)
    def _render(self, caller):
        return caller()
tokenizer = Tokenizer.from_file(sys.argv[1])
environment = Environment(trim_blocks=True, lstrip_blocks=True, extensions=[GenerationBlock])
environment.filters['tojson'] = lambda value, sort_keys=False, separators=None: json.dumps(value, sort_keys=sort_keys, separators=separators)
template = environment.from_string(open(sys.argv[2], encoding='utf-8').read())
thinking = sys.argv[3] == 'true'
for line in sys.stdin:
    try:
        payload = json.loads(line)
        messages = payload.get('messages', [])
        for message in messages:
            for call in message.get('tool_calls', []):
                function = call.get('function', {})
                arguments = function.get('arguments')
                if isinstance(arguments, str):
                    try:
                        function['arguments'] = json.loads(arguments)
                    except ValueError:
                        pass
        rendered = template.render(messages=messages, tools=payload.get('tools'), add_generation_prompt=True, enable_thinking=thinking, reasoning_effort='high' if thinking else 'none')
        print(len(tokenizer.encode(rendered).ids), flush=True)
    except Exception as error:
        print(json.dumps({'error': str(error)}), flush=True)
"""

    def __init__(self, interpreter: str, tokenizer_path: str, template_path: str, thinking: bool):
        self._lock = threading.Lock()
        self.process = subprocess.Popen(
            [interpreter, "-u", "-c", self._PROGRAM, tokenizer_path, template_path,
             "true" if thinking else "false"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
            start_new_session=True,
        )

    def count(self, payload: dict[str, Any]) -> int:
        process = self.process
        if process.poll() is not None or process.stdin is None or process.stdout is None:
            raise RuntimeErrorBase("model tokenizer process is unavailable")
        with self._lock:
            process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
        if not line:
            raise RuntimeErrorBase("model tokenizer process returned no count")
        result = json.loads(line)
        if isinstance(result, dict) and "error" in result:
            raise RuntimeErrorBase(f"model chat template failed: {result['error']}")
        return int(result)

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.process.stdin is not None:
            self.process.stdin.close()
        if self.process.stdout is not None:
            self.process.stdout.close()


def _close_tokenizers() -> None:
    for counter in _TOKENIZERS.values():
        counter.close()


atexit.register(_close_tokenizers)


_PROCESS_SUPERVISOR = r"""
import fcntl, json, os, select, signal, subprocess, sys, time
command = json.loads(sys.argv[1])
pid_path = sys.argv[2]
lock_path = sys.argv[3]
guard = None
if lock_path:
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)
    guard = open(lock_path, 'a+')
    fcntl.flock(guard.fileno(), fcntl.LOCK_SH)
child = subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True)
with open(pid_path, 'w') as output:
    output.write(str(child.pid) + '\n')
def stop(signum=None, frame=None):
    if child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
    if guard:
        guard.close()
    if signum is not None:
        raise SystemExit(128 + signum)
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
while child.poll() is None:
    ready, _, _ = select.select([sys.stdin], [], [], 0.1)
    if ready and sys.stdin.readline() == '':
        stop()
        raise SystemExit(0)
if guard:
    guard.close()
raise SystemExit(child.returncode)
"""


def _spawn_owned_process(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    stdout: Any,
    pid_path: Path,
    lifecycle_lock: Path | None = None,
) -> subprocess.Popen[bytes]:
    """Start a child whose supervisor reaps it when this process dies."""
    return subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-c",
            _PROCESS_SUPERVISOR,
            json.dumps(command),
            str(pid_path),
            str(lifecycle_lock) if lifecycle_lock else "",
        ],
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=stdout,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def wait_for_supervised_children(state_dir: Path) -> None:
    """Wait until supervisors from a dead harness owner have reaped children.

    Call after acquiring the model-family lease and before starting another
    runtime. Live owners retain the main lease, so this lock only waits for
    children whose owner exited without cleanup.
    """
    lock_path = Path(state_dir) / "runtime-children.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


class RuntimeErrorBase(RuntimeError):
    """Base exception for local runtime failures."""


class PortInUse(RuntimeErrorBase):
    """The requested loopback port is already occupied."""


class TokenBudgetExceeded(RuntimeErrorBase):
    """An incoming model request exceeds the calibrated context budget."""


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _port_is_free(host: str, port: int) -> bool:
    with socket.socket() as sock:
        return sock.connect_ex((host, port)) != 0


def _replace_flag(command: list[str], flag: str, value: str) -> None:
    """Replace a declared flag's value. Do not silently add unknown flags."""
    try:
        index = command.index(flag)
    except ValueError:
        return
    if index + 1 >= len(command):
        raise ValueError(f"Launcher flag has no value: {flag}")
    command[index + 1] = value


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(profile: dict[str, Any]) -> str:
    data = {
        key: profile.get(key)
        for key in (
            "model", "model_id", "runtime", "launcher_template",
            "context_limit", "output_cap", "max_slots", "runtime_config",
            "tokenizer_runtime", "tokenizer_json", "chat_template", "tokenizer_hashes",
        )
    }
    data["name"] = profile.get("profile_identity", profile.get("name"))
    if "reasoning_effort" in profile:
        data["reasoning_effort"] = profile["reasoning_effort"]
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def load_profile(
    name: str,
    *,
    workspace: Path,
    run_dir: Path,
    profile_dir: Path | None = None,
    port: int | None = None,
    max_slots: int | None = None,
) -> dict[str, Any]:
    """Load a persisted model manifest and create run-local state.

    A manifest contains `launcher`, a command vector with optional `{workspace}`,
    `{run_dir}`, `{state_dir}`, and `{port}` placeholders. Paths that are relative
    are resolved against the manifest's directory. `rewrite_flags` may map
    `host`, `port`, `context`, `output`, and `slots` to launcher flag names.
    """
    directory = profile_dir or workspace / "profiles"
    manifest = (directory / f"{name}.json").resolve()
    data = json.loads(manifest.read_text())
    workspace = workspace.resolve()
    run_dir = run_dir.resolve()

    selected_port = port if port is not None else _free_port()
    state_dir = run_dir / "model-state" / name
    state_dir.mkdir(parents=True, exist_ok=True)

    replacements = {
        "workspace": str(workspace),
        "run_dir": str(run_dir),
        "state_dir": str(state_dir),
        "port": str(selected_port),
    }
    launcher = [str(value) for value in data["launcher"]]
    for index, value in enumerate(launcher):
        for key, replacement in replacements.items():
            value = value.replace("{" + key + "}", replacement)
        launcher[index] = value
    flags = data.get("rewrite_flags", {})
    flag_values = {
        "host": "127.0.0.1",
        "port": str(selected_port),
        "context": str(data["context_limit"]),
        "output": str(data["output_cap"]),
        "slots": str(max_slots if max_slots is not None else data["max_slots"]),
    }
    for key, value in flag_values.items():
        flag = flags.get(key)
        if flag:
            _replace_flag(launcher, flag, value)

    profile = dict(data)
    for key in ("tokenizer_runtime", "tokenizer_json", "chat_template"):
        value = profile.get(key)
        if isinstance(value, str):
            for placeholder, replacement in replacements.items():
                value = value.replace("{" + placeholder + "}", replacement)
            profile[key] = value
    profile["tokenizer_hashes"] = {
        key: _file_sha256(Path(profile[key]))
        for key in ("tokenizer_json", "chat_template")
        if isinstance(profile.get(key), str) and Path(profile[key]).is_file()
    }
    served_model = data.get("served_model") or data.get("model_id", "").split("/")[-1]
    profile.update(
        name=name,
        profile_identity=str(data.get("profile_identity") or manifest.stem),
        model=served_model,
        display_model=data.get("display_model", data.get("model", served_model)),
        launcher=launcher,
        base_url=f"http://127.0.0.1:{selected_port}/v1",
        port=selected_port,
        state_dir=str(state_dir),
        max_slots=max_slots if max_slots is not None else data["max_slots"],
        requested_slots=max_slots if max_slots is not None else data["max_slots"],
        profile_manifest=str(manifest),
        served_model=served_model,
        opencode_model_id=(
            data.get("opencode_model_id")
            or (data.get("request_model", served_model)
                if data.get("request_model", served_model).startswith("local/")
                else f"local/{data.get('request_model', served_model)}")
        ),
    )
    profile["fingerprint"] = _fingerprint(profile)
    return profile


class ModelServer:
    """Own one loopback model server process and stop only that process."""

    def __init__(
        self,
        profile: dict[str, Any],
        run_dir: Path,
        *,
        start_command: list[str] | None = None,
        env: dict[str, str] | None = None,
        ready_timeout: float = 180.0,
        lifecycle_lock: Path | None = None,
    ) -> None:
        self.profile = profile
        self.run_dir = run_dir
        self.command = start_command or list(profile["launcher"])
        self.env = dict(env or {})
        self.env.setdefault("PATH", os.environ.get("PATH", os.defpath))
        self.env.setdefault("HOME", str(run_dir / "model-home"))
        self.env.setdefault("TMPDIR", str(run_dir / "tmp"))
        self.ready_timeout = ready_timeout
        self.lifecycle_lock = lifecycle_lock
        self.process: subprocess.Popen[bytes] | None = None
        self.log_path = run_dir / "model-server.log"
        self.child_pid_path = run_dir / "model-server-child.pid"
        self._log = None
        self._startup_attempts: list[dict[str, Any]] = []

    @property
    def endpoint(self) -> str:
        return self.profile["base_url"]

    def start(self) -> dict[str, Any]:
        host = "127.0.0.1"
        port = int(self.profile["port"])
        if not _port_is_free(host, port):
            raise PortInUse(f"Refusing to borrow occupied model port {host}:{port}")

        self.run_dir.mkdir(parents=True, exist_ok=True)
        Path(self.env["HOME"]).mkdir(parents=True, exist_ok=True)
        Path(self.env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("ab")
        self.process = _spawn_owned_process(
            self.command,
            cwd=self.run_dir,
            env=self.env,
            stdout=self._log,
            pid_path=self.child_pid_path,
            lifecycle_lock=self.lifecycle_lock,
        )
        deadline = time.monotonic() + self.ready_timeout
        last_error = "model server has not become ready"
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                failure_text = self.log_path.read_text(errors="replace") if self.log_path.exists() else ""
                if self._try_startup_fallback(failure_text):
                    return self.start()
                raise RuntimeErrorBase(
                    f"Model server exited with {self.process.returncode}; see {self.log_path}"
                )
            try:
                with urlopen(f"{self.endpoint}/models", timeout=2) as response:
                    models = json.loads(response.read())
                wanted = self.profile.get("model_id")
                advertised = [item.get("id") for item in models.get("data", [])]
                if wanted and wanted not in advertised:
                    last_error = f"model {wanted!r} not advertised, got {advertised!r}"
                    time.sleep(0.25)
                    continue
                success = {
                    "pid": self._child_pid(),
                    "supervisor_pid": self.process.pid,
                    "endpoint": self.endpoint,
                    "advertised_models": advertised,
                    "model_id": wanted,
                    "requested_slots": self.profile.get("requested_slots", self.profile.get("max_slots")),
                    "started_slots": self.profile.get("max_slots"),
                    "startup_attempts": list(self._startup_attempts),
                    "started_at": time.time(),
                }
                self._startup_attempts.append({
                    "slots": self.profile.get("max_slots"),
                    "status": "ready",
                    "pid": self._child_pid(),
                    "supervisor_pid": self.process.pid,
                    "recorded_at": time.time(),
                })
                _atomic_json(self.run_dir / "model-startup-attempts.json", {
                    "attempts": list(self._startup_attempts),
                    "requested_slots": self.profile.get("requested_slots"),
                    "selected_slots": self.profile.get("max_slots"),
                })
                success["startup_attempts"] = list(self._startup_attempts)
                return success
            except (OSError, ValueError, URLError) as error:
                last_error = str(error)
                time.sleep(0.25)
        self.stop()
        raise TimeoutError(f"Model server readiness timed out: {last_error}")

    def _child_pid(self) -> int | None:
        try:
            return int(self.child_pid_path.read_text().strip())
        except (OSError, ValueError):
            return None

    def _try_startup_fallback(self, failure_text: str) -> bool:
        """Retry only the known TensorFold stream-memory refusal at lower widths."""
        if not re.search(
            r"--parallel \d+ needs [\d.]+ GiB for its streams and .* prompt scratch .*"
            r"; [\d.]+ GiB remains beside the weights and an? [\d.]+ GiB margin: "
            r"lower --parallel or --context",
            failure_text,
            re.DOTALL,
        ):
            return False
        fallbacks = [int(value) for value in self.profile.get("startup_fallback_slots", [])]
        current = int(self.profile.get("max_slots", 1))
        next_width = next((value for value in fallbacks if value < current), None)
        if next_width is None:
            return False
        flag = self.profile.get("rewrite_flags", {}).get("slots")
        if not flag:
            return False

        failed_attempt = {
            "slots": current,
            "status": "startup_memory_rejected",
            "exit_code": self.process.returncode if self.process else None,
            "failure": failure_text.strip().splitlines()[-1] if failure_text.strip() else "",
            "recorded_at": time.time(),
        }
        self._startup_attempts.append(failed_attempt)
        _atomic_json(self.run_dir / "model-startup-attempts.json", {
            "attempts": list(self._startup_attempts),
            "selected_slots": next_width,
        })
        self.stop()

        _replace_flag(self.command, flag, str(next_width))
        self.profile["max_slots"] = next_width
        self.profile["selected_startup_slots"] = next_width
        self.profile["launcher"] = list(self.command)
        self.profile["fingerprint"] = _fingerprint(self.profile)
        return True

    def stop(self, timeout: float = 8.0) -> None:
        process = self.process
        if process is not None and process.poll() is None:
            _stop_process_group(process, timeout)
        self.process = None
        if self._log is not None:
            self._log.close()
            self._log = None

    def __enter__(self) -> "ModelServer":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


def _stop_process_group(process: subprocess.Popen[bytes], timeout: float = 5.0) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, 15)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, 9)
        except ProcessLookupError:
            pass
        process.wait()


class RequestGateway:
    """Enforce request budgets and record requests while forwarding local API calls.

    Without a tokenizer callback, serialized UTF-8 byte length is used as a
    conservative preflight bound. It includes tool schemas and non-ASCII data.
    A framing reserve covers the server's chat-template tokens.
    """

    def __init__(
        self,
        upstream: str,
        profile: dict[str, Any],
        calibration: dict[str, Any],
        *,
        tokenizer: Callable[[dict[str, Any]], int] | None = None,
        allowed_tools: set[str] | None = None,
    ) -> None:
        self.upstream = upstream.rstrip("/")
        self.profile = profile
        self.calibration = calibration
        self.tokenizer = tokenizer
        self.allowed_tools = allowed_tools
        self._tokenizer_counter = None
        tokenizer_fields = (
            profile.get("tokenizer_runtime"),
            profile.get("tokenizer_json"),
            profile.get("chat_template"),
        )
        if all(isinstance(value, str) and Path(value).is_file() for value in tokenizer_fields):
            interpreter, tokenizer_path, template_path = tokenizer_fields
            reasoning_effort = profile.get("reasoning_effort", "none")
            thinking = bool(profile.get("reasoning", False)) and reasoning_effort != "none"
            key = (tokenizer_path, template_path, thinking)
            with _TOKENIZER_LOCK:
                counter = _TOKENIZERS.get(key)
                if counter is None:
                    counter = _TokenizerCounter(interpreter, tokenizer_path, template_path, thinking)
                    _TOKENIZERS[key] = counter
            self._tokenizer_counter = counter
        self.records: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._slots = _shared_slot_gate(self.upstream, profile, calibration)
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeErrorBase("Gateway has not started")
        host, port = self._server.server_address
        return f"http://{host}:{port}/v1"

    def start(self) -> str:
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_: object) -> None:
                return

            def _send_json(self, status: int, body: dict[str, Any]) -> None:
                encoded = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(encoded)

            def do_POST(self) -> None:
                if self.path != "/v1/chat/completions":
                    self._send_json(404, {"error": "unsupported local model route"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length <= 0 or length > 32_000_000:
                        self._send_json(400, {"error": "invalid request size"})
                        return
                    payload = json.loads(self.rfile.read(length))
                    if not isinstance(payload, dict):
                        raise ValueError("request body must be a JSON object")
                    served_model = gateway.profile.get("served_model")
                    if served_model and isinstance(payload.get("model"), str):
                        payload["model"] = served_model
                    reasoning_effort = gateway.profile.get("reasoning_effort")
                    if reasoning_effort is not None:
                        payload.setdefault("reasoning_effort", reasoning_effort)
                    if gateway.allowed_tools is not None and isinstance(payload.get("tools"), list):
                        payload["tools"] = [
                            tool for tool in payload["tools"]
                            if (tool.get("function", tool) or {}).get("name") in gateway.allowed_tools
                        ]
                    estimate, estimate_source = gateway.estimate_input_tokens_with_source(payload)
                    output_cap = _effective_output_cap(gateway.profile, gateway.calibration)
                    context_limit = int(gateway.profile["context_limit"])
                    overhead = int(gateway.calibration.get("framing_reserve_tokens", 512))
                    input_budget = int(
                        gateway.calibration.get(
                            "input_budget_tokens",
                            max(0, context_limit - output_cap - overhead),
                        )
                    )
                    requested = payload.get(
                        "max_completion_tokens", payload.get("max_tokens", output_cap)
                    )
                    requested = max(1, min(int(requested), output_cap))
                    if estimate > input_budget or estimate + requested + overhead > context_limit:
                        with gateway._lock:
                            gateway.records.append({
                                "request_id": uuid.uuid4().hex,
                                "status": "rejected_input_budget",
                                "estimated_input_tokens": estimate,
                                "input_estimate_source": estimate_source,
                                "input_budget_tokens": input_budget,
                                "requested_output_tokens": requested,
                                "context_limit_tokens": context_limit,
                            })
                        self._send_json(413, {
                            "error": "calibrated token budget exceeded",
                            "estimated_input_tokens": estimate,
                            "input_estimate_source": estimate_source,
                            "input_budget_tokens": input_budget,
                            "requested_output_tokens": requested,
                            "context_limit_tokens": context_limit,
                        })
                        return

                    if "max_completion_tokens" in payload:
                        payload["max_completion_tokens"] = requested
                    else:
                        payload["max_tokens"] = requested
                    body = json.dumps(payload).encode()
                    request_id = uuid.uuid4().hex
                    upstream_request = Request(
                        gateway.upstream + self.path.removeprefix("/v1"),
                        data=body,
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": "Bearer local-only",
                        },
                        method="POST",
                    )
                    queued_at = time.monotonic()
                    gateway._slots.acquire()
                    started = time.monotonic()
                    queue_seconds = started - queued_at
                    upstream_response = None
                    try:
                        try:
                            upstream_response = urlopen(upstream_request, timeout=240)
                        except HTTPError as error:
                            upstream_response = error
                        except (URLError, OSError, ValueError) as error:
                            ended = time.monotonic()
                            gateway._record({
                                "request_id": request_id,
                                "status": "upstream_error",
                                "error": str(error),
                                "estimated_input_tokens": estimate,
                                "input_estimate_source": estimate_source,
                                "requested_output_tokens": requested,
                                "queue_seconds": queue_seconds,
                                "started_at": started,
                                "first_byte_at": None,
                                "ended_at": ended,
                                "observed_first_byte_seconds": None,
                                "elapsed_seconds": ended - started,
                                "generation_interval_seconds": None,
                            })
                            try:
                                self._send_json(502, {"error": "local model request failed"})
                            except OSError:
                                pass
                            return

                        first_byte = None
                        response_bytes = 0
                        response_parts = []
                        response_chunks = 0
                        content_type = upstream_response.headers.get("Content-Type", "application/json")
                        streamed = "event-stream" in content_type.lower()
                        client_disconnected = False
                        try:
                            self.send_response(upstream_response.status)
                            self.send_header("Content-Type", content_type)
                            self.send_header("Cache-Control", "no-cache")
                            self.send_header("Connection", "close")
                            self.end_headers()
                            while True:
                                chunk = upstream_response.read1(8192)
                                if not chunk:
                                    break
                                if first_byte is None:
                                    first_byte = time.monotonic()
                                response_bytes += len(chunk)
                                response_chunks += 1
                                response_parts.append(chunk)
                                self.wfile.write(chunk)
                                self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                            client_disconnected = True
                        ended = time.monotonic()
                        first_byte_seconds = first_byte - started if first_byte is not None else None
                        generation_seconds = (
                            ended - first_byte
                            if streamed and first_byte is not None
                            else None
                        )
                        observed_usage = gateway._response_usage(
                            b"".join(response_parts),
                            content_type,
                        )
                        gateway._record({
                            "request_id": request_id,
                            "status": "completed" if upstream_response.status < 400 else "upstream_error",
                            "http_status": upstream_response.status,
                            "estimated_input_tokens": estimate,
                            "input_estimate_source": estimate_source,
                            "requested_output_tokens": requested,
                            "observed_first_byte_seconds": first_byte_seconds,
                            "first_byte_at": first_byte,
                            "generation_interval_seconds": generation_seconds,
                            "elapsed_seconds": ended - started,
                            "response_bytes": response_bytes,
                            "response_chunks": response_chunks,
                            "streamed": streamed,
                            "client_disconnected": client_disconnected,
                            "queue_seconds": queue_seconds,
                            **observed_usage,
                            "started_at": started,
                            "ended_at": ended,
                        })
                    finally:
                        try:
                            if upstream_response is not None:
                                upstream_response.close()
                        finally:
                            gateway._slots.release()

                except (TypeError, ValueError, OSError) as error:
                    try:
                        self._send_json(400, {"error": str(error)})
                    except OSError:
                        pass

            def do_GET(self) -> None:
                if self.path != "/v1/models":
                    self._send_json(404, {"error": "unsupported local model route"})
                    return
                try:
                    upstream_path = self.path.removeprefix("/v1")
                    with urlopen(gateway.upstream + upstream_path, timeout=5) as response:
                        data = response.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(data)
                except (OSError, URLError) as error:
                    self._send_json(502, {"error": str(error)})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def estimate_input_tokens(self, payload: dict[str, Any]) -> int:
        return self.estimate_input_tokens_with_source(payload)[0]

    def estimate_input_tokens_with_source(self, payload: dict[str, Any]) -> tuple[int, str]:
        if self.tokenizer is not None:
            return int(self.tokenizer(payload)), "injected tokenizer callback"
        if self._tokenizer_counter is not None:
            try:
                return self._tokenizer_counter.count(payload), "model chat-template tokenizer"
            except (OSError, RuntimeErrorBase, ValueError) as error:
                # The UTF-8 upper bound remains safe if the isolated tokenizer
                # process exits or rejects a server-specific content shape.
                source = f"serialized UTF-8 byte upper bound after tokenizer error: {str(error)[:160]}"
            else:
                source = "serialized UTF-8 byte upper bound"
        else:
            source = "serialized UTF-8 byte upper bound"
        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return len(serialized.encode("utf-8")), source

    @staticmethod
    def _response_usage(body: bytes, content_type: str) -> dict[str, int | None]:
        """Extract usage from JSON or OpenAI-compatible streamed SSE events."""
        usage = None
        candidates = [body]
        if "event-stream" in content_type.lower():
            candidates = [
                line[5:].strip()
                for line in body.splitlines()
                if line.strip().startswith(b"data:")
            ]
        for candidate in candidates:
            if candidate == b"[DONE]":
                continue
            try:
                value = json.loads(candidate)
            except (UnicodeDecodeError, ValueError):
                continue
            if isinstance(value, dict) and isinstance(value.get("usage"), dict):
                usage = value["usage"]
        if usage is None:
            return {"reported_input_tokens": None, "reported_output_tokens": None}
        prompt = usage.get("prompt_tokens", usage.get("input_tokens"))
        completion = usage.get("completion_tokens", usage.get("output_tokens"))
        return {
            "reported_input_tokens": int(prompt) if prompt is not None else None,
            "reported_output_tokens": int(completion) if completion is not None else None,
        }

    def _record(self, item: dict[str, Any]) -> None:
        with self._lock:
            self.records.append(item)

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None


def _tree_hashes(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        result[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _owned_paths(paths: list[str], capsule: Path) -> list[str]:
    safe: list[str] = []
    for value in paths:
        path = Path(value)
        if not value:
            raise ValueError("Owned path cannot be empty")
        if any(character in value for character in "*?[]"):
            raise ValueError(f"Owned paths must name exact files or directories: {value!r}")
        if path.is_absolute():
            resolved = path.resolve()
            try:
                path = resolved.relative_to(capsule)
            except ValueError:
                raise ValueError(f"Owned path escapes the capsule: {value!r}") from None
        else:
            if ".." in path.parts:
                raise ValueError(f"Owned path cannot traverse parents: {value!r}")
            resolved = (capsule / path).resolve()
        if resolved != capsule and capsule not in resolved.parents:
            raise ValueError(f"Owned path escapes the capsule: {value!r}")
        if resolved == capsule:
            raise ValueError("The capsule root cannot be an owned file path")
        safe.append(path.as_posix())
    return safe


def _sandboxed_opencode_command(
    command: list[str], session_dir: Path, capsule: Path, owned: list[str], *, writable: bool
) -> list[str]:
    """Confine OpenCode writes to its session data and exact owned paths."""
    sandbox_exec = shutil.which("sandbox-exec")
    if sandbox_exec is None:
        raise RuntimeErrorBase("OpenCode sessions require macOS sandbox-exec write containment")

    def quoted(path: Path) -> str:
        value = str(path.resolve())
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'

    rules = ["(version 1)", "(allow default)", "(deny file-write*)"]
    rules.append(f"(allow file-write* (subpath {quoted(session_dir)}))")
    if writable:
        for item in owned:
            path = capsule / item
            # Directory grants are deliberately recursive; file grants are exact.
            if path.is_dir():
                rules.append(f"(allow file-write* (subpath {quoted(path)}))")
            else:
                rules.append(f"(allow file-write* (literal {quoted(path)}))")
    return [sandbox_exec, "-p", "\n".join(rules), *command]


def _prepare_owned_paths(capsule: Path, owned: list[str]) -> None:
    """Create exact owned-file parents without following symlink escapes."""
    root = capsule.resolve(strict=True)
    for item in owned:
        relative = Path(item)
        target = root / relative
        for index in range(1, len(relative.parts) + 1):
            component = root.joinpath(*relative.parts[:index])
            if component.is_symlink():
                raise ValueError(f"Owned paths cannot traverse symlinks: {item!r}")
        resolved = target.resolve()
        if resolved != root and root not in resolved.parents:
            raise ValueError(f"Owned path escapes the capsule: {item!r}")
        parent = target if target.is_dir() else target.parent
        parent.mkdir(parents=True, exist_ok=True)
        resolved_parent = parent.resolve(strict=True)
        if resolved_parent != root and root not in resolved_parent.parents:
            raise ValueError(f"Owned path parent escapes the capsule: {item!r}")


def _role_prompt(role: str, prompt: str) -> str:
    """Append bounded role instructions without duplicating AgentBridge schemas."""
    if role == "planner":
        return prompt + (
            "\nReturn only concise plan metadata in the exact JSON shape requested above: "
            "milestone IDs, observable descriptions, owned source paths, and dependencies. "
            "Do not write verifier code, executable checks, or edit files. An independent "
            "critic authors the checks; the compiler judge runs them."
        )
    if role == "critic":
        return prompt + (
            "\nAct only as the independent verifier author. Follow the exact bounded JSON "
            "shape, one-verifier requirement, and ID contract in the request above. Return "
            "only that JSON and complete verifier source. Do not edit implementation files; "
            "the compiler judge runs your verifier."
        )
    if role == "coach":
        return prompt + (
            "\nYou are a read-only repair coach. Use only the context and source snippets "
            "already included above. Return concise natural-language feedback with the "
            "likely cause, one or two safe next steps, and any uncertainty. Do not return "
            "JSON, edit or inspect files, run commands, invoke tools, or claim to have "
            "verified a change."
        )
    if role == "worker":
        return prompt + (
            "\nWork only on the owned paths listed for this session. Address files using "
            "capsule-relative paths; absolute paths are outside the edit grant."
        )
    raise ValueError(f"Unknown session role: {role}")


class OpenCodeRuntime:
    """Run fresh isolated OpenCode sessions against one shared local model."""

    def __init__(
        self,
        model_profile: dict[str, Any],
        calibrated: dict[str, Any],
        state_dir: Path,
        *,
        opencode: str = "/opt/homebrew/bin/opencode",
        startup_timeout: float = 20.0,
        lifecycle_lock: Path | None = None,
    ) -> None:
        self.profile = model_profile
        self.calibrated = calibrated
        self.state_dir = state_dir
        self.opencode = opencode
        self.startup_timeout = startup_timeout
        self.lifecycle_lock = lifecycle_lock

    def session(
        self,
        role: str,
        prompt: str,
        capsule: Path,
        *,
        owned_paths: list[str],
        skills: list[str] | None = None,
        title: str = "",
        timeout_seconds: float = 300,
        step_limit: int = 10,
    ) -> dict[str, Any]:
        if role not in {"planner", "worker", "critic", "coach"}:
            raise ValueError(f"Unknown session role: {role}")
        capsule = capsule.resolve(strict=True)
        owned = _owned_paths(owned_paths, capsule)
        if role == "coach":
            if owned:
                raise ValueError("coach sessions cannot receive owned paths")
            if any(capsule.iterdir()):
                raise ValueError("coach sessions require an empty capsule")
        if role == "worker":
            _prepare_owned_paths(capsule, owned)
        before = _tree_hashes(capsule)
        session_id = uuid.uuid4().hex
        session_dir = self.state_dir / session_id
        session_dir.mkdir(parents=True)
        (session_dir / "home").mkdir()
        xdg = session_dir / "xdg"
        for name in ("config", "data", "cache", "state"):
            (xdg / name).mkdir(parents=True)

        skill_enabled = role == "worker" and bool(skills)
        allowed_tools = (
            {"read", "glob", "grep", "edit", "write"}
            if role == "worker"
            else set()
        )
        if skill_enabled:
            allowed_tools.add("skill")
        gateway = RequestGateway(
            self.profile["base_url"], self.profile, self.calibrated,
            allowed_tools=allowed_tools,
        )
        gateway_url = gateway.start()
        model_alias = self.profile.get("opencode_model_id", self.profile["model_id"])
        provider_model_key = model_alias.split("/", 1)[-1]
        model_name = self.profile.get("model", model_alias)
        reasoning_effort = self.profile.get("reasoning_effort", "none")
        context = int(self.profile["context_limit"])
        verified_output = self.calibrated.get("max_verified_output_probe_tokens")
        if not isinstance(verified_output, int) or verified_output <= 0:
            raise TokenBudgetExceeded(
                "worker sessions require a measured, passing output-token probe"
            )
        output = _effective_output_cap(self.profile, self.calibrated)
        input_budget = int(self.calibrated.get(
            "input_budget_tokens",
            max(0, context - output - int(self.calibrated.get("framing_reserve_tokens", 512))),
        ))

        edit_rules = {"*": "deny"}
        if role == "worker":
            for path in owned:
                edit_rules[path] = "allow"
                edit_rules[str((capsule / path).resolve())] = "allow"
        skill_rules = {"*": "deny"}
        if skill_enabled:
            skill_rules.update({skill: "allow" for skill in skills or []})
        # external_directory grants a directory subtree, so keep it denied.
        # Owned absolute paths would otherwise require allowing their parent.
        external_directory_rules = {"*": "deny"}
        build_tools = {
            "read": role == "worker",
            "glob": role == "worker",
            "grep": role == "worker",
            "edit": role == "worker",
            "write": role == "worker",
            "skill": skill_enabled,
            "opencode_list_mcp_resources": False,
            "opencode_models": False,
            "opencode_read_mcp_resource": False,
            "opencode_session_move": False,
            "opencode_session_rename": False,
            "opencode_worktree_create": False,
            "opencode_worktree_list": False,
            "opencode_worktree_remove": False,
        }
        if role == "coach":
            build_tools.update({
                name: False for name in (
                    "apply_patch", "bash", "codesearch", "execute", "list", "lsp",
                    "patch", "question", "task", "todoread", "todowrite",
                    "webfetch", "websearch",
                )
            })
        session_prompt = _role_prompt(role, (
            f"{prompt}\n\n"
            f"Model limits for this request: estimated input at most {input_budget} tokens; "
            f"output at most {output} tokens; total context {context} tokens. "
            "The local gateway enforces these limits. Request only the declared task."
        ))

        config_path = session_dir / "opencode.json"
        effective_step_limit = min(step_limit, 3) if role == "coach" else step_limit
        config = {
            "model": model_alias,
            "small_model": model_alias,
            "enabled_providers": ["local"],
            "provider": {
                "local": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Local calibrated model",
                    "options": {"baseURL": gateway_url, "apiKey": "local-only", "timeout": 240000},
                    "models": {
                        provider_model_key: {
                            "name": model_name,
                            "tool_call": role != "coach",
                            "reasoning": (
                                bool(self.profile.get("reasoning", False))
                                and reasoning_effort != "none"
                            ),
                            "limit": {"context": context, "output": output},
                            "modalities": {"input": ["text"], "output": ["text"]},
                        }
                    },
                }
            },
            "autoupdate": False,
            "share": "disabled",
            "snapshot": False,
            "compaction": {"auto": False, "prune": False},
            "agent": {
                "build": {
                    "steps": effective_step_limit,
                    "temperature": float(self.profile.get("temperature", 0.15)),
                    "prompt": session_prompt,
                    "tools": build_tools,
                }
            },
            "permission": {
                "read": "deny" if role == "coach" else "allow",
                "edit": edit_rules,
                "write": edit_rules,
                "patch": edit_rules,
                "bash": "deny",
                "execute": "deny",
                "subagent": "deny",
                "webfetch": "deny",
                "websearch": "deny",
                "question": "deny",
                "opencode_list_mcp_resources": "deny",
                "opencode_models": "deny",
                "opencode_read_mcp_resource": "deny",
                "opencode_session_move": "deny",
                "opencode_session_rename": "deny",
                "opencode_worktree_create": "deny",
                "opencode_worktree_list": "deny",
                "opencode_worktree_remove": "deny",
                "mcp": "deny",
                "worktree": "deny",
                "session": "deny",
                "external_directory": external_directory_rules,
                "glob": "deny" if role == "coach" else "allow",
                "grep": "deny" if role == "coach" else "allow",
                "list": "deny" if role == "coach" else "allow",
                "lsp": "deny" if role == "coach" else "allow",
                **({
                    name: "deny" for name in (
                        "apply_patch", "codesearch", "todoread", "todowrite"
                    )
                } if role == "coach" else {}),
                "skill": skill_rules,
            },
            "skills": ["./.opencode/skills"] if skill_enabled else [],
        }
        _atomic_json(config_path, config)
        env = dict(os.environ)
        env.update({
            "HOME": str(session_dir / "home"),
            "PWD": str(capsule),
            "XDG_CONFIG_HOME": str(xdg / "config"),
            "XDG_DATA_HOME": str(xdg / "data"),
            "XDG_CACHE_HOME": str(xdg / "cache"),
            "XDG_STATE_HOME": str(xdg / "state"),
            "OPENCODE_CONFIG": str(config_path),
            "OPENCODE_DISABLE_AUTOUPDATE": "true",
            "OPENCODE_DISABLE_DEFAULT_PLUGINS": "true",
            "OPENCODE_DISABLE_MODELS_FETCH": "true",
            "OPENCODE_DISABLE_EXTERNAL_SKILLS": "true",
            "OPENCODE_PASSWORD": uuid.uuid4().hex,
        })

        opencode_port = _free_port()
        server_log = (session_dir / "opencode-server.log").open("wb")
        event_log = session_dir / "opencode.jsonl"
        confined_server = _sandboxed_opencode_command(
            [self.opencode, "serve", "--hostname", "127.0.0.1", "--port", str(opencode_port)],
            session_dir,
            capsule,
            owned,
            writable=role == "worker",
        )
        server = _spawn_owned_process(
            confined_server,
            cwd=capsule,
            env=env,
            stdout=server_log,
            pid_path=session_dir / "opencode-server-child.pid",
            lifecycle_lock=self.lifecycle_lock,
        )
        result: dict[str, Any] = {
            "session_id": session_id,
            "role": role,
            "step_limit": effective_step_limit,
            "model": model_name,
            "model_id": model_alias,
            "gateway_url": gateway_url,
            "input_budget_tokens": input_budget,
            "output_cap_tokens": output,
            "context_limit_tokens": context,
            "owned_paths": owned,
            "before_hashes": before,
        }
        client: subprocess.Popen[bytes] | None = None
        started = time.monotonic()
        try:
            deadline = time.monotonic() + self.startup_timeout
            server_url = f"http://127.0.0.1:{opencode_port}"
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeErrorBase("OpenCode server exited during startup")
                try:
                    with urlopen(server_url + "/global/health", timeout=1):
                        break
                except (OSError, URLError):
                    time.sleep(0.1)
            else:
                raise TimeoutError("OpenCode server did not become ready")

            command = [
                self.opencode,
                "--server", server_url,
                "run",
                "--format", "json",
                "--auto",
                "--archived",
                "--model", model_alias,
                "--title", title or f"{role}-{session_id[:8]}",
                session_prompt,
            ]
            client = _spawn_owned_process(
                command,
                cwd=capsule,
                env=env,
                stdout=event_log.open("wb"),
                pid_path=session_dir / "opencode-client-child.pid",
                lifecycle_lock=self.lifecycle_lock,
            )
            try:
                result["exit_code"] = client.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                result["timed_out"] = True
                client.terminate()
                try:
                    client.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    client.kill()
                    client.wait()
            result["agent_seconds"] = time.monotonic() - started
        finally:
            if client is not None and client.poll() is None:
                client.terminate()
                try:
                    client.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    client.kill()
                    client.wait()
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
            server_log.close()
            gateway.close()

        after = _tree_hashes(capsule)
        changed = sorted(
            path for path in before.keys() | after.keys()
            if before.get(path) != after.get(path)
        )
        result["after_hashes"] = after
        result["changed_paths"] = changed
        result["unowned_changed_paths"] = sorted(
            path for path in changed
            if not any(path == item or path.startswith(item.rstrip("/") + "/") for item in owned)
        )
        result["model_requests_observed"] = len(gateway.records)
        result["requests"] = list(gateway.records)
        result["event_metrics"] = self._parse_events(event_log)
        if result["unowned_changed_paths"]:
            result["status"] = "failed"
            result["status_reason"] = "OpenCode changed paths outside the worker ownership grant"
        elif result.get("exit_code") == 0 and not result.get("timed_out"):
            result["status"] = "completed"
        else:
            result["status"] = "failed"
        result["text"] = result["event_metrics"].get("text", "")
        result["model_calls"] = sum(
            row.get("status") in {"completed", "upstream_error"}
            for row in gateway.records
        )
        result["tool_calls"] = result["event_metrics"].get("tool_calls", 0)
        result["tool_errors"] = result["event_metrics"].get("tool_errors", 0)
        event_input = result["event_metrics"].get("reported_input_tokens", 0)
        event_output = result["event_metrics"].get("reported_output_tokens", 0)
        completed_rows = [row for row in gateway.records if row.get("status") == "completed"]
        input_values = [row.get("reported_input_tokens") for row in completed_rows]
        output_values = [row.get("reported_output_tokens") for row in completed_rows]
        if event_input or event_output:
            usage = {
                "input_tokens": event_input,
                "output_tokens": event_output,
                "source": "OpenCode step events",
            }
        elif completed_rows and all(value is not None for value in input_values + output_values):
            usage = {
                "input_tokens": sum(input_values),
                "output_tokens": sum(output_values),
                "source": "upstream response usage",
            }
        else:
            usage = {"input_tokens": None, "output_tokens": None, "source": "unavailable"}
        result["usage"] = usage
        result["generation_intervals"] = [
            {
                "request_id": row.get("request_id"),
                "started_at": row.get("started_at"),
                "first_byte_at": row.get("first_byte_at"),
                "ended_at": row.get("ended_at"),
                "first_byte_seconds": row.get("observed_first_byte_seconds"),
                "request_elapsed_seconds": row.get("elapsed_seconds"),
                "queue_seconds": row.get("queue_seconds"),
                "generation_interval_seconds": row.get("generation_interval_seconds"),
                "interval_source": (
                    "first event byte to final response byte"
                    if row.get("streamed") else "unmeasured non-stream response"
                ),
            }
            for row in gateway.records
            if row.get("status") in {"completed", "upstream_error"}
        ]
        result["elapsed_seconds"] = time.monotonic() - started
        _atomic_json(session_dir / "session-result.json", result)
        return result

    @staticmethod
    def _parse_events(path: Path) -> dict[str, Any]:
        starts = finishes = tool_calls = tool_errors = 0
        input_tokens = output_tokens = 0
        text_by_message: dict[str | None, list[str]] = {}
        message_order: list[str | None] = []
        finish_reason_by_message: dict[str | None, str] = {}
        if not path.is_file():
            return {
                "model_steps_started": 0,
                "model_steps_finished": 0,
                "tool_calls": 0,
                "tool_errors": 0,
                "reported_input_tokens": 0,
                "reported_output_tokens": 0,
                "text": "",
            }
        for line in path.read_text(errors="replace").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "step_start":
                starts += 1
            elif event.get("type") == "step_finish":
                finishes += 1
                part = event.get("part") or {}
                message_id = part.get("messageID")
                if isinstance(part.get("reason"), str):
                    finish_reason_by_message[message_id] = part["reason"]
                tokens = part.get("tokens") or {}
                input_tokens += int(tokens.get("input", 0) or 0)
                output_tokens += int(tokens.get("output", 0) or 0)
            elif event.get("type") == "tool_use":
                tool_calls += 1
                state = (event.get("part") or {}).get("state") or {}
                tool_errors += state.get("status") == "error"
            elif event.get("type") in {"text", "text_delta"}:
                part = event.get("part") or {}
                message_id = part.get("messageID")
                if message_id not in text_by_message:
                    text_by_message[message_id] = []
                    message_order.append(message_id)
                text_by_message[message_id].append(str(part.get("text", "")))
        final_messages = [
            message_id for message_id in message_order
            if finish_reason_by_message.get(message_id) != "tool-calls"
        ]
        final_message = final_messages[-1] if final_messages else (
            message_order[-1] if message_order else None
        )
        final_text = "".join(text_by_message.get(final_message, []))
        return {
            "model_steps_started": starts,
            "model_steps_finished": finishes,
            "tool_calls": tool_calls,
            "tool_errors": tool_errors,
            "reported_input_tokens": input_tokens,
            "reported_output_tokens": output_tokens,
            "text": final_text,
            "request_count_source": "local gateway upstream requests",
        }
