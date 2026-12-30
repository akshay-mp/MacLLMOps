"""Small, synchronous JSONL client for Pi's long-lived RPC mode.

The reader thread continuously drains stdout, keeping protocol records separate
from stderr and preserving events that arrive before a command response.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import threading
import time
from typing import Any, Mapping, Sequence
from uuid import uuid4


class PiRpcError(RuntimeError):
    """Pi failed to start or returned an invalid RPC result."""


class PiRpcTimeout(TimeoutError):
    """A Pi RPC operation exceeded the episode deadline."""


class PiRpcActorBudgetExhausted(PiRpcTimeout):
    """The deadline expired during observed provider progress and an active tool."""


class PiRpcProviderError(PiRpcError):
    """Pi settled this turn with an assistant/provider failure event."""


class PiRpcClient:
    """One isolated Pi process; independent clients can run concurrently."""

    def __init__(
        self,
        *,
        workspace: Path,
        model: str,
        base_url: str,
        api_key: str | None,
        agent_dir: Path,
        timeout_seconds: float,
        executable: str | Sequence[str] = "pi",
        process_factory: Any = subprocess.Popen,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.agent_dir = Path(agent_dir).resolve()
        self.timeout_seconds = float(timeout_seconds)
        self.deadline = time.monotonic() + self.timeout_seconds
        self._process_factory = process_factory
        self._events: queue.Queue[dict[str, Any] | BaseException | None] = queue.Queue()
        self._responses: dict[str, queue.Queue[dict[str, Any]]] = {}
        self._lock = threading.Lock()
        self._stderr = bytearray()
        self._stderr_lock = threading.Lock()
        self._event_history: list[dict[str, Any]] = []
        self._event_times: list[float] = []
        self._observed_events: list[tuple[dict[str, Any], float]] = []
        self._first_prompt_sent_at: float | None = None
        self._closed = False
        self.agent_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        for name in ("home", "tmp", "xdg/config", "xdg/cache"):
            (self.agent_dir / name).mkdir(mode=0o700, parents=True, exist_ok=True)
        self._configure_model(model, base_url, api_key)
        if isinstance(executable, str):
            found = shutil.which(executable)
            if found is None:
                raise PiRpcError(f"Pi executable is unavailable: {executable}")
            argv = [found]
        else:
            argv = list(executable)
            if not argv:
                raise ValueError("Pi executable command cannot be empty")
        argv.extend(["--mode", "rpc", "--no-session", "--provider", "pi_modal", "--model", self._model_id(model)])
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PI_CODING_AGENT_DIR": str(self.agent_dir),
            "HOME": str(self.agent_dir / "home"),
            "TMPDIR": str(self.agent_dir / "tmp"),
            "XDG_CONFIG_HOME": str(self.agent_dir / "xdg/config"),
            "XDG_CACHE_HOME": str(self.agent_dir / "xdg/cache"),
            "PI_OFFLINE": "1",
        }
        self.process = self._process_factory(
            argv, cwd=self.workspace, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            bufsize=0, start_new_session=(os.name == "posix"),
        )
        if self.process.stdin is None or self.process.stdout is None or self.process.stderr is None:
            self.close(force=True)
            raise PiRpcError("Pi subprocess did not provide all RPC pipes")
        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

    @staticmethod
    def _model_id(model: str) -> str:
        # Modal/vLLM requires the served alias exactly. Rewriting it creates a
        # different model name that the endpoint will reject.
        value = model.strip()
        if not value or any(char.isspace() for char in value):
            raise ValueError("model must contain a usable identifier")
        return value

    def _configure_model(self, model: str, base_url: str, api_key: str | None) -> None:
        model_id = self._model_id(model)
        model_record = {
            "id": model_id,
            "name": model,
            "reasoning": False,
            "input": ["text"],
            "contextWindow": 16384,
            "maxTokens": 4096,
        }
        config = {"providers": {"pi_modal": {
            "baseUrl": base_url.rstrip("/"),
            "api": "openai-completions",
            "apiKey": api_key or "modal-local",
            "models": [model_record],
        }}}
        settings = {
            "defaultProvider": "pi_modal",
            "defaultModel": model_id,
            "defaultThinkingLevel": "off",
            "compaction": {"enabled": True, "reserveTokens": 2048,
                           "keepRecentTokens": 6000},
            "retry": {"enabled": False},
            "extensions": [], "skills": [], "prompts": [], "themes": [],
        }
        for name, value in (("models.json", config), ("settings.json", settings)):
            path = self.agent_dir / name
            path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
            path.chmod(0o600)

    def _remaining(self) -> float:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise PiRpcTimeout("Pi episode deadline exceeded")
        return remaining

    def _read_stdout(self) -> None:
        assert self.process.stdout is not None
        try:
            while True:
                try:
                    line = self.process.stdout.readline()
                except (OSError, ValueError):
                    break
                if not line:
                    break
                try:
                    record = json.loads(line.decode("utf-8"))
                    if not isinstance(record, dict):
                        raise ValueError("RPC record is not a JSON object")
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
                    self._events.put(PiRpcError(f"Malformed Pi RPC output: {error}"))
                    continue
                if record.get("type") == "response" and isinstance(record.get("id"), str):
                    with self._lock:
                        target = self._responses.get(record["id"])
                    if target is not None:
                        target.put(record)
                    else:
                        record["_received_monotonic"] = time.monotonic()
                        with self._lock:
                            self._observed_events.append((record, record["_received_monotonic"]))
                        self._events.put(record)
                else:
                    record["_received_monotonic"] = time.monotonic()
                    with self._lock:
                        self._observed_events.append((record, record["_received_monotonic"]))
                    self._events.put(record)
        finally:
            self._events.put(None)

    def _read_stderr(self) -> None:
        assert self.process.stderr is not None
        while True:
            try:
                chunk = self.process.stderr.read(4096)
            except (OSError, ValueError):
                return
            if not chunk:
                return
            with self._stderr_lock:
                self._stderr.extend(chunk)
                if len(self._stderr) > 16000:
                    del self._stderr[:-16000]

    @property
    def stderr(self) -> str:
        with self._stderr_lock:
            return bytes(self._stderr).decode("utf-8", errors="replace")

    @property
    def events(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(event) for event, _ in self._observed_events]

    def _next_event(self, timeout: float | None = None) -> dict[str, Any]:
        try:
            item = self._events.get(timeout=min(timeout or self._remaining(), self._remaining()))
        except queue.Empty as error:
            raise PiRpcTimeout("Timed out waiting for Pi RPC event") from error
        if item is None:
            raise PiRpcError(f"Pi RPC process exited unexpectedly (exit={self.process.poll()}): {self.stderr[-1000:]}")
        if isinstance(item, BaseException):
            raise item
        self._event_history.append(item)
        self._event_times.append(float(item.get("_received_monotonic", time.monotonic())))
        return item

    @property
    def generation_metrics(self) -> dict[str, Any]:
        """Summarize Pi-observed assistant generation and provider usage.

        Tool timings use this controller's monotonic clock when each Pi JSONL
        record is received. They measure client-observed delays, not GPU kernel
        time. ``provider_request_intervals`` spans the first through last
        generation delta observed inside a matched assistant message. A
        message lifecycle alone is retained separately and cannot qualify
        streamed overlap. Missing assistant follow-up events produce no wait
        sample.
        """
        usage_values = []
        intervals: list[float] = []
        provider_intervals: list[dict[str, float]] = []
        message_intervals: list[dict[str, Any]] = []
        tool_ends_waiting_for_assistant: list[float] = []
        post_tool_waits: list[float] = []
        first_tool_latency: float | None = None
        assistant_update_types = {
            "start", "text_delta", "thinking_delta", "toolcall_start", "toolcall_delta",
            "text_end", "thinking_end", "toolcall_end",
        }
        with self._lock:
            observed = list(self._observed_events)

        def fingerprint(message: Mapping[str, Any]) -> tuple[Any, ...] | None:
            timestamp = message.get("timestamp")
            if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
                return None
            return (timestamp, message.get("api"), message.get("provider"), message.get("model"))

        # Pi 1.6's RPC JSONL protocol strips `partial` from assistant stream
        # events and emits message_start/message_update/message_end separately.
        # The outer events have no message ID, so match assistant boundaries by
        # the stable response tuple and FIFO order. Refuse to infer overlap if
        # multiple assistant responses are active and their deltas are ambiguous.
        starts_by_key: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        active: list[dict[str, Any]] = []
        delta_types = {"text_delta", "thinking_delta", "toolcall_delta"}
        for event, received in observed:
            if event.get("type") == "tool_execution_start" and first_tool_latency is None:
                if self._first_prompt_sent_at is not None and received > self._first_prompt_sent_at:
                    first_tool_latency = received - self._first_prompt_sent_at
            if event.get("type") == "tool_execution_end":
                tool_ends_waiting_for_assistant.append(received)
            elif event.get("type") == "message_update" and tool_ends_waiting_for_assistant:
                update = event.get("assistantMessageEvent")
                if isinstance(update, dict) and update.get("type") in assistant_update_types:
                    for ended_at in tool_ends_waiting_for_assistant:
                        delay = received - ended_at
                        if delay > 0:
                            post_tool_waits.append(delay)
                    tool_ends_waiting_for_assistant.clear()
            event_type = event.get("type")
            if event_type == "message_start":
                message = event.get("message")
                if isinstance(message, Mapping) and message.get("role") == "assistant":
                    key = fingerprint(message)
                    if key is not None:
                        state: dict[str, Any] = {
                            "key": key, "started": received, "deltas": [],
                            "generation_evidence": False, "ambiguous": False,
                        }
                        if active:
                            state["ambiguous"] = True
                            for prior in active:
                                prior["ambiguous"] = True
                        active.append(state)
                        starts_by_key.setdefault(key, []).append(state)
                continue
            if event_type == "message_update":
                update = event.get("assistantMessageEvent")
                if isinstance(update, Mapping) and len(active) == 1:
                    state = active[0]
                    update_type = update.get("type")
                    delta = update.get("delta")
                    has_delta = update_type in delta_types and isinstance(delta, str) and bool(delta)
                    # A tool call may be fully populated at toolcall_start or
                    # toolcall_end without a toolcall_delta event.
                    tool_call = update.get("toolCall")
                    has_tool_call = update_type in {"toolcall_start", "toolcall_end"} and (
                        isinstance(tool_call, Mapping)
                        or (isinstance(update.get("toolName"), str) and bool(update.get("toolName")))
                        or (isinstance(update.get("id"), str) and bool(update.get("id")))
                    )
                    if has_delta or has_tool_call:
                        state["generation_evidence"] = True
                        state["deltas"].append(received)
                elif isinstance(update, Mapping) and active:
                    for state in active:
                        state["ambiguous"] = True
                continue
            if event_type == "message_end":
                message = event.get("message")
                if not isinstance(message, Mapping) or message.get("role") != "assistant":
                    continue
                usage = message.get("usage")
                output = usage.get("output") if isinstance(usage, Mapping) else None
                if isinstance(output, int) and not isinstance(output, bool) and output >= 0:
                    usage_values.append(output)
                key = fingerprint(message)
                queue = starts_by_key.get(key) if key is not None else None
                if not queue:
                    continue
                state = queue.pop(0)
                if not queue:
                    starts_by_key.pop(key, None)
                if state in active:
                    active.remove(state)
                ended = received
                started = state["started"]
                has_usage = isinstance(output, int) and not isinstance(output, bool) and output > 0
                has_generation = state["generation_evidence"] or has_usage
                if not state["ambiguous"] and ended >= started and has_generation:
                    message_intervals.append({
                        "start_monotonic": started,
                        "end_monotonic": ended,
                        "duration_seconds": ended - started,
                        "generation_evidence": "delta" if state["generation_evidence"] else "usage",
                        "stream_delta_count": len(state["deltas"]),
                    })
                    # Only publish a non-zero stream span when at least two
                    # generation events were actually observed. A single
                    # chunk proves output exists but not overlapping streaming.
                    deltas = state["deltas"]
                    if len(deltas) >= 2 and deltas[-1] > deltas[0]:
                        duration = deltas[-1] - deltas[0]
                        intervals.append(duration)
                        provider_intervals.append({
                            "start_monotonic": deltas[0],
                            "end_monotonic": deltas[-1],
                            "duration_seconds": duration,
                        })
        return {
            "generated_tokens": sum(usage_values) if usage_values else None,
            "provider_intervals_seconds": intervals,
            "provider_request_intervals": provider_intervals,
            "provider_message_intervals": message_intervals,
            # Cross-worker overlap is derived from matching streamed spans;
            # one worker cannot establish overlap with another request.
            "provider_overlap_seconds": None,
            "time_to_first_tool_call_seconds": first_tool_latency,
            "post_tool_wait_seconds": post_tool_waits[:100],
            "tool_timing_basis": "controller_monotonic_pi_event_receive",
        }

    def command(self, command_type: str, **fields: Any) -> dict[str, Any]:
        request_id = f"harness-{uuid4().hex}"
        response_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        with self._lock:
            self._responses[request_id] = response_queue
        payload = {"id": request_id, "type": command_type, **fields}
        try:
            assert self.process.stdin is not None
            if command_type == "prompt" and self._first_prompt_sent_at is None:
                self._first_prompt_sent_at = time.monotonic()
            self.process.stdin.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
            self.process.stdin.flush()
            response = response_queue.get(timeout=self._remaining())
        except queue.Empty as error:
            raise PiRpcTimeout(f"Timed out waiting for Pi {command_type} response") from error
        finally:
            with self._lock:
                self._responses.pop(request_id, None)
        if response.get("success") is not True:
            raise PiRpcError(f"Pi {command_type} failed: {response.get('error', 'unknown RPC error')}")
        return response

    def get_state(self) -> dict[str, Any]:
        return self.command("get_state")

    def prompt_and_wait(self, message: str) -> dict[str, Any]:
        # Query state before each turn, then subscribe to the event stream before prompt.
        with self._lock:
            turn_event_start = len(self._observed_events)
        try:
            state = self.get_state()
            data = state.get("data") or {}
            if isinstance(data, dict) and data.get("isStreaming") is True:
                raise PiRpcError("Pi still reports an active run before the next prompt")
            response = self.command("prompt", message=message)
            disposition = ((response.get("data") or {}).get("disposition")
                           if isinstance(response.get("data"), dict) else None)
            settled = False
            if disposition != "handled":
                while not settled:
                    event = self._next_event()
                    if event.get("type") == "agent_settled":
                        settled = True
            final_state = self.get_state()
            final_data = final_state.get("data") or {}
            if isinstance(final_data, dict) and final_data.get("isStreaming") is True:
                raise PiRpcError("Pi emitted agent_settled but get_state still reports streaming")
        except PiRpcTimeout:
            with self._lock:
                turn_events = [event for event, _ in self._observed_events[turn_event_start:]]
            if self._has_provider_progress_and_active_tool(turn_events):
                raise PiRpcActorBudgetExhausted(
                    "Pi episode deadline expired during provider progress and an active tool"
                )
            raise
        with self._lock:
            turn_events = [event for event, _ in self._observed_events[turn_event_start:]]
        provider_failure = any(self._is_terminal_failure(event) for event in turn_events)
        if any(event.get("type") == "agent_settled" and event.get("aborted") is True
               for event in turn_events):
            provider_failure = True
        if provider_failure:
            raise PiRpcProviderError("Pi reported a terminal assistant/provider failure")
        return {"prompt_response": response, "initial_state": data,
                "final_state": final_data, "settled": settled,
                "disposition": disposition}

    @staticmethod
    def _has_provider_progress_and_active_tool(events: list[Mapping[str, Any]]) -> bool:
        provider_progress = False
        active_tools = 0
        progress_types = {"text_delta", "thinking_delta", "toolcall_start", "toolcall_delta",
                          "toolcall_end", "text_end", "thinking_end", "done"}
        for event in events:
            if event.get("type") == "message_update":
                update = event.get("assistantMessageEvent")
                if isinstance(update, Mapping) and update.get("type") in progress_types:
                    provider_progress = True
            elif event.get("type") == "tool_execution_start":
                active_tools += 1
            elif event.get("type") == "tool_execution_end":
                active_tools = max(0, active_tools - 1)
        return provider_progress and active_tools > 0

    @staticmethod
    def _is_terminal_failure(event: Mapping[str, Any]) -> bool:
        if event.get("type") == "message_error":
            return True
        if event.get("type") == "message_end":
            message = event.get("message")
            return (isinstance(message, Mapping)
                    and message.get("role") == "assistant"
                    and message.get("stopReason") in {"error", "aborted"})
        if event.get("type") == "agent_end":
            messages = event.get("messages")
            if isinstance(messages, list):
                return any(isinstance(message, Mapping)
                           and message.get("role") == "assistant"
                           and message.get("stopReason") in {"error", "aborted"}
                           for message in messages)
        return False

    def abort(self) -> None:
        if self.process.poll() is not None or self._closed:
            return
        try:
            # Best effort; the caller will terminate the process if this hangs.
            request_id = f"harness-abort-{uuid4().hex}"
            assert self.process.stdin is not None
            self.process.stdin.write((json.dumps({"id": request_id, "type": "abort"}) + "\n").encode())
            self.process.stdin.flush()
        except (BrokenPipeError, OSError):
            pass

    def close(self, *, force: bool = False, grace_seconds: float = 3.0) -> None:
        if self._closed:
            return
        self._closed = True
        process = getattr(self, "process", None)
        if process is None:
            return
        if process.poll() is None and not force:
            try:
                if process.stdin is not None:
                    process.stdin.close()
                process.wait(timeout=grace_seconds)
            except (OSError, subprocess.TimeoutExpired):
                force = True
        if process.poll() is None and force:
            try:
                if os.name == "posix" and getattr(process, "pid", None):
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    process.kill()
                except OSError:
                    pass
            try:
                process.wait(timeout=grace_seconds)
            except subprocess.TimeoutExpired:
                pass
        for stream_name in ("stdin", "stdout", "stderr"):
            stream = getattr(process, stream_name, None)
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    def __enter__(self) -> "PiRpcClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

