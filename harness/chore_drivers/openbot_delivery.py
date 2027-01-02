"""OpenBot delivery + trace adapter for chore scoring.

This module turns an OpenBot delivery (a queued prompt to an OpenBot agent)
into one :class:`OpenBotDeliveryResult` with honest telemetry:

* Structured assistant turns, tool calls by name, and tool errors are only
  reported as integers when structured evidence was actually observed.
  Otherwise the fields are ``None`` (never silently ``0``) and
  ``telemetry_complete`` is ``False``.
* Traces are read from OpenBot's SQLite projection strictly read-only
  (``mode=ro`` + ``PRAGMA query_only``), so the scoring code never mutates or
  locks the database OpenBot is writing to.
* Runs accept injectable ``dispatch`` / ``poll`` / ``cancel`` /
  ``trace_reader`` callables for deterministic tests, with a default local
  OpenBot CLI + SQLite polling transport.

The adapter enforces a hard wall-clock timeout, an assistant turn limit, and
a heartbeat stall timeout (no progress for more than ``stall_timeout_s``,
default 30s). When it interrupts a delivery it records
``terminal_state="timeout"`` or ``"turn_limit"`` with ``interrupted=True``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import time
from typing import Any, Callable, Iterable, Mapping, Sequence
import uuid

from .sandbox import SandboxRunResult


OPENBOT_APP = Path("/Applications/OpenBot.app")
OPENBOT_SUPPORT = Path.home() / "Library" / "Application Support" / "OpenBot"
OPENBOT_DB_PATH = OPENBOT_SUPPORT / "openbot.db"
OPENBOT_CLI_PATH = OPENBOT_APP / "Contents/Resources/cli/openbot-cli.mjs"
_OPENBOT_NODE_CANDIDATES = (
    "/opt/homebrew/bin/node",
    "/usr/local/bin/node",
    "/usr/bin/node",
)

TERMINAL_STATES = (
    "completed",
    "timeout",
    "turn_limit",
    "interrupted",
    "agent_error",
    "setup_error",
)
_INTERRUPTED_TERMINAL_STATES = frozenset({"timeout", "turn_limit", "interrupted"})
DEFAULT_STALL_TIMEOUT_S = 30.0

# Event type names are normalized by lowercasing and replacing "_" with ".".
_DELIVERY_TYPES = frozenset(
    {
        "delivery",
        "delivery.status",
        "delivery.updated",
        "delivery.completed",
        "delivery.failed",
        "delivery.cancelled",
        "delivery.canceled",
        "delivery.interrupted",
        "delivery.timeout",
        "delivery.timed.out",
        "delivery.queued",
        "delivery.running",
        "delivery.started",
        "delivery.result",
        "delivery.event",
    }
)
_TURN_TYPES = frozenset(
    {
        "turn",
        "turn.completed",
        "turn.ended",
        "turn.failed",
        "turn.interrupted",
        "turn.cancelled",
        "turn.canceled",
        "turn.started",
        "turn.running",
    }
)
_TOOL_CALL_TYPES = frozenset(
    {
        "tool",
        "tool.call",
        "tool.use",
        "tool.execution.start",
        "tool.start",
        "tool.started",
        "tool.call.start",
        "tool.call.created",
        "function.call",
    }
)
_TOOL_RESULT_TYPES = frozenset(
    {
        "tool.result",
        "tool.execution.end",
        "tool.end",
        "tool.ended",
        "tool.error",
        "tool.call.end",
        "tool.call.completed",
        "function.result",
    }
)
_MESSAGE_TYPES = frozenset(
    {
        "message",
        "assistant",
        "assistant.message",
        "assistant.turn",
        "user",
        "user.message",
        "system",
        "system.message",
        "message.created",
        "message.updated",
        "thread.message",
        "agent.message",
    }
)


# ---------------------------------------------------------------------------
# Small parsing helpers
# ---------------------------------------------------------------------------


def _parse_timestamp(value: Any) -> float | None:
    """Parse ISO-8601 strings or numeric timestamps into float seconds."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if number >= 0 else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            pass
        else:
            return number if number >= 0 else None
        normalized = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        try:
            return parsed.timestamp()
        except (OverflowError, OSError, ValueError):
            return None
    return None


def _max_timestamp_gap(timestamps: Iterable[float]) -> float:
    """Largest positive gap between consecutive timestamps.

    Epoch-scale and relative-scale values (e.g. monotonic offsets) are
    measured separately so mixed clocks never produce bogus gaps.
    """
    values = list(timestamps)
    if len(values) < 2:
        return 0.0
    gaps: list[float] = []
    for group in (
        sorted(value for value in values if value >= 1e8),
        sorted(value for value in values if value < 1e8),
    ):
        if len(group) < 2:
            continue
        for index in range(len(group) - 1):
            gap = group[index + 1] - group[index]
            if gap > 0:
                gaps.append(gap)
    return float(max(gaps)) if gaps else 0.0


def _loads(value: Any) -> Any:
    if isinstance(value, (str, bytes, bytearray)):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return None
    return value


def _first_str(mapping: Mapping[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
    return None


def _first_value(mapping: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _indicates_error(value: Any) -> bool:
    if value is None or value is False:
        return False
    if value is True:
        return True
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() not in (
            "",
            "false",
            "0",
            "none",
            "null",
            "ok",
            "success",
            "succeeded",
            "no",
        )
    if isinstance(value, Mapping):
        return bool(value)
    if isinstance(value, (list, tuple)):
        return bool(value)
    return bool(value)


def _event_error_flag(event: Mapping[str, Any]) -> bool:
    for key in ("is_error", "isError", "failed", "error", "errored", "failure"):
        if key in event and _indicates_error(event.get(key)):
            return True
    status = str(event.get("status") or "").strip().lower()
    if status in ("error", "errored", "failed", "failure"):
        return True
    result = event.get("result")
    if isinstance(result, Mapping):
        for key in ("is_error", "isError", "error", "failed"):
            if key in result and _indicates_error(result.get(key)):
                return True
    if event.get("ok") is False and (
        "tool" in str(event.get("type") or event.get("kind") or "").lower()
        or event.get("tool_name") is not None
        or event.get("toolName") is not None
        or event.get("name") is not None
    ):
        return True
    return False


def _event_tool_name(event: Mapping[str, Any]) -> str:
    for key in ("tool_name", "toolName", "name", "tool"):
        value = event.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    function = event.get("function")
    if isinstance(function, Mapping):
        name = function.get("name")
        if isinstance(name, str) and name.strip():
            return name.strip()
    return "unknown"


def _event_call_id(event: Mapping[str, Any]) -> str | None:
    for key in (
        "tool_call_id",
        "toolCallId",
        "call_id",
        "callId",
        "tool_use_id",
        "id",
    ):
        value = event.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
    return None


def _event_type(event: Mapping[str, Any]) -> str:
    for key in ("type", "event_type", "eventType", "activity_type", "activityType", "kind"):
        value = event.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().lower().replace("_", ".")
    return ""


def _map_openbot_status(status: Any, state: Any = None) -> str | None:
    """Map an OpenBot delivery/turn status (or CLI state) to our terminal enum."""
    raw_status = str(status or "").strip().lower().replace("_", "-")
    raw_state = str(state or "").strip().lower().replace("_", "-")
    if raw_state in ("timed-out", "timeout") or raw_status in ("timed-out", "timeout"):
        return "timeout"
    if raw_state in ("needs-person", "needs-person-response"):
        return "interrupted"
    if raw_status in ("completed", "complete", "done", "succeeded", "success"):
        return "completed"
    if raw_status in ("failed", "failure", "error", "errored"):
        return "agent_error"
    if raw_status in ("cancelled", "canceled", "interrupted", "aborted", "stopped"):
        return "interrupted"
    if raw_status in ("needs-person", "waiting"):
        return "interrupted"
    return None


def _flatten_event(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten OpenBot DB row wrappers (message_json/payload_json/delivery_json)."""
    if "message_json" in raw:
        inner = _loads(raw.get("message_json"))
        merged: dict[str, Any] = dict(inner) if isinstance(inner, Mapping) else {}
        merged["type"] = merged.get("type") or "message"
        for outer_key, canonical in (
            ("message_id", "message_id"),
            ("turn_id", "turn_id"),
            ("author", "author"),
            ("status", "status"),
            ("item_type", "item_type"),
            ("created_at", "created_at"),
            ("thread_id", "thread_id"),
        ):
            if raw.get(outer_key) is not None:
                merged[canonical] = raw[outer_key]
        if merged.get("turn_id") is None:
            merged["turn_id"] = inner.get("turnId") or inner.get("turn_id") if isinstance(inner, Mapping) else None
        if merged.get("created_at") is None and isinstance(inner, Mapping):
            merged["created_at"] = inner.get("createdAt") or inner.get("created_at")
        if "trace" not in merged and raw.get("trace") is not None:
            merged["trace"] = raw.get("trace")
        return merged
    if "payload_json" in raw:
        inner = _loads(raw.get("payload_json"))
        merged = dict(inner) if isinstance(inner, Mapping) else {}
        activity_type = (
            raw.get("activity_type")
            or raw.get("activityType")
            or merged.get("activity_type")
            or merged.get("type")
        )
        if activity_type:
            merged["activity_type"] = activity_type
            merged.setdefault("type", activity_type)
        if raw.get("turn_id") is not None:
            merged["turn_id"] = raw["turn_id"]
        if merged.get("turn_id") is None and merged.get("turnId") is not None:
            merged["turn_id"] = merged["turnId"]
        if raw.get("created_at") is not None:
            merged["created_at"] = raw["created_at"]
        if "trace" not in merged and raw.get("trace") is not None:
            merged["trace"] = raw.get("trace")
        return merged
    if "delivery_json" in raw:
        inner = _loads(raw.get("delivery_json"))
        merged = dict(inner) if isinstance(inner, Mapping) else {}
        merged["type"] = merged.get("type") or "delivery"
        merged["delivery_id"] = (
            raw.get("delivery_id")
            or merged.get("deliveryId")
            or merged.get("id")
        )
        if raw.get("status") is not None:
            merged["status"] = raw["status"]
        if raw.get("turn_id") is not None:
            merged["turn_id"] = raw["turn_id"]
        if merged.get("turn_id") is None and merged.get("turnId") is not None:
            merged["turn_id"] = merged["turnId"]
        if raw.get("error") is not None:
            merged["error"] = raw["error"]
        if raw.get("created_at") is not None:
            merged["created_at"] = raw["created_at"]
        return merged
    return dict(raw)


# ---------------------------------------------------------------------------
# Trace summary and event parsing
# ---------------------------------------------------------------------------


@dataclass
class OpenBotTraceSummary:
    """Structured telemetry extracted from a stream of OpenBot events."""

    terminal_state: str | None = None
    raw_status: str | None = None
    turn_count: int | None = None
    turn_ids: list[str] = field(default_factory=list)
    tool_calls_total: int | None = None
    tool_calls_by_name: dict[str, int] | None = None
    tool_errors: int | None = None
    telemetry_complete: bool = False
    event_count: int = 0
    structured_events: int = 0
    assistant_events: int = 0
    stalled_seconds: float = 0.0
    last_event_at: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "terminal_state": self.terminal_state,
            "raw_status": self.raw_status,
            "turn_count": self.turn_count,
            "turn_ids": list(self.turn_ids),
            "tool_calls_total": self.tool_calls_total,
            "tool_calls_by_name": (
                dict(self.tool_calls_by_name)
                if self.tool_calls_by_name is not None
                else None
            ),
            "tool_errors": self.tool_errors,
            "telemetry_complete": self.telemetry_complete,
            "event_count": self.event_count,
            "structured_events": self.structured_events,
            "assistant_events": self.assistant_events,
            "stalled_seconds": self.stalled_seconds,
            "last_event_at": self.last_event_at,
            "details": dict(self.details),
        }


class _EventTraceParser:
    """Incremental, deduplicating parser for OpenBot event streams."""

    def __init__(self) -> None:
        self.event_count = 0
        self.structured_events = 0
        self.timestamps: set[float] = set()
        self.turn_ids: set[str] = set()
        self.assistant_message_ids: set[str] = set()
        self.assistant_fallback_count = 0
        self.saw_assistant_evidence = False
        self.saw_tool_evidence = False
        self.tool_call_ids: set[str] = set()
        self.tool_error_ids: set[str] = set()
        self.tool_total = 0
        self.tool_errors = 0
        self.tool_counts: Counter[str] = Counter()
        self.orphan_tool_results: list[tuple[str, bool]] = []
        self.terminal_state: str | None = None
        self.raw_status: str | None = None
        self.details: dict[str, Any] = {}

    # -- primitives ---------------------------------------------------------

    def add_ts(self, value: Any) -> None:
        parsed = _parse_timestamp(value)
        if parsed is not None:
            self.timestamps.add(parsed)

    def _count_call(self, call_id: str, name: str, is_error: bool) -> None:
        self.saw_tool_evidence = True
        key = str(call_id)
        if key in self.tool_call_ids:
            if is_error and key not in self.tool_error_ids:
                self.tool_error_ids.add(key)
                self.tool_errors += 1
            return
        self.tool_call_ids.add(key)
        self.tool_total += 1
        self.tool_counts[name or "unknown"] += 1
        if is_error:
            self.tool_error_ids.add(key)
            self.tool_errors += 1

    def _record_tool_result(
        self, name: str, call_id: str | None, is_error: bool, *, index: int
    ) -> None:
        self.saw_tool_evidence = True
        if call_id:
            if call_id not in self.tool_call_ids:
                # A result whose call we never saw still proves a call happened.
                self._count_call(call_id, name, is_error)
                return
            if is_error and call_id not in self.tool_error_ids:
                self.tool_error_ids.add(call_id)
                self.tool_errors += 1
            return
        if is_error:
            synthetic = f"anon-result-error:{index}"
            if synthetic not in self.tool_error_ids:
                self.tool_error_ids.add(synthetic)
                self.tool_errors += 1
        if name and name != "unknown":
            self.orphan_tool_results.append((name, is_error))

    # -- event components ---------------------------------------------------

    def _process_trace(
        self,
        trace: Mapping[str, Any],
        *,
        turn_id_hint: str | None,
        fallback_key: str,
    ) -> None:
        self.add_ts(trace.get("startedAt"))
        self.add_ts(trace.get("started_at"))
        self.add_ts(trace.get("endedAt"))
        self.add_ts(trace.get("ended_at"))
        steps = trace.get("steps")
        if not isinstance(steps, list):
            return
        # Observing an explicit (even empty) steps list means tool telemetry
        # for this trace is verifiable, so a zero count is an observed zero.
        self.saw_tool_evidence = True
        for step_index, step in enumerate(steps):
            if not isinstance(step, Mapping):
                continue
            self.add_ts(step.get("startedAt"))
            self.add_ts(step.get("started_at"))
            self.add_ts(step.get("endedAt"))
            self.add_ts(step.get("ended_at"))
            self.add_ts(step.get("timestamp"))
            kind = str(step.get("kind") or step.get("type") or "").strip().lower()
            kind = kind.replace("_", ".")
            step_id = _first_str(step, "id", "step_id", "tool_call_id", "toolCallId")
            if kind in ("tool", "tool.call", "tool.use", "tool_use", "function", "function.call"):
                name = _event_tool_name(step)
                call_id = step_id or f"trace:{fallback_key}:{step_index}"
                self._count_call(call_id, name, _event_error_flag(step))
            elif kind in ("message", "assistant", "assistant.message"):
                self.saw_assistant_evidence = True
                key = turn_id_hint or fallback_key or step_id or f"trace-message:{step_index}"
                self.turn_ids.add(str(key))

    def _process_embedded_tools(self, event: Mapping[str, Any]) -> None:
        calls = event.get("tool_calls")
        if calls is None:
            calls = event.get("toolCalls")
        if isinstance(calls, list):
            for call_index, call in enumerate(calls):
                if not isinstance(call, Mapping):
                    continue
                name = _event_tool_name(call)
                call_id = _event_call_id(call) or f"embedded:{self.event_count}:{call_index}"
                self._count_call(call_id, name, _event_error_flag(call))
        single = event.get("tool_call")
        if isinstance(single, Mapping):
            name = _event_tool_name(single)
            call_id = _event_call_id(single) or f"embedded-single:{self.event_count}"
            self._count_call(call_id, name, _event_error_flag(single))
        content = event.get("content")
        if isinstance(content, list):
            for block_index, block in enumerate(content):
                if not isinstance(block, Mapping):
                    continue
                block_type = str(block.get("type") or "").strip().lower().replace("_", ".")
                if block_type in ("tool.use", "tool_use", "tool.call", "tool_call", "function.call", "function_call"):
                    name = _event_tool_name(block)
                    call_id = _event_call_id(block) or f"content:{self.event_count}:{block_index}"
                    self._count_call(call_id, name, _event_error_flag(block))
                elif block_type in ("tool.result", "tool_result", "function.result", "function_result"):
                    name = _event_tool_name(block)
                    call_id = _event_call_id(block)
                    self._record_tool_result(
                        name,
                        call_id,
                        _event_error_flag(block) or block.get("isError") is True,
                        index=self.event_count * 1000 + block_index,
                    )

    def _is_delivery_event(self, event: Mapping[str, Any], etype: str) -> bool:
        if etype in _DELIVERY_TYPES or etype.startswith("delivery."):
            return True
        if "delivery_id" in event or "deliveryId" in event:
            return True
        if etype not in ("", "event", "result", "status", "snapshot"):
            return False
        if any(key in event for key in ("author", "role", "item_type", "itemType", "message_id")):
            return False
        if "status" not in event:
            return False
        if any(key in event for key in ("state", "answer", "earlierAnswers")):
            return True
        if any(key in event for key in ("tool_name", "toolName", "name")):
            return False
        if "id" in event and not any(
            key in event for key in ("text", "trace", "steps")
        ):
            return True
        if set(event.keys()) <= {"status", "error", "ok", "exit_code", "exitCode"}:
            return True
        return False

    def _process_delivery(self, event: Mapping[str, Any], etype: str) -> None:
        raw_status = event.get("status")
        if raw_status is None and etype.startswith("delivery."):
            suffix = etype.split(".")[-1]
            if suffix in (
                "completed",
                "failed",
                "cancelled",
                "canceled",
                "interrupted",
                "timeout",
                "queued",
                "running",
                "started",
            ):
                raw_status = suffix
        state = event.get("state")
        if raw_status is not None:
            self.raw_status = str(raw_status)
        elif state is not None:
            self.raw_status = str(state)
        mapped = _map_openbot_status(raw_status, state)
        if mapped is not None:
            self.terminal_state = mapped
            self.details["terminal_status"] = raw_status if raw_status is not None else state
            if state is not None:
                self.details["state"] = state
            if event.get("error") not in (None, ""):
                self.details["error"] = str(event.get("error"))
        else:
            if raw_status is not None:
                self.details["last_status"] = str(raw_status)
            if state is not None:
                self.details["state"] = str(state)
            if event.get("error") not in (None, ""):
                self.details["error"] = str(event.get("error"))

    def _process_turn(self, event: Mapping[str, Any], etype: str) -> None:
        turn_id = _first_str(event, "turn_id", "turnId", "id")
        status = event.get("status")
        if status is None:
            status = event.get("outcome")
        if status is None and etype.startswith("turn."):
            suffix = etype.split(".")[-1]
            if suffix in ("completed", "failed", "interrupted", "cancelled", "canceled"):
                status = suffix
            elif suffix in ("started", "running"):
                status = "running"
        if status is not None and turn_id:
            self.structured_events += 1
            self.saw_assistant_evidence = True
            self.turn_ids.add(str(turn_id))
        mapped = _map_openbot_status(status)
        if mapped is not None:
            self.terminal_state = mapped
            self.details["terminal_status"] = status
            if event.get("error") not in (None, ""):
                self.details["error"] = str(event.get("error"))
        elif status is not None and self.raw_status is None:
            self.raw_status = str(status)

    def _process_tool_event(self, event: Mapping[str, Any], etype: str, index: int) -> None:
        name = _event_tool_name(event)
        call_id = _event_call_id(event)
        is_error = _event_error_flag(event)
        if (
            etype in _TOOL_CALL_TYPES
            or etype.startswith("tool.call.")
            or etype.startswith("tool.execution.start")
        ) and etype not in _TOOL_RESULT_TYPES:
            self._count_call(
                call_id or f"call-event:{self.event_count}:{index}", name, is_error
            )
        else:
            self._record_tool_result(name, call_id, is_error, index=index)

    def _process_message(self, event: Mapping[str, Any], etype: str) -> None:
        author = str(event.get("author") or event.get("role") or "").strip().lower()
        if not author:
            if etype in ("assistant", "assistant.message", "assistant.turn"):
                author = "assistant"
            elif etype in ("user", "user.message"):
                author = "user"
            elif etype in ("system", "system.message"):
                author = "system"
        self.structured_events += 1
        self._process_embedded_tools(event)
        message_id = _first_str(event, "message_id", "messageId", "id")
        if author == "assistant":
            if message_id and message_id in self.assistant_message_ids:
                return
            if message_id:
                self.assistant_message_ids.add(message_id)
            else:
                self.assistant_fallback_count += 1
            self.saw_assistant_evidence = True
            turn_key = _first_str(event, "turn_id", "turnId")
            if not turn_key and message_id:
                turn_key = message_id.split(":", 1)[0] if ":" in message_id else message_id
            if not turn_key:
                turn_key = f"assistant-event:{self.event_count}"
            self.turn_ids.add(str(turn_key))
        elif author == "tool":
            self._record_tool_result(
                _event_tool_name(event),
                _event_call_id(event),
                _event_error_flag(event),
                index=self.event_count,
            )

    # -- main feed ----------------------------------------------------------

    def feed(self, raw: Any) -> None:
        self.event_count += 1
        if not isinstance(raw, Mapping):
            return
        event = _flatten_event(raw)
        for key in (
            "timestamp",
            "created_at",
            "createdAt",
            "started_at",
            "startedAt",
            "ended_at",
            "endedAt",
            "completed_at",
            "completedAt",
            "time",
            "ts",
        ):
            self.add_ts(event.get(key))

        message_id = _first_str(event, "message_id", "messageId", "id")
        turn_hint = _first_str(event, "turn_id", "turnId")
        if not turn_hint and message_id and ":" in message_id:
            turn_hint = message_id.split(":", 1)[0]
        fallback_key = turn_hint or message_id or f"e{self.event_count}"

        trace = event.get("trace")
        if isinstance(trace, Mapping):
            self.structured_events += 1
            self._process_trace(trace, turn_id_hint=turn_hint, fallback_key=fallback_key)
        steps = event.get("steps")
        if isinstance(steps, list):
            self.structured_events += 1
            self._process_trace(
                {"steps": steps}, turn_id_hint=turn_hint, fallback_key=fallback_key
            )

        etype = _event_type(event)
        if self._is_delivery_event(event, etype):
            self._process_delivery(event, etype)
            return
        if etype in _TURN_TYPES or etype.startswith("turn."):
            self._process_turn(event, etype)
            return
        if (
            etype in _TOOL_CALL_TYPES
            or etype in _TOOL_RESULT_TYPES
            or etype.startswith("tool.")
            or etype.startswith("tool_call.")
            or etype.startswith("tool_result.")
            or etype.startswith("tool_execution_")
        ):
            self._process_tool_event(event, etype, self.event_count)
            return
        has_message_shape = (
            "author" in event
            or "role" in event
            or "item_type" in event
            or "itemType" in event
            or etype in _MESSAGE_TYPES
        )
        if has_message_shape:
            self._process_message(event, etype)
            return
        if etype == "tool" or (
            "toolName" in event or "tool_name" in event
        ):
            self._process_tool_event(event, etype or "tool", self.event_count)
            return

    # -- finalize -----------------------------------------------------------

    def build(self) -> OpenBotTraceSummary:
        if self.saw_tool_evidence and self.tool_total == 0 and self.orphan_tool_results:
            for orphan_index, (name, _is_error) in enumerate(self.orphan_tool_results):
                self._count_call(f"orphan-result:{orphan_index}", name, False)
        if self.saw_tool_evidence:
            tool_calls_total: int | None = self.tool_total
            tool_calls_by_name: dict[str, int] | None = dict(sorted(self.tool_counts.items()))
            tool_errors: int | None = self.tool_errors
        else:
            tool_calls_total = None
            tool_calls_by_name = None
            tool_errors = None

        turn_count = len(self.turn_ids) if self.saw_assistant_evidence else None
        if self.saw_assistant_evidence:
            assistant_events = (
                len(self.assistant_message_ids) + self.assistant_fallback_count
            )
            if assistant_events == 0:
                assistant_events = len(self.turn_ids)
        else:
            assistant_events = 0
        stalled = _max_timestamp_gap(self.timestamps)
        last_event_at = max(self.timestamps) if self.timestamps else None
        telemetry_complete = bool(
            turn_count is not None
            and tool_calls_total is not None
            and self.terminal_state is not None
        )
        return OpenBotTraceSummary(
            terminal_state=self.terminal_state,
            raw_status=self.raw_status,
            turn_count=turn_count,
            turn_ids=sorted(self.turn_ids),
            tool_calls_total=tool_calls_total,
            tool_calls_by_name=tool_calls_by_name,
            tool_errors=tool_errors,
            telemetry_complete=telemetry_complete,
            event_count=self.event_count,
            structured_events=self.structured_events,
            assistant_events=assistant_events,
            stalled_seconds=stalled,
            last_event_at=last_event_at,
            details=dict(self.details),
        )


def parse_openbot_events(events: Iterable[Any]) -> OpenBotTraceSummary:
    """Parse OpenBot events/messages into honest delivery telemetry.

    Accepted event shapes include OpenBot message JSON (with ``trace.steps``),
    ``projection_thread_messages`` rows (with ``message_json``),
    ``projection_thread_activities`` rows (with ``payload_json``),
    ``projection_deliveries`` rows (with ``delivery_json``), and generic
    structured event dicts such as ``{"type": "tool_call", ...}``.

    ``turn_count``, ``tool_calls_total``, ``tool_calls_by_name`` and
    ``tool_errors`` are ``None`` unless structured evidence was observed.
    """
    parser = _EventTraceParser()
    for event in events or ():
        parser.feed(event)
    return parser.build()


# ---------------------------------------------------------------------------
# Read-only SQLite trace reader
# ---------------------------------------------------------------------------


def _table_exists(connection: sqlite3.Connection, table: str) -> bool:
    try:
        row = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table,),
        ).fetchone()
    except sqlite3.Error:
        return False
    return row is not None


def _query(
    connection: sqlite3.Connection, sql: str, params: Sequence[Any] = ()
) -> list[sqlite3.Row]:
    try:
        return list(connection.execute(sql, tuple(params)).fetchall())
    except sqlite3.Error:
        return []


def _empty_trace_result(db_path: Path, chat_id: str | None) -> dict[str, Any]:
    summary = OpenBotTraceSummary()
    return {
        "ok": False,
        "found": False,
        "db_path": str(db_path),
        "chat_id": chat_id,
        "thread_id": None,
        "delivery_id": None,
        "focus_turn_id": None,
        "delivery": None,
        "turns": [],
        "messages": [],
        "events": [],
        "answer": None,
        "summary": summary.to_dict(),
        "terminal_state": None,
        "raw_status": None,
        "turn_count": None,
        "tool_calls_total": None,
        "tool_calls_by_name": None,
        "tool_errors": None,
        "telemetry_complete": False,
        "stalled_seconds": 0.0,
        "error": None,
    }


def read_openbot_chat_trace(
    db_path: str | Path,
    chat_id: str | None,
    *,
    include_all: bool = False,
) -> dict[str, Any]:
    """Read one chat/delivery trace from OpenBot's SQLite DB, strictly read-only.

    ``chat_id`` may be an OpenBot thread id (``openbot-thread-...``), a
    delivery id, a turn id, or an agent id. When a delivery/turn can be
    resolved, events are scoped to that turn (pass ``include_all=True`` to
    read the whole thread history).

    The connection uses ``file:<path>?mode=ro`` with ``uri=True`` and
    ``PRAGMA query_only = ON``; it never creates tables, writes rows, or
    takes a write lock.
    """
    path = Path(db_path).expanduser()
    result = _empty_trace_result(path, chat_id)
    if not path.is_file():
        result["error"] = "database_not_found"
        return result
    if not chat_id:
        result["error"] = "chat_id_required"
        return result

    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(
            f"file:{path.resolve()}?mode=ro", uri=True, timeout=1.0
        )
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA query_only = ON")
        except sqlite3.Error:
            pass

        available_tables = {
            "projection_threads",
            "projection_thread_messages",
            "projection_turns",
            "projection_deliveries",
            "projection_agents",
        }
        present = {
            table for table in available_tables if _table_exists(connection, table)
        }
        if not present or not (
            present & {"projection_threads", "projection_thread_messages"}
        ):
            result["error"] = "openbot_schema_not_found"
            return result

        chat_text = str(chat_id)
        thread_id: str | None = None
        delivery_row: sqlite3.Row | None = None
        focus_turn_id: str | None = None

        if "projection_threads" in present:
            rows = _query(
                connection,
                "SELECT * FROM projection_threads WHERE thread_id = ?",
                (chat_text,),
            )
            if rows:
                thread_id = rows[0]["thread_id"]

        if thread_id is None and "projection_turns" in present:
            rows = _query(
                connection,
                "SELECT * FROM projection_turns WHERE turn_id = ?",
                (chat_text,),
            )
            if rows:
                focus_turn_id = rows[0]["turn_id"]
                thread_id = rows[0]["thread_id"]

        if delivery_row is None and "projection_deliveries" in present:
            rows = _query(
                connection,
                "SELECT * FROM projection_deliveries WHERE delivery_id = ?",
                (chat_text,),
            )
            if rows:
                delivery_row = rows[0]
                if thread_id is None and delivery_row["turn_id"] and "projection_turns" in present:
                    turn_rows = _query(
                        connection,
                        "SELECT thread_id FROM projection_turns WHERE turn_id = ?",
                        (delivery_row["turn_id"],),
                    )
                    if turn_rows:
                        thread_id = turn_rows[0]["thread_id"]
                if focus_turn_id is None and delivery_row["turn_id"]:
                    focus_turn_id = delivery_row["turn_id"]

        if thread_id is None and "projection_agents" in present:
            rows = _query(
                connection,
                "SELECT thread_id FROM projection_agents WHERE agent_id = ?",
                (chat_text,),
            )
            if rows and rows[0]["thread_id"]:
                thread_id = rows[0]["thread_id"]

        if thread_id is None and "projection_threads" in present:
            rows = _query(
                connection,
                "SELECT thread_id FROM projection_threads WHERE agent_id = ? "
                "ORDER BY updated_at DESC LIMIT 1",
                (chat_text,),
            )
            if rows:
                thread_id = rows[0]["thread_id"]

        if thread_id is None:
            result["ok"] = True
            result["error"] = "chat_not_found"
            return result

        # Resolve turns for this thread (newest last).
        all_turns: list[dict[str, Any]] = []
        if "projection_turns" in present:
            turn_rows = _query(
                connection,
                "SELECT turn_id, thread_id, status, started_at, completed_at "
                "FROM projection_turns WHERE thread_id = ? "
                "ORDER BY started_at, rowid",
                (thread_id,),
            )
            for row in turn_rows:
                all_turns.append(
                    {
                        "turn_id": row["turn_id"],
                        "thread_id": row["thread_id"],
                        "status": row["status"],
                        "started_at": row["started_at"],
                        "completed_at": row["completed_at"],
                    }
                )

        # Resolve the delivery for this chat/turn.
        if delivery_row is None and "projection_deliveries" in present:
            if focus_turn_id:
                rows = _query(
                    connection,
                    "SELECT * FROM projection_deliveries WHERE turn_id = ? "
                    "ORDER BY created_at DESC, rowid DESC LIMIT 1",
                    (focus_turn_id,),
                )
            elif "projection_turns" in present:
                rows = _query(
                    connection,
                    "SELECT d.* FROM projection_deliveries d "
                    "JOIN projection_turns t ON t.turn_id = d.turn_id "
                    "WHERE t.thread_id = ? "
                    "ORDER BY d.created_at DESC, d.rowid DESC LIMIT 1",
                    (thread_id,),
                )
            else:
                rows = []
            if rows:
                delivery_row = rows[0]
                if focus_turn_id is None and delivery_row["turn_id"]:
                    focus_turn_id = delivery_row["turn_id"]

        if focus_turn_id is None and all_turns:
            focus_turn_id = all_turns[-1]["turn_id"]

        delivery: dict[str, Any] | None = None
        if delivery_row is not None:
            delivery_payload = _loads(delivery_row["delivery_json"])
            state = None
            if isinstance(delivery_payload, Mapping) and delivery_payload.get("state") is not None:
                state = str(delivery_payload.get("state"))
            delivery = {
                "delivery_id": delivery_row["delivery_id"],
                "status": delivery_row["status"],
                "state": state,
                "turn_id": delivery_row["turn_id"],
                "message_id": delivery_row["message_id"],
                "recipient_agent_id": delivery_row["recipient_agent_id"],
                "error": delivery_row["error"],
                "created_at": delivery_row["created_at"],
            }

        scoped_turns = all_turns
        if focus_turn_id and not include_all:
            scoped_turns = [turn for turn in all_turns if turn["turn_id"] == focus_turn_id]

        all_messages: list[dict[str, Any]] = []
        if "projection_thread_messages" in present:
            message_rows = _query(
                connection,
                "SELECT thread_id, message_id, turn_id, author, status, item_type, "
                "created_at, ordinal, message_json FROM projection_thread_messages "
                "WHERE thread_id = ? ORDER BY ordinal, created_at, message_id",
                (thread_id,),
            )
            for row in message_rows:
                inner = _loads(row["message_json"])
                trace = inner.get("trace") if isinstance(inner, Mapping) else None
                text = inner.get("text") if isinstance(inner, Mapping) else None
                all_messages.append(
                    {
                        "thread_id": row["thread_id"],
                        "message_id": row["message_id"],
                        "turn_id": row["turn_id"],
                        "author": row["author"],
                        "status": row["status"],
                        "item_type": row["item_type"],
                        "created_at": row["created_at"],
                        "text": text if isinstance(text, str) else None,
                        "trace": trace if isinstance(trace, Mapping) else None,
                    }
                )

        scoped_messages = all_messages
        if focus_turn_id and not include_all:
            scoped_messages = [
                message
                for message in all_messages
                if message["turn_id"] == focus_turn_id
            ]

        events: list[dict[str, Any]] = []
        if delivery is not None:
            events.append({"type": "delivery", **delivery})
        for turn in scoped_turns:
            events.append({"type": "turn", **turn})
        for message in scoped_messages:
            event: dict[str, Any] = {
                "type": "message",
                "message_id": message["message_id"],
                "turn_id": message["turn_id"],
                "author": message["author"],
                "status": message["status"],
                "item_type": message["item_type"],
                "created_at": message["created_at"],
                "text": message["text"],
            }
            if message["trace"] is not None:
                event["trace"] = message["trace"]
            events.append(event)

        summary = parse_openbot_events(events)

        answer: str | None = None
        for message in reversed(scoped_messages):
            if message["author"] != "assistant" or not message["text"]:
                continue
            if message["item_type"] == "final_answer" or answer is None:
                answer = message["text"]
            if message["item_type"] == "final_answer":
                break

        result.update(
            {
                "ok": True,
                "found": True,
                "error": None,
                "thread_id": thread_id,
                "delivery_id": delivery["delivery_id"] if delivery else None,
                "focus_turn_id": focus_turn_id,
                "delivery": delivery,
                "turns": scoped_turns,
                "messages": scoped_messages,
                "events": events,
                "answer": answer,
                "summary": summary.to_dict(),
                "terminal_state": summary.terminal_state,
                "raw_status": summary.raw_status,
                "turn_count": summary.turn_count,
                "tool_calls_total": summary.tool_calls_total,
                "tool_calls_by_name": summary.tool_calls_by_name,
                "tool_errors": summary.tool_errors,
                "telemetry_complete": summary.telemetry_complete,
                "stalled_seconds": summary.stalled_seconds,
            }
        )
        return result
    except sqlite3.Error as error:
        result["error"] = f"sqlite_error: {error}"
        return result
    finally:
        if connection is not None:
            try:
                connection.close()
            except sqlite3.Error:
                pass


# ---------------------------------------------------------------------------
# Delivery result model
# ---------------------------------------------------------------------------


@dataclass
class OpenBotDeliveryResult:
    """One OpenBot delivery attempt with honest telemetry and terminal state."""

    run_id: str
    chat_id: str | None
    terminal_state: str
    interrupted: bool = False
    turn_count: int | None = None
    tool_calls_total: int | None = None
    tool_calls_by_name: dict[str, int] | None = None
    tool_errors: int | None = None
    telemetry_complete: bool = False
    stdout: str = ""
    stderr: str = ""
    events: list[dict[str, Any]] = field(default_factory=list)
    wall_clock_s: float = 0.0
    stalled_seconds: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.terminal_state not in TERMINAL_STATES:
            raise ValueError(
                f"Invalid OpenBot terminal_state: {self.terminal_state!r}"
            )
        self.interrupted = bool(
            self.interrupted or self.terminal_state in _INTERRUPTED_TERMINAL_STATES
        )
        if self.terminal_state in _INTERRUPTED_TERMINAL_STATES:
            self.interrupted = True
        # Never claim complete telemetry without verified metrics.
        if self.telemetry_complete and (
            self.turn_count is None or self.tool_calls_total is None
        ):
            self.telemetry_complete = False
        if self.tool_calls_by_name is not None:
            self.tool_calls_by_name = dict(self.tool_calls_by_name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "chat_id": self.chat_id,
            "terminal_state": self.terminal_state,
            "interrupted": self.interrupted,
            "turn_count": self.turn_count,
            "tool_calls_total": self.tool_calls_total,
            "tool_calls_by_name": (
                dict(self.tool_calls_by_name)
                if self.tool_calls_by_name is not None
                else None
            ),
            "tool_errors": self.tool_errors,
            "telemetry_complete": self.telemetry_complete,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "events": list(self.events),
            "wall_clock_s": self.wall_clock_s,
            "stalled_seconds": self.stalled_seconds,
            "details": dict(self.details),
        }


# ---------------------------------------------------------------------------
# Transport helpers
# ---------------------------------------------------------------------------


def _coerce_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    return str(value)


def _merge_stream(existing: str, new: str) -> str:
    if not new:
        return existing
    if not existing:
        return new
    if new.startswith(existing):
        return new
    if existing.endswith(new):
        return existing
    return existing + new


def _normalize_transport(raw: Any) -> dict[str, Any]:
    """Normalize injectable dispatch/poll return values into one shape."""
    if raw is None:
        return {}
    if isinstance(raw, str):
        return {"stdout": raw, "events": []}
    if hasattr(raw, "to_dict") and callable(raw.to_dict):
        raw = raw.to_dict()
    elif is_dataclass(raw):
        raw = asdict(raw)
    if not isinstance(raw, Mapping):
        attributes = {}
        for key in (
            "delivery_id",
            "deliveryId",
            "id",
            "chat_id",
            "thread_id",
            "status",
            "state",
            "stdout",
            "stderr",
            "exit_code",
            "returncode",
            "events",
            "error",
            "turn_id",
            "ok",
            "answer",
            "new_chat",
        ):
            if hasattr(raw, key):
                attributes[key] = getattr(raw, key)
        raw = attributes
    data = dict(raw)

    delivery_id = _first_value(data, "delivery_id", "deliveryId", "id")
    chat_id = _first_value(data, "chat_id", "chatId", "thread_id", "threadId")
    status = _first_value(data, "status")
    state = _first_value(data, "state")
    turn_id = _first_value(data, "turn_id", "turnId")
    error = _first_value(data, "error")
    events_raw = data.get("events")
    events = (
        [dict(item) for item in events_raw if isinstance(item, Mapping)]
        if isinstance(events_raw, (list, tuple))
        else []
    )

    # A full trace dict from read_openbot_chat_trace may be passed directly.
    delivery = data.get("delivery")
    if isinstance(delivery, Mapping):
        if delivery_id is None:
            delivery_id = delivery.get("delivery_id") or delivery.get("id")
        if status is None:
            status = delivery.get("status")
        if state is None:
            state = delivery.get("state")
        if turn_id is None:
            turn_id = delivery.get("turn_id")
        if error is None:
            error = delivery.get("error")
    if chat_id is None:
        chat_id = data.get("chat_id") or data.get("thread_id")
    if not events and isinstance(data.get("events"), list):
        events = [dict(item) for item in data["events"] if isinstance(item, Mapping)]

    return {
        "delivery_id": str(delivery_id) if delivery_id is not None else None,
        "chat_id": str(chat_id) if chat_id is not None else None,
        "status": str(status) if status is not None else None,
        "state": str(state) if state is not None else None,
        "turn_id": str(turn_id) if turn_id is not None else None,
        "exit_code": _first_value(data, "exit_code", "exitCode", "returncode"),
        "stdout": _coerce_text(data.get("stdout")),
        "stderr": _coerce_text(data.get("stderr")),
        "events": events,
        "error": error,
        "ok": data.get("ok"),
        "answer": data.get("answer"),
        "new_chat": data.get("new_chat"),
    }


def _parse_cli_json(text: str) -> dict[str, Any] | None:
    stripped = (text or "").strip()
    if not stripped:
        return None
    for line in reversed([entry.strip() for entry in stripped.splitlines() if entry.strip()]):
        try:
            payload = json.loads(line)
        except (ValueError, TypeError):
            continue
        if isinstance(payload, Mapping):
            return dict(payload)
    try:
        payload = json.loads(stripped)
    except (ValueError, TypeError):
        return None
    return dict(payload) if isinstance(payload, Mapping) else None


def _signal_group(pgid: int, sig: int) -> bool:
    if pgid <= 1:
        return False
    try:
        os.killpg(pgid, sig)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def _exec_owned_group(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    stdin_bytes: bytes | None = None,
    timeout_s: float = 30.0,
    grace_s: float = 1.0,
) -> SandboxRunResult:
    """Run a CLI command in its own process group with owned-group cleanup."""
    started = time.monotonic()
    try:
        process = subprocess.Popen(
            list(argv),
            cwd=str(cwd) if cwd is not None else None,
            env=dict(env) if env is not None else None,
            stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            close_fds=True,
        )
    except OSError as error:
        return SandboxRunResult(
            terminal_state="setup_error",
            exit_code=None,
            stdout="",
            stderr=str(error),
            wall_clock_s=time.monotonic() - started,
            sandboxed=False,
            details={"error": str(error), "argv": list(argv)},
        )
    pgid = process.pid
    timed_out = False
    signals_sent: list[str] = []
    try:
        try:
            out, err = process.communicate(stdin_bytes, timeout=float(timeout_s))
        except subprocess.TimeoutExpired:
            timed_out = True
            if _signal_group(pgid, signal.SIGTERM):
                signals_sent.append("SIGTERM")
            try:
                out, err = process.communicate(timeout=float(grace_s))
            except subprocess.TimeoutExpired:
                if _signal_group(pgid, signal.SIGKILL):
                    signals_sent.append("SIGKILL")
                out, err = process.communicate()
    finally:
        if process.poll() is not None:
            _signal_group(pgid, signal.SIGKILL)
    stdout = _coerce_text(out)
    stderr = _coerce_text(err)
    return SandboxRunResult(
        terminal_state="timeout" if timed_out else "completed",
        exit_code=process.returncode,
        stdout=stdout,
        stderr=stderr,
        wall_clock_s=time.monotonic() - started,
        timed_out=timed_out,
        sandboxed=False,
        pgid=pgid,
        signal_sent=signals_sent[-1] if signals_sent else None,
        signals_sent=signals_sent,
        details={"argv": list(argv), "timeout_s": float(timeout_s)},
    )


def _find_node() -> str | None:
    override = os.environ.get("OPENBOT_NODE")
    if override and Path(override).is_file():
        return override
    found = shutil.which("node")
    if found:
        return found
    for candidate in _OPENBOT_NODE_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return None


def _call_injectable(
    function: Callable[..., Any],
    positional: Sequence[Any],
    kwargs: Mapping[str, Any],
) -> Any:
    """Call an injected callable with only the keyword args it accepts."""
    try:
        import inspect

        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return function(*positional, **dict(kwargs))
    accepts_any = any(
        parameter.kind == parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if accepts_any:
        return function(*positional, **dict(kwargs))
    allowed = {
        name
        for name, parameter in signature.parameters.items()
        if parameter.kind
        in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
    }
    filtered = {key: value for key, value in kwargs.items() if key in allowed}
    return function(*positional, **filtered)


def _merge_cli_outputs(parts: Sequence[str]) -> str:
    pieces = [piece for piece in parts if piece]
    if not pieces:
        return ""
    return "\n".join(piece if piece.endswith("\n") else piece + "\n" for piece in pieces)


def _progress_signature(
    *,
    events_count: int,
    raw_status: str | None,
    state: str | None,
    turn_id: str | None,
    chat_id: str | None,
    turn_count: int | None,
    tool_calls_total: int | None,
) -> tuple[Any, ...]:
    return (
        events_count,
        raw_status,
        state,
        turn_id,
        chat_id,
        turn_count,
        tool_calls_total,
    )


# ---------------------------------------------------------------------------
# Delivery adapter
# ---------------------------------------------------------------------------


class OpenBotDeliveryAdapter:
    """Run an OpenBot prompt with hard timeout, turn limit, and honest traces.

    Injectable callables (all optional):

    ``dispatch(prompt, *, agent, run_id, new_chat, timeout_s) -> result``
        Queues the prompt (or returns a completed synchronous delivery result).
    ``poll(delivery_id, *, agent, run_id) -> result``
        Returns a delivery status/trace snapshot.
    ``cancel(delivery_id, *, agent, run_id) -> Any``
        Best-effort interruption when the adapter enforces a timeout or turn
        limit.
    ``trace_reader(db_path, chat_id) -> dict``
        Reads the OpenBot SQLite trace (default:
        :func:`read_openbot_chat_trace`).
    """

    def __init__(
        self,
        agent: str = "openbot",
        *,
        cli_path: str | Path | None = None,
        node_path: str | Path | None = None,
        db_path: str | Path | None = None,
        automation_dir: str | Path | None = None,
        scratch_root: str | Path | None = None,
        sandbox: Any = None,
        dispatch: Callable[..., Any] | None = None,
        poll: Callable[..., Any] | None = None,
        cancel: Callable[..., Any] | None = None,
        trace_reader: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        poll_interval_s: float = 1.0,
        stall_timeout_s: float = DEFAULT_STALL_TIMEOUT_S,
        default_timeout_s: float = 300.0,
        default_max_turns: int | None = None,
        allow_loopback_ports: Iterable[int] | None = None,
        env: Mapping[str, str] | None = None,
        max_events: int = 50_000,
    ) -> None:
        self.agent = str(agent or "openbot")
        self.cli_path = (
            Path(cli_path).expanduser() if cli_path is not None else OPENBOT_CLI_PATH
        )
        self.node_path = Path(node_path).expanduser() if node_path is not None else None
        env_db = os.environ.get("OPENBOT_DB_PATH")
        if db_path is not None:
            self.db_path = Path(db_path).expanduser()
        elif env_db:
            self.db_path = Path(env_db).expanduser()
        else:
            self.db_path = OPENBOT_DB_PATH
        if automation_dir is not None:
            self.automation_dir = Path(automation_dir).expanduser()
            self._automation_dir_explicit = True
        else:
            env_automation = os.environ.get("OPENBOT_AUTOMATION_DIR")
            self.automation_dir = (
                Path(env_automation).expanduser()
                if env_automation
                else OPENBOT_SUPPORT / "automation"
            )
            self._automation_dir_explicit = bool(env_automation)
        self.scratch_root = (
            Path(scratch_root).expanduser() if scratch_root is not None else None
        )
        self.sandbox = sandbox
        self._dispatch_fn = dispatch
        self._poll_fn = poll
        self._cancel_fn = cancel
        self._trace_reader_fn = trace_reader
        self._clock = clock
        self._sleep = sleep
        self.poll_interval_s = float(poll_interval_s)
        self.stall_timeout_s = float(stall_timeout_s)
        self.default_timeout_s = float(default_timeout_s)
        self.default_max_turns = default_max_turns
        self.allow_loopback_ports = allow_loopback_ports
        self.env = {str(key): str(value) for key, value in (env or {}).items()}
        self.max_events = max(1000, int(max_events))

    # -- trace reading ------------------------------------------------------

    def read_trace(
        self,
        chat_id: str | None,
        *,
        db_path: str | Path | None = None,
        include_all: bool = False,
    ) -> dict[str, Any]:
        path = Path(db_path).expanduser() if db_path is not None else self.db_path
        reader = self._trace_reader_fn
        try:
            if reader is None:
                return read_openbot_chat_trace(path, chat_id, include_all=include_all)
            return _call_injectable(
                reader, (path, chat_id), {"include_all": include_all}
            )
        except Exception as error:  # noqa: BLE001 - surfaced in details
            return {
                **_empty_trace_result(path, chat_id),
                "error": f"{type(error).__name__}: {error}",
            }

    # -- CLI transport ------------------------------------------------------

    def _cli_argv_prefix(self) -> list[str]:
        cli = self.cli_path
        if not cli.is_file():
            raise FileNotFoundError(f"OpenBot CLI not found: {cli}")
        if cli.suffix.lower() in (".mjs", ".js", ".cjs"):
            node = str(self.node_path) if self.node_path else _find_node()
            if not node:
                raise FileNotFoundError(
                    "Node.js runtime not found for OpenBot CLI (set node_path)"
                )
            return [node, str(cli)]
        return [str(cli)]

    def _cli_env(self) -> dict[str, str]:
        env = dict(os.environ)
        if self._automation_dir_explicit or self.sandbox is not None:
            env["OPENBOT_AUTOMATION_DIR"] = str(self.automation_dir)
        env.update(self.env)
        return env

    def _run_cli_command(
        self,
        args: Sequence[str],
        *,
        stdin_bytes: bytes | None = None,
        timeout_s: float = 30.0,
    ) -> SandboxRunResult:
        argv = [*self._cli_argv_prefix(), *[str(part) for part in args]]
        timeout = max(0.1, float(timeout_s))
        extra_env = dict(self.env)
        if self._automation_dir_explicit or self.sandbox is not None:
            extra_env["OPENBOT_AUTOMATION_DIR"] = str(self.automation_dir)
        if self.sandbox is not None:
            result = self.sandbox.run_sandboxed(
                argv,
                env=extra_env,
                timeout_s=timeout,
                allow_loopback_ports=self.allow_loopback_ports,
                stdin_bytes=stdin_bytes,
            )
            return result
        return _exec_owned_group(
            argv,
            env={**self._cli_env(), **extra_env},
            stdin_bytes=stdin_bytes,
            timeout_s=timeout,
        )

    def _default_dispatch(
        self,
        prompt: str,
        *,
        agent: str,
        run_id: str,
        new_chat: bool,
        timeout_s: float,
    ) -> dict[str, Any]:
        started = time.monotonic()
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        new_chat_payload: dict[str, Any] | None = None
        if new_chat:
            new_chat_timeout = min(max(float(timeout_s), 0.5), 30.0)
            res = self._run_cli_command(
                ["agent", "new-chat", agent, "--json"],
                timeout_s=new_chat_timeout,
            )
            stdout_parts.append(res.stdout)
            stderr_parts.append(res.stderr)
            payload = _parse_cli_json(res.stdout)
            new_chat_payload = payload
            if res.terminal_state == "timeout":
                return {
                    "delivery_id": None,
                    "status": None,
                    "ok": False,
                    "stdout": _merge_cli_outputs(stdout_parts),
                    "stderr": _merge_cli_outputs(stderr_parts),
                    "exit_code": res.exit_code,
                    "events": [],
                    "error": "OpenBot new-chat timed out",
                    "new_chat": new_chat_payload,
                }
            if res.exit_code != 0 or (payload is not None and payload.get("ok") is False):
                error = (
                    (payload or {}).get("error")
                    or res.stderr.strip()
                    or f"OpenBot new-chat failed (exit {res.exit_code})"
                )
                return {
                    "delivery_id": None,
                    "status": None,
                    "ok": False,
                    "stdout": _merge_cli_outputs(stdout_parts),
                    "stderr": _merge_cli_outputs(stderr_parts),
                    "exit_code": res.exit_code,
                    "events": [],
                    "error": str(error),
                    "new_chat": new_chat_payload,
                }
        elapsed = time.monotonic() - started
        remaining = max(0.5, float(timeout_s) - elapsed)
        res = self._run_cli_command(
            ["run", agent, "-", "--json"],
            stdin_bytes=str(prompt).encode("utf-8"),
            timeout_s=min(remaining, 60.0),
        )
        stdout_parts.append(res.stdout)
        stderr_parts.append(res.stderr)
        payload = _parse_cli_json(res.stdout)
        stdout = _merge_cli_outputs(stdout_parts)
        stderr = _merge_cli_outputs(stderr_parts)
        if res.terminal_state == "timeout":
            return {
                "delivery_id": None,
                "status": "timed-out",
                "state": "timed-out",
                "ok": False,
                "stdout": stdout,
                "stderr": stderr,
                "exit_code": res.exit_code,
                "events": [],
                "error": "OpenBot run dispatch timed out",
                "new_chat": new_chat_payload,
            }
        if payload is None:
            error = (
                stderr.strip()
                or f"OpenBot CLI returned no JSON output (exit {res.exit_code})"
            )
            return {
                "delivery_id": None,
                "status": None,
                "ok": False,
                "stdout": stdout,
                "stderr": stderr,
                "exit_code": res.exit_code,
                "events": [],
                "error": error,
                "new_chat": new_chat_payload,
            }
        delivery_id = (
            payload.get("deliveryId")
            or payload.get("delivery_id")
            or payload.get("id")
        )
        status = payload.get("status")
        state = payload.get("state")
        error = payload.get("error")
        if payload.get("ok") is False and delivery_id is None:
            error = error or "OpenBot refused the run"
            status = None
        return {
            "delivery_id": str(delivery_id) if delivery_id is not None else None,
            "chat_id": payload.get("threadId") or payload.get("thread_id"),
            "status": status,
            "state": state,
            "turn_id": payload.get("turnId") or payload.get("turn_id"),
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": res.exit_code,
            "events": [],
            "error": error,
            "ok": payload.get("ok") if payload.get("ok") is not None else res.exit_code == 0,
            "new_chat": new_chat_payload,
        }

    def _default_poll(
        self, delivery_id: str, *, agent: str, run_id: str
    ) -> dict[str, Any]:
        snapshot: dict[str, Any] = {"delivery_id": delivery_id, "events": []}
        trace: dict[str, Any] | None = None
        if self.db_path is not None and Path(self.db_path).is_file():
            trace = self.read_trace(delivery_id)
            if trace.get("ok") and trace.get("found"):
                delivery = trace.get("delivery") or {}
                snapshot.update(
                    {
                        "delivery_id": delivery.get("delivery_id") or delivery_id,
                        "chat_id": trace.get("thread_id"),
                        "status": delivery.get("status"),
                        "state": delivery.get("state"),
                        "error": delivery.get("error"),
                        "turn_id": delivery.get("turn_id"),
                        "stdout": trace.get("answer") or "",
                        "events": trace.get("events") or [],
                        "trace_found": True,
                    }
                )
                return snapshot
        try:
            res = self._run_cli_command(
                ["status", agent, delivery_id, "--json"], timeout_s=10.0
            )
        except Exception as error:  # noqa: BLE001 - recorded for scoring
            snapshot["poll_error"] = f"{type(error).__name__}: {error}"
            snapshot["error"] = snapshot["poll_error"]
            if trace is not None:
                snapshot["events"] = trace.get("events") or []
            return snapshot
        payload = _parse_cli_json(res.stdout)
        snapshot["exit_code"] = res.exit_code
        if payload is None:
            snapshot["poll_error"] = (
                res.stderr.strip()
                or f"OpenBot status returned no JSON (exit {res.exit_code})"
            )
        else:
            snapshot.update(
                {
                    "delivery_id": payload.get("deliveryId")
                    or payload.get("id")
                    or delivery_id,
                    "status": payload.get("status"),
                    "state": payload.get("state"),
                    "error": payload.get("error"),
                    "turn_id": payload.get("turnId") or payload.get("turn_id"),
                    "stdout": str(payload.get("answer") or ""),
                }
            )
            if snapshot.get("state") is None and payload.get("exitCode") == 4:
                snapshot["state"] = "timed-out"
        if trace is not None:
            snapshot["events"] = trace.get("events") or []
            snapshot["chat_id"] = snapshot.get("chat_id") or trace.get("thread_id")
        return snapshot

    # -- main entry point ---------------------------------------------------

    def run_prompt(
        self,
        prompt: str,
        *,
        run_id: str | None = None,
        timeout_s: float | None = None,
        max_turns: int | None = None,
        new_chat: bool = True,
        stall_timeout_s: float | None = None,
        poll_interval_s: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> OpenBotDeliveryResult:
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        effective_timeout = (
            self.default_timeout_s if timeout_s is None else float(timeout_s)
        )
        if effective_timeout < 0:
            raise ValueError("timeout_s must be non-negative")
        effective_max_turns = self.default_max_turns if max_turns is None else max_turns
        if effective_max_turns is not None:
            effective_max_turns = int(effective_max_turns)
            if effective_max_turns < 0:
                raise ValueError("max_turns must be non-negative")
        effective_stall = (
            self.stall_timeout_s
            if stall_timeout_s is None
            else float(stall_timeout_s)
        )
        if effective_stall < 0:
            raise ValueError("stall_timeout_s must be non-negative")
        effective_poll_interval = (
            self.poll_interval_s
            if poll_interval_s is None
            else float(poll_interval_s)
        )
        if effective_poll_interval <= 0:
            raise ValueError("poll_interval_s must be greater than zero")

        run_id_value = str(run_id) if run_id else f"openbot-{uuid.uuid4().hex[:12]}"
        started = float(self._clock())
        deadline = started + effective_timeout

        stdout = ""
        stderr = ""
        events_all: list[dict[str, Any]] = []
        seen_event_keys: set[str] = set()
        summary = OpenBotTraceSummary()
        chat_id: str | None = None
        delivery_id: str | None = None
        turn_id: str | None = None
        raw_status: str | None = None
        state: str | None = None
        last_error: str | None = None
        exit_code: int | None = None
        poll_count = 0
        last_progress_at = started
        last_signature: tuple[Any, ...] | None = None
        max_measured_stall = 0.0

        details: dict[str, Any] = {
            "agent": self.agent,
            "run_id": run_id_value,
            "new_chat": bool(new_chat),
            "timeout_s": effective_timeout,
            "max_turns": effective_max_turns,
            "stall_timeout_s": effective_stall,
            "poll_interval_s": effective_poll_interval,
        }

        def _stringify_detail(value: Any) -> Any:
            if isinstance(value, (str, int, float, bool, type(None))):
                return value
            if isinstance(value, Mapping):
                return {str(key): _stringify_detail(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [_stringify_detail(item) for item in value]
            return str(value)

        def _extend_events(new_events: Sequence[Any]) -> bool:
            changed = False
            for item in new_events:
                if not isinstance(item, Mapping):
                    continue
                try:
                    key = json.dumps(item, sort_keys=True, default=str, ensure_ascii=False)
                except (TypeError, ValueError):
                    key = repr(item)
                if key in seen_event_keys:
                    continue
                if len(events_all) >= self.max_events:
                    details["events_truncated"] = True
                    break
                seen_event_keys.add(key)
                events_all.append(dict(item))
                changed = True
            return changed

        def _apply_transport(normalized: Mapping[str, Any]) -> bool:
            nonlocal stdout, stderr, chat_id, delivery_id, turn_id
            nonlocal raw_status, state, last_error, exit_code, summary
            events_changed = False
            if normalized.get("stdout"):
                stdout = _merge_stream(stdout, str(normalized["stdout"]))
            if normalized.get("stderr"):
                stderr = _merge_stream(stderr, str(normalized["stderr"]))
            events = normalized.get("events") or []
            if events:
                events_changed = _extend_events(events)
            if normalized.get("delivery_id"):
                delivery_id = str(normalized["delivery_id"])
            if normalized.get("chat_id"):
                chat_id = str(normalized["chat_id"])
            if normalized.get("turn_id"):
                turn_id = str(normalized["turn_id"])
            if normalized.get("status") is not None:
                raw_status = str(normalized["status"])
            if normalized.get("state") is not None:
                state = str(normalized["state"])
            if normalized.get("error") not in (None, ""):
                last_error = str(normalized["error"])
            if normalized.get("exit_code") is not None:
                try:
                    exit_code = int(normalized["exit_code"])
                except (TypeError, ValueError):
                    pass
            if normalized.get("new_chat") is not None:
                details["new_chat_result"] = _stringify_detail(normalized["new_chat"])
            if normalized.get("ok") is False:
                details["dispatch_ok"] = False
            summary = parse_openbot_events(events_all)
            return events_changed

        def _resolve_terminal() -> tuple[str | None, str | None]:
            if summary.terminal_state is not None:
                return summary.terminal_state, "events"
            mapped = _map_openbot_status(raw_status, state)
            if mapped is not None:
                return mapped, "status"
            return None, None

        def _invoke_cancel() -> None:
            if self._cancel_fn is None or not delivery_id:
                return
            try:
                outcome = _call_injectable(
                    self._cancel_fn,
                    (delivery_id,),
                    {"agent": self.agent, "run_id": run_id_value},
                )
                details["cancel_result"] = _stringify_detail(outcome)
            except Exception as error:  # noqa: BLE001 - best effort
                details["cancel_error"] = f"{type(error).__name__}: {error}"

        def _finish(
            terminal_state: str,
            *,
            reason: str | None = None,
            terminal_verified: bool = True,
            extra_details: Mapping[str, Any] | None = None,
        ) -> OpenBotDeliveryResult:
            now = float(self._clock())
            stalled = max(float(summary.stalled_seconds or 0.0), max_measured_stall)
            telemetry_complete = bool(
                terminal_verified
                and summary.turn_count is not None
                and summary.tool_calls_total is not None
            )
            final_details: dict[str, Any] = dict(details)
            if reason:
                final_details["reason"] = reason
            final_details.update(
                {
                    "delivery_id": delivery_id,
                    "chat_id": chat_id,
                    "turn_id": turn_id,
                    "poll_count": poll_count,
                    "last_status": raw_status,
                    "last_state": state,
                    "raw_status": summary.raw_status or raw_status,
                    "error": last_error,
                    "exit_code": exit_code,
                    "terminal_verified": bool(terminal_verified),
                    "summary_terminal_state": summary.terminal_state,
                    "turn_ids": list(summary.turn_ids),
                    "telemetry_complete": telemetry_complete,
                    "trace_summary": summary.to_dict(),
                }
            )
            if extra_details:
                final_details.update(
                    {str(key): _stringify_detail(value) for key, value in extra_details.items()}
                )
            if delivery_id:
                final_details["delivery_id"] = delivery_id
            return OpenBotDeliveryResult(
                run_id=run_id_value,
                chat_id=chat_id,
                terminal_state=terminal_state,
                interrupted=terminal_state in _INTERRUPTED_TERMINAL_STATES,
                turn_count=summary.turn_count,
                tool_calls_total=summary.tool_calls_total,
                tool_calls_by_name=(
                    dict(summary.tool_calls_by_name)
                    if summary.tool_calls_by_name is not None
                    else None
                ),
                tool_errors=summary.tool_errors,
                telemetry_complete=telemetry_complete,
                stdout=stdout,
                stderr=stderr,
                events=list(events_all),
                wall_clock_s=max(0.0, now - started),
                stalled_seconds=float(stalled),
                details=final_details,
            )

        def _finish_for_terminal(terminal_state: str, source: str | None) -> OpenBotDeliveryResult:
            extra: dict[str, Any] = {"terminal_source": source}
            if summary.details.get("error") and not last_error:
                extra["trace_error"] = summary.details.get("error")
            return _finish(
                terminal_state,
                reason=f"delivery_{terminal_state}",
                terminal_verified=True,
                extra_details=extra,
            )

        def _signature() -> tuple[Any, ...]:
            return _progress_signature(
                events_count=len(events_all),
                raw_status=raw_status,
                state=state,
                turn_id=turn_id,
                chat_id=chat_id,
                turn_count=summary.turn_count,
                tool_calls_total=summary.tool_calls_total,
            )

        # -- Dispatch -------------------------------------------------------
        dispatch_started = float(self._clock())
        dispatch_remaining = max(0.001, deadline - dispatch_started)
        dispatch_kwargs = {
            "agent": self.agent,
            "run_id": run_id_value,
            "new_chat": bool(new_chat),
            "timeout_s": dispatch_remaining,
        }
        if env:
            dispatch_kwargs["env"] = dict(env)
        try:
            if self._dispatch_fn is not None:
                dispatch_result = _call_injectable(
                    self._dispatch_fn, (prompt,), dispatch_kwargs
                )
            else:
                dispatch_result = self._default_dispatch(
                    prompt,
                    agent=self.agent,
                    run_id=run_id_value,
                    new_chat=bool(new_chat),
                    timeout_s=dispatch_remaining,
                )
        except Exception as error:  # noqa: BLE001 - recorded for scoring
            return _finish(
                "setup_error",
                reason="dispatch_exception",
                terminal_verified=True,
                extra_details={"error": f"{type(error).__name__}: {error}"},
            )
        dispatch_norm = _normalize_transport(dispatch_result)
        _apply_transport(dispatch_norm)
        if dispatch_norm.get("exit_code") is not None:
            details["dispatch_exit_code"] = exit_code

        # A dispatch that failed before queueing anything is a setup error,
        # unless it explicitly timed out.
        dispatch_terminal, dispatch_source = _resolve_terminal()
        if dispatch_norm.get("ok") is False and not delivery_id and dispatch_terminal != "timeout":
            return _finish(
                "setup_error",
                reason="dispatch_failed",
                terminal_verified=True,
                extra_details={
                    "dispatch_error": last_error or "OpenBot dispatch failed",
                },
            )
        if dispatch_terminal is not None:
            return _finish_for_terminal(dispatch_terminal, dispatch_source)
        if not delivery_id:
            return _finish(
                "setup_error",
                reason="missing_delivery_id",
                terminal_verified=True,
                extra_details={"dispatch_error": "Dispatch returned no delivery_id"},
            )

        last_signature = _signature()
        last_progress_at = float(self._clock())
        max_measured_stall = 0.0

        # -- Poll loop ------------------------------------------------------
        while True:
            now = float(self._clock())
            elapsed = now - started
            max_measured_stall = max(max_measured_stall, now - last_progress_at)

            terminal_state, terminal_source = _resolve_terminal()
            if terminal_state is not None:
                return _finish_for_terminal(terminal_state, terminal_source)

            if (
                effective_max_turns is not None
                and summary.turn_count is not None
                and summary.turn_count > effective_max_turns
            ):
                _invoke_cancel()
                return _finish(
                    "turn_limit",
                    reason="turn_limit",
                    terminal_verified=True,
                    extra_details={
                        "turn_count": summary.turn_count,
                        "max_turns": effective_max_turns,
                        "stalled_for_s": now - last_progress_at,
                    },
                )

            if elapsed >= effective_timeout:
                _invoke_cancel()
                return _finish(
                    "timeout",
                    reason="timeout",
                    terminal_verified=True,
                    extra_details={
                        "elapsed_s": elapsed,
                        "hard_timeout": True,
                    },
                )

            stalled_for = now - last_progress_at
            if stalled_for > effective_stall:
                _invoke_cancel()
                return _finish(
                    "timeout",
                    reason="stalled",
                    terminal_verified=True,
                    extra_details={
                        "stalled_for_s": stalled_for,
                        "stall_timeout_s": effective_stall,
                        "hard_timeout": False,
                    },
                )

            # Poll one snapshot.
            poll_count += 1
            poll_kwargs = {
                "agent": self.agent,
                "run_id": run_id_value,
            }
            try:
                if self._poll_fn is not None:
                    poll_result = _call_injectable(
                        self._poll_fn, (delivery_id,), poll_kwargs
                    )
                else:
                    poll_result = self._default_poll(
                        delivery_id, agent=self.agent, run_id=run_id_value
                    )
            except Exception as error:  # noqa: BLE001 - recorded for scoring
                return _finish(
                    "setup_error",
                    reason="poll_error",
                    terminal_verified=True,
                    extra_details={"error": f"{type(error).__name__}: {error}"},
                )
            poll_norm = _normalize_transport(poll_result)
            _apply_transport(poll_norm)

            now_after = float(self._clock())
            signature = _signature()
            if signature != last_signature:
                last_signature = signature
                last_progress_at = now_after
            max_measured_stall = max(max_measured_stall, now_after - last_progress_at)

            terminal_state, terminal_source = _resolve_terminal()
            if terminal_state is not None:
                return _finish_for_terminal(terminal_state, terminal_source)

            if (
                effective_max_turns is not None
                and summary.turn_count is not None
                and summary.turn_count > effective_max_turns
            ):
                _invoke_cancel()
                return _finish(
                    "turn_limit",
                    reason="turn_limit",
                    terminal_verified=True,
                    extra_details={
                        "turn_count": summary.turn_count,
                        "max_turns": effective_max_turns,
                        "stalled_for_s": now_after - last_progress_at,
                    },
                )

            if now_after - started >= effective_timeout:
                _invoke_cancel()
                return _finish(
                    "timeout",
                    reason="timeout",
                    terminal_verified=True,
                    extra_details={
                        "elapsed_s": now_after - started,
                        "hard_timeout": True,
                    },
                )
            stalled_for = now_after - last_progress_at
            if stalled_for > effective_stall:
                _invoke_cancel()
                return _finish(
                    "timeout",
                    reason="stalled",
                    terminal_verified=True,
                    extra_details={
                        "stalled_for_s": stalled_for,
                        "stall_timeout_s": effective_stall,
                        "hard_timeout": False,
                    },
                )

            remaining = deadline - now_after
            if remaining <= 0:
                _invoke_cancel()
                return _finish(
                    "timeout",
                    reason="timeout",
                    terminal_verified=True,
                    extra_details={
                        "elapsed_s": now_after - started,
                        "hard_timeout": True,
                    },
                )
            self._sleep(min(effective_poll_interval, remaining))


__all__ = [
    "DEFAULT_STALL_TIMEOUT_S",
    "OPENBOT_APP",
    "OPENBOT_CLI_PATH",
    "OPENBOT_DB_PATH",
    "OPENBOT_SUPPORT",
    "OpenBotDeliveryAdapter",
    "OpenBotDeliveryResult",
    "OpenBotTraceSummary",
    "TERMINAL_STATES",
    "parse_openbot_events",
    "read_openbot_chat_trace",
]
