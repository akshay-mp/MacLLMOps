"""Sandboxed local Pi RPC runtime matching OpenCodeRuntime.session().

Wraps pi_modal.rpc.PiRpcClient with RequestGateway budget enforcement,
strictly isolated PI_CODING_AGENT_DIR (0o700), PI_OFFLINE=1, and macOS
sandbox-exec write containment limited to the session directory and
exact worker-owned paths.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import time
from typing import Any
import uuid

from .runtime import (
    RequestGateway,
    RuntimeErrorBase,
    _effective_output_cap,
    _owned_paths,
    _prepare_owned_paths,
    _role_prompt,
    _tree_hashes,
)
from .security import ensure_private_dir


def _sandboxed_pi_command(
    command: list[str],
    session_dir: Path,
    capsule: Path,
    owned: list[str],
    *,
    writable: bool,
) -> list[str]:
    sandbox_exec = shutil.which("sandbox-exec")
    if sandbox_exec is None:
        raise RuntimeErrorBase("Pi local sessions require macOS sandbox-exec write containment")

    def quoted(path: Path) -> str:
        value = str(path.resolve())
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'

    rules = [
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",
        f"(allow file-write* (subpath {quoted(session_dir)}))",
    ]
    if writable:
        for item in owned:
            path = capsule / item
            if path.is_dir():
                rules.append(f"(allow file-write* (subpath {quoted(path)}))")
            else:
                rules.append(f"(allow file-write* (literal {quoted(path)}))")
    return [sandbox_exec, "-p", "\n".join(rules), *command]


class PiLocalRuntime:
    """Run fresh isolated Pi JSONL RPC sessions against one shared local model."""

    def __init__(
        self,
        model_profile: dict[str, Any],
        calibrated: dict[str, Any],
        state_dir: Path,
        *,
        pi_executable: str | None = None,
        client_factory: Any = None,
    ) -> None:
        self.profile = model_profile
        self.calibrated = calibrated
        self.state_dir = Path(state_dir)
        self.pi_executable = pi_executable or shutil.which("pi") or str(Path.home() / ".local/bin/pi")
        self._client_factory = client_factory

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
        del skills, title
        if role not in {"planner", "worker", "critic", "coach"}:
            raise ValueError(f"Unknown session role: {role}")
        capsule = Path(capsule).resolve(strict=True)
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
        session_dir = ensure_private_dir(self.state_dir / f"pi-{session_id}")
        agent_dir = ensure_private_dir(session_dir / "agent")

        allowed_tools = {"read", "edit", "write", "grep", "find", "ls"} if role == "worker" else set()
        gateway = RequestGateway(
            self.profile["base_url"],
            self.profile,
            self.calibrated,
            allowed_tools=allowed_tools,
        )
        gateway_url = gateway.start()
        model_name = str(self.profile.get("served_model") or self.profile.get("model") or "local-model")
        context = int(self.profile["context_limit"])
        output = _effective_output_cap(self.profile, self.calibrated)
        input_budget = int(
            self.calibrated.get(
                "input_budget_tokens",
                max(0, context - output - int(self.calibrated.get("framing_reserve_tokens", 512))),
            )
        )
        session_prompt = _role_prompt(
            role,
            (
                f"{prompt}\n\n"
                f"Model limits for this request: estimated input at most {input_budget} tokens; "
                f"output at most {output} tokens; total context {context} tokens. "
                "The local gateway enforces these limits. Request only the declared task."
            ),
        )

        started = time.monotonic()
        text_parts: list[str] = []
        tool_calls = 0
        tool_errors = 0
        timed_out = False
        exit_code = 0
        status_reason: str | None = None

        try:
            from pi_modal.rpc import PiRpcClient, PiRpcTimeout

            factory = self._client_factory or PiRpcClient
            executable: str | list[str]
            if self._client_factory is not None:
                executable = self.pi_executable
            else:
                executable = _sandboxed_pi_command(
                    [self.pi_executable],
                    session_dir,
                    capsule,
                    owned,
                    writable=(role == "worker"),
                )

            with factory(
                workspace=capsule,
                model=model_name,
                base_url=gateway_url,
                api_key="local-only",
                agent_dir=agent_dir,
                timeout_seconds=timeout_seconds,
                executable=executable,
            ) as client:
                client.prompt_and_wait(session_prompt)
                for event in client.events:
                    etype = event.get("type")
                    if etype == "tool_execution_start":
                        tool_calls += 1
                    elif etype == "tool_execution_end" and event.get("isError"):
                        tool_errors += 1
                    elif etype == "message_update":
                        update = event.get("assistantMessageEvent") or {}
                        if update.get("type") == "text_delta" and isinstance(update.get("delta"), str):
                            text_parts.append(update["delta"])
        except Exception as exc:  # noqa: BLE001
            exit_code = 1
            if exc.__class__.__name__ in {"PiRpcTimeout", "PiRpcActorBudgetExhausted", "TimeoutError"}:
                timed_out = True
            status_reason = str(exc)[:400]
        finally:
            gateway.close()

        after = _tree_hashes(capsule)
        changed = sorted(
            path for path in before.keys() | after.keys() if before.get(path) != after.get(path)
        )
        unowned = sorted(
            path
            for path in changed
            if not any(path == item or path.startswith(item.rstrip("/") + "/") for item in owned)
        )
        completed_rows = [row for row in gateway.records if row.get("status") == "completed"]
        in_vals = [row.get("reported_input_tokens") for row in completed_rows]
        out_vals = [row.get("reported_output_tokens") for row in completed_rows]
        if completed_rows and all(v is not None for v in in_vals + out_vals):
            usage = {
                "input_tokens": sum(in_vals),
                "output_tokens": sum(out_vals),
                "source": "local gateway upstream usage",
            }
        else:
            usage = {"input_tokens": None, "output_tokens": None, "source": "unavailable"}

        if unowned:
            status = "failed"
            status_reason = "Pi changed paths outside the worker ownership grant"
        elif exit_code == 0 and not timed_out:
            status = "completed"
        else:
            status = "failed"

        final_text = "".join(text_parts)
        return {
            "session_id": session_id,
            "backend": "pi",
            "role": role,
            "step_limit": step_limit,
            "model": model_name,
            "model_id": model_name,
            "gateway_url": gateway_url,
            "input_budget_tokens": input_budget,
            "output_cap_tokens": output,
            "context_limit_tokens": context,
            "owned_paths": owned,
            "before_hashes": before,
            "after_hashes": after,
            "changed_paths": changed,
            "unowned_changed_paths": unowned,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "status": status,
            "status_reason": status_reason,
            "text": final_text,
            "model_requests_observed": len(gateway.records),
            "model_calls": sum(row.get("status") in {"completed", "upstream_error"} for row in gateway.records),
            "tool_calls": tool_calls,
            "tool_errors": tool_errors,
            "requests": list(gateway.records),
            "event_metrics": {
                "tool_calls": tool_calls,
                "tool_errors": tool_errors,
                "reported_input_tokens": usage["input_tokens"],
                "reported_output_tokens": usage["output_tokens"],
                "text": final_text,
                "request_count_source": "local gateway upstream requests",
            },
            "usage": usage,
            "elapsed_seconds": time.monotonic() - started,
            "agent_seconds": time.monotonic() - started,
        }
