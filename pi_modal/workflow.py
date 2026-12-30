"""Controller-side task, public feedback, and independent verification flow."""

from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from .rpc import (PiRpcActorBudgetExhausted, PiRpcClient, PiRpcError,
                  PiRpcProviderError, PiRpcTimeout)


CheckRunner = Callable[..., Mapping[str, Any]]
Coach = Callable[[Mapping[str, object]], str | None]
MAX_COACH_CHARS = 1200
MAX_PUBLIC_FEEDBACK_CHARS = 2400
MAX_EXCERPT_CHARS = 3000


class EpisodeError(RuntimeError):
    """Invalid task or unavailable trusted checking boundary."""


def _check_argv(value: Any, name: str) -> list[str]:
    if not isinstance(value, (list, tuple)) or not value or any(
        not isinstance(arg, str) or not arg or "\x00" in arg for arg in value
    ):
        raise EpisodeError(f"{name} must be a nonempty argv list of strings")
    return list(value)


def _validate_task(task: Mapping[str, Any]) -> tuple[str, str, list[str], list[str], list[str]]:
    if not isinstance(task, Mapping):
        raise EpisodeError("task must be a mapping")
    task_id = task.get("task_id")
    prompt = task.get("prompt")
    if not isinstance(task_id, (str, int)) or not str(task_id).strip():
        raise EpisodeError("task.task_id must be a nonempty string or integer")
    if not isinstance(prompt, str) or not prompt.strip():
        raise EpisodeError("task.prompt must be nonempty text")
    owned = task.get("owned_paths")
    if not isinstance(owned, (list, tuple)) or not owned:
        raise EpisodeError("task.owned_paths must be a nonempty list")
    owned_paths = []
    for item in owned:
        if not isinstance(item, str):
            raise EpisodeError("owned_paths entries must be strings")
        pure = PurePosixPath(item.replace("\\", "/"))
        if pure.is_absolute() or not pure.parts or any(part in {"", ".", ".."} for part in pure.parts):
            raise EpisodeError(f"Unsafe owned path: {item!r}")
        owned_paths.append(pure.as_posix())
    if "source_scope" in task:
        scope = task["source_scope"]
        if not isinstance(scope, Mapping) or set(scope) != {"include", "exclude", "max_files"}:
            raise EpisodeError("source_scope must contain include, exclude, and max_files")
        includes, excludes = scope["include"], scope["exclude"]
        if (not isinstance(includes, (list, tuple)) or not includes
                or not isinstance(excludes, (list, tuple)) or not excludes
                or list(includes) != owned_paths):
            raise EpisodeError("source_scope patterns must exactly match nonempty owned_paths and exclusions")
        if isinstance(scope["max_files"], bool) or not isinstance(scope["max_files"], int) \
                or not 1 <= scope["max_files"] <= 10_000:
            raise EpisodeError("source_scope.max_files must be between 1 and 10000")
        for pattern in [*includes, *excludes]:
            pure = PurePosixPath(str(pattern).replace("\\", "/"))
            if (not isinstance(pattern, str) or pure.is_absolute() or not pure.parts
                    or any(part in {"", ".", ".."} for part in pure.parts)):
                raise EpisodeError("source_scope contains an unsafe relative glob")
    return (str(task_id), prompt, owned_paths,
            _check_argv(task.get("public_check"), "public_check"),
            _check_argv(task.get("verifier"), "verifier"))


def _normalized_check(result: Mapping[str, Any], stage: str) -> dict[str, Any]:
    if not isinstance(result, Mapping):
        raise EpisodeError(f"{stage} check runner returned a non-mapping result")
    # A strict boolean is intentional: strings like "false" and truthy process
    # claims never count as a pass.
    passed = (result.get("passed") is True
              and result.get("execution_error") is not True
              and result.get("timed_out") is not True)
    return {
        "passed": passed,
        "exit_code": result.get("exit_code") if isinstance(result.get("exit_code"), int) else None,
        "stdout": str(result.get("stdout", ""))[-12000:],
        "stderr": str(result.get("stderr", ""))[-12000:],
        "execution_error": result.get("execution_error") is True,
        "timed_out": result.get("timed_out") is True,
        "evidence": _json_safe(result.get("evidence", {})),
    }


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


def _run_check(runner: CheckRunner, argv: Sequence[str], workspace: Path,
               remaining: float, stage: str) -> dict[str, Any]:
    try:
        # The trusted controller owns the runner and receives the exact argv and
        # workspace; verifier facts are never forwarded to the worker or coach.
        result = runner(list(argv), cwd=workspace, timeout_seconds=max(0.01, remaining))
        return _normalized_check(result, stage)
    except BaseException as error:
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
        return {
            "passed": False, "exit_code": None, "stdout": "",
            "stderr": f"{type(error).__name__}: {str(error)[:1000]}",
            "execution_error": True, "timed_out": isinstance(error, TimeoutError),
            "evidence": {"runner_error": True},
        }


def _frozen_check(argv: Sequence[str], *, stage: str, workspace: Path,
                  check_work: Path, timeout_seconds: float,
                  task: Mapping[str, Any]) -> dict[str, Any]:
    """Run controller-owned argv against the frozen sandbox checker."""
    from harness.check_runner import run_frozen_check

    spec: dict[str, Any] = {"argv": list(argv), "timeout_seconds": max(0.01, timeout_seconds)}
    if stage == "verifier" and task.get("verifier_path") is not None:
        verifier_path = Path(str(task["verifier_path"])).resolve(strict=True)
        checkout = Path(__file__).resolve().parents[1]
        if verifier_path.is_relative_to(workspace.resolve()) or verifier_path.is_relative_to(checkout):
            raise EpisodeError("verifier_path must be outside the agent workspace and harness checkout")
        expected = task.get("verifier_sha256")
        if not isinstance(expected, str) or len(expected) != 64:
            raise EpisodeError("verifier_sha256 must be supplied with verifier_path")
        source_bytes = verifier_path.read_bytes()
        observed = hashlib.sha256(source_bytes).hexdigest()
        if observed.lower() != expected.lower():
            raise EpisodeError("verifier SHA-256 does not match the trusted manifest")
        basename = verifier_path.name
        marker = "{check_dir}/" + basename
        has_script_reference = any(item in {"{verifier}", marker} for item in spec["argv"])
        replaced = [marker if item == "{verifier}" else item for item in spec["argv"]]
        if not has_script_reference:
            replaced.append(marker)
        spec["argv"] = replaced
        spec["files"] = {basename: source_bytes.decode("utf-8")}
    return run_frozen_check(spec, workspace, check_work)


def _owned_file_context(workspace: Path, owned_paths: Sequence[str]) -> list[dict[str, str]]:
    excerpts: list[dict[str, str]] = []
    root = workspace.resolve()
    for relative in owned_paths:
        source = root / relative
        if source.is_symlink():
            continue
        path = source.resolve(strict=False)
        if not path.is_relative_to(root) or not path.is_file() or any(char in relative for char in "*?[]"):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        excerpts.append({"path": relative, "content": text[:MAX_EXCERPT_CHARS]})
    return excerpts


def _public_feedback(check: Mapping[str, Any]) -> dict[str, object]:
    feedback = {
        "passed": check.get("passed") is True,
        "exit_code": check.get("exit_code"),
        "timed_out": check.get("timed_out") is True,
        "execution_error": check.get("execution_error") is True,
        "stdout": str(check.get("stdout", ""))[-800:],
        "stderr": str(check.get("stderr", ""))[-800:],
    }
    return feedback


def _task_prompt(prompt: str, owned_paths: Sequence[str]) -> str:
    source_label = "source patterns" if any(any(char in path for char in "*?[]") for path in owned_paths) else "owned paths"
    return (
        "You are the isolated Pi coding worker. Complete the task in the current workspace. "
        "Only edit these " + source_label + ": " + ", ".join(owned_paths) + ".\n\n" + prompt +
        "\n\nDo not claim a check passed unless the controller reports its result."
    )


def _retry_prompt(advice: str) -> str:
    return (
        "A public check failed. Make one focused repair using the public failure evidence below. "
        "The advisory is optional guidance. Do not claim validation based on this message.\n\n" + advice
    )


def run_episode(
    *,
    task: Mapping[str, Any],
    workspace: Path,
    model: str,
    base_url: str,
    coach: Coach | None = None,
    api_key: str | None = None,
    timeout_seconds: float = 300,
    check_runner: CheckRunner | None = None,
    pi_executable: str | Sequence[str] = "pi",
    agent_root: Path | None = None,
    process_factory: Any = None,
) -> dict[str, Any]:
    """Run first edit, public check, optional one coached edit, final verifier.

    `check_runner` is an explicit trusted controller boundary. Without it the
    call fails closed; the coding worker never executes the grader itself.
    """
    started = time.monotonic()
    task_id = str(task.get("task_id", "unknown")) if isinstance(task, Mapping) else "unknown"
    result: dict[str, Any] = {
        "task_id": task_id, "first_pass": False, "verified": False,
        "coach_used": False, "generated_tokens": None, "wall_seconds": 0.0,
        "status": "failed", "error": None, "error_kind": None,
        "public_checks": [], "public_check": None,
        "final_check": None, "provider_overlap_seconds": None,
        "provider_intervals_seconds": [], "provider_request_intervals": [], "events": [],
        "time_to_first_tool_call_seconds": None, "post_tool_wait_seconds": [],
        "tool_timing_basis": "controller_monotonic_pi_event_receive",
    }
    try:
        task_id, prompt, owned_paths, public_argv, verifier_argv = _validate_task(task)
        result["task_id"] = task_id
        root = Path(workspace).resolve(strict=True)
        if not root.is_dir():
            raise EpisodeError("workspace must be an existing directory")
        if not isinstance(model, str) or not model.strip() or not isinstance(base_url, str) or not base_url.strip():
            raise EpisodeError("model and base_url must be nonempty strings")
        if timeout_seconds <= 0:
            raise EpisodeError("timeout_seconds must be positive")
        if check_runner is None and shutil.which("sandbox-exec") is None:
            raise EpisodeError("Trusted frozen checks are unavailable: sandbox-exec is missing")
        if agent_root is not None and not Path(agent_root).is_dir():
            raise EpisodeError("agent_root must be an existing directory")
    except (EpisodeError, OSError, TypeError, ValueError) as error:
        result.update({"error": str(error), "error_kind": "configuration_error", "status": "failed"})
        result["wall_seconds"] = round(time.monotonic() - started, 4)
        return result

    deadline = started + float(timeout_seconds)
    temp_context = tempfile.TemporaryDirectory(prefix="pi-episode-", dir=str(agent_root) if agent_root else None)
    client: PiRpcClient | None = None
    try:
        check_work = Path(temp_context.name) / "check-work"
        check_work.mkdir(mode=0o700)
        def run_check(argv: Sequence[str], stage: str) -> dict[str, Any]:
            remaining = max(0.01, deadline - time.monotonic())
            if check_runner is not None:
                return _run_check(check_runner, argv, root, remaining, stage)
            try:
                observed = _frozen_check(argv, stage=stage, workspace=root,
                                         check_work=check_work, timeout_seconds=remaining, task=task)
                return _normalized_check(observed, stage)
            except BaseException as error:
                if isinstance(error, (KeyboardInterrupt, SystemExit)):
                    raise
                return {"passed": False, "exit_code": None, "stdout": "",
                        "stderr": f"{type(error).__name__}: {str(error)[:1000]}",
                        "execution_error": True, "timed_out": isinstance(error, TimeoutError),
                        "evidence": {"runner_error": True, "runner": "frozen_check"}}
        root_agent = Path(temp_context.name) / "agent"
        options = {
            "workspace": root, "model": model, "base_url": base_url,
            "api_key": api_key, "agent_dir": root_agent,
            "timeout_seconds": max(0.01, deadline - time.monotonic()),
            "executable": pi_executable,
        }
        if process_factory is not None:
            options["process_factory"] = process_factory
        client = PiRpcClient(**options)
        first_turn = client.prompt_and_wait(_task_prompt(prompt, owned_paths))
        result["first_turn_settled"] = first_turn["settled"]
        public = run_check(public_argv, "public")
        result["first_pass"] = public["passed"]
        result["public_checks"].append(public)
        result["public_check"] = public
        if public["execution_error"] or public["timed_out"]:
            result.update({"status": "infrastructure_error", "error_kind": "public_check_error",
                           "error": "Public check could not complete reliably; candidate quality is unmeasured"})
            return result

        if not public["passed"] and coach is not None and time.monotonic() < deadline:
            coach_evidence: dict[str, object] = {
                "task": {"task_id": task_id, "prompt": prompt[:MAX_PUBLIC_FEEDBACK_CHARS],
                         "owned_paths": list(owned_paths)},
                "changed_files": _owned_file_context(root, owned_paths),
                "public_feedback": _public_feedback(public),
            }
            try:
                advice = coach(coach_evidence)
                if isinstance(advice, str):
                    advice = advice.strip()[:MAX_COACH_CHARS].strip()
                else:
                    advice = ""
            except BaseException as error:
                if isinstance(error, (KeyboardInterrupt, SystemExit)):
                    raise
                advice = ""
                result["coach_error_kind"] = type(error).__name__
            if not advice:
                result.update({"status": "infrastructure_error", "error_kind": "coach_unavailable",
                               "error": "Required advisory coach returned no usable hint"})
                return result
            if time.monotonic() >= deadline:
                result.update({"status": "infrastructure_error", "error_kind": "coach_timeout",
                               "error": "Advisory coach exceeded the episode deadline"})
                return result
            client.prompt_and_wait(_retry_prompt(advice))
            result["coach_used"] = True
            public = run_check(public_argv, "public")
            result["public_checks"].append(public)
            result["public_check"] = public
            if public["execution_error"] or public["timed_out"]:
                result.update({"status": "infrastructure_error", "error_kind": "public_check_error",
                               "error": "Public check could not complete reliably; candidate quality is unmeasured"})
                return result

        if time.monotonic() >= deadline:
            result.update({"status": "budget_exhausted", "error_kind": None,
                           "error": "Episode deadline reached before independent verification"})
            return result
        final = run_check(verifier_argv, "verifier")
        result["final_check"] = final
        result["verified"] = final["passed"] and not final["execution_error"] and not final["timed_out"]
        if result["verified"]:
            result["status"] = "verified"
        elif final["execution_error"] or final["timed_out"]:
            result.update({"status": "failed", "error_kind": "verifier_error",
                           "error": "Independent verifier could not complete reliably"})
        else:
            result.update({"status": "rejected", "error_kind": "verification_failed",
                           "error": "Independent verifier rejected the candidate"})
    except PiRpcActorBudgetExhausted as error:
        if client is not None:
            client.abort()
        result.update({"status": "budget_exhausted", "error_kind": None, "error": str(error)})
    except PiRpcTimeout:
        if client is not None:
            client.abort()
        result.update({"status": "infrastructure_error", "error_kind": "rpc_timeout",
                       "error": "Pi RPC deadline expired without enough evidence to classify actor budget exhaustion"})
    except PiRpcProviderError:
        result.update({"status": "infrastructure_error", "error_kind": "provider_error",
                       "error": "Pi reported an assistant/provider failure; candidate quality is unmeasured"})
    except PiRpcError:
        result.update({"status": "infrastructure_error", "error_kind": "rpc_error",
                       "error": "Pi RPC failed before the coding episode completed"})
    except OSError:
        result.update({"status": "infrastructure_error", "error_kind": "pi_process_error",
                       "error": "Pi process could not start or continue"})
    except (EpisodeError, ValueError, TypeError) as error:
        result.update({"status": "failed", "error_kind": "worker_error", "error": f"{type(error).__name__}: {str(error)[:1200]}"})
    except BaseException:
        if client is not None:
            client.abort()
        raise
    finally:
        if client is not None:
            result["events"] = _json_safe(client.events)
            metrics = client.generation_metrics
            result["generated_tokens"] = metrics["generated_tokens"]
            result["provider_overlap_seconds"] = metrics["provider_overlap_seconds"]
            result["provider_intervals_seconds"] = metrics["provider_intervals_seconds"]
            result["provider_request_intervals"] = metrics["provider_request_intervals"]
            result["time_to_first_tool_call_seconds"] = metrics["time_to_first_tool_call_seconds"]
            result["post_tool_wait_seconds"] = metrics["post_tool_wait_seconds"]
            result["tool_timing_basis"] = metrics["tool_timing_basis"]
            try:
                client.close(force=result["status"] == "timed_out")
            except BaseException as error:
                result["cleanup_error"] = f"{type(error).__name__}: {str(error)[:300]}"
        temp_context.cleanup()
        result["wall_seconds"] = round(time.monotonic() - started, 4)
        if "owned_paths" in locals() and "root" in locals():
            artifacts: dict[str, str | None] = {}
            remaining_bytes = 64000
            for relative in owned_paths:
                target = (root / relative).resolve(strict=False)
                if not target.is_relative_to(root) or target.is_symlink():
                    continue
                if not target.is_file():
                    artifacts[relative] = None
                    continue
                try:
                    content = target.read_bytes()
                except OSError:
                    continue
                clipped = content[:remaining_bytes]
                artifacts[relative] = clipped.decode("utf-8", errors="replace")
                remaining_bytes -= len(clipped)
                if remaining_bytes <= 0:
                    break
            result["owned_files"] = artifacts
    return result

