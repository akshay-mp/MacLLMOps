"""Native OpenEnv capture sessions that run real Pi in isolated Modal sandboxes.

The OpenEnv capture server is the source of token IDs, processed logprobs and
masks. Pi's model API key is the per-session capture ID; the server admin key
and vLLM credentials never enter the actor sandbox.
"""

from __future__ import annotations

import json
import hashlib
import os
import re
import shutil
import secrets
import subprocess
import time
import uuid
from pathlib import Path
import urllib.error
import urllib.request
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, Mapping
from urllib.parse import urlparse

from .training import TrainingPreflightError, validate_training_trace

try:  # Keep CPU-only planning importable without the training environment.
    from openenv.core.harness import ResourceSessionFactory, TrainableSession
except ImportError:  # pragma: no cover - only used by CPU-only tooling
    class ResourceSessionFactory:  # type: ignore[no-redef]
        pass

    class TrainableSession:  # type: ignore[no-redef]
        pass


PI_VERSION = "1.6.0"
OPENENV_COMMIT = "20d780889bd391cf9810b67912389f4d2228dfd6"


def verify_pi_cli(*, env: Mapping[str, str] | None = None) -> None:
    """Require the pinned Pi actor plus its Node and Git runtime before GPU allocation."""
    environment = os.environ if env is None else env
    search_path = environment.get("PATH")
    commands = {name: shutil.which(name, path=search_path) for name in ("node", "git", "pi")}
    missing = [name for name, path in commands.items() if path is None]
    if missing:
        raise TrainingPreflightError("Pi actor runtime is missing commands: " + ", ".join(missing))

    def output(argv: list[str]) -> str:
        try:
            result = subprocess.run(
                argv, check=True, capture_output=True, text=True, timeout=15,
                env=dict(environment),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise TrainingPreflightError(f"Pi actor runtime check failed for {argv[0]}") from exc
        return (result.stdout + "\n" + result.stderr).strip()

    node_version = re.search(r"(?<!\d)v?(\d+)\.(\d+)\.(\d+)", output([commands["node"], "--version"]))
    if node_version is None or tuple(map(int, node_version.groups())) < (22, 19, 0):
        raise TrainingPreflightError("Pi 1.6.0 requires Node.js >=22.19.0")
    git_version = output([commands["git"], "--version"])
    if re.search(r"\bgit version \d+\.\d+", git_version) is None:
        raise TrainingPreflightError("Pi actor requires a working Git executable")
    pi_version = output([commands["pi"], "--version"])
    if re.search(rf"(?<![\d.]){re.escape(PI_VERSION)}(?![\d.])", pi_version) is None:
        raise TrainingPreflightError(f"expected Pi CLI {PI_VERSION}; observed an unexpected version")


def _request_json(url: str, *, method: str = "GET", payload: Mapping[str, Any] | None = None,
                  token: str, timeout: float = 120) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        raise TrainingPreflightError(f"OpenEnv capture request failed ({method} {urlparse(url).path})") from exc
    if not isinstance(data, dict):
        raise TrainingPreflightError("OpenEnv capture server returned a non-object response")
    if "error" in data:
        raise TrainingPreflightError("OpenEnv capture server rejected the session request")
    return data


def binary_outcome_reward(outcome: Any) -> float | None:
    """Return only a binary trusted verifier reward; retain unscorable as None."""
    value = outcome.get("env_reward") if isinstance(outcome, Mapping) else getattr(outcome, "env_reward", None)
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise TrainingPreflightError("verifier reward is not numeric") from exc
    if numeric not in (0.0, 1.0):
        raise TrainingPreflightError(f"expected binary verifier correctness, received {numeric}")
    return numeric


def validate_guidance_metadata(task: Mapping[str, Any]) -> None:
    """Ensure Sol's hint is public context and only Pi completions are targets."""
    required = {
        "actor", "sol_guidance_visibility", "sol_guidance_loss_mask", "hints_per_episode",
    }
    missing = required - set(task)
    if missing:
        raise TrainingPreflightError("task guidance metadata missing: " + ", ".join(sorted(missing)))
    if task.get("actor") != "pi":
        raise TrainingPreflightError("the policy target must be the Pi actor")
    if task.get("sol_guidance_visibility") != "public":
        raise TrainingPreflightError("Sol guidance must be public to the Pi actor")
    if task.get("sol_guidance_loss_mask") is not False:
        raise TrainingPreflightError("Sol-authored guidance must never be a training target")
    if task.get("hints_per_episode") != 1:
        raise TrainingPreflightError("the qualification set permits at most one public coach hint per task")
    if task.get("coach_triggered") not in (None, True, False):
        raise TrainingPreflightError("coach_triggered must be a runtime fact or null before execution")
    recorded_turns = task.get("pi_generated_turns_when_coach_triggered")
    if recorded_turns not in (None, 2):
        raise TrainingPreflightError("coached rollouts allow exactly two outer Pi prompts")


def _trace_entries(payload: dict[str, Any]) -> list[dict[str, Any]]:
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise TrainingPreflightError("capture server returned no trainable trace entries")
    if any(not isinstance(item, dict) for item in entries):
        raise TrainingPreflightError("capture trace entries must be JSON objects")
    return entries


@dataclass(eq=False)
class PiCaptureSession(TrainableSession):
    """TRL's loop-owning session; one Pi process and capture ID per rollout."""

    task: Mapping[str, Any]
    workspace: str
    model: str
    capture_base_url: str
    capture_session_id: str
    admin_token: str
    runner: Any
    coach: Callable[[Mapping[str, object]], str | None] | None
    provenance_db: str
    provenance_id: str
    group_id: str | None
    episode_id: str
    model_version: int
    timeout_seconds: float = 300.0
    result: Mapping[str, Any] | None = None
    _trace: Any = None
    _provenance_scored: bool = False

    def wait_for_completion(self) -> int:
        if self.result is not None:
            if self.result.get("status") not in {
                "verified", "rejected", "failed", "timed_out", "infrastructure_error", "budget_exhausted",
            }:
                raise TrainingPreflightError("Pi Modal episode returned an invalid terminal status")
            return 1 if self.result.get("status") in {"timed_out", "infrastructure_error", "budget_exhausted"} else 0
        from pathlib import Path

        base = self.capture_base_url.rstrip("/")
        actor_task = {k: v for k, v in self.task.items() if k not in {
            "private_verifier", "expected", "hidden_tests", "solution", "reference_patch",
        }}
        # A task may fail its first public check at runtime even though the
        # frozen task manifest cannot truthfully predict that fact.
        coach = self.coach
        self.result = self.runner.run_training_episode(
            task=actor_task,
            workspace=Path(self.workspace),
            model=self.model,
            capture_base_url=base,
            capture_session_id=self.capture_session_id,
            coach=coach,
            timeout_seconds=self.timeout_seconds,
        )
        if self.result.get("status") not in {
            "verified", "rejected", "failed", "timed_out", "infrastructure_error", "budget_exhausted",
        }:
            raise TrainingPreflightError("Pi Modal episode returned an invalid terminal status")
        return 0 if self.result.get("status") in {"verified", "rejected"} else 1

    def fetch_training_trace(self) -> Any:
        if self.result is None:
            raise TrainingPreflightError("wait_for_completion must finish before fetching a Pi trace")
        payload = _request_json(
            f"{self.capture_base_url.rstrip('/')}/sessions/{self.capture_session_id}/trace_entries",
            token=self.admin_token,
        )
        if payload.get("session_id") != self.capture_session_id:
            raise TrainingPreflightError("capture response session ID mismatch")
        try:
            from openenv.core.harness import TrainingTrace

            trace = TrainingTrace.from_entries(_trace_entries(payload))
        except (ImportError, AttributeError, TypeError, ValueError, KeyError) as exc:
            raise TrainingPreflightError("pinned OpenEnv could not construct a validated TrainingTrace") from exc
        validate_training_trace(trace, expected_group_size=4)
        # The manifest promises exactly two outer Pi prompts after a coach hint.
        # Captured rows count actual model requests (including tool follow-ups), so
        # rely on the Modal controller's outer-turn receipt for that assertion.
        if self.result.get("first_pi_prompt_settled") is not True:
            raise TrainingPreflightError("training episode lacks a settled first Pi prompt")
        expected_prompts = 2 if self.result.get("coach_used") is True else 1
        if self.result.get("pi_prompt_count") != expected_prompts:
            raise TrainingPreflightError("Pi outer prompt count differs from the observed coaching lifecycle")
        if len(trace.turns) < expected_prompts:
            raise TrainingPreflightError("capture trace has fewer sampled model calls than settled Pi outer prompts")
        if self.result.get("coach_used") is True:
            checks = self.result.get("public_check_outcomes", [])
            if len(checks) < 2:
                raise TrainingPreflightError("coach guidance requires a failed public check and final recheck")
        self._trace = trace
        return trace

    def verify(self, completion: Any) -> Any:
        if self.result is None:
            raise TrainingPreflightError("Pi task has not completed; cannot verify reward")
        if self.result.get("status") not in {"verified", "rejected"}:
            reward = None
        else:
            passed = self.result.get("verifier_outcome", {}).get("passed") is True
            reward = 1.0 if passed else 0.0
        from .training import _record_episode_score

        _record_episode_score(
            self.provenance_db, provenance_id=self.provenance_id,
            reward=reward, status=str(self.result.get("status", "unknown")),
        )
        self._provenance_scored = True
        return SimpleNamespace(env_reward=reward)

    def close(self) -> None:
        if not self._provenance_scored:
            from .training import _record_episode_score

            _record_episode_score(
                self.provenance_db, provenance_id=self.provenance_id,
                reward=None,
                status=str(self.result.get("status", "closed_without_score")) if self.result else "closed_without_score",
            )
            self._provenance_scored = True
        try:
            _request_json(
                f"{self.capture_base_url.rstrip('/')}/sessions/{self.capture_session_id}",
                method="DELETE", token=self.admin_token, timeout=10,
            )
        except TrainingPreflightError:
            pass
        close = getattr(self.runner, "close", None)
        if close is not None:
            close()


class PiCaptureSessionFactory(ResourceSessionFactory):
    """Mutable TRL factory that binds every rollout to the just-synced adapter."""

    def __init__(self, *, worker_app_name: str, capture_base_url: str, admin_token: str,
                 model: str, coach_queue_id: str, provenance_db: str,
                 timeout_seconds: float = 300.0, sampling: Mapping[str, Any] | None = None,
                 endpoint_domains: tuple[str, ...] | None = None,
                 task_map: Mapping[str, Mapping[str, Any]] | None = None,
                 allow_real_repo_workspaces: bool = False,
                 real_repo_environment: str | None = None) -> None:
        self.worker_app_name = worker_app_name
        if (not isinstance(worker_app_name, str)
                or re.fullmatch(r"pi-adapter-training-workers-[a-z0-9-]{8,32}", worker_app_name) is None):
            raise TrainingPreflightError("Modal actor factory requires its dedicated named worker App")
        self.capture_base_url = capture_base_url.rstrip("/")
        self.admin_token = admin_token
        self.model = model
        self.coach_queue_id = coach_queue_id
        self.provenance_db = provenance_db
        self.timeout_seconds = float(timeout_seconds)
        self.sampling = dict(sampling or {})
        self.task_map = dict(task_map or {})
        self.allow_real_repo_workspaces = allow_real_repo_workspaces is True
        self.real_repo_environment = real_repo_environment
        if self.allow_real_repo_workspaces and (
            not isinstance(real_repo_environment, str) or not Path(real_repo_environment).is_absolute()
        ):
            raise TrainingPreflightError("real-repository capture requires a preflighted absolute environment bundle path")
        parsed = urlparse(self.capture_base_url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
                or not parsed.hostname.endswith(".modal.host")):
            raise TrainingPreflightError("forwarded OpenEnv capture URL must be an HTTPS Modal .modal.host URL")
        if endpoint_domains is not None and tuple(endpoint_domains) != (parsed.hostname,):
            raise TrainingPreflightError("actor egress allowlist must contain only the capture host")
        self.endpoint_domains = (parsed.hostname.lower().rstrip("."),)

    def _modal_actor_runtime(self) -> tuple[Any, Any, Any]:
        """Hydrate Modal handles inside the spawned rollout worker process."""
        try:
            import modal
            from .modal_worker import pi_worker_image

            app = modal.App.lookup(self.worker_app_name)
            if self.allow_real_repo_workspaces:
                image = pi_worker_image(modal, real_repo_environment=self.real_repo_environment)
            else:
                image = pi_worker_image(modal)
            from .cloud_coach import QueuedCodexCoach

            return app, image, QueuedCodexCoach(self.coach_queue_id)
        except Exception as exc:
            raise TrainingPreflightError("could not hydrate the isolated Pi worker, app, or coach queue") from exc

    def create(self, task: Mapping[str, Any], seed: int | None = None, episode_id: str | None = None) -> PiCaptureSession:
        # TRL updates this field as policy versions are synchronized. Read it
        # once so task validation, registration, and the Pi actor all share one
        # immutable version even while other rollout threads sync.
        model = self.model
        if isinstance(task, str):
            matches = [record for record in self.task_map.values() if record.get("prompt") == task]
            if len(matches) != 1:
                raise TrainingPreflightError("TRL prompt text does not uniquely match a frozen task row")
            qualified = matches[0]
            task_id = qualified.get("task_id")
            task = {"task_id": task_id, "prompt": task}
        elif isinstance(task, Mapping):
            task_id = task.get("task_id")
            qualified = self.task_map.get(str(task_id))
        else:
            raise TrainingPreflightError("dataset prompt must be a qualified task mapping or frozen prompt string")
        if qualified is None:
            raise TrainingPreflightError("dataset task ID is missing from the frozen execution manifest")
        task = {**qualified, **dict(task)}
        validate_guidance_metadata(task)
        required = {"task_id", "prompt", "workspace", "owned_paths", "public_check", "verifier"}
        if not required.issubset(task):
            raise TrainingPreflightError("qualified task row is missing execution data: " + ", ".join(sorted(required-set(task))))
        if not model:
            raise TrainingPreflightError("vLLM must publish a current versioned adapter alias before rollout")
        model_match = re.fullmatch(r"trl-policy-v([1-9][0-9]*)", model)
        if model_match is None:
            raise TrainingPreflightError("TRL rollout must use its active trl-policy-vN adapter alias")
        model_version = int(model_match.group(1))
        if episode_id is None:
            raise TrainingPreflightError("TRL must supply a rollout episode UUID for provenance")
        try:
            normalized_episode_id = str(uuid.UUID(str(episode_id)))
        except (TypeError, ValueError, AttributeError) as exc:
            raise TrainingPreflightError("TRL rollout episode ID must be a UUID") from exc
        try:
            from .modal_worker import ModalEpisodeRunner
        except ImportError as exc:
            raise TrainingPreflightError("isolated Modal Pi runner is unavailable") from exc
        # Resolve the spawned worker's App/image/coach before registering the
        # capture session. Failures here must not leave orphan capture state.
        app, image, coach = self._modal_actor_runtime()
        runner = ModalEpisodeRunner(
            app=app, image=image,
            endpoint_domains=self.endpoint_domains,
            capture_session_mode=True,
            allow_real_repo_workspaces=self.allow_real_repo_workspaces,
            sandbox_timeout_seconds=max(30, int(self.timeout_seconds + 30)),
        )
        # OpenEnv 0.7 silently replaces IDs whose first character is not
        # alphanumeric; this prefix also avoids the worker's reserved `wk` IDs.
        session_id = "pi_" + secrets.token_urlsafe(32)
        payload = {
            "session_id": session_id,
            "purpose": "train", "llm_url": "http://127.0.0.1:8000/v1", "model": model,
            "sampling": self.sampling, "max_model_calls": int(task.get("max_model_calls", 48)),
            "metadata": {"actor": "pi", "task_id": str(task["task_id"]), "episode_id": str(episode_id or "")},
        }
        try:
            registered = _request_json(
                f"{self.capture_base_url}/sessions", method="POST", payload=payload,
                token=self.admin_token,
            )
            if registered.get("session_id") != session_id or len(session_id) < 32:
                raise TrainingPreflightError("OpenEnv did not mint a capture session ID")
            if registered.get("model") != model:
                raise TrainingPreflightError("OpenEnv registered a model alias different from the sampled policy version")
            if registered.get("capture_level") != "tokens" or registered.get("rollout_type") != "train":
                raise TrainingPreflightError("OpenEnv probe did not verify token-level train capture")
            provenance_id = hashlib.sha256(session_id.encode("ascii")).hexdigest()
            from .training import _record_episode_registration

            _record_episode_registration(
                self.provenance_db, provenance_id=provenance_id,
                task_id=str(task["task_id"]), group_id=None if seed is None else str(seed),
                episode_id=normalized_episode_id, model_alias=model, model_version=model_version,
            )
        except Exception:
            try:
                _request_json(
                    f"{self.capture_base_url}/sessions/{session_id}",
                    method="DELETE", token=self.admin_token, timeout=10,
                )
            except Exception:
                pass
            close = getattr(runner, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:
                    pass
            raise
        return PiCaptureSession(
            task=task, workspace=str(task["workspace"]), model=model,
            capture_base_url=self.capture_base_url, capture_session_id=session_id,
            admin_token=self.admin_token, runner=runner, coach=coach,
            provenance_db=self.provenance_db, provenance_id=provenance_id,
            group_id=None if seed is None else str(seed), episode_id=normalized_episode_id,
            model_version=model_version,
            timeout_seconds=self.timeout_seconds,
        )
