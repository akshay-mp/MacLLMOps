"""Operator CLI for frozen Sol-guided Pi episodes and comparisons."""

import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.parse import urlsplit

from harness.records import write_record

from . import staging, tasks


def _add_runner_arguments(subcommand):
    subcommand.add_argument("--manifest", type=Path, required=True)
    subcommand.add_argument("--verifier-root", type=Path)
    subcommand.add_argument("--base-url", required=True)
    subcommand.add_argument("--endpoint-domain", required=True,
                            help="Exact trusted hostname from the Modal serving deployment.")
    subcommand.add_argument("--api-key-env", default="PI_MODAL_API_KEY")
    subcommand.add_argument("--lease-file", type=Path, help="Read the model lease from this private file before each request.")
    subcommand.add_argument("--timeout", type=float, default=300)
    subcommand.add_argument("--modal-app", default="sol-guided-pi-workers")
    subcommand.add_argument("--codex-coach", action="store_true", help="Use Sol via the local Codex CLI.")
    subcommand.add_argument("--output", type=Path)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m pi_modal")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="Validate and summarize a frozen task catalog.")
    validate.add_argument("manifest", type=Path)
    validate.add_argument("--workspace", type=Path, help="Agent-visible source or snapshot root.")
    validate.add_argument("--verifier-root", type=Path)

    config = subparsers.add_parser("pi-config", help="Print a Pi provider configuration for a frozen endpoint.")
    config.add_argument("--base-url", required=True)
    config.add_argument("--model", required=True)
    config.add_argument("--api-key-env", default="PI_MODAL_API_KEY")

    lease = subparsers.add_parser("issue-lease", help="Write one model-specific inference lease to a private file.")
    lease.add_argument("--model", required=True)
    lease.add_argument("--run-deadline-utc", required=True)
    lease.add_argument("--minutes", type=int, default=40)
    lease.add_argument("--secret-env", default="PI_MODAL_LEASE_SECRET")
    lease.add_argument("--token-file", type=Path, required=True)

    episode = subparsers.add_parser("episode", help="Run one isolated Pi episode and its verifier.")
    _add_runner_arguments(episode)
    episode.add_argument("--task-id", required=True)
    episode.add_argument("--source", type=Path, required=True)
    episode.add_argument("--model", required=True)

    capacity = subparsers.add_parser("capacity", help="Measure real Pi job goodput on a shared endpoint.")
    _add_runner_arguments(capacity)
    capacity.add_argument("--snapshots", type=Path, required=True,
                          help="Directory of pinned source checkouts named by task ID.")
    capacity.add_argument("--model", required=True)
    capacity.add_argument("--task-id", action="append", required=True)
    capacity.add_argument("--width", type=int, action="append")
    capacity.add_argument("--waves", type=int, default=2)
    capacity.add_argument("--estimated-episode-usd", type=float, required=True)

    paired = subparsers.add_parser("paired", help="Compare frozen release and candidate checkpoints.")
    _add_runner_arguments(paired)
    paired.add_argument("--snapshots", type=Path, required=True)
    paired.add_argument("--released", required=True)
    paired.add_argument("--candidate", required=True)
    paired.add_argument("--candidate-api-key-env", default="PI_MODAL_CANDIDATE_API_KEY")
    paired.add_argument("--candidate-lease-file", type=Path)
    paired.add_argument("--candidate-adapter-sha256", help="Expected immutable digest from the Modal training receipt.")
    paired.add_argument("--pair-concurrency", type=int, choices=(1, 2, 4, 8), default=1,
                        help="Maximum parallel pairs at a previously measured Pi capacity.")
    paired.add_argument("--estimated-episode-usd", type=float, required=True)
    paired.add_argument("--sandbox-budget-usd", type=float, default=18.0)
    paired.add_argument("--regression-task-id", action="append", required=True)
    paired.add_argument("--fallback-task-id", action="append", default=[])
    paired.add_argument("--journal-directory", type=Path)
    paired.add_argument("--journal-identity-file", type=Path)
    paired.add_argument(
        "--infrastructure-retry-reserve-usd", type=float, default=0.0,
        help="Additional durable retry reservation headroom (at most $0.63); requires a paired journal.",
    )

    account = subparsers.add_parser("reconcile-cost", help="Apply an attributable billing receipt to a paired report.")
    account.add_argument("report", type=Path)
    account.add_argument("receipt", type=Path)
    account.add_argument("--trusted-cost-source", action="append", required=True,
                         help="Approved attribution source from your billing records.")
    account.add_argument("--output", type=Path, required=True)
    return parser


def _base_url(value: str) -> str:
    parts = urlsplit(value)
    if (parts.scheme != "https" or not parts.hostname or parts.username is not None
            or parts.query or parts.fragment or parts.path.rstrip("/") != "/v1"):
        raise ValueError("Use an authenticated HTTPS model base URL ending in /v1.")
    return value.rstrip("/")


def pi_config(base_url: str, model: str, key_env: str) -> dict:
    if not model or model.startswith("-") or any(character.isspace() for character in model):
        raise ValueError("Supply the model ID returned by the serving endpoint.")
    if not key_env.isidentifier() or not key_env.isascii():
        raise ValueError("Supply an ASCII environment variable name for the proxy token.")
    return {"providers": {"pi-modal": {
        "baseUrl": _base_url(base_url),
        "api": "openai-completions",
        "apiKey": f"${{{key_env}}}",
        "models": [{"id": model, "name": model, "contextWindow": 16_384,
                    "maxTokens": 4_096, "reasoning": False, "input": ["text"]}],
    }}}


def _episode_task(task: dict, verifier_root: Path) -> dict:
    verifier = task["verifier"]
    tasks.verify_verifier(task, verifier_root=verifier_root)
    return {
        **task,
        "public_check": task["public_check"]["argv"],
        "verifier": verifier["argv"],
        "verifier_path": str(tasks.resolved_verifier_path(task, verifier_root=verifier_root)),
        "verifier_sha256": verifier["sha256"],
    }


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def verify_model_pair(model_list: dict, released: str, candidate: str,
                      expected_candidate_sha256: str | None = None) -> dict:
    """Bind a comparison to two distinct revisions of the expected LoRA roles."""
    from .training import BASE_MODEL, BASE_MODEL_REVISION, RELEASED_ADAPTER, RELEASED_ADAPTER_REVISION

    entries = model_list.get("data")
    if not isinstance(entries, list):
        raise ValueError("The endpoint did not report a frozen model list.")
    identities = {}
    for alias, role in ((released, "baseline"), (candidate, "candidate")):
        matches = [entry for entry in entries if isinstance(entry, dict) and entry.get("id") == alias]
        if len(matches) != 1 or matches[0].get("role") != role:
            raise ValueError(f"The endpoint did not identify {alias} as {role}.")
        entry = matches[0]
        repo = entry.get("adapter_repo")
        is_volume_adapter = role == "candidate" and isinstance(repo, str) and repo.startswith("modal-volume/")
        for key in ("base_revision", "adapter_revision"):
            revision = entry.get(key)
            size = 64 if is_volume_adapter and key == "adapter_revision" else 40
            if not isinstance(revision, str) or re.fullmatch(rf"[a-f0-9]{{{size}}}", revision, re.IGNORECASE) is None:
                raise ValueError(f"{alias} is missing a pinned {key}.")
        if is_volume_adapter and (
            expected_candidate_sha256 is None
            or entry["adapter_revision"].lower() != expected_candidate_sha256.lower()
        ):
            raise ValueError("The candidate volume digest must match the expected training receipt.")
        if entry.get("base_model") != BASE_MODEL or not entry.get("adapter_repo"):
            raise ValueError(f"{alias} did not identify the expected Qwen base and adapter.")
        identities[alias] = {key: entry[key] for key in (
            "role", "base_model", "base_revision", "adapter_repo", "adapter_revision",
        )}
    baseline, trained = identities[released], identities[candidate]
    if baseline["base_revision"] != trained["base_revision"]:
        raise ValueError("Use the same pinned Qwen base for both arms.")
    if baseline["base_revision"] != BASE_MODEL_REVISION:
        raise ValueError("Use the exact Qwen revision pinned for the training recipe.")
    if (baseline["adapter_repo"], baseline["adapter_revision"]) != (RELEASED_ADAPTER, RELEASED_ADAPTER_REVISION):
        raise ValueError("The baseline must be the pinned Hugging Face Pi release.")
    if (
        baseline["adapter_repo"], baseline["adapter_revision"]
    ) == (
        trained["adapter_repo"], trained["adapter_revision"]
    ):
        raise ValueError("The releases must use distinct adapter pins for a promotion comparison.")
    return identities


def _leased_credentials(args, selected_model: str | None = None) -> dict[str, str]:
    from .modal_worker import validate_inference_lease

    if args.command == "paired":
        aliases = ((args.released, args.api_key_env, args.lease_file),
                   (args.candidate, args.candidate_api_key_env, args.candidate_lease_file))
    else:
        aliases = ((args.model, args.api_key_env, args.lease_file),)
    credentials = {}
    for model, environment, lease_file in aliases:
        if selected_model is not None and model != selected_model:
            continue
        if lease_file is None:
            api_key = os.environ.get(environment)
        else:
            with lease_file.open(encoding="ascii") as stream:
                api_key = stream.read(2049).strip()
            if len(api_key) > 2048:
                raise ValueError("The inference lease file is too large.")
        if not api_key:
            raise ValueError(f"The inference lease is missing from {lease_file or environment}.")
        validate_inference_lease(api_key, model)
        credentials[model] = api_key
    return credentials


def _fetch_model_list(args) -> dict:
    url = f"{_runner_base_url(args)}/models"
    identities = []
    for alias, lease in _leased_credentials(args).items():
        request = Request(url, headers={"Authorization": f"Bearer {lease}"})
        try:
            with build_opener(_NoRedirect).open(request, timeout=60) as response:
                raw = response.read(65_537)
        except (OSError, URLError) as error:
            raise RuntimeError("The authenticated frozen model endpoint is unavailable.") from error
        if len(raw) > 65_536:
            raise ValueError("The endpoint model list is too large.")
        values = json.loads(raw)
        entries = values.get("data") if isinstance(values, dict) else None
        if not isinstance(entries, list):
            raise ValueError("The endpoint returned an invalid model list.")
        identities.extend(entry for entry in entries if isinstance(entry, dict) and entry.get("id") == alias)
    return {"data": identities}


def _runner_base_url(args) -> str:
    base_url = _base_url(args.base_url)
    endpoint = urlsplit(base_url)
    trusted_domain = args.endpoint_domain.lower()
    if (not trusted_domain.endswith(".modal.run") or endpoint.hostname != trusted_domain
            or endpoint.port not in (None, 443)):
        raise ValueError("The model URL must match --endpoint-domain and use the default HTTPS port.")
    return base_url


def _runner(args):
    base_url = _runner_base_url(args)
    _leased_credentials(args)
    if not 1 <= args.timeout <= 600:
        raise ValueError("Episode timeout must be between 1 and 600 seconds.")
    coach_factory = getattr(args, "_coach_factory", None)
    if coach_factory is None and args.codex_coach:
        from .coach import make_codex_coach
        coach_factory = make_codex_coach
    try:
        import modal
    except ImportError as error:
        raise RuntimeError("Use a Python environment with the Modal SDK for scored workers.") from error
    from .modal_worker import ModalEpisodeRunner, pi_worker_image

    app = modal.App.lookup(args.modal_app, create_if_missing=True)
    image = pi_worker_image(modal)
    runner = ModalEpisodeRunner(app=app, image=image, endpoint_domains=(args.endpoint_domain.lower(),)).run

    verifier_root = args.verifier_root or args.manifest.resolve().parent

    def run(*, task, workspace, model, run_id=None, max_cost_usd=None, timeout_seconds=None):
        controls = {}
        if max_cost_usd is not None:
            controls["max_cost_usd"] = max_cost_usd
        return runner(task=_episode_task(task, verifier_root), workspace=workspace, model=model,
                      base_url=base_url, api_key=_leased_credentials(args, model)[model],
                      run_id=run_id,
                      coach=coach_factory() if coach_factory else None,
                      timeout_seconds=min(args.timeout, timeout_seconds or args.timeout), **controls)

    run.modal_app_id = app.app_id
    return run


def _execute(args):
    if args.command == "pi-config":
        return pi_config(args.base_url, args.model, args.api_key_env)
    if args.command == "issue-lease":
        from datetime import datetime, timedelta, timezone
        from .modal_serving import issue_inference_lease

        if not 1 <= args.minutes <= 60:
            raise ValueError("Lease duration must be between 1 and 60 minutes.")
        deadline = datetime.fromisoformat(args.run_deadline_utc.replace("Z", "+00:00"))
        if deadline.utcoffset() != timedelta(0):
            raise ValueError("Use a timezone-aware UTC endpoint deadline.")
        expiry = min(deadline, datetime.now(timezone.utc) + timedelta(minutes=args.minutes))
        secret = os.environ.get(args.secret_env, "")
        issued = issue_inference_lease(secret, expiry, [args.model], deadline)
        with tempfile.NamedTemporaryFile(mode="w", dir=args.token_file.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(issued.token + "\n")
                stream.flush()
                temporary.replace(args.token_file)
            finally:
                temporary.unlink(missing_ok=True)
        return {"model_ids": list(issued.model_ids), "expires_at": issued.expires_at,
                "token_file": str(args.token_file.absolute())}
    if args.command == "reconcile-cost":
        from .benchmark import reconcile_aggregate_cost

        return reconcile_aggregate_cost(
            json.loads(args.report.read_text()), json.loads(args.receipt.read_text()),
            trusted_sources=args.trusted_cost_source,
        )
    source_root = getattr(args, "source", None) or getattr(args, "snapshots", None)
    agent_workspace = source_root or getattr(args, "workspace", None)
    manifest = tasks.load_manifest(args.manifest, agent_workspace=agent_workspace,
                                   verifier_root=args.verifier_root)
    if args.command == "validate":
        for task in manifest["tasks"]:
            tasks.verify_verifier(task, verifier_root=args.verifier_root or args.manifest.resolve().parent)
        train_tasks = [task for task in manifest["tasks"] if task["split"] == "train"]
        selection = tasks.select_sources(train_tasks)
        return {
            "frozen_hash": manifest["frozen_hash"],
            "tasks": len(manifest["tasks"]),
            "splits": {split: sum(task["split"] == split for task in manifest["tasks"])
                       for split in ("train", "dev", "final")},
            "training_initial": selection["initial"],
            "training_reserve": selection["reserve"],
        }

    if args.command == "episode":
        selected = tasks.get_task(manifest, args.task_id)
        with tempfile.TemporaryDirectory(prefix="pi-modal-episode-") as folder:
            workspace = staging.stage_snapshot(args.source, selected["revision"], Path(folder) / "checkout")
            runner = _runner(args)
            receipt = runner(task=selected, workspace=workspace, model=args.model)
            receipt["modal_worker_app_id"] = getattr(runner, "modal_app_id", None)
            return receipt

    from . import benchmark

    if not math.isfinite(args.estimated_episode_usd) or args.estimated_episode_usd <= 0:
        raise ValueError("Estimated cost per episode must be positive.")
    with tempfile.TemporaryDirectory(prefix="pi-modal-comparison-") as folder:
        def workspace_factory(task, _run_id, _model):
            root = Path(tempfile.mkdtemp(prefix="job-", dir=folder))
            return staging.stage_snapshot(args.snapshots / task["task_id"], task["revision"], root / "checkout")

        def clean_runner():
            run = _runner(args)

            def execute(*, task, workspace, model, run_id=None, max_cost_usd=None, timeout_seconds=None):
                try:
                    return run(task=task, workspace=workspace, model=model, run_id=run_id,
                               max_cost_usd=max_cost_usd, timeout_seconds=timeout_seconds)
                finally:
                    shutil.rmtree(workspace.parent)

            execute.modal_app_id = getattr(run, "modal_app_id", None)
            return execute

        if args.command == "capacity":
            selected = [tasks.get_task(manifest, task_id) for task_id in args.task_id]
            if len(set(args.task_id)) != len(selected):
                raise ValueError("Select each capacity task at most once.")
            if any(task["split"] == "final" for task in selected):
                raise ValueError("Use training or development tasks for capacity calibration and keep final tasks held out.")
            widths = tuple(args.width or (1, 2, 4, 8))
            if (not 1 <= args.waves <= 2 or any(width not in (1, 2, 4, 8) for width in widths)
                    or widths != tuple(sorted(set(widths))) or widths[0] != 1):
                raise ValueError("Use one or two waves and unique ascending widths starting at 1.")
            if widths[-1] > len(selected) * args.waves:
                raise ValueError("Select enough calibration episodes to fill the largest requested width.")
            if len(selected) * len(widths) * args.waves * args.estimated_episode_usd > 4:
                raise ValueError("This complete capacity sweep would exceed the $4 smoke budget.")
            runner = clean_runner()
            result = benchmark.run_capacity(
                tasks=selected, model=args.model, widths=widths, waves=args.waves,
                episode_runner=runner, workspace_factory=workspace_factory,
                budget_usd=4, episode_cost_bound_usd=args.estimated_episode_usd,
            )
            result["modal_worker_app_id"] = runner.modal_app_id
            return result

        if (not math.isfinite(args.infrastructure_retry_reserve_usd)
                or args.infrastructure_retry_reserve_usd < 0
                or args.infrastructure_retry_reserve_usd > benchmark.MAX_INFRASTRUCTURE_RETRY_RESERVE_USD):
            raise ValueError("--infrastructure-retry-reserve-usd must be between $0 and $0.63")
        if (args.infrastructure_retry_reserve_usd > 0
                and (args.journal_directory is None or args.journal_identity_file is None)):
            raise ValueError("--infrastructure-retry-reserve-usd requires both paired journal arguments")
        if not args.codex_coach:
            raise ValueError("The promotion benchmark requires --codex-coach for both checkpoints.")
        final = [dict(task) for task in manifest["tasks"] if task["split"] == "final"]
        final_by_id = {task["task_id"]: task for task in final}
        if (args.released, args.candidate) != ("qwen38-pi-baseline", "qwen38-pi-candidate"):
            raise ValueError("Use the pinned qwen38-pi-baseline and qwen38-pi-candidate aliases in that order.")
        if len(final) != 40:
            raise ValueError("Supply exactly 40 frozen final tasks, including 32 bounded tasks and 8 long tasks.")
        for task_id in args.regression_task_id:
            final_by_id[task_id]["regression_sensitive"] = True
        fallback = [final_by_id[task_id] for task_id in args.fallback_task_id] or None
        sandbox_budget = getattr(args, "sandbox_budget_usd", 18.0)
        if not math.isfinite(sandbox_budget) or not 0 < sandbox_budget <= 18:
            raise ValueError("Sandbox budget must be positive and at most $18")
        if 80 * args.estimated_episode_usd > sandbox_budget and (
            len(fallback or []) != 24 or 48 * args.estimated_episode_usd > sandbox_budget
        ):
            raise ValueError("Neither the 40-pair target nor a predeclared 24-pair fallback fits the $18 budget.")
        identities = verify_model_pair(_fetch_model_list(args), args.released, args.candidate, args.candidate_adapter_sha256)
        runner = clean_runner()
        journal_options = {}
        if args.journal_directory is not None or args.journal_identity_file is not None:
            if args.journal_directory is None or args.journal_identity_file is None:
                raise ValueError("Paired journal directory and identity file must be supplied together.")
            journal_options = {
                "journal_directory": args.journal_directory,
                "journal_identity": json.loads(args.journal_identity_file.read_text(encoding="utf-8")),
            }
        if args.infrastructure_retry_reserve_usd > 0 and not journal_options:
            raise ValueError("--infrastructure-retry-reserve-usd requires a durable paired journal")
        result = benchmark.run_paired(
            target_tasks=final, fallback_tasks=fallback,
            base_model=args.released, candidate_model=args.candidate,
            budget_usd=sandbox_budget, episode_cost_bound_usd=args.estimated_episode_usd,
            timeout_seconds=args.timeout,
            pair_concurrency=args.pair_concurrency,
            infrastructure_retry_reserve_usd=args.infrastructure_retry_reserve_usd,
            episode_runner=runner, workspace_factory=workspace_factory,
            **journal_options,
        )
        result["model_identities"] = identities
        result["modal_worker_app_id"] = runner.modal_app_id
        result["manifest_frozen_hash"] = manifest["frozen_hash"]
        return result


def main(argv=None) -> int:
    args = make_parser().parse_args(argv)
    try:
        result = _execute(args)
        output = getattr(args, "output", None)
        if output is not None:
            write_record(output, result)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"pi-modal: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
