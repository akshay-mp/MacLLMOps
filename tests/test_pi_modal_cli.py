"""Exercise actual Pi RPC with a local OpenAI-protocol fixture when available."""

import hashlib
import os
import json
import shutil
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pi_modal.__main__ import _execute, make_parser, pi_config, verify_model_pair
from pi_modal.paired_campaign import (
    BASELINE, CANDIDATE, _checkpoint, _cleanup_prior_campaign, _prior_attempts_retained,
    _preserves_valid_arms, _should_resume_paired_run, _stop_prior_attempts,
    _validate_infrastructure_only_third_attempt, _validate_report_journal,
    _validate_predeclaration, _run_campaign,
)
from pi_modal.rpc import PiRpcClient
from pi_modal.staging import stage_snapshot
from pi_modal.tasks import workspace_digest
from pi_modal.training import BASE_MODEL_REVISION, RELEASED_ADAPTER_REVISION
from pi_modal.workflow import run_episode


class PiModalCLI(unittest.TestCase):
    def _write_infrastructure_recovery_fixture(self, root: Path, *, valid_pair_count: int = 36):
        from harness.records import write_record

        task_ids = [f"task-{index:02d}" for index in range(40)]
        report_id = "pi-paired-recovery-fixture"
        caller = {"candidate_adapter_sha256": "c" * 64}
        identity_hash = "frozen-identity-sha256"
        journal_identity = {
            "caller": caller, "base_model": BASELINE, "candidate_model": CANDIDATE,
            "budget_usd": 18.0, "episode_cost_bound_usd": 0.21,
            "timeout_seconds": 300, "pair_concurrency": 1,
            "selected_cohort": "target", "selected_task_ids": task_ids,
        }
        journal = {"schema_version": 2, "identity": journal_identity,
                   "report_id": report_id, "reserved_cost_usd": 0.0,
                   "reserved_pairs": {}, "pairs": {}}
        report = {
            "report_id": report_id, "status": "budget_blocked",
            "stop_reason": "budget_reservation_blocked", "budget_usd": 18.0,
            "selected_cohort": "target", "selected_task_count": 40,
            "selected_task_ids": task_ids, "pair_concurrency": 1,
            "reserved_cost_for_dispatched_pairs_usd": 0.0,
            "episode_run_ids": [], "pairs": [],
        }
        retry_number = 0
        initial_reserved = 0.0
        for task_index, task_id in enumerate(task_ids[:valid_pair_count], start=1):
            initial_reserved += 0.42
            attempts_by_model = {BASELINE: [], CANDIDATE: []}
            ordered_attempts = []
            final_results = {}
            for model, letter in ((BASELINE, "A"), (CANDIDATE, "B")):
                run_id = f"{report_id}-target-{task_index:03d}-{task_id}-{letter}"
                result = {"task_id": task_id, "model": model, "run_id": run_id,
                          "status": "verified", "verified": True}
                attempt = {"run_id": run_id, "status": "verified", "result": result}
                if model == CANDIDATE and retry_number < 6:
                    failure = {"task_id": task_id, "model": model, "run_id": run_id,
                               "status": "infrastructure_error", "verified": False,
                               "error_kind": "provider_error", "provider_request_intervals": []}
                    failed_attempt = {"run_id": run_id, "status": "infrastructure_error",
                                      "result": failure}
                    retry_id = f"{run_id}-r02"
                    result = {**result, "run_id": retry_id}
                    attempt = {"run_id": retry_id, "status": "verified", "result": result,
                               "reserved_cost_usd": 0.21}
                    attempts_by_model[model].extend([failed_attempt, attempt])
                    ordered_attempts.extend([failed_attempt, attempt])
                    report["episode_run_ids"].extend([run_id, retry_id])
                    retry_number += 1
                else:
                    attempts_by_model[model].append(attempt)
                    ordered_attempts.append(attempt)
                    report["episode_run_ids"].append(run_id)
                final_results[model] = result
            journal["pairs"][task_id] = {"attempts": attempts_by_model}
            journal["reserved_pairs"][task_id] = {"initial_reservation_usd": 0.42}
            report["pairs"].append({
                "task_id": task_id, "cohort": "target", "order": "AB",
                "pair_complete": True, "infrastructure_failure": False,
                "base": final_results[BASELINE], "candidate": final_results[CANDIDATE],
                "attempt_history": ordered_attempts,
            })
        retry_reservation = retry_number * 0.21
        journal["reserved_cost_usd"] = initial_reserved + retry_reservation
        report["reserved_cost_for_dispatched_pairs_usd"] = journal["reserved_cost_usd"]

        directory = root / "attempts"
        directory.mkdir()
        journal_path = directory / "paired-journal.json"
        report_path = directory / "paired.json"
        write_record(journal_path, journal)
        write_record(report_path, report)
        now = datetime.now(timezone.utc)
        for index in range(2):
            write_record(directory / f"paired-deployment-{index}.json", {
                "journal_identity_sha256": identity_hash,
                "candidate_sha256": caller["candidate_adapter_sha256"],
                "status": "incomplete", "serving_stop_status": "stopped",
                "worker_stop_status": "already_absent", "app_id": f"serving-{index}",
                "worker_app_name": f"worker-{index}", "worker_app_id": f"worker-id-{index}",
                "started_at": (now - timedelta(hours=2)).isoformat(),
                "finished_at": (now - timedelta(hours=1, minutes=index)).isoformat(),
            })
        return directory, report_path, journal_path, identity_hash, caller, task_ids

    def test_partial_report_must_match_its_durable_journal_and_all_attempt_ids(self):
        identity = {"candidate_adapter_sha256": "abc123", "episode_timeout_seconds": 300}
        attempt = {"run_id": "run-inflight", "status": "in_flight", "result": None,
                   "reserved_cost_usd": 0.42}
        journal = {
            "schema_version": 2, "report_id": "report-1",
            "identity": {"caller": identity, "base_model": "qwen38-pi-baseline",
                         "candidate_model": "qwen38-pi-candidate", "budget_usd": 18,
                         "episode_cost_bound_usd": 0.21, "timeout_seconds": 300,
                         "pair_concurrency": 4, "selected_cohort": "target",
                         "selected_task_ids": ["task-1"]},
            "pairs": {"task-1": {"attempts": {"qwen38-pi-baseline": [attempt],
                                                "qwen38-pi-candidate": []}}},
        }
        report = {"report_id": "report-1", "selected_task_ids": ["task-1"],
                  "pair_concurrency": 4, "episode_run_ids": ["run-inflight"],
                  "pairs": [{"task_id": "task-1", "attempt_history": [attempt]}]}
        with tempfile.TemporaryDirectory() as directory:
            journal_path = Path(directory) / "paired-journal.json"
            from harness.records import write_record
            write_record(journal_path, journal)
            validated = _validate_report_journal(report, journal_path, caller_identity=identity,
                                                 task_ids=["task-1"], pair_concurrency=4,
                                                 episode_timeout=300)
            self.assertEqual(validated["report_id"], report["report_id"])

            missing_inflight = {**report, "episode_run_ids": []}
            with self.assertRaisesRegex(ValueError, "stale or omits"):
                _validate_report_journal(missing_inflight, journal_path, caller_identity=identity,
                                         task_ids=["task-1"], pair_concurrency=4,
                                         episode_timeout=300)
            with self.assertRaisesRegex(ValueError, "do not match"):
                _validate_report_journal(report, journal_path, caller_identity={"changed": True},
                                         task_ids=["task-1"], pair_concurrency=4,
                                         episode_timeout=300)
            advanced = json.loads(journal_path.read_text())
            settled = advanced["pairs"]["task-1"]["attempts"]["qwen38-pi-baseline"][0]
            settled.update({"status": "completed", "result": {"model": "qwen38-pi-baseline", "verified": True}})
            advanced["pairs"]["task-1"]["attempts"]["qwen38-pi-candidate"].append({
                "run_id": "journal-ahead", "status": "in_flight", "result": None,
                "reserved_cost_usd": 0.42,
            })
            write_record(journal_path, advanced)
            _validate_report_journal(report, journal_path, caller_identity=identity,
                                     task_ids=["task-1"], pair_concurrency=4,
                                     episode_timeout=300, strict=False)
            with self.assertRaisesRegex(ValueError, "stale or omits"):
                _validate_report_journal(report, journal_path, caller_identity=identity,
                                         task_ids=["task-1"], pair_concurrency=4,
                                         episode_timeout=300)
            advanced["pairs"]["task-1"]["attempts"]["qwen38-pi-baseline"] = []
            write_record(journal_path, advanced)
            with self.assertRaisesRegex(ValueError, "missing a reported attempt"):
                _validate_report_journal(report, journal_path, caller_identity=identity,
                                         task_ids=["task-1"], pair_concurrency=4,
                                         episode_timeout=300, strict=False)
            journal_path.unlink()
            with self.assertRaisesRegex(ValueError, "no durable journal"):
                _validate_report_journal(report, journal_path, caller_identity=identity,
                                         task_ids=["task-1"], pair_concurrency=4,
                                         episode_timeout=300)

    def test_completed_report_retains_settled_attempts_and_report_identity(self):
        settled = {"run_id": "run-1", "status": "completed", "result": {"verified": True}}
        previous = {"report_id": "same", "pairs": [{"task_id": "task-1", "attempt_history": [settled]}]}
        current = {"report_id": "same", "pairs": [{"task_id": "task-1", "attempt_history": [settled]}]}
        self.assertTrue(_prior_attempts_retained(previous, current))
        changed = {"report_id": "same", "pairs": [{"task_id": "task-1", "attempt_history": [
            {**settled, "result": {"verified": False}},
        ]}]}
        self.assertFalse(_prior_attempts_retained(previous, changed))
        self.assertFalse(_prior_attempts_retained(previous, {**current, "report_id": "new"}))
        in_flight = {"run_id": "run-pending", "status": "in_flight", "result": None,
                     "reserved_cost_usd": 0.42}
        completed = {"run_id": "run-pending", "status": "completed", "result": {"verified": True},
                     "reserved_cost_usd": 0.42}
        self.assertTrue(_prior_attempts_retained(
            {"report_id": "same", "pairs": [{"task_id": "task-1", "attempt_history": [in_flight]}]},
            {"report_id": "same", "pairs": [{"task_id": "task-1", "attempt_history": [completed]}]},
        ))

    def test_paired_resume_only_retries_a_new_retryable_infrastructure_attempt(self):
        base_attempt = {"run_id": "base-1", "result": {
            "model": "base", "status": "completed", "verified": True,
        }}
        first_error = {"run_id": "candidate-1", "result": {
            "model": "candidate", "status": "infrastructure_error", "error_kind": "rpc_timeout",
        }}
        next_error = {"run_id": "candidate-2", "result": {
            "model": "candidate", "status": "infrastructure_error", "error_kind": "rpc_error",
        }}
        previous = {
            "report_id": "same", "status": "infrastructure_stopped", "stop_reason": "infrastructure_failure",
            "pairs": [{"task_id": "task-1", "pair_complete": False, "infrastructure_failure": True,
                       "base": base_attempt["result"], "candidate": first_error["result"],
                       "attempt_history": [base_attempt, first_error]}],
        }
        resumed = {
            **previous,
            "pairs": [{"task_id": "task-1", "pair_complete": False, "infrastructure_failure": True,
                       "base": base_attempt["result"], "candidate": next_error["result"],
                       "attempt_history": [base_attempt, first_error, next_error]}],
        }
        args = {"previous_digest": "old", "current_digest": "new", "completed_invocations": 0,
                "remaining_seconds": 500, "episode_timeout": 300}
        self.assertTrue(_should_resume_paired_run(previous, resumed, **args))

        self.assertFalse(_should_resume_paired_run(previous, resumed, **{**args, "current_digest": "old"}))
        self.assertFalse(_should_resume_paired_run(previous, resumed, **{**args, "completed_invocations": 5}))
        self.assertFalse(_should_resume_paired_run(previous, resumed, **{**args, "remaining_seconds": 359}))
        self.assertFalse(_should_resume_paired_run(previous, resumed, **{**args, "previous_digest": None}))

        stale = {**resumed, "pairs": previous["pairs"]}
        self.assertFalse(_should_resume_paired_run(previous, stale, **args))
        changed_identity = {**resumed, "report_id": "different"}
        self.assertFalse(_should_resume_paired_run(previous, changed_identity, **args))

        replayed_base = {"run_id": "base-2", "result": {
            "model": "base", "status": "completed", "verified": True,
        }}
        replay = {**resumed, "pairs": [{**resumed["pairs"][0],
                                         "attempt_history": [base_attempt, replayed_base, first_error, next_error]}]}
        self.assertFalse(_should_resume_paired_run(previous, replay, **args))

        current_verifier_error = {"model": "candidate", "status": "infrastructure_error",
                                  "error_kind": "verifier_error"}
        non_retryable = {**resumed, "pairs": [{**resumed["pairs"][0], "candidate": current_verifier_error,
                                                "attempt_history": [base_attempt,
                                                    {"run_id": "candidate-1", "result": current_verifier_error}]}]}
        self.assertFalse(_should_resume_paired_run(previous, non_retryable, **args))

    def test_paired_resume_retries_provider_error_without_replaying_the_valid_arm(self):
        args = {"previous_digest": "old", "current_digest": "new", "completed_invocations": 0,
                "remaining_seconds": 500, "episode_timeout": 300}
        for failed_model in ("base", "candidate"):
            with self.subTest(failed_model=failed_model):
                valid_model = "candidate" if failed_model == "base" else "base"
                valid_attempt = {"run_id": f"{valid_model}-valid", "result": {
                    "model": valid_model, "status": "completed", "verified": True,
                }}
                failed_attempt = {"run_id": f"{failed_model}-provider-1", "result": {
                    "model": failed_model, "status": "infrastructure_error",
                    "error_kind": "provider_error",
                    "evidence": "Pi reported an assistant/provider failure; candidate quality is unmeasured",
                    "provider_request_intervals": [],
                }}
                retry_attempt = {"run_id": f"{failed_model}-provider-2", "result": {
                    "model": failed_model, "status": "infrastructure_error",
                    "error_kind": "provider_error",
                    "evidence": "Pi reported an assistant/provider failure; candidate quality is unmeasured",
                    "provider_request_intervals": [],
                }}
                prior_history = ([failed_attempt, valid_attempt] if failed_model == "base"
                                 else [valid_attempt, failed_attempt])
                resumed_history = ([failed_attempt, retry_attempt, valid_attempt]
                                   if failed_model == "base"
                                   else [valid_attempt, failed_attempt, retry_attempt])
                previous = {
                    "report_id": "provider-retry", "status": "infrastructure_stopped",
                    "stop_reason": "infrastructure_failure",
                    "pairs": [{"task_id": "task-provider", "pair_complete": False,
                               "infrastructure_failure": True,
                               "base": failed_attempt["result"] if failed_model == "base" else valid_attempt["result"],
                               "candidate": failed_attempt["result"] if failed_model == "candidate" else valid_attempt["result"],
                               "attempt_history": prior_history}],
                }
                current = {
                    **previous,
                    "pairs": [{**previous["pairs"][0],
                               "base": retry_attempt["result"] if failed_model == "base" else valid_attempt["result"],
                               "candidate": retry_attempt["result"] if failed_model == "candidate" else valid_attempt["result"],
                               "attempt_history": resumed_history}],
                }
                self.assertTrue(_should_resume_paired_run(previous, current, **args))

    def test_budget_stopped_infrastructure_recovery_accepts_four_unstarted_tail_tasks(self):
        from harness.records import read_record

        class MissingError(Exception):
            pass

        class MissingApp:
            @staticmethod
            def lookup(_name):
                raise MissingError("stopped")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (campaign, report_path, journal_path, identity_hash,
             caller, task_ids) = self._write_infrastructure_recovery_fixture(root)
            report, tail = _validate_infrastructure_only_third_attempt(
                campaign, report_path=report_path, journal_path=journal_path,
                journal_identity_sha256=identity_hash, caller_identity=caller,
                task_ids=task_ids, pair_concurrency=1, episode_timeout=300,
                App=MissingApp, not_found_error=MissingError,
            )
        self.assertEqual(len(report["pairs"]), 36)
        self.assertEqual(tail, ["task-36", "task-37", "task-38", "task-39"])

    def test_budget_stopped_infrastructure_recovery_rejects_premature_unscoped_and_wide(self):
        from harness.records import read_record, write_record

        class MissingError(Exception):
            pass

        class MissingApp:
            @staticmethod
            def lookup(_name):
                raise MissingError("stopped")

        def validate(state):
            campaign, report_path, journal_path, identity_hash, caller, task_ids = state
            return _validate_infrastructure_only_third_attempt(
                campaign, report_path=report_path, journal_path=journal_path,
                journal_identity_sha256=identity_hash, caller_identity=caller,
                task_ids=task_ids, pair_concurrency=1, episode_timeout=300,
                App=MissingApp, not_found_error=MissingError,
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = self._write_infrastructure_recovery_fixture(root)
            state[1].unlink()
            with self.assertRaisesRegex(ValueError, "existing stopped partial report"):
                validate(state)

        with tempfile.TemporaryDirectory() as directory:
            state = self._write_infrastructure_recovery_fixture(Path(directory))
            receipt_path = sorted(state[0].glob("paired-deployment-*.json"))[0]
            receipt = read_record(receipt_path)
            receipt["journal_identity_sha256"] = "other-run"
            write_record(receipt_path, receipt)
            with self.assertRaisesRegex(ValueError, "matching stopped terminal"):
                validate(state)

        with tempfile.TemporaryDirectory() as directory:
            state = self._write_infrastructure_recovery_fixture(Path(directory), valid_pair_count=35)
            with self.assertRaisesRegex(ValueError, "one through four unfinished pairs"):
                validate(state)

    def test_budget_to_tail_resume_preserves_valid_arms_and_accepts_first_tail_failure(self):
        previous = {
            "report_id": "report", "status": "budget_blocked",
            "stop_reason": "budget_reservation_blocked", "selected_task_ids": ["task-a", "task-b"],
            "pairs": [{"task_id": "task-a", "pair_complete": True,
                       "infrastructure_failure": False, "attempt_history": [
                           {"run_id": "a", "result": {"model": BASELINE, "status": "verified", "verified": True}},
                           {"run_id": "b", "result": {"model": CANDIDATE, "status": "verified", "verified": True}},
                       ]}],
        }
        current = {
            **previous, "status": "infrastructure_stopped", "stop_reason": "infrastructure_failure",
            "pairs": previous["pairs"] + [{
                "task_id": "task-b", "pair_complete": False, "infrastructure_failure": True,
                "attempt_history": [{"run_id": "tail", "result": {
                    "model": BASELINE, "status": "infrastructure_error",
                    "error_kind": "provider_error",
                }}],
            }],
        }
        self.assertTrue(_preserves_valid_arms(previous, current))

    def test_recovered_pair_mate_can_make_its_first_attempt_without_quality_replay(self):
        failed_mate = {"model": BASELINE, "status": "infrastructure_error",
                       "error_kind": "provider_error", "verified": False}
        recovered_mate = {"model": BASELINE, "status": "verified", "verified": True}
        new_candidate = {"model": CANDIDATE, "status": "verified", "verified": True}
        previous = {
            "report_id": "report", "status": "infrastructure_stopped",
            "stop_reason": "infrastructure_failure", "selected_task_ids": ["task-a"],
            "pairs": [{"task_id": "task-a", "pair_complete": False,
                       "infrastructure_failure": True,
                       "attempt_history": [{"run_id": "base-1", "result": failed_mate}]}],
        }
        current = {
            **previous, "pairs": [{"task_id": "task-a", "pair_complete": True,
                                    "infrastructure_failure": False,
                                    "attempt_history": [
                                        {"run_id": "base-1", "result": failed_mate},
                                        {"run_id": "base-2", "result": recovered_mate},
                                        {"run_id": "candidate-1", "result": new_candidate},
                                    ]}],
        }
        self.assertTrue(_preserves_valid_arms(previous, current))

    def test_campaign_cleanup_treats_missing_prior_apps_as_already_stopped(self):
        class MissingError(Exception):
            pass

        class MissingApp:
            @staticmethod
            def lookup(_name):
                raise MissingError("already stopped")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            attempt = root / "paired-deployment-1.json"
            from harness.records import write_record, read_record
            write_record(attempt, {
                "app_id": "ap-serving", "worker_app_name": "paired-worker",
                "worker_app_id": "ap-worker", "status": "incomplete",
            })
            _stop_prior_attempts(root, MissingApp, not_found_error=MissingError)
            receipt = read_record(attempt)
        self.assertEqual(receipt["serving_stop_status"], "already_absent")
        self.assertEqual(receipt["worker_stop_status"], "already_absent")

    def test_campaign_cleanup_skips_apps_recorded_as_cleaned(self):
        class UnexpectedLookup:
            @staticmethod
            def lookup(_name):
                raise AssertionError("cleaned apps must not be looked up again")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            from harness.records import write_record
            write_record(root / "paired-deployment-1.json", {
                "app_id": "ap-serving", "worker_app_name": "paired-worker",
                "worker_app_id": "ap-worker", "serving_stop_status": "stopped",
                "worker_stop_status": "already_absent",
            })
            _stop_prior_attempts(root, UnexpectedLookup, not_found_error=FileNotFoundError)

    def test_completed_campaign_cleans_matching_prior_apps_before_exit(self):
        stopped = []

        class FakeApp:
            def __init__(self, app_id):
                self.app_id = app_id

            def stop(self):
                stopped.append(self.app_id)

        class Apps:
            @staticmethod
            def lookup(name):
                return FakeApp("serving-id" if name == "pi-frozen-inference" else "worker-id")

        class MissingError(Exception):
            pass

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            from harness.records import write_record
            write_record(root / "paired-deployment-1.json", {
                "journal_identity_sha256": "frozen-id", "app_id": "serving-id",
                "worker_app_name": "paired-worker", "worker_app_id": "worker-id",
                "status": "complete",
            })
            report_path = root / "paired.json"
            write_record(report_path, {"status": "complete"})
            with self.assertRaisesRegex(ValueError, "completed paired report"):
                _cleanup_prior_campaign(root, Apps, not_found_error=MissingError,
                                        journal_identity_sha256="frozen-id", report_path=report_path)
            receipt = json.loads((root / "paired-deployment-1.json").read_text())
            self.assertEqual(len(list(root.glob("paired-deployment-*.json"))), 1)
        self.assertEqual(stopped, ["serving-id", "worker-id"])
        self.assertEqual(receipt["serving_stop_status"], "stopped")
        self.assertEqual(receipt["worker_stop_status"], "stopped")

    def test_campaign_identity_mismatch_prevents_app_lookup_and_cleanup(self):
        class UnexpectedLookup:
            @staticmethod
            def lookup(_name):
                raise AssertionError("identity must be validated before touching Modal apps")

        class MissingError(Exception):
            pass

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            from harness.records import write_record
            write_record(root / "paired-deployment-1.json", {"journal_identity_sha256": "other"})
            with self.assertRaisesRegex(ValueError, "different frozen paired identity"):
                _cleanup_prior_campaign(root, UnexpectedLookup, not_found_error=MissingError,
                                        journal_identity_sha256="expected", report_path=root / "paired.json")

    def test_campaign_timeout_validation_raises_value_error_without_parser_state(self):
        with self.assertRaisesRegex(ValueError, "episode-timeout"):
            _run_campaign(SimpleNamespace(episode_timeout=0))

    def test_paired_launcher_accepts_only_predeclared_main_continuation(self):
        root = Path(__file__).resolve().parents[1]
        declaration_path = root / "runs/pi-modal/campaign/paired-predeclaration.json"
        manifest_path = root / "fixtures/pi_modal/campaign/final_manifest.json"
        declaration = json.loads(declaration_path.read_text())
        record = {
            "phase": "main", "global_step": 2, "passed": True,
            "finite_first_update": True, "adapter_changed": True,
            "adapter_roundtrip": True, "base_unchanged": True,
            "base_model": declaration["base"], "base_model_revision": BASE_MODEL_REVISION,
            "released_adapter": declaration["released_adapter"],
            "released_adapter_revision": RELEASED_ADAPTER_REVISION,
            "adapter_path": "main/run-1/final-adapter", "adapter_sha256": "a" * 64,
        }
        args = SimpleNamespace(
            predeclaration=declaration_path, manifest=manifest_path,
            regression_task_id=list(declaration["regression_task_ids"]),
        )
        declaration_result, manifest_identity = _validate_predeclaration(args, record)
        self.assertEqual(declaration_result, declaration)
        self.assertEqual(manifest_identity["manifest_frozen_hash"], declaration["manifest_frozen_hash"])
        self.assertEqual(_checkpoint(record), (record["adapter_path"], record["adapter_sha256"]))
        record["phase"] = "smoke"
        with self.assertRaisesRegex(ValueError, "main continuation"):
            _validate_predeclaration(args, record)

    def test_pair_verifies_frozen_base_and_distinct_adapter_pins(self):
        baseline = {"id": "released", "role": "baseline", "base_model": "Qwen/Qwen3.8-27B",
                    "base_revision": BASE_MODEL_REVISION, "adapter_revision": RELEASED_ADAPTER_REVISION,
                    "adapter_repo": "harness-hub/Qwen3.8-27B-pi-adapted"}
        candidate = {**baseline, "id": "trained", "role": "candidate", "adapter_revision": "c" * 40}
        identities = verify_model_pair({"data": [baseline, candidate]}, "released", "trained")
        self.assertEqual(identities["trained"]["adapter_revision"], "c" * 40)
        with self.assertRaisesRegex(ValueError, "same pinned Qwen base"):
            verify_model_pair({"data": [baseline, {**candidate, "base_revision": "d" * 40}]}, "released", "trained")
        with self.assertRaisesRegex(ValueError, "distinct adapter pins"):
            verify_model_pair({"data": [baseline, {**candidate, "adapter_revision": RELEASED_ADAPTER_REVISION}]},
                              "released", "trained")
        volume_candidate = {**candidate, "adapter_repo": "modal-volume/pi-adapter-checkpoints",
                            "adapter_revision": "d" * 64}
        with self.assertRaisesRegex(ValueError, "expected training receipt"):
            verify_model_pair({"data": [baseline, volume_candidate]}, "released", "trained")
        identities = verify_model_pair({"data": [baseline, volume_candidate]}, "released", "trained", "d" * 64)
        self.assertEqual(identities["trained"]["adapter_revision"], "d" * 64)

    def test_issue_lease_writes_private_file_and_only_reports_metadata(self):
        from pi_modal.modal_worker import validate_inference_lease

        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory) / "lease.token"
            deadline = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()
            args = make_parser().parse_args([
                "issue-lease", "--model", "qwen38-pi-baseline", "--run-deadline-utc", deadline,
                "--minutes", "5", "--token-file", str(filename),
            ])
            with patch.dict(os.environ, {"PI_MODAL_LEASE_SECRET": "fixture-secret" * 3}):
                report = _execute(args)
            token = filename.read_text().strip()
            self.assertEqual(validate_inference_lease(token, "qwen38-pi-baseline")["models"], ["qwen38-pi-baseline"])
            self.assertEqual(filename.stat().st_mode & 0o777, 0o600)
            self.assertNotIn(token, json.dumps(report))

    def test_provider_config_keeps_the_endpoint_alias_and_environment_reference(self):
        provider = pi_config("https://example.invalid/v1/", "qwen38-pi-base", "MODAL_TOKEN")
        provider = provider["providers"]["pi-modal"]
        self.assertEqual(provider["baseUrl"], "https://example.invalid/v1")
        self.assertEqual(provider["api"], "openai-completions")
        self.assertEqual(provider["apiKey"], "${MODAL_TOKEN}")
        self.assertEqual(provider["models"][0]["id"], "qwen38-pi-base")
        with self.assertRaises(ValueError):
            pi_config("http://example.invalid/v1", "qwen38-pi-base", "MODAL_TOKEN")

    def test_stage_excludes_unhashed_git_data_and_rejects_changed_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            (source / "calculator.py").write_text("VALUE = 1\n")
            (source / ".git").mkdir()
            (source / ".git" / "state").write_text("untracked git state")
            revision = {"content_sha256": workspace_digest(source)}
            staged = stage_snapshot(source, revision, root / "staged")
            self.assertFalse((staged / ".git").exists())
            self.assertEqual((staged / "calculator.py").read_text(), "VALUE = 1\n")
            (source / "calculator.py").write_text("VALUE = 2\n")
            with self.assertRaisesRegex(ValueError, "frozen content digest"):
                stage_snapshot(source, revision, root / "reject")

    def test_capacity_cli_passes_runner_controls_and_cleans_staged_snapshots(self):
        fixture = Path(__file__).resolve().parents[1] / "fixtures" / "pi_modal"
        task_id = "email-normalization-001"
        invocations = []

        def runner(*, task, workspace, model, run_id, max_cost_usd, timeout_seconds):
            self.assertTrue(workspace.is_dir())
            invocations.append((workspace, run_id, max_cost_usd))
            return {"verified": True, "cost_usd": 0.01}

        with tempfile.TemporaryDirectory() as directory:
            snapshots = Path(directory)
            shutil.copytree(fixture / "basic_repo", snapshots / task_id)
            args = make_parser().parse_args([
                "capacity", "--manifest", str(fixture / "manifest.json"), "--snapshots", directory,
                "--base-url", "https://pi-example.modal.run/v1", "--endpoint-domain", "pi-example.modal.run",
                "--model", "qwen38-pi-baseline", "--task-id", task_id, "--waves", "1", "--width", "1",
                "--estimated-episode-usd", "0.10",
            ])
            with patch("pi_modal.__main__._runner", return_value=runner):
                report = _execute(args)
        self.assertEqual(report["measurements"][0]["verified"], 1)
        self.assertEqual(report["budget_usd"], 4)
        self.assertEqual(len(invocations), 1)
        self.assertEqual(invocations[0][2], 0.10)
        self.assertFalse(invocations[0][0].exists())


class _ScriptedCompletions(BaseHTTPRequestHandler):
    def log_message(self, _format, *_arguments):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, request))
        barrier = getattr(self.server, "request_barrier", None)
        if barrier is not None:
            try:
                barrier.wait(timeout=10)
            except threading.BrokenBarrierError:
                self.send_error(500, "The expected parallel requests did not overlap.")
                return
        model = request["model"]
        notes = [str(message.get("content")) for message in request["messages"]]
        tool_seen = any(message.get("role") == "tool" for message in request["messages"])
        hint_seen = any("uppercase" in note for note in notes)
        if hint_seen and not tool_seen:
            delta = {"role": "assistant", "tool_calls": [
                {"index": 0, "id": "call_fixture_write", "type": "function",
                 "function": {"name": "write", "arguments": json.dumps({
                     "path": "example.py", "content": "VALUE = 'READY'\n",
                 })}},
            ]}
            finish = "tool_calls"
        else:
            delta = {"role": "assistant", "content": "Ready for the independent check."}
            finish = "stop"
        chunks = [
            {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
            {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}},
        ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for chunk in chunks:
            chunk.update({"id": "fixture-reply", "object": "chat.completion.chunk", "created": 1, "model": model})
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")


class RealPiWithScriptedModel(unittest.TestCase):
    def _start_server(self):
        if not shutil.which("pi"):
            self.skipTest("Pi CLI is unavailable")
        try:
            server = ThreadingHTTPServer(("127.0.0.1", 0), _ScriptedCompletions)
        except PermissionError:
            self.skipTest("The sandbox does not allow a loopback test server")
        server.requests = []
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def test_four_pi_workers_issue_overlapping_requests(self):
        server = self._start_server()
        server.request_barrier = threading.Barrier(4)
        with tempfile.TemporaryDirectory(prefix="pi-modal-parallel-test-") as directory:
            root = Path(directory)

            def run(index):
                workspace = root / f"workspace-{index}"
                workspace.mkdir()
                client = PiRpcClient(workspace=workspace, model="qwen38-pi-baseline",
                                     base_url=f"http://127.0.0.1:{server.server_port}/v1",
                                     api_key="loopback-test", agent_dir=root / f"agent-{index}",
                                     timeout_seconds=18)
                try:
                    return client.prompt_and_wait(f"Summarize the fixture for worker {index}.")
                finally:
                    client.close()

            with ThreadPoolExecutor(max_workers=4) as workers:
                results = list(workers.map(run, range(4)))
        self.assertTrue(all(result["settled"] for result in results))
        self.assertFalse(server.request_barrier.broken)
        self.assertEqual(len(server.requests), 4)
        for index in range(4):
            self.assertIn(f"worker {index}.", json.dumps(server.requests))

    def test_public_failure_coach_and_final_check_use_one_pi_session(self):
        server = self._start_server()
        with tempfile.TemporaryDirectory(prefix="pi-modal-rpc-test-") as directory:
            root = Path(directory)
            workspace = root / "worker"
            workspace.mkdir()
            (workspace / "example.py").write_text("VALUE = 'ready'\n")
            grader = root / "private.py"
            grader.write_text("# Private fixture check, outside the worker.\n")
            task = {
                "task_id": "uppercase-fixture",
                "prompt": "Fix example.py so that its constant matches the public requirement.",
                "owned_paths": ["example.py"],
                "public_check": ["public-example-check"],
                "verifier": ["python3", "{check_dir}/private.py"],
                "verifier_path": str(grader),
                "verifier_sha256": hashlib.sha256(grader.read_bytes()).hexdigest(),
            }
            coach_evidence = []
            checks = []

            def checker(argv, *, cwd, timeout_seconds):
                checks.append(argv)
                passed = (cwd / "example.py").read_text() == "VALUE = 'READY'\n"
                return {"passed": passed, "exit_code": 0 if passed else 1}

            def coach(payload):
                coach_evidence.append(payload)
                return "The constant must be uppercase."

            result = run_episode(task=task, workspace=workspace,
                                 model="qwen38-pi-released",
                                 base_url=f"http://127.0.0.1:{server.server_port}/v1",
                                 api_key="loopback-test", coach=coach,
                                 check_runner=checker, timeout_seconds=30)
        self.assertTrue(result["verified"], result)
        self.assertFalse(result["first_pass"])
        self.assertTrue(result["coach_used"])
        self.assertEqual(len(coach_evidence), 1)
        self.assertEqual(len(checks), 3)
        self.assertEqual({body["model"] for _, body in server.requests}, {"qwen38-pi-released"})
        self.assertEqual({path for path, _ in server.requests}, {"/v1/chat/completions"})
        self.assertNotIn("private.py", json.dumps(server.requests))


if __name__ == "__main__":
    unittest.main()
