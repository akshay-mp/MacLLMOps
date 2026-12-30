import tempfile
import threading
import time
import unittest
import json
from pathlib import Path
from unittest.mock import patch

from harness.coding_replay import (
    ReplayJob,
    _capacity_fingerprint,
    _request_metrics,
    _seed_capsule,
    _select_width,
    _worker,
    _generation_overlap,
    default_replay_jobs,
    verify_coding_capacity,
)


class CodingReplayTests(unittest.TestCase):
    def make_job(self, job_id="answer"):
        files = {
            "package/__init__.py": "from .core import answer\n",
            "package/core.py": "def answer():\n    raise NotImplementedError\n",
        }

        def verify(root):
            source = (root / "package/core.py").read_text()
            return {"passed": "return 42" in source}

        return ReplayJob(
            id=job_id,
            prompt="Implement answer() so it returns 42.",
            files=files,
            writable_paths=tuple(files),
            verify=verify,
        )

    def profile(self, state):
        return {
            "model": "fake-model",
            "runtime": "fake-runtime",
            "runtime_version": "1",
            "context_limit": 4096,
            "verified_input_budget": 2048,
            "output_cap": 512,
            "max_slots": 2,
            "capacity_cache_dir": str(state / "profiles"),
        }

    def test_selects_two_only_after_verified_overlap_and_goodput_gain(self):
        active = 0
        lock = threading.Lock()
        received_ownership = []

        def session(role, prompt, capsule, *, owned_paths):
            received_ownership.append(owned_paths)
            nonlocal active
            with lock:
                active += 1
                concurrent = active
            started = time.monotonic()
            time.sleep(0.02)
            (capsule / "package/core.py").write_text(
                "def answer():\n    return 42\n"
            )
            ended = time.monotonic()
            with lock:
                active -= 1
            return {
                "model_requests": 1,
                "tool_calls": 2,
                "input_tokens": 50,
                "output_tokens": 12,
                "generation_start_monotonic": started,
                "generation_end_monotonic": ended,
                "peak_concurrent": concurrent,
            }

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = verify_coding_capacity(
                session,
                self.profile(root),
                root / "run",
                jobs=[self.make_job(f"answer-{index}") for index in range(4)],
                proposed_width=2,
                repeats=2,
            )
            self.assertEqual(result["effective_worker_count"], 2)
            self.assertNotEqual(result["invocation_id"], "")
            self.assertEqual(result["highest_verified_width"], 2)
            self.assertTrue(received_ownership)
            self.assertTrue(all(set(paths) == set(self.make_job().writable_paths)
                                for paths in received_ownership))
            self.assertTrue(
                all(
                    run["streamed_generation_overlap_verified"]
                    for run in result["widths"]["2"]
                )
            )
            repeated = verify_coding_capacity(
                session,
                self.profile(root),
                root / "run",
                jobs=[self.make_job(f"answer-{index}") for index in range(4)],
                proposed_width=2,
                repeats=2,
            )
            self.assertEqual(repeated["cache_status"], "reused_after_warm_probe")
            self.assertNotEqual(result["invocation_id"], repeated["invocation_id"])

    def test_falls_back_to_serial_when_candidate_regresses(self):
        calls = 0

        def session(role, prompt, capsule):
            nonlocal calls
            calls += 1
            if calls % 2:
                (capsule / "package/core.py").write_text(
                    "def answer():\n    return 42\n"
                )
            else:
                (capsule / "package/core.py").write_text(
                    "def answer():\n    return 0\n"
                )
            now = time.monotonic()
            return {
                "model_requests": 1,
                "tool_calls": 1,
                "generation_start_monotonic": now,
                "generation_end_monotonic": now + 0.01,
            }

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = verify_coding_capacity(
                session,
                self.profile(root),
                root / "run",
                jobs=[self.make_job()],
                proposed_width=2,
                repeats=1,
            )
            self.assertEqual(result["effective_worker_count"], 1)
            self.assertEqual(result["highest_verified_width"], 1)

    def test_selects_serial_when_it_is_within_ten_percent_of_best_rate(self):
        self.assertEqual(_select_width({1: 100.0, 2: 105.0}), 1)

    def test_cache_fingerprint_covers_tasks_verifiers_repeats_and_width_cap(self):
        with tempfile.TemporaryDirectory() as temporary:
            profile = self.profile(Path(temporary))
            first_job = self.make_job()
            first, jobs_id = _capacity_fingerprint(profile, [first_job], 2, 2, 2)
            changed_prompt = ReplayJob(
                id=first_job.id,
                prompt=first_job.prompt + " Change the task.",
                files=first_job.files,
                writable_paths=first_job.writable_paths,
                verify=first_job.verify,
            )
            changed_job, _ = _capacity_fingerprint(profile, [changed_prompt], 2, 2, 2)
            changed_repeats, _ = _capacity_fingerprint(profile, [first_job], 3, 2, 2)
            changed_width, _ = _capacity_fingerprint(profile, [first_job], 2, 2, 1)
            self.assertNotEqual(first, changed_job)
            self.assertNotEqual(first, changed_repeats)
            self.assertNotEqual(first, changed_width)
            self.assertEqual(jobs_id, _capacity_fingerprint(profile, [first_job], 2, 2, 2)[1])

    def test_default_replay_runs_verifier_through_shared_frozen_runner(self):
        job = default_replay_jobs()[0]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capsule = root / "snapshot"
            _seed_capsule(job, capsule)
            expected = {"passed": False, "execution_error": False, "evidence": {"sandboxed": True}}
            with patch("harness.coding_replay.run_frozen_check", return_value=expected) as runner:
                result = job.verify(capsule)
            runner.assert_called_once()
            self.assertEqual(result, expected)

    def test_real_frozen_runner_accepts_implemented_and_rejects_seeded_fixture(self):
        job = next(job for job in default_replay_jobs() if job.id == "progress")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            broken = root / "broken"
            _seed_capsule(job, broken)
            broken_result = job.verify(broken)
            self.assertFalse(broken_result["passed"])
            self.assertFalse(broken_result.get("execution_error"))

            implemented = root / "implemented"
            _seed_capsule(job, implemented)
            (implemented / "progress/core.py").write_text(
                "def clamp_progress(value):\n"
                "    return float(min(1.0, max(0.0, value)))\n",
                encoding="utf-8",
            )
            implemented_result = job.verify(implemented)
            self.assertTrue(implemented_result["passed"], implemented_result)
            self.assertTrue(implemented_result["evidence"]["sandboxed"])
            self.assertEqual(implemented_result["evidence"]["network"], "denied")

    def test_per_request_budgets_flag_any_oversized_model_request(self):
        def session(role, prompt, capsule):
            (capsule / "package/core.py").write_text("def answer():\n    return 42\n")
            now = time.monotonic()
            return {
                "requests": [
                    {
                        "request_id": "a", "status": "completed",
                        "estimated_input_tokens": 50, "requested_output_tokens": 64,
                        "reported_output_tokens": 20, "elapsed_seconds": 0.2,
                        "first_byte_at": now, "ended_at": now + 0.1,
                    },
                    {
                        "request_id": "b", "status": "completed",
                        "estimated_input_tokens": 120, "requested_output_tokens": 64,
                        "reported_output_tokens": 20, "elapsed_seconds": 0.2,
                        "first_byte_at": now, "ended_at": now + 0.1,
                    },
                ],
                "tool_calls": 1,
            }

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = _worker(
                session, self.make_job(), root / "worker", repeat=1, width=1,
                max_attempts=1, gate=None,
                budgets={
                    "verified_input_budget": 100,
                    "verified_output_budget": 64,
                    "output_cap": 512,
                },
            )
            attempt = result["attempts"][0]
            self.assertFalse(attempt["accepted"])
            self.assertEqual(attempt["model_requests"], 2)
            self.assertEqual(attempt["budget_violations"], ["verified_input_budget_exceeded"])

    def test_does_not_select_serial_when_serial_replay_fails(self):
        def session(role, prompt, capsule):
            now = time.monotonic()
            return {
                "generation_start_monotonic": now,
                "generation_end_monotonic": now + 0.01,
            }

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir = root / "run"
            with self.assertRaisesRegex(RuntimeError, "serial coding replay failed"):
                verify_coding_capacity(
                    session,
                    self.profile(root),
                    run_dir,
                    jobs=[self.make_job()],
                    proposed_width=1,
                    repeats=1,
                )
            failure_files = list((run_dir / "invocations").glob("*/failure.json"))
            self.assertEqual(len(failure_files), 1)
            failure = json.loads(failure_files[0].read_text())
            self.assertEqual(failure["failed_jobs"], ["answer"])
            self.assertTrue({
                "elapsed_seconds", "model_requests", "tool_calls", "retries",
                "human_interventions",
            }.issubset(failure["metrics"]))

    def test_rejects_changes_outside_the_worker_allowlist(self):
        def session(role, prompt, capsule):
            (capsule / "package/core.py").write_text(
                "def answer():\n    return 42\n"
            )
            (capsule / "unexpected.txt").write_text("changed")
            now = time.monotonic()
            return {
                "generation_start_monotonic": now,
                "generation_end_monotonic": now + 0.01,
            }

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            attempt = _worker(
                session, self.make_job(), root / "worker", repeat=1, width=1,
                max_attempts=1, gate=None, budgets={},
            )
            attempt = attempt["attempts"][0]
            self.assertFalse(attempt["accepted"])
            self.assertEqual(attempt["outside_allowlist"], ["unexpected.txt"])

    def test_rejects_duplicate_job_ids_before_starting_workers(self):
        def session(*args):
            raise AssertionError("duplicate ids must fail before dispatch")

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "ids must be unique"):
                verify_coding_capacity(
                    session,
                    self.profile(root),
                    root / "run",
                    jobs=[self.make_job(), self.make_job()],
                    proposed_width=2,
                    repeats=1,
                )

    def test_overlap_requires_a_common_interval_for_the_full_width(self):
        pairwise_only = [
            {"generation_start_monotonic": 0, "generation_end_monotonic": 4, "streamed": True},
            {"generation_start_monotonic": 3, "generation_end_monotonic": 10, "streamed": True},
            {"generation_start_monotonic": 9, "generation_end_monotonic": 12, "streamed": True},
        ]
        common = [
            {"generation_start_monotonic": 0, "generation_end_monotonic": 10, "streamed": True},
            {"generation_start_monotonic": 5, "generation_end_monotonic": 15, "streamed": True},
            {"generation_start_monotonic": 9, "generation_end_monotonic": 20, "streamed": True},
        ]
        self.assertFalse(_generation_overlap(pairwise_only, 3))
        self.assertTrue(_generation_overlap(common, 3))

    def test_gateway_streamed_flag_controls_overlap_even_when_buffered_has_timestamps(self):
        def worker_request(streamed, request_id):
            return _request_metrics({
                "requests": [{
                    "request_id": request_id,
                    "status": "completed",
                    "streamed": streamed,
                    "started_at": 10.0,
                    "first_byte_at": 11.0,
                    "ended_at": 20.0,
                    "observed_first_byte_seconds": 1.0,
                    "elapsed_seconds": 10.0,
                    "estimated_input_tokens": 10,
                    "requested_output_tokens": 20,
                    "reported_output_tokens": 15,
                }],
                "generation_intervals": [{
                    "request_id": request_id,
                    "started_at": 10.0,
                    "first_byte_at": 11.0,
                    "ended_at": 20.0,
                    "generation_interval_seconds": 9.0 if streamed else None,
                }],
            }, duration=10.0)

        first_streamed = worker_request(True, "stream-a")
        second_streamed = worker_request(True, "stream-b")
        buffered = worker_request(False, "buffered")
        self.assertTrue(first_streamed[0]["streamed"])
        self.assertFalse(buffered[0]["streamed"])
        self.assertTrue(_generation_overlap([
            {"requests": first_streamed}, {"requests": second_streamed}
        ], 2))
        self.assertFalse(_generation_overlap([
            {"requests": first_streamed}, {"requests": buffered}
        ], 2))

    def test_default_replay_prompts_reference_their_owned_package_paths(self):
        for job in default_replay_jobs():
            package_path = next(path for path in job.files if path.endswith("/__init__.py"))
            expected = package_path.rsplit("/", 1)[0]
            self.assertIn(f"{expected}/__init__.py", job.prompt)
            self.assertEqual(set(job.files), set(job.writable_paths))

    def test_csv_replay_package_does_not_shadow_standard_library(self):
        job = next(job for job in default_replay_jobs() if job.id == "csv")
        self.assertIn("csv_totals/__init__.py", job.files)
        self.assertIn("csv_totals/__init__.py", job.prompt)
        self.assertNotIn("csv/__init__.py", job.files)
        with tempfile.TemporaryDirectory() as temporary:
            capsule = Path(temporary) / "capsule"
            _seed_capsule(job, capsule)
            (capsule / "csv_totals/core.py").write_text(
            "import csv\n"
            "from io import StringIO\n"
            "def column_totals(text):\n"
            "    rows = csv.reader(StringIO(text))\n"
            "    header = next(rows)\n"
            "    totals = {name: 0 for name in header[1:]}\n"
            "    for row in rows:\n"
            "        for index, name in enumerate(header[1:], 1):\n"
            "            totals[name] += int(row[index])\n"
            "    return totals\n"
            )
            result = job.verify(capsule)
            self.assertTrue(result["passed"], result)

    def test_duration_prompt_specifies_separator(self):
        job = next(job for job in default_replay_jobs() if job.id == "duration")
        self.assertIn("separated by one space", job.prompt)

    def test_budget_reduction_reuses_cache_only_after_actual_usage_and_warm_pass(self):
        active = 0
        lock = threading.Lock()
        calls = []

        def session(role, prompt, capsule):
            nonlocal active
            with lock:
                active += 1
            try:
                calls.append(prompt)
                time.sleep(0.015)
                (capsule / "package/core.py").write_text(
                    "def answer():\n    return 42\n"
                )
                now = time.monotonic()
                return {
                    "requests": [{
                        "request_id": str(len(calls)), "status": "completed",
                        "streamed": True, "started_at": now,
                        "first_byte_at": now + 0.001, "ended_at": now + 0.01,
                        "estimated_input_tokens": 50,
                        "requested_output_tokens": (
                            16 if "Maximum output: 16 tokens" in prompt else 64
                        ),
                        "reported_output_tokens": 12,
                        "elapsed_seconds": 0.01,
                    }],
                    "generation_intervals": [],
                    "tool_calls": 1,
                }
            finally:
                with lock:
                    active -= 1

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = self.profile(root)
            profile["verified_output_budget"] = 64
            jobs = [self.make_job("answer-a"), self.make_job("answer-b")]
            first = verify_coding_capacity(
                session, profile, root / "run", jobs=jobs,
                proposed_width=2, repeats=1,
            )
            self.assertEqual(first["effective_worker_count"], 2)
            calls.clear()
            narrowed = dict(profile, verified_input_budget=100, verified_output_budget=16)
            reused = verify_coding_capacity(
                session, narrowed, root / "run", jobs=jobs,
                proposed_width=2, repeats=1,
            )
            self.assertEqual(reused["cache_status"], "reused_after_warm_probe")
            self.assertEqual(reused["metrics_scope"], "historical_full_capacity_replay")
            self.assertEqual(reused["cache_validation_probe"]["scope"],
                             "current_invocation_cache_warm_probe")
            self.assertEqual(reused["cache_validation_probe"]["metrics"]["model_requests"], 2)
            self.assertEqual(reused["cache_validation_probe"]["metrics"]["tool_calls"], 2)
            self.assertEqual(reused["cache_validation_probe"]["metrics"]["retries"], 0)
            self.assertEqual(reused["cache_validation_probe"]["metrics"]["human_interventions"], 0)
            self.assertEqual(len(calls), 2)
            self.assertTrue(all("Maximum output: 16 tokens" in prompt for prompt in calls))
            self.assertEqual(reused["budgets"]["verified_input_budget"], 100)
            self.assertEqual(reused["budgets"]["verified_output_budget"], 16)
            current_fingerprint, _ = _capacity_fingerprint(
                narrowed, jobs, repeats=1, attempts=2, proposed_width_cap=2
            )
            self.assertEqual(reused["profile_fingerprint"], current_fingerprint)
            self.assertEqual(reused["profile"]["verified_output_budget"], 16)
            self.assertEqual(reused["prior_profile_fingerprint"], first["profile_fingerprint"])

            calls.clear()
            reused_again = verify_coding_capacity(
                session, narrowed, root / "run", jobs=jobs,
                proposed_width=2, repeats=1,
            )
            self.assertEqual(reused_again["cache_status"], "reused_after_warm_probe")
            self.assertEqual(reused_again["profile_fingerprint"], current_fingerprint)
            self.assertEqual(reused_again["prior_profile_fingerprint"], first["profile_fingerprint"])
            self.assertEqual(len(calls), 2)
            self.assertTrue(all("Maximum output: 16 tokens" in prompt for prompt in calls))

    def test_failed_cache_warm_metrics_and_attempts_survive_cold_replay(self):
        calls = 0

        def session(role, prompt, capsule):
            nonlocal calls
            calls += 1
            if calls == 1 or calls >= 4:
                (capsule / "package/core.py").write_text(
                    "def answer():\n    return 42\n"
                )
            now = time.monotonic()
            return {
                "requests": [{
                    "request_id": str(calls), "status": "completed",
                    "streamed": True, "started_at": now,
                    "first_byte_at": now + 0.001, "ended_at": now + 0.01,
                    "estimated_input_tokens": 50,
                    "requested_output_tokens": 64,
                    "reported_output_tokens": 12,
                    "elapsed_seconds": 0.01,
                }],
                "tool_calls": 1,
            }

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = self.profile(root)
            profile["verified_output_budget"] = 64
            first = verify_coding_capacity(
                session, profile, root / "run", jobs=[self.make_job()],
                proposed_width=1, repeats=1,
            )
            self.assertEqual(first["metrics_scope"], "current_invocation_full_capacity_replay")
            result = verify_coding_capacity(
                session, profile, root / "run", jobs=[self.make_job()],
                proposed_width=1, repeats=1,
            )
            warm = result["cache_validation_probe"]
            self.assertEqual(warm["status"], "failed")
            self.assertEqual(warm["failure_reason"], "warm_probe_jobs_not_all_accepted")
            self.assertEqual(warm["metrics"]["model_requests"], 2)
            self.assertEqual(warm["metrics"]["tool_calls"], 2)
            self.assertEqual(warm["metrics"]["retries"], 1)
            self.assertEqual(warm["metrics"]["human_interventions"], 0)
            self.assertEqual(len(warm["cohort"]["attempts"][0]["attempts"]), 2)
            self.assertEqual(result["metrics_scope"], "current_invocation_full_capacity_replay")
            self.assertEqual(result["metrics"]["model_requests"], 1)
            self.assertEqual(result["metrics"]["retries"], 0)

    def test_budget_reduction_cold_replays_when_cached_usage_is_missing_or_too_large(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = self.profile(root)
            profile["verified_output_budget"] = 64

            def session(role, prompt, capsule):
                (capsule / "package/core.py").write_text(
                    "def answer():\n    return 42\n"
                )
                return {"tool_calls": 1}

            jobs = [self.make_job("answer-a"), self.make_job("answer-b")]
            first = verify_coding_capacity(
                session, profile, root / "run", jobs=jobs,
                proposed_width=2, repeats=2,
            )
            narrowed = dict(profile, verified_output_budget=8)
            # The cached record has no per-request usage, so it cannot justify
            # reuse even though the accepted workflow looked functionally sound.
            calls = 0

            def measured_session(role, prompt, capsule):
                nonlocal calls
                calls += 1
                (capsule / "package/core.py").write_text(
                    "def answer():\n    return 42\n"
                )
                now = time.monotonic()
                return {
                    "requests": [{
                        "request_id": "new", "status": "completed",
                        "estimated_input_tokens": 50,
                        "requested_output_tokens": 8,
                        "reported_output_tokens": 4,
                        "elapsed_seconds": 0.01,
                    }],
                    "tool_calls": 1,
                }

            refreshed = verify_coding_capacity(
                measured_session, narrowed, root / "run", jobs=jobs,
                proposed_width=2, repeats=2,
            )
            self.assertNotEqual(refreshed["cache_status"], "reused_after_warm_probe")
            self.assertGreater(calls, 2)


if __name__ == "__main__":
    unittest.main()
