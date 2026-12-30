from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from harness import calibration


def _profile(**overrides):
    profile = {
        "name": "test-model",
        "base_url": "http://127.0.0.1:9000/v1",
        "model": "local/test",
        "context_limit": 8192,
        "output_cap": 128,
        "max_slots": 2,
        "runtime": {"name": "fake"},
        "fingerprint": {"revision": "a"},
        "concurrency_levels": [1, 2],
        "input_buckets": [32],
        "output_probe_tokens": [8],
        "repeats": 1,
        "request_timeout": 1,
    }
    profile.update(overrides)
    return profile


def _fake_stream(profile, *, prompt, marker, max_tokens, barrier=None,
                 tool_probe=False, timeout=90):
    if barrier is not None:
        barrier.wait(timeout=timeout)
    if tool_probe:
        return {
            "marker": marker,
            "content": "",
            "tool_calls": [
                {"name": "record_result", "arguments": {"marker": marker}}
            ],
            "prompt_tokens": 12,
            "completion_tokens": 4,
            "finish_reason": "tool_calls",
            "request_started_monotonic": 1.0,
            "first_output_monotonic": 1.1,
            "request_ended_monotonic": 1.4,
            "ttft_seconds": 0.1,
            "end_to_end_seconds": 0.4,
            "tpot_seconds": 0.1,
            "decode_tokens_per_second": 10.0,
            "stream_events": 1,
            "error": None,
        }

    if prompt.startswith("Return exactly "):
        sequence = prompt.split("Return exactly ", 1)[1].split(".", 1)[0]
        content = sequence
        completion_tokens = max(6, len(content.split()))
    elif "three unique labels" in prompt:
        content = f"HEAD_{marker} MID_{marker} TAIL_{marker}"
        completion_tokens = max(6, len(content.split()))
    else:
        content = marker
        completion_tokens = 6
    return {
        "marker": marker,
        "content": content,
        "tool_calls": [],
        "prompt_tokens": 48,
        "completion_tokens": completion_tokens,
        "finish_reason": "stop",
        "request_started_monotonic": 1.0,
        "first_output_monotonic": 1.1,
        "request_ended_monotonic": 1.5,
        "ttft_seconds": 0.1,
        "end_to_end_seconds": 0.5,
        "tpot_seconds": 0.08,
        "decode_tokens_per_second": 12.5,
        "stream_events": 2,
        "error": None,
    }


class CalibrationTests(unittest.TestCase):
    def test_absent_reasoning_effort_preserves_legacy_cache_fingerprint(self):
        legacy = calibration._fingerprint(_profile())
        configured = calibration._fingerprint(_profile(reasoning_effort="none"))

        self.assertNotIn("reasoning_effort", legacy)
        self.assertEqual(configured["reasoning_effort"], "none")

    def test_optional_tool_probe_cap_changes_only_configured_profile_identity(self):
        legacy = calibration._profile_id(calibration._fingerprint(_profile()))
        configured = calibration._profile_id(calibration._fingerprint(
            _profile(tool_probe_output_tokens=512, seed=0,
                     output_probe_tokens_per_integer=8)
        ))
        self.assertNotEqual(legacy, configured)
        self.assertNotIn("tool_probe_output_tokens", calibration._fingerprint(_profile()))
        self.assertNotIn("seed", calibration._fingerprint(_profile()))

    def test_output_probe_density_is_profiled_and_keeps_full_integrity_contract(self):
        prompt, count = calibration._sequence_probe(512, "O512_ZXQ", 8)
        self.assertEqual(count, 64)
        self.assertIn("HO512_ZXQ", prompt)
        self.assertIn("TO512_ZXQ", prompt)
        self.assertEqual(calibration._sequence_probe(512, "O512_ZXQ")[1], 102)

        def complete_probe(profile, *, prompt, marker, max_tokens, **kwargs):
            requested = int(marker[1:-4])
            probe, _ = calibration._sequence_probe(
                requested, marker,
                int(profile.get("output_probe_tokens_per_integer", 5)),
            )
            content = probe.removeprefix("Return exactly ").removesuffix(".")
            return {
                "content": content, "error": None, "finish_reason": "stop",
                "completion_tokens": 300, "prompt_tokens": 40,
            }

        with patch.object(calibration, "_stream_request", side_effect=complete_probe):
            result = calibration._run_output_probe(
                _profile(output_probe_tokens_per_integer=8), 512, 1
            )
        self.assertTrue(result["integrity_ok"])
        self.assertEqual(result["verified_generated_tokens"], 300)

    def test_model_specific_tool_probe_allowance_is_respected_and_capped(self):
        with patch.object(calibration, "_stream_request", return_value={}) as request:
            calibration._probe_tool(
                _profile(output_cap=2048, tool_probe_output_tokens=512), "MARK", 1
            )
            self.assertEqual(request.call_args.kwargs["max_tokens"], 512)
            calibration._probe_tool(
                _profile(output_cap=128, tool_probe_output_tokens=512), "MARK", 1
            )
            self.assertEqual(request.call_args.kwargs["max_tokens"], 128)
            calibration._probe_tool(_profile(), "MARK", 1)
            self.assertEqual(request.call_args.kwargs["max_tokens"], 64)

    def test_splash_style_sse_tool_fragments_and_finish_chunk_are_parsed(self):
        class FakeResponse:
            def __init__(self, events):
                self.lines = [
                    ("data: " + json.dumps(event) + "\n\n").encode()
                    for event in events
                ] + [b"data: [DONE]\n\n"]

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def __iter__(self):
                return iter(self.lines)

        def choice(delta, finish_reason=None):
            return {"choices": [{"index": 0, "delta": delta,
                                  "finish_reason": finish_reason}]}

        events = [
            choice({"reasoning_content": "private planning"}),
            choice({"tool_calls": [{"index": 0, "id": "call_1",
                                     "function": {"name": "record_result"}}]}),
            choice({"tool_calls": [{"index": 0, "function": {"arguments": "{"}}]}),
            choice({"tool_calls": [{"index": 0, "function": {"arguments": '"marker":'}}]}),
            choice({"tool_calls": [{"index": 0, "function": {"arguments": '"SSE_MARK"}'}}]}),
            choice({}, "tool_calls"),
            {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 31}},
        ]
        with patch.object(calibration, "urlopen", return_value=FakeResponse(events)):
            result = calibration._stream_request(
                _profile(), prompt="probe", marker="SSE_MARK", max_tokens=512,
                tool_probe=True,
            )
        self.assertEqual(result["finish_reason"], "tool_calls")
        self.assertEqual(result["tool_calls"], [
            {"name": "record_result", "arguments": {"marker": "SSE_MARK"}}
        ])
        self.assertEqual(result["completion_tokens"], 31)
        self.assertEqual(result["reasoning_content"], "private planning")
        self.assertEqual(len(result["raw_sse_events"]), len(events))

    def test_context_probe_does_not_reveal_anchors_and_requires_spaced_labels(self):
        prompt = calibration._context_prompt(512, "CHECK")
        instruction = prompt.splitlines()[0]
        self.assertNotIn("HEAD_CHECK", instruction)
        self.assertNotIn("MID_CHECK", instruction)
        self.assertNotIn("TAIL_CHECK", instruction)
        self.assertEqual(prompt.count("HEAD_CHECK"), 1)
        self.assertEqual(prompt.count("MID_CHECK"), 1)
        self.assertEqual(prompt.count("TAIL_CHECK"), 1)

    def test_calibrates_saves_measurements_and_returns_verified_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(calibration, "_stream_request", side_effect=_fake_stream),
                patch.object(calibration, "_resource_sample", return_value={
                    "platform": "test", "swap_used_mb": 3.0, "memory_pressure": None
                }),
            ):
                result = calibration.calibrate(_profile(), Path(directory))

            self.assertIn(result["recommended_concurrency"], result["stable_concurrency"])
            self.assertEqual(result["max_verified_concurrency"], 2)
            self.assertEqual(result["max_verified_input_tokens"], 48)
            self.assertEqual(result["input_budget_tokens"], 48)
            self.assertEqual(result["max_verified_output_probe_tokens"], 6)
            self.assertEqual(result["cache_status"], "calibrated")
            self.assertEqual(set(result["goodput_targets_ms"]), {"32"})
            saved = Path(directory, "profiles", result["profile_id"] + ".json")
            self.assertTrue(saved.is_file())

    def test_reuses_cached_profile_after_live_tool_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(calibration, "_stream_request", side_effect=_fake_stream),
                patch.object(calibration, "_resource_sample", return_value={
                    "platform": "test", "swap_used_mb": 1.0, "memory_pressure": None
                }),
            ):
                first = calibration.calibrate(_profile(), Path(directory))

            with patch.object(calibration, "_stream_request", side_effect=_fake_stream) as probe:
                second = calibration.calibrate(_profile(), Path(directory))

            self.assertEqual(probe.call_count, 1 + 2 * first["recommended_concurrency"])
            self.assertEqual(second["profile_id"], first["profile_id"])
            self.assertEqual(second["cache_status"], "validated_reused")
            self.assertTrue(second["validation_probe"]["success"])
            self.assertTrue(second["validation_probe"]["within_cached_budgets"])
            self.assertEqual(second["validation_probe"]["output_probes"], 1)
            self.assertEqual(second["validation_probe"]["input_class_requests"],
                             first["recommended_concurrency"])

    def test_cached_output_budget_tightens_after_complete_shorter_output_probe(self):
        profile = _profile(output_cap=2048, output_probe_tokens=[1536])
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            with (
                patch.object(calibration, "_stream_request", side_effect=_fake_stream),
                patch.object(calibration, "_resource_sample", return_value={
                    "platform": "test", "swap_used_mb": 1.0, "memory_pressure": None
                }),
            ):
                first = calibration.calibrate(profile, state)

            cache_path = state / "profiles" / f"{first['profile_id']}.json"
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            cached["verified_output_budget"] = 1177
            cached["output_budget_tokens"] = 1177
            cached["max_verified_output_probe_tokens"] = 1177
            cached["measured_output_probes"]["1536"]["reported_completion_tokens"] = 1177
            cache_path.write_text(json.dumps(cached), encoding="utf-8")

            with (
                patch.object(calibration, "_stream_request", side_effect=_fake_stream) as request,
                patch.object(calibration, "_run_output_probe", return_value={
                    "integrity_ok": True,
                    "completion_tokens": 1173,
                    "finish_reason": "stop",
                }),
            ):
                reused = calibration.calibrate(profile, state)

            self.assertEqual(reused["cache_status"], "validated_reused")
            self.assertEqual(reused["verified_output_budget"], 1173)
            self.assertEqual(reused["validation_probe"]["fresh_output_ceiling"], 1173)
            self.assertEqual(reused["measured_output_probes"]["1536"][
                "reported_completion_tokens"
            ], 1173)
            self.assertEqual(request.call_count, 2 * first["recommended_concurrency"])

    def test_output_probe_marker_shape_is_stable_between_runs(self):
        with patch.object(calibration, "_stream_request", side_effect=_fake_stream) as request:
            calibration._run_output_probe(_profile(), 64, 1)
            calibration._run_output_probe(_profile(), 64, 1)

        self.assertEqual(request.call_args_list[0].kwargs["marker"], "O64_ZXQ")
        self.assertEqual(
            request.call_args_list[0].kwargs["prompt"],
            request.call_args_list[1].kwargs["prompt"],
        )

    def test_runtime_change_creates_a_distinct_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(calibration, "_stream_request", side_effect=_fake_stream),
                patch.object(calibration, "_resource_sample", return_value={
                    "platform": "test", "swap_used_mb": None, "memory_pressure": None
                }),
            ):
                first = calibration.calibrate(_profile(), Path(directory))
                changed = calibration.calibrate(
                    _profile(runtime={"name": "other"}), Path(directory)
                )

            self.assertNotEqual(first["profile_id"], changed["profile_id"])
            self.assertEqual(len(list(Path(directory, "profiles").glob("*.json"))), 2)

    def test_serial_latency_slos_are_measured_for_every_input_class(self):
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(calibration, "_stream_request", side_effect=_fake_stream),
                patch.object(calibration, "_resource_sample", return_value={
                    "platform": "test", "swap_used_mb": None, "memory_pressure": None
                }),
            ):
                result = calibration.calibrate(
                    _profile(input_buckets=[32, 64]), Path(directory)
                )

            self.assertEqual(set(result["goodput_targets_ms"]), {"32", "64"})
            self.assertEqual(set(result["serial_latency_medians_seconds"]), {"32", "64"})

    def test_rejects_endpoint_that_is_not_an_v1_api_root(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "end in /v1"):
                calibration.calibrate(
                    _profile(base_url="http://127.0.0.1:9000"),
                    Path(directory),
                )

    def test_fails_when_function_arguments_are_malformed(self):
        with tempfile.TemporaryDirectory() as directory:
            def invalid_tool(*args, **kwargs):
                result = _fake_stream(*args, **kwargs)
                if kwargs.get("tool_probe"):
                    result["tool_calls"][0]["arguments"] = {"wrong": "value"}
                return result

            with patch.object(calibration, "_stream_request", side_effect=invalid_tool):
                with self.assertRaisesRegex(RuntimeError, "valid arguments"):
                    calibration.calibrate(_profile(), Path(directory))


if __name__ == "__main__":
    unittest.main()
