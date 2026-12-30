"""Pure, offline checks for the Pi Modal deployment config and coach input."""

from __future__ import annotations

import datetime as dt
import asyncio
import json
import unittest

from pi_modal.coach import _build_prompt, make_codex_coach
from pi_modal.modal_serving import (
    ALLOWED_PATHS,
    RequestBodyTooLarge,
    ServingConfig,
    issue_inference_lease,
    _read_bounded_body,
    _seconds_until_deadline,
    _model_list,
    _verify_inference_lease,
    _bounded_chat_payload,
    _check_content_length,
    _iter_upstream,
    _send_streaming_request,
    _start_deadline_monitor,
    _open_rpc_stream,
    _iter_rpc_body,
    _vllm_child_env,
)


REV_A = "a" * 40
REV_B = "b" * 40
REV_C = "c" * 40


def valid_env() -> dict[str, str]:
    deadline = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)
    return {
        "PI_MODAL_GPU": "A100-80GB",
        "PI_MODAL_BUDGET_USD": "8",
        "PI_MODAL_RUN_DEADLINE_UTC": deadline.isoformat(),
        "PI_MODAL_BASE_REVISION": REV_A,
        "PI_MODAL_BASELINE_REVISION": REV_B,
        "PI_MODAL_CANDIDATE_REVISION": REV_C,
        "PI_MODAL_CANDIDATE_ADAPTER_REPO": "example/pi-candidate",
        "PI_MODAL_LEASE_SECRET": "offline-test-secret-material-32-bytes-minimum",
        "PI_MODAL_CACHE_VOLUME": "qwen-coding-eval-cache",
    }


class ServingConfigTests(unittest.TestCase):
    def test_requires_immutable_revisions_and_budget(self) -> None:
        env = valid_env()
        config = ServingConfig.from_env(env)
        self.assertEqual(config.gpu, "A100-80GB")
        self.assertEqual(config.max_model_len, 16384)
        self.assertEqual(config.baseline_adapter_repo, "harness-hub/Qwen3.8-27B-pi-adapted")
        self.assertGreater(config.max_gpu_seconds, 0)

    def test_rejects_unknown_gpu_and_mutable_revision(self) -> None:
        env = valid_env()
        env["PI_MODAL_GPU"] = "A100"
        with self.assertRaises(ValueError):
            ServingConfig.from_env(env)
        env = valid_env()
        env["PI_MODAL_CANDIDATE_REVISION"] = "main"
        with self.assertRaises(ValueError):
            ServingConfig.from_env(env)

    def test_fixed_deadline_cannot_exceed_combined_resource_budget(self) -> None:
        env = valid_env()
        env["PI_MODAL_BUDGET_USD"] = "1"
        env["PI_MODAL_RUN_DEADLINE_UTC"] = (
            dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=2)
        ).isoformat()
        with self.assertRaisesRegex(ValueError, "resource budget envelope"):
            ServingConfig.from_env(env)

    def test_vllm_command_freezes_two_aliases_and_pi_flags(self) -> None:
        config = ServingConfig.from_env(valid_env())
        command = config.vllm_command("/frozen/baseline", "/frozen/candidate", "/frozen/base")
        self.assertIn("--enable-lora", command)
        self.assertIn("--max-loras", command)
        self.assertEqual(command[command.index("--max-loras") + 1], "2")
        self.assertEqual(command[command.index("--max-lora-rank") + 1], "32")
        self.assertIn("qwen3_xml", command)
        self.assertIn("qwen3", command)
        self.assertIn('{"enable_thinking":false}', command)
        self.assertTrue(any(config.baseline_alias in item for item in command))
        self.assertTrue(any(config.candidate_alias in item for item in command))
        self.assertEqual(command[command.index("--model") + 1], "/frozen/base")
        self.assertEqual(command[command.index("--served-model-name") + 1], config.base_model)
        self.assertEqual(ALLOWED_PATHS, {"/v1/models", "/v1/chat/completions"})

    def test_b200_defaults_to_sweep_capacity_and_flash_attention(self) -> None:
        env = valid_env()
        env["PI_MODAL_GPU"] = "B200"
        config = ServingConfig.from_env(env)
        self.assertEqual(config.max_num_seqs, 16)
        command = config.vllm_command("/frozen/baseline", None, "/frozen/base")
        self.assertIn("--attention-backend", command)
        self.assertEqual(command[command.index("--attention-backend") + 1], "FLASH_ATTN")

    def test_b200_capacity_can_be_lowered_for_a_short_warmup(self) -> None:
        env = valid_env()
        env["PI_MODAL_GPU"] = "B200"
        env["PI_MODAL_MAX_NUM_SEQS"] = "4"
        self.assertEqual(ServingConfig.from_env(env).max_num_seqs, 4)

    def test_a100_serving_defaults_remain_unchanged(self) -> None:
        config = ServingConfig.from_env(valid_env())
        self.assertEqual(config.max_num_seqs, 8)
        self.assertNotIn("--attention-backend", config.vllm_command("/base", None, "/base"))

    def test_vllm_child_disables_flashinfer_sampler_and_hf_network(self) -> None:
        child_env = _vllm_child_env({"PATH": "/bin", "VLLM_USE_FLASHINFER_SAMPLER": "1"})
        self.assertEqual(child_env["VLLM_USE_FLASHINFER_SAMPLER"], "0")
        self.assertEqual(child_env["HF_HUB_OFFLINE"], "1")
        self.assertEqual(child_env["PATH"], "/bin")

    def test_model_listing_records_immutable_role_and_adapter_identity(self) -> None:
        config = ServingConfig.from_env(valid_env())
        models = _model_list(config)["data"]
        self.assertEqual([item["role"] for item in models], ["baseline", "candidate"])
        self.assertEqual(models[0]["adapter_repo"], config.baseline_adapter_repo)
        self.assertEqual(models[0]["adapter_revision"], REV_B)
        self.assertEqual(models[1]["adapter_repo"], "example/pi-candidate")
        self.assertEqual(models[1]["adapter_revision"], REV_C)
        self.assertEqual(models[0]["base_revision"], models[1]["base_revision"])

    def test_calibration_config_can_omit_candidate_pair(self) -> None:
        env = valid_env()
        env.pop("PI_MODAL_CANDIDATE_ADAPTER_REPO")
        env.pop("PI_MODAL_CANDIDATE_REVISION")
        config = ServingConfig.from_env(env)
        self.assertIsNone(config.candidate_adapter_repo)
        self.assertIsNone(config.candidate_revision)
        command = config.vllm_command()
        self.assertEqual(command[command.index("--max-loras") + 1], "1")
        self.assertEqual(len(_model_list(config)["data"]), 1)

    def test_candidate_repository_and_revision_must_be_paired(self) -> None:
        env = valid_env()
        env.pop("PI_MODAL_CANDIDATE_REVISION")
        with self.assertRaises(ValueError):
            ServingConfig.from_env(env)

    def test_endpoint_lease_is_short_lived_and_model_scoped(self) -> None:
        now = dt.datetime.now(dt.timezone.utc)
        deadline = now + dt.timedelta(hours=1)
        expiry = now + dt.timedelta(minutes=15)
        secret = "s" * 40
        lease = issue_inference_lease(
            secret,
            expiry,
            ["qwen38-pi-baseline"],
            deadline.isoformat(),
        )
        self.assertEqual(lease.model_ids, ("qwen38-pi-baseline",))
        self.assertEqual(
            _verify_inference_lease(
                lease.token, secret, deadline.isoformat(), now_epoch=int(now.timestamp())
            ),
            lease.model_ids,
        )
        self.assertIsNone(
            _verify_inference_lease(
                lease.token + "x", secret, deadline.isoformat(), now_epoch=int(now.timestamp())
            )
        )
        self.assertNotIn(lease.token, repr(lease))

    def test_cpu_gateway_caps_completion_without_changing_alias(self) -> None:
        payload = _bounded_chat_payload(
            json.dumps({"model": "qwen38-pi-baseline", "max_tokens": 9000, "n": 1}).encode(),
            ["qwen38-pi-baseline"],
        )
        self.assertEqual(json.loads(payload), {
            "model": "qwen38-pi-baseline", "max_tokens": 4096, "n": 1,
        })
        self.assertEqual(json.loads(payload)["model"], "qwen38-pi-baseline")

    def test_fixed_deadline_monitor_uses_injectable_termination(self) -> None:
        deadline = dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=0.05)
        terminated = []
        stop, thread = _start_deadline_monitor(
            deadline.isoformat(), terminate=lambda code: terminated.append(code)
        )
        thread.join(timeout=1)
        stop.set()
        self.assertFalse(thread.is_alive())
        self.assertEqual(terminated, [0])

    def test_stream_iterator_yields_all_chunks_before_closing_upstream(self) -> None:
        class MockHttpClient:
            def __init__(self):
                self.closed = False

            def build_request(self, method, url, *, headers, content):
                return method, url, headers, content

            async def send(self, request, *, stream):
                assert stream is True
                return MockUpstream(self)

        class MockUpstream:
            def __init__(self, client):
                self.client = client
                self.closed = False

            async def aiter_raw(self):
                assert not self.client.closed
                yield b"data: one\n\n"
                assert not self.client.closed
                yield b"data: two\n\n"

            async def aclose(self):
                self.closed = True

        client = MockHttpClient()

        async def collect():
            upstream = await _send_streaming_request(
                client,
                "POST",
                "https://workspace--gpu.modal.run/v1/chat/completions",
                headers={"Accept": "text/event-stream"},
                body=b"{}",
            )
            chunks = [chunk async for chunk in _iter_upstream(upstream)]
            self.assertTrue(upstream.closed)
            self.assertFalse(client.closed)
            return chunks

        chunks = asyncio.run(collect())
        self.assertEqual(chunks, [b"data: one\n\n", b"data: two\n\n"])

    def test_modal_rpc_sse_iterator_stays_open_until_all_chunks_are_read(self) -> None:
        class RPC:
            def __init__(self):
                self.closed = False
                self.remote_gen = self

            def aio(self, payload):
                assert payload["model"] == "qwen38-pi-baseline"
                return self

            def __aiter__(self):
                return self

            async def __anext__(self):
                if not hasattr(self, "index"):
                    self.index = 0
                    return {"_pi_modal_meta": True, "status": 200, "headers": {"content-type": "text/event-stream"}}
                self.index += 1
                if self.index == 1:
                    return b"data: one\n\n"
                if self.index == 2:
                    return b"data: two\n\n"
                raise StopAsyncIteration

            async def aclose(self):
                self.closed = True

        class GPU:
            completions = RPC()

        async def collect():
            metadata, iterator = await _open_rpc_stream(
                GPU(), {"model": "qwen38-pi-baseline"}
            )
            self.assertEqual(metadata["status"], 200)
            chunks = [chunk async for chunk in _iter_rpc_body(iterator)]
            self.assertTrue(iterator.closed)
            return chunks

        self.assertEqual(asyncio.run(collect()), [b"data: one\n\n", b"data: two\n\n"])

    def test_request_body_limit_is_checked_before_copying_overflow(self) -> None:
        consumed = []

        async def chunks():
            consumed.append(b"1234")
            yield b"1234"
            consumed.append(b"overflow")
            yield b"overflow"

        with self.assertRaises(RequestBodyTooLarge):
            asyncio.run(_read_bounded_body(chunks(), max_bytes=6))
        self.assertEqual(consumed, [b"1234", b"overflow"])
        with self.assertRaises(RequestBodyTooLarge):
            _check_content_length("100", max_bytes=10)

    def test_deadline_math_accepts_injected_clock(self) -> None:
        config = ServingConfig.from_env(valid_env())
        deadline = dt.datetime.fromisoformat(config.run_deadline_utc)
        self.assertEqual(
            _seconds_until_deadline(config, now=deadline - dt.timedelta(seconds=60)),
            60,
        )


class CoachInputTests(unittest.TestCase):
    def test_prompt_accepts_workflow_shape_and_redacts_secrets(self) -> None:
        prompt = _build_prompt({
            "task": {"prompt": "Fix bug", "owned_paths": ["src/a.py"]},
            "changed_files": [{"path": "src/a.py", "content": "token=supersecret\nfix"}],
            "public_feedback": {"passed": False, "stderr": "public failure"},
        }, 8000)
        self.assertIn("Fix bug", prompt)
        self.assertIn("public failure", prompt)
        self.assertIn("[REDACTED]", prompt)
        self.assertNotIn("supersecret", prompt)

    def test_callable_is_lazy_and_preserves_unknown_cost(self) -> None:
        coach = make_codex_coach(executable="/not/a/codex", timeout_seconds=1)
        self.assertIsNone(coach({"task": "no invocation"}))
        self.assertEqual(coach.last_usage["status"], "unknown")
        self.assertIsNone(coach.last_cost_usd)


if __name__ == "__main__":
    unittest.main()
