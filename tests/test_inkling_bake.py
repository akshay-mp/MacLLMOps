"""Offline unit tests for pi_modal.inkling_bake."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest

from pi_modal.inkling_bake import (
    A100_ALL_IN_USD_PER_HOUR,
    MAX_GPU_TIMEOUT_SECONDS,
    OUTPUT_VOLUME_NAME,
    PI_RUN_PREFIX,
    build_coding_calibration_text,
    format_execution_command,
    format_local_run_instructions,
    validate_bake_config,
)


class InklingBakeTests(unittest.TestCase):
    def test_validate_bake_config_defaults_and_timeout_math(self) -> None:
        cfg = validate_bake_config(checkpoint=200, quant="Q6_K", budget_usd=8.0)
        self.assertEqual(cfg["checkpoint"], 200)
        self.assertEqual(cfg["quant"], "Q6_K")
        self.assertEqual(cfg["checkpoint_subpath"], f"{PI_RUN_PREFIX}/checkpoint-200")
        self.assertEqual(cfg["output_filename"], "Inkling-2-Mini-pi-ckpt200-Q6_K.gguf")
        expected_seconds = min(
            MAX_GPU_TIMEOUT_SECONDS,
            int(8.0 / (A100_ALL_IN_USD_PER_HOUR / 3600.0)),
        )
        self.assertEqual(cfg["max_gpu_seconds"], expected_seconds)

    def test_validate_bake_config_caps_timeout_at_max(self) -> None:
        cfg = validate_bake_config(checkpoint=110, quant="Q8_0", budget_usd=20.0)
        self.assertEqual(cfg["max_gpu_seconds"], MAX_GPU_TIMEOUT_SECONDS)

    def test_validate_bake_config_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            validate_bake_config(checkpoint=999, quant="Q6_K", budget_usd=8.0)
        with self.assertRaises(ValueError):
            validate_bake_config(checkpoint=200, quant="Q4_0", budget_usd=8.0)
        with self.assertRaises(ValueError):
            validate_bake_config(checkpoint=200, quant="Q6_K", budget_usd=0.0)
        with self.assertRaises(ValueError):
            validate_bake_config(checkpoint=200, quant="Q6_K", budget_usd=25.0)

    def test_custom_checkpoint_path_override(self) -> None:
        cfg = validate_bake_config(
            checkpoint=200,
            quant="Q6_K",
            budget_usd=8.0,
            checkpoint_path="runs/custom-run/checkpoint-80",
        )
        self.assertEqual(cfg["checkpoint_subpath"], "runs/custom-run/checkpoint-80")
        self.assertEqual(cfg["output_filename"], "Inkling-2-Mini-pi-checkpoint-80-Q6_K.gguf")
        cmd = format_execution_command(cfg)
        self.assertIn("--checkpoint-path runs/custom-run/checkpoint-80", cmd)
        self.assertTrue(cmd.endswith("--no-dry-run"))

    def test_build_coding_calibration_text_contents_and_size(self) -> None:
        text = build_coding_calibration_text()
        self.assertGreater(len(text), 15000)
        self.assertIn("def paginate_axes", text)
        self.assertIn("withExponentialBackoff", text)
        self.assertIn("func RunBounded", text)
        self.assertIn("diff --git", text)
        self.assertIn("<|tool_call|>", text)

    def test_format_local_run_instructions(self) -> None:
        info = format_local_run_instructions("Inkling-2-Mini-pi-ckpt200-Q6_K.gguf")
        self.assertIn(f"modal volume get {OUTPUT_VOLUME_NAME}", info["download_command"])
        self.assertIn("llama-server", info["llama_server_command"])
        self.assertIn("--ctx-size 65536", info["llama_server_command"])
        self.assertIn("-ctk q8_0 -ctv q8_0", info["llama_server_command"])

    def test_cli_dry_run_exits_zero_and_prints_json(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "pi_modal.inkling_bake", "--checkpoint", "110", "--quant", "Q6_K"],
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(proc.stdout)
        self.assertTrue(parsed["dry_run"])
        self.assertEqual(parsed["config"]["checkpoint"], 110)
        self.assertEqual(parsed["config"]["quant"], "Q6_K")


if __name__ == "__main__":
    unittest.main()
