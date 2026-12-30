# MacLLMOp — Mac LLM Optimization

**MacLLMOp** (`dist/MacLLMOp.app`) is a native SwiftUI + AppKit macOS app for discovering local/Hugging Face models, applying Apple Silicon optimizations, wiring any coding harness in one click, and tracking real token consumption and cloud-API cost equivalents.

## Quick Build & Launch

```bash
chmod +x scripts/build_mac_app.sh
./scripts/build_mac_app.sh
open dist/MacLLMOp.app
```

## Pages (`⌘1`–`⌘6`, `⌘K` Quick Palette)

1. **Dashboard (`⌘1`)**
   - **Before vs. After** (shown on first launch and right after optimizing): displays measured M5 Pro improvements (concurrency contention, helper offload, Auto-KVzip TTFT, hybrid context ceiling, Metal wired limit) with explicit provenance.
   - **Usage & Savings** (default on subsequent launches): real tokens consumed, prompt/completion split, prefix cache hit rate, Apple Silicon memory health, daily token bar chart, per-model breakdown, and transparent cloud API cost equivalents (`Claude Sonnet`, `GPT-4o`, `Claude Opus`, `Budget API`) against `$0.00` local API spend. Excludes synthetic `test-*` traces by default with an explicit toggle.
2. **Models (`⌘2`)**
   - **Local Library**: discovers live served models (`OjasRun :8765`, `LFM3-1.7B :18173`), real Hugging Face cache weights, and `~/Personal/inference` model directories with format/quant badges and Apple Silicon wired-GPU memory fit checks.
   - **Hugging Face Hub**: live search with preset chips (`MLX 4-bit`, `Coding`, `GGUF`, `Fast Helpers ≤4B`), estimated RAM fit, direct `owner/model` download, and supervised download tray with cancel support.
3. **Optimize (`⌘3`)**
   - Toggle and run the 6 Apple Silicon optimization layers: Metal GPU wired limit, speculative decoding & chunked prefill, Priority Lanes + 3.5s tool cooldown, co-resident 1.7B helper offload, tool-safe Auto-KVzip + PBKV, and reader-writer concurrency (`LOCK_SH`). Runs a bounded live loopback probe and stores receipts in `<state>/llmop/optimizations/`.
4. **Harnesses (`⌘4`)**
   - Displays the active optimized endpoint (`http://127.0.0.1:8765/v1`) and connects **OpenCode**, **Pi Coding Agent**, **OpenBot**, **Claude Code**, **Hermes Agent**, and **OjasRun / Local Servers** with one click.
5. **Runs (`⌘5`)**
   - Verified milestone run inspector with `New Goal` sheet (`⌘N`), honest snapshot/attempt status pills, and targeted resume guidance.
6. **Security (`⌘6`)**
   - Honest live security checklist (`Bound`, `Enforced`, `Available`, `0o600`, `Idle`) and redacted audit log (`security-audit.jsonl`).

## Verification

```bash
python3 -B -m unittest tests/test_llmop.py tests/test_security.py tests/test_connectors.py tests/test_pi_runtime.py tests/test_mac_bridge.py tests/test_cli_integration.py -v
swift test --package-path macos-app
```
