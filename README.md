# MacLLMOps (`MacLLMOp`)

**MacLLMOp** is a native macOS SwiftUI desktop app paired with a stdlib-only Python loopback bridge for optimizing, verifying, and wiring local LLMs on Apple Silicon.

## What It Does

1. **Models (`⌘2`)** — Discover live loopback servers, Hugging Face cache weights, and local model directories with Apple Silicon unified-memory fit checks. Search Hugging Face Hub (`library=mlx` filtering), run supervised downloads with real progress parsing, and load `pending_serve` models into OjasRun (`POST /api/models/onboard`).
2. **Optimize (`⌘3`)** — Configure and apply Apple Silicon optimization techniques (Metal GPU wired limit, speculative decoding/chunked prefill, Priority Lanes, co-resident 1.7B helper offload, tool-safe Auto-KVzip + PBKV, and reader-writer concurrency). Applies live runtime settings to OjasRun (`POST /api/runtime/config`), verifies via `/api/status`, and runs exact-model loopback probes (never falling back to a different served model).
3. **Harnesses (`⌘4`)** — Wire the active optimized endpoint in one click to **OpenCode**, **Pi Coding Agent**, **OpenBot**, **Claude Code** (reversible project-scoped `.mcp.json` with per-project backups), **Hermes Agent**, and local OpenAI-compatible servers.
4. **Dashboard (`⌘1`)** — Dual-mode view: **Before vs. After** (first launch / post-optimization, clearly marking `Reference` baselines) and **Usage & Savings** (real token volume, latency, prefix-cache hit rate, memory health, 30-day chart, and multi-tier cloud API cost equivalents with synthetic `test-*` traces excluded by default).
5. **Runs (`⌘5`) & Security (`⌘6`)** — Inspect verified milestone runs, live security invariants, and the redacted owner-only audit log (`security-audit.jsonl`).

## Security Model

- **Loopback-only bridge:** Binds strictly to `127.0.0.1:0` (ephemeral OS port).
- **Private bearer auth:** 256-bit CSPRNG token passed over stdin pipe (never CLI args or env vars) and checked with `hmac.compare_digest`.
- **Browser attack guards:** Strict `Host` validation (anti-DNS-rebinding) and `Origin` validation (anti-CSRF); HTTP 3xx redirects blocked on authenticated loopback calls.
- **No secret persistence:** Credentials live in macOS Keychain (`io.macllmop.app`); logs and API errors are scrubbed via `redact_structure()` while preserving benign metric keys.
- **Safe file writes:** Atomic writes (`mkstemp` + `fsync` + `os.replace`) avoid cross-thread collisions and never `chmod 0700` user project directories.
- **Containment:** `sandbox-exec` verification and isolated `PI_CODING_AGENT_DIR` / XDG directories for agent probes.
- **Data honesty:** Unmeasured values stay `null` / `Unmeasured` / `Not run` rather than being coerced to `0`.

## Quick Start

### Requirements
- macOS 15+ on Apple Silicon with Xcode / Swift toolchain
- Python 3.11+ (backend bridge uses Python standard library only)
- Optional: `huggingface_hub` (`hf` CLI) for direct Hub downloads; OjasRun running on `127.0.0.1:8765` for live runtime config & usage telemetry

### Run Tests

```bash
python3 -B -m unittest tests.test_llmop tests.test_security tests.test_connectors tests.test_pi_runtime tests.test_mac_bridge tests.test_cli_integration -v
swift test --package-path macos-app
```

### Build & Launch the App

```bash
chmod +x scripts/build_mac_app.sh
./scripts/build_mac_app.sh
open dist/MacLLMOp.app
```

## Repository Layout

```text
harness/             # Stdlib Python bridge, security, connectors, LLMOp engine, harness controller
macos-app/           # Swift Package: MacLLMOpCore, MacLLMOpApp (SwiftUI), MacLLMOpTests
scripts/             # App icon generator, app bundle builder/signer, helper scripts
local-worker-mcp/    # Companion local-worker MCP server
pi_modal/            # Modal worker/serving utilities
profiles/            # Model profile definitions
skills/              # Repair skill definitions
benchmarks/          # Benchmark definitions and results
docs/                # MACLLMOP.md guide and research notes
tests/               # Python unit and integration tests
```

## Documentation

- [docs/MACLLMOP.md](docs/MACLLMOP.md) — page-by-page feature guide
- [notepad.md](notepad.md) — chronological implementation record and verification notes
- [feedback.md](feedback.md) — UI/UX review findings implemented in the app
