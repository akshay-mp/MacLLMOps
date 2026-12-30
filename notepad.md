# MacLLMOp Implementation Notepad

**Last updated:** 2026-12-29
**Workspace:** `<repo-root>`
**Packaged app:** `dist/MacLLMOp.app` (ad-hoc signed macOS SwiftUI desktop app)

---

## 1. Project Overview

**MacLLMOp** (*Mac LLM Optimization*) is a native macOS SwiftUI app backed by a stdlib-only Python loopback bridge. It lets local LLM operators on Apple Silicon:

1. **Discover or download models** from local disk, Hugging Face cache, live loopback servers, or Hugging Face Hub (with Apple Silicon unified memory fit checks).
2. **Apply and verify optimizations** against live Apple Silicon / OjasRun runtime settings with exact-model loopback probes and audit receipts.
3. **Wire the active optimized endpoint into harnesses in one click** (OpenCode, Pi, OpenBot, Claude Code, Hermes Agent, and local OpenAI-compatible servers).
4. **Track real optimization outcomes and ongoing usage** via a dual-mode Dashboard: **Before vs. After** (first launch / post-optimization) and **Usage & Savings** (real token volume, latency, prefix-cache hits, memory health, and cloud API cost equivalents).

---

## 2. Architecture & Core Modules

### Python Backend (`harness/` — stdlib only)

- **`harness/security.py`**
  - 256-bit CSPRNG bearer token generation and constant-time verification (`hmac.compare_digest`).
  - Anti-DNS-rebinding `Host` validation, anti-CSRF `Origin` validation, strict loopback URL checks (`127.0.0.1`, `localhost`, `::1`), and workspace path validation (rejects system roots, home root, symlinks, sensitive dirs, and state-dir overlap).
  - Thread-safe per-path reentrant lock helper `path_lock(path)`.
  - Atomic JSON writes via `write_atomic_json()` (`tempfile.mkstemp`, `fsync`, `os.replace`, optional parent `fsync`) — `chmod_parent=False` for external user project files so project roots are never forced to `0o700`. `write_private_json()` wraps it with `chmod_parent=True, file_mode=0o600`.
  - Refined `redact_structure()` so credentials (`token`, `api_key`, `secret`, `password`, `authorization`, `bearer`) are redacted while benign metric keys (`token_budget`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `tokens_per_second`) remain visible.
  - Append-only `0o600` `AuditLogger` with bounded rotation (caps above 512 KB, keeps the newest 500 lines atomically).

- **`harness/connectors.py`**
  - Registry for six connectors: **OpenCode**, **Pi**, **OpenBot**, **Claude Code**, **Hermes Agent**, and **Local Models** (`OjasRun :8765`, `LFM3-1.7B :18173`, mlx/vLLM `:8080`, Ollama `:11434`, LM Studio `:1234`, Local API `:8000`).
  - `_NoRedirectHandler(HTTPRedirectHandler)` blocks HTTP 3xx redirect following on loopback calls so Bearer tokens cannot leak.
  - `active_endpoint_provider` callback seeds Pi defaults from `LLMOpManager.active_endpoint()` instead of hardcoded ports/models.
  - Non-blocking Pi RPC probe using `selectors.DefaultSelector()` with deadline timeout and clean process-group teardown; also checks `${base_url}/models` reachability and model presence.
  - Claude connector writes `.mcp.json` via `write_atomic_json(..., chmod_parent=False, file_mode=0o644)` and keys per-project backups by `sha256(project)[:16]` in connector state so `disconnect()` restores only the matching project's config.
  - OpenBot `dispatch_openbot_task()` validates `agent_id` against `^[A-Za-z0-9._-]{1,64}$` and URL-encodes it.
  - Strictly read-only `test_connector()` (never mutates config or state).
  - Honest connector statuses: OpenCode marks ephemeral health checks as `verified` (not durable `connected`), Claude reports `connected` only when a project `.mcp.json` is actually installed, and Local Models reports `connected` only when at least one loopback server responds.
  - `path_lock(self.state_path)` around state mutations + 6 s TTL cache on `list_connectors()` (invalidated on `connect`/`disconnect`/`force_refresh`).

- **`harness/pi_runtime.py`**
  - Isolated Pi JSONL RPC coding runtime wrapped in `PI_CODING_AGENT_DIR` (`0o700`) with `PI_OFFLINE=1` and write ownership checks.

- **`harness/llmop.py`**
  - `collect_hardware_and_runtime(ojasrun_base)`: reads live Apple Silicon telemetry and backend state from OjasRun (`/api/status`) with `sysctl` fallback when offline.
  - Local model discovery (`live_server`, `hf_cache`, `local_disk`, plus user-added dirs) with RAM/wired-limit fit estimation (`comfortable`, `tight`, `too_large`, `unknown`) and `size_truncated` flag when `_dir_size_gb()` hits its 2,500-entry scan cap.
  - Hugging Face Hub search (adds `library=mlx` for the MLX category) and supervised `HFDownloadManager`: deduplicates active downloads by `repo_id`, validates `dest_dir` via `validate_workspace_path()` (or confines under `<state_dir>/llmop/models`), closes log FDs if `Popen` raises, and escalates to `SIGKILL` on shutdown.
  - No fabricated defaults on fresh installs (`active_model_id: None`, `active_techniques: []`). `active_endpoint()` reports the explicitly selected model or auto-detects the first live advertised model with `auto_selected` and `serve_state` (`serving`, `pending_serve`, `none`).
  - `select_model()` validates the target against discovered local/live models and records `serve_state`. `add_model_dir()` validates folders via `validate_workspace_path()`.
  - 6-technique optimization pipeline (`metal_wired_limit`, `speculative_decoding`, `priority_lanes`, `helper_offload`, `auto_kvzip`, `rw_concurrency`):
    - Each technique's `live_active` boolean is derived from its real `/api/status` field (`active` only when both `enabled` and `live_active`; `configured` when enabled but not live).
    - `run_optimization()` posts real runtime config updates (`max_concurrent_requests`, `paged_ssd_cache_enabled`) to OjasRun `POST /api/runtime/config` with `Origin: <ojasrun_base>`, re-reads `/api/status` to confirm, and records `runtime_applied` / `runtime_apply_error` in the receipt.
    - `_run_live_probe()` refuses to fall back to `advertised[0]` when the selected model is not served at the target endpoint.
    - Receipt statuses distinguish `verified`, `applied_unverified`, and `configured`.
  - `get_before_after_report()` flags `reference_measurement: True` when the host Mac or model differs from the Apple M5 Pro (48 GB) benchmark baseline, and filters `latest_live_probe` strictly to the active model.
  - `collect_usage_dashboard()` runs bounded 90-day SQLite queries (`LIMIT 20000`, read-only URI) against `~/.ojasrun/traces.db`, excludes `test-*` traces by default (tracking `excluded_test_traces`), reports `rate_card_date: "2026-12"`, and falls back cleanly to `claude_sonnet` for unknown cost tiers.

- **`harness/mac_bridge.py`**
  - Loopback-only `127.0.0.1:0` HTTP/JSON bridge server with `Handler.timeout = 30`.
  - Receives the 256-bit bearer token via `--token-stdin` (exits non-zero if stdin yields an empty token), emits a single JSON handshake line, and redirects stdout (FD 1) to `/dev/null` afterward to prevent 64 KB pipe deadlocks.
  - Parent-PID watchdog shuts down cleanly when the macOS app exits.
  - `_probe_gpu_lock()` uses `fcntl.LOCK_SH | fcntl.LOCK_NB` to avoid spurious contention.
  - Fast `_count_runs()` directory count on `/api/v1/bootstrap` instead of parsing all manifests.
  - `JobManager.start_harness_job()` rejects duplicate concurrent active `(kind, run_id)` jobs.
  - Routes include `/api/v1/health`, `/api/v1/bootstrap`, `/api/v1/connectors/*`, `/api/v1/runs/*`, `/api/v1/calibrate`, `/api/v1/capacity`, `/api/v1/security`, `/api/v1/jobs`, `/api/v1/shutdown`, and `/api/v1/llmop/*`.

- **`harness/__main__.py` & `harness/controller.py`**
  - Additive `bridge` and `connectors` subcommands plus `--backend opencode|pi`.

### Native macOS SwiftUI App (`macos-app/`)

- **`MacLLMOpCore/`**
  - `BridgeProcessManager.swift`: locked `currentSession` getter, background-queue handshake reader with real 8 s `DispatchSemaphore` deadline, `0o600` `bridge-stderr.log` instead of an undrained stderr pipe, 6 s graceful `stop()` timeout before `SIGKILL`, and symlink-checked workspace override.
  - `HarnessAPIClient.swift`: ephemeral `URLSession` (`resourceTimeout = 90 s`), `invalidate()` + `deinit` cleanup, `URLComponents` query encoding, and strict path-segment encoding (excluding `/`).
  - `Models.swift`: Codable models for bridge, connectors, runs, hardware telemetry, HF Hub, optimization receipts (including `runtimeApplied`, `runtimeApplyError`, `liveActive`, `referenceMeasurement`, `serveState`, `autoSelected`, `sizeTruncated`, `rateCardDate`), plus public memberwise `LLMOpDashboard.init`.
  - `KeychainStore.swift` & `MetricFormatting.swift`: Keychain secret storage, CSPRNG token generation, loopback URL guard, and honest `Unmeasured` / `Not run` formatters.

- **`MacLLMOpApp/`**
  - `MacLLMOpApp.swift`: app entry point, menu bar extra, keyboard shortcuts (`⌘1`–`⌘6`, `⌘K`, `⌘R`, `⌘N`), `--snapshot-dir` headless rendering mode, async `stopBridge()` on snapshot exit, and synchronous `stopBridgeSyncForTerminate()` in `applicationWillTerminate`.
  - `AppState.swift`: fault-tolerant per-endpoint `refreshAll()` (partial failures surface in `bannerError` instead of infinite spinners), async `stopBridge()`, `chooseFolder(prompt:rememberAsProject:)` (model folder additions do not overwrite last project path), `selectModel()` returning `Bool`, removal of hardcoded model fallback in `runOptimizationPipeline()`, direct merging of optimization response state + `lastOptimizeReceipt`, `hfSearchGeneration` race guard, accurate HF download finish/fail/cancel toasts, 3-tick dashboard polling refresh, hoisted `modelsSubtab`, Connect All results report state, initial cost-tier sync, and `NSAccessibility` toast announcements (8 s hold on errors).
  - `DesignSystem.swift`: adaptive light/dark palette tuned for WCAG AA contrast (`#1D4ED8`, `#15803D`, `#B45309` in light mode), `SurfacePanel`, `StatusPill` (`verified`, `configured`, `applied_unverified`, `downloading`), `HonestMetricCell` (`.title3.weight(.semibold)` + `isMuted`), deduplicated `connectorIconName()`, and `PrimaryActionButtonStyle`.
  - `Views/MainShellView.swift`: split sidebar + compact horizontal nav (`< 680 px`), persistent `Models` active download badge (`N DL`), `bannerError` retry bar, and `⌘K` Quick Connect Palette sheet.
  - `Views/DashboardView.swift`: `ViewThatFits` header, Retry card when bridge/dashboard is unavailable, **Before vs. After** table (`reference_measurement` / mismatch badge, latest matching probe timestamp, `regressed` → `.danger` tone, state-appropriate primary CTA), and **Usage & Savings** 3×2 KPI grid (Tokens consumed, Cloud equiv. saved, Prefix cache hit rate, Median latency, Probe throughput, Memory health leading with swap/free RAM + wired-limit warning), dynamic per-model cost tier calculation, 30-day accessible bar chart, and live runtime footer showing actual `ojasrunUrl` port.
  - `Views/ModelsView.swift`: hoisted Local Library / Hugging Face Hub switcher, active download tray visible on both tabs, navigate-on-success after `selectModel()`, real Apple Silicon fit bars (no hardcoded `42.0 GB` fallback), `"In library"` badges, `too_large` download disable + tooltip, and `hf` CLI missing remediation banner.
  - `Views/OptimizeView.swift`: disables "Apply & Benchmark" without a selected model, removes hardcoded fallback URL, inline "Last run" result card (status, latency, tok/s, runtime-applied confirmation), accessible technique toggles, real `Active`/`Configured`/`Ready` pills, receipt history with latency & tok/s, and narrow-width padding.
  - `Views/ConnectorsView.swift`: active optimized endpoint banner with 1-click **"Wire to `<Harness>`"** button, Pi fields seeded & synced from `activeEndpoint`, read-only **Test** button, Connect All results sheet, OpenBot agent picker synced via `.onChange`, Claude project-scoped `.mcp.json` install, and local loopback endpoint probe + Keychain storage.
  - `Views/RunsInspectorView.swift`, `Views/SecurityView.swift`, `Views/QuickConnectPalette.swift`: verified run inspector, audit/security posture view, and quick command palette.

### Packaging & Docs

- `scripts/generate_app_icon.swift` — generates the MacLLMOp app iconset.
- `scripts/build_mac_app.sh` — builds Swift release executable, assembles `dist/MacLLMOp.app`, validates `Info.plist`, and applies ad-hoc `codesign`.
- `docs/MACLLMOP.md` — product and architecture guide.

---

## 3. Chronological Milestones

1. **Native macOS App & Secure Bridge** — Built initial SwiftUI app (`MacAgentHarness.app`), loopback stdin-token bridge, connector registry, Pi RPC runtime, anti-slop UI system, and applied 10 visual/honesty fixes.
2. **Cross-Project Runtime Audit** — Verified prior improvements in `~/Projects/ojasrun` and `~/Personal/inference/opencode-local` and confirmed the 3 `launchd` agents (`com.<user>.ojasrun`, `com.<user>.opencode-local`, `com.<user>.ojasrun-tier1-helper`) are intact and running.
3. **Rename & Product Expansion to MacLLMOp** — Rebranded to `MacLLMOp.app` (old `dist/MacAgentHarness.app` removed), added Hugging Face Hub search/download, local model library with RAM fit checks, 6-technique optimization pipeline + receipts, and dual-mode Before/After + Usage & Savings dashboard.
4. **OpenCode GLM 5.4 Review & Hardening** — Ran two parallel read-only audits using OpenCode (`zai-coding-plan/glm-5.4`) across backend/core and SwiftUI frontend, spot-verified claims against source, and implemented all verified P0, P1, and P2 fixes (listed in Section 2).

5. **UI/UX Feedback Pass (`feedback.md`)** — Implemented all 17 P0/P1/P2 improvements across backend, Swift core, and SwiftUI views: one-click `POST /api/v1/llmop/models/serve` ("Load into OjasRun") for `pending_serve` models, deterministic HF download progress parsing (`progress_percent`, `downloaded_label`, `eta_label`, `elapsed_seconds`), 4-step "Getting started" card + actionable empty states, compact `< 680 px` labeled nav + Models detail sheet + Connectors `NavigationStack` push, Activity popover + "Copy details" on errors, Connect All confirmation + always-visible results sheet, auto-resetting Copy button + "Copy Model ID", `SelectionChipStyle` + `LayoutMetrics.compactWidth`, unified `BridgeStatusView`, `StatusPill` icon/a11y upgrades, `hf` CLI remediation copy button, Optimize live-config preview summary, dynamic Runs profiles, Palette `ESC` keycap + `ScrollViewReader` + empty state, and Security "Failures only" + "Load more" pagination.

---

## 4. Verification Snapshot (2026-12-30)

- **MacLLMOp Python tests** (`tests/test_llmop.py`, `tests/test_security.py`, `tests/test_connectors.py`, `tests/test_pi_runtime.py`, `tests/test_mac_bridge.py`, `tests/test_cli_integration.py`): **43/43 passed**
  - Includes regression tests for fresh-install defaults, model-mismatch probe refusal, project-root mode preservation on Claude `.mcp.json` install, OpenBot `agent_id` validation, read-only `test_connector()`, `redact_structure()` metric key preservation, `HFDownloadManager._public()` progress parsing, and `serve_model()` (offline error, already-live fast path, mocked onboard success).
  - Pre-existing unrelated failures remain in full-repo `unittest discover` (7 `pytest`-dependent test modules + 2 chat-template tokenizer assertions in `tests/test_runtime.py`).
- **Swift tests** (`swift test --package-path macos-app`): **9/9 passed** (includes live loopback bridge round-trips).
- **Bundle build & signing** (`./scripts/build_mac_app.sh`): release build succeeded, `plutil -lint dist/MacLLMOp.app/Contents/Info.plist` OK, `codesign --verify --deep --strict dist/MacLLMOp.app` valid on disk.
- **Visual & process verification**: rendered and inspected 9 PNG screenshots (`macllmop-snaps-v3/`: Before/After, Usage light/dark, Models, Optimize, Harnesses, Runs, Security, compact `480×320`) and confirmed `ZERO_ORPHANS_VERIFIED` after exit.

---

## 5. Known Limits & Follow-Up Ideas

- **30-day chart axis label wrapping:** In `08_dashboard_dark.png`, the narrow `"12-01"` / `"12-30"` endpoint labels in the 30-day bar chart wrap vertically inside a narrow bar slot; moving start/end date labels to a dedicated footer row below the bars will fix it.
- **Per-host live benchmark capture:** On machines or models that differ from the Apple M5 Pro (48 GB) Muse Glimmer 1.5 reference baseline, the Before vs. After table explicitly carries a `Reference` badge; capturing a fresh automated baseline-vs-optimized pair on arbitrary local models is a natural next step.
- **Pre-existing unrelated repo test items:** `test_runtime.py` tokenizer assertions and the 7 `pytest`-only test modules are outside MacLLMOp and untouched.
