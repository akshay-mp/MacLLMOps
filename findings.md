# MacLLMOp UI/UX Review: Findings

**Date:** 2026-12-29
**Scope:** Native SwiftUI app in `macos-app/Sources/MacLLMOpApp/` plus the data feeding it from `harness/llmop.py`.
**Method:** Read all views, `AppState.swift`, `DesignSystem.swift`, `MetricFormatting.swift`, and `notepad.md`. Rendered the app's nine built-in snapshots (light, dark, compact) via `--snapshot-dir` into a temp folder. No project files were changed during the review.

**Overall takeaway:** The visual design is clean and consistent. The biggest gains are in guidance and truthfulness on first run, not restyling.

**Update (later same day): implemented fixes.** The following items from sections 1 and 2 are now in the source and verified (41/41 Python tests, 9/9 Swift tests, release build and signed bundle, nine re-rendered snapshots):
- `OptimizeView.swift` / `AppState.swift`: added Recommended / All / None buttons, disabled Apply when zero techniques are enabled, added a hint and a backend-side guard in `runOptimizationPipeline()`, changed the button to "Apply only" when the live probe is off, and added `applyRecommendedTechniques()`.
- `DashboardView.swift`: first-launch Before vs. After now reads "Reference benchmark: what to expect" with a Reference pill until a real receipt exists, keeps one primary CTA, treats non-positive per-model latency as "Unmeasured", and draws a true 30-day chart axis with zero bars, date range, and hover tooltips.
- `harness/llmop.py`: `collect_usage_dashboard()` now emits all 30 calendar days including zero-token days.
- `MainShellView.swift`: banner Retry calls `refreshAll()` when the bridge is already connected; sidebar status rail uses the real OjasRun port; compact layout uses icon-only nav so all six sections fit and shows a compact bridge/OjasRun status line.
- `SecurityView.swift`: "0o600" now displays as "Owner-only", audit trail states "Showing the 40 newest of N", and a Clear button appears for the filter.
- `QuickConnectPalette.swift`: autofocused search, Return activates the selected action, Up/Down arrows and hover move selection, and only the highlighted row shows ⏎.
- `DesignSystem.swift`: `PrimaryActionButtonStyle` now shows an explicit blue focus stroke, following a live check confirming no visible focus ring.
- Remaining open items below are still recommended, not implemented. Section 4 now records live GUI verification by the OpenBot agent.

---

## 1. Fix first (highest UX impact)

- **Optimize can silently run with nothing enabled.** The screen opens at "0 of 6 enabled" with **Apply & Benchmark** active. With zero techniques selected, `run_optimization()` still posts `max_concurrent_requests: 1` and `paged_ssd_cache_enabled: False` to OjasRun, then saves an empty receipt. Add a recommended preset, Select all / none, and disable the button with a hint when zero are enabled. The switches also look like they apply immediately, but they only take effect on Apply, and pressing ⌘R (`refreshAll`) overwrites unsaved toggles from the backend state.
  - Files: `macos-app/Sources/MacLLMOpApp/Views/OptimizeView.swift` (toggle list), `AppState.swift:328,507`, `harness/llmop.py:1060-1095`

- **"Apply & Benchmark" is wrong copy when the probe is off.** The checkbox "Run live latency probe" can be unchecked, yet the primary button still promises a benchmark. Change the label to "Apply only" in that state.
  - Files: `OptimizeView.swift:36-60`

- **First launch shows "Optimization Results" before the user has optimized anything.** Fresh installs open on Before vs. After filled with green reference numbers only available on an Apple M5 Pro (48 GB) with Muse Glimmer 1.5 + LFM3. Interactive Macs get a "Reference" badge, but the section title stays "Optimization Results". Relabel to "Reference benchmark: what to expect" until `lastOptimizedAt` is set or a live probe exists. Two primary buttons ("Continue to Usage Dashboard" and "Run Optimization") also compete, though they sit in different cards so the competition is mild; keep one.
  - Files: `DashboardView.swift:134-188,233-286`

- **⌘K palette has no keyboard flow despite showing ⏎ on every row.** Rows are real Buttons, so Tab + Return works, but the sheet opens with no focused text field, Return does nothing useful, and there is no arrow-key selection or hover highlight. Add `@FocusState` + autofocus, `.onSubmit`, Up/Down selection, and only show the ⏎ glyph on the highlighted row.
  - Files: `Views/QuickConnectPalette.swift`

- **Daily token chart hides idle days.** `collect_usage_dashboard()` only emits days that contain traces (`sorted(by_day.keys())[-30:]`), so the chart draws 12-13, 12-14, 12-15 and 12-29 side by side as if they were consecutive. Fill a real 30-day axis with zero-height days, add hover values and a date-range label. In the per-model table, a `0 ms` average latency (36-token model) should read "Unmeasured" instead of a real zero.
  - Files: `harness/llmop.py:1359-1366`, `DashboardView.swift:434-459,485-492`

- **Compact (480 px) navigation hides "Security" off-screen with no scroll cue.** The horizontal `ScrollView` with `showsIndicators: false` can be scrolled, but at 480 px the sixth tab sits beyond the right edge with no visible hint. Use icon-only tabs, a two-row wrap, or an overflow menu. Compact mode also drops the sidebar status rail (bridge and OjasRun state), so users lose all health context at small sizes.
  - Files: `Views/MainShellView.swift:94-123,202-234`
- **Banner Retry restarts the bridge even when only a data refresh failed.** `MainShellView.swift:137-139` always calls `startBridgeAndLoad()`, so a "Partial refresh failure" tears down a working loopback bridge. Call `refreshAll()` when `bridgeConnected` is true.
  - Files: `Views/MainShellView.swift:128-146`, `AppState.swift:384`
- **Backend guard for empty techniques.** Keep a guard in `AppState.runOptimizationPipeline()` as well as the UI so no other call path can post an empty technique set to OjasRun.
  - Files: `AppState.swift:495-521`, `harness/llmop.py:1060-1096`

---

## 2. Screen-by-screen quick wins

| Area | Finding | Suggested fix | File(s) |
|---|---|---|---|
| Dashboard | Header repeats the product name "MacLLMOp" while every other page is titled by its own name. | Use "Dashboard" or keep a consistent page-title pattern. | `DashboardView.swift:19-46` |
| Dashboard | "74 of 160 real reqs" is jargon. | Say "requests", and explain what prefix cache reuse means in a tooltip. | `DashboardView.swift:322` |
| Dashboard | Sidebar hard-codes `OjasRun live (:8765)`. | Use the real port from `rt.ojasrunUrl`, as the dashboard footer already does. | `MainShellView.swift:223`, `DashboardView.swift:521` |
| Dashboard | "Cloud equiv. saved" can be read as guaranteed savings. | Keep "estimate" wording next to the number, not only in the footnote. | `DashboardView.swift:313-316,400-404` |
| Models | Model names truncate mid-word into ambiguous duplicates ("Muse-Glimmer-1....rontier-MLX-4bit") in the 340 px list, and library names often differ only in the suffix. | Allow two lines or middle-truncate less aggressively; widen the list. | `ModelsView.swift:137,161-165` |
| Models | A green "Fits" pill appears on every healthy row, adding noise. | Only surface pills for tight / too large states, or dim comfortable ones. | `ModelsView.swift:185` |
| Models | No search, sort, or filter in a 19+ model library. | Add a filter field and sort by size / fit / active. | `ModelsView.swift:111-152` |
| Models | Non-live entries have no "Serve / Load" action, so "Optimize This Model" on them leads to a pending-serve dead end (known limit in `notepad.md`). | Add a Serve button, or disable Optimize with an explanation for unserved models. | `ModelsView.swift:216-232`, `AppState.swift:417-421` |
| Models | Served "Local" entries show size "Unknown". | Show a short "Served" label instead of "Unknown" when the size is not measurable. | `ModelsView.swift:176,281` |
| Models | HF preset chips rely on `.tint` only for selection; selected state is weak. | Add a checkmark or filled chip style for the active preset. | `ModelsView.swift:313-325` |
| Models | Download tray is duplicated between tabs and local banner caps at 3 jobs. | Show "+N more" or a count, and one consistent download component. | `ModelsView.swift:60-82,354-383` |
| Harnesses | Three words for the same state: "1 live" in the sidebar, "5 installed" in the header, "Ready" in rows, while "Last checked: Never" sits under a green Ready pill. | Use one vocabulary: Installed / Connected / Missing. Show "Not tested yet" until a check runs. | `MainShellView.swift:181-190`, `ConnectorsView.swift:176-180,227,297-300` |
| Harnesses | Page is called "Connectors", nav says "Harnesses", palette says "agents". | Pick one product word and use it everywhere. | `AppState.swift:10`, `ConnectorsView.swift:176`, `QuickConnectPalette.swift:28-33` |
| Harnesses | "Connect all" only changes its own label to "Working..."; rows show no per-item spinners and stay clickable. | Mark each attempted connector busy during connect-all and disable its actions. | `ConnectorsView.swift:183-190`, `AppState.swift:619-637` |
| Optimize | Long run shows only a small spinner and "Optimizing...", no progress or cancel. | Add step labels (apply config, run probe) and a cancel path if the backend supports it. | `OptimizeView.swift:27-41` |
| Runs | New Goal sheet hard-codes two models (Qwen3.8-27B, Inkling-2-Mini) with tags `qwen` / `inkling` while 19 local models exist. | Drive the picker from the real profiles list with availability reasons inline. | `RunsInspectorView.swift:495-509` |
| Runs | Baseline checks show ✗ rows with no pass/fail summary. | Add a header such as "2 of 6 checks passed". | `RunsInspectorView.swift:325-358` |
| Runs | `loadRunDetail` swallows errors, so a failed load silently shows the empty state. | Show an inline "Could not load this run" with Retry. | `AppState.swift:570-576`, `RunsInspectorView.swift:67-78` |
| Security | "0o600" is unreadable for non-technical users. | Label it "Owner-only" with `0o600` as secondary text or tooltip. | `SecurityView.swift:85-92` |
| Security | Audit trail silently renders only the first 40 entries. | Add "Showing 40 of N", and a clear-filter button. | `SecurityView.swift:132,154-164` |
| Global | The top error banner's **Retry** always calls `startBridgeAndLoad()`, even when the error is "Partial refresh failure", which restarts the bridge instead of refreshing data. | Call `refreshAll()` when the bridge is already connected. | `MainShellView.swift:128-146`, `AppState.swift:384` |
| Global | Error text exposes raw internal names like `bootstrap: ...; dashboard: ...`. | Map to plain-language summaries with details behind a disclosure. | `AppState.swift:322-384` |

---

## 3. Polish and accessibility

- **Custom `PrimaryActionButtonStyle` drops the system focus ring** and has no hover or focus treatment, so keyboard navigation loses its position. Add a visible focus stroke or re-enable focus effects.
  - File: `DesignSystem.swift:230-257`
- **Toast is a bottom capsule with `lineLimit(2)`.** Long failure messages get clipped and the capsule covers the footer action strip. Use a wider rounded rectangle, allow three lines, and keep errors until dismissed instead of only 8 seconds.
  - Files: `MainShellView.swift:20-26,236-264`, `AppState.swift:735-752`
- **Destructive actions have no confirmation or undo hint.** Disconnect rewrites project config files (Claude `.mcp.json`), yet the button gives no preview of what will be restored. Show a short confirmation for Disconnect, Stop run, and Cancel download.
  - Files: `ConnectorsView.swift:256-262`, `RunsInspectorView.swift:193-199`, `ModelsView.swift:72-78`
- **Tooltips are sparse.** Add `.help` text to sidebar badge counts, the lock icon in the status rail, and truncated model / run names (run names already have one; models do not).
- **Hover feedback is missing** on palette rows, compact nav pills, and cost-tier rows; cost tiers at least have selection state, the rest have neither hover nor pressed styling.
  - Files: `QuickConnectPalette.swift:94-97`, `MainShellView.swift:100-113`, `DashboardView.swift:372-397`
- **Window header duplication:** the default title bar says "MacLLMOp" and the dashboard body repeats "MacLLMOp" as a large heading. Either hide the title text or rename the in-body header.
  - File: `MacLLMOpApp.swift:11-28`, `DashboardView.swift:19-21`
- **No preferences / defaults surface.** Recommended techniques, default dashboard view, and cost tier all live only in session state or a hidden onboarding flag. A small Settings window would make defaults discoverable.

---

## 4. Live GUI verification (OpenBot agent, running app)

Confirmed in the live window:
- **No visible focus ring on primary buttons.** Seven Tab presses on Optimize moved focus nowhere visible; the AX window stayed the focused element. Fixed by adding an explicit focus stroke in `PrimaryActionButtonStyle`.
- **⌘K palette was keyboard-dead.** Typing "optimize" filtered to one row, but Down did nothing visible, Return did not execute, and only Esc closed it. Now implemented with autofocus, `.onSubmit`, Up/Down selection, hover selection, and ⏎ on the highlighted row.
- **Compact widths hide navigation.** At 520 px the Security label is cut off; at 480 px the icon-only sixth tab is still cut off, with no scroll cue. At 680 px the sidebar/nav disappears behind a sidebar toggle with no visible navigation. Icon-only compact nav plus a compact bridge/OjasRun status line now fits all six tabs at 480 px; 680 px still needs attention.
- **No hover feedback** on Optimize technique rows, and no tooltip after a 2 s hover on the ⌘K toolbar button (synthetic `mouseMoved`, window frontmost).
- **Extra findings:** `AXPress` on sidebar rows does not navigate (only real clicks and ⌘1-⌘6 work); the window started fullscreen and AX `set-window-frame` refused until fullscreen was exited; the usage table showed `0 ms` for the 36-token model (now shown as "Unmeasured").
- **Not tested:** VoiceOver reading order (would require enabling a system accessibility setting); real title-bar chrome and native focus rings beyond custom buttons.

Dismissed by live check (snapshot artifacts only):
- **Sidebar highlight lag** did not reproduce: ⌘1/⌘3 and real mouse clicks both matched the detail pane immediately.
- **Dark-mode "Include tests" checkbox** renders as a normal native unchecked dark checkbox, not a broken grey square.

---

## 5. What already works well

- Adaptive light/dark palette with AA-checked accent and status colours; verified/warning/danger states never rely on colour alone because pills carry text labels.
- Honest formatting: missing values render as "Unmeasured" / "Not run" instead of fake zeros.
- Clear master-detail layout for Models, Harnesses and Runs; download state stays visible on both Models tabs; empty and disconnected states have recovery buttons.
- Sensible keyboard shortcuts (⌘1-⌘6, ⌘K, ⌘R, ⌘N) and a menu-bar extra for quick usage and Connect All.
- Per-bar accessibility labels on the token chart and accessibility announcements for toasts.
