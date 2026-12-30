# MacLLMOp — UI/UX Review & Improvement Opportunities

Scope: native SwiftUI app in `macos-app/Sources/MacLLMOpApp/` plus `AppState.swift` / `DesignSystem.swift`, read against `notepad.md`. Findings are grounded in current source (no runtime claims). Ordered by impact.

## Overall impression

The app is already unusually disciplined on **data honesty** (`Unmeasured` / `Not run` instead of fake zeros, `Reference` badges, live `Active`/`Configured`/`Ready` pills, read-only tests, WCAG AA-tuned palette, keyboard shortcuts, reduce-motion support). The remaining gaps are mostly **navigation discoverability, progressive disclosure, compact-window usability, and feedback/empty-state completeness** rather than visual polish.

---

## P0 — High impact

### 1. No one-click path from `pending_serve` selection to a live, benchmarkable model
- **Where:** `ModelsView.swift` (`localInspector`, lines 215–240), `AppState.swift` (`selectModel`, lines 418–435), `notepad.md` §5.
- **Problem:** Selecting a downloaded `hf_cache` or `local_disk` model only records it and shows a 4-second toast: *"Selected … (not currently served — start it to benchmark)"*. The inspector's primary CTA then says **"Optimize This Model"** and jumps to Optimize, where the Apply button does nothing useful until the user manually starts OjasRun/oMLX outside the app. This is the single biggest break in the core workflow (Download → Select → Optimize → Wire).
- **Fix:** Add a **"Load into OjasRun" / "Serve model"** button on the inspector whenever `entry.isActive && !entry.live` (or `serveState == "pending_serve"`), wired to `POST /api/models/onboard` (or the runtime's equivalent). Show `Loading…` with progress, disable "Optimize This Model" until `entry.live == true`, and surface the failure reason inline rather than in a transient toast.

### 2. First-run and error states are text-only; no onboarding guidance for the 4-step flow
- **Where:** `DashboardView.swift` (lines 58–109), `ModelsView.swift` (lines 145–149, 397–402), `MainShellView.swift` (lines 152–177).
- **Problem:** On a fresh install `dashboard` never loads if the bridge is down, and there is no visible "what to do first" checklist. `bannerError` is truncated to 2 lines with a generic Retry; the model-empty state says *"No local models found yet"* with no CTA to the Hub tab. For an operator tool with a 4-step mental model, the UI assumes the user already knows the flow.
- **Fix:** Add a compact **"Getting started"** progress card (1. Select/download model → 2. Optimize & verify → 3. Wire a harness → 4. Watch usage) with live step state and direct navigation buttons. Show it on first launch or when `localModels.isEmpty` / no receipt. Replace dead-end empty states with an action button (e.g., "Browse Hugging Face Hub" in the local library empty state).

### 3. Compact window (< 680 px) silently hides context and breaks primary actions
- **Where:** `MainShellView.swift` (lines 94–147), `DashboardView.swift` (`narrow`, lines 177–189, 494–503), `ModelsView.swift` (lines 88–109), `ConnectorsView.swift` (lines 68–86).
- **Problems:**
  - The compact nav bar is **icon-only** (`labelStyle(.iconOnly)`) with only `.help()` tooltips — on a trackpad/touch or quick scan, six unlabeled icons are ambiguous.
  - In `DashboardView.beforeAfterView`, the primary "View Usage Dashboard" button is duplicated in two branches (fine), but `usageView` hides per-model latency and token columns entirely when `narrow`, leaving only the cost column with no indication that data is hidden.
  - `ModelsView` narrow mode drops the split inspector entirely — selecting a model row only highlights it, with **no way to open its details or "Optimize This Model"**. That leaves the core action unreachable below 700 px.
  - `ConnectorsView` narrow mode stacks rows and inspector vertically in one `ScrollView`, so acting on a connector means scrolling past the entire list each time.
- **Fix:** Keep short text labels under compact nav icons (or show label for selected tab); add a model detail disclosure/sheet in narrow `ModelsView`; replace hidden table columns with a 2-line detail subtitle rather than dropping them; use a `NavigationStack` push for the connector inspector in narrow mode.

---

## P1 — Significant quality / clarity gains

### 4. Unbounded, undifferentiated toast stream; important errors vanish in 4–8 s
- **Where:** `AppState.swift` (`showToast`, lines 747–764), `MainShellView.swift` (lines 20–27).
- **Problem:** Every action funnels through a single bottom capsule that auto-dismisses (4 s success / 8 s error). Multi-item operations (`connectAll`, HF download failures) and `pending_serve` warnings are easy to miss; the user has no history of what just happened.
- **Fix:** Split into **ephemeral confirmation toasts** and a **persistent "Activity / Notifications" popover** (bell or clock in the toolbar) holding the last N events with timestamps and tones. Keep `NSAccessibility.post` for both. Give `bannerError` / `toastMessage` a "Copy details" action for diagnostics.

### 5. "Connect all" is a bulk mutation with no preview or confirmation
- **Where:** `ConnectorsView.swift` (`connectorHeader`, lines 173–191), `AppState.swift` (`connectAllAvailable`, lines 631–649), `MacLLMOpApp.swift` (menu bar item, line 128), `QuickConnectPalette.swift` (line 21).
- **Problem:** One click (including from the menu bar and ⌘K palette) mutates multiple harness configs across projects. Results only appear in a sheet **when `failed > 0`** (`AppState.swift:641`), so on full success the user gets only a toast with no per-harness breakdown.
- **Fix:** Show the `Connect All Results` sheet always (or a small summary popover) so the user can see which harnesses were connected, skipped, or failed; add an explicit confirmation/disclosure when the action is triggered outside the Harnesses view (menu bar / palette), since it writes external config files.

### 6. HF download progress is status-only — no byte/percentage progress or ETA
- **Where:** `ModelsView.swift` (`downloadsBanner`, lines 60–82; download tray, lines 354–383), `AppState.swift` (`pollBackgroundTasks`, lines 263–282).
- **Problem:** A multi-GB model download shows a spinner plus `StatusPill` and `logTail`, polled every 4 s. There is no percentage, downloaded/total size, or elapsed time — for long downloads this creates uncertainty about whether it is stuck. The local tab shows only the first 3 jobs (`prefix(3)`) with no "show all" affordance.
- **Fix:** Parse/expose progress fields from the `hf` download log or file size in `HFDownloadJob` and render a deterministic `ProgressView(value:)` with `%.0f%%` and ETA. Remove the arbitrary `prefix(3)` cap or link to the full tray on the Hub tab.

### 7. "Copy config" copies a blind snippet and "Copied" never resets
- **Where:** `ConnectorsView.swift` (lines 272–276).
- **Problem:** `copiedConfigId` is set on click and never cleared, so the button reads "Copied" permanently for the rest of the session even after copying something else or switching connectors. There is no visual distinction between the connector's own snippet and the active optimized endpoint URL.
- **Fix:** Reset after ~2 s (or on `selectedConnectorId` change), and add a distinct **"Copy endpoint URL"** / **"Copy model ID"** pair in the active-endpoint banner next to "Wire to …".

### 8. Mixed button styles and inconsistent action hierarchy
- **Where:** `DesignSystem.swift` (`PrimaryActionButtonStyle`), `ConnectorsView.swift` (`.borderedProminent` with `.tint` at line 428, `.bordered` / `.link` elsewhere), `RunsInspectorView.swift` (lines 465–467), `ModelsView.swift` (line 320–322 `.tint` on `.bordered` chips).
- **Problem:** There are four competing primary treatments: `PrimaryActionButtonStyle`, `.borderedProminent.tint(...)`, `.bordered.tint(...)`, and plain `.bordered`. `Send task` (a write action to an external agent) uses `.borderedProminent`, while `Connect all` uses the custom style; chip selection uses `.tint` on `.bordered` which renders differently in light vs dark mode.
- **Fix:** Standardize on `PrimaryActionButtonStyle` for the single primary action per panel and `.bordered` for secondary; use a dedicated `SelectionChipStyle` for filter chips (solid accent fill when selected, outline when not) instead of `.bordered.tint`.

### 9. Sidebar status rail duplicates compact status strip and exposes raw internals
- **Where:** `MainShellView.swift` (`statusRail`, lines 232–265; compact strip, lines 122–143).
- **Problem:** `bridgeAddress` ("127.0.0.1:53421") and `sandboxExecAvailable` lock icon are low-value for most operators and take vertical space in the sidebar. Status wording is inconsistent ("Loopback bridge" vs "Bridge ready"; "OjasRun live :8765" vs "OjasRun :8765"). The bridge address is already on the Security view.
- **Fix:** Unify status copy into a single `BridgeStatusView` component; move the raw port/address into a tooltip or the Security view; replace the lone lock icon with a labeled "Sandbox" indicator so it's not a mystery glyph.

---

## P2 — Polish, accessibility, and consistency

### 10. Segmented pickers use `.labelsHidden()` with no accessible grouping context
- **Where:** `DashboardView.swift` (lines 28–35, 48–54), `ModelsView.swift` (lines 29–35), `RunsInspectorView.swift` (lines 111–118).
- **Problem:** `.labelsHidden()` removes the "Mode" / "Source" / "Filter" label from view; VoiceOver users hear "Usage & Savings, Before vs. After" without knowing it's a mode switcher.
- **Fix:** Add `.accessibilityLabel("Dashboard mode")` / `"Model source"` / `"Runs filter"` to each picker, or keep a small caption label above the control.

### 11. `StatusPill` uses color + short text but no semantic accessibility traits
- **Where:** `DesignSystem.swift` (`StatusPill`, lines 93–131).
- **Problem:** Status meaning is conveyed via a 6 px dot and color; `StatusPill` has no combined `accessibilityLabel` and no `.accessibilityAddTraits(.isStaticText)` / high-contrast fallback. `tone == .neutral` uses inkSecondary on a 10% fill, which is low contrast in light mode.
- **Fix:** Give pills an explicit combined accessibility label (e.g., `"Status: Verified"`), use a higher-contrast neutral ink, and consider icon+text for `.danger`/`.warning` so color is not the sole channel.

### 12. Bare `Text` in `ModelsView` remediation banner renders backticks literally
- **Where:** `ModelsView.swift` (line 333): `"Hugging Face CLI (`hf`) not found on PATH. Install with `pip install huggingface_hub` …"`.
- **Problem:** Markdown-style backticks are not interpreted by SwiftUI `Text`, so the user sees literal backtick characters around commands — visually sloppy in a remediation banner.
- **Fix:** Use `Text(verbatim:)` with inline styled runs or drop the backticks and put the commands in a monospace `Text` / copyable code line. Also make the install command one-click copyable.

### 13. Optimize view's "Apply & Benchmark" label changes silently; no dry-run or diff
- **Where:** `OptimizeView.swift` (lines 27–42, 110–186).
- **Problem:** Toggling "Run live latency probe" changes the button text from "Apply & Benchmark" to "Apply only" but gives no hint about what changes in runtime config vs. recipe-only. The "Recommended / All / None" bulk buttons can flip 6 live-affecting toggles at once with no preview of which techniques are live vs configured.
- **Fix:** Add a one-line summary under the header ("3 techniques will be applied to runtime; live probe enabled") and a confirmation or undo hint for "None" / "All".

### 14. Hardcoded run-goal form defaults are disconnected from the rest of the app
- **Where:** `RunsInspectorView.swift` (`newGoalSheet`, lines 474–527), `AppState.swift` (lines 115–122).
- **Problem:** `selectedModel` defaults to `"qwen"` with only two hardcoded profiles (Qwen3.8-27B, Inkling-2-Mini), while Models/Optimize work with discovered models. A user who just selected a model in Models sees a different, stale dropdown here.
- **Fix:** Seed the model picker from `localModels` / `activeEndpoint` when available, or clearly label this sheet as the legacy verified-run harness with its own profile set.

### 15. Quick Command Palette has a fake "Esc" button and no empty state
- **Where:** `QuickConnectPalette.swift` (lines 73–76, 82–102).
- **Problem:** A clickable `Button("Esc")` with `.keyboardShortcut(.cancelAction)` is unusual for a command palette and steals focus from the search field; when a query matches nothing, the list is simply blank with no "No matching commands" state. There is also no scroll-to-selected behavior when arrow-keying down a long list.
- **Fix:** Replace the Esc button with a subtle `ESC` hint capsule (non-focusable), add an empty state, and call `ScrollViewReader.scrollTo` on `selectedIndex` change.

### 16. Security view audit filter has no keyboard shortcut or quick severity filter
- **Where:** `SecurityView.swift` (lines 113–126).
- **Problem:** Free-text filtering on event/target/outcome is useful, but there is no quick toggle for failures only, and `filteredAudit.prefix(40)` silently truncates with only a caption after the fact.
- **Fix:** Add a "Failures only" toggle and a "Load more" button or scroll-based pagination instead of a fixed 40-row cap.

### 17. Inconsistent narrow/wide breakpoint constants
- **Where:** `MainShellView.swift` (680), `DashboardView.swift` (660), `ModelsView.swift` (700), `ConnectorsView.swift` (680), `RunsInspectorView.swift` (700), `OptimizeView.swift` (660).
- **Problem:** Five different "narrow" thresholds mean that between 660–700 px one view uses a split layout while its neighbor uses a stacked layout, causing visible layout jumps as the window is resized.
- **Fix:** Centralize a single `LayoutMetrics.compactDetailWidth = 680` (or use `ViewThatFits`) and apply it consistently across all views.

---

## Suggested priority order

| Priority | Item | Effort | Why |
| --- | --- | --- | --- |
| P0 | 1. One-click Serve/Load for `pending_serve` | M | Closes the core workflow gap |
| P0 | 3. Compact-window Models detail + nav labels | M | 480–700 px window currently blocks main actions |
| P0 | 2. First-run guided checklist + actionable empty states | M | Removes cold-start confusion |
| P1 | 4. Notification history / persistent errors | S–M | Prevents lost failures |
| P1 | 5. Connect All results always + confirmation | S | Bulk config writes deserve visibility |
| P1 | 6. Real download progress | M | Long HF downloads feel stuck |
| P1 | 8/9. Button hierarchy + status copy unification | S | Cohesion and perceived quality |
| P2 | 10–17 | S | Accessibility, polish, consistency |

## What to preserve

Do **not** trade away the app's honesty guarantees: `Unmeasured`/`Not run` formatters, `Reference` / `Different model` / `applied_unverified` badges, read-only connector tests, loopback URL validation, Keychain-only secret storage, and `reduceMotion` handling. These are the app's strongest UX differentiators.
