import MacLLMOpCore
import SwiftUI

struct DashboardView: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var expandGettingStarted = false

    var body: some View {
        @Bindable var state = appState

        GeometryReader { geo in
            let narrow = geo.size.width < LayoutMetrics.compactWidth

            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    // Header with hardware context + view switcher (ViewThatFits avoids first-frame flicker)
                    ViewThatFits(in: .horizontal) {
                        HStack(alignment: .top, spacing: 12) {
                            VStack(alignment: .leading, spacing: 3) {
                                Text("Dashboard")
                                    .font(.title2.weight(.semibold))
                                    .foregroundStyle(HarnessPalette.inkPrimary)
                                Text(hardwareSubtitle)
                                    .font(.callout)
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                                    .lineLimit(2)
                            }
                            Spacer(minLength: 10)
                            Picker("Mode", selection: $state.dashboardMode) {
                                ForEach(DashboardMode.allCases) { mode in
                                    Text(mode.rawValue).tag(mode)
                                }
                            }
                            .pickerStyle(.segmented)
                            .labelsHidden()
                            .accessibilityLabel("Dashboard mode")
                            .frame(width: 245)
                        }

                        VStack(alignment: .leading, spacing: 10) {
                            VStack(alignment: .leading, spacing: 3) {
                                Text("Dashboard")
                                    .font(.title2.weight(.semibold))
                                    .foregroundStyle(HarnessPalette.inkPrimary)
                                Text(hardwareSubtitle)
                                    .font(.callout)
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                                    .lineLimit(2)
                            }
                            Picker("Mode", selection: $state.dashboardMode) {
                                ForEach(DashboardMode.allCases) { mode in
                                    Text(mode.rawValue).tag(mode)
                                }
                            }
                            .pickerStyle(.segmented)
                            .labelsHidden()
                            .accessibilityLabel("Dashboard mode")
                        }
                    }

                    if shouldShowGettingStarted {
                        gettingStartedCard(
                            narrow: narrow,
                            wideGrid: geo.size.width - (narrow ? 24 : 44) >= Self.gettingStartedTwoColumnWidth
                        )
                    }

                    if let dash = appState.dashboard {
                        if appState.dashboardMode == .beforeAfter {
                            beforeAfterView(dash, narrow: narrow)
                        } else {
                            usageView(dash, narrow: narrow)
                        }
                    } else if !appState.bridgeConnected && !appState.isBootstrapping {
                        SurfacePanel(padding: 20) {
                            VStack(alignment: .leading, spacing: 10) {
                                HStack(spacing: 8) {
                                    Image(systemName: "exclamationmark.triangle.fill")
                                        .foregroundStyle(HarnessPalette.statusDanger)
                                    Text("Local bridge disconnected")
                                        .font(.headline)
                                }
                                Text(appState.bannerError ?? "Could not connect to the MacLLMOp loopback bridge.")
                                    .font(.callout)
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                                HStack(spacing: 8) {
                                    Button("Retry Connection") {
                                        Task { await appState.startBridgeAndLoad() }
                                    }
                                    .buttonStyle(PrimaryActionButtonStyle(compact: true))
                                    if let err = appState.bannerError {
                                        Button("Copy details") {
                                            copyToClipboard(err)
                                            appState.showToast("Copied error details.", isError: false)
                                        }
                                        .buttonStyle(.bordered)
                                        .controlSize(.small)
                                    }
                                }
                            }
                        }
                    } else if let err = appState.bannerError, !appState.isBootstrapping {
                        SurfacePanel(padding: 20) {
                            VStack(alignment: .leading, spacing: 10) {
                                HStack(spacing: 8) {
                                    Image(systemName: "exclamationmark.circle.fill")
                                        .foregroundStyle(HarnessPalette.statusWarning)
                                    Text("Dashboard telemetry unavailable")
                                        .font(.headline)
                                }
                                Text(err)
                                    .font(.callout)
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                                HStack(spacing: 8) {
                                    Button("Retry") {
                                        Task { await appState.refreshAll() }
                                    }
                                    .buttonStyle(PrimaryActionButtonStyle(compact: true))
                                    Button("Copy details") {
                                        copyToClipboard(err)
                                        appState.showToast("Copied error details.", isError: false)
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                }
                            }
                        }
                    } else {
                        SurfacePanel(padding: 24) {
                            HStack(spacing: 10) {
                                ProgressView().controlSize(.small)
                                Text("Loading Apple Silicon telemetry and usage records...")
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                            }
                        }
                    }
                }
                .padding(narrow ? 12 : 22)
            }
        }
    }

    private var hardwareSubtitle: String {
        guard let hw = appState.dashboard?.hardwareRuntime.hardware else {
            return "Apple Silicon Local LLM Optimization & Telemetry"
        }
        var parts = [hw.chipName]
        if let ram = hw.totalRamGb {
            parts.append("\(Int(ram.rounded())) GB unified")
        }
        if let wired = hw.wiredLimitMb, wired > 0 {
            parts.append("Wired \(wired / 1024) GB")
        }
        if let bw = hw.estBandwidthGbps {
            parts.append("\(Int(bw)) GB/s")
        }
        return parts.joined(separator: " · ")
    }

    // MARK: - First-Launch / Post-Optimization Before vs. After View

    private var shouldShowGettingStarted: Bool {
        guard !appState.dismissedGettingStarted else { return false }
        return appState.localModels.isEmpty || !hasMeasuredOptimization || appState.connectedCount == 0
    }

    // MARK: - Getting started

    /// Minimum available (post-padding) width at which the step grid uses two columns.
    private static let gettingStartedTwoColumnWidth: CGFloat = 560

    private struct GettingStartedStep {
        let title: String
        let tag: String
        let done: Bool
        let action: () -> Void

        /// Title without its "N. " number prefix.
        var name: String {
            guard let dot = title.range(of: ". ") else { return title }
            return String(title[dot.upperBound...])
        }
    }

    private var gettingStartedSteps: [GettingStartedStep] {
        let step1Done = !appState.localModels.isEmpty && (appState.activeEndpoint?.serveState == "serving" || appState.localModels.contains(where: \.live))
        let step2Done = hasMeasuredOptimization
        let step3Done = appState.connectedCount > 0
        let step4Done = (appState.dashboard?.usage.totalRequests ?? 0) > 0

        return [
            GettingStartedStep(title: "1. Select or download a model", tag: "Models", done: step1Done) { appState.selectedSection = .models },
            GettingStartedStep(title: "2. Optimize & verify live", tag: "Optimize", done: step2Done) { appState.selectedSection = .optimize },
            GettingStartedStep(title: "3. Wire a harness", tag: "Harnesses", done: step3Done) { appState.selectedSection = .harnesses },
            GettingStartedStep(title: "4. Send a prompt from any synced harness", tag: "Usage", done: step4Done) { appState.dashboardMode = .usage },
        ]
    }

    private func gettingStartedCard(narrow: Bool, wideGrid: Bool) -> some View {
        let steps = gettingStartedSteps
        let doneCount = steps.filter(\.done).count
        let nextStep = steps.first { !$0.done }
        let showSummaryRow = doneCount >= 2 && !expandGettingStarted && nextStep != nil

        return SurfacePanel(padding: 14) {
            if showSummaryRow, let next = nextStep {
                // Compact summary once the user is underway; chevron expands the full grid.
                gettingStartedSummaryRow(
                    steps: steps,
                    doneCount: doneCount,
                    next: next
                )
            } else {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Text("Getting started")
                            .font(.headline)
                        Spacer()
                        if doneCount >= 2 && nextStep != nil {
                            Button {
                                withAnimation(reduceMotion ? nil : HarnessMotion.settle) {
                                    expandGettingStarted = false
                                }
                            } label: {
                                Image(systemName: "chevron.up")
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                                    .frame(width: 20, height: 20)
                                    .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel("Collapse steps")
                        }
                        Button("Dismiss") {
                            appState.dismissGettingStarted()
                        }
                        .buttonStyle(.link)
                        .font(.caption)
                    }
                    gettingStartedStepGrid(steps: steps, wideGrid: wideGrid)
                }
            }
        }
    }

    private func gettingStartedSummaryRow(
        steps: [GettingStartedStep],
        doneCount: Int,
        next: GettingStartedStep
    ) -> some View {
        HStack(spacing: 8) {
            Button {
                next.action()
            } label: {
                Text("Getting started · \(doneCount) of \(steps.count) done · Next: \(next.name)")
                    .font(.callout.weight(.medium))
                    .foregroundStyle(HarnessPalette.inkPrimary)
                    .lineLimit(2)
                    .multilineTextAlignment(.leading)
                    .frame(maxWidth: .infinity, minHeight: 44, alignment: .leading)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Getting started, \(doneCount) of \(steps.count) done. Next: \(next.name)")

            Button {
                withAnimation(reduceMotion ? nil : HarnessMotion.settle) {
                    expandGettingStarted = true
                }
            } label: {
                Image(systemName: "chevron.down")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(HarnessPalette.inkSecondary)
                    .frame(width: 20, height: 20)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Show all steps")

            Button("Dismiss") {
                appState.dismissGettingStarted()
            }
            .buttonStyle(.link)
            .font(.caption)
        }
        .frame(minHeight: 44)
    }

    private func gettingStartedStepGrid(steps: [GettingStartedStep], wideGrid: Bool) -> some View {
        let nextTitle = steps.first { !$0.done }?.title
        let cols = wideGrid
            ? [GridItem(.flexible(), spacing: 8), GridItem(.flexible(), spacing: 8)]
            : [GridItem(.flexible())]

        return LazyVGrid(columns: cols, alignment: .leading, spacing: 8) {
            ForEach(Array(steps.enumerated()), id: \.offset) { _, step in
                gettingStartedStepRow(step: step, isNext: step.title == nextTitle)
            }
        }
    }

    private func gettingStartedStepRow(step: GettingStartedStep, isNext: Bool) -> some View {
        Button(action: step.action) {
            HStack(spacing: 8) {
                Image(systemName: step.done ? "checkmark.circle.fill" : "circle")
                    .foregroundStyle(step.done ? HarnessPalette.statusVerified : HarnessPalette.accentText)
                Text(step.title)
                    .font(.caption.weight(step.done ? .regular : .medium))
                    .foregroundStyle(step.done ? HarnessPalette.inkSecondary : HarnessPalette.inkPrimary)
                    .lineLimit(1)
                if isNext {
                    StatusPill(label: "Next", tone: .accent, showDot: false)
                }
                Spacer(minLength: 0)
                if !step.done {
                    Image(systemName: "chevron.right")
                        .font(.caption2)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 7)
            .overlay(alignment: .leading) {
                if !step.done {
                    RoundedRectangle(cornerRadius: 1.5, style: .continuous)
                        .fill(HarnessPalette.accentText)
                        .frame(width: 3)
                        .padding(.vertical, 7)
                }
            }
            .background(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .fill(HarnessPalette.surfaceSubtle)
            )
        }
        .buttonStyle(.plain)
    }

    private var hasMeasuredOptimization: Bool {
        appState.lastOptimizeReceipt != nil || appState.dashboard?.activeEndpoint.lastOptimizedAt != nil
    }

    private func beforeAfterView(_ dash: LLMOpDashboard, narrow: Bool) -> some View {
        let ba = dash.beforeAfter
        return VStack(alignment: .leading, spacing: 16) {
            // Active model & action bar
            SurfacePanel(padding: 16) {
                VStack(alignment: .leading, spacing: 12) {
                    HStack(alignment: .top, spacing: 10) {
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 8) {
                                Text(hasMeasuredOptimization ? "Optimization Results" : "Reference benchmark")
                                    .font(.headline)
                                if ba.referenceMeasurement == true || !hasMeasuredOptimization {
                                    StatusPill(label: "Not measured on this Mac yet", tone: .neutral, showDot: false)
                                }
                            }
                            Text(ba.provenance)
                                .font(.caption)
                                .foregroundStyle(HarnessPalette.inkSecondary)
                            let activeId = dash.activeEndpoint.modelId
                            HStack(spacing: 6) {
                                Text("Active model: \(activeId.isEmpty ? "None selected" : activeId)")
                                    .font(.caption.monospaced())
                                    .foregroundStyle(HarnessPalette.inkPrimary)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                                if !ba.modelId.isEmpty && !activeId.isEmpty && ba.modelId != activeId {
                                    StatusPill(label: "Different model", tone: .warning, showDot: false)
                                }
                            }
                            if let probeReceipt = ba.latestLiveProbe, let probe = probeReceipt.probe, probe.ok {
                                let msStr = MetricFormatting.latencyMs(probe.latencyMs)
                                let tpsStr = probe.tokensPerSecond.map { String(format: " · %.1f tok/s", $0) } ?? ""
                                Text("Latest live probe on \(probeReceipt.modelId): \(msStr)\(tpsStr) (\(MetricFormatting.relativeTimestamp(probeReceipt.createdAt)))")
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(HarnessPalette.statusVerified)
                            }
                        }
                        Spacer()
                        if !narrow {
                            heroCTAButtons(compact: false)
                        }
                    }
                    if narrow {
                        heroCTAButtons(compact: true)
                    }
                }
            }

            // Comparison rows table
            SurfacePanel(padding: 0) {
                VStack(spacing: 0) {
                    ForEach(Array(ba.rows.enumerated()), id: \.element.id) { idx, row in
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(spacing: 10) {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(row.metric)
                                        .font(.callout.weight(.semibold))
                                        .foregroundStyle(HarnessPalette.inkPrimary)
                                    Text(row.source)
                                        .font(.caption2)
                                        .foregroundStyle(HarnessPalette.inkSecondary)
                                }
                                Spacer(minLength: 8)
                                if row.tone == "accent" {
                                    // Config-derived estimate, not a measured gain: de-emphasise.
                                    StatusPill(label: "\(row.gain) (config)", tone: .neutral, showDot: false)
                                } else {
                                    StatusPill(
                                        label: row.gain,
                                        tone: row.tone == "verified"
                                            ? .verified
                                            : (row.tone == "regressed" || row.tone == "danger" ? .danger : .accent)
                                    )
                                }
                            }
                            HStack(spacing: 10) {
                                Text("Before: \(row.before)")
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                                Image(systemName: "arrow.right")
                                    .font(.caption2)
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                                Text("After: \(row.after)")
                                    .font(.caption.weight(.medium).monospacedDigit())
                                    .foregroundStyle(HarnessPalette.inkPrimary)
                            }
                        }
                        .padding(.horizontal, 16)
                        .padding(.vertical, 12)

                        if idx < ba.rows.count - 1 {
                            Divider().padding(.leading, 16)
                        }
                    }
                }
            }

            // Next steps CTA row (promote state-appropriate primary step)
            let hasModels = dash.localModelsCount > 0
            let isOptimized = dash.activeEndpoint.lastOptimizedAt != nil
            HStack(spacing: 10) {
                if !hasModels {
                    Button {
                        appState.selectedSection = .models
                    } label: {
                        Label("Add / Switch Model", systemImage: "square.stack.3d.up")
                    }
                    .buttonStyle(PrimaryActionButtonStyle(compact: true))
                } else {
                    Button {
                        appState.selectedSection = .models
                    } label: {
                        Label("Add / Switch Model", systemImage: "square.stack.3d.up")
                    }
                    .buttonStyle(.bordered)
                }

                if hasModels && !isOptimized && hasMeasuredOptimization {
                    Button {
                        appState.selectedSection = .optimize
                    } label: {
                        Label("Run Optimization", systemImage: "wand.and.stars")
                    }
                    .buttonStyle(PrimaryActionButtonStyle(compact: true))
                } else {
                    Button {
                        appState.selectedSection = .optimize
                    } label: {
                        Label("Run Optimization", systemImage: "wand.and.stars")
                    }
                    .buttonStyle(.bordered)
                }

                if hasModels && isOptimized {
                    Button {
                        appState.selectedSection = .harnesses
                    } label: {
                        Label("Connect a Harness", systemImage: "cable.connector")
                    }
                    .buttonStyle(PrimaryActionButtonStyle(compact: true))
                } else {
                    Button {
                        appState.selectedSection = .harnesses
                    } label: {
                        Label("Connect a Harness", systemImage: "cable.connector")
                    }
                    .buttonStyle(.bordered)
                }

                Spacer()
            }
        }
    }

    /// Hero CTA: before an optimization is measured the filled action is "Run Optimization";
    /// afterwards it stays "Continue to Usage Dashboard".
    @ViewBuilder
    private func heroCTAButtons(compact: Bool) -> some View {
        if hasMeasuredOptimization {
            Button("Continue to Usage Dashboard") {
                appState.markOnboardingCompleteAndShowUsage()
            }
            .buttonStyle(PrimaryActionButtonStyle(compact: compact))
        } else {
            Button("Run Optimization") {
                appState.selectedSection = .optimize
            }
            .buttonStyle(PrimaryActionButtonStyle(compact: compact))
            Button("View Usage Dashboard") {
                appState.markOnboardingCompleteAndShowUsage()
            }
            .buttonStyle(.bordered)
            .controlSize(compact ? .small : .regular)
        }
    }

    // MARK: - Ongoing Usage, Tokens & Cloud Cost Equivalent Dashboard

    private func usageView(_ dash: LLMOpDashboard, narrow: Bool) -> some View {
        let u = dash.usage
        let hw = dash.hardwareRuntime.hardware
        let selectedTier = u.costTiers.first { $0.id == appState.selectedCostTierId } ?? u.costTiers.first

        return VStack(alignment: .leading, spacing: 16) {
            // Top KPIs (tabular, honest, zero fake zeros)
            let cols = narrow
                ? [GridItem(.flexible()), GridItem(.flexible())]
                : Array(repeating: GridItem(.flexible(), spacing: 10), count: 3)

            LazyVGrid(columns: cols, spacing: 10) {
                SurfacePanel(padding: 14) {
                    HonestMetricCell(
                        label: "Tokens consumed",
                        value: MetricFormatting.compactTokens(u.totalTokens),
                        detail: "\(MetricFormatting.compactTokens(u.promptTokens)) in · \(MetricFormatting.compactTokens(u.completionTokens)) out"
                    )
                }
                SurfacePanel(padding: 14) {
                    HonestMetricCell(
                        label: "Cloud equiv. saved",
                        value: MetricFormatting.usd(selectedTier?.equivalentUsd),
                        detail: "vs. \(selectedTier?.name ?? "API") · \(MetricFormatting.usd(u.localApiSpendUsd)) local"
                    )
                }
                SurfacePanel(padding: 14) {
                    HonestMetricCell(
                        label: "Prefix cache hit rate",
                        value: MetricFormatting.percent(u.prefixHitRate),
                        detail: "\(u.prefixHits) of \(u.totalRequests) real reqs"
                    )
                }
                SurfacePanel(padding: 14) {
                    HonestMetricCell(
                        label: "Median latency",
                        value: MetricFormatting.latencyMs(u.medianLatencyMs),
                        detail: u.avgLatencyMs.map { "Avg \(MetricFormatting.latencyMs($0))" } ?? "No trace latency yet",
                        isMuted: u.medianLatencyMs == nil
                    )
                }
                SurfacePanel(padding: 14) {
                    let tps = dash.beforeAfter.latestLiveProbe?.probe?.tokensPerSecond
                    HonestMetricCell(
                        label: "Probe throughput",
                        value: tps.map { String(format: "%.1f tok/s", $0) } ?? "Unmeasured",
                        detail: tps != nil ? "Latest live probe" : "Run Optimize to measure",
                        isMuted: tps == nil
                    )
                }
                SurfacePanel(padding: 14) {
                    let swapStr = hw.swapUsedMb.map { String(format: "%.2f MB swap", $0) } ?? "Unmeasured"
                    let freeStr = hw.reclaimableRamGb.map { String(format: "%.1f GB free", $0) } ?? "Free unmeasured"
                    let wiredStr = hw.wiredLimitMb.map { "Wired \($0 / 1024) GB" } ?? "Wired unmeasured"
                    let wiredBad = hw.wiredLimitOk == false
                    HonestMetricCell(
                        label: "Memory health",
                        value: swapStr,
                        detail: wiredBad ? "\(freeStr) · \(wiredStr) (below target)" : "\(freeStr) · \(wiredStr)",
                        emphasizeWarning: wiredBad || ((hw.swapUsedMb ?? 0) > 1024),
                        isMuted: hw.swapUsedMb == nil
                    )
                }
            }

            // Cloud Cost Equivalent Comparison + Daily Activity
            let splitCols = narrow
                ? [GridItem(.flexible())]
                : [GridItem(.flexible(minimum: 260), spacing: 12), GridItem(.flexible(minimum: 260), spacing: 12)]

            LazyVGrid(columns: splitCols, alignment: .leading, spacing: 12) {
                // Cost equivalent card
                SurfacePanel(padding: 14) {
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Text("Cost equivalent vs. cloud APIs")
                                .font(.headline)
                            Spacer()
                            StatusPill(label: "\(MetricFormatting.usd(u.localApiSpendUsd)) local API", tone: .verified, showDot: false)
                        }
                        ForEach(u.costTiers) { tier in
                            let selected = tier.id == appState.selectedCostTierId
                            Button {
                                appState.selectedCostTierId = tier.id
                            } label: {
                                HStack(spacing: 8) {
                                    Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                                        .font(.caption)
                                        .foregroundStyle(selected ? HarnessPalette.accentText : HarnessPalette.inkSecondary)
                                    Text(tier.name)
                                        .font(.callout.weight(selected ? .semibold : .regular))
                                        .foregroundStyle(HarnessPalette.inkPrimary)
                                    Text(String(format: "$%.2f / $%.2f per 1M", tier.inputPer1mUsd, tier.outputPer1mUsd))
                                        .font(.caption2.monospacedDigit())
                                        .foregroundStyle(HarnessPalette.inkSecondary)
                                    Spacer()
                                    Text(MetricFormatting.usd(tier.equivalentUsd))
                                        .font(.callout.weight(.semibold).monospacedDigit())
                                        .foregroundStyle(selected ? HarnessPalette.accentText : HarnessPalette.inkPrimary)
                                }
                                .padding(.vertical, 3)
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel("\(tier.name): \(MetricFormatting.usd(tier.equivalentUsd)) equivalent")
                            .accessibilityAddTraits(selected ? .isSelected : [])
                        }
                        let rateNote = u.rateCardDate.map { " (rate card \($0))" } ?? ""
                        Text(
                            u.sourceDbPresent
                                ? "Estimate only\(rateNote) — computed from real prompt/completion tokens in \(u.sourceDb)."
                                : "No usage DB found at \(u.sourceDb). Send a prompt through OjasRun to record real token telemetry."
                        )
                            .font(.caption2)
                            .foregroundStyle(HarnessPalette.inkSecondary)
                    }
                }

                // Daily Token Activity bar chart
                SurfacePanel(padding: 14) {
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Text("Daily token activity")
                                .font(.headline)
                            Spacer()
                            Toggle("Include tests (\(u.excludedTestTraces))", isOn: Binding(
                                get: { appState.includeTestTraces },
                                set: { val in
                                    appState.includeTestTraces = val
                                    Task { await appState.refreshDashboard() }
                                }
                            ))
                            .font(.caption)
                            .toggleStyle(.checkbox)
                        }

                        if u.daily.isEmpty {
                            Text("No recorded sessions yet. Send a prompt through OjasRun or any connected harness.")
                                .font(.callout)
                                .foregroundStyle(HarnessPalette.inkSecondary)
                                .frame(maxWidth: .infinity, minHeight: 110, alignment: .leading)
                        } else {
                            let visibleDays = Array(u.daily.suffix(30))
                            let maxTokens = max(1, visibleDays.map(\.totalTokens).max() ?? 1)
                            VStack(alignment: .leading, spacing: 4) {
                                Text("Last 30 days · \(visibleDays.first?.date ?? "") to \(visibleDays.last?.date ?? "")")
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                                HStack(alignment: .bottom, spacing: visibleDays.count > 14 ? 3 : 10) {
                                    ForEach(visibleDays) { pt in
                                        let ratio = CGFloat(pt.totalTokens) / CGFloat(maxTokens)
                                        VStack(spacing: 4) {
                                            if visibleDays.count <= 14 {
                                                Text(MetricFormatting.compactTokens(pt.totalTokens).replacingOccurrences(of: " tok", with: ""))
                                                    .font(.caption2.monospacedDigit())
                                                    .foregroundStyle(HarnessPalette.inkSecondary)
                                            }
                                            RoundedRectangle(cornerRadius: 3, style: .continuous)
                                                .fill(pt.totalTokens > 0 ? HarnessPalette.accentBlue : HarnessPalette.surfaceSubtle)
                                                .frame(height: pt.totalTokens > 0 ? max(5, 86 * ratio) : 2)
                                            if visibleDays.count <= 14 {
                                                Text(String(pt.date.suffix(5)))
                                                    .font(.caption2.monospacedDigit())
                                                    .foregroundStyle(HarnessPalette.inkSecondary)
                                                    .lineLimit(1)
                                            }
                                        }
                                        .frame(maxWidth: .infinity)
                                        .help("\(pt.date): \(MetricFormatting.compactTokens(pt.totalTokens)) across \(pt.requests) requests")
                                        .accessibilityElement(children: .ignore)
                                        .accessibilityLabel("\(pt.date): \(MetricFormatting.compactTokens(pt.totalTokens)) across \(pt.requests) requests")
                                    }
                                }
                                .frame(height: visibleDays.count > 14 ? 102 : 126, alignment: .bottom)
                                if visibleDays.count > 14 {
                                    HStack {
                                        Text(String(visibleDays.first?.date.suffix(5) ?? ""))
                                        Spacer()
                                        Text(String(visibleDays.last?.date.suffix(5) ?? ""))
                                    }
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                                }
                            }
                        }
                    }
                }
            }

            // Per-model breakdown table
            if !u.byModel.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Usage by model")
                        .font(.headline)
                    SurfacePanel(padding: 0) {
                        VStack(spacing: 0) {
                            ForEach(Array(u.byModel.enumerated()), id: \.element.id) { idx, row in
                                HStack(spacing: 10) {
                                    VStack(alignment: .leading, spacing: 1) {
                                        Text(row.model)
                                            .font(.callout.weight(.medium))
                                            .foregroundStyle(HarnessPalette.inkPrimary)
                                            .lineLimit(1)
                                        Text(
                                            narrow
                                                ? "\(row.requests) reqs · prefix \(MetricFormatting.percent(row.prefixHitRate)) · \((row.avgLatencyMs ?? 0) <= 0 ? "Unmeasured" : MetricFormatting.latencyMs(row.avgLatencyMs)) · \(MetricFormatting.compactTokens(row.totalTokens))"
                                                : "\(row.requests) reqs · prefix \(MetricFormatting.percent(row.prefixHitRate))"
                                        )
                                            .font(.caption2.monospacedDigit())
                                            .foregroundStyle(HarnessPalette.inkSecondary)
                                            .lineLimit(narrow ? 2 : 1)
                                    }
                                    Spacer()
                                    if !narrow {
                                        Text((row.avgLatencyMs ?? 0) <= 0 ? "Unmeasured" : MetricFormatting.latencyMs(row.avgLatencyMs))
                                            .font(.caption.monospacedDigit())
                                            .foregroundStyle(HarnessPalette.inkSecondary)
                                            .frame(width: 70, alignment: .trailing)
                                        Text(MetricFormatting.compactTokens(row.totalTokens))
                                            .font(.caption.monospacedDigit())
                                            .foregroundStyle(HarnessPalette.inkPrimary)
                                            .frame(width: 84, alignment: .trailing)
                                    }
                                    let tierEquiv: Double = {
                                        if let t = selectedTier {
                                            return (Double(row.promptTokens) / 1_000_000.0) * t.inputPer1mUsd
                                                + (Double(row.completionTokens) / 1_000_000.0) * t.outputPer1mUsd
                                        }
                                        return row.sonnetEquivalentUsd
                                    }()
                                    Text(MetricFormatting.usd(tierEquiv))
                                        .font(.caption.weight(.semibold).monospacedDigit())
                                        .foregroundStyle(HarnessPalette.statusVerified)
                                        .frame(width: 66, alignment: .trailing)
                                }
                                .padding(.horizontal, 14)
                                .padding(.vertical, 9)
                                if idx < u.byModel.count - 1 {
                                    Divider().padding(.leading, 14)
                                }
                            }
                        }
                    }
                }
            }

            // Live Optimization Stack strip
            SurfacePanel(padding: 12) {
                let rt = dash.hardwareRuntime
                let portLabel = URL(string: rt.ojasrunUrl)?.port.map { ":\($0)" } ?? ""
                let harnesses = appState.connectors.filter { ($0.role ?? "harness") != "runtime_provider" }
                let syncedCount = harnesses.filter { $0.syncState == "synced" }.count
                let driftedCount = harnesses.filter { $0.syncState == "drifted" }.count
                let engineState = rt.runtime?.state?.replacingOccurrences(of: "_", with: " ").capitalized ?? (rt.ojasrunOnline ? "Online" : "Offline")
                let reqSuffix = rt.runtime?.activeRequests.map { $0 > 0 ? " · \($0) active req" : "" } ?? ""
                let activeLabel = (rt.runtime?.model?.isEmpty == false ? rt.runtime?.model : nil)
                    ?? (dash.activeEndpoint.modelId.isEmpty ? "None" : dash.activeEndpoint.modelId)
                HStack(spacing: 12) {
                    StatusPill(label: rt.ojasrunOnline ? "OjasRun \(portLabel) · \(engineState)" : "OjasRun Offline", tone: rt.ojasrunOnline ? .verified : .warning)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Active: \(activeLabel)\(reqSuffix)")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(HarnessPalette.inkPrimary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        let verifiedCaps: String = {
                            guard let caps = appState.activeLocalModel?.capabilities, !caps.isEmpty else { return "" }
                            let okNames = caps.compactMap { k, v -> String? in
                                if v.boolValue == true { return k }
                                if let s = v.stringValue?.lowercased(), s == "verified" || s == "ok" || s == "passed" { return k }
                                if let obj = v.objectValue, obj["status"]?.stringValue?.lowercased() == "verified" || obj["ok"]?.boolValue == true { return k }
                                return nil
                            }.sorted()
                            return okNames.isEmpty ? "" : " · Verified: \(okNames.joined(separator: ", "))"
                        }()
                        Text("Harnesses: \(syncedCount) synced" + (driftedCount > 0 ? " · \(driftedCount) drifted" : "") + verifiedCaps)
                            .font(.caption2)
                            .foregroundStyle(driftedCount > 0 ? HarnessPalette.statusWarning : HarnessPalette.inkSecondary)
                    }
                    Spacer()
                    if driftedCount > 0 {
                        Button("Sync Drifted (\(driftedCount))") {
                            Task { await appState.syncAllHarnesses() }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(appState.isSyncingHarnesses)
                    }
                    Button("Optimize") { appState.selectedSection = .optimize }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    Button("Harnesses") { appState.selectedSection = .harnesses }
                        .buttonStyle(PrimaryActionButtonStyle(compact: true))
                }
            }
        }
    }
}
