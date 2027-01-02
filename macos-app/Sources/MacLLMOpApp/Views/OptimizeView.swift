import MacLLMOpCore
import SwiftUI

struct OptimizeView: View {
    @Environment(AppState.self) private var appState
    @State private var showReceipts = false

    var body: some View {
        @Bindable var state = appState

        let hasSelectedModel = !(appState.activeEndpoint?.modelId ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty

        GeometryReader { geo in
            let narrow = geo.size.width < LayoutMetrics.compactWidth
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    // Header
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(alignment: .firstTextBaseline) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Advanced Engine Profile Settings")
                                    .font(.title2.weight(.semibold))
                                Text("Per-model profiles are applied automatically during activation. Use overrides here to tune the active OjasRun runtime profile.")
                                    .font(.callout)
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                            }
                            Spacer()
                            Button {
                                Task { await appState.runOptimizationPipeline() }
                            } label: {
                                HStack(spacing: 6) {
                                    if appState.isOptimizing {
                                        ProgressView().controlSize(.small)
                                    } else {
                                        Image(systemName: "wand.and.stars")
                                    }
                                    Text(appState.isOptimizing ? "Optimizing..." : (state.runProbeOnOptimize ? "Apply & Benchmark" : "Apply Recipe (No Probe)"))
                                }
                            }
                            .buttonStyle(PrimaryActionButtonStyle())
                            .disabled(!appState.bridgeConnected || appState.isOptimizing || !hasSelectedModel || appState.enabledTechniqueIds.isEmpty)
                            .help(appState.enabledTechniqueIds.isEmpty ? "Enable at least one optimization technique before applying." : "Apply selected techniques and verify with a live probe.")
                        }
                        let liveMutatedCount = ["auto_kvzip", "rw_concurrency"].filter { appState.enabledTechniqueIds.contains($0) }.count
                        Text("\(appState.enabledTechniqueIds.count) technique(s) enabled (\(liveMutatedCount) apply live to OjasRun runtime config) · live probe \(state.runProbeOnOptimize ? "enabled" : "off")")
                            .font(.caption)
                            .foregroundStyle(HarnessPalette.inkSecondary)
                    }

                    // Active model summary bar
                    SurfacePanel(padding: 14) {
                        HStack(spacing: 12) {
                            Image(systemName: "cpu")
                                .font(.title3)
                                .foregroundStyle(HarnessPalette.accentBlue)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(hasSelectedModel ? (appState.activeEndpoint?.modelId ?? "") : "No model selected")
                                    .font(.callout.weight(.semibold))
                                    .foregroundStyle(hasSelectedModel ? HarnessPalette.inkPrimary : HarnessPalette.statusWarning)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                                Text(hasSelectedModel ? (appState.activeEndpoint?.baseUrl ?? "Endpoint unconfigured") : "Choose a local model in Models before applying optimizations.")
                                    .font(.caption.monospaced())
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                            }
                            Spacer()
                            Toggle("Run live latency probe", isOn: $state.runProbeOnOptimize)
                                .font(.caption)
                                .toggleStyle(.checkbox)
                            Button("Change Model") {
                                appState.selectedSection = .models
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        }
                    }

                    // Inline result card for the most recent optimization run
                    if let rec = appState.lastOptimizeReceipt {
                        SurfacePanel(padding: 14) {
                            HStack(spacing: 10) {
                                StatusPill.forStatus(rec.status)
                                VStack(alignment: .leading, spacing: 2) {
                                    let probeDesc: String = {
                                        if let p = rec.probe, p.ok {
                                            let tps = p.tokensPerSecond.map { String(format: " · %.1f tok/s", $0) } ?? ""
                                            return "Last run verified: \(MetricFormatting.latencyMs(p.latencyMs))\(tps)"
                                        }
                                        if let reason = rec.probe?.reason {
                                            return "Probe skipped/failed: \(reason)"
                                        }
                                        return "Recipe saved (\(rec.techniques.count) technique(s))"
                                    }()
                                    Text(probeDesc)
                                        .font(.callout.weight(.medium))
                                        .foregroundStyle(HarnessPalette.inkPrimary)
                                    HStack(spacing: 8) {
                                        Text(rec.modelId)
                                            .font(.caption2.monospaced())
                                            .foregroundStyle(HarnessPalette.inkSecondary)
                                        if let applied = rec.runtimeApplied {
                                            Text(applied ? "· Runtime config confirmed" : "· Runtime not mutated")
                                                .font(.caption2)
                                                .foregroundStyle(applied ? HarnessPalette.statusVerified : HarnessPalette.inkSecondary)
                                        }
                                        Text("· \(MetricFormatting.relativeTimestamp(rec.createdAt))")
                                            .font(.caption2)
                                            .foregroundStyle(HarnessPalette.inkSecondary)
                                    }
                                }
                                Spacer()
                            }
                        }
                    }

                // 6 Optimization techniques checklist
                if let techniques = appState.dashboard?.optimization.techniques {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack(spacing: 10) {
                            Text("Optimization pipeline (\(appState.enabledTechniqueIds.count) of \(techniques.count) enabled)")
                                .font(.headline)
                            Spacer()
                            Button("Recommended") {
                                appState.applyRecommendedTechniques()
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .help("Enable the recommended set of safe Apple Silicon optimizations.")
                            HStack(spacing: 4) {
                                Button("All") {
                                    appState.enabledTechniqueIds = Set(techniques.map(\.id))
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                                Button("None") {
                                    appState.enabledTechniqueIds = []
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                            }
                        }
                        if appState.enabledTechniqueIds.isEmpty {
                            Text("Select a technique, or use Recommended, before applying optimizations.")
                                .font(.caption)
                                .foregroundStyle(HarnessPalette.statusWarning)
                        }

                        SurfacePanel(padding: 0) {
                            VStack(spacing: 0) {
                                ForEach(Array(techniques.enumerated()), id: \.element.id) { idx, tech in
                                    let isOn = Binding<Bool>(
                                        get: { appState.enabledTechniqueIds.contains(tech.id) },
                                        set: { val in
                                            if val { appState.enabledTechniqueIds.insert(tech.id) }
                                            else { appState.enabledTechniqueIds.remove(tech.id) }
                                        }
                                    )
                                    HStack(alignment: .top, spacing: 12) {
                                        Toggle("", isOn: isOn)
                                            .labelsHidden()
                                            .accessibilityLabel(tech.name)
                                            .toggleStyle(.switch)
                                            .tint(HarnessPalette.accentBlue)
                                            .controlSize(.small)
                                            .padding(.top, 2)
                                        VStack(alignment: .leading, spacing: 3) {
                                            HStack(spacing: 8) {
                                                Text(plainEnglishLabel(for: tech))
                                                    .font(.callout.weight(.semibold))
                                                    .foregroundStyle(HarnessPalette.inkPrimary)
                                                statusPill(for: tech.status)
                                            }
                                            Text("\(tech.name) · \(tech.id)")
                                                .font(.caption2.monospaced())
                                                .foregroundStyle(HarnessPalette.inkSecondary)
                                            Text(tech.description)
                                                .font(.caption)
                                                .foregroundStyle(HarnessPalette.inkSecondary)
                                            Text("Expected benefit: \(tech.benefit)")
                                                .font(.caption2.weight(.medium))
                                                .foregroundStyle(HarnessPalette.accentText)
                                            if tech.id == "metal_wired_limit" {
                                                Toggle("Auto-prompt on model load", isOn: $state.autoRaiseWiredLimitOnLoad)
                                                    .toggleStyle(.checkbox)
                                                    .font(.caption)
                                                    .padding(.top, 2)
                                            }
                                        }
                                        Spacer()
                                        if tech.id == "metal_wired_limit" && (appState.needsWiredLimitBoost || tech.status != "active") {
                                            let target = appState.recommendedWiredLimitMB ?? 42000
                                            Button {
                                                Task { _ = await appState.applyMetalWiredLimit(interactive: true) }
                                            } label: {
                                                HStack(spacing: 5) {
                                                    if appState.isApplyingWiredLimit {
                                                        ProgressView().controlSize(.small)
                                                        Text("Raising...")
                                                    } else {
                                                        Image(systemName: "lock.open")
                                                        Text("Raise to \(target) MB...")
                                                    }
                                                }
                                            }
                                            .buttonStyle(.bordered)
                                            .controlSize(.small)
                                            .disabled(appState.isApplyingWiredLimit)
                                            .help("Triggers the native macOS Touch ID / administrator password prompt to raise iogpu.wired_limit_mb.")
                                        }
                                    }
                                    .padding(.horizontal, 14)
                                    .padding(.vertical, 12)

                                    if idx < techniques.count - 1 {
                                        Divider().padding(.leading, 14)
                                    }
                                }
                            }
                        }
                    }
                }

                // Next-step shortcuts (promote Connect to Harnesses after optimizing)
                HStack(spacing: 10) {
                    Button {
                        appState.dashboardMode = .beforeAfter
                        appState.selectedSection = .dashboard
                    } label: {
                        Label("View Before vs. After", systemImage: "chart.bar.xaxis")
                    }
                    .buttonStyle(.bordered)

                    Button {
                        appState.selectedSection = .harnesses
                    } label: {
                        Label("Connect to Harnesses", systemImage: "cable.connector")
                    }
                    .buttonStyle(PrimaryActionButtonStyle(compact: true))

                    Spacer()
                }

                // Collapsible receipt history
                if let receipts = appState.dashboard?.optimization.receipts, !receipts.isEmpty {
                    SurfacePanel(padding: 12) {
                        DisclosureGroup("Optimization history (\(receipts.count))", isExpanded: $showReceipts) {
                            VStack(spacing: 6) {
                                ForEach(receipts) { rec in
                                    HStack(spacing: 10) {
                                        StatusPill.forStatus(rec.status)
                                        Text(rec.modelId)
                                            .font(.caption.monospaced())
                                            .lineLimit(1)
                                        Spacer()
                                        if let probe = rec.probe, probe.ok {
                                            let tps = probe.tokensPerSecond.map { String(format: " · %.1f tok/s", $0) } ?? ""
                                            Text("\(MetricFormatting.latencyMs(probe.latencyMs))\(tps)")
                                                .font(.caption2.monospacedDigit())
                                                .foregroundStyle(HarnessPalette.inkSecondary)
                                        }
                                        Text(MetricFormatting.relativeTimestamp(rec.createdAt))
                                            .font(.caption2)
                                            .foregroundStyle(HarnessPalette.inkSecondary)
                                    }
                                }
                            }
                            .padding(.top, 8)
                        }
                        .font(.callout.weight(.semibold))
                    }
                }
            }
            .padding(narrow ? 12 : 22)
        }
        }
    }

    private func plainEnglishLabel(for tech: OptimizationTechnique) -> String {
        switch tech.id {
        case "metal_wired_limit": return "macOS GPU Memory Limit"
        case "speculative_decoding", "dflash2": return "Fast Draft Decoding"
        case "rw_concurrency": return "Parallel Request Handling"
        case "auto_kvzip": return "Long-Session Context Compression"
        case "priority_lanes": return "Interactive Request Priority"
        case "helper_offload": return "Background Task Offload"
        default: return tech.name
        }
    }

    private func statusPill(for status: String) -> some View {
        switch status {
        case "active": return StatusPill(label: "Active", tone: .verified)
        case "configured": return StatusPill(label: "Configured", tone: .warning)
        case "ready": return StatusPill(label: "Ready", tone: .accent)
        case "requires_sudo": return StatusPill(label: "Needs setup", tone: .warning)
        default: return StatusPill(label: "Offline", tone: .neutral, showDot: false)
        }
    }
}
