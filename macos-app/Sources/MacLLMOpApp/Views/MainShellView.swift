import SwiftUI

struct MainShellView: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        @Bindable var state = appState

        GeometryReader { geo in
            let isCompact = geo.size.width < LayoutMetrics.compactWidth

            ZStack(alignment: .bottom) {
                if isCompact {
                    compactLayout(state: state)
                } else {
                    splitLayout(state: state)
                }

                if let toast = appState.toastMessage {
                    toastBar(message: toast, detail: appState.toastDetail, isError: appState.toastIsError)
                        .padding(.bottom, 12)
                        .padding(.horizontal, 16)
                        .transition(reduceMotion ? .opacity : .move(edge: .bottom).combined(with: .opacity))
                }
            }
            .animation(reduceMotion ? nil : HarnessMotion.settle, value: appState.toastMessage)
            .background(HarnessPalette.canvas)
            .sheet(isPresented: $state.showQuickPalette) {
                QuickConnectPalette()
                    .environment(appState)
            }
            .alert(
                "Connect all installed harnesses?",
                isPresented: $state.showConnectAllConfirmation
            ) {
                Button("Connect All") {
                    Task { await appState.connectAllAvailable() }
                }
                Button("Cancel", role: .cancel) {}
            } message: {
                Text("This runs health checks and writes isolated config files for each detected harness (\(appState.detectedCount) installed).")
            }
        }
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                Button {
                    appState.showActivityPopover.toggle()
                    if appState.showActivityPopover {
                        appState.markActivityRead()
                    }
                } label: {
                    Label(
                        "Activity",
                        systemImage: appState.unreadActivityCount > 0 ? "bell.badge" : "bell"
                    )
                }
                .help("View recent activity and errors")
                .popover(isPresented: $state.showActivityPopover, arrowEdge: .bottom) {
                    activityPopover
                }

                Button {
                    appState.showQuickPalette = true
                } label: {
                    Label("Commands", systemImage: "command")
                }
                .help("Open Quick Command Palette (⌘K)")

                Button {
                    Task { await appState.refreshAll() }
                } label: {
                    Label("Refresh", systemImage: "arrow.clockwise")
                }
                .help("Refresh telemetry, models, and harnesses (⌘R)")
            }
        }
    }

    private var activityPopover: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Activity")
                    .font(.headline)
                Spacer()
                if !appState.activityLog.isEmpty {
                    Button("Clear") {
                        appState.clearActivityLog()
                    }
                    .buttonStyle(.link)
                    .font(.caption)
                }
            }
            if appState.activityLog.isEmpty {
                Text("No recent events yet.")
                    .font(.callout)
                    .foregroundStyle(HarnessPalette.inkSecondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.vertical, 12)
            } else {
                ScrollView {
                    VStack(spacing: 8) {
                        ForEach(appState.activityLog) { event in
                            HStack(alignment: .top, spacing: 8) {
                                Image(systemName: event.isError ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
                                    .font(.caption)
                                    .foregroundStyle(event.isError ? HarnessPalette.statusDanger : HarnessPalette.statusVerified)
                                    .padding(.top, 2)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(event.message)
                                        .font(.caption.weight(.medium))
                                        .foregroundStyle(HarnessPalette.inkPrimary)
                                    if let detail = event.detail, !detail.isEmpty {
                                        Text(detail)
                                            .font(.caption2)
                                            .foregroundStyle(HarnessPalette.inkSecondary)
                                            .lineLimit(3)
                                    }
                                    Text(event.timestamp.formatted(date: .omitted, time: .shortened))
                                        .font(.caption2.monospacedDigit())
                                        .foregroundStyle(HarnessPalette.inkSecondary)
                                }
                                Spacer(minLength: 4)
                                Button {
                                    let text = event.detail.map { "\(event.message)\n\($0)" } ?? event.message
                                    copyToClipboard(text)
                                } label: {
                                    Image(systemName: "doc.on.doc")
                                        .font(.caption2)
                                }
                                .buttonStyle(.plain)
                                .foregroundStyle(HarnessPalette.inkSecondary)
                                .help("Copy event details")
                            }
                            .padding(.vertical, 3)
                            Divider()
                        }
                    }
                }
                .frame(maxHeight: 280)
            }
        }
        .padding(14)
        .frame(width: 320)
    }

    private func splitLayout(state: AppState) -> some View {
        @Bindable var bindable = state
        return NavigationSplitView {
            VStack(alignment: .leading, spacing: 0) {
                HStack(spacing: 8) {
                    Image(systemName: "cpu.fill")
                        .font(.subheadline)
                        .foregroundStyle(HarnessPalette.accentBlue)
                    Text("MacLLMOp")
                        .font(.headline.weight(.semibold))
                        .foregroundStyle(HarnessPalette.inkPrimary)
                    Spacer()
                }
                .padding(.horizontal, 16)
                .padding(.top, 12)
                .padding(.bottom, 6)

                List(selection: $bindable.selectedSection) {
                    Section {
                        ForEach(NavSection.allCases) { section in
                            NavigationLink(value: section) {
                                HStack {
                                    Label(section.rawValue, systemImage: section.symbol)
                                    Spacer()
                                    badge(for: section)
                                }
                            }
                        }
                    }
                }
                .listStyle(.sidebar)

                Divider()
                BridgeStatusView(compact: false)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
            }
            .navigationSplitViewColumnWidth(min: 195, ideal: 218, max: 248)
        } detail: {
            detailPane
        }
    }

    private func compactLayout(state: AppState) -> some View {
        VStack(spacing: 0) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(NavSection.allCases) { section in
                        let selected = state.selectedSection == section
                        Button {
                            state.selectedSection = section
                        } label: {
                            VStack(spacing: 2) {
                                Image(systemName: section.symbol)
                                    .font(.system(size: 13, weight: selected ? .semibold : .regular))
                                Text(section.rawValue)
                                    .font(.system(size: 9.5, weight: selected ? .semibold : .medium))
                                    .lineLimit(1)
                            }
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(
                                RoundedRectangle(cornerRadius: 8, style: .continuous)
                                    .fill(selected ? HarnessPalette.accentBlue.opacity(0.14) : Color.clear)
                            )
                            .foregroundStyle(selected ? HarnessPalette.accentBlue : HarnessPalette.inkSecondary)
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(section.rawValue)
                        .accessibilityAddTraits(selected ? .isSelected : [])
                    }
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
            }
            .background(HarnessPalette.surface)
            BridgeStatusView(compact: true)
                .padding(.horizontal, 12)
                .padding(.vertical, 4)
                .background(HarnessPalette.canvas)
            Divider()
            detailPane
        }
    }

    @ViewBuilder
    private var detailPane: some View {
        VStack(spacing: 0) {
            if let err = appState.bannerError {
                HStack(spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(HarnessPalette.statusDanger)
                    Text(err)
                        .font(.callout)
                        .foregroundStyle(HarnessPalette.inkPrimary)
                        .lineLimit(2)
                    Spacer()
                    Button("Copy") {
                        copyToClipboard(err)
                        appState.showToast("Copied error details.", isError: false)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    Button("Retry") {
                        Task {
                            if appState.bridgeConnected {
                                await appState.refreshAll()
                            } else {
                                await appState.startBridgeAndLoad()
                            }
                        }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 8)
                .background(HarnessPalette.statusDanger.opacity(0.10))
                Divider()
            }

            Group {
                switch appState.selectedSection {
                case .dashboard:
                    DashboardView()
                case .models:
                    ModelsView()
                case .optimize:
                    OptimizeView()
                case .harnesses:
                    ConnectorsView()
                case .runs:
                    RunsInspectorView()
                case .security:
                    SecurityView()
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .background(HarnessPalette.canvas)
    }

    @ViewBuilder
    private func badge(for section: NavSection) -> some View {
        switch section {
        case .models:
            if appState.activeDownloadCount > 0 {
                StatusPill(label: "\(appState.activeDownloadCount) DL", tone: .accent, showDot: false)
            } else if !appState.localModels.isEmpty {
                Text("\(appState.localModels.count)")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(HarnessPalette.inkSecondary)
            }
        case .harnesses:
            if appState.connectedCount > 0 {
                Text("\(appState.connectedCount) live")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(HarnessPalette.statusVerified)
            } else if appState.detectedCount > 0 {
                Text("\(appState.detectedCount) ready")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(HarnessPalette.inkSecondary)
            }
        case .runs:
            if !appState.runs.isEmpty {
                Text("\(appState.runs.count)")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(HarnessPalette.inkSecondary)
            }
        default:
            EmptyView()
        }
    }

    private func toastBar(message: String, detail: String? = nil, isError: Bool) -> some View {
        HStack(spacing: 8) {
            Image(systemName: isError ? "exclamationmark.circle.fill" : "checkmark.circle.fill")
                .foregroundStyle(isError ? HarnessPalette.statusDanger : HarnessPalette.statusVerified)
            VStack(alignment: .leading, spacing: 1) {
                Text(message)
                    .font(.callout)
                    .foregroundStyle(HarnessPalette.inkPrimary)
                    .lineLimit(2)
                if let detail, !detail.isEmpty {
                    Text(detail)
                        .font(.caption2)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                        .lineLimit(1)
                }
            }
            if isError {
                Button("Copy details") {
                    copyToClipboard(detail.map { "\(message)\n\($0)" } ?? message)
                }
                .buttonStyle(.bordered)
                .controlSize(.mini)
            }
            Button {
                appState.toastMessage = nil
                appState.toastDetail = nil
            } label: {
                Image(systemName: "xmark")
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(HarnessPalette.inkSecondary)
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Dismiss notification")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .background(
            Capsule(style: .continuous)
                .fill(HarnessPalette.surface)
                .shadow(color: .black.opacity(0.14), radius: 12, y: 4)
        )
        .overlay(
            Capsule(style: .continuous)
                .strokeBorder(isError ? HarnessPalette.statusDanger.opacity(0.35) : HarnessPalette.hairline, lineWidth: 1)
        )
    }
}

private struct BridgeStatusView: View {
    @Environment(AppState.self) private var appState
    let compact: Bool

    var body: some View {
        let portLabel = URL(string: appState.dashboard?.hardwareRuntime.ojasrunUrl ?? "")?.port.map { ":\($0)" } ?? ""
        let ojasOnline = appState.dashboard?.hardwareRuntime.ojasrunOnline ?? false
        if compact {
            HStack(spacing: 6) {
                Circle()
                    .fill(appState.bridgeConnected ? HarnessPalette.statusVerified : HarnessPalette.statusWarning)
                    .frame(width: 6, height: 6)
                Text(appState.bridgeConnected ? "Bridge ready" : "Connecting...")
                    .font(.caption2)
                    .foregroundStyle(HarnessPalette.inkSecondary)
                if appState.dashboard?.hardwareRuntime != nil {
                    Text("·")
                        .foregroundStyle(HarnessPalette.inkSecondary)
                    Circle()
                        .fill(ojasOnline ? HarnessPalette.statusVerified : HarnessPalette.inkSecondary)
                        .frame(width: 6, height: 6)
                    Text(ojasOnline ? "OjasRun \(portLabel)" : "OjasRun offline")
                        .font(.caption2)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }
                Spacer()
                if appState.sandboxExecAvailable {
                    Label("Sandbox", systemImage: "lock.fill")
                        .font(.caption2)
                        .foregroundStyle(HarnessPalette.statusVerified)
                }
            }
            .help("Bridge endpoint: \(appState.bridgeAddress)")
        } else {
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 6) {
                    Circle()
                        .fill(appState.bridgeConnected ? HarnessPalette.statusVerified : HarnessPalette.statusWarning)
                        .frame(width: 7, height: 7)
                    Text(appState.bridgeConnected ? "Bridge ready" : "Connecting...")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(HarnessPalette.inkPrimary)
                    Spacer()
                    if appState.sandboxExecAvailable {
                        Label("Sandbox", systemImage: "lock.fill")
                            .font(.caption2.weight(.medium))
                            .foregroundStyle(HarnessPalette.statusVerified)
                    }
                }
                if appState.dashboard?.hardwareRuntime != nil {
                    HStack(spacing: 6) {
                        Circle()
                            .fill(ojasOnline ? HarnessPalette.statusVerified : HarnessPalette.inkSecondary)
                            .frame(width: 6, height: 6)
                        Text(ojasOnline ? "OjasRun \(portLabel)" : "OjasRun offline")
                            .font(.caption2)
                            .foregroundStyle(HarnessPalette.inkSecondary)
                    }
                }
            }
            .help("Loopback bridge: \(appState.bridgeAddress) (inspect full details in Security)")
        }
    }
}
