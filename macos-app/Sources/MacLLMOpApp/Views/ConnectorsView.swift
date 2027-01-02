import MacLLMOpCore
import SwiftUI

struct ConnectorsView: View {
    @Environment(AppState.self) private var appState
    @State private var customEndpointURL = ""
    @State private var openBotTaskText = ""
    @State private var selectedOpenBotAgentId = ""
    @State private var piBaseURL = "http://127.0.0.1:8765/v1"
    @State private var piModelId = ""
    @State private var localApiKey = ""
    @State private var copiedConfigId: String?
    @State private var copyResetTask: Task<Void, Never>?
    @State private var showConfigSnippet = false
    @State private var narrowNavPath: [String] = []
    @State private var pendingRestoreConnectorId: String?

    private var operationsBusy: Bool {
        appState.isConnectingAll || appState.isSyncingHarnesses || !appState.busyConnectorIds.isEmpty
    }

    private func seedPiFromActiveEndpoint() {
        guard let active = appState.activeEndpoint else { return }
        if !active.baseUrl.isEmpty {
            piBaseURL = active.baseUrl
        }
        if !active.modelId.isEmpty {
            piModelId = active.modelId
        }
    }

    var body: some View {
        @Bindable var state = appState
        GeometryReader { geo in
            let narrow = geo.size.width < LayoutMetrics.compactWidth
            VStack(spacing: 0) {
                // Active optimized endpoint banner for one-click wiring
                if let active = appState.activeEndpoint, !active.modelId.isEmpty {
                    HStack(spacing: 8) {
                        StatusPill(
                            label: active.serveState == "serving" ? "Optimized Endpoint" : "Active Model",
                            tone: active.serveState == "serving" ? .verified : .accent
                        )
                        Text(active.baseUrl)
                            .font(.caption.monospaced().weight(.medium))
                            .foregroundStyle(HarnessPalette.inkPrimary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        if !narrow {
                            Text("· \(active.modelId)")
                                .font(.caption.monospaced())
                                .foregroundStyle(HarnessPalette.inkSecondary)
                                .lineLimit(1)
                                .truncationMode(.middle)
                        }
                        Spacer()
                        if let current = selectedConnector, current.detected {
                            Button("Wire to \(current.name)") {
                                let opts: [String: Any] = ["base_url": active.baseUrl, "model": active.modelId]
                                Task { await appState.connectConnector(current.id, options: opts) }
                            }
                            .buttonStyle(PrimaryActionButtonStyle(compact: true))
                            .disabled(operationsBusy)
                        }
                        Button("Copy URL") {
                            copyToClipboard(active.baseUrl)
                            appState.showToast("Copied endpoint URL.", isError: false)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        if !narrow {
                            Button("Copy Model ID") {
                                copyToClipboard(active.modelId)
                                appState.showToast("Copied model ID.", isError: false)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 8)
                    .background(HarnessPalette.surface)
                    Divider()
                }
                if narrow {
                    NavigationStack(path: $narrowNavPath) {
                        ScrollView {
                            VStack(alignment: .leading, spacing: 10) {
                                connectorHeader
                                Text("Downstream Harnesses")
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                                ForEach(downstreamHarnesses) { item in
                                    NavigationLink(value: item.id) {
                                        connectorRow(item, selected: appState.selectedConnectorId == item.id)
                                            .padding(.horizontal, 10)
                                            .padding(.vertical, 6)
                                            .background(
                                                RoundedRectangle(cornerRadius: 8, style: .continuous)
                                                    .fill(HarnessPalette.surface)
                                            )
                                            .overlay(
                                                RoundedRectangle(cornerRadius: 8, style: .continuous)
                                                    .strokeBorder(HarnessPalette.hairline, lineWidth: 1)
                                            )
                                    }
                                    .buttonStyle(.plain)
                                }
                                if !runtimeProviders.isEmpty {
                                    Text("Local Runtime Providers")
                                        .font(.caption.weight(.semibold))
                                        .foregroundStyle(HarnessPalette.inkSecondary)
                                        .padding(.top, 6)
                                    ForEach(runtimeProviders) { item in
                                        NavigationLink(value: item.id) {
                                            connectorRow(item, selected: appState.selectedConnectorId == item.id)
                                                .padding(.horizontal, 10)
                                                .padding(.vertical, 6)
                                                .background(
                                                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                                                        .fill(HarnessPalette.surface)
                                                )
                                                .overlay(
                                                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                                                        .strokeBorder(HarnessPalette.hairline, lineWidth: 1)
                                                )
                                        }
                                        .buttonStyle(.plain)
                                    }
                                }
                            }
                            .padding(12)
                        }
                        .navigationDestination(for: String.self) { cid in
                            ScrollView {
                                if let item = appState.connectors.first(where: { $0.id == cid }) {
                                    inspector(for: item)
                                        .padding(14)
                                }
                            }
                            .navigationTitle(appState.connectors.first(where: { $0.id == cid })?.name ?? "Connector")
                            .onAppear { appState.selectedConnectorId = cid }
                        }
                    }
                } else {
                    HStack(spacing: 0) {
                        // Master list
                        VStack(alignment: .leading, spacing: 0) {
                            connectorHeader
                                .padding(.horizontal, 16)
                                .padding(.vertical, 12)
                            Divider()
                            List(selection: Binding(
                                get: { appState.selectedConnectorId },
                                set: { appState.selectedConnectorId = $0 }
                            )) {
                                Section("Downstream Harnesses") {
                                    ForEach(downstreamHarnesses) { item in
                                        connectorRow(item, selected: appState.selectedConnectorId == item.id)
                                            .tag(item.id)
                                            .listRowInsets(EdgeInsets(top: 6, leading: 10, bottom: 6, trailing: 10))
                                    }
                                }
                                if !runtimeProviders.isEmpty {
                                    Section("Local Runtime Providers") {
                                        ForEach(runtimeProviders) { item in
                                            connectorRow(item, selected: appState.selectedConnectorId == item.id)
                                                .tag(item.id)
                                                .listRowInsets(EdgeInsets(top: 6, leading: 10, bottom: 6, trailing: 10))
                                        }
                                    }
                                }
                            }
                            .listStyle(.inset)
                        }
                        .frame(width: 318)

                        Divider()

                        // Detail inspector
                        ScrollView {
                            if let active = selectedConnector {
                                inspector(for: active)
                                    .padding(22)
                            } else {
                                Text("Select an integration to inspect its status and security boundary.")
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                                    .padding(32)
                            }
                        }
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                    }
                }
            }
        }
        .onAppear { seedPiFromActiveEndpoint() }
        .onChange(of: appState.activeEndpoint) { seedPiFromActiveEndpoint() }
        .onChange(of: appState.selectedConnectorId) {
            showConfigSnippet = false
            copiedConfigId = nil
            copyResetTask?.cancel()
        }
        .sheet(isPresented: $state.showConnectAllReport) {
            connectAllReportSheet
        }
        .alert(
            "Restore pre-connect configuration?",
            isPresented: Binding(
                get: { pendingRestoreConnectorId != nil },
                set: { if !$0 { pendingRestoreConnectorId = nil } }
            )
        ) {
            Button("Cancel", role: .cancel) { pendingRestoreConnectorId = nil }
            Button("Restore Backup", role: .destructive) {
                guard let cid = pendingRestoreConnectorId else { return }
                pendingRestoreConnectorId = nil
                Task { await appState.connectConnector(cid, options: ["restore_backup": true]) }
            }
        } message: {
            Text("This restores the exact configuration saved before the first connect (file permissions included) and disables automatic writes. Existing changes made after connecting will be overwritten.")
        }
    }

    private var connectAllReportSheet: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("Connect All Results")
                    .font(.headline)
                Spacer()
                Button("Done") { appState.showConnectAllReport = false }
                    .buttonStyle(PrimaryActionButtonStyle(compact: true))
            }
            if let report = appState.connectAllReport {
                Text("\(report.connectedCount) connected · \(report.results.filter({ $0.skipped }).count) skipped/manual · \(report.results.filter({ !$0.ok && !$0.skipped }).count) failed")
                    .font(.caption)
                    .foregroundStyle(HarnessPalette.inkSecondary)
                ForEach(report.results) { res in
                    HStack(alignment: .top, spacing: 10) {
                        StatusPill(
                            label: res.ok ? "Connected" : (res.skipped ? "Skipped/Manual" : "Failed"),
                            tone: res.ok ? .verified : (res.skipped ? .neutral : .danger)
                        )
                        VStack(alignment: .leading, spacing: 2) {
                            Text(res.id)
                                .font(.callout.weight(.semibold))
                            Text(res.message)
                                .font(.caption)
                                .foregroundStyle(HarnessPalette.inkSecondary)
                        }
                        Spacer()
                    }
                }
            }
        }
        .padding(20)
        .frame(minWidth: 420)
    }

    private var selectedConnector: ConnectorItem? {
        appState.connectors.first { $0.id == appState.selectedConnectorId } ?? appState.connectors.first
    }

    private var downstreamHarnesses: [ConnectorItem] {
        appState.connectors.filter { ($0.role ?? "harness") != "runtime_provider" }
    }

    private var runtimeProviders: [ConnectorItem] {
        appState.connectors.filter { $0.role == "runtime_provider" }
    }

    private var driftedCount: Int {
        downstreamHarnesses.filter { $0.syncState == "drifted" }.count
    }

    private var connectorHeader: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Harnesses & Providers")
                        .font(.headline)
                    Text("\(appState.connectedCount) connected · \(appState.detectedCount) installed" + (driftedCount > 0 ? " · \(driftedCount) drifted" : ""))
                        .font(.caption)
                        .foregroundStyle(driftedCount > 0 ? HarnessPalette.statusWarning : HarnessPalette.inkSecondary)
                }
                Spacer()
                Button {
                    Task { await appState.connectAllAvailable() }
                } label: {
                    Text(appState.isConnectingAll ? "Working..." : "Connect all")
                }
                .buttonStyle(PrimaryActionButtonStyle(compact: true))
                .disabled(!appState.bridgeConnected || operationsBusy)
                .help("Explicitly probes installed harnesses and writes config only when you confirm. Automatic registration remains off unless you opt in per harness.")
            }
            if driftedCount > 0 || downstreamHarnesses.contains(where: { $0.id == "opencode" || $0.id == "pi" }) {
                Button {
                    Task { await appState.syncAllHarnesses() }
                } label: {
                    HStack(spacing: 5) {
                        if appState.isSyncingHarnesses { ProgressView().controlSize(.small) }
                        Text("Sync Opted-In Harnesses")
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(!appState.bridgeConnected || operationsBusy)
                .help("Only OpenCode and Pi with automatic registration enabled are synced. Manual or disabled harnesses are reported as skipped, never as success.")
            }
        }
    }

    private func connectorRow(_ item: ConnectorItem, selected: Bool) -> some View {
        HStack(spacing: 10) {
            ConnectorIconBadge(connectorId: item.id, size: 28)
            VStack(alignment: .leading, spacing: 2) {
                Text(item.name)
                    .font(.callout.weight(.medium))
                    .foregroundStyle(HarnessPalette.inkPrimary)
                    .lineLimit(1)
                Text(item.protocolName)
                    .font(.caption2)
                    .foregroundStyle(HarnessPalette.inkSecondary)
                    .lineLimit(1)
            }
            Spacer()
            if appState.busyConnectorIds.contains(item.id) {
                ProgressView().controlSize(.small)
            } else {
                connectorStatusBadge(for: item)
            }
        }
        .padding(.vertical, 2)
    }

    @ViewBuilder
    private func inspector(for item: ConnectorItem) -> some View {
        let isBusy = appState.busyConnectorIds.contains(item.id)
        let actionDisabled = isBusy || appState.isConnectingAll || appState.isSyncingHarnesses || !appState.busyConnectorIds.isEmpty
        VStack(alignment: .leading, spacing: 18) {
            // Identity header
            HStack(alignment: .top, spacing: 12) {
                ConnectorIconBadge(connectorId: item.id, size: 42)
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 8) {
                        Text(item.name)
                            .font(.title3.weight(.semibold))
                        connectorStatusBadge(for: item)
                    }
                    Text(item.description)
                        .font(.callout)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }
                Spacer()
            }

            // Primary/secondary action hierarchy: one clear primary action, secondary utility actions.
            HStack(spacing: 8) {
                if item.detected && item.id != "claude" {
                    Button {
                        Task { await appState.connectConnector(item.id) }
                    } label: {
                        HStack(spacing: 6) {
                            if isBusy { ProgressView().controlSize(.small) }
                            Text(primaryActionLabel(for: item))
                        }
                    }
                    .buttonStyle(PrimaryActionButtonStyle())
                    .disabled(actionDisabled)
                    .help(primaryActionHint(for: item))
                }

                if item.detected {
                    Button("Test") {
                        Task { await appState.testConnector(item.id) }
                    }
                    .buttonStyle(.bordered)
                    .disabled(actionDisabled)
                    .help("Read-only check of installation, config, and reachability.")
                }

                if item.connected {
                    Button("Disconnect") {
                        Task { await appState.disconnectConnector(item.id) }
                    }
                    .buttonStyle(.bordered)
                    .disabled(actionDisabled)
                    .help("Stops automatic writes and preserves existing configuration. Use Restore Backup to revert it.")
                }

                if item.canLaunch, let appPath = item.appPath {
                    Button("Launch App") {
                        appState.launchApp(path: appPath)
                    }
                    .buttonStyle(.bordered)
                    .disabled(actionDisabled)
                }

                Button(copiedConfigId == item.id ? "Copied" : "Copy config") {
                    copyToClipboard(item.configSnippet)
                    copiedConfigId = item.id
                    copyResetTask?.cancel()
                    copyResetTask = Task {
                        try? await Task.sleep(for: .seconds(2.0))
                        guard !Task.isCancelled else { return }
                        copiedConfigId = nil
                    }
                }
                .buttonStyle(.bordered)
            }

            if let error = item.lastError, !error.isEmpty {
                SurfacePanel(padding: 12) {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 6) {
                            Image(systemName: "exclamationmark.octagon.fill")
                                .foregroundStyle(HarnessPalette.statusDanger)
                            Text("Last action needs attention")
                                .font(.callout.weight(.semibold))
                                .foregroundStyle(HarnessPalette.inkPrimary)
                        }
                        Text(error)
                            .font(.callout)
                            .foregroundStyle(HarnessPalette.inkPrimary)
                        Text(item.detected
                             ? "Fix the issue above, then click Test or \(primaryActionLabel(for: item)) to retry. Existing configuration was left unchanged unless the message says it was written."
                             : "Install the harness and make it available on PATH, then click Test to re-check.")
                            .font(.caption)
                            .foregroundStyle(HarnessPalette.inkSecondary)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }

            if let drift = item.driftDetails, !drift.isEmpty {
                SurfacePanel(padding: 12) {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 6) {
                            Image(systemName: "exclamationmark.triangle.fill")
                                .foregroundStyle(HarnessPalette.statusWarning)
                            Text("Config drift detected")
                                .font(.callout.weight(.semibold))
                                .foregroundStyle(HarnessPalette.inkPrimary)
                        }
                        ForEach(drift, id: \.self) { detail in
                            Text("• \(detail)")
                                .font(.caption)
                                .foregroundStyle(HarnessPalette.inkSecondary)
                        }
                        Text("Drift is only a warning: nothing was written automatically. Opt in to automatic registration or click \(primaryActionLabel(for: item)) to update explicitly.")
                            .font(.caption)
                            .foregroundStyle(HarnessPalette.inkSecondary)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }

            if let remediation = item.remediation, !remediation.isEmpty {
                SurfacePanel(padding: 12) {
                    HStack(alignment: .top, spacing: 8) {
                        Image(systemName: item.status == "permission_required" ? "hand.raised.fill" : "info.circle.fill")
                            .foregroundStyle(item.status == "permission_required" ? HarnessPalette.statusWarning : HarnessPalette.accentBlue)
                        Text(remediation)
                            .font(.callout)
                            .foregroundStyle(HarnessPalette.inkPrimary)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }

            // Key facts grid
            SurfacePanel(padding: 14) {
                VStack(alignment: .leading, spacing: 10) {
                    factRow("Protocol", item.protocolName)
                    factRow("Isolation", item.isolation)
                    factRow("Version", item.version ?? "Unmeasured")
                    factRow("Last checked", MetricFormatting.relativeTimestamp(item.lastChecked))
                    if let latency = item.healthLatencyMs {
                        factRow("Health latency", String(format: "%.1f ms", latency))
                    }
                    if let synced = item.connectorLastSynced {
                        factRow("Last synced", MetricFormatting.relativeTimestamp(synced))
                    }
                    if let path = item.executablePath ?? item.appPath {
                        HStack(alignment: .top) {
                            Text("Location")
                                .font(.caption)
                                .foregroundStyle(HarnessPalette.inkSecondary)
                                .frame(width: 110, alignment: .leading)
                            Text(path)
                                .font(.caption.monospaced())
                                .foregroundStyle(HarnessPalette.inkPrimary)
                                .textSelection(.enabled)
                            Spacer()
                            Button("Reveal") {
                                appState.revealInFinder(path)
                            }
                            .buttonStyle(.link)
                            .font(.caption)
                        }
                    }
                }
            }

            if item.role != "runtime_provider" && item.id != "local-models" {
                if item.connectorAutoRegisterSupported {
                    SurfacePanel(padding: 14) {
                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                Text("Automatic model registration")
                                    .font(.headline)
                                Spacer()
                                StatusPill(
                                    label: item.connectorAutoRegisterEnabled ? "Opted in" : "Manual / off",
                                    tone: item.connectorAutoRegisterEnabled ? .verified : .neutral,
                                    showDot: false
                                )
                            }
                            Toggle(isOn: autoRegisterBinding(for: item)) {
                                Text("Append newly verified models automatically")
                                    .font(.callout.weight(.medium))
                            }
                            .toggleStyle(.switch)
                            .disabled(actionDisabled || !item.detected)
                            Text("Off by default. Only this explicit opt-in lets Sync Opted-In Harnesses and future verified model updates write config. Detection, drift, and model selection never opt you in. Manual Connect writes the current verified models once; existing entries, defaults, and verified identities are preserved.")
                                .font(.caption)
                                .foregroundStyle(HarnessPalette.inkSecondary)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                } else {
                    SurfacePanel(padding: 14) {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text("Manual setup")
                                    .font(.headline)
                                Spacer()
                                StatusPill(label: "Manual", tone: .neutral, showDot: false)
                            }
                            Text("\(item.name) does not support automatic model registration. Configure it manually; sync results report it as manual/skipped rather than synced, and this connector never edits its files automatically.")
                                .font(.callout)
                                .foregroundStyle(HarnessPalette.inkSecondary)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
            }

            if item.connectorAutoRegisterSupported || !item.connectorAvailableModels.isEmpty {
                let models = item.connectorAvailableModels
                SurfacePanel(padding: 14) {
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Text("Available models")
                                .font(.headline)
                            Spacer()
                            StatusPill(
                                label: models.isEmpty ? "None registered" : "\(models.count) model(s)",
                                tone: models.isEmpty ? .neutral : .verified,
                                showDot: !models.isEmpty
                            )
                        }
                        if models.isEmpty {
                            Text(item.connected
                                 ? "No individual verified models are registered yet. Connect with an active verified model, or enable automatic registration to append newly verified models."
                                 : "Connect \(item.name) to register verified models. Available models appear here from its connector-managed config.")
                                .font(.callout)
                                .foregroundStyle(HarnessPalette.inkSecondary)
                        } else {
                            ForEach(models) { model in
                                HStack(alignment: .top, spacing: 8) {
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(model.name)
                                            .font(.callout.weight(.medium))
                                            .foregroundStyle(HarnessPalette.inkPrimary)
                                        Text(model.slug.map { "\($0) · \(model.id)" } ?? model.id)
                                            .font(.caption2.monospaced())
                                            .foregroundStyle(HarnessPalette.inkSecondary)
                                    }
                                    Spacer()
                                    VStack(alignment: .trailing, spacing: 2) {
                                        if let context = model.context {
                                            Text("ctx \(context)")
                                                .font(.caption2.monospaced())
                                                .foregroundStyle(HarnessPalette.inkSecondary)
                                        }
                                        Text(model.capabilitySummary)
                                            .font(.caption2)
                                            .foregroundStyle(HarnessPalette.inkSecondary)
                                    }
                                }
                            }
                        }
                        Text("Read from \(item.id == "opencode" ? "opencode.jsonc" : "Pi models.json"). Existing user models and defaults are preserved.")
                            .font(.caption2)
                            .foregroundStyle(HarnessPalette.inkSecondary)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }

            if item.connectorRestoreAvailable || item.connectorBackupAvailable {
                SurfacePanel(padding: 14) {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text("Backup & restore")
                                .font(.headline)
                            Spacer()
                            StatusPill(
                                label: item.connectorRestoreAvailable ? "Restore available" : "No backup",
                                tone: item.connectorRestoreAvailable ? .accent : .neutral,
                                showDot: false
                            )
                        }
                        if let path = item.connectorBackupPath {
                            Text(path)
                                .font(.caption2.monospaced())
                                .foregroundStyle(HarnessPalette.inkSecondary)
                                .textSelection(.enabled)
                        }
                        Text(item.connectorBackupAvailable
                             ? "A pre-connect backup exists. Restore writes the exact original bytes and file permissions back, then disables automatic writes."
                             : "No pre-connect file existed. Restore removes connector-created config and disables automatic writes.")
                            .font(.callout)
                            .foregroundStyle(HarnessPalette.inkSecondary)
                        HStack {
                            Spacer()
                            Button("Restore Backup...") {
                                pendingRestoreConnectorId = item.id
                            }
                            .buttonStyle(.bordered)
                            .disabled(actionDisabled)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }

            // Connector-specific interactive panels
            if item.id == "openbot" {
                openBotControls(item)
            } else if item.id == "pi" {
                piControls(item)
            } else if item.id == "claude" && item.detected {
                claudeControls(item)
            } else if item.id == "local-models" {
                localModelsControls(item)
            }

            // Config snippet (collapsed by default so status and actions stand out)
            SurfacePanel(padding: 12) {
                DisclosureGroup(isExpanded: $showConfigSnippet) {
                    Text(item.configSnippet)
                        .font(.caption.monospaced())
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(10)
                        .background(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .fill(HarnessPalette.canvas)
                        )
                        .padding(.top, 8)
                } label: {
                    HStack {
                        Text("Connection configuration")
                            .font(.callout.weight(.semibold))
                            .foregroundStyle(HarnessPalette.inkPrimary)
                        Spacer()
                        Text("JSON")
                            .font(.caption2.monospaced())
                            .foregroundStyle(HarnessPalette.inkSecondary)
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func connectorStatusBadge(for item: ConnectorItem) -> some View {
        if let state = item.syncState, !state.isEmpty {
            switch state {
            case "synced":
                StatusPill(label: "Synced", tone: .verified)
            case "drifted":
                StatusPill(label: "Drifted", tone: .warning)
            case "action_required", "permission_required":
                StatusPill(label: "Action Required", tone: .warning)
            case "not_configured":
                StatusPill(label: "Not Configured", tone: .neutral, showDot: false)
            default:
                StatusPill.forStatus(item.status)
            }
        } else {
            StatusPill.forStatus(item.status)
        }
    }

    private func factRow(_ label: String, _ value: String) -> some View {
        HStack(alignment: .top) {
            Text(label)
                .font(.caption)
                .foregroundStyle(HarnessPalette.inkSecondary)
                .frame(width: 110, alignment: .leading)
            Text(value)
                .font(.callout)
                .foregroundStyle(HarnessPalette.inkPrimary)
                .textSelection(.enabled)
            Spacer()
        }
    }

    private func primaryActionLabel(for item: ConnectorItem) -> String {
        if item.id == "opencode" || item.id == "pi" {
            if item.connected {
                return item.syncState == "drifted" ? "Sync config now" : "Re-verify & write config"
            }
            return "Connect & write config"
        }
        return item.connected ? "Re-verify" : "Connect"
    }

    private func primaryActionHint(for item: ConnectorItem) -> String {
        if item.id == "opencode" || item.id == "pi" {
            return "Explicitly writes only verified models into connector config (existing entries and defaults are preserved). Future automatic syncs still require the per-harness opt-in."
        }
        return "Explicitly probes this connector. Manual harnesses never edit config automatically."
    }

    private func autoRegisterBinding(for item: ConnectorItem) -> Binding<Bool> {
        Binding(
            get: {
                appState.connectors.first(where: { $0.id == item.id })?.connectorAutoRegisterEnabled ?? false
            },
            set: { enabled in
                guard !operationsBusy else { return }
                Task {
                    await appState.connectConnector(
                        item.id,
                        options: ["preference_only": true, "auto_register": enabled]
                    )
                }
            }
        )
    }

    private func openBotControls(_ item: ConnectorItem) -> some View {
        SurfacePanel(padding: 14) {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text("OpenBot agents")
                        .font(.headline)
                    Spacer()
                    StatusPill(label: item.mcpGrantActive ? "MCP granted" : "No MCP grant", tone: item.mcpGrantActive ? .verified : .neutral)
                }

                if item.openBotAgents.isEmpty {
                    Text("No Local-Scripts-enabled agents responded yet. Open OpenBot and enable Local scripts on an agent, then click Connect.")
                        .font(.callout)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                } else {
                    Picker("Target agent", selection: $selectedOpenBotAgentId) {
                        ForEach(item.openBotAgents) { agent in
                            Text("\(agent.name) (\(agent.status))").tag(agent.id)
                        }
                    }
                    .onAppear {
                        if selectedOpenBotAgentId.isEmpty, let first = item.openBotAgents.first {
                            selectedOpenBotAgentId = first.id
                        }
                    }
                    .onChange(of: item.openBotAgents) {
                        if selectedOpenBotAgentId.isEmpty || !item.openBotAgents.contains(where: { $0.id == selectedOpenBotAgentId }) {
                            selectedOpenBotAgentId = item.openBotAgents.first?.id ?? ""
                        }
                    }

                    TextField("Send a task directly to this OpenBot agent", text: $openBotTaskText)
                        .textFieldStyle(.roundedBorder)

                    HStack {
                        Button("Grant MCP access") {
                            let target = selectedOpenBotAgentId.isEmpty ? (item.openBotAgents.first?.id ?? "") : selectedOpenBotAgentId
                            Task {
                                await appState.connectConnector("openbot", options: ["grant_mcp": true, "agent_ids": [target]])
                            }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(operationsBusy)

                        Spacer()
                        Button("Send task") {
                            let target = selectedOpenBotAgentId.isEmpty ? (item.openBotAgents.first?.id ?? "") : selectedOpenBotAgentId
                            Task {
                                let ok = await appState.dispatchOpenBot(agentId: target, task: openBotTaskText)
                                if ok { openBotTaskText = "" }
                            }
                        }
                        .buttonStyle(PrimaryActionButtonStyle(compact: true))
                        .disabled(openBotTaskText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || operationsBusy)
                    }
                }
            }
        }
    }

    private func piControls(_ item: ConnectorItem) -> some View {
        SurfacePanel(padding: 14) {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text("Isolated Pi RPC profile")
                        .font(.headline)
                    Spacer()
                    StatusPill(label: item.rpcVerified ? "RPC verified" : "Unverified", tone: item.rpcVerified ? .verified : .warning)
                }
                TextField("Loopback OpenAI-compatible URL", text: $piBaseURL)
                    .textFieldStyle(.roundedBorder)
                TextField("Default model ID", text: $piModelId)
                    .textFieldStyle(.roundedBorder)
                HStack {
                    if !MetricFormatting.isLoopbackURL(piBaseURL) {
                        Text("Only loopback URLs (127.0.0.1 / localhost) are permitted.")
                            .font(.caption)
                            .foregroundStyle(HarnessPalette.statusDanger)
                    }
                    Spacer()
                    Button("Provision & verify RPC") {
                        Task {
                            await appState.connectConnector("pi", options: ["base_url": piBaseURL, "model": piModelId])
                        }
                    }
                    .buttonStyle(PrimaryActionButtonStyle(compact: true))
                    .disabled(!MetricFormatting.isLoopbackURL(piBaseURL) || operationsBusy)
                }
            }
        }
    }

    private func claudeControls(_ item: ConnectorItem) -> some View {
        SurfacePanel(padding: 14) {
            VStack(alignment: .leading, spacing: 8) {
                Text("Project-scoped MCP install")
                    .font(.headline)
                Text("Adds local-worker-mcp to a chosen project's .mcp.json (existing servers preserved) with an automatic backup. Disconnect or Restore Backup reverts the file and its permissions.")
                    .font(.callout)
                    .foregroundStyle(HarnessPalette.inkSecondary)
                HStack {
                    Spacer()
                    Button("Install into project folder...") {
                        if let folder = appState.chooseFolder() {
                            Task { await appState.connectConnector("claude", options: ["project_path": folder]) }
                        }
                    }
                    .buttonStyle(PrimaryActionButtonStyle(compact: true))
                    .disabled(operationsBusy)
                }
            }
        }
    }

    private func localModelsControls(_ item: ConnectorItem) -> some View {
        SurfacePanel(padding: 14) {
            VStack(alignment: .leading, spacing: 10) {
                Text("Loopback endpoints")
                    .font(.headline)
                ForEach(item.localEndpoints) { ep in
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(ep.label)
                                .font(.callout.weight(.medium))
                            Text(ep.baseURL)
                                .font(.caption2.monospaced())
                                .foregroundStyle(HarnessPalette.inkSecondary)
                        }
                        Spacer()
                        if ep.reachable {
                            StatusPill(label: "\(ep.models.count) models", tone: .verified)
                        } else {
                            StatusPill(label: "Offline", tone: .neutral, showDot: false)
                        }
                    }
                }

                Divider()
                HStack(spacing: 8) {
                    TextField("Add loopback URL (e.g. http://127.0.0.1:8080/v1)", text: $customEndpointURL)
                        .textFieldStyle(.roundedBorder)
                    Button("Probe") {
                        let url = customEndpointURL.trimmingCharacters(in: .whitespacesAndNewlines)
                        Task {
                            await appState.connectConnector("local-models", options: ["base_url": url])
                            customEndpointURL = ""
                        }
                    }
                    .buttonStyle(.bordered)
                    .disabled(!MetricFormatting.isLoopbackURL(customEndpointURL) || operationsBusy)
                }

                HStack(spacing: 8) {
                    SecureField("Optional API key (stored in macOS Keychain)", text: $localApiKey)
                        .textFieldStyle(.roundedBorder)
                    Button("Save to Keychain") {
                        do {
                            try KeychainStore.save(account: "local-models-api-key", secret: localApiKey)
                            localApiKey = ""
                            appState.showToast("Saved secret to macOS Keychain.", isError: false)
                        } catch {
                            appState.showToast(error.localizedDescription, isError: true)
                        }
                    }
                    .buttonStyle(.bordered)
                    .disabled(localApiKey.isEmpty || operationsBusy)
                }
            }
        }
    }
}

struct ConnectorModelInfo: Identifiable, Equatable {
    let id: String
    let slug: String?
    let name: String
    let context: Int?
    let output: Int?
    let input: [String]
    let toolCall: Bool

    var capabilitySummary: String {
        var parts: [String] = [input.contains("image") ? "Vision" : "Text"]
        if toolCall { parts.append("Tools") }
        if let output { parts.append("out \(output)") }
        return parts.joined(separator: " · ")
    }
}

extension ConnectorItem {
    var connectorAutoRegisterEnabled: Bool {
        metadata["auto_register"]?.boolValue ?? false
    }

    var connectorAutoRegisterSupported: Bool {
        metadata["auto_register_supported"]?.boolValue ?? false
    }

    var connectorRegistrationMode: String {
        metadata["registration_mode"]?.stringValue ?? "manual"
    }

    var connectorAvailableModels: [ConnectorModelInfo] {
        guard let entries = metadata["available_models"]?.arrayValue else { return [] }
        return entries.compactMap { entry in
            guard let obj = entry.objectValue,
                  let id = obj["id"]?.stringValue,
                  !id.isEmpty else { return nil }
            return ConnectorModelInfo(
                id: id,
                slug: obj["slug"]?.stringValue,
                name: obj["name"]?.stringValue ?? id,
                context: obj["context"]?.intValue,
                output: obj["output"]?.intValue,
                input: obj["input"]?.arrayValue?.compactMap(\.stringValue) ?? ["text"],
                toolCall: obj["tool_call"]?.boolValue ?? false
            )
        }
    }

    var connectorBackupAvailable: Bool {
        metadata["backup_available"]?.boolValue ?? false
    }

    var connectorRestoreAvailable: Bool {
        metadata["restore_available"]?.boolValue ?? false
    }

    var connectorBackupPath: String? {
        metadata["backup_path"]?.stringValue
    }

    var connectorLastSynced: String? {
        metadata["last_synced"]?.stringValue
    }
}
