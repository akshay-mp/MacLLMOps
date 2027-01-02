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
                            .disabled(appState.busyConnectorIds.contains(current.id))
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
                ForEach(report.results) { res in
                    HStack(alignment: .top, spacing: 10) {
                        StatusPill(
                            label: res.ok ? "OK" : (res.skipped ? "Skipped" : "Failed"),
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
                .disabled(!appState.bridgeConnected || appState.isConnectingAll)
            }
            if driftedCount > 0 || downstreamHarnesses.contains(where: { $0.id == "opencode" || $0.id == "pi" }) {
                Button {
                    Task { await appState.syncAllHarnesses() }
                } label: {
                    HStack(spacing: 5) {
                        if appState.isSyncingHarnesses { ProgressView().controlSize(.small) }
                        Text(driftedCount > 0 ? "Sync All Drifted (\(driftedCount))" : "Sync All Harnesses")
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(!appState.bridgeConnected || appState.isSyncingHarnesses)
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

            // Primary action buttons
            HStack(spacing: 8) {
                if item.detected {
                    let isConfigSyncHarness = (item.id == "opencode" || item.id == "pi")
                    let primaryLabel = (isConfigSyncHarness && (item.syncState == "drifted" || item.connected))
                        ? "Sync Config"
                        : (item.connected ? "Re-verify" : "Connect")
                    Button {
                        Task { await appState.connectConnector(item.id) }
                    } label: {
                        HStack(spacing: 6) {
                            if isBusy { ProgressView().controlSize(.small) }
                            Text(primaryLabel)
                        }
                    }
                    .buttonStyle(PrimaryActionButtonStyle())
                    .disabled(isBusy)

                    Button("Test") {
                        Task { await appState.testConnector(item.id) }
                    }
                    .buttonStyle(.bordered)
                    .disabled(isBusy)

                    if item.connected {
                        Button("Disconnect") {
                            Task { await appState.disconnectConnector(item.id) }
                        }
                        .buttonStyle(.bordered)
                        .disabled(isBusy)
                    }
                }

                if item.canLaunch, let appPath = item.appPath {
                    Button("Launch App") {
                        appState.launchApp(path: appPath)
                    }
                    .buttonStyle(.bordered)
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

                        Spacer()
                        Button("Send task") {
                            let target = selectedOpenBotAgentId.isEmpty ? (item.openBotAgents.first?.id ?? "") : selectedOpenBotAgentId
                            Task {
                                let ok = await appState.dispatchOpenBot(agentId: target, task: openBotTaskText)
                                if ok { openBotTaskText = "" }
                            }
                        }
                        .buttonStyle(PrimaryActionButtonStyle(compact: true))
                        .disabled(openBotTaskText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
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
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(!MetricFormatting.isLoopbackURL(piBaseURL))
                }
            }
        }
    }

    private func claudeControls(_ item: ConnectorItem) -> some View {
        SurfacePanel(padding: 14) {
            VStack(alignment: .leading, spacing: 8) {
                Text("Project-scoped MCP install")
                    .font(.headline)
                Text("Adds local-worker-mcp to a chosen project's .mcp.json with automatic backup so Disconnect restores the original file.")
                    .font(.callout)
                    .foregroundStyle(HarnessPalette.inkSecondary)
                HStack {
                    Spacer()
                    Button("Install into project folder...") {
                        if let folder = appState.chooseFolder() {
                            Task { await appState.connectConnector("claude", options: ["project_path": folder]) }
                        }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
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
                    .disabled(!MetricFormatting.isLoopbackURL(customEndpointURL))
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
                    .disabled(localApiKey.isEmpty)
                }
            }
        }
    }
}
