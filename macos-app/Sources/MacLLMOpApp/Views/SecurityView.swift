import MacLLMOpCore
import SwiftUI

struct SecurityView: View {
    @Environment(AppState.self) private var appState
    @State private var searchText = ""
    @State private var failuresOnly = false
    @State private var auditDisplayLimit = 40

    private var connectedHarnesses: [ConnectorItem] {
        appState.connectors
            .filter(\.connected)
            .sorted { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
    }

    private var filteredAudit: [AuditEntry] {
        var items = appState.securitySnapshot?.recentAudit ?? []
        if failuresOnly {
            items = items.filter { $0.outcome.lowercased() != "ok" }
        }
        let q = searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return items }
        return items.filter { entry in
            let title = SecurityPresentation.auditTitle(for: entry.event)
            let target = SecurityPresentation.targetLabel(entry.target, connectors: appState.connectors) ?? ""
            return title.lowercased().contains(q)
                || entry.event.lowercased().contains(q)
                || target.lowercased().contains(q)
                || entry.outcome.lowercased().contains(q)
                || (entry.target?.lowercased().contains(q) ?? false)
        }
    }

    var body: some View {
        GeometryReader { geo in
            let narrow = geo.size.width < LayoutMetrics.compactWidth
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    header(narrow: narrow)

                    inferenceCard

                    permissionExplanationsCard

                    if let sec = appState.securitySnapshot {
                        safeguardsSection(sec, narrow: narrow)
                    }

                    harnessAccessSection

                    gpuLimitCard

                    auditSection(narrow: narrow)
                }
                .padding(narrow ? 12 : 22)
            }
        }
    }

    // MARK: - Header

    private func header(narrow: Bool) -> some View {
        ViewThatFits(in: .horizontal) {
            HStack(alignment: .top, spacing: 12) {
                headerTitle
                Spacer(minLength: 8)
                revealAuditButton
            }
            VStack(alignment: .leading, spacing: 10) {
                headerTitle
                revealAuditButton
            }
        }
    }

    private var headerTitle: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("Security & trust")
                .font(.title2.weight(.semibold))
            Text("Understand what MacLLMOp can access, which harnesses are connected, and what happened recently.")
                .font(.callout)
                .foregroundStyle(HarnessPalette.inkSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    @ViewBuilder
    private var revealAuditButton: some View {
        if let path = appState.securitySnapshot?.auditLogPath {
            Button("Reveal audit log") {
                appState.revealInFinder(path)
            }
            .buttonStyle(SecondaryActionButtonStyle(compact: true))
        }
    }

    // MARK: - Inference locality

    private var inferenceCard: some View {
        let mode = inferenceMode
        return SurfacePanel(padding: 14) {
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: mode.isLocal ? "desktopcomputer" : "exclamationmark.triangle.fill")
                    .foregroundStyle(mode.isLocal ? HarnessPalette.statusVerified : HarnessPalette.statusWarning)
                    .frame(width: 20)
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 8) {
                        Text("Inference")
                            .font(.headline)
                        StatusPill(label: mode.badge, tone: mode.tone)
                    }
                    Text(mode.detail)
                        .font(.callout)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 8)
            }
        }
        .accessibilityElement(children: .combine)
    }

    private var inferenceMode: (badge: String, detail: String, tone: StatusPill.Tone, isLocal: Bool) {
        guard let active = appState.activeEndpoint else {
            return (
                "No model serving",
                "No active model endpoint is recorded. When a model is served, its active endpoint is shown here.",
                .neutral,
                true
            )
        }
        let base = active.baseUrl.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let isLoopback = base.contains("127.0.0.1") || base.contains("localhost") || base.contains("[::1]")
        if isLoopback {
            let name = active.modelId.isEmpty ? "the active model" : active.modelId
            return (
                "Local endpoint",
                "\(name) is served to connected harnesses through OjasRun at a loopback endpoint on this Mac.",
                .verified,
                true
            )
        }
        return (
            "Remote endpoint configured",
            "The active model endpoint is not on loopback, so requests may leave this Mac. Review the endpoint in Models or OjasRun before sending private data.",
            .warning,
            false
        )
    }

    // MARK: - Plain-language permissions

    private var permissionExplanationsCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("What MacLLMOp can access")
                .font(.headline)
            SurfacePanel(padding: 0) {
                VStack(spacing: 0) {
                    permissionRow(
                        icon: "folder",
                        title: "Model files on this Mac",
                        why: "Read to check format, size and memory fit, and to load a model you choose. Local model files are not uploaded by MacLLMOp.",
                        badge: "Read only"
                    )
                    Divider().padding(.leading, 14)
                    permissionRow(
                        icon: "wrench.and.screwdriver",
                        title: "Connected harness configurations",
                        why: "Written only when you connect a harness or update its model list. Existing entries are preserved, and disconnected harnesses stop receiving changes.",
                        badge: "When you connect"
                    )
                    Divider().padding(.leading, 14)
                    permissionRow(
                        icon: "shippingbox",
                        title: "Verified runs and project commands",
                        why: "Run commands execute inside macOS sandbox-exec containment when available. This is why write containment must stay available before starting a run.",
                        badge: "Sandboxed when available"
                    )
                    Divider().padding(.leading, 14)
                    permissionRow(
                        icon: "lock.shield",
                        title: "Local bridge on loopback",
                        why: "The bridge listens only on this Mac and requires a per-launch token. It is not exposed to other devices on your network.",
                        badge: "Loopback only"
                    )
                    Divider().padding(.leading, 14)
                    permissionRow(
                        icon: "person.badge.key",
                        title: "Administrator authorization",
                        why: "Requested only when you explicitly choose to change the GPU memory limit below. Normal model setup, optimization and harness sync do not need it.",
                        badge: "GPU limit only"
                    )
                }
            }
        }
    }

    private func permissionRow(icon: String, title: String, why: String, badge: String) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: icon)
                .foregroundStyle(HarnessPalette.accentText)
                .frame(width: 20)
                .padding(.top, 1)
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.callout.weight(.medium))
                    .foregroundStyle(HarnessPalette.inkPrimary)
                Text(why)
                    .font(.caption)
                    .foregroundStyle(HarnessPalette.inkSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 8)
            StatusPill(label: badge, tone: .neutral, showDot: false)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .accessibilityElement(children: .combine)
    }

    // MARK: - Live safeguards

    private func safeguardsSection(_ sec: SecurityAuditSnapshot, narrow: Bool) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Active safeguards")
                .font(.headline)
            SurfacePanel(padding: 0) {
                VStack(spacing: 0) {
                    invariantRow(
                        "Loopback-only bridge",
                        "Keeps the local control service on this Mac so other devices on your network cannot connect.",
                        technical: "Bound address: \(sec.boundAddress)",
                        badge: sec.loopbackBound ? "Protected" : "Exposed",
                        tone: sec.loopbackBound ? .verified : .danger,
                        icon: sec.loopbackBound ? "checkmark.shield.fill" : "exclamationmark.triangle.fill"
                    )
                    Divider().padding(.leading, 14)
                    let authOk = sec.bearerAuthRequired && sec.constantTimeTokenCheck
                    invariantRow(
                        "Per-launch private access token",
                        "Prevents other apps and browser pages on this Mac from controlling MacLLMOp without your permission.",
                        technical: "Bearer authentication required; constant-time token comparison.",
                        badge: authOk ? "Enforced" : "Check",
                        tone: authOk ? .verified : .warning,
                        icon: authOk ? "checkmark.shield.fill" : "exclamationmark.triangle.fill"
                    )
                    Divider().padding(.leading, 14)
                    invariantRow(
                        "Website host guard",
                        "Blocks malicious websites from reaching the local service through DNS rebinding.",
                        technical: "Only 127.0.0.1, localhost and [::1] Host headers are accepted.",
                        badge: sec.hostHeaderGuard ? "Enforced" : "Check",
                        tone: sec.hostHeaderGuard ? .verified : .warning,
                        icon: sec.hostHeaderGuard ? "checkmark.shield.fill" : "exclamationmark.triangle.fill"
                    )
                    Divider().padding(.leading, 14)
                    invariantRow(
                        "Cross-site request guard",
                        "Stops other websites from making requests to your local service in the background.",
                        technical: "Non-loopback Origin headers are refused.",
                        badge: sec.originCsrfGuard ? "Enforced" : "Check",
                        tone: sec.originCsrfGuard ? .verified : .warning,
                        icon: sec.originCsrfGuard ? "checkmark.shield.fill" : "exclamationmark.triangle.fill"
                    )
                    Divider().padding(.leading, 14)
                    invariantRow(
                        "macOS sandbox containment",
                        "Contains verified run commands and isolates harness configuration from unrelated files.",
                        technical: sec.sandboxExecAvailable
                            ? "sandbox-exec binary is available for OpenCode, Pi and offline checks."
                            : "sandbox-exec is missing; write containment is unavailable.",
                        badge: sec.sandboxExecAvailable ? "Available" : "Unavailable",
                        tone: sec.sandboxExecAvailable ? .verified : .warning,
                        icon: sec.sandboxExecAvailable ? "checkmark.circle.fill" : "exclamationmark.triangle.fill",
                        recoveryTitle: sec.sandboxExecAvailable ? nil : "Check sandbox availability",
                        recovery: sec.sandboxExecAvailable ? nil : {
                            Task { await appState.refreshSecurity() }
                        }
                    )
                    Divider().padding(.leading, 14)
                    let auditOk = sec.auditLogMode == "0o600"
                    invariantRow(
                        "Private audit log",
                        "Records security decisions for troubleshooting while keeping them readable only by your macOS account.",
                        technical: "Audit log mode: \(sec.auditLogMode). Secrets are redacted when written.",
                        badge: auditOk ? "Owner only" : "Check permissions",
                        tone: auditOk ? .verified : .warning,
                        icon: auditOk ? "lock.fill" : "exclamationmark.triangle.fill"
                    )
                    Divider().padding(.leading, 14)
                    let (lockBadge, lockTone, lockIcon): (String, StatusPill.Tone, String) = {
                        switch sec.gpuLock.locked {
                        case .some(false): return ("Idle", .neutral, "cpu")
                        case .some(true): return ("In use", .warning, "flame.fill")
                        case .none: return ("Unknown", .warning, "questionmark.circle")
                        }
                    }()
                    invariantRow(
                        "Single-model GPU lock",
                        "Prevents two operations from loading models at once and exhausting GPU memory.",
                        technical: sec.gpuLock.lockPath.isEmpty ? "GPU lock status is \(sec.gpuLock.status)." : "Lock file: \(sec.gpuLock.lockPath)",
                        badge: lockBadge,
                        tone: lockTone,
                        icon: lockIcon
                    )
                }
            }
        }
    }

    private func invariantRow(
        _ title: String,
        _ detail: String,
        technical: String,
        badge: String,
        tone: StatusPill.Tone,
        icon: String,
        recoveryTitle: String? = nil,
        recovery: (() -> Void)? = nil
    ) -> some View {
        let iconColor: Color = {
            switch tone {
            case .verified: HarnessPalette.statusVerified
            case .warning: HarnessPalette.statusWarning
            case .danger: HarnessPalette.statusDanger
            case .accent: HarnessPalette.accentText
            case .neutral: HarnessPalette.inkSecondary
            }
        }()
        return VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: icon)
                    .foregroundStyle(iconColor)
                    .frame(width: 20)
                    .padding(.top, 1)
                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .font(.callout.weight(.medium))
                        .foregroundStyle(HarnessPalette.inkPrimary)
                    Text(detail)
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 8)
                StatusPill(label: badge, tone: tone, showDot: tone != .neutral)
            }
            HStack(alignment: .top, spacing: 10) {
                Spacer().frame(width: 30)
                TechnicalDetailsDisclosure(title: "Why this safeguard", text: technical)
                if let recoveryTitle, let recovery {
                    Button(recoveryTitle, action: recovery)
                        .buttonStyle(SecondaryActionButtonStyle(compact: true))
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
    }

    // MARK: - Harness access and revocation

    private var harnessAccessSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .firstTextBaseline) {
                Text("Harness access")
                    .font(.headline)
                Spacer()
                Text("\(connectedHarnesses.count) connected")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(HarnessPalette.inkSecondary)
            }
            if connectedHarnesses.isEmpty {
                EmptyStateCard(
                    icon: "cable.connector",
                    title: "No harnesses are connected",
                    message: "Only harnesses you connect can use the local models served by MacLLMOp. Review or set up access in Harnesses.",
                    primaryTitle: "Open Harnesses",
                    primaryAction: { appState.selectedSection = .harnesses },
                    compact: true
                )
            } else {
                SurfacePanel(padding: 0) {
                    VStack(spacing: 0) {
                        ForEach(Array(connectedHarnesses.enumerated()), id: \.element.id) { idx, connector in
                            harnessAccessRow(connector)
                            if idx < connectedHarnesses.count - 1 {
                                Divider().padding(.leading, 14)
                            }
                        }
                    }
                }
                Text("Disconnecting stops MacLLMOp from updating or using that harness and applies its own revocation behavior. Unrelated app settings are left alone.")
                    .font(.caption2)
                    .foregroundStyle(HarnessPalette.inkSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func harnessAccessRow(_ connector: ConnectorItem) -> some View {
        let busy = appState.busyConnectorIds.contains(connector.id) || appState.isRuntimeBusy
        let resources = accessResources(for: connector)
        return VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: "cable.connector")
                    .foregroundStyle(HarnessPalette.statusVerified)
                    .frame(width: 20)
                    .padding(.top, 1)
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text(connector.name)
                            .font(.callout.weight(.medium))
                            .foregroundStyle(HarnessPalette.inkPrimary)
                            .lineLimit(2)
                            .help(connector.name)
                        if connector.role == "runtime_provider" {
                            StatusPill(label: "Runtime provider", tone: .neutral, showDot: false)
                        }
                    }
                    Text("Can access: \(resources.joined(separator: " · "))")
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Text(SecurityPresentation.isolationLabel(connector.isolation))
                        .font(.caption2)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                    if let err = connector.lastError?.trimmingCharacters(in: .whitespacesAndNewlines), !err.isEmpty {
                        let guidance = ErrorPresentation.describe(err, fallbackTitle: "\(connector.name) needs attention")
                        Text(guidance.title)
                            .font(.caption)
                            .foregroundStyle(HarnessPalette.statusWarning)
                            .help(guidance.suggestion)
                    }
                }
                Spacer(minLength: 8)
                Button(busy ? "Disconnecting..." : "Disconnect") {
                    Task { await appState.disconnectConnector(connector.id) }
                }
                .buttonStyle(SecondaryActionButtonStyle(compact: true))
                .disabled(busy)
                .help("Revoke MacLLMOp's access to \(connector.name)")
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
    }

    private func accessResources(for connector: ConnectorItem) -> [String] {
        var resources: [String] = ["Local models on this Mac"]
        for raw in connector.capabilities {
            let key = raw.lowercased()
            let label: String
            switch key {
            case "config_sync": label = "Its own model list"
            case "mcp_config": label = "MacLLMOp MCP entry"
            case "tool_calling": label = "Local model tool calling"
            case "offline_local_models": label = "Offline local models"
            case "rpc_runs", "task_dispatch", "sandboxed_runs": label = "Verified run dispatch"
            case "mcp_grant": label = "MCP permission grant"
            case "launch_app": label = "App launch"
            case "project_mcp_install": label = "Project MCP configuration"
            default: label = SecurityPresentation.capabilityLabel(raw)
            }
            if !resources.contains(label) {
                resources.append(label)
            }
        }
        return resources
    }

    // MARK: - GPU memory limit

    @ViewBuilder
    private var gpuLimitCard: some View {
        let hardware = appState.dashboard?.hardwareRuntime.hardware
        let recommended = appState.recommendedWiredLimitMB
        if let recommended, recommended > 0 || appState.needsWiredLimitBoost {
            let current = hardware?.wiredLimitMb
            let needsBoost = appState.needsWiredLimitBoost
            VStack(alignment: .leading, spacing: 8) {
                Text("GPU memory limit")
                    .font(.headline)
                SurfacePanel(padding: 14) {
                    VStack(alignment: .leading, spacing: 10) {
                        HStack(alignment: .top, spacing: 10) {
                            Image(systemName: needsBoost ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
                                .foregroundStyle(needsBoost ? HarnessPalette.statusWarning : HarnessPalette.statusVerified)
                                .frame(width: 20)
                            VStack(alignment: .leading, spacing: 3) {
                                HStack(spacing: 8) {
                                    Text("Wired GPU memory")
                                        .font(.callout.weight(.medium))
                                    StatusPill(
                                        label: needsBoost ? "Below recommended" : "At recommended level",
                                        tone: needsBoost ? .warning : .verified,
                                        showDot: needsBoost
                                    )
                                }
                                Text("Larger models need a higher wired-memory limit so macOS keeps their weights in GPU memory instead of swapping. Raising it changes a system-wide macOS setting and requires administrator authorization.")
                                    .font(.caption)
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                            Spacer(minLength: 8)
                        }
                        HStack(spacing: 14) {
                            if let current {
                                Text("Current: \(current) MB")
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                            } else {
                                Text("Current: not reported")
                                    .font(.caption)
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                            }
                            Text("Recommended: \(recommended) MB")
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(HarnessPalette.inkPrimary)
                            Spacer(minLength: 8)
                            if needsBoost {
                                Button(appState.isApplyingWiredLimit ? "Requesting Authorization..." : "Change GPU Limit...") {
                                    Task { _ = await appState.applyMetalWiredLimit() }
                                }
                                .buttonStyle(PrimaryActionButtonStyle(compact: true))
                                .disabled(appState.isApplyingWiredLimit || appState.isRuntimeBusy)
                                .help("Explain and request macOS administrator authorization to raise the wired memory limit")
                            }
                        }
                        .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
        }
    }

    // MARK: - Understandable recent security events

    private func auditSection(narrow: Bool) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            ViewThatFits(in: .horizontal) {
                HStack {
                    auditHeading
                    Spacer(minLength: 8)
                    auditControls
                }
                VStack(alignment: .leading, spacing: 8) {
                    auditHeading
                    auditControls
                }
            }

            SurfacePanel(padding: 0) {
                if filteredAudit.isEmpty {
                    VStack(alignment: .leading, spacing: 8) {
                        Text(appState.securitySnapshot == nil ? "Security events are unavailable while the bridge is offline." : "No security events match the current filter.")
                            .font(.callout)
                            .foregroundStyle(HarnessPalette.inkSecondary)
                        if appState.securitySnapshot == nil {
                            Button("Retry Security Status") {
                                Task { await appState.refreshSecurity() }
                            }
                            .buttonStyle(SecondaryActionButtonStyle(compact: true))
                        } else {
                            Button("Clear Filters") {
                                searchText = ""
                                failuresOnly = false
                            }
                            .buttonStyle(SecondaryActionButtonStyle(compact: true))
                        }
                    }
                    .padding(16)
                    .frame(maxWidth: .infinity, alignment: .leading)
                } else {
                    let visibleEntries = Array(filteredAudit.prefix(auditDisplayLimit))
                    VStack(spacing: 0) {
                        ForEach(Array(visibleEntries.enumerated()), id: \.element.id) { idx, entry in
                            auditRow(entry)
                            if idx < visibleEntries.count - 1 {
                                Divider().padding(.leading, 12)
                            }
                        }
                        if filteredAudit.count > auditDisplayLimit {
                            Divider()
                            HStack {
                                Text("Showing \(visibleEntries.count) of \(filteredAudit.count) events")
                                    .font(.caption2)
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                                Spacer()
                                Button("Load more") {
                                    auditDisplayLimit += 40
                                }
                                .buttonStyle(SecondaryActionButtonStyle(compact: true))
                            }
                            .padding(.horizontal, 12)
                            .padding(.vertical, 8)
                        }
                    }
                }
            }
        }
    }

    private var auditHeading: some View {
        Text("Recent security events")
            .font(.headline)
    }

    private var auditControls: some View {
        HStack(spacing: 8) {
            Toggle("Problems only", isOn: $failuresOnly)
                .toggleStyle(.checkbox)
                .font(.caption)
            if !searchText.isEmpty || failuresOnly {
                Button("Clear") {
                    searchText = ""
                    failuresOnly = false
                }
                .buttonStyle(.link)
                .font(.caption)
            }
            TextField("Search events...", text: $searchText)
                .textFieldStyle(.roundedBorder)
                .frame(minWidth: 120, maxWidth: 220)
        }
    }

    private func auditRow(_ entry: AuditEntry) -> some View {
        let title = SecurityPresentation.auditTitle(for: entry.event)
        let target = SecurityPresentation.targetLabel(entry.target, connectors: appState.connectors)
        let outcome = friendlyOutcome(entry.outcome)
        return VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .top, spacing: 10) {
                StatusPill(label: outcome.label, tone: outcome.tone, showDot: outcome.tone != .neutral)
                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .font(.callout.weight(.medium))
                        .foregroundStyle(HarnessPalette.inkPrimary)
                        .fixedSize(horizontal: false, vertical: true)
                    if let target, !target.isEmpty {
                        Text(target)
                            .font(.caption)
                            .foregroundStyle(HarnessPalette.inkSecondary)
                            .lineLimit(2)
                            .help(target)
                    }
                }
                Spacer(minLength: 8)
                Text(MetricFormatting.relativeTimestamp(entry.timestamp))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(HarnessPalette.inkSecondary)
            }
            let extra: String = {
                var parts: [String] = []
                if let port = entry.details?["port"]?.intValue {
                    parts.append("Local bridge port \(port)")
                }
                if let ms = entry.details?["health_latency_ms"]?.doubleValue {
                    parts.append(String(format: "Health check %.1f ms", ms))
                }
                return parts.joined(separator: " · ")
            }()
            if !extra.isEmpty {
                Text(extra)
                    .font(.caption2)
                    .foregroundStyle(HarnessPalette.inkSecondary)
            }
            TechnicalDetailsDisclosure(
                title: "Technical details",
                text: technicalAuditText(entry)
            )
            .padding(.leading, 2)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
    }

    private func technicalAuditText(_ entry: AuditEntry) -> String {
        var lines = [
            "Event: \(entry.event)",
            "Outcome: \(entry.outcome)",
            "Recorded: \(entry.timestamp)",
            "Actor: \(entry.actor)",
        ]
        if let target = entry.target, !target.isEmpty {
            lines.append("Target: \(target)")
        }
        if let details = entry.details, !details.isEmpty {
            lines.append("Details: \(details.keys.sorted().compactMap { key in details[key].map { "\(key)=\($0)" } }.joined(separator: ", "))")
        }
        return lines.joined(separator: "\n")
    }

    private func friendlyOutcome(_ outcome: String) -> (label: String, tone: StatusPill.Tone) {
        switch outcome.lowercased() {
        case "ok", "completed", "allowed":
            return ("Completed", .verified)
        case "blocked", "denied", "rejected", "unauthorized":
            return ("Blocked", .danger)
        case "failed", "error":
            return ("Failed", .danger)
        case "permission_required", "warning":
            return ("Needs attention", .warning)
        default:
            return (outcome.replacingOccurrences(of: "_", with: " ").capitalized, .neutral)
        }
    }
}
