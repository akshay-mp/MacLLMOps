import MacLLMOpCore
import SwiftUI

struct SecurityView: View {
    @Environment(AppState.self) private var appState
    @State private var searchText = ""
    @State private var failuresOnly = false
    @State private var auditDisplayLimit = 40

    private var filteredAudit: [AuditEntry] {
        var items = appState.securitySnapshot?.recentAudit ?? []
        if failuresOnly {
            items = items.filter { $0.outcome != "ok" }
        }
        let q = searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return items }
        return items.filter {
            $0.event.lowercased().contains(q)
            || ($0.target?.lowercased().contains(q) ?? false)
            || $0.outcome.lowercased().contains(q)
        }
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                HStack(alignment: .firstTextBaseline) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Security & trust")
                            .font(.title2.weight(.semibold))
                        Text("Loopback containment, token authentication, sandbox verification, and redacted audit log.")
                            .font(.callout)
                            .foregroundStyle(HarnessPalette.inkSecondary)
                    }
                    Spacer()
                    if let path = appState.securitySnapshot?.auditLogPath {
                        Button("Reveal audit log") {
                            appState.revealInFinder(path)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                }

                // Live invariants checklist — labels match strictly what is verified
                if let sec = appState.securitySnapshot {
                    SurfacePanel(padding: 0) {
                        VStack(spacing: 0) {
                            invariantRow(
                                "Loopback-only bridge",
                                sec.boundAddress,
                                badge: sec.loopbackBound ? "Bound" : "Unbound",
                                tone: sec.loopbackBound ? .verified : .danger,
                                icon: sec.loopbackBound ? "checkmark.shield.fill" : "exclamationmark.triangle.fill"
                            )
                            Divider().padding(.leading, 14)
                            let authOk = sec.bearerAuthRequired && sec.constantTimeTokenCheck
                            invariantRow(
                                "Per-launch 256-bit Bearer auth",
                                "Delivered privately over stdin pipe",
                                badge: authOk ? "Enforced" : "Check",
                                tone: authOk ? .verified : .warning,
                                icon: authOk ? "checkmark.shield.fill" : "exclamationmark.triangle.fill"
                            )
                            Divider().padding(.leading, 14)
                            invariantRow(
                                "DNS-rebinding Host guard",
                                "Only 127.0.0.1 / localhost / [::1] accepted",
                                badge: sec.hostHeaderGuard ? "Enforced" : "Check",
                                tone: sec.hostHeaderGuard ? .verified : .warning,
                                icon: sec.hostHeaderGuard ? "checkmark.shield.fill" : "exclamationmark.triangle.fill"
                            )
                            Divider().padding(.leading, 14)
                            invariantRow(
                                "Cross-origin CSRF guard",
                                "Non-loopback Origin headers refused",
                                badge: sec.originCsrfGuard ? "Enforced" : "Check",
                                tone: sec.originCsrfGuard ? .verified : .warning,
                                icon: sec.originCsrfGuard ? "checkmark.shield.fill" : "exclamationmark.triangle.fill"
                            )
                            Divider().padding(.leading, 14)
                            invariantRow(
                                "macOS sandbox-exec binary",
                                sec.sandboxExecAvailable ? "Present for OpenCode, Pi & offline checks" : "Missing — write containment unavailable",
                                badge: sec.sandboxExecAvailable ? "Available" : "Missing",
                                tone: sec.sandboxExecAvailable ? .verified : .warning,
                                icon: sec.sandboxExecAvailable ? "checkmark.circle.fill" : "exclamationmark.triangle.fill"
                            )
                            Divider().padding(.leading, 14)
                            let auditOk = sec.auditLogMode == "0o600"
                            invariantRow(
                                "Audit log file mode",
                                "Secrets redacted on write",
                                badge: auditOk ? "Owner-only" : sec.auditLogMode,
                                tone: auditOk ? .verified : .warning,
                                icon: auditOk ? "lock.fill" : "exclamationmark.triangle.fill"
                            )
                            Divider().padding(.leading, 14)
                            let (lockBadge, lockTone, lockIcon): (String, StatusPill.Tone, String) = {
                                switch sec.gpuLock.locked {
                                case .some(false): return ("Idle", .neutral, "cpu")
                                case .some(true): return ("Busy", .warning, "flame.fill")
                                case .none: return ("Unknown", .warning, "questionmark.circle")
                                }
                            }()
                            invariantRow(
                                "Single-model GPU lock",
                                "Lock file readable at model.lock",
                                badge: lockBadge,
                                tone: lockTone,
                                icon: lockIcon
                            )
                        }
                    }
                }

                // Audit log viewer
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("Audit trail")
                            .font(.headline)
                        Spacer()
                        Toggle("Failures only", isOn: $failuresOnly)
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
                        TextField("Filter events...", text: $searchText)
                            .textFieldStyle(.roundedBorder)
                            .frame(maxWidth: 220)
                    }

                    SurfacePanel(padding: 0) {
                        if filteredAudit.isEmpty {
                            Text("No audit entries match the current filter.")
                                .font(.callout)
                                .foregroundStyle(HarnessPalette.inkSecondary)
                                .padding(16)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        } else {
                            let visibleEntries = Array(filteredAudit.prefix(auditDisplayLimit))
                            VStack(spacing: 0) {
                                ForEach(Array(visibleEntries.enumerated()), id: \.element.id) { idx, entry in
                                    HStack(spacing: 10) {
                                        StatusPill.forStatus(entry.outcome)
                                        Text(entry.event)
                                            .font(.caption.monospaced().weight(.medium))
                                            .foregroundStyle(HarnessPalette.inkPrimary)
                                            .lineLimit(1)
                                        if let target = entry.target {
                                            Text(target)
                                                .font(.caption.monospaced())
                                                .foregroundStyle(HarnessPalette.inkSecondary)
                                                .lineLimit(1)
                                        }
                                        if let port = entry.details?["port"]?.intValue {
                                            Text("127.0.0.1:\(String(port))")
                                                .font(.caption2.monospaced())
                                                .foregroundStyle(HarnessPalette.inkSecondary)
                                        } else if let ms = entry.details?["health_latency_ms"]?.doubleValue {
                                            Text(String(format: "%.1f ms", ms))
                                                .font(.caption2.monospacedDigit())
                                                .foregroundStyle(HarnessPalette.inkSecondary)
                                        }
                                        Spacer()
                                        Text(MetricFormatting.relativeTimestamp(entry.timestamp))
                                            .font(.caption2.monospacedDigit())
                                            .foregroundStyle(HarnessPalette.inkSecondary)
                                    }
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, 7)
                                    if idx < visibleEntries.count - 1 {
                                        Divider().padding(.leading, 12)
                                    }
                                }
                                if filteredAudit.count > auditDisplayLimit {
                                    Divider()
                                    HStack {
                                        Text("Showing \(visibleEntries.count) of \(filteredAudit.count) entries")
                                            .font(.caption2)
                                            .foregroundStyle(HarnessPalette.inkSecondary)
                                        Spacer()
                                        Button("Load more") {
                                            auditDisplayLimit += 40
                                        }
                                        .buttonStyle(.bordered)
                                        .controlSize(.mini)
                                    }
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, 8)
                                }
                            }
                        }
                    }
                }
            }
            .padding(22)
        }
    }

    private func invariantRow(
        _ title: String,
        _ detail: String,
        badge: String,
        tone: StatusPill.Tone,
        icon: String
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
        return HStack(spacing: 10) {
            Image(systemName: icon)
                .foregroundStyle(iconColor)
                .frame(width: 20)
            VStack(alignment: .leading, spacing: 1) {
                Text(title)
                    .font(.callout.weight(.medium))
                    .foregroundStyle(HarnessPalette.inkPrimary)
                Text(detail)
                    .font(.caption)
                    .foregroundStyle(HarnessPalette.inkSecondary)
            }
            Spacer()
            StatusPill(label: badge, tone: tone, showDot: tone != .neutral)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
    }
}
