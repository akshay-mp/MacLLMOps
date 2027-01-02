import Foundation

// MARK: - Shared presentation helpers for operational, run, benchmark and security views
//
// These helpers deliberately keep estimates, reference values and verified
// measurements separate. They never invent measurements or substitute another
// model's result for the model the user is inspecting.

public struct BenchmarkPresentation: Equatable, Sendable {
    public let title: String
    public let badge: String
    public let explanation: String
    public let isMeasuredOnThisMac: Bool
    public let provenanceIfMeasured: String?
}

public enum BenchmarkPresentationBuilder {
    public static func describe(
        report: BeforeAfterReport,
        activeModelName: String?
    ) -> BenchmarkPresentation {
        let modelLabel = activeModelName?.trimmingCharacters(in: .whitespacesAndNewlines)
        let effectiveModel = (modelLabel?.isEmpty == false ? modelLabel : nil)
            ?? (report.modelId.isEmpty ? "the selected model" : report.modelId)

        let provenance = report.provenance.trimmingCharacters(in: .whitespacesAndNewlines)
        let lowerProvenance = provenance.lowercased()
        let isExplicitReference = report.referenceMeasurement == true
        let isUncertainReference = report.referenceMeasurement != false
            && (lowerProvenance.contains("reference") || lowerProvenance.contains("not yet measured") || lowerProvenance.contains("not measured"))
        // The static M5 Pro benchmark rows are reference data even when the host/model
        // match causes the backend to report reference_measurement as false.
        let hasStaticReferenceRows = report.rows.contains(where: isStaticReferenceRow)
        if isExplicitReference || isUncertainReference || hasStaticReferenceRows {
            return BenchmarkPresentation(
                title: "Reference benchmark",
                badge: "Reference data — not measured on this Mac",
                explanation: "Reference values are shown for comparison. They are not a measurement of \(effectiveModel) on this Mac. Run a live probe to record this Mac's performance.",
                isMeasuredOnThisMac: false,
                provenanceIfMeasured: nil
            )
        }

        return BenchmarkPresentation(
            title: "Measured benchmark",
            badge: "Measured on this Mac",
            explanation: report.provenance.isEmpty
                ? "Measured on this Mac for \(effectiveModel)."
                : report.provenance,
            isMeasuredOnThisMac: true,
            provenanceIfMeasured: provenance.isEmpty ? nil : provenance
        )
    }

    private static let staticReferenceRowIds: Set<String> = [
        "concurrency_409",
        "helper_finish_check",
        "helper_followup",
        "kvzip_ttft",
        "context_window",
        "wired_limit",
    ]

    private static func isStaticReferenceRow(_ row: BeforeAfterMetricRow) -> Bool {
        if staticReferenceRowIds.contains(row.id) { return true }
        let source = row.source.lowercased()
        return source.contains("muse glimmer 1.5 + ojasrun")
            || source.contains("lfm3-1.7b")
            || source.contains("model_settings.json")
            || source.contains("iogpu.wired_limit_mb")
    }
}

public enum CostPresentation {
    public static let estimatedCloudCostTitle = "Estimated cloud API cost"
    public static let estimateDisclaimer = "Estimate only — reference API prices applied to real local token counts. This is not a bill and not a guaranteed saving."
}

// MARK: - Actionable errors

public struct ActionableErrorPresentation: Equatable, Sendable {
    public let title: String
    public let message: String
    public let suggestion: String
    public let technicalDetail: String?

    public init(title: String, message: String, suggestion: String, technicalDetail: String?) {
        self.title = title
        self.message = message
        self.suggestion = suggestion
        self.technicalDetail = technicalDetail
    }
}

public enum ErrorPresentation {
    public static func describe(_ raw: String?, fallbackTitle: String = "Something needs attention") -> ActionableErrorPresentation {
        let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines)
        let detail = (trimmed?.isEmpty == false) ? trimmed : nil
        let haystack = (detail ?? "").lowercased()

        if haystack.contains("connection refused") || haystack.contains("could not connect") || haystack.contains("unreachable") || haystack.contains("no route") || haystack.contains("offline") || haystack.contains("network") {
            return ActionableErrorPresentation(
                title: "The local service cannot be reached",
                message: "MacLLMOp could not reach the local bridge or engine.",
                suggestion: "Check that the app is running, then retry. If the problem continues, copy the technical details when reporting it.",
                technicalDetail: detail
            )
        }
        if haystack.contains("timed out") || haystack.contains("timeout") || haystack.contains("deadline") {
            return ActionableErrorPresentation(
                title: "The operation timed out",
                message: "The local service did not respond before the time limit.",
                suggestion: "Wait for any active work to finish, then retry. For large models, allow more time before trying again.",
                technicalDetail: detail
            )
        }
        if haystack.contains("permission") || haystack.contains("denied") || haystack.contains("unauthorized") || haystack.contains("operation not permitted") {
            return ActionableErrorPresentation(
                title: "Permission was refused",
                message: "macOS or the local engine refused an action MacLLMOp needed.",
                suggestion: "Review the permission in Security, allow only what is needed, then retry.",
                technicalDetail: detail
            )
        }
        if haystack.contains("not found") || haystack.contains("missing") || haystack.contains("no such file") {
            return ActionableErrorPresentation(
                title: "A required item is missing",
                message: "MacLLMOp could not find a file, model, or service it needs.",
                suggestion: "Refresh to reload local state. If you removed a model or folder, add it again from Models.",
                technicalDetail: detail
            )
        }
        return ActionableErrorPresentation(
            title: fallbackTitle,
            message: detail == nil ? "The operation did not finish." : "The operation did not finish. The cause is available in the technical details.",
            suggestion: "Retry the action. If it still fails, open the relevant tab and copy the technical details when reporting it.",
            technicalDetail: detail
        )
    }
}

// MARK: - Capabilities and operational summary

public struct CapabilityPresentation: Equatable, Sendable {
    public let label: String
    public let isVerified: Bool

    public init(label: String, isVerified: Bool) {
        self.label = label
        self.isVerified = isVerified
    }
}

public enum CapabilitiesPresentationBuilder {
    private static let labels: [String: String] = [
        "text_generation": "Text generation",
        "text": "Text generation",
        "embedding": "Embeddings",
        "tools": "Tools",
        "tool_calling": "Tools",
        "function_calling": "Tools",
        "vision": "Vision",
        "image": "Vision",
        "reasoning": "Reasoning",
        "json_mode": "JSON output",
        "long_context": "Long context",
        "code": "Code",
    ]

    public static func label(for rawKey: String) -> String {
        if let known = labels[rawKey.lowercased()] { return known }
        return rawKey
            .replacingOccurrences(of: "_", with: " ")
            .split(separator: " ")
            .map { $0.prefix(1).uppercased() + $0.dropFirst() }
            .joined(separator: " ")
    }

    private static func state(for value: JSONValue) -> CapabilityPresentation? {
        switch value {
        case .bool(let supported):
            return supported ? CapabilityPresentation(label: "", isVerified: false) : nil
        case .string(let raw):
            switch raw.lowercased() {
            case "verified", "passed", "ok":
                return CapabilityPresentation(label: "", isVerified: true)
            case "supported", "available", "yes", "true", "enabled":
                return CapabilityPresentation(label: "", isVerified: false)
            default:
                return nil
            }
        case .number(let number):
            return number > 0 ? CapabilityPresentation(label: "", isVerified: false) : nil
        case .object(let object):
            if let status = object["status"]?.stringValue?.lowercased() {
                if ["verified", "passed", "ok"].contains(status) {
                    return CapabilityPresentation(label: "", isVerified: true)
                }
                if ["supported", "available", "enabled"].contains(status) {
                    return CapabilityPresentation(label: "", isVerified: false)
                }
            }
            if object["verified"]?.boolValue == true || object["ok"]?.boolValue == true {
                return CapabilityPresentation(label: "", isVerified: true)
            }
            if object["supported"]?.boolValue == true || object["available"]?.boolValue == true {
                return CapabilityPresentation(label: "", isVerified: false)
            }
            return nil
        case .array, .null:
            return nil
        }
    }

    /// Returns verified and merely-reported capabilities separately so the UI
    /// can avoid labelling supported features as verified.
    public static func capabilities(from raw: [String: JSONValue]?) -> [CapabilityPresentation] {
        guard let raw, !raw.isEmpty else { return [] }
        let mapped: [CapabilityPresentation] = raw.compactMap { key, value in
            guard let state = state(for: value) else { return nil }
            return CapabilityPresentation(label: label(for: key), isVerified: state.isVerified)
        }
        return mapped.sorted {
            if $0.isVerified != $1.isVerified { return $0.isVerified && !$1.isVerified }
            return $0.label < $1.label
        }
    }

    public static func verifiedLabels(from raw: [String: JSONValue]?) -> [String] {
        capabilities(from: raw).filter(\.isVerified).map(\.label)
    }

    public static func reportedLabels(from raw: [String: JSONValue]?) -> [String] {
        capabilities(from: raw).filter { !$0.isVerified }.map(\.label)
    }
}

public struct HarnessHealthSummary: Equatable, Sendable {
    public let installed: Int
    public let synced: Int
    public let needsAttention: Int

    public init(installed: Int, synced: Int, needsAttention: Int) {
        self.installed = installed
        self.synced = synced
        self.needsAttention = needsAttention
    }
}

public enum HarnessHealthPresentation {
    public static func summarize(_ connectors: [ConnectorItem]) -> HarnessHealthSummary {
        let harnesses = connectors.filter { ($0.role ?? "harness") != "runtime_provider" }
        let installed = harnesses.filter { $0.detected || $0.connected || $0.status != "not_installed" }.count
        let synced = harnesses.filter { $0.syncState == "synced" }.count
        let attention = harnesses.filter { connector in
            if connector.status == "permission_required" { return true }
            if connector.syncState == "drifted" || connector.syncState == "action_required" { return true }
            if connector.lastError?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false { return true }
            return false
        }.count
        return HarnessHealthSummary(installed: installed, synced: synced, needsAttention: attention)
    }
}

public enum EngineOperationalState: Equatable, Sendable {
    case running
    case settingUp
    case ready
    case needsSetup
    case selected
    case noModel

    public var label: String {
        switch self {
        case .running: "Running"
        case .settingUp: "Setting up"
        case .ready: "Ready"
        case .needsSetup: "Needs setup"
        case .selected: "Selected"
        case .noModel: "No model selected"
        }
    }
}

public enum EngineOperationalPresentation {
    public static func state(
        runtimeState: String?,
        isLive: Bool,
        setupInProgress: Bool,
        activeModelId: String,
        profileVerified: Bool?
    ) -> EngineOperationalState {
        if setupInProgress { return .settingUp }
        let normalized = runtimeState?.lowercased() ?? ""
        if isLive || normalized == "running" || normalized == "running_managed" || normalized == "running_external" || normalized == "serving" {
            return .running
        }
        if activeModelId.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return .noModel
        }
        switch profileVerified {
        case .some(true): return .ready
        case .some(false): return .needsSetup
        case .none: return .selected
        }
    }
}

public struct ContextPresentation: Equatable, Sendable {
    public let value: String
    public let isVerified: Bool

    public init(value: String, isVerified: Bool) {
        self.value = value
        self.isVerified = isVerified
    }
}

public enum ContextPresentationBuilder {
    public static func describe(
        verifiedInputBudget: Int?,
        configuredContext: Int?
    ) -> ContextPresentation? {
        if let verifiedInputBudget, verifiedInputBudget > 0 {
            return ContextPresentation(
                value: "\(contextTokens(verifiedInputBudget)) verified input budget",
                isVerified: true
            )
        }
        if let configuredContext, configuredContext > 0 {
            return ContextPresentation(
                value: "\(contextTokens(configuredContext)) configured context",
                isVerified: false
            )
        }
        return nil
    }

    private static func contextTokens(_ value: Int) -> String {
        if value >= 1_048_576 {
            let millions = Double(value) / 1_048_576
            return millions.rounded() == millions ? "\(Int(millions))M" : String(format: "%.1fM", millions)
        }
        if value >= 1024 {
            let thousands = Double(value) / 1024
            return thousands.rounded() == thousands ? "\(Int(thousands))K" : String(format: "%.1fK", thousands)
        }
        return "\(value)"
    }
}

// MARK: - Run outcomes and actionable recovery copy

public enum RunPresentation {
    public static func statusLabel(_ status: String) -> String {
        return switch status.lowercased() {
        case "running": "Running"
        case "completed": "Completed"
        case "blocked": "Blocked"
        case "failed": "Failed"
        case "pending": "Pending"
        case "cancelled", "canceled": "Cancelled"
        case "cancelling": "Stopping"
        default: status.replacingOccurrences(of: "_", with: " ").capitalized
        }
    }

    public static func isActive(_ status: String) -> Bool {
        ["running", "cancelling", "pending"].contains(status.lowercased())
    }

    public static func needsAttention(_ status: String) -> Bool {
        ["failed", "blocked"].contains(status.lowercased())
    }

    public static func modelLabel(_ model: String?) -> String {
        guard let model else { return "Model not recorded" }
        let trimmed = model.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? "Model not recorded" : trimmed
    }

    public static func failureGuidance(
        status: String,
        errorMessage: String?,
        lastError: [String: JSONValue]?
    ) -> RecoveryGuidance? {
        let raw = technicalErrorText(errorMessage: errorMessage, lastError: lastError)
        guard needsAttention(status) || raw != nil else { return nil }

        let haystack = "\(errorMessage ?? "") \(raw ?? "")".lowercased()
        let normalized = status.lowercased()

        if haystack.contains("timed out") || haystack.contains("timeout") || haystack.contains("deadline") {
            return RecoveryGuidance(
                title: "The run timed out",
                explanation: "The model or a tool did not finish before its time limit.",
                suggestion: "Resume from the last accepted milestone, or retry with a smaller scope.",
                actionTitle: "Resume Run",
                technicalDetail: raw
            )
        }
        if haystack.contains("out of memory") || containsWord("oom", in: haystack) || haystack.contains("memory") || haystack.contains("wired limit") || haystack.contains("allocation failed") {
            return RecoveryGuidance(
                title: "The Mac ran short of memory",
                explanation: "The model or worker could not fit in the memory available at the time.",
                suggestion: "Close other heavy apps, choose a smaller model or lower its memory use, then retry.",
                actionTitle: "Retry Run",
                technicalDetail: raw
            )
        }
        if haystack.contains("permission") || haystack.contains("denied") || haystack.contains("sandbox") || haystack.contains("eperm") || haystack.contains("operation not permitted") {
            return RecoveryGuidance(
                title: "A permission or sandbox check stopped the run",
                explanation: "macOS or the run sandbox refused an action that the worker needed.",
                suggestion: "Review the permission in Security, allow only what is needed, then resume the run.",
                actionTitle: "Resume Run",
                technicalDetail: raw
            )
        }
        if haystack.contains("connection refused") || haystack.contains("could not connect") || haystack.contains("network") || haystack.contains("unreachable") || haystack.contains("offline") || haystack.contains("no route") || haystack.contains("urlopen error") {
            return RecoveryGuidance(
                title: "A required service could not be reached",
                explanation: "The engine or a local model endpoint was not available when the run needed it.",
                suggestion: "Check that OjasRun and the selected model are running, then resume.",
                actionTitle: "Resume Run",
                technicalDetail: raw
            )
        }
        if haystack.contains("regression") || haystack.contains("baseline") || haystack.contains("verification") || haystack.contains("check failed") || haystack.contains("tests failed") {
            return RecoveryGuidance(
                title: "A verification check failed",
                explanation: "The run produced a result, but it did not pass the required checks.",
                suggestion: "Review the failing check and adjust the goal or project, then resume from the last accepted milestone.",
                actionTitle: "Resume Run",
                technicalDetail: raw
            )
        }
        if haystack.contains("failed to load") || haystack.contains("model load") || haystack.contains("tokenizer") || haystack.contains("weights") || haystack.contains("unsupported") {
            return RecoveryGuidance(
                title: "The model could not be loaded",
                explanation: "The selected model did not start successfully for this run.",
                suggestion: "Verify the model in Models, confirm it fits this Mac, then retry.",
                actionTitle: "Retry Run",
                technicalDetail: raw
            )
        }
        if normalized == "blocked" {
            return RecoveryGuidance(
                title: "The run is blocked",
                explanation: "The engine paused this run and did not continue automatically.",
                suggestion: "Review the cause, resolve it, then resume from the last accepted milestone.",
                actionTitle: "Resume Run",
                technicalDetail: raw
            )
        }
        return RecoveryGuidance(
            title: "The run did not complete",
            explanation: "The worker stopped before finishing. The reason is kept in the technical details.",
            suggestion: "Review the cause, fix it, then resume from the last accepted milestone or retry the run.",
            actionTitle: "Retry Run",
            technicalDetail: raw
        )
    }

    public static func technicalErrorText(
        errorMessage: String?,
        lastError: [String: JSONValue]?
    ) -> String? {
        var lines: [String] = []
        if let message = errorMessage?.trimmingCharacters(in: .whitespacesAndNewlines), !message.isEmpty {
            lines.append(message)
        }
        if let lastError, !lastError.isEmpty {
            for key in lastError.keys.sorted() {
                guard let value = lastError[key], let rendered = readable(value), !rendered.isEmpty else { continue }
                let line = "\(key): \(rendered)"
                if !lines.contains(where: { $0.contains(rendered) }) {
                    lines.append(line)
                }
            }
        }
        guard !lines.isEmpty else { return nil }
        return lines.joined(separator: "\n")
    }

    private static func containsWord(_ word: String, in text: String) -> Bool {
        let tokens = text.split { !$0.isLetter && !$0.isNumber }
        return tokens.contains { $0.lowercased() == word }
    }

    private static func readable(_ value: JSONValue) -> String? {
        switch value {
        case .string(let s): return s
        case .number(let n):
            return n.rounded() == n ? String(Int(n)) : String(n)
        case .bool(let b): return b ? "true" : "false"
        case .null: return nil
        case .array(let items):
            return items.compactMap(readable).joined(separator: ", ")
        case .object(let object):
            return object.keys.sorted().compactMap { key in
                readable(object[key] ?? .null).map { "\(key)=\($0)" }
            }.joined(separator: ", ")
        }
    }
}

public struct RecoveryGuidance: Equatable, Sendable {
    public let title: String
    public let explanation: String
    public let suggestion: String
    public let actionTitle: String
    public let technicalDetail: String?

    public init(
        title: String,
        explanation: String,
        suggestion: String,
        actionTitle: String,
        technicalDetail: String?
    ) {
        self.title = title
        self.explanation = explanation
        self.suggestion = suggestion
        self.actionTitle = actionTitle
        self.technicalDetail = technicalDetail
    }
}

// MARK: - Security and audit presentation

public enum SecurityPresentation {
    public static func auditTitle(for event: String) -> String {
        let lower = event.lowercased()
        if let exact = exactAuditTitles[lower] { return exact }
        if lower.hasPrefix("job.") && lower.hasSuffix("_started") {
            let kind = String(lower.dropFirst(4).dropLast(8))
            return "Started a \(humanToken(kind)) job"
        }
        if lower.hasPrefix("job.") && lower.hasSuffix("_finished") {
            let kind = String(lower.dropFirst(4).dropLast(9))
            return "Finished a \(humanToken(kind)) job"
        }
        return humanToken(lower.replacingOccurrences(of: ".", with: " "))
    }

    private static let exactAuditTitles: [String: String] = [
        "bridge.started": "Local bridge started",
        "bridge.shutdown": "Local bridge stopped",
        "connector.connect": "Connected a harness",
        "connector.connect_all": "Set up installed harnesses",
        "connector.disconnect": "Removed harness access",
        "connector.sync_all": "Updated connected harnesses",
        "connector.test": "Checked a harness connection",
        "http.rejected_host": "Blocked a request with an unexpected host",
        "http.rejected_origin": "Blocked a cross-origin request",
        "http.unauthorized": "Rejected an unauthorized request",
        "job.cancel": "Cancelled a run job",
        "hf.download_started": "Model download started",
        "hf.download_finished": "Model download finished",
        "hf.download_cancelled": "Model download cancelled",
        "llmop.model_dir_added": "Added a model folder",
        "llmop.model_selected": "Selected the active model",
        "llmop.model_serve": "Loaded a model into OjasRun",
        "llmop.onboard_and_sync": "Optimized, verified and synced a model",
        "llmop.optimize_applied": "Applied optimization settings",
        "openbot.dispatch": "Sent a task to OpenBot",
    ]

    public static func targetLabel(_ target: String?, connectors: [ConnectorItem] = []) -> String? {
        guard let target = target?.trimmingCharacters(in: .whitespacesAndNewlines), !target.isEmpty else { return nil }
        if let connector = connectors.first(where: { $0.id == target }) {
            return connector.name
        }
        let known: [String: String] = [
            "opencode": "OpenCode",
            "pi": "Pi Coding Agent",
            "openbot": "OpenBot",
            "claude": "Claude Code",
            "hermes": "Hermes Agent",
            "local-models": "Local Models",
        ]
        if let name = known[target.lowercased()] { return name }
        if target.contains("/") {
            let last = URL(fileURLWithPath: target).lastPathComponent
            return last.isEmpty ? "Local file" : last
        }
        return target
    }

    public static func capabilityLabel(_ raw: String) -> String {
        let labels: [String: String] = [
            "sandboxed_runs": "Sandboxed runs",
            "tool_calling": "Tool calling",
            "mcp_config": "MCP configuration",
            "config_sync": "Model list sync",
            "rpc_runs": "Agent RPC runs",
            "offline_local_models": "Offline local models",
            "task_dispatch": "Task dispatch",
            "mcp_grant": "MCP permission grant",
            "launch_app": "Launch app",
            "project_mcp_install": "Project MCP install",
            "acp_bridge": "ACP bridge",
            "local_inference": "Local inference",
            "custom_loopback_endpoint": "Custom loopback endpoint",
        ]
        return labels[raw.lowercased()] ?? humanToken(raw.replacingOccurrences(of: "_", with: " "))
    }

    public static func isolationLabel(_ raw: String) -> String {
        let lower = raw.lowercased()
        if lower.contains("sandbox-exec") && lower.contains("missing") {
            return "Write containment unavailable"
        }
        if lower.contains("sandbox-exec") {
            return "Sandboxed commands and isolated config"
        }
        if lower.contains("pi_coding_agent_dir") {
            return "Private Pi config directory; offline mode"
        }
        if lower.contains("loopback bearer auth") {
            return "Loopback connection authenticated per launch"
        }
        if lower.contains("project-scoped") {
            return "Project-specific MCP config with backup"
        }
        if lower.contains("isolated mcp") {
            return "Isolated MCP bridge configuration"
        }
        if lower.contains("loopback-only") {
            return "Loopback-only on this Mac"
        }
        return raw
    }

    public static func outcomeTone(_ outcome: String) -> StatusOutcome {
        switch outcome.lowercased() {
        case "ok", "completed", "accepted", "allowed": .ok
        case "permission_required", "blocked", "warning": .warning
        case "failed", "denied", "rejected", "error": .failure
        default: .neutral
        }
    }

    private static func humanToken(_ raw: String) -> String {
        let cleaned = raw
            .replacingOccurrences(of: "_", with: " ")
            .replacingOccurrences(of: "-", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return "Activity" }
        return cleaned
            .split(separator: " ")
            .map { $0.prefix(1).uppercased() + $0.dropFirst() }
            .joined(separator: " ")
    }
}

public enum StatusOutcome: Equatable, Sendable {
    case ok
    case warning
    case failure
    case neutral
}
