import Foundation

/// Four distinct UI goal choices, one per canonical engine goal. The default
/// is Maximum speed (solo_fast).
public enum TuningGoalScope: String, CaseIterable, Identifiable, Sendable, Equatable {
    case maximumSpeed = "maximum_speed"
    case multiAgent = "multi_agent"
    case lowerMemory = "lower_memory"
    case longerContext = "longer_context"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .maximumSpeed: return "Maximum speed"
        case .multiAgent: return "Multi-agent"
        case .lowerMemory: return "Lower memory usage"
        case .longerContext: return "Longer context"
        }
    }

    public var engineGoal: String {
        switch self {
        case .maximumSpeed: return "solo_fast"
        case .multiAgent: return "multi_agent"
        case .lowerMemory: return "memory_saver"
        case .longerContext: return "long_context"
        }
    }

    public var explanation: String {
        switch self {
        case .maximumSpeed:
            return "Fastest responses for one interactive session."
        case .multiAgent:
            return "Best for several agents or requests running together."
        case .lowerMemory:
            return "Uses less memory by limiting concurrency."
        case .longerContext:
            return "Keeps more context available."
        }
    }

    public static func matching(engineGoal: String?) -> TuningGoalScope? {
        guard let goal = TuningGuidance.normalizeEngineGoal(engineGoal) else { return nil }
        switch goal {
        case "solo_fast": return .maximumSpeed
        case "multi_agent": return .multiAgent
        case "memory_saver": return .lowerMemory
        case "long_context": return .longerContext
        default: return nil
        }
    }
}

public enum TuningTechniqueRole: String, Sendable, Equatable {
    case editable
    case readOnly
    case hostLevel
}

public enum TuningGuidance {
    public static let canonicalEngineGoals: [String] = [
        "solo_fast", "multi_agent", "memory_saver", "long_context",
    ]

    /// Exact, case-insensitive identity match with no suffix stripping,
    /// short-name aliasing, or different owner/repo matching.
    public static func exactModelMatch(_ lhs: String?, _ rhs: String?) -> Bool {
        guard let lhs, let rhs else { return false }
        let left = lhs.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let right = rhs.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !left.isEmpty && !right.isEmpty && left == right
    }

    /// Canonical engine goal for a label or saved literal, or nil when unknown.
    /// 
    /// Legacy "balanced" aliases still normalize to solo_fast so old saved
    /// recipes keep working.
    public static func normalizeEngineGoal(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !trimmed.isEmpty else { return nil }
        let key = trimmed.replacingOccurrences(of: "-", with: "_")
        switch key {
        case "solo_fast", "maximum_speed", "maximum speed", "balanced",
             "balanced_baseline", "recommended_baseline", "recommended baseline":
            return "solo_fast"
        case "multi_agent", "multi agent":
            return "multi_agent"
        case "memory_saver", "lower_memory", "lower memory usage":
            return "memory_saver"
        case "long_context", "longer_context", "longer context":
            return "long_context"
        default:
            return nil
        }
    }

    /// Removes goal:/restore_defaults protocol tokens from displayed selections.
    public static func selectedTechniqueIDs(_ raw: Set<String>) -> Set<String> {
        Set(raw.filter { !$0.hasPrefix("goal:") && $0 != "restore_defaults" })
    }

    public static func goalToken(from activeTechniques: [String]) -> String? {
        for value in activeTechniques where value.hasPrefix("goal:") {
            let goal = String(value.dropFirst("goal:".count))
            if !goal.isEmpty { return goal }
        }
        return nil
    }

    public static func isEditableTechnique(id: String, status: String) -> Bool {
        guard id == "rw_concurrency" || id == "speculative_decoding" else { return false }
        return !["unsupported", "read_only", "requires_sudo", "unavailable"].contains(status)
    }

    public static func role(forTechniqueID id: String) -> TuningTechniqueRole {
        switch id {
        case "metal_wired_limit": return .hostLevel
        case "rw_concurrency", "speculative_decoding": return .editable
        default: return .readOnly
        }
    }

    /// True when a receipt belongs to exactly this fully-qualified model id.
    public static func receiptsMatching(
        _ receipts: [OptimizationReceipt],
        modelId: String?
    ) -> [OptimizationReceipt] {
        receipts.filter { exactModelMatch($0.modelId, modelId) }
    }

    public static func appliedEditableIDs(
        techniqueIDs: [String],
        statuses: [String: String],
        liveActive: [String: Bool]
    ) -> Set<String> {
        var applied: Set<String> = []
        for id in techniqueIDs {
            let status = statuses[id] ?? ""
            if isEditableTechnique(id: id, status: status), liveActive[id] == true {
                applied.insert(id)
            }
        }
        return applied
    }

    public static func pendingChanges(selected: Set<String>, applied: Set<String>) -> (enable: [String], disable: [String]) {
        let enable = selected.subtracting(applied).sorted()
        let disable = applied.subtracting(selected).sorted()
        return (enable, disable)
    }

    public static func statusLabel(_ status: String) -> String {
        switch status {
        case "active": return "Engine confirmed"
        case "configured": return "Selected only"
        case "pending_restart": return "Restart required"
        case "ready": return "Available"
        case "read_only": return "Read-only"
        case "unsupported": return "Unsupported"
        case "requires_sudo": return "Needs admin"
        case "unavailable": return "OjasRun offline"
        default: return status.replacingOccurrences(of: "_", with: " ").capitalized
        }
    }

    /// Plain-language impact. Deliberately avoids guaranteed speed claims and
    /// never equates Auto-KVzip with SSD storage.
    public static func techniqueImpact(for id: String) -> String {
        switch id {
        case "metal_wired_limit":
            return "Raises macOS's GPU wired-memory limit so weights stay in unified memory. Managed separately with an administrator prompt; recipe switches do not change it."
        case "speculative_decoding":
            return "Enables OjasRun draft decoding for the active plan when OjasRun exposes it. Only useful with a real draft model, and its effect is measured only by a live probe."
        case "rw_concurrency":
            return "Allows up to 2 same-model requests instead of rejecting extra work as busy. Confirmed only when OjasRun reports max_concurrent_requests of 2 or more."
        case "priority_lanes":
            return "OjasRun boot setting that prioritizes interactive requests. Read-only here; change it in OjasRun config and restart the gateway."
        case "helper_offload":
            return "Routes small helper tasks to the 1.7B helper when configured at OjasRun boot. Read-only here; no runtime change is sent."
        case "auto_kvzip":
            return "In-memory prompt-prefix compression in the OjasRun gateway for long sessions. It is not SSD storage and does not offload KV to disk. Read-only here."
        default:
            return "OjasRun engine setting."
        }
    }

    public static func readOnlyReason(for id: String, status: String) -> String? {
        if status == "unsupported" {
            return "OjasRun does not expose this adjustment for the current engine/plan, so it is not sent."
        }
        if status == "unavailable" {
            return "OjasRun is offline, so this adjustment cannot be confirmed or changed."
        }
        if status == "read_only" {
            return "Read-only here. Change the OjasRun boot configuration and restart the gateway."
        }
        if status == "requires_sudo" {
            return "Requires the separate GPU memory limit action below; recipe switches do not change macOS sysctl."
        }
        switch id {
        case "priority_lanes", "helper_offload", "auto_kvzip":
            return "Read-only here. This is an OjasRun gateway boot setting, not a runtime-editable recipe switch."
        default:
            return nil
        }
    }
}
