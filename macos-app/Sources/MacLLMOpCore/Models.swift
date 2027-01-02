import Foundation

// MARK: - Generic JSON helper for flexible event/metadata payloads

public enum JSONValue: Codable, Equatable, Sendable {
    case string(String)
    case number(Double)
    case bool(Bool)
    case array([JSONValue])
    case object([String: JSONValue])
    case null

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let b = try? container.decode(Bool.self) {
            self = .bool(b)
        } else if let n = try? container.decode(Double.self) {
            self = .number(n)
        } else if let s = try? container.decode(String.self) {
            self = .string(s)
        } else if let a = try? container.decode([JSONValue].self) {
            self = .array(a)
        } else if let o = try? container.decode([String: JSONValue].self) {
            self = .object(o)
        } else {
            self = .null
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .string(let s): try container.encode(s)
        case .number(let n): try container.encode(n)
        case .bool(let b): try container.encode(b)
        case .array(let a): try container.encode(a)
        case .object(let o): try container.encode(o)
        case .null: try container.encodeNil()
        }
    }

    public var stringValue: String? {
        if case .string(let s) = self { return s }
        return nil
    }

    public var boolValue: Bool? {
        if case .bool(let b) = self { return b }
        return nil
    }

    public var doubleValue: Double? {
        if case .number(let n) = self { return n }
        return nil
    }

    public var intValue: Int? {
        if case .number(let n) = self { return Int(n) }
        return nil
    }

    public var arrayValue: [JSONValue]? {
        if case .array(let a) = self { return a }
        return nil
    }

    public var objectValue: [String: JSONValue]? {
        if case .object(let o) = self { return o }
        return nil
    }
}

// MARK: - Core Bridge Models

public struct BridgeHandshake: Codable, Equatable, Sendable {
    public let protocolVersion: Int
    public let port: Int
    public let pid: Int
    public let host: String

    enum CodingKeys: String, CodingKey {
        case protocolVersion = "protocol"
        case port, pid, host
    }
}

public struct GPULockStatus: Codable, Equatable, Sendable {
    public let locked: Bool?
    public let lockPath: String
    public let status: String
    public let error: String?

    public init(locked: Bool?, lockPath: String, status: String, error: String? = nil) {
        self.locked = locked
        self.lockPath = lockPath
        self.status = status
        self.error = error
    }

    enum CodingKeys: String, CodingKey {
        case locked, status, error
        case lockPath = "lock_path"
    }
}

public struct ModelProfileItem: Codable, Identifiable, Equatable, Sendable {
    public let id: String
    public let name: String
    public let runtime: String?
    public let contextLimit: Int?
    public let outputCap: Int?
    public let maxSlots: Int?
    public let concurrencyLevels: [Int]?
    public let reasoning: Bool?
    public let binaryPresent: Bool?
    public let launcherPath: String?
    public let missingReason: String?

    enum CodingKeys: String, CodingKey {
        case id, name, runtime, reasoning
        case contextLimit = "context_limit"
        case outputCap = "output_cap"
        case maxSlots = "max_slots"
        case concurrencyLevels = "concurrency_levels"
        case binaryPresent = "binary_present"
        case launcherPath = "launcher_path"
        case missingReason = "missing_reason"
    }
}

public struct OpenBotAgentInfo: Equatable, Identifiable, Sendable {
    public let id: String
    public let name: String
    public let status: String
    public let queuedMessages: Int?
}

public struct LocalEndpointInfo: Equatable, Identifiable, Sendable {
    public var id: String { baseURL }
    public let label: String
    public let baseURL: String
    public let reachable: Bool
    public let models: [String]
    public let error: String?
}

public struct ConnectorItem: Codable, Identifiable, Equatable, Sendable {
    public let id: String
    public let name: String
    public let role: String?
    public let category: String
    public let protocolName: String
    public let description: String
    public let status: String
    public let syncState: String?
    public let driftDetails: [String]?
    public let detected: Bool
    public let connected: Bool
    public let executablePath: String?
    public let appPath: String?
    public let version: String?
    public let isolation: String
    public let canLaunch: Bool
    public let canDispatch: Bool
    public let lastChecked: String?
    public let lastError: String?
    public let remediation: String?
    public let capabilities: [String]
    public let configSnippet: String
    public let metadata: [String: JSONValue]

    enum CodingKeys: String, CodingKey {
        case id, name, role, category, description, status, detected, connected, version
        case isolation, remediation, capabilities, metadata
        case protocolName = "protocol"
        case syncState = "sync_state"
        case driftDetails = "drift_details"
        case executablePath = "executable_path"
        case appPath = "app_path"
        case canLaunch = "can_launch"
        case canDispatch = "can_dispatch"
        case lastChecked = "last_checked"
        case lastError = "last_error"
        case configSnippet = "config_snippet"
    }

    public var openBotAgents: [OpenBotAgentInfo] {
        guard let arr = metadata["agents"]?.arrayValue else { return [] }
        return arr.compactMap { entry in
            guard let obj = entry.objectValue,
                  let id = obj["id"]?.stringValue else { return nil }
            return OpenBotAgentInfo(
                id: id,
                name: obj["name"]?.stringValue ?? id,
                status: obj["status"]?.stringValue ?? "unknown",
                queuedMessages: obj["queued_messages"]?.intValue
            )
        }
    }

    public var localEndpoints: [LocalEndpointInfo] {
        guard let arr = metadata["endpoints"]?.arrayValue else { return [] }
        return arr.compactMap { entry in
            guard let obj = entry.objectValue,
                  let baseURL = obj["base_url"]?.stringValue else { return nil }
            let models = obj["models"]?.arrayValue?.compactMap(\.stringValue) ?? []
            return LocalEndpointInfo(
                label: obj["label"]?.stringValue ?? "Loopback",
                baseURL: baseURL,
                reachable: obj["reachable"]?.boolValue ?? false,
                models: models,
                error: obj["error"]?.stringValue
            )
        }
    }

    public var healthLatencyMs: Double? {
        metadata["health_latency_ms"]?.doubleValue
    }

    public var mcpGrantActive: Bool {
        metadata["mcp_grant_active"]?.boolValue ?? false
    }

    public var rpcVerified: Bool {
        metadata["rpc_verified"]?.boolValue ?? false
    }
}

public struct ConnectorActionResponse: Codable, Sendable {
    public let ok: Bool
    public let message: String?
    public let connector: ConnectorItem?
}

public struct ConnectAllItemResult: Codable, Identifiable, Sendable {
    public let id: String
    public let ok: Bool
    public let skipped: Bool
    public let message: String
}

public struct ConnectAllResponse: Codable, Sendable {
    public let ok: Bool
    public let connectedCount: Int
    public let results: [ConnectAllItemResult]
    public let connectors: [ConnectorItem]

    enum CodingKeys: String, CodingKey {
        case ok, results, connectors
        case connectedCount = "connected_count"
    }
}

public struct ConnectorsResponse: Codable, Sendable {
    public let connectors: [ConnectorItem]
}

public struct CheckCountSummary: Codable, Equatable, Sendable {
    public let passed: Int
    public let total: Int
}

public struct PdfEvidenceSummary: Codable, Identifiable, Equatable, Sendable {
    public let id: String
    public let label: String
    public let passed: Bool
    public let snapshotSHA256: String?
    public let gemmaCalls: Int?
    public let directory: String?
    public let apiPassed: CheckCountSummary?
    public let workspacePassed: CheckCountSummary?
    public let browserPassed: Bool?

    enum CodingKeys: String, CodingKey {
        case id, label, passed, directory
        case snapshotSHA256 = "snapshot_sha256"
        case gemmaCalls = "gemma_calls"
        case apiPassed = "api_passed"
        case workspacePassed = "workspace_passed"
        case browserPassed = "browser_passed"
    }
}

public struct BootstrapState: Codable, Sendable {
    public let protocolVersion: Int
    public let workspace: String
    public let stateDir: String
    public let gpuLock: GPULockStatus
    public let profiles: [ModelProfileItem]
    public let connectors: [ConnectorItem]
    public let runsCount: Int
    public let activeJobsCount: Int
    public let pdfEvidence: [PdfEvidenceSummary]
    public let sandboxExecAvailable: Bool

    enum CodingKeys: String, CodingKey {
        case workspace, profiles, connectors
        case protocolVersion = "protocol"
        case stateDir = "state_dir"
        case gpuLock = "gpu_lock"
        case runsCount = "runs_count"
        case activeJobsCount = "active_jobs_count"
        case pdfEvidence = "pdf_evidence"
        case sandboxExecAvailable = "sandbox_exec_available"
    }
}

public struct RunSummary: Codable, Identifiable, Equatable, Sendable {
    public var id: String { runId }
    public let runId: String
    public let source: String
    public let mode: String
    public let model: String?
    public let goal: String
    public let project: String?
    public let status: String
    public let createdAt: String?
    public let updatedAt: String?
    public let acceptedSnapshot: String?
    public let acceptedSnapshotHash: String?
    public let milestoneTotal: Int?
    public let milestoneAccepted: Int?
    public let selectedConcurrency: Int?
    public let highestVerifiedConcurrency: Int?
    public let wallSeconds: Double?
    public let workerElapsedSeconds: Double?
    public let modelCalls: Int?
    public let toolCalls: Int?
    public let automaticRetries: Int?
    public let humanInterventions: Int?
    public let regressionsBlocked: Int?
    public let hasError: Bool
    public let errorMessage: String?
    public let coachingEnabled: Bool?
    public let resumeAvailable: Bool

    enum CodingKeys: String, CodingKey {
        case source, mode, model, goal, project, status
        case runId = "run_id"
        case createdAt = "created_at"
        case updatedAt = "updated_at"
        case acceptedSnapshot = "accepted_snapshot"
        case acceptedSnapshotHash = "accepted_snapshot_hash"
        case milestoneTotal = "milestone_total"
        case milestoneAccepted = "milestone_accepted"
        case selectedConcurrency = "selected_concurrency"
        case highestVerifiedConcurrency = "highest_verified_concurrency"
        case wallSeconds = "wall_seconds"
        case workerElapsedSeconds = "worker_elapsed_seconds"
        case modelCalls = "model_calls"
        case toolCalls = "tool_calls"
        case automaticRetries = "automatic_retries"
        case humanInterventions = "human_interventions"
        case regressionsBlocked = "regressions_blocked"
        case hasError = "has_error"
        case errorMessage = "error_message"
        case coachingEnabled = "coaching_enabled"
        case resumeAvailable = "resume_available"
    }
}

public struct RunsListResponse: Codable, Sendable {
    public let runs: [RunSummary]
    public let pdfEvidence: [PdfEvidenceSummary]

    enum CodingKeys: String, CodingKey {
        case runs
        case pdfEvidence = "pdf_evidence"
    }
}

public struct AttemptRecord: Codable, Equatable, Sendable {
    public let attempt: Int?
    public let status: String?
    public let accepted: Bool?
    public let regressionDetected: Bool?
    public let modelCalls: Int?
    public let toolCalls: Int?
    public let toolErrors: Int?
    public let durationSeconds: Double?
    public let changedPaths: [String]?
    public let error: String?

    enum CodingKeys: String, CodingKey {
        case attempt, status, accepted, error
        case regressionDetected = "regression_detected"
        case modelCalls = "model_calls"
        case toolCalls = "tool_calls"
        case toolErrors = "tool_errors"
        case durationSeconds = "duration_seconds"
        case changedPaths = "changed_paths"
    }
}

public struct MilestoneRecord: Codable, Identifiable, Equatable, Sendable {
    public let id: String
    public let description: String
    public let owns: [String]
    public let dependsOn: [String]
    public let status: String
    public let acceptedSnapshot: String?
    public let attempts: [AttemptRecord]

    enum CodingKeys: String, CodingKey {
        case id, description, owns, status, attempts
        case dependsOn = "depends_on"
        case acceptedSnapshot = "accepted_snapshot"
    }
}

public struct BaselineCheckRecord: Codable, Identifiable, Equatable, Sendable {
    public let id: String
    public let passed: Bool
    public let exitCode: Int?
    public let durationSeconds: Double?
    public let sandboxed: Bool?
    public let network: String?
    public let stderrTail: String?

    enum CodingKeys: String, CodingKey {
        case id, passed, sandboxed, network
        case exitCode = "exit_code"
        case durationSeconds = "duration_seconds"
        case stderrTail = "stderr_tail"
    }
}

public struct WidthSummary: Codable, Identifiable, Equatable, Sendable {
    public var id: String { width.map(String.init) ?? "unknown" }
    public let width: Int?
    public let repeats: Int
    public let attemptedJobs: Int
    public let acceptedJobs: Int
    public let verified: Bool

    enum CodingKeys: String, CodingKey {
        case width, repeats, verified
        case attemptedJobs = "attempted_jobs"
        case acceptedJobs = "accepted_jobs"
    }
}

public struct CapacityEntry: Codable, Identifiable, Equatable, Sendable {
    public var id: String { label }
    public let label: String
    public let sourcePath: String
    public let model: String?
    public let name: String?
    public let createdAt: String?
    public let cacheStatus: String?
    public let codingCacheStatus: String?
    public let recommendedConcurrency: Int?
    public let maxVerifiedConcurrency: Int?
    public let highestVerifiedCodingWidth: Int?
    public let effectiveWorkerCount: Int?
    public let testedConcurrency: [Int]?
    public let advertisedContextTokens: Int?
    public let verifiedInputBudgetTokens: Int?
    public let configuredOutputCapTokens: Int?
    public let verifiedOutputBudgetTokens: Int?
    public let medianDecodeTps: Double?
    public let resourceGuardPassed: Bool?
    public let widthSummaries: [WidthSummary]
    public let codingMetrics: [String: JSONValue]?
    public let runCount: Int?
    public let usedByRuns: [String]?

    enum CodingKeys: String, CodingKey {
        case label, model, name
        case sourcePath = "source_path"
        case createdAt = "created_at"
        case cacheStatus = "cache_status"
        case codingCacheStatus = "coding_cache_status"
        case recommendedConcurrency = "recommended_concurrency"
        case maxVerifiedConcurrency = "max_verified_concurrency"
        case highestVerifiedCodingWidth = "highest_verified_coding_width"
        case effectiveWorkerCount = "effective_worker_count"
        case testedConcurrency = "tested_concurrency"
        case advertisedContextTokens = "advertised_context_tokens"
        case verifiedInputBudgetTokens = "verified_input_budget_tokens"
        case configuredOutputCapTokens = "configured_output_cap_tokens"
        case verifiedOutputBudgetTokens = "verified_output_budget_tokens"
        case medianDecodeTps = "median_decode_tps"
        case resourceGuardPassed = "resource_guard_passed"
        case widthSummaries = "width_summaries"
        case codingMetrics = "coding_metrics"
        case runCount = "run_count"
        case usedByRuns = "used_by_runs"
    }
}

public struct CapacityReport: Codable, Sendable {
    public let entries: [CapacityEntry]
    public let profiles: [ModelProfileItem]
    public let concurrencyGt1Note: String

    enum CodingKeys: String, CodingKey {
        case entries, profiles
        case concurrencyGt1Note = "concurrency_gt_1_note"
    }
}

public struct RunDetail: Codable, Sendable {
    public let summary: RunSummary
    public let directory: String
    public let snapshotPath: String?
    public let request: [String: JSONValue]
    public let milestones: [MilestoneRecord]
    public let baselineChecks: [BaselineCheckRecord]
    public let events: [[String: JSONValue]]
    public let attemptsLog: [[String: JSONValue]]
    public let endToEndMetrics: [String: JSONValue]?
    public let workerOnlyMetrics: [String: JSONValue]?
    public let capacity: CapacityEntry?
    public let lastError: [String: JSONValue]?
    public let pdfEvidence: [PdfEvidenceSummary]

    enum CodingKeys: String, CodingKey {
        case summary, directory, request, milestones, events, capacity
        case snapshotPath = "snapshot_path"
        case baselineChecks = "baseline_checks"
        case attemptsLog = "attempts_log"
        case endToEndMetrics = "end_to_end_metrics"
        case workerOnlyMetrics = "worker_only_metrics"
        case lastError = "last_error"
        case pdfEvidence = "pdf_evidence"
    }
}

public struct AuditEntry: Codable, Identifiable, Equatable, Sendable {
    public var id: String { "\(timestamp)-\(event)-\(target ?? "")" }
    public let timestamp: String
    public let event: String
    public let outcome: String
    public let actor: String
    public let target: String?
    public let details: [String: JSONValue]?
}

public struct SecurityAuditSnapshot: Codable, Sendable {
    public let loopbackBound: Bool
    public let boundAddress: String
    public let bearerAuthRequired: Bool
    public let constantTimeTokenCheck: Bool
    public let hostHeaderGuard: Bool
    public let originCsrfGuard: Bool
    public let sandboxExecAvailable: Bool
    public let gpuLock: GPULockStatus
    public let auditLogPath: String
    public let auditLogMode: String
    public let recentAudit: [AuditEntry]

    enum CodingKeys: String, CodingKey {
        case loopbackBound = "loopback_bound"
        case boundAddress = "bound_address"
        case bearerAuthRequired = "bearer_auth_required"
        case constantTimeTokenCheck = "constant_time_token_check"
        case hostHeaderGuard = "host_header_guard"
        case originCsrfGuard = "origin_csrf_guard"
        case sandboxExecAvailable = "sandbox_exec_available"
        case gpuLock = "gpu_lock"
        case auditLogPath = "audit_log_path"
        case auditLogMode = "audit_log_mode"
        case recentAudit = "recent_audit"
    }
}

public struct ActiveJob: Codable, Identifiable, Equatable, Sendable {
    public var id: String { jobId }
    public let jobId: String
    public let kind: String
    public let runId: String
    public let pid: Int
    public let startedAt: String
    public let finishedAt: String?
    public let status: String
    public let exitCode: Int?
    public let logTail: String

    enum CodingKeys: String, CodingKey {
        case kind, pid, status
        case jobId = "job_id"
        case runId = "run_id"
        case startedAt = "started_at"
        case finishedAt = "finished_at"
        case exitCode = "exit_code"
        case logTail = "log_tail"
    }
}

public struct JobsResponse: Codable, Sendable {
    public let jobs: [ActiveJob]
}

public struct JobStartResponse: Codable, Sendable {
    public let ok: Bool
    public let job: ActiveJob?
    public let runId: String?
    public let backend: String?

    enum CodingKeys: String, CodingKey {
        case ok, job, backend
        case runId = "run_id"
    }
}

public struct OpenBotDispatchResponse: Codable, Sendable {
    public let ok: Bool
    public let message: String
}

// MARK: - MacLLMOp Telemetry, Models, HF Hub & Optimization Models

public struct HardwareTelemetry: Codable, Equatable, Sendable {
    public let chipName: String
    public let hwModel: String?
    public let osVersion: String?
    public let totalRamGb: Double?
    public let wiredLimitMb: Int?
    public let wiredLimitRecommendedMb: Int?
    public let wiredLimitOk: Bool?
    public let swapUsedMb: Double?
    public let reclaimableRamGb: Double?
    public let estBandwidthGbps: Double?
    public let cpuCores: Int?
    public let gpuCores: Int?

    enum CodingKeys: String, CodingKey {
        case chipName = "chip_name"
        case hwModel = "hw_model"
        case osVersion = "os_version"
        case totalRamGb = "total_ram_gb"
        case wiredLimitMb = "wired_limit_mb"
        case wiredLimitRecommendedMb = "wired_limit_recommended_mb"
        case wiredLimitOk = "wired_limit_ok"
        case swapUsedMb = "swap_used_mb"
        case reclaimableRamGb = "reclaimable_ram_gb"
        case estBandwidthGbps = "est_bandwidth_gbps"
        case cpuCores = "cpu_cores"
        case gpuCores = "gpu_cores"
    }
}

public struct LiveBackendInfo: Codable, Identifiable, Equatable, Sendable {
    public var id: String { "\(name)-\(baseUrl)" }
    public let name: String
    public let kind: String
    public let baseUrl: String
    public let reachable: Bool
    public let models: [String]

    enum CodingKeys: String, CodingKey {
        case name, kind, reachable, models
        case baseUrl = "base_url"
    }
}

public struct EngineRuntimeStatus: Codable, Equatable, Sendable {
    public let state: String?
    public let model: String?
    public let activeRequests: Int?
    public let maxConcurrentRequests: Int?
    public let engineKind: String?
    public let ramWarning: String?
    public let wiredLimitWarning: String?
    public let lastError: String?

    enum CodingKeys: String, CodingKey {
        case state, model
        case activeRequests = "active_requests"
        case maxConcurrentRequests = "max_concurrent_requests"
        case engineKind = "engine_kind"
        case ramWarning = "ram_warning"
        case wiredLimitWarning = "wired_limit_warning"
        case lastError = "last_error"
    }
}

public struct HardwareRuntimeSnapshot: Codable, Sendable {
    public let ojasrunOnline: Bool
    public let ojasrunUrl: String
    public let ojasrunError: String?
    public let hardware: HardwareTelemetry
    public let backends: [LiveBackendInfo]
    public let runtime: EngineRuntimeStatus?
    public let lanes: [String: JSONValue]?
    public let kvZip: [String: JSONValue]?
    public let kvCache: [String: JSONValue]?

    enum CodingKeys: String, CodingKey {
        case hardware, backends, runtime, lanes
        case ojasrunOnline = "ojasrun_online"
        case ojasrunUrl = "ojasrun_url"
        case ojasrunError = "ojasrun_error"
        case kvZip = "kv_zip"
        case kvCache = "kv_cache"
    }
}

public struct ActiveEndpointInfo: Codable, Equatable, Sendable {
    public let modelId: String
    public let baseUrl: String
    public let source: String
    public let serveState: String?
    public let autoSelected: Bool?
    public let lastOptimizedAt: String?
    public let activeTechniques: [String]

    enum CodingKeys: String, CodingKey {
        case source
        case modelId = "model_id"
        case baseUrl = "base_url"
        case serveState = "serve_state"
        case autoSelected = "auto_selected"
        case lastOptimizedAt = "last_optimized_at"
        case activeTechniques = "active_techniques"
    }
}

public struct BeforeAfterMetricRow: Codable, Identifiable, Equatable, Sendable {
    public let id: String
    public let metric: String
    public let before: String
    public let after: String
    public let gain: String
    public let tone: String
    public let source: String
}

public struct OptimizationProbeResult: Codable, Equatable, Sendable {
    public let ok: Bool
    public let modelProbed: String?
    public let latencyMs: Double?
    public let completionTokens: Int?
    public let tokensPerSecond: Double?
    public let reason: String?

    enum CodingKeys: String, CodingKey {
        case ok, reason
        case modelProbed = "model_probed"
        case latencyMs = "latency_ms"
        case completionTokens = "completion_tokens"
        case tokensPerSecond = "tokens_per_second"
    }
}

public struct OptimizationReceipt: Codable, Identifiable, Equatable, Sendable {
    public let id: String
    public let createdAt: String
    public let modelId: String
    public let baseUrl: String
    public let techniques: [String]
    public let probe: OptimizationProbeResult?
    public let runtimeApplied: Bool?
    public let runtimeApplyError: String?
    public let status: String

    enum CodingKeys: String, CodingKey {
        case id, techniques, probe, status
        case createdAt = "created_at"
        case modelId = "model_id"
        case baseUrl = "base_url"
        case runtimeApplied = "runtime_applied"
        case runtimeApplyError = "runtime_apply_error"
    }
}

public struct BeforeAfterReport: Codable, Sendable {
    public let headline: String
    public let modelId: String
    public let baseUrl: String
    public let referenceMeasurement: Bool?
    public let provenance: String
    public let rows: [BeforeAfterMetricRow]
    public let latestLiveProbe: OptimizationReceipt?

    enum CodingKeys: String, CodingKey {
        case headline, provenance, rows
        case modelId = "model_id"
        case baseUrl = "base_url"
        case referenceMeasurement = "reference_measurement"
        case latestLiveProbe = "latest_live_probe"
    }
}

public struct CostComparisonTier: Codable, Identifiable, Equatable, Sendable {
    public let id: String
    public let name: String
    public let inputPer1mUsd: Double
    public let outputPer1mUsd: Double
    public let equivalentUsd: Double

    enum CodingKeys: String, CodingKey {
        case id, name
        case inputPer1mUsd = "input_per_1m_usd"
        case outputPer1mUsd = "output_per_1m_usd"
        case equivalentUsd = "equivalent_usd"
    }
}

public struct ModelUsageRow: Codable, Identifiable, Equatable, Sendable {
    public var id: String { model }
    public let model: String
    public let requests: Int
    public let promptTokens: Int
    public let completionTokens: Int
    public let totalTokens: Int
    public let avgLatencyMs: Double?
    public let prefixHitRate: Double?
    public let sonnetEquivalentUsd: Double

    enum CodingKeys: String, CodingKey {
        case model, requests
        case promptTokens = "prompt_tokens"
        case completionTokens = "completion_tokens"
        case totalTokens = "total_tokens"
        case avgLatencyMs = "avg_latency_ms"
        case prefixHitRate = "prefix_hit_rate"
        case sonnetEquivalentUsd = "sonnet_equivalent_usd"
    }
}

public struct DailyUsagePoint: Codable, Identifiable, Equatable, Sendable {
    public var id: String { date }
    public let date: String
    public let requests: Int
    public let totalTokens: Int
    public let sonnetEquivalentUsd: Double

    enum CodingKeys: String, CodingKey {
        case date, requests
        case totalTokens = "total_tokens"
        case sonnetEquivalentUsd = "sonnet_equivalent_usd"
    }
}

public struct UsageSummary: Codable, Sendable {
    public let totalRequests: Int
    public let excludedTestTraces: Int
    public let includeTestTraces: Bool
    public let promptTokens: Int
    public let completionTokens: Int
    public let totalTokens: Int
    public let prefixHits: Int
    public let prefixHitRate: Double?
    public let tier1OffloadCount: Int
    public let tier1OffloadShare: Double?
    public let avgLatencyMs: Double?
    public let medianLatencyMs: Double?
    public let localApiSpendUsd: Double
    public let ojasrunRecordedSavedUsd: Double
    public let selectedCostTier: String
    public let selectedEquivalentUsd: Double
    public let costTiers: [CostComparisonTier]
    public let rateCardDate: String?
    public let byModel: [ModelUsageRow]
    public let daily: [DailyUsagePoint]
    public let sourceDb: String
    public let sourceDbPresent: Bool

    enum CodingKeys: String, CodingKey {
        case daily
        case totalRequests = "total_requests"
        case excludedTestTraces = "excluded_test_traces"
        case includeTestTraces = "include_test_traces"
        case promptTokens = "prompt_tokens"
        case completionTokens = "completion_tokens"
        case totalTokens = "total_tokens"
        case prefixHits = "prefix_hits"
        case prefixHitRate = "prefix_hit_rate"
        case tier1OffloadCount = "tier1_offload_count"
        case tier1OffloadShare = "tier1_offload_share"
        case avgLatencyMs = "avg_latency_ms"
        case medianLatencyMs = "median_latency_ms"
        case localApiSpendUsd = "local_api_spend_usd"
        case ojasrunRecordedSavedUsd = "ojasrun_recorded_saved_usd"
        case selectedCostTier = "selected_cost_tier"
        case selectedEquivalentUsd = "selected_equivalent_usd"
        case costTiers = "cost_tiers"
        case rateCardDate = "rate_card_date"
        case byModel = "by_model"
        case sourceDb = "source_db"
        case sourceDbPresent = "source_db_present"
    }
}

public struct OptimizationTechnique: Codable, Identifiable, Equatable, Sendable {
    public let id: String
    public let name: String
    public let description: String
    public let status: String
    public let liveActive: Bool?
    public let benefit: String
    public let enabled: Bool

    enum CodingKeys: String, CodingKey {
        case id, name, description, status, benefit, enabled
        case liveActive = "live_active"
    }
}

public struct OptimizationState: Codable, Sendable {
    public let active: ActiveEndpointInfo
    public let techniques: [OptimizationTechnique]
    public let receipts: [OptimizationReceipt]
    public let ojasrunOnline: Bool

    enum CodingKeys: String, CodingKey {
        case active, techniques, receipts
        case ojasrunOnline = "ojasrun_online"
    }
}

public struct LLMOpDashboard: Codable, Sendable {
    public let hardwareRuntime: HardwareRuntimeSnapshot
    public let activeEndpoint: ActiveEndpointInfo
    public let beforeAfter: BeforeAfterReport
    public let usage: UsageSummary
    public let optimization: OptimizationState
    public let localModelsCount: Int

    public init(
        hardwareRuntime: HardwareRuntimeSnapshot,
        activeEndpoint: ActiveEndpointInfo,
        beforeAfter: BeforeAfterReport,
        usage: UsageSummary,
        optimization: OptimizationState,
        localModelsCount: Int
    ) {
        self.hardwareRuntime = hardwareRuntime
        self.activeEndpoint = activeEndpoint
        self.beforeAfter = beforeAfter
        self.usage = usage
        self.optimization = optimization
        self.localModelsCount = localModelsCount
    }

    enum CodingKeys: String, CodingKey {
        case usage, optimization
        case hardwareRuntime = "hardware_runtime"
        case activeEndpoint = "active_endpoint"
        case beforeAfter = "before_after"
        case localModelsCount = "local_models_count"
    }
}

public struct LocalModelEntry: Codable, Identifiable, Equatable, Sendable {
    public let id: String
    public let name: String
    public let source: String
    public let format: String
    public let quantization: String?
    public let path: String?
    public let sizeGb: Double?
    public let sizeTruncated: Bool?
    public let fit: String
    public let fitLabel: String
    public let live: Bool
    public let baseUrl: String?
    public let isActive: Bool
    public let profileVerified: Bool?
    public let runtimeState: String?
    public let capabilities: [String: JSONValue]?

    enum CodingKeys: String, CodingKey {
        case id, name, source, format, quantization, path, fit, live, capabilities
        case sizeGb = "size_gb"
        case sizeTruncated = "size_truncated"
        case fitLabel = "fit_label"
        case baseUrl = "base_url"
        case isActive = "is_active"
        case profileVerified = "profile_verified"
        case runtimeState = "runtime_state"
    }
}

public struct HFDownloadJob: Codable, Identifiable, Equatable, Sendable {
    public var id: String { jobId }
    public let jobId: String
    public let repoId: String
    public let status: String
    public let startedAt: String
    public let finishedAt: String?
    public let exitCode: Int?
    public let destDir: String
    public let logTail: String
    public let progressPercent: Double?
    public let downloadedLabel: String?
    public let etaLabel: String?
    public let elapsedSeconds: Double?
    public let keepAwake: Bool?

    enum CodingKeys: String, CodingKey {
        case status
        case jobId = "job_id"
        case repoId = "repo_id"
        case startedAt = "started_at"
        case finishedAt = "finished_at"
        case exitCode = "exit_code"
        case destDir = "dest_dir"
        case logTail = "log_tail"
        case progressPercent = "progress_percent"
        case downloadedLabel = "downloaded_label"
        case etaLabel = "eta_label"
        case elapsedSeconds = "elapsed_seconds"
        case keepAwake = "keep_awake"
    }
}

public struct LocalModelsResponse: Codable, Sendable {
    public let models: [LocalModelEntry]
    public let active: ActiveEndpointInfo
    public let downloads: [HFDownloadJob]
}

public struct HFModelSearchResult: Codable, Identifiable, Equatable, Sendable {
    public var id: String { repoId }
    public let repoId: String
    public let downloads: Int
    public let likes: Int
    public let pipelineTag: String?
    public let format: String
    public let quantization: String?
    public let estimatedSizeGb: Double?
    public let sizeEstimated: Bool
    public let fit: String
    public let fitLabel: String

    enum CodingKeys: String, CodingKey {
        case downloads, likes, format, quantization, fit
        case repoId = "repo_id"
        case pipelineTag = "pipeline_tag"
        case estimatedSizeGb = "estimated_size_gb"
        case sizeEstimated = "size_estimated"
        case fitLabel = "fit_label"
    }
}

public struct HFSearchResponse: Codable, Sendable {
    public let ok: Bool
    public let offline: Bool
    public let error: String?
    public let query: String?
    public let hfCliAvailable: Bool
    public let results: [HFModelSearchResult]

    enum CodingKeys: String, CodingKey {
        case ok, offline, error, query, results
        case hfCliAvailable = "hf_cli_available"
    }
}

public struct HFDownloadActionResponse: Codable, Sendable {
    public let ok: Bool
    public let download: HFDownloadJob
}

public struct HFDownloadsListResponse: Codable, Sendable {
    public let downloads: [HFDownloadJob]
}

public struct ModelSelectResponse: Codable, Sendable {
    public let ok: Bool
    public let serveState: String?
    public let active: ActiveEndpointInfo

    enum CodingKeys: String, CodingKey {
        case ok, active
        case serveState = "serve_state"
    }
}

public struct ModelServeResponse: Codable, Sendable {
    public let ok: Bool
    public let alreadyLive: Bool?
    public let serveState: String?
    public let message: String?
    public let error: String?
    public let active: ActiveEndpointInfo?

    enum CodingKeys: String, CodingKey {
        case ok, message, error, active
        case alreadyLive = "already_live"
        case serveState = "serve_state"
    }
}

public struct OptimizeRunResponse: Codable, Sendable {
    public let ok: Bool
    public let receipt: OptimizationReceipt
    public let optimization: OptimizationState
    public let beforeAfter: BeforeAfterReport

    enum CodingKeys: String, CodingKey {
        case ok, receipt, optimization
        case beforeAfter = "before_after"
    }
}

public struct CompetingRuntimeInfo: Codable, Identifiable, Equatable, Sendable {
    public var id: Int { pid }
    public let pid: Int
    public let name: String
    public let ownerApp: String
    public let memoryGb: Double
    public let ports: [Int]?
    public let isOjasrunManaged: Bool?

    enum CodingKeys: String, CodingKey {
        case pid, name, ports
        case ownerApp = "owner_app"
        case memoryGb = "memory_gb"
        case isOjasrunManaged = "is_ojasrun_managed"
    }
}

public struct PreflightReport: Codable, Equatable, Sendable {
    public let status: String
    public let estimatedAvailableGb: Double?
    public let reclaimableRamGb: Double?
    public let ojasrunUnloadableGb: Double?
    public let competingExternalGb: Double?
    public let neededGb: Double?
    public let safetyMarginGb: Double?
    public let wiredLimitMb: Int?
    public let wiredLimitRecommendedMb: Int?
    public let wiredLimitOk: Bool?
    public let competingRuntimes: [CompetingRuntimeInfo]?
    public let portConflict: String?
    public let warnings: [String]?

    enum CodingKeys: String, CodingKey {
        case status, warnings
        case estimatedAvailableGb = "estimated_available_gb"
        case reclaimableRamGb = "reclaimable_ram_gb"
        case ojasrunUnloadableGb = "ojasrun_unloadable_gb"
        case competingExternalGb = "competing_external_gb"
        case neededGb = "needed_gb"
        case safetyMarginGb = "safety_margin_gb"
        case wiredLimitMb = "wired_limit_mb"
        case wiredLimitRecommendedMb = "wired_limit_recommended_mb"
        case wiredLimitOk = "wired_limit_ok"
        case competingRuntimes = "competing_runtimes"
        case portConflict = "port_conflict"
    }
}

public struct PreflightResponse: Codable, Sendable {
    public let ok: Bool
    public let preflight: PreflightReport?
    public let error: String?
}

public struct HarnessSyncResultItem: Codable, Identifiable, Equatable, Sendable {
    public let id: String
    public let ok: Bool
    public let skipped: Bool
    public let syncState: String?
    public let message: String

    enum CodingKeys: String, CodingKey {
        case id, ok, skipped, message
        case syncState = "sync_state"
    }
}

public struct HarnessSyncReport: Codable, Sendable {
    public let ok: Bool
    public let syncedCount: Int?
    public let results: [HarnessSyncResultItem]?
    public let error: String?
    public let connectors: [ConnectorItem]?

    enum CodingKeys: String, CodingKey {
        case ok, results, error, connectors
        case syncedCount = "synced_count"
    }
}

public struct OnboardSyncResponse: Codable, Sendable {
    public let ok: Bool
    public let activationId: String?
    public let engineActivated: Bool?
    public let blockedByPreflight: Bool?
    public let error: String?
    public let logTail: String?
    public let recoveryState: String?
    public let preflight: PreflightReport?
    public let capabilities: [String: JSONValue]?
    public let harnessSync: HarnessSyncReport?

    enum CodingKeys: String, CodingKey {
        case ok, error, preflight, capabilities
        case activationId = "activation_id"
        case engineActivated = "engine_activated"
        case blockedByPreflight = "blocked_by_preflight"
        case logTail = "log_tail"
        case recoveryState = "recovery_state"
        case harnessSync = "harness_sync"
    }
}
