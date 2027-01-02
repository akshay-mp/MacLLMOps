import Foundation

// MARK: - Capability summary (verified from real engine reports only)

public struct ModelCapabilitySummary: Equatable, Sendable {
    public enum Status: String, Equatable, Sendable {
        case verified
        case unsupported
        case failed
        case skipped
        case unchecked

        public var label: String {
            switch self {
            case .verified: return "Verified"
            case .unsupported: return "Unsupported"
            case .failed: return "Failed"
            case .skipped: return "Skipped"
            case .unchecked: return "Unchecked"
            }
        }
    }

    public struct Entry: Identifiable, Equatable, Sendable {
        public let key: String
        public let label: String
        public let status: Status
        public let detail: String?

        public var id: String { key }
    }

    public let entries: [Entry]

    public init(capabilities: [String: JSONValue]?) {
        let caps = capabilities ?? [:]
        let preferredOrder = ["text", "tools", "vision", "health", "identity"]
        let allKeys = preferredOrder.filter { caps[$0] != nil }
            + caps.keys.filter { !preferredOrder.contains($0) }.sorted()
        self.entries = allKeys.map { key in
            Entry(key: key, label: Self.label(for: key), status: Self.status(from: caps[key]), detail: Self.detail(from: caps[key]))
        }
    }

    public var isEmpty: Bool { entries.isEmpty }

    public func entry(_ key: String) -> Entry? {
        entries.first { $0.key == key }
    }

    public var textStatus: Status? { entry("text")?.status }
    public var toolsStatus: Status? { entry("tools")?.status }
    public var visionStatus: Status? { entry("vision")?.status }

    public var verifiedLabels: [String] {
        entries.filter { $0.status == .verified }.map(\.label)
    }

    public var verifiedSummaryText: String? {
        let labels = verifiedLabels
        guard !labels.isEmpty else { return nil }
        return labels.map { "\($0) verified" }.joined(separator: " · ")
    }

    public var configuredContextTokens: Int? { configuredContext }

    public init(capabilities: [String: JSONValue]?, configuredContext: Int?) {
        self.init(capabilities: capabilities)
        self.configuredContext = configuredContext
    }

    public private(set) var configuredContext: Int? = nil

    public var readinessLines: [(label: String, status: Status)] {
        entries.map { ($0.label, $0.status) }
    }

    private static func label(for key: String) -> String {
        switch key {
        case "text", "text_generation": return "Text generation"
        case "tools", "tool_calling": return "Tool calling"
        case "vision": return "Vision"
        case "health": return "Gateway health"
        case "identity": return "Model identity"
        default:
            return key.replacingOccurrences(of: "_", with: " ").capitalized
        }
    }

    private static func status(from value: JSONValue?) -> Status {
        guard let value else { return .unchecked }
        if let bool = value.boolValue {
            return bool ? .verified : .unsupported
        }
        if let string = value.stringValue {
            return status(fromString: string)
        }
        if let object = value.objectValue {
            if let statusValue = object["status"] {
                return status(from: statusValue)
            }
            if let ok = object["ok"]?.boolValue {
                return ok ? .verified : .failed
            }
            if let passed = object["passed"]?.boolValue {
                return passed ? .verified : .failed
            }
            return .unchecked
        }
        return .unchecked
    }

    private static func status(fromString raw: String) -> Status {
        let value = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if value == "verified" || value == "ok" || value == "passed" || value == "supported" || value == "true" {
            return .verified
        }
        if value == "unsupported" || value == "not_supported" || value == "false" {
            return .unsupported
        }
        if value == "failed" || value == "error" {
            return .failed
        }
        if value.hasPrefix("skipped") || value == "unchecked" || value == "unknown" {
            return .skipped
        }
        return .unchecked
    }

    private static func detail(from value: JSONValue?) -> String? {
        guard let object = value?.objectValue else { return nil }
        if let error = object["error"]?.stringValue, !error.isEmpty { return error }
        if let latency = object["latency_ms"]?.doubleValue {
            return MetricFormatting.latencyMs(latency)
        }
        return nil
    }
}

// MARK: - Model lifecycle

public enum ModelLifecycleStatus: String, Equatable, Sendable {
    case downloading
    case queued
    case needsSetup
    case optimizing
    case ready
    case running
    case active
    case needsAttention
    case unsupported

    public var label: String {
        switch self {
        case .downloading: return "Downloading"
        case .queued: return "Queued"
        case .needsSetup: return "Needs Setup"
        case .optimizing: return "Optimizing"
        case .ready: return "Ready"
        case .running: return "Running"
        case .active: return "Active"
        case .needsAttention: return "Needs Attention"
        case .unsupported: return "Unsupported"
        }
    }

    public var isVerifiedAvailable: Bool {
        self == .ready || self == .active || self == .running
    }
}

public enum ModelLifecycleClassifier {
    public static func status(
        for entry: LocalModelEntry,
        progress: ModelSetupProgress?,
        isDownloading: Bool = false,
        syncNeedsAttention: Bool = false
    ) -> ModelLifecycleStatus {
        let setupReady: Bool
        if let progress {
            switch progress.state {
            case .queued:
                return .queued
            case .running:
                return .optimizing
            case .needsAttention, .blocked, .failed:
                return .needsAttention
            case .cancelled:
                setupReady = false
            case .ready:
                setupReady = true
            }
        } else {
            setupReady = false
        }
        if isDownloading { return .downloading }
        if isUnsupported(entry) { return .unsupported }
        if syncNeedsAttention { return .needsAttention }
        if entry.runtimeState == "running" || entry.live {
            return .running
        }
        if setupReady { return entry.isActive ? .active : .ready }
        // Backend uses on_demand for both verified and unverified profiles, so readiness
        // must be proven by profile_verified rather than inferred from runtime_state.
        guard entry.profileVerified == true else { return .needsSetup }
        if entry.isActive { return .active }
        return .ready
    }

    public static func isUnsupported(_ entry: LocalModelEntry) -> Bool {
        if entry.fit == "unsupported" { return true }
        guard let caps = entry.capabilities else { return false }
        let summary = ModelCapabilitySummary(capabilities: caps)
        if let text = summary.textStatus, text == .unsupported || text == .failed {
            return true
        }
        return false
    }

    public static func syncNeedsAttention(report: HarnessSyncReport?) -> Bool {
        guard let report else { return false }
        return ModelSetupSyncSummary(report: report).needsAttention
    }
}

// MARK: - Context-aware primary action

public enum ModelPrimaryAction: Equatable, Sendable {
    case downloadAndOptimize
    case optimizeAndAdd
    case viewQueue
    case activate
    case testModel
    case retrySync
    case retrySetup
    case viewCompatibility

    public var title: String {
        switch self {
        case .downloadAndOptimize: return "Download & Optimize"
        case .optimizeAndAdd: return "Optimize & Add"
        case .viewQueue: return "View Queue"
        case .activate: return "Activate"
        case .testModel: return "Test Model"
        case .retrySync: return "Retry Sync"
        case .retrySetup: return "Retry Setup"
        case .viewCompatibility: return "View Compatibility"
        }
    }

    public var isBusyConflicting: Bool {
        switch self {
        case .downloadAndOptimize, .optimizeAndAdd, .activate, .retrySync, .retrySetup:
            return true
        case .viewQueue, .testModel, .viewCompatibility:
            return false
        }
    }
}

public enum ModelPrimaryActionResolver {
    public static func primaryAction(
        for entry: LocalModelEntry,
        progress: ModelSetupProgress?,
        isDownloading: Bool = false,
        onboarding: OnboardSyncResponse? = nil
    ) -> ModelPrimaryAction {
        if let progress {
            switch progress.state {
            case .queued, .running:
                return .viewQueue
            case .failed, .blocked:
                return .retrySetup
            case .needsAttention:
                return .retrySync
            case .cancelled:
                return .retrySetup
            case .ready:
                break
            }
        }
        if isDownloading { return .viewQueue }
        if ModelLifecycleClassifier.isUnsupported(entry) { return .viewCompatibility }
        if let onboarding, let report = onboarding.harnessSync,
           ModelLifecycleClassifier.syncNeedsAttention(report: report) {
            return .retrySync
        }
        if entry.runtimeState == "running" || entry.live {
            return entry.isActive ? .testModel : .activate
        }
        if entry.profileVerified == true {
            return .activate
        }
        return .optimizeAndAdd
    }
}

// MARK: - Library filters and grouping

public enum ModelLibraryFilter: String, CaseIterable, Identifiable, Sendable {
    case all
    case ready
    case running
    case needsSetup
    case downloads

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .all: return "All"
        case .ready: return "Ready"
        case .running: return "Running"
        case .needsSetup: return "Needs Setup"
        case .downloads: return "Downloads"
        }
    }

    public func matches(status: ModelLifecycleStatus, isDownloading: Bool) -> Bool {
        switch self {
        case .all:
            return true
        case .ready:
            return status.isVerifiedAvailable
        case .running:
            return status == .running
        case .needsSetup:
            return status == .needsSetup || status == .needsAttention || status == .unsupported || status == .queued || status == .optimizing
        case .downloads:
            return isDownloading || status == .downloading
        }
    }
}

public enum ModelAssetKind: String, Equatable, Sendable {
    case conversational
    case embedding
    case speech
    case helper

    public var sectionTitle: String {
        switch self {
        case .conversational: return "My Models"
        case .embedding, .speech, .helper: return "Other Local Assets"
        }
    }

    public var label: String {
        switch self {
        case .conversational: return "Conversational"
        case .embedding: return "Embedding"
        case .speech: return "Speech"
        case .helper: return "Helper"
        }
    }
}

public enum ModelAutoSetupSkipReason: Equatable, Sendable {
    case unsupported
    case asset(ModelAssetKind)

    public var label: String {
        switch self {
        case .unsupported: return "unsupported"
        case .asset(.speech): return "speech model"
        case .asset(.embedding): return "embedding model"
        case .asset(.helper): return "helper model"
        case .asset(.conversational): return "conversational model"
        }
    }

    public var noticeText: String {
        switch self {
        case .unsupported: return "unsupported for the intended workload"
        case .asset(.speech): return "speech models are not optimized automatically"
        case .asset(.embedding): return "embedding models are not optimized automatically"
        case .asset(.helper): return "helper models are not optimized automatically"
        case .asset(.conversational): return "the model is not eligible for automatic setup"
        }
    }
}

/// Shared policy for automatic post-download and post-import setup.
/// Manual activation/retry paths are unchanged; automatic setup only runs for supported conversational models.
public enum ModelAutoSetupPolicy {
    public static func skipReason(for entry: LocalModelEntry) -> ModelAutoSetupSkipReason? {
        if ModelLifecycleClassifier.isUnsupported(entry) { return .unsupported }
        let kind = ModelAssetClassifier.kind(for: entry)
        switch kind {
        case .speech, .embedding, .helper:
            return .asset(kind)
        case .conversational:
            return nil
        }
    }

    public static func shouldAutoSetup(_ entry: LocalModelEntry) -> Bool {
        skipReason(for: entry) == nil
    }

    public static func skipDescription(for entry: LocalModelEntry) -> String? {
        guard let reason = skipReason(for: entry) else { return nil }
        return "\(entry.name) (\(reason.label))"
    }
}

public enum ModelAssetClassifier {
    public static func kind(for entry: LocalModelEntry) -> ModelAssetKind {
        let haystack = " \(entry.id.lowercased()) \(entry.name.lowercased()) "
        let capabilityKeys = (entry.capabilities ?? [:]).keys.map { $0.lowercased() }
        let capabilityText = capabilityKeys.joined(separator: " ")

        let speechMarkers = ["whisper", "parakeet", "kokoro", "tts", "text-to-speech", "speech-to-text", "sensevoice", "audio"]
        if speechMarkers.contains(where: { haystack.contains($0) }) || capabilityText.contains("audio") || capabilityText.contains("speech") {
            return .speech
        }
        let embeddingMarkers = ["embed", "bge-", "sentence-transformers", "rerank", "e5-", "gte-", "nomic-embed"]
        if embeddingMarkers.contains(where: { haystack.contains($0) }) || capabilityText.contains("embedding") {
            return .embedding
        }
        if haystack.contains(" helper ") || haystack.contains("fast-helper") || capabilityText.contains("helper") {
            return .helper
        }
        return .conversational
    }
}

public enum ModelLibraryQuery {
    public static func matches(entry: LocalModelEntry, query: String) -> Bool {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !trimmed.isEmpty else { return true }
        let fields = [
            entry.name,
            entry.id,
            entry.format,
            entry.quantization ?? "",
            entry.source.replacingOccurrences(of: "_", with: " "),
        ].map { $0.lowercased() }
        if fields.contains(where: { $0.contains(trimmed) }) { return true }
        let capabilityText = (entry.capabilities ?? [:]).keys.joined(separator: " ").lowercased()
        return capabilityText.contains(trimmed)
    }
}

// MARK: - Non-destructive storage management

public struct ModelStorageSummary: Equatable, Sendable {
    public let visibleCount: Int
    public let hiddenCount: Int
    public let visibleSizeGb: Double
    public let hiddenSizeGb: Double
    public let unmeasuredCount: Int

    public init(models: [LocalModelEntry], hiddenIds: Set<String>) {
        let hiddenKeys = Set(hiddenIds.map { ModelSetupIdentity.normalizeModelId($0) })
        var visible = 0, hidden = 0, unmeasured = 0
        var visibleSize = 0.0, hiddenSize = 0.0
        for model in models {
            let isHidden = hiddenKeys.contains(ModelSetupIdentity.normalizeModelId(model.id))
            if isHidden { hidden += 1 } else { visible += 1 }
            if let size = model.sizeGb {
                if isHidden { hiddenSize += size } else { visibleSize += size }
            } else {
                unmeasured += 1
            }
        }
        self.visibleCount = visible
        self.hiddenCount = hidden
        self.visibleSizeGb = visibleSize
        self.hiddenSizeGb = hiddenSize
        self.unmeasuredCount = unmeasured
    }

    public var totalSizeGb: Double { visibleSizeGb + hiddenSizeGb }
}

// MARK: - Per-model results and queue gating

/// Stores activation, preflight, verification and error results strictly by normalized model identity.
/// A result recorded for one model can never be read for another model.
public struct ModelSetupResultStore: Sendable {
    public private(set) var preflights: [String: PreflightReport] = [:]
    public private(set) var onboardResults: [String: OnboardSyncResponse] = [:]
    public private(set) var errors: [String: String] = [:]

    public init() {}

    private func key(_ modelId: String) -> String {
        ModelSetupIdentity.identityKey(modelId: modelId)
    }

    public func preflight(for modelId: String) -> PreflightReport? {
        preflights[key(modelId)]
    }

    public func onboardResult(for modelId: String) -> OnboardSyncResponse? {
        onboardResults[key(modelId)]
    }

    public func error(for modelId: String) -> String? {
        errors[key(modelId)]
    }

    public func hasBlockedPreflight(for modelId: String) -> Bool {
        let k = key(modelId)
        if preflights[k]?.status == "block" { return true }
        return onboardResults[k]?.blockedByPreflight == true
    }

    public mutating func recordPreflight(_ report: PreflightReport, for modelId: String) {
        preflights[key(modelId)] = report
    }

    public mutating func recordOnboardResult(_ result: OnboardSyncResponse, for modelId: String) {
        let k = key(modelId)
        onboardResults[k] = result
        if let preflight = result.preflight { preflights[k] = preflight }
        if let error = result.error, !error.isEmpty, result.ok == false {
            errors[k] = error
        } else {
            errors.removeValue(forKey: k)
        }
    }

    public mutating func recordError(_ message: String, for modelId: String) {
        errors[key(modelId)] = message
    }

    public mutating func clearError(for modelId: String) {
        errors.removeValue(forKey: key(modelId))
    }

    /// Clears all previous outcomes for this exact model before a retry starts, so an earlier
    /// error or activation result cannot be presented as the result of the new attempt.
    public mutating func clearForRetry(modelId: String) {
        let k = key(modelId)
        errors.removeValue(forKey: k)
        onboardResults.removeValue(forKey: k)
    }

    public mutating func clear(modelId: String) {
        let k = key(modelId)
        preflights.removeValue(forKey: k)
        onboardResults.removeValue(forKey: k)
        errors.removeValue(forKey: k)
    }
}

public enum ModelSetupQueueGate {
    /// Decides whether the head of the setup queue may start. Busy, unknown or conflicting
    /// operations retain the queue untouched so work is never dropped.
    public static func canDrain(
        runtime: HardwareRuntimeSnapshot?,
        isBusy: Bool,
        isQueueEmpty: Bool
    ) -> Bool {
        guard !isQueueEmpty, !isBusy else { return false }
        return RuntimeAvailability.evaluate(runtime) == .idle
    }

    public static func waitingDetail(runtime: HardwareRuntimeSnapshot?, isBusy: Bool) -> String {
        if isBusy { return "Queued — waiting for the current operation to finish" }
        switch RuntimeAvailability.evaluate(runtime) {
        case .idle: return "Queued"
        case .busy: return "Queued — engine is busy"
        case .unknown: return "Queued — waiting for engine availability"
        }
    }
}

// MARK: - Built-in Test Model (local active model only, never cloud)

public struct ModelTestResult: Equatable, Sendable {
    public let ok: Bool
    public let prompt: String
    public let modelId: String
    public let reply: String?
    public let latencyMs: Double?
    public let completionTokens: Int?
    public let tokensPerSecond: Double?
    public let error: String?
    public let timestamp: Date
    public let isLocalOnly: Bool

    public init(
        ok: Bool,
        prompt: String,
        modelId: String,
        reply: String? = nil,
        latencyMs: Double? = nil,
        completionTokens: Int? = nil,
        tokensPerSecond: Double? = nil,
        error: String? = nil,
        timestamp: Date = Date(),
        isLocalOnly: Bool = true
    ) {
        self.ok = ok
        self.prompt = prompt
        self.modelId = modelId
        self.reply = reply
        self.latencyMs = latencyMs
        self.completionTokens = completionTokens
        self.tokensPerSecond = tokensPerSecond
        self.error = error
        self.timestamp = timestamp
        self.isLocalOnly = isLocalOnly
    }
}

public enum ModelTestEndpointGuard {
    private static let cloudMarkers = [
        "cloud", "openrouter", "anthropic", "openai", "gemini", "google", "groq", "together", "fireworks",
        "deepseek", "mistral", "xai", "bedrock", "vertex",
    ]

    /// Returns nil when the active endpoint is a running local loopback endpoint.
    public static func rejectionReason(for endpoint: ActiveEndpointInfo?) -> String? {
        guard let endpoint else { return "No active model endpoint is available." }
        let modelId = endpoint.modelId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !modelId.isEmpty else { return "No active model is selected." }
        let source = endpoint.source.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if cloudMarkers.contains(where: { source.contains($0) }) || source == "cloud" {
            return "Test Model only runs against a local active model; the active endpoint reports a cloud source (\(endpoint.source))."
        }
        guard MetricFormatting.isLoopbackURL(endpoint.baseUrl) else {
            return "Test Model only runs against a loopback endpoint; \(endpoint.baseUrl) is not local."
        }
        if let serveState = endpoint.serveState?.lowercased(), !serveState.isEmpty, serveState != "serving" {
            return "The active local model is not loaded yet (\(serveState)). Activate it before running Test Model."
        }
        return nil
    }

    public static func isAllowed(_ endpoint: ActiveEndpointInfo?) -> Bool {
        rejectionReason(for: endpoint) == nil
    }
}

public enum ModelTestRequestBuilder {
    public static let localOnlyHeader = "X-OjasRun-No-Failover"

    public static func makeRequest(endpoint: ActiveEndpointInfo?, prompt: String, maxTokens: Int = 64) -> Result<URLRequest, ModelTestBuildError> {
        if let reason = ModelTestEndpointGuard.rejectionReason(for: endpoint) {
            return .failure(ModelTestBuildError(message: reason))
        }
        guard let endpoint else {
            return .failure(ModelTestBuildError(message: "No active model endpoint is available."))
        }
        let trimmedBase = endpoint.baseUrl.trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard let url = URL(string: trimmedBase + "/chat/completions"), MetricFormatting.isLoopbackURL(url.absoluteString) else {
            return .failure(ModelTestBuildError(message: "Refused a non-loopback Test Model URL."))
        }
        let body: [String: Any] = [
            "model": endpoint.modelId,
            "messages": [["role": "user", "content": prompt]],
            "max_tokens": maxTokens,
            "temperature": 0.0,
            "stream": false,
        ]
        guard JSONSerialization.isValidJSONObject(body), let data = try? JSONSerialization.data(withJSONObject: body) else {
            return .failure(ModelTestBuildError(message: "Could not encode the Test Model request."))
        }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 45
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        request.setValue("true", forHTTPHeaderField: localOnlyHeader)
        request.httpBody = data
        return .success(request)
    }
}

public enum ModelTestBuildError: Error, Equatable, LocalizedError {
    case message(String)

    public init(message: String) { self = .message(message) }

    public var errorDescription: String? {
        switch self {
        case .message(let value): return value
        }
    }
}

public enum ModelTestResponseParser {
    public static func parse(
        data: Data,
        statusCode: Int,
        fallbackHeader: Bool,
        latencyMs: Double,
        prompt: String,
        modelId: String,
        timestamp: Date = Date()
    ) -> ModelTestResult {
        if fallbackHeader {
            return ModelTestResult(
                ok: false, prompt: prompt, modelId: modelId, latencyMs: latencyMs,
                error: "Gateway indicated a fallback provider; Test Model refuses non-local results.",
                timestamp: timestamp
            )
        }
        guard (200..<300).contains(statusCode) else {
            let message = extractErrorMessage(data) ?? "Local model returned HTTP \(statusCode)."
            return ModelTestResult(ok: false, prompt: prompt, modelId: modelId, latencyMs: latencyMs, error: message, timestamp: timestamp)
        }
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return ModelTestResult(ok: false, prompt: prompt, modelId: modelId, latencyMs: latencyMs, error: "Local model returned an unreadable response.", timestamp: timestamp)
        }
        let choices = json["choices"] as? [[String: Any]]
        let message = choices?.first?["message"] as? [String: Any]
        let reply = (message?["content"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let usage = json["usage"] as? [String: Any]
        let completionTokens = usage?["completion_tokens"] as? Int
        let tps: Double? = {
            guard let tokens = completionTokens, tokens > 0, latencyMs > 0 else { return nil }
            return Double(tokens) / (latencyMs / 1000.0)
        }()
        guard !reply.isEmpty else {
            return ModelTestResult(
                ok: false, prompt: prompt, modelId: modelId, latencyMs: latencyMs,
                completionTokens: completionTokens, tokensPerSecond: tps,
                error: "The local model returned an empty reply.", timestamp: timestamp
            )
        }
        return ModelTestResult(
            ok: true, prompt: prompt, modelId: modelId, reply: reply,
            latencyMs: latencyMs, completionTokens: completionTokens, tokensPerSecond: tps,
            timestamp: timestamp
        )
    }

    private static func extractErrorMessage(_ data: Data) -> String? {
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        if let message = json["error"] as? String, !message.isEmpty { return message }
        if let errObj = json["error"] as? [String: Any], let message = errObj["message"] as? String, !message.isEmpty {
            return message
        }
        if let detail = json["detail"] as? String, !detail.isEmpty { return detail }
        return nil
    }
}

/// Blocks HTTP redirects for local Test Model requests so a loopback call can never be
/// bounced to another endpoint.
public final class ModelTestNoRedirectDelegate: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    public override init() { super.init() }

    public func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        completionHandler(nil)
    }
}

public enum ModelTestRunner {
    public static func run(endpoint: ActiveEndpointInfo?, prompt: String, maxTokens: Int = 64) async -> ModelTestResult {
        await run(endpoint: endpoint, prompt: prompt, maxTokens: maxTokens, protocolClasses: [])
    }

    static func run(
        endpoint: ActiveEndpointInfo?,
        prompt: String,
        maxTokens: Int = 64,
        protocolClasses: [AnyClass]
    ) async -> ModelTestResult {
        let modelId = endpoint?.modelId ?? ""
        let requestResult = ModelTestRequestBuilder.makeRequest(endpoint: endpoint, prompt: prompt, maxTokens: maxTokens)
        let request: URLRequest
        switch requestResult {
        case .success(let built):
            request = built
        case .failure(let error):
            return ModelTestResult(ok: false, prompt: prompt, modelId: modelId, error: error.localizedDescription)
        }
        let started = Date()
        let config = URLSessionConfiguration.ephemeral
        config.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        config.urlCache = nil
        config.timeoutIntervalForRequest = 45
        config.timeoutIntervalForResource = 60
        if !protocolClasses.isEmpty {
            config.protocolClasses = protocolClasses
        }
        let redirectDelegate = ModelTestNoRedirectDelegate()
        let session = URLSession(configuration: config, delegate: redirectDelegate, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }
        do {
            let (data, response) = try await session.data(for: request)
            let latencyMs = Date().timeIntervalSince(started) * 1000.0
            let http = response as? HTTPURLResponse
            let fallback = (http?.value(forHTTPHeaderField: "X-OjasRun-Fallback") ?? "false").lowercased() == "true"
            return ModelTestResponseParser.parse(
                data: data,
                statusCode: http?.statusCode ?? 0,
                fallbackHeader: fallback,
                latencyMs: latencyMs,
                prompt: prompt,
                modelId: modelId
            )
        } catch {
            let latencyMs = Date().timeIntervalSince(started) * 1000.0
            return ModelTestResult(ok: false, prompt: prompt, modelId: modelId, latencyMs: latencyMs, error: error.localizedDescription)
        }
    }
}
