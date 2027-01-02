import Foundation

// MARK: - Setup request & FIFO queue

public enum ModelSetupSource: String, Codable, Equatable, Sendable {
    case download
    case imported
    case activation

    public var shortLabel: String {
        switch self {
        case .download: return "Download & Optimize"
        case .imported: return "Add & Optimize"
        case .activation: return "Optimize & Add"
        }
    }

    public var filesReadyDetail: String {
        switch self {
        case .download: return "Download completed"
        case .imported: return "Model folder added to library"
        case .activation: return "Model files available"
        }
    }
}

public struct ModelSetupRequest: Identifiable, Equatable, Sendable {
    public private(set) var dedupKey: String
    public var modelId: String
    public var modelName: String
    public var path: String?
    public var repoId: String?
    public var force: Bool
    public let source: ModelSetupSource
    public let enqueuedAt: Date

    public var id: String { dedupKey }

    public init(
        modelId: String,
        modelName: String,
        path: String? = nil,
        repoId: String? = nil,
        source: ModelSetupSource,
        force: Bool = false,
        enqueuedAt: Date = Date()
    ) {
        let cleanedId = modelId.trimmingCharacters(in: .whitespacesAndNewlines)
        self.modelId = cleanedId
        self.modelName = modelName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? cleanedId : modelName
        self.path = path
        self.repoId = repoId
        self.force = force
        self.source = source
        self.enqueuedAt = enqueuedAt
        self.dedupKey = ModelSetupIdentity.identityKey(modelId: cleanedId)
    }

    /// Rebinds a queued download placeholder request to the exact local model that the
    /// finished download resolved to, keeping its original queue position and timestamp.
    public mutating func bind(to entry: LocalModelEntry) {
        self.modelId = entry.id
        self.modelName = entry.name
        self.path = entry.path ?? self.path
        self.dedupKey = ModelSetupIdentity.identityKey(modelId: entry.id)
    }

    public mutating func updateName(_ name: String) {
        let cleaned = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return }
        self.modelName = cleaned
    }
}

/// FIFO queue that deduplicates by normalized model identity while preserving arrival order.
public struct ModelSetupQueue: Equatable, Sendable {
    public private(set) var items: [ModelSetupRequest] = []

    public init(items: [ModelSetupRequest] = []) {
        for item in items { _ = enqueue(item) }
    }

    public var isEmpty: Bool { items.isEmpty }
    public var count: Int { items.count }
    public var first: ModelSetupRequest? { items.first }

    /// Returns true when a new request was appended. Duplicate requests are ignored (or enriched in place).
    @discardableResult
    public mutating func enqueue(_ request: ModelSetupRequest) -> Bool {
        if let index = items.firstIndex(where: { $0.dedupKey == request.dedupKey }) {
            var existing = items[index]
            if existing.path == nil, let path = request.path { existing.path = path }
            if existing.repoId == nil, let repoId = request.repoId { existing.repoId = repoId }
            if existing.modelName == existing.modelId, request.modelName != request.modelId, !request.modelName.isEmpty {
                existing.modelName = request.modelName
            }
            existing.force = existing.force || request.force
            items[index] = existing
            return false
        }
        items.append(request)
        return true
    }

    @discardableResult
    public mutating func dequeueFirst() -> ModelSetupRequest? {
        guard !items.isEmpty else { return nil }
        return items.removeFirst()
    }

    /// Restores a job to the head of the queue when the engine reports busy.
    public mutating func requeueFront(_ request: ModelSetupRequest) {
        items.removeAll { $0.dedupKey == request.dedupKey }
        items.insert(request, at: 0)
    }

    /// Rebinds the queued download placeholder for an exact repo ID to the discovered local entry,
    /// preserving its original FIFO position and timestamp.
    @discardableResult
    public mutating func bindDownload(repoId: String, to entry: LocalModelEntry) -> ModelSetupRequest? {
        let target = ModelSetupIdentity.normalizeRepoId(repoId)
        guard let index = items.firstIndex(where: {
            $0.source == .download && ModelSetupIdentity.normalizeRepoId($0.repoId ?? $0.modelId) == target
        }) else { return nil }
        items[index].bind(to: entry)
        return items[index]
    }

    public mutating func removeDownload(repoId: String) -> ModelSetupRequest? {
        let target = ModelSetupIdentity.normalizeRepoId(repoId)
        guard let index = items.firstIndex(where: {
            $0.source == .download && ModelSetupIdentity.normalizeRepoId($0.repoId ?? $0.modelId) == target
        }) else { return nil }
        return items.remove(at: index)
    }

    @discardableResult
    public mutating func remove(id: String) -> ModelSetupRequest? {
        let key = ModelSetupIdentity.identityKey(modelId: id)
        guard let index = items.firstIndex(where: {
            $0.id == id || $0.modelId == id || $0.dedupKey == key
        }) else { return nil }
        return items.remove(at: index)
    }

    public mutating func removeAll() {
        items.removeAll()
    }
}

// MARK: - Precise identities for downloads and local entries

public enum ModelSetupIdentity {
    public static func normalizeRepoId(_ value: String) -> String {
        value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    public static func normalizeModelId(_ value: String) -> String {
        normalizeRepoId(value)
    }

    public static func identityKey(modelId: String) -> String {
        normalizeModelId(modelId)
    }

    public static func normalizePath(_ path: String) -> String {
        let expanded = (path as NSString).expandingTildeInPath
        return URL(fileURLWithPath: expanded).standardizedFileURL.path
    }

    /// Standardizes a path and resolves any symlinks in the path or its existing ancestors.
    public static func resolvedPath(_ path: String) -> String {
        let expanded = (path as NSString).expandingTildeInPath
        return URL(fileURLWithPath: expanded).resolvingSymlinksInPath().standardizedFileURL.path
    }

    public static func isFilesystemPath(_ value: String) -> Bool {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.hasPrefix("/") || trimmed.hasPrefix("~")
    }

    /// True only for the selected folder itself or a real descendant. Sibling prefixes do not match.
    public static func isExactFolderOrDescendant(path: String, folder: String) -> Bool {
        let candidate = resolvedPath(path)
        let root = resolvedPath(folder)
        if candidate == root { return true }
        let prefix = root == "/" ? "/" : root + "/"
        return candidate.hasPrefix(prefix)
    }

    /// Newly discovered library entries that belong to the exact selected folder or its descendants.
    /// Existing entries, entries outside the folder, sibling-prefix paths and entries without a path are excluded.
    public static func newImportTargets(
        models: [LocalModelEntry],
        previousIds: Set<String>,
        folder: String
    ) -> [LocalModelEntry] {
        let priorKeys = Set(previousIds.map { identityKey(modelId: $0) })
        var seenKeys = Set<String>()
        return models.filter { entry in
            let key = identityKey(modelId: entry.id)
            guard !priorKeys.contains(key), seenKeys.insert(key).inserted else { return false }
            guard let path = entry.path, isFilesystemPath(path) else { return false }
            return isExactFolderOrDescendant(path: path, folder: folder)
        }
    }

    /// Exact repo-ID match against a discovered model entry. Never uses substring matching.
    public static func libraryEntry(forRepoId repoId: String, models: [LocalModelEntry]) -> LocalModelEntry? {
        let target = normalizeRepoId(repoId)
        guard !target.isEmpty else { return nil }
        return models.first { normalizeRepoId($0.id) == target }
    }

    public static func isRepoInLibrary(_ repoId: String, models: [LocalModelEntry]) -> Bool {
        libraryEntry(forRepoId: repoId, models: models) != nil
    }

    public static func matchesDownload(_ job: HFDownloadJob, entry: LocalModelEntry) -> Bool {
        matchDownload(job, models: [entry]) != nil
    }

    /// Resolve a finished download to exactly one discovered local entry.
    /// Repo identity or an exact destination path is preferred. If several candidates live
    /// below the same download destination and none is exact, fail closed instead of guessing.
    public static func matchDownload(_ job: HFDownloadJob, models: [LocalModelEntry]) -> LocalModelEntry? {
        if let exact = libraryEntry(forRepoId: job.repoId, models: models) {
            return exact
        }
        guard isFilesystemPath(job.destDir) else { return nil }
        let dest = normalizePath(job.destDir)
        let boundary = dest.hasSuffix("/") ? dest : dest + "/"
        let pathMatches = models.compactMap { entry -> (LocalModelEntry, String)? in
            guard let rawPath = entry.path, isFilesystemPath(rawPath) else { return nil }
            let candidate = normalizePath(rawPath)
            guard candidate == dest || candidate.hasPrefix(boundary) else { return nil }
            return (entry, candidate)
        }
        if let exactPath = pathMatches.first(where: { $0.1 == dest }) {
            return exactPath.0
        }
        // Multiple nested models under one destination are ambiguous unless one matched exactly.
        guard pathMatches.count == 1 else { return nil }
        return pathMatches.first?.0
    }

    public static func resolveEntry(for request: ModelSetupRequest, models: [LocalModelEntry]) -> LocalModelEntry? {
        if let path = request.path, isFilesystemPath(path) {
            let target = normalizePath(path)
            if let exactPath = models.first(where: { entry in
                guard let entryPath = entry.path else { return false }
                return normalizePath(entryPath) == target
            }) {
                return exactPath
            }
        }
        let targetId = normalizeModelId(request.modelId)
        if let exactId = models.first(where: { normalizeModelId($0.id) == targetId }) {
            return exactId
        }
        if let repoId = request.repoId {
            if let exactRepo = libraryEntry(forRepoId: repoId, models: models) {
                return exactRepo
            }
            if let path = request.path, isFilesystemPath(path) {
                let synthetic = HFDownloadJob(
                    jobId: "resolve",
                    repoId: repoId,
                    status: "completed",
                    startedAt: "",
                    finishedAt: nil,
                    exitCode: 0,
                    destDir: path,
                    logTail: "",
                    progressPercent: nil,
                    downloadedLabel: nil,
                    etaLabel: nil,
                    elapsedSeconds: nil,
                    keepAwake: nil
                )
                return matchDownload(synthetic, models: models)
            }
        }
        return nil
    }
}

// MARK: - Hugging Face download intent and labels

/// Stores the auto-optimize decision captured when each download job started.
/// Global toggle changes after start can never change an already-started job's intent.
public struct HFDownloadIntentStore: Equatable, Sendable {
    private var intentByJobId: [String: Bool] = [:]

    public init() {}

    /// Captures intent once per job id. Re-registering an existing job id keeps its original intent.
    public mutating func record(jobId: String, autoOptimize: Bool) {
        let key = jobId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, intentByJobId[key] == nil else { return }
        intentByJobId[key] = autoOptimize
    }

    public func autoOptimize(for jobId: String) -> Bool {
        intentByJobId[jobId.trimmingCharacters(in: .whitespacesAndNewlines)] ?? false
    }

    /// Consumes the snapshot for a terminal job. Missing snapshots default to download-only.
    @discardableResult
    public mutating func consume(jobId: String) -> Bool {
        intentByJobId.removeValue(forKey: jobId.trimmingCharacters(in: .whitespacesAndNewlines)) ?? false
    }

    public var count: Int { intentByJobId.count }
}

public enum HFDownloadStatusPolicy {
    /// Terminal statuses that must be handled immediately when returned by the start endpoint.
    public static func isTerminal(_ status: String) -> Bool {
        switch status.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "completed", "failed", "cancelled": return true
        default: return false
        }
    }
}

public enum HFDownloadActionLabel {
    public static func title(isDownloading: Bool, alreadyLocal: Bool, autoOptimize: Bool) -> String {
        if isDownloading { return "Downloading" }
        if alreadyLocal { return "Redownload" }
        return autoOptimize ? "Download & Optimize" : "Download Only"
    }
}

// MARK: - Force policy

public enum ModelSetupForcePolicy {
    /// Force is valid only when this exact model has its own blocked preflight/onboard result.
    public static func canForce(
        modelId: String,
        lastPreflightByModelId: [String: PreflightReport],
        lastOnboardByModelId: [String: OnboardSyncResponse]
    ) -> Bool {
        let key = ModelSetupIdentity.normalizeModelId(modelId)
        let preflightBlocked = lastPreflightByModelId
            .first { ModelSetupIdentity.normalizeModelId($0.key) == key }?
            .value.status == "block"
        let onboardBlocked = lastOnboardByModelId
            .first { ModelSetupIdentity.normalizeModelId($0.key) == key }?
            .value.blockedByPreflight == true
        return preflightBlocked || onboardBlocked
    }

    public static func canForce(modelId: String, preflight: PreflightReport?, onboardResult: OnboardSyncResponse?) -> Bool {
        // OnboardSyncResponse carries no model identity. Without a per-model map key,
        // it cannot prove it belongs to `modelId`, so only a keyed blocked onboard
        // result (via the map overload) may authorize force.
        _ = onboardResult
        guard let preflight else { return false }
        return canForce(
            modelId: modelId,
            lastPreflightByModelId: [modelId: preflight],
            lastOnboardByModelId: [:]
        )
    }
}

// MARK: - Busy errors and runtime availability

public enum ModelSetupBusyClassifier {
    public static func isBusy(statusCode: Int?, message: String) -> Bool {
        if statusCode == 409 { return true }
        let lower = message.lowercased()
        let busyMarkers = [
            "another model activation is already in progress",
            "activation is already in progress",
            "model_switch_busy",
            "engine is busy",
            "engine busy",
            "http 409",
            "retry_after",
            "local_busy",
        ]
        return busyMarkers.contains { lower.contains($0) }
    }

    /// Handles an error payload returned inside a decoded response (for example 422
    /// with `ok: false` and a busy detail) instead of only catching a thrown HTTP 409.
    public static func isBusyReturnedFailure(ok: Bool, detail: String?) -> Bool {
        guard !ok, let detail, !detail.isEmpty else { return false }
        return isBusy(statusCode: nil, message: detail)
    }

    public static func isBusy(_ error: Error) -> Bool {
        if let api = error as? HarnessAPIClient.APIError {
            switch api {
            case .serverError(let code, let message):
                return isBusy(statusCode: code, message: message)
            case .decodingFailed(let message), .nonLoopbackRefused(let message), .invalidURL(let message):
                return isBusy(statusCode: nil, message: message)
            }
        }
        return isBusy(statusCode: nil, message: error.localizedDescription)
    }
}

public enum EngineAvailability: String, Equatable, Sendable {
    case idle
    case busy
    case unknown
}

public enum RuntimeAvailability {
    /// Conservative check: anything we cannot prove idle is treated as busy/unknown so queue work is preserved.
    public static func evaluate(_ snapshot: HardwareRuntimeSnapshot?) -> EngineAvailability {
        guard let snapshot else { return .unknown }
        guard snapshot.ojasrunOnline else { return .unknown }
        guard let runtime = snapshot.runtime else { return .unknown }
        let state = (runtime.state ?? "").lowercased()
        switch state {
        case "stopped", "error":
            return .idle
        case "starting", "stopping":
            return .busy
        case "running_managed", "running_external":
            guard let active = runtime.activeRequests else { return .unknown }
            return active > 0 ? .busy : .idle
        default:
            return .unknown
        }
    }
}

// MARK: - Harness synchronization reporting

public struct ModelSetupSyncSummary: Equatable, Sendable {
    public let syncedCount: Int
    public let failedCount: Int
    public let skippedCount: Int
    public let totalCount: Int
    public let reportError: String?
    public let wasReported: Bool
    public let reportOK: Bool

    public init(report: HarnessSyncReport?) {
        guard let report else {
            self.syncedCount = 0
            self.failedCount = 0
            self.skippedCount = 0
            self.totalCount = 0
            self.reportError = nil
            self.wasReported = false
            self.reportOK = false
            return
        }
        self.reportOK = report.ok
        let results = report.results ?? []
        self.syncedCount = results.filter { $0.ok && !$0.skipped }.count
        self.failedCount = results.filter { !$0.ok && !$0.skipped }.count
        self.skippedCount = results.filter { $0.skipped }.count
        self.totalCount = results.count
        self.reportError = report.error
        self.wasReported = true
    }

    public var didSyncAny: Bool { syncedCount > 0 }
    public var allSkipped: Bool { totalCount > 0 && skippedCount == totalCount }
    public var needsAttention: Bool {
        guard wasReported else { return true }
        if !reportOK { return true }
        if failedCount > 0 { return true }
        if !didSyncAny { return true }
        if skippedCount > 0 { return true }
        if let reportError, !reportError.isEmpty { return true }
        return false
    }
    public var isFullSuccess: Bool {
        wasReported && reportOK && didSyncAny && failedCount == 0 && skippedCount == 0 && (reportError?.isEmpty ?? true)
    }

    public var detailText: String {
        guard wasReported else { return "Harness synchronization was not reported." }
        if let reportError, !reportError.isEmpty, !didSyncAny {
            return reportError
        }
        if totalCount == 0 {
            if let reportError, !reportError.isEmpty { return reportError }
            return "No harness synchronization results were returned."
        }
        if allSkipped { return "All \(skippedCount) harness(es) were skipped; nothing was synced." }
        if syncedCount == 0 && failedCount > 0 {
            return "\(failedCount) harness(es) failed to sync\(skippedCount > 0 ? "; \(skippedCount) skipped" : "")."
        }
        if syncedCount == 0 {
            return "No connected harnesses were synced (\(skippedCount) skipped)."
        }
        var parts = ["Synced \(syncedCount) harness(es)"]
        if skippedCount > 0 { parts.append("\(skippedCount) skipped") }
        if failedCount > 0 { parts.append("\(failedCount) failed") }
        return parts.joined(separator: "; ") + "."
    }

    public var badgeLabel: String {
        guard wasReported else { return "Engine OK · Sync Unknown" }
        if failedCount > 0 && syncedCount == 0 { return "Engine OK · Sync Failed" }
        if failedCount > 0 { return "Engine OK · Sync Issues" }
        if syncedCount == 0 && skippedCount > 0 { return "Engine OK · No Harnesses Synced" }
        if syncedCount == 0 { return "Engine OK · Sync Unknown" }
        if skippedCount > 0 { return "Engine OK · Some Skipped" }
        return "Activated & Synced"
    }

    public var badgeTone: String {
        if isFullSuccess { return "verified" }
        if failedCount > 0 { return "danger" }
        if !reportOK || skippedCount > 0 || !didSyncAny { return "warning" }
        return "verified"
    }

    public var toastMessage: String {
        guard wasReported else { return "Harness sync did not report any results." }
        if let reportError, !reportError.isEmpty, !didSyncAny {
            return "Harness sync failed."
        }
        if totalCount == 0 {
            return "Harness sync completed without syncing any harnesses."
        }
        if allSkipped {
            return "No connected harnesses were synced (\(skippedCount) skipped)."
        }
        if syncedCount == 0 && failedCount > 0 {
            return "Harness sync failed for \(failedCount) harness(es)\(skippedCount > 0 ? " (\(skippedCount) skipped)" : "")."
        }
        if syncedCount == 0 {
            return "No connected harnesses were synced (\(skippedCount) skipped)."
        }
        if failedCount > 0 || skippedCount > 0 {
            var parts = ["Synced \(syncedCount) harness(es)"]
            if failedCount > 0 { parts.append("\(failedCount) failed") }
            if skippedCount > 0 { parts.append("\(skippedCount) skipped") }
            return parts.joined(separator: "; ") + "."
        }
        return "Synced \(syncedCount) harness(es)."
    }

    public var toastIsError: Bool {
        guard wasReported else { return true }
        if let reportError, !reportError.isEmpty, !didSyncAny { return true }
        if failedCount > 0 { return true }
        if !didSyncAny { return true }
        if totalCount == 0 && syncedCount == 0 { return true }
        return false
    }

    public func onboardingToast(modelName: String) -> (message: String, detail: String?, isError: Bool) {
        guard wasReported else {
            return ("\(modelName) is running & verified, but harness sync was not reported.", nil, true)
        }
        if failedCount > 0 {
            return ("\(modelName) is running & verified. \(failedCount) harness(es) need attention.", detailText, true)
        }
        if syncedCount == 0 && skippedCount > 0 {
            return ("\(modelName) is running & verified. No connected harnesses were synced (\(skippedCount) skipped).", nil, true)
        }
        if syncedCount == 0 {
            return ("\(modelName) is running & verified, but no harnesses were synced.", reportError, true)
        }
        if skippedCount > 0 {
            return ("\(modelName) is running & verified. Synced \(syncedCount); \(skippedCount) skipped.", nil, true)
        }
        return ("\(modelName) optimized, verified & synced to harnesses.", nil, false)
    }
}

// MARK: - Setup progress

public enum ModelSetupStageKind: String, CaseIterable, Codable, Sendable {
    case modelFiles
    case memoryCheck
    case optimizeVerify
    case harnessSync

    public var title: String {
        switch self {
        case .modelFiles: return "Model files ready"
        case .memoryCheck: return "Memory check"
        case .optimizeVerify: return "Optimize, load & verify"
        case .harnessSync: return "Add to connected harnesses"
        }
    }
}

public enum ModelSetupStageState: String, Codable, Equatable, Sendable {
    case pending
    case inProgress
    case completed
    case failed
    case blocked
    case skipped
}

public struct ModelSetupStage: Identifiable, Equatable, Sendable {
    public let kind: ModelSetupStageKind
    public var state: ModelSetupStageState
    public var detail: String?
    public var startedAt: Date?
    public var finishedAt: Date?

    public var id: String { kind.rawValue }

    public var title: String {
        if kind == .modelFiles, let detail, !detail.isEmpty {
            return detail
        }
        return kind.title
    }

    public init(kind: ModelSetupStageKind, state: ModelSetupStageState, detail: String? = nil, startedAt: Date? = nil, finishedAt: Date? = nil) {
        self.kind = kind
        self.state = state
        self.detail = detail
        self.startedAt = startedAt
        self.finishedAt = finishedAt
    }
}

public enum ModelSetupProgressState: String, Codable, Equatable, Sendable {
    case queued
    case running
    case ready
    case needsAttention
    case blocked
    case failed
    case cancelled

    public var isActive: Bool { self == .queued || self == .running }
    public var isTerminalProblem: Bool { self == .needsAttention || self == .blocked || self == .failed }
}

public struct ModelSetupProgress: Identifiable, Equatable, Sendable {
    public var modelId: String
    public var modelName: String
    public let source: ModelSetupSource
    public var stages: [ModelSetupStage]
    public var state: ModelSetupProgressState
    public var statusDetail: String?
    public var errorMessage: String?
    public var logTail: String?
    public var createdAt: Date
    public var updatedAt: Date
    public var startedAt: Date?
    public var finishedAt: Date?
    public var canCancel: Bool

    public var id: String { modelId }
    public var title: String { "Setting up \(modelName)" }

    public var currentStage: ModelSetupStage? {
        stages.first { $0.state == .inProgress }
            ?? stages.first { $0.state == .blocked || $0.state == .failed }
            ?? stages.first { $0.state == .pending }
    }

    public var summaryText: String {
        switch state {
        case .queued:
            if let statusDetail, !statusDetail.isEmpty { return statusDetail }
            return "Queued — waiting for engine availability"
        case .running:
            if let current = currentStage { return current.title + "…" }
            return "Running setup…"
        case .ready:
            return "Ready to use"
        case .needsAttention:
            return statusDetail ?? "Setup completed; attention needed"
        case .blocked:
            return "Blocked by memory check"
        case .failed:
            return "Setup failed"
        case .cancelled:
            return "Setup cancelled"
        }
    }

    public var progressText: String? {
        switch state {
        case .queued, .running:
            return "\(title) — \(summaryText)"
        default:
            return nil
        }
    }

    public func stage(_ kind: ModelSetupStageKind) -> ModelSetupStage? {
        stages.first { $0.kind == kind }
    }

    public static func initial(
        request: ModelSetupRequest,
        modelId: String? = nil,
        modelName: String? = nil,
        filesReady: Bool = true,
        now: Date = Date()
    ) -> ModelSetupProgress {
        let stages: [ModelSetupStage] = [
            ModelSetupStage(
                kind: .modelFiles,
                state: filesReady ? .completed : .pending,
                detail: filesReady ? request.source.filesReadyDetail : nil,
                finishedAt: filesReady ? now : nil
            ),
            ModelSetupStage(kind: .memoryCheck, state: .pending),
            ModelSetupStage(kind: .optimizeVerify, state: .pending),
            ModelSetupStage(kind: .harnessSync, state: .pending),
        ]
        return ModelSetupProgress(
            modelId: modelId ?? request.modelId,
            modelName: modelName ?? request.modelName,
            source: request.source,
            stages: stages,
            state: .queued,
            statusDetail: nil,
            errorMessage: nil,
            logTail: nil,
            createdAt: now,
            updatedAt: now,
            startedAt: nil,
            finishedAt: nil,
            canCancel: true
        )
    }

    /// Reuses successful earlier stages while resetting only the failed/current stage and
    /// everything after it. Useful error output (log tail) is retained until the new attempt
    /// produces its own result, while stale error text is cleared so it cannot be mistaken
    /// for the retry's outcome.
    public static func retry(
        from existing: ModelSetupProgress,
        request: ModelSetupRequest,
        now: Date = Date()
    ) -> ModelSetupProgress {
        let orderedKinds = ModelSetupStageKind.allCases
        let failedKind = orderedKinds.first { kind in
            guard let stage = existing.stage(kind) else { return false }
            return stage.state == .failed || stage.state == .blocked
        }
        let fallbackKind = orderedKinds.first { kind in
            guard let stage = existing.stage(kind) else { return false }
            return stage.state != .completed
        } ?? .memoryCheck
        let resetFrom = failedKind ?? fallbackKind
        let resetIndex = orderedKinds.firstIndex(of: resetFrom) ?? 1

        var stages: [ModelSetupStage] = []
        for (index, kind) in orderedKinds.enumerated() {
            if index < resetIndex, let old = existing.stage(kind), old.state == .completed {
                stages.append(old)
            } else if kind == .modelFiles {
                let old = existing.stage(.modelFiles)
                let detail = old?.detail ?? request.source.filesReadyDetail
                stages.append(ModelSetupStage(kind: .modelFiles, state: .completed, detail: detail, finishedAt: old?.finishedAt ?? now))
            } else {
                stages.append(ModelSetupStage(kind: kind, state: .pending))
            }
        }
        return ModelSetupProgress(
            modelId: existing.modelId,
            modelName: existing.modelName,
            source: existing.source,
            stages: stages,
            state: .queued,
            statusDetail: "Retrying from \(resetFrom.title)",
            errorMessage: nil,
            logTail: existing.logTail,
            createdAt: existing.createdAt,
            updatedAt: now,
            startedAt: nil,
            finishedAt: nil,
            canCancel: true
        )
    }

    public mutating func setStage(
        _ kind: ModelSetupStageKind,
        state: ModelSetupStageState,
        detail: String? = nil,
        timestamp: Date = Date()
    ) {
        guard let index = stages.firstIndex(where: { $0.kind == kind }) else { return }
        stages[index].state = state
        if let detail { stages[index].detail = detail } else if state == .pending || state == .inProgress { stages[index].detail = nil }
        if state == .inProgress {
            stages[index].startedAt = timestamp
            stages[index].finishedAt = nil
        } else if state == .pending {
            stages[index].startedAt = nil
            stages[index].finishedAt = nil
        } else {
            if stages[index].startedAt == nil { stages[index].startedAt = timestamp }
            stages[index].finishedAt = timestamp
        }
        updatedAt = timestamp
        canCancel = self.state == .queued || (self.state == .running && (stage(.memoryCheck)?.state == .inProgress || stage(.modelFiles)?.state == .inProgress))
    }

    public mutating func markQueued(detail: String?, timestamp: Date = Date()) {
        state = .queued
        statusDetail = detail
        canCancel = true
        updatedAt = timestamp
        if let idx = stages.firstIndex(where: { $0.kind == .memoryCheck }), stages[idx].state == .inProgress {
            stages[idx].state = .pending
            stages[idx].detail = nil
        }
        if let idx = stages.firstIndex(where: { $0.kind == .optimizeVerify }), stages[idx].state == .inProgress {
            stages[idx].state = .pending
            stages[idx].detail = nil
        }
    }

    public mutating func markRunning(timestamp: Date = Date()) {
        state = .running
        statusDetail = nil
        errorMessage = nil
        startedAt = startedAt ?? timestamp
        finishedAt = nil
        canCancel = false
        updatedAt = timestamp
    }
}

// MARK: - Progress transitions driven by real engine reports

extension ModelSetupProgress {
    /// Rebinds a queued download placeholder to the exact discovered model entry.
    public mutating func rebind(modelId: String, modelName: String) {
        let cleanedId = modelId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanedId.isEmpty else { return }
        self.modelId = cleanedId
        let cleanedName = modelName.trimmingCharacters(in: .whitespacesAndNewlines)
        if !cleanedName.isEmpty { self.modelName = cleanedName }
    }

    public static func preflightBlockReason(_ report: PreflightReport) -> String {
        if let port = report.portConflict, !port.isEmpty {
            return "Port conflict: \(port)"
        }
        if let warnings = report.warnings, !warnings.isEmpty {
            return warnings.joined(separator: " ")
        }
        if let needed = report.neededGb, let available = report.estimatedAvailableGb {
            return String(format: "Needs %.1f GB but only %.1f GB is estimated available.", needed, available)
        }
        return "Memory preflight blocked activation."
    }

    public mutating func beginPreflight(timestamp: Date = Date()) {
        if state != .running { markRunning(timestamp: timestamp) }
        setStage(.memoryCheck, state: .inProgress, detail: nil, timestamp: timestamp)
        canCancel = true
        updatedAt = timestamp
    }

    /// Applies a real preflight report. Returns true when the model is blocked.
    @discardableResult
    public mutating func applyPreflightReport(_ report: PreflightReport, timestamp: Date = Date()) -> Bool {
        if report.status == "block" {
            let reason = Self.preflightBlockReason(report)
            setStage(.memoryCheck, state: .failed, detail: "Blocked — \(reason)", timestamp: timestamp)
            setStage(.optimizeVerify, state: .pending, detail: nil, timestamp: timestamp)
            setStage(.harnessSync, state: .pending, detail: nil, timestamp: timestamp)
            state = .blocked
            statusDetail = "Blocked by memory check"
            errorMessage = reason
            finishedAt = timestamp
            canCancel = false
            updatedAt = timestamp
            return true
        }
        let detail = report.status == "warn" ? "Passed with warnings" : "Memory check passed"
        setStage(.memoryCheck, state: .completed, detail: detail, timestamp: timestamp)
        updatedAt = timestamp
        return false
    }

    public mutating func beginOptimizeVerify(timestamp: Date = Date()) {
        if state != .running { markRunning(timestamp: timestamp) }
        setStage(.optimizeVerify, state: .inProgress, detail: "Optimizing, loading & verifying…", timestamp: timestamp)
        canCancel = false
        updatedAt = timestamp
    }

    /// Applies the real onboard/verify response and its harness sync report.
    public mutating func applyOnboardResult(_ response: OnboardSyncResponse, timestamp: Date = Date()) {
        let engineOk = response.engineActivated == true || (response.engineActivated == nil && response.ok)
        if let tail = response.logTail, !tail.isEmpty {
            logTail = tail
        }
        if !engineOk {
            setStage(.harnessSync, state: .skipped, detail: "Not attempted because engine activation failed", timestamp: timestamp)
            if response.blockedByPreflight == true {
                let reason = response.error ?? response.preflight.map { Self.preflightBlockReason($0) } ?? "Memory preflight blocked activation."
                setStage(.optimizeVerify, state: .blocked, detail: "Blocked by preflight", timestamp: timestamp)
                state = .blocked
                statusDetail = "Blocked by memory check"
                errorMessage = reason
            } else {
                let reason = response.error ?? (response.recoveryState.map { "Engine not activated (\($0))" } ?? "Activation failed.")
                setStage(.optimizeVerify, state: .failed, detail: reason, timestamp: timestamp)
                state = .failed
                statusDetail = "Setup failed"
                errorMessage = reason
            }
            finishedAt = timestamp
            canCancel = false
            updatedAt = timestamp
            return
        }

        let capSummary = ModelCapabilitySummary(capabilities: response.capabilities)
        let verifyDetail = capSummary.verifiedSummaryText ?? "Loaded & verified"
        setStage(.optimizeVerify, state: .completed, detail: verifyDetail, timestamp: timestamp)

        let summary = ModelSetupSyncSummary(report: response.harnessSync)
        applySyncSummary(summary, timestamp: timestamp)
    }

    /// Applies a harness sync report (also used by Retry Sync for a single model).
    public mutating func applySyncSummary(_ summary: ModelSetupSyncSummary, timestamp: Date = Date()) {
        if summary.isFullSuccess {
            setStage(.harnessSync, state: .completed, detail: "Added to \(summary.syncedCount) harness(es)", timestamp: timestamp)
            state = .ready
            statusDetail = "Ready to use"
            errorMessage = nil
            finishedAt = timestamp
        } else {
            let stageState: ModelSetupStageState = summary.failedCount > 0 ? .failed : .skipped
            setStage(.harnessSync, state: stageState, detail: summary.detailText, timestamp: timestamp)
            state = .needsAttention
            statusDetail = summary.detailText
            errorMessage = summary.reportError ?? summary.detailText
            finishedAt = timestamp
        }
        canCancel = false
        updatedAt = timestamp
    }

    public mutating func markCancelled(reason: String? = nil, timestamp: Date = Date()) {
        for index in stages.indices where stages[index].state == .inProgress || stages[index].state == .pending {
            if stages[index].state == .inProgress {
                stages[index].state = .skipped
                stages[index].detail = "Cancelled"
                stages[index].finishedAt = timestamp
            }
        }
        state = .cancelled
        statusDetail = reason ?? "Setup cancelled"
        errorMessage = nil
        finishedAt = timestamp
        canCancel = false
        updatedAt = timestamp
    }

    public mutating func markFailed(error: String, stage: ModelSetupStageKind? = nil, timestamp: Date = Date()) {
        if let stage {
            setStage(stage, state: .failed, detail: error, timestamp: timestamp)
        }
        state = .failed
        statusDetail = "Setup failed"
        errorMessage = error
        finishedAt = timestamp
        canCancel = false
        updatedAt = timestamp
    }
}
