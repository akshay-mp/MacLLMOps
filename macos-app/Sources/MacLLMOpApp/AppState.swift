import AppKit
import Foundation
import MacLLMOpCore
import SwiftUI

enum NavSection: String, CaseIterable, Identifiable {
    case dashboard = "Dashboard"
    case models = "Models"
    case optimize = "Optimize"
    case harnesses = "Harnesses"
    case runs = "Runs"
    case security = "Security"

    var id: String { rawValue }

    var symbol: String {
        switch self {
        case .dashboard: "chart.bar.xaxis"
        case .models: "square.stack.3d.up"
        case .optimize: "wand.and.stars"
        case .harnesses: "cable.connector"
        case .runs: "checklist"
        case .security: "lock.shield"
        }
    }

    var shortcutKey: KeyEquivalent {
        switch self {
        case .dashboard: "1"
        case .models: "2"
        case .optimize: "3"
        case .harnesses: "4"
        case .runs: "5"
        case .security: "6"
        }
    }
}

enum DashboardMode: String, CaseIterable, Identifiable {
    case usage = "Usage & Savings"
    case beforeAfter = "Before vs. After"
    var id: String { rawValue }
}

enum ModelsSubtab: String, CaseIterable, Identifiable {
    case local = "local"
    case huggingface = "hf"
    var id: String { rawValue }
}

struct AppActivityEvent: Identifiable, Equatable {
    let id = UUID()
    let timestamp: Date
    let message: String
    let detail: String?
    let isError: Bool
}

@MainActor
@Observable
final class AppState {
    static let onboardingKey = "MacLLMOpHasCompletedOnboardingDashboard"
    private static let lastProjectKey = "MacLLMOpLastProjectPath"
    private static let dismissedGettingStartedKey = "MacLLMOpDismissedGettingStarted"
    private static let autoRaiseWiredLimitKey = "MacLLMOpAutoRaiseWiredLimitOnLoad"
    private static let keepAwakeDownloadsKey = "MacLLMOpKeepAwakeDuringDownloads"

    var selectedSection: NavSection = .dashboard
    var dashboardMode: DashboardMode = .beforeAfter
    var modelsSubtab: ModelsSubtab = .local
    var selectedCostTierId = "claude_sonnet"
    private var hasSyncedInitialCostTier = false
    var includeTestTraces = false

    var isBootstrapping = false
    var bridgeConnected = false
    var bridgeAddress = "Starting..."
    var bridgePid: Int?
    var workspacePath = ""
    var stateDirPath = ""
    var sandboxExecAvailable = false
    var gpuLock = GPULockStatus(locked: nil, lockPath: "", status: "unknown", error: nil)

    // MacLLMOp state
    var dashboard: LLMOpDashboard?
    var localModels: [LocalModelEntry] = []
    var selectedModelEntryId: String?
    var servingModelIds: Set<String> = []
    var modelServeErrors: [String: String] = [:]
    var lastOnboardResult: OnboardSyncResponse?
    var lastPreflightByModelId: [String: PreflightReport] = [:]
    var autoOptimizeAfterDownload = true
    var pendingVerifyModelId: String?
    var isSyncingHarnesses = false
    // Model setup pipeline state (queue, progress, per-model results, library controls)
    var setupQueue = ModelSetupQueue()
    var activeSetupRequest: ModelSetupRequest?
    var setupProgressByModelId: [String: ModelSetupProgress] = [:]
    var setupResults = ModelSetupResultStore()
    var setupSyncSummaries: [String: ModelSetupSyncSummary] = [:]
    var setupSyncOnlyModelIds: Set<String> = []
    var hiddenModelIds: Set<String> = []
    var tuningModelId: String?
    var modelTestPrompt = "Reply with one short sentence confirming you are running locally."
    var modelTestResults: [String: ModelTestResult] = [:]
    var modelTestInFlightModelIds: Set<String> = []
    private var isDrainingSetupQueue = false
    private var cancelRequestedSetupModelIds: Set<String> = []
    var hfResults: [HFModelSearchResult] = []
    var hfSearchQuery = ""
    var hfCategory = "mlx"
    var hfSearching = false
    var hfOfflineError: String?
    var hfCliAvailable = true
    var hfDownloads: [HFDownloadJob] = []
    var hfDownloadIntents = HFDownloadIntentStore()
    private var handledTerminalDownloadJobIds: Set<String> = []
    var isOptimizing = false
    var lastOptimizeReceipt: OptimizationReceipt?
    var enabledTechniqueIds: Set<String> = []
    var runProbeOnOptimize = true
    var isApplyingWiredLimit = false
    var autoRaiseWiredLimitOnLoad: Bool = true {
        didSet {
            UserDefaults.standard.set(autoRaiseWiredLimitOnLoad, forKey: Self.autoRaiseWiredLimitKey)
        }
    }
    var keepAwakeDuringDownloads: Bool = true {
        didSet {
            UserDefaults.standard.set(keepAwakeDuringDownloads, forKey: Self.keepAwakeDownloadsKey)
        }
    }
    private var hasPromptedWiredLimitThisSession = false

    // Connectors & Harness state
    var connectors: [ConnectorItem] = []
    var selectedConnectorId: String? = "opencode"
    var busyConnectorIds: Set<String> = []
    var isConnectingAll = false
    var connectAllReport: ConnectAllResponse?
    var showConnectAllReport = false
    var showConnectAllConfirmation = false

    // Runs & Verification state
    var profiles: [ModelProfileItem] = []
    var runs: [RunSummary] = []
    var selectedRunId: String?
    var selectedRunDetail: RunDetail?
    var isLoadingRunDetail = false
    var pdfEvidence: [PdfEvidenceSummary] = []
    var capacityReport: CapacityReport?
    var securitySnapshot: SecurityAuditSnapshot?
    var jobs: [ActiveJob] = []

    // UI chrome
    var showQuickPalette = false
    var showNewGoalSheet = false
    var showActivityPopover = false
    var dismissedGettingStarted = false
    var activityLog: [AppActivityEvent] = []
    var unreadActivityCount = 0
    var toastMessage: String?
    var toastDetail: String?
    var toastIsError = false
    var bannerError: String?

    // New Goal draft state
    var goalText = ""
    var selectedProjectPath = ""
    var selectedModel = "qwen"
    var selectedBackend = "opencode"
    var guidanceNote = ""
    var coachingEnabled = true
    var isStartingRun = false

    private let bridgeManager = BridgeProcessManager()
    private var apiClient: HarnessAPIClient?
    private var pollTask: Task<Void, Never>?
    private var pollTick = 0
    private var hfSearchGeneration = 0
    private var toastDismissTask: Task<Void, Never>?

    init() {
        let completed = UserDefaults.standard.bool(forKey: Self.onboardingKey)
        dashboardMode = completed ? .usage : .beforeAfter
        dismissedGettingStarted = UserDefaults.standard.bool(forKey: Self.dismissedGettingStartedKey)
        if UserDefaults.standard.object(forKey: Self.autoRaiseWiredLimitKey) != nil {
            autoRaiseWiredLimitOnLoad = UserDefaults.standard.bool(forKey: Self.autoRaiseWiredLimitKey)
        }
        if UserDefaults.standard.object(forKey: Self.keepAwakeDownloadsKey) != nil {
            keepAwakeDuringDownloads = UserDefaults.standard.bool(forKey: Self.keepAwakeDownloadsKey)
        }
    }

    func dismissGettingStarted() {
        dismissedGettingStarted = true
        UserDefaults.standard.set(true, forKey: Self.dismissedGettingStartedKey)
    }

    func markActivityRead() {
        unreadActivityCount = 0
    }

    func clearActivityLog() {
        activityLog = []
        unreadActivityCount = 0
    }

    var connectedCount: Int { connectors.filter(\.connected).count }
    var detectedCount: Int { connectors.filter(\.detected).count }
    var activeRunsCount: Int { jobs.filter { $0.status == "running" || $0.status == "cancelling" }.count }
    var activeDownloadCount: Int { hfDownloads.filter { $0.status == "downloading" || $0.status == "cancelling" }.count }

    var activeEndpoint: ActiveEndpointInfo? {
        dashboard?.activeEndpoint ?? dashboard?.optimization.active
    }

    // MARK: - Model setup integration contract

    private func setupKey(_ modelId: String) -> String {
        ModelSetupIdentity.identityKey(modelId: modelId)
    }

    var isSetupBusy: Bool {
        activeSetupRequest != nil || isDrainingSetupQueue || !setupQueue.isEmpty
    }

    /// Shared guard for setup, optimization, configuration and harness mutations.
    var isRuntimeBusy: Bool {
        isSetupBusy || isOptimizing || isSyncingHarnesses || isConnectingAll || !busyConnectorIds.isEmpty || isApplyingWiredLimit
    }

    /// UI-facing conflict guard shared by ModelsView controls.
    var hasConflictingForUI: Bool { hasConflictingOperation }

    var setupProgressText: String? {
        if let active = activeSetupRequest, let text = setupProgress(for: active.modelId)?.progressText {
            return text
        }
        if let first = setupQueue.first, let text = setupProgress(for: first.modelId)?.progressText {
            return text
        }
        return setupProgressByModelId.values
            .filter { $0.state.isActive }
            .sorted { $0.updatedAt > $1.updatedAt }
            .compactMap(\.progressText)
            .first
    }

    var setupQueueCount: Int {
        setupQueue.count + (activeSetupRequest == nil ? 0 : 1)
    }

    func setupProgress(for modelId: String) -> ModelSetupProgress? {
        setupProgressByModelId[setupKey(modelId)]
    }

    func setupPreflight(for modelId: String) -> PreflightReport? {
        setupResults.preflight(for: modelId) ?? lastPreflightByModelId[modelId]
    }

    func setupOnboardResult(for modelId: String) -> OnboardSyncResponse? {
        setupResults.onboardResult(for: modelId)
    }

    func setupError(for modelId: String) -> String? {
        setupResults.error(for: modelId) ?? modelServeErrors[modelId]
    }

    func setupSyncSummary(for modelId: String) -> ModelSetupSyncSummary? {
        if let summary = setupSyncSummaries[setupKey(modelId)] { return summary }
        if let report = setupResults.onboardResult(for: modelId)?.harnessSync {
            return ModelSetupSyncSummary(report: report)
        }
        return nil
    }

    func canForceActivate(_ modelId: String) -> Bool {
        ModelSetupForcePolicy.canForce(
            modelId: modelId,
            lastPreflightByModelId: lastPreflightByModelId,
            lastOnboardByModelId: setupResults.onboardResults
        ) || setupResults.hasBlockedPreflight(for: modelId)
    }

    var visibleLocalModels: [LocalModelEntry] {
        localModels.filter { !hiddenModelIds.contains(setupKey($0.id)) }
    }

    var hiddenLocalModels: [LocalModelEntry] {
        localModels.filter { hiddenModelIds.contains(setupKey($0.id)) }
    }

    var storageSummary: ModelStorageSummary {
        ModelStorageSummary(models: localModels, hiddenIds: hiddenModelIds)
    }

    /// True when another conflicting setup/config operation is running. Read-only view actions
    /// and Test Model are deliberately not part of this conflict set.
    private var hasConflictingOperation: Bool {
        isSetupBusy || isOptimizing || isSyncingHarnesses || isConnectingAll || !busyConnectorIds.isEmpty || isApplyingWiredLimit
    }

    private func conflictMessage(_ action: String) -> String {
        "\(action) is unavailable while another setup, optimization, or configuration operation is running."
    }

    @discardableResult
    private func updateSetupProgress(_ modelId: String, _ body: (inout ModelSetupProgress) -> Void) -> ModelSetupProgress? {
        let key = setupKey(modelId)
        guard var progress = setupProgressByModelId[key] else { return nil }
        body(&progress)
        setupProgressByModelId[key] = progress
        return progress
    }

    private func clearSetupProgress(_ modelId: String) {
        setupProgressByModelId.removeValue(forKey: setupKey(modelId))
    }

    private func markSetupFailed(_ modelId: String, modelName: String, error: String, stage: ModelSetupStageKind?) {
        let key = setupKey(modelId)
        if setupProgressByModelId[key] != nil {
            updateSetupProgress(modelId) { $0.markFailed(error: error, stage: stage) }
        } else {
            var progress = ModelSetupProgress.initial(
                request: ModelSetupRequest(modelId: modelId, modelName: modelName, source: .activation)
            )
            progress.markRunning()
            progress.markFailed(error: error, stage: stage)
            setupProgressByModelId[key] = progress
        }
        setupResults.recordError(error, for: modelId)
        modelServeErrors[modelId] = error
        cancelRequestedSetupModelIds.remove(key)
        setupSyncOnlyModelIds.remove(key)
    }

    var activeLocalModel: LocalModelEntry? {
        let activeId = activeEndpoint?.modelId
        if let activeId, let match = localModels.first(where: { $0.id == activeId || $0.name == activeId }) {
            return match
        }
        return localModels.first
    }

    var selectedProfile: ModelProfileItem? {
        profiles.first { $0.id == selectedModel }
    }

    var selectedModelRuntimeReady: Bool {
        selectedProfile?.binaryPresent == true
    }

    var selectedModelMissingReason: String? {
        guard let profile = selectedProfile else { return "Model profile '\(selectedModel)' is unavailable." }
        return profile.binaryPresent == true ? nil : (profile.missingReason ?? "Runtime binary not found.")
    }

    var recommendedWiredLimitMB: Int? {
        MetalWiredLimitController.recommendedTargetMB(
            totalRamGb: dashboard?.hardwareRuntime.hardware.totalRamGb,
            recommendedMb: dashboard?.hardwareRuntime.hardware.wiredLimitRecommendedMb
        )
    }

    var needsWiredLimitBoost: Bool {
        dashboard?.hardwareRuntime.hardware.wiredLimitOk != true && recommendedWiredLimitMB != nil
    }

    @discardableResult
    func applyMetalWiredLimit(interactive: Bool = true) async -> Bool {
        guard !isApplyingWiredLimit, let target = recommendedWiredLimitMB else { return false }
        isApplyingWiredLimit = true
        defer { isApplyingWiredLimit = false }

        let result = await Task.detached(priority: .userInitiated) {
            MetalWiredLimitController.apply(targetMB: target)
        }.value

        switch result {
        case .applied(let observedMB):
            await refreshDashboard()
            await refreshLocalModels()
            showToast("Metal GPU wired limit raised to \(observedMB) MB.", isError: false)
            return true
        case .cancelled:
            hasPromptedWiredLimitThisSession = true
            if interactive {
                showToast("Metal wired limit unchanged (cancelled).", isError: false)
            }
            return false
        case .failed(let msg):
            showToast("Could not raise Metal wired limit.", detail: msg, isError: true)
            return false
        }
    }

    func markOnboardingCompleteAndShowUsage() {
        UserDefaults.standard.set(true, forKey: Self.onboardingKey)
        dashboardMode = .usage
    }

    func applyRecommendedTechniques() {
        if let techniques = dashboard?.optimization.techniques, !techniques.isEmpty {
            enabledTechniqueIds = Set(techniques.filter { $0.status == "active" || $0.status == "ready" }.map(\.id))
        } else {
            enabledTechniqueIds = ["metal_wired_limit", "priority_lanes", "helper_offload", "auto_kvzip", "rw_concurrency"]
        }
    }

    func dismissModelSetupResult(for modelId: String) {
        let key = setupKey(modelId)
        guard activeSetupRequest.map({ setupKey($0.modelId) }) != key else { return }
        setupResults.clear(modelId: modelId)
        setupSyncSummaries.removeValue(forKey: key)
        modelServeErrors.removeValue(forKey: modelId)
        lastPreflightByModelId.removeValue(forKey: modelId)
        if let progress = setupProgressByModelId[key], !progress.state.isActive {
            setupProgressByModelId.removeValue(forKey: key)
            setupSyncOnlyModelIds.remove(key)
        }
    }

    // MARK: - Non-destructive storage management

    func hideModelFromLibrary(_ entry: LocalModelEntry) {
        hiddenModelIds.insert(setupKey(entry.id))
        showToast("Hidden \(entry.name) from the library. Files were not changed.", isError: false)
    }

    func revealModelInLibrary(_ entry: LocalModelEntry) {
        hiddenModelIds.remove(setupKey(entry.id))
        showToast("Revealed \(entry.name) in the library.", isError: false)
    }

    func revealAllHiddenModels() {
        hiddenModelIds.removeAll()
    }

    // MARK: - Built-in Test Model (local active model only)

    @discardableResult
    func runModelTest(prompt: String? = nil) async -> ModelTestResult {
        let trimmedPrompt = (prompt ?? modelTestPrompt).trimmingCharacters(in: .whitespacesAndNewlines)
        let effectivePrompt = trimmedPrompt.isEmpty ? "Reply with one short sentence confirming you are running locally." : trimmedPrompt
        guard let endpoint = activeEndpoint else {
            return ModelTestResult(ok: false, prompt: effectivePrompt, modelId: "", error: "No active model is available. Activate a local model first.")
        }
        let key = setupKey(endpoint.modelId)
        if modelTestInFlightModelIds.contains(key) {
            return ModelTestResult(ok: false, prompt: effectivePrompt, modelId: endpoint.modelId, error: "A Test Model request is already running for this model.")
        }
        // Require both a local loopback endpoint and a discovered local entry that the engine reports running.
        if let reason = ModelTestEndpointGuard.rejectionReason(for: endpoint) {
            return ModelTestResult(ok: false, prompt: effectivePrompt, modelId: endpoint.modelId, error: reason)
        }
        guard let local = localModels.first(where: { setupKey($0.id) == key }) else {
            return ModelTestResult(ok: false, prompt: effectivePrompt, modelId: endpoint.modelId, error: "The active endpoint does not match a local model in this library; cloud endpoints are never tested.")
        }
        let localRunning = local.runtimeState == "running" || local.live
        guard localRunning else {
            return ModelTestResult(ok: false, prompt: effectivePrompt, modelId: endpoint.modelId, error: "The active local model is not reported as running by the engine.")
        }
        let cloudSourceMarkers = ["cloud", "anthropic", "openai", "gemini", "google", "openrouter", "groq", "together", "fireworks", "deepseek", "mistral", "xai"]
        let localSource = local.source.lowercased()
        if cloudSourceMarkers.contains(where: { localSource.contains($0) }) {
            return ModelTestResult(ok: false, prompt: effectivePrompt, modelId: endpoint.modelId, error: "Cloud-hosted models are not eligible for local Test Model.")
        }
        modelTestInFlightModelIds.insert(key)
        defer { modelTestInFlightModelIds.remove(key) }
        let result = await ModelTestRunner.run(endpoint: endpoint, prompt: effectivePrompt)
        // Discard a late result if the active model changed while the request was in flight.
        guard let current = activeEndpoint, setupKey(current.modelId) == key else {
            return ModelTestResult(ok: false, prompt: effectivePrompt, modelId: endpoint.modelId, error: "Active model changed before the test completed; result was discarded.")
        }
        modelTestResults[key] = result
        if result.ok {
            let detail = result.latencyMs.map { MetricFormatting.latencyMs($0) }
            showToast("Test Model passed for \(endpoint.modelId).", detail: detail, isError: false)
        } else {
            showToast("Test Model failed for \(endpoint.modelId).", detail: result.error, isError: true)
        }
        return result
    }

    func modelTestResult(for modelId: String) -> ModelTestResult? {
        modelTestResults[setupKey(modelId)]
    }

    func isModelTestInFlight(_ modelId: String) -> Bool {
        modelTestInFlightModelIds.contains(setupKey(modelId))
    }

    func startBridgeAndLoad() async {
        guard !isBootstrapping else { return }
        isBootstrapping = true
        bannerError = nil
        defer { isBootstrapping = false }

        do {
            let manager = bridgeManager
            let session = try await Task.detached(priority: .userInitiated) {
                try manager.start()
            }.value
            let client = try HarnessAPIClient(baseURL: session.baseURL, token: session.token)
            self.apiClient = client
            self.bridgeConnected = true
            self.bridgeAddress = "127.0.0.1:\(session.port)"
            self.bridgePid = session.pid
            self.workspacePath = session.workspaceURL.path
            self.stateDirPath = session.stateDirURL.path
            if selectedProjectPath.isEmpty,
               let saved = UserDefaults.standard.string(forKey: Self.lastProjectKey),
               !saved.isEmpty, !saved.contains("/.state/"),
               FileManager.default.fileExists(atPath: saved) {
                selectedProjectPath = saved
            }
            await refreshAll()
            startPolling()
        } catch {
            bridgeConnected = false
            bridgeAddress = "Offline"
            bannerError = error.localizedDescription
        }
    }

    func stopBridge() async {
        pollTask?.cancel()
        pollTask = nil
        let client = apiClient
        let manager = bridgeManager
        apiClient = nil
        bridgeConnected = false
        if let client {
            await client.shutdown()
            client.invalidate()
        }
        await Task.detached(priority: .utility) {
            manager.stop()
        }.value
    }

    func stopBridgeSyncForTerminate() {
        pollTask?.cancel()
        pollTask = nil
        let client = apiClient
        let manager = bridgeManager
        apiClient = nil
        bridgeConnected = false
        client?.invalidate()
        manager.stop()
    }

    private func startPolling() {
        pollTask?.cancel()
        pollTick = 0
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(4.0))
                guard let self, !Task.isCancelled else { break }
                await self.pollBackgroundTasks()
            }
        }
    }

    private func pollBackgroundTasks() async {
        guard let client = apiClient else { return }
        pollTick += 1
        if let fetchedJobs = try? await client.jobs() {
            let wasRunning = jobs.contains { $0.status == "running" }
            let nowRunning = fetchedJobs.contains { $0.status == "running" }
            jobs = fetchedJobs
            if wasRunning && !nowRunning {
                await refreshRuns()
                await refreshCapacity()
            }
        }
        if !hfDownloads.isEmpty, let dl = try? await client.hfDownloads() {
            let previouslyDownloading = Set(hfDownloads.filter { $0.status == "downloading" }.map(\.jobId))
            hfDownloads = dl
            let newlyFinished = dl.filter { previouslyDownloading.contains($0.jobId) && $0.status != "downloading" }
            for job in newlyFinished {
                await handleFinishedDownload(job)
            }
        }
        if pollTick % 3 == 0 {
            await refreshDashboard()
        }
        if !setupQueue.isEmpty, activeSetupRequest == nil {
            await drainSetupQueue()
        }
    }

    private func handleFinishedDownload(_ job: HFDownloadJob) async {
        let repoKey = setupKey(job.repoId)
        if HFDownloadStatusPolicy.isTerminal(job.status) {
            guard !handledTerminalDownloadJobIds.contains(job.jobId) else { return }
            handledTerminalDownloadJobIds.insert(job.jobId)
        }
        let shouldAutoOptimize = hfDownloadIntents.consume(jobId: job.jobId)
        if job.status == "completed" {
            await refreshLocalModels()
            guard let match = ModelSetupIdentity.matchDownload(job, models: localModels) else {
                markSetupFailed(job.repoId, modelName: job.repoId, error: "Download finished, but the model folder was not discovered in the local library.", stage: .modelFiles)
                showToast("Downloaded \(job.repoId), but no local model entry matched it.", isError: true)
                return
            }
            var progress = setupProgressByModelId.removeValue(forKey: repoKey)
                ?? ModelSetupProgress.initial(
                    request: ModelSetupRequest(modelId: match.id, modelName: match.name, path: match.path, repoId: job.repoId, source: .download),
                    modelId: match.id,
                    modelName: match.name,
                    filesReady: true
                )
            progress.rebind(modelId: match.id, modelName: match.name)
            progress.setStage(.modelFiles, state: .completed, detail: "Download completed")
            progress.markQueued(detail: "Queued for optimization & setup")
            let entryKey = setupKey(match.id)
            if shouldAutoOptimize, let skipReason = ModelAutoSetupPolicy.skipReason(for: match) {
                clearSetupProgress(match.id)
                selectedModelEntryId = match.id
                modelsSubtab = .local
                showToast(
                    "Downloaded \(job.repoId). Automatic optimization skipped for \(match.name).",
                    detail: "Skipped: \(skipReason.noticeText). You can still optimize manually if appropriate.",
                    isError: false
                )
                return
            }
            setupProgressByModelId[entryKey] = progress
            selectedModelEntryId = match.id
            modelsSubtab = .local
            if shouldAutoOptimize {
                let request = ModelSetupRequest(
                    modelId: match.id,
                    modelName: match.name,
                    path: match.path,
                    repoId: job.repoId,
                    source: .download
                )
                if setupQueue.enqueue(request) {
                    showToast("Downloaded \(job.repoId). Queued to optimize & add to connected harnesses.", isError: false)
                } else {
                    setupProgressByModelId[entryKey] = progress
                }
                await drainSetupQueue()
            } else {
                clearSetupProgress(match.id)
                showToast("Downloaded \(job.repoId). Model is ready for setup when you choose Optimize & Add.", isError: false)
            }
        } else if job.status == "failed" {
            let snippet = job.logTail.split(separator: "\n").last.map(String.init) ?? "Check download log."
            markSetupFailed(job.repoId, modelName: job.repoId, error: "Download failed: \(snippet)", stage: .modelFiles)
            showToast("Download failed for \(job.repoId): \(snippet)", isError: true)
        } else if job.status == "cancelled" {
            if setupProgressByModelId[repoKey] != nil {
                updateSetupProgress(job.repoId) { $0.markCancelled(reason: "Download cancelled") }
            }
            showToast("Cancelled download for \(job.repoId).", isError: false)
        }
    }

    func refreshAll() async {
        guard let client = apiClient else { return }
        var partialErrors: [String] = []

        async let bootResult: Result<BootstrapState, Error> = {
            do { return .success(try await client.bootstrap()) } catch { return .failure(error) }
        }()
        async let dashResult: Result<LLMOpDashboard, Error> = {
            do { return .success(try await client.llmopDashboard(includeTestTraces: includeTestTraces)) } catch { return .failure(error) }
        }()
        async let modelsResult: Result<LocalModelsResponse, Error> = {
            do { return .success(try await client.localModels()) } catch { return .failure(error) }
        }()
        async let runsResult: Result<RunsListResponse, Error> = {
            do { return .success(try await client.listRuns()) } catch { return .failure(error) }
        }()
        async let capResult: Result<CapacityReport, Error> = {
            do { return .success(try await client.capacity()) } catch { return .failure(error) }
        }()
        async let secResult: Result<SecurityAuditSnapshot, Error> = {
            do { return .success(try await client.security()) } catch { return .failure(error) }
        }()
        async let jobsResult: Result<[ActiveJob], Error> = {
            do { return .success(try await client.jobs()) } catch { return .failure(error) }
        }()

        let (bootRes, dashRes, modelsRes, runsRes, capRes, secRes, jobsRes) = await (
            bootResult, dashResult, modelsResult, runsResult, capResult, secResult, jobsResult
        )

        var bootEvidence: [PdfEvidenceSummary] = []
        switch bootRes {
        case .success(let boot):
            self.gpuLock = boot.gpuLock
            self.profiles = boot.profiles
            self.connectors = boot.connectors
            self.sandboxExecAvailable = boot.sandboxExecAvailable
            bootEvidence = boot.pdfEvidence
            if selectedConnectorId == nil || !connectors.contains(where: { $0.id == selectedConnectorId }) {
                selectedConnectorId = connectors.first?.id
            }
        case .failure(let err):
            partialErrors.append("bootstrap: \(err.localizedDescription)")
        }

        switch dashRes {
        case .success(let dash):
            self.dashboard = dash
            self.enabledTechniqueIds = Set(dash.optimization.techniques.filter(\.enabled).map(\.id))
            if !hasSyncedInitialCostTier {
                selectedCostTierId = dash.usage.selectedCostTier
                hasSyncedInitialCostTier = true
            }
            if lastOptimizeReceipt == nil {
                lastOptimizeReceipt = dash.optimization.receipts.first
            }
        case .failure(let err):
            partialErrors.append("dashboard: \(err.localizedDescription)")
        }

        switch modelsRes {
        case .success(let modelsResp):
            self.localModels = modelsResp.models
            self.hfDownloads = modelsResp.downloads
            if selectedModelEntryId == nil || !localModels.contains(where: { $0.id == selectedModelEntryId }) {
                selectedModelEntryId = localModels.first(where: \.isActive)?.id ?? localModels.first?.id
            }
        case .failure(let err):
            partialErrors.append("models: \(err.localizedDescription)")
        }

        switch runsRes {
        case .success(let runsResp):
            self.runs = runsResp.runs
            self.pdfEvidence = runsResp.pdfEvidence.isEmpty ? bootEvidence : runsResp.pdfEvidence
            if selectedRunId == nil, let first = runs.first {
                selectedRunId = first.runId
                await loadRunDetail(first.runId)
            }
        case .failure(let err):
            partialErrors.append("runs: \(err.localizedDescription)")
        }

        switch capRes {
        case .success(let cap):
            self.capacityReport = cap
        case .failure(let err):
            partialErrors.append("capacity: \(err.localizedDescription)")
        }

        switch secRes {
        case .success(let sec):
            self.securitySnapshot = sec
        case .failure(let err):
            partialErrors.append("security: \(err.localizedDescription)")
        }

        switch jobsRes {
        case .success(let activeJobs):
            self.jobs = activeJobs
        case .failure(let err):
            partialErrors.append("jobs: \(err.localizedDescription)")
        }

        bannerError = partialErrors.isEmpty ? nil : "Partial refresh failure (\(partialErrors.joined(separator: "; ")))"
        if !setupQueue.isEmpty, activeSetupRequest == nil {
            await drainSetupQueue()
        }
    }

    func refreshDashboard() async {
        guard let client = apiClient else { return }
        do {
            dashboard = try await client.llmopDashboard(includeTestTraces: includeTestTraces)
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func refreshLocalModels() async {
        guard let client = apiClient else { return }
        do {
            let resp = try await client.localModels()
            localModels = resp.models
            hfDownloads = resp.downloads
            if selectedModelEntryId == nil || !localModels.contains(where: { $0.id == selectedModelEntryId }) {
                selectedModelEntryId = localModels.first(where: \.isActive)?.id ?? localModels.first?.id
            }
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    @discardableResult
    func selectModel(_ entry: LocalModelEntry) async -> Bool {
        guard let client = apiClient else { return false }
        guard !hasConflictingOperation else {
            showToast(conflictMessage("Changing the active model"), isError: true)
            return false
        }
        do {
            let resp = try await client.selectLocalModel(modelId: entry.id, path: entry.path, baseUrl: entry.baseUrl)
            await refreshLocalModels()
            await refreshDashboard()
            if resp.serveState == "pending_serve" {
                showToast("Selected \(entry.name) (load into OjasRun to benchmark live).", isError: false)
            } else {
                modelServeErrors.removeValue(forKey: entry.id)
                setupResults.clearError(for: entry.id)
                showToast("Active model set to \(entry.name).", isError: false)
            }
            return resp.ok
        } catch {
            if ModelSetupBusyClassifier.isBusy(error) {
                showToast("Another model operation is already in progress.", detail: error.localizedDescription, isError: true)
            } else {
                showToast(error.localizedDescription, isError: true)
            }
            return false
        }
    }

    @discardableResult
    func serveModel(_ entry: LocalModelEntry) async -> Bool {
        guard let client = apiClient, !servingModelIds.contains(entry.id) else { return false }
        guard !hasConflictingOperation else {
            showToast(conflictMessage("Loading a model"), isError: true)
            return false
        }
        if autoRaiseWiredLimitOnLoad && needsWiredLimitBoost && !hasPromptedWiredLimitThisSession {
            _ = await applyMetalWiredLimit(interactive: false)
        }
        servingModelIds.insert(entry.id)
        modelServeErrors.removeValue(forKey: entry.id)
        defer { servingModelIds.remove(entry.id) }
        do {
            let resp = try await client.serveLocalModel(modelId: entry.id, path: entry.path, verify: false)
            await refreshLocalModels()
            await refreshDashboard()
            if resp.ok {
                showToast(resp.message ?? "Loaded \(entry.name) into OjasRun.", isError: false)
                return true
            }
            let errText = resp.error ?? "Failed to load \(entry.name) into OjasRun."
            if ModelSetupBusyClassifier.isBusyReturnedFailure(ok: resp.ok, detail: resp.error) {
                showToast("Another model operation is already in progress.", detail: errText, isError: true)
                return false
            }
            modelServeErrors[entry.id] = errText
            showToast("Could not load \(entry.name).", detail: errText, isError: true)
            return false
        } catch {
            let errText = error.localizedDescription
            if ModelSetupBusyClassifier.isBusy(error) {
                showToast("Another model operation is already in progress.", detail: errText, isError: true)
                return false
            }
            modelServeErrors[entry.id] = errText
            showToast("Could not load \(entry.name).", detail: errText, isError: true)
            return false
        }
    }

    // MARK: - Unified download/import/activation setup pipeline

    @discardableResult
    private func enqueueSetup(entry: LocalModelEntry, source: ModelSetupSource, force: Bool) -> Bool {
        let key = setupKey(entry.id)
        let request = ModelSetupRequest(
            modelId: entry.id,
            modelName: entry.name,
            path: entry.path,
            repoId: source == .download ? entry.id : nil,
            source: source,
            force: force
        )
        if activeSetupRequest?.id == request.id || setupQueue.items.contains(where: { $0.id == request.id }) {
            showToast("\(entry.name) is already queued or setting up.", isError: false)
            return false
        }
        if force && !canForceActivate(entry.id) {
            showToast("Force activation is only available for \(entry.name) after its own memory preflight failed.", isError: true)
            return false
        }
        if let existing = setupProgressByModelId[key], existing.state.isActive || existing.canCancel && existing.state == .running {
            showToast("\(entry.name) is already setting up.", isError: false)
            return false
        }
        let progress: ModelSetupProgress
        if let existing = setupProgressByModelId[key], existing.state.isTerminalProblem || existing.state == .cancelled {
            setupResults.clearForRetry(modelId: entry.id)
            setupSyncSummaries.removeValue(forKey: key)
            modelServeErrors.removeValue(forKey: entry.id)
            progress = ModelSetupProgress.retry(from: existing, request: request)
        } else {
            modelServeErrors.removeValue(forKey: entry.id)
            progress = ModelSetupProgress.initial(
                request: request,
                modelId: entry.id,
                modelName: entry.name,
                filesReady: true
            )
        }
        setupProgressByModelId[key] = progress
        if pendingVerifyModelId == entry.id { pendingVerifyModelId = nil }
        setupQueue.enqueue(request)
        return true
    }

    @discardableResult
    func onboardAndSyncModel(_ entry: LocalModelEntry, force: Bool = false) async -> Bool {
        guard apiClient != nil else { return false }
        let accepted = enqueueSetup(entry: entry, source: .activation, force: force)
        guard accepted else { return false }
        await drainSetupQueue()
        return setupProgress(for: entry.id)?.state == .ready
    }

    /// Cancels only work that is safe to stop: queued setup jobs, or the short memory preflight.
    /// An engine activation already in flight is never abandoned mid-operation.
    func cancelModelSetup(_ modelId: String) {
        let key = setupKey(modelId)
        if let active = activeSetupRequest, setupKey(active.modelId) == key,
           let progress = setupProgressByModelId[key], progress.canCancel {
            cancelRequestedSetupModelIds.insert(key)
            updateSetupProgress(modelId) { progress in
                progress.statusDetail = "Cancelling after the current engine check…"
            }
            showToast("Cancelling setup for \(progress.modelName)…", isError: false)
            return
        }
        if activeSetupRequest.map({ setupKey($0.modelId) }) == key {
            showToast("This setup step is already loading the model and cannot be cancelled safely.", isError: true)
            return
        }
        if setupQueue.remove(id: modelId) != nil {
            updateSetupProgress(modelId) { $0.markCancelled(reason: "Cancelled before start") }
            setupSyncOnlyModelIds.remove(key)
            setupResults.clearError(for: modelId)
            showToast("Cancelled queued setup for \(modelId).", isError: false)
            return
        }
        if let progress = setupProgressByModelId[key], progress.state == .queued {
            updateSetupProgress(modelId) { $0.markCancelled(reason: "Cancelled before start") }
            showToast("Cancelled setup for \(progress.modelName).", isError: false)
        }
    }

    /// Retries from the failed stage, preserving successful stages and useful log output.
    @discardableResult
    func retryModelSetup(_ entry: LocalModelEntry, force: Bool = false) async -> Bool {
        guard apiClient != nil else { return false }
        if force && !canForceActivate(entry.id) {
            showToast("Force activation is only available for \(entry.name) after its own memory preflight failed.", isError: true)
            return false
        }
        let key = setupKey(entry.id)
        guard let existing = setupProgressByModelId[key] else {
            return await onboardAndSyncModel(entry, force: force)
        }
        guard !existing.state.isActive, !existing.canCancel || existing.state != .running else {
            showToast("\(entry.name) is already setting up.", isError: false)
            return false
        }
        let request = ModelSetupRequest(
            modelId: entry.id,
            modelName: entry.name,
            path: entry.path,
            repoId: entry.id,
            source: existing.source,
            force: force
        )
        setupResults.clearForRetry(modelId: entry.id)
        modelServeErrors.removeValue(forKey: entry.id)
        setupSyncSummaries.removeValue(forKey: key)
        let retryProgress = ModelSetupProgress.retry(from: existing, request: request)
        setupProgressByModelId[key] = retryProgress
        let syncOnly = existing.state == .needsAttention
            && existing.stage(.optimizeVerify)?.state == .completed
            && existing.stage(.harnessSync)?.state != .completed
            && activeEndpoint.map { setupKey($0.modelId) == key } == true
        if syncOnly {
            setupSyncOnlyModelIds.insert(key)
        } else {
            setupSyncOnlyModelIds.remove(key)
        }
        setupQueue.enqueue(request)
        await drainSetupQueue()
        return true
    }

    /// Retries harness synchronization for a model without fabricating engine success.
    @discardableResult
    func retryModelSync(_ entry: LocalModelEntry) async -> Bool {
        guard apiClient != nil else { return false }
        guard !hasConflictingOperation else {
            showToast(conflictMessage("Harness sync"), isError: true)
            return false
        }
        guard let active = activeEndpoint, setupKey(active.modelId) == setupKey(entry.id) else {
            // A non-active model must be activated through the full truthful pipeline.
            return await retryModelSetup(entry)
        }
        let key = setupKey(entry.id)
        if setupProgressByModelId[key] == nil {
            var progress = ModelSetupProgress.initial(
                request: ModelSetupRequest(modelId: entry.id, modelName: entry.name, path: entry.path, source: .activation)
            )
            progress.markRunning()
            progress.setStage(.modelFiles, state: .completed, detail: "Model files ready")
            progress.setStage(.memoryCheck, state: .completed, detail: "Memory check passed")
            progress.setStage(.optimizeVerify, state: .completed, detail: "Loaded & verified")
            setupProgressByModelId[key] = progress
        }
        updateSetupProgress(entry.id) { progress in
            progress.markRunning()
            progress.setStage(.harnessSync, state: .inProgress, detail: "Syncing connected harnesses…")
        }
        isSyncingHarnesses = true
        defer { isSyncingHarnesses = false }
        let summary = await runHarnessSync(applyTo: entry)
        if let summary {
            showToast(summary.toastMessage, detail: summary.needsAttention ? summary.detailText : nil, isError: summary.toastIsError)
        }
        return setupProgress(for: entry.id)?.state == .ready
    }

    private func runHarnessSync(applyTo entry: LocalModelEntry?) async -> ModelSetupSyncSummary? {
        guard let client = apiClient else { return nil }
        let key = entry.map { setupKey($0.id) }
        do {
            let report = try await client.syncAllHarnesses()
            if let updated = report.connectors {
                connectors = updated
            }
            let summary = ModelSetupSyncSummary(report: report)
            if let entry, let key {
                setupSyncSummaries[key] = summary
                updateSetupProgress(entry.id) { $0.applySyncSummary(summary) }
                if summary.needsAttention {
                    setupResults.recordError(summary.detailText, for: entry.id)
                } else {
                    setupResults.clearError(for: entry.id)
                }
            }
            return summary
        } catch {
            let err = error.localizedDescription
            if let entry, let key {
                setupSyncSummaries[key] = ModelSetupSyncSummary(report: nil)
                if setupProgressByModelId[key] != nil {
                    updateSetupProgress(entry.id) { progress in
                        progress.setStage(.harnessSync, state: .failed, detail: err, timestamp: Date())
                        progress.state = .needsAttention
                        progress.statusDetail = "Harness sync failed"
                        progress.errorMessage = err
                        progress.finishedAt = Date()
                        progress.updatedAt = Date()
                        progress.canCancel = false
                    }
                }
                setupResults.recordError(err, for: entry.id)
            }
            showToast("Harness sync failed.", detail: err, isError: true)
            return nil
        }
    }

    /// Drains waiting setup jobs in FIFO order only when the engine is proven idle.
    /// Busy/unknown engine state or a conflicting configuration operation retains the queue.
    func drainSetupQueue() async {
        guard apiClient != nil, !isDrainingSetupQueue, activeSetupRequest == nil else { return }
        isDrainingSetupQueue = true
        defer { isDrainingSetupQueue = false }
        while !setupQueue.isEmpty, activeSetupRequest == nil, !Task.isCancelled {
            if isOptimizing || isSyncingHarnesses || isConnectingAll || !busyConnectorIds.isEmpty || isApplyingWiredLimit {
                if let first = setupQueue.first {
                    updateSetupProgress(first.modelId) {
                        $0.markQueued(detail: ModelSetupQueueGate.waitingDetail(runtime: dashboard?.hardwareRuntime, isBusy: true))
                    }
                }
                return
            }
            guard let client = apiClient else { return }
            // Always confirm current engine availability before starting the next job.
            do {
                let fresh = try await client.llmopDashboard(includeTestTraces: includeTestTraces)
                dashboard = fresh
            } catch {
                if let first = setupQueue.first {
                    updateSetupProgress(first.modelId) {
                        $0.markQueued(detail: "Queued — unable to confirm engine availability")
                    }
                }
                return
            }
            let canDrain = ModelSetupQueueGate.canDrain(
                runtime: dashboard?.hardwareRuntime,
                isBusy: false,
                isQueueEmpty: setupQueue.isEmpty
            )
            guard canDrain else {
                if let first = setupQueue.first {
                    updateSetupProgress(first.modelId) {
                        $0.markQueued(detail: ModelSetupQueueGate.waitingDetail(runtime: dashboard?.hardwareRuntime, isBusy: false))
                    }
                }
                return
            }
            guard var request = setupQueue.dequeueFirst() else { break }
            let entry = ModelSetupIdentity.resolveEntry(for: request, models: localModels)
            guard let entry else {
                markSetupFailed(
                    request.modelId,
                    modelName: request.modelName,
                    error: "The model could not be matched to a local library entry. Refresh the library and retry.",
                    stage: .modelFiles
                )
                continue
            }
            request.bind(to: entry)
            activeSetupRequest = request
            let shouldContinue = await executeSetup(request, entry: entry)
            activeSetupRequest = nil
            if !shouldContinue { return }
        }
    }

    private func executeSetup(_ request: ModelSetupRequest, entry: LocalModelEntry) async -> Bool {
        guard let client = apiClient else { return false }
        let key = setupKey(entry.id)
        let requestKey = setupKey(request.modelId)
        servingModelIds.insert(entry.id)
        if pendingVerifyModelId == entry.id { pendingVerifyModelId = nil }
        defer {
            servingModelIds.remove(entry.id)
            cancelRequestedSetupModelIds.remove(key)
            cancelRequestedSetupModelIds.remove(requestKey)
            setupSyncOnlyModelIds.remove(key)
            activeSetupRequest = nil
        }
        if setupProgressByModelId[key] == nil, var placeholder = setupProgressByModelId.removeValue(forKey: requestKey) {
            placeholder.rebind(modelId: entry.id, modelName: entry.name)
            setupProgressByModelId[key] = placeholder
        }
        if setupProgressByModelId[key] == nil {
            setupProgressByModelId[key] = ModelSetupProgress.initial(
                request: request,
                modelId: entry.id,
                modelName: entry.name,
                filesReady: true
            )
        }
        updateSetupProgress(entry.id) { progress in
            progress.rebind(modelId: entry.id, modelName: entry.name)
            if progress.state != .running { progress.markRunning() }
            if progress.stage(.modelFiles)?.state != .completed {
                progress.setStage(.modelFiles, state: .completed, detail: request.source.filesReadyDetail)
            }
        }

        // Retry Sync path: only sync harnesses for an already active, verified model.
        if setupSyncOnlyModelIds.contains(key),
           let active = activeEndpoint,
           setupKey(active.modelId) == key {
            updateSetupProgress(entry.id) { progress in
                progress.markRunning()
                progress.setStage(.harnessSync, state: .inProgress, detail: "Syncing connected harnesses…")
            }
            let summary = await runHarnessSync(applyTo: entry)
            if let summary {
                showToast(summary.toastMessage, detail: summary.needsAttention ? summary.detailText : nil, isError: summary.toastIsError)
            }
            return true
        }

        let effectiveForce = request.force
        if effectiveForce {
            guard canForceActivate(entry.id) else {
                let message = "Force activation is only allowed after \(entry.name)'s own memory preflight blocked."
                markSetupFailed(entry.id, modelName: entry.name, error: message, stage: .memoryCheck)
                showToast(message, isError: true)
                return true
            }
            setupResults.clearForRetry(modelId: entry.id)
            modelServeErrors.removeValue(forKey: entry.id)
        }

        let memoryAlreadyPassed = setupProgress(for: entry.id)?.stage(.memoryCheck)?.state == .completed
        let shouldRunPreflight = !memoryAlreadyPassed || effectiveForce || setupResults.preflight(for: entry.id) == nil
        if shouldRunPreflight {
            updateSetupProgress(entry.id) { $0.beginPreflight() }
            do {
                let response = try await client.preflightModel(modelId: entry.id, path: entry.path)
                if let report = response.preflight {
                    lastPreflightByModelId[entry.id] = report
                    setupResults.recordPreflight(report, for: entry.id)
                    if report.status == "block" && !effectiveForce {
                        updateSetupProgress(entry.id) { _ = $0.applyPreflightReport(report) }
                        let reason = ModelSetupProgress.preflightBlockReason(report)
                        setupResults.recordError(reason, for: entry.id)
                        modelServeErrors[entry.id] = reason
                        showToast("\(entry.name) is blocked by memory preflight.", detail: reason, isError: true)
                        return true
                    }
                    updateSetupProgress(entry.id) { progress in
                        if report.status == "block" {
                            progress.setStage(.memoryCheck, state: .completed, detail: "Blocked preflight overridden with Force", timestamp: Date())
                        } else {
                            _ = progress.applyPreflightReport(report)
                        }
                    }
                } else if response.ok == false {
                    let error = response.error ?? "Memory preflight failed."
                    if ModelSetupBusyClassifier.isBusyReturnedFailure(ok: response.ok, detail: response.error) {
                        setupQueue.requeueFront(request)
                        updateSetupProgress(entry.id) {
                            $0.markQueued(detail: "Queued — engine activation is busy")
                        }
                        showToast("\(entry.name) queued; another engine operation is in progress.", isError: false)
                        return false
                    }
                    markSetupFailed(entry.id, modelName: entry.name, error: error, stage: .memoryCheck)
                    showToast("Could not check memory fit for \(entry.name).", detail: error, isError: true)
                    return true
                } else {
                    updateSetupProgress(entry.id) {
                        $0.setStage(.memoryCheck, state: .completed, detail: "Memory check completed", timestamp: Date())
                    }
                }
            } catch {
                if ModelSetupBusyClassifier.isBusy(error) {
                    setupQueue.requeueFront(request)
                    updateSetupProgress(entry.id) {
                        $0.markQueued(detail: "Queued — engine activation is busy")
                    }
                    showToast("\(entry.name) queued; another engine operation is in progress.", isError: false)
                    return false
                }
                let message = error.localizedDescription
                markSetupFailed(entry.id, modelName: entry.name, error: message, stage: .memoryCheck)
                showToast("Could not check memory fit for \(entry.name).", detail: message, isError: true)
                return true
            }
        }

        if cancelRequestedSetupModelIds.contains(key) {
            updateSetupProgress(entry.id) { $0.markCancelled(reason: "Cancelled after memory check") }
            showToast("Cancelled setup for \(entry.name).", isError: false)
            return true
        }

        if autoRaiseWiredLimitOnLoad && needsWiredLimitBoost && !hasPromptedWiredLimitThisSession {
            _ = await applyMetalWiredLimit(interactive: false)
        }
        modelServeErrors.removeValue(forKey: entry.id)
        updateSetupProgress(entry.id) { $0.beginOptimizeVerify() }
        do {
            let response = try await client.onboardAndSyncModel(
                modelId: entry.id,
                path: entry.path,
                goal: "solo_fast",
                verify: true,
                force: effectiveForce
            )
            if ModelSetupBusyClassifier.isBusyReturnedFailure(ok: response.ok, detail: response.error) {
                setupQueue.requeueFront(request)
                updateSetupProgress(entry.id) { progress in
                    progress.markQueued(detail: "Queued — engine activation is busy")
                }
                showToast("\(entry.name) queued; another engine operation is in progress.", isError: false)
                return false
            }
            let summary = ModelSetupSyncSummary(report: response.harnessSync)
            setupResults.recordOnboardResult(response, for: entry.id)
            setupSyncSummaries[key] = summary
            lastOnboardResult = response
            if let report = response.preflight {
                lastPreflightByModelId[entry.id] = report
                setupResults.recordPreflight(report, for: entry.id)
            }
            if let updated = response.harnessSync?.connectors {
                connectors = updated
            }
            updateSetupProgress(entry.id) { $0.applyOnboardResult(response) }
            await refreshLocalModels()
            await refreshDashboard()
            if response.ok {
                let toast = summary.onboardingToast(modelName: entry.name)
                showToast(toast.message, detail: toast.detail, isError: toast.isError)
                if toast.isError {
                    modelServeErrors[entry.id] = summary.detailText
                    setupResults.recordError(summary.detailText, for: entry.id)
                } else if response.blockedByPreflight != true {
                    modelServeErrors.removeValue(forKey: entry.id)
                }
                return true
            }
            let error = response.error ?? "Activation failed for \(entry.name)."
            modelServeErrors[entry.id] = error
            setupResults.recordError(error, for: entry.id)
            showToast(
                response.blockedByPreflight == true ? "\(entry.name) blocked by memory preflight." : "Could not activate \(entry.name).",
                detail: error,
                isError: true
            )
            return true
        } catch {
            if ModelSetupBusyClassifier.isBusy(error) {
                setupQueue.requeueFront(request)
                updateSetupProgress(entry.id) { progress in
                    progress.markQueued(detail: "Queued — engine activation is busy")
                }
                showToast("\(entry.name) queued; another engine operation is in progress.", isError: false)
                return false
            }
            let message = error.localizedDescription
            markSetupFailed(entry.id, modelName: entry.name, error: message, stage: .optimizeVerify)
            showToast("Could not activate \(entry.name).", detail: message, isError: true)
            return true
        }
    }

    func syncAllHarnesses() async {
        guard apiClient != nil else { return }
        guard !hasConflictingOperation else {
            if isSyncingHarnesses || isSetupBusy || isOptimizing {
                showToast(conflictMessage("Harness sync"), isError: true)
            }
            return
        }
        isSyncingHarnesses = true
        defer { isSyncingHarnesses = false }
        if let summary = await runHarnessSync(applyTo: nil) {
            showToast(
                summary.toastMessage,
                detail: summary.needsAttention ? summary.detailText : summary.reportError,
                isError: summary.toastIsError
            )
        }
    }

    func addLocalModelFolder() async {
        guard let client = apiClient else { return }
        guard !hasConflictingOperation else {
            showToast(conflictMessage("Adding a model folder"), isError: true)
            return
        }
        guard let folder = chooseFolder(prompt: "Select Model Folder", rememberAsProject: false) else { return }
        let beforeIds = Set(localModels.map(\.id))
        do {
            try await client.addModelDirectory(path: folder)
            await refreshLocalModels()
            let targets = ModelSetupIdentity.newImportTargets(
                models: localModels,
                previousIds: beforeIds,
                folder: folder
            )
            guard !targets.isEmpty else {
                showToast("No new model folders were discovered in the selected folder.", isError: false)
                return
            }
            var queuedCount = 0
            var skipped: [String] = []
            for target in targets {
                if let reason = ModelAutoSetupPolicy.skipReason(for: target) {
                    skipped.append("\(target.name) (\(reason.label))")
                    continue
                }
                if enqueueSetup(entry: target, source: .imported, force: false) {
                    queuedCount += 1
                }
            }
            selectedModelEntryId = targets.first(where: { ModelAutoSetupPolicy.shouldAutoSetup($0) })?.id ?? targets.first?.id
            if queuedCount > 0 {
                showToast(
                    "Added \(targets.count) model(s). Setting up \(queuedCount) in the background.",
                    detail: skipped.isEmpty ? nil : "Skipped automatic optimization: \(skipped.joined(separator: ", ")).",
                    isError: false
                )
            } else {
                showToast(
                    "Added \(targets.count) model(s) to the library; none need automatic optimization.",
                    detail: skipped.isEmpty ? nil : "Skipped: \(skipped.joined(separator: ", ")). You can still optimize manually if appropriate.",
                    isError: false
                )
            }
            await drainSetupQueue()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func searchHuggingFace(category: String? = nil) async {
        guard let client = apiClient else { return }
        if let category { hfCategory = category }
        hfSearchGeneration += 1
        let gen = hfSearchGeneration
        hfSearching = true
        hfOfflineError = nil
        defer {
            if gen == hfSearchGeneration {
                hfSearching = false
            }
        }
        do {
            let resp = try await client.searchHuggingFace(query: hfSearchQuery, category: hfCategory)
            guard gen == hfSearchGeneration else { return }
            hfCliAvailable = resp.hfCliAvailable
            if resp.ok {
                hfResults = resp.results
            } else {
                hfResults = []
                hfOfflineError = resp.error ?? "Unable to reach Hugging Face Hub."
            }
        } catch {
            guard gen == hfSearchGeneration else { return }
            hfOfflineError = error.localizedDescription
        }
    }

    func startHFDownload(repoId: String) async {
        guard let client = apiClient else { return }
        let cleaned = repoId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return }
        let key = setupKey(cleaned)
        if hfDownloads.contains(where: { setupKey($0.repoId) == key && $0.status == "downloading" }) {
            showToast("\(cleaned) is already downloading.", isError: false)
            return
        }
        if autoOptimizeAfterDownload, let progress = setupProgressByModelId[key], progress.state.isActive {
            showToast("\(cleaned) is already queued for setup.", isError: false)
            return
        }
        let snapshotAutoOptimize = autoOptimizeAfterDownload
        do {
            let resp = try await client.startHFDownload(repoId: cleaned, keepAwake: keepAwakeDuringDownloads)
            let job = resp.download
            hfDownloadIntents.record(jobId: job.jobId, autoOptimize: snapshotAutoOptimize)
            hfDownloads.removeAll { $0.jobId == job.jobId }
            hfDownloads.insert(job, at: 0)
            if snapshotAutoOptimize {
                let request = ModelSetupRequest(
                    modelId: job.repoId,
                    modelName: job.repoId,
                    path: job.destDir,
                    repoId: job.repoId,
                    source: .download
                )
                var progress = ModelSetupProgress.initial(
                    request: request,
                    modelId: job.repoId,
                    modelName: job.repoId,
                    filesReady: false
                )
                progress.markQueued(detail: "Downloading \(job.repoId)…")
                progress.setStage(.modelFiles, state: .inProgress, detail: "Downloading model files…")
                setupProgressByModelId[setupKey(job.repoId)] = progress
            }
            if HFDownloadStatusPolicy.isTerminal(job.status) {
                // The engine may return a job that already reached a terminal state.
                await handleFinishedDownload(job)
            } else {
                showToast("Downloading \(cleaned)...", isError: false)
            }
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func cancelHFDownload(jobId: String) async {
        guard let client = apiClient else { return }
        let job = hfDownloads.first { $0.jobId == jobId }
        do {
            _ = try await client.cancelHFDownload(jobId: jobId)
            hfDownloads = try await client.hfDownloads()
            if let job, setupProgressByModelId[setupKey(job.repoId)]?.state == .queued {
                updateSetupProgress(job.repoId) { $0.markCancelled(reason: "Download cancelled") }
            }
            showToast("Cancelled download.", isError: false)
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func runOptimizationPipeline(modelId: String? = nil) async {
        guard let client = apiClient else { return }
        guard !isOptimizing, !hasConflictingOperation else {
            showToast(conflictMessage("Optimization"), isError: true)
            return
        }
        // Optimization is only valid for the active model; never fall back to another library entry.
        let activeId = (activeEndpoint?.modelId ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !activeId.isEmpty else {
            showToast("Select and activate a local model before optimizing.", isError: true)
            return
        }
        let requestedModel = (modelId ?? tuningModelId)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if !requestedModel.isEmpty, setupKey(requestedModel) != setupKey(activeId) {
            showToast("Only the active model (\(activeId)) can be optimized. Activate \(requestedModel) first.", isError: true)
            return
        }
        guard !enabledTechniqueIds.isEmpty else {
            showToast("Enable at least one optimization technique before applying.", isError: true)
            return
        }
        // Snapshot the user's independent edits; applying a recipe must not overwrite them.
        let requestedTechniques = Array(enabledTechniqueIds)
        if requestedTechniques.contains("metal_wired_limit") && needsWiredLimitBoost && !hasPromptedWiredLimitThisSession {
            _ = await applyMetalWiredLimit(interactive: false)
        }
        isOptimizing = true
        defer { isOptimizing = false }
        do {
            let resp = try await client.runOptimization(
                modelId: activeId,
                techniques: requestedTechniques,
                runProbe: runProbeOnOptimize
            )
            lastOptimizeReceipt = resp.receipt
            if let existing = dashboard {
                dashboard = LLMOpDashboard(
                    hardwareRuntime: existing.hardwareRuntime,
                    activeEndpoint: resp.optimization.active,
                    beforeAfter: resp.beforeAfter,
                    usage: existing.usage,
                    optimization: resp.optimization,
                    localModelsCount: existing.localModelsCount
                )
            }
            // Intentionally keep enabledTechniqueIds as edited by the user.
            let status = resp.receipt.status
            if status == "verified", let probe = resp.receipt.probe, let ms = probe.latencyMs {
                let tps = probe.tokensPerSecond.map { String(format: " · %.1f tok/s", $0) } ?? ""
                showToast("Verified \(activeId): \(MetricFormatting.latencyMs(ms))\(tps).", isError: false)
                dashboardMode = .beforeAfter
            } else if status == "configured" {
                showToast("Saved optimization recipe for \(activeId).", isError: false)
            } else {
                let reason = resp.receipt.probe?.reason ?? resp.receipt.runtimeApplyError ?? "Live probe did not pass."
                showToast("Saved config (unverified): \(reason)", isError: true)
            }
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func refreshConnectors() async {
        guard let client = apiClient else { return }
        if let list = try? await client.listConnectors() {
            connectors = list
        }
    }

    func refreshRuns() async {
        guard let client = apiClient else { return }
        do {
            let resp = try await client.listRuns()
            runs = resp.runs
            pdfEvidence = resp.pdfEvidence
            if let current = selectedRunId { await loadRunDetail(current) }
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func refreshCapacity() async {
        guard let client = apiClient else { return }
        capacityReport = try? await client.capacity()
    }

    func refreshSecurity() async {
        guard let client = apiClient else { return }
        if let sec = try? await client.security() {
            securitySnapshot = sec
            gpuLock = sec.gpuLock
        }
    }

    func loadRunDetail(_ runId: String) async {
        guard let client = apiClient else { return }
        selectedRunId = runId
        isLoadingRunDetail = true
        defer { isLoadingRunDetail = false }
        selectedRunDetail = try? await client.runDetail(runId: runId)
    }

    func connectConnector(_ id: String, options: [String: Any] = [:]) async {
        guard let client = apiClient else { return }
        guard !hasConflictingOperation else {
            showToast(conflictMessage("Connecting \(id)"), isError: true)
            return
        }
        busyConnectorIds.insert(id)
        defer { busyConnectorIds.remove(id) }
        do {
            let resp = try await client.connectConnector(id: id, options: options)
            if let updated = resp.connector { replaceConnector(updated) }
            showToast(resp.message ?? (resp.ok ? "Connected \(id)." : "Could not connect \(id)."), isError: !resp.ok)
            await refreshSecurity()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func testConnector(_ id: String) async {
        guard let client = apiClient else { return }
        guard activeSetupRequest == nil, !isSyncingHarnesses, !isConnectingAll else {
            showToast(conflictMessage("Testing \(id)"), isError: true)
            return
        }
        busyConnectorIds.insert(id)
        defer { busyConnectorIds.remove(id) }
        do {
            let resp = try await client.testConnector(id: id)
            if let updated = resp.connector { replaceConnector(updated) }
            showToast(resp.message ?? (resp.ok ? "\(id) check passed." : "\(id) check failed."), isError: !resp.ok)
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func disconnectConnector(_ id: String) async {
        guard let client = apiClient else { return }
        guard !hasConflictingOperation else {
            showToast(conflictMessage("Disconnecting \(id)"), isError: true)
            return
        }
        busyConnectorIds.insert(id)
        defer { busyConnectorIds.remove(id) }
        do {
            let resp = try await client.disconnectConnector(id: id)
            if let updated = resp.connector { replaceConnector(updated) }
            showToast(resp.message ?? "Disconnected \(id).", isError: false)
            await refreshSecurity()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func requestConnectAll(requiresConfirmation: Bool) {
        if requiresConfirmation {
            showConnectAllConfirmation = true
        } else {
            Task { await connectAllAvailable() }
        }
    }

    func connectAllAvailable() async {
        guard let client = apiClient, !isConnectingAll else { return }
        guard !hasConflictingOperation else {
            showToast(conflictMessage("Connecting all harnesses"), isError: true)
            return
        }
        isConnectingAll = true
        defer { isConnectingAll = false }
        do {
            let resp = try await client.connectAll()
            connectors = resp.connectors
            connectAllReport = resp
            showConnectAllReport = true
            let attempted = resp.results.filter { !$0.skipped }.count
            showToast("Connected \(resp.connectedCount) of \(attempted) installed harness(es).", isError: resp.connectedCount == 0)
            await refreshSecurity()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func dispatchOpenBot(agentId: String, task: String) async -> Bool {
        guard let client = apiClient else { return false }
        do {
            let resp = try await client.dispatchOpenBot(agentId: agentId, task: task)
            showToast(resp.message, isError: !resp.ok)
            await refreshSecurity()
            return resp.ok
        } catch {
            showToast(error.localizedDescription, isError: true)
            return false
        }
    }

    func launchApp(path: String?) {
        guard let path, !path.isEmpty else { return }
        NSWorkspace.shared.openApplication(at: URL(fileURLWithPath: path), configuration: NSWorkspace.OpenConfiguration()) { _, err in
            if let err {
                Task { @MainActor in self.showToast("Could not launch app: \(err.localizedDescription)", isError: true) }
            }
        }
    }

    func revealInFinder(_ path: String?) {
        guard let path, !path.isEmpty else { return }
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
    }

    func startGoalRun() async {
        guard let client = apiClient, !isStartingRun else { return }
        let trimmed = goalText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !selectedProjectPath.isEmpty else { return }
        isStartingRun = true
        defer { isStartingRun = false }
        do {
            let resp = try await client.startRun(
                goal: trimmed, project: selectedProjectPath, model: selectedModel,
                backend: selectedBackend, guidance: guidanceNote, coaching: coachingEnabled
            )
            if let job = resp.job { jobs.insert(job, at: 0) }
            showToast("Started run \(resp.runId ?? "") on \(selectedBackend).", isError: false)
            goalText = ""
            showNewGoalSheet = false
            selectedSection = .runs
            await refreshRuns()
            await refreshSecurity()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func resumeRun(runId: String, milestone: String? = nil, guidance: String? = nil) async {
        guard let client = apiClient else { return }
        do {
            let resp = try await client.resumeRun(runId: runId, milestone: milestone, guidance: guidance)
            if let job = resp.job { jobs.insert(job, at: 0) }
            showToast("Resuming \(runId).", isError: false)
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func cancelRun(_ runId: String) async {
        guard let client = apiClient else { return }
        do {
            _ = try await client.cancelRun(runId: runId)
            jobs = try await client.jobs()
            showToast("Stopping \(runId).", isError: false)
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func startCalibration(model: String, refresh: Bool) async {
        guard let client = apiClient else { return }
        do {
            let resp = try await client.startCalibration(model: model, refresh: refresh)
            if let job = resp.job { jobs.insert(job, at: 0) }
            showToast("Started \(model) calibration.", isError: false)
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func chooseFolder(prompt: String = "Select Folder", rememberAsProject: Bool = true) -> String? {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.prompt = prompt
        let picked = panel.runModal() == .OK ? panel.url?.path : nil
        if rememberAsProject, let picked, !picked.contains("/.state/") {
            UserDefaults.standard.set(picked, forKey: Self.lastProjectKey)
        }
        return picked
    }

    func showToast(_ message: String, detail: String? = nil, isError: Bool) {
        let event = AppActivityEvent(timestamp: Date(), message: message, detail: detail, isError: isError)
        activityLog.insert(event, at: 0)
        if activityLog.count > 50 {
            activityLog.removeLast(activityLog.count - 50)
        }
        if !showActivityPopover {
            unreadActivityCount += 1
        }
        toastDismissTask?.cancel()
        toastMessage = message
        toastDetail = detail
        toastIsError = isError
        NSAccessibility.post(
            element: NSApp as Any,
            notification: .announcementRequested,
            userInfo: [
                .announcement: detail.map { "\(message) \($0)" } ?? message,
                .priority: isError ? NSAccessibilityPriorityLevel.high.rawValue : NSAccessibilityPriorityLevel.medium.rawValue,
            ]
        )
        toastDismissTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(isError ? 8.0 : 4.0))
            guard !Task.isCancelled else { return }
            self?.toastMessage = nil
            self?.toastDetail = nil
        }
    }

    private func replaceConnector(_ updated: ConnectorItem) {
        if let idx = connectors.firstIndex(where: { $0.id == updated.id }) {
            connectors[idx] = updated
        } else {
            connectors.append(updated)
        }
    }
}
