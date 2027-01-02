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
    var hfResults: [HFModelSearchResult] = []
    var hfSearchQuery = ""
    var hfCategory = "mlx"
    var hfSearching = false
    var hfOfflineError: String?
    var hfCliAvailable = true
    var hfDownloads: [HFDownloadJob] = []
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
                if job.status == "completed" {
                    await refreshLocalModels()
                    modelsSubtab = .local
                    if let match = localModels.first(where: { $0.id == job.repoId || ($0.path != nil && job.destDir.contains($0.name)) }) {
                        selectedModelEntryId = match.id
                        let engineBusy = (dashboard?.hardwareRuntime.runtime?.activeRequests ?? 0) > 0
                        if autoOptimizeAfterDownload && !engineBusy {
                            showToast("Downloaded \(job.repoId). Optimizing & adding to harnesses...", isError: false)
                            Task { _ = await onboardAndSyncModel(match) }
                        } else if autoOptimizeAfterDownload && engineBusy {
                            pendingVerifyModelId = match.id
                            showToast("Downloaded \(job.repoId) — engine busy, queued for verification when idle.", isError: false)
                        } else {
                            showToast("Downloaded \(job.repoId).", isError: false)
                        }
                    } else {
                        showToast("Downloaded \(job.repoId).", isError: false)
                    }
                } else if job.status == "failed" {
                    let snippet = job.logTail.split(separator: "\n").last.map(String.init) ?? "Check download log."
                    showToast("Download failed for \(job.repoId): \(snippet)", isError: true)
                } else if job.status == "cancelled" {
                    showToast("Cancelled download for \(job.repoId).", isError: false)
                }
            }
        }
        if pollTick % 3 == 0 {
            await refreshDashboard()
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
        do {
            let resp = try await client.selectLocalModel(modelId: entry.id, path: entry.path, baseUrl: entry.baseUrl)
            await refreshLocalModels()
            await refreshDashboard()
            if resp.serveState == "pending_serve" {
                showToast("Selected \(entry.name) (load into OjasRun to benchmark live).", isError: false)
            } else {
                modelServeErrors.removeValue(forKey: entry.id)
                showToast("Active model set to \(entry.name).", isError: false)
            }
            return resp.ok
        } catch {
            showToast(error.localizedDescription, isError: true)
            return false
        }
    }

    @discardableResult
    func serveModel(_ entry: LocalModelEntry) async -> Bool {
        guard let client = apiClient, !servingModelIds.contains(entry.id) else { return false }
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
            modelServeErrors[entry.id] = errText
            showToast("Could not load \(entry.name).", detail: errText, isError: true)
            return false
        } catch {
            let errText = error.localizedDescription
            modelServeErrors[entry.id] = errText
            showToast("Could not load \(entry.name).", detail: errText, isError: true)
            return false
        }
    }

    @discardableResult
    func onboardAndSyncModel(_ entry: LocalModelEntry, force: Bool = false) async -> Bool {
        guard let client = apiClient, !servingModelIds.contains(entry.id) else { return false }
        servingModelIds.insert(entry.id)
        modelServeErrors.removeValue(forKey: entry.id)
        defer { servingModelIds.remove(entry.id) }

        if autoRaiseWiredLimitOnLoad && needsWiredLimitBoost && !hasPromptedWiredLimitThisSession {
            _ = await applyMetalWiredLimit(interactive: false)
        }
        if let pf = try? await client.preflightModel(modelId: entry.id, path: entry.path),
           let report = pf.preflight {
            lastPreflightByModelId[entry.id] = report
        }
        do {
            let resp = try await client.onboardAndSyncModel(
                modelId: entry.id,
                path: entry.path,
                goal: "solo_fast",
                verify: true,
                force: force
            )
            lastOnboardResult = resp
            if let pf = resp.preflight {
                lastPreflightByModelId[entry.id] = pf
            }
            if let updatedConnectors = resp.harnessSync?.connectors {
                connectors = updatedConnectors
            }
            await refreshLocalModels()
            await refreshDashboard()
            if pendingVerifyModelId == entry.id && resp.ok {
                pendingVerifyModelId = nil
            }
            if resp.ok {
                let syncIssues = (resp.harnessSync?.results ?? []).filter { !$0.ok && !$0.skipped }.count
                if syncIssues > 0 {
                    showToast("\(entry.name) is running & verified. \(syncIssues) harness(es) need attention.", isError: false)
                } else {
                    showToast("\(entry.name) optimized, verified & synced to harnesses.", isError: false)
                }
                return true
            }
            let errText = resp.error ?? "Activation failed for \(entry.name)."
            modelServeErrors[entry.id] = errText
            showToast("Could not activate \(entry.name).", detail: errText, isError: true)
            return false
        } catch {
            let errText = error.localizedDescription
            modelServeErrors[entry.id] = errText
            showToast("Could not activate \(entry.name).", detail: errText, isError: true)
            return false
        }
    }

    func syncAllHarnesses() async {
        guard let client = apiClient, !isSyncingHarnesses else { return }
        isSyncingHarnesses = true
        defer { isSyncingHarnesses = false }
        do {
            let rep = try await client.syncAllHarnesses()
            if let updated = rep.connectors {
                connectors = updated
            }
            let okCount = rep.syncedCount ?? 0
            let failedCount = (rep.results ?? []).filter { !$0.ok && !$0.skipped }.count
            showToast(
                failedCount > 0 ? "Synced \(okCount) harness(es); \(failedCount) need attention." : "Synced \(okCount) harness(es).",
                detail: rep.error,
                isError: failedCount > 0 && okCount == 0
            )
        } catch {
            showToast("Harness sync failed.", detail: error.localizedDescription, isError: true)
        }
    }

    func addLocalModelFolder() async {
        guard let client = apiClient, let folder = chooseFolder(prompt: "Select Model Folder", rememberAsProject: false) else { return }
        let beforeIds = Set(localModels.map(\.id))
        do {
            try await client.addModelDirectory(path: folder)
            await refreshLocalModels()
            let added = localModels.filter { !beforeIds.contains($0.id) }
            let engineBusy = (dashboard?.hardwareRuntime.runtime?.activeRequests ?? 0) > 0
            if added.count == 1, let only = added.first {
                selectedModelEntryId = only.id
                if autoOptimizeAfterDownload && !engineBusy {
                    showToast("Added \(only.name). Optimizing & adding to harnesses...", isError: false)
                    _ = await onboardAndSyncModel(only)
                } else {
                    showToast("Added \(only.name) — ready to optimize.", isError: false)
                }
            } else {
                showToast("Added model folder (\(added.count) new model(s)).", isError: false)
            }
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
        if hfDownloads.contains(where: { $0.repoId == repoId && $0.status == "downloading" }) {
            showToast("\(repoId) is already downloading.", isError: false)
            return
        }
        do {
            let resp = try await client.startHFDownload(repoId: repoId, keepAwake: keepAwakeDuringDownloads)
            hfDownloads.removeAll { $0.jobId == resp.download.jobId }
            hfDownloads.insert(resp.download, at: 0)
            showToast("Downloading \(repoId)...", isError: false)
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func cancelHFDownload(jobId: String) async {
        guard let client = apiClient else { return }
        do {
            _ = try await client.cancelHFDownload(jobId: jobId)
            hfDownloads = try await client.hfDownloads()
            showToast("Cancelled download.", isError: false)
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func runOptimizationPipeline(modelId: String? = nil) async {
        guard let client = apiClient, !isOptimizing else { return }
        let candidate = (modelId ?? activeEndpoint?.modelId ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !candidate.isEmpty else {
            showToast("Select a local or live model before optimizing.", isError: true)
            return
        }
        guard !enabledTechniqueIds.isEmpty else {
            showToast("Enable at least one optimization technique before applying.", isError: true)
            return
        }
        if enabledTechniqueIds.contains("metal_wired_limit") && needsWiredLimitBoost && !hasPromptedWiredLimitThisSession {
            _ = await applyMetalWiredLimit(interactive: false)
        }
        isOptimizing = true
        defer { isOptimizing = false }
        do {
            let resp = try await client.runOptimization(
                modelId: candidate,
                techniques: Array(enabledTechniqueIds),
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
            enabledTechniqueIds = Set(resp.optimization.techniques.filter(\.enabled).map(\.id))
            let status = resp.receipt.status
            if status == "verified", let probe = resp.receipt.probe, let ms = probe.latencyMs {
                let tps = probe.tokensPerSecond.map { String(format: " · %.1f tok/s", $0) } ?? ""
                showToast("Verified \(candidate): \(MetricFormatting.latencyMs(ms))\(tps).", isError: false)
                dashboardMode = .beforeAfter
            } else if status == "configured" {
                showToast("Saved optimization recipe for \(candidate).", isError: false)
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
