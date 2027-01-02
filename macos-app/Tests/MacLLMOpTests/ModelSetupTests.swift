import XCTest
@testable import MacLLMOpCore

private final class RedirectingURLProtocol: URLProtocol {
    private static let lock = NSLock()
    private static var count = 0

    static var requestCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return count
    }

    static func reset() {
        lock.lock()
        count = 0
        lock.unlock()
    }

    static func record() {
        lock.lock()
        count += 1
        lock.unlock()
    }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        Self.record()
        let response = HTTPURLResponse(
            url: request.url!,
            statusCode: 302,
            httpVersion: "HTTP/1.1",
            headerFields: ["Location": "http://127.0.0.1:18084/redirected"]
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

final class ModelSetupTests: XCTestCase {
    // MARK: - Fixture helpers

    private func decode<T: Decodable>(_ type: T.Type, _ object: [String: Any]) -> T {
        let data = try! JSONSerialization.data(withJSONObject: object)
        return try! JSONDecoder().decode(T.self, from: data)
    }

    private func makeEntry(
        id: String = "mlx-community/Qwen3.6-27B-4bit",
        name: String = "Qwen 3.6 27B",
        source: String = "local_disk",
        format: String = "mlx",
        quantization: String? = "4bit",
        path: String? = "/tmp/models/qwen",
        sizeGb: Double? = 16.0,
        fit: String = "comfortable",
        fitLabel: String = "Fits",
        live: Bool = false,
        baseUrl: String? = nil,
        isActive: Bool = false,
        profileVerified: Bool? = true,
        runtimeState: String? = "on_demand",
        capabilities: [String: Any]? = nil
    ) -> LocalModelEntry {
        var obj: [String: Any] = [
            "id": id, "name": name, "source": source, "format": format,
            "fit": fit, "fit_label": fitLabel, "live": live, "is_active": isActive,
        ]
        if let quantization { obj["quantization"] = quantization }
        if let path { obj["path"] = path }
        if let sizeGb { obj["size_gb"] = sizeGb }
        if let baseUrl { obj["base_url"] = baseUrl }
        if let profileVerified { obj["profile_verified"] = profileVerified }
        if let runtimeState { obj["runtime_state"] = runtimeState }
        if let capabilities { obj["capabilities"] = capabilities }
        return decode(LocalModelEntry.self, obj)
    }

    private func makeSnapshot(
        online: Bool = true,
        state: String? = "running_managed",
        activeRequests: Int? = 0,
        runtimePresent: Bool = true
    ) -> HardwareRuntimeSnapshot {
        var obj: [String: Any] = [
            "ojasrun_online": online,
            "ojasrun_url": "http://127.0.0.1:18084",
            "hardware": ["chip_name": "Apple M4 Max"],
            "backends": [],
        ]
        if runtimePresent {
            var runtime: [String: Any] = [:]
            if let state { runtime["state"] = state }
            if let activeRequests { runtime["active_requests"] = activeRequests }
            obj["runtime"] = runtime
        }
        return decode(HardwareRuntimeSnapshot.self, obj)
    }

    private func makePreflight(
        status: String,
        neededGb: Double? = 20,
        availableGb: Double? = 8,
        warnings: [String]? = nil,
        portConflict: String? = nil
    ) -> PreflightReport {
        var obj: [String: Any] = ["status": status]
        if let neededGb { obj["needed_gb"] = neededGb }
        if let availableGb { obj["estimated_available_gb"] = availableGb }
        if let warnings { obj["warnings"] = warnings }
        if let portConflict { obj["port_conflict"] = portConflict }
        return decode(PreflightReport.self, obj)
    }

    private func makeSyncResult(id: String, ok: Bool, skipped: Bool, message: String = "") -> HarnessSyncResultItem {
        decode(HarnessSyncResultItem.self, [
            "id": id, "ok": ok, "skipped": skipped, "message": message,
        ])
    }

    private func makeReport(
        ok: Bool = true,
        error: String? = nil,
        results: [HarnessSyncResultItem]? = nil
    ) -> HarnessSyncReport {
        var obj: [String: Any] = ["ok": ok]
        if let error { obj["error"] = error }
        if let results {
            let encoded = try! JSONSerialization.jsonObject(with: try! JSONEncoder().encode(results))
            obj["results"] = encoded
        }
        return decode(HarnessSyncReport.self, obj)
    }

    private func makeOnboard(
        ok: Bool = true,
        engineActivated: Bool? = true,
        blockedByPreflight: Bool = false,
        error: String? = nil,
        logTail: String? = nil,
        capabilities: [String: Any]? = nil,
        harnessSync: HarnessSyncReport? = nil,
        preflight: PreflightReport? = nil
    ) -> OnboardSyncResponse {
        var obj: [String: Any] = ["ok": ok, "blocked_by_preflight": blockedByPreflight]
        if let engineActivated { obj["engine_activated"] = engineActivated }
        if let error { obj["error"] = error }
        if let logTail { obj["log_tail"] = logTail }
        if let capabilities { obj["capabilities"] = capabilities }
        if let harnessSync {
            obj["harness_sync"] = try! JSONSerialization.jsonObject(with: try! JSONEncoder().encode(harnessSync))
        }
        if let preflight {
            obj["preflight"] = try! JSONSerialization.jsonObject(with: try! JSONEncoder().encode(preflight))
        }
        return decode(OnboardSyncResponse.self, obj)
    }

    private func makeEndpoint(
        modelId: String = "local-qwen",
        baseUrl: String = "http://127.0.0.1:18084/v1",
        source: String = "ojasrun",
        serveState: String? = "serving"
    ) -> ActiveEndpointInfo {
        var obj: [String: Any] = [
            "model_id": modelId, "base_url": baseUrl, "source": source, "active_techniques": [],
        ]
        if let serveState { obj["serve_state"] = serveState }
        return decode(ActiveEndpointInfo.self, obj)
    }

    private func makeDownloadJob(
        repoId: String,
        destDir: String,
        status: String = "completed"
    ) -> HFDownloadJob {
        decode(HFDownloadJob.self, [
            "job_id": "job-1", "repo_id": repoId, "status": status,
            "started_at": "", "dest_dir": destDir, "log_tail": "",
        ])
    }

    // MARK: - FIFO queue and dedup

    func testSetupQueueIsFIFODeduplicatedAndPreservesOrder() {
        var queue = ModelSetupQueue()
        let a1 = ModelSetupRequest(modelId: "Model/A", modelName: "A", source: .activation)
        let b1 = ModelSetupRequest(modelId: "Model/B", modelName: "B", source: .activation)
        let a2 = ModelSetupRequest(modelId: "model/a", modelName: "A renamed", path: "/tmp/a", source: .activation, force: true)
        XCTAssertTrue(queue.enqueue(a1))
        XCTAssertTrue(queue.enqueue(b1))
        XCTAssertFalse(queue.enqueue(a2))
        XCTAssertEqual(queue.count, 2)
        XCTAssertEqual(queue.items.map(\.modelId), ["Model/A", "Model/B"])
        // Duplicate enriches metadata in place without changing FIFO position.
        XCTAssertEqual(queue.first?.path, "/tmp/a")
        XCTAssertEqual(queue.first?.force, true)
        XCTAssertEqual(queue.first?.modelName, "A")
        let first = queue.dequeueFirst()
        XCTAssertEqual(first?.modelId, "Model/A")
        XCTAssertEqual(queue.dequeueFirst()?.modelId, "Model/B")
        XCTAssertNil(queue.dequeueFirst())
        XCTAssertTrue(queue.isEmpty)
    }

    func testRequeueFrontRestoresBusyJobToHead() {
        var queue = ModelSetupQueue()
        let a = ModelSetupRequest(modelId: "a", modelName: "a", source: .download)
        let b = ModelSetupRequest(modelId: "b", modelName: "b", source: .download)
        queue.enqueue(a)
        queue.enqueue(b)
        let popped = queue.dequeueFirst()!
        queue.requeueFront(popped)
        XCTAssertEqual(queue.items.map(\.id), ["a", "b"])
        XCTAssertEqual(queue.first?.enqueuedAt, a.enqueuedAt)
    }

    func testQueueBindingDownloadPreservesPositionAndIdentity() {
        var queue = ModelSetupQueue()
        let other = ModelSetupRequest(modelId: "Other/Model", modelName: "Other", source: .download)
        let dl = ModelSetupRequest(modelId: "Org/Repo-X", modelName: "Org/Repo-X", repoId: "Org/Repo-X", source: .download, enqueuedAt: Date(timeIntervalSince1970: 100))
        queue.enqueue(dl)
        queue.enqueue(other)
        let entry = makeEntry(id: "local-repo-x", name: "Repo X", path: "/tmp/models/repo-x")
        let rebound = queue.bindDownload(repoId: "org/repo-x", to: entry)
        XCTAssertEqual(rebound?.modelId, "local-repo-x")
        XCTAssertEqual(queue.items.map(\.modelId), ["local-repo-x", "Other/Model"])
        XCTAssertEqual(queue.first?.enqueuedAt, Date(timeIntervalSince1970: 100))
        XCTAssertFalse(queue.enqueue(ModelSetupRequest(modelId: "local-repo-x", modelName: "Repo X", source: .activation)))
        XCTAssertNil(queue.removeDownload(repoId: "missing/repo"))
        XCTAssertNotNil(queue.remove(id: "LOCAL-REPO-X"))
        XCTAssertEqual(queue.items.map(\.modelId), ["Other/Model"])
    }

    // MARK: - Precise download/library identity

    func testDownloadIdentityMatchesExactRepoOrUnambiguousPathOnly() {
        let qwen = makeEntry(id: "mlx-community/Qwen3.6-27B-4bit", path: "/tmp/store/qwen")
        let sub = makeEntry(id: "mlx-community/Qwen3.6-27B-4bit-extra", path: "/tmp/store/qwen/sub")
        let models = [qwen, sub]

        // Exact, case-insensitive repo match wins even if destDir differs.
        let exactJob = makeDownloadJob(repoId: "MLX-Community/qwen3.6-27b-4bit", destDir: "/somewhere/else")
        XCTAssertEqual(ModelSetupIdentity.matchDownload(exactJob, models: models)?.id, qwen.id)

        // No substring matching: a different repo with a shared prefix is not the same model.
        let prefixJob = makeDownloadJob(repoId: "mlx-community/Qwen3.6-27B", destDir: "/tmp/not-it")
        XCTAssertNil(ModelSetupIdentity.matchDownload(prefixJob, models: models))
        XCTAssertFalse(ModelSetupIdentity.isRepoInLibrary("mlx-community/Qwen3.6", models: [qwen]))

        // Multiple nested candidates under the same destination fail closed instead of picking one.
        let ambiguousJob = makeDownloadJob(repoId: "custom/repo", destDir: "/tmp/store")
        XCTAssertNil(ModelSetupIdentity.matchDownload(ambiguousJob, models: models))
        let ambiguousNestedJob = makeDownloadJob(repoId: "custom/repo", destDir: "/tmp/store/qwen")
        XCTAssertEqual(ModelSetupIdentity.matchDownload(ambiguousNestedJob, models: models)?.id, qwen.id)

        // An exact destination path resolves even when other models live below it.
        let exactPathJob = makeDownloadJob(repoId: "custom/repo", destDir: "/tmp/store/qwen")
        XCTAssertEqual(ModelSetupIdentity.matchDownload(exactPathJob, models: [qwen, sub])?.id, qwen.id)

        // A single nested candidate still resolves unambiguously.
        let singleNestedJob = makeDownloadJob(repoId: "custom/repo", destDir: "/tmp/store/qwen")
        XCTAssertEqual(ModelSetupIdentity.matchDownload(singleNestedJob, models: [sub])?.id, sub.id)

        // Sibling directory with a shared prefix is not a match.
        let siblingJob = makeDownloadJob(repoId: "custom/repo", destDir: "/tmp/store/qwen-2")
        XCTAssertNil(ModelSetupIdentity.matchDownload(siblingJob, models: [qwen]))
    }

    func testDownloadResolutionFailsClosedForMultipleCandidates() {
        let a = makeEntry(id: "org/model-a", path: "/tmp/downloads/shared/model-a")
        let b = makeEntry(id: "org/model-b", path: "/tmp/downloads/shared/model-b")
        let job = makeDownloadJob(repoId: "org/shared", destDir: "/tmp/downloads/shared")
        XCTAssertNil(ModelSetupIdentity.matchDownload(job, models: [a, b]))
        XCTAssertNil(ModelSetupIdentity.matchDownload(job, models: [b, a]))
        let exactRepo = makeDownloadJob(repoId: "ORG/MODEL-B", destDir: "/tmp/downloads/shared")
        XCTAssertEqual(ModelSetupIdentity.matchDownload(exactRepo, models: [a, b])?.id, b.id)
    }

    func testImportTargetsAreOnlyNewModelsInsideExactFolderOrDescendants() throws {
        let tempRoot = FileManager.default.temporaryDirectory.appendingPathComponent("model-setup-import-\(UUID().uuidString)")
        let selected = tempRoot.appendingPathComponent("selected")
        let selectedChild = selected.appendingPathComponent("nested/model")
        let siblingPrefix = tempRoot.appendingPathComponent("selected-other/model")
        let unrelated = tempRoot.appendingPathComponent("outside/model")
        let symlink = tempRoot.appendingPathComponent("selected-link")
        try FileManager.default.createDirectory(at: selectedChild, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: siblingPrefix, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: unrelated, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(at: symlink, withDestinationURL: selected)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let exact = makeEntry(id: "org/exact", path: selected.path)
        let descendant = makeEntry(id: "org/descendant", path: selectedChild.path)
        let existing = makeEntry(id: "org/existing", path: selectedChild.path)
        let sibling = makeEntry(id: "org/sibling", path: siblingPrefix.path)
        let outside = makeEntry(id: "org/outside", path: unrelated.path)
        let missingPath = makeEntry(id: "org/no-path", path: nil)
        let duplicate = makeEntry(id: "ORG/EXACT", path: selected.path)
        let models = [exact, descendant, existing, sibling, outside, missingPath, duplicate]

        let targets = ModelSetupIdentity.newImportTargets(
            models: models,
            previousIds: [existing.id],
            folder: selected.path
        )
        XCTAssertEqual(targets.map(\.id), ["org/exact", "org/descendant"])

        // A symlinked selection resolves to the real folder and includes only its descendants.
        let symlinkTargets = ModelSetupIdentity.newImportTargets(
            models: [exact, descendant, sibling, outside],
            previousIds: [],
            folder: symlink.path
        )
        XCTAssertEqual(Set(symlinkTargets.map(\.id)), ["org/exact", "org/descendant"])

        // Exact path matching and descendant matching share the same boundary rules.
        XCTAssertTrue(ModelSetupIdentity.isExactFolderOrDescendant(path: selected.path, folder: symlink.path))
        XCTAssertTrue(ModelSetupIdentity.isExactFolderOrDescendant(path: selectedChild.path, folder: symlink.path))
        XCTAssertFalse(ModelSetupIdentity.isExactFolderOrDescendant(path: siblingPrefix.path, folder: selected.path))
        XCTAssertFalse(ModelSetupIdentity.isExactFolderOrDescendant(path: unrelated.path, folder: selected.path))
    }

    func testAutomaticSetupSkipsSpeechEmbeddingHelperAndUnsupportedModels() {
        let conversational = makeEntry(id: "mlx-community/Qwen3.6-27B-4bit", name: "Qwen 3.6 27B")
        let speech = makeEntry(id: "openai/whisper-large", name: "Whisper Large")
        let embedding = makeEntry(id: "BAAI/bge-small-en", name: "bge-small-en")
        let helper = makeEntry(id: "local/fast-helper", name: "Fast Helper")
        let unsupported = makeEntry(id: "org/big-model", name: "Big Model", fit: "unsupported")
        let capabilityUnsupported = makeEntry(
            id: "org/text-unsupported",
            name: "Text Unsupported",
            capabilities: ["text": "unsupported"]
        )
        let speechCapability = makeEntry(
            id: "org/custom-audio",
            name: "Custom Audio",
            capabilities: ["audio": true]
        )

        XCTAssertNil(ModelAutoSetupPolicy.skipReason(for: conversational))
        XCTAssertTrue(ModelAutoSetupPolicy.shouldAutoSetup(conversational))
        XCTAssertEqual(ModelAutoSetupPolicy.skipReason(for: speech), .asset(.speech))
        XCTAssertEqual(ModelAutoSetupPolicy.skipReason(for: embedding), .asset(.embedding))
        XCTAssertEqual(ModelAutoSetupPolicy.skipReason(for: helper), .asset(.helper))
        XCTAssertEqual(ModelAutoSetupPolicy.skipReason(for: unsupported), .unsupported)
        XCTAssertEqual(ModelAutoSetupPolicy.skipReason(for: capabilityUnsupported), .unsupported)
        XCTAssertEqual(ModelAutoSetupPolicy.skipReason(for: speechCapability), .asset(.speech))

        for entry in [speech, embedding, helper, unsupported, capabilityUnsupported, speechCapability] {
            XCTAssertFalse(ModelAutoSetupPolicy.shouldAutoSetup(entry))
            XCTAssertNotNil(ModelAutoSetupPolicy.skipReason(for: entry)?.noticeText)
        }
    }

    func testResolveEntryUsesExactPathOrExactIDThenRepo() {
        let a = makeEntry(id: "model-a", path: "/tmp/models/a")
        let b = makeEntry(id: "model-b", path: "/tmp/models/b")
        let models = [a, b]
        let byPath = ModelSetupRequest(modelId: "placeholder", modelName: "x", path: "/tmp/./models/b", source: .imported)
        XCTAssertEqual(ModelSetupIdentity.resolveEntry(for: byPath, models: models)?.id, "model-b")
        let byId = ModelSetupRequest(modelId: "MODEL-A", modelName: "x", source: .activation)
        XCTAssertEqual(ModelSetupIdentity.resolveEntry(for: byId, models: models)?.id, "model-a")
        let missing = ModelSetupRequest(modelId: "model-c", modelName: "x", source: .activation)
        XCTAssertNil(ModelSetupIdentity.resolveEntry(for: missing, models: models))
    }

    // MARK: - Per-model results, reset-on-retry and force policy

    func testResultStoreIsModelSpecificAndClearsStaleRetryOutcome() {
        var store = ModelSetupResultStore()
        let blocked = makePreflight(status: "block", warnings: ["Not enough memory"])
        store.recordPreflight(blocked, for: "Model/A")
        store.recordError("activation failed for A", for: "Model/A")
        let resA = makeOnboard(ok: false, engineActivated: false, error: "boom A")
        store.recordOnboardResult(resA, for: "Model/A")

        XCTAssertTrue(store.hasBlockedPreflight(for: "model/a"))
        XCTAssertFalse(store.hasBlockedPreflight(for: "Model/B"))
        XCTAssertNil(store.onboardResult(for: "Model/B"))
        XCTAssertNil(store.error(for: "Model/B"))
        XCTAssertEqual(store.error(for: "model/a"), "boom A")

        // Retry clears the previous outcome for this model only; its preflight record stays usable.
        store.recordError("B error", for: "Model/B")
        store.clearForRetry(modelId: "MODEL/A")
        XCTAssertNil(store.onboardResult(for: "Model/A"))
        XCTAssertNil(store.error(for: "Model/A"))
        XCTAssertTrue(store.hasBlockedPreflight(for: "Model/A"))
        XCTAssertEqual(store.error(for: "Model/B"), "B error")

        // Recording a successful onboard result for B does not replace A's preflight.
        let resB = makeOnboard(ok: true, engineActivated: true)
        store.recordOnboardResult(resB, for: "Model/B")
        XCTAssertNotNil(store.onboardResult(for: "Model/B"))
        XCTAssertNil(store.onboardResult(for: "Model/A"))
        store.clear(modelId: "Model/A")
        XCTAssertFalse(store.hasBlockedPreflight(for: "Model/A"))
        XCTAssertNotNil(store.onboardResult(for: "Model/B"))
    }

    func testForceOnlyAllowedForSameBlockedModel() {
        let blockedA = makePreflight(status: "block", warnings: ["Needs 20 GB, only 8 GB available"])
        let okB = makePreflight(status: "ok")
        let preflights = ["Model/A": blockedA, "Model/B": okB]
        XCTAssertTrue(ModelSetupForcePolicy.canForce(modelId: "Model/A", lastPreflightByModelId: preflights, lastOnboardByModelId: [:]))
        XCTAssertFalse(ModelSetupForcePolicy.canForce(modelId: "Model/B", lastPreflightByModelId: preflights, lastOnboardByModelId: [:]))
        XCTAssertFalse(ModelSetupForcePolicy.canForce(modelId: "Model/C", lastPreflightByModelId: preflights, lastOnboardByModelId: [:]))

        let blockedOnboard = makeOnboard(ok: false, engineActivated: false, blockedByPreflight: true, error: "blocked")
        XCTAssertTrue(ModelSetupForcePolicy.canForce(modelId: "Model/C", lastPreflightByModelId: [:], lastOnboardByModelId: ["Model/C": blockedOnboard]))
        XCTAssertFalse(ModelSetupForcePolicy.canForce(modelId: "Model/A", lastPreflightByModelId: [:], lastOnboardByModelId: ["Model/C": blockedOnboard]))
        XCTAssertTrue(ModelSetupForcePolicy.canForce(modelId: "Model/A", preflight: blockedA, onboardResult: nil))
        XCTAssertFalse(ModelSetupForcePolicy.canForce(modelId: "Model/B", preflight: nil, onboardResult: blockedOnboard))
    }

    // MARK: - Busy classification and queue gate

    func testBusyClassifierHandles409AndEngineMessages() {
        XCTAssertTrue(ModelSetupBusyClassifier.isBusy(statusCode: 409, message: "conflict"))
        XCTAssertTrue(ModelSetupBusyClassifier.isBusy(statusCode: nil, message: "Another model activation is already in progress"))
        XCTAssertTrue(ModelSetupBusyClassifier.isBusy(statusCode: nil, message: "engine is busy right now"))
        XCTAssertFalse(ModelSetupBusyClassifier.isBusy(statusCode: 400, message: "invalid model path"))
        XCTAssertTrue(ModelSetupBusyClassifier.isBusy(HarnessAPIClient.APIError.serverError(409, "busy")))
        XCTAssertFalse(ModelSetupBusyClassifier.isBusy(HarnessAPIClient.APIError.serverError(422, "bad request")))
    }

    func testReturnedFailureBusyDetailIsClassifiedWithoutThrown409() {
        XCTAssertTrue(ModelSetupBusyClassifier.isBusyReturnedFailure(
            ok: false,
            detail: "Another model activation is already in progress"
        ))
        XCTAssertTrue(ModelSetupBusyClassifier.isBusyReturnedFailure(
            ok: false,
            detail: "engine is busy right now"
        ))
        XCTAssertFalse(ModelSetupBusyClassifier.isBusyReturnedFailure(ok: true, detail: "engine is busy"))
        XCTAssertFalse(ModelSetupBusyClassifier.isBusyReturnedFailure(ok: false, detail: "invalid model path"))
        XCTAssertFalse(ModelSetupBusyClassifier.isBusyReturnedFailure(ok: false, detail: nil))
    }

    func testRuntimeAvailabilityAndQueueGateStayConservative() {
        XCTAssertEqual(RuntimeAvailability.evaluate(nil), .unknown)
        XCTAssertEqual(RuntimeAvailability.evaluate(makeSnapshot(online: false)), .unknown)
        XCTAssertEqual(RuntimeAvailability.evaluate(makeSnapshot(runtimePresent: false)), .unknown)
        XCTAssertEqual(RuntimeAvailability.evaluate(makeSnapshot(state: "stopped")), .idle)
        XCTAssertEqual(RuntimeAvailability.evaluate(makeSnapshot(state: "starting")), .busy)
        XCTAssertEqual(RuntimeAvailability.evaluate(makeSnapshot(state: "running_managed", activeRequests: 2)), .busy)
        XCTAssertEqual(RuntimeAvailability.evaluate(makeSnapshot(state: "running_managed", activeRequests: 0)), .idle)
        XCTAssertEqual(RuntimeAvailability.evaluate(makeSnapshot(state: "running_managed", activeRequests: nil)), .unknown)
        XCTAssertEqual(RuntimeAvailability.evaluate(makeSnapshot(state: "unexpected")), .unknown)

        let idle = makeSnapshot(state: "stopped")
        let busy = makeSnapshot(state: "running_managed", activeRequests: 1)
        XCTAssertTrue(ModelSetupQueueGate.canDrain(runtime: idle, isBusy: false, isQueueEmpty: false))
        XCTAssertFalse(ModelSetupQueueGate.canDrain(runtime: idle, isBusy: true, isQueueEmpty: false))
        XCTAssertFalse(ModelSetupQueueGate.canDrain(runtime: busy, isBusy: false, isQueueEmpty: false))
        XCTAssertFalse(ModelSetupQueueGate.canDrain(runtime: nil, isBusy: false, isQueueEmpty: false))
        XCTAssertFalse(ModelSetupQueueGate.canDrain(runtime: idle, isBusy: false, isQueueEmpty: true))
        XCTAssertTrue(ModelSetupQueueGate.waitingDetail(runtime: idle, isBusy: false).contains("Queued"))
        XCTAssertTrue(ModelSetupQueueGate.waitingDetail(runtime: busy, isBusy: false).lowercased().contains("busy"))
        XCTAssertTrue(ModelSetupQueueGate.waitingDetail(runtime: nil, isBusy: false).lowercased().contains("waiting"))
    }

    // MARK: - Honest sync reporting

    func testSyncSummaryNeverClaimsSuccessWhenAllSkippedOrFailed() {
        let allSkipped = ModelSetupSyncSummary(report: makeReport(ok: true, results: [
            makeSyncResult(id: "opencode", ok: false, skipped: true, message: "not connected"),
            makeSyncResult(id: "codex", ok: false, skipped: true, message: "not connected"),
        ]))
        XCTAssertTrue(allSkipped.wasReported)
        XCTAssertTrue(allSkipped.allSkipped)
        XCTAssertEqual(allSkipped.syncedCount, 0)
        XCTAssertEqual(allSkipped.skippedCount, 2)
        XCTAssertFalse(allSkipped.didSyncAny)
        XCTAssertFalse(allSkipped.isFullSuccess)
        XCTAssertTrue(allSkipped.needsAttention)
        XCTAssertTrue(allSkipped.toastIsError)
        XCTAssertTrue(allSkipped.badgeTone == "warning")
        XCTAssertFalse(allSkipped.badgeLabel.contains("Activated & Synced"))
        XCTAssertFalse(allSkipped.toastMessage.contains("Synced 0"))
        let toastSkipped = allSkipped.onboardingToast(modelName: "Qwen")
        XCTAssertTrue(toastSkipped.isError)
        XCTAssertFalse(toastSkipped.message.contains("optimized, verified & synced to harnesses"))

        let allFailed = ModelSetupSyncSummary(report: makeReport(ok: true, results: [
            makeSyncResult(id: "opencode", ok: false, skipped: false, message: "write failed"),
        ]))
        XCTAssertEqual(allFailed.failedCount, 1)
        XCTAssertEqual(allFailed.syncedCount, 0)
        XCTAssertFalse(allFailed.isFullSuccess)
        XCTAssertTrue(allFailed.needsAttention)
        XCTAssertTrue(allFailed.toastIsError)
        XCTAssertEqual(allFailed.badgeTone, "danger")
        XCTAssertFalse(allFailed.badgeLabel.contains("Activated & Synced"))

        let full = ModelSetupSyncSummary(report: makeReport(ok: true, results: [
            makeSyncResult(id: "opencode", ok: true, skipped: false, message: "synced"),
        ]))
        XCTAssertTrue(full.isFullSuccess)
        XCTAssertFalse(full.needsAttention)
        XCTAssertFalse(full.toastIsError)
        XCTAssertEqual(full.badgeLabel, "Activated & Synced")
        XCTAssertEqual(full.badgeTone, "verified")
        XCTAssertFalse(full.onboardingToast(modelName: "Qwen").isError)

        let partial = ModelSetupSyncSummary(report: makeReport(ok: true, results: [
            makeSyncResult(id: "opencode", ok: true, skipped: false, message: "synced"),
            makeSyncResult(id: "codex", ok: false, skipped: true, message: "not connected"),
        ]))
        XCTAssertEqual(partial.syncedCount, 1)
        XCTAssertEqual(partial.skippedCount, 1)
        XCTAssertFalse(partial.isFullSuccess)
        XCTAssertTrue(partial.needsAttention)
        XCTAssertEqual(partial.badgeLabel, "Engine OK · Some Skipped")

        let nilReport = ModelSetupSyncSummary(report: nil)
        XCTAssertFalse(nilReport.wasReported)
        XCTAssertTrue(nilReport.needsAttention)
        XCTAssertTrue(nilReport.toastIsError)
        XCTAssertFalse(nilReport.isFullSuccess)

        let reportError = ModelSetupSyncSummary(report: makeReport(ok: false, error: "bridge unavailable", results: []))
        XCTAssertTrue(reportError.needsAttention)
        XCTAssertTrue(reportError.toastIsError)
        XCTAssertEqual(reportError.detailText, "bridge unavailable")
    }

    // MARK: - Progress transitions and retry semantics

    func testInitialProgressDoesNotFabricateCompletedStages() {
        let request = ModelSetupRequest(modelId: "m", modelName: "M", source: .download)
        let pending = ModelSetupProgress.initial(request: request, filesReady: false)
        XCTAssertEqual(pending.state, .queued)
        XCTAssertEqual(pending.stage(.modelFiles)?.state, .pending)
        XCTAssertEqual(pending.stage(.memoryCheck)?.state, .pending)
        XCTAssertEqual(pending.stage(.optimizeVerify)?.state, .pending)
        XCTAssertEqual(pending.stage(.harnessSync)?.state, .pending)
        XCTAssertTrue(pending.canCancel)
        XCTAssertEqual(pending.title, "Setting up M")

        let filesReady = ModelSetupProgress.initial(request: request, filesReady: true)
        XCTAssertEqual(filesReady.stage(.modelFiles)?.state, .completed)
        XCTAssertEqual(filesReady.stage(.modelFiles)?.detail, "Download completed")
        XCTAssertEqual(filesReady.stage(.memoryCheck)?.state, .pending)
    }

    func testProgressBlockedPreflightThenRetryFromFailedStage() {
        let request = ModelSetupRequest(modelId: "m", modelName: "M", source: .download)
        var progress = ModelSetupProgress.initial(request: request, filesReady: true)
        progress.beginPreflight()
        XCTAssertEqual(progress.state, .running)
        XCTAssertEqual(progress.stage(.memoryCheck)?.state, .inProgress)
        let blocked = progress.applyPreflightReport(makePreflight(status: "block", neededGb: 20, availableGb: 8, warnings: ["Needs 20.0 GB"]))
        XCTAssertTrue(blocked)
        XCTAssertEqual(progress.state, .blocked)
        XCTAssertEqual(progress.stage(.memoryCheck)?.state, .failed)
        XCTAssertEqual(progress.stage(.optimizeVerify)?.state, .pending)
        XCTAssertEqual(progress.stage(.harnessSync)?.state, .pending)
        XCTAssertTrue(progress.errorMessage?.contains("Needs 20.0 GB") ?? false)
        XCTAssertFalse(progress.canCancel)
        XCTAssertNil(progress.progressText)

        progress.logTail = "previous engine log"
        let retried = ModelSetupProgress.retry(from: progress, request: request)
        XCTAssertEqual(retried.state, .queued)
        XCTAssertEqual(retried.stage(.modelFiles)?.state, .completed)
        XCTAssertEqual(retried.stage(.memoryCheck)?.state, .pending)
        XCTAssertEqual(retried.stage(.optimizeVerify)?.state, .pending)
        XCTAssertEqual(retried.stage(.harnessSync)?.state, .pending)
        XCTAssertNil(retried.errorMessage)
        XCTAssertEqual(retried.logTail, "previous engine log")
        XCTAssertTrue(retried.statusDetail?.contains("Retrying from") ?? false)
    }

    func testProgressPassThenSyncFailureThenRetrySyncPreservesSuccessfulStages() {
        let request = ModelSetupRequest(modelId: "m", modelName: "M", source: .activation)
        var progress = ModelSetupProgress.initial(request: request, filesReady: true)
        progress.beginPreflight()
        XCTAssertFalse(progress.applyPreflightReport(makePreflight(status: "ok")))
        XCTAssertEqual(progress.stage(.memoryCheck)?.state, .completed)

        progress.beginOptimizeVerify()
        XCTAssertEqual(progress.stage(.optimizeVerify)?.state, .inProgress)
        let res = makeOnboard(
            ok: true,
            engineActivated: true,
            capabilities: ["text": "verified", "tools": ["status": "verified"]],
            harnessSync: makeReport(ok: true, results: [
                makeSyncResult(id: "opencode", ok: false, skipped: true, message: "not connected"),
            ])
        )
        progress.applyOnboardResult(res)
        XCTAssertEqual(progress.state, .needsAttention)
        XCTAssertEqual(progress.stage(.optimizeVerify)?.state, .completed)
        XCTAssertEqual(progress.stage(.optimizeVerify)?.detail, "Text generation verified · Tool calling verified")
        XCTAssertEqual(progress.stage(.harnessSync)?.state, .skipped)
        XCTAssertTrue(progress.errorMessage?.contains("skipped") ?? false)
        XCTAssertTrue(progress.statusDetail?.contains("skipped") ?? false)

        let retried = ModelSetupProgress.retry(from: progress, request: request)
        XCTAssertEqual(retried.stage(.modelFiles)?.state, .completed)
        XCTAssertEqual(retried.stage(.memoryCheck)?.state, .completed)
        XCTAssertEqual(retried.stage(.optimizeVerify)?.state, .completed)
        XCTAssertEqual(retried.stage(.harnessSync)?.state, .pending)
        XCTAssertNil(retried.errorMessage)
    }

    func testProgressActivationFailureAndBlockedOnboardAreHonest() {
        let request = ModelSetupRequest(modelId: "m", modelName: "M", source: .activation)
        var failed = ModelSetupProgress.initial(request: request, filesReady: true)
        failed.beginOptimizeVerify()
        failed.applyOnboardResult(makeOnboard(ok: false, engineActivated: false, error: "engine crashed", logTail: "trace"))
        XCTAssertEqual(failed.state, .failed)
        XCTAssertEqual(failed.stage(.optimizeVerify)?.state, .failed)
        XCTAssertEqual(failed.stage(.harnessSync)?.state, .skipped)
        XCTAssertEqual(failed.errorMessage, "engine crashed")
        XCTAssertEqual(failed.logTail, "trace")

        var blocked = ModelSetupProgress.initial(request: request, filesReady: true)
        blocked.beginOptimizeVerify()
        blocked.applyOnboardResult(makeOnboard(ok: false, engineActivated: false, blockedByPreflight: true, error: "not enough memory"))
        XCTAssertEqual(blocked.state, .blocked)
        XCTAssertEqual(blocked.stage(.optimizeVerify)?.state, .blocked)
        XCTAssertEqual(blocked.stage(.harnessSync)?.state, .skipped)
        XCTAssertEqual(blocked.errorMessage, "not enough memory")

        var ready = ModelSetupProgress.initial(request: request, filesReady: true)
        ready.beginOptimizeVerify()
        ready.applyOnboardResult(makeOnboard(ok: true, engineActivated: true, harnessSync: makeReport(ok: true, results: [
            makeSyncResult(id: "opencode", ok: true, skipped: false, message: "synced"),
        ])))
        XCTAssertEqual(ready.state, .ready)
        XCTAssertEqual(ready.stage(.harnessSync)?.state, .completed)
        XCTAssertEqual(ready.summaryText, "Ready to use")
        XCTAssertNil(ready.errorMessage)
    }

    func testCancellationAndFailureKeepCompletedStages() {
        let request = ModelSetupRequest(modelId: "m", modelName: "M", source: .activation)
        var progress = ModelSetupProgress.initial(request: request, filesReady: true)
        progress.beginPreflight()
        progress.markCancelled(reason: "Cancelled after memory check")
        XCTAssertEqual(progress.state, .cancelled)
        XCTAssertEqual(progress.stage(.modelFiles)?.state, .completed)
        XCTAssertEqual(progress.stage(.memoryCheck)?.state, .skipped)
        XCTAssertFalse(progress.canCancel)

        var failed = ModelSetupProgress.initial(request: request, filesReady: true)
        failed.markRunning()
        failed.markFailed(error: "preflight request failed", stage: .memoryCheck)
        XCTAssertEqual(failed.state, .failed)
        XCTAssertEqual(failed.stage(.modelFiles)?.state, .completed)
        XCTAssertEqual(failed.stage(.memoryCheck)?.state, .failed)
        XCTAssertEqual(failed.errorMessage, "preflight request failed")
        XCTAssertNil(failed.progressText)
    }

    // MARK: - Built-in Test Model guard and parsing

    func testTestModelGuardAllowsOnlyLocalLoopbackServingEndpoint() {
        XCTAssertNotNil(ModelTestEndpointGuard.rejectionReason(for: nil))
        XCTAssertNil(ModelTestEndpointGuard.rejectionReason(for: makeEndpoint()))
        XCTAssertTrue(ModelTestEndpointGuard.isAllowed(makeEndpoint(baseUrl: "http://localhost:18084/v1")))

        XCTAssertNotNil(ModelTestEndpointGuard.rejectionReason(for: makeEndpoint(source: "cloud")))
        XCTAssertNotNil(ModelTestEndpointGuard.rejectionReason(for: makeEndpoint(source: "openrouter")))
        XCTAssertNotNil(ModelTestEndpointGuard.rejectionReason(for: makeEndpoint(baseUrl: "https://api.example.com/v1", source: "ojasrun")))
        XCTAssertNotNil(ModelTestEndpointGuard.rejectionReason(for: makeEndpoint(serveState: "pending_serve")))
        XCTAssertNotNil(ModelTestEndpointGuard.rejectionReason(for: makeEndpoint(serveState: "none")))
        XCTAssertNil(ModelTestEndpointGuard.rejectionReason(for: makeEndpoint(serveState: nil)))
        XCTAssertNotNil(ModelTestEndpointGuard.rejectionReason(for: makeEndpoint(modelId: "  ")))
    }

    func testTestModelRequestIsLoopbackOnlyWithNoFailover() throws {
        let endpoint = makeEndpoint(modelId: "qwen-local")
        let built = try ModelTestRequestBuilder.makeRequest(endpoint: endpoint, prompt: "ping", maxTokens: 12).get()
        XCTAssertEqual(built.url?.absoluteString, "http://127.0.0.1:18084/v1/chat/completions")
        XCTAssertEqual(built.httpMethod, "POST")
        XCTAssertEqual(built.value(forHTTPHeaderField: ModelTestRequestBuilder.localOnlyHeader), "true")
        let body = try XCTUnwrap(built.httpBody)
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: body) as? [String: Any])
        XCTAssertEqual(json["model"] as? String, "qwen-local")
        XCTAssertEqual(json["stream"] as? Bool, false)
        let messages = try XCTUnwrap(json["messages"] as? [[String: Any]])
        XCTAssertEqual(messages.first?["content"] as? String, "ping")

        let cloud = makeEndpoint(source: "cloud")
        XCTAssertThrowsError(try ModelTestRequestBuilder.makeRequest(endpoint: cloud, prompt: "ping").get())
        let nonLoopback = makeEndpoint(baseUrl: "https://example.com/v1")
        XCTAssertThrowsError(try ModelTestRequestBuilder.makeRequest(endpoint: nonLoopback, prompt: "ping").get())
    }

    func testTestModelParserRefusesFallbackAndReportsErrorsHonestly() {
        let fallback = ModelTestResponseParser.parse(
            data: Data("{\"choices\":[{\"message\":{\"content\":\"hi\"}}]}".utf8),
            statusCode: 200, fallbackHeader: true, latencyMs: 10,
            prompt: "ping", modelId: "qwen"
        )
        XCTAssertFalse(fallback.ok)
        XCTAssertTrue(fallback.error?.lowercased().contains("fallback") ?? false)

        let ok = ModelTestResponseParser.parse(
            data: Data("{\"choices\":[{\"message\":{\"content\":\" pong \"}}],\"usage\":{\"completion_tokens\":5}}".utf8),
            statusCode: 200, fallbackHeader: false, latencyMs: 1000,
            prompt: "ping", modelId: "qwen"
        )
        XCTAssertTrue(ok.ok)
        XCTAssertEqual(ok.reply, "pong")
        XCTAssertEqual(ok.completionTokens, 5)
        XCTAssertEqual(ok.tokensPerSecond ?? 0, 5.0, accuracy: 0.001)
        XCTAssertTrue(ok.isLocalOnly)

        let empty = ModelTestResponseParser.parse(
            data: Data("{\"choices\":[{\"message\":{\"content\":\"  \"}}]}".utf8),
            statusCode: 200, fallbackHeader: false, latencyMs: 10,
            prompt: "ping", modelId: "qwen"
        )
        XCTAssertFalse(empty.ok)

        let httpError = ModelTestResponseParser.parse(
            data: Data("{\"error\":{\"message\":\"model not loaded\"}}".utf8),
            statusCode: 503, fallbackHeader: false, latencyMs: 10,
            prompt: "ping", modelId: "qwen"
        )
        XCTAssertFalse(httpError.ok)
        XCTAssertEqual(httpError.error, "model not loaded")

        let garbage = ModelTestResponseParser.parse(
            data: Data("not json".utf8),
            statusCode: 200, fallbackHeader: false, latencyMs: 10,
            prompt: "ping", modelId: "qwen"
        )
        XCTAssertFalse(garbage.ok)
        XCTAssertNotNil(garbage.error)
    }

    // MARK: - Capabilities, lifecycle, actions and library organization

    func testCapabilitySummaryUsesOnlyReportedStatuses() {
        let capabilities: [String: JSONValue] = [
            "text": .string("verified"),
            "tools": .object(["status": .string("verified")]),
            "vision": .string("unsupported"),
            "health": .object(["ok": .bool(false)]),
            "latency_hint": .object(["latency_ms": .number(250)]),
        ]
        let summary = ModelCapabilitySummary(
            capabilities: capabilities,
            configuredContext: 32768
        )
        XCTAssertEqual(summary.textStatus, ModelCapabilitySummary.Status.verified)
        XCTAssertEqual(summary.toolsStatus, ModelCapabilitySummary.Status.verified)
        XCTAssertEqual(summary.visionStatus, ModelCapabilitySummary.Status.unsupported)
        XCTAssertEqual(summary.entry("health")?.status, ModelCapabilitySummary.Status.failed)
        XCTAssertEqual(summary.verifiedLabels, ["Text generation", "Tool calling"])
        XCTAssertEqual(summary.verifiedSummaryText, "Text generation verified · Tool calling verified")
        XCTAssertEqual(summary.configuredContextTokens, 32768)
        XCTAssertEqual(summary.entry("latency_hint")?.detail, "250 ms")
        XCTAssertTrue(ModelCapabilitySummary(capabilities: [:]).isEmpty)
        let skippedSummary = ModelCapabilitySummary(capabilities: ["text": .string("skipped")])
        XCTAssertNil(skippedSummary.verifiedSummaryText)
        XCTAssertEqual(skippedSummary.textStatus, ModelCapabilitySummary.Status.skipped)
    }

    func testLifecycleAndPrimaryActionMapping() {
        let needsSetup = makeEntry(id: "needs-setup", profileVerified: false, runtimeState: nil)
        let ready = makeEntry(id: "ready", isActive: false, profileVerified: true, runtimeState: "on_demand")
        let activeReady = makeEntry(id: "active-ready", isActive: true, profileVerified: true, runtimeState: "on_demand")
        let running = makeEntry(id: "running", live: true, isActive: false, profileVerified: true, runtimeState: "running")
        let runningActive = makeEntry(id: "running-active", live: true, isActive: true, profileVerified: true, runtimeState: "running")
        let unsupported = makeEntry(id: "unsupported", fit: "unsupported", profileVerified: false, runtimeState: nil)

        XCTAssertEqual(ModelLifecycleClassifier.status(for: needsSetup, progress: nil), .needsSetup)
        XCTAssertEqual(ModelLifecycleClassifier.status(for: ready, progress: nil), .ready)
        XCTAssertEqual(ModelLifecycleClassifier.status(for: activeReady, progress: nil), .active)
        XCTAssertEqual(ModelLifecycleClassifier.status(for: running, progress: nil), .running)
        XCTAssertEqual(ModelLifecycleClassifier.status(for: runningActive, progress: nil), .running)
        XCTAssertEqual(ModelLifecycleClassifier.status(for: unsupported, progress: nil), .unsupported)

        let request = ModelSetupRequest(modelId: "ready", modelName: "Ready", source: .activation)
        var queued = ModelSetupProgress.initial(request: request, filesReady: true)
        XCTAssertEqual(ModelLifecycleClassifier.status(for: ready, progress: queued), .queued)
        queued.markRunning()
        XCTAssertEqual(ModelLifecycleClassifier.status(for: ready, progress: queued), .optimizing)
        queued.setStage(.modelFiles, state: .failed, detail: "x")
        queued.markFailed(error: "x", stage: .memoryCheck)
        XCTAssertEqual(ModelLifecycleClassifier.status(for: ready, progress: queued), .needsAttention)
        var readyProgress = ModelSetupProgress.initial(request: request, filesReady: true)
        readyProgress.state = .ready
        XCTAssertEqual(ModelLifecycleClassifier.status(for: ready, progress: readyProgress), .ready)
        XCTAssertEqual(ModelLifecycleClassifier.status(for: activeReady, progress: readyProgress), .active)

        XCTAssertEqual(ModelPrimaryActionResolver.primaryAction(for: needsSetup, progress: nil), .optimizeAndAdd)
        XCTAssertEqual(ModelPrimaryActionResolver.primaryAction(for: ready, progress: nil), .activate)
        XCTAssertEqual(ModelPrimaryActionResolver.primaryAction(for: activeReady, progress: nil), .activate)
        XCTAssertEqual(ModelPrimaryActionResolver.primaryAction(for: runningActive, progress: nil), .testModel)
        XCTAssertEqual(ModelPrimaryActionResolver.primaryAction(for: running, progress: nil), .activate)
        XCTAssertEqual(ModelPrimaryActionResolver.primaryAction(for: unsupported, progress: nil), .viewCompatibility)

        let allSkippedOnboard = makeOnboard(ok: true, engineActivated: true, harnessSync: makeReport(ok: true, results: [
            makeSyncResult(id: "opencode", ok: false, skipped: true, message: "not connected"),
        ]))
        XCTAssertEqual(ModelPrimaryActionResolver.primaryAction(for: ready, progress: nil, onboarding: allSkippedOnboard), .retrySync)
        XCTAssertTrue(ModelLifecycleClassifier.syncNeedsAttention(report: allSkippedOnboard.harnessSync))
        XCTAssertFalse(ModelLifecycleClassifier.syncNeedsAttention(report: makeReport(ok: true, results: [
            makeSyncResult(id: "opencode", ok: true, skipped: false, message: "synced"),
        ])))

        let queuedProgress = ModelSetupProgress.initial(request: request, filesReady: true)
        XCTAssertEqual(ModelPrimaryActionResolver.primaryAction(for: ready, progress: queuedProgress), .viewQueue)
        var failedProgress = ModelSetupProgress.initial(request: request, filesReady: true)
        failedProgress.markFailed(error: "x", stage: .memoryCheck)
        XCTAssertEqual(ModelPrimaryActionResolver.primaryAction(for: ready, progress: failedProgress), .retrySetup)
        var syncProgress = ModelSetupProgress.initial(request: request, filesReady: true)
        syncProgress.applySyncSummary(ModelSetupSyncSummary(report: makeReport(ok: true, results: [
            makeSyncResult(id: "opencode", ok: false, skipped: true, message: "not connected"),
        ])))
        XCTAssertEqual(ModelPrimaryActionResolver.primaryAction(for: ready, progress: syncProgress), .retrySync)
        XCTAssertEqual(ModelPrimaryActionResolver.primaryAction(for: ready, progress: nil, isDownloading: true), .viewQueue)
    }

    func testHistoricalSetupReadyShowsReadyWhenNotActive() {
        let historical = makeEntry(id: "historical-ready", isActive: false, profileVerified: true, runtimeState: "verified")
        let request = ModelSetupRequest(modelId: historical.id, modelName: historical.name, source: .activation)
        var progress = ModelSetupProgress.initial(request: request, filesReady: true)
        progress.state = .ready
        XCTAssertEqual(ModelLifecycleClassifier.status(for: historical, progress: progress), .ready)
    }

    func testHistoricalSetupReadyShowsActiveOnlyWhenModelIsActive() {
        let active = makeEntry(id: "active-ready", isActive: true, profileVerified: true, runtimeState: "verified")
        let request = ModelSetupRequest(modelId: active.id, modelName: active.name, source: .activation)
        var progress = ModelSetupProgress.initial(request: request, filesReady: true)
        progress.state = .ready
        XCTAssertEqual(ModelLifecycleClassifier.status(for: active, progress: progress), .active)
    }

    func testReadinessRequiresProfileVerifiedNotOnDemandRuntimeState() {
        let unverifiedOnDemand = makeEntry(id: "unverified", isActive: false, profileVerified: false, runtimeState: "on_demand")
        let verifiedOnDemand = makeEntry(id: "verified", isActive: false, profileVerified: true, runtimeState: "on_demand")
        let verifiedActive = makeEntry(id: "verified-active", isActive: true, profileVerified: true, runtimeState: "verified")
        let unknownVerification = makeEntry(id: "unknown", isActive: false, profileVerified: nil, runtimeState: "on_demand")

        XCTAssertEqual(ModelLifecycleClassifier.status(for: unverifiedOnDemand, progress: nil), .needsSetup)
        XCTAssertEqual(ModelLifecycleClassifier.status(for: unknownVerification, progress: nil), .needsSetup)
        XCTAssertEqual(ModelLifecycleClassifier.status(for: verifiedOnDemand, progress: nil), .ready)
        XCTAssertEqual(ModelLifecycleClassifier.status(for: verifiedActive, progress: nil), .active)
        XCTAssertEqual(ModelPrimaryActionResolver.primaryAction(for: unverifiedOnDemand, progress: nil), .optimizeAndAdd)
        XCTAssertEqual(ModelPrimaryActionResolver.primaryAction(for: unknownVerification, progress: nil), .optimizeAndAdd)
        XCTAssertEqual(ModelPrimaryActionResolver.primaryAction(for: verifiedOnDemand, progress: nil), .activate)
    }

    func testHFDownloadIntentLabelAndAlreadyTerminalPolicy() {
        XCTAssertEqual(HFDownloadActionLabel.title(isDownloading: false, alreadyLocal: false, autoOptimize: false), "Download Only")
        XCTAssertEqual(HFDownloadActionLabel.title(isDownloading: false, alreadyLocal: false, autoOptimize: true), "Download & Optimize")
        XCTAssertEqual(HFDownloadActionLabel.title(isDownloading: true, alreadyLocal: false, autoOptimize: true), "Downloading")
        XCTAssertEqual(HFDownloadActionLabel.title(isDownloading: false, alreadyLocal: true, autoOptimize: false), "Redownload")

        var intents = HFDownloadIntentStore()
        intents.record(jobId: "job-download-only", autoOptimize: false)
        intents.record(jobId: "job-optimize", autoOptimize: true)
        // A later registration cannot mutate the intent captured when the job started.
        intents.record(jobId: "job-download-only", autoOptimize: true)
        XCTAssertFalse(intents.autoOptimize(for: "job-download-only"))
        XCTAssertTrue(intents.autoOptimize(for: "job-optimize"))
        XCTAssertFalse(intents.autoOptimize(for: "missing-job"))
        XCTAssertFalse(intents.consume(jobId: "job-download-only"))
        XCTAssertTrue(intents.consume(jobId: "job-optimize"))
        XCTAssertEqual(intents.count, 0)

        XCTAssertTrue(HFDownloadStatusPolicy.isTerminal("completed"))
        XCTAssertTrue(HFDownloadStatusPolicy.isTerminal("failed"))
        XCTAssertTrue(HFDownloadStatusPolicy.isTerminal("cancelled"))
        XCTAssertFalse(HFDownloadStatusPolicy.isTerminal("downloading"))
        XCTAssertFalse(HFDownloadStatusPolicy.isTerminal("cancelling"))
    }

    func testTestModelRunnerDoesNotFollowRedirects() async {
        RedirectingURLProtocol.reset()
        let result = await ModelTestRunner.run(
            endpoint: makeEndpoint(),
            prompt: "ping",
            maxTokens: 8,
            protocolClasses: [RedirectingURLProtocol.self]
        )
        XCTAssertFalse(result.ok)
        XCTAssertEqual(RedirectingURLProtocol.requestCount, 1)
        XCTAssertTrue(result.error?.contains("302") ?? false)
    }

    func testLibraryFiltersGroupingSearchAndStorageSummary() {
        let qwen = makeEntry(id: "mlx-community/Qwen3.6-27B-4bit", name: "Qwen 3.6 27B", format: "mlx", quantization: "4bit", sizeGb: 16)
        let embed = makeEntry(id: "BAAI/bge-small-en", name: "bge-small-en", sizeGb: 0.13, capabilities: ["embedding": true])
        let whisper = makeEntry(id: "openai/whisper-large", name: "Whisper Large", sizeGb: 3.0)
        let helper = makeEntry(id: "fast-helper", name: "Fast Helper", sizeGb: 0.5)

        XCTAssertEqual(ModelAssetClassifier.kind(for: qwen), .conversational)
        XCTAssertEqual(ModelAssetClassifier.kind(for: embed), .embedding)
        XCTAssertEqual(ModelAssetClassifier.kind(for: whisper), .speech)
        XCTAssertEqual(ModelAssetClassifier.kind(for: helper), .helper)
        XCTAssertEqual(ModelAssetKind.conversational.sectionTitle, "My Models")
        XCTAssertEqual(ModelAssetKind.embedding.sectionTitle, "Other Local Assets")

        XCTAssertTrue(ModelLibraryQuery.matches(entry: qwen, query: "qwen"))
        XCTAssertTrue(ModelLibraryQuery.matches(entry: qwen, query: "4bit"))
        XCTAssertTrue(ModelLibraryQuery.matches(entry: embed, query: "embedding"))
        XCTAssertFalse(ModelLibraryQuery.matches(entry: qwen, query: "whisper"))
        XCTAssertTrue(ModelLibraryQuery.matches(entry: qwen, query: "  "))

        XCTAssertTrue(ModelLibraryFilter.all.matches(status: .needsSetup, isDownloading: false))
        XCTAssertTrue(ModelLibraryFilter.ready.matches(status: .active, isDownloading: false))
        XCTAssertFalse(ModelLibraryFilter.ready.matches(status: .needsSetup, isDownloading: false))
        XCTAssertTrue(ModelLibraryFilter.running.matches(status: .running, isDownloading: false))
        XCTAssertFalse(ModelLibraryFilter.running.matches(status: .active, isDownloading: false))
        XCTAssertTrue(ModelLibraryFilter.needsSetup.matches(status: .needsAttention, isDownloading: false))
        XCTAssertTrue(ModelLibraryFilter.needsSetup.matches(status: .queued, isDownloading: false))
        XCTAssertTrue(ModelLibraryFilter.downloads.matches(status: .downloading, isDownloading: false))
        XCTAssertTrue(ModelLibraryFilter.downloads.matches(status: .needsSetup, isDownloading: true))

        let summary = ModelStorageSummary(models: [qwen, embed, whisper], hiddenIds: [ModelSetupIdentity.identityKey(modelId: embed.id)])
        XCTAssertEqual(summary.visibleCount, 2)
        XCTAssertEqual(summary.hiddenCount, 1)
        XCTAssertEqual(summary.visibleSizeGb, 19.0, accuracy: 0.001)
        XCTAssertEqual(summary.hiddenSizeGb, 0.13, accuracy: 0.001)
        XCTAssertEqual(summary.totalSizeGb, 19.13, accuracy: 0.001)
        let unmeasured = makeEntry(id: "unknown-size", sizeGb: nil)
        XCTAssertEqual(ModelStorageSummary(models: [unmeasured], hiddenIds: []).unmeasuredCount, 1)
    }
}
