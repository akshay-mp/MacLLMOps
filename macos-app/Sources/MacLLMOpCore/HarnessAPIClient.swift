import Foundation

/// Authenticated loopback-only API client using an ephemeral URLSession (no disk cache).
public final class HarnessAPIClient: @unchecked Sendable {
    public enum APIError: Error, LocalizedError {
        case nonLoopbackRefused(String)
        case invalidURL(String)
        case serverError(Int, String)
        case decodingFailed(String)

        public var errorDescription: String? {
            switch self {
            case .nonLoopbackRefused(let url):
                return "Refused non-loopback request target: \(url)"
            case .invalidURL(let path):
                return "Invalid bridge URL path: \(path)"
            case .serverError(_, let msg):
                return msg
            case .decodingFailed(let msg):
                return "Unexpected bridge response: \(msg)"
            }
        }
    }

    public let baseURL: URL
    private let token: String
    private let session: URLSession
    private let decoder = JSONDecoder()

    private static let pathSegmentAllowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-._~"))

    public init(baseURL: URL, token: String) throws {
        guard MetricFormatting.isLoopbackURL(baseURL.absoluteString) else {
            throw APIError.nonLoopbackRefused(baseURL.absoluteString)
        }
        self.baseURL = baseURL
        self.token = token
        let config = URLSessionConfiguration.ephemeral
        config.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        config.urlCache = nil
        config.timeoutIntervalForRequest = 30
        config.timeoutIntervalForResource = 180
        self.session = URLSession(configuration: config)
    }

    deinit {
        session.invalidateAndCancel()
    }

    public func invalidate() {
        session.invalidateAndCancel()
    }

    private func encodeSegment(_ value: String) -> String {
        value.addingPercentEncoding(withAllowedCharacters: Self.pathSegmentAllowed) ?? value
    }

    private func buildPathWithQuery(_ path: String, queryItems: [URLQueryItem]) throws -> String {
        var components = URLComponents()
        components.path = path
        components.queryItems = queryItems
        guard let result = components.string else {
            throw APIError.invalidURL(path)
        }
        return result
    }

    private func makeRequest(path: String, method: String = "GET", body: [String: Any]? = nil, timeout: TimeInterval? = nil) throws -> URLRequest {
        guard let url = URL(string: path, relativeTo: baseURL)?.absoluteURL else {
            throw APIError.invalidURL(path)
        }
        guard MetricFormatting.isLoopbackURL(url.absoluteString) else {
            throw APIError.nonLoopbackRefused(url.absoluteString)
        }
        var req = URLRequest(url: url)
        req.httpMethod = method
        if let timeout {
            req.timeoutInterval = timeout
        }
        req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        req.setValue("application/json", forHTTPHeaderField: "Accept")
        if let body {
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try JSONSerialization.data(withJSONObject: body)
        }
        return req
    }

    private func send<T: Decodable>(_ type: T.Type, path: String, method: String = "GET", body: [String: Any]? = nil, allowErrorPayload: Bool = false, timeout: TimeInterval? = nil) async throws -> T {
        let req = try makeRequest(path: path, method: method, body: body, timeout: timeout)
        let (data, response) = try await session.data(for: req)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        if !(200..<300).contains(status) {
            if allowErrorPayload, let decoded = try? decoder.decode(T.self, from: data) {
                return decoded
            }
            if let errObj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let msg = errObj["error"] as? String ?? errObj["message"] as? String {
                throw APIError.serverError(status, msg)
            }
            throw APIError.serverError(status, "Bridge returned HTTP \(status).")
        }
        do {
            return try decoder.decode(T.self, from: data)
        } catch {
            throw APIError.decodingFailed(error.localizedDescription)
        }
    }

    // MARK: - Endpoints

    public func bootstrap() async throws -> BootstrapState {
        try await send(BootstrapState.self, path: "/api/v1/bootstrap")
    }

    public func listConnectors() async throws -> [ConnectorItem] {
        try await send(ConnectorsResponse.self, path: "/api/v1/connectors").connectors
    }

    public func connectConnector(id: String, options: [String: Any] = [:]) async throws -> ConnectorActionResponse {
        try await send(
            ConnectorActionResponse.self,
            path: "/api/v1/connectors/\(encodeSegment(id))/connect",
            method: "POST",
            body: options,
            allowErrorPayload: true
        )
    }

    public func testConnector(id: String) async throws -> ConnectorActionResponse {
        try await send(
            ConnectorActionResponse.self,
            path: "/api/v1/connectors/\(encodeSegment(id))/test",
            method: "POST",
            body: [:],
            allowErrorPayload: true
        )
    }

    public func disconnectConnector(id: String) async throws -> ConnectorActionResponse {
        try await send(
            ConnectorActionResponse.self,
            path: "/api/v1/connectors/\(encodeSegment(id))/disconnect",
            method: "POST",
            body: [:]
        )
    }

    public func connectAll() async throws -> ConnectAllResponse {
        try await send(ConnectAllResponse.self, path: "/api/v1/connectors/connect-all", method: "POST", body: [:])
    }

    public func syncAllHarnesses() async throws -> HarnessSyncReport {
        try await send(HarnessSyncReport.self, path: "/api/v1/connectors/sync-all", method: "POST", body: [:], timeout: 60)
    }

    public func dispatchOpenBot(agentId: String, task: String) async throws -> OpenBotDispatchResponse {
        try await send(
            OpenBotDispatchResponse.self,
            path: "/api/v1/connectors/openbot/dispatch",
            method: "POST",
            body: ["agent_id": agentId, "task": task],
            allowErrorPayload: true
        )
    }

    public func listRuns() async throws -> RunsListResponse {
        try await send(RunsListResponse.self, path: "/api/v1/runs")
    }

    public func runDetail(runId: String) async throws -> RunDetail {
        return try await send(RunDetail.self, path: "/api/v1/runs/\(encodeSegment(runId))")
    }

    public func startRun(
        goal: String,
        project: String,
        model: String,
        backend: String,
        guidance: String?,
        coaching: Bool
    ) async throws -> JobStartResponse {
        var payload: [String: Any] = [
            "goal": goal,
            "project": project,
            "model": model,
            "backend": backend,
            "coaching": coaching,
        ]
        if let guidance, !guidance.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            payload["guidance"] = guidance
        }
        return try await send(JobStartResponse.self, path: "/api/v1/runs/start", method: "POST", body: payload)
    }

    public func resumeRun(runId: String, milestone: String? = nil, guidance: String? = nil) async throws -> JobStartResponse {
        var payload: [String: Any] = [:]
        if let milestone, let guidance, !milestone.isEmpty, !guidance.isEmpty {
            payload["milestone"] = milestone
            payload["guidance"] = guidance
        }
        return try await send(JobStartResponse.self, path: "/api/v1/runs/\(encodeSegment(runId))/resume", method: "POST", body: payload)
    }

    public func cancelRun(runId: String) async throws -> JobStartResponse {
        return try await send(JobStartResponse.self, path: "/api/v1/runs/\(encodeSegment(runId))/cancel", method: "POST", body: [:])
    }

    public func startCalibration(model: String, refresh: Bool) async throws -> JobStartResponse {
        try await send(
            JobStartResponse.self,
            path: "/api/v1/calibrate",
            method: "POST",
            body: ["model": model, "refresh": refresh]
        )
    }

    public func capacity() async throws -> CapacityReport {
        try await send(CapacityReport.self, path: "/api/v1/capacity")
    }

    public func security() async throws -> SecurityAuditSnapshot {
        try await send(SecurityAuditSnapshot.self, path: "/api/v1/security")
    }

    public func jobs() async throws -> [ActiveJob] {
        try await send(JobsResponse.self, path: "/api/v1/jobs").jobs
    }

    // MARK: - MacLLMOp Endpoints

    public func llmopDashboard(includeTestTraces: Bool = false) async throws -> LLMOpDashboard {
        let path = try buildPathWithQuery(
            "/api/v1/llmop/dashboard",
            queryItems: [URLQueryItem(name: "include_test", value: includeTestTraces ? "1" : "0")]
        )
        return try await send(LLMOpDashboard.self, path: path)
    }

    public func localModels() async throws -> LocalModelsResponse {
        try await send(LocalModelsResponse.self, path: "/api/v1/llmop/models")
    }

    public func selectLocalModel(modelId: String, path: String? = nil, baseUrl: String? = nil) async throws -> ModelSelectResponse {
        var payload: [String: Any] = ["model_id": modelId]
        if let path { payload["path"] = path }
        if let baseUrl { payload["base_url"] = baseUrl }
        return try await send(ModelSelectResponse.self, path: "/api/v1/llmop/models/select", method: "POST", body: payload)
    }

    public func serveLocalModel(modelId: String, path: String? = nil, verify: Bool = false) async throws -> ModelServeResponse {
        var payload: [String: Any] = ["model_id": modelId, "verify": verify]
        if let path { payload["path"] = path }
        return try await send(
            ModelServeResponse.self,
            path: "/api/v1/llmop/models/serve",
            method: "POST",
            body: payload,
            allowErrorPayload: true,
            timeout: 150
        )
    }

    public func preflightModel(modelId: String, path: String? = nil, goal: String = "solo_fast") async throws -> PreflightResponse {
        var payload: [String: Any] = ["model_id": modelId, "goal": goal]
        if let path { payload["path"] = path }
        return try await send(
            PreflightResponse.self,
            path: "/api/v1/llmop/preflight",
            method: "POST",
            body: payload,
            allowErrorPayload: true,
            timeout: 15
        )
    }

    public func onboardAndSyncModel(
        modelId: String,
        path: String? = nil,
        goal: String = "solo_fast",
        verify: Bool = true,
        force: Bool = false
    ) async throws -> OnboardSyncResponse {
        var payload: [String: Any] = [
            "model_id": modelId,
            "goal": goal,
            "verify": verify,
            "force": force,
        ]
        if let path { payload["path"] = path }
        return try await send(
            OnboardSyncResponse.self,
            path: "/api/v1/llmop/onboard",
            method: "POST",
            body: payload,
            allowErrorPayload: true,
            timeout: 190
        )
    }

    public func addModelDirectory(path: String) async throws {
        _ = try await send([String: JSONValue].self, path: "/api/v1/llmop/models/add-dir", method: "POST", body: ["path": path])
    }

    public func searchHuggingFace(query: String, category: String = "mlx") async throws -> HFSearchResponse {
        let path = try buildPathWithQuery(
            "/api/v1/llmop/hf/search",
            queryItems: [
                URLQueryItem(name: "q", value: query),
                URLQueryItem(name: "category", value: category),
            ]
        )
        return try await send(HFSearchResponse.self, path: path)
    }

    public func startHFDownload(repoId: String, keepAwake: Bool = true) async throws -> HFDownloadActionResponse {
        try await send(
            HFDownloadActionResponse.self,
            path: "/api/v1/llmop/hf/download",
            method: "POST",
            body: ["repo_id": repoId, "keep_awake": keepAwake]
        )
    }

    public func hfDownloads() async throws -> [HFDownloadJob] {
        try await send(HFDownloadsListResponse.self, path: "/api/v1/llmop/hf/downloads").downloads
    }

    public func cancelHFDownload(jobId: String) async throws -> HFDownloadActionResponse {
        try await send(HFDownloadActionResponse.self, path: "/api/v1/llmop/hf/downloads/\(encodeSegment(jobId))/cancel", method: "POST", body: [:])
    }

    public func optimizationState() async throws -> OptimizationState {
        try await send(OptimizationState.self, path: "/api/v1/llmop/optimize")
    }

    public func runOptimization(modelId: String, techniques: [String], runProbe: Bool) async throws -> OptimizeRunResponse {
        try await send(
            OptimizeRunResponse.self,
            path: "/api/v1/llmop/optimize/run",
            method: "POST",
            body: ["model_id": modelId, "techniques": techniques, "run_probe": runProbe],
            timeout: 90
        )
    }

    public func shutdown() async {
        guard let req = try? makeRequest(path: "/api/v1/shutdown", method: "POST", body: [:]) else { return }
        _ = try? await session.data(for: req)
    }
}
