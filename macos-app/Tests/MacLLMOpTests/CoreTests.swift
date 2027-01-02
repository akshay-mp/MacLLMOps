import XCTest
@testable import MacLLMOpCore

final class CoreTests: XCTestCase {
    private static var repoRootURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // MacLLMOpTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // macos-app
            .deletingLastPathComponent() // repo root
    }
    func testHonestMetricFormattingPreservesUnmeasured() {
        XCTAssertEqual(MetricFormatting.count(nil), "Unmeasured")
        XCTAssertEqual(MetricFormatting.count(0), "0")
        XCTAssertEqual(MetricFormatting.seconds(nil), "Unmeasured")
        XCTAssertEqual(MetricFormatting.seconds(0.42), "420 ms")
        XCTAssertEqual(MetricFormatting.seconds(12.345), "12.35 s")
        XCTAssertEqual(MetricFormatting.tokens(nil), "Unmeasured")
        XCTAssertEqual(MetricFormatting.tps(nil), "Unmeasured")
        XCTAssertEqual(MetricFormatting.concurrency(nil), "Unmeasured")
        XCTAssertEqual(MetricFormatting.concurrency(1), "w=1")
    }

    func testLoopbackURLGuard() {
        XCTAssertTrue(MetricFormatting.isLoopbackURL("http://127.0.0.1:8080/v1"))
        XCTAssertTrue(MetricFormatting.isLoopbackURL("http://localhost:11434"))
        XCTAssertTrue(MetricFormatting.isLoopbackURL("http://[::1]:5000"))
        XCTAssertFalse(MetricFormatting.isLoopbackURL("https://example.com/v1"))
        XCTAssertFalse(MetricFormatting.isLoopbackURL("http://user:pass@127.0.0.1:8080"))
        XCTAssertFalse(MetricFormatting.isLoopbackURL("ftp://127.0.0.1:8080"))
    }

    func testAPIClientRefusesNonLoopback() {
        XCTAssertThrowsError(try HarnessAPIClient(baseURL: URL(string: "https://evil.example.com")!, token: "abc"))
    }

    func testRunSummaryDecodesNullsAsNil() throws {
        let json = """
        {
          "run_id": "sample-run",
          "source": "workspace",
          "mode": "run",
          "model": "qwen",
          "goal": "Implement clock formatting",
          "project": "/tmp/proj",
          "status": "completed",
          "created_at": "2026-11-25T12:00:00+00:00",
          "updated_at": null,
          "accepted_snapshot": "001-snap",
          "accepted_snapshot_hash": "abcdef1234567890",
          "milestone_total": 1,
          "milestone_accepted": 1,
          "selected_concurrency": 1,
          "highest_verified_concurrency": null,
          "wall_seconds": null,
          "worker_elapsed_seconds": 22.4,
          "model_calls": null,
          "tool_calls": 4,
          "automatic_retries": 0,
          "human_interventions": 0,
          "regressions_blocked": 0,
          "has_error": false,
          "error_message": null,
          "coaching_enabled": null,
          "resume_available": true
        }
        """.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(RunSummary.self, from: json)
        XCTAssertEqual(decoded.runId, "sample-run")
        XCTAssertNil(decoded.highestVerifiedConcurrency)
        XCTAssertNil(decoded.wallSeconds)
        XCTAssertNil(decoded.modelCalls)
        XCTAssertEqual(decoded.toolCalls, 4)
        XCTAssertEqual(MetricFormatting.seconds(decoded.wallSeconds), "Unmeasured")
    }

    func testKeychainRandomTokenEntropyAndLength() {
        let t1 = KeychainStore.generateRandomToken(byteCount: 32)
        let t2 = KeychainStore.generateRandomToken(byteCount: 32)
        XCTAssertNotEqual(t1, t2)
        XCTAssertGreaterThanOrEqual(t1.count, 40)
    }

    func testLiveBridgeRoundTripWithRealWorkspace() async throws {
        let manager = BridgeProcessManager()
        let workspace = Self.repoRootURL
        let tmpState = FileManager.default.temporaryDirectory
            .appendingPathComponent("mah-swift-test-\(UUID().uuidString)")
        defer {
            manager.stop()
            try? FileManager.default.removeItem(at: tmpState)
        }
        let session = try manager.start(workspaceURL: workspace, stateDirURL: tmpState)
        let client = try HarnessAPIClient(baseURL: session.baseURL, token: session.token)
        let boot = try await client.bootstrap()
        XCTAssertEqual(boot.connectors.count, 6)
        XCTAssertGreaterThanOrEqual(boot.runsCount, 1)

        let runs = try await client.listRuns()
        XCTAssertTrue(runs.runs.contains { $0.runId == "clock-feature" })

        let detail = try await client.runDetail(runId: "clock-feature")
        XCTAssertEqual(detail.summary.status, "completed")

        let cap = try await client.capacity()
        XCTAssertFalse(cap.entries.isEmpty)
        let uniqueModels = Set(cap.entries.compactMap(\.model))
        XCTAssertEqual(uniqueModels.count, cap.entries.count)
        XCTAssertTrue(cap.entries.allSatisfy { $0.runCount != nil })
        XCTAssertTrue(boot.profiles.allSatisfy { $0.binaryPresent != nil })

        let sec = try await client.security()
        XCTAssertTrue(sec.loopbackBound)
        XCTAssertTrue(sec.bearerAuthRequired)
        await client.shutdown()
    }

    func testDisplayRunNameCollapsesRedundantPrefixes() {
        XCTAssertEqual(MetricFormatting.displayRunName("stockroom-v1-ledger-v1-qwen-jsonl-03-qwen"), "ledger-v1 · qwen-jsonl-03")
        XCTAssertEqual(MetricFormatting.displayRunName("stockroom-v1-stockroom-v1-qwen-skills-01-qwen"), "stockroom-v1 · qwen-skills-01")
        XCTAssertEqual(MetricFormatting.displayRunName("stockroom-v1-qwen-blind-01-qwen"), "stockroom-v1 · qwen-blind-01")
        XCTAssertEqual(MetricFormatting.displayRunName("clock-feature"), "clock-feature")
    }

    func testLLMOpFormattingHelpers() {
        XCTAssertEqual(MetricFormatting.usd(nil), "Unmeasured")
        XCTAssertEqual(MetricFormatting.usd(0.0), "$0.00")
        XCTAssertEqual(MetricFormatting.usd(4.267), "$4.27")
        XCTAssertEqual(MetricFormatting.compactTokens(1_087_192), "1.09M tok")
        XCTAssertEqual(MetricFormatting.compactTokens(12_400), "12.4K tok")
        XCTAssertEqual(MetricFormatting.percent(0.463), "46.3%")
        XCTAssertEqual(MetricFormatting.percent(nil), "Unmeasured")
        XCTAssertEqual(MetricFormatting.gigabytes(19.17), "19.17 GB")
    }

    func testLiveLLMOpEndpoints() async throws {
        let manager = BridgeProcessManager()
        let workspace = Self.repoRootURL
        let tmpState = FileManager.default.temporaryDirectory
            .appendingPathComponent("macllmop-swift-test-\(UUID().uuidString)")
        defer {
            manager.stop()
            try? FileManager.default.removeItem(at: tmpState)
        }
        let session = try manager.start(workspaceURL: workspace, stateDirURL: tmpState)
        let client = try HarnessAPIClient(baseURL: session.baseURL, token: session.token)
        let dash = try await client.llmopDashboard()
        XCTAssertFalse(dash.beforeAfter.rows.isEmpty)
        XCTAssertEqual(dash.usage.costTiers.count, 4)
        XCTAssertEqual(dash.optimization.techniques.count, 6)
        let mods = try await client.localModels()
        XCTAssertFalse(mods.models.isEmpty)
        await client.shutdown()
    }

    func testMetalWiredLimitRecommendedTargetAndBounds() {
        XCTAssertEqual(MetalWiredLimitController.recommendedTargetMB(totalRamGb: 48.0, recommendedMb: 42000), 42000)
        XCTAssertEqual(MetalWiredLimitController.recommendedTargetMB(totalRamGb: 48.0, recommendedMb: nil), 41779)
        // Clamps above 90% of RAM
        XCTAssertEqual(MetalWiredLimitController.recommendedTargetMB(totalRamGb: 48.0, recommendedMb: 48000), 44236)
        // Rejects invalid / tiny targets
        XCTAssertNil(MetalWiredLimitController.recommendedTargetMB(totalRamGb: nil, recommendedMb: nil))
        XCTAssertNil(MetalWiredLimitController.recommendedTargetMB(totalRamGb: 2.0, recommendedMb: 1024))
    }

    func testMetalWiredLimitBuildAppleScriptValidation() throws {
        let script = try MetalWiredLimitController.buildAppleScript(targetMB: 42000)
        XCTAssertTrue(script.contains("/usr/sbin/sysctl iogpu.wired_limit_mb=42000"))
        XCTAssertTrue(script.contains("with administrator privileges"))
        XCTAssertThrowsError(try MetalWiredLimitController.buildAppleScript(targetMB: 1024))
        XCTAssertThrowsError(try MetalWiredLimitController.buildAppleScript(targetMB: 999_999))
    }
}
