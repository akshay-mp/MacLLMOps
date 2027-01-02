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

    func testEngineV1ModelsDecodeCleanly() throws {
        let preflightJSON = """
        {
          "status": "warn",
          "estimated_available_gb": 34.5,
          "reclaimable_ram_gb": 18.0,
          "ojasrun_unloadable_gb": 16.5,
          "competing_external_gb": 2.0,
          "needed_gb": 22.0,
          "safety_margin_gb": 4.0,
          "wired_limit_mb": 42000,
          "wired_limit_recommended_mb": 42000,
          "wired_limit_ok": true,
          "competing_runtimes": [
            { "pid": 4321, "name": "llama-server", "owner_app": "Atomic Chat", "memory_gb": 2.0, "ports": [8080], "is_ojasrun_managed": false }
          ],
          "port_conflict": null,
          "warnings": ["Close unused runtimes for headroom"]
        }
        """.data(using: .utf8)!
        let pf = try JSONDecoder().decode(PreflightReport.self, from: preflightJSON)
        XCTAssertEqual(pf.status, "warn")
        XCTAssertEqual(pf.ojasrunUnloadableGb, 16.5)
        XCTAssertEqual(pf.competingRuntimes?.first?.ownerApp, "Atomic Chat")
        XCTAssertEqual(pf.competingRuntimes?.first?.ports, [8080])

        let onboardJSON = """
        {
          "ok": true,
          "activation_id": "act-1",
          "engine_activated": true,
          "blocked_by_preflight": false,
          "error": null,
          "log_tail": null,
          "recovery_state": null,
          "capabilities": { "tools": "verified", "vision": "unsupported" },
          "harness_sync": {
            "ok": true,
            "synced_count": 1,
            "results": [
              { "id": "opencode", "ok": true, "skipped": false, "sync_state": "synced", "message": "Synced 2 models" }
            ]
          }
        }
        """.data(using: .utf8)!
        let onboard = try JSONDecoder().decode(OnboardSyncResponse.self, from: onboardJSON)
        XCTAssertEqual(onboard.engineActivated, true)
        XCTAssertEqual(onboard.capabilities?["tools"]?.stringValue, "verified")
        XCTAssertEqual(onboard.harnessSync?.results?.first?.syncState, "synced")

        let connectorJSON = """
        {
          "id": "opencode",
          "name": "OpenCode",
          "role": "harness",
          "category": "coding_agent",
          "protocol": "OpenCode JSONC",
          "description": "Test",
          "status": "verified",
          "sync_state": "drifted",
          "drift_details": ["Missing alias ojasrun/active"],
          "detected": true,
          "connected": false,
          "executable_path": "/opt/homebrew/bin/opencode",
          "app_path": null,
          "version": "1.0",
          "isolation": "sandbox-exec",
          "can_launch": false,
          "can_dispatch": false,
          "last_checked": null,
          "last_error": null,
          "remediation": null,
          "capabilities": ["config_sync"],
          "config_snippet": "{}",
          "metadata": {}
        }
        """.data(using: .utf8)!
        let conn = try JSONDecoder().decode(ConnectorItem.self, from: connectorJSON)
        XCTAssertEqual(conn.role, "harness")
        XCTAssertEqual(conn.syncState, "drifted")
        XCTAssertEqual(conn.driftDetails, ["Missing alias ojasrun/active"])

        let localModelJSON = """
        {
          "id": "qwen3-coder",
          "name": "qwen3-coder",
          "source": "local_disk",
          "format": "mlx",
          "quantization": "4bit",
          "path": "/models/qwen3-coder",
          "size_gb": 16.5,
          "size_truncated": false,
          "fit": "comfortable",
          "fit_label": "Comfortable",
          "live": false,
          "base_url": null,
          "is_active": false,
          "profile_verified": true,
          "runtime_state": "on_demand",
          "capabilities": { "text": true }
        }
        """.data(using: .utf8)!
        let lm = try JSONDecoder().decode(LocalModelEntry.self, from: localModelJSON)
        XCTAssertEqual(lm.profileVerified, true)
        XCTAssertEqual(lm.runtimeState, "on_demand")
        XCTAssertEqual(lm.capabilities?["text"]?.boolValue, true)

        let hwSnapshotJSON = """
        {
          "ojasrun_online": true,
          "ojasrun_url": "http://127.0.0.1:8765",
          "ojasrun_error": null,
          "hardware": { "chip_name": "Apple M5 Pro" },
          "backends": [],
          "runtime": {
            "state": "running_managed",
            "model": "qwen3-coder",
            "active_requests": 1,
            "max_concurrent_requests": 2,
            "engine_kind": "omlx"
          }
        }
        """.data(using: .utf8)!
        let hw = try JSONDecoder().decode(HardwareRuntimeSnapshot.self, from: hwSnapshotJSON)
        XCTAssertEqual(hw.runtime?.state, "running_managed")
        XCTAssertEqual(hw.runtime?.activeRequests, 1)
        XCTAssertEqual(hw.runtime?.engineKind, "omlx")
    }
}
