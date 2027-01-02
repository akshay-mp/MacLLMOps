import XCTest
@testable import MacLLMOpCore

final class WorkflowPresentationTests: XCTestCase {
    func testReferenceBenchmarkIsNeverPresentedAsMeasuredHere() {
        let report = BeforeAfterReport(
            headline: "Apple M5 Pro Optimization Benchmark",
            modelId: "Qwen 3.6 27B",
            baseUrl: "http://127.0.0.1:8765/v1",
            referenceMeasurement: true,
            provenance: "Reference measurement from Apple M5 Pro (48 GB) · not yet measured on this host/model",
            rows: [],
            latestLiveProbe: nil
        )
        let presentation = BenchmarkPresentationBuilder.describe(
            report: report,
            activeModelName: "Qwen 3.6 27B"
        )
        XCTAssertFalse(presentation.isMeasuredOnThisMac)
        XCTAssertEqual(presentation.title, "Reference benchmark")
        XCTAssertTrue(presentation.badge.contains("not measured"))
        XCTAssertTrue(presentation.explanation.contains("not a measurement"))
        XCTAssertTrue(presentation.explanation.contains("Qwen 3.6 27B"))
    }

    func testStaticBenchmarkRowsStayReferenceEvenWhenHostMatches() {
        let report = BeforeAfterReport(
            headline: "Apple M5 Pro Optimization Benchmark",
            modelId: "Muse Glimmer 1.5",
            baseUrl: "http://127.0.0.1:8765/v1",
            referenceMeasurement: false,
            provenance: "Measured on Apple M5 Pro (48 GB) with Muse Glimmer 1.5 + OjasRun + LFM3-1.7B",
            rows: [
                BeforeAfterMetricRow(
                    id: "concurrency_409",
                    metric: "Concurrent OpenBot + compaction",
                    before: "HTTP 409 busy crashes",
                    after: "0 busy errors (N=2 / N=3)",
                    gain: "No 409 lockouts",
                    tone: "verified",
                    source: "Measured live on M5 Pro · Muse Glimmer 1.5 + OjasRun"
                )
            ],
            latestLiveProbe: nil
        )
        let presentation = BenchmarkPresentationBuilder.describe(
            report: report,
            activeModelName: "Muse Glimmer 1.5"
        )
        XCTAssertFalse(presentation.isMeasuredOnThisMac)
        XCTAssertEqual(presentation.title, "Reference benchmark")
        XCTAssertNil(presentation.provenanceIfMeasured)
        XCTAssertTrue(presentation.explanation.contains("not a measurement of Muse Glimmer 1.5"))
    }

    func testMeasuredBenchmarkUsesActualProvenance() {
        let report = BeforeAfterReport(
            headline: "Apple M5 Pro Optimization Benchmark",
            modelId: "Muse Glimmer 1.5",
            baseUrl: "http://127.0.0.1:8765/v1",
            referenceMeasurement: false,
            provenance: "Measured on Apple M5 Pro (48 GB) with Muse Glimmer 1.5 + OjasRun",
            rows: [],
            latestLiveProbe: nil
        )
        let presentation = BenchmarkPresentationBuilder.describe(
            report: report,
            activeModelName: "Muse Glimmer 1.5"
        )
        XCTAssertTrue(presentation.isMeasuredOnThisMac)
        XCTAssertEqual(presentation.title, "Measured benchmark")
        XCTAssertEqual(presentation.provenanceIfMeasured, "Measured on Apple M5 Pro (48 GB) with Muse Glimmer 1.5 + OjasRun")
    }

    func testCostLanguageIsEstimateNotGuaranteedSaving() {
        XCTAssertEqual(CostPresentation.estimatedCloudCostTitle, "Estimated cloud API cost")
        XCTAssertTrue(CostPresentation.estimateDisclaimer.contains("not a bill"))
        XCTAssertTrue(CostPresentation.estimateDisclaimer.contains("not a guaranteed saving"))
    }

    func testVerifiedCapabilitiesAreSeparatedFromReportedSupport() {
        let raw: [String: JSONValue] = [
            "tools": .string("verified"),
            "vision": .object(["status": .string("verified")]),
            "reasoning": .bool(true),
            "text_generation": .string("supported"),
            "embedding": .bool(false),
        ]
        let states = CapabilitiesPresentationBuilder.capabilities(from: raw)
        XCTAssertEqual(CapabilitiesPresentationBuilder.verifiedLabels(from: raw), ["Tools", "Vision"])
        XCTAssertEqual(CapabilitiesPresentationBuilder.reportedLabels(from: raw), ["Reasoning", "Text generation"])
        XCTAssertEqual(states.first?.isVerified, true)
    }

    func testHarnessHealthSummarizesSyncedAndAttentionNeeded() throws {
        let json = """
        [
          {"id":"opencode","name":"OpenCode","role":"harness","category":"agent","protocol":"p","description":"d","status":"connected","sync_state":"synced","detected":true,"connected":true,"isolation":"sandbox-exec","can_launch":false,"can_dispatch":false,"capabilities":[],"config_snippet":"","metadata":{}},
          {"id":"pi","name":"Pi","role":"harness","category":"agent","protocol":"p","description":"d","status":"connected","sync_state":"drifted","detected":true,"connected":true,"isolation":"sandbox-exec","can_launch":false,"can_dispatch":false,"capabilities":[],"config_snippet":"","metadata":{}},
          {"id":"local-models","name":"Local Models","role":"runtime_provider","category":"server","protocol":"p","description":"d","status":"connected","detected":true,"connected":true,"isolation":"loopback","can_launch":false,"can_dispatch":false,"capabilities":[],"config_snippet":"","metadata":{}}
        ]
        """
        let connectors = try JSONDecoder().decode([ConnectorItem].self, from: Data(json.utf8))
        let summary = HarnessHealthPresentation.summarize(connectors)
        XCTAssertEqual(summary.installed, 2)
        XCTAssertEqual(summary.synced, 1)
        XCTAssertEqual(summary.needsAttention, 1)
    }

    func testEngineStatusNeverClaimsRunningFromSelectionAlone() {
        XCTAssertEqual(
            EngineOperationalPresentation.state(
                runtimeState: "idle",
                isLive: false,
                setupInProgress: false,
                activeModelId: "qwen",
                profileVerified: true
            ),
            .ready
        )
        XCTAssertEqual(
            EngineOperationalPresentation.state(
                runtimeState: "running",
                isLive: false,
                setupInProgress: false,
                activeModelId: "qwen",
                profileVerified: true
            ),
            .running
        )
        for runtimeState in ["running_managed", "running_external"] {
            XCTAssertEqual(
                EngineOperationalPresentation.state(
                    runtimeState: runtimeState,
                    isLive: false,
                    setupInProgress: false,
                    activeModelId: "qwen",
                    profileVerified: true
                ),
                .running
            )
        }
        // OjasRun's "ready" state is not a running engine.
        XCTAssertEqual(
            EngineOperationalPresentation.state(
                runtimeState: "ready",
                isLive: false,
                setupInProgress: false,
                activeModelId: "qwen",
                profileVerified: true
            ),
            .ready
        )
        XCTAssertEqual(
            EngineOperationalPresentation.state(
                runtimeState: "running",
                isLive: false,
                setupInProgress: false,
                activeModelId: "",
                profileVerified: nil
            ),
            .running
        )
        XCTAssertEqual(
            EngineOperationalPresentation.state(
                runtimeState: "idle",
                isLive: false,
                setupInProgress: false,
                activeModelId: "",
                profileVerified: nil
            ),
            .noModel
        )
        XCTAssertEqual(
            EngineOperationalPresentation.state(
                runtimeState: "idle",
                isLive: false,
                setupInProgress: true,
                activeModelId: "qwen",
                profileVerified: true
            ),
            .settingUp
        )
    }

    func testContextDistinguishesConfiguredFromVerifiedBudget() {
        let configured = ContextPresentationBuilder.describe(verifiedInputBudget: nil, configuredContext: 65_536)
        XCTAssertEqual(configured?.value, "64K configured context")
        XCTAssertEqual(configured?.isVerified, false)

        let verified = ContextPresentationBuilder.describe(verifiedInputBudget: 131_072, configuredContext: 65_536)
        XCTAssertEqual(verified?.value, "128K verified input budget")
        XCTAssertEqual(verified?.isVerified, true)
    }

    func testRunFailureGuidancePrioritizesHumanCauseAndRecovery() {
        let timeout = RunPresentation.failureGuidance(
            status: "failed",
            errorMessage: "HTTPConnectionPool: Read timed out after 900s",
            lastError: ["reason": .string("deadline exceeded")]
        )
        XCTAssertEqual(timeout?.title, "The run timed out")
        XCTAssertTrue(timeout?.suggestion.contains("Resume") ?? false)
        XCTAssertTrue(timeout?.technicalDetail?.contains("timed out") ?? false)

        let blocked = RunPresentation.failureGuidance(status: "blocked", errorMessage: nil, lastError: nil)
        XCTAssertEqual(blocked?.title, "The run is blocked")
        XCTAssertEqual(blocked?.actionTitle, "Resume Run")

        let generic = RunPresentation.failureGuidance(
            status: "failed",
            errorMessage: "unexpected worker crash near /Users/alice/project",
            lastError: nil
        )
        XCTAssertEqual(generic?.title, "The run did not complete")
        XCTAssertTrue(generic?.technicalDetail?.contains("/Users/alice") ?? false)
        XCTAssertFalse(generic?.explanation.contains("/Users/alice") ?? true)

        XCTAssertNil(RunPresentation.failureGuidance(status: "completed", errorMessage: nil, lastError: nil))
    }

    func testRunStatusLabelsAreOutcomeFocused() {
        XCTAssertEqual(RunPresentation.statusLabel("completed"), "Completed")
        XCTAssertEqual(RunPresentation.statusLabel("running"), "Running")
        XCTAssertEqual(RunPresentation.statusLabel("blocked"), "Blocked")
        XCTAssertEqual(RunPresentation.statusLabel("failed"), "Failed")
        XCTAssertTrue(RunPresentation.isActive("running"))
        XCTAssertTrue(RunPresentation.needsAttention("blocked"))
        XCTAssertFalse(RunPresentation.needsAttention("completed"))
        XCTAssertEqual(RunPresentation.modelLabel(nil), "Model not recorded")
    }

    func testAuditEventsUseUnderstandableLanguage() {
        XCTAssertEqual(SecurityPresentation.auditTitle(for: "bridge.started"), "Local bridge started")
        XCTAssertEqual(SecurityPresentation.auditTitle(for: "http.unauthorized"), "Rejected an unauthorized request")
        XCTAssertEqual(SecurityPresentation.auditTitle(for: "connector.disconnect"), "Removed harness access")
        XCTAssertEqual(SecurityPresentation.auditTitle(for: "job.run_started"), "Started a Run job")
        XCTAssertEqual(SecurityPresentation.auditTitle(for: "job.calibration_finished"), "Finished a Calibration job")
        XCTAssertEqual(SecurityPresentation.auditTitle(for: "unknown.event_name"), "Unknown Event Name")
        XCTAssertEqual(SecurityPresentation.capabilityLabel("offline_local_models"), "Offline local models")
        XCTAssertEqual(SecurityPresentation.isolationLabel("sandbox-exec + isolated XDG"), "Sandboxed commands and isolated config")
        XCTAssertEqual(SecurityPresentation.targetLabel("/Users/alice/some/file.json"), "file.json")
        XCTAssertEqual(SecurityPresentation.targetLabel("opencode"), "OpenCode")
    }
}

