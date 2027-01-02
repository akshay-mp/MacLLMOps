import XCTest
@testable import MacLLMOpCore

final class ActivityHistoryTests: XCTestCase {
    func testSanitizerRemovesHomePathCredentialsAndWhitespace() {
        let raw = """
        Loaded /Users/alice/Models/Qwen-27B with Bearer abcDEF123456
        api_key=sk-secret123456789 and contact alice@example.com
        """
        let clean = ActivityHistorySanitizer.sanitize(raw)
        XCTAssertNotNil(clean)
        XCTAssertFalse(clean!.contains("alice"))
        XCTAssertFalse(clean!.contains("abcDEF123456"))
        XCTAssertFalse(clean!.contains("sk-secret123456789"))
        XCTAssertFalse(clean!.contains("alice@example.com"))
        XCTAssertTrue(clean!.contains("~/Models/Qwen-27B"))
        XCTAssertTrue(clean!.contains("[redacted]"))
        XCTAssertTrue(clean!.contains("[email]"))
        XCTAssertFalse(clean!.contains("\n"))
    }

    func testSanitizerIsBoundedAndTrims() {
        XCTAssertNil(ActivityHistorySanitizer.sanitize("   \n  "))
        let long = String(repeating: "a", count: 800)
        let clean = ActivityHistorySanitizer.sanitize(long, maxLength: 80)
        XCTAssertEqual(clean?.count, 80)
        XCTAssertTrue(clean?.hasSuffix("…") ?? false)
    }

    func testCategoriesCoverRequiredActivityTypes() {
        XCTAssertEqual(
            ActivityHistorySanitizer.category(for: "Downloaded Qwen 3.6 27B."),
            .download
        )
        XCTAssertEqual(
            ActivityHistorySanitizer.category(for: "Saved optimization recipe for Qwen."),
            .optimization
        )
        XCTAssertEqual(
            ActivityHistorySanitizer.category(for: "Active model set to Qwen 3.6 27B."),
            .activation
        )
        XCTAssertEqual(
            ActivityHistorySanitizer.category(for: "Synced 2 harness(es)."),
            .synchronization
        )
        XCTAssertEqual(
            ActivityHistorySanitizer.category(for: "Started run feature-x on opencode."),
            .run
        )
        XCTAssertEqual(
            ActivityHistorySanitizer.category(for: "Revoked harness access."),
            .security
        )
        XCTAssertEqual(
            ActivityHistorySanitizer.category(for: "Copied error details."),
            .general
        )
    }

    func testStorePersistsSanitizedHistoryPrivately() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("macllmop-activity-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appendingPathComponent("activity.json")

        let store = ActivityHistoryStore(fileURL: file)
        XCTAssertTrue(store.entries.isEmpty)
        store.record(
            timestamp: Date(timeIntervalSince1970: 1_700_000_000),
            message: "Downloaded Qwen 3.6 27B",
            detail: "Saved to /Users/alice/Models with token=secret-token-value",
            isError: false
        )
        store.record(
            timestamp: Date(timeIntervalSince1970: 1_700_000_100),
            message: "Could not activate Qwen 3.6 27B",
            detail: "Authorization: Bearer abcDEF123456",
            isError: true
        )
        XCTAssertEqual(store.entries.count, 2)
        XCTAssertEqual(store.entries.first?.category, .activation)
        XCTAssertTrue(store.entries.first?.isError ?? false)

        let raw = try String(contentsOf: file, encoding: .utf8)
        XCTAssertFalse(raw.contains("/Users/alice"))
        XCTAssertFalse(raw.contains("secret-token-value"))
        XCTAssertFalse(raw.contains("abcDEF123456"))
        XCTAssertTrue(raw.contains("[redacted]"))

        let permissions = try FileManager.default.attributesOfItem(atPath: file.path)[.posixPermissions] as? NSNumber
        XCTAssertEqual(permissions?.intValue, 0o600)

        let reloaded = ActivityHistoryStore(fileURL: file)
        XCTAssertEqual(reloaded.entries.map(\.message), store.entries.map(\.message))
        XCTAssertEqual(reloaded.entries.map(\.detail), store.entries.map(\.detail))
        XCTAssertEqual(reloaded.entries.map(\.category), store.entries.map(\.category))
    }

    func testStoreDeduplicatesAndCapsEntries() {
        let file = FileManager.default.temporaryDirectory
            .appendingPathComponent("macllmop-activity-cap-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: file) }

        let store = ActivityHistoryStore(fileURL: file, maxEntries: 2)
        let ts = Date(timeIntervalSince1970: 1_700_000_000)
        store.record(timestamp: ts, message: "Same event", detail: "detail")
        store.record(timestamp: ts.addingTimeInterval(0.0001), message: "Same event", detail: "detail")
        XCTAssertEqual(store.entries.count, 1)

        store.record(timestamp: ts.addingTimeInterval(1), message: "Second event")
        store.record(timestamp: ts.addingTimeInterval(2), message: "Third event")
        XCTAssertEqual(store.entries.count, 2)
        XCTAssertEqual(store.entries.map(\.message), ["Third event", "Second event"])

        store.clear()
        XCTAssertTrue(store.entries.isEmpty)
        let reloaded = ActivityHistoryStore(fileURL: file, maxEntries: 2)
        XCTAssertTrue(reloaded.entries.isEmpty)
    }

    func testStoreToleratesCorruptHistoryFile() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("macllmop-activity-corrupt-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let file = directory.appendingPathComponent("activity.json")
        try Data("not json".utf8).write(to: file)

        let store = ActivityHistoryStore(fileURL: file)
        XCTAssertTrue(store.entries.isEmpty)
    }
}
