import Foundation

// MARK: - Persistent, privacy-conscious activity history

/// High-level categories used to group persistent activity without exposing
/// technical event identifiers in the primary UI.
public enum ActivityCategory: String, Codable, CaseIterable, Sendable {
    case download
    case optimization
    case activation
    case synchronization
    case run
    case security
    case general

    public var label: String {
        switch self {
        case .download: "Download"
        case .optimization: "Optimization"
        case .activation: "Activation"
        case .synchronization: "Synchronization"
        case .run: "Run"
        case .security: "Security"
        case .general: "Activity"
        }
    }

    public var symbol: String {
        switch self {
        case .download: "arrow.down.circle"
        case .optimization: "wand.and.stars"
        case .activation: "bolt.circle"
        case .synchronization: "arrow.triangle.2.circlepath"
        case .run: "checklist"
        case .security: "lock.shield"
        case .general: "clock"
        }
    }
}

public struct ActivityHistoryEntry: Codable, Identifiable, Equatable, Sendable {
    public let id: String
    public let timestamp: Date
    public let category: ActivityCategory
    public let message: String
    public let detail: String?
    public let isError: Bool

    public init(
        id: String = UUID().uuidString,
        timestamp: Date = Date(),
        category: ActivityCategory,
        message: String,
        detail: String? = nil,
        isError: Bool = false
    ) {
        self.id = id
        self.timestamp = timestamp
        self.category = category
        self.message = message
        self.detail = detail
        self.isError = isError
    }
}

/// Removes credentials, user-specific home paths and noisy formatting before
/// activity is shown in the UI or written to disk. The history is intentionally
/// app-local and never stores raw bridge tokens, API keys or full home paths.
public enum ActivityHistorySanitizer {
    private static let rules: [(pattern: String, replacement: String)] = [
        (#"(?i)(https?://)[^/\s@]+@"#, "$1[redacted]@"),
        (#"(?i)\b(Bearer)\s+[A-Za-z0-9._~+/=-]+"#, "$1 [redacted]"),
        (#"(?i)\b(token|api[_-]?key|password|passwd|secret|authorization)\s*[:=]\s*[^\s,;]+"#, "$1=[redacted]"),
        (#"\b(?:sk|hf|ghp|github_pat|xox[baprs])[-_][A-Za-z0-9_-]{8,}\b"#, "[redacted]"),
        (#"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"#, "[email]"),
        (#"/(?:Users|home)/[^/\s]+"#, "~"),
        (#"(?i)\b(password|passcode|secret)\b"#, "[redacted]")
    ]

    private static let compiledRules: [(NSRegularExpression, String)] = rules.compactMap { pattern, replacement in
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return nil }
        return (regex, replacement)
    }

    public static func sanitize(_ text: String?, maxLength: Int = 400) -> String? {
        guard let text else { return nil }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }

        var output = trimmed
        for (regex, replacement) in compiledRules {
            output = regex.stringByReplacingMatches(
                in: output,
                options: [],
                range: NSRange(output.startIndex..<output.endIndex, in: output),
                withTemplate: replacement
            )
        }
        output = output
            .components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty }
            .joined(separator: " ")
        if output.count > maxLength {
            output = String(output.prefix(max(0, maxLength - 1))) + "…"
        }
        return output.isEmpty ? nil : output
    }

    public static func category(for message: String, detail: String? = nil, isError: Bool = false) -> ActivityCategory {
        let haystack = "\(message) \(detail ?? "")".lowercased()

        if haystack.contains("download") || haystack.contains("hugging face") || haystack.contains("model folder") && haystack.contains("added") {
            return .download
        }
        if haystack.contains("optimiz") || haystack.contains("optimisation") || haystack.contains("benchmark") || haystack.contains("wired limit") {
            return .optimization
        }
        if haystack.contains("sync") || haystack.contains("harness") && (haystack.contains("attention") || haystack.contains("config")) {
            return .synchronization
        }
        if haystack.contains("active model") || haystack.contains("activate") || haystack.contains("loaded") && haystack.contains("model") || haystack.contains("select") && haystack.contains("model") {
            return .activation
        }
        if haystack.contains("run") || haystack.contains("goal") || haystack.contains("milestone") || haystack.contains("calibration") {
            return .run
        }
        if haystack.contains("security") || haystack.contains("audit") || haystack.contains("access") || haystack.contains("permission") {
            return .security
        }
        return .general
    }

    public static func makeEntry(
        timestamp: Date,
        message: String,
        detail: String? = nil,
        isError: Bool,
        maxLength: Int = 400
    ) -> ActivityHistoryEntry {
        let cleanMessage = sanitize(message, maxLength: maxLength) ?? "Activity"
        let cleanDetail = sanitize(detail, maxLength: maxLength)
        return ActivityHistoryEntry(
            timestamp: timestamp,
            category: category(for: message, detail: detail, isError: isError),
            message: cleanMessage,
            detail: cleanDetail,
            isError: isError
        )
    }

    /// Default app-local location. This is app support data, not configuration
    /// for a harness or model.
    public static func defaultFileURL() -> URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        return base
            .appendingPathComponent("MacLLMOp", isDirectory: true)
            .appendingPathComponent("activity-history.json", isDirectory: false)
    }
}

/// Small file-backed history store. Loads lazily and writes only when an event
/// is recorded or cleared. The file is owner-read/write only (0600) inside an
/// owner-only directory where supported.
public final class ActivityHistoryStore {
    public let fileURL: URL
    public let maxEntries: Int
    public private(set) var entries: [ActivityHistoryEntry] = []

    private let fileManager: FileManager
    private let encoder = JSONEncoder()
    private let decoder = JSONDecoder()

    public init(
        fileURL: URL? = nil,
        maxEntries: Int = 200,
        fileManager: FileManager = .default,
        load: Bool = true
    ) {
        self.fileURL = fileURL ?? ActivityHistorySanitizer.defaultFileURL()
        self.maxEntries = max(1, maxEntries)
        self.fileManager = fileManager
        encoder.outputFormatting = [.sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        decoder.dateDecodingStrategy = .iso8601
        if load { self.load() }
    }

    public func load() {
        guard let data = try? Data(contentsOf: fileURL) else {
            entries = []
            return
        }
        entries = (try? decoder.decode([ActivityHistoryEntry].self, from: data)) ?? []
        if entries.count > maxEntries {
            entries = Array(entries.prefix(maxEntries))
        }
    }

    @discardableResult
    public func record(
        timestamp: Date = Date(),
        message: String,
        detail: String? = nil,
        isError: Bool = false,
        persist: Bool = true
    ) -> ActivityHistoryEntry {
        let entry = ActivityHistorySanitizer.makeEntry(
            timestamp: timestamp,
            message: message,
            detail: detail,
            isError: isError
        )
        if let existing = entries.first(where: {
            abs($0.timestamp.timeIntervalSince(timestamp)) < 0.001
                && $0.message == entry.message
                && $0.detail == entry.detail
        }) {
            return existing
        }
        entries.insert(entry, at: 0)
        if entries.count > maxEntries {
            entries.removeLast(entries.count - maxEntries)
        }
        if persist { save() }
        return entry
    }

    public func clear(persist: Bool = true) {
        entries = []
        if persist { save() }
    }

    private func save() {
        let directory = fileURL.deletingLastPathComponent()
        do {
            try fileManager.createDirectory(
                at: directory,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            let data = try encoder.encode(entries)
            try data.write(to: fileURL, options: .atomic)
            try? fileManager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: fileURL.path)
        } catch {
            // Activity history is best-effort and must never interrupt app work.
        }
    }
}
