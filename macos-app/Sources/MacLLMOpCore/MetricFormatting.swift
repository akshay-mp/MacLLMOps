import Foundation

/// Strict formatting helpers that never convert missing/unmeasured values to 0.
public enum MetricFormatting {
    public static func count(_ value: Int?) -> String {
        guard let value else { return "Unmeasured" }
        return "\(value)"
    }

    public static func seconds(_ value: Double?) -> String {
        guard let value else { return "Unmeasured" }
        if value < 1 {
            return String(format: "%.0f ms", value * 1000)
        }
        if value < 60 {
            return String(format: "%.2f s", value)
        }
        let mins = Int(value) / 60
        let secs = value.truncatingRemainder(dividingBy: 60)
        return String(format: "%dm %.1fs", mins, secs)
    }

    public static func tokens(_ value: Int?) -> String {
        guard let value else { return "Unmeasured" }
        let formatter = NumberFormatter()
        formatter.numberStyle = .decimal
        return "\(formatter.string(from: NSNumber(value: value)) ?? "\(value)") tok"
    }

    public static func tps(_ value: Double?) -> String {
        guard let value else { return "Unmeasured" }
        return String(format: "%.1f tok/s", value)
    }

    public static func concurrency(_ value: Int?) -> String {
        guard let value else { return "Unmeasured" }
        return "w=\(value)"
    }

    public static func shortHash(_ hash: String?) -> String {
        guard let hash, !hash.isEmpty else { return "—" }
        return String(hash.prefix(12))
    }

    /// Produces a readable display label for long benchmark run IDs while
    /// preserving the exact ID for tooltips and inspection.
    public static func displayRunName(_ runId: String) -> String {
        var name = runId
        if name.hasPrefix("stockroom-v1-stockroom-v1-") {
            name = "stockroom-v1 · " + String(name.dropFirst("stockroom-v1-stockroom-v1-".count))
        } else if name.hasPrefix("stockroom-v1-ledger-v1-") {
            name = "ledger-v1 · " + String(name.dropFirst("stockroom-v1-ledger-v1-".count))
        } else if name.hasPrefix("stockroom-v1-") {
            name = "stockroom-v1 · " + String(name.dropFirst("stockroom-v1-".count))
        }
        for suffix in ["-qwen", "-inkling"] {
            if name.hasSuffix(suffix) {
                name = String(name.dropLast(suffix.count))
                break
            }
        }
        return name
    }

    public static func statusLabel(_ status: String) -> String {
        switch status {
        case "connected": return "Connected"
        case "detected": return "Ready"
        case "permission_required": return "Permission"
        case "not_installed": return "Not installed"
        case "completed": return "Verified"
        case "failed": return "Failed"
        case "running": return "Running"
        case "pending": return "Pending"
        case "blocked": return "Blocked"
        case "accepted": return "Accepted"
        case "cancelled": return "Cancelled"
        default: return status.replacingOccurrences(of: "_", with: " ").capitalized
        }
    }

    public static func relativeTimestamp(_ iso: String?) -> String {
        guard let iso, !iso.isEmpty else { return "Never" }
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        var date = formatter.date(from: iso)
        if date == nil {
            formatter.formatOptions = [.withInternetDateTime]
            date = formatter.date(from: iso)
        }
        guard let parsed = date else { return iso }
        let relative = RelativeDateTimeFormatter()
        relative.unitsStyle = .abbreviated
        return relative.localizedString(for: parsed, relativeTo: Date())
    }

    public static func usd(_ value: Double?) -> String {
        guard let value else { return "Unmeasured" }
        if value == 0 { return "$0.00" }
        if value < 0.01 { return String(format: "$%.4f", value) }
        return String(format: "$%.2f", value)
    }

    public static func compactTokens(_ value: Int?) -> String {
        guard let value else { return "Unmeasured" }
        if value >= 1_000_000 {
            return String(format: "%.2fM tok", Double(value) / 1_000_000.0)
        }
        if value >= 1_000 {
            return String(format: "%.1fK tok", Double(value) / 1_000.0)
        }
        return "\(value) tok"
    }

    public static func percent(_ ratio: Double?) -> String {
        guard let ratio else { return "Unmeasured" }
        return String(format: "%.1f%%", ratio * 100.0)
    }

    public static func gigabytes(_ value: Double?) -> String {
        guard let value else { return "Unknown" }
        return String(format: "%.2f GB", value)
    }

    public static func latencyMs(_ value: Double?) -> String {
        guard let value else { return "Unmeasured" }
        if value >= 1000 {
            return String(format: "%.2f s", value / 1000.0)
        }
        return String(format: "%.0f ms", value)
    }

    public static func compactDownloads(_ value: Int) -> String {
        if value >= 1_000_000 { return String(format: "%.1fM", Double(value) / 1_000_000.0) }
        if value >= 1_000 { return String(format: "%.1fK", Double(value) / 1_000.0) }
        return "\(value)"
    }

    public static func isLoopbackURL(_ urlString: String) -> Bool {
        guard let url = URL(string: urlString.trimmingCharacters(in: .whitespacesAndNewlines)),
              let scheme = url.scheme?.lowercased(),
              scheme == "http" || scheme == "https",
              let host = url.host?.lowercased(),
              url.user == nil, url.password == nil else {
            return false
        }
        return host == "127.0.0.1" || host == "localhost" || host == "::1" || host == "[::1]"
    }
}
