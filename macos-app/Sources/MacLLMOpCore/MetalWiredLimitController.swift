import Foundation

/// Outcome of raising Apple Silicon's `iogpu.wired_limit_mb` via macOS admin auth.
public enum MetalWiredLimitResult: Equatable, Sendable {
    case applied(observedMB: Int)
    case cancelled
    case failed(String)
}

/// Safely raises `iogpu.wired_limit_mb` using macOS's native administrator prompt
/// (Touch ID / password dialog). Passwords are handled exclusively by macOS and
/// are never read, transmitted, or stored by MacLLMOp.
public enum MetalWiredLimitController {
    public static let minTargetMB = 4096
    public static let maxTargetMB = 524_288

    /// Compute a bounded recommended wired GPU memory ceiling in MB.
    public static func recommendedTargetMB(totalRamGb: Double?, recommendedMb: Int?) -> Int? {
        let validRam = totalRamGb.flatMap { $0.isFinite && $0 > 0 ? $0 : nil }
        let maxSafeMB: Int? = validRam.map { Int($0 * 1024.0 * 0.90) }

        let candidate: Int?
        if let rec = recommendedMb, rec >= minTargetMB {
            candidate = rec
        } else if let ram = validRam {
            candidate = Int(ram * 1024.0 * 0.85)
        } else {
            candidate = nil
        }

        guard var target = candidate, target >= minTargetMB else {
            return nil
        }
        if let cap = maxSafeMB, cap >= minTargetMB {
            target = min(target, cap)
        }
        guard target >= minTargetMB && target <= maxTargetMB else {
            return nil
        }
        return target
    }

    /// Build the exact AppleScript command for raising `iogpu.wired_limit_mb`.
    public static func buildAppleScript(targetMB: Int) throws -> String {
        guard targetMB >= minTargetMB && targetMB <= maxTargetMB else {
            throw NSError(
                domain: "io.macllmop.MetalWiredLimitController",
                code: 1,
                userInfo: [
                    NSLocalizedDescriptionKey: "Invalid wired GPU limit target (\(targetMB) MB). Must be between \(minTargetMB) and \(maxTargetMB) MB."
                ]
            )
        }
        return "do shell script \"/usr/sbin/sysctl iogpu.wired_limit_mb=\(targetMB)\" with administrator privileges with prompt \"MacLLMOp needs administrator privileges to raise Apple Silicon Metal GPU wired memory to \(targetMB) MB so large local models run without swap thrashing.\""
    }

    /// Read the current `iogpu.wired_limit_mb` value directly via `sysctl`.
    public static func readCurrentMB() -> Int? {
        let proc = Process()
        let out = Pipe()
        proc.executableURL = URL(fileURLWithPath: "/usr/sbin/sysctl")
        proc.arguments = ["-n", "iogpu.wired_limit_mb"]
        proc.standardOutput = out
        proc.standardError = FileHandle.nullDevice
        do {
            try proc.run()
            proc.waitUntilExit()
        } catch {
            return nil
        }
        guard proc.terminationStatus == 0 else { return nil }
        let raw = String(data: out.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return Int(raw)
    }

    /// Invoke macOS's native Touch ID / admin password dialog to apply `targetMB`.
    public static func apply(targetMB: Int) -> MetalWiredLimitResult {
        let script: String
        do {
            script = try buildAppleScript(targetMB: targetMB)
        } catch {
            return .failed(error.localizedDescription)
        }

        let proc = Process()
        let errPipe = Pipe()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        proc.arguments = ["-e", script]
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = errPipe
        do {
            try proc.run()
            proc.waitUntilExit()
        } catch {
            return .failed("Could not launch osascript: \(error.localizedDescription)")
        }

        let stderrText = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""

        if proc.terminationStatus != 0 {
            if stderrText.localizedCaseInsensitiveContains("User canceled") || stderrText.contains("-128") {
                return .cancelled
            }
            return .failed(stderrText.isEmpty ? "Administrator command exited with status \(proc.terminationStatus)." : stderrText)
        }

        guard let observed = readCurrentMB() else {
            return .failed("Command succeeded, but could not verify iogpu.wired_limit_mb afterward.")
        }
        if observed >= (targetMB * 9) / 10 {
            return .applied(observedMB: observed)
        }
        return .failed("Expected iogpu.wired_limit_mb >= \((targetMB * 9) / 10) MB, but observed \(observed) MB.")
    }
}
