import Foundation

/// Supervises the loopback-only Python harness bridge child process.
///
/// Delivers the 256-bit CSPRNG bearer token via a private stdin pipe (never
/// CLI arguments or environment variables), parses the JSON port handshake line
/// from stdout, and cleanly reaps the child process group on stop/termination.
public final class BridgeProcessManager: @unchecked Sendable {
    public enum BridgeError: Error, LocalizedError {
        case pythonNotFound
        case workspaceMissing(String)
        case launchFailed(String)
        case handshakeFailed(String)
        case invalidHandshakeHost(String)

        public var errorDescription: String? {
            switch self {
            case .pythonNotFound:
                return "Python 3 could not be found on this Mac."
            case .workspaceMissing(let path):
                return "Harness workspace not found at \(path)."
            case .launchFailed(let msg):
                return "Failed to start local bridge: \(msg)"
            case .handshakeFailed(let msg):
                return "Local bridge handshake failed: \(msg)"
            case .invalidHandshakeHost(let host):
                return "Refused non-loopback bridge host: \(host)"
            }
        }
    }

    public struct Session: Sendable {
        public let baseURL: URL
        public let token: String
        public let port: Int
        public let pid: Int
        public let workspaceURL: URL
        public let stateDirURL: URL
    }

    private var process: Process?
    private let lock = NSLock()
    private var _currentSession: Session?

    public var currentSession: Session? {
        lock.lock()
        defer { lock.unlock() }
        return _currentSession
    }

    public init() {}

    deinit {
        stop()
    }

    public static func resolveWorkspaceURL() -> URL {
        if let envPath = ProcessInfo.processInfo.environment["MAC_AGENT_HARNESS_WORKSPACE"],
           !envPath.isEmpty {
            let candidate = URL(fileURLWithPath: envPath).standardizedFileURL
            let mainPy = candidate.appendingPathComponent("harness/__main__.py").path
            let attrs = try? FileManager.default.attributesOfItem(atPath: candidate.path)
            let isSym = (attrs?[.type] as? FileAttributeType) == .typeSymbolicLink
            if !isSym && FileManager.default.fileExists(atPath: mainPy) {
                return candidate
            }
        }
        if let bundled = Bundle.main.infoDictionary?["MAHWorkspacePath"] as? String,
           !bundled.isEmpty,
           FileManager.default.fileExists(atPath: bundled) {
            return URL(fileURLWithPath: bundled).standardizedFileURL
        }
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        if FileManager.default.fileExists(atPath: cwd.appendingPathComponent("harness/__main__.py").path) {
            return cwd
        }
        let homeCandidate = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Projects/mac-agent-harness")
        return homeCandidate
    }

    public static func resolveStateDirURL() -> URL {
        if let envState = ProcessInfo.processInfo.environment["LOCAL_HARNESS_STATE"],
           !envState.isEmpty {
            return URL(fileURLWithPath: envState).standardizedFileURL
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".local/state/mac-agent-harness")
    }

    private static func findPythonExecutable() -> String? {
        let candidates = [
            "/opt/homebrew/bin/python3",
            "/usr/local/bin/python3",
            "/usr/bin/python3",
        ]
        for path in candidates {
            if FileManager.default.isExecutableFile(atPath: path) {
                return path
            }
        }
        return nil
    }

    public func start(
        workspaceURL: URL = resolveWorkspaceURL(),
        stateDirURL: URL = resolveStateDirURL()
    ) throws -> Session {
        stop()

        guard FileManager.default.fileExists(atPath: workspaceURL.appendingPathComponent("harness/__main__.py").path) else {
            throw BridgeError.workspaceMissing(workspaceURL.path)
        }
        guard let python = Self.findPythonExecutable() else {
            throw BridgeError.pythonNotFound
        }

        let token = KeychainStore.generateRandomToken(byteCount: 32)
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: python)
        proc.arguments = [
            "-B",
            "-m", "harness",
            "bridge",
            "--workspace", workspaceURL.path,
            "--state-dir", stateDirURL.path,
            "--token-stdin",
        ]
        proc.currentDirectoryURL = workspaceURL

        var env = ProcessInfo.processInfo.environment
        let basePath = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        let homeLocalBin = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".local/bin").path
        env["PATH"] = "\(homeLocalBin):\(basePath)"
        env["PYTHONUNBUFFERED"] = "1"
        // Guarantee no accidental token leakage via env
        env.removeValue(forKey: "MAH_BRIDGE_TOKEN")
        proc.environment = env

        let stdinPipe = Pipe()
        let stdoutPipe = Pipe()
        proc.standardInput = stdinPipe
        proc.standardOutput = stdoutPipe

        // Log stderr to a private file instead of an undrained Pipe so Python
        // can never deadlock after writing >64 KB of warnings.
        try? FileManager.default.createDirectory(
            at: stateDirURL,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        let stderrLogURL = stateDirURL.appendingPathComponent("bridge-stderr.log")
        if !FileManager.default.fileExists(atPath: stderrLogURL.path) {
            FileManager.default.createFile(
                atPath: stderrLogURL.path,
                contents: nil,
                attributes: [.posixPermissions: 0o600]
            )
        }
        let stderrHandle = try? FileHandle(forWritingTo: stderrLogURL)
        try? stderrHandle?.truncate(atOffset: 0)
        if let stderrHandle {
            proc.standardError = stderrHandle
        } else {
            proc.standardError = FileHandle.nullDevice
        }

        do {
            try proc.run()
        } catch {
            try? stderrHandle?.close()
            throw BridgeError.launchFailed(error.localizedDescription)
        }
        // Release parent's duplicate write descriptor so child owns it solely
        try? stderrHandle?.close()

        // Write secret token privately via stdin pipe and close write end.
        if let tokenData = "\(token)\n".data(using: .utf8) {
            try? stdinPipe.fileHandleForWriting.write(contentsOf: tokenData)
        }
        try? stdinPipe.fileHandleForWriting.close()

        // Read single handshake line off-thread with a real semaphore deadline.
        let handle = stdoutPipe.fileHandleForReading
        let done = DispatchSemaphore(value: 0)
        final class HandshakeBox: @unchecked Sendable {
            let lock = NSLock()
            var data: Data?
        }
        let box = HandshakeBox()
        DispatchQueue.global(qos: .userInitiated).async {
            var buffer = Data()
            while true {
                let chunk = handle.availableData
                if chunk.isEmpty { break }
                buffer.append(chunk)
                if let newline = buffer.firstIndex(of: 0x0A) {
                    box.lock.lock()
                    box.data = buffer.subdata(in: 0..<newline)
                    box.lock.unlock()
                    break
                }
                if buffer.count > 16_384 {
                    break
                }
            }
            done.signal()
        }

        let waitResult = done.wait(timeout: .now() + 8.0)
        box.lock.lock()
        let lineData = box.data
        box.lock.unlock()

        func readStderrTail() -> String {
            guard let raw = try? Data(contentsOf: stderrLogURL) else { return "" }
            let slice = raw.count > 2048 ? raw.suffix(2048) : raw[...]
            return String(data: slice, encoding: .utf8)?
                .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        }

        if waitResult == .timedOut {
            proc.terminate()
            try? handle.close()
            let errText = readStderrTail()
            throw BridgeError.handshakeFailed(errText.isEmpty ? "Timed out waiting for bridge handshake." : errText)
        }

        try? handle.close()

        guard let data = lineData,
              let handshake = try? JSONDecoder().decode(BridgeHandshake.self, from: data) else {
            if proc.isRunning {
                proc.terminate()
            }
            let errText = readStderrTail()
            throw BridgeError.handshakeFailed(errText.isEmpty ? "No JSON handshake received." : errText)
        }

        guard MetricFormatting.isLoopbackURL("http://\(handshake.host):\(handshake.port)") else {
            proc.terminate()
            throw BridgeError.invalidHandshakeHost(handshake.host)
        }

        guard let baseURL = URL(string: "http://127.0.0.1:\(handshake.port)") else {
            proc.terminate()
            throw BridgeError.handshakeFailed("Invalid loopback URL.")
        }

        let session = Session(
            baseURL: baseURL,
            token: token,
            port: handshake.port,
            pid: handshake.pid,
            workspaceURL: workspaceURL,
            stateDirURL: stateDirURL
        )
        lock.lock()
        self.process = proc
        self._currentSession = session
        lock.unlock()
        return session
    }

    public func stop() {
        lock.lock()
        let proc = self.process
        self.process = nil
        self._currentSession = nil
        lock.unlock()

        guard let proc, proc.isRunning else { return }
        proc.terminate()
        let deadline = Date().addingTimeInterval(6.0)
        while proc.isRunning && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.05)
        }
        if proc.isRunning {
            kill(proc.processIdentifier, SIGKILL)
        }
    }
}
