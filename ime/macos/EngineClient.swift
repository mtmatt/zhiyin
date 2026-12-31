import Foundation

/// Talks to ime/server.py over its Unix socket: one JSON object per line.
///
/// Every request runs on one serial queue, so replies match requests in order.
/// When the daemon is not reachable the client starts it (at most once a
/// minute) with `DaemonCommand.current`, and answers nil meanwhile: the
/// input method keeps working, only without candidates.
final class EngineClient {
    static let shared = EngineClient()

    private let queue = DispatchQueue(label: "org.zhiyin.engine")
    private let generationLock = NSLock()
    private var nextClientId = 1
    private var generations: [Int: Int] = [:]  // bumped per keystroke per controller; older rank requests are skipped
    private var currentInFlight: [Int: InFlight] = [:]
    private var lastCompleted: [Int: (generation: Int, reply: [String: Any])] = [:]
    private var fd: Int32 = -1
    private var buffer = Data()
    private var lastLaunch: Date?
    private let socketPath: String
    private let serverCommand: DaemonCommand?
    private let serverLog: String

    init(socketPath: String? = nil, serverCommand: DaemonCommand? = DaemonCommand.current) {
        let support = (NSHomeDirectory() as NSString)
            .appendingPathComponent("Library/Application Support/Zhiyin")
        self.socketPath = socketPath ?? (support as NSString).appendingPathComponent("engine.sock")
        self.serverLog = (support as NSString).appendingPathComponent("server.log")
        self.serverCommand = serverCommand
    }

    /// Allocates an isolated client ID so one input controller's `clear()` /
    /// `deactivateServer()` never cancels another controller's in-flight rank.
    func allocateClientId() -> Int {
        generationLock.lock()
        defer { generationLock.unlock() }
        let id = nextClientId
        nextClientId += 1
        return id
    }

    func releaseClientId(_ clientId: Int) {
        generationLock.lock()
        defer { generationLock.unlock() }
        generations.removeValue(forKey: clientId)
        currentInFlight.removeValue(forKey: clientId)
        lastCompleted.removeValue(forKey: clientId)
    }

    /// Marks every earlier `request` for `clientId` as stale and returns the new generation.
    func nextGeneration(for clientId: Int = 0) -> Int {
        generationLock.lock()
        defer { generationLock.unlock() }
        let next = (generations[clientId] ?? 0) + 1
        generations[clientId] = next
        lastCompleted.removeValue(forKey: clientId)
        return next
    }

    private func isCurrent(_ mine: Int, for clientId: Int) -> Bool {
        generationLock.lock()
        defer { generationLock.unlock() }
        return mine == (generations[clientId] ?? 0)
    }

    /// Runs the request off the main thread unless a newer generation for the
    /// same `clientId` has begun by the time it reaches the queue; `completion`
    /// runs on the main thread, with nil when the request was skipped or failed.
    func request(_ object: [String: Any], generation mine: Int, clientId: Int = 0,
                 completion: @escaping ([String: Any]?) -> Void) {
        let flight = InFlight(generation: mine)
        generationLock.lock()
        currentInFlight[clientId] = flight
        generationLock.unlock()
        queue.async {
            let reply = self.isCurrent(mine, for: clientId) ? self.roundTrip(object) : nil
            self.generationLock.lock()
            if let reply = reply, mine == (self.generations[clientId] ?? 0) {
                self.lastCompleted[clientId] = (generation: mine, reply: reply)
            }
            if self.currentInFlight[clientId] === flight {
                self.currentInFlight.removeValue(forKey: clientId)
            }
            self.generationLock.unlock()
            flight.finish(reply)
            DispatchQueue.main.async { completion(reply) }
        }
    }

    /// Reuses an in-flight (or just-completed) async `request` for `generation`
    /// on `clientId` if available, otherwise sends a synchronous request.
    /// Avoids duplicate IPC + ranking when Enter is pressed while the last
    /// keystroke is in flight or before its main-thread callback has run.
    func waitOrRequestSync(_ object: [String: Any], generation mine: Int, clientId: Int = 0,
                           timeout: TimeInterval = 2.5) -> [String: Any]? {
        generationLock.lock()
        if let done = lastCompleted[clientId], done.generation == mine {
            generationLock.unlock()
            return done.reply
        }
        let flight = (currentInFlight[clientId]?.generation == mine) ? currentInFlight[clientId] : nil
        generationLock.unlock()
        if let flight = flight {
            let deadline = Date().addingTimeInterval(timeout)
            guard flight.group.wait(timeout: .now() + timeout) == .success else { return nil }
            if let reply = flight.reply { return reply }
            let remaining = deadline.timeIntervalSinceNow
            if remaining > 0.05 {
                return requestSync(object, timeout: remaining)
            }
            return nil
        }
        return requestSync(object, timeout: timeout)
    }

    /// Waits at most `timeout` seconds for the reply, so a stalled daemon can
    /// never freeze the app the user is typing in; nil on timeout or failure.
    /// A late reply is still read off the socket and discarded.
    func requestSync(_ object: [String: Any], timeout: TimeInterval = 2.5) -> [String: Any]? {
        let done = DispatchSemaphore(value: 0)
        let box = ReplyBox()
        queue.async {
            box.reply = self.roundTrip(object)
            done.signal()
        }
        guard done.wait(timeout: .now() + timeout) == .success else { return nil }
        return box.reply
    }

    /// Fire and forget.
    func send(_ object: [String: Any]) {
        queue.async { _ = self.roundTrip(object) }
    }

    func startServerIfNeeded() {
        queue.async { _ = self.connect() }
    }

    // MARK: - On `queue` only

    private func connect() -> Bool {
        if fd >= 0 { return true }
        let s = socket(AF_UNIX, SOCK_STREAM, 0)
        guard s >= 0 else { return false }
        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let path = Array(socketPath.utf8)
        guard path.count < MemoryLayout.size(ofValue: addr.sun_path) else {
            close(s)
            return false
        }
        withUnsafeMutableBytes(of: &addr.sun_path) { raw in
            raw.copyBytes(from: path)  // the rest stays zero: NUL-terminated
        }
        let connected = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(s, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard connected == 0 else {
            close(s)
            launchServer()
            return false
        }
        var timeout = timeval(tv_sec: 2, tv_usec: 0)
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
        setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
        var on: Int32 = 1
        setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &on, socklen_t(MemoryLayout<Int32>.size))
        fd = s
        buffer.removeAll()
        return true
    }

    private func disconnect() {
        if fd >= 0 { close(fd) }
        fd = -1
        buffer.removeAll()
    }

    private func roundTrip(_ object: [String: Any]) -> [String: Any]? {
        guard var data = try? JSONSerialization.data(withJSONObject: object) else { return nil }
        data.append(0x0A)
        // If we reused an existing socket and the daemon closed/restarted it
        // (EPIPE / EOF), reconnect once so a transient broken pipe never dumps
        // raw Zhuyin on commit.
        for attempt in 0..<2 {
            let reused = fd >= 0
            guard connect() else { return nil }
            let written = data.withUnsafeBytes { raw -> Bool in
                var offset = 0
                while offset < raw.count {
                    let n = write(fd, raw.baseAddress! + offset, raw.count - offset)
                    if n <= 0 { return false }
                    offset += n
                }
                return true
            }
            if !written {
                disconnect()
                if reused && attempt == 0 { continue }
                return nil
            }
            var chunk = [UInt8](repeating: 0, count: 65536)
            var broken = false
            while true {
                if let newline = buffer.firstIndex(of: 0x0A) {
                    let line = buffer.subdata(in: buffer.startIndex..<newline)
                    buffer.removeSubrange(buffer.startIndex...newline)
                    return (try? JSONSerialization.jsonObject(with: line)) as? [String: Any]
                }
                let n = read(fd, &chunk, chunk.count)
                if n <= 0 {
                    let err = errno
                    disconnect()  // timeout or the daemon went away
                    let timedOut = (n < 0 && (err == EAGAIN || err == EWOULDBLOCK))
                    broken = !timedOut
                    break
                }
                buffer.append(contentsOf: chunk[0..<n])
            }
            if broken && reused && attempt == 0 { continue }
            return nil
        }
        return nil
    }

    private func launchServer() {
        if let last = lastLaunch, Date().timeIntervalSince(last) < 60 { return }
        guard let command = serverCommand else { return }
        lastLaunch = Date()
        let folder = (socketPath as NSString).deletingLastPathComponent
        try? FileManager.default.createDirectory(
            atPath: folder, withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700])
        if !FileManager.default.fileExists(atPath: serverLog) {
            FileManager.default.createFile(atPath: serverLog, contents: nil)
        }
        let log = FileHandle(forWritingAtPath: serverLog)
        log?.seekToEndOfFile()
        let process = Process()
        process.executableURL = URL(fileURLWithPath: command.executable)
        process.arguments = command.arguments
        process.environment = command.environment
        process.standardOutput = log
        process.standardError = log
        try? process.run()
    }
}

/// Carries a reply out of the queue for `requestSync`; written before the
/// semaphore signals and read only after it.
private final class ReplyBox {
    var reply: [String: Any]?
}

/// Tracks an in-flight async rank request so `waitOrRequestSync` can wait for
/// its reply instead of queuing a duplicate round-trip.
private final class InFlight {
    let generation: Int
    let group = DispatchGroup()
    var reply: [String: Any]?

    init(generation: Int) {
        self.generation = generation
        group.enter()
    }

    func finish(_ reply: [String: Any]?) {
        self.reply = reply
        group.leave()
    }
}

/// How to start the ranking daemon (ime/server.py).
///
/// A development build (ime/macos/build.sh) writes the command into
/// Info.plist as ZhiyinServerCommand: the checkout's .venv Python and its
/// ime/server.py, with the user's environment as it is. A release build
/// (release/build_app.sh) has none and runs what it carries in
/// Contents/Resources: python/bin/zhiyind (a copy of the bundled python3,
/// named so Activity Monitor tells the daemon apart) with
/// engine/ime/server.py, reading data/. The bundled Python runs isolated
/// (-I: no PYTHON* variables, no user site-packages, not even the script's
/// folder on sys.path, which server.py adds itself) and writes no bytecode
/// (-B; -I would ignore PYTHONDONTWRITEBYTECODE): the bundle is read-only
/// and signed.
/// ZHIYIN_BUNDLED tells zhiyin/engine/paths.py to keep the user's files in
/// ~/Library/Application Support/Zhiyin; the HF_* variables keep the model
/// libraries off the network.
struct DaemonCommand {
    let executable: String
    let arguments: [String]
    /// The whole environment to run it with: this process's, plus the
    /// bundled Python's variables.
    let environment: [String: String]
    /// Whether it is the release build's bundled Python.
    let bundled: Bool

    static let current: DaemonCommand? = resolve(Bundle.main)

    static func resolve(_ bundle: Bundle) -> DaemonCommand? {
        let inherited = ProcessInfo.processInfo.environment
        if let command = bundle.infoDictionary?["ZhiyinServerCommand"] as? [String],
           let executable = command.first {
            return DaemonCommand(executable: executable, arguments: Array(command.dropFirst()),
                                 environment: inherited, bundled: false)
        }
        guard let resources = bundle.resourceURL else { return nil }
        let python = resources.appendingPathComponent("python/bin/zhiyind").path
        let server = resources.appendingPathComponent("engine/ime/server.py").path
        guard FileManager.default.isExecutableFile(atPath: python) else { return nil }
        let extra = [
            "ZHIYIN_BUNDLED": "1",
            "ZHIYIN_DATA": resources.appendingPathComponent("data").path,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        ]
        return DaemonCommand(executable: python, arguments: ["-I", "-B", server],
                             environment: inherited.merging(extra) { _, new in new },
                             bundled: true)
    }
}
