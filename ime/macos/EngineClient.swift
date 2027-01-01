import Foundation

/// Resolved filesystem layout and backend configuration for the in-process
/// native `zhiyin-core` engine (zero Python, zero Unix socket, zero daemon).
struct NativeEnginePaths {
    let dataDir: String
    let lexiconMmap: String?
    let ngramMmap: String?
    let personalPath: String
    let personalPathExplicit: Bool
    let configPath: String
    let builtinPacksDir: String?
    let userPacksDir: String
    let messagesPath: String?
    let logPath: String?
    let v03Dir: String?
    let ggufPath: String?
    let plePath: String?
    let tokenizerPath: String?
    let backendMode: ZyBackendMode
    let lowMemoryMode: Bool
    let disableLM: Bool

    init(
        dataDir: String,
        lexiconMmap: String?,
        ngramMmap: String?,
        personalPath: String,
        personalPathExplicit: Bool = false,
        configPath: String,
        builtinPacksDir: String?,
        userPacksDir: String,
        messagesPath: String?,
        logPath: String?,
        v03Dir: String?,
        ggufPath: String?,
        plePath: String?,
        tokenizerPath: String?,
        backendMode: ZyBackendMode,
        lowMemoryMode: Bool,
        disableLM: Bool
    ) {
        self.dataDir = dataDir
        self.lexiconMmap = lexiconMmap
        self.ngramMmap = ngramMmap
        self.personalPath = personalPath
        self.personalPathExplicit = personalPathExplicit
        self.configPath = configPath
        self.builtinPacksDir = builtinPacksDir
        self.userPacksDir = userPacksDir
        self.messagesPath = messagesPath
        self.logPath = logPath
        self.v03Dir = v03Dir
        self.ggufPath = ggufPath
        self.plePath = plePath
        self.tokenizerPath = tokenizerPath
        self.backendMode = backendMode
        self.lowMemoryMode = lowMemoryMode
        self.disableLM = disableLM
    }

    static func resolve(
        bundle: Bundle = .main,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        homeDirectory: String = NSHomeDirectory(),
        defaults: UserDefaults = .standard
    ) -> NativeEnginePaths {
        let fm = FileManager.default
        let support = (homeDirectory as NSString)
            .appendingPathComponent("Library/Application Support/Zhiyin")

        let dataDir = resolveDataDir(
            bundle: bundle, environment: environment, home: homeDirectory, fm: fm)
        let builtinPacksDir = resolveBuiltinPacksDir(
            bundle: bundle, dataDir: dataDir, environment: environment, home: homeDirectory, fm: fm)

        let personalDir: String
        let personalPathExplicit: Bool
        if let envPersonal = nonEmpty(environment["ZHIYIN_PERSONAL_DIR"]) {
            personalDir = expandTilde(envPersonal, home: homeDirectory)
            personalPathExplicit = true
        } else if let plistPersonal = nonEmpty(bundle.infoDictionary?["ZhiyinPersonalDir"] as? String) {
            personalDir = expandTilde(plistPersonal, home: homeDirectory)
            personalPathExplicit = true
        } else {
            personalDir = support
            personalPathExplicit = false
        }

        let personalPath = (personalDir as NSString).appendingPathComponent("model.json")
        let configPath = (support as NSString).appendingPathComponent("config.json")
        let userPacksDir = (support as NSString).appendingPathComponent("packs")
        let messagesCandidate = (personalDir as NSString).appendingPathComponent("messages.jsonl")
        let messagesPath = fm.fileExists(atPath: messagesCandidate) ? messagesCandidate : nil

        let config = readConfigJSON(at: configPath)
        let logPath = resolveLogPath(
            config: config, environment: environment, personalDir: personalDir, home: homeDirectory)

        let lowMemoryMode = isTruthy(environment["ZHIYIN_LOW_MEMORY"])
            || (config["low_memory"] as? Bool == true)
            || defaults.bool(forKey: "LowMemoryMode")
        let disableLM = isTruthy(environment["ZHIYIN_NO_LM"])

        let lexiconMmap = firstExistingFile(
            [
                nonEmpty(environment["ZHIYIN_LEXICON_MMAP"]).map { expandTilde($0, home: homeDirectory) },
                (dataDir as NSString).appendingPathComponent("lexicon.zylx"),
                (dataDir as NSString).appendingPathComponent("lexicon.bin"),
                (dataDir as NSString).appendingPathComponent("mcbopomofo/lexicon.zylx"),
            ],
            fm: fm
        )

        let ngramMmap = firstExistingFile(
            [
                nonEmpty(environment["ZHIYIN_NGRAM_MMAP"]).map { expandTilde($0, home: homeDirectory) },
                (dataDir as NSString).appendingPathComponent("corpora/ptt/char3.zyng"),
                (dataDir as NSString).appendingPathComponent("ngram.zyng"),
                (dataDir as NSString).appendingPathComponent("corpora/ptt/ngram.zyng"),
            ],
            fm: fm
        )

        let v03Candidate = (dataDir as NSString).appendingPathComponent("models/v03")
        let v03Dir = fm.fileExists(atPath: v03Candidate) ? v03Candidate : nil

        let modelsDir = (dataDir as NSString).appendingPathComponent("models")
        let ggufPath = disableLM ? nil : resolveGGUF(
            modelsDir: modelsDir,
            lowMemory: lowMemoryMode,
            environment: environment,
            home: homeDirectory,
            fm: fm
        )
        let plePath = ggufPath.flatMap {
            resolvePLE(
                ggufPath: $0,
                modelsDir: modelsDir,
                environment: environment,
                home: homeDirectory,
                fm: fm
            )
        }
        let tokenizerPath = ggufPath.flatMap {
            resolveTokenizer(
                ggufPath: $0,
                modelsDir: modelsDir,
                environment: environment,
                home: homeDirectory,
                fm: fm
            )
        }
        let backendMode = resolveBackendMode(
            ggufPath: ggufPath,
            lowMemory: lowMemoryMode,
            config: config,
            environment: environment
        )

        return NativeEnginePaths(
            dataDir: dataDir,
            lexiconMmap: lexiconMmap,
            ngramMmap: ngramMmap,
            personalPath: personalPath,
            personalPathExplicit: personalPathExplicit,
            configPath: configPath,
            builtinPacksDir: builtinPacksDir,
            userPacksDir: userPacksDir,
            messagesPath: messagesPath,
            logPath: logPath,
            v03Dir: v03Dir,
            ggufPath: ggufPath,
            plePath: plePath,
            tokenizerPath: tokenizerPath,
            backendMode: backendMode,
            lowMemoryMode: lowMemoryMode,
            disableLM: disableLM
        )
    }

    var backendDescription: String {
        switch backendMode {
        case ZY_BACKEND_METAL: return "Metal (llama.cpp)"
        case ZY_BACKEND_CPU: return "CPU (llama.cpp)"
        case ZY_BACKEND_AUTO: return "Auto (llama.cpp)"
        default: return "Unknown (\(backendMode.rawValue))"
        }
    }

    private static func resolveDataDir(
        bundle: Bundle, environment: [String: String], home: String, fm: FileManager
    ) -> String {
        if let envData = nonEmpty(environment["ZHIYIN_DATA"]) {
            return expandTilde(envData, home: home)
        }
        if let plistData = nonEmpty(bundle.infoDictionary?["ZhiyinDataDir"] as? String) {
            let expanded = expandTilde(plistData, home: home)
            if fm.fileExists(atPath: expanded) {
                return expanded
            }
        }
        if let resources = bundle.resourceURL {
            let bundled = resources.appendingPathComponent("data").path
            if fm.fileExists(atPath: bundled) {
                return bundled
            }
        }
        if let plistData = nonEmpty(bundle.infoDictionary?["ZhiyinDataDir"] as? String) {
            return expandTilde(plistData, home: home)
        }
        return (bundle.resourceURL?.appendingPathComponent("data").path) ?? "data"
    }

    private static func resolveBuiltinPacksDir(
        bundle: Bundle, dataDir: String, environment: [String: String], home: String, fm: FileManager
    ) -> String? {
        let candidates: [String?] = [
            nonEmpty(environment["ZHIYIN_PACKS_DIR"]).map { expandTilde($0, home: home) },
            nonEmpty(bundle.infoDictionary?["ZhiyinPacksDir"] as? String).map { expandTilde($0, home: home) },
            bundle.resourceURL?.appendingPathComponent("packs").path,
            ((dataDir as NSString).deletingLastPathComponent as NSString).appendingPathComponent("packs"),
        ]
        for case let path? in candidates {
            var isDir: ObjCBool = false
            if fm.fileExists(atPath: path, isDirectory: &isDir), isDir.boolValue {
                return path
            }
        }
        return nil
    }

    private static func resolveGGUF(
        modelsDir: String,
        lowMemory: Bool,
        environment: [String: String],
        home: String,
        fm: FileManager
    ) -> String? {
        if let envPath = nonEmpty(environment["ZHIYIN_GGUF"]) {
            let expanded = expandTilde(envPath, home: home)
            if fm.fileExists(atPath: expanded) { return expanded }
        }
        let motifNames = [
            "zhiyin-2.1-motif-0.1b-q8_0.gguf",
            "zhiyin-2.1-motif-0.1b-q4_0.gguf",
            "zhiyin-2-motif-0.1b-q8_0.gguf",
            "zhiyin-1-motif-0.1b-q8_0.gguf",
        ]
        let toneNames = [
            "zhiyin-2.1-tone-30m-q8_0.gguf",
            "zhiyin-2.1-tone-30m-q4_0.gguf",
            "zhiyin-2-tone-30m-q8_0.gguf",
        ]
        let preferred = lowMemory ? (toneNames + motifNames) : (motifNames + toneNames)
        for name in preferred {
            let candidate = (modelsDir as NSString).appendingPathComponent(name)
            if fm.fileExists(atPath: candidate) { return candidate }
        }
        // Any other Zhiyin model: one with its own PLE sidecar. Without one it is
        // some other model (a development data/ also holds Qwen3's), which must
        // not be run with Zhiyin's tokenizer.
        guard let entries = try? fm.contentsOfDirectory(atPath: modelsDir) else { return nil }
        for name in entries.sorted() where name.hasSuffix(".gguf") {
            let candidate = (modelsDir as NSString).appendingPathComponent(name)
            if firstExistingFile(pleSidecars(ofGGUF: candidate), fm: fm) != nil { return candidate }
        }
        return nil
    }

    private static func resolvePLE(
        ggufPath: String,
        modelsDir: String,
        environment: [String: String],
        home: String,
        fm: FileManager
    ) -> String? {
        let explicit = nonEmpty(environment["ZHIYIN_PLE"]).map { expandTilde($0, home: home) }
        let shared = (modelsDir as NSString).appendingPathComponent("ple_layer0.zyple")
        return firstExistingFile([explicit] + pleSidecars(ofGGUF: ggufPath) + [shared], fm: fm)
    }

    /// Where the PLE sidecar named after a model file may be.
    private static func pleSidecars(ofGGUF ggufPath: String) -> [String?] {
        let stem = (ggufPath as NSString).deletingPathExtension
        let baseStem = stripQuantSuffix(stem)
        return [
            "\(stem).ple_layer0.zyple",
            "\(stem).zyple",
            "\(baseStem).ple_layer0.zyple",
            "\(baseStem).zyple",
        ]
    }

    private static func resolveTokenizer(
        ggufPath: String,
        modelsDir: String,
        environment: [String: String],
        home: String,
        fm: FileManager
    ) -> String? {
        let stem = (ggufPath as NSString).deletingPathExtension
        let baseStem = stripQuantSuffix(stem)
        var candidates: [String?] = [
            nonEmpty(environment["ZHIYIN_TOKENIZER"]).map { expandTilde($0, home: home) },
            "\(stem).zytok",
            "\(stem).tokenizer.zytok",
            "\(baseStem).zytok",
            "\(baseStem).tokenizer.zytok",
            "\(baseStem)-tokenizer.zytok",
            "\(stem).tokenizer.json",
            "\(baseStem).tokenizer.json",
            "\(baseStem)-tokenizer.json",
            (modelsDir as NSString).appendingPathComponent("tokenizer.zytok"),
            (modelsDir as NSString).appendingPathComponent("tokenizer.json"),
        ]
        let isTone = (ggufPath as NSString).lastPathComponent.lowercased().contains("tone")
        let dirs = isTone
            ? ["zhiyin-2.1-tone-30m-mlx-8bit", "zhiyin-2.1-motif-0.1b-mlx-8bit"]
            : ["zhiyin-2.1-motif-0.1b-mlx-8bit", "zhiyin-2.1-tone-30m-mlx-8bit"]
        for dir in dirs {
            let dirPath = (modelsDir as NSString).appendingPathComponent(dir) as NSString
            candidates.append(dirPath.appendingPathComponent("tokenizer.zytok"))
            candidates.append(dirPath.appendingPathComponent("tokenizer.json"))
        }
        return firstExistingFile(candidates, fm: fm)
    }

    /// Per M1 macOS backend benchmark (docs/m1_macos_backend_bench.md Section 5):
    /// - Motif-0.1B defaults to Metal (`ZY_BACKEND_METAL`).
    /// - Tone-30M and low-memory mode default to CPU (`ZY_BACKEND_CPU`).
    static func resolveBackendMode(
        ggufPath: String?,
        lowMemory: Bool,
        config: [String: Any] = [:],
        environment: [String: String] = [:]
    ) -> ZyBackendMode {
        let override = nonEmpty(environment["ZHIYIN_LM_BACKEND"])
            ?? nonEmpty(config["lm_backend"] as? String)
        if let raw = override?.lowercased() {
            switch raw {
            case "cpu": return ZY_BACKEND_CPU
            case "metal", "gpu": return ZY_BACKEND_METAL
            case "auto": return ZY_BACKEND_AUTO
            default: break
            }
        }
        if lowMemory {
            return ZY_BACKEND_CPU
        }
        if let path = ggufPath, (path as NSString).lastPathComponent.lowercased().contains("tone") {
            return ZY_BACKEND_CPU
        }
        return ZY_BACKEND_METAL
    }

    private static func resolveLogPath(
        config: [String: Any],
        environment: [String: String],
        personalDir: String,
        home: String
    ) -> String? {
        if let envLog = nonEmpty(environment["ZHIYIN_LOG"]) {
            if envLog == "0" || envLog.lowercased() == "false" || envLog.lowercased() == "off" {
                return nil
            }
            if envLog == "1" || envLog.lowercased() == "true" || envLog.lowercased() == "on" {
                return (personalDir as NSString).appendingPathComponent("ime_log.jsonl")
            }
            return expandTilde(envLog, home: home)
        }
        if let raw = config["log"] as? Bool {
            return raw ? (personalDir as NSString).appendingPathComponent("ime_log.jsonl") : nil
        }
        if let raw = nonEmpty(config["log"] as? String) {
            return expandTilde(raw, home: home)
        }
        return nil
    }

    private static func readConfigJSON(at path: String) -> [String: Any] {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return [:]
        }
        return obj
    }

    private static func stripQuantSuffix(_ stem: String) -> String {
        for suffix in ["-q8_0", "-q4_0", "-q4_k_m", "-f16", "-bf16"] {
            if stem.lowercased().hasSuffix(suffix) {
                return String(stem.dropLast(suffix.count))
            }
        }
        return stem
    }

    private static func firstExistingFile(_ candidates: [String?], fm: FileManager) -> String? {
        for case let path? in candidates {
            if fm.fileExists(atPath: path) {
                return path
            }
        }
        return nil
    }

    private static func expandTilde(_ path: String, home: String) -> String {
        if path == "~" { return home }
        if path.hasPrefix("~/") {
            return (home as NSString).appendingPathComponent(String(path.dropFirst(2)))
        }
        return path
    }

    private static func nonEmpty(_ value: String?) -> String? {
        guard let trimmed = value?.trimmingCharacters(in: .whitespacesAndNewlines),
              !trimmed.isEmpty else { return nil }
        return trimmed
    }

    private static func isTruthy(_ value: String?) -> Bool {
        guard let v = nonEmpty(value)?.lowercased() else { return false }
        return v == "1" || v == "true" || v == "yes" || v == "on"
    }
}

/// Runs the Zhiyin v1.0 native Rust engine (`zhiyin-core`) directly in-process
/// via the C-ABI (`zhiyin_core.h`) on a single serial `DispatchQueue`.
///
/// Zero Python, zero Unix socket, zero LaunchAgent daemon:
/// - Phase 1 startup (`zy_engine_create` with mmap lexicon) completes in <100 ms
///   so the first keystroke gets lexicon-frequency candidates immediately.
/// - Phase 2 loads n-gram (`zy_ngram_open`) and LM (`zy_lm_create`) off-queue on
///   a background loader `DispatchQueue` (never blocking keystrokes during cold
///   Metal shader compilation), then hands ownership to `zy_engine_set_ngram`
///   (about 0.05 s) / `zy_engine_set_lm` (about 0.2 s) on the serial queue,
///   where each indexes the lexicon for the new part, defaulting to
///   `ZY_BACKEND_METAL` for Motif-0.1B and `ZY_BACKEND_CPU` for Tone-30M /
///   low-memory mode.
/// - Generation-based cancellation, `waitOrRequestSync` handoff, bounded
///   `requestSync` timeouts, periodic/idle auto-save, idle cache trim
///   (`ZY_TRIM_LIGHT`), memory-pressure trim, and graceful `zy_engine_save` on
///   termination are all preserved.
final class EngineClient {
    typealias RequestHandler = ([String: Any]) -> [String: Any]?

    static let shared = EngineClient()

    private static let maxCandidates = 400
    private static let defaultIdleTrimInterval: TimeInterval = 180.0
    private static let defaultCreateRetryCooldown: TimeInterval = 15.0
    private static let autoSaveCommitInterval = 20
    private static let userWordMutationOps: Set<String> = [
        "add_custom_word",
        "remove_custom_word",
        "block_word",
        "unblock_word",
        "forget_word",
    ]
    private static let terminationNotification = Notification.Name("NSApplicationWillTerminateNotification")

    private let queue = DispatchQueue(label: "org.zhiyin.engine", qos: .userInitiated)
    private let loaderQueue = DispatchQueue(label: "org.zhiyin.loader", qos: .utility)
    private let loaderGroup = DispatchGroup()
    private let generationLock = NSLock()
    private var nextClientId = 1
    private var generations: [Int: Int] = [:]
    private var currentInFlight: [Int: InFlight] = [:]
    private var lastCompleted: [Int: (generation: Int, reply: [String: Any])] = [:]
    private var activitySeq: UInt64 = 0
    private var shuttingDown = false

    // In-process native engine state (touched ONLY on `queue`).
    private let paths: NativeEnginePaths?
    private let requestHandler: RequestHandler?
    private let idleTrimInterval: TimeInterval
    private let createRetryCooldown: TimeInterval
    private let onIdleTrim: (() -> Void)?
    private var engine: OpaquePointer?
    private var lastCreateFailureAt: Date?
    private var deferredAttachScheduled = false
    private var ngramAttached = false
    private var lmAttached = false
    private var dirtySaves = 0
    private var lastContext: String?
    private var lastAfter: String?
    private var idleTrimWorkItem: DispatchWorkItem?
    private var precomputeWorkItem: DispatchWorkItem?
    private var memoryPressureSource: DispatchSourceMemoryPressure?
    private var terminationObserver: NSObjectProtocol?
    private var isShutDown = false

    init(
        paths: NativeEnginePaths? = nil,
        idleTrimInterval: TimeInterval = EngineClient.defaultIdleTrimInterval,
        createRetryCooldown: TimeInterval = EngineClient.defaultCreateRetryCooldown,
        requestHandler: RequestHandler? = nil,
        onIdleTrim: (() -> Void)? = nil
    ) {
        self.requestHandler = requestHandler
        self.paths = requestHandler == nil ? (paths ?? NativeEnginePaths.resolve()) : nil
        self.idleTrimInterval = idleTrimInterval
        self.createRetryCooldown = createRetryCooldown
        self.onIdleTrim = onIdleTrim

        if requestHandler == nil {
            installMemoryPressureHandler()
            terminationObserver = NotificationCenter.default.addObserver(
                forName: Self.terminationNotification,
                object: nil,
                queue: nil
            ) { [weak self] _ in
                self?.shutdown()
            }
        }
    }

    deinit {
        if let observer = terminationObserver {
            NotificationCenter.default.removeObserver(observer)
        }
        memoryPressureSource?.cancel()
        idleTrimWorkItem?.cancel()
        precomputeWorkItem?.cancel()
        if let eng = engine {
            _ = zy_engine_save(eng)
            zy_engine_destroy(eng)
            engine = nil
        }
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
        activitySeq &+= 1
        return next
    }

    private func isCurrent(_ mine: Int, for clientId: Int) -> Bool {
        generationLock.lock()
        defer { generationLock.unlock() }
        return mine == (generations[clientId] ?? 0)
    }

    private func bumpActivity() -> UInt64 {
        generationLock.lock()
        defer { generationLock.unlock() }
        activitySeq &+= 1
        return activitySeq
    }

    private func currentActivitySeq() -> UInt64 {
        generationLock.lock()
        defer { generationLock.unlock() }
        return activitySeq
    }

    private func isShuttingDown() -> Bool {
        generationLock.lock()
        defer { generationLock.unlock() }
        return shuttingDown
    }

    /// Runs the request off the main thread unless a newer generation for the
    /// same `clientId` has begun by the time it reaches the queue; `completion`
    /// runs on the main thread, with nil when the request was skipped or failed.
    func request(
        _ object: [String: Any],
        generation mine: Int,
        clientId: Int = 0,
        completion: @escaping ([String: Any]?) -> Void
    ) {
        let flight = InFlight(generation: mine)
        generationLock.lock()
        currentInFlight[clientId] = flight
        activitySeq &+= 1
        generationLock.unlock()
        queue.async {
            let reply = self.isCurrent(mine, for: clientId) ? self.execute(object) : nil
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
    /// on `clientId` if available, otherwise executes a synchronous request.
    /// Avoids duplicate ranking when Enter is pressed while the last keystroke
    /// is in flight or before its main-thread callback has run.
    func waitOrRequestSync(
        _ object: [String: Any],
        generation mine: Int,
        clientId: Int = 0,
        timeout: TimeInterval = 2.5
    ) -> [String: Any]? {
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

    /// Waits at most `timeout` seconds for the reply, so a slow operation can
    /// never freeze the app the user is typing in; nil on timeout or failure.
    func requestSync(_ object: [String: Any], timeout: TimeInterval = 2.5) -> [String: Any]? {
        _ = bumpActivity()
        let done = DispatchSemaphore(value: 0)
        let box = ReplyBox()
        queue.async {
            box.reply = self.execute(object)
            done.signal()
        }
        guard done.wait(timeout: .now() + timeout) == .success else { return nil }
        return box.reply
    }

    /// Fire and forget on the serial engine queue.
    func send(_ object: [String: Any]) {
        _ = bumpActivity()
        queue.async { _ = self.execute(object) }
    }

    /// Initializes the in-process native engine asynchronously (Phase 1 mmap
    /// lexicon immediately, followed by Phase 2 n-gram and LM attachment).
    func startEngineIfNeeded() {
        guard requestHandler == nil else { return }
        queue.async {
            _ = self.ensureEngineCreated()
        }
    }

    /// Compatibility alias preserved for InputController and existing tests.
    func startServerIfNeeded() {
        startEngineIfNeeded()
    }

    /// Trims engine caches asynchronously on the serial queue.
    func trim(level: ZyTrimLevel = ZY_TRIM_LIGHT) {
        queue.async {
            guard !self.isShutDown, let eng = self.engine else { return }
            _ = zy_engine_trim(eng, Int32(level.rawValue))
        }
    }

    /// Persists learned personal counts synchronously with a bounded timeout.
    @discardableResult
    func saveSync(timeout: TimeInterval = 2.0) -> Bool {
        if requestHandler != nil { return true }
        let done = DispatchSemaphore(value: 0)
        let box = BoolBox()
        queue.async {
            if let eng = self.engine {
                let ok = (zy_engine_save(eng) == ZY_OK)
                if ok {
                    self.dirtySaves = 0
                }
                box.value = ok
            }
            done.signal()
        }
        guard done.wait(timeout: .now() + timeout) == .success else { return false }
        return box.value
    }

    /// Gracefully saves learned counts and destroys the native engine handle.
    /// Safe to call from `NSApplication.willTerminateNotification` or `SIGTERM`.
    /// Returns `true` if both engine teardown and any active off-queue loader
    /// completed before `timeout`, or `false` if timed out (callers on `SIGTERM`
    /// should use `_exit(0)` on timeout to avoid C++ static destructor races).
    @discardableResult
    func shutdown(timeout: TimeInterval = 4.5) -> Bool {
        generationLock.lock()
        shuttingDown = true
        generationLock.unlock()

        let deadline = DispatchTime.now() + timeout
        let done = DispatchSemaphore(value: 0)
        queue.async {
            if !self.isShutDown {
                self.isShutDown = true
                self.idleTrimWorkItem?.cancel()
                self.idleTrimWorkItem = nil
                self.precomputeWorkItem?.cancel()
                self.precomputeWorkItem = nil
                self.memoryPressureSource?.cancel()
                self.memoryPressureSource = nil
                if let eng = self.engine {
                    let status = zy_engine_save(eng)
                    if status != ZY_OK {
                        NSLog("知音: zy_engine_save on shutdown failed (%d): %@",
                              status.rawValue, Self.lastErrorString(eng))
                    }
                    zy_engine_destroy(eng)
                    self.engine = nil
                    self.dirtySaves = 0
                }
            }
            done.signal()
        }
        guard done.wait(timeout: deadline) == .success else {
            return false
        }
        return loaderGroup.wait(timeout: deadline) == .success
    }

    // MARK: - Native engine lifecycle & execution (on `queue` only)

    private func installMemoryPressureHandler() {
        let source = DispatchSource.makeMemoryPressureSource(
            eventMask: [.warning, .critical],
            queue: queue
        )
        source.setEventHandler { [weak self] in
            guard let self = self, !self.isShutDown, let eng = self.engine else { return }
            let event = source.data
            if event.contains(.critical) {
                _ = zy_engine_trim(eng, Int32(ZY_TRIM_AGGRESSIVE.rawValue))
            } else if event.contains(.warning) {
                _ = zy_engine_trim(eng, Int32(ZY_TRIM_LIGHT.rawValue))
            }
        }
        memoryPressureSource = source
        source.resume()
    }

    /// Phase 1 (RFC Section 7.4): verify C-ABI version and create the engine
    /// with the mmap lexicon (<100 ms) so frequency-ranked candidates work
    /// immediately; then start off-queue Phase 2 (n-gram + LM loading).
    private func ensureEngineCreated() -> OpaquePointer? {
        if isShutDown { return nil }
        if let eng = engine { return eng }
        if let failedAt = lastCreateFailureAt,
           Date().timeIntervalSince(failedAt) < createRetryCooldown {
            return nil
        }

        guard let paths = paths else { return nil }

        let runtimeVersion = zy_api_version()
        let expectedVersion = UInt32(ZY_API_VERSION)
        guard runtimeVersion == expectedVersion else {
            lastCreateFailureAt = Date()
            NSLog("知音: C-ABI version mismatch (runtime=%u, expected=%u)",
                  runtimeVersion, expectedVersion)
            return nil
        }

        ensureSupportDirectory(for: paths.configPath)
        if paths.personalPathExplicit {
            ensureSupportDirectory(for: paths.personalPath)
        }

        let arena = CStringArena()
        var cfg = zy_engine_default_config()
        cfg.api_version = expectedVersion
        cfg.data_dir = arena.cString(paths.dataDir)
        cfg.lexicon_mmap = arena.cString(paths.lexiconMmap)
        // Load n-gram off-queue in Phase 2 so Phase 1 stays strictly
        // lexicon-only (<100 ms fast first-key startup).
        cfg.ngram_mmap = nil
        // Only pass personal_path when explicitly overridden; passing nil lets
        // zy_engine_create resolve storage via config.json (`sync_dir` &
        // `adopt_old_support`).
        cfg.personal_path = paths.personalPathExplicit ? arena.cString(paths.personalPath) : nil
        cfg.config_path = arena.cString(paths.configPath)
        cfg.builtin_packs_dir = arena.cString(paths.builtinPacksDir)
        cfg.user_packs_dir = arena.cString(paths.userPacksDir)
        cfg.messages_path = arena.cString(paths.messagesPath)
        cfg.log_path = arena.cString(paths.logPath)
        cfg.v03_dir = arena.cString(paths.v03Dir)
        cfg.max_prefix_cache = paths.lowMemoryMode ? 64 : 512

        var created: OpaquePointer?
        let status = withExtendedLifetime(arena) {
            zy_engine_create(&cfg, &created)
        }
        guard (status == ZY_OK || status == ZY_ERR_DEGRADED), let eng = created else {
            lastCreateFailureAt = Date()
            NSLog("知音: zy_engine_create failed (status=%d, data_dir=%@): %@",
                  status.rawValue, paths.dataDir, Self.lastErrorString(nil))
            return nil
        }
        lastCreateFailureAt = nil
        engine = eng
        scheduleDeferredAttachment()
        return eng
    }

    /// Phase 2 (RFC Section 7.4): load n-gram (`zy_ngram_open`) and LM
    /// (`zy_lm_create`) on a dedicated background loader queue so cold Metal
    /// shader compilation never stalls keystrokes on `queue`, then hand off
    /// ownership via `zy_engine_set_ngram` / `zy_engine_set_lm`. The hand-off
    /// runs on `queue` and indexes the lexicon for the new part (about 0.05 s
    /// for the n-gram, 0.2 s for the LM), so a key typed then waits for it.
    private func scheduleDeferredAttachment() {
        guard !deferredAttachScheduled, !isShutDown, let paths = paths else { return }
        deferredAttachScheduled = true

        if !ngramAttached, let zyngPath = paths.ngramMmap {
            ngramAttached = true
            let group = loaderGroup
            group.enter()
            loaderQueue.async { [weak self] in
                if self?.isShuttingDown() ?? true {
                    group.leave()
                    return
                }
                var loadedNgram: OpaquePointer?
                let status = zy_ngram_open(zyngPath, &loadedNgram)
                guard status == ZY_OK, let ngram = loadedNgram else {
                    NSLog("知音: zy_ngram_open(%@) failed (%d): %@",
                          zyngPath, status.rawValue, Self.lastErrorString(nil))
                    group.leave()
                    return
                }
                guard let self = self else {
                    zy_ngram_destroy(ngram)
                    group.leave()
                    return
                }
                self.queue.async { [weak self] in
                    defer { group.leave() }
                    guard let self = self, !self.isShutDown, let eng = self.engine else {
                        zy_ngram_destroy(ngram)
                        return
                    }
                    let setStatus = zy_engine_set_ngram(eng, ngram)
                    if setStatus != ZY_OK {
                        NSLog("知音: zy_engine_set_ngram(%@) failed (%d): %@",
                              zyngPath, setStatus.rawValue, Self.lastErrorString(eng))
                    }
                }
            }
        }

        if !lmAttached, !paths.disableLM, let ggufPath = paths.ggufPath {
            lmAttached = true
            let plePath = paths.plePath
            let tokenizerPath = paths.tokenizerPath
            let backend = Int32(paths.backendMode.rawValue)
            let backendDesc = paths.backendDescription
            let threads = Int32(max(1, min(4, ProcessInfo.processInfo.activeProcessorCount)))
            let maxPrefixCache: Int32 = paths.lowMemoryMode ? 64 : 512
            let group = loaderGroup
            group.enter()
            loaderQueue.async { [weak self] in
                if self?.isShuttingDown() ?? true {
                    group.leave()
                    return
                }
                var loadedLm: OpaquePointer?
                let status = zy_lm_create(
                    ggufPath,
                    plePath,
                    tokenizerPath,
                    backend,
                    threads,
                    maxPrefixCache,
                    &loadedLm
                )
                guard status == ZY_OK, let lm = loadedLm else {
                    NSLog("知音: zy_lm_create(%@, backend=%@) failed (%d): %@",
                          ggufPath, backendDesc, status.rawValue, Self.lastErrorString(nil))
                    group.leave()
                    return
                }
                guard let self = self else {
                    zy_lm_destroy(lm)
                    group.leave()
                    return
                }
                self.queue.async { [weak self] in
                    defer { group.leave() }
                    guard let self = self, !self.isShutDown, let eng = self.engine else {
                        zy_lm_destroy(lm)
                        return
                    }
                    let setStatus = zy_engine_set_lm(eng, lm)
                    if setStatus != ZY_OK {
                        NSLog("知音: zy_engine_set_lm(%@, backend=%@) failed (%d): %@",
                              ggufPath, backendDesc, setStatus.rawValue, Self.lastErrorString(eng))
                        return
                    }
                    self.scheduleIdleTrim()
                }
            }
        }
    }

    private func saveIfDirty(_ eng: OpaquePointer) {
        guard dirtySaves > 0 else { return }
        let status = zy_engine_save(eng)
        if status == ZY_OK {
            dirtySaves = 0
        } else {
            NSLog("知音: zy_engine_save failed (%d): %@",
                  status.rawValue, Self.lastErrorString(eng))
        }
    }

    private func execute(_ object: [String: Any]) -> [String: Any]? {
        if isShutDown { return nil }
        if let handler = requestHandler {
            let reply = handler(object)
            if onIdleTrim != nil {
                scheduleIdleTrim()
            }
            return reply
        }

        guard let eng = ensureEngineCreated() else { return nil }
        guard let op = object["op"] as? String else {
            return ["ok": false, "error": "missing op"]
        }

        switch op {
        case "rank":
            return handleRank(eng, object)
        case "ping":
            return [
                "ok": true,
                "has_lm": zy_engine_has_lm(eng),
                "degraded": zy_engine_is_degraded(eng),
            ]
        case "save":
            let status = zy_engine_save(eng)
            if status == ZY_OK {
                dirtySaves = 0
            }
            return ["ok": status == ZY_OK]
        case "boost":
            if let text = object["text"] as? String, !text.isEmpty {
                let ttl = (object["ttl"] as? NSNumber)?.doubleValue ?? -1.0
                _ = zy_engine_boost_text(eng, text, ttl)
            }
            return ["ok": true]
        case "screen":
            if let text = object["text"] as? String {
                _ = zy_engine_set_screen_text(eng, text)
            }
            return ["ok": true]
        default:
            let reply = dispatchJSON(eng, object)
            let ok = (reply?["ok"] as? Bool) ?? false
            if op == "commit" || op == "commit_text" || op == "commit_english" {
                lastContext = nil
                lastAfter = nil
                if ok {
                    dirtySaves += 1
                    if dirtySaves >= Self.autoSaveCommitInterval {
                        saveIfDirty(eng)
                    }
                }
                scheduleIdleTrim()
                if zy_engine_has_lm(eng), paths?.backendMode == ZY_BACKEND_METAL {
                    schedulePrecompute(kind: ZY_PRECOMPUTE_AFTER_CONTEXT, payload: nil)
                }
            } else if op == "focus_empty" {
                lastContext = ""
                lastAfter = ""
            } else if op == "undo" {
                lastContext = nil
                lastAfter = nil
                if ok {
                    dirtySaves += 1
                    scheduleIdleTrim()
                }
            } else if Self.userWordMutationOps.contains(op), ok {
                dirtySaves += 1
                saveIfDirty(eng)
            }
            return reply
        }
    }

    /// Direct C-ABI fast path for keystroke ranking (`zy_engine_rank`),
    /// avoiding JSON serialization/deserialization on every keystroke.
    private func handleRank(_ eng: OpaquePointer, _ object: [String: Any]) -> [String: Any]? {
        if let ctx = object["context"] as? String {
            let after = object["after"] as? String
            let cut: Int32 = (object["cut"] as? Bool).map { $0 ? 1 : 0 } ?? -1
            let deleted: Int32 = (object["deleted"] as? Int).map { Int32(clamping: $0) } ?? -1
            if ctx != lastContext {
                _ = zy_engine_observe_context(eng, ctx, cut)
                _ = zy_engine_set_context(eng, ctx, after, deleted, cut)
                lastContext = ctx
                lastAfter = after
            } else if after != lastAfter {
                _ = zy_engine_set_context(eng, ctx, after, -1, cut)
                lastAfter = after
            }
        }

        let symbols = (object["symbols"] as? String) ?? ""
        let rawKeys = object["raw_keys"] as? String
        if symbols.isEmpty && (rawKeys == nil || rawKeys!.isEmpty) {
            return ["ok": true, "candidates": [String](), "total": 0, "ms": 0.0]
        }

        var resultPtr: UnsafePointer<ZyRankResult>?
        let status = zy_engine_rank(eng, symbols, rawKeys, &resultPtr)
        guard (status == ZY_OK || status == ZY_ERR_DEGRADED), let ptr = resultPtr else {
            NSLog("知音: zy_engine_rank failed (%d): %@", status.rawValue, Self.lastErrorString(eng))
            return nil
        }

        let res = ptr.pointee
        let total = Int(res.count)
        let limit = min(total, Self.maxCandidates)
        var candidates: [String] = []
        candidates.reserveCapacity(limit)
        if let base = res.candidates {
            for i in 0..<limit {
                if let cstr = base[i] {
                    candidates.append(String(cString: cstr))
                }
            }
        }

        let ms = (res.total_ms * 10.0).rounded() / 10.0
        let lmMs = (res.lm_ms * 10.0).rounded() / 10.0

        if zy_engine_has_lm(eng) {
            scheduleIdleTrim()
            if symbols.count == 1 {
                schedulePrecompute(kind: ZY_PRECOMPUTE_FOR_SYMBOL, payload: symbols)
            } else if paths?.backendMode == ZY_BACKEND_METAL,
                      (2...6).contains(symbols.count),
                      !candidates.isEmpty {
                let top = candidates.prefix(8).joined(separator: "\n")
                schedulePrecompute(kind: ZY_PRECOMPUTE_FOR_CANDIDATES, payload: top)
            }
        }

        return [
            "ok": true,
            "candidates": candidates,
            "total": total,
            "ms": ms,
            "lm_ms": lmMs,
            "degraded": res.degraded,
        ]
    }

    /// Dispatches non-hot-path protocol ops (`commit`, `abandon`, `*_packs`,
    /// `*_user_words`, `undo`, etc.) through `zy_engine_request_json`.
    private func dispatchJSON(_ eng: OpaquePointer, _ object: [String: Any]) -> [String: Any]? {
        guard let data = try? JSONSerialization.data(withJSONObject: object),
              let reqString = String(data: data, encoding: .utf8) else {
            return nil
        }
        var outPtr: UnsafePointer<CChar>?
        let status = zy_engine_request_json(eng, reqString, &outPtr)
        guard (status == ZY_OK || status == ZY_ERR_DEGRADED), let cstr = outPtr else {
            NSLog("知音: zy_engine_request_json failed (%d): %@",
                  status.rawValue, Self.lastErrorString(eng))
            return nil
        }
        let replyData = Data(bytes: cstr, count: strlen(cstr))
        return (try? JSONSerialization.jsonObject(with: replyData)) as? [String: Any]
    }

    private func scheduleIdleTrim() {
        guard idleTrimInterval > 0 else { return }
        idleTrimWorkItem?.cancel()
        let expectedSeq = currentActivitySeq()
        let work = DispatchWorkItem { [weak self] in
            guard let self = self, !self.isShutDown else { return }
            guard self.currentActivitySeq() == expectedSeq else { return }
            if let hook = self.onIdleTrim {
                hook()
                return
            }
            guard let eng = self.engine else { return }
            _ = zy_engine_trim(eng, Int32(ZY_TRIM_LIGHT.rawValue))
            self.saveIfDirty(eng)
        }
        idleTrimWorkItem = work
        queue.asyncAfter(deadline: .now() + idleTrimInterval, execute: work)
    }

    private func schedulePrecompute(kind: ZyPrecomputeKind, payload: String?) {
        precomputeWorkItem?.cancel()
        let expectedSeq = currentActivitySeq()
        let work = DispatchWorkItem { [weak self] in
            guard let self = self, !self.isShutDown else { return }
            guard self.currentActivitySeq() == expectedSeq else { return }
            guard let eng = self.engine, zy_engine_has_lm(eng) else { return }
            _ = zy_engine_precompute(eng, Int32(kind.rawValue), payload)
        }
        precomputeWorkItem = work
        queue.asyncAfter(deadline: .now() + 0.015, execute: work)
    }

    private func ensureSupportDirectory(for filePath: String) {
        let dir = (filePath as NSString).deletingLastPathComponent
        guard !dir.isEmpty else { return }
        try? FileManager.default.createDirectory(
            atPath: dir,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
    }

    private static func lastErrorString(_ eng: OpaquePointer?) -> String {
        guard let cstr = zy_engine_last_error(eng) else { return "unknown error" }
        return String(cString: cstr)
    }
}

/// Allocates temporary NUL-terminated C strings for a struct-based C-ABI call
/// and frees all of them when the arena is deallocated.
private final class CStringArena {
    private var pointers: [UnsafeMutablePointer<CChar>] = []

    func cString(_ string: String?) -> UnsafePointer<CChar>? {
        guard let string = string, let dup = strdup(string) else { return nil }
        pointers.append(dup)
        return UnsafePointer(dup)
    }

    deinit {
        for ptr in pointers {
            free(ptr)
        }
    }
}

/// Carries a reply out of the queue for `requestSync`; written before the
/// semaphore signals and read only after it.
private final class ReplyBox {
    var reply: [String: Any]?
}

private final class BoolBox {
    var value = false
}

/// Tracks an in-flight async rank request so `waitOrRequestSync` can wait for
/// its reply instead of running a duplicate ranking pass.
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
