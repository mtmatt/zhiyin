import Foundation
import os
import ZhiyinCore

/// The engine (rust/zhiyin-core) for the keyboard process.
///
/// Call it from the main thread. Everything that touches the C engine runs on
/// one serial queue, as zhiyin_core.h requires, and answers come back on the
/// main thread, which never waits for the engine.
///
/// There is one per process: iOS makes a view controller for each text field
/// the keyboard appears in, sometimes two at a time, and neither the memory
/// nor the personal counts file has room for two engines.
final class ZhiyinCoreEngine {
    static let shared = ZhiyinCoreEngine(configuration: .keyboard())

    struct Configuration {
        var data: ZhiyinData
        /// The personal counts; nil keeps them in memory only.
        var personalFile: URL?
        /// Each cached prefix holds a next-token distribution over the whole
        /// vocabulary, 64 KiB; the desktop default of 512 would take 32 MiB.
        var maxPrefixCache: Int32 = 64
        /// The two performance cores of an iPhone.
        var threads: Int32 = 2
        /// What must be left before the model is loaded: Tone-30M CPU with
        /// mmap `.zytok` and minimal vocab adds ~11–13 MiB phys_footprint.
        var modelHeadroom = 16 << 20

        /// The bundled data, and counts in the extension's own container,
        /// which it may write without Full Access.
        static func keyboard() -> Configuration {
            let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            return Configuration(
                data: .inKeyboard(),
                personalFile: support?.appendingPathComponent("Zhiyin/model.json"))
        }
    }

    enum State: Equatable {
        case idle
        case starting
        /// Ranking by frequency, and by n-gram once it is attached.
        case ready
        case failed(String)
    }

    enum ModelState: Equatable {
        case notLoaded
        case loading
        case loaded
        /// Given up to stay within the memory limit.
        case unloaded
        case failed(String)
    }

    struct Ranking: Equatable {
        /// The Zhuyin that `candidates` answer.
        let symbols: String
        let candidates: [String]
        let milliseconds: Double
    }

    /// The text around the cursor, as the app tells it.
    struct TextContext: Equatable {
        var before: String
        var after: String?
        /// Deleting keys the app got since the last insertion; nil if unknown.
        var deleted: Int?
        /// Whether `before` stops short of the document's start; nil if unknown.
        var isCut: Bool?
    }

    private(set) var state = State.idle
    private(set) var modelState = ModelState.notLoaded

    private let configuration: Configuration
    private let queue = DispatchQueue(label: "org.zhiyin.engine", qos: .userInitiated)
    private let loaderQueue = DispatchQueue(label: "org.zhiyin.loader", qos: .utility)
    private let log = Logger(subsystem: "org.zhiyin.keyboard", category: "engine")
    private var pressure = MemoryPressurePolicy()
    private var criticalPressure: DispatchSourceMemoryPressure?

    /// Touched only on `queue`.
    private var engine: OpaquePointer?
    private var unsavedCommits = 0
    /// The keyboard can be terminated at any time, without a word.
    private static let commitsPerSave = 10

    /// What the main thread tells work already waiting in the queues.
    private struct Signals {
        var latestRank = 0
        var wantsModel = false
        var modelLoadGeneration = 0
        var isTornDown = false
    }
    private let signals = OSAllocatedUnfairLock(initialState: Signals())

    init(configuration: Configuration) {
        self.configuration = configuration
    }

    deinit {
        signals.withLock {
            $0.wantsModel = false
            $0.modelLoadGeneration += 1
            $0.isTornDown = true
        }
        criticalPressure?.cancel()
        if let engine { queue.async { zy_engine_destroy(engine) } }
    }

    // MARK: - Starting

    /// Starts the engine with the lexicon alone on `queue`, then opens the
    /// n-gram and the language model off-queue on `loaderQueue` and hands off
    /// ownership on `queue` via `zy_engine_set_ngram` / `zy_engine_set_lm`, so
    /// keys typed meanwhile are not stalled by off-queue model loading. Later
    /// calls do nothing.
    func start() {
        guard state == .idle else { return }
        state = .starting
        watchCriticalPressure()
        queue.async { [self] in
            let error = createEngine()
            DispatchQueue.main.async { [self] in
                if let error {
                    log.error("cannot start: \(error, privacy: .public)")
                    state = .failed(error)
                    return
                }
                state = .ready
                loadNgramOffQueue()
                loadModelIfAllowed()
            }
        }
    }

    /// The keyboard is on screen again: brings back a model given up long
    /// enough ago.
    func resume() {
        if modelState == .unloaded { loadModelIfAllowed() }
    }

    /// Returns what went wrong, if anything did.
    private func createEngine() -> String? {
        let began = DispatchTime.now()
        guard zy_api_version() == UInt32(ZY_API_VERSION) else {
            return "the engine speaks version \(zy_api_version()) of its interface, not \(ZY_API_VERSION)"
        }
        if let personal = configuration.personalFile {
            do {
                try FileManager.default.createDirectory(
                    at: personal.deletingLastPathComponent(), withIntermediateDirectories: true)
            } catch {
                log.error("no folder for the personal counts: \(error.localizedDescription, privacy: .public)")
            }
        }

        let data = configuration.data
        var strings = CStrings()
        defer { strings.free() }
        var config = zy_engine_default_config()
        config.api_version = UInt32(ZY_API_VERSION)
        config.data_dir = strings.copy(data.folder.path)
        config.lexicon_mmap = strings.copy(ifExists: data.lexicon)
        config.builtin_packs_dir = strings.copy(ifExists: data.packs)
        config.personal_path = strings.copy(configuration.personalFile?.path)
        config.max_prefix_cache = configuration.maxPrefixCache

        var created: OpaquePointer?
        let status = zy_engine_create(&config, &created)
        guard status == ZY_OK, let created else {
            let reason = message(of: created, status)
            if let created { zy_engine_destroy(created) }
            return reason
        }
        engine = created
        log.info("lexicon ready in \(Self.milliseconds(since: began)) ms")
        return nil
    }

    private func loadNgramOffQueue() {
        let file = configuration.data.ngram
        guard ZhiyinData.exists(file) else {
            log.error("no n-gram table in the bundle")
            return
        }
        let path = file.path
        let log = self.log
        loaderQueue.async { [weak self] in
            guard self?.isTornDown() == false else { return }
            let began = DispatchTime.now()
            var created: OpaquePointer?
            let status = zy_ngram_open(path, &created)
            guard status == ZY_OK, let ngram = created else {
                let reason = Self.errorMessage(of: nil, status)
                if let created { zy_ngram_destroy(created) }
                log.error("could not open the n-gram: \(reason, privacy: .private)")
                return
            }
            guard let self, !self.isTornDown() else {
                zy_ngram_destroy(ngram)
                return
            }
            self.queue.async { [weak self] in
                guard let self, let engine = self.engine, !self.isTornDown() else {
                    zy_ngram_destroy(ngram)
                    return
                }
                let setStatus = zy_engine_set_ngram(engine, ngram)
                if setStatus == ZY_OK {
                    self.log.info("n-gram ready in \(Self.milliseconds(since: began)) ms")
                } else {
                    self.report(setStatus, "attach the n-gram")
                }
            }
        }
    }

    // MARK: - Language model

    private func loadModelIfAllowed() {
        guard state == .ready, modelState != .loading, modelState != .loaded,
              pressure.mayLoadModel(at: Self.now)
        else { return }
        if let available = Self.availableMemory, available < configuration.modelHeadroom {
            log.error("only \(available >> 20) MiB left: going without the language model")
            modelState = .unloaded
            return
        }
        modelState = .loading
        let generation = signals.withLock { signals -> Int in
            signals.wantsModel = true
            signals.modelLoadGeneration += 1
            return signals.modelLoadGeneration
        }

        let data = configuration.data
        let threads = configuration.threads
        let maxPrefixCache = configuration.maxPrefixCache
        let log = self.log

        loaderQueue.async { [weak self] in
            // Memory may have run short or the engine may have torn down while waiting.
            guard self?.shouldKeepLoadingModel(generation: generation) == true else { return }

            let missing = [data.model, data.layerZeroTable, data.tokenizer].filter { !ZhiyinData.exists($0) }
            guard missing.isEmpty else {
                let error = "missing from the bundle: " + missing.map(\.lastPathComponent).joined(separator: ", ")
                DispatchQueue.main.async { [weak self] in
                    guard let self, self.modelState == .loading,
                          self.shouldKeepLoadingModel(generation: generation)
                    else { return }
                    log.error("no language model: \(error, privacy: .public)")
                    self.modelState = .failed(error)
                }
                return
            }

            let began = DispatchTime.now()
            var created: OpaquePointer?
            let status = zy_lm_create(
                data.model.path,
                data.layerZeroTable.path,
                data.tokenizer.path,
                Int32(ZY_BACKEND_CPU.rawValue),
                threads,
                maxPrefixCache,
                &created
            )
            guard status == ZY_OK, let lm = created else {
                let error = Self.errorMessage(of: nil, status)
                if let created { zy_lm_destroy(created) }
                DispatchQueue.main.async { [weak self] in
                    guard let self, self.modelState == .loading,
                          self.shouldKeepLoadingModel(generation: generation)
                    else { return }
                    log.error("no language model: \(error, privacy: .public)")
                    self.modelState = .failed(error)
                }
                return
            }

            guard let self, self.shouldKeepLoadingModel(generation: generation) else {
                zy_lm_destroy(lm)
                return
            }

            self.queue.async { [weak self] in
                guard let self, let engine = self.engine,
                      self.shouldKeepLoadingModel(generation: generation)
                else {
                    zy_lm_destroy(lm)
                    return
                }
                let setStatus = zy_engine_set_lm(engine, lm)
                let error: String?
                if setStatus == ZY_OK {
                    self.log.info("language model ready in \(Self.milliseconds(since: began)) ms")
                    error = nil
                } else {
                    error = self.message(of: engine, setStatus)
                }
                DispatchQueue.main.async { [weak self] in
                    guard let self, self.modelState == .loading,
                          self.shouldKeepLoadingModel(generation: generation)
                    else { return }
                    if let error {
                        self.log.error("no language model: \(error, privacy: .public)")
                        self.modelState = .failed(error)
                    } else {
                        self.modelState = .loaded
                    }
                }
            }
        }
    }

    private func isTornDown() -> Bool {
        signals.withLock { $0.isTornDown }
    }

    private func shouldKeepLoadingModel(generation: Int) -> Bool {
        signals.withLock { !$0.isTornDown && $0.wantsModel && $0.modelLoadGeneration == generation }
    }

    // MARK: - Typing

    /// Tells the engine what surrounds the cursor, when a word begins.
    func setContext(_ context: TextContext) {
        perform { engine in
            let cut: Int32 = context.isCut.map { $0 ? 1 : 0 } ?? -1
            self.report(zy_engine_observe_context(engine, context.before, cut), "read the context")
            let deleted = context.deleted.map(Int32.init(clamping:)) ?? -1
            self.report(
                zy_engine_set_context(engine, context.before, context.after, deleted, cut), "set the context")
        }
    }

    /// Ranks the candidates for `symbols`. Only the latest request is worth
    /// answering: earlier ones still waiting are dropped, and `completion` is
    /// not called for them. It gets nil when the engine cannot rank.
    func rank(symbols: String, rawKeys: String, completion: @escaping (Ranking?) -> Void) {
        let ticket = signals.withLock { signals -> Int in
            signals.latestRank += 1
            return signals.latestRank
        }
        queue.async { [self] in
            guard isLatest(ticket) else { return }
            let ranking = rankNow(symbols: symbols, rawKeys: rawKeys)
            DispatchQueue.main.async { [self] in
                if isLatest(ticket) { completion(ranking) }
            }
        }
    }

    /// Drops the requests still waiting: the word they are for is gone.
    func cancelRanking() {
        signals.withLock { $0.latestRank += 1 }
    }

    private func isLatest(_ ticket: Int) -> Bool {
        signals.withLock { $0.latestRank == ticket }
    }

    private func rankNow(symbols: String, rawKeys: String) -> Ranking? {
        guard let engine else { return nil }
        var result: UnsafePointer<ZyRankResult>?
        let status = zy_engine_rank(engine, symbols, rawKeys, &result)
        // A degraded engine still ranks, by frequency.
        guard status == ZY_OK || status == ZY_ERR_DEGRADED, let result = result?.pointee else {
            report(status, "rank")
            return nil
        }
        // The engine owns the strings only until the next call: copy them.
        let candidates = UnsafeBufferPointer(start: result.candidates, count: result.count)
            .compactMap { $0.map { String(cString: $0) } }
        return Ranking(symbols: symbols, candidates: candidates, milliseconds: result.total_ms)
    }

    /// A candidate was chosen: learn it. Pass `symbols` only for explicit
    /// non-top-1 picks (`index > 0`); pass `nil` when committing the #1 candidate.
    func commit(_ word: String, symbols: String? = nil) {
        perform { engine in
            self.report(zy_engine_commit(engine, word, symbols), "commit")
            self.committed(engine)
        }
    }

    /// Text that is not learned, only added to the context: punctuation, or
    /// Zhuyin that could not be converted.
    func commitText(_ text: String) {
        perform { engine in
            self.report(zy_engine_commit_text(engine, text), "commit text")
        }
    }

    /// Takes back the last commit, and what it taught.
    func undo() {
        perform { engine in
            var text: UnsafePointer<CChar>?
            self.report(zy_engine_undo(engine, &text), "undo")
        }
    }

    private func committed(_ engine: OpaquePointer) {
        unsavedCommits += 1
        if unsavedCommits >= Self.commitsPerSave { save(engine) }
        // Ready the likeliest next characters, unless the next word has begun.
        let ticket = signals.withLock { $0.latestRank }
        queue.async { [self] in
            guard isLatest(ticket), zy_engine_has_lm(engine) else { return }
            report(zy_engine_precompute(engine, Int32(ZY_PRECOMPUTE_AFTER_CONTEXT.rawValue), nil), "precompute")
        }
    }

    private func save(_ engine: OpaquePointer) {
        let status = zy_engine_save(engine)
        report(status, "save the personal counts")
        if status == ZY_OK { unsavedCommits = 0 }
    }

    // MARK: - Memory

    /// The keyboard is leaving the screen: saves what was learned and lets go
    /// of what can be read again. The process is suspended soon after, so ask
    /// for the time to finish.
    func suspend() {
        let finished = DispatchSemaphore(value: 0)
        queue.async { [self] in
            defer { finished.signal() }
            guard let engine else { return }
            if unsavedCommits > 0 { save(engine) }
            trim(engine, ZY_TRIM_AGGRESSIVE)
        }
        #if os(iOS)
        ProcessInfo.processInfo.performExpiringActivity(withReason: "Saving learned words") { expired in
            // Called a second time, during the first, when the time is up.
            if expired { finished.signal() } else { finished.wait() }
        }
        #endif
    }

    /// Memory runs short. First the caches and mapped pages go; if that was
    /// not enough, the language model goes too, and typing continues with the
    /// lexicon and the n-gram.
    func relieveMemory(critical: Bool = false) {
        let hasModel = modelState == .loaded || modelState == .loading
        guard let relief = pressure.warned(at: Self.now, critical: critical, hasModel: hasModel) else { return }
        if relief == .unloadModel {
            log.error("memory is short: unloading the language model")
            modelState = .unloaded
            signals.withLock {
                $0.wantsModel = false
                $0.modelLoadGeneration += 1
            }
        }
        perform { engine in
            self.trim(engine, relief == .unloadModel ? ZY_TRIM_UNLOAD_LM : ZY_TRIM_AGGRESSIVE)
        }
    }

    private func trim(_ engine: OpaquePointer, _ level: ZyTrimLevel) {
        report(zy_engine_trim(engine, Int32(level.rawValue)), "trim")
    }

    private func watchCriticalPressure() {
        let source = DispatchSource.makeMemoryPressureSource(eventMask: .critical, queue: .main)
        source.setEventHandler { [weak self] in self?.relieveMemory(critical: true) }
        source.activate()
        criticalPressure = source
    }

    /// What the process may still use before the system terminates it; nil
    /// where there is no limit to ask about (the simulator, the tests).
    private static var availableMemory: Int? {
        #if os(iOS) && !targetEnvironment(simulator)
        return os_proc_available_memory()
        #else
        return nil
        #endif
    }

    // MARK: - Helpers

    /// Runs `body` on the queue, if the engine runs.
    private func perform(_ body: @escaping (OpaquePointer) -> Void) {
        queue.async { [self] in
            if let engine { body(engine) }
        }
    }

    private func report(_ status: ZyStatus, _ action: String) {
        guard status != ZY_OK else { return }
        // The engine's message may quote what was typed: keep it private.
        log.error("could not \(action, privacy: .public): \(self.message(of: self.engine, status), privacy: .private)")
    }

    private func message(of engine: OpaquePointer?, _ status: ZyStatus) -> String {
        Self.errorMessage(of: engine, status)
    }

    private static func errorMessage(of engine: OpaquePointer?, _ status: ZyStatus) -> String {
        let text = zy_engine_last_error(engine).map { String(cString: $0) } ?? ""
        return text.isEmpty ? "status \(status.rawValue)" : text
    }

    private static var now: TimeInterval { ProcessInfo.processInfo.systemUptime }

    private static func milliseconds(since start: DispatchTime) -> UInt64 {
        (DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds) / 1_000_000
    }
}

/// C copies of the strings that a ZyEngineConfig points to while it is read.
private struct CStrings {
    private var copies: [UnsafeMutablePointer<CChar>] = []

    mutating func copy(_ string: String?) -> UnsafePointer<CChar>? {
        guard let string, let copy = strdup(string) else { return nil }
        copies.append(copy)
        return UnsafePointer(copy)
    }

    mutating func copy(ifExists file: URL) -> UnsafePointer<CChar>? {
        copy(ZhiyinData.exists(file) ? file.path : nil)
    }

    mutating func free() {
        copies.forEach { Darwin.free($0) }
        copies = []
    }
}
