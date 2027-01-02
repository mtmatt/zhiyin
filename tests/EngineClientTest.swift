import Foundation

// MARK: - 1. Mock RequestHandler tests (isolation, cancellation, handoff, timeout, idle trim)

let lock = NSLock()
var seq = 0
var seenTags: [String] = []
var idleTrimCount = 0

let mockClient = EngineClient(
    idleTrimInterval: 0.12,
    requestHandler: { req in
        if let delayMs = req["delay_ms"] as? Int, delayMs > 0 {
            Thread.sleep(forTimeInterval: Double(delayMs) / 1000.0)
        }
        lock.lock()
        seq += 1
        let current = seq
        if let tag = req["tag"] as? String {
            seenTags.append(tag)
        }
        lock.unlock()
        return [
            "ok": true,
            "candidates": ["有時候", "有時後"],
            "total": 2,
            "seq": current,
        ]
    },
    onIdleTrim: {
        lock.lock()
        idleTrimCount += 1
        lock.unlock()
    }
)

// 1a. Cross-controller isolation: controller B clearing/deactivating must NOT
// cancel controller A's in-flight ranking (previously caused nil -> raw Zhuyin dump).
let clientA = mockClient.allocateClientId()
let clientB = mockClient.allocateClientId()

let genA = mockClient.nextGeneration(for: clientA)
mockClient.request(["op": "rank", "symbols": "ㄧㄡㄕㄏㄡ", "delay_ms": 120], generation: genA, clientId: clientA) { _ in }
_ = mockClient.nextGeneration(for: clientB)
let reply1 = mockClient.waitOrRequestSync(["op": "rank", "symbols": "ㄧㄡㄕㄏㄡ"], generation: genA, clientId: clientA)
let cands1 = reply1?["candidates"] as? [String] ?? []
precondition(cands1.first == "有時候", "cross-controller cancel broke reply: \(String(describing: reply1))")

// 1b. Same-controller generation cancellation: superseded queued request must
// be skipped before invoking the engine handler.
let genBlocker = mockClient.nextGeneration(for: clientB)
mockClient.request(["op": "rank", "symbols": "ㄅ", "delay_ms": 80, "tag": "blocker"], generation: genBlocker, clientId: clientB) { _ in }
let genStale = mockClient.nextGeneration(for: clientA)
mockClient.request(["op": "rank", "symbols": "ㄧ", "tag": "stale"], generation: genStale, clientId: clientA) { _ in }
let genFresh = mockClient.nextGeneration(for: clientA)
mockClient.request(["op": "rank", "symbols": "ㄧㄡ", "tag": "fresh"], generation: genFresh, clientId: clientA) { _ in }
let freshReply = mockClient.waitOrRequestSync(["op": "rank", "symbols": "ㄧㄡ", "tag": "fresh"], generation: genFresh, clientId: clientA)
precondition((freshReply?["candidates"] as? [String])?.first == "有時候", "fresh reply missing")
lock.lock()
let tagsSnapshot = seenTags
lock.unlock()
precondition(!tagsSnapshot.contains("stale"), "stale generation was NOT skipped: \(tagsSnapshot)")
precondition(tagsSnapshot.contains("fresh"), "fresh generation did not run: \(tagsSnapshot)")

// 1c. Completed-in-flight handoff race: async request finishes on background queue
// BEFORE main-thread completion drains; waitOrRequestSync must reuse lastCompleted
// without running a duplicate rank.
let genA2 = mockClient.nextGeneration(for: clientA)
mockClient.request(["op": "rank", "symbols": "ㄧㄡㄕㄏㄡ", "tag": "handoff"], generation: genA2, clientId: clientA) { _ in }
Thread.sleep(forTimeInterval: 0.15)  // background queue finishes, main RunLoop has NOT pumped!
let reply2 = mockClient.waitOrRequestSync(["op": "rank", "symbols": "ㄧㄡㄕㄏㄡ", "tag": "handoff"], generation: genA2, clientId: clientA)
precondition((reply2?["candidates"] as? [String])?.first == "有時候", "handoff reply missing: \(String(describing: reply2))")
let callsAfterHandoff = reply2?["seq"] as? Int ?? -1

// 1d. Ranking slower than 300ms (e.g. 450ms during GPU wake / with_after)
// must still succeed instead of timing out and dumping raw Zhuyin.
let genA3 = mockClient.nextGeneration(for: clientA)
mockClient.request(["op": "rank", "symbols": "ㄧㄡㄕㄏㄡ", "delay_ms": 450], generation: genA3, clientId: clientA) { _ in }
let reply3 = mockClient.waitOrRequestSync(["op": "rank", "symbols": "ㄧㄡㄕㄏㄡ"], generation: genA3, clientId: clientA)
precondition((reply3?["candidates"] as? [String])?.first == "有時候", "450ms rank timed out: \(String(describing: reply3))")
let callsAfterSlow = reply3?["seq"] as? Int ?? -1
precondition(callsAfterSlow == callsAfterHandoff + 1, "handoff sent duplicate request: seq \(callsAfterHandoff) -> \(callsAfterSlow)")

// 1e. Timeout protection: requestSync must return nil promptly when timeout is
// exceeded, and subsequent requests must still work cleanly.
let timedOut = mockClient.requestSync(["op": "rank", "symbols": "ㄧㄡ", "delay_ms": 250], timeout: 0.05)
precondition(timedOut == nil, "expected requestSync timeout to return nil")
let recovered = mockClient.requestSync(["op": "rank", "symbols": "ㄧㄡ"], timeout: 1.0)
precondition((recovered?["candidates"] as? [String])?.first == "有時候", "request after timeout failed")

// 1f. Idle cache trim fires after idle pause.
Thread.sleep(forTimeInterval: 0.22)
lock.lock()
let trimsObserved = idleTrimCount
lock.unlock()
precondition(trimsObserved >= 1, "expected idle trim callback to fire after pause")

mockClient.releaseClientId(clientA)
mockClient.releaseClientId(clientB)

// MARK: - 2. Backend default selection tests (M1 bench Section 5)

precondition(
    NativeEnginePaths.resolveBackendMode(ggufPath: "/data/models/zhiyin-2.1-motif-0.1b-q8_0.gguf", lowMemory: false) == ZY_BACKEND_METAL,
    "Motif-0.1B must default to Metal"
)
precondition(
    NativeEnginePaths.resolveBackendMode(ggufPath: "/data/models/zhiyin-2.1-tone-30m-q8_0.gguf", lowMemory: false) == ZY_BACKEND_CPU,
    "Tone-30M must default to CPU"
)
precondition(
    NativeEnginePaths.resolveBackendMode(ggufPath: "/data/models/zhiyin-2.1-motif-0.1b-q8_0.gguf", lowMemory: true) == ZY_BACKEND_CPU,
    "Low-memory mode must default to CPU"
)
precondition(
    NativeEnginePaths.resolveBackendMode(
        ggufPath: "/data/models/zhiyin-2.1-motif-0.1b-q8_0.gguf",
        lowMemory: false,
        environment: ["ZHIYIN_LM_BACKEND": "cpu"]
    ) == ZY_BACKEND_CPU,
    "ZHIYIN_LM_BACKEND=cpu override must take precedence"
)

// MARK: - 3. Path resolution tests (H2 sync_dir & L1 tilde expansion)

let tmpRoot = (NSTemporaryDirectory() as NSString).appendingPathComponent("zhiyin-cabi-test-\(UUID().uuidString)")
try! FileManager.default.createDirectory(atPath: tmpRoot, withIntermediateDirectories: true)
defer { try? FileManager.default.removeItem(atPath: tmpRoot) }

let fakeHome = "\(tmpRoot)/home"
let tildeData = "\(fakeHome)/custom-data"
let tildePacks = "\(fakeHome)/custom-packs"
try! FileManager.default.createDirectory(atPath: tildeData, withIntermediateDirectories: true)
try! FileManager.default.createDirectory(atPath: tildePacks, withIntermediateDirectories: true)

let resolvedDefault = NativeEnginePaths.resolve(
    environment: ["ZHIYIN_DATA": "~/custom-data", "ZHIYIN_PACKS_DIR": "~/custom-packs"],
    homeDirectory: fakeHome
)
precondition(!resolvedDefault.personalPathExplicit, "default personal path must not be marked explicit")
precondition(resolvedDefault.dataDir == tildeData, "ZHIYIN_DATA tilde not expanded: \(resolvedDefault.dataDir)")
precondition(resolvedDefault.builtinPacksDir == tildePacks, "ZHIYIN_PACKS_DIR tilde not expanded: \(String(describing: resolvedDefault.builtinPacksDir))")

let resolvedExplicit = NativeEnginePaths.resolve(
    environment: ["ZHIYIN_PERSONAL_DIR": "~/my-personal"],
    homeDirectory: fakeHome
)
precondition(resolvedExplicit.personalPathExplicit, "ZHIYIN_PERSONAL_DIR must mark personalPathExplicit=true")
precondition(resolvedExplicit.personalPath == "\(fakeHome)/my-personal/model.json", "unexpected personalPath: \(resolvedExplicit.personalPath)")

// A .gguf without a PLE sidecar is not a Zhiyin model; one with it is.
let modelsDir = "\(tildeData)/models"
try! FileManager.default.createDirectory(atPath: modelsDir, withIntermediateDirectories: true)
func resolvedGGUF() -> String? {
    NativeEnginePaths.resolve(environment: ["ZHIYIN_DATA": tildeData], homeDirectory: fakeHome).ggufPath
}
for name in ["qwen3-0.6b-base-f16.gguf", "tuned-q8_0.gguf"] {
    precondition(FileManager.default.createFile(atPath: "\(modelsDir)/\(name)", contents: nil))
}
precondition(resolvedGGUF() == nil, "a model without a PLE sidecar was chosen: \(String(describing: resolvedGGUF()))")
precondition(FileManager.default.createFile(atPath: "\(modelsDir)/tuned.zyple", contents: nil))
precondition(resolvedGGUF() == "\(modelsDir)/tuned-q8_0.gguf", "unexpected model: \(String(describing: resolvedGGUF()))")

// Tokenizer resolution prefers .zytok over .json, with model-specific sidecars before shared.
func resolvedTok(env: [String: String] = [:]) -> String? {
    var fullEnv = env
    fullEnv["ZHIYIN_DATA"] = tildeData
    return NativeEnginePaths.resolve(environment: fullEnv, homeDirectory: fakeHome).tokenizerPath
}
precondition(resolvedTok() == nil, "unexpected tokenizer when absent: \(String(describing: resolvedTok()))")
precondition(FileManager.default.createFile(atPath: "\(modelsDir)/tokenizer.json", contents: nil))
precondition(resolvedTok() == "\(modelsDir)/tokenizer.json", "expected shared tokenizer.json fallback")
precondition(FileManager.default.createFile(atPath: "\(modelsDir)/tokenizer.zytok", contents: nil))
precondition(resolvedTok() == "\(modelsDir)/tokenizer.zytok", "expected shared tokenizer.zytok over .json")
precondition(FileManager.default.createFile(atPath: "\(modelsDir)/tuned.tokenizer.json", contents: nil))
precondition(resolvedTok() == "\(modelsDir)/tuned.tokenizer.json", "expected model-specific .json over shared .zytok")
precondition(FileManager.default.createFile(atPath: "\(modelsDir)/tuned.zytok", contents: nil))
precondition(resolvedTok() == "\(modelsDir)/tuned.zytok", "expected model-specific .zytok over .json")
precondition(
    resolvedTok(env: ["ZHIYIN_TOKENIZER": "\(modelsDir)/tokenizer.json"]) == "\(modelsDir)/tokenizer.json",
    "ZHIYIN_TOKENIZER override must take precedence"
)

// MARK: - 4. Real C-ABI in-process lifecycle tests (C5, H2, H3, H7, M1)

func readStubStats() -> [String: Any] {
    var statsPtr: UnsafePointer<CChar>?
    let statsStatus = zy_engine_state_json(nil, &statsPtr)
    precondition(statsStatus == ZY_OK && statsPtr != nil, "stub stats unavailable")
    return try! JSONSerialization.jsonObject(
        with: Data(bytes: statsPtr!, count: strlen(statsPtr!))
    ) as! [String: Any]
}

// 4a. Off-queue LM & n-gram loading (C5) + default sync_dir personal_path=NULL (H2) + M1 ops.
let nativePaths = NativeEnginePaths(
    dataDir: tmpRoot,
    lexiconMmap: "\(tmpRoot)/lexicon.zylx",
    ngramMmap: "\(tmpRoot)/char3.zyng",
    personalPath: "\(tmpRoot)/model.json",
    personalPathExplicit: false,
    configPath: "\(tmpRoot)/config.json",
    builtinPacksDir: nil,
    userPacksDir: "\(tmpRoot)/packs",
    messagesPath: nil,
    logPath: nil,
    v03Dir: nil,
    ggufPath: "\(tmpRoot)/slow-lm-motif-0.1b-q8_0.gguf",
    plePath: "\(tmpRoot)/slow-lm.ple_layer0.zyple",
    tokenizerPath: "\(tmpRoot)/tokenizer.json",
    backendMode: ZY_BACKEND_METAL,
    lowMemoryMode: false,
    disableLM: false
)

let nativeClient = EngineClient(paths: nativePaths, idleTrimInterval: 0.12)
nativeClient.startEngineIfNeeded()

// C5: Even while zy_lm_create sleeps 180ms on org.zhiyin.loader, rank on
// org.zhiyin.engine must complete immediately (<100ms) in lexicon-only mode.
let rankStart = Date()
let nativeRank = nativeClient.requestSync([
    "op": "rank",
    "symbols": "ㄋㄧˇㄏㄠˇ",
    "raw_keys": "su3cl3",
    "context": "今天",
    "after": "",
    "cut": false,
    "deleted": Int.max,  // M1: must clamp cleanly via Int32(clamping:) without trapping
], timeout: 1.0)
let rankElapsed = Date().timeIntervalSince(rankStart)
precondition(nativeRank?["ok"] as? Bool == true, "native rank failed: \(String(describing: nativeRank))")
precondition((nativeRank?["candidates"] as? [String])?.first == "你好", "unexpected native candidates: \(String(describing: nativeRank))")
precondition(rankElapsed < 0.12, "rank stalled on off-queue LM load (\(rankElapsed)s)")

var stats = readStubStats()
precondition((stats["last_deleted"] as? Int) == Int(Int32.max), "deleted was not clamped to Int32.max: \(stats)")
precondition((stats["null_personal_creates"] as? Int) == 1, "H2: expected personal_path=NULL create: \(stats)")

// M1: boost without ttl must pass -1.0 (default tuning.boost_ttl), and numeric ttl (Int/Double) must pass through.
let boostDefault = nativeClient.requestSync(["op": "boost", "text": "知音"])
precondition(boostDefault?["ok"] as? Bool == true)
stats = readStubStats()
precondition(abs((stats["last_boost_ttl"] as? Double ?? 0.0) - (-1.0)) < 0.001, "expected default boost ttl -1.0: \(stats)")

let boostExplicit = nativeClient.requestSync(["op": "boost", "text": "知音", "ttl": 45])
precondition(boostExplicit?["ok"] as? Bool == true)
stats = readStubStats()
precondition(abs((stats["last_boost_ttl"] as? Double ?? 0.0) - 45.0) < 0.001, "expected explicit boost ttl 45.0: \(stats)")

// M1: undo must clear lastContext/lastAfter so the next rank with the same context calls zy_engine_set_context again.
let ctxBeforeUndo = readStubStats()["context_sets"] as? Int ?? 0
let undoReply = nativeClient.requestSync(["op": "undo"])
precondition(undoReply?["ok"] as? Bool == true)
_ = nativeClient.requestSync(["op": "rank", "symbols": "ㄋㄧˇ", "context": "今天", "after": ""])
let ctxAfterUndo = readStubStats()["context_sets"] as? Int ?? 0
precondition(ctxAfterUndo == ctxBeforeUndo + 1, "undo did not clear lastContext/lastAfter: \(ctxBeforeUndo) -> \(ctxAfterUndo)")

// M1: user-word mutation triggers immediate zy_engine_save.
let savesBeforeMut = readStubStats()["saves"] as? Int ?? 0
let addWord = nativeClient.requestSync(["op": "add_custom_word", "word": "知音", "reading": "ㄓ ㄧㄣ"])
precondition(addWord?["ok"] as? Bool == true)
let savesAfterMut = readStubStats()["saves"] as? Int ?? 0
precondition(savesAfterMut == savesBeforeMut + 1, "user-word mutation did not trigger immediate save: \(savesBeforeMut) -> \(savesAfterMut)")

// M1: 20 commits trigger periodic auto-save.
let savesBefore20 = readStubStats()["saves"] as? Int ?? 0
for _ in 0..<20 {
    let c = nativeClient.requestSync(["op": "commit", "word": "你好"])
    precondition(c?["ok"] as? Bool == true)
}
let savesAfter20 = readStubStats()["saves"] as? Int ?? 0
precondition(savesAfter20 >= savesBefore20 + 1, "20 commits did not trigger periodic auto-save: \(savesBefore20) -> \(savesAfter20)")

// Trigger one more dirty commit so idle trim flushes it.
_ = nativeClient.requestSync(["op": "commit", "word": "世界"])
let savesBeforeIdle = readStubStats()["saves"] as? Int ?? 0

// Wait for idle trim (120ms) and the off-queue LM load (180ms), with room for a
// slow machine. The stub's stats are read without a request, which would
// postpone the idle trim.
var savesAfterIdle = savesBeforeIdle
let idleDeadline = Date().addingTimeInterval(5)
repeat {
    Thread.sleep(forTimeInterval: 0.05)
    savesAfterIdle = readStubStats()["saves"] as? Int ?? 0
} while savesAfterIdle < savesBeforeIdle + 1 && Date() < idleDeadline
precondition(savesAfterIdle >= savesBeforeIdle + 1, "idle trim did not flush dirty commit: \(savesBeforeIdle) -> \(savesAfterIdle)")

var ping = nativeClient.requestSync(["op": "ping"])
let lmDeadline = Date().addingTimeInterval(5)
while ping?["has_lm"] as? Bool != true && Date() < lmDeadline {
    Thread.sleep(forTimeInterval: 0.05)
    ping = nativeClient.requestSync(["op": "ping"])
}
precondition(ping?["ok"] as? Bool == true && ping?["has_lm"] as? Bool == true, "expected LM attached off-queue: \(String(describing: ping))")

// Normal shutdown must complete in time and return true.
let cleanShutdown = nativeClient.shutdown(timeout: 4.5)
precondition(cleanShutdown, "expected clean shutdown to return true")

stats = readStubStats()
precondition((stats["creates"] as? Int) == 1, "expected 1 create: \(stats)")
precondition((stats["sync_ngram_attaches"] as? Int) == 0, "C5: must NOT call blocking zy_engine_attach_ngram: \(stats)")
precondition((stats["sync_lm_attaches"] as? Int) == 0, "C5: must NOT call blocking zy_engine_attach_lm: \(stats)")
precondition((stats["ngram_opens"] as? Int) == 1 && (stats["ngram_sets"] as? Int) == 1, "expected off-queue ngram open+set: \(stats)")
precondition((stats["lm_creates"] as? Int) == 1 && (stats["lm_sets"] as? Int) == 1, "expected off-queue lm create+set: \(stats)")
precondition((stats["lm_backend"] as? Int) == Int(ZY_BACKEND_METAL.rawValue), "expected Metal backend: \(stats)")
precondition((stats["trims"] as? Int ?? 0) >= 1, "expected >= 1 idle zy_engine_trim call: \(stats)")
precondition((stats["destroys"] as? Int) == 1, "expected 1 zy_engine_destroy on shutdown: \(stats)")

// 4b. C5 + H3: shutdown while off-queue LM load is still running must time out
// (returning false so main.swift uses _exit(0)) and destroy the late ZyLm* handle.
let racePaths = NativeEnginePaths(
    dataDir: tmpRoot,
    lexiconMmap: nil,
    ngramMmap: nil,
    personalPath: "\(tmpRoot)/explicit-model.json",
    personalPathExplicit: true,
    configPath: "\(tmpRoot)/config.json",
    builtinPacksDir: nil,
    userPacksDir: "\(tmpRoot)/packs",
    messagesPath: nil,
    logPath: nil,
    v03Dir: nil,
    ggufPath: "\(tmpRoot)/slow-lm-race.gguf",
    plePath: nil,
    tokenizerPath: nil,
    backendMode: ZY_BACKEND_CPU,
    lowMemoryMode: true,
    disableLM: false
)
let raceClient = EngineClient(paths: racePaths, idleTrimInterval: 0)
_ = raceClient.requestSync(["op": "ping"])
// Give loaderQueue a moment to enter zy_lm_create (180ms sleep).
Thread.sleep(forTimeInterval: 0.03)
let raceClean = raceClient.shutdown(timeout: 0.05)
precondition(!raceClean, "H3: expected shutdown during slow LM load to time out and return false")
// Wait for background zy_lm_create to finish and observe shutdown -> zy_lm_destroy.
Thread.sleep(forTimeInterval: 0.25)
stats = readStubStats()
precondition((stats["explicit_personal_creates"] as? Int) == 1, "H2: expected explicit personal_path create: \(stats)")
precondition((stats["lm_destroys"] as? Int ?? 0) >= 1, "C5: expected zy_lm_destroy when engine shut down mid-load: \(stats)")

// 4c. H7: retry cooldown after zy_engine_create failure instead of permanent one-shot failure.
let failOnceDir = "\(tmpRoot)/fail-once-dir"
let retryPaths = NativeEnginePaths(
    dataDir: failOnceDir,
    lexiconMmap: nil,
    ngramMmap: nil,
    personalPath: "\(tmpRoot)/retry-model.json",
    personalPathExplicit: true,
    configPath: "\(tmpRoot)/config.json",
    builtinPacksDir: nil,
    userPacksDir: "\(tmpRoot)/packs",
    messagesPath: nil,
    logPath: nil,
    v03Dir: nil,
    ggufPath: nil,
    plePath: nil,
    tokenizerPath: nil,
    backendMode: ZY_BACKEND_CPU,
    lowMemoryMode: false,
    disableLM: true
)
let retryClient = EngineClient(paths: retryPaths, idleTrimInterval: 0, createRetryCooldown: 0.08)
let attemptsBefore = readStubStats()["create_attempts"] as? Int ?? 0
precondition(retryClient.requestSync(["op": "ping"]) == nil, "first create should fail")
let attemptsAfterFirst = readStubStats()["create_attempts"] as? Int ?? 0
precondition(attemptsAfterFirst == attemptsBefore + 1)
// Immediate retry within cooldown must NOT call zy_engine_create again.
precondition(retryClient.requestSync(["op": "ping"]) == nil, "within cooldown should return nil")
let attemptsDuringCooldown = readStubStats()["create_attempts"] as? Int ?? 0
precondition(attemptsDuringCooldown == attemptsAfterFirst, "H7: create was called during cooldown")
// After cooldown elapses, retry must succeed.
Thread.sleep(forTimeInterval: 0.10)
let recoveredPing = retryClient.requestSync(["op": "ping"])
precondition(recoveredPing?["ok"] as? Bool == true, "H7: retry after cooldown failed: \(String(describing: recoveredPing))")
precondition(retryClient.shutdown(timeout: 4.5))

print("OK")
