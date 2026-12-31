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

// MARK: - 3. Real C-ABI in-process lifecycle test (via linked C stub)

let tmpRoot = (NSTemporaryDirectory() as NSString).appendingPathComponent("zhiyin-cabi-test-\(UUID().uuidString)")
try! FileManager.default.createDirectory(atPath: tmpRoot, withIntermediateDirectories: true)
defer { try? FileManager.default.removeItem(atPath: tmpRoot) }

let nativePaths = NativeEnginePaths(
    dataDir: tmpRoot,
    lexiconMmap: "\(tmpRoot)/lexicon.zylx",
    ngramMmap: "\(tmpRoot)/char3.zyng",
    personalPath: "\(tmpRoot)/model.json",
    configPath: "\(tmpRoot)/config.json",
    builtinPacksDir: nil,
    userPacksDir: "\(tmpRoot)/packs",
    messagesPath: nil,
    logPath: nil,
    v03Dir: nil,
    ggufPath: "\(tmpRoot)/zhiyin-2.1-motif-0.1b-q8_0.gguf",
    plePath: "\(tmpRoot)/zhiyin-2.1-motif-0.1b.ple_layer0.zyple",
    tokenizerPath: "\(tmpRoot)/tokenizer.json",
    backendMode: ZY_BACKEND_METAL,
    lowMemoryMode: false,
    disableLM: false
)

let nativeClient = EngineClient(paths: nativePaths, idleTrimInterval: 0.10)
nativeClient.startEngineIfNeeded()

// Rank uses direct zy_engine_rank fast path; async ngram + LM attach complete on serial queue.
let nativeRank = nativeClient.requestSync([
    "op": "rank",
    "symbols": "ㄋㄧˇㄏㄠˇ",
    "raw_keys": "su3cl3",
    "context": "今天",
    "after": "",
    "cut": false,
    "deleted": 0,
])
precondition(nativeRank?["ok"] as? Bool == true, "native rank failed: \(String(describing: nativeRank))")
precondition((nativeRank?["candidates"] as? [String])?.first == "你好", "unexpected native candidates: \(String(describing: nativeRank))")

// Non-hot-path JSON op uses zy_engine_request_json.
let nativeCommit = nativeClient.requestSync(["op": "commit", "word": "你好"])
precondition(nativeCommit?["ok"] as? Bool == true, "native commit failed: \(String(describing: nativeCommit))")

// Wait for deferred attach + idle trim (`zy_engine_trim(eng, ZY_TRIM_LIGHT)`).
Thread.sleep(forTimeInterval: 0.25)

let ping = nativeClient.requestSync(["op": "ping"])
precondition(ping?["ok"] as? Bool == true && ping?["has_lm"] as? Bool == true, "expected LM attached: \(String(describing: ping))")

// Graceful shutdown must call zy_engine_save + zy_engine_destroy.
nativeClient.shutdown()

// Verify C stub telemetry via `zy_engine_state_json` (pass NULL -> global stub counters).
var statsPtr: UnsafePointer<CChar>?
let statsStatus = zy_engine_state_json(nil, &statsPtr)
precondition(statsStatus == ZY_OK && statsPtr != nil, "stub stats unavailable")
let statsJSON = try! JSONSerialization.jsonObject(
    with: Data(bytes: statsPtr!, count: strlen(statsPtr!))
) as! [String: Any]
precondition((statsJSON["creates"] as? Int) == 1, "expected 1 create: \(statsJSON)")
precondition((statsJSON["ngram_attaches"] as? Int) == 1, "expected 1 deferred ngram attach: \(statsJSON)")
precondition((statsJSON["lm_attaches"] as? Int) == 1, "expected 1 deferred LM attach: \(statsJSON)")
precondition((statsJSON["lm_backend"] as? Int) == Int(ZY_BACKEND_METAL.rawValue), "expected Metal backend: \(statsJSON)")
precondition((statsJSON["ranks"] as? Int) == 1, "expected 1 direct zy_engine_rank call: \(statsJSON)")
precondition((statsJSON["json_requests"] as? Int) == 1, "expected 1 zy_engine_request_json call: \(statsJSON)")
precondition((statsJSON["trims"] as? Int ?? 0) >= 1, "expected >= 1 idle zy_engine_trim call: \(statsJSON)")
precondition((statsJSON["saves"] as? Int ?? 0) >= 1, "expected >= 1 zy_engine_save on shutdown: \(statsJSON)")
precondition((statsJSON["destroys"] as? Int) == 1, "expected 1 zy_engine_destroy on shutdown: \(statsJSON)")

print("OK")
