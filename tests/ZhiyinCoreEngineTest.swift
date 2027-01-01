import Foundation

// The iOS keyboard's logic that needs no iOS: the engine wrapper against
// tests/ios/zhiyin_core_stub.c, and the types the view controller is built on.

@_silgen_name("stub_take_calls") func stubTakeCalls() -> UnsafeMutablePointer<CChar>
@_silgen_name("stub_overlaps") func stubOverlaps() -> Int32
@_silgen_name("stub_set_rank_delay") func stubSetRankDelay(_ microseconds: Int32)
@_silgen_name("stub_set_lm_load_delay") func stubSetLmLoadDelay(_ microseconds: Int32)
@_silgen_name("stub_set_ngram_load_delay") func stubSetNgramLoadDelay(_ microseconds: Int32)

func check(_ condition: Bool, _ message: String, line: Int = #line) {
    guard !condition else { return }
    FileHandle.standardError.write(Data("line \(line): \(message)\n".utf8))
    exit(1)
}

func wait(_ what: String, line: Int = #line, until condition: () -> Bool) {
    let deadline = Date(timeIntervalSinceNow: 10)
    while !condition() {
        check(Date() < deadline, "timed out waiting for \(what)", line: line)
        RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.005))
    }
}

/// The calls since the last time, once there are at least `count` of them.
func calls(_ count: Int, line: Int = #line) -> [String] {
    var seen: [String] = []
    wait("\(count) engine calls", line: line) {
        let text = stubTakeCalls()
        defer { free(text) }
        seen += String(cString: text).split(separator: "\n").map(String.init)
        return seen.count >= count
    }
    return seen
}

func makeEngine(withModel: Bool) -> ZhiyinCoreEngine {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let data = ZhiyinData(folder: folder.appendingPathComponent("data"))
    let model = withModel ? [data.model, data.layerZeroTable, data.tokenizer] : []
    for file in [data.lexicon, data.ngram] + model {
        try! FileManager.default.createDirectory(
            at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try! Data().write(to: file)
    }
    return ZhiyinCoreEngine(
        configuration: .init(data: data, personalFile: folder.appendingPathComponent("own/model.json")))
}

// MARK: Engine wrapper

func testStartsWithLexiconThenAddsTheRest() {
    let engine = makeEngine(withModel: true)
    engine.start()
    engine.start()
    wait("the model") { engine.modelState == .loaded }
    let seen = calls(5)
    check(seen.first == "create(cache=64 personal=1)", "wrong create call: \(seen)")
    guard let openNgram = seen.firstIndex(of: "ngram_open(char3.zyng)"),
          let setNgram = seen.firstIndex(of: "set_ngram(char3.zyng)"),
          let createLm = seen.firstIndex(of: "lm_create(backend=0 threads=2 cache=64)"),
          let setLm = seen.firstIndex(of: "set_lm(1)")
    else {
        check(false, "missing off-queue startup calls: \(seen)")
        return
    }
    check(openNgram < setNgram, "ngram attached before open: \(seen)")
    check(openNgram < createLm, "lm_create ran before ngram_open: \(seen)")
    check(createLm < setLm, "lm attached before create: \(seen)")
    check(setNgram < setLm, "lm attached before ngram: \(seen)")
}

func testGoesWithoutAMissingModel() {
    let engine = makeEngine(withModel: false)
    engine.start()
    wait("the missing model") { if case .failed = engine.modelState { return true } else { return false } }
    check(engine.state == .ready, "a missing model stopped the engine")
    var ranking: ZhiyinCoreEngine.Ranking?
    engine.rank(symbols: "ㄋㄏ", rawKeys: "sc") { ranking = $0 }
    wait("a ranking") { ranking != nil }
    check(ranking?.symbols == "ㄋㄏ" && ranking?.candidates.first == "一ㄋㄏ", "wrong ranking")
    _ = calls(4)
}

func testRanksOnlyTheLatest() {
    let engine = makeEngine(withModel: false)
    engine.start()
    wait("the engine") { engine.state == .ready }
    _ = calls(3)  // create, ngram_open, set_ngram
    stubSetRankDelay(50_000)
    var answered: [String] = []
    engine.rank(symbols: "ㄋ", rawKeys: "s") { answered.append($0!.symbols) }
    _ = calls(1)  // it is being ranked now
    for symbols in ["ㄋㄏ", "ㄋㄏㄇ", "ㄋㄏㄇㄚ"] {
        engine.rank(symbols: symbols, rawKeys: "") { answered.append($0!.symbols) }
    }
    wait("the last answer") { !answered.isEmpty }
    check(answered == ["ㄋㄏㄇㄚ"], "answered \(answered)")
    check(calls(1) == ["rank(ㄋㄏㄇㄚ)"], "ranked a request that was out of date")
    stubSetRankDelay(0)
}

func testTellsContextThenCommits() {
    let engine = makeEngine(withModel: true)
    engine.start()
    wait("the model") { engine.modelState == .loaded }
    _ = calls(5)
    engine.setContext(.init(before: "前文", after: "後", deleted: 2, isCut: nil))
    engine.commit("你好", symbols: nil)
    check(calls(4) == [
        "observe_context(前文)", "set_context(前文|後 deleted=2 cut=-1)", "commit(你好|NULL)", "precompute(NULL)",
    ], "wrong calls for a top-1 commit")
    engine.commit("擬好", symbols: "ㄋㄏ")
    check(calls(2) == [
        "commit(擬好|ㄋㄏ)", "precompute(NULL)",
    ], "wrong calls for a non-top-1 commit")
    engine.suspend()
    check(calls(2) == ["save()", "trim(1)"], "did not save and trim when leaving")
    engine.suspend()
    check(calls(1) == ["trim(1)"], "saved with nothing to save")
}

func testGivesUpTheModelLast() {
    let engine = makeEngine(withModel: true)
    engine.start()
    wait("the model") { engine.modelState == .loaded }
    _ = calls(5)
    engine.relieveMemory()
    engine.relieveMemory()  // another view controller, the same warning
    check(calls(1) == ["trim(1)"], "the first warning did not release the caches")
    engine.relieveMemory(critical: true)
    check(engine.modelState == .unloaded, "the model is still there")
    check(calls(1) == ["trim(2)"], "the model was not unloaded")
    engine.resume()
    var ranking: ZhiyinCoreEngine.Ranking?
    engine.rank(symbols: "ㄋ", rawKeys: "s") { ranking = $0 }
    wait("a ranking without the model") { ranking?.candidates.isEmpty == false }
    check(calls(1) == ["rank(ㄋ)"], "loaded the model again at once")
}

func testRanksWhileModelLoadsOffQueue() {
    stubSetLmLoadDelay(150_000)
    defer { stubSetLmLoadDelay(0) }
    let engine = makeEngine(withModel: true)
    engine.start()
    wait("lm_create in flight") { engine.state == .ready && engine.modelState == .loading }
    var ranking: ZhiyinCoreEngine.Ranking?
    engine.rank(symbols: "ㄋㄏ", rawKeys: "sc") { ranking = $0 }
    wait("ranking during model load") { ranking != nil }
    check(engine.modelState == .loading, "rank waited for LM load to finish")
    check(ranking?.candidates.first == "一ㄋㄏ", "wrong ranking during LM load")
    wait("model finishes loading") { engine.modelState == .loaded }
    let seen = calls(6)
    check(seen.contains("rank(ㄋㄏ)") && seen.contains("set_lm(1)"), "missing rank or set_lm: \(seen)")
}

func testUnloadsModelInFlightDestroysHandle() {
    stubSetLmLoadDelay(120_000)
    defer { stubSetLmLoadDelay(0) }
    let engine = makeEngine(withModel: true)
    engine.start()
    wait("lm_create started") {
        let seen = calls(4)  // create, ngram_open, set_ngram, lm_create (order of set_ngram/lm_create may vary)
        return seen.contains("lm_create(backend=0 threads=2 cache=64)")
    }
    check(engine.modelState == .loading, "expected model to still be loading")
    engine.relieveMemory(critical: true)
    check(engine.modelState == .unloaded, "expected modelState == .unloaded")
    let after = calls(2)  // trim(2) on queue, lm_destroy() when zy_lm_create finishes
    check(after.contains("trim(2)") && after.contains("lm_destroy()"), "expected trim(2) and lm_destroy(), got \(after)")
    check(!after.contains("set_lm(1)"), "attached LM after memory pressure unload: \(after)")
    check(engine.modelState == .unloaded, "modelState flipped back after unload")
}

func testTeardownInFlightDestroysHandle() {
    stubSetLmLoadDelay(120_000)
    defer { stubSetLmLoadDelay(0) }
    do {
        let engine = makeEngine(withModel: true)
        engine.start()
        let seen = calls(4)
        check(seen.contains("lm_create(backend=0 threads=2 cache=64)"), "lm_create did not start: \(seen)")
    }
    let after = calls(1)
    check(after == ["lm_destroy()"], "expected lm_destroy() on teardown, got \(after)")
}

// MARK: Types

func testMemoryPressurePolicy() {
    var policy = MemoryPressurePolicy()
    check(policy.mayLoadModel(at: 0), "no model from the start")
    check(policy.warned(at: 100, critical: false, hasModel: true) == .releaseCaches, "first warning")
    check(policy.warned(at: 100.5, critical: false, hasModel: true) == nil, "the same warning")
    check(policy.warned(at: 300, critical: false, hasModel: true) == .releaseCaches, "a warning much later")
    check(policy.warned(at: 310, critical: false, hasModel: true) == .unloadModel, "a repeated warning")
    check(!policy.mayLoadModel(at: 400) && policy.mayLoadModel(at: 430), "cooldown")
    check(policy.warned(at: 320, critical: true, hasModel: false) == .releaseCaches, "nothing to unload")
    check(policy.warned(at: 500, critical: true, hasModel: true) == .unloadModel, "a critical warning")
    check(!policy.mayLoadModel(at: 9_999), "loaded a model that does not fit")
}

func testComposingBuffer() {
    var buffer = ComposingBuffer()
    check(!buffer.append("ˇ", rawKey: "3"), "a tone came first")
    for (symbol, key) in [("ㄋ", "s"), ("ㄧ", "u"), ("ˇ", "3"), ("ㄏ", "c")] {
        check(buffer.append(symbol, rawKey: key), "refused \(symbol)")
    }
    check(buffer.text == "ㄋㄧˇㄏ" && buffer.rawText == "su3c", "wrong text")
    var rest = buffer
    rest.removePrefix("ㄋㄧ")
    check(rest.text == "ㄏ" && rest.rawText == "c", "kept a tone with no syllable")
    rest = buffer
    rest.removePrefix("ㄇ")
    check(rest.isEmpty, "kept symbols of another word")
    buffer.deleteLast()
    check(buffer.text == "ㄋㄧˇ" && buffer.rawText == "su3", "wrong deletion")
}

func testLayouts() {
    let rows = KeyboardLayout.layout(for: .zhuyin, needsNextKeyboardKey: true).rows
    var keys: [String: String] = [:]
    for case .zhuyin(let symbol, let rawKey) in rows.joined().map(\.action) { keys[symbol] = rawKey }
    check(keys.count == 41, "\(keys.count) Zhuyin keys")
    check(keys["ㄅ"] == "1" && keys["ㄥ"] == "/" && keys["ㄦ"] == "-" && keys["˙"] == "7", "not Dachen")
    for plane in [KeyboardPlane.zhuyin, .english, .punctuation, .symbols] {
        for needsKey in [true, false] {
            let layout = KeyboardLayout.layout(for: plane, needsNextKeyboardKey: needsKey)
            let actions = layout.rows.joined().map(\.action)
            check(Set(actions).count == actions.count, "\(plane) has a key twice")
            check(actions.contains(.nextKeyboard) == needsKey, "\(plane): next-keyboard key")
            check([.delete, .space, .enter].allSatisfy(actions.contains), "\(plane) lacks an editing key")
            check(layout.rows.joined().allSatisfy { $0.width >= 1 }, "\(plane) has a key too narrow")
        }
    }
}

func testZhiyinDataTokenizerFallback() {
    check(ZhiyinCoreEngine.Configuration.keyboard().modelHeadroom == (16 << 20), "unexpected modelHeadroom")
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let models = folder.appendingPathComponent("models")
    try! FileManager.default.createDirectory(at: models, withIntermediateDirectories: true)
    let data = ZhiyinData(folder: folder)
    check(data.tokenizer.lastPathComponent == "zhiyin-2.1-tone-30m.zytok", "default tokenizer should be .zytok")

    let json = models.appendingPathComponent("zhiyin-2.1-tone-30m-tokenizer.json")
    try! Data().write(to: json)
    check(data.tokenizer.lastPathComponent == "zhiyin-2.1-tone-30m-tokenizer.json", "should fall back to .json")

    let zytok = models.appendingPathComponent("zhiyin-2.1-tone-30m.zytok")
    try! Data().write(to: zytok)
    check(data.tokenizer.lastPathComponent == "zhiyin-2.1-tone-30m.zytok", "should prefer .zytok over .json")
}

testStartsWithLexiconThenAddsTheRest()
testGoesWithoutAMissingModel()
testRanksOnlyTheLatest()
testTellsContextThenCommits()
testGivesUpTheModelLast()
testRanksWhileModelLoadsOffQueue()
testUnloadsModelInFlightDestroysHandle()
testTeardownInFlightDestroysHandle()
check(stubOverlaps() == 0, "the engine was called from two threads at once")
testMemoryPressurePolicy()
testComposingBuffer()
testLayouts()
testZhiyinDataTokenizerFallback()
print("OK")
