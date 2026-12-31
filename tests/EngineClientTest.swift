import Foundation

guard CommandLine.arguments.count >= 2 else {
    fatalError("usage: check-engine-client <socket-path>")
}
let socketPath = CommandLine.arguments[1]
let client = EngineClient(socketPath: socketPath, serverCommand: nil)

// 1. Cross-controller isolation: controller B clearing/deactivating must NOT
// cancel controller A's in-flight ranking (previously caused nil -> raw Zhuyin dump).
let clientA = client.allocateClientId()
let clientB = client.allocateClientId()

let genA = client.nextGeneration(for: clientA)
client.request(["op": "rank", "symbols": "ㄧㄡㄕㄏㄡ", "delay_ms": 120], generation: genA, clientId: clientA) { _ in }
// Immediately simulate another IMKInputController deactivating and calling clear().
_ = client.nextGeneration(for: clientB)
let reply1 = client.waitOrRequestSync(["op": "rank", "symbols": "ㄧㄡㄕㄏㄡ"], generation: genA, clientId: clientA)
let cands1 = reply1?["candidates"] as? [String] ?? []
precondition(cands1.first == "有時候", "cross-controller cancel broke reply: \(String(describing: reply1))")

// 2. Completed-in-flight handoff race: async request finishes on background queue
// BEFORE main-thread completion drains; waitOrRequestSync must reuse lastCompleted
// without sending a duplicate round-trip.
let genA2 = client.nextGeneration(for: clientA)
client.request(["op": "rank", "symbols": "ㄧㄡㄕㄏㄡ", "tag": "handoff"], generation: genA2, clientId: clientA) { _ in }
Thread.sleep(forTimeInterval: 0.15)  // background queue finishes, main RunLoop has NOT pumped!
let reply2 = client.waitOrRequestSync(["op": "rank", "symbols": "ㄧㄡㄕㄏㄡ", "tag": "handoff"], generation: genA2, clientId: clientA)
precondition((reply2?["candidates"] as? [String])?.first == "有時候", "handoff reply missing: \(String(describing: reply2))")
let callsAfterHandoff = reply2?["seq"] as? Int ?? -1

// 3. Ranking slower than the old 0.3s timeout (e.g. 450ms during GPU wake / with_after)
// must still succeed instead of timing out and dumping raw Zhuyin.
let genA3 = client.nextGeneration(for: clientA)
client.request(["op": "rank", "symbols": "ㄧㄡㄕㄏㄡ", "delay_ms": 450], generation: genA3, clientId: clientA) { _ in }
let reply3 = client.waitOrRequestSync(["op": "rank", "symbols": "ㄧㄡㄕㄏㄡ"], generation: genA3, clientId: clientA)
precondition((reply3?["candidates"] as? [String])?.first == "有時候", "450ms rank timed out: \(String(describing: reply3))")
let callsAfterSlow = reply3?["seq"] as? Int ?? -1
precondition(callsAfterSlow == callsAfterHandoff + 1, "handoff sent duplicate request: seq \(callsAfterHandoff) -> \(callsAfterSlow)")

// 4. Stale socket EOF/disconnect: mock server drops the reused connection once
// before answering; roundTrip must reconnect once and still return candidates.
let reply4 = client.requestSync(["op": "rank", "symbols": "ㄧㄡㄕㄏㄡ", "drop_once": true])
precondition((reply4?["candidates"] as? [String])?.first == "有時候", "stale socket retry failed: \(String(describing: reply4))")

client.releaseClientId(clientA)
client.releaseClientId(clientB)
print("OK")
