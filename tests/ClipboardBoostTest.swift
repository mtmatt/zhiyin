import Cocoa
import InputMethodKit

// Exercise the real activation hook without registering an input method.
class IMKInputController: InputMethodKit.IMKInputController {
    override func activateServer(_ sender: Any!) {}
}

// Supply one pasteboard snapshot per activation. Never touch the user's clipboard.
final class NSPasteboard {
    private static var generations = [0, 1, 2, 3, 5, 7, 7, 8]
    static let activations = generations.count
    static var general: NSPasteboard {
        precondition(!Thread.isMainThread, "format lookup can block on Universal Clipboard")
        return NSPasteboard(generations.removeFirst())
    }
    var changeCount: Int
    init(_ count: Int) { changeCount = count }
    var types: [AppKit.NSPasteboard.PasteboardType]? {
        switch changeCount {
        case 1: return [.string, .init("com.apple.is-remote-clipboard")]
        case 2: return [.init("org.nspasteboard.ConcealedType"), .string]
        case 3: changeCount += 1  // another copy while the format lookup was in flight
        case 5, 7, 8: break
        default: fatalError("unexpected lookup on first activation")
        }
        return [.string]
    }
    func string(forType type: AppKit.NSPasteboard.PasteboardType) -> String? {
        precondition(changeCount >= 5, "requested remote, sensitive or stale text")
        if changeCount == 5 { changeCount += 1 }  // another copy during the text read
        return changeCount == 8 ? "知音測試" : "青禾書店"
    }
}

final class EngineClient {
    static let shared = EngineClient()
    let done = DispatchSemaphore(value: 0)
    var sent = [String]()
    func send(_ object: [String: Any]) {
        guard object["op"] as? String == "boost", let text = object["text"] as? String else {
            fatalError("unexpected engine request")
        }
        sent.append(text)
        if text == "知音測試" { done.signal() }
    }
    func startServerIfNeeded() {}
    func nextGeneration() -> Int { fatalError() }
    func request(_ object: [String: Any], generation: Int, completion: ([String: Any]?) -> Void) { fatalError() }
    func waitOrRequestSync(_ object: [String: Any], generation: Int) -> [String: Any]? { fatalError() }
}

NSApplication.shared.setActivationPolicy(.prohibited)
let controller = ZhiyinInputController()
for _ in 0..<NSPasteboard.activations { controller.activateServer(nil) }
precondition(EngineClient.shared.done.wait(timeout: .now() + 3) == .success)
precondition(EngineClient.shared.sent == ["青禾書店", "知音測試"])
print("OK")
