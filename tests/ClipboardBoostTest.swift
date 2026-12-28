import Cocoa
import InputMethodKit

// Exercise the real activation hook without registering an input method.
class IMKInputController: InputMethodKit.IMKInputController {
    override func activateServer(_ sender: Any!) {}
}

// Reject even background queries at compile time, without racing a worker queue
// or touching the user's clipboard.
enum NSPasteboard {
    @available(*, unavailable, message: "Activation must not query the general pasteboard")
    static var general: AppKit.NSPasteboard { fatalError() }
}

final class EngineClient {
    static let shared = EngineClient()
    private(set) var starts = 0
    func startServerIfNeeded() { starts += 1 }
    func send(_ object: [String: Any]) { fatalError("unexpected engine request on activation") }
    func nextGeneration() -> Int { fatalError() }
    func request(_ object: [String: Any], generation: Int, completion: ([String: Any]?) -> Void) { fatalError() }
    func waitOrRequestSync(_ object: [String: Any], generation: Int) -> [String: Any]? { fatalError() }
}

NSApplication.shared.setActivationPolicy(.prohibited)
let controller = ZhiyinInputController()
controller.activateServer(nil)
controller.activateServer(nil)
precondition(EngineClient.shared.starts == 2)
print("OK")
