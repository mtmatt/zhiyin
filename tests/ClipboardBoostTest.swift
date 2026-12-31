import Cocoa
import InputMethodKit

// Exercise the real activation hook without registering an input method.
class IMKInputController: InputMethodKit.IMKInputController {
    override func activateServer(_ sender: Any!) {}
}

// Activation must leave the clipboard alone, even in the background: asking only
// for its types can contact another device (Universal Clipboard). So any use of
// NSPasteboard.general in the sources compiled here is an error; a feature that
// reads it when the user asks will have to relax this stub.
enum NSPasteboard {
    @available(*, unavailable, message: "The input method must not query the clipboard on its own")
    static var general: AppKit.NSPasteboard { fatalError() }
}

final class EngineClient {
    static let shared = EngineClient()
    private(set) var starts = 0
    func startServerIfNeeded() { starts += 1 }
    func allocateClientId() -> Int { 1 }
    func releaseClientId(_ clientId: Int) {}
    func send(_ object: [String: Any]) { fatalError("unexpected engine request on activation") }
    func nextGeneration(for clientId: Int = 0) -> Int { fatalError() }
    func request(_ object: [String: Any], generation: Int, clientId: Int = 0, completion: ([String: Any]?) -> Void) { fatalError() }
    func waitOrRequestSync(_ object: [String: Any], generation: Int, clientId: Int = 0) -> [String: Any]? { fatalError() }
}

NSApplication.shared.setActivationPolicy(.prohibited)
let controller = ZhiyinInputController()
controller.activateServer(nil)
controller.activateServer(nil)
precondition(EngineClient.shared.starts == 2)
print("OK")
