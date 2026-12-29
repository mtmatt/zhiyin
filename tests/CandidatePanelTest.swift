import Cocoa
import InputMethodKit

// Mock EngineClient that lets the test hold an async ranking reply in flight
// so we can assert the candidate highlight never clears/blinks between keystrokes.
final class EngineClient {
    static let shared = EngineClient()
    private var generation = 0
    private var pendingCompletion: (([String: Any]?) -> Void)?
    var deferNextReply = false
    var nextReply: [String: Any] = ["candidates": ["我", "喔", "握", "臥"], "total": 4]

    func send(_ object: [String: Any]) {}
    func startServerIfNeeded() {}
    func nextGeneration() -> Int {
        generation += 1
        return generation
    }
    func request(_ object: [String: Any], generation: Int, completion: @escaping ([String: Any]?) -> Void) {
        if deferNextReply {
            pendingCompletion = completion
            return
        }
        completion(nextReply)
    }
    func flushPendingReply() {
        let cb = pendingCompletion
        pendingCompletion = nil
        cb?(nextReply)
    }
    func waitOrRequestSync(_ object: [String: Any], generation: Int) -> [String: Any]? {
        nextReply
    }
}

final class TestDocument: NSObject, IMKTextInput {
    var text = ""
    var marked = ""
    func string(_ value: Any?) -> String { (value as? NSAttributedString)?.string ?? value as? String ?? "" }
    func insertText(_ value: Any!, replacementRange: NSRange) {
        text += string(value)
        marked = ""
    }
    func setMarkedText(_ value: Any!, selectionRange: NSRange, replacementRange: NSRange) {
        marked = string(value)
    }
    func selectedRange() -> NSRange { NSRange(location: text.utf16.count, length: 0) }
    func markedRange() -> NSRange {
        NSRange(location: marked.isEmpty ? NSNotFound : text.utf16.count, length: marked.utf16.count)
    }
    func attributedSubstring(from range: NSRange) -> NSAttributedString! {
        NSAttributedString(string: (text as NSString).substring(with: range))
    }
    func length() -> Int { text.utf16.count }
    func characterIndex(
        for point: NSPoint, tracking mappingMode: IMKLocationToOffsetMappingMode,
        inMarkedRange: UnsafeMutablePointer<ObjCBool>!
    ) -> Int { 0 }
    func attributes(forCharacterIndex index: Int, lineHeightRectangle lineRect: UnsafeMutablePointer<NSRect>!)
        -> [AnyHashable: Any]!
    {
        lineRect.pointee = NSRect(x: 280, y: 500, width: 1, height: 20)
        return [:]
    }
    func validAttributesForMarkedText() -> [Any]! { [] }
    func overrideKeyboard(withKeyboardNamed keyboardUniqueName: String!) {}
    func selectMode(_ modeIdentifier: String!) {}
    func supportsUnicode() -> Bool { true }
    func bundleIdentifier() -> String! { "org.example.CandidatePanelTest" }
    func windowLevel() -> CGWindowLevel { 0 }
    func supportsProperty(_ property: TSMDocumentPropertyTag) -> Bool { false }
    func uniqueClientIdentifierString() -> String! { "TestDocument" }
    func string(from range: NSRange, actualRange: NSRangePointer!) -> String! {
        (text as NSString).substring(with: range)
    }
    func firstRect(forCharacterRange aRange: NSRange, actualRange: NSRangePointer!) -> NSRect { .zero }
}

guard let home = ProcessInfo.processInfo.environment["CFFIXED_USER_HOME"],
    URL(fileURLWithPath: NSHomeDirectory()).resolvingSymlinksInPath()
        == URL(fileURLWithPath: home).resolvingSymlinksInPath()
else {
    fatalError("Run via tests/test_candidate_panel.py with a temporary home")
}
NSApplication.shared.setActivationPolicy(.accessory)
func resetPreferences() {
    UserDefaults.standard.removeObject(forKey: Settings.panelThemeKey)
    UserDefaults.standard.removeObject(forKey: Settings.punctuationCandidatesKey)
}
resetPreferences()
defer { resetPreferences() }

let doc = TestDocument()
let controller = ZhiyinInputController()
let panel = ZhiyinInputController.activePanel

func press(_ chars: String, code: UInt16, flags: NSEvent.ModifierFlags = []) {
    let event = NSEvent.keyEvent(
        with: .keyDown, location: .zero, modifierFlags: flags, timestamp: 0,
        windowNumber: 0, context: nil, characters: chars, charactersIgnoringModifiers: chars,
        isARepeat: false, keyCode: code)!
    precondition(controller.handle(event, client: doc))
}

// 1. Steady non-blinking highlight across keystrokes while async ranking is pending.
EngineClient.shared.deferNextReply = false
EngineClient.shared.nextReply = ["candidates": ["我", "喔", "握", "臥"], "total": 4]
press("j", code: 38)  // ㄨ
precondition(panel.lastPage == ["我", "喔", "握", "臥"])
precondition(panel.lastSelected == 0, "expected row 0 highlighted after key 1")

// Type key 2 while the daemon reply is in flight: highlight must stay lit (0, never nil!).
EngineClient.shared.deferNextReply = true
EngineClient.shared.nextReply = ["candidates": ["我們", "完美", "無碼", "我沒"], "total": 4]
press("a", code: 0)   // ㄇ -> ㄨㄇ
precondition(
    panel.lastSelected == 0,
    "highlight blinked off (nil) while next ranking was pending: \(String(describing: panel.lastSelected))"
)

// Reply arrives: candidates update and highlight stays steady at 0.
EngineClient.shared.flushPendingReply()
precondition(panel.lastPage == ["我們", "完美", "無碼", "我沒"])
precondition(panel.lastSelected == 0)

// Cancel composition.
press("\u{1b}", code: 53)  // Esc
precondition(!panel.isVisible)

// 2. Theme menu exposes every PanelTheme, persists selection, and renders cleanly.
precondition(Settings.panelTheme == .system)
guard let themeMenuItem = controller.menu().item(withTitle: "候選視窗風格"),
      let submenu = themeMenuItem.submenu else {
    fatalError("Missing 候選視窗風格 submenu")
}
precondition(submenu.items.count == PanelTheme.allCases.count)
precondition(submenu.item(withTitle: PanelTheme.system.displayName)?.state == .on)

for theme in PanelTheme.allCases {
    guard let item = controller.menu().item(withTitle: "候選視窗風格")?.submenu?
            .item(withTitle: theme.displayName),
          let action = item.action else {
        fatalError("Missing menu item for theme \(theme)")
    }
    precondition(NSApp.sendAction(action, to: controller, from: item))
    precondition(Settings.panelTheme == theme, "Settings did not persist \(theme)")
    precondition(panel.theme == theme, "Panel did not apply \(theme)")
    precondition(
        controller.menu().item(withTitle: "候選視窗風格")?.submenu?
            .item(withTitle: theme.displayName)?.state == .on
    )
    // Exercise both candidate list and punctuation list rendering under every theme.
    panel.show(
        page: ["知音", "直覺", "注音", "自然"],
        selected: 0,
        footer: "1/3",
        caret: NSRect(x: 280, y: 500, width: 1, height: 20)
    )
    panel.showMarks(
        Punctuation.candidates(for: "，"),
        selected: 0,
        caret: NSRect(x: 280, y: 500, width: 1, height: 20)
    ) { _ in }
}
panel.hide()

print("OK")
