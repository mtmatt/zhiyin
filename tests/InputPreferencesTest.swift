import Cocoa
import InputMethodKit

// What the composition shows, the shortcuts, and the two windows for them and
// for the user's words, against a stand-in for the ranking daemon.
final class EngineClient {
    static let shared = EngineClient()
    private(set) var requests: [[String: Any]] = []
    private(set) var sent: [[String: Any]] = []
    private var waiting: [([String: Any]?) -> Void] = []
    private var generation = 0
    var holdReplies = false
    var reply: [String: Any]?

    func send(_ object: [String: Any]) { sent.append(object) }
    func startServerIfNeeded() {}
    func allocateClientId() -> Int { 1 }
    func releaseClientId(_ clientId: Int) {}
    func nextGeneration(for clientId: Int = 0) -> Int {
        generation += 1
        return generation
    }
    func request(_ object: [String: Any], generation: Int, clientId: Int = 0, completion: @escaping ([String: Any]?) -> Void) {
        requests.append(object)
        if holdReplies { waiting.append(completion) } else { completion(reply) }
    }
    func waitOrRequestSync(_ object: [String: Any], generation: Int, clientId: Int = 0) -> [String: Any]? { reply }
    func releaseReplies() {
        let held = waiting
        waiting = []
        held.forEach { $0(reply) }
    }
}

final class TestDocument: NSObject, IMKTextInput {
    var text = ""
    var marked = ""
    var caret = 0
    func string(_ value: Any?) -> String { (value as? NSAttributedString)?.string ?? value as? String ?? "" }
    func insertText(_ value: Any!, replacementRange: NSRange) {
        text += string(value)
        marked = ""
    }
    func setMarkedText(_ value: Any!, selectionRange: NSRange, replacementRange: NSRange) {
        marked = string(value)
        caret = selectionRange.location
        precondition(NSMaxRange(selectionRange) <= marked.utf16.count, "the caret is outside [\(marked)]")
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
    func bundleIdentifier() -> String! { "org.example.InputPreferencesTest" }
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
    fatalError("Run via tests/test_input_preferences.py with a temporary home")
}
NSApplication.shared.setActivationPolicy(.accessory)
// cfprefsd can outlive the temporary home. Reset only the test executable's settings.
func resetPreferences() {
    for key in [
        Settings.compositionDisplayKey,
        Settings.panelOnArrowOnlyKey,
        KeyBindings.defaultsKey,
        Settings.punctuationCandidatesKey,
    ] {
        UserDefaults.standard.removeObject(forKey: key)
    }
}
resetPreferences()
defer { resetPreferences() }

let engine = EngineClient.shared
let document = TestDocument()
let controller = ZhiyinInputController()
let panel = ZhiyinInputController.activePanel

func keyEvent(_ code: UInt16, _ chars: String = "", _ flags: NSEvent.ModifierFlags = []) -> NSEvent {
    NSEvent.keyEvent(
        with: .keyDown, location: .zero, modifierFlags: flags, timestamp: 0, windowNumber: 0, context: nil,
        characters: chars, charactersIgnoringModifiers: chars, isARepeat: false, keyCode: code)!
}

@discardableResult
func press(_ code: UInt16, _ chars: String = "", _ flags: NSEvent.ModifierFlags = []) -> Bool {
    controller.handle(keyEvent(code, chars, flags), client: document)
}

let keyCodes: [Character: UInt16] = ["s": 1, "u": 32, "3": 20, "c": 8, "l": 37, "j": 38, "a": 0, " ": 49]
func type(_ keys: String) {
    for key in keys { press(keyCodes[key]!, String(key)) }
}

func expect(_ marked: String, caret: Int, line: UInt = #line) {
    precondition(
        document.marked == marked && document.caret == caret,
        "line \(line): marked [\(document.marked)] with the caret at \(document.caret)")
}

func rankings(_ candidates: String...) -> [String: Any] { ["candidates": candidates, "total": candidates.count] }

/// Waits for what a menu item or a click leaves to the main queue.
func wait(until done: () -> Bool) {
    let deadline = Date().addingTimeInterval(5)
    while !done(), Date() < deadline { RunLoop.main.run(until: Date().addingTimeInterval(0.02)) }
    precondition(done())
}

let left = Key.left, right = Key.right, escape = Key.escape

// MARK: 1. What the composition shows

func show(_ display: CompositionDisplay) {
    UserDefaults.standard.set(display.rawValue, forKey: Settings.compositionDisplayKey)
}

precondition(Settings.compositionDisplay == .zhuyin)
engine.reply = rankings("你好", "妳好")
type("su3cl3")
expect("ㄋㄧˇㄏㄠˇ", caret: 6)
press(Key.down)
expect("ㄋㄧˇㄏㄠˇ", caret: 6)
press(left, "", .option)
expect("ㄋㄧˇㄏㄠˇ", caret: 5)
press(escape)
expect("", caret: 0)

show(.rawKeys)
type("su3cl3")
expect("su3cl3", caret: 6)
for _ in 0..<3 { press(left, "", .option) }
expect("su3cl3", caret: 3)
type("a")
expect("su3acl3", caret: 4)
press(Key.returnKey, "\r")
precondition(document.text == "你好")

show(.candidate)
engine.reply = rankings("你", "𠮷")
engine.holdReplies = true
type("s")
expect("ㄋ", caret: 1)  // nothing is ranked yet
engine.releaseReplies()
expect("你", caret: 1)
type("u")
expect("你ㄧ", caret: 2)  // the key shows before its ranking does
engine.releaseReplies()
expect("你", caret: 1)
engine.holdReplies = false
press(Key.down)
expect("𠮷", caret: 2)  // two UTF-16 units
press(Key.up)
expect("你", caret: 1)

// The cursor in the Zhuyin shows the Zhuyin, until something is typed at its end.
engine.reply = rankings("你好", "妳好")
type("3cl3")
expect("你好", caret: 2)
press(left, "", .option)
expect("ㄋㄧˇㄏㄠˇ", caret: 5)
press(Key.down)
expect("ㄋㄧˇㄏㄠˇ", caret: 5)
press(Key.delete)
expect("ㄋㄧˇㄏˇ", caret: 4)
type("l")
expect("ㄋㄧˇㄏㄠˇ", caret: 5)
press(right, "", .option)
expect("ㄋㄧˇㄏㄠˇ", caret: 6)
type("a")
expect("你好", caret: 2)
press(left, "", .option)
press(right, "", .option)
expect("ㄋㄧˇㄏㄠˇㄇ", caret: 7)
press(Key.down)
expect("妳好", caret: 2)  // choosing another candidate shows it
engine.reply = nil
type("a")
expect("ㄋㄧˇㄏㄠˇㄇㄇ", caret: 8)  // no daemon, no candidates
press(escape)
expect("", caret: 0)

// Whatever is pressed, the caret stays inside the text (TestDocument checks).
var random = SystemRandomNumberGenerator()
for display in CompositionDisplay.allCases {
    show(display)
    for _ in 0..<2000 {
        engine.reply = [rankings("你好", "𠮷"), rankings(), nil].randomElement(using: &random)!
        engine.holdReplies = Bool.random(using: &random)
        if Bool.random(using: &random) { engine.releaseReplies() }
        switch Int.random(in: 0..<8, using: &random) {
        case 0: press(left, "", .option)
        case 1: press(right, "", .option)
        case 2: press(Key.delete)
        case 3: press(Key.down)
        case 4: press(right)
        case 5: press(5, "G", .shift)
        default: type(String("su3cl ja".randomElement(using: &random)!))
        }
    }
    engine.holdReplies = false
    engine.releaseReplies()
    controller.commitComposition(document)
}
show(.zhuyin)

// MARK: 2. Shortcuts

/// Presses a key on a fresh word of six candidates: what became of the
/// highlight (its page's number of candidates tells the page) and the caret.
struct Outcome: Equatable {
    var page = 4, selected: Int? = 0, caret = 3, composing = true, logged: String?
}
func outcome(_ stroke: KeyStroke) -> Outcome {
    controller.commitComposition(document)
    engine.reply = rankings("一", "二", "三", "四", "五", "六")
    type("sul")
    let before = engine.sent.count
    let handled = press(stroke.keyCode, "", stroke.modifiers)
    let composing = !document.marked.isEmpty
    precondition(handled || !composing, "\(stroke.label) reached the app while composing")
    var result = Outcome(
        page: panel.lastPage.count, selected: panel.lastSelected, caret: document.caret, composing: composing)
    if composing { press(escape) }
    let log = engine.sent.dropFirst(before).last?["log"] as? [String: Any]
    result.logged = (log?["keys"] as? [String])?.dropFirst(3).first
    if !composing { (result.page, result.selected, result.caret) = (4, 0, 3) }  // the panel is gone
    return result
}

let plain = Outcome(logged: "⎋")
let secondPage = Outcome(page: 2, logged: "→"), lastPage = Outcome(page: 2, logged: "←")
let defaults: [(KeyStroke, Outcome)] = [
    (KeyStroke(left, .option), Outcome(caret: 2, logged: "⌥←")),
    (KeyStroke(right, .option), plain),  // at the end already
    (KeyStroke(right), secondPage), (KeyStroke(Key.pageDown), secondPage), (KeyStroke(right, .shift), secondPage),
    (KeyStroke(left), lastPage), (KeyStroke(Key.pageUp), lastPage),
    (KeyStroke(Key.down), Outcome(selected: 1, logged: "↓")), (KeyStroke(Key.tab), Outcome(selected: 1, logged: "⇥")),
    (KeyStroke(Key.up), Outcome(page: 2, selected: 1, logged: "↑")),
    (KeyStroke(Key.tab, .shift), Outcome(page: 2, selected: 1, logged: "⇤")),
    (KeyStroke(Key.delete, .shift), Outcome(composing: false, logged: "⇧⌫")),
    (KeyStroke(escape), Outcome(composing: false, logged: "⎋")),
]
func expectDefaults(line: UInt = #line) {
    for (stroke, wanted) in defaults {
        let got = outcome(stroke)
        precondition(got == wanted, "line \(line): \(stroke.label) gave \(got)")
    }
}
expectDefaults()
// Other combinations finish the word and go to the app, as they always did.
for flags in [NSEvent.ModifierFlags([.option, .shift]), .command, .control] {
    type("su")
    precondition(!press(left, "", flags) && document.marked.isEmpty)
}

let preferences = PreferencesWindowController()

// The fixed keys list every punctuation key, and the pane shows all it holds,
// without room to spare below.
let listed = PreferencesWindowController.punctuationKeys.joined()
precondition(listed.count == Set(listed).count && Set(listed) == Set(Punctuation.primary.keys))
func descendants(_ view: NSView) -> [NSView] { view.subviews + view.subviews.flatMap(descendants) }
let pane = preferences.paneView
var contentBottom: CGFloat = 0
for view in descendants(pane) {
    let frame = view.convert(view.bounds, to: pane)
    precondition(pane.bounds.contains(frame), "\(view) is outside the pane")
    contentBottom = max(contentBottom, frame.maxY)
    guard let label = view as? NSTextField, !label.isEditable, let cell = label.cell else { continue }
    let needed = cell.cellSize(forBounds: NSRect(x: 0, y: 0, width: label.frame.width, height: .greatestFiniteMagnitude))
    precondition(needed.width <= label.frame.width + 0.5 && needed.height <= label.frame.height + 0.5,
                 "[\(label.stringValue)] is cut off")
}
precondition(pane.bounds.height - contentBottom <= 20, "\(pane.bounds.height - contentBottom) points empty below")

preferences.swapArrows()
precondition(outcome(KeyStroke(left)) == Outcome(caret: 2, logged: "⌥←"))
precondition(outcome(KeyStroke(right, .option)) == secondPage)
precondition(outcome(KeyStroke(left, .option)) == lastPage)
precondition(outcome(KeyStroke(Key.pageDown)) == secondPage)
preferences.swapArrows()
precondition(KeyBindings.current == .standard)
precondition(UserDefaults.standard.object(forKey: KeyBindings.defaultsKey) == nil)
expectDefaults()

/// Records a shortcut as the user does: the key goes to what has the focus.
func record(_ stroke: KeyStroke, for action: KeyAction, at index: Int = 0) {
    preferences.startRecording(.init(action: action, index: index))
    let recorder = preferences.window!.firstResponder!
    recorder.keyDown(with: keyEvent(stroke.keyCode, "", stroke.modifiers))
}
let controlN = KeyStroke(45, .control)
record(controlN, for: .nextPage)
precondition(preferences.recording == nil && preferences.statusText.contains("⌃N"))
precondition(KeyBindings.current.strokes[.nextPage] == [controlN, KeyStroke(Key.pageDown)])
precondition(outcome(controlN) == secondPage)
precondition(outcome(KeyStroke(right)).composing == false)  // no shortcut now: the app has it

// A shortcut in use moves, and the action that had it is told.
record(KeyStroke(escape), for: .clear)
precondition(KeyBindings.current.strokes[.cancel] == [] && preferences.statusText.contains("取消組字"))
precondition(outcome(KeyStroke(escape)).logged == "⇧⌫")
record(KeyStroke(Key.pageDown), for: .nextPage)  // from its own second place
precondition(KeyBindings.current.strokes[.nextPage] == [KeyStroke(Key.pageDown)])
preferences.reset(.cancel)
precondition(KeyBindings.current.strokes[.cancel] == [KeyStroke(escape)] && KeyBindings.current.strokes[.clear] == [])

// ⇧Tab without its shortcut is not Tab.
record(controlN, for: .previousCandidate, at: 1)
precondition(outcome(KeyStroke(Key.tab, .shift)).composing == false)
preferences.reset(.previousCandidate)

// Keys that type, commit or delete, and the app's shortcuts, are refused.
for stroke in [KeyStroke(38), KeyStroke(18, .shift), KeyStroke(Key.space), KeyStroke(Key.returnKey, .option),
               KeyStroke(Key.delete), KeyStroke(left, .command)] {
    let before = KeyBindings.current
    record(stroke, for: .cancel)
    precondition(KeyBindings.current == before && preferences.recording != nil, "\(stroke.label) was taken")
}
preferences.resetAll()
precondition(preferences.recording == nil && KeyBindings.current == .standard)
expectDefaults()

// Damaged settings leave the defaults of what they do not name.
UserDefaults.standard.set(["nextPage": ["x", "124+0"], "nonsense": ["1+0"], "cancel": 3], forKey: KeyBindings.defaultsKey)
precondition(KeyBindings.current.strokes[.nextPage] == [KeyStroke(right)])
precondition(KeyBindings.current.strokes[.cancel] == [KeyStroke(escape)])
preferences.resetAll()
controller.commitComposition(document)

// MARK: 3. The menu opens the unified Settings window

guard let item = controller.menu().items.first,
      item.title == "知音設定…", item.submenu == nil, let action = item.action else {
    fatalError("Missing top-level 知音設定… menu item at index 0")
}
engine.reply = nil
let sender: NSDictionary = [kIMKCommandMenuItemName as String: item, kIMKCommandClientName as String: document]
precondition(NSApp.sendAction(action, to: controller, from: sender))
wait { NSApp.windows.contains { $0.title == "知音設定" && $0.isVisible } }
let window = NSApp.windows.first { $0.title == "知音設定" }!
precondition(window.styleMask.contains(.nonactivatingPanel))
window.close()
preferences.setDisplay(.candidate)
precondition(Settings.compositionDisplay == .candidate)

// Deferred candidate panel: hidden while typing in `.candidate` mode until ↑/↓ is pressed.
preferences.setPanelOnArrowOnly(true)
precondition(Settings.panelOnArrowOnly && Settings.defersCandidatePanel)
engine.reply = rankings("你好", "妳好", "泥好")
type("su3cl3")
expect("你好", caret: 2)
precondition(!panel.isVisible, "panel must stay hidden while typing when panelOnArrowOnly is enabled")
press(Key.down)
expect("你好", caret: 2)
precondition(panel.isVisible, "first ↓ should reveal the panel on #1")
press(Key.down)
expect("妳好", caret: 2)
precondition(panel.isVisible)
press(Key.returnKey)
precondition(document.text.hasSuffix("妳好") && !panel.isVisible)

// Next word starts hidden again; pressing ↑ opens on #1 without wrapping to the last candidate.
type("su3cl3")
expect("你好", caret: 2)
precondition(!panel.isVisible)
press(Key.up)
expect("你好", caret: 2)
precondition(panel.isVisible)
press(escape)
precondition(!panel.isVisible)

// Switching display back to Zhuyin disables deferral immediately.
preferences.setDisplay(.zhuyin)
precondition(!Settings.defersCandidatePanel)
type("su3cl3")
precondition(panel.isVisible)
press(escape)
preferences.setPanelOnArrowOnly(false)
preferences.setDisplay(.candidate)

// MARK: 4. The user's words

func listing(custom: [String] = [], blocked: [String] = [], learned: [String] = [], changed: Bool = true) -> [String: Any] {
    [
        "ok": true, "changed": changed, "blocked": blocked, "learned_total": learned.count + 300,
        "custom": custom.map { ["word": $0, "readings": ["ㄓˉ ㄧㄣˉ"]] },
        "learned": learned.map { ["word": $0, "count": 12, "picks": 1] },
    ]
}
let userWords = UserWordsWindowController()
engine.reply = listing(custom: ["知音"], learned: ["指引", "我們"], changed: false)
userWords.showWords()
precondition(engine.requests.last?["op"] as? String == "list_user_words")
precondition(userWords.entries == [UserWordList.Entry(word: "知音", detail: "ㄓˉ ㄧㄣˉ")])

userWords.wordField.stringValue = " 青嵐軒 "
userWords.readingField.stringValue = "ㄑㄧㄥˉ ㄌㄢˊ ㄒㄩㄢˉ"
userWords.searchField.stringValue = "知"
engine.holdReplies = true
userWords.addWord()
let added = engine.requests.last!
precondition(added["op"] as? String == "add_custom_word" && added["word"] as? String == "青嵐軒")
precondition(added["reading"] as? String == "ㄑㄧㄥˉ ㄌㄢˊ ㄒㄩㄢˉ" && added["query"] as? String == "知")
let count = engine.requests.count
userWords.removeEntry(at: 0)  // one change at a time
precondition(engine.requests.count == count)
engine.reply = listing(custom: ["青嵐軒", "知音"])
engine.releaseReplies()
engine.holdReplies = false
precondition(userWords.entries.map(\.word) == ["青嵐軒", "知音"] && userWords.wordField.stringValue.isEmpty)
precondition(userWords.statusText.contains("已加入"))

// A refusal is explained, and what was typed stays to be corrected.
userWords.wordField.stringValue = "知音"
userWords.readingField.stringValue = "ㄓ"
engine.reply = ["ok": false, "error": "...", "reason": "reading"]
userWords.addWord()
precondition(userWords.statusText.contains("注音") && userWords.readingField.stringValue == "ㄓ")
engine.reply = nil
userWords.addWord()
precondition(userWords.statusText.contains("沒有回應"))

engine.reply = listing(blocked: ["烏梅"])
userWords.wordField.stringValue = "烏梅"
userWords.blockWord()
precondition(engine.requests.last?["op"] as? String == "block_word" && userWords.tab == .blocked)
precondition(userWords.entries.map(\.word) == ["烏梅"])
engine.reply = listing(learned: ["指引", "我們"])
userWords.removeEntry(at: 0)
precondition(engine.requests.last?["op"] as? String == "unblock_word" && userWords.entries.isEmpty)

userWords.choose(.learned)
precondition(userWords.entries[0].detail == "用過 12 次，改選 1 次" && userWords.statusText.contains("搜尋"))
engine.reply = listing(learned: ["指引"])
userWords.removeEntry(at: 1)
precondition(engine.requests.last?["op"] as? String == "forget_word")
precondition(engine.requests.last?["word"] as? String == "我們" && userWords.entries.map(\.word) == ["指引"])

// A note goes once it is no longer so.
userWords.choose(.learned)
precondition(userWords.statusText.contains("搜尋"))
engine.reply = ["ok": true, "changed": false, "learned": [["word": "指引", "count": 1, "picks": 0]], "learned_total": 1]
userWords.refresh()
precondition(userWords.entries.count == 1 && userWords.statusText.isEmpty)
userWords.close()

engine.reply = nil
let early = UserWordsWindowController()
early.refresh()
precondition(early.statusText.contains("還沒準備好"))
engine.reply = listing(custom: ["知音"], changed: false)
early.refresh()
precondition(early.statusText.isEmpty)

// The reading field types Zhuyin itself; a space is the first tone, or
// separates after a tone.
let editor = userWords.windowWillReturnFieldEditor(userWords.window!, to: userWords.readingField) as! ZhuyinFieldEditor
precondition(userWords.windowWillReturnFieldEditor(userWords.window!, to: userWords.wordField) == nil)
for key in "su3 a l " { editor.keyDown(with: keyEvent(keyCodes[key]!, String(key))) }
precondition(editor.string == "ㄋㄧˇ ㄇˉㄠˉ", "typed [\(editor.string)]")

panel.hide()
print("OK")
