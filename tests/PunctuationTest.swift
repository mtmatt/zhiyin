import Cocoa
import InputMethodKit

// Record the controller's requests without starting or contacting a ranking daemon.
final class EngineClient {
    static let shared = EngineClient()
    private(set) var sent = [[String: Any]]()
    var mockCandidates = ["我"]
    func send(_ object: [String: Any]) { sent.append(object) }
    func startServerIfNeeded() {}
    func allocateClientId() -> Int { 1 }
    func releaseClientId(_ clientId: Int) {}
    private var generation = 0
    func nextGeneration(for clientId: Int = 0) -> Int {
        generation += 1
        return generation
    }
    func request(_ object: [String: Any], generation: Int, clientId: Int = 0, completion: ([String: Any]?) -> Void) {
        send(object)
        completion(["candidates": mockCandidates])
    }
    func waitOrRequestSync(_ object: [String: Any], generation: Int, clientId: Int = 0) -> [String: Any]? {
        fatalError("The test client answers immediately")
    }
}

final class BlankDocument: NSObject, IMKTextInput {
    var text = ""
    var marked = ""
    var suffix = ""
    var hidesText = false  // as apps that do not support reading it
    func string(_ value: Any?) -> String { (value as? NSAttributedString)?.string ?? value as? String ?? "" }
    func insertText(_ value: Any!, replacementRange: NSRange) {
        text += string(value)
        marked = ""
    }
    func setMarkedText(_ value: Any!, selectionRange: NSRange, replacementRange: NSRange) {
        marked = string(value)
    }
    func selectedRange() -> NSRange { NSRange(location: hidesText ? NSNotFound : text.utf16.count, length: 0) }
    func markedRange() -> NSRange {
        NSRange(location: marked.isEmpty ? NSNotFound : text.utf16.count, length: marked.utf16.count)
    }
    func attributedSubstring(from range: NSRange) -> NSAttributedString! {
        NSAttributedString(string: ((text + suffix) as NSString).substring(with: range))
    }
    func length() -> Int { (text + suffix).utf16.count }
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
    func bundleIdentifier() -> String! { "org.example.PunctuationTest" }
    func windowLevel() -> CGWindowLevel { 0 }
    func supportsProperty(_ property: TSMDocumentPropertyTag) -> Bool { false }
    func uniqueClientIdentifierString() -> String! { "BlankDocument" }
    func string(from range: NSRange, actualRange: NSRangePointer!) -> String! {
        ((text + suffix) as NSString).substring(with: range)
    }
    func firstRect(forCharacterRange aRange: NSRange, actualRange: NSRangePointer!) -> NSRect { .zero }
}

// Isolate the input menu preferences.
guard let home = ProcessInfo.processInfo.environment["CFFIXED_USER_HOME"],
    URL(fileURLWithPath: NSHomeDirectory()).resolvingSymlinksInPath()
        == URL(fileURLWithPath: home).resolvingSymlinksInPath()
else {
    fatalError("Run via tests/test_punctuation.py with a temporary home")
}
NSApplication.shared.setActivationPolicy(.accessory)
// cfprefsd can outlive the temporary home. Reset only the test executable's settings.
func resetPreferences() {
    UserDefaults.standard.removeObject(forKey: Settings.punctuationCandidatesKey)
    UserDefaults.standard.removeObject(forKey: Settings.numberPicksMarkKey)
}
resetPreferences()
defer { resetPreferences() }
let document = BlankDocument()
let controller = ZhiyinInputController()

let candidates = "標點符號選字"
let numbers = "用數字鍵選標點"
func toggle(_ title: String) {
    guard let item = controller.menu().item(withTitle: title), let action = item.action else {
        fatalError("Missing menu action for \(title)")
    }
    precondition(NSApp.sendAction(action, to: controller, from: item))
}

func press(_ chars: String, code: UInt16, flags: NSEvent.ModifierFlags = [], handled: Bool = true) {
    let event = NSEvent.keyEvent(
        with: .keyDown, location: .zero, modifierFlags: flags, timestamp: 0,
        windowNumber: 0, context: nil, characters: chars, charactersIgnoringModifiers: chars,
        isARepeat: false, keyCode: code)!
    let consumed = controller.handle(event, client: document)
    precondition(consumed == handled, "unexpected handling of key \(code)")
}

func expect(_ text: String, marked: String = "", line: UInt = #line) {
    precondition(
        document.text == text && document.marked == marked,
        "line \(line): inserted [\(document.text)], marked [\(document.marked)]")
}

func comma() { press("<", code: 43, flags: .shift) }

precondition(controller.menu().item(withTitle: candidates)?.state == .off)
precondition(controller.menu().item(withTitle: numbers) == nil)
comma()
expect("，")
// Direct punctuation keeps the original request, with no cursor snapshot.
precondition(EngineClient.shared.sent.last as? [String: String] == ["op": "commit_text", "text": "，"])
press("\r", code: 36, handled: false)
document.text = ""

toggle(candidates)
precondition(controller.menu().item(withTitle: candidates)?.state == .on)
precondition(controller.menu().item(withTitle: numbers)?.state == .on)
comma()
expect("", marked: "，")
press("\r", code: 36)
expect("，")
press("\r", code: 36, handled: false)
expect("，")

comma()
press("\t", code: 48)
expect("，", marked: "、")
press("\u{3}", code: 76, flags: .numericPad)
expect("，、")

comma()
press("3", code: 20)
expect("，、\u{3000}")
comma()
press("4", code: 21)
expect("，、\u{3000}《")

press("?", code: 44, flags: .shift)
press("!", code: 18, flags: .shift)
expect("，、\u{3000}《？", marked: "！")
press("\r", code: 36)
expect("，、\u{3000}《？！")

for (key, code) in [("\u{1b}", UInt16(53)), ("\u{7f}", UInt16(51))] {
    comma()
    press(key, code: code)
    expect("，、\u{3000}《？！")
}

toggle(numbers)
comma()
press("1", code: 18)
expect("，、\u{3000}《？！，", marked: "ㄅ")
press("\u{1b}", code: 53)

// Turning the list off restores the original key map, including ASCII parentheses.
toggle(candidates)
document.text = ""
precondition(ZhiyinInputController().menu().item(withTitle: candidates)?.state == .off)
precondition(controller.menu().item(withTitle: numbers) == nil)
press("(", code: 25, flags: .shift, handled: false)
press(")", code: 29, flags: .shift, handled: false)
comma()
press(">", code: 47, flags: .shift)
press("?", code: 44, flags: .shift)
press(":", code: 41, flags: .shift)
press("\"", code: 39, flags: .shift)
press("!", code: 18, flags: .shift)
press("[", code: 33)
press("]", code: 30)
press("{", code: 33, flags: .shift)
press("}", code: 30, flags: .shift)
press("\\", code: 42)
expect("，。？：、！「」『』、")
press("\r", code: 36, handled: false)

toggle(candidates)
precondition(ZhiyinInputController().menu().item(withTitle: candidates)?.state == .on)
precondition(controller.menu().item(withTitle: numbers)?.state == .off)
document.text = ""
press("(", code: 25, flags: .shift)
expect("", marked: "（")
press(")", code: 29, flags: .shift)
expect("（", marked: "）")
press("\r", code: 36)
expect("（）")

// Switching the list off mid-selection accepts the highlighted mark exactly once.
comma()
press("\t", code: 48)
expect("（）", marked: "、")
toggle(candidates)
expect("（）、")
press("\r", code: 36, handled: false)
expect("（）、")

// Delete a character in the middle of a document, then type punctuation and
// Zhuyin without pressing Enter. The mark must carry the pre-insertion context.
toggle(candidates)
document.text = "左邊我"
document.suffix = "右側"
press("\u{7f}", code: 51, handled: false)
document.text = "左邊"
let start = EngineClient.shared.sent.count
comma()
press("j", code: 38)
expect("左邊，", marked: "ㄨ")
let requests = Array(EngineClient.shared.sent.dropFirst(start))
precondition(requests.count == 2)
let mark = requests[0]
precondition(mark["op"] as? String == "commit_text" && mark["text"] as? String == "，")
precondition(mark["context"] as? String == "左邊" && mark["after"] as? String == "右側",
             "Unexpected mark request: \(mark)")
precondition(mark["deleted"] as? Int == 1 && mark["cut"] as? Bool == false)
let rank = requests[1]
precondition(rank["op"] as? String == "rank" && rank["context"] is NSNull && rank["after"] is NSNull)
press("\u{1b}", code: 53)
document.suffix = ""

// Committing another word or mark on the same key makes the app's snapshot stale.
let beforeComma: [(String, UInt16, NSEvent.ModifierFlags, String)] = [
    ("j", 38, [], "我"), ("A", 0, .shift, "A"), ("?", 44, .shift, "？"),
]
for (key, code, flags, prefix) in beforeComma {
    document.text = ""
    press(key, code: code, flags: flags)
    comma()
    press("\r", code: 36)
    expect(prefix + "，")
    let request = EngineClient.shared.sent.last!
    precondition(request["text"] as? String == "，" && request["context"] is NSNull)
    precondition(request["after"] is NSNull && request["deleted"] as? Int == 0)
}

// Keypad digits and Shift+arrows pass through after the mark is accepted.
document.text = ""
toggle(numbers)
comma()
press("2", code: 84, flags: .numericPad, handled: false)
expect("，")
for code in UInt16(123)...126 {
    document.text = ""
    comma()
    press("", code: code, flags: [.numericPad, .shift], handled: false)
    expect("，")
}
comma()
press("", code: 125, flags: .numericPad)
expect("，", marked: "、")
press("\t", code: 48, flags: .shift)
expect("，", marked: "，")
let beforeCancel = EngineClient.shared.sent.count
press("\u{f728}", code: 117, flags: .function)
expect("，")
precondition(EngineClient.shared.sent.count == beforeCancel)

let primaryMarks = Set(Punctuation.primary.values)
precondition(primaryMarks.count == 12)
for first in primaryMarks {
    let choices = Punctuation.candidates(for: first)
    precondition(choices.first?.text == first && choices.count <= 9)
    precondition(choices.allSatisfy { !$0.name.isEmpty && $0.name != $0.text })
}
// Shift+1..4 (!/@/#/$) must always pick candidates 1..4 during composition
// (never insert `@` into the composing Zhuyin buffer).
EngineClient.shared.mockCandidates = ["疊", "跌", "蝶", "碟"]
for (key, code, want) in [("!", UInt16(18), "疊"), ("@", UInt16(19), "跌"), ("#", UInt16(20), "蝶"), ("$", UInt16(21), "碟")] {
    document.text = ""
    press("2", code: 19)
    press("u", code: 32)
    press(",", code: 43)
    expect("", marked: "ㄉㄧㄝ")
    press(key, code: code, flags: .shift)
    expect(want)
}
EngineClient.shared.mockCandidates = ["我"]

// The half-width mark a key also types leads after English, numbers and code,
// and is offered lower down after Chinese.
document.suffix = ""
let halfWidthKeys: [(key: String, code: UInt16, flags: NSEvent.ModifierFlags, chinese: String)] = [
    ("\"", 39, .shift, "、"), ("\\", 42, [], "、"), ("<", 43, .shift, "，"),
    (">", 47, .shift, "。"), (":", 41, .shift, "："), ("?", 44, .shift, "？"),
]
for (key, code, flags, chinese) in halfWidthKeys {
    for before in ["git commit -m ", "vector", "10", "看這個 http", "我用 v2 "] {
        document.text = before
        press(key, code: code, flags: flags)
        expect(before, marked: key)
        press("\t", code: 48)
        expect(before, marked: chinese)
        press("\u{1b}", code: 53)
    }
    for before in ["", "我們", "vector 很快", "選項 A", "git\n", "你好 "] {
        document.text = before
        press(key, code: code, flags: flags)
        expect(before, marked: chinese)
        press("\u{1b}", code: 53)
    }
    for afterEnglish in [true, false] {
        let marks = Punctuation.candidates(forKey: key, afterEnglish: afterEnglish)
        precondition(marks.contains { $0.text == key } && Set(marks.map(\.text)).count == marks.count)
        precondition(marks.allSatisfy { !$0.name.isEmpty && $0.name != $0.text })
    }
}
let quoteMarks = Punctuation.candidates(forKey: "\"", afterEnglish: false).map(\.text)
precondition(quoteMarks == ["、", "\"", "“", "”", "「", "」"])
let backslashMarks = Punctuation.candidates(forKey: "\\", afterEnglish: false).map(\.text)
precondition(Set(backslashMarks).isSuperset(of: ["、", "\\", "＼", "｜"]))
for (key, unshifted) in [("<", ","), (">", ".")] {
    precondition(Punctuation.candidates(forKey: key, afterEnglish: false).contains { $0.text == unshifted })
}

// Typing on takes the first mark with no extra key, whichever it is.
for (before, mark) in [("git commit -m ", "\""), ("我們", "、")] {
    document.text = before
    press("\"", code: 39, flags: .shift)
    press("j", code: 38)
    expect(before + mark, marked: "ㄨ")
    press("\u{1b}", code: 53)
}

// What was just committed counts, though the app may not show it yet.
document.text = "vector"
press("j", code: 38)
press("\"", code: 39, flags: .shift)
expect("vector我", marked: "、")
press("\u{1b}", code: 53)
document.text = "我們"
press("H", code: 4, flags: .shift)
press("i", code: 34)
press(":", code: 41, flags: .shift)
expect("我們Hi", marked: ":")
press("\u{1b}", code: 53)

// In an app that does not tell its text, what we inserted counts until it gets a key of its own.
document.hidesText = true
press("H", code: 4, flags: .shift)
press("i", code: 34)
press("\"", code: 39, flags: .shift)
precondition(document.marked == "\"")
press("\r", code: 36)
press("\r", code: 36, handled: false)
press("\"", code: 39, flags: .shift)
precondition(document.marked == "、")
press("\u{1b}", code: 53)
document.hidesText = false

// Without the list, the keys insert what they always did, whatever is before.
toggle(candidates)
for (key, code, flags, chinese) in halfWidthKeys {
    document.text = "git"
    press(key, code: code, flags: flags)
    expect("git" + chinese)
}

print("OK")
