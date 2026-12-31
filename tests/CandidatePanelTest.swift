import Cocoa
import InputMethodKit

// Mock EngineClient that lets the test hold an async ranking reply in flight
// so we can assert the candidate highlight never clears/blinks between keystrokes.
final class EngineClient {
    static let shared = EngineClient()
    private var generation = 0
    private var pendingCompletion: (([String: Any]?) -> Void)?
    var deferNextReply = false
    var nextReply: [String: Any]? = ["candidates": ["我", "喔", "握", "臥"], "total": 4]
    private(set) var lastRequest: [String: Any] = [:]

    func send(_ object: [String: Any]) {}
    func startServerIfNeeded() {}
    func allocateClientId() -> Int { 1 }
    func releaseClientId(_ clientId: Int) {}
    func nextGeneration(for clientId: Int = 0) -> Int {
        generation += 1
        return generation
    }
    func request(_ object: [String: Any], generation: Int, clientId: Int = 0, completion: @escaping ([String: Any]?) -> Void) {
        lastRequest = object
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
    func waitOrRequestSync(_ object: [String: Any], generation: Int, clientId: Int = 0) -> [String: Any]? {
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

// 2. Unified top-level Settings menu entry (pinned at index 0, no submenu:
//    IMK does not dispatch submenu items and dynamic tail items can desync
//    TextInputMenuAgent) + Theme Picker window switching every PanelTheme and
//    checking layout frames.
precondition(Settings.panelTheme == .system)
guard let settingsMenuItem = controller.menu().items.first,
      settingsMenuItem.title == "知音設定…",
      settingsMenuItem.submenu == nil,
      let settingsAction = settingsMenuItem.action else {
    fatalError("Missing top-level 知音設定… menu item at index 0")
}
// Dispatch via real IMK NSDictionary sender.
let imkSender: NSDictionary = [
    kIMKCommandMenuItemName as String: settingsMenuItem,
    kIMKCommandClientName as String: doc,
]
precondition(NSApp.sendAction(settingsAction, to: controller, from: imkSender))

let editor = CustomThemeWindowController(
    initialTheme: Settings.panelTheme,
    initialConfig: CustomThemeStore.load()
) { theme in
    UserDefaults.standard.set(theme.rawValue, forKey: Settings.panelThemeKey)
    panel.applyTheme(theme, force: true)
}

for theme in PanelTheme.allCases {
    editor.selectTheme(theme)
    precondition(Settings.panelTheme == theme, "Settings did not persist \(theme)")
    precondition(panel.theme == theme, "Panel did not apply \(theme)")
    // Exercise both candidate list and punctuation list rendering under every theme,
    // including wide -> narrow -> wide transitions to verify zero autoresizing drift.
    let caret = NSRect(x: 280, y: 500, width: 1, height: 20)
    panel.show(
        page: ["視覺效果", "是決心高", "視覺小鬼", "視覺性高"],
        selected: 0,
        footer: "1/21",
        caret: caret
    )
    precondition(panel.layoutFramesMatch, "Wide panel frame mismatch under \(theme)")
    panel.show(
        page: ["嗎", "嘛", "沒", "麼"],
        selected: 0,
        footer: "1/100",
        caret: caret
    )
    precondition(panel.layoutFramesMatch, "Narrow panel frame mismatch under \(theme)")
    panel.show(
        page: ["視覺效果測試長詞", "直覺", "注音", "自然"],
        selected: 0,
        footer: "1/3",
        caret: caret
    )
    precondition(panel.layoutFramesMatch, "Re-expanded panel frame mismatch under \(theme)")
    panel.showMarks(
        Punctuation.candidates(for: "，"),
        selected: 0,
        caret: caret
    ) { _ in }
    precondition(panel.layoutFramesMatch, "Punctuation panel frame mismatch under \(theme)")
}

// 3. Custom theme JSON persistence, partial JSON defaults, external hot-reload, and JSON import.
CustomThemeStore.resetCache()
let partialJSON = ##"{"backgroundColor": "#1A1B26", "selectionColor": "#7AA2F7", "selectionStyle": "accentBar"}"##
guard let partial = CustomThemeStore.decodeJSONString(partialJSON) else {
    fatalError("Failed to decode partial custom theme JSON")
}
precondition(partial.backgroundColor == "#1A1B26")
precondition(partial.selectionColor == "#7AA2F7")
precondition(partial.selectionStyle == .accentBar)
precondition(partial.cornerRadius == CustomThemeConfig.default.cornerRadius)
precondition(CustomThemeStore.decodeJSONString("{not valid json}") == nil)

precondition(CustomThemeStore.save(partial))
CustomThemeStore.resetCache()
let loaded = CustomThemeStore.load()
precondition(loaded == partial, "Saved and reloaded CustomThemeConfig mismatch")
precondition(FileManager.default.fileExists(atPath: CustomThemeStore.filePath))

// Simulate external edit to theme.json and verify hot-reload.
var externallyEdited = partial
externallyEdited.selectionColor = "#FF6B6B"
externallyEdited.selectionStyle = .pill
let editedData = try! CustomThemeStore.encodeJSONData(externallyEdited)
try! editedData.write(to: URL(fileURLWithPath: CustomThemeStore.filePath), options: .atomic)
try! FileManager.default.setAttributes(
    [.modificationDate: Date().addingTimeInterval(2)],
    ofItemAtPath: CustomThemeStore.filePath
)
panel.applyTheme(.custom)
precondition(CustomThemeStore.load().selectionColor == "#FF6B6B")

precondition(editor.importJSON(partialJSON))
precondition(!editor.importJSON("bad json"))
precondition(editor.selectedTheme == .custom)
precondition(editor.config.backgroundColor == "#1A1B26")

// 4. Non-activating floating color picker for LSBackgroundOnly compatibility.
editor.selectTheme(.system)
editor.openColorPicker(for: .background)
precondition(!editor.isColorPickerVisible, "Background color picker should stay blocked while useSystemGlass is enabled")

editor.selectTheme(.zhiyinTeal)
editor.openColorPicker(for: .selection)
precondition(editor.isColorPickerVisible, "Floating color picker should open via orderFrontRegardless")
precondition(editor.activeColorSlot == .selection)
editor.applyPickedColor(NSColor(srgbRed: 0xE1 / 255.0, green: 0x1D / 255.0, blue: 0x48 / 255.0, alpha: 1), for: .selection)
precondition(editor.selectedTheme == .custom, "Picking a color should switch active theme to .custom")
precondition(editor.config.selectionColor == "#E11D48", "Picked color did not update config")
CustomThemeStore.resetCache()
precondition(CustomThemeStore.load().selectionColor == "#E11D48", "Picked color did not persist to theme.json")

editor.openColorPicker(for: .background)
precondition(editor.activeColorSlot == .background)
editor.applyPickedColor(NSColor(srgbRed: 0x11 / 255.0, green: 0x22 / 255.0, blue: 0x33 / 255.0, alpha: 1), for: .background)
precondition(editor.config.backgroundColor == "#112233")
editor.closeColorPicker()
precondition(!editor.isColorPickerVisible)

// 5. Unified Settings window & Domain packs: opening via the top-level menu
//    and switching to the Domain Packs tab sends list_packs cleanly.
func packsReply(acg: Bool, medical: Bool) -> [String: Any] {
    ["ok": true, "packs": [
        ["id": "acg", "name": "動漫遊戲", "description": "角色與作品名", "count": 210, "builtin": true, "enabled": acg],
        ["id": "medical", "name": "醫藥", "description": "藥名與臨床詞", "count": 156, "builtin": true, "enabled": medical],
    ]]
}
EngineClient.shared.deferNextReply = false
EngineClient.shared.nextReply = packsReply(acg: false, medical: true)
precondition(NSApp.sendAction(#selector(ZhiyinInputController.openDomainPacks(_:)), to: controller, from: imkSender))
// The window opens on the next turns of the main queue.
let deadline = Date().addingTimeInterval(5)
while EngineClient.shared.lastRequest["op"] as? String != "list_packs", Date() < deadline {
    RunLoop.main.run(until: Date().addingTimeInterval(0.05))
}
precondition(EngineClient.shared.lastRequest["op"] as? String == "list_packs")
guard let opened = NSApp.windows.first(where: { $0.title == "知音設定" }) as? NSPanel else {
    fatalError("The settings action did not open the unified 知音設定 window")
}
precondition(opened.isVisible && opened.styleMask.contains(.nonactivatingPanel))
opened.close()

// Exercise unified tabbed controller directly across all 4 tabs.
let unified = ZhiyinSettingsWindowController(
    initialTheme: { Settings.panelTheme },
    initialThemeConfig: CustomThemeStore.load()
) { theme in
    UserDefaults.standard.set(theme.rawValue, forKey: Settings.panelThemeKey)
    panel.applyTheme(theme, force: true)
}
unified.showSettings(tab: .preferences)
precondition(unified.activeTab == .preferences)
unified.preferences.startRecording(.init(action: .nextPage, index: 0))
precondition(unified.preferences.recording != nil)
unified.selectTab(.userWords)
precondition(unified.activeTab == .userWords && unified.preferences.recording == nil)
precondition(unified.windowWillReturnFieldEditor(unified.window!, to: unified.userWords.readingField) is ZhuyinFieldEditor)
EngineClient.shared.nextReply = packsReply(acg: false, medical: true)
unified.selectTab(.domainPacks)
precondition(unified.activeTab == .domainPacks && EngineClient.shared.lastRequest["op"] as? String == "list_packs")
unified.selectTab(.theme)
precondition(unified.activeTab == .theme)
unified.theme.openColorPicker(for: .selection)
precondition(unified.theme.isColorPickerVisible)
unified.selectTab(.preferences)
precondition(!unified.theme.isColorPickerVisible)
unified.window?.close()

func checkboxes(in view: NSView) -> [NSButton] {
    view.subviews.flatMap { sub -> [NSButton] in
        if let button = sub as? NSButton, button.title != "重新整理" { return [button] }
        return checkboxes(in: sub)
    }
}
let packsWindow = DomainPacksWindowController()
packsWindow.showPacks()
let boxes = checkboxes(in: packsWindow.window!.contentView!)
precondition(boxes.map(\.title) == ["動漫遊戲", "醫藥"])
precondition(boxes.map(\.state) == [.off, .on])

// A click sends every pack that should be on, and the daemon's answer is shown.
EngineClient.shared.nextReply = packsReply(acg: true, medical: true)
boxes[0].performClick(nil)
precondition(EngineClient.shared.lastRequest["op"] as? String == "set_packs")
precondition(EngineClient.shared.lastRequest["enabled"] as? [String] == ["acg", "medical"])
precondition(packsWindow.packs.map(\.enabled) == [true, true])

// Two quick clicks: the second carries both, though the first is unanswered.
EngineClient.shared.deferNextReply = true
packsWindow.setPack("acg", enabled: false)
packsWindow.setPack("medical", enabled: false)
precondition(EngineClient.shared.lastRequest["enabled"] as? [String] == [])
packsWindow.refresh()  // must not cancel them
precondition(EngineClient.shared.lastRequest["op"] as? String == "set_packs")
EngineClient.shared.nextReply = packsReply(acg: false, medical: false)
EngineClient.shared.flushPendingReply()
EngineClient.shared.deferNextReply = false
precondition(packsWindow.packs.map(\.enabled) == [false, false])

// No daemon: the checkboxes go back to its last answer, and the window says so.
EngineClient.shared.nextReply = nil
packsWindow.setPack("acg", enabled: true)
precondition(packsWindow.packs.map(\.enabled) == [false, false])
precondition(packsWindow.statusText.contains("重新整理"))
packsWindow.close()

panel.hide()

print("OK")
