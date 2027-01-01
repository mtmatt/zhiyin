import Cocoa
import InputMethodKit

/// Dachen (大千) layout, as engine.DACHEN; space is the first tone.
let dachen: [String: String] = [
    "1": "ㄅ", "q": "ㄆ", "a": "ㄇ", "z": "ㄈ",
    "2": "ㄉ", "w": "ㄊ", "s": "ㄋ", "x": "ㄌ",
    "3": "ˇ", "e": "ㄍ", "d": "ㄎ", "c": "ㄏ",
    "4": "ˋ", "r": "ㄐ", "f": "ㄑ", "v": "ㄒ",
    "5": "ㄓ", "t": "ㄔ", "g": "ㄕ", "b": "ㄖ",
    "6": "ˊ", "y": "ㄗ", "h": "ㄘ", "n": "ㄙ",
    "7": "˙", "u": "ㄧ", "j": "ㄨ", "m": "ㄩ",
    "8": "ㄚ", "i": "ㄛ", "k": "ㄜ", ",": "ㄝ",
    "9": "ㄞ", "o": "ㄟ", "l": "ㄠ", ".": "ㄡ",
    "0": "ㄢ", "p": "ㄣ", ";": "ㄤ", "/": "ㄥ",
    "-": "ㄦ", " ": "ˉ",
]
let tones: Set<String> = ["ˇ", "ˋ", "ˊ", "˙", "ˉ"]
private let pageSize = 4  // more is more to read
private let maxSymbols = 120  // up to ~38 toned characters in one composition
private let contextChars = 200  // text before the cursor sent; CLIENT_CONTEXT_CHARS in zhiyin/engine/tuning.py
private let shiftDigits = Array("!@#$%^&*(".prefix(pageSize)).map(String.init)

/// The user's choices, from the input menu.
enum Settings {
    static let englishUntilEnterKey = "EnglishUntilEnter"
    static let shiftTogglesKey = "ShiftToggles"
    static let punctuationCandidatesKey = "PunctuationCandidates"
    static var punctuationCandidates: Bool { UserDefaults.standard.bool(forKey: punctuationCandidatesKey) }
    static let numberPicksMarkKey = "NumberPicksMark"
    static var numberPicksMark: Bool {
        UserDefaults.standard.object(forKey: numberPicksMarkKey) as? Bool ?? true
    }
    static let panelThemeKey = "PanelTheme"
    static var panelTheme: PanelTheme {
        guard let raw = UserDefaults.standard.string(forKey: panelThemeKey),
              let theme = PanelTheme(rawValue: raw) else {
            return .system
        }
        return theme
    }
    /// An English word started with Shift goes on through spaces and
    /// punctuation until Enter (a phrase), not only letters and digits.
    static var englishUntilEnter: Bool { UserDefaults.standard.bool(forKey: englishUntilEnterKey) }
    /// Shift pressed and released alone switches between Zhuyin and English
    /// (keys straight to the app, as under Caps Lock).
    static var shiftToggles: Bool { UserDefaults.standard.bool(forKey: shiftTogglesKey) }
    static let compositionDisplayKey = "CompositionDisplay"
    static var compositionDisplay: CompositionDisplay {
        UserDefaults.standard.string(forKey: compositionDisplayKey).flatMap(CompositionDisplay.init) ?? .zhuyin
    }
    static let panelOnArrowOnlyKey = "PanelOnArrowOnly"
    static var panelOnArrowOnly: Bool { UserDefaults.standard.bool(forKey: panelOnArrowOnlyKey) }
    /// True when the candidate panel stays hidden while typing and opens only
    /// when the user presses ↑/↓ (or a page-turn shortcut).
    static var defersCandidatePanel: Bool {
        compositionDisplay == .candidate && panelOnArrowOnly
    }
}

/// What the app shows in place of the word being typed.
enum CompositionDisplay: String, CaseIterable {
    case zhuyin  // ㄋㄧˇㄏㄠˇ
    case rawKeys  // su3cl3
    case candidate  // 你好, the highlighted candidate

    var displayName: String {
        switch self {
        case .zhuyin: return "注音"
        case .rawKeys: return "英文按鍵"
        case .candidate: return "首選候選字"
        }
    }
}

enum Key {
    static let returnKey: UInt16 = 36, enter: UInt16 = 76, tab: UInt16 = 48, space: UInt16 = 49
    static let delete: UInt16 = 51, forwardDelete: UInt16 = 117, escape: UInt16 = 53
    static let left: UInt16 = 123, right: UInt16 = 124, down: UInt16 = 125, up: UInt16 = 126
    static let pageUp: UInt16 = 116, pageDown: UInt16 = 121
    static let leftShift: UInt16 = 56, rightShift: UInt16 = 60
    static let home: UInt16 = 115, end: UInt16 = 119
}

// MARK: - Key bindings

/// A key with the modifiers held down, as a shortcut is recorded and compared.
struct KeyStroke: Hashable {
    static let modifierMask: NSEvent.ModifierFlags = [.control, .option, .shift, .command]
    let keyCode: UInt16
    let modifiers: NSEvent.ModifierFlags

    init(_ keyCode: UInt16, _ modifiers: NSEvent.ModifierFlags = []) {
        self.keyCode = keyCode
        self.modifiers = modifiers.intersection(Self.modifierMask)
    }

    init(_ event: NSEvent) { self.init(event.keyCode, event.modifierFlags) }

    func hash(into hasher: inout Hasher) {
        hasher.combine(keyCode)
        hasher.combine(modifiers.rawValue)
    }

    /// As saved: "123+524288", the key code and the raw modifiers.
    var saved: String { "\(keyCode)+\(modifiers.rawValue)" }

    init?(saved: String) {
        let parts = saved.split(separator: "+")
        guard parts.count == 2, let keyCode = UInt16(parts[0]), let modifiers = UInt(parts[1]) else { return nil }
        self.init(keyCode, NSEvent.ModifierFlags(rawValue: modifiers))
    }

    /// As shown: ⌥←, ⇧Tab, ⌃N.
    var label: String {
        let symbols: [(NSEvent.ModifierFlags, String)] = [
            (.control, "⌃"), (.option, "⌥"), (.shift, "⇧"), (.command, "⌘"),
        ]
        let held = symbols.filter { modifiers.contains($0.0) }.map(\.1).joined()
        return held + (Self.specialKeys[keyCode] ?? Self.printingKeys[keyCode] ?? "鍵 \(keyCode)")
    }

    /// Why this cannot be a shortcut (nil: it can): one must not take away a
    /// key that types, commits or deletes, nor a shortcut of the app.
    var refusal: String? {
        if modifiers.contains(.command) { return "⌘ 組合鍵留給 app 使用。" }
        if [Key.returnKey, Key.enter].contains(keyCode) { return "Enter 固定用來送出候選字。" }
        if !modifiers.isDisjoint(with: [.control, .option]) { return nil }
        if keyCode == Key.delete { return modifiers == .shift ? nil : "Backspace 固定用來刪除一個注音。" }
        return Self.specialKeys[keyCode] == nil || keyCode == Key.space
            ? "這個鍵用來打字，請搭配 ⌃ 或 ⌥。" : nil
    }

    private static let specialKeys: [UInt16: String] = [
        Key.left: "←", Key.right: "→", Key.up: "↑", Key.down: "↓", Key.tab: "Tab", Key.escape: "Esc",
        Key.pageUp: "PageUp", Key.pageDown: "PageDown", Key.home: "Home", Key.end: "End",
        Key.delete: "Backspace", Key.forwardDelete: "Delete", Key.returnKey: "Enter", Key.enter: "Enter",
        Key.space: "Space",
        122: "F1", 120: "F2", 99: "F3", 118: "F4", 96: "F5", 97: "F6", 98: "F7", 100: "F8",
        101: "F9", 109: "F10", 103: "F11", 111: "F12",
    ]
    /// By their place on a US keyboard, the layout the Zhuyin keys follow.
    private static let printingKeys: [UInt16: String] = [
        0: "A", 11: "B", 8: "C", 2: "D", 14: "E", 3: "F", 5: "G", 4: "H", 34: "I", 38: "J", 40: "K", 37: "L",
        46: "M", 45: "N", 31: "O", 35: "P", 12: "Q", 15: "R", 1: "S", 17: "T", 32: "U", 9: "V", 13: "W",
        7: "X", 16: "Y", 6: "Z", 29: "0", 18: "1", 19: "2", 20: "3", 21: "4", 23: "5", 22: "6", 26: "7",
        28: "8", 25: "9", 27: "-", 24: "=", 33: "[", 30: "]", 42: "\\", 41: ";", 39: "'", 43: ",", 47: ".",
        44: "/", 50: "`",
    ]
}

/// What a shortcut can do while a word is being typed.
enum KeyAction: String, CaseIterable {
    case cursorLeft, cursorRight, previousPage, nextPage, previousCandidate, nextCandidate, clear, cancel

    var displayName: String {
        switch self {
        case .cursorLeft: return "游標左移一個注音"
        case .cursorRight: return "游標右移一個注音"
        case .previousPage: return "候選上一頁"
        case .nextPage: return "候選下一頁"
        case .previousCandidate: return "上一個候選字"
        case .nextCandidate: return "下一個候選字"
        case .clear: return "清空注音"
        case .cancel: return "取消組字"
        }
    }

    var defaultStrokes: [KeyStroke] {
        switch self {
        case .cursorLeft: return [KeyStroke(Key.left, .option)]
        case .cursorRight: return [KeyStroke(Key.right, .option)]
        case .previousPage: return [KeyStroke(Key.left), KeyStroke(Key.pageUp)]
        case .nextPage: return [KeyStroke(Key.right), KeyStroke(Key.pageDown)]
        case .previousCandidate: return [KeyStroke(Key.up), KeyStroke(Key.tab, .shift)]
        case .nextCandidate: return [KeyStroke(Key.down), KeyStroke(Key.tab)]
        case .clear: return [KeyStroke(Key.delete, .shift)]
        case .cancel: return [KeyStroke(Key.escape)]
        }
    }

    /// What the typing log records, whichever key it was: ime/log_report.py
    /// tells moves and page turns by these. Tab has its own.
    func logged(for stroke: KeyStroke) -> String {
        let tab = stroke.keyCode == Key.tab
        switch self {
        case .cursorLeft: return "⌥←"
        case .cursorRight: return "⌥→"
        case .previousPage: return "←"
        case .nextPage: return "→"
        case .previousCandidate: return tab ? "⇤" : "↑"
        case .nextCandidate: return tab ? "⇥" : "↓"
        case .clear: return "⇧⌫"
        case .cancel: return "⎋"
        }
    }
}

/// The shortcuts used while a word is being typed: the user's choices over
/// the defaults. Each action has as many places for a shortcut as by default.
struct KeyBindings: Equatable {
    static let defaultsKey = "KeyBindings"
    private(set) var strokes: [KeyAction: [KeyStroke]]

    static let standard = KeyBindings(
        strokes: Dictionary(uniqueKeysWithValues: KeyAction.allCases.map { ($0, $0.defaultStrokes) }))

    /// The bindings in use, as saved in UserDefaults: {action: [stroke]} of
    /// the actions that differ from the defaults.
    static var current: KeyBindings {
        get {
            var bindings = standard
            for (name, saved) in UserDefaults.standard.dictionary(forKey: defaultsKey) ?? [:] {
                guard let action = KeyAction(rawValue: name), let list = saved as? [String] else { continue }
                bindings.strokes[action] = list.compactMap(KeyStroke.init(saved:))
            }
            return bindings
        }
        set {
            let changed = newValue.strokes.filter { $0.value != $0.key.defaultStrokes }
            if changed.isEmpty {
                UserDefaults.standard.removeObject(forKey: defaultsKey)
            } else {
                let saved = changed.map { ($0.key.rawValue, $0.value.map(\.saved)) }
                UserDefaults.standard.set(Dictionary(uniqueKeysWithValues: saved), forKey: defaultsKey)
            }
        }
    }

    /// What the key does. Shift held with nothing else is ignored unless a
    /// shortcut has it, so ⇧→ still turns the page; but ⇧Tab is not Tab, as
    /// people expect it to go the other way.
    func action(for stroke: KeyStroke) -> KeyAction? {
        if let exact = owner(of: stroke) { return exact }
        guard stroke.modifiers == .shift, stroke.keyCode != Key.tab else { return nil }
        return owner(of: KeyStroke(stroke.keyCode))
    }

    func owner(of stroke: KeyStroke) -> KeyAction? {
        KeyAction.allCases.first { strokes[$0]?.contains(stroke) == true }
    }

    /// Puts `stroke` in the action's place `index` (past the end: one more).
    /// The action that had it loses it, and is returned.
    mutating func assign(_ stroke: KeyStroke, to action: KeyAction, at index: Int) -> KeyAction? {
        let previous = owner(of: stroke)
        var list = strokes[action] ?? []
        if list.indices.contains(index) { list[index] = stroke } else { list.append(stroke) }
        var seen = Set<KeyStroke>()  // it may have been in the action's other place
        strokes[action] = list.filter { seen.insert($0).inserted }
        guard let previous, previous != action else { return nil }
        strokes[previous]?.removeAll { $0 == stroke }
        return previous
    }

    /// The action's default shortcuts again, taken back from whichever has them.
    mutating func reset(_ action: KeyAction) {
        for other in KeyAction.allCases where other != action {
            strokes[other]?.removeAll(where: action.defaultStrokes.contains)
        }
        strokes[action] = action.defaultStrokes
    }

    /// ←/→ and ⌥←/⌥→ exchanged, whatever they do; again: back.
    mutating func swapArrows() {
        let isArrow = { (key: UInt16) in key == Key.left || key == Key.right }
        strokes = strokes.mapValues { list in
            list.map { stroke in
                guard isArrow(stroke.keyCode), stroke.modifiers.isSubset(of: .option) else { return stroke }
                return KeyStroke(stroke.keyCode, stroke.modifiers.isEmpty ? .option : [])
            }
        }
    }
}

// MARK: - Input controller

/// One per client text view. Keys follow tools/proto.py's AB mode: type Zhuyin
/// (first symbol per character, or more), Enter commits the highlighted
/// candidate, Shift+1..4 commits the Nth of the page, Backspace deletes a
/// symbol. The other keys are KeyBindings; by default Tab/↓ and Shift-Tab/↑
/// move the highlight, →/← turn the page, Esc cancels, Shift+Backspace deletes
/// every symbol, and Option+←/→ move the cursor inside the Zhuyin, where
/// symbols are then added and deleted. A word given up (Esc, or every symbol
/// deleted) is logged as abandoned, never learned.
///
/// English: Shift+letter starts an English word (Rust, DMA, Qwen3) that
/// letters and digits extend until a space, punctuation or Enter (or, with
/// Settings.englishUntilEnter, everything but Enter extends; Tab cycles it
/// through as typed, lowercase and uppercase); it is
/// reported to the daemon, which learns it as a candidate term. Under Caps
/// Lock keys pass straight through (terms typed so are learned from context).
@objc(ZhiyinInputController)
final class ZhiyinInputController: IMKInputController {
    private static let panel = CandidatePanel(theme: Settings.panelTheme)
    private static var settingsWindow: ZhiyinSettingsWindowController?
    static var activePanel: CandidatePanel { panel }

    private let engineClientId = EngineClient.shared.allocateClientId()
    private var symbols: [String] = []
    private var rawKeys: [String] = []  // 1-to-1 raw keystrokes matching `symbols` (preserves Shift casing & _@:)
    private var cursor = 0  // where in `symbols` keys add and delete: before symbols[cursor]
    private var cursorMoved = false  // by its own keys, with nothing typed at the end since
    private var keys: [String] = []
    private var context: String?  // text before the cursor when composing began
    private var contextAfter: String?  // and the first few characters after it
    private var contextCut: Bool?  // whether `context` stops short of the document's start
    private var contextDeleted = 0  // deleting keys the app got before `context` was read
    private var deletedSinceInsert = 0  // deleting keys passed to the app since we last inserted text
    /// The end of what precedes the cursor: the app's text, then what we inserted
    /// since. Empty where the app does not tell it and got keys of its own.
    private var textBefore = ""
    private var candidates: [String] = []
    private var total = 0
    private var rankedFor = ""  // the symbols `candidates` answer
    private var hasRanking = false  // the daemon answered for `rankedFor`
    private var selected = 0
    private var panelRevealed = false  // opened via ↑/↓/page-turn when Settings.defersCandidatePanel is active
    // A menu action has no key event. Keep the client that owns the marked text.
    private var pendingMark: (choices: [Punctuation], client: IMKTextInput)?
    private weak var lastClient: AnyObject?
    private var lastMs: Double = 0
    private var status = ""
    private var serial = 0
    private var english: String?  // an English word started with Shift, as typed
    private var englishCase = 0  // which of englishForms is shown and committed (Tab cycles)
    private var peak = ""  // the longest Zhuyin typed for this word
    private var peakShown: [String] = []  // the first page ranked for `peak`

    private var typed: String { symbols.joined() }

    /// What a commit picks: the highlighted candidate, or the Nth of its page.
    private enum Pick {
        case highlighted
        case onPage(Int)
    }
    private var composing: Bool { !symbols.isEmpty }

    /// English mode switched on by Shift alone (Settings.shiftToggles); one
    /// for all apps, as the input menu's choice is.
    private static var bypass = false
    private static var flashSerial = 0  // the 中/英 flash a delayed hide belongs to
    private var shiftAlone = false  // one Shift is down and nothing else happened since
    private var shiftDownAt: TimeInterval = 0  // when it went down (event time)
    private var lastFlags: UInt = 0  // raw modifier flags last seen (a flagsChanged, or the system's at activation)

    deinit {
        EngineClient.shared.releaseClientId(engineClientId)
    }

    override func recognizedEvents(_ sender: Any!) -> Int {
        let mask: NSEvent.EventTypeMask = [
            .keyDown, .flagsChanged, .leftMouseDown, .rightMouseDown, .otherMouseDown,
        ]
        return Int(mask.rawValue)
    }

    override func menu() -> NSMenu! {
        let menu = NSMenu()
        func addToggle(_ title: String, _ enabled: Bool, _ action: Selector) {
            let item = NSMenuItem(title: title, action: action, keyEquivalent: "")
            item.state = enabled ? .on : .off
            menu.addItem(item)
        }
        // Single unified settings window pinned at the top of the menu so its
        // index never shifts when dynamic toggles or screen-reader items change.
        menu.addItem(NSMenuItem(title: "知音設定…", action: #selector(openSettings(_:)), keyEquivalent: ""))
        menu.addItem(.separator())
        addToggle("英文直到按 Enter 才結束", Settings.englishUntilEnter, #selector(toggleEnglishUntilEnter(_:)))
        addToggle("單按 Shift 切換中英", Settings.shiftToggles, #selector(toggleShiftToggles(_:)))
        addToggle("標點符號選字", Settings.punctuationCandidates, #selector(togglePunctuationCandidates(_:)))
        if Settings.punctuationCandidates {
            addToggle("用數字鍵選標點", Settings.numberPicksMark, #selector(toggleNumberPicksMark(_:)))
        }
        if Settings.compositionDisplay == .candidate {
            addToggle("按 ↑／↓ 才顯示選字視窗", Settings.panelOnArrowOnly, #selector(togglePanelOnArrowOnly(_:)))
        }
        menu.addItem(.separator())
        addScreenItems(to: menu)
        menu.addItem(.separator())
        let autoUpdateItem = NSMenuItem(
            title: "每日自動檢查更新",
            action: #selector(toggleAutoCheckUpdates(_:)),
            keyEquivalent: ""
        )
        autoUpdateItem.state = UpdateChecker.autoCheckEnabled ? .on : .off
        menu.addItem(autoUpdateItem)
        let updateTitle: String
        if let avail = UpdateChecker.availableUpdate {
            updateTitle = "發現新版知音 \(avail.version) — 點此下載…"
        } else {
            updateTitle = "檢查更新（目前 \(UpdateChecker.currentVersion)）…"
        }
        let updateItem = NSMenuItem(
            title: updateTitle,
            action: #selector(checkForUpdates(_:)),
            keyEquivalent: ""
        )
        menu.addItem(updateItem)
        return menu
    }

    /// Reading the text above the field (ScreenReader): on or off, whether for
    /// this app, and what was read last.
    private func addScreenItems(to menu: NSMenu) {
        let missing = ScreenReader.enabled && !ScreenReader.permitted
        let item = NSMenuItem(
            title: missing ? "參考畫面上的字（還缺「輔助使用」權限）" : "參考畫面上的字",
            action: #selector(toggleReadScreen(_:)), keyEquivalent: "")
        item.state = missing ? .mixed : ScreenReader.enabled ? .on : .off
        menu.addItem(item)
        guard ScreenReader.enabled else { return }
        if let bundleID = client()?.bundleIdentifier(), ScreenReader.canChoose(bundleID) {
            let name = NSRunningApplication.runningApplications(withBundleIdentifier: bundleID)
                .first?.localizedName ?? bundleID
            let exclude = NSMenuItem(
                title: "不要讀「\(name)」", action: #selector(toggleReadScreenHere(_:)), keyEquivalent: "")
            exclude.state = ScreenReader.excludes(bundleID) ? .on : .off
            menu.addItem(exclude)
        }
        if let last = ScreenReader.lastResult {
            menu.addItem(NSMenuItem(title: "上次讀到　\(last)", action: nil, keyEquivalent: ""))
        }
    }

    @objc private func toggleReadScreen(_ sender: Any?) {
        ScreenReader.toggle()
    }

    @objc private func toggleReadScreenHere(_ sender: Any?) {
        if let bundleID = client()?.bundleIdentifier() { ScreenReader.toggleExcluded(bundleID) }
    }

    @objc private func toggleAutoCheckUpdates(_ sender: Any?) {
        let next = !UpdateChecker.autoCheckEnabled
        UserDefaults.standard.set(next, forKey: UpdateChecker.autoCheckKey)
        if next {
            UpdateChecker.checkInBackgroundIfDue()
        }
    }

    @objc private func checkForUpdates(_ sender: Any?) {
        UpdateChecker.handleMenuClick()
    }

    @objc func toggleEnglishUntilEnter(_ sender: Any?) {
        UserDefaults.standard.set(!Settings.englishUntilEnter, forKey: Settings.englishUntilEnterKey)
    }

    @objc func toggleShiftToggles(_ sender: Any?) {
        UserDefaults.standard.set(!Settings.shiftToggles, forKey: Settings.shiftTogglesKey)
        if !Settings.shiftToggles { Self.bypass = false }
    }

    @objc func togglePunctuationCandidates(_ sender: Any?) {
        let enabled = !Settings.punctuationCandidates
        UserDefaults.standard.set(enabled, forKey: Settings.punctuationCandidatesKey)
        if !enabled { finishMark() }
    }

    private func openSettingsTab(_ tab: ZhiyinSettingsWindowController.Tab?) {
        DispatchQueue.main.async {
            let settings = Self.settingsWindow ?? ZhiyinSettingsWindowController(
                initialTheme: { Settings.panelTheme },
                initialThemeConfig: CustomThemeStore.load()
            ) { theme in
                UserDefaults.standard.set(theme.rawValue, forKey: Settings.panelThemeKey)
                Self.panel.applyTheme(theme, force: true)
            }
            Self.settingsWindow = settings
            settings.showSettings(tab: tab)
        }
    }

    @objc func openSettings(_ sender: Any?) {
        openSettingsTab(nil)
    }

    @objc func openCustomThemeEditor(_ sender: Any?) {
        openSettingsTab(.theme)
    }

    @objc func openDomainPacks(_ sender: Any?) {
        openSettingsTab(.domainPacks)
    }

    @objc func openPreferences(_ sender: Any?) {
        openSettingsTab(.preferences)
    }

    @objc func openUserWords(_ sender: Any?) {
        openSettingsTab(.userWords)
    }

    @objc func toggleNumberPicksMark(_ sender: Any?) {
        UserDefaults.standard.set(!Settings.numberPicksMark, forKey: Settings.numberPicksMarkKey)
    }

    @objc func togglePanelOnArrowOnly(_ sender: Any?) {
        UserDefaults.standard.set(!Settings.panelOnArrowOnly, forKey: Settings.panelOnArrowOnlyKey)
    }

    /// One Shift pressed and released within a second, with no key, other
    /// modifier, click or scroll in between, switches Zhuyin/English.
    private func handleFlags(_ event: NSEvent, client: IMKTextInput) {
        // The same flagsChanged can arrive twice; a repeated Shift-down would
        // otherwise cancel shiftAlone, so ignore events that change nothing.
        let raw = event.modifierFlags.rawValue
        if raw == lastFlags { return }
        lastFlags = raw
        let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
        let isShift = event.keyCode == Key.leftShift || event.keyCode == Key.rightShift
        // Which Shift keys are down (the device-dependent bits of the flags;
        // events from remote desktops and remappers may carry none: then
        // a Shift event with Shift down counts as this one going down).
        let ownBit: UInt = event.keyCode == Key.leftShift ? 0x2 : 0x4
        let hasBits = raw & 0x6 != 0
        let shiftsDown = hasBits ? (raw & 0x2 != 0 ? 1 : 0) + (raw & 0x4 != 0 ? 1 : 0) : 1
        let ownDown = hasBits ? raw & ownBit != 0 : flags.contains(.shift)
        if isShift && ownDown && flags == .shift && shiftsDown == 1 && !shiftAlone {
            shiftAlone = true  // one Shift went down, alone
            shiftDownAt = event.timestamp
            return
        }
        let released = isShift && !flags.contains(.shift)
        if released && shiftAlone && Settings.shiftToggles
            && event.timestamp - shiftDownAt < 1 && !mouseOrScroll(since: shiftDownAt, at: event.timestamp) {
            finishAll(client)
            Self.bypass.toggle()
            flashMode(client)
        }
        shiftAlone = false  // released, both Shifts, or another modifier
    }

    /// Whether a click or scroll happened anywhere since `start` (the system's
    /// own record: clicks outside the client never reach us).
    private func mouseOrScroll(since start: TimeInterval, at now: TimeInterval) -> Bool {
        let held = now - start
        let kinds: [CGEventType] = [.leftMouseDown, .rightMouseDown, .otherMouseDown, .scrollWheel]
        return kinds.contains {
            CGEventSource.secondsSinceLastEventType(.combinedSessionState, eventType: $0) < held
        }
    }

    /// Shows 中 or 英 by the caret (or the mouse, if the app gives no caret)
    /// for a moment.
    private func flashMode(_ client: IMKTextInput) {
        var caret = NSRect.zero
        _ = client.attributes(forCharacterIndex: 0, lineHeightRectangle: &caret)
        if caret == .zero { caret = NSRect(origin: NSEvent.mouseLocation, size: .zero) }
        Self.panel.applyTheme(Settings.panelTheme)
        Self.panel.show(page: [], selected: nil, footer: Self.bypass ? "英" : "中", caret: caret)
        Self.flashSerial += 1
        let mine = Self.flashSerial
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.7) {
            if Self.flashSerial == mine { Self.panel.hide() }
        }
    }

    /// Takes down a 中/英 flash at once (a word is starting).
    private func endFlash() {
        Self.flashSerial += 1
        Self.panel.hide()
    }

    override func activateServer(_ sender: Any!) {
        super.activateServer(sender)
        // Modifiers may have changed while another input method had the keys.
        lastFlags = UInt(CGEventSource.flagsState(.combinedSessionState).rawValue)
        EngineClient.shared.startServerIfNeeded()
        UpdateChecker.checkInBackgroundIfDue()
        // Preload screen text on focus into an empty field so the one-time LM
        // KV prefill finishes before the user's first keystroke. Call
        // `messageStarts` first so it synchronously forgets any previous app's
        // screen text before `focus_empty` clears prior-field context; the
        // async Accessibility read then delivers the new screen text into the
        // empty box.
        if ScreenReader.enabled,
           let client = sender as? IMKTextInput,
           let before = textBeforeCursor(client),
           isBlank(before),
           isBlank(textAfterCursor(client) ?? "") {
            ScreenReader.messageStarts(in: client.bundleIdentifier())
            EngineClient.shared.send(["op": "focus_empty"])
        }
    }

    override func deactivateServer(_ sender: Any!) {
        if let client = sender as? IMKTextInput { finishAll(client) }
        lastClient = nil
        clear()
        textBefore = ""
        super.deactivateServer(sender)
    }

    override func commitComposition(_ sender: Any!) {
        if let client = sender as? IMKTextInput { finishAll(client) }
    }

    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event = event, let client = sender as? IMKTextInput else { return false }
        lastClient = client as AnyObject
        if event.type == .flagsChanged {
            handleFlags(event, client: client)
            return false
        }
        shiftAlone = false  // a key or click while Shift is down: not Shift alone
        guard event.type == .keyDown else {
            finishMark()  // mouse down: commit at the old caret before it moves
            textBefore = ""
            return false
        }
        let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
        let chars = event.characters ?? ""
        var appBehind = false  // we inserted text during this key: the app may not show it yet

        if composing, !flags.contains(.capsLock) {
            let stroke = KeyStroke(event)
            if let action = KeyBindings.current.action(for: stroke) {
                perform(action, logged: action.logged(for: stroke), client: client)
                return true
            }
        }

        // Shortcuts pass through; finish any word first.
        if flags.contains(.command) || flags.contains(.control) || flags.contains(.option) {
            finishAll(client)
            return passToApp(event)
        }

        // Caps Lock: English goes straight to the app. Terms typed this way
        // are learned later, from the text before the cursor.
        if flags.contains(.capsLock) || Self.bypass {
            finishAll(client)
            return passToApp(event)
        }

        if let marks = pendingMark?.choices {
            if flags.isDisjoint(with: [.shift, .numericPad]), let digit = Int(chars), digit > 0,
               digit <= marks.count, Settings.numberPicksMark {
                selected = digit - 1
                finishMark()
                return true
            }
            switch event.keyCode {
            case Key.returnKey, Key.enter:
                finishMark()
                return true
            case Key.escape, Key.delete, Key.forwardDelete:
                cancel(client)
                return true
            case Key.tab, Key.up, Key.down, Key.left, Key.right:
                guard event.keyCode == Key.tab || !flags.contains(.shift) else { break }
                let back = event.keyCode == Key.up || event.keyCode == Key.left
                    || (event.keyCode == Key.tab && flags.contains(.shift))
                selected = (selected + (back ? -1 : 1) + marks.count) % marks.count
                showMarks()
                return true
            default:
                break
            }
            // Continue typing normally, including another mark (Shift+1 is ！).
            finishMark()
            appBehind = true
        }

        if let word = english {
            switch event.keyCode {
            case Key.delete:
                let shorter = flags.contains(.shift) ? "" : String(word.dropLast())
                if shorter.isEmpty { cancel(client) } else { markEnglish(shorter, client: client) }
                return true
            case Key.returnKey, Key.enter, Key.escape:
                finishEnglish(client)
                return true
            case Key.tab:  // as typed → lowercase → uppercase (Shift-Tab: back)
                let count = englishForms(word).count
                englishCase = (englishCase + (flags.contains(.shift) ? count - 1 : 1)) % count
                markEnglish(word, client: client)
                return true
            default:
                break
            }
            if isAsciiAlphanumeric(chars) || (Settings.englishUntilEnter && isPrintableAscii(chars)) {
                markEnglish(word + chars, client: client)
                return true
            }
            finishEnglish(client)  // then the key does what it does after any word
            appBehind = true
        }

        // Shift+letter:
        // - Inside an existing composition (after a space or inside a mixed
        //   English island), keep the exact Shift-cased letter in the SAME
        //   composition buffer so mixed sentences like `我用 PyTorch 訓練` or
        //   `買 iPhone 17` stay one unified composition with exact casing.
        // - Outside composition, start the standalone Shift-English word mode.
        if flags.contains(.shift), chars.count == 1, chars.first!.isASCII, chars.first!.isLetter {
            if composing, symbols.count < maxSymbols {
                symbols.insert(chars, at: cursor)
                rawKeys.insert(chars, at: cursor)
                cursor += 1
                keys.append(chars)
                if typed.count > peak.count {
                    peak = typed
                    peakShown = []
                }
                refresh(client)
                return true
            }
            prepareContext(client, appBehind: appBehind)
            englishCase = 0
            markEnglish(chars, client: client)
            return true
        }

        // Non-Zhuyin technical symbols (`_`, and `:` inside an active
        // space-delimited Latin/numeric token) while composing stay inside the
        // unified buffer for mixed code-switching (`snake_case`, `https://...`),
        // without stealing full-width `：` after pure Chinese OR hijacking
        // `shiftDigits` (`!`, `@`, `#`, `$` = Shift+1..4 candidate picks).
        if composing, chars.count == 1, symbols.count < maxSymbols,
           chars == "_" || (chars == ":" && rawKeys.contains(" ")) {
            symbols.insert(chars, at: cursor)
            rawKeys.insert(chars, at: cursor)
            cursor += 1
            keys.append(chars)
            if typed.count > peak.count {
                peak = typed
                peakShown = []
            }
            refresh(client)
            return true
        }

        if composing {
            switch event.keyCode {
            case Key.returnKey, Key.enter:
                keys.append("⏎")
                commit(.highlighted, client: client, strict: true)
                return true
            case Key.delete:
                guard cursor > 0 else {  // nothing before the cursor
                    NSSound.beep()
                    return true
                }
                cursor -= 1
                symbols.remove(at: cursor)
                if cursor < rawKeys.count { rawKeys.remove(at: cursor) }
                keys.append("⌫")
                if composing { refresh(client) } else { abandon("backspace", client: client) }
                return true
            default:
                break
            }
            if let digit = shiftDigits.firstIndex(of: chars) {
                keys.append(chars)
                commit(.onPage(digit), client: client, strict: true)
                return true
            }
        }

        // Keypad digits and . / - are numbers, not Zhuyin. (Arrow keys carry
        // this flag too, which is why this comes after the switch above.)
        if flags.contains(.numericPad) {
            if composing { commit(.highlighted, client: client, strict: false) }
            return passToApp(event)
        }

        if let mark = Punctuation.primary[chars] {
            if composing {
                commit(.highlighted, client: client, strict: false)
                appBehind = true
            }
            if Settings.punctuationCandidates {
                endFlash()
                prepareContext(client, appBehind: appBehind)
                let choices = Punctuation.candidates(forKey: chars, afterEnglish: Punctuation.isEnglish(textBefore))
                pendingMark = (choices, client)
                selected = 0
                showMarks()
            } else if chars == "(" || chars == ")" {
                // The original layout passes Shift+9 and Shift+0 through.
                return passToApp(event)
            } else {
                insertMark(mark, client: client)
            }
            return true
        }

        if !flags.contains(.shift), let symbol = dachen[chars] {
            if !composing {
                if tones.contains(symbol) { return false }  // a lone space or 3/4/6/7
                endFlash()
                prepareContext(client, appBehind: appBehind)
                keys = []
            }
            // A tone ends a syllable: there is none before the first symbol.
            if symbols.count >= maxSymbols || (cursor == 0 && tones.contains(symbol)) {
                NSSound.beep()
                return true
            }
            symbols.insert(symbol, at: cursor)
            rawKeys.insert(chars, at: cursor)
            cursor += 1
            keys.append(chars)
            if typed.count > peak.count {
                peak = typed
                peakShown = []
            }
            refresh(client)
            return true
        }

        if composing {  // anything else: finish the word, then let the app have the key
            commit(.highlighted, client: client, strict: false)
        }
        return passToApp(event)
    }

    /// Does what a shortcut stands for, while composing.
    private func perform(_ action: KeyAction, logged: String, client: IMKTextInput) {
        switch action {
        case .cursorLeft, .cursorRight:
            // At either end nothing happens (the app never gets the key while composing).
            let moved = cursor + (action == .cursorLeft ? -1 : 1)
            guard (0...symbols.count).contains(moved) else { return }
            cursor = moved
            cursorMoved = true
            keys.append(logged)
            markSymbols(client)
        case .previousPage, .nextPage:
            keys.append(logged)
            turnPage(by: action == .previousPage ? -1 : 1, client: client)
        case .previousCandidate, .nextCandidate:
            keys.append(logged)
            move(by: action == .previousCandidate ? -1 : 1, client: client)
        case .clear:
            keys.append(logged)
            abandon("clear", client: client)
        case .cancel:
            keys.append(logged)
            abandon("esc", client: client)
        }
    }

    /// Lets the app have the key. A deleting key is counted: the engine
    /// unlearns a commit deleted right before new input only after one, not
    /// when the app is merely slow to show it (see deletedSinceInsert).
    private func passToApp(_ event: NSEvent) -> Bool {
        if event.keyCode == Key.delete || event.keyCode == Key.forwardDelete {
            deletedSinceInsert += 1
        }
        textBefore = ""  // the key may change it or move the cursor
        return false
    }

    // MARK: - English

    private func isAsciiAlphanumeric(_ chars: String) -> Bool {
        chars.count == 1 && chars.first!.isASCII && (chars.first!.isLetter || chars.first!.isNumber)
    }

    /// A printable ASCII character, space included.
    private func isPrintableAscii(_ chars: String) -> Bool {
        chars.unicodeScalars.count == 1 && (0x20...0x7E).contains(chars.unicodeScalars.first!.value)
    }

    /// The forms Tab cycles an English word through: as typed, lowercase,
    /// uppercase (those that differ).
    private func englishForms(_ word: String) -> [String] {
        var forms: [String] = []
        for form in [word, word.lowercased(), word.uppercased()] where !forms.contains(form) {
            forms.append(form)
        }
        return forms
    }

    /// The English word as shown and committed: the chosen form of what was typed.
    private func englishShown(_ word: String) -> String {
        let forms = englishForms(word)
        return forms[englishCase % forms.count]
    }

    private func markEnglish(_ word: String, client: IMKTextInput) {
        english = word
        let shown = englishShown(word)
        Self.panel.hide()
        client.setMarkedText(
            NSAttributedString(
                string: shown, attributes: [.underlineStyle: NSUnderlineStyle.single.rawValue]),
            selectionRange: NSRange(location: shown.utf16.count, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: 0))
    }

    private func finishEnglish(_ client: IMKTextInput) {
        guard let typed = english else { return }
        let word = englishShown(typed)
        english = nil
        englishCase = 0
        insert(word, client: client)
        EngineClient.shared.send(["op": "commit_english", "word": word].merging(contextFields()) { a, _ in a })
    }

    // MARK: - Punctuation

    private func showMarks() {
        guard let (marks, client) = pendingMark else { return }
        let mark = marks[selected].text
        client.setMarkedText(
            NSAttributedString(string: mark, attributes: [.underlineStyle: NSUnderlineStyle.single.rawValue]),
            selectionRange: NSRange(location: mark.utf16.count, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: 0))
        var caret = NSRect.zero
        _ = client.attributes(forCharacterIndex: 0, lineHeightRectangle: &caret)
        Self.panel.applyTheme(Settings.panelTheme)
        Self.panel.showMarks(marks, selected: selected, caret: caret) { [weak self] index in
            guard let self, let choices = self.pendingMark?.choices, choices.indices.contains(index) else { return }
            self.selected = index
            self.finishMark()
        }
    }

    private func finishMark() {
        guard let (marks, client) = pendingMark else { return }
        let mark = marks[selected].text
        let fields = contextFields()
        clear()
        insertMark(mark, client: client, fields: fields)
    }

    private func insertMark(_ mark: String, client: IMKTextInput, fields: [String: Any] = [:]) {
        insert(mark, client: client)
        EngineClient.shared.send(["op": "commit_text", "text": mark].merging(fields) { a, _ in a })
    }

    /// Finish the current word or pending punctuation before handing control back to the app.
    private func finishAll(_ client: IMKTextInput) {
        if composing { commit(.highlighted, client: client, strict: false) }
        finishEnglish(client)
        finishMark()
    }

    // MARK: - Composition

    /// Shows the word being typed in the app (Settings.compositionDisplay).
    private func markSymbols(_ client: IMKTextInput) {
        let (beforeCaret, afterCaret) = compositionText()
        let marked = NSAttributedString(
            string: beforeCaret + afterCaret,
            attributes: [.underlineStyle: NSUnderlineStyle.single.rawValue])
        client.setMarkedText(
            marked, selectionRange: NSRange(location: beforeCaret.utf16.count, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: 0))
    }

    /// The text shown on each side of the caret.
    private func compositionText() -> (beforeCaret: String, afterCaret: String) {
        let zhuyin = (symbols.prefix(cursor).joined(), symbols.dropFirst(cursor).joined())
        switch Settings.compositionDisplay {
        case .zhuyin:
            return zhuyin
        case .rawKeys:
            return (rawKeys.prefix(cursor).joined(), rawKeys.dropFirst(cursor).joined())
        case .candidate:
            // A cursor inside the Zhuyin can only be shown in the Zhuyin.
            guard cursor == symbols.count, !cursorMoved, candidates.indices.contains(selected) else { return zhuyin }
            // Until the keys typed since are ranked, they follow what is: no
            // key goes unseen, and the text does not flicker to Zhuyin and back.
            let unranked = typed.hasPrefix(rankedFor) ? String(typed.dropFirst(rankedFor.count)) : ""
            return (candidates[selected] + unranked, "")
        }
    }

    /// Shows the candidate now highlighted in the app too, where it is shown there.
    private func markHighlighted(_ client: IMKTextInput) {
        if composing, Settings.compositionDisplay == .candidate { markSymbols(client) }
    }

    private func refresh(_ client: IMKTextInput) {
        let text = typed
        if cursor == symbols.count { cursorMoved = false }
        markSymbols(client)
        let mine = EngineClient.shared.nextGeneration(for: engineClientId)
        serial = mine
        showPanel(client)
        EngineClient.shared.request(rankRequest(text), generation: mine, clientId: engineClientId) { [weak self] reply in
            guard let self = self, mine == self.serial else { return }  // a newer key won
            self.accept(reply, for: text)
            self.markHighlighted(client)
            self.showPanel(client)
        }
    }

    private func rankRequest(_ text: String) -> [String: Any] {
        var req: [String: Any] = ["op": "rank", "symbols": text]
        if !rawKeys.isEmpty { req["raw_keys"] = rawKeys.joined() }
        return req.merging(contextFields()) { a, _ in a }
    }

    private func accept(_ reply: [String: Any]?, for text: String) {
        let ok = (reply?["ok"] as? Bool) ?? (reply != nil)
        let usable = ok ? reply : nil
        candidates = usable?["candidates"] as? [String] ?? []
        total = usable?["total"] as? Int ?? candidates.count
        lastMs = usable?["ms"] as? Double ?? 0
        rankedFor = text
        hasRanking = usable != nil
        selected = 0
        if text == peak { peakShown = Array(candidates.prefix(pageSize)) }
        status = usable == nil ? "引擎載入中…（Enter 送出注音）" : (candidates.isEmpty ? "沒有符合的詞" : "")
    }

    private func move(by step: Int, client: IMKTextInput) {
        guard !candidates.isEmpty else { return }
        if Settings.defersCandidatePanel && !panelRevealed {
            panelRevealed = true
            showHighlighted(client)
            return
        }
        selected = (selected + step + candidates.count) % candidates.count
        showHighlighted(client)
    }

    private func turnPage(by step: Int, client: IMKTextInput) {
        guard !candidates.isEmpty else { return }
        panelRevealed = true
        let pages = (candidates.count - 1) / pageSize + 1
        selected = (((selected / pageSize) + step + pages) % pages) * pageSize
        showHighlighted(client)
    }

    /// The user chose another candidate.
    private func showHighlighted(_ client: IMKTextInput) {
        if cursor == symbols.count { cursorMoved = false }
        markHighlighted(client)
        showPanel(client)
    }

    /// Commits a candidate of the current ranking, fetching it first (waiting
    /// at most 0.3 s) if the latest keystroke has not been answered yet; a
    /// fresh ranking resets the highlight to its first candidate.
    ///
    /// Without a ranking (the daemon is down or slow) the typed Zhuyin is
    /// inserted, so nothing typed is lost. With a ranking but no such
    /// candidate: `strict` (Enter, Shift+N: a deliberate pick) beeps and keeps
    /// composing; otherwise (leaving the word) the Zhuyin is inserted.
    private func commit(_ pick: Pick, client: IMKTextInput, strict: Bool) {
        let text = typed
        if rankedFor != text || !hasRanking {
            accept(
                EngineClient.shared.waitOrRequestSync(
                    rankRequest(text), generation: serial, clientId: engineClientId
                ),
                for: text
            )
        }
        let index: Int
        switch pick {
        case .highlighted: index = selected
        case .onPage(let n): index = (selected / pageSize) * pageSize + n
        }
        guard hasRanking, index < candidates.count else {
            if hasRanking && strict {
                NSSound.beep()
                showPanel(client)
                return
            }
            insert(text, client: client)
            EngineClient.shared.send(["op": "commit_text", "text": text])
            clear()
            return
        }
        let word = candidates[index]
        insert(word, client: client)
        let log: [String: Any] = [
            "mode": "ime", "keys": keys, "symbols": text, "rank": index + 1,
            "candidates": total, "ms": lastMs,
        ]
        EngineClient.shared.send(["op": "commit", "word": word, "log": log].merging(contextFields()) { a, _ in a })
        clear()
    }

    /// Gives up the word: logs what was typed at most and what it showed
    /// first, so the typing report can count words that never got committed.
    private func abandon(_ how: String, client: IMKTextInput) {
        let log: [String: Any] = [
            "mode": "ime", "how": how, "keys": keys, "symbols": peak, "shown": peakShown,
        ]
        EngineClient.shared.send(["op": "abandon", "log": log])
        cancel(client)
    }

    private func cancel(_ client: IMKTextInput) {
        client.setMarkedText(
            "", selectionRange: NSRange(location: 0, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: 0))
        clear()
    }

    private func insert(_ text: String, client: IMKTextInput) {
        client.insertText(text, replacementRange: NSRange(location: NSNotFound, length: 0))
        deletedSinceInsert = 0
        textBefore = String((textBefore + text).suffix(contextChars))
    }

    private func clear() {
        pendingMark = nil
        english = nil
        englishCase = 0
        symbols = []
        rawKeys = []
        cursor = 0
        cursorMoved = false
        keys = []
        peak = ""
        peakShown = []
        candidates = []
        rankedFor = ""
        hasRanking = false
        selected = 0
        panelRevealed = false
        status = ""
        serial = EngineClient.shared.nextGeneration(for: engineClientId)  // drop replies still in flight
        Self.panel.hide()
    }

    // MARK: - Panel and context

    private func showPanel(_ client: IMKTextInput) {
        guard composing else {
            Self.panel.hide()
            return
        }
        if Settings.defersCandidatePanel && !panelRevealed && !(candidates.isEmpty && !status.isEmpty) {
            Self.panel.hide()
            return
        }
        // Keep the active candidate steadily highlighted across keystrokes
        // (no off/on flash while the next ranking is in flight); commit()
        // still waits for the fresh ranking whenever rankedFor != typed.
        // On a word's first key there is no page yet, and the panel stays hidden.
        if candidates.isEmpty && status.isEmpty { return }
        let start = (selected / pageSize) * pageSize
        let page = Array(candidates.dropFirst(start).prefix(pageSize))
        var footer = status
        if !candidates.isEmpty {
            let pages = (candidates.count - 1) / pageSize + 1
            footer = "\(start / pageSize + 1)/\(pages)"
        }
        var caret = NSRect.zero
        _ = client.attributes(forCharacterIndex: 0, lineHeightRectangle: &caret)
        Self.panel.applyTheme(Settings.panelTheme)
        Self.panel.show(
            page: page,
            selected: !candidates.isEmpty ? selected - start : nil,
            footer: footer,
            caret: caret
        ) { [weak self] index in
            guard let self else { return }
            self.keys.append(index < shiftDigits.count ? shiftDigits[index] : "")
            self.commit(.onPage(index), client: client, strict: true)
        }
    }

    /// Capture the cursor before marking text. After a commit on this same key,
    /// the app may be behind, so let the engine keep its own record.
    private func prepareContext(_ client: IMKTextInput, appBehind: Bool) {
        if appBehind {
            context = nil
            contextAfter = nil
            contextCut = nil
            contextDeleted = 0
            return
        }
        let range = client.selectedRange()
        context = textBeforeCursor(client)
        contextAfter = textAfterCursor(client)
        contextCut = range.location == NSNotFound ? nil : range.location > contextChars
        contextDeleted = deletedSinceInsert
        if let context { textBefore = context }
        if let context, isBlank(context), isBlank(contextAfter ?? "") {
            ScreenReader.messageStarts(in: client.bundleIdentifier())
        }
    }

    /// Whether an app would call this an empty field: editors in web pages
    /// may keep a line break or invisible characters in it.
    private func isBlank(_ text: String) -> Bool {
        text.unicodeScalars.allSatisfy {
            $0.properties.isWhitespace || "\u{FEFF}\u{200B}\u{200C}\u{200D}\u{2060}".unicodeScalars.contains($0)
        }
    }

    /// What the engine is told about the text around the cursor: before it
    /// ("context", nil when unknown), whether that was cut at 200 characters
    /// ("cut"), what follows it ("after"), and how many deleting keys the app
    /// got since our last insert ("deleted").
    private func contextFields() -> [String: Any] {
        [
            "context": context ?? NSNull(), "after": contextAfter ?? NSNull(),
            "cut": contextCut ?? NSNull(), "deleted": contextDeleted,
        ]
    }

    /// Up to contextChars characters before the cursor, "" at the start of a
    /// document, nil when the app does not say.
    private func textBeforeCursor(_ client: IMKTextInput) -> String? {
        let range = client.selectedRange()
        guard range.location != NSNotFound else { return nil }
        if range.location == 0 { return "" }
        let start = max(0, range.location - contextChars)
        let before = NSRange(location: start, length: range.location - start)
        return client.attributedSubstring(from: before)?.string
    }

    /// Up to 10 characters after the cursor, nil when the app does not say:
    /// with it the engine tells words deleted from words the cursor moved
    /// back over.
    private func textAfterCursor(_ client: IMKTextInput) -> String? {
        let range = client.selectedRange()
        guard range.location != NSNotFound else { return nil }
        let start = range.location + range.length
        let length = min(10, max(0, client.length() - start))
        if length == 0 { return "" }
        return client.attributedSubstring(from: NSRange(location: start, length: length))?.string
    }
}
