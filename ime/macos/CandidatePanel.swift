import Cocoa

// MARK: - Color Hex Helpers

private extension NSColor {
    static func fromHex(_ hex: String, alpha: CGFloat = 1.0) -> NSColor? {
        var cleaned = hex.trimmingCharacters(in: .whitespacesAndNewlines)
        if cleaned.hasPrefix("#") { cleaned.removeFirst() }
        if cleaned.count == 3 {
            cleaned = cleaned.map { "\($0)\($0)" }.joined()
        }
        guard cleaned.count == 6 || cleaned.count == 8,
              let value = UInt64(cleaned, radix: 16) else {
            return nil
        }
        if cleaned.count == 8 {
            let r = CGFloat((value >> 24) & 0xFF) / 255.0
            let g = CGFloat((value >> 16) & 0xFF) / 255.0
            let b = CGFloat((value >> 8) & 0xFF) / 255.0
            let a = CGFloat(value & 0xFF) / 255.0
            return NSColor(srgbRed: r, green: g, blue: b, alpha: a * alpha)
        }
        let r = CGFloat((value >> 16) & 0xFF) / 255.0
        let g = CGFloat((value >> 8) & 0xFF) / 255.0
        let b = CGFloat(value & 0xFF) / 255.0
        return NSColor(srgbRed: r, green: g, blue: b, alpha: alpha)
    }

    var srgbHex: String {
        guard let c = usingColorSpace(.sRGB) else { return "#000000" }
        let r = Int(round(min(max(c.redComponent, 0), 1) * 255))
        let g = Int(round(min(max(c.greenComponent, 0), 1) * 255))
        let b = Int(round(min(max(c.blueComponent, 0), 1) * 255))
        return String(format: "#%02X%02X%02X", r, g, b)
    }
}

// MARK: - Custom Theme Configuration & Persistence

/// User-customizable theme stored as human-readable JSON at
/// `~/Library/Application Support/Zhiyin/theme.json`.
struct CustomThemeConfig: Codable, Equatable {
    enum AppearanceMode: String, Codable, CaseIterable {
        case system
        case light
        case dark
    }

    enum SelectionMode: String, Codable, CaseIterable {
        case pill
        case accentBar
    }

    var appearance: AppearanceMode
    var useSystemGlass: Bool
    var selectionStyle: SelectionMode
    var cornerRadius: Double
    var selectionRadius: Double
    var backgroundColor: String
    var backgroundAlpha: Double
    var borderColor: String
    var borderAlpha: Double
    var selectionColor: String
    var selectedTextColor: String
    var textColor: String
    var mutedColor: String

    static let `default` = CustomThemeConfig(
        appearance: .dark,
        useSystemGlass: false,
        selectionStyle: .pill,
        cornerRadius: 8,
        selectionRadius: 5,
        backgroundColor: "#102038",
        backgroundAlpha: 0.94,
        borderColor: "#7EA8CC",
        borderAlpha: 0.28,
        selectionColor: "#286B94",
        selectedTextColor: "#FCFBF7",
        textColor: "#EDF3FA",
        mutedColor: "#8BA8C4"
    )

    init(
        appearance: AppearanceMode,
        useSystemGlass: Bool,
        selectionStyle: SelectionMode,
        cornerRadius: Double,
        selectionRadius: Double,
        backgroundColor: String,
        backgroundAlpha: Double,
        borderColor: String,
        borderAlpha: Double,
        selectionColor: String,
        selectedTextColor: String,
        textColor: String,
        mutedColor: String
    ) {
        self.appearance = appearance
        self.useSystemGlass = useSystemGlass
        self.selectionStyle = selectionStyle
        self.cornerRadius = cornerRadius
        self.selectionRadius = selectionRadius
        self.backgroundColor = backgroundColor
        self.backgroundAlpha = backgroundAlpha
        self.borderColor = borderColor
        self.borderAlpha = borderAlpha
        self.selectionColor = selectionColor
        self.selectedTextColor = selectedTextColor
        self.textColor = textColor
        self.mutedColor = mutedColor
    }

    /// Graceful decoder: allows minimal hand-edited theme.json files with only
    /// a subset of fields specified.
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = Self.default
        appearance = try c.decodeIfPresent(AppearanceMode.self, forKey: .appearance) ?? d.appearance
        useSystemGlass = try c.decodeIfPresent(Bool.self, forKey: .useSystemGlass) ?? d.useSystemGlass
        selectionStyle = try c.decodeIfPresent(SelectionMode.self, forKey: .selectionStyle) ?? d.selectionStyle
        cornerRadius = try c.decodeIfPresent(Double.self, forKey: .cornerRadius) ?? d.cornerRadius
        selectionRadius = try c.decodeIfPresent(Double.self, forKey: .selectionRadius) ?? d.selectionRadius
        backgroundColor = try c.decodeIfPresent(String.self, forKey: .backgroundColor) ?? d.backgroundColor
        backgroundAlpha = try c.decodeIfPresent(Double.self, forKey: .backgroundAlpha) ?? d.backgroundAlpha
        borderColor = try c.decodeIfPresent(String.self, forKey: .borderColor) ?? d.borderColor
        borderAlpha = try c.decodeIfPresent(Double.self, forKey: .borderAlpha) ?? d.borderAlpha
        selectionColor = try c.decodeIfPresent(String.self, forKey: .selectionColor) ?? d.selectionColor
        selectedTextColor = try c.decodeIfPresent(String.self, forKey: .selectedTextColor) ?? d.selectedTextColor
        textColor = try c.decodeIfPresent(String.self, forKey: .textColor) ?? d.textColor
        mutedColor = try c.decodeIfPresent(String.self, forKey: .mutedColor) ?? d.mutedColor
    }

    static func fromPreset(_ theme: PanelTheme) -> CustomThemeConfig {
        switch theme {
        case .system:
            return CustomThemeConfig(
                appearance: .system, useSystemGlass: true, selectionStyle: .pill,
                cornerRadius: 8, selectionRadius: 5,
                backgroundColor: "#F6F6F8", backgroundAlpha: 0.92,
                borderColor: "#808080", borderAlpha: 0.30,
                selectionColor: "#0A64D8", selectedTextColor: "#FFFFFF",
                textColor: "#1D1D1F", mutedColor: "#6E6E73"
            )
        case .minimalLine:
            return CustomThemeConfig(
                appearance: .system, useSystemGlass: true, selectionStyle: .accentBar,
                cornerRadius: 8, selectionRadius: 5,
                backgroundColor: "#F6F6F8", backgroundAlpha: 0.92,
                borderColor: "#808080", borderAlpha: 0.35,
                selectionColor: "#0A64D8", selectedTextColor: "#1D1D1F",
                textColor: "#1D1D1F", mutedColor: "#6E6E73"
            )
        case .zhiyinTeal:
            return .default
        case .warmPaper:
            return CustomThemeConfig(
                appearance: .light, useSystemGlass: false, selectionStyle: .pill,
                cornerRadius: 8, selectionRadius: 5,
                backgroundColor: "#FAF6EE", backgroundAlpha: 0.96,
                borderColor: "#DDD3C0", borderAlpha: 0.92,
                selectionColor: "#C24D3A", selectedTextColor: "#FFFDF8",
                textColor: "#2B241E", mutedColor: "#8C7F6F"
            )
        case .matcha:
            return CustomThemeConfig(
                appearance: .light, useSystemGlass: false, selectionStyle: .pill,
                cornerRadius: 8, selectionRadius: 5,
                backgroundColor: "#F2F7F1", backgroundAlpha: 0.96,
                borderColor: "#CFE0CC", borderAlpha: 0.92,
                selectionColor: "#3B6E4C", selectedTextColor: "#F7FBF6",
                textColor: "#1E2E23", mutedColor: "#6B8070"
            )
        case .midnight:
            return CustomThemeConfig(
                appearance: .dark, useSystemGlass: false, selectionStyle: .pill,
                cornerRadius: 8, selectionRadius: 5,
                backgroundColor: "#16181D", backgroundAlpha: 0.93,
                borderColor: "#FFFFFF", borderAlpha: 0.13,
                selectionColor: "#2B6CF0", selectedTextColor: "#FFFFFF",
                textColor: "#F0F3F8", mutedColor: "#8893A6"
            )
        case .mocha:
            return CustomThemeConfig(
                appearance: .dark, useSystemGlass: false, selectionStyle: .pill,
                cornerRadius: 8, selectionRadius: 5,
                backgroundColor: "#1E1E2E", backgroundAlpha: 0.94,
                borderColor: "#B4BEFE", borderAlpha: 0.20,
                selectionColor: "#CBA6F7", selectedTextColor: "#11111B",
                textColor: "#CDD6F4", mutedColor: "#9399B2"
            )
        case .custom:
            return CustomThemeStore.load()
        }
    }

    func toPalette() -> PanelTheme.Palette {
        let clampedCorner = CGFloat(min(max(cornerRadius, 0), 18))
        let clampedSelRadius = CGFloat(min(max(selectionRadius, 0), min(14, clampedCorner)))
        let bgAlpha = CGFloat(min(max(backgroundAlpha, 0.35), 1.0))
        let bdAlpha = CGFloat(min(max(borderAlpha, 0.0), 1.0))

        let appearanceName: NSAppearance.Name?
        let defaultMaterial: NSVisualEffectView.Material
        switch appearance {
        case .system:
            appearanceName = nil
            defaultMaterial = .menu
        case .light:
            appearanceName = .aqua
            defaultMaterial = useSystemGlass ? .menu : .popover
        case .dark:
            appearanceName = .darkAqua
            defaultMaterial = useSystemGlass ? .menu : .hudWindow
        }

        let bgTint: NSColor? = useSystemGlass
            ? nil
            : (NSColor.fromHex(backgroundColor, alpha: bgAlpha) ?? NSColor.fromHex("#0B2B27", alpha: bgAlpha))
        let border = NSColor.fromHex(borderColor, alpha: bdAlpha)
            ?? NSColor.separatorColor.withAlphaComponent(0.35)
        let accent = NSColor.fromHex(selectionColor) ?? .selectedContentBackgroundColor
        let text = useSystemGlass && appearance == .system
            ? NSColor.labelColor
            : (NSColor.fromHex(textColor) ?? .labelColor)
        let muted = useSystemGlass && appearance == .system
            ? NSColor.secondaryLabelColor
            : (NSColor.fromHex(mutedColor) ?? .secondaryLabelColor)

        let selStyle: PanelTheme.SelectionStyle = selectionStyle == .accentBar ? .accentBar : .pill
        let selFill: NSColor
        let selText: NSColor
        let selShortcut: NSColor
        if selStyle == .accentBar {
            selFill = accent.withAlphaComponent(0.16)
            selText = text
            selShortcut = accent
        } else {
            selFill = accent
            selText = NSColor.fromHex(selectedTextColor) ?? .alternateSelectedControlTextColor
            selShortcut = selText.withAlphaComponent(0.80)
        }

        return PanelTheme.Palette(
            appearanceName: appearanceName,
            material: defaultMaterial,
            backgroundTint: bgTint,
            borderColor: border,
            panelCornerRadius: clampedCorner,
            selectionStyle: selStyle,
            selectionFill: selFill,
            selectionAccent: accent,
            selectionRadius: clampedSelRadius,
            selectedTextColor: selText,
            selectedShortcutColor: selShortcut,
            textColor: text,
            shortcutColor: muted,
            footerColor: muted,
            separatorColor: text.withAlphaComponent(0.12)
        )
    }
}

/// Reads and writes `~/Library/Application Support/Zhiyin/theme.json`, caching
/// the parsed config and auto-reloading whenever the file changes on disk.
enum CustomThemeStore {
    private static var cached: CustomThemeConfig?
    private static var cachedMtime: Date?

    static var directoryPath: String {
        (NSHomeDirectory() as NSString)
            .appendingPathComponent("Library/Application Support/Zhiyin")
    }

    static var filePath: String {
        (directoryPath as NSString).appendingPathComponent("theme.json")
    }

    static func fileMtime() -> Date? {
        try? FileManager.default.attributesOfItem(atPath: filePath)[.modificationDate] as? Date
    }

    /// Returns the active custom theme config, automatically reloading if
    /// `theme.json` was edited externally.
    static func load() -> CustomThemeConfig {
        let mtime = fileMtime()
        if let cached, cachedMtime == mtime {
            return cached
        }
        guard let data = FileManager.default.contents(atPath: filePath),
              let decoded = try? JSONDecoder().decode(CustomThemeConfig.self, from: data) else {
            cached = .default
            cachedMtime = mtime
            return .default
        }
        cached = decoded
        cachedMtime = mtime
        return decoded
    }

    /// Reloads if `theme.json` changed since `lastSeenMtime`, returning the
    /// latest mtime and whether a reload occurred.
    static func checkForExternalChange(since lastSeenMtime: Date?) -> (changed: Bool, mtime: Date?) {
        let mtime = fileMtime()
        if mtime != lastSeenMtime {
            cached = nil
            cachedMtime = nil
            return (true, mtime)
        }
        return (false, mtime)
    }

    @discardableResult
    static func save(_ config: CustomThemeConfig) -> Bool {
        let fm = FileManager.default
        do {
            try fm.createDirectory(
                atPath: directoryPath,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            let data = try encodeJSONData(config)
            let url = URL(fileURLWithPath: filePath)
            try data.write(to: url, options: .atomic)
            cached = config
            cachedMtime = fileMtime()
            return true
        } catch {
            NSLog("知音: failed to save theme.json: \(error)")
            return false
        }
    }

    static func encodeJSONData(_ config: CustomThemeConfig) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return try encoder.encode(config)
    }

    static func encodeJSONString(_ config: CustomThemeConfig) -> String? {
        guard let data = try? encodeJSONData(config) else { return nil }
        return String(data: data, encoding: .utf8)
    }

    static func decodeJSONString(_ text: String) -> CustomThemeConfig? {
        guard let data = text.data(using: .utf8) else { return nil }
        return try? JSONDecoder().decode(CustomThemeConfig.self, from: data)
    }

    static func resetCache() {
        cached = nil
        cachedMtime = nil
    }
}

// MARK: - PanelTheme

/// Visual theme for the macOS candidate and punctuation panel.
enum PanelTheme: String, CaseIterable {
    case system
    case minimalLine
    case zhiyinTeal
    case warmPaper
    case matcha
    case midnight
    case mocha
    case custom

    static let builtInCases: [PanelTheme] = [
        .system, .minimalLine, .zhiyinTeal, .warmPaper, .matcha, .midnight, .mocha,
    ]

    enum SelectionStyle {
        case pill       // full-row rounded highlight (like the README demo animation)
        case accentBar  // subtle row tint + vertical left accent bar
    }

    struct Palette {
        let appearanceName: NSAppearance.Name?
        let material: NSVisualEffectView.Material
        let backgroundTint: NSColor?
        let borderColor: NSColor
        let panelCornerRadius: CGFloat
        let selectionStyle: SelectionStyle
        let selectionFill: NSColor
        let selectionAccent: NSColor
        let selectionRadius: CGFloat
        let selectedTextColor: NSColor
        let selectedShortcutColor: NSColor
        let textColor: NSColor
        let shortcutColor: NSColor
        let footerColor: NSColor
        let separatorColor: NSColor
    }

    var displayName: String {
        switch self {
        case .system: return "系統預設"
        case .minimalLine: return "極簡側標"
        case .zhiyinTeal: return "知音青黛"
        case .warmPaper: return "溫潤宣紙"
        case .matcha: return "抹茶森林"
        case .midnight: return "深夜極簡"
        case .mocha: return "夜幕紫韻"
        case .custom: return "自訂風格"
        }
    }

    var palette: Palette {
        switch self {
        case .system:
            return Palette(
                appearanceName: nil,
                material: .menu,
                backgroundTint: nil,
                borderColor: NSColor.separatorColor.withAlphaComponent(0.35),
                panelCornerRadius: 8,
                selectionStyle: .pill,
                selectionFill: .selectedContentBackgroundColor,
                selectionAccent: .selectedContentBackgroundColor,
                selectionRadius: 5,
                selectedTextColor: .alternateSelectedControlTextColor,
                selectedShortcutColor: NSColor.alternateSelectedControlTextColor.withAlphaComponent(0.82),
                textColor: .labelColor,
                shortcutColor: .secondaryLabelColor,
                footerColor: .secondaryLabelColor,
                separatorColor: NSColor.labelColor.withAlphaComponent(0.12)
            )
        case .minimalLine:
            return Palette(
                appearanceName: nil,
                material: .menu,
                backgroundTint: nil,
                borderColor: NSColor.separatorColor.withAlphaComponent(0.45),
                panelCornerRadius: 8,
                selectionStyle: .accentBar,
                selectionFill: NSColor.controlAccentColor.withAlphaComponent(0.14),
                selectionAccent: .controlAccentColor,
                selectionRadius: 5,
                selectedTextColor: .labelColor,
                selectedShortcutColor: .controlAccentColor,
                textColor: .labelColor,
                shortcutColor: .tertiaryLabelColor,
                footerColor: .secondaryLabelColor,
                separatorColor: NSColor.labelColor.withAlphaComponent(0.10)
            )
        case .zhiyinTeal:
            // True Qingdai (青黛): deep moonlit Song-dynasty indigo inspired by
            // Zhiyin's 高山流水 app icon (moonlit indigo sky + slate-azure ridges).
            return Palette(
                appearanceName: .darkAqua,
                material: .hudWindow,
                backgroundTint: Self.srgb(0x102038, alpha: 0.94),
                borderColor: Self.srgb(0x7EA8CC, alpha: 0.28),
                panelCornerRadius: 8,
                selectionStyle: .pill,
                selectionFill: Self.srgb(0x286B94),
                selectionAccent: Self.srgb(0x286B94),
                selectionRadius: 5,
                selectedTextColor: Self.srgb(0xFCFBF7),
                selectedShortcutColor: Self.srgb(0xFCFBF7, alpha: 0.80),
                textColor: Self.srgb(0xEDF3FA),
                shortcutColor: Self.srgb(0x8BA8C4),
                footerColor: Self.srgb(0x8BA8C4),
                separatorColor: Self.srgb(0x7EA8CC, alpha: 0.18)
            )
        case .warmPaper:
            return Palette(
                appearanceName: .aqua,
                material: .popover,
                backgroundTint: Self.srgb(0xFAF6EE, alpha: 0.96),
                borderColor: Self.srgb(0xDDD3C0, alpha: 0.92),
                panelCornerRadius: 8,
                selectionStyle: .pill,
                selectionFill: Self.srgb(0xC24D3A),
                selectionAccent: Self.srgb(0xC24D3A),
                selectionRadius: 5,
                selectedTextColor: Self.srgb(0xFFFDF8),
                selectedShortcutColor: Self.srgb(0xFFFDF8, alpha: 0.82),
                textColor: Self.srgb(0x2B241E),
                shortcutColor: Self.srgb(0x8C7F6F),
                footerColor: Self.srgb(0x8C7F6F),
                separatorColor: Self.srgb(0x2B241E, alpha: 0.10)
            )
        case .matcha:
            return Palette(
                appearanceName: .aqua,
                material: .popover,
                backgroundTint: Self.srgb(0xF2F7F1, alpha: 0.96),
                borderColor: Self.srgb(0xCFE0CC, alpha: 0.92),
                panelCornerRadius: 8,
                selectionStyle: .pill,
                selectionFill: Self.srgb(0x3B6E4C),
                selectionAccent: Self.srgb(0x3B6E4C),
                selectionRadius: 5,
                selectedTextColor: Self.srgb(0xF7FBF6),
                selectedShortcutColor: Self.srgb(0xF7FBF6, alpha: 0.82),
                textColor: Self.srgb(0x1E2E23),
                shortcutColor: Self.srgb(0x6B8070),
                footerColor: Self.srgb(0x6B8070),
                separatorColor: Self.srgb(0x1E2E23, alpha: 0.10)
            )
        case .midnight:
            return Palette(
                appearanceName: .darkAqua,
                material: .hudWindow,
                backgroundTint: Self.srgb(0x16181D, alpha: 0.93),
                borderColor: Self.srgb(0xFFFFFF, alpha: 0.13),
                panelCornerRadius: 8,
                selectionStyle: .pill,
                selectionFill: Self.srgb(0x2B6CF0),
                selectionAccent: Self.srgb(0x2B6CF0),
                selectionRadius: 5,
                selectedTextColor: Self.srgb(0xFFFFFF),
                selectedShortcutColor: Self.srgb(0xFFFFFF, alpha: 0.82),
                textColor: Self.srgb(0xF0F3F8),
                shortcutColor: Self.srgb(0x8893A6),
                footerColor: Self.srgb(0x8893A6),
                separatorColor: Self.srgb(0xFFFFFF, alpha: 0.10)
            )
        case .mocha:
            return Palette(
                appearanceName: .darkAqua,
                material: .hudWindow,
                backgroundTint: Self.srgb(0x1E1E2E, alpha: 0.94),
                borderColor: Self.srgb(0xB4BEFE, alpha: 0.20),
                panelCornerRadius: 8,
                selectionStyle: .pill,
                selectionFill: Self.srgb(0xCBA6F7),
                selectionAccent: Self.srgb(0xCBA6F7),
                selectionRadius: 5,
                selectedTextColor: Self.srgb(0x11111B),
                selectedShortcutColor: Self.srgb(0x11111B, alpha: 0.72),
                textColor: Self.srgb(0xCDD6F4),
                shortcutColor: Self.srgb(0x9399B2),
                footerColor: Self.srgb(0x9399B2),
                separatorColor: Self.srgb(0xCDD6F4, alpha: 0.12)
            )
        case .custom:
            return CustomThemeStore.load().toPalette()
        }
    }

    var swatchColors: (bg: NSColor, accent: NSColor) {
        switch self {
        case .system:
            return (.windowBackgroundColor, .controlAccentColor)
        case .minimalLine:
            return (.windowBackgroundColor, .controlAccentColor)
        case .zhiyinTeal:
            return (Self.srgb(0x102038), Self.srgb(0x286B94))
        case .warmPaper:
            return (Self.srgb(0xFAF6EE), Self.srgb(0xC24D3A))
        case .matcha:
            return (Self.srgb(0xF2F7F1), Self.srgb(0x3B6E4C))
        case .midnight:
            return (Self.srgb(0x16181D), Self.srgb(0x2B6CF0))
        case .mocha:
            return (Self.srgb(0x1E1E2E), Self.srgb(0xCBA6F7))
        case .custom:
            let c = CustomThemeStore.load()
            return (
                NSColor.fromHex(c.backgroundColor) ?? Self.srgb(0x102038),
                NSColor.fromHex(c.selectionColor) ?? Self.srgb(0x286B94)
            )
        }
    }

    private static func srgb(_ hex: UInt32, alpha: CGFloat = 1.0) -> NSColor {
        let r = CGFloat((hex >> 16) & 0xFF) / 255.0
        let g = CGFloat((hex >> 8) & 0xFF) / 255.0
        let b = CGFloat(hex & 0xFF) / 255.0
        return NSColor(srgbRed: r, green: g, blue: b, alpha: alpha)
    }
}

// MARK: - CandidatePanel

/// A borderless panel under the caret: one page of candidates, one a line,
/// the highlighted row styled as a full-width rounded selection pill (or left
/// accent bar), then the page number or a status. The typed Zhuyin is not
/// repeated: the marked text shows it, and a long one made the panel as wide
/// as itself.
final class CandidatePanel {
    private let panel: NSPanel
    private let effectView = NSVisualEffectView()
    private let chromeView = PanelChromeView()
    private let listView = CandidateListView()
    private var rows: [PunctuationRow] = []
    private var pickMark: ((Int) -> Void)?
    private var customThemeMtime: Date?

    private(set) var theme: PanelTheme = .system
    private(set) var lastPage: [String] = []
    private(set) var lastSelected: Int?
    private(set) var lastFooter: String = ""

    var isVisible: Bool { panel.isVisible }

    init(theme: PanelTheme = .system) {
        panel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 200, height: 40),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered, defer: true)
        panel.level = .popUpMenu
        panel.hasShadow = true
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hidesOnDeactivate = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]

        effectView.blendingMode = .behindWindow
        effectView.state = .active
        effectView.wantsLayer = true
        effectView.layer?.masksToBounds = true

        effectView.addSubview(chromeView)
        effectView.addSubview(listView)
        panel.contentView = effectView

        configureTheme(theme)
    }

    /// Exposed for layout-consistency tests (verifies no autoresizing drift).
    var layoutFramesMatch: Bool {
        let b = effectView.bounds
        return chromeView.frame == b && (listView.isHidden || listView.frame == b)
    }

    func applyTheme(_ newTheme: PanelTheme, force: Bool = false) {
        if !force && newTheme == theme {
            if newTheme == .custom {
                let status = CustomThemeStore.checkForExternalChange(since: customThemeMtime)
                if status.changed {
                    customThemeMtime = status.mtime
                    configureTheme(.custom)
                }
            }
            return
        }
        configureTheme(newTheme)
    }

    private func configureTheme(_ newTheme: PanelTheme) {
        theme = newTheme
        if newTheme == .custom {
            customThemeMtime = CustomThemeStore.fileMtime()
        }
        let p = newTheme.palette
        panel.appearance = p.appearanceName.flatMap { NSAppearance(named: $0) }
        effectView.material = p.material
        effectView.layer?.cornerRadius = p.panelCornerRadius
        chromeView.palette = p
        chromeView.needsDisplay = true
        listView.palette = p
        listView.needsDisplay = true
        for row in rows {
            row.palette = p
            row.needsDisplay = true
        }
    }

    /// - Parameters:
    ///   - page: the candidates of the current page
    ///   - selected: index into `page` to highlight, or nil (for status-only
    ///     or mode-flash badges)
    ///   - footer: e.g. "1/3", or a status such as "載入中…"
    ///   - caret: the caret's rectangle in screen coordinates
    ///   - pick: optional click handler for a candidate row on this page
    func show(
        page: [String],
        selected: Int?,
        footer: String,
        caret: NSRect,
        pick: ((Int) -> Void)? = nil
    ) {
        clearMarks()
        lastPage = page
        lastSelected = selected
        lastFooter = footer

        listView.isHidden = false
        listView.update(page: page, selected: selected, footer: footer, pick: pick)
        let size = listView.requiredSize()

        present(size: size, caret: caret)
        let contentBounds = NSRect(origin: .zero, size: size)
        if chromeView.frame != contentBounds {
            chromeView.frame = contentBounds
            chromeView.needsDisplay = true
        }
        listView.frame = contentBounds
        listView.needsDisplay = true
    }

    func showMarks(_ marks: [Punctuation], selected: Int, caret: NSRect, pick: @escaping (Int) -> Void) {
        listView.isHidden = true
        lastPage = []
        lastSelected = selected
        lastFooter = ""

        let palette = theme.palette
        if rows.map(\.mark) != marks {
            clearMarks()
            rows = marks.enumerated().map { index, mark in
                let row = PunctuationRow(mark: mark, index: index, palette: palette)
                row.target = self
                row.action = #selector(chooseMark(_:))
                effectView.addSubview(row)
                return row
            }
        }
        pickMark = pick
        let padY: CGFloat = 4
        let width = rows.map(\.requiredWidth).max() ?? 116
        let height = PunctuationRow.height
        let totalHeight = CGFloat(rows.count) * height + 2 * padY
        let size = NSSize(width: width, height: totalHeight)
        present(size: size, caret: caret)
        chromeView.frame = NSRect(origin: .zero, size: size)
        chromeView.needsDisplay = true
        for (i, row) in rows.enumerated() {
            row.palette = palette
            row.frame = NSRect(
                x: 0,
                y: padY + CGFloat(rows.count - 1 - i) * height,
                width: width,
                height: height
            )
            row.state = i == selected ? .on : .off
            row.separator = i > 0 && i != selected && i != selected + 1
            row.needsDisplay = true
        }
    }

    @objc private func chooseMark(_ sender: PunctuationRow) {
        pickMark?(sender.tag)
    }

    private func clearMarks() {
        pickMark = nil
        rows.forEach { $0.removeFromSuperview() }
        rows.removeAll()
    }

    private func present(size: NSSize, caret: NSRect) {
        // Below the caret; above it when that would leave the screen.
        let screen = NSScreen.screens.first { $0.frame.intersects(caret) } ?? NSScreen.main
        let bounds = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        var origin = NSPoint(x: caret.minX, y: caret.minY - size.height - 4)
        if origin.y < bounds.minY { origin.y = caret.maxY + 4 }
        origin.x = min(max(origin.x, bounds.minX), bounds.maxX - size.width)
        // Avoid redundant window redraws / re-ordering on every keystroke,
        // which can flash the visual-effect backdrop white.
        let newFrame = NSRect(origin: origin, size: size)
        let sizeChanged = panel.frame.size != newFrame.size
        if panel.frame != newFrame {
            panel.setFrame(newFrame, display: false)
            if sizeChanged {
                panel.invalidateShadow()
            }
        }
        if !panel.isVisible {
            panel.orderFrontRegardless()
        }
    }

    func hide() {
        panel.orderOut(nil)
        clearMarks()
    }
}

// MARK: - Panel Subviews

/// Draws the optional custom background tint and crisp rounded border inside
/// the panel's current effective appearance (handles Light/Dark mode cleanly).
private final class PanelChromeView: NSView {
    var palette: PanelTheme.Palette = PanelTheme.system.palette

    override func draw(_ dirtyRect: NSRect) {
        let radius = palette.panelCornerRadius
        guard let tint = palette.backgroundTint else {
            // Native macOS frosted glass (NSVisualEffectView) already draws a
            // crisp system hairline rim around the rounded panel; drawing a
            // second stroke inside produces a double-border artifact.
            return
        }
        tint.setFill()
        NSBezierPath(roundedRect: bounds, xRadius: radius, yRadius: radius).fill()
        let borderRect = bounds.insetBy(dx: 0.5, dy: 0.5)
        let borderPath = NSBezierPath(
            roundedRect: borderRect,
            xRadius: max(0, radius - 0.5),
            yRadius: max(0, radius - 0.5)
        )
        borderPath.lineWidth = 1.0
        palette.borderColor.setStroke()
        borderPath.stroke()
    }
}

/// Renders one page of Zhuyin candidates with full-width rounded selection
/// pills (matching the README animation) or left accent bars, plus a compact
/// footer or mode-flash badge. Single custom view = zero subview churn and
/// steady, non-blinking highlights.
private final class CandidateListView: NSView {
    private static let padX: CGFloat = 4
    private static let padY: CGFloat = 4
    private static let rowHeight: CGFloat = 23
    private static let rowGap: CGFloat = 1
    private static let footerGap: CGFloat = 2
    private static let footerHeight: CGFloat = 16
    private static let shortcutInset: CGFloat = 6
    private static let shortcutGap: CGFloat = 5
    private static let rightInset: CGFloat = 8
    private static let minWidth: CGFloat = 62

    private static let wordFont = NSFont.systemFont(ofSize: 16, weight: .regular)
    private static let selectedAccentWordFont = NSFont.systemFont(ofSize: 16, weight: .medium)
    private static let shortcutFont = NSFont.monospacedDigitSystemFont(ofSize: 12, weight: .regular)
    private static let footerFont = NSFont.monospacedDigitSystemFont(ofSize: 12, weight: .regular)
    private static let badgeFont = NSFont.systemFont(ofSize: 14, weight: .medium)

    var palette: PanelTheme.Palette = PanelTheme.system.palette
    private var page: [String] = []
    private var selected: Int?
    private var footer: String = ""
    private var pick: ((Int) -> Void)?
    private let shortcutColumnWidth: CGFloat

    override var isFlipped: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override init(frame frameRect: NSRect) {
        let sample = ("⇧4" as NSString).size(withAttributes: [.font: Self.shortcutFont])
        shortcutColumnWidth = ceil(sample.width)
        super.init(frame: frameRect)
    }

    required init?(coder: NSCoder) { fatalError("CandidateListView is created in code") }

    func update(page: [String], selected: Int?, footer: String, pick: ((Int) -> Void)?) {
        self.page = page
        self.selected = selected
        self.footer = footer
        self.pick = pick
    }

    func requiredSize() -> NSSize {
        if page.isEmpty {
            let font = footer.count <= 2 ? Self.badgeFont : Self.footerFont
            let textSize = (footer as NSString).size(withAttributes: [.font: font])
            return NSSize(
                width: max(36, ceil(textSize.width) + 20),
                height: max(28, ceil(textSize.height) + 12)
            )
        }
        let accentExtra: CGFloat = palette.selectionStyle == .accentBar ? 4 : 0
        var maxWordWidth: CGFloat = 0
        let font = palette.selectionStyle == .accentBar ? Self.selectedAccentWordFont : Self.wordFont
        for word in page {
            let w = (word as NSString).size(withAttributes: [.font: font]).width
            if w > maxWordWidth { maxWordWidth = w }
        }
        let rowContentWidth = Self.shortcutInset + accentExtra + shortcutColumnWidth
            + Self.shortcutGap + ceil(maxWordWidth) + Self.rightInset
        var width = max(Self.minWidth, rowContentWidth + 2 * Self.padX)
        if !footer.isEmpty {
            let footerW = ceil((footer as NSString).size(withAttributes: [.font: Self.footerFont]).width)
            width = max(width, footerW + 2 * (Self.padX + Self.shortcutInset))
        }
        var height = 2 * Self.padY + CGFloat(page.count) * Self.rowHeight
            + CGFloat(max(0, page.count - 1)) * Self.rowGap
        if !footer.isEmpty {
            height += Self.footerGap + Self.footerHeight
        }
        return NSSize(width: width, height: height)
    }

    override func draw(_ dirtyRect: NSRect) {
        if page.isEmpty {
            guard !footer.isEmpty else { return }
            let font = footer.count <= 2 ? Self.badgeFont : Self.footerFont
            let color = footer.count <= 2 ? palette.textColor : palette.footerColor
            let attrs: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: color]
            let s = footer as NSString
            let sz = s.size(withAttributes: attrs)
            let pt = NSPoint(
                x: floor((bounds.width - sz.width) / 2),
                y: floor((bounds.height - sz.height) / 2)
            )
            s.draw(at: pt, withAttributes: attrs)
            return
        }

        let rowWidth = bounds.width - 2 * Self.padX
        let accentExtra: CGFloat = palette.selectionStyle == .accentBar ? 4 : 0
        var y = Self.padY
        for (i, word) in page.enumerated() {
            let rowRect = NSRect(x: Self.padX, y: y, width: rowWidth, height: Self.rowHeight)
            let isSelected = (i == selected)
            if isSelected {
                let pillPath = NSBezierPath(
                    roundedRect: rowRect,
                    xRadius: palette.selectionRadius,
                    yRadius: palette.selectionRadius
                )
                palette.selectionFill.setFill()
                pillPath.fill()
                if palette.selectionStyle == .accentBar {
                    let barRect = NSRect(
                        x: rowRect.minX + 2,
                        y: rowRect.minY + 4,
                        width: 3,
                        height: rowRect.height - 8
                    )
                    palette.selectionAccent.setFill()
                    NSBezierPath(roundedRect: barRect, xRadius: 1.5, yRadius: 1.5).fill()
                }
            }

            let shortcutStr = "⇧\(i + 1)" as NSString
            let shortcutAttrs: [NSAttributedString.Key: Any] = [
                .font: Self.shortcutFont,
                .foregroundColor: isSelected ? palette.selectedShortcutColor : palette.shortcutColor,
            ]
            let shortcutSize = shortcutStr.size(withAttributes: shortcutAttrs)
            let shortcutX = rowRect.minX + Self.shortcutInset + accentExtra
            let shortcutY = rowRect.minY + floor((rowRect.height - shortcutSize.height) / 2) + 0.5
            shortcutStr.draw(at: NSPoint(x: shortcutX, y: shortcutY), withAttributes: shortcutAttrs)

            let wordFont = (isSelected && palette.selectionStyle == .accentBar)
                ? Self.selectedAccentWordFont
                : Self.wordFont
            let wordAttrs: [NSAttributedString.Key: Any] = [
                .font: wordFont,
                .foregroundColor: isSelected ? palette.selectedTextColor : palette.textColor,
            ]
            let wordStr = word as NSString
            let wordSize = wordStr.size(withAttributes: wordAttrs)
            let wordX = shortcutX + shortcutColumnWidth + Self.shortcutGap
            let wordY = rowRect.minY + floor((rowRect.height - wordSize.height) / 2)
            wordStr.draw(at: NSPoint(x: wordX, y: wordY), withAttributes: wordAttrs)

            y += Self.rowHeight + Self.rowGap
        }

        if !footer.isEmpty {
            let footerY = y - Self.rowGap + Self.footerGap
            let footerAttrs: [NSAttributedString.Key: Any] = [
                .font: Self.footerFont,
                .foregroundColor: palette.footerColor,
            ]
            let footerStr = footer as NSString
            let footerSize = footerStr.size(withAttributes: footerAttrs)
            let pt = NSPoint(
                x: Self.padX + Self.shortcutInset + accentExtra,
                y: footerY + floor((Self.footerHeight - footerSize.height) / 2)
            )
            footerStr.draw(at: pt, withAttributes: footerAttrs)
        }
    }

    override func mouseDown(with event: NSEvent) {
        guard let pick, !page.isEmpty else { return }
        let pt = convert(event.locationInWindow, from: nil)
        let relY = pt.y - Self.padY
        guard relY >= 0 else { return }
        let stride = Self.rowHeight + Self.rowGap
        let index = Int(relY / stride)
        let offsetInRow = relY - CGFloat(index) * stride
        if index >= 0 && index < page.count && offsetInRow <= Self.rowHeight {
            pick(index)
        }
    }
}

/// A non-activating button keeps keyboard focus in the document.
private final class PunctuationRow: NSButton {
    static let height: CGFloat = 28
    private static let nameFont = NSFont.systemFont(ofSize: 12)
    let mark: Punctuation
    let requiredWidth: CGFloat
    var palette: PanelTheme.Palette
    var separator = false

    init(mark: Punctuation, index: Int, palette: PanelTheme.Palette) {
        self.mark = mark
        self.palette = palette
        let labelWidth = (mark.name as NSString).size(withAttributes: [.font: Self.nameFont]).width
        requiredWidth = max(116, 44 + ceil(labelWidth) + 12)
        super.init(frame: .zero)
        tag = index
        isBordered = false
        refusesFirstResponder = true
        setAccessibilityLabel("\(index + 1) \(mark.name)")
    }

    required init?(coder: NSCoder) { fatalError("Punctuation rows are created in code") }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func draw(_ dirtyRect: NSRect) {
        let active = state == .on || isHighlighted
        let pillRect = bounds.insetBy(dx: 5, dy: 2)
        if active {
            palette.selectionFill.setFill()
            NSBezierPath(
                roundedRect: pillRect,
                xRadius: palette.selectionRadius,
                yRadius: palette.selectionRadius
            ).fill()
            if palette.selectionStyle == .accentBar {
                let barRect = NSRect(
                    x: pillRect.minX + 2,
                    y: pillRect.minY + 4,
                    width: 3,
                    height: pillRect.height - 8
                )
                palette.selectionAccent.setFill()
                NSBezierPath(roundedRect: barRect, xRadius: 1.5, yRadius: 1.5).fill()
            }
        } else if separator {
            palette.separatorColor.setFill()
            NSRect(x: 9, y: isFlipped ? 0 : bounds.maxY - 0.5, width: bounds.width - 18, height: 0.5).fill()
        }
        func drawText(_ string: String, x: CGFloat, font: NSFont, color: NSColor) {
            let attrs: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: color]
            let s = string as NSString
            let y = floor((bounds.height - s.size(withAttributes: attrs).height) / 2)
            s.draw(at: NSPoint(x: x, y: y), withAttributes: attrs)
        }
        let accentExtra: CGFloat = palette.selectionStyle == .accentBar ? 3 : 0
        let numColor = active ? palette.selectedShortcutColor : palette.shortcutColor
        let markColor = active ? palette.selectedTextColor : palette.textColor
        let nameColor = active ? palette.selectedShortcutColor : palette.shortcutColor
        if tag < 9 {  // the number keys pick no further
            drawText(
                String(tag + 1),
                x: 9 + accentExtra,
                font: .monospacedDigitSystemFont(ofSize: 9, weight: .regular),
                color: numColor
            )
        }
        // Leave a gap before the description even for a two-character ellipsis.
        drawText(
            mark.text,
            x: 18 + accentExtra,
            font: .systemFont(ofSize: mark.text.count > 1 ? 12 : 16),
            color: markColor
        )
        drawText(mark.name, x: 46 + accentExtra, font: Self.nameFont, color: nameColor)
    }
}

// MARK: - Settings Windows

/// A floating window of the input method. It takes keys without activating
/// this background app, which has no menu bar: the editing shortcuts of its
/// text fields, elsewhere menu items, are its own.
private final class SettingsPanel: NSPanel {
    private static let editing: [String: Selector] = [
        "x": #selector(NSText.cut(_:)), "c": #selector(NSText.copy(_:)), "v": #selector(NSText.paste(_:)),
        "a": #selector(NSText.selectAll(_:)),
    ]

    init(title: String, size: NSSize) {
        super.init(
            contentRect: NSRect(origin: .zero, size: size),
            styleMask: [.titled, .closable, .utilityWindow, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        self.title = title
        level = .floating
        hidesOnDeactivate = false
        isFloatingPanel = true
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        isReleasedWhenClosed = false
        center()
    }

    func present() {
        orderFrontRegardless()
        makeKey()
    }

    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        if super.performKeyEquivalent(with: event) { return true }
        guard event.modifierFlags.intersection(KeyStroke.modifierMask) == .command,
              let action = Self.editing[event.charactersIgnoringModifiers ?? ""] else { return false }
        return firstResponder?.tryToPerform(action, with: nil) ?? false
    }
}

private func sectionTitle(_ text: String) -> NSTextField {
    let label = NSTextField(labelWithString: text)
    label.font = .systemFont(ofSize: 12, weight: .semibold)
    label.textColor = .secondaryLabelColor
    return label
}

private func hintLabel(_ text: String = "") -> NSTextField {
    let label = NSTextField(wrappingLabelWithString: text)
    label.font = .systemFont(ofSize: 11)
    label.textColor = .secondaryLabelColor
    return label
}

private func smallButton(_ title: String, target: AnyObject?, action: Selector) -> NSButton {
    let button = NSButton(title: title, target: target, action: action)
    button.controlSize = .small
    button.font = .systemFont(ofSize: NSFont.systemFontSize(for: .small))
    button.sizeToFit()
    return button
}

// MARK: - Unified Settings Window

/// Single floating Settings window combining all four configuration panels
/// (preferences & shortcuts, user lexicon, domain packs, and theme picker)
/// behind a top segmented tab bar. Keeps the Input Method menu compact and
/// avoids macOS TextInputMenuAgent menu-view desync from long dynamic menus.
final class ZhiyinSettingsWindowController: NSWindowController, NSWindowDelegate {
    enum Tab: Int, CaseIterable {
        case preferences = 0
        case userWords
        case domainPacks
        case theme

        var title: String {
            switch self {
            case .preferences: return "偏好與快捷鍵"
            case .userWords: return "自訂詞庫"
            case .domainPacks: return "領域詞包"
            case .theme: return "候選風格"
            }
        }
    }

    private(set) var activeTab: Tab = .preferences
    let preferences: PreferencesWindowController
    let userWords: UserWordsWindowController
    let domainPacks: DomainPacksWindowController
    let theme: CustomThemeWindowController

    private let currentThemeProvider: () -> PanelTheme
    private let tabControl = NSSegmentedControl(
        labels: Tab.allCases.map(\.title), trackingMode: .selectOne, target: nil, action: nil
    )
    private let paneContainer = NSView()
    private var hasPresented = false

    private static let width: CGFloat = 460
    private static let headerHeight: CGFloat = 46

    init(
        initialTheme: @escaping () -> PanelTheme,
        initialThemeConfig: CustomThemeConfig,
        onSelectTheme: @escaping (PanelTheme) -> Void
    ) {
        self.currentThemeProvider = initialTheme
        self.preferences = PreferencesWindowController()
        self.userWords = UserWordsWindowController()
        self.domainPacks = DomainPacksWindowController()
        self.theme = CustomThemeWindowController(
            initialTheme: initialTheme(),
            initialConfig: initialThemeConfig,
            onSelectTheme: onSelectTheme
        )

        let initialSize = NSSize(width: Self.width, height: Self.headerHeight + PreferencesWindowController.preferredSize.height)
        let win = SettingsPanel(title: "知音設定", size: initialSize)
        super.init(window: win)
        win.delegate = self

        // Detach each pane from its standalone window before embedding.
        for pane in [preferences.paneView, userWords.paneView, domainPacks.paneView, theme.paneView] {
            pane.removeFromSuperview()
        }
        preferences.window?.contentView = nil
        userWords.window?.contentView = nil
        domainPacks.window?.contentView = nil
        theme.window?.contentView = nil

        buildUI(in: win)
        applyTab(.preferences, focusField: false)
    }

    required init?(coder: NSCoder) { fatalError("ZhiyinSettingsWindowController is created in code") }

    func showSettings(tab: Tab? = nil) {
        let target = tab ?? activeTab
        selectTab(target)
        if !hasPresented {
            window?.center()
            clampToVisibleScreen()
            hasPresented = true
        }
        (window as? SettingsPanel)?.present()
        if target == .userWords {
            userWords.focusPrimaryField()
        }
    }

    func selectTab(_ tab: Tab) {
        if activeTab == .preferences, tab != .preferences {
            preferences.stopRecording()
        }
        if activeTab == .theme, tab != .theme {
            theme.closeColorPicker()
        }
        applyTab(tab, focusField: window?.isVisible == true)
    }

    private func applyTab(_ tab: Tab, focusField: Bool) {
        activeTab = tab
        tabControl.selectedSegment = tab.rawValue

        let pane: NSView
        let paneSize: NSSize
        switch tab {
        case .preferences:
            pane = preferences.paneView
            paneSize = PreferencesWindowController.preferredSize
            preferences.prepareForDisplay()
        case .userWords:
            pane = userWords.paneView
            paneSize = UserWordsWindowController.preferredSize
            userWords.prepareForDisplay()
        case .domainPacks:
            pane = domainPacks.paneView
            paneSize = DomainPacksWindowController.preferredSize
            domainPacks.prepareForDisplay()
        case .theme:
            pane = theme.paneView
            paneSize = CustomThemeWindowController.preferredSize
            theme.prepareForDisplay(currentTheme: currentThemeProvider())
        }

        resizeContent(to: NSSize(width: Self.width, height: Self.headerHeight + paneSize.height))
        paneContainer.subviews.forEach { $0.removeFromSuperview() }
        let xOffset = floor((Self.width - paneSize.width) / 2)
        pane.frame = NSRect(x: xOffset, y: 0, width: paneSize.width, height: paneSize.height)
        paneContainer.addSubview(pane)

        if focusField, tab == .userWords {
            userWords.focusPrimaryField()
        }
    }

    private func buildUI(in win: NSWindow) {
        let contentSize = win.contentLayoutRect.size
        let root = FlippedView(frame: NSRect(origin: .zero, size: contentSize))
        root.autoresizingMask = [.width, .height]
        win.contentView = root

        tabControl.target = self
        tabControl.action = #selector(tabChosen(_:))
        tabControl.segmentDistribution = .fillEqually
        tabControl.frame = NSRect(x: 16, y: 10, width: Self.width - 32, height: 26)
        root.addSubview(tabControl)

        let divider = NSView(frame: NSRect(x: 0, y: Self.headerHeight - 1, width: Self.width, height: 1))
        divider.wantsLayer = true
        divider.layer?.backgroundColor = NSColor.separatorColor.withAlphaComponent(0.35).cgColor
        root.addSubview(divider)

        paneContainer.frame = NSRect(
            x: 0, y: Self.headerHeight, width: Self.width, height: max(0, contentSize.height - Self.headerHeight)
        )
        root.addSubview(paneContainer)
    }

    private func resizeContent(to contentSize: NSSize) {
        guard let win = window else { return }
        let oldFrame = win.frame
        let newFrameRect = win.frameRect(forContentRect: NSRect(origin: .zero, size: contentSize))
        let newOrigin = NSPoint(x: oldFrame.origin.x, y: oldFrame.maxY - newFrameRect.height)
        win.setFrame(NSRect(origin: newOrigin, size: newFrameRect.size), display: true)
        win.contentView?.frame = NSRect(origin: .zero, size: contentSize)
        paneContainer.frame = NSRect(
            x: 0, y: Self.headerHeight, width: contentSize.width, height: max(0, contentSize.height - Self.headerHeight)
        )
        if hasPresented {
            clampToVisibleScreen()
        }
    }

    private func clampToVisibleScreen() {
        guard let win = window, let visible = (win.screen ?? NSScreen.main)?.visibleFrame else { return }
        var frame = win.frame
        if frame.maxY > visible.maxY { frame.origin.y = visible.maxY - frame.height }
        if frame.minY < visible.minY { frame.origin.y = visible.minY }
        if frame.maxX > visible.maxX { frame.origin.x = visible.maxX - frame.width }
        if frame.minX < visible.minX { frame.origin.x = visible.minX }
        if frame != win.frame { win.setFrame(frame, display: true) }
    }

    @objc private func tabChosen(_ sender: NSSegmentedControl) {
        selectTab(Tab(rawValue: sender.selectedSegment) ?? .preferences)
    }

    func windowWillReturnFieldEditor(_ sender: NSWindow, to client: Any?) -> Any? {
        userWords.windowWillReturnFieldEditor(sender, to: client)
    }

    func windowWillClose(_ notification: Notification) {
        preferences.stopRecording()
        theme.closeColorPicker()
    }
}

// MARK: - Preferences Window

/// Floating window for what the composition shows and for the shortcuts. A
/// click on a shortcut records the next key pressed in its place.
final class PreferencesWindowController: NSWindowController {
    /// One of an action's places for a shortcut.
    struct Place: Hashable {
        let action: KeyAction
        let index: Int
    }

    /// A key no shortcut can take (see KeyStroke.refusal), and what it does.
    struct FixedKey {
        let key: String
        let effect: String
        var listsMarks = false  // followed by `punctuationKeys` and their marks
        var note = ""
    }

    static let fixedKeys = [
        FixedKey(key: "Enter", effect: "送出候選字"),
        FixedKey(key: "⇧1 到 ⇧4", effect: "組字時選這一頁的第 1 到 4 個候選字"),
        FixedKey(key: "Backspace", effect: "刪除游標前的一個注音"),
        // An English word of its own is not composing, so the shortcuts do not apply: Tab is its own.
        FixedKey(key: "⇧ + 字母", effect: "開始打英文字（Rust、DMA、Qwen3），Tab／⇧Tab 切換原樣、全小寫、全大寫；組字時照原樣加進組字"),
        FixedKey(key: "標點鍵", effect: "先送出組字，再打出標點：", listsMarks: true,
                 note: "輸入法選單的「標點符號選字」關閉時，( ) 打出半形"),
        FixedKey(key: "Caps Lock", effect: "開著時按鍵直接交給 app，不打注音，快捷鍵也不作用"),
    ]
    /// The keys of Punctuation.primary as listed, a line each.
    static let punctuationKeys = [["<", ">", "?", "!", ":", "\"", "\\"], ["[", "]", "{", "}", "(", ")"]]

    private(set) var recording: Place?
    private(set) var statusText = ""

    private let displayControl = NSSegmentedControl(
        labels: CompositionDisplay.allCases.map(\.displayName), trackingMode: .selectOne, target: nil, action: nil)
    private let panelOnArrowButton = NSButton(
        checkboxWithTitle: "按 ↑／↓ 才顯示選字視窗（選「首選候選字」時生效）",
        target: nil, action: nil)
    private var recorders: [Place: KeyRecorderButton] = [:]
    private let statusLabel = hintLabel()

    static let preferredSize = NSSize(width: 460, height: 728)
    private static let size = preferredSize
    private static let margin: CGFloat = 18
    let paneView: NSView = FlippedView(frame: NSRect(origin: .zero, size: preferredSize))
    private var hostWindow: NSWindow? { paneView.window ?? window }

    init() {
        let win = SettingsPanel(title: "知音 — 偏好與快捷鍵", size: Self.size)
        super.init(window: win)
        buildUI(in: win)
        showCurrent()
    }

    required init?(coder: NSCoder) { fatalError("PreferencesWindowController is created in code") }

    func prepareForDisplay() {
        stopRecording()
        setStatus("")
    }

    func showPreferences() {
        prepareForDisplay()
        (window as? SettingsPanel)?.present()
    }

    // MARK: Changes

    func setDisplay(_ display: CompositionDisplay) {
        UserDefaults.standard.set(display.rawValue, forKey: Settings.compositionDisplayKey)
        showCurrent()
    }

    func setPanelOnArrowOnly(_ enabled: Bool) {
        UserDefaults.standard.set(enabled, forKey: Settings.panelOnArrowOnlyKey)
        showCurrent()
    }

    func swapArrows() {
        change { $0.swapArrows() }
        setStatus("已交換 ←／→ 與 ⌥←／⌥→，再按一次換回來。")
    }

    func resetAll() {
        KeyBindings.current = .standard
        stopRecording()
        setStatus("快捷鍵已全部恢復預設。")
    }

    func reset(_ action: KeyAction) {
        change { $0.reset(action) }
        setStatus("「\(action.displayName)」已恢復預設。")
    }

    func startRecording(_ place: Place) {
        recording = place
        showCurrent()
        hostWindow?.makeFirstResponder(recorders[place])
        setStatus("請按下「\(place.action.displayName)」的新按鍵；再點一次取消。")
    }

    /// Gives the place being recorded its new shortcut.
    func record(_ stroke: KeyStroke) {
        guard let place = recording else { return }
        if let refusal = stroke.refusal {
            setStatus(refusal)
            return
        }
        var previous: KeyAction?
        change { previous = $0.assign(stroke, to: place.action, at: place.index) }
        let moved = previous.map { "（原本是「\($0.displayName)」）" } ?? ""
        setStatus("「\(place.action.displayName)」改為 \(stroke.label)\(moved)。")
    }

    func stopRecording() {
        recording = nil
        hostWindow?.makeFirstResponder(nil)
        showCurrent()
    }

    private func change(_ edit: (inout KeyBindings) -> Void) {
        var bindings = KeyBindings.current
        edit(&bindings)
        KeyBindings.current = bindings
        stopRecording()
    }

    private func setStatus(_ text: String) {
        statusText = text
        statusLabel.stringValue = text
    }

    /// Brings the controls up to date with the settings.
    private func showCurrent() {
        let bindings = KeyBindings.current
        displayControl.selectedSegment = CompositionDisplay.allCases.firstIndex(of: Settings.compositionDisplay) ?? 0
        panelOnArrowButton.state = Settings.panelOnArrowOnly ? .on : .off
        panelOnArrowButton.isEnabled = Settings.compositionDisplay == .candidate
        for (place, recorder) in recorders {
            let strokes = bindings.strokes[place.action] ?? []
            recorder.title = place == recording ? "按下新按鍵…"
                : strokes.indices.contains(place.index) ? strokes[place.index].label : "未設定"
        }
    }

    // MARK: Actions

    @objc private func displayChosen(_ sender: NSSegmentedControl) {
        setDisplay(CompositionDisplay.allCases[sender.selectedSegment])
    }

    @objc private func panelOnArrowToggled(_ sender: NSButton) {
        setPanelOnArrowOnly(sender.state == .on)
    }

    @objc private func swapClicked(_ sender: Any?) { swapArrows() }

    @objc private func resetAllClicked(_ sender: Any?) { resetAll() }

    @objc private func resetClicked(_ sender: NSButton) { reset(KeyAction.allCases[sender.tag]) }

    @objc private func recorderClicked(_ sender: KeyRecorderButton) {
        if recording == sender.place {
            stopRecording()
            setStatus("")
        } else {
            startRecording(sender.place)
        }
    }

    // MARK: Layout

    private func buildUI(in win: NSWindow) {
        let root = paneView
        root.frame = NSRect(origin: .zero, size: Self.size)
        win.contentView = root
        let width = Self.size.width - 2 * Self.margin
        var y: CGFloat = 14
        func add(_ view: NSView, height: CGFloat, gap: CGFloat) {
            view.frame = NSRect(x: Self.margin, y: y, width: width, height: height)
            root.addSubview(view)
            y += height + gap
        }

        add(sectionTitle("組字時在輸入框裡顯示"), height: 16, gap: 6)
        displayControl.target = self
        displayControl.action = #selector(displayChosen(_:))
        displayControl.segmentDistribution = .fillEqually
        add(displayControl, height: 24, gap: 6)
        panelOnArrowButton.target = self
        panelOnArrowButton.action = #selector(panelOnArrowToggled(_:))
        panelOnArrowButton.font = .systemFont(ofSize: 12)
        add(panelOnArrowButton, height: 20, gap: 6)
        add(hintLabel("選「首選候選字」時，移動組字游標會暫時改回注音，繼續打字就恢復。"), height: 16, gap: 16)

        add(sectionTitle("快捷鍵"), height: 16, gap: 4)
        add(hintLabel("點一下按鍵，再按下想用的新按鍵。"), height: 16, gap: 6)
        let swapButton = smallButton("交換 ←／→ 與 ⌥←／⌥→", target: self, action: #selector(swapClicked(_:)))
        add(swapButton, height: swapButton.frame.height, gap: 8)
        swapButton.sizeToFit()  // not as wide as the window

        let rowHeight: CGFloat = 30
        let card = SettingsGroupCard(frame: .zero)
        add(card, height: CGFloat(KeyAction.allCases.count) * rowHeight + 8, gap: 12)
        for (row, action) in KeyAction.allCases.enumerated() {
            addRow(action, to: card, y: 4 + CGFloat(row) * rowHeight, height: rowHeight)
        }

        let resetAllButton = smallButton("全部恢復預設", target: self, action: #selector(resetAllClicked(_:)))
        resetAllButton.frame.origin = NSPoint(x: Self.size.width - Self.margin - resetAllButton.frame.width, y: y)
        root.addSubview(resetAllButton)
        statusLabel.frame = NSRect(
            x: Self.margin, y: y, width: resetAllButton.frame.minX - Self.margin - 8, height: 30)
        root.addSubview(statusLabel)
        y += 30 + 10

        add(sectionTitle("固定的按鍵"), height: 16, gap: 4)
        let fixedCard = SettingsGroupCard(frame: NSRect(x: 0, y: 0, width: width, height: 0))
        add(fixedCard, height: addFixedKeys(to: fixedCard), gap: 0)
    }

    /// Lists the fixed keys in `card`, a row each: the key, then what it does.
    /// Returns the height they take.
    private func addFixedKeys(to card: NSView) -> CGFloat {
        let keyWidth: CGFloat = 72
        let textX = 12 + keyWidth + 8
        let textWidth = card.frame.width - textX - 12
        let columns = Self.punctuationKeys.map(\.count).max() ?? 1
        let markWidth = floor(textWidth / CGFloat(columns))
        var y: CGFloat = 8

        func place(_ label: NSTextField, x: CGFloat, width: CGFloat) -> CGFloat {
            let size = label.cell?.cellSize(forBounds: NSRect(x: 0, y: 0, width: width, height: .greatestFiniteMagnitude))
            let height = ceil(size?.height ?? 16)
            label.frame = NSRect(x: x, y: y, width: width, height: height)
            card.addSubview(label)
            return height
        }
        func text(_ string: String) -> NSTextField {
            let label = NSTextField(wrappingLabelWithString: string)
            label.font = .systemFont(ofSize: 12)
            label.textColor = .secondaryLabelColor
            return label
        }

        for fixed in Self.fixedKeys {
            let key = NSTextField(labelWithString: fixed.key)
            key.font = .systemFont(ofSize: 12, weight: .medium)
            let keyHeight = place(key, x: 12, width: keyWidth)
            let top = y
            y += place(text(fixed.effect), x: textX, width: textWidth)
            if fixed.listsMarks {
                y += 2
                for line in Self.punctuationKeys {
                    var height: CGFloat = 0
                    for (column, mark) in line.enumerated() {
                        height = max(height, place(markLabel(mark), x: textX + CGFloat(column) * markWidth, width: markWidth))
                    }
                    y += height
                }
                y += 2
            }
            if !fixed.note.isEmpty {
                y += place(text(fixed.note), x: textX, width: textWidth)
            }
            y = max(y, top + keyHeight) + 6
        }
        return y
    }

    /// A punctuation key and the mark it types: `<` → ，.
    private func markLabel(_ key: String) -> NSTextField {
        let shown = NSMutableAttributedString(string: key, attributes: [
            .font: NSFont.monospacedSystemFont(ofSize: 12, weight: .medium), .foregroundColor: NSColor.labelColor,
        ])
        shown.append(NSAttributedString(string: " → ", attributes: [
            .font: NSFont.systemFont(ofSize: 10), .foregroundColor: NSColor.tertiaryLabelColor,
        ]))
        shown.append(NSAttributedString(string: Punctuation.primary[key] ?? key, attributes: [
            .font: NSFont.systemFont(ofSize: 13), .foregroundColor: NSColor.labelColor,
        ]))
        let label = NSTextField(labelWithAttributedString: shown)
        label.setAccessibilityLabel("\(key) 打出 \(Punctuation.primary[key] ?? key)")
        return label
    }

    /// The action's name, a recorder for each of its places and a reset button.
    private func addRow(_ action: KeyAction, to card: NSView, y: CGFloat, height: CGFloat) {
        let name = NSTextField(labelWithString: action.displayName)
        name.font = .systemFont(ofSize: 13)
        name.frame = NSRect(x: 12, y: y + 6, width: 130, height: 18)
        card.addSubview(name)

        for index in action.defaultStrokes.indices {
            let place = Place(action: action, index: index)
            let recorder = KeyRecorderButton(place: place, target: self, action: #selector(recorderClicked(_:)))
            recorder.onKey = { [weak self] event in
                guard let self, self.recording == place else { return false }
                self.record(KeyStroke(event))
                return true
            }
            recorder.frame = NSRect(x: 146 + CGFloat(index) * 106, y: y + 4, width: 102, height: 22)
            card.addSubview(recorder)
            recorders[place] = recorder
        }

        let reset = smallButton("預設", target: self, action: #selector(resetClicked(_:)))
        reset.tag = KeyAction.allCases.firstIndex(of: action) ?? 0
        reset.setAccessibilityLabel("\(action.displayName)恢復預設")
        reset.frame.origin = NSPoint(x: card.frame.width - reset.frame.width - 10, y: y + 5)
        card.addSubview(reset)
    }
}

/// Shows a shortcut. While it is recorded it is the first responder, and every
/// key goes to `onKey`, before the window or an input method sees it.
private final class KeyRecorderButton: NSButton {
    let place: PreferencesWindowController.Place
    var onKey: ((NSEvent) -> Bool)?

    init(place: PreferencesWindowController.Place, target: AnyObject, action: Selector) {
        self.place = place
        super.init(frame: .zero)
        self.target = target
        self.action = action
        bezelStyle = .rounded
        controlSize = .small
        font = .systemFont(ofSize: NSFont.systemFontSize(for: .small))
    }

    required init?(coder: NSCoder) { fatalError("Key recorders are created in code") }

    override var acceptsFirstResponder: Bool { true }

    override func keyDown(with event: NSEvent) {
        if onKey?(event) != true { super.keyDown(with: event) }
    }

    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        // The window offers these to every view; only the one recording takes them.
        onKey?(event) == true || super.performKeyEquivalent(with: event)
    }
}

// MARK: - User Words Window

/// The user's words, as the daemon's `list_user_words` lists them (ime/server.py).
struct UserWordList: Equatable {
    struct Entry: Equatable {
        let word: String
        let detail: String  // its readings, or how often it was used
    }

    var custom: [Entry] = []
    var blocked: [Entry] = []
    var learned: [Entry] = []
    var learnedTotal = 0

    init() {}

    init(_ reply: [String: Any]) {
        custom = (reply["custom"] as? [[String: Any]] ?? []).map { entry in
            let readings = entry["readings"] as? [String] ?? []
            return Entry(word: entry["word"] as? String ?? "", detail: readings.joined(separator: "／"))
        }
        blocked = (reply["blocked"] as? [String] ?? []).map { Entry(word: $0, detail: "") }
        learned = (reply["learned"] as? [[String: Any]] ?? []).map { entry in
            let picks = entry["picks"] as? Int ?? 0
            let used = "用過 \(entry["count"] as? Int ?? 0) 次"
            return Entry(word: entry["word"] as? String ?? "", detail: picks > 0 ? "\(used)，改選 \(picks) 次" : used)
        }
        learnedTotal = reply["learned_total"] as? Int ?? learned.count
    }
}

/// Floating window for the words the user adds, those never to be offered, and
/// those learned from use. The daemon keeps them and applies a change at
/// once; this window only asks.
final class UserWordsWindowController: NSWindowController, NSWindowDelegate, NSTableViewDataSource,
    NSTableViewDelegate, NSSearchFieldDelegate {
    enum Tab: Int, CaseIterable {
        case custom, blocked, learned

        var title: String {
            switch self {
            case .custom: return "自訂詞"
            case .blocked: return "忽略詞"
            case .learned: return "已學詞"
            }
        }
        /// What the button of a row does.
        var removal: (title: String, op: String) {
            switch self {
            case .custom: return ("刪除", "remove_custom_word")
            case .blocked: return ("解除忽略", "unblock_word")
            case .learned: return ("刪除", "forget_word")
            }
        }
        func done(_ word: String) -> String {
            switch self {
            case .custom: return "已刪除自訂詞「\(word)」。"
            case .blocked: return "「\(word)」會再出現在候選字裡。"
            case .learned: return "已忘記「\(word)」的使用紀錄。"
            }
        }
    }

    private(set) var words = UserWordList()
    private(set) var statusText = ""
    private(set) var tab: Tab = .custom
    var entries: [UserWordList.Entry] {
        switch tab {
        case .custom: return words.custom
        case .blocked: return words.blocked
        case .learned: return words.learned
        }
    }

    // Two clients of the engine: the client skips a request once the same one
    // has made a newer, which may happen to a list but never to a change.
    private let listClient = EngineClient.shared.allocateClientId()
    private let changeClient = EngineClient.shared.allocateClientId()
    private var changing = false {
        didSet { [addButton, blockButton].forEach { $0.isEnabled = !changing } }
    }

    let wordField = NSTextField()
    let readingField = NSTextField()
    let searchField = NSSearchField()
    private let readingEditor = ZhuyinFieldEditor()
    private lazy var addButton = smallButton("加入", target: self, action: #selector(addClicked(_:)))
    private lazy var blockButton = smallButton("忽略這個詞", target: self, action: #selector(blockClicked(_:)))
    private let tabControl = NSSegmentedControl(
        labels: Tab.allCases.map(\.title), trackingMode: .selectOne, target: nil, action: nil)
    private let table = NSTableView()
    private let statusLabel = hintLabel()

    static let preferredSize = NSSize(width: 460, height: 500)
    private static let size = preferredSize
    private static let margin: CGFloat = 18
    private static let learnedLimit = 200  // more is found by searching
    let paneView: NSView = FlippedView(frame: NSRect(origin: .zero, size: preferredSize))
    private var hostWindow: NSWindow? { paneView.window ?? window }

    init() {
        let win = SettingsPanel(title: "知音 — 自訂詞庫", size: Self.size)
        super.init(window: win)
        win.delegate = self
        buildUI(in: win)
        showWordsOfTab()
    }

    required init?(coder: NSCoder) { fatalError("UserWordsWindowController is created in code") }

    deinit {
        EngineClient.shared.releaseClientId(listClient)
        EngineClient.shared.releaseClientId(changeClient)
    }

    func prepareForDisplay() {
        setStatus("")
        refresh()
    }

    func focusPrimaryField() {
        hostWindow?.makeFirstResponder(wordField)
    }

    func showWords() {
        (window as? SettingsPanel)?.present()
        focusPrimaryField()
        prepareForDisplay()
    }

    func choose(_ tab: Tab) {
        self.tab = tab
        showWordsOfTab()
        setStatus(noteOnList)
    }

    // MARK: Requests

    /// Asks the daemon for the words again, those with the searched text.
    func refresh() {
        let mine = EngineClient.shared.nextGeneration(for: listClient)
        let request = ["op": "list_user_words"].merging(listFields()) { a, _ in a }
        EngineClient.shared.request(request, generation: mine, clientId: listClient) { [weak self] reply in
            guard let self else { return }
            // Without a reply a newer search took its place, or the daemon is not there.
            if let reply, reply["ok"] as? Bool == true {
                self.show(UserWordList(reply))
                if !self.changing { self.setStatus(self.noteOnList) }
            } else if self.words == UserWordList() {
                self.setStatus("引擎還沒準備好，請稍後再開一次這個視窗。")
            }
        }
    }

    /// Adds the word in the fields, read as given or else as usual.
    func addWord() {
        let word = text(of: wordField)
        guard !word.isEmpty else { return setStatus("請先輸入要加入的詞。") }
        change("add_custom_word", word: word, reading: text(of: readingField), typed: true, thenShow: .custom,
               done: "已加入「\(word)」，下一次選字就會生效。", already: "「\(word)」已經加入過了。")
    }

    /// Has the word in the field never offered.
    func blockWord() {
        let word = text(of: wordField)
        guard !word.isEmpty else { return setStatus("請先輸入要忽略的詞。") }
        change("block_word", word: word, typed: true, thenShow: .blocked,
               done: "「\(word)」不會再出現在候選字裡。", already: "「\(word)」已經忽略了。")
    }

    /// Takes the entry in this row of the current tab out.
    func removeEntry(at row: Int) {
        guard entries.indices.contains(row) else { return }
        let word = entries[row].word
        change(tab.removal.op, word: word, typed: false, thenShow: tab, done: tab.done(word), already: "「\(word)」已經不在清單裡。")
    }

    /// Asks for one change and tells how it went. `typed`: the word came from
    /// the fields, which are emptied once it is done.
    private func change(
        _ op: String, word: String, reading: String = "", typed: Bool, thenShow nextTab: Tab,
        done: String, already: String
    ) {
        guard !changing else { return }
        changing = true
        setStatus("套用中…")
        let request = ["op": op, "word": word, "reading": reading].merging(listFields()) { a, _ in a }
        let mine = EngineClient.shared.nextGeneration(for: changeClient)
        EngineClient.shared.request(request, generation: mine, clientId: changeClient) { [weak self] reply in
            guard let self else { return }
            self.changing = false
            guard let reply else { return self.setStatus("引擎沒有回應，無法確認是否已套用，請重開這個視窗查看。") }
            guard reply["ok"] as? Bool == true else {
                return self.setStatus(Self.explanation(of: reply["reason"] as? String))
            }
            if typed {
                self.wordField.stringValue = ""
                self.readingField.stringValue = ""
            }
            self.tab = nextTab
            self.show(UserWordList(reply))
            self.setStatus(reply["changed"] as? Bool == true ? done : already)
        }
    }

    private func listFields() -> [String: Any] {
        ["query": text(of: searchField), "limit": Self.learnedLimit]
    }

    private static func explanation(of reason: String?) -> String {
        switch reason {
        case "word": return "自訂詞要是 2 到 20 個中文字。"
        case "reading": return "注音和這個詞的字數或讀音對不起來，請檢查後再試。"
        case "unknown_reading": return "有字查不到讀音，請自己填注音。"
        default: return "這個版本的引擎還不支援，請重新啟動輸入法。"
        }
    }

    private func text(of field: NSTextField) -> String {
        field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // MARK: Display

    private func show(_ list: UserWordList) {
        words = list
        showWordsOfTab()
    }

    private func showWordsOfTab() {
        tabControl.selectedSegment = tab.rawValue
        for (tab, count) in [(Tab.custom, words.custom.count), (.blocked, words.blocked.count), (.learned, words.learnedTotal)] {
            tabControl.setLabel("\(tab.title) \(count)", forSegment: tab.rawValue)
        }
        table.reloadData()
    }

    /// What to know about the list shown: that it is not all of it.
    private var noteOnList: String {
        guard tab == .learned, words.learnedTotal > words.learned.count else { return "" }
        return "只列出最常用的 \(words.learned.count) 個，其他的請用搜尋。"
    }

    private func setStatus(_ text: String) {
        statusText = text
        statusLabel.stringValue = text
    }

    func numberOfRows(in tableView: NSTableView) -> Int { entries.count }

    func tableView(_ tableView: NSTableView, viewFor tableColumn: NSTableColumn?, row: Int) -> NSView? {
        let entry = entries[row]
        let width = tableView.bounds.width
        let cell = FlippedView(frame: NSRect(x: 0, y: 0, width: width, height: tableView.rowHeight))

        let button = smallButton(tab.removal.title, target: self, action: #selector(removeClicked(_:)))
        button.tag = row
        button.setAccessibilityLabel("\(tab.removal.title)「\(entry.word)」")
        button.frame.origin = NSPoint(x: width - button.frame.width - 8, y: 4)
        cell.addSubview(button)

        let word = NSTextField(labelWithString: entry.word)
        word.font = .systemFont(ofSize: 13, weight: .medium)
        word.lineBreakMode = .byTruncatingTail
        word.frame = NSRect(x: 8, y: 6, width: entry.detail.isEmpty ? button.frame.minX - 16 : 130, height: 18)
        cell.addSubview(word)

        let detail = NSTextField(labelWithString: entry.detail)
        detail.font = .systemFont(ofSize: 11)
        detail.textColor = .secondaryLabelColor
        detail.lineBreakMode = .byTruncatingTail
        detail.toolTip = entry.detail
        detail.frame = NSRect(x: 144, y: 8, width: button.frame.minX - 152, height: 15)
        cell.addSubview(detail)
        return cell
    }

    // MARK: Actions

    @objc private func addClicked(_ sender: Any?) { addWord() }

    @objc private func blockClicked(_ sender: Any?) { blockWord() }

    @objc private func removeClicked(_ sender: NSButton) { removeEntry(at: sender.tag) }

    @objc private func tabChosen(_ sender: NSSegmentedControl) {
        choose(Tab(rawValue: sender.selectedSegment) ?? .custom)
    }

    func controlTextDidChange(_ notification: Notification) {
        if notification.object as? NSSearchField === searchField { refresh() }
    }

    /// Typing in the reading field gives Zhuyin, whatever the input source.
    func windowWillReturnFieldEditor(_ sender: NSWindow, to client: Any?) -> Any? {
        client as? NSTextField === readingField ? readingEditor : nil
    }

    // MARK: Layout

    private func buildUI(in win: NSWindow) {
        let root = paneView
        root.frame = NSRect(origin: .zero, size: Self.size)
        win.contentView = root
        let right = Self.size.width - Self.margin
        let width = right - Self.margin
        func add(_ view: NSView, x: CGFloat = Self.margin, y: CGFloat, width: CGFloat, height: CGFloat) {
            view.frame = NSRect(x: x, y: y, width: width, height: height)
            root.addSubview(view)
        }

        add(sectionTitle("加入或忽略一個詞"), y: 14, width: width, height: 16)
        wordField.placeholderString = "詞，例如 知音"
        add(wordField, y: 36, width: 150, height: 22)
        readingField.placeholderString = "注音（可以不填）"
        add(readingField, x: Self.margin + 158, y: 36, width: width - 158, height: 22)
        for field in [wordField, readingField] {
            field.target = self
            field.action = #selector(addClicked(_:))
            field.cell?.sendsActionOnEndEditing = false  // Enter only, not leaving the field
        }
        add(hintLabel("在注音欄直接按注音鍵即可，空白鍵是一聲。不填就用每個字常用的讀音。"), y: 64, width: width, height: 16)
        blockButton.frame.origin = NSPoint(x: right - blockButton.frame.width, y: 86)
        addButton.frame.origin = NSPoint(x: blockButton.frame.minX - addButton.frame.width - 8, y: 86)
        root.addSubview(blockButton)
        root.addSubview(addButton)

        tabControl.target = self
        tabControl.action = #selector(tabChosen(_:))
        tabControl.segmentDistribution = .fillEqually
        add(tabControl, y: 122, width: 270, height: 24)
        searchField.placeholderString = "搜尋"
        searchField.delegate = self
        add(searchField, x: Self.margin + 280, y: 123, width: width - 280, height: 22)

        let column = NSTableColumn(identifier: NSUserInterfaceItemIdentifier("word"))
        column.width = width - 20
        table.addTableColumn(column)
        table.headerView = nil
        table.style = .plain
        table.rowHeight = 30
        table.intercellSpacing = .zero
        table.selectionHighlightStyle = .none
        table.usesAlternatingRowBackgroundColors = true
        table.dataSource = self
        table.delegate = self
        let scroll = NSScrollView()
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        scroll.borderType = .lineBorder
        scroll.documentView = table
        add(scroll, y: 154, width: width, height: Self.size.height - 154 - 44)
        add(statusLabel, y: Self.size.height - 36, width: width, height: 30)
    }
}

/// The editor of a field for Zhuyin: the keys of the Dachen layout type their
/// symbols here themselves. They never reach the input method, which would
/// offer characters for them.
final class ZhuyinFieldEditor: NSTextView {
    convenience init() {
        self.init(frame: .zero)
        isFieldEditor = true
        isRichText = false
    }

    override func keyDown(with event: NSEvent) {
        let plain = event.modifierFlags.isDisjoint(with: [.command, .control, .option, .shift, .numericPad])
        if plain, let symbol = dachen[event.charactersIgnoringModifiers?.lowercased() ?? ""] {
            let place = selectedRange()
            let before = (string as NSString).substring(to: place.location).suffix(1)
            // A space after a tone separates the syllables; else it is the first tone.
            let separates = symbol == "ˉ" && tones.contains(String(before))
            insertText(separates ? " " : symbol, replacementRange: place)
        } else {
            super.keyDown(with: event)
        }
    }
}

// MARK: - Domain Packs Window

/// One optional domain pack, as the daemon's `list_packs` describes it
/// (ime/server.py).
struct DomainPack: Equatable {
    let id: String
    let name: String
    let description: String
    let count: Int
    let builtin: Bool
    var enabled: Bool

    init?(_ reply: [String: Any]) {
        guard let id = reply["id"] as? String, let name = reply["name"] as? String else { return nil }
        self.id = id
        self.name = name
        description = reply["description"] as? String ?? ""
        count = reply["count"] as? Int ?? 0
        builtin = reply["builtin"] as? Bool ?? true
        enabled = reply["enabled"] as? Bool ?? false
    }
}

/// Floating window that turns the optional domain packs on and off. The daemon
/// finds the packs, saves the choice and applies it at once; this window only
/// asks. Opened from a top-level menu entry, as `CustomThemeWindowController` is.
final class DomainPacksWindowController: NSWindowController {
    /// What the checkboxes show: the daemon's last answer plus clicks it has
    /// not answered yet.
    private(set) var packs: [DomainPack] = []
    private(set) var statusText = ""

    private var confirmed: [DomainPack] = []  // the daemon's last answer
    private let clientId = EngineClient.shared.allocateClientId()
    private var generation = 0  // of the last request sent; earlier answers are ignored
    /// A click has not been answered yet. Asking for the list meanwhile would
    /// cancel it, as the client skips a request once there is a newer one.
    private var applying = false {
        didSet { refreshButton.isEnabled = !applying }
    }
    private let refreshButton = NSButton(title: "重新整理", target: nil, action: nil)
    private let scrollView = NSScrollView()
    private let statusLabel = NSTextField(labelWithString: "")

    static let preferredSize = NSSize(width: 460, height: 360)
    private static let size = preferredSize
    private static let margin: CGFloat = 18
    let paneView: NSView = FlippedView(frame: NSRect(origin: .zero, size: preferredSize))

    init() {
        let win = SettingsPanel(title: "知音 — 領域詞包", size: Self.size)
        super.init(window: win)
        buildUI(in: win)
    }

    required init?(coder: NSCoder) { fatalError("DomainPacksWindowController is created in code") }

    deinit {
        EngineClient.shared.releaseClientId(clientId)
    }

    func prepareForDisplay() {
        refresh()
    }

    func showPacks() {
        (window as? SettingsPanel)?.present()
        prepareForDisplay()
    }

    /// Asks the daemon again which packs there are and which are on.
    func refresh() {
        guard !applying else { return }
        setStatus(packs.isEmpty ? "讀取中…" : "")
        ask(["op": "list_packs"], failure: "引擎還沒準備好，請稍後按「重新整理」。", success: "")
    }

    /// What a checkbox does.
    func setPack(_ id: String, enabled: Bool) {
        guard let index = packs.firstIndex(where: { $0.id == id }) else { return }
        packs[index].enabled = enabled
        setStatus("套用中…")
        applying = true
        // The whole choice each time, so the last of several quick clicks is enough.
        ask(
            ["op": "set_packs", "enabled": packs.filter(\.enabled).map(\.id)],
            failure: "無法確認是否已套用，請按「重新整理」。",
            success: "已套用，下一次選字就會生效。"
        )
    }

    private func ask(_ request: [String: Any], failure: String, success: String) {
        let mine = EngineClient.shared.nextGeneration(for: clientId)
        generation = mine
        EngineClient.shared.request(request, generation: mine, clientId: clientId) { [weak self] reply in
            guard let self = self, mine == self.generation else { return }
            self.applying = false
            if reply?["ok"] as? Bool == true, let listed = reply?["packs"] as? [[String: Any]] {
                self.confirmed = listed.compactMap(DomainPack.init)
                self.setStatus(self.confirmed.isEmpty ? "沒有找到任何詞包。" : success)
            } else {
                self.setStatus(failure)
            }
            self.packs = self.confirmed
            self.rebuildRows()
        }
    }

    private func setStatus(_ text: String) {
        statusText = text
        statusLabel.stringValue = text
    }

    // MARK: Layout

    private func buildUI(in win: NSWindow) {
        let root = paneView
        root.frame = NSRect(origin: .zero, size: Self.size)
        win.contentView = root
        let width = Self.size.width - 2 * Self.margin

        let hint = NSTextField(wrappingLabelWithString: "勾選後，該領域的專有名詞會加入候選字。沒有用到的領域建議關閉，以免影響平常選字。")
        hint.font = .systemFont(ofSize: 11)
        hint.textColor = .secondaryLabelColor
        hint.frame = NSRect(x: Self.margin, y: 14, width: width, height: 30)
        root.addSubview(hint)

        refreshButton.target = self
        refreshButton.action = #selector(refreshClicked(_:))
        refreshButton.controlSize = .small
        refreshButton.font = .systemFont(ofSize: NSFont.systemFontSize(for: .small))
        refreshButton.sizeToFit()
        let footerY = Self.size.height - 34
        refreshButton.frame.origin = NSPoint(x: Self.size.width - Self.margin - refreshButton.frame.width, y: footerY)
        root.addSubview(refreshButton)

        statusLabel.font = .systemFont(ofSize: 11)
        statusLabel.textColor = .secondaryLabelColor
        statusLabel.lineBreakMode = .byTruncatingTail
        statusLabel.frame = NSRect(
            x: Self.margin, y: footerY + 4, width: refreshButton.frame.minX - Self.margin - 8, height: 16)
        root.addSubview(statusLabel)

        scrollView.frame = NSRect(x: Self.margin, y: 52, width: width, height: footerY - 52 - 10)
        scrollView.hasVerticalScroller = true
        scrollView.autohidesScrollers = true
        scrollView.drawsBackground = false
        root.addSubview(scrollView)
    }

    /// One card per pack: a checkbox with the name, the number of words on the
    /// right, and the description below.
    private func rebuildRows() {
        let list = FlippedView(frame: NSRect(origin: .zero, size: scrollView.contentSize))
        let width = list.frame.width
        let inset: CGFloat = 12
        var y: CGFloat = 0
        for (index, pack) in packs.enumerated() {
            let checkbox = NSButton(checkboxWithTitle: pack.name, target: self, action: #selector(packClicked(_:)))
            checkbox.tag = index
            checkbox.state = pack.enabled ? .on : .off
            checkbox.font = .systemFont(ofSize: 13, weight: .medium)
            checkbox.lineBreakMode = .byTruncatingTail
            checkbox.frame = NSRect(x: inset, y: 9, width: width - 2 * inset - 100, height: 18)

            let count = NSTextField(labelWithString: "\(pack.builtin ? "" : "自訂，")\(pack.count) 詞")
            count.font = .monospacedDigitSystemFont(ofSize: 11, weight: .regular)
            count.textColor = .secondaryLabelColor
            count.alignment = .right
            count.frame = NSRect(x: width - inset - 96, y: 11, width: 96, height: 15)

            let detail = NSTextField(wrappingLabelWithString: pack.description)
            detail.font = .systemFont(ofSize: 11)
            detail.textColor = .secondaryLabelColor
            let detailWidth = width - 2 * inset - 20
            let detailHeight = pack.description.isEmpty
                ? 0 : ceil(detail.sizeThatFits(NSSize(width: detailWidth, height: .greatestFiniteMagnitude)).height)
            detail.frame = NSRect(x: inset + 20, y: 30, width: detailWidth, height: detailHeight)

            let card = SettingsGroupCard(frame: NSRect(x: 0, y: y, width: width, height: 30 + detailHeight + 9))
            [checkbox, count, detail].forEach(card.addSubview)
            list.addSubview(card)
            y = card.frame.maxY + 8
        }
        list.setFrameSize(NSSize(width: width, height: max(y, scrollView.contentSize.height)))
        scrollView.documentView = list
    }

    @objc private func packClicked(_ sender: NSButton) {
        guard packs.indices.contains(sender.tag) else { return }
        setPack(packs[sender.tag].id, enabled: sender.state == .on)
    }

    @objc private func refreshClicked(_ sender: Any?) {
        refresh()
    }
}

// MARK: - Live Theme Picker & Customizer Window

/// Floating macOS window for picking any of the 7 built-in themes or
/// customizing `theme.json` with live preview, color wells, opacity/radius
/// sliders, and JSON file import/export. Uses a top-level menu entry because
/// macOS InputMethodKit (`TextInputMenuAgent`) does not dispatch submenu items.
final class CustomThemeWindowController: NSWindowController, NSWindowDelegate {
    private(set) var selectedTheme: PanelTheme
    private(set) var config: CustomThemeConfig
    private let onSelectTheme: (PanelTheme) -> Void

    private let previewStage = PreviewBackdropView()
    private let previewShadowContainer = NSView()
    private let previewCard = NSVisualEffectView()
    private let previewChrome = PanelChromeView()
    private let previewList = CandidateListView()
    private let previewBackdropToggle = NSSegmentedControl(labels: ["淺色底", "深色底"], trackingMode: .selectOne, target: nil, action: nil)

    private var themeButtons: [PanelTheme: ThemeSwatchButton] = [:]
    private let appearanceControl = NSSegmentedControl(labels: ["跟隨系統", "淺色", "深色"], trackingMode: .selectOne, target: nil, action: nil)
    private let selectionControl = NSSegmentedControl(labels: ["滿版圓角", "左側線條"], trackingMode: .selectOne, target: nil, action: nil)
    private let glassCheckbox = NSButton(checkboxWithTitle: "使用系統毛玻璃背景", target: nil, action: nil)
    private let alphaSlider = NSSlider(value: 0.94, minValue: 0.40, maxValue: 1.0, target: nil, action: nil)
    private let alphaLabel = NSTextField(labelWithString: "94%")
    private let radiusSlider = NSSlider(value: 8, minValue: 0, maxValue: 16, target: nil, action: nil)
    private let radiusLabel = NSTextField(labelWithString: "8 pt")

    enum ColorSlot: Int, CaseIterable {
        case background = 0
        case border
        case selection
        case selectedText
        case text
        case muted

        var title: String {
            switch self {
            case .background: return "背景顏色"
            case .border: return "邊框顏色"
            case .selection: return "選取反白"
            case .selectedText: return "選取文字"
            case .text: return "候選文字"
            case .muted: return "快捷鍵／頁碼"
            }
        }
    }

    private var colorSwatches: [ColorSlot: ColorSwatchButton] = [:]
    private var colorPicker: FloatingColorPickerController?
    private(set) var activeColorSlot: ColorSlot?
    var isColorPickerVisible: Bool { colorPicker?.window?.isVisible ?? false }
    private let statusLabel = NSTextField(labelWithString: "")

    static let preferredSize = NSSize(width: 452, height: 642)
    let paneView: NSView = FlippedView(frame: NSRect(origin: .zero, size: preferredSize))
    private var hostWindow: NSWindow? { paneView.window ?? window }

    init(
        initialTheme: PanelTheme,
        initialConfig: CustomThemeConfig,
        onSelectTheme: @escaping (PanelTheme) -> Void
    ) {
        self.selectedTheme = initialTheme
        self.config = initialTheme == .custom ? initialConfig : CustomThemeConfig.fromPreset(initialTheme)
        self.onSelectTheme = onSelectTheme

        let win = SettingsPanel(title: "知音 — 候選視窗風格", size: Self.preferredSize)

        super.init(window: win)
        win.delegate = self
        buildUI(in: win)
        syncThemeButtons()
        syncControlsFromConfig()
        refreshPreview()
    }

    required init?(coder: NSCoder) { fatalError("CustomThemeWindowController is created in code") }

    func prepareForDisplay(currentTheme: PanelTheme) {
        selectedTheme = currentTheme
        config = currentTheme == .custom ? CustomThemeStore.load() : CustomThemeConfig.fromPreset(currentTheme)
        syncThemeButtons()
        syncControlsFromConfig()
        refreshPreview()
    }

    func showEditor(currentTheme: PanelTheme) {
        prepareForDisplay(currentTheme: currentTheme)
        window?.center()
        window?.orderFrontRegardless()
        window?.makeKey()
    }

    func windowWillClose(_ notification: Notification) {
        closeColorPicker()
    }

    private func buildUI(in win: NSWindow) {
        let root = paneView
        root.frame = NSRect(origin: .zero, size: Self.preferredSize)
        win.contentView = root

        let W: CGFloat = 452
        let pad: CGFloat = 18
        let innerW = W - 2 * pad
        var y: CGFloat = 16

        // 1. Live preview stage (with realistic floating drop shadow)
        previewStage.frame = NSRect(x: pad, y: y, width: innerW, height: 158)
        previewStage.wantsLayer = true
        previewStage.layer?.cornerRadius = 10
        previewStage.layer?.masksToBounds = true
        root.addSubview(previewStage)

        previewBackdropToggle.target = self
        previewBackdropToggle.action = #selector(togglePreviewBackdrop(_:))
        previewBackdropToggle.controlSize = .small
        previewBackdropToggle.selectedSegment = 1
        previewBackdropToggle.appearance = NSAppearance(named: .darkAqua)
        previewBackdropToggle.sizeToFit()
        previewBackdropToggle.frame.origin = NSPoint(
            x: previewStage.bounds.width - previewBackdropToggle.frame.width - 10,
            y: previewStage.bounds.height - previewBackdropToggle.frame.height - 10
        )
        previewStage.addSubview(previewBackdropToggle)

        previewShadowContainer.wantsLayer = true
        previewShadowContainer.layer?.shadowColor = NSColor.black.cgColor
        previewShadowContainer.layer?.shadowOpacity = 0.34
        previewShadowContainer.layer?.shadowRadius = 10
        previewShadowContainer.layer?.shadowOffset = NSSize(width: 0, height: -4)

        previewCard.blendingMode = .withinWindow
        previewCard.state = .active
        previewCard.wantsLayer = true
        previewCard.layer?.masksToBounds = true
        previewCard.addSubview(previewChrome)
        previewCard.addSubview(previewList)
        previewShadowContainer.addSubview(previewCard)
        previewStage.addSubview(previewShadowContainer)
        y += 158 + 14

        // 2. Quick-select 2x4 visual swatch cards for all built-in themes + Custom
        let gridTitle = NSTextField(labelWithString: "風格選擇")
        gridTitle.font = .systemFont(ofSize: 12, weight: .semibold)
        gridTitle.textColor = .secondaryLabelColor
        gridTitle.frame = NSRect(x: pad, y: y, width: innerW, height: 16)
        root.addSubview(gridTitle)
        y += 22

        let gap: CGFloat = 8
        let cols = 4
        let btnW = floor((innerW - CGFloat(cols - 1) * gap) / CGFloat(cols))
        let btnH: CGFloat = 32
        for (idx, theme) in PanelTheme.allCases.enumerated() {
            let col = idx % cols
            let row = idx / cols
            let btn = ThemeSwatchButton(theme: theme, index: idx)
            btn.target = self
            btn.action = #selector(pickThemeButton(_:))
            btn.frame = NSRect(
                x: pad + CGFloat(col) * (btnW + gap),
                y: y + CGFloat(row) * (btnH + gap),
                width: btnW,
                height: btnH
            )
            root.addSubview(btn)
            themeButtons[theme] = btn
        }
        y += 2 * btnH + gap + 14

        // 3. Grouped macOS Settings card for customizer controls
        let customTitle = NSTextField(labelWithString: "自訂配色與樣式")
        customTitle.font = .systemFont(ofSize: 12, weight: .semibold)
        customTitle.textColor = .secondaryLabelColor
        customTitle.frame = NSRect(x: pad, y: y, width: 140, height: 16)
        root.addSubview(customTitle)

        let customHint = NSTextField(labelWithString: "調整後自動儲存並套用「自訂風格」")
        customHint.font = .systemFont(ofSize: 11)
        customHint.textColor = .tertiaryLabelColor
        customHint.alignment = .right
        customHint.frame = NSRect(x: pad + 140, y: y + 1, width: innerW - 140, height: 15)
        root.addSubview(customHint)
        y += 22

        let cardH: CGFloat = 250
        let card = SettingsGroupCard(frame: NSRect(x: pad, y: y, width: innerW, height: cardH))
        root.addSubview(card)

        let cPadX: CGFloat = 14
        let cInnerW = innerW - 2 * cPadX
        let labelW: CGFloat = 86
        let ctrlX = cPadX + labelW + 8
        let ctrlW = cInnerW - labelW - 8
        var cy: CGFloat = 12

        func addCardLabel(_ text: String, at rowY: CGFloat, rowHeight: CGFloat = 24) {
            let lbl = NSTextField(labelWithString: text)
            lbl.font = .systemFont(ofSize: 12, weight: .regular)
            lbl.textColor = .labelColor
            lbl.frame = NSRect(x: cPadX, y: rowY + floor((rowHeight - 16) / 2), width: labelW, height: 16)
            card.addSubview(lbl)
        }

        // Appearance mode
        addCardLabel("外觀模式", at: cy)
        appearanceControl.target = self
        appearanceControl.action = #selector(controlChanged(_:))
        appearanceControl.frame = NSRect(x: ctrlX, y: cy, width: ctrlW, height: 24)
        card.addSubview(appearanceControl)
        cy += 30

        // Selection style
        addCardLabel("選取樣式", at: cy)
        selectionControl.target = self
        selectionControl.action = #selector(controlChanged(_:))
        selectionControl.frame = NSRect(x: ctrlX, y: cy, width: ctrlW, height: 24)
        card.addSubview(selectionControl)
        cy += 30

        // System glass toggle
        glassCheckbox.target = self
        glassCheckbox.action = #selector(controlChanged(_:))
        glassCheckbox.font = .systemFont(ofSize: 12)
        glassCheckbox.frame = NSRect(x: ctrlX, y: cy, width: ctrlW, height: 20)
        card.addSubview(glassCheckbox)
        cy += 26

        // Background opacity slider
        addCardLabel("背景不透明度", at: cy, rowHeight: 20)
        alphaSlider.target = self
        alphaSlider.action = #selector(controlChanged(_:))
        alphaSlider.isContinuous = true
        alphaSlider.frame = NSRect(x: ctrlX, y: cy, width: ctrlW - 48, height: 20)
        card.addSubview(alphaSlider)
        alphaLabel.font = .monospacedDigitSystemFont(ofSize: 12, weight: .regular)
        alphaLabel.textColor = .secondaryLabelColor
        alphaLabel.alignment = .right
        alphaLabel.frame = NSRect(x: cPadX + cInnerW - 44, y: cy + 2, width: 44, height: 16)
        card.addSubview(alphaLabel)
        cy += 26

        // Corner radius slider
        addCardLabel("視窗圓角", at: cy, rowHeight: 20)
        radiusSlider.target = self
        radiusSlider.action = #selector(controlChanged(_:))
        radiusSlider.isContinuous = true
        radiusSlider.frame = NSRect(x: ctrlX, y: cy, width: ctrlW - 48, height: 20)
        card.addSubview(radiusSlider)
        radiusLabel.font = .monospacedDigitSystemFont(ofSize: 12, weight: .regular)
        radiusLabel.textColor = .secondaryLabelColor
        radiusLabel.alignment = .right
        radiusLabel.frame = NSRect(x: cPadX + cInnerW - 44, y: cy + 2, width: 44, height: 16)
        card.addSubview(radiusLabel)
        cy += 28

        let innerSep = NSBox(frame: NSRect(x: cPadX, y: cy, width: cInnerW, height: 1))
        innerSep.boxType = .separator
        card.addSubview(innerSep)
        cy += 10

        // 2x3 interactive color swatches (custom non-activating buttons:
        // standard NSColorWell calls NSColorPanel.orderFront(nil), which
        // macOS ignores in LSBackgroundOnly input method processes).
        let colGap: CGFloat = 20
        let colW: CGFloat = floor((cInnerW - colGap) / 2)
        for (idx, slot) in ColorSlot.allCases.enumerated() {
            let col = idx % 2
            let row = idx / 2
            let x = cPadX + CGFloat(col) * (colW + colGap)
            let wy = cy + CGFloat(row) * 30
            let lbl = NSTextField(labelWithString: slot.title)
            lbl.font = .systemFont(ofSize: 12)
            lbl.textColor = .labelColor
            lbl.frame = NSRect(x: x, y: wy + 4, width: colW - 50, height: 16)
            card.addSubview(lbl)
            let swatch = ColorSwatchButton(slot: slot)
            swatch.frame = NSRect(x: x + colW - 44, y: wy, width: 44, height: 24)
            swatch.target = self
            swatch.action = #selector(swatchClicked(_:))
            card.addSubview(swatch)
            colorSwatches[slot] = swatch
        }
        y += cardH + 8

        // 4. Compact status caption
        statusLabel.font = .systemFont(ofSize: 11)
        statusLabel.textColor = .secondaryLabelColor
        statusLabel.frame = NSRect(x: pad + 2, y: y, width: innerW - 4, height: 16)
        root.addSubview(statusLabel)
        y += 22

        // 5. Bottom action bar (left: JSON file tools, right: Reset + primary Done)
        func makeButton(_ title: String, action: Selector, x: CGFloat, width: CGFloat) -> NSButton {
            let btn = NSButton(title: title, target: self, action: action)
            btn.bezelStyle = .rounded
            btn.controlSize = .regular
            btn.frame = NSRect(x: x, y: y, width: width, height: 28)
            root.addSubview(btn)
            return btn
        }
        _ = makeButton("匯出…", action: #selector(exportJSONFile(_:)), x: pad, width: 68)
        _ = makeButton("匯入…", action: #selector(importJSONFile(_:)), x: pad + 74, width: 68)
        _ = makeButton("設定檔", action: #selector(revealConfigFile(_:)), x: pad + 148, width: 70)
        _ = makeButton("重設", action: #selector(resetToDefault(_:)), x: W - pad - 134, width: 60)
        let doneBtn = makeButton("完成", action: #selector(closeEditor(_:)), x: W - pad - 68, width: 68)
        doneBtn.keyEquivalent = "\r"
        doneBtn.bezelColor = .controlAccentColor
    }

    private func syncThemeButtons() {
        for (theme, btn) in themeButtons {
            btn.isSelectedTheme = (theme == selectedTheme)
            btn.needsDisplay = true
        }
    }

    private func syncControlsFromConfig() {
        switch config.appearance {
        case .system: appearanceControl.selectedSegment = 0
        case .light: appearanceControl.selectedSegment = 1
        case .dark: appearanceControl.selectedSegment = 2
        }
        selectionControl.selectedSegment = config.selectionStyle == .pill ? 0 : 1
        glassCheckbox.state = config.useSystemGlass ? .on : .off
        alphaSlider.doubleValue = config.backgroundAlpha
        alphaSlider.isEnabled = !config.useSystemGlass
        alphaLabel.stringValue = "\(Int(round(config.backgroundAlpha * 100)))%"
        radiusSlider.doubleValue = config.cornerRadius
        radiusLabel.stringValue = "\(Int(round(config.cornerRadius))) pt"

        syncColorSwatches()
    }

    private func color(for slot: ColorSlot) -> NSColor {
        switch slot {
        case .background: return NSColor.fromHex(config.backgroundColor) ?? .black
        case .border: return NSColor.fromHex(config.borderColor) ?? .gray
        case .selection: return NSColor.fromHex(config.selectionColor) ?? .systemBlue
        case .selectedText: return NSColor.fromHex(config.selectedTextColor) ?? .white
        case .text: return NSColor.fromHex(config.textColor) ?? .labelColor
        case .muted: return NSColor.fromHex(config.mutedColor) ?? .secondaryLabelColor
        }
    }

    private func syncColorSwatches() {
        for slot in ColorSlot.allCases {
            guard let btn = colorSwatches[slot] else { continue }
            let enabled = slot != .background || !config.useSystemGlass
            btn.swatchColor = color(for: slot)
            btn.isEnabled = enabled
            btn.isActivePicker = enabled && activeColorSlot == slot && isColorPickerVisible
            btn.toolTip = enabled ? "\(slot.title)：\(btn.swatchColor.srgbHex)（點擊調色）" : "關閉「使用系統毛玻璃背景」後可自訂背景顏色"
            btn.needsDisplay = true
        }
    }

    private func refreshPreview() {
        let p = selectedTheme == .custom ? config.toPalette() : selectedTheme.palette
        previewCard.appearance = p.appearanceName.flatMap { NSAppearance(named: $0) }
        previewCard.material = p.material
        previewCard.layer?.cornerRadius = p.panelCornerRadius
        previewCard.layer?.borderWidth = p.backgroundTint == nil ? 0.5 : 0
        previewCard.layer?.borderColor = NSColor.separatorColor.withAlphaComponent(0.35).cgColor
        previewChrome.palette = p
        previewList.palette = p
        previewList.update(page: ["知音", "直覺", "注音", "自然"], selected: 0, footer: "1/3", pick: nil)

        let size = previewList.requiredSize()
        let x = floor((previewStage.bounds.width - size.width) / 2)
        let y = floor((previewStage.bounds.height - size.height) / 2)
        previewShadowContainer.frame = NSRect(origin: NSPoint(x: x, y: y), size: size)
        previewCard.frame = NSRect(origin: .zero, size: size)
        previewChrome.frame = NSRect(origin: .zero, size: size)
        previewList.frame = NSRect(origin: .zero, size: size)
        previewChrome.needsDisplay = true
        previewList.needsDisplay = true
    }

    func selectTheme(_ theme: PanelTheme) {
        selectedTheme = theme
        config = theme == .custom ? CustomThemeStore.load() : CustomThemeConfig.fromPreset(theme)
        syncThemeButtons()
        syncControlsFromConfig()
        if let slot = activeColorSlot, isColorPickerVisible {
            if slot == .background && config.useSystemGlass {
                closeColorPicker()
            } else {
                colorPicker?.updateColor(color(for: slot), resetOriginal: true)
            }
        }
        refreshPreview()
        onSelectTheme(theme)
        statusLabel.stringValue = "已切換為「\(theme.displayName)」"
    }

    private func commitCustomConfig(_ next: CustomThemeConfig, message: String = "") {
        config = next
        selectedTheme = .custom
        _ = CustomThemeStore.save(next)
        syncThemeButtons()
        refreshPreview()
        onSelectTheme(.custom)
        statusLabel.stringValue = message
    }

    func applyPreset(_ theme: PanelTheme) {
        selectTheme(theme)
    }

    @discardableResult
    func importJSON(_ jsonText: String) -> Bool {
        guard let decoded = CustomThemeStore.decodeJSONString(jsonText) else {
            statusLabel.stringValue = "JSON 格式無效，無法套用"
            return false
        }
        config = decoded
        syncControlsFromConfig()
        commitCustomConfig(decoded, message: "已從 JSON 匯入並套用自訂風格")
        return true
    }

    @objc private func pickThemeButton(_ sender: NSButton) {
        let all = PanelTheme.allCases
        guard all.indices.contains(sender.tag) else { return }
        selectTheme(all[sender.tag])
    }

    @objc private func togglePreviewBackdrop(_ sender: NSSegmentedControl) {
        let dark = sender.selectedSegment == 1
        previewStage.darkBackdrop = dark
        previewBackdropToggle.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        previewStage.needsDisplay = true
    }

    @objc private func controlChanged(_ sender: Any?) {
        var next = config
        switch appearanceControl.selectedSegment {
        case 0: next.appearance = .system
        case 1: next.appearance = .light
        default: next.appearance = .dark
        }
        next.selectionStyle = selectionControl.selectedSegment == 0 ? .pill : .accentBar
        next.useSystemGlass = glassCheckbox.state == .on
        next.backgroundAlpha = round(alphaSlider.doubleValue * 100) / 100
        next.cornerRadius = round(radiusSlider.doubleValue)
        next.selectionRadius = min(5, next.cornerRadius)
        alphaSlider.isEnabled = !next.useSystemGlass
        if next.useSystemGlass && activeColorSlot == .background {
            closeColorPicker()
        }
        alphaLabel.stringValue = "\(Int(round(next.backgroundAlpha * 100)))%"
        radiusLabel.stringValue = "\(Int(round(next.cornerRadius))) pt"
        commitCustomConfig(next, message: "已即時儲存至 theme.json")
        syncColorSwatches()
    }

    @objc private func swatchClicked(_ sender: NSButton) {
        guard let slot = ColorSlot(rawValue: sender.tag) else { return }
        if activeColorSlot == slot && isColorPickerVisible {
            closeColorPicker()
        } else {
            openColorPicker(for: slot)
        }
    }

    func openColorPicker(for slot: ColorSlot) {
        if slot == .background && config.useSystemGlass {
            statusLabel.stringValue = "請先取消勾選「使用系統毛玻璃背景」再調整背景顏色"
            return
        }
        let picker = colorPicker ?? FloatingColorPickerController(
            onColorChange: { [weak self] pickedSlot, pickedColor in
                self?.applyPickedColor(pickedColor, for: pickedSlot)
            },
            onClose: { [weak self] in
                self?.activeColorSlot = nil
                self?.syncColorSwatches()
            }
        )
        colorPicker = picker
        activeColorSlot = slot
        picker.present(
            slot: slot,
            initialColor: color(for: slot),
            beside: hostWindow
        )
        syncColorSwatches()
    }

    func closeColorPicker() {
        activeColorSlot = nil
        colorPicker?.closePicker()
        NSColorPanel.shared.orderOut(nil)
        syncColorSwatches()
    }

    func applyPickedColor(_ newColor: NSColor, for slot: ColorSlot) {
        let hex = newColor.srgbHex
        var next = config
        switch slot {
        case .background: next.backgroundColor = hex
        case .border: next.borderColor = hex
        case .selection: next.selectionColor = hex
        case .selectedText: next.selectedTextColor = hex
        case .text: next.textColor = hex
        case .muted: next.mutedColor = hex
        }
        commitCustomConfig(next, message: "已更新\(slot.title)為 \(hex)（已儲存至 theme.json）")
        syncColorSwatches()
    }

    @objc private func exportJSONFile(_ sender: Any?) {
        let savePanel = NSSavePanel()
        savePanel.title = "匯出知音自訂風格"
        savePanel.nameFieldStringValue = "zhiyin-theme.json"
        savePanel.level = .popUpMenu
        savePanel.begin { [weak self] response in
            guard let self, response == .OK, let url = savePanel.url else { return }
            do {
                let data = try CustomThemeStore.encodeJSONData(self.config)
                try data.write(to: url, options: .atomic)
                self.statusLabel.stringValue = "已匯出風格檔：\(url.lastPathComponent)"
            } catch {
                self.statusLabel.stringValue = "匯出失敗：\(error.localizedDescription)"
            }
        }
    }

    @objc private func importJSONFile(_ sender: Any?) {
        let openPanel = NSOpenPanel()
        openPanel.title = "匯入知音自訂風格 JSON"
        openPanel.canChooseFiles = true
        openPanel.canChooseDirectories = false
        openPanel.allowsMultipleSelection = false
        openPanel.level = .popUpMenu
        openPanel.begin { [weak self] response in
            guard let self, response == .OK, let url = openPanel.url else { return }
            guard let text = try? String(contentsOf: url, encoding: .utf8), self.importJSON(text) else {
                self.statusLabel.stringValue = "檔案格式無效，無法匯入"
                NSSound.beep()
                return
            }
            self.statusLabel.stringValue = "已匯入並套用：\(url.lastPathComponent)"
        }
    }

    @objc private func revealConfigFile(_ sender: Any?) {
        _ = CustomThemeStore.save(config)
        let url = URL(fileURLWithPath: CustomThemeStore.filePath)
        NSWorkspace.shared.activateFileViewerSelecting([url])
        statusLabel.stringValue = "已於 Finder 開啟 theme.json"
    }

    @objc private func resetToDefault(_ sender: Any?) {
        config = .default
        syncControlsFromConfig()
        commitCustomConfig(.default, message: "已重設為預設自訂風格")
    }

    @objc private func closeEditor(_ sender: Any?) {
        if selectedTheme == .custom {
            _ = CustomThemeStore.save(config)
        }
        closeColorPicker()
        hostWindow?.close()
    }
}

// MARK: - Non-Activating Color Swatch & Floating Color Picker

/// Rounded color pill button that works reliably inside a `.nonactivatingPanel`
/// of an `LSBackgroundOnly` input method process.
private final class ColorSwatchButton: NSButton {
    let slot: CustomThemeWindowController.ColorSlot
    var swatchColor: NSColor = .systemBlue
    var isActivePicker = false

    init(slot: CustomThemeWindowController.ColorSlot) {
        self.slot = slot
        super.init(frame: .zero)
        tag = slot.rawValue
        isBordered = false
        title = ""
    }

    required init?(coder: NSCoder) { fatalError("ColorSwatchButton is created in code") }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func draw(_ dirtyRect: NSRect) {
        let outerRect = bounds.insetBy(dx: 1.5, dy: 1.5)
        let outerRadius = outerRect.height / 2
        let outerPath = NSBezierPath(roundedRect: outerRect, xRadius: outerRadius, yRadius: outerRadius)

        if isActivePicker {
            NSColor.controlAccentColor.setStroke()
            outerPath.lineWidth = 2.0
            outerPath.stroke()
        } else {
            NSColor.separatorColor.withAlphaComponent(isEnabled ? 0.55 : 0.25).setStroke()
            outerPath.lineWidth = 1.0
            outerPath.stroke()
        }

        let fillRect = outerRect.insetBy(dx: 2.5, dy: 2.5)
        let fillRadius = max(2, fillRect.height / 2)
        let fillPath = NSBezierPath(roundedRect: fillRect, xRadius: fillRadius, yRadius: fillRadius)

        let alpha: CGFloat = isEnabled ? (isHighlighted ? 0.82 : 1.0) : 0.30
        swatchColor.withAlphaComponent(alpha).setFill()
        fillPath.fill()

        NSColor.labelColor.withAlphaComponent(isEnabled ? 0.22 : 0.12).setStroke()
        fillPath.lineWidth = 0.6
        fillPath.stroke()

        if !isEnabled {
            let slash = NSBezierPath()
            slash.move(to: NSPoint(x: fillRect.minX + 6, y: fillRect.minY + 3))
            slash.line(to: NSPoint(x: fillRect.maxX - 6, y: fillRect.maxY - 3))
            slash.lineWidth = 1.25
            NSColor.secondaryLabelColor.withAlphaComponent(0.75).setStroke()
            slash.stroke()
        }
    }
}

/// Self-contained floating HSB + Swatch color picker built as a `.nonactivatingPanel`,
/// avoiding AppKit's `NSColorWell` / `NSColorPanel.orderFront(nil)` failure under
/// `LSBackgroundOnly = true`, while also exposing the native `NSColorPanel` with
/// `.nonactivatingPanel` + `orderFrontRegardless()` as an optional button.
final class FloatingColorPickerController: NSWindowController, NSWindowDelegate {
    private static let paletteHexes: [String] = [
        "#FFFFFF", "#FAF6EE", "#EDF3FA", "#94A3B8", "#334155", "#1E293B", "#14161A", "#000000",
        "#0A84FF", "#286B94", "#102038", "#14B8A6", "#3E7B52", "#D97706", "#E11D48", "#8B5CF6",
    ]

    private var slot: CustomThemeWindowController.ColorSlot = .selection
    private var hue: CGFloat = 0.58
    private var saturation: CGFloat = 0.7
    private var brightness: CGFloat = 0.8
    private var originalColor: NSColor = .systemBlue
    private let onColorChange: (CustomThemeWindowController.ColorSlot, NSColor) -> Void
    private let onClose: () -> Void

    private let sbCanvas = HSBCanvasView()
    private let hueBar = HueSliderView()
    private var presetButtons: [QuickColorChip] = []
    private let compareChip = ColorCompareChip()
    private let hexLabel = NSTextField(labelWithString: "#000000")

    init(
        onColorChange: @escaping (CustomThemeWindowController.ColorSlot, NSColor) -> Void,
        onClose: @escaping () -> Void
    ) {
        self.onColorChange = onColorChange
        self.onClose = onClose

        let panel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 256, height: 296),
            styleMask: [.titled, .closable, .utilityWindow, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.title = "調整顏色"
        panel.level = .popUpMenu
        panel.hidesOnDeactivate = false
        panel.isFloatingPanel = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.isReleasedWhenClosed = false

        super.init(window: panel)
        panel.delegate = self
        buildUI(in: panel)
    }

    required init?(coder: NSCoder) { fatalError("FloatingColorPickerController is created in code") }

    private var currentColor: NSColor {
        NSColor(hue: hue, saturation: saturation, brightness: brightness, alpha: 1)
            .usingColorSpace(.sRGB) ?? .systemBlue
    }

    private func buildUI(in panel: NSPanel) {
        let root = FlippedView(frame: panel.contentView?.bounds ?? .zero)
        root.autoresizingMask = [.width, .height]
        panel.contentView = root

        let W: CGFloat = 256
        let pad: CGFloat = 14
        let innerW = W - 2 * pad
        var y: CGFloat = 12

        // 1. 2D Saturation x Brightness canvas
        sbCanvas.frame = NSRect(x: pad, y: y, width: innerW, height: 144)
        sbCanvas.onChange = { [weak self] s, b in
            guard let self else { return }
            self.saturation = s
            self.brightness = b
            self.emitCurrentColor()
        }
        root.addSubview(sbCanvas)
        y += 144 + 10

        // 2. Hue rainbow slider bar
        hueBar.frame = NSRect(x: pad, y: y, width: innerW, height: 16)
        hueBar.onChange = { [weak self] h in
            guard let self else { return }
            self.hue = h
            self.sbCanvas.hue = h
            self.sbCanvas.needsDisplay = true
            self.emitCurrentColor()
        }
        root.addSubview(hueBar)
        y += 16 + 12

        // 3. Curated 2x8 quick-pick palette chips
        let cols = 8
        let chipGap: CGFloat = 6
        let chipSize = floor((innerW - CGFloat(cols - 1) * chipGap) / CGFloat(cols))
        for (idx, hex) in Self.paletteHexes.enumerated() {
            let col = idx % cols
            let row = idx / cols
            let chip = QuickColorChip(hex: hex, color: NSColor.fromHex(hex) ?? .gray)
            chip.frame = NSRect(
                x: pad + CGFloat(col) * (chipSize + chipGap),
                y: y + CGFloat(row) * (chipSize + chipGap),
                width: chipSize,
                height: chipSize
            )
            chip.target = self
            chip.action = #selector(quickChipClicked(_:))
            root.addSubview(chip)
            presetButtons.append(chip)
        }
        y += 2 * chipSize + chipGap + 12

        // 4. Bottom compare swatch (original | current) + Hex readout + System Color Panel button
        compareChip.frame = NSRect(x: pad, y: y + 2, width: 44, height: 22)
        compareChip.target = self
        compareChip.action = #selector(revertToOriginal(_:))
        compareChip.toolTip = "左側為原始顏色（點擊還原），右側為目前顏色"
        root.addSubview(compareChip)

        hexLabel.font = .monospacedSystemFont(ofSize: 12, weight: .medium)
        hexLabel.textColor = .labelColor
        hexLabel.frame = NSRect(x: pad + 52, y: y + 5, width: 72, height: 16)
        root.addSubview(hexLabel)

        let sysBtn = NSButton(title: "系統調色盤…", target: self, action: #selector(openSystemColorPanel(_:)))
        sysBtn.bezelStyle = .rounded
        sysBtn.controlSize = .small
        sysBtn.frame = NSRect(x: W - pad - 92, y: y + 2, width: 92, height: 22)
        root.addSubview(sysBtn)
    }

    func present(slot: CustomThemeWindowController.ColorSlot, initialColor: NSColor, beside parentWindow: NSWindow?) {
        self.slot = slot
        window?.title = "調整顏色 — \(slot.title)"
        updateColor(initialColor, resetOriginal: true)

        if let panel = window, let parent = parentWindow {
            let pFrame = parent.frame
            let screen = parent.screen ?? NSScreen.main
            let bounds = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
            let gap: CGFloat = 10
            var x = pFrame.maxX + gap
            if x + panel.frame.width > bounds.maxX {
                x = max(bounds.minX, pFrame.minX - panel.frame.width - gap)
            }
            let y = min(max(bounds.minY, pFrame.maxY - panel.frame.height), bounds.maxY - panel.frame.height)
            panel.setFrameOrigin(NSPoint(x: x, y: y))
        }
        window?.orderFrontRegardless()
    }

    func updateColor(_ color: NSColor, resetOriginal: Bool) {
        let srgb = color.usingColorSpace(.sRGB) ?? color
        if resetOriginal {
            originalColor = srgb
        }
        var h: CGFloat = 0
        var s: CGFloat = 0
        var b: CGFloat = 0
        var a: CGFloat = 0
        srgb.getHue(&h, saturation: &s, brightness: &b, alpha: &a)
        // Preserve existing hue for pure grays/black/white so the hue bar doesn't jump to red.
        if s > 0.001 && b > 0.001 {
            hue = h
        }
        saturation = s
        brightness = b
        syncViews(color: srgb)
    }

    func closePicker() {
        let cp = NSColorPanel.shared
        cp.setTarget(nil)
        cp.setAction(nil)
        cp.orderOut(nil)
        window?.orderOut(nil)
    }

    func windowWillClose(_ notification: Notification) {
        let cp = NSColorPanel.shared
        cp.setTarget(nil)
        cp.setAction(nil)
        cp.orderOut(nil)
        onClose()
    }

    private func syncViews(color: NSColor) {
        sbCanvas.hue = hue
        sbCanvas.saturation = saturation
        sbCanvas.brightness = brightness
        sbCanvas.needsDisplay = true
        hueBar.hue = hue
        hueBar.needsDisplay = true
        compareChip.originalColor = originalColor
        compareChip.currentColor = color
        compareChip.needsDisplay = true
        hexLabel.stringValue = color.srgbHex
    }

    private func emitCurrentColor() {
        let color = currentColor
        syncViews(color: color)
        if NSColorPanel.shared.isVisible {
            NSColorPanel.shared.color = color
        }
        onColorChange(slot, color)
    }

    @objc private func quickChipClicked(_ sender: QuickColorChip) {
        updateColor(sender.chipColor, resetOriginal: false)
        if NSColorPanel.shared.isVisible {
            NSColorPanel.shared.color = sender.chipColor
        }
        onColorChange(slot, sender.chipColor)
    }

    @objc private func revertToOriginal(_ sender: Any?) {
        updateColor(originalColor, resetOriginal: false)
        if NSColorPanel.shared.isVisible {
            NSColorPanel.shared.color = originalColor
        }
        onColorChange(slot, originalColor)
    }

    @objc func openSystemColorPanel(_ sender: Any?) {
        let cp = NSColorPanel.shared
        cp.styleMask.insert(.nonactivatingPanel)
        cp.level = .popUpMenu
        cp.hidesOnDeactivate = false
        cp.isContinuous = true
        cp.showsAlpha = false
        cp.color = currentColor
        cp.setTarget(self)
        cp.setAction(#selector(systemColorPanelChanged(_:)))
        cp.orderFrontRegardless()
    }

    @objc private func systemColorPanelChanged(_ sender: NSColorPanel) {
        let picked = sender.color.usingColorSpace(.sRGB) ?? sender.color
        updateColor(picked, resetOriginal: false)
        onColorChange(slot, picked)
    }
}

private final class HSBCanvasView: NSView {
    var hue: CGFloat = 0.58
    var saturation: CGFloat = 0.7
    var brightness: CGFloat = 0.8
    var onChange: ((CGFloat, CGFloat) -> Void)?

    override var isFlipped: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func draw(_ dirtyRect: NSRect) {
        let path = NSBezierPath(roundedRect: bounds, xRadius: 7, yRadius: 7)
        NSGraphicsContext.saveGraphicsState()
        path.addClip()

        let pureHue = NSColor(calibratedHue: hue, saturation: 1, brightness: 1, alpha: 1)
        NSGradient(starting: .white, ending: pureHue)?.draw(in: bounds, angle: 0)
        NSGradient(starting: .clear, ending: .black)?.draw(in: bounds, angle: 90)

        let cx = saturation * bounds.width
        let cy = (1 - brightness) * bounds.height
        let handle = NSRect(x: cx - 6, y: cy - 6, width: 12, height: 12)
        NSColor.black.withAlphaComponent(0.55).setStroke()
        let outerRing = NSBezierPath(ovalIn: handle.insetBy(dx: -0.75, dy: -0.75))
        outerRing.lineWidth = 1.5
        outerRing.stroke()
        NSColor.white.setStroke()
        let innerRing = NSBezierPath(ovalIn: handle)
        innerRing.lineWidth = 2.0
        innerRing.stroke()
        NSGraphicsContext.restoreGraphicsState()

        NSColor.separatorColor.withAlphaComponent(0.45).setStroke()
        let border = NSBezierPath(roundedRect: bounds.insetBy(dx: 0.5, dy: 0.5), xRadius: 6.5, yRadius: 6.5)
        border.lineWidth = 0.75
        border.stroke()
    }

    override func mouseDown(with event: NSEvent) { handlePoint(convert(event.locationInWindow, from: nil)) }
    override func mouseDragged(with event: NSEvent) { handlePoint(convert(event.locationInWindow, from: nil)) }

    private func handlePoint(_ pt: NSPoint) {
        let s = min(max(pt.x / max(1, bounds.width), 0), 1)
        let b = min(max(1 - pt.y / max(1, bounds.height), 0), 1)
        saturation = s
        brightness = b
        needsDisplay = true
        onChange?(s, b)
    }
}

private final class HueSliderView: NSView {
    var hue: CGFloat = 0.58
    var onChange: ((CGFloat) -> Void)?

    override var isFlipped: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func draw(_ dirtyRect: NSRect) {
        let track = bounds.insetBy(dx: 0, dy: 2)
        let radius = track.height / 2
        let path = NSBezierPath(roundedRect: track, xRadius: radius, yRadius: radius)
        NSGraphicsContext.saveGraphicsState()
        path.addClip()
        let stops: [NSColor] = stride(from: 0.0, through: 1.0, by: 1.0 / 6.0).map {
            NSColor(calibratedHue: CGFloat($0), saturation: 1, brightness: 1, alpha: 1)
        }
        NSGradient(colors: stops)?.draw(in: track, angle: 0)
        NSGraphicsContext.restoreGraphicsState()

        NSColor.separatorColor.withAlphaComponent(0.4).setStroke()
        path.lineWidth = 0.75
        path.stroke()

        let thumbD: CGFloat = 14
        let usableW = max(1, bounds.width - thumbD)
        let tx = hue * usableW
        let thumbRect = NSRect(x: tx, y: floor((bounds.height - thumbD) / 2), width: thumbD, height: thumbD)
        let thumbColor = NSColor(calibratedHue: hue, saturation: 1, brightness: 1, alpha: 1)
        thumbColor.setFill()
        NSBezierPath(ovalIn: thumbRect).fill()
        NSColor.white.setStroke()
        let ring = NSBezierPath(ovalIn: thumbRect.insetBy(dx: 1, dy: 1))
        ring.lineWidth = 2.0
        ring.stroke()
        NSColor.black.withAlphaComponent(0.35).setStroke()
        let outer = NSBezierPath(ovalIn: thumbRect.insetBy(dx: 0.25, dy: 0.25))
        outer.lineWidth = 0.7
        outer.stroke()
    }

    override func mouseDown(with event: NSEvent) { handlePoint(convert(event.locationInWindow, from: nil)) }
    override func mouseDragged(with event: NSEvent) { handlePoint(convert(event.locationInWindow, from: nil)) }

    private func handlePoint(_ pt: NSPoint) {
        let thumbD: CGFloat = 14
        let usableW = max(1, bounds.width - thumbD)
        let h = min(max((pt.x - thumbD / 2) / usableW, 0), 0.9999)
        hue = h
        needsDisplay = true
        onChange?(h)
    }
}

private final class QuickColorChip: NSButton {
    let hex: String
    let chipColor: NSColor

    init(hex: String, color: NSColor) {
        self.hex = hex
        self.chipColor = color
        super.init(frame: .zero)
        isBordered = false
        title = ""
        toolTip = hex
    }

    required init?(coder: NSCoder) { fatalError("QuickColorChip is created in code") }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func draw(_ dirtyRect: NSRect) {
        let rect = bounds.insetBy(dx: 0.5, dy: 0.5)
        let path = NSBezierPath(roundedRect: rect, xRadius: 5, yRadius: 5)
        chipColor.withAlphaComponent(isHighlighted ? 0.78 : 1.0).setFill()
        path.fill()
        NSColor.labelColor.withAlphaComponent(0.24).setStroke()
        path.lineWidth = 0.7
        path.stroke()
    }
}

private final class ColorCompareChip: NSButton {
    var originalColor: NSColor = .systemBlue
    var currentColor: NSColor = .systemBlue

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        isBordered = false
        title = ""
    }

    required init?(coder: NSCoder) { fatalError("ColorCompareChip is created in code") }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func draw(_ dirtyRect: NSRect) {
        let rect = bounds.insetBy(dx: 0.5, dy: 0.5)
        let path = NSBezierPath(roundedRect: rect, xRadius: 5, yRadius: 5)
        NSGraphicsContext.saveGraphicsState()
        path.addClip()
        originalColor.setFill()
        NSRect(x: rect.minX, y: rect.minY, width: rect.width / 2, height: rect.height).fill()
        currentColor.setFill()
        NSRect(x: rect.midX, y: rect.minY, width: rect.width / 2, height: rect.height).fill()
        NSGraphicsContext.restoreGraphicsState()
        NSColor.labelColor.withAlphaComponent(0.28).setStroke()
        path.lineWidth = 0.75
        path.stroke()
    }
}

private final class FlippedView: NSView {
    override var isFlipped: Bool { true }
}

/// Subtle grouped container matching macOS System Settings cards.
private final class SettingsGroupCard: NSView {
    override var isFlipped: Bool { true }

    override func draw(_ dirtyRect: NSRect) {
        let path = NSBezierPath(roundedRect: bounds.insetBy(dx: 0.5, dy: 0.5), xRadius: 9, yRadius: 9)
        NSColor.labelColor.withAlphaComponent(0.035).setFill()
        path.fill()
        NSColor.separatorColor.withAlphaComponent(0.35).setStroke()
        path.lineWidth = 0.75
        path.stroke()
    }
}

/// Visual theme card button showing a dual-tone color swatch (background +
/// accent) and an unmistakable accent selection ring in both Light & Dark mode.
private final class ThemeSwatchButton: NSButton {
    let theme: PanelTheme
    var isSelectedTheme = false

    init(theme: PanelTheme, index: Int) {
        self.theme = theme
        super.init(frame: .zero)
        tag = index
        isBordered = false
        title = theme.displayName
    }

    required init?(coder: NSCoder) { fatalError("ThemeSwatchButton is created in code") }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func draw(_ dirtyRect: NSRect) {
        let rect = bounds.insetBy(dx: 1, dy: 1)
        let path = NSBezierPath(roundedRect: rect, xRadius: 7, yRadius: 7)
        if isSelectedTheme {
            NSColor.controlAccentColor.withAlphaComponent(0.16).setFill()
            path.fill()
            NSColor.controlAccentColor.setStroke()
            path.lineWidth = 1.75
            path.stroke()
        } else {
            NSColor.labelColor.withAlphaComponent(isHighlighted ? 0.11 : 0.05).setFill()
            path.fill()
            NSColor.separatorColor.withAlphaComponent(0.38).setStroke()
            path.lineWidth = 0.75
            path.stroke()
        }

        // Dual-tone circular swatch: background + accent (for minimalLine,
        // draw a crisp left accent stripe so it reads differently from system).
        let (bg, accent) = theme.swatchColors
        let d: CGFloat = 14
        let swRect = NSRect(x: 9, y: floor((bounds.height - d) / 2), width: d, height: d)
        NSGraphicsContext.saveGraphicsState()
        NSBezierPath(ovalIn: swRect).addClip()
        bg.setFill()
        swRect.fill()
        accent.setFill()
        if theme == .minimalLine {
            NSRect(x: swRect.minX, y: swRect.minY, width: 4.5, height: d).fill()
            accent.withAlphaComponent(0.22).setFill()
            NSRect(x: swRect.minX + 4.5, y: swRect.minY, width: d - 4.5, height: d).fill()
        } else {
            NSRect(x: swRect.midX, y: swRect.minY, width: d / 2, height: d).fill()
        }
        NSGraphicsContext.restoreGraphicsState()
        NSColor.labelColor.withAlphaComponent(0.28).setStroke()
        let ring = NSBezierPath(ovalIn: swRect.insetBy(dx: 0.35, dy: 0.35))
        ring.lineWidth = 0.7
        ring.stroke()

        let font = NSFont.systemFont(ofSize: 12, weight: isSelectedTheme ? .semibold : .regular)
        let attrs: [NSAttributedString.Key: Any] = [
            .font: font,
            .foregroundColor: NSColor.labelColor,
        ]
        let label = theme.displayName as NSString
        let sz = label.size(withAttributes: attrs)
        let tx = swRect.maxX + 6
        let ty = floor((bounds.height - sz.height) / 2)
        label.draw(at: NSPoint(x: tx, y: ty), withAttributes: attrs)
    }
}

private final class PreviewBackdropView: NSView {
    var darkBackdrop = true

    override func draw(_ dirtyRect: NSRect) {
        let top = darkBackdrop
            ? NSColor(srgbRed: 0.14, green: 0.17, blue: 0.21, alpha: 1)
            : NSColor(srgbRed: 0.90, green: 0.92, blue: 0.95, alpha: 1)
        let bottom = darkBackdrop
            ? NSColor(srgbRed: 0.09, green: 0.11, blue: 0.14, alpha: 1)
            : NSColor(srgbRed: 0.82, green: 0.85, blue: 0.89, alpha: 1)
        NSGradient(starting: top, ending: bottom)?.draw(in: bounds, angle: -90)
    }
}
