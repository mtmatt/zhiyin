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
        drawText(
            String(tag + 1),
            x: 9 + accentExtra,
            font: .monospacedDigitSystemFont(ofSize: 9, weight: .regular),
            color: numColor
        )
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

    private let bgWell = NSColorWell()
    private let borderWell = NSColorWell()
    private let selectionWell = NSColorWell()
    private let selectedTextWell = NSColorWell()
    private let textWell = NSColorWell()
    private let mutedWell = NSColorWell()
    private let statusLabel = NSTextField(labelWithString: "")

    init(
        initialTheme: PanelTheme,
        initialConfig: CustomThemeConfig,
        onSelectTheme: @escaping (PanelTheme) -> Void
    ) {
        self.selectedTheme = initialTheme
        self.config = initialTheme == .custom ? initialConfig : CustomThemeConfig.fromPreset(initialTheme)
        self.onSelectTheme = onSelectTheme

        let win = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 452, height: 642),
            styleMask: [.titled, .closable, .utilityWindow, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        win.title = "知音 — 候選視窗風格"
        win.level = .floating
        win.hidesOnDeactivate = false
        win.isFloatingPanel = true
        win.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        win.isReleasedWhenClosed = false
        win.center()

        super.init(window: win)
        win.delegate = self
        buildUI(in: win)
        syncThemeButtons()
        syncControlsFromConfig()
        refreshPreview()
    }

    required init?(coder: NSCoder) { fatalError("CustomThemeWindowController is created in code") }

    func showEditor(currentTheme: PanelTheme) {
        selectedTheme = currentTheme
        config = currentTheme == .custom ? CustomThemeStore.load() : CustomThemeConfig.fromPreset(currentTheme)
        syncThemeButtons()
        syncControlsFromConfig()
        refreshPreview()
        window?.center()
        let cp = NSColorPanel.shared
        cp.level = .popUpMenu
        cp.hidesOnDeactivate = false
        window?.orderFrontRegardless()
        window?.makeKey()
    }

    func windowWillClose(_ notification: Notification) {
        NSColorPanel.shared.orderOut(nil)
    }

    private func buildUI(in win: NSWindow) {
        let root = FlippedView(frame: win.contentView?.bounds ?? .zero)
        root.autoresizingMask = [.width, .height]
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

        // 2x3 Color wells grid
        let wells: [(String, NSColorWell)] = [
            ("背景顏色", bgWell), ("邊框顏色", borderWell),
            ("選取反白", selectionWell), ("選取文字", selectedTextWell),
            ("候選文字", textWell), ("快捷鍵／頁碼", mutedWell),
        ]
        let colGap: CGFloat = 20
        let colW: CGFloat = floor((cInnerW - colGap) / 2)
        for (idx, pair) in wells.enumerated() {
            let col = idx % 2
            let row = idx / 2
            let x = cPadX + CGFloat(col) * (colW + colGap)
            let wy = cy + CGFloat(row) * 30
            let lbl = NSTextField(labelWithString: pair.0)
            lbl.font = .systemFont(ofSize: 12)
            lbl.textColor = .labelColor
            lbl.frame = NSRect(x: x, y: wy + 4, width: colW - 50, height: 16)
            card.addSubview(lbl)
            let well = pair.1
            well.frame = NSRect(x: x + colW - 44, y: wy, width: 44, height: 24)
            well.target = self
            well.action = #selector(colorChanged(_:))
            card.addSubview(well)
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

        bgWell.color = NSColor.fromHex(config.backgroundColor) ?? .black
        bgWell.isEnabled = !config.useSystemGlass
        borderWell.color = NSColor.fromHex(config.borderColor) ?? .gray
        selectionWell.color = NSColor.fromHex(config.selectionColor) ?? .systemBlue
        selectedTextWell.color = NSColor.fromHex(config.selectedTextColor) ?? .white
        textWell.color = NSColor.fromHex(config.textColor) ?? .labelColor
        mutedWell.color = NSColor.fromHex(config.mutedColor) ?? .secondaryLabelColor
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
        bgWell.isEnabled = !next.useSystemGlass
        alphaLabel.stringValue = "\(Int(round(next.backgroundAlpha * 100)))%"
        radiusLabel.stringValue = "\(Int(round(next.cornerRadius))) pt"
        commitCustomConfig(next, message: "已即時儲存至 theme.json")
    }

    @objc private func colorChanged(_ sender: NSColorWell) {
        let cp = NSColorPanel.shared
        cp.level = .popUpMenu
        cp.hidesOnDeactivate = false
        cp.orderFrontRegardless()
        var next = config
        next.backgroundColor = bgWell.color.srgbHex
        next.borderColor = borderWell.color.srgbHex
        next.selectionColor = selectionWell.color.srgbHex
        next.selectedTextColor = selectedTextWell.color.srgbHex
        next.textColor = textWell.color.srgbHex
        next.mutedColor = mutedWell.color.srgbHex
        commitCustomConfig(next, message: "已即時儲存至 theme.json")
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
        window?.close()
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
