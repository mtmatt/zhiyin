import Cocoa

/// Visual theme for the macOS candidate and punctuation panel.
enum PanelTheme: String, CaseIterable {
    case system
    case minimalLine
    case zhiyinTeal
    case warmPaper
    case matcha
    case midnight
    case mocha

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
                panelCornerRadius: 10,
                selectionStyle: .pill,
                selectionFill: .selectedContentBackgroundColor,
                selectionAccent: .selectedContentBackgroundColor,
                selectionRadius: 6,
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
                selectionRadius: 6,
                selectedTextColor: .labelColor,
                selectedShortcutColor: .controlAccentColor,
                textColor: .labelColor,
                shortcutColor: .tertiaryLabelColor,
                footerColor: .secondaryLabelColor,
                separatorColor: NSColor.labelColor.withAlphaComponent(0.10)
            )
        case .zhiyinTeal:
            return Palette(
                appearanceName: .darkAqua,
                material: .hudWindow,
                backgroundTint: Self.srgb(0x0B2B27, alpha: 0.92),
                borderColor: Self.srgb(0xA9C4BD, alpha: 0.24),
                panelCornerRadius: 10,
                selectionStyle: .pill,
                selectionFill: Self.srgb(0x1D7A6C),
                selectionAccent: Self.srgb(0x1D7A6C),
                selectionRadius: 6,
                selectedTextColor: Self.srgb(0xF6FBF9),
                selectedShortcutColor: Self.srgb(0xF6FBF9, alpha: 0.80),
                textColor: Self.srgb(0xEAF4F1),
                shortcutColor: Self.srgb(0x8FB5AC),
                footerColor: Self.srgb(0x8FB5AC),
                separatorColor: Self.srgb(0xA9C4BD, alpha: 0.16)
            )
        case .warmPaper:
            return Palette(
                appearanceName: .aqua,
                material: .popover,
                backgroundTint: Self.srgb(0xFAF6EE, alpha: 0.96),
                borderColor: Self.srgb(0xDDD3C0, alpha: 0.92),
                panelCornerRadius: 10,
                selectionStyle: .pill,
                selectionFill: Self.srgb(0xC24D3A),
                selectionAccent: Self.srgb(0xC24D3A),
                selectionRadius: 6,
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
                panelCornerRadius: 10,
                selectionStyle: .pill,
                selectionFill: Self.srgb(0x3B6E4C),
                selectionAccent: Self.srgb(0x3B6E4C),
                selectionRadius: 6,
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
                panelCornerRadius: 10,
                selectionStyle: .pill,
                selectionFill: Self.srgb(0x2B6CF0),
                selectionAccent: Self.srgb(0x2B6CF0),
                selectionRadius: 6,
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
                panelCornerRadius: 10,
                selectionStyle: .pill,
                selectionFill: Self.srgb(0xCBA6F7),
                selectionAccent: Self.srgb(0xCBA6F7),
                selectionRadius: 6,
                selectedTextColor: Self.srgb(0x11111B),
                selectedShortcutColor: Self.srgb(0x11111B, alpha: 0.72),
                textColor: Self.srgb(0xCDD6F4),
                shortcutColor: Self.srgb(0x9399B2),
                footerColor: Self.srgb(0x9399B2),
                separatorColor: Self.srgb(0xCDD6F4, alpha: 0.12)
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

        chromeView.autoresizingMask = [.width, .height]
        listView.autoresizingMask = [.width, .height]
        effectView.addSubview(chromeView)
        effectView.addSubview(listView)
        panel.contentView = effectView

        configureTheme(theme)
    }

    func applyTheme(_ newTheme: PanelTheme) {
        guard newTheme != theme else { return }
        configureTheme(newTheme)
    }

    private func configureTheme(_ newTheme: PanelTheme) {
        theme = newTheme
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
        let sizeChanged = chromeView.frame.size != size
        if sizeChanged {
            chromeView.frame = NSRect(origin: .zero, size: size)
            chromeView.needsDisplay = true
        }
        listView.frame = NSRect(origin: .zero, size: size)
        listView.needsDisplay = true

        present(size: size, caret: caret)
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
        chromeView.frame = NSRect(x: 0, y: 0, width: width, height: totalHeight)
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
        present(size: NSSize(width: width, height: totalHeight), caret: caret)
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
        if panel.frame != newFrame {
            panel.setFrame(newFrame, display: false)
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

/// Draws the optional custom background tint and crisp rounded border inside
/// the panel's current effective appearance (handles Light/Dark mode cleanly).
private final class PanelChromeView: NSView {
    var palette: PanelTheme.Palette = PanelTheme.system.palette

    override func draw(_ dirtyRect: NSRect) {
        let radius = palette.panelCornerRadius
        if let tint = palette.backgroundTint {
            tint.setFill()
            NSBezierPath(roundedRect: bounds, xRadius: radius, yRadius: radius).fill()
        }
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
    private static let padX: CGFloat = 6
    private static let padY: CGFloat = 6
    private static let rowHeight: CGFloat = 28
    private static let rowGap: CGFloat = 1
    private static let footerGap: CGFloat = 4
    private static let footerHeight: CGFloat = 18
    private static let shortcutInset: CGFloat = 8
    private static let shortcutGap: CGFloat = 6
    private static let rightInset: CGFloat = 10
    private static let minWidth: CGFloat = 112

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
                        y: rowRect.minY + 5,
                        width: 3,
                        height: rowRect.height - 10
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
