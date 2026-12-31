import UIKit

protocol KeyboardViewDelegate: AnyObject {
    func keyboardView(_ view: KeyboardView, didTap action: KeyAction)
    /// Delete is held down: called again and again until it returns false.
    func keyboardViewShouldRepeatDelete(_ view: KeyboardView) -> Bool
    /// Readies the button that switches keyboards, which only the input view
    /// controller can do.
    func keyboardView(_ view: KeyboardView, configureNextKeyboardButton button: UIButton)
}

/// The keys of one plane. Touches are handled here rather than by each key, so
/// that the gaps between keys belong to the nearest one, and a second finger
/// down types the first one's key, as fast typing needs.
final class KeyboardView: UIView {
    weak var delegate: KeyboardViewDelegate?

    /// What the Return key says.
    var enterTitle = "換行" { didSet { if enterTitle != oldValue { updateTitles() } } }
    /// While a word is being typed Space is the first tone.
    var spaceTitle = "空白" { didSet { if spaceTitle != oldValue { updateTitles() } } }
    var shift = Shift.off { didSet { if shift != oldValue { updateTitles() } } }

    enum Shift { case off, once, locked }

    private var layout = KeyboardLayout(rows: [])
    private var keyViews: [[KeyView]] = []
    private var nextKeyboardButton: UIButton?
    private var pressed: [UITouch: KeyView] = [:]
    private var deleteTimer: Timer?

    private static let repeatDelay = 0.4
    private static let repeatInterval = 0.08

    override init(frame: CGRect) {
        super.init(frame: frame)
        isMultipleTouchEnabled = true
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("not used from a nib") }

    func show(_ layout: KeyboardLayout) {
        cancelTouches()
        self.layout = layout
        keyViews.joined().forEach { $0.removeFromSuperview() }
        nextKeyboardButton?.removeFromSuperview()
        nextKeyboardButton = nil
        keyViews = layout.rows.map { row in
            row.map { key in
                let view = KeyView(action: key.action)
                view.onActivate = { [weak self] in
                    guard let self else { return }
                    self.delegate?.keyboardView(self, didTap: key.action)
                }
                addSubview(view)
                if key.action == .nextKeyboard { addNextKeyboardButton() }
                return view
            }
        }
        updateTitles()
        // At once: a finger already on its way needs to know what it hits.
        setNeedsLayout()
        layoutIfNeeded()
    }

    /// The system's own control needs a real button to follow its touches; it
    /// covers its key, which only draws it.
    private func addNextKeyboardButton() {
        let button = UIButton(type: .custom)
        button.accessibilityLabel = "下一個鍵盤"
        delegate?.keyboardView(self, configureNextKeyboardButton: button)
        addSubview(button)
        nextKeyboardButton = button
    }

    private func updateTitles() {
        for view in keyViews.joined() { view.show(face(of: view.action)) }
    }

    private func face(of action: KeyAction) -> KeyView.Face {
        switch action {
        case .zhuyin(let symbol, _): return .text(symbol)
        case .character("　"): return .label("全形\n空格")
        case .character(let text): return .text(shift == .off ? text : text.uppercased())
        case .mark(let key, _): return .text(Punctuation.primary[key] ?? key)
        case .space: return .label(spaceTitle)
        case .enter: return .label(enterTitle)
        case .delete: return .image("delete.left", "刪除")
        case .nextKeyboard: return .image("globe", "下一個鍵盤")
        case .shift:
            switch shift {
            case .off: return .image("shift", "大寫")
            case .once: return .image("shift.fill", "大寫，開")
            case .locked: return .image("capslock.fill", "大寫鎖定")
            }
        case .plane(.zhuyin): return .label("注音")
        case .plane(.english): return .label("英文")
        case .plane(.punctuation): return .label("標點")
        case .plane(.symbols): return .label("#+=")
        }
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        guard !keyViews.isEmpty else { return }
        let height = bounds.height / CGFloat(keyViews.count)
        for (index, (keys, views)) in zip(layout.rows, keyViews).enumerated() {
            let rowWidth = keys.reduce(0) { $0 + $1.width }
            // The last row always spans the keyboard.
            let unit = bounds.width / (index == keyViews.count - 1 ? rowWidth : layout.columns)
            var x = (bounds.width - unit * rowWidth) / 2
            for (key, view) in zip(keys, views) {
                view.frame = CGRect(x: x, y: CGFloat(index) * height, width: unit * key.width, height: height)
                if key.action == .nextKeyboard { nextKeyboardButton?.frame = view.frame }
                x += unit * key.width
            }
        }
    }

    // MARK: - Touches

    private func keyView(at point: CGPoint) -> KeyView? {
        guard bounds.insetBy(dx: -8, dy: -8).contains(point) else { return nil }
        func distance(_ view: KeyView) -> CGFloat {
            let dx = max(view.frame.minX - point.x, 0, point.x - view.frame.maxX)
            let dy = max(view.frame.minY - point.y, 0, point.y - view.frame.maxY)
            return dx * dx + dy * dy
        }
        return keyViews.joined().filter { $0.action != .nextKeyboard }.min { distance($0) < distance($1) }
    }

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        for touch in touches {
            pressed.keys.forEach(finish)
            guard let view = keyView(at: touch.location(in: self)) else { continue }
            press(view, by: touch)
            if view.action == .delete {
                pressed[touch] = nil  // it acts at once, not when let go
                delegate?.keyboardView(self, didTap: .delete)
                startRepeatingDelete()
            }
        }
    }

    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
        for touch in touches {
            guard let old = pressed[touch], let new = keyView(at: touch.location(in: self)), new !== old,
                  new.action != .delete
            else { continue }
            old.isPressed = false
            press(new, by: touch)
        }
    }

    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        touches.forEach(finish)
        stopDeleting()
    }

    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) {
        cancelTouches()
    }

    private func press(_ view: KeyView, by touch: UITouch) {
        view.isPressed = true
        pressed[touch] = view
    }

    private func finish(_ touch: UITouch) {
        guard let view = pressed.removeValue(forKey: touch) else { return }
        view.isPressed = false
        delegate?.keyboardView(self, didTap: view.action)
    }

    private func cancelTouches() {
        pressed.values.forEach { $0.isPressed = false }
        pressed = [:]
        stopDeleting()
    }

    private func startRepeatingDelete() {
        deleteTimer?.invalidate()
        let timer = Timer(timeInterval: Self.repeatInterval, repeats: true) { [weak self] _ in
            guard let self, self.delegate?.keyboardViewShouldRepeatDelete(self) == true else {
                self?.stopDeleting()
                return
            }
        }
        timer.fireDate = Date(timeIntervalSinceNow: Self.repeatDelay)
        RunLoop.main.add(timer, forMode: .common)
        deleteTimer = timer
    }

    private func stopDeleting() {
        deleteTimer?.invalidate()
        deleteTimer = nil
        keyViews.joined().first { $0.action == .delete }?.isPressed = false
    }
}

/// A key as drawn: a rounded rectangle with a title inside its share of the grid.
private final class KeyView: UIView {
    enum Face: Equatable {
        /// What the key types.
        case text(String)
        /// What the key does, in smaller type.
        case label(String)
        /// An SF Symbol, and how VoiceOver reads it.
        case image(String, String)
    }

    let action: KeyAction
    var onActivate: (() -> Void)?
    var isPressed = false { didSet { if isPressed != oldValue { updateColor() } } }

    private let cap = UIView()
    private var content: UIView?
    private var face: Face?

    init(action: KeyAction) {
        self.action = action
        super.init(frame: .zero)
        isUserInteractionEnabled = false  // KeyboardView handles the touches
        cap.layer.cornerRadius = 5
        addSubview(cap)
        updateColor()
        // The button over it speaks for the key to the next keyboard.
        isAccessibilityElement = action != .nextKeyboard
        accessibilityTraits = .keyboardKey
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("not used from a nib") }

    override func accessibilityActivate() -> Bool {
        onActivate?()
        return true
    }

    func show(_ face: Face) {
        guard face != self.face else { return }
        self.face = face
        content?.removeFromSuperview()
        let view: UIView
        switch face {
        case .text(let text), .label(let text):
            let label = UILabel()
            label.text = text
            label.textAlignment = .center
            label.adjustsFontSizeToFitWidth = true
            label.minimumScaleFactor = 0.6
            if case .text = face {
                label.font = .systemFont(ofSize: 21)
            } else {
                label.font = .systemFont(ofSize: 14)
                label.numberOfLines = 2
            }
            accessibilityLabel = text.replacingOccurrences(of: "\n", with: "")
            view = label
        case .image(let name, let spoken):
            let image = UIImageView(image: UIImage(systemName: name))
            image.tintColor = .label
            image.contentMode = .center
            accessibilityLabel = spoken
            view = image
        }
        cap.addSubview(view)
        content = view
        setNeedsLayout()
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        cap.frame = bounds.insetBy(dx: 2.5, dy: bounds.height < 40 ? 2.5 : 4)
        content?.frame = cap.bounds.insetBy(dx: 1, dy: 0)
    }

    private var isTypingKey: Bool {
        switch action {
        case .zhuyin, .character, .mark, .space: return true
        default: return false
        }
    }

    private func updateColor() {
        cap.backgroundColor = isTypingKey != isPressed ? .typingKey : .functionKey
    }
}

private extension UIColor {
    static let typingKey = UIColor { $0.userInterfaceStyle == .dark ? UIColor(white: 0.42, alpha: 1) : .white }
    static let functionKey = UIColor {
        $0.userInterfaceStyle == .dark ? UIColor(white: 0.27, alpha: 1) : UIColor(red: 0.67, green: 0.69, blue: 0.73, alpha: 1)
    }
}
