/// What a key does.
enum KeyAction: Hashable {
    /// A Zhuyin symbol, and the key it is on a computer keyboard.
    case zhuyin(String, rawKey: String)
    /// Inserted as it is; letters follow Shift.
    case character(String)
    /// A mark of `Punctuation.primary`, by its key there, with others to choose
    /// from. After English its half-width form comes first.
    case mark(String, halfWidth: String)
    /// The first tone while a word is being typed, otherwise a space.
    case space
    case delete
    case enter
    case shift
    case plane(KeyboardPlane)
    /// The system's key to the next keyboard, a tap, or a list of them, held.
    case nextKeyboard
}

/// One set of keys; the keyboard shows one at a time.
enum KeyboardPlane {
    case zhuyin, english, punctuation, symbols
}

struct Key {
    let action: KeyAction
    /// Relative to a letter key.
    var width = 1.0
}

/// The rows of a plane. A row narrower than the widest is centered.
struct KeyboardLayout {
    let rows: [[Key]]

    var columns: Double { rows.map { $0.reduce(0) { $0 + $1.width } }.max() ?? 1 }

    static func layout(for plane: KeyboardPlane, needsNextKeyboardKey: Bool) -> KeyboardLayout {
        let rows: [[Key]]
        switch plane {
        case .zhuyin:
            rows = zhuyinRows + [bottomRow([(.plane(.punctuation), 1.2), (.plane(.english), 1.2)],
                                           before: .mark("<", halfWidth: ","), after: .mark(">", halfWidth: "."), needsNextKeyboardKey)]
        case .english:
            let last = [Key(action: .shift, width: 1.5)] + characters("zxcvbnm") + [Key(action: .delete, width: 1.5)]
            rows = [characters("qwertyuiop"), characters("asdfghjkl"), last,
                    bottomRow([(.plane(.symbols), 1.2), (.plane(.zhuyin), 1.2)],
                              before: .character(","), after: .character("."), needsNextKeyboardKey)]
        case .punctuation:
            let last = [Key(action: .plane(.symbols), width: 1.5)] + characters("—～…·％＋＝")
                + [Key(action: .delete, width: 1.5)]
            rows = [characters("1234567890"), characters("，。、？！：；「」　"), characters("『』（）【】《》〈〉"), last,
                    bottomRow([(.plane(.zhuyin), 1.2), (.plane(.english), 1.2)],
                              before: nil, after: nil, needsNextKeyboardKey)]
        case .symbols:
            let last = [Key(action: .plane(.punctuation), width: 1.5)] + characters(".,?!'%=")
                + [Key(action: .delete, width: 1.5)]
            rows = [characters("1234567890"), characters("-/:;()$&@\""), characters("[]{}#^*+_~"), last,
                    bottomRow([(.plane(.zhuyin), 1.2), (.plane(.english), 1.2)],
                              before: nil, after: nil, needsNextKeyboardKey)]
        }
        return KeyboardLayout(rows: rows)
    }

    /// The 41 keys of the Dachen (大千) layout, each where it is on a computer
    /// keyboard, by the key it is there.
    private static let zhuyinRows: [[Key]] = {
        let rows = [
            zip("1234567890-", "ㄅㄉˇˋㄓˊ˙ㄚㄞㄢㄦ"),
            zip("qwertyuiop", "ㄆㄊㄍㄐㄔㄗㄧㄛㄟㄣ"),
            zip("asdfghjkl;", "ㄇㄋㄎㄑㄕㄘㄨㄜㄠㄤ"),
            zip("zxcvbnm,./", "ㄈㄌㄏㄒㄖㄙㄩㄝㄡㄥ"),
        ].map { row in row.map { Key(action: .zhuyin(String($1), rawKey: String($0))) } }
        return rows.dropLast() + [rows[3] + [Key(action: .delete)]]
    }()

    private static func characters(_ text: String) -> [Key] {
        text.map { Key(action: .character(String($0))) }
    }

    private static func bottomRow(
        _ planes: [(KeyAction, Double)], before: KeyAction?, after: KeyAction?, _ needsNextKeyboardKey: Bool
    ) -> [Key] {
        var row = planes.map { Key(action: $0.0, width: $0.1) }
        if needsNextKeyboardKey { row.insert(Key(action: .nextKeyboard, width: 1.1), at: 1) }
        let sides = [before, after].map { $0.map { [Key(action: $0)] } ?? [] }
        let enter = Key(action: .enter, width: 1.7)
        // Space takes what the other keys leave of ten columns.
        let used = (row + sides[0] + sides[1] + [enter]).reduce(0) { $0 + $1.width }
        return row + sides[0] + [Key(action: .space, width: 10 - used)] + sides[1] + [enter]
    }
}
