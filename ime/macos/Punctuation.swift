/// The selected text and the explanation shown beside it are deliberately separate.
/// In particular, a full-width space inserts just U+3000, never its name.
struct Punctuation: Equatable {
    let text: String
    let name: String

    static let primary = [
        "<": "，", ">": "。", "?": "？", "!": "！", ":": "：", "\"": "、", "\\": "、",
        "[": "「", "]": "」", "{": "『", "}": "』", "(": "（", ")": "）",
    ]
    private static let alternatives = [
        "，": ["、", "　", "《", "〈", "＜"],
        "。": ["⋯⋯", "　", "・", "·", "．", "》", "〉", "＞"],
        "？": ["/", "／", "÷"], "！": ["１"], "：": ["；"], "、": ["\\", "＼", "｜"],
        "「": ["『", "【", "〖", "〔", "［", "｛"], "」": ["』", "】", "〗", "〕", "］", "｝"],
        "『": ["「", "【", "〖", "〔", "［", "｛"], "』": ["」", "】", "〗", "〕", "］", "｝"],
        "（": ["９"], "）": ["０"],
    ]
    private static let names = [
        "，": "全形逗號", "、": "頓號", "　": "全形空格", "《": "左雙書名號", "〈": "左書名號", "＜": "全形小於",
        "。": "句號", "⋯⋯": "刪節號", "・": "全形間隔號", "·": "間隔號", "．": "全形西式句點",
        "》": "右雙書名號", "〉": "右書名號", "＞": "全形大於", "？": "全形問號", "！": "全形驚嘆號",
        "：": "全形冒號", "；": "全形分號", "／": "全形斜線", "/": "斜線", "÷": "除號",
        ",": "半形逗號", "<": "半形小於", ".": "半形句點", ">": "半形大於", ":": "半形冒號", "?": "半形問號",
        "\"": "半形雙引號", "“": "左彎引號", "”": "右彎引號",
        "\\": "反斜線", "＼": "全形反斜線", "｜": "全形豎線", "「": "左引號", "」": "右引號",
        "『": "左雙引號", "』": "右雙引號", "【": "左方頭括號", "】": "右方頭括號",
        "〖": "左空心方頭括號", "〗": "右空心方頭括號", "〔": "左六角括號", "〕": "右六角括號",
        "［": "全形左中括號", "］": "全形右中括號", "｛": "全形左大括號", "｝": "全形右大括號",
        "（": "全形左括號", "）": "全形右括號", "１": "全形數字一", "９": "全形數字九", "０": "全形數字零",
    ]

    /// The half-width marks a key offers besides, its own first: what it types
    /// in English and code. Quotes have more, in `quotes`.
    private static let halfWidth = [
        "<": ["<", ","], ">": [">", "."], ":": [":"], "?": ["?"], "\"": ["\""], "\\": ["\\"],
    ]
    private static let quotes = ["、", "\"", "“", "”", "「", "」"]

    /// What a key offers, the likeliest first: its full-width mark, or after
    /// English text or code its half-width one.
    static func candidates(forKey key: String, afterEnglish: Bool) -> [Punctuation] {
        guard let first = primary[key] else { return [] }
        let usual = key == "\"" ? quotes.map(named) : candidates(for: first)
        let extra = (halfWidth[key] ?? []).map(named)
        guard afterEnglish, let own = extra.first else { return usual + extra.filter { !usual.contains($0) } }
        return [own] + (usual + extra.dropFirst()).filter { $0 != own }
    }

    /// Whether `text`, what precedes the cursor, ends in English, a number or
    /// code: two or more ASCII characters with a letter or digit among them
    /// since the last Chinese one, spaces aside, on this line. A single one is
    /// as likely a label in Chinese (選項 A：).
    static func isEnglish(_ text: String) -> Bool {
        let run = text.reversed().prefix { $0.isASCII && !$0.isNewline }.filter { !$0.isWhitespace }
        return run.count >= 2 && run.contains { $0.isLetter || $0.isNumber }
    }

    static func candidates(for first: String) -> [Punctuation] {
        let rest = alternatives[first] ?? []
        return ([first] + rest).map(named)
    }

    private static func named(_ mark: String) -> Punctuation {
        Punctuation(text: mark, name: names[mark] ?? mark)
    }
}
