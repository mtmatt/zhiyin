/// The Zhuyin of the word being typed. `rawKeys` are the same keys as on a
/// computer keyboard, one for each symbol: the engine finds English words
/// typed between Zhuyin in them.
struct ComposingBuffer: Equatable {
    /// Up to about 38 toned characters, as on macOS.
    static let maximumLength = 120
    static let tones: Set<String> = ["ˇ", "ˋ", "ˊ", "˙", "ˉ"]

    private(set) var symbols: [String] = []
    private(set) var rawKeys: [String] = []

    var isEmpty: Bool { symbols.isEmpty }
    var text: String { symbols.joined() }
    var rawText: String { rawKeys.joined() }

    /// Adds a symbol. False when there is no room, or when a tone would come
    /// first: it ends a syllable.
    mutating func append(_ symbol: String, rawKey: String) -> Bool {
        guard symbols.count < Self.maximumLength, !(isEmpty && Self.tones.contains(symbol)) else { return false }
        symbols.append(symbol)
        rawKeys.append(rawKey)
        return true
    }

    mutating func deleteLast() {
        _ = symbols.popLast()
        _ = rawKeys.popLast()
    }

    /// Removes the symbols that `prefix` was ranked for, now committed. What
    /// was typed after them stays, except tones left with no syllable to end.
    /// Everything goes when the buffer no longer begins with `prefix`.
    mutating func removePrefix(_ prefix: String) {
        var rest = prefix[...]
        var count = 0
        while !rest.isEmpty, count < symbols.count, rest.hasPrefix(symbols[count]) {
            rest = rest.dropFirst(symbols[count].count)
            count += 1
        }
        if !rest.isEmpty { count = symbols.count }
        while count < symbols.count, Self.tones.contains(symbols[count]) { count += 1 }
        symbols.removeFirst(count)
        rawKeys.removeFirst(count)
    }

    mutating func clear() {
        symbols = []
        rawKeys = []
    }
}
