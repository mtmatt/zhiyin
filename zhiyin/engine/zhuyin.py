"""The keyboard, and how typed symbols split into characters."""

import collision_stats as cs

# Standard Dachen (大千) layout. Space is the first tone.
DACHEN = {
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
    "-": "ㄦ", " ": cs.TONE1,
}
KEY_OF = {sym: key for key, sym in DACHEN.items()}
TONE_SYMBOLS = set(cs.TONE_MARKS + cs.TONE1)
INITIALS = tuple("ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙ")
MEDIALS = tuple("ㄧㄨㄩ")
_CATEGORY = {**dict.fromkeys(INITIALS, 0), **dict.fromkeys(MEDIALS, 1), **dict.fromkeys(TONE_SYMBOLS, 3)}


def category(sym):
    """Position class inside a syllable: initial (0) < medial < final < tone (3)."""
    return _CATEGORY.get(sym, 2)


def has_tone(symbols):
    """Whether any of the typed symbols is a tone mark."""
    return any(sym in TONE_SYMBOLS for sym in symbols)


def segmentations(symbols, limit=256, valid_groups=None):
    """Ways to split typed symbols into per-character groups, with their cost.

    A symbol joins the current group only if it comes later in a syllable than
    the group's last symbol (initial < medial < final < tone); a tone mark
    never starts a group. ㄨㄛˇㄇ → (ㄨㄛˇ, ㄇ) or (ㄨ, ㄛˇ, ㄇ). When
    `valid_groups` (set of legal toneless syllable subsequences) is provided,
    impossible Mandarin combinations (such as ㄗㄧ, ㄍㄧ, ㄓㄧ, ㄐㄨ) never
    join into a single group.

    When a tone was typed (the user is spelling syllables out), the cost
    counts the symbols that could have joined the previous group but start a
    new one instead, so extra symbols read first as more of the character
    before (ㄍㄣˉ is 跟 before 感恩). Without a tone the splits cost the same
    and the ranking decides: ㄇㄧ must find 沒有 as readily as 米 (measured
    from the IME log: with the cost, abbreviations like ㄇㄧ, ㄌㄨ, ㄊㄢ put
    沒有, 另外, 圖案 past the first page). Returns [(groups, cost)].
    """
    out = []
    if symbols and (
        category(symbols[0]) == 3
        or any(category(a) == 3 and category(b) == 3 for a, b in zip(symbols, symbols[1:]))
    ):
        return out
    spelled_out = has_tone(symbols)

    def walk(i, groups, cost):
        if len(out) >= limit:
            return
        if i == len(symbols):
            out.append((tuple(groups), cost))
            return
        sym = symbols[i]
        can_join = bool(groups) and category(sym) > category(groups[-1][-1])
        if can_join and valid_groups is not None and category(sym) != 3:
            if (groups[-1] + sym) not in valid_groups:
                can_join = False
        if can_join:
            walk(i + 1, groups[:-1] + [groups[-1] + sym], cost)
        if category(sym) != 3:
            walk(i + 1, groups + [sym], cost + (can_join and spelled_out))

    walk(0, [], 0)
    # Fewer characters first among equal costs: the first few splits (word
    # joins use 16) stay the plausible ones when typing without tones.
    return sorted(out, key=lambda x: (x[1], len(x[0])))
