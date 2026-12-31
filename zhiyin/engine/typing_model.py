"""How likely the keys typed are for a candidate: which of its characters
were typed whole, and in which readings (tuning.TYPED_IN_FULL and
READING_PRIOR_WEIGHT describe both models)."""

import collections
import itertools
import math

import collision_stats as cs
from char_ngram import toneless

from . import tuning
from .zhuyin import TONE_SYMBOLS, has_tone


def reading_prior(lexicon, toned):
    """{character: {syllable: log prior}}: the log share of each of a
    character's readings among its uses in the lexicon's words, as described
    at READING_PRIOR_WEIGHT and STANDALONE_READINGS; 0 for every reading of a
    character no word uses. Syllables without their tones, or with them
    (`toned`), so that input with tones penalizes archaic tone-only readings
    (有=ㄧㄡˋ when typing ㄧㄡˋ)."""
    shown = str if toned else toneless
    prior = {}
    for char, rs in lexicon.readings.items():
        if len(char) != 1:
            continue
        use = lexicon.reading_use.get(char, {})
        shares = collections.Counter()
        for (syl,) in rs:
            shares[shown(syl)] += use.get(syl, 0)
        total = sum(shares.values())
        if char in tuning.STANDALONE_READINGS:
            alone = {shown(syl) for syl in tuning.STANDALONE_READINGS[char]}
            if toned:  # the first tone stands in for a neutral one; 得 is ㄉㄜˊ and 哪 is ㄋㄟˇ too
                alone |= {syl[:-1] + cs.TONE1 for syl in alone if syl.endswith("˙")}
                if char == "得":
                    alone |= {"ㄉㄜˊ"}
                elif char == "哪":
                    alone |= {"ㄋㄟˇ"}
            other = math.log(tuning.STANDALONE_OTHER_SHARE)
            prior[char] = {syl: 0.0 if syl in alone else other for syl in shares}
        elif total <= 0:
            prior[char] = {syl: 0.0 for syl in shares}
        else:
            smoothing = tuning.READING_PRIOR_SMOOTHING * total
            norm = total * (1 + tuning.READING_PRIOR_SMOOTHING * len(shares))
            prior[char] = {
                syl: max(math.log((n + smoothing) / norm), tuning.READING_PRIOR_FLOOR)
                for syl, n in shares.items()
            }
    return prior


class Alignment(collections.namedtuple("Alignment", "logp whole first_only part prior last_first_only")):
    """How typed keys split into a candidate's characters (align): logp, the
    log of the abbreviated typing model's product over the characters (see
    TYPED_IN_FULL); how many multi-symbol characters were typed whole, how many
    by their first symbol only, and by some of their symbols; the sum of the
    reading priors of the readings typed; and whether the last character so far
    was typed by its first symbol only."""

    def logp_of_keys(self):
        """log P(keys | the readings typed) under the typing model, plus
        READING_PRIOR_WEIGHT · their reading prior."""
        all_whole = self.first_only == 0 and self.part == 0
        but_last = self.first_only == 1 and self.part == 0 and self.last_first_only
        w_mf = getattr(tuning, "TYPED_MOSTLY_FULL", 0.0)
        w_ab = max(1e-6, 1.0 - tuning.TYPED_IN_FULL - tuning.TYPED_BUT_LAST - w_mf)
        p = (
            tuning.TYPED_IN_FULL * all_whole + tuning.TYPED_BUT_LAST * but_last
            + w_ab * math.exp(self.logp)
        )
        if w_mf > 0.0:
            p += w_mf * (
                (tuning.MOSTLY_FULL_WHOLE ** self.whole)
                * (tuning.MOSTLY_FULL_FIRST ** self.first_only)
                * (tuning.MOSTLY_FULL_PART ** self.part)
            )
        return math.log(p) + tuning.READING_PRIOR_WEIGHT * self.prior


def align(characters, typed):
    """The likeliest Alignment of the keys `typed` with a text's characters,
    or None if no split of the keys spells them. Each character is given as
    ({toneless syllable: its reading prior}, {toned syllable: its prior}),
    either of them None or empty when there is none: keys that end in a tone
    mark are read as one of the second, others as one of the first. It is
    typed by its first symbol, some of its symbols in order, or all of them.
    Likeliest by the logp plus ALIGNMENT_PRIOR_WEIGHT · the prior; the first
    found among equals."""
    log_first = math.log(1 - tuning.CHAR_WHOLE - tuning.CHAR_PART)
    log_whole = math.log(tuning.CHAR_WHOLE)
    log_part = math.log(tuning.CHAR_PART)
    prior_weight = tuning.ALIGNMENT_PRIOR_WEIGHT
    n = len(typed)
    best = {0: (0.0, Alignment(0.0, 0, 0, 0, 0.0, False))}  # keys used -> (merit, alignment so far)
    for plain, toned in characters:
        if not plain and not toned:
            return None
        reached = {}
        for start, (_, so_far) in best.items():
            if start >= n:
                continue
            first = typed[start]
            plain_here = [x for x in plain.items() if x[0][0] == first] if plain else []
            toned_here = [x for x in toned.items() if x[0][0] == first] if toned else []
            longest = max([len(syl) for syl, _ in plain_here + toned_here], default=0)
            for end in range(start + 1, min(start + longest, n) + 1):
                keys = typed[start:end]
                tone = keys[-1] in TONE_SYMBOLS
                for syl, syl_prior in toned_here if tone else plain_here:
                    whole = first_only = part = False  # how this character was typed
                    if keys == syl:
                        # A lone symbol leaves no choice of how much to type.
                        if len(syl) > 1:
                            log_typed, whole = log_whole, True
                        else:
                            log_typed = 0.0
                    elif end == start + 1:
                        log_typed, first_only = log_first, True
                    elif cs.is_subsequence(keys, syl):
                        log_typed, part = log_part, True
                    else:
                        continue
                    logp, prior = so_far.logp + log_typed, so_far.prior + syl_prior
                    merit = logp + prior_weight * prior
                    old = reached.get(end)
                    if old is None or merit > old[0]:
                        reached[end] = (merit, Alignment(
                            logp, so_far.whole + whole, so_far.first_only + first_only,
                            so_far.part + part, prior, first_only))
                if tone:
                    break  # a tone ends the syllable
        best = reached
        if not best:
            return None
    return best[n][1] if n in best else None


class TypingModel:
    """Scores keys against candidates, by the lexicon's readings."""

    def __init__(self, lexicon, prior, toned_prior):
        """`prior`, `toned_prior`: reading_prior() without and with tones."""
        self.lexicon = lexicon
        self._prior = prior
        self._toned_prior = toned_prior
        self._alignments = {}  # (word, typed) -> its alignment, while the readings stay
        self._version = lexicon.readings_version

    def logp(self, word, typed):
        """log P(toneless keys `typed` | word), plus the reading prior of the
        readings they spell."""
        alignment = self.alignment(word, typed)
        if alignment is None:
            # Neither the word's readings nor its characters' spell the keys:
            # as if every character was typed by its first symbol.
            product = 1 - tuning.TYPED_IN_FULL - tuning.TYPED_BUT_LAST
            return math.log(product * (1 - tuning.CHAR_WHOLE - tuning.CHAR_PART) ** len(word))
        return alignment.logp_of_keys()

    def prior_logp(self, word, typed):
        """READING_PRIOR_WEIGHT · the reading prior of the readings the keys
        `typed` spell for the word; 0 when no reading spells them. Under
        EXACT_SYLLABLE_PRIOR, also penalize partial/first-only abbreviations
        when mixed partial-tone keys match exact syllables."""
        alignment = self.alignment(word, typed)
        if alignment is None:
            return 0.0
        sc = tuning.READING_PRIOR_WEIGHT * alignment.prior
        if getattr(tuning, "EXACT_SYLLABLE_PRIOR", False):
            if alignment.part:
                sc -= getattr(tuning, "MIXED_TONE_PART_PENALTY", 1.2) * alignment.part
            if alignment.first_only:
                sc -= getattr(tuning, "MIXED_TONE_FIRST_PENALTY", 0.7) * alignment.first_only
        return sc

    def alignment(self, word, typed):
        """The Alignment of the keys `typed` that P(keys | word) takes, or
        None if none spells them.

        A text of 2+ characters is typed as its pieces (_pieces_readings): a
        piece of 2+ characters as one of its own readings, a single
        character in any of its readings. The characters of a piece of 2+
        carry no reading prior: within the word the reading is known, and
        how rarely a character alone has it (的 in 目的, 目的是) says nothing
        of the word. A single character's do (會 in 我會去). Of the
        combinations of the pieces' readings that spell the keys, the
        likeliest (logp_of_keys). If none does (銀行 for ㄧㄣㄒㄧㄥ, a join
        of 銀 and 行 then), or the text has no piece of 2+ characters, each
        character in any of its readings, with their priors."""
        if self._version != self.lexicon.readings_version or len(self._alignments) > tuning.ALIGNMENT_MEMO_LIMIT:
            self._alignments.clear()
            self._version = self.lexicon.readings_version
        key = (word, typed)
        if key in self._alignments:
            return self._alignments[key]
        toned = has_tone(typed)
        best = None
        for characters in self._pieces_readings(word, toned):
            alignment = align(characters, typed)
            if alignment is not None and (best is None or alignment.logp_of_keys() > best.logp_of_keys()):
                best = alignment
        if best is None:
            best = align([self._any_reading(char, toned) for char in word], typed)
        self._alignments[key] = best
        return best

    def can_spell(self, text, typed):
        """Whether the toneless keys `typed` can be `text` typed in readings
        of its own (_pieces_readings: a lexicon word's or a learned
        phrase's, else those of the lexicon words it is cut into, a single
        character in any of its readings), each character as its first
        symbol, some of its symbols or all of them. True for a text cut into
        single characters only: their readings are all their own."""
        combos = list(self._pieces_readings(text, toned=False))
        return not combos or any(align(characters, typed) is not None for characters in combos)

    def _any_reading(self, char, toned):
        return self._prior.get(char), self._toned_prior.get(char) if toned else None

    def _pieces_readings(self, text, toned):
        """align()'s characters for `text`, once per combination of the
        readings of its pieces of 2+ characters (Lexicon.cut; the first
        PHRASE_READINGS combinations). A character of such a piece has the one
        syllable the piece's reading gives it, at prior 0; a single-character
        piece, each of its readings with its prior. The pieces depend on the
        text alone, as the remembered alignment must: however it was joined.
        Nothing for a text with no piece of 2+ characters. `toned`: whether
        the keys to align have tones."""
        if len(text) < 2:
            return
        pieces = self.lexicon.cut(text)
        options = [
            dict.fromkeys(
                r if toned else tuple(map(toneless, r)) for r in self.lexicon.readings[piece]
            )
            for piece in pieces if len(piece) > 1
        ]
        if not options:
            return
        for combo in itertools.islice(itertools.product(*options), tuning.PHRASE_READINGS):
            readings = iter(combo)
            characters = []
            for piece in pieces:
                if len(piece) == 1:
                    characters.append(self._any_reading(piece, toned))
                elif toned:
                    characters += [({toneless(syl): 0.0}, {syl: 0.0}) for syl in next(readings)]
                else:
                    characters += [({syl: 0.0}, None) for syl in next(readings)]
            yield characters
