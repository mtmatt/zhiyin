"""The words the engine knows, the readings they are typed by, and which of
them match typed symbols."""

import collections
import itertools
import math
import os

import collision_stats as cs
from char_ngram import toneless
from lm import make_segmenter

from . import tuning
from .paths import DOMAIN, LEXICON, MODERN

MEMO_LIMIT = 20_000  # typed groups whose matches are remembered


def load_lexicon(modern_weight=None, domain_weight=None):
    """(occ, readings): McBopomofo's lexicon, with the modern words and
    counts merged in when MODERN holds both files (see tuning.MODERN_WEIGHT),
    plus optional additive multi-domain terminology from DOMAIN."""
    occ = cs.load_occ(os.path.join(LEXICON, "phrase.occ"))
    readings = cs.load_readings(
        os.path.join(LEXICON, "BPMFMappings.txt"), os.path.join(LEXICON, "BPMFBase.txt")
    )
    weight = tuning.MODERN_WEIGHT if modern_weight is None else modern_weight
    lexicon_path = os.path.join(MODERN, "lexicon.txt")
    counts_path = os.path.join(MODERN, "counts.occ")
    if weight > 0 and os.path.exists(lexicon_path) and os.path.exists(counts_path):
        for word, rs in cs.load_readings(lexicon_path, None).items():
            if word not in readings:
                readings[word] = rs
        modern = cs.load_occ(counts_path)
        scale = weight * sum(c for c in occ.values() if c > 0) / max(1, sum(modern.values()))
        for word, c in modern.items():
            occ[word] = occ.get(word, 0) + c * scale
    if domain_weight is None:
        d_weight = 0.0 if (modern_weight is not None and modern_weight <= 0) else tuning.DOMAIN_WEIGHT
    else:
        d_weight = domain_weight
    dom_lex = os.path.join(DOMAIN, "lexicon.txt")
    dom_occ = os.path.join(DOMAIN, "counts.occ")
    if d_weight > 0 and os.path.exists(dom_lex) and os.path.exists(dom_occ):
        for word, rs in cs.load_readings(dom_lex, None).items():
            if word not in readings:
                readings[word] = rs
        for word, c in cs.load_occ(dom_occ).items():
            if word not in occ:
                occ[word] = c * d_weight
    # Key both by the same strings: each file read made its own.
    names = {word: word for word in readings}
    # Prune/normalize archaic 3rd-tone readings (ㄋㄚˇ/ㄋㄟˇ) on multi-character
    # `那` compounds (except genuine literary 3rd-tone words 那怕/那怕是/那能/那堪):
    # - Dual-reading compounds (那個/那邊/那樣/那時候) drop archaic ㄋㄚˇ/ㄋㄟˇ.
    # - Single-reading PTT compounds that inherited McBopomofo's old 1st reading
    #   ㄋㄚˇ (記得那時/以前那樣/上面那篇/坐在那邊/大陸那邊) normalize to ㄋㄚˋ/ㄋㄟˋ
    #   so modern Taiwan 4th-tone typing stays at cost 0 while explicit 3rd-tone
    #   ㄋㄚˇ prefers 哪.
    _NA_THIRD_EXCEPTIONS = frozenset(("那怕", "那怕是", "那能", "那堪"))
    for word, rs in list(readings.items()):
        if len(word) > 1 and "那" in word and word not in _NA_THIRD_EXCEPTIONS:
            modern_rs = [
                r for r in rs
                if not any(ch == "那" and syl in ("ㄋㄚˇ", "ㄋㄟˇ") for ch, syl in zip(word, r))
            ]
            if modern_rs:
                if len(modern_rs) < len(rs):
                    readings[word] = modern_rs
            else:
                norm_rs = []
                for r in rs:
                    nr = tuple(
                        ("ㄋㄚˋ" if syl == "ㄋㄚˇ" else "ㄋㄟˋ" if syl == "ㄋㄟˇ" else syl)
                        if ch == "那" else syl
                        for ch, syl in zip(word, r)
                    )
                    if nr not in norm_rs:
                        norm_rs.append(nr)
                readings[word] = norm_rs
    return {names.get(word, word): c for word, c in occ.items()}, readings


def is_traditional(word):
    """True if every character is in Big5 as used on Taiwanese systems (cp950).

    It leaves out simplified forms (会 没 个 们) and rare extension
    characters (䂺) while keeping characters Traditional text also uses (后
    台 里 干, and cp950's 裏 恒 碁); a few Traditional variants outside it
    (峯 堃) are lost too.
    """
    try:
        word.encode("cp950")
    except UnicodeEncodeError:
        return False
    return True


def first_symbols(reading):
    return tuple(syl[0] for syl in reading)


class Lexicon:
    """The lexicon's words and the learned phrases, with their readings and
    corpus counts; `personal` (the user's counts) only orders the matches.
    "Packs" here are the domain packs and the words the user added alike.

    `readings` and `occ` are replaced, never changed, when the packs
    do (use_packs), so whoever holds one can read it off the daemon's lock.
    Learned phrases and packs come and go: whoever remembers something made
    from `readings_of` compares `readings_version`, and from `match`,
    `matches_version`. What is judged by the whole lexicon (how characters
    are read, `joinable`, `syllables`, the scale of the counts) is the
    lexicon's without packs, whichever are on.
    """

    def __init__(self, personal):
        self.personal = personal
        self.occ, self.readings = load_lexicon()
        self.segment = make_segmenter(self.readings, self.occ)
        # As they are with no pack on.
        self._base_occ, self._base_readings, self._base_segment = self.occ, self.readings, self.segment
        self._pack_index = {}  # word of the packs -> the readings of it indexed for them
        self.max_pack_chars = 0
        # Word only the packs know -> what it gains typed whole (tuning.PACK_BONUS),
        # and the first symbols of each such word's readings.
        self.pack_bonus = {}
        self._pack_initials = frozenset()
        self._log_total = math.log(sum(c for c in self.occ.values() if c > 0))
        self._index_words()
        self._judge_characters()
        # Phrases the user committed that the lexicon lacks (站起來了, 好喔),
        # learned whole and indexed like lexicon words: phrase -> (pieces,
        # readings). Seeded from the personal counts.
        self._phrases = {}
        self.readings_version = 0
        self.matches_version = 0
        # Typed groups -> [(word, quality)], which only a phrase changes, and
        # -> match()'s answer, sorted by counts that every commit changes;
        # the latter's keys by first symbols, to drop only those affected.
        self._raw_matches = {}
        self._matches = {}
        self._matches_by_first = collections.defaultdict(set)
        self.index_learned_phrases()

    def _index_words(self):
        # First symbol of each character -> [(word, reading)], every lexicon
        # word in Traditional characters: a word with no corpus frequency
        # still shows, ranked low; simplified and rare forms never do.
        self._index = collections.defaultdict(list)
        # First symbol -> {lead character of its words of 2+: max corpus
        # count}, to pick what to precompute after one key.
        self.leads = collections.defaultdict(dict)
        self._base_max_chars = 1
        for word, rs in self.readings.items():
            if not is_traditional(word):
                continue
            if len(word) > self._base_max_chars:
                self._base_max_chars = len(word)
            count = self.occ.get(word, 0)
            for r in rs:
                self._index[first_symbols(r)].append((word, r))
                if len(word) >= 2:
                    leads = self.leads[r[0][0]]
                    if count > leads.get(word[0], -1):
                        leads[word[0]] = count

    def max_word_symbols(self):
        """An upper bound on the Zhuyin symbols any single indexed word or
        learned phrase can match (at most 4 symbols per character)."""
        longest = max((len(w) for w in self._phrases), default=0)
        return 4 * max(self._base_max_chars, self.max_pack_chars, longest)

    def _judge_characters(self):
        """How each character is read in words, and which the LM may join."""
        commonest = collections.Counter()  # syllable -> its commonest character's count
        self.reading_use = collections.defaultdict(collections.Counter)  # char -> syllable -> count
        for word, rs in self.readings.items():
            if len(word) == 1:
                for (syl,) in rs:
                    commonest[syl] = max(commonest[syl], self.occ.get(word, 0))
            elif self.occ.get(word, 0) > 0:
                for r in rs:
                    for char, syl in zip(word, r):
                        self.reading_use[char][syl] += self.occ[word]
        # Every toneless syllable a character is read as: keys that no split
        # reads as these alone are abbreviated (candidates.py).
        self.syllables = set()
        # (character, syllable) pairs joining.py may join. The character must
        # be at least LM_CHAR_SHARE as frequent as the commonest one read so:
        # the LM, trained mostly on Simplified text, would otherwise pick 气
        # for 氣 and 后 for 後 (Big5 has both; Taiwanese text uses the
        # second). And the reading must be one it is used with.
        self.joinable = set()
        for char, rs in self.readings.items():
            if len(char) != 1:
                continue
            for (syl,) in rs:
                self.syllables.add(toneless(syl))
                frequent = self.occ.get(char, 0) >= tuning.LM_CHAR_SHARE * commonest[syl] > 0
                if frequent and self.reading_in_use(char, syl):
                    self.joinable.add((char, syl))
        # Every non-empty ordered subsequence of a legal toneless Mandarin
        # syllable (~484 strings), so segmentations() never wastes splits on
        # impossible combinations like ㄗㄧ, ㄍㄧ, ㄓㄧ, ㄐㄨ.
        self.syllable_subseqs = set()
        for syl in self.syllables:
            n = len(syl)
            for mask in range(1, 1 << n):
                self.syllable_subseqs.add("".join(syl[i] for i in range(n) if mask & (1 << i)))

    # ------------------------------------------------------------ readings

    def reading_in_use(self, char, syl):
        """Whether `char` is used with the reading `syl`, judged by the
        lexicon's words containing it: at least LM_READING_SHARE of their
        frequency, when it is in any. Not 兒 read ㄋㄧˊ or 會 read ㄎㄨㄞˋ,
        which the LM and the n-gram, blind to readings, take for 兒 and 會:
        neither the LM's joins (`joinable`) nor the lattices offer a
        character in another reading (but see LATTICE_STANDALONE_READINGS)."""
        use = self.reading_use.get(char, {})
        in_words = sum(use.values())
        return not in_words or use.get(syl, 0) >= tuning.LM_READING_SHARE * in_words

    def readings_of(self, word):
        """A lexicon word's readings, or a learned phrase's; () for neither."""
        hit = self.readings.get(word)
        if hit is not None:
            return hit
        return self._phrases[word][1] if word in self._phrases else ()

    def readings_by_use(self, word):
        """A lexicon word's readings; a character's commonest in words first."""
        rs = self.readings[word]
        if len(word) != 1:
            return rs
        use = self.reading_use.get(word, {})
        return sorted(rs, key=lambda r: -use.get(r[0], 0))

    def cut(self, text):
        """The lexicon words `text` is made of: itself if one, a learned
        phrase's pieces, else its likeliest segmentation."""
        if text in self.readings:
            return (text,)
        if text in self._phrases:
            return self._phrases[text][0]
        return tuple(self.segment(text))

    # ------------------------------------------------------------ domain packs

    def use_packs(self, words):
        """Know the `words` (packs.PackWords) of the domain packs and the user
        (user_words.with_custom_words) too, instead of those in use before.
        With none, everything is as if there had never been any; with some,
        as if they had been there from the start (learned phrases are cut
        anew, as at a restart).

        A word the lexicon has keeps its readings, gets those of the pack it
        lacks, and the larger count of the two."""
        self._unindex_packs_and_phrases()
        self.readings, self.occ, self.segment = self._base_readings, self._base_occ, self._base_segment
        self._pack_index = {}
        if words.readings:
            self.readings, self.occ = self._base_readings.copy(), self._base_occ.copy()
            for word, pack_readings in words.readings.items():
                base = self._base_readings.get(word, [])
                self.readings[word] = base + [r for r in pack_readings if r not in base]
                self.occ[word] = max(self._base_occ.get(word, 0), words.occ[word])
                indexed = base if is_traditional(word) else []  # by _index_words
                self._pack_index[word] = [r for r in self.readings[word] if r not in indexed]
            self.segment = make_segmenter(self.readings, self.occ)
        for word, rs in self._pack_index.items():
            for r in rs:
                self._index[first_symbols(r)].append((word, r))
        self.max_pack_chars = max(map(len, self._pack_index), default=0)
        self.pack_bonus = {
            word: tuning.PACK_BONUS * (len(word) - 1) for word in self._pack_index if word not in self._base_readings
        }
        self._pack_initials = frozenset(first_symbols(r) for word in self.pack_bonus for r in self.readings[word])
        self._raw_matches.clear()  # first: each phrase indexed looks through all of it
        self.index_learned_phrases()
        self.readings_version += 1
        self.counts_changed()

    def _unindex_packs_and_phrases(self):
        """Take what use_packs and add_phrase appended out of the index."""
        appended = collections.defaultdict(set)  # first symbols -> {(word, reading)}
        for word, rs in self._pack_index.items():
            for r in rs:
                appended[first_symbols(r)].add((word, r))
        for word, (_, rs) in self._phrases.items():
            for r in rs:
                appended[first_symbols(r)].add((word, r))
        for first, entries in appended.items():
            self._index[first] = [entry for entry in self._index[first] if entry not in entries]
        self._phrases.clear()

    def is_offered(self, word):
        """Whether a word of `readings` is offered: every one in Traditional
        characters, and all of the packs' (which check their own)."""
        return word in self._pack_index or is_traditional(word)

    def has_pack_word_like(self, groups):
        """Whether a word only the packs know, of as many characters, may match
        the groups: a cheap first look before match()."""
        return first_symbols(groups) in self._pack_initials

    def pack_bonus_in(self, text):
        """The pack_bonus of the pack words in `text` together, taking the
        longest at each place from the left. Their characters count even
        where they end one word and start the next (我愛羅 in 我愛羅斯):
        cutting `text` into words instead would deny the bonus to 身心科 in
        身心科學 but not in 身心科穴. So a pack should leave out words
        whose characters often meet that way."""
        if not self.pack_bonus:
            return 0.0
        bonus, i = 0.0, 0
        while i < len(text):
            longest = min(self.max_pack_chars, len(text) - i)
            word = next((text[i:i + n] for n in range(longest, 1, -1) if text[i:i + n] in self.pack_bonus), None)
            if word:
                bonus += self.pack_bonus[word]
            i += len(word) if word else 1
        return bonus

    # ------------------------------------------------------------ learned phrases

    def is_phrase(self, text):
        return text in self._phrases

    def index_learned_phrases(self):
        """Index every phrase in the personal counts not indexed yet: at start,
        and when another machine's counts arrive."""
        for word in list(self.personal.uni):
            if word not in self.readings and word not in self._phrases:
                self.add_phrase(word)

    def add_phrase(self, text, pieces=None):
        """Index a learned phrase made of lexicon words, so typing it finds it
        and its personal count ranks it (`pieces`: how it was joined, maybe
        from learned phrases; else the lexicon's segmentation)."""
        if (
            text in self.readings or text in self._phrases or len(text) < 2
            or not all(map(cs.is_cjk, text)) or not is_traditional(text)
        ):
            return
        pieces = tuple(
            q for p in (pieces or self.segment(text))
            for q in (self._phrases[p][0] if p in self._phrases else (p,))
        )
        if not all(p in self.readings for p in pieces):
            return
        # Commonest readings first, so the cap keeps those (行 is ㄒㄧㄥˊ far
        # more often than the lexicon's first, ㄏㄤˋ).
        combos = itertools.islice(
            itertools.product(*(self.readings_by_use(p) for p in pieces)), tuning.PHRASE_READINGS
        )
        readings = [tuple(syl for r in combo for syl in r) for combo in combos]
        self._phrases[text] = (pieces, readings)
        for r in readings:
            self._index[first_symbols(r)].append((text, r))
        self._phrase_changed(readings)

    def remove_phrase(self, text):
        """Stop offering a learned phrase (its count went back to nothing)."""
        _, readings = self._phrases.pop(text)
        for first in {first_symbols(r) for r in readings}:
            self._index[first] = [(w, r) for w, r in self._index[first] if w != text]
        self._phrase_changed(readings)

    def _phrase_changed(self, readings):
        self.readings_version += 1
        firsts = {first_symbols(r) for r in readings}
        for groups in [g for g in self._raw_matches if first_symbols(g) in firsts]:
            del self._raw_matches[groups]
        self._drop_matches(firsts)

    def drop_forgotten_phrases(self):
        """Stop offering the learned phrases no count is left of."""
        for word in [w for w in self._phrases if self.personal.uni[w] <= 0]:
            self.remove_phrase(word)

    # ------------------------------------------------------------ matching

    def counts_changed(self, words=None):
        """The personal counts of `words` changed (None: any may have)."""
        if words is None:
            self.matches_version += 1
            self._matches.clear()
            self._matches_by_first.clear()
        else:
            self._drop_matches({first_symbols(r) for word in words for r in self.readings_of(word)})

    def _drop_matches(self, firsts):
        self.matches_version += 1
        for first in firsts:
            for groups in self._matches_by_first.pop(first, ()):
                self._matches.pop(groups, None)

    def match(self, groups):
        """Words whose i-th syllable matches groups[i], best first.

        A group matches a syllable when it starts with the syllable's first
        symbol and the rest is an ordered subsequence of it. Quality 0: every
        group is a prefix of its syllable (typed in order, maybe cut short);
        1: some group skips a symbol (e.g. ㄇ˙ for ㄇㄣ˙). Returns
        [(word, quality, frequency score)] sorted by quality, then frequency.
        """
        hit = self._matches.get(groups)
        if hit is not None:
            return hit
        first = first_symbols(groups)
        if not self._index.get(first):
            return ()
        uni = self.personal.uni
        # A log-probability (negative), so joining more pieces costs more.
        hit = sorted(
            (
                (w, q, math.log((self.occ.get(w, 0) or 0.5) + 100 * uni[w]) - self._log_total)
                for w, q in self._raw_match(groups, first)
            ),
            key=lambda x: (x[1], -x[2]),
        )
        if len(self._matches) > MEMO_LIMIT:
            self._matches.clear()
            self._matches_by_first.clear()
        self._matches[groups] = hit
        self._matches_by_first[first].add(groups)
        return hit

    def _raw_match(self, groups, first):
        """match(), unordered and without the frequency score."""
        raw = self._raw_matches.get(groups)
        if raw is None:
            best = {}
            for word, reading in self._index[first]:
                quality = match_quality(groups, reading)
                if quality is not None:
                    best[word] = min(best.get(word, 1), quality)
            raw = list(best.items())
            if len(self._raw_matches) > MEMO_LIMIT:
                self._raw_matches.clear()
            self._raw_matches[groups] = raw
        return raw

    def spells(self, groups, word):
        """Whether the groups spell out one of the word's readings, every
        syllable whole (its tone may be left out)."""

        # Every lexicon syllable ends in exactly one tone mark (see
        # collision_stats.normalize_syllable), and a group never starts with one.
        return any(
            len(r) == len(groups) and all(g in (syl, syl[:-1]) for g, syl in zip(groups, r))
            for r in self.readings_of(word)
        )

    def share_spelled(self, groups, word):
        """The share of `word`'s syllables that the groups spell out whole,
        tone or not, in the reading they spell the most of."""
        return max(
            sum(g in (syl, syl[:-1]) for g, syl in zip(groups, reading)) / len(reading)
            for reading in self.readings[word]
        )

    def reads_as(self, groups, word):
        """Whether the groups match one of the word's readings, tones aside."""
        for reading in self.readings.get(word, ()):
            if len(reading) == len(groups) and all(
                toneless(g)[0] == syl[0] and cs.is_subsequence(toneless(g), toneless(syl))
                for g, syl in zip(groups, reading)
            ):
                return True
        return False

    def reads_as_toned(self, groups, word):
        """Like reads_as(), but when a group carries an explicit tone mark it
        must match the word's own reading's tone — except for neutral-tone
        syllables (˙, often typed in base tone like 這個 ㄓㄜˋㄍㄜˋ) and
        一/不 tone sandhi."""
        for reading in self.readings.get(word, ()):
            if len(reading) != len(groups):
                continue
            ok = True
            for ch, g, syl in zip(word, groups, reading):
                tg = toneless(g)
                ts = toneless(syl)
                if not (tg[0] == ts[0] and cs.is_subsequence(tg, ts)):
                    ok = False
                    break
                if len(g) > len(tg) and not syl.endswith("˙") and ch not in ("一", "不"):
                    if g[-1] != syl[-1]:
                        ok = False
                        break
            if ok:
                return True
        return False


def match_quality(groups, reading):
    """0 if every group starts its syllable, 1 if some group skips symbols of
    it (an ordered subsequence with the same first symbol), None if one does
    not match."""
    quality = 0
    for g, syl in zip(groups, reading):
        if syl.startswith(g):
            continue
        if not cs.is_subsequence(g, syl):
            return None
        quality = 1
    return quality
