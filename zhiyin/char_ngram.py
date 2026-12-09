"""Character n-gram of Taiwanese writing (PTT), and the lattices of
characters that typed Zhuyin reads as.

engine.Engine uses them (see engine.NGRAM_WEIGHT): each Chinese candidate's
LM score gains a share of its n-gram log-probability, and for Zhuyin typed
without tones the lattices' best texts join the candidates: SyllableLattice's,
every character typed as its whole syllable, and PrefixLattice's, each
character typed as its whole syllable or its first symbol alone (see
engine.PREFIX_LATTICE). The LM, trained mostly on Simplified text, misses
Taiwanese spellings and phrasings that the PTT counts know, and abbreviated
input is rarely a lexicon word or a join of the few that the engine tries.

The table (TABLE_NAME, written by tools/modern_corpus.py chartable) is a pickled
dict from text to count: every string of 1 to ORDER characters seen at least
modern_corpus.CHAR_MIN_COUNT times in the PTT training clauses, and every
single character. CPU only.
"""

import collections
import heapq
import math
import pickle

import collision_stats as cs

ORDER = 3  # characters per n-gram: the table holds strings up to this long
# The table's file in data/corpora/ptt, named by ORDER: a table built for
# another order is never read as this one (the engine runs without the
# n-gram until tools/modern_corpus.py chartable builds it).
TABLE_NAME = f"char{ORDER}.pkl"
BACKOFF = 0.4  # stupid backoff's factor for each character of history dropped
UNSEEN_COUNT = 0.5  # count given a character the table has never seen
LATTICE_MEMO_LIMIT = 5000  # typed prefixes whose beams SyllableLattice remembers
# PrefixLattice's: its beams are wider (engine.PREFIX_BEAM texts), and at
# 5000 they could hold 50-80 MB when the left context stays (set_left
# forgets them).
PREFIX_MEMO_LIMIT = 500

_TONES = str.maketrans("", "", cs.TONE_MARKS + cs.TONE1)


def toneless(zhuyin):
    """Zhuyin without its tone marks (ㄧㄡˇ -> ㄧㄡ)."""
    return zhuyin.translate(_TONES)


class CharNgram:
    """Stupid-backoff scores (Brants et al., 2007) from a table of character
    string counts: a character's relative frequency after the longest
    history the table has seen it after, times BACKOFF for each history
    character dropped. Not normalized, but used as a log-probability."""

    def __init__(self, counts, order=ORDER, backoff=BACKOFF):
        self.counts = counts
        self.order = order
        self._log_backoff = math.log(backoff)
        self._total = sum(c for text, c in counts.items() if len(text) == 1)

    @classmethod
    def load(cls, path):
        # Unpickling can run code: fine for a table built on this machine
        # from the corpus in data/corpora/ptt, never for a downloaded one.
        with open(path, "rb") as f:
            return cls(pickle.load(f))

    def scorer(self, history):
        """A function from a character to its log score right after the
        text `history`: for scoring many characters after one history, whose
        own counts it looks up once."""
        counts = self.counts
        h = history[max(0, len(history) - (self.order - 1)):]
        levels = []  # (the history's end, its count, the penalty for what was dropped)
        penalty = 0.0
        while h:
            levels.append((h, counts.get(h), penalty))
            h = h[1:]
            penalty += self._log_backoff
        total = self._total

        def logp(char):
            for end, end_count, dropped in levels:
                count = counts.get(end + char)
                if count:
                    return dropped + math.log(count / (end_count or count))
            return penalty + math.log((counts.get(char, 0) + UNSEEN_COUNT) / total)

        return logp

    def char_logp(self, history, char):
        """Log score of `char` right after the text `history`."""
        return self.scorer(history)(char)

    def logp(self, text, left=""):
        """Log score of `text` right after the text `left`."""
        score = 0.0
        history = left
        for char in text:
            score += self.char_logp(history, char)
            history += char
        return score


class Lattice:
    """A beam search over the ways to cut toneless Zhuyin into pieces, one
    per character, for the texts it reads as, best first by the n-gram
    after the text before the input (`left`, see set_left) and by what a
    subclass adds (_extend).

    Each typed position keeps its `beam` best texts, each one of the best
    texts over an earlier position followed by a character the symbols in
    between stand for. A position's beam depends only on the symbols before
    it, so it is remembered by them (up to `memo_limit` positions) and a
    keystroke costs one position.
    """

    memo_limit = LATTICE_MEMO_LIMIT

    def __init__(self, ngram, beam):
        self.ngram = ngram
        self.beam = beam
        self.left = ""
        self._beams = {}  # typed prefix -> its position's [(score, text)], after `left`

    def set_left(self, left):
        """Read texts as following `left`; the remembered beams are stale."""
        self.left = left
        self._beams.clear()

    def nbest(self, typed, k):
        """The best k [(score, text)] for the toneless symbols `typed` (a
        string), best first; [] when no text reads them."""
        beams = [[(0.0, "")]]  # beams[i]: the best texts over typed[:i]
        for end in range(1, len(typed) + 1):
            beam = self._beams.get(typed[:end])
            if beam is None:
                beam = self._extend(typed, end, beams)
                if len(self._beams) > self.memo_limit:
                    self._beams.clear()
                self._beams[typed[:end]] = beam
            beams.append(beam)
        return beams[-1][:k]

    def _extend(self, typed, end, beams):
        """The best texts over typed[:end], given those over each earlier
        position (`beams`)."""
        raise NotImplementedError


class SyllableLattice(Lattice):
    """Texts that toneless Zhuyin reads as when every character is typed as
    its whole syllable (ㄧㄡㄨ: 有無, 優物, ...), by the n-gram alone: each
    syllable stands for the `per_syllable` characters read so that are
    commonest in the n-gram's table."""

    def __init__(self, ngram, chars, per_syllable, beam):
        """chars: the (character, syllable) pairs it may use."""
        super().__init__(ngram, beam)
        counts = collections.defaultdict(dict)  # toneless syllable -> {char: its count}
        for char, syllable in chars:
            counts[toneless(syllable)][char] = ngram.counts.get(char, 0)
        self.chars = {
            syllable: sorted(found, key=lambda char: -found[char])[:per_syllable]
            for syllable, found in counts.items()
        }
        self.max_syllable = max(map(len, self.chars))

    def _extend(self, typed, end, beams):
        """The best texts over typed[:end]: those over each earlier position
        followed by a character read as the syllable from there to `end`."""
        best = {}  # text -> score
        for length in range(1, min(end, self.max_syllable) + 1):
            chars = self.chars.get(typed[end - length:end])
            if not chars:
                continue
            for score, text in beams[end - length]:
                logp = self.ngram.scorer(self.left + text)
                for char in chars:
                    extended = score + logp(char)
                    if extended > best.get(text + char, -math.inf):
                        best[text + char] = extended
        return heapq.nlargest(self.beam, ((score, text) for text, score in best.items()))


class PrefixLattice(Lattice):
    """Texts that toneless Zhuyin reads as when each character is typed as
    its whole syllable or its first symbol alone (ㄨㄅㄓㄉ: 我不知道, ...),
    by the n-gram plus the log-probability of each character's typing:
    `log_first` for its first symbol alone, `log_whole` for its whole
    syllable of two symbols or more, 0 for a syllable of one symbol (ㄦ, ㄗ,
    ㄚ), which leaves no choice (engine.TYPED_IN_FULL's typing model).

    A piece of one symbol stands for the `per_first` characters whose
    syllable it starts and the `per_whole` whose syllable it is, commonest
    in the n-gram's table first; a longer piece, for the `per_whole` whose
    syllable it is. Not some of a syllable's symbols (ㄐㄧ for 見): typists
    rarely stop there, and each such piece would bring its own characters
    to crowd the beam.
    """

    memo_limit = PREFIX_MEMO_LIMIT

    def __init__(self, ngram, chars, per_whole, per_first, beam, log_first, log_whole):
        """chars: the (character, syllable) pairs it may use."""
        super().__init__(ngram, beam)
        whole = collections.defaultdict(dict)  # piece -> {char: its typing log-probability}
        first = collections.defaultdict(dict)  # the same, for the first symbol of a longer syllable
        for char, syllable in chars:
            syllable = toneless(syllable)
            if len(syllable) == 1:
                whole[syllable][char] = 0.0
            else:
                whole[syllable][char] = log_whole
                first[syllable[0]][char] = log_first
        counts = ngram.counts
        # piece -> [(char, its typing log-probability)], likeliest typing first
        self.chars = {}
        for piece in whole.keys() | first.keys():
            costs = {}
            for table, k in ((first, per_first), (whole, per_whole)):
                found = table.get(piece, {})
                for char in sorted(found, key=lambda char: -counts.get(char, 0))[:k]:
                    costs[char] = max(costs.get(char, -math.inf), found[char])
            self.chars[piece] = sorted(costs.items(), key=lambda item: -item[1])
        self.max_piece = max(map(len, self.chars))

    def _extend(self, typed, end, beams):
        """The best texts over typed[:end]: those over each earlier position
        followed by a character the piece from there to `end` stands for.

        The same texts as scoring every such extension, with less work. An
        earlier text's score plus its piece's likeliest typing bounds all its
        extensions (no n-gram log score is above 0); texts go from the
        highest bound down, and each piece's characters from the likeliest
        typing down, both stopping below `floor`: the beam-th best of the
        extended texts' first scores so far. A text's score can only rise
        after its first, so `floor` never passes the beam-th best score at
        the end, and nothing skipped could have been in the beam."""
        work = []  # (bound, score, text, the piece's characters)
        for length in range(1, min(end, self.max_piece) + 1):
            chars = self.chars.get(typed[end - length:end])
            if chars:
                likeliest = chars[0][1]
                work += [(score + likeliest, score, text, chars) for score, text in beams[end - length]]
        work.sort(key=lambda item: -item[0])
        best = {}  # text -> score
        firsts = []  # min-heap: the first scores of up to `beam` texts, the best so far
        floor = -math.inf
        for bound, score, text, chars in work:
            if bound < floor:
                break
            logp = self.ngram.scorer(self.left + text)
            for char, cost in chars:
                extended = score + cost
                if extended < floor:
                    break
                extended += logp(char)
                if extended < floor:
                    continue
                old = best.get(text + char)
                if old is None:
                    best[text + char] = extended
                    if len(firsts) < self.beam:
                        heapq.heappush(firsts, extended)
                        if len(firsts) == self.beam:
                            floor = firsts[0]
                    elif extended > firsts[0]:
                        heapq.heapreplace(firsts, extended)
                        floor = firsts[0]
                elif extended > old:
                    best[text + char] = extended
        return heapq.nlargest(self.beam, ((score, text) for text, score in best.items()))
