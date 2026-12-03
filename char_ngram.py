"""Character n-gram of Taiwanese writing (PTT), and the lattice of whole
syllables that typed Zhuyin reads as.

engine.Engine uses both (see engine.NGRAM_WEIGHT): each Chinese candidate's
LM score gains a share of its n-gram log-probability, and for Zhuyin typed
without tones the lattice's best texts, every character typed as its whole
syllable, join the candidates. The LM, trained mostly on Simplified text,
misses Taiwanese spellings and phrasings that the PTT counts know.

The table (TABLE_NAME, written by modern_corpus.py chartable) is a pickled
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
# n-gram until modern_corpus.py chartable builds it).
TABLE_NAME = f"char{ORDER}.pkl"
BACKOFF = 0.4  # stupid backoff's factor for each character of history dropped
UNSEEN_COUNT = 0.5  # count given a character the table has never seen
LATTICE_MEMO_LIMIT = 5000  # typed prefixes whose beams the lattice remembers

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

    def char_logp(self, history, char):
        """Log score of `char` right after the text `history`."""
        counts = self.counts
        h = history[max(0, len(history) - (self.order - 1)):]
        penalty = 0.0
        while h:
            count = counts.get(h + char)
            if count:
                return penalty + math.log(count / (counts.get(h) or count))
            h = h[1:]
            penalty += self._log_backoff
        return penalty + math.log((counts.get(char, 0) + UNSEEN_COUNT) / self._total)

    def logp(self, text, left=""):
        """Log score of `text` right after the text `left`."""
        score = 0.0
        history = left
        for char in text:
            score += self.char_logp(history, char)
            history += char
        return score


class SyllableLattice:
    """Texts that toneless Zhuyin reads as when every character is typed as
    its whole syllable (ㄧㄡㄨ: 有無, 優物, ...), best first by the n-gram
    after the text before the input (`left`, see set_left).

    A beam search over the ways to cut the symbols into syllables: each
    typed position keeps its `beam` best texts, and each is extended by the
    `per_syllable` characters read as the next syllable that are commonest in
    the n-gram's table. A position's beam depends only on the symbols before
    it, so it is remembered by them and a keystroke costs one position.
    """

    def __init__(self, ngram, chars, per_syllable, beam):
        """chars: the (character, syllable) pairs it may use."""
        self.ngram = ngram
        self.beam = beam
        counts = collections.defaultdict(dict)  # toneless syllable -> {char: its count}
        for char, syllable in chars:
            counts[toneless(syllable)][char] = ngram.counts.get(char, 0)
        self.chars = {
            syllable: sorted(found, key=lambda char: -found[char])[:per_syllable]
            for syllable, found in counts.items()
        }
        self.max_syllable = max(map(len, self.chars))
        self.left = ""
        self._beams = {}  # typed prefix -> its position's [(score, text)], after `left`

    def set_left(self, left):
        """Read texts as following `left`; the remembered beams are stale."""
        self.left = left
        self._beams.clear()

    def nbest(self, typed, k):
        """The best k [(score, text)] for the toneless symbols `typed` (a
        string), best first; [] when they are not whole syllables."""
        beams = [[(0.0, "")]]  # beams[i]: the best texts over typed[:i]
        for end in range(1, len(typed) + 1):
            beam = self._beams.get(typed[:end])
            if beam is None:
                beam = self._extend(typed, end, beams)
                if len(self._beams) > LATTICE_MEMO_LIMIT:
                    self._beams.clear()
                self._beams[typed[:end]] = beam
            beams.append(beam)
        return beams[-1][:k]

    def _extend(self, typed, end, beams):
        """The best texts over typed[:end]: those over each earlier position
        followed by a character read as the syllable from there to `end`."""
        best = {}  # text -> score
        char_logp = self.ngram.char_logp
        for length in range(1, min(end, self.max_syllable) + 1):
            chars = self.chars.get(typed[end - length:end])
            if not chars:
                continue
            for score, text in beams[end - length]:
                history = self.left + text
                for char in chars:
                    extended = score + char_logp(history, char)
                    if extended > best.get(text + char, -math.inf):
                        best[text + char] = extended
        return heapq.nlargest(self.beam, ((score, text) for text, score in best.items()))
