"""N-gram fusion: a character n-gram of Taiwanese writing (char_ngram.py)
beside the LM. It adjusts the LM's scores of Chinese candidates, tells
variant spellings apart, and its lattices offer texts (tuning.NGRAM_WEIGHT)."""

import collections
import math

import char_ngram
import collision_stats as cs

from . import tuning
from .lexicon import is_traditional
from .mixed import cjk_runs, is_mixed_cjk_latin
from .paths import NGRAM
from .typing_model import TypingModel, reading_prior
from .zhuyin import has_tone


class NgramParts(collections.namedtuple("NgramParts", "ngram lattice prefix_lattice prior toned_prior")):
    """What NgramFusion needs: the character n-gram (char_ngram.CharNgram),
    its SyllableLattice and PrefixLattice (None unless PREFIX_LATTICE), and
    reading_prior() without and with tones."""


def load_parts(lexicon):
    """The NgramParts (under a second), or None when NGRAM is missing. It
    reads only what of the lexicon never changes after the start, so the
    daemon calls it off its lock."""
    if not char_ngram.table_file(NGRAM):
        return None
    ngram = char_ngram.CharNgram.load(NGRAM)
    chars = [
        (char, syl)
        for char, rs in lexicon.readings.items()
        if len(char) == 1 and is_traditional(char)
        for (syl,) in rs
        if lexicon.reading_in_use(char, syl)
    ]
    if tuning.LATTICE_STANDALONE_READINGS:
        chars += [(char, syl) for char, syls in tuning.STANDALONE_READINGS.items() for syl in syls]
    lattice = char_ngram.SyllableLattice(
        ngram, chars, tuning.NGRAM_PER_SYLLABLE, tuning.BUT_LAST_PER_FIRST, tuning.NGRAM_BEAM
    )
    prefix_lattice = None
    if tuning.PREFIX_LATTICE:
        prefix_lattice = char_ngram.PrefixLattice(
            ngram, chars, tuning.PREFIX_PER_WHOLE, tuning.PREFIX_PER_FIRST, tuning.PREFIX_BEAM,
            log_first=math.log(1 - tuning.CHAR_WHOLE - tuning.CHAR_PART), log_whole=math.log(tuning.CHAR_WHOLE),
        )
    return NgramParts(
        ngram, lattice, prefix_lattice,
        prior=reading_prior(lexicon, toned=False), toned_prior=reading_prior(lexicon, toned=True),
    )


def logsumexp(xs):
    """log Σ exp(x) over xs, without overflow."""
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


class NgramFusion:
    def __init__(self, parts, lexicon):
        self.ngram, self.lattice, self.prefix_lattice, prior, toned_prior = parts
        self.typing = TypingModel(lexicon, prior, toned_prior)
        self._left = ""  # the Chinese right before the cursor, as far as the n-gram sees
        self._has_context = False
        self._logps = {}  # text -> its log-probability after _left
        # (text, what follows it) -> the log-probability of the latter. Keyed
        # by both, so a score never outlives the text it is of.
        self._right_logps = {}

    def set_context(self, context):
        """Condition the n-gram on the end of `context`, forgetting its scores
        and the lattices' beams after the old one."""
        # The characters before the cursor that a next character's n-gram
        # sees: those after the last non-Chinese one (the table counts
        # clauses, which punctuation and Latin text end).
        history = self.ngram.order - 1
        left = ""
        for ch in reversed(context[max(0, len(context) - history):]):
            if not cs.is_cjk(ch):
                break
            left = ch + left
        self._left = left
        self._has_context = bool(context and context.strip())
        self._logps.clear()
        self._right_logps.clear()
        self.lattice.set_left(left)
        if self.prefix_lattice is not None:
            self.prefix_lattice.set_left(left)

    @staticmethod
    def right_text(after):
        """What RIGHT_NGRAM_WEIGHT's term scores of `after`, the text after
        the cursor: its first RIGHT_NGRAM_CHARS characters; "" when the term
        is off."""
        if not tuning.RIGHT_NGRAM_WEIGHT or tuning.RIGHT_NGRAM_CHARS <= 0:
            return ""
        return after[:tuning.RIGHT_NGRAM_CHARS]

    def logp(self, text):
        """The log-probability of `text` after the context."""
        logp = self._logps.get(text)
        if logp is None:
            logp = self._logps[text] = self.ngram.logp(text, self._left)
        return logp

    def right_logp(self, word, right):
        """The log-probability of `right`, the text after the cursor, right
        after the context and `word`."""
        logp = self._right_logps.get((word, right))
        if logp is None:
            logp = self._right_logps[word, right] = self.ngram.logp(right, self._left + word)
        return logp

    def spelling_logp(self, word, right):
        """The log-probability of a variant spelling in its place: after the
        context, and with `right` (the text after the cursor, or "")
        following it."""
        logp = self.logp(word)
        return logp + self.right_logp(word, right) if right else logp

    def keys_logps(self, words, costs, symbols):
        """{word: log P(the keys typed | word)} for those of `words` in
        Chinese at cost 0: the reading prior of the readings typed (none for
        the characters of a lexicon word typed in one of its own, alone or
        within the text: TypingModel.alignment), for toneless input with the
        typing model's. For input with tones the prior alone, as the n-gram,
        blind to readings, would otherwise favour a common character typed in
        a reading it rarely has (和 for ㄏㄨㄛˋ). Mixed CJK+Latin sentences are
        excluded so ASCII spans are never penalized by CJK alignment."""
        logp = self.typing.prior_logp if has_tone(symbols) else self.typing.logp
        typed = "".join(symbols)
        return {
            w: logp(w, typed)
            for w in words
            if costs[w] == 0 and cs.is_cjk(w[0]) and not is_mixed_cjk_latin(w)
        }

    def ngram_weight(self):
        return tuning.NGRAM_WEIGHT if self._has_context else tuning.NGRAM_WEIGHT_NO_CTX

    def adjustments(self, words, keys_logps, right, scores):
        """{word: nats added to its LM log-probability} for those of `words`
        in Chinese: NGRAM_WEIGHT · its n-gram log-probability, plus what
        `keys_logps` (keys_logps()) has for it. With `right`, the text after
        the cursor (right_text), also RIGHT_NGRAM_WEIGHT · its
        log-probability after the word.

        All are then shifted alike so that those with an exact LM score in
        `scores` (LmScores) now keep the probability mass the LM gave them
        together: the mixture's personal terms weigh as before. Words still
        bounded are left out, as a first-token bound can overstate a word's
        mass by several nats. The shift stays fixed for the ranking:
        Ranking._contenders relies on keys only falling as words get
        scored. It still depends on which words of several tokens this
        context's earlier keystrokes scored, and is less accurate (by up to
        several nats) when the words still bounded hold most of the mass.
        With no word exact yet (rare: right after the context changed, every
        candidate of several tokens), every word's bound stands in for its
        score: for the one pair of initials (of 441) where a check found
        that, the shift then missed the exact one by under a nat; with no
        shift, every Chinese word would sit about 4 nats lower against the
        personal and English terms than on the next rank of the same keys.
        Other words (the user's English terms) get no adjustment and no
        shift, so that the LM alone weighs them against the Chinese ones:
        both parts are negative, so the shift is positive, and it alone
        would lift a 2-letter term 3 to 5 nats above every Chinese
        candidate."""
        adjust = {}
        ng_w = self.ngram_weight()
        for w in words:
            if is_mixed_cjk_latin(w):
                # Score only the CJK spans in char_ngram so English islands
                # never take an out-of-vocabulary penalty against pure Chinese.
                runs = cjk_runs(w)
                ng_sum = 0.0
                for ri, run in enumerate(runs):
                    ng_sum += self.logp(run) if (ri == 0 and cs.is_cjk(w[0])) else self.ngram.logp(run, "")
                nats = ng_w * ng_sum
                if right and cs.is_cjk(w[-1]):
                    nats += tuning.RIGHT_NGRAM_WEIGHT * self.right_logp(runs[-1], right)
                adjust[w] = nats
                continue
            if not cs.is_cjk(w[0]):
                continue
            nats = ng_w * self.logp(w)
            if right:
                nats += tuning.RIGHT_NGRAM_WEIGHT * self.right_logp(w, right)
            adjust[w] = nats + keys_logps.get(w, 0.0)
        if not adjust:
            return adjust
        known = [w for w in adjust if w in scores.exact]
        if known:
            lps = [scores.exact[w] for w in known]
        else:
            known = list(adjust)
            lps = [scores.bounds[w] for w in known]
        shift = logsumexp(lps) - logsumexp([lp + adjust[w] for lp, w in zip(lps, known)])
        return {w: nats + shift for w, nats in adjust.items()}

    def variant_groups(self, words, right):
        """{word: (its variant spellings among `words`, itself included,
        their best n-gram log-probability)} for the words that have some
        (see VARIANT_CLASSES); with `right`, the text after the cursor that
        follows them (spelling_logp)."""
        by_canonical = collections.defaultdict(list)
        for w in words:
            by_canonical[w.translate(tuning.VARIANT_CANONICAL)].append(w)
        groups = {}
        for spellings in by_canonical.values():
            if len(spellings) > 1:
                best = max(self.spelling_logp(w, right) for w in spellings)
                for w in spellings:
                    groups[w] = (spellings, best)
        return groups
