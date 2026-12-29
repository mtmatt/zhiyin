"""Words of recently copied text, offered and ranked up for a while: a name
the user copied is likely typed next. In memory only, never saved or logged."""

import math
import re
import time

from . import tuning
from .lexicon import first_symbols, match_quality

_CJK_RUN = re.compile(r"[\u4e00-\u9fff]{2,}")
_LATIN_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]*")
TEXT_LIMIT = 2000  # characters of a copied text that are looked at, whatever the front end sends
LONGEST_WORD = 6


class CopiedWords:
    def __init__(self, lexicon):
        self.lexicon = lexicon
        self._words = {}  # word -> (when it expires, its readings)
        self._english = {}  # lowercase -> (expiry, exact_form) in memory only

    def active(self):
        """{word: readings} of the words not expired."""
        now = time.monotonic()
        for word in [w for w, (expiry, _) in self._words.items() if expiry <= now]:
            del self._words[word]
        return {word: readings for word, (_, readings) in self._words.items()}

    def active_english(self):
        """{lowercase: exact_form} of non-expired copied Latin/alnum tokens."""
        now = time.monotonic()
        for low in [k for k, (expiry, _) in self._english.items() if expiry <= now]:
            del self._english[low]
        return {low: form for low, (_, form) in self._english.items()}

    def matches(self, splits):
        """{word: cost} of the active words that some split (segmentations())
        types, at the split's cost plus the quality of the match
        (match_quality)."""
        active = self.active()
        costs = {}
        if not active:
            return costs
        for groups, split_cost in splits:
            if len(groups) < 2:
                continue
            for word, readings in active.items():
                if len(word) != len(groups):
                    continue
                for reading in readings:
                    if first_symbols(reading) != first_symbols(groups):
                        continue
                    quality = match_quality(groups, reading)
                    if quality is not None and split_cost + quality < costs.get(word, math.inf):
                        costs[word] = split_cost + quality
        return costs

    def add_text(self, text, ttl):
        """Take the proper nouns and rare lexicon words of `text`, for `ttl`
        seconds."""
        if not isinstance(text, str) or len(text) < 2:
            return
        expiry = time.monotonic() + ttl
        for word in self._words_of(text[:TEXT_LIMIT]):
            readings = self._readings_of(word)
            if readings:
                self._words[word] = (expiry, readings)
        for m in _LATIN_TOKEN.finditer(text[:TEXT_LIMIT]):
            tok = m.group().strip(".,;:!?()[]{}<>\"'")
            if 2 <= len(tok) <= 32 and any(ch.isalpha() for ch in tok):
                self._english[tok.lower()] = (expiry, tok)
        excess_en = len(self._english) - tuning.BOOST_MAX_WORDS
        if excess_en > 0:
            for low, _ in sorted(self._english.items(), key=lambda item: item[1][0])[:excess_en]:
                del self._english[low]
        # Past the limit, the first to expire go (the first added, of equals).
        excess = len(self._words) - tuning.BOOST_MAX_WORDS
        if excess > 0:
            for word, _ in sorted(self._words.items(), key=lambda item: item[1][0])[:excess]:
                del self._words[word]

    def _is_common(self, word):
        return self.lexicon.occ.get(word, 0) >= tuning.BOOST_COMMON_OCC

    def _words_of(self, text):
        """Each short run of Chinese, taken for a word unless it is a common
        one, and the longest rare lexicon words within the longer runs."""
        words = []
        for run in _CJK_RUN.findall(text):
            if len(run) <= LONGEST_WORD and (run not in self.lexicon.readings or not self._is_common(run)):
                words.append(run)
            i = 0
            while len(run) >= 4 and i < len(run):
                lengths = range(min(LONGEST_WORD, len(run) - i), 1, -1)
                rare = (
                    run[i:i + n] for n in lengths
                    if run[i:i + n] in self.lexicon.readings and not self._is_common(run[i:i + n])
                )
                word = next(rare, None)
                if word:
                    words.append(word)
                i += len(word) if word else 1
        return words

    def _readings_of(self, word):
        """The lexicon's readings, or for a word it lacks (a name), each
        character's commonest one: a name that reads 行, 長 or 樂 otherwise
        is not found by its own reading."""
        if word in self.lexicon.readings:
            return self.lexicon.readings[word]
        if not all(char in self.lexicon.readings for char in word):
            return ()
        return (tuple(self.lexicon.readings_by_use(char)[0][0] for char in word),)
