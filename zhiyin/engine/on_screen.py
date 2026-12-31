"""The words on the screen above the text field a message is typed in: an
answer often repeats what it answers. The front end reads the text, and only
if the user turned that on (ime/macos/ScreenReader.swift). In memory only,
never saved or logged."""

import collections
import re
import time

from . import tuning

_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")


class OnScreenWords:
    """The words of the text last given to set_text, for SCREEN_TTL seconds."""

    def __init__(self, segment):
        self._segment = segment  # a run of Chinese -> its lexicon words
        self.set_text("")

    def use_segmenter(self, segment):
        """The lexicon's words changed (domain packs): cut the text anew."""
        self._segment = segment
        self._count_words()

    def set_text(self, text):
        window = text[-tuning.SCREEN_CHARS:] if text else ""
        self._raw_text = window
        self._count_words()
        self._expiry = time.monotonic() + tuning.SCREEN_TTL

    def _count_words(self):
        runs = _CJK_RUN.findall(self._raw_text)
        self._counts = collections.Counter(word for run in runs for word in self._segment(run))
        self._total = max(sum(self._counts.values()), tuning.SCREEN_MIN_WORDS)

    def active_text(self):
        """Raw recent screen window while non-expired (memory only, never logged)."""
        if self._raw_text and time.monotonic() > self._expiry:
            self._counts.clear()
            self._raw_text = ""
        return self._raw_text

    def share(self, word):
        """How much of the text is `word`."""
        if self._counts and time.monotonic() > self._expiry:
            self._counts.clear()
            self._raw_text = ""
        return self._counts.get(word, 0) / self._total
