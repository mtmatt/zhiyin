"""The words the user committed last, in whatever app: what they are writing
about now. The context before the cursor starts empty in every new message;
this does not. Kept in memory only."""

import collections

import collision_stats as cs

from . import tuning


class RecentWords:
    """The last RECENT_WORDS Chinese words in `words` and those added since."""

    def __init__(self, words=()):
        self._words = collections.deque()  # oldest first
        self._counts = collections.Counter()
        for word in words:
            self.add(word)

    def add(self, word):
        if not cs.is_cjk(word[0]):
            return
        self._words.append(word)
        self._counts[word] += 1
        if len(self._words) > tuning.RECENT_WORDS:
            self._counts[self._words.popleft()] -= 1

    def take_back(self, word):
        """`word`, the last one added, was not meant."""
        if self._words and self._words[-1] == word:
            self._counts[self._words.pop()] -= 1

    def forget(self, word):
        """Drop every `word`, which the user had forgotten."""
        self._words = collections.deque(w for w in self._words if w != word)
        self._counts.pop(word, None)

    def share(self, word):
        """How much of the recent writing is `word`: out of a full window,
        so that the first few words after a start do not count for much."""
        return self._counts.get(word, 0) / tuning.RECENT_WORDS
