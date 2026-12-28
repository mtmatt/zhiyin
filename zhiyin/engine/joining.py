"""Joins several lexicon words into one candidate, for text that is no single
word: by frequency alone, or led by the LM."""

import collections

import numpy as np

MAX_PIECE = 4  # characters a joined word has at most
NEXT_WORDS_LIMIT = 20_000  # texts and groups whose next words LmJoiner remembers


def join_by_frequency(lexicon, groups, beam=4, keep=6):
    """[(text, pieces, quality)]: the best `keep` joins of two or more words
    covering all groups (quality as in Lexicon.match, the worst piece's)."""
    n = len(groups)
    paths = [[] for _ in range(n + 1)]  # paths[i]: (score, pieces, quality) for groups[:i]
    paths[0] = [(0.0, (), 0)]
    for i in range(n):
        paths[i] = sorted(paths[i], key=lambda x: (x[2], -x[0]))[:beam]
        for j in range(i + 1, min(n, i + MAX_PIECE) + 1):
            for word, q, freq in lexicon.match(groups[i:j])[:beam]:
                for score, pieces, quality in paths[i]:
                    paths[j].append((score + freq, pieces + (word,), max(q, quality)))
    done = sorted((p for p in paths[n] if len(p[1]) > 1), key=lambda x: (x[2], -x[0]))
    return [("".join(pieces), pieces, quality) for _, pieces, quality in done[:keep]]


class JoinJob(collections.namedtuple("JoinJob", "groups beam keep whole")):
    """One split of the keys for LmJoiner to join words for: its groups, how
    many partial texts go on per position, how many joins it offers, and
    whether only words whose every character is spelled out join (a whole
    syllable, tone optional)."""


class _Search:
    """A JoinJob under way."""

    def __init__(self, job):
        self.groups, self.beam, self.keep, self.whole = job
        # ends[i]: (estimated score, text, pieces) of partial texts covering groups[:i]
        self.ends = [[(0.0, "", ())]] + [[] for _ in job.groups]

    def key(self, i):
        """What the partial texts at position i depend on (with the context)."""
        return self.whole, self.beam, self.groups[:i]


def _best_texts(states, limit):
    """{text: state} of the `limit` best-scored texts, best first."""
    best = {}
    for state in sorted(states, key=lambda s: -s[0]):
        if state[1] not in best:
            best[state[1]] = state
            if len(best) == limit:
                break
    return best


class LmJoiner:
    """join_by_frequency led by the LM instead: a beam search over the groups
    in which each step may extend a partial text with any lexicon word
    matching the next groups, ranked by the LM's next-token distribution
    after that text, so a rarer character the context calls for (逼 in
    你最牛逼, ㄋㄧㄗㄨㄟㄋㄧㄡㄅㄧ) is not cut by frequency.

    A partial text's exact score plus the next word's first-token log-
    probability estimates the longer text's (only an estimate: tokens can
    merge across the join, as 想象 does); the best 2*beam estimates at
    each position get exact scores and the best `beam` of those go on.

    The partial texts at position i depend only on groups[:i] and the beam,
    and a word's estimate after a text only on the text and the word's
    groups; the next key changes only the last group or adds one, so both
    are kept until the context changes and a key costs a pass or two, not two
    per character. The searches of one key run in step, so that each
    position shares one pass over the LM.
    """

    def __init__(self, lexicon, lm):
        self.lexicon = lexicon
        self.lm = lm
        self._states = {}  # _Search.key -> the partial texts that go on, exactly scored
        self._next_words = {}  # (whole, text, groups) -> the words that may follow the text
        self._span_tokens = {}  # (whole, spaced, groups) -> (tokens_np, words_tuple)
        self._first_tokens = ({}, {})  # word -> _first_token's answer, by whether a space is pending
        self._version = lexicon.matches_version

    def forget(self):
        """The context changed."""
        self._states.clear()
        self._next_words.clear()

    def join(self, jobs):
        """For each JoinJob: [(text, pieces, 0)], its best joins of two or
        more words typed in order (join_by_frequency offers the rest)."""
        if self._version != self.lexicon.matches_version:
            self.forget()  # built from match()'s order
            self._span_tokens.clear()
            self._version = self.lexicon.matches_version
        searches = [_Search(job) for job in jobs]
        for i in range(max(len(s.groups) for s in searches)):
            active = [s for s in searches if i < len(s.groups) and s.ends[i]]
            if i:
                self._score_states(active, i)
            self._extend(active, i)
        return self._best_joins(searches)

    def _evaluate(self, texts):
        """Have the LM's next-token distribution after each text at hand."""
        prefixes = list(dict.fromkeys(tuple(self.lm.encode_cand(t)) for t in texts))
        if prefixes:
            self.lm._eval_prefixes(prefixes)

    def _score_states(self, searches, i):
        """Exact scores for the best estimates at position i."""
        pending = {}
        for s in searches:
            if s.key(i) not in self._states and s.key(i) not in pending:
                pending[s.key(i)] = s.beam, _best_texts(s.ends[i], 2 * s.beam)
        self._evaluate(text for _, best in pending.values() for text in best)
        for key, (beam, best) in pending.items():
            ranked = sorted(zip(self.lm.score_cached(list(best)), best), key=lambda x: -x[0])[:beam]
            self._states[key] = [(score, text, best[text][2]) for score, text in ranked]

    def _extend(self, searches, i):
        """Append every word that may follow at position i."""
        steps = []
        new = []
        for s in searches:
            states = self._states[s.key(i)] if i else s.ends[0]
            spans = [s.groups[i:j] for j in range(i + 1, min(len(s.groups), i + MAX_PIECE) + 1)]
            steps.append((s, states, spans))
            new += [
                text for _, text, _ in states
                if text and any((s.whole, text, span) not in self._next_words for span in spans)
            ]
        self._evaluate(new)
        for s, states, spans in steps:
            for score, text, pieces in states:
                for span in spans:
                    for logp, word in self._words_after(text, span, s.whole):
                        s.ends[i + len(span)].append((score + logp, text + word, pieces + (word,)))

    def _best_joins(self, searches):
        finals = [
            _best_texts([state for state in s.ends[-1] if len(state[2]) > 1], 2 * s.keep)  # match() has the rest
            for s in searches
        ]
        texts = list(dict.fromkeys(text for best in finals for text in best))
        scores = dict(zip(texts, self.lm.score_tree(texts)))
        return [
            [(text, best[text][2], 0) for text in sorted(best, key=lambda t: -scores[t])[:s.keep]]
            for s, best in zip(searches, finals)
        ]

    def _words_after(self, text, span, whole):
        """[(estimated log-probability, word)] of the words that may extend
        `text` over the groups `span`, from the LM's next-token distribution
        after the text."""
        key = (whole, text, span)
        words = self._next_words.get(key)
        if words is not None:
            return words
        lm = self.lm
        if text:
            dist, space_logz, spaced = lm._prefix_lp[tuple(lm.encode_cand(text))], 0.0, False
        else:
            dist, space_logz, spaced = lm._last_lp_np, lm._space_logz, lm._pending_space
        skey = (whole, spaced, span)
        cached = self._span_tokens.get(skey)
        if cached is None:
            tokens_list = []
            words_list = []
            # Words of several tokens share their first token's estimate: a rare
            # character's first byte token is shared by dozens. The commonest two
            # per first token go on.
            sharing = collections.Counter()
            for word, quality, _ in self.lexicon.match(span):
                if quality:
                    break  # match() sorts quality 0 first, then by frequency
                # A character only in a reading it is joinable in, among those
                # its group matched at quality 0 (the group starts the syllable).
                if len(word) == 1 and not any(
                    (word, syl) in self.lexicon.joinable
                    for (syl,) in self.lexicon.readings[word] if syl.startswith(span[0])
                ):
                    continue
                if whole and not self.lexicon.spells(span, word):
                    continue
                token, shared = self._first_token(word, spaced)
                if shared is not None:
                    sharing[shared] += 1
                    if sharing[shared] > 2:
                        continue
                tokens_list.append(token)
                words_list.append(word)
            if len(self._span_tokens) > NEXT_WORDS_LIMIT:
                self._span_tokens.clear()
            cached = (np.array(tokens_list, dtype=np.intp), tuple(words_list))
            self._span_tokens[skey] = cached
        tokens_np, words_tuple = cached
        if len(words_tuple) == 0:
            words = []
        elif isinstance(dist, np.ndarray):
            if space_logz:
                vals = (dist[tokens_np].astype(np.float64) - space_logz).tolist()
            else:
                vals = dist[tokens_np].astype(np.float64).tolist()
            words = list(zip(vals, words_tuple))
        else:
            words = [(float(dist[int(t)]) - space_logz, w) for t, w in zip(tokens_np, words_tuple)]
        if len(self._next_words) > NEXT_WORDS_LIMIT:
            self._next_words.clear()
        self._next_words[key] = words
        return words

    def _first_token(self, word, spaced):
        """(the word's first LM token, what words of several tokens share
        their estimate by: None for a word of one token). `spaced`: the word
        follows a space the LM has not been fed yet."""
        known = self._first_tokens[spaced]
        hit = known.get(word)
        if hit is None:
            ids = self.lm.encode_cand(word) if spaced else self.lm.encode(word)
            shared = None if len(ids) == 1 else tuple(ids[:2]) if spaced else ids[0]
            hit = known[word] = (ids[0], shared)
        return hit
