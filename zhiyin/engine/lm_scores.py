"""What the LM says of each candidate in the current context: exact scores,
and until those are computed, upper bounds that cost no pass."""

import time

from . import tuning


class LmScores:
    """Remembered until the context changes (forget)."""

    def __init__(self, lm):
        self.lm = lm
        self.exact = {}  # word -> log P(word | context)
        self.bounds = {}  # word -> an upper bound of it, for the others looked up
        self._right = {}  # (word, text after the cursor) -> log P(the text | context + word)
        self._commit = {}  # word -> log P(<|commit|> | context + word)
        self.seconds = 0.0  # spent in the LM since the caller last reset it

    def forget(self):
        """The context changed."""
        self.exact.clear()
        self.bounds.clear()
        self._right.clear()
        self._commit.clear()
        self.lm.clear_prefix_cache()

    def _commit_weight(self):
        if tuning.COMMIT_TOP > 0:
            return 0.0  # applied only to the leading COMMIT_TOP finalists in ranking.py
        w = tuning.COMMIT_WEIGHT
        return w if (w and getattr(self.lm, "commit_token_id", None) is not None) else 0.0

    def _sync_tail_healing(self):
        if hasattr(self.lm, "tail_healing"):
            self.lm.tail_healing = bool(tuning.BPE_TOKEN_HEALING)

    def look_up(self, words):
        """Give each word a score or a bound, without a pass: the first
        token's log-probability is exact for a word of one token (unless
        COMMIT_WEIGHT scores <|commit|> after it), a bound for the rest."""
        self._sync_tail_healing()
        t = time.perf_counter()
        cw = self._commit_weight()
        new = [w for w in words if w not in self.exact and w not in self.bounds]
        if new:
            for w, logp, tokens in zip(new, *self.lm.first_token(new)):
                (self.exact if (tokens == 1 and not cw) else self.bounds)[w] = logp
        self.seconds += time.perf_counter() - t
        self.tighten(words)

    def tighten(self, words):
        """Lower the words' bounds by the token prefixes already evaluated, or
        settle them where all are."""
        t = time.perf_counter()
        cw = self._commit_weight()
        for w in words:
            bound = self.bounds.get(w)
            if bound is None:
                continue
            logp, exact = self.lm.partial_score(w, cw) if cw else self.lm.partial_score(w)
            if logp is None:
                continue
            if exact:
                self.exact[w] = logp
                del self.bounds[w]
            elif logp < bound:
                self.bounds[w] = logp
        self.seconds += time.perf_counter() - t

    def score(self, words):
        """Exact scores for `words`, which have bounds; one pass."""
        for w, logp in self.of(words).items():
            self.exact[w] = logp
            del self.bounds[w]

    def of(self, words):
        """{word: log P(word | context)}, not remembered; one pass at most."""
        self._sync_tail_healing()
        t = time.perf_counter()
        cw = self._commit_weight()
        scores = dict(zip(words, self.lm.score_tree(words, cw) if cw else self.lm.score_tree(words))) if words else {}
        self.seconds += time.perf_counter() - t
        return scores

    def first_logp(self, word):
        """The log-probability of the word's first token."""
        self._sync_tail_healing()
        if getattr(self.lm, "tail_heal_active", lambda: False)():
            return self.lm.first_token([word])[0][0]
        return float(self.lm._last_lp_np[self.lm.encode_cand(word)[0]]) - self.lm._space_logz

    # ------------------------------------------------------------ what a pass costs

    def prefixes(self, word):
        """The token prefixes a pass must evaluate to score `word`."""
        self._sync_tail_healing()
        if getattr(self.lm, "tail_heal_active", lambda: False)():
            merged, ids = self.lm._healed_cand(word)
            end = len(ids) + (1 if self._commit_weight() else 0)
            tag = "prev" if merged else "cur"
            return {(tag, tuple(ids[:d])) for d in range(1, end)}
        ids = self.lm.encode_cand(word)
        end = len(ids) + (1 if self._commit_weight() else 0)
        return {tuple(ids[:d]) for d in range(1, end)}

    def evaluated(self, prefix):
        if isinstance(prefix, tuple) and len(prefix) == 2 and prefix[0] in ("prev", "cur"):
            return prefix[1] in (self.lm._prev_prefix_lp if prefix[0] == "prev" else self.lm._prefix_lp)
        return prefix in self.lm._prefix_lp

    def fit(self, words, budget):
        """Whether scoring `words` takes at most `budget` new prefixes."""
        new = set()
        for w in words:
            new.update(p for p in self.prefixes(w) if not self.evaluated(p))
            if len(new) > budget:
                return False
        return True

    # ------------------------------------------------------------ the text after the cursor

    def right_logps(self, words, right):
        """log P(`right` | context + word) for each of `words`: the tokens of
        `right` scored after the word's own, through the prefixes after the
        context that both backends evaluate as one tree, so the words' own
        prefixes are mostly evaluated already. The word and `right` are
        tokenized apart: every word is followed by the same tokens, which
        keeps their scores comparable, though a token across the boundary
        is never tried. Without a tree pass (no context fed yet: rare), the
        LM's score of each word with `right`, tokenized together, less the
        word's alone, which costs two passes."""
        self._sync_tail_healing()
        t = time.perf_counter()
        lm = self.lm
        new = [w for w in dict.fromkeys(words) if (w, right) not in self._right]
        if new and lm.has_tree_kernel():
            tail = lm.encode(right)
            heal = getattr(lm, "tail_heal_active", lambda: False)()
            if heal:
                cur_ids, prev_ids = {}, {}
                for w in new:
                    merged, base_ids = lm._healed_cand(w)
                    (prev_ids if merged else cur_ids)[w] = base_ids + tail
                if cur_ids:
                    cur_steps = {w: range(len(s) - len(tail), len(s)) for w, s in cur_ids.items()}
                    lm._eval_prefixes(list(dict.fromkeys(tuple(cur_ids[w][:d]) for w in cur_ids for d in cur_steps[w])))
                    for w, s in cur_ids.items():
                        self._right[w, right] = sum(float(lm._prefix_lp[tuple(s[:d])][s[d]]) for d in cur_steps[w])
                if prev_ids:
                    prev_steps = {w: range(len(s) - len(tail), len(s)) for w, s in prev_ids.items()}
                    lm._eval_prefixes(list(dict.fromkeys(tuple(prev_ids[w][:d]) for w in prev_ids for d in prev_steps[w])), use_prev=True)
                    for w, s in prev_ids.items():
                        self._right[w, right] = sum(float(lm._prev_prefix_lp[tuple(s[:d])][s[d]]) for d in prev_steps[w])
            else:
                ids = {w: lm.encode_cand(w) + tail for w in new}
                steps = {w: range(len(s) - len(tail), len(s)) for w, s in ids.items()}
                lm._eval_prefixes(list(dict.fromkeys(tuple(ids[w][:d]) for w in new for d in steps[w])))
                for w, s in ids.items():
                    self._right[w, right] = sum(float(lm._prefix_lp[tuple(s[:d])][s[d]]) for d in steps[w])
        elif new:
            both = lm.score_tree([w + right for w in new])
            for w, logp, word_logp in zip(new, both, lm.score_tree(new)):
                self._right[w, right] = logp - word_logp
        self.seconds += time.perf_counter() - t
        return [self._right[w, right] for w in words]

    def commit_logps(self, words):
        """log P(<|commit|> | context + word) for each of `words`, evaluated in
        one tree pass over their full token sequences."""
        cid = getattr(self.lm, "commit_token_id", None)
        if cid is None:
            return [0.0 for _ in words]
        self._sync_tail_healing()
        t = time.perf_counter()
        lm = self.lm
        new = [w for w in dict.fromkeys(words) if w not in self._commit]
        if new and lm.has_tree_kernel():
            heal = getattr(lm, "tail_heal_active", lambda: False)()
            if heal:
                cur_ids, prev_ids = {}, {}
                for w in new:
                    merged, s = lm._healed_cand(w)
                    (prev_ids if merged else cur_ids)[w] = tuple(s)
                cur_seqs = [seq for seq in dict.fromkeys(cur_ids.values()) if seq]
                if cur_seqs:
                    lm._eval_prefixes(cur_seqs)
                prev_seqs = [seq for seq in dict.fromkeys(prev_ids.values()) if seq]
                if prev_seqs:
                    lm._eval_prefixes(prev_seqs, use_prev=True)
                for w, seq in cur_ids.items():
                    self._commit[w] = float(lm._prefix_lp[seq][cid]) if seq else float(lm._last_lp_np[cid])
                for w, seq in prev_ids.items():
                    self._commit[w] = float(lm._prev_prefix_lp[seq][cid]) if seq else float(lm._prev_last_lp_np[cid])
            else:
                ids = {w: tuple(lm.encode_cand(w)) for w in new}
                seqs = [seq for seq in dict.fromkeys(ids.values()) if seq]
                if seqs:
                    lm._eval_prefixes(seqs)
                for w, seq in ids.items():
                    self._commit[w] = float(lm._prefix_lp[seq][cid]) if seq else float(lm._last_lp_np[cid])
        elif new:
            for w, total, raw in zip(new, lm.score_tree(new, 1.0), lm.score_tree(new)):
                self._commit[w] = total - raw
        self.seconds += time.perf_counter() - t
        return [self._commit[w] for w in words]
