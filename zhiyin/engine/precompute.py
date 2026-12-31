"""Evaluates token prefixes the next key will likely need, while the user is
between two keys. It changes no ranking, only how long the next one takes.
Each method returns how many prefixes it evaluated."""

import math

from . import tuning


class Precomputer:
    def __init__(self, lexicon, personal, lm):
        self.lexicon = lexicon
        self.personal = personal
        self.lm = lm
        self._leads = {}  # (space pending, symbol) -> _lead_tokens' answer

    def after_context(self, k):
        """The k likeliest next tokens, right after the context changed."""
        import numpy as np

        logps = self.lm._last_lp_np
        k = min(k, len(logps))
        if not self.lm.has_tree_kernel() or k <= 0:
            return 0
        top = np.argpartition(logps, -k)[-k:]
        top = top[np.argsort(logps[top])[::-1]]
        return self.lm.precompute_tokens([int(token) for token in top])

    def for_symbol(self, symbol, k):
        """After the first key: the first tokens of the k likeliest characters
        that words read from this symbol start with."""
        if k <= 0:
            return 0
        logps, uni = self.lm._last_lp_np, self.personal.uni

        def priority(lead):
            token, char, count = lead
            return float(logps[token]) + tuning.PRIORITY_COUNT_WEIGHT * math.log((count or 0.5) + 100 * uni[char])

        leads = sorted(self._lead_tokens(symbol), key=priority, reverse=True)
        return self.lm.precompute_tokens([token for token, _, _ in leads[:k]]) if leads else 0

    def for_candidates(self, candidates, k):
        """After a short word keystroke: the first k short candidates in full,
        as the next key may extend one of them. Long sentence candidates are
        skipped so background precompute never locks the engine or evicts
        active prefix cache entries."""
        if k <= 0 or not self.lm.has_tree_kernel():
            return 0
        short = [w for w in candidates[:k] if len(w) <= 4]
        prefixes = dict.fromkeys(tuple(self.lm.encode_cand(w)) for w in short)
        new = [p for p in prefixes if p and p not in self.lm._prefix_lp]
        return self.lm._eval_prefixes(new) if new else 0

    def _lead_tokens(self, symbol):
        """[(first token, the commonest character starting with it, that
        one's count)] of Lexicon.leads."""
        key = (self.lm._pending_space, symbol)
        if key not in self._leads:
            best = {}
            for char, count in self.lexicon.leads.get(symbol, {}).items():
                token = self.lm.encode_cand(char)[0]
                if token not in best or count > best[token][2]:
                    best[token] = (token, char, count)
            self._leads[key] = list(best.values())
        return self._leads[key]
