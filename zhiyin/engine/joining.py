"""Joins several lexicon words into one candidate, for text that is no single
word: by frequency alone, or led by the LM."""

import collections

import numpy as np

from char_ngram import toneless

from . import tuning

MAX_PIECE = 4  # characters a joined word has at most
NEXT_WORDS_LIMIT = 20_000  # texts and groups whose next words LmJoiner remembers


def _is_joinable_piece(lexicon, word, group):
    """Whether `word` is allowed as a single-character piece for `group`: multi-char
    words always pass; a single character passes only if at least one of its
    readings starting with `group` is in `lexicon.joinable`."""
    return len(word) != 1 or any(
        (word, syl) in lexicon.joinable
        for (syl,) in lexicon.readings[word]
        if syl.startswith(group)
    )


def join_by_frequency(lexicon, groups, beam=4, keep=6):
    """[(text, pieces, quality)]: the best `keep` joins of two or more words
    covering all groups (quality as in Lexicon.match, the worst piece's)."""
    n = len(groups)
    paths = [[] for _ in range(n + 1)]  # paths[i]: (score, pieces, quality) for groups[:i]
    paths[0] = [(0.0, (), 0)]
    for i in range(n):
        paths[i] = sorted(paths[i], key=lambda x: (x[2], -x[0]))[:beam]
        for j in range(i + 1, min(n, i + MAX_PIECE) + 1):
            span = groups[i:j]
            matches = lexicon.match(span)
            # For single-group spans, skip archaic non-joinable quality-0 readings
            # (e.g. `比` read `ㄅㄧˋ`) when any joinable quality-0 reading exists,
            # while always keeping quality > 0 matches for remaining beam slots.
            if j - i == 1:
                g0 = span[0]
                q0 = [m for m in matches if m[1] == 0]
                q1 = [m for m in matches if m[1] != 0]
                q0_joinable = [m for m in q0 if _is_joinable_piece(lexicon, m[0], g0)]
                if q0_joinable:
                    matches = q0_joinable + q1
            for word, q, freq in matches[:beam]:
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
        self._dag_states = {}  # (toned, beam, use_fusion, typed_prefix) -> [(rank_sc, lm_sc, rp_sc, text, pieces)]
        self._next_words = {}  # (whole, text, groups) -> the words that may follow the text
        self._span_tokens = {}  # (whole, spaced, groups) -> (tokens_np, words_tuple)
        self._dag_span_tokens = {}  # (toned, spaced, span_key) -> (tokens_np, words_tuple, rpriors_tuple)
        self._first_tokens = ({}, {})  # word -> _first_token's answer, by whether a space is pending
        self._version = lexicon.matches_version
        self._dag_readings_version = -1
        self._dag_toneless_idx = None
        self._dag_max_toneless = 0

    def forget(self):
        """The context changed."""
        self._states.clear()
        self._dag_states.clear()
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
            _, _, groups = key
            scored = [
                (score + self._pack_bonus(groups, pieces), text, pieces)
                for score, (_, text, pieces) in zip(self.lm.score_cached(list(best)), best.values())
            ]
            self._states[key] = sorted(scored, key=lambda state: -state[0])[:beam]

    def _extend(self, searches, i):
        """Append every word that may follow at position i."""
        steps = []
        new = []
        for s in searches:
            states = self._states[s.key(i)] if i else s.ends[0]
            spans = self._spans(s.groups, i)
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
                        estimate = score + logp + self._pack_bonus(span, (word,))
                        s.ends[i + len(span)].append((estimate, text + word, pieces + (word,)))

    def _spans(self, groups, i):
        """The runs of `groups` from i on that one word may be typed as: up to
        MAX_PIECE groups, or longer where a domain pack has a word so typed."""
        end = min(len(groups), i + MAX_PIECE)
        spans = [groups[i:j] for j in range(i + 1, end + 1)]
        longest = min(len(groups), i + self.lexicon.max_pack_chars)
        return spans + [groups[i:j] for j in range(end + 1, longest + 1) if self.lexicon.has_pack_word_like(groups[i:j])]

    def _pack_bonus(self, groups, pieces):
        """What a join of `pieces`, typed as `groups`, gains for the domain
        packs' words among them: Lexicon.pack_bonus, by the share of each
        word's groups that are whole syllables (see tuning.PACK_BONUS)."""
        if not self.lexicon.pack_bonus:
            return 0.0
        total, i = 0.0, 0
        for word in pieces:
            bonus = self.lexicon.pack_bonus.get(word)
            if bonus:
                total += bonus * self.lexicon.share_spelled(groups[i:i + len(word)], word)
            i += len(word)
        return total

    def _best_joins(self, searches):
        finals = [
            _best_texts([state for state in s.ends[-1] if len(state[2]) > 1], 2 * s.keep)  # match() has the rest
            for s in searches
        ]
        texts = list(dict.fromkeys(text for best in finals for text in best))
        scores = dict(zip(texts, self.lm.score_tree(texts)))
        return [
            [
                (text, best[text][2], 0)
                for text in sorted(best, key=lambda t: -(scores[t] + self._pack_bonus(s.groups, best[t][2])))[:s.keep]
            ]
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
                if len(word) > MAX_PIECE and word not in self.lexicon.pack_bonus:
                    continue  # there for the packs' words alone (_spans)
                if not _is_joinable_piece(self.lexicon, word, span[0]):
                    continue
                if whole and not self.lexicon.spells(span, word):
                    continue
                token, shared = self._first_token(word, spaced)
                if shared is not None:
                    sharing[shared] += 1
                    if sharing[shared] > 6:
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

    # ------------------------------------------------------------ Unified Exact Phonetic-DAG

    def _ensure_dag_index(self):
        """Build compact toneless whole-syllable lookup table over Traditional
        lexicon words (len 1..MAX_PIECE, or a pack's of any length, with
        corpus/personal support) & phrases."""
        lex = self.lexicon
        if self._dag_toneless_idx is not None and self._dag_readings_version == lex.readings_version:
            return
        toneless_map = collections.defaultdict(list)
        seen_toneless = collections.defaultdict(set)
        occ = lex.occ
        p_uni = lex.personal.uni
        joinable = lex.joinable
        standalone = {
            (ch, syl) for ch, syls in tuning.STANDALONE_READINGS.items() for syl in syls
        }
        items = []
        for word, rs in lex.readings.items():
            if (len(word) > MAX_PIECE and word not in lex.pack_bonus) or not lex.is_offered(word):
                continue
            c = occ.get(word, 0)
            if len(word) > 1 and c <= 0 and p_uni[word] <= 0:
                continue
            items.append((c + 100 * p_uni[word], word, rs))
        for word, (_, rs) in lex._phrases.items():
            if len(word) <= MAX_PIECE:
                items.append((occ.get(word, 0) + 100 * p_uni[word], word, rs))
        items.sort(key=lambda x: -x[0])

        for _, word, rs in items:
            is_single = len(word) == 1
            for r in rs:
                if is_single:
                    syl = r[0]
                    if (word, syl) not in joinable and (word, syl) not in standalone:
                        continue
                tlk = toneless("".join(r))
                if word not in seen_toneless[tlk]:
                    seen_toneless[tlk].add(word)
                    toneless_map[tlk].append(word)

        self._dag_toneless_idx = {k: tuple(v) for k, v in toneless_map.items()}
        self._dag_max_toneless = max((len(k) for k in self._dag_toneless_idx), default=0)
        self._dag_span_tokens.clear()
        self._dag_readings_version = lex.readings_version

    def _dag_span_table(self, toned, spaced, span_key, idx_map, fusion):
        skey = (toned, spaced, bool(fusion), span_key)
        cached = self._dag_span_tokens.get(skey)
        if cached is not None:
            return cached
        entries = idx_map.get(span_key)
        if not entries:
            self._dag_span_tokens[skey] = (None, (), ())
            return self._dag_span_tokens[skey]
        prior_map = None
        if fusion is not None:
            prior_map = fusion.typing._toned_prior if toned else fusion.typing._prior
        tokens_list, words_list, rp_list = [], [], []
        sharing = collections.Counter()
        for word in entries:
            token, shared = self._first_token(word, spaced)
            if shared is not None:
                sharing[shared] += 1
                if sharing[shared] > 6:
                    continue
            rp = 0.0
            if prior_map is not None and len(word) == 1:
                rp = prior_map.get(word, {}).get(span_key, tuning.READING_PRIOR_FLOOR)
            tokens_list.append(token)
            words_list.append(word)
            rp_list.append(rp)
        if len(self._dag_span_tokens) > NEXT_WORDS_LIMIT:
            self._dag_span_tokens.clear()
        cached = (np.array(tokens_list, dtype=np.intp), tuple(words_list), tuple(rp_list))
        self._dag_span_tokens[skey] = cached
        return cached

    def _dag_prefix_states(self, typed, beam, *, final_keep=None, fusion=None):
        """Run the whole-syllable phonetic DAG DP over `typed`, returning
        `(n, states_at)` (reusing `self._dag_states`), or `None` if no
        whole-syllable decomposition covers `typed`. When `final_keep` is set,
        the final position keeps `final_keep` exact whole joins; otherwise it
        keeps `beam` partial states for a trailing `butlast` extension."""
        idx_map = self._dag_toneless_idx
        max_len = self._dag_max_toneless
        n = len(typed)
        if n == 0 or max_len == 0:
            return None

        # Forward + backward reachability DP: only visit symbol positions on a
        # complete valid decomposition from 0 to n.
        fwd = [False] * (n + 1)
        fwd[0] = True
        edges_by_end = [[] for _ in range(n + 1)]
        for i in range(n):
            if not fwd[i]:
                continue
            hi = min(n, i + max_len)
            for j in range(i + 1, hi + 1):
                if typed[i:j] in idx_map:
                    fwd[j] = True
                    edges_by_end[j].append(i)
        if not fwd[n]:
            return None
        bwd = [False] * (n + 1)
        bwd[n] = True
        for j in range(n, 0, -1):
            if not bwd[j]:
                continue
            for i in edges_by_end[j]:
                bwd[i] = True

        lm = self.lm
        use_fusion = fusion is not None
        rp_w = tuning.DAG_READING_PRIOR_WEIGHT if use_fusion else 0.0
        ng_w = fusion.ngram_weight() if use_fusion else 0.0
        ch_b = tuning.DAG_CHAR_BONUS
        pack_bonus = self.lexicon.pack_bonus

        def pack_bonus_of(pieces):  # in full: every syllable here is typed whole
            return sum(pack_bonus.get(piece, 0.0) for piece in pieces) if pack_bonus else 0.0

        states_at = {0: [(0.0, 0.0, 0.0, "", ())]}

        for pos in range(1, n + 1):
            if not (fwd[pos] and bwd[pos]):
                continue
            ckey = (False, beam, use_fusion, typed[:pos])
            cached_states = self._dag_states.get(ckey)
            if cached_states is not None:
                states_at[pos] = cached_states
                continue

            valid_prevs = [i for i in edges_by_end[pos] if fwd[i] and bwd[i] and i in states_at]
            active_prefs = []
            for i in valid_prevs:
                for _, _, _, text, _ in states_at[i]:
                    if text:
                        active_prefs.append(tuple(lm.encode_cand(text)))
            if active_prefs:
                # Pass every active prefix (not only missing ones) so _eval_prefixes
                # puts already-cached parents into its eviction `keep` set.
                lm._eval_prefixes(list(dict.fromkeys(active_prefs)))

            raw_ext = {}
            for i in valid_prevs:
                span_key = typed[i:pos]
                for _, lm_sc, rp_sc, text, pieces in states_at[i]:
                    bonus_so_far = pack_bonus_of(pieces)
                    if text:
                        dist = lm._prefix_lp[tuple(lm.encode_cand(text))]
                        space_logz, spaced = 0.0, False
                    else:
                        dist = lm._last_lp_np
                        space_logz, spaced = lm._space_logz, lm._pending_space
                    tokens_np, words_tuple, rps_tuple = self._dag_span_table(
                        False, spaced, span_key, idx_map, fusion
                    )
                    if not words_tuple:
                        continue
                    if isinstance(dist, np.ndarray):
                        vals = (dist[tokens_np].astype(np.float64) - space_logz).tolist()
                    else:
                        vals = [float(dist[int(t)]) - space_logz for t in tokens_np]
                    for val, word, wrp in zip(vals, words_tuple, rps_tuple):
                        cand = text + word
                        new_rp = rp_sc + wrp
                        est = lm_sc + val + rp_w * new_rp + ch_b * len(cand) + bonus_so_far + pack_bonus.get(word, 0.0)
                        old = raw_ext.get(cand)
                        if old is None or est > old[0]:
                            raw_ext[cand] = (est, new_rp, pieces + (word,))

            if not raw_ext:
                states_at[pos] = []
                continue

            is_final = final_keep is not None and pos == n
            top_limit = max(2 * beam, 2 * final_keep) if is_final else 2 * beam
            top_cands = sorted(raw_ext.items(), key=lambda kv: -kv[1][0])[:top_limit]
            cand_texts = [t for t, _ in top_cands]
            if is_final:
                exact_lps = lm.score_tree(cand_texts)
            else:
                self._evaluate(cand_texts)
                exact_lps = lm.score_cached(cand_texts)

            scored = []
            for (cand, (_, cum_rp, pieces)), ex_lp in zip(top_cands, exact_lps):
                ng_sc = fusion.logp(cand) if (use_fusion and ng_w > 0.0) else 0.0
                rk_sc = ex_lp + rp_w * cum_rp + ng_w * ng_sc + ch_b * len(cand) + pack_bonus_of(pieces)
                scored.append((rk_sc, ex_lp, cum_rp, cand, pieces))
            scored.sort(key=lambda x: -x[0])
            kept = scored[: (final_keep if is_final else beam)]
            if len(self._dag_states) > NEXT_WORDS_LIMIT:
                self._dag_states.clear()
            self._dag_states[ckey] = kept
            states_at[pos] = kept

        return n, states_at

    def dag_join(self, typed, toned, beam=None, keep=None, fusion=None):
        """Unified exact phonetic-DAG beam search over toneless whole-syllable
        `typed`, exploring all legal syllable splits simultaneously in a single
        prefix-cached pass (1 GPU tree pass per active position)."""
        if toned:
            return []
        if self._version != self.lexicon.matches_version:
            self.forget()
            self._span_tokens.clear()
            self._dag_span_tokens.clear()
            self._version = self.lexicon.matches_version
        self._ensure_dag_index()
        beam = tuning.DAG_BEAM if beam is None else beam
        keep = tuning.DAG_KEEP if keep is None else keep
        res = self._dag_prefix_states(typed, beam, final_keep=keep, fusion=fusion)
        if res is None:
            return []
        n, states_at = res
        finals = states_at.get(n, [])
        return [(text, pieces, 0) for _, _, _, text, pieces in finals if len(pieces) > 1][:keep]

    def dag_join_butlast(self, typed, toned, beam=None, keep=None, fusion=None):
        """Phonetic DAG for `butlast` inputs (whole syllables followed by one
        trailing first-symbol key): reuses cached `dag_states` over the
        whole-syllable prefix and runs one final LM pass extending with both
        single-character and multi-character words ending in that symbol."""
        if toned or len(typed) < 2:
            return []
        if self._version != self.lexicon.matches_version:
            self.forget()
            self._span_tokens.clear()
            self._dag_span_tokens.clear()
            self._version = self.lexicon.matches_version
        self._ensure_dag_index()
        beam = tuning.DAG_BEAM if beam is None else beam
        keep = tuning.DAG_KEEP if keep is None else keep
        prefix, last_sym = typed[:-1], typed[-1]
        res = self._dag_prefix_states(prefix, beam, final_keep=None, fusion=fusion)
        if res is None:
            return []
        n, states_at = res

        tails = []
        acc = []
        syllables = self.lexicon.syllables

        def collect(pos):
            # Single lexicon words starting at 0 are already found by _add_words.
            if pos > 0 and states_at.get(pos):
                tails.append((pos, tuple(reversed(acc)) + (last_sym,)))
            if len(acc) >= MAX_PIECE - 1:
                return
            # A Zhuyin syllable has 1..=3 non-tone symbols (initial, medial, final).
            for length in (1, 2, 3):
                prev = pos - length
                if prev < 0:
                    break
                syl = prefix[prev:pos]
                if syl in syllables:
                    acc.append(syl)
                    collect(prev)
                    acc.pop()

        collect(n)
        if not tails:
            return []

        lm = self.lm
        active_texts = [
            text
            for start, _ in tails
            for _, _, _, text, _ in states_at[start][:beam]
        ]
        self._evaluate(active_texts)

        use_fusion = fusion is not None
        rp_w = tuning.DAG_READING_PRIOR_WEIGHT if use_fusion else 0.0
        ng_w = fusion.ngram_weight() if use_fusion else 0.0
        ch_b = tuning.DAG_CHAR_BONUS
        pack_bonus = self.lexicon.pack_bonus

        def pack_bonus_of(pieces):
            return sum(pack_bonus.get(piece, 0.0) for piece in pieces) if pack_bonus else 0.0

        raw_ext = {}
        for start, tail_groups in tails:
            for _, lm_sc, rp_sc, text, pieces in states_at[start][:beam]:
                bonus_so_far = pack_bonus_of(pieces)
                for logp, word in self._words_after(text, tail_groups, False):
                    cand = text + word
                    est = lm_sc + logp + rp_w * rp_sc + ch_b * len(cand) + bonus_so_far + pack_bonus.get(word, 0.0)
                    old = raw_ext.get(cand)
                    if old is None or est > old[0]:
                        raw_ext[cand] = (est, rp_sc, pieces + (word,))

        if not raw_ext:
            return []

        top_limit = max(2 * beam, 2 * keep)
        top_cands = sorted(raw_ext.items(), key=lambda kv: -kv[1][0])[:top_limit]
        cand_texts = [t for t, _ in top_cands]
        exact_lps = lm.score_tree(cand_texts)

        scored = []
        for (cand, (_, cum_rp, pieces)), ex_lp in zip(top_cands, exact_lps):
            ng_sc = fusion.logp(cand) if (use_fusion and ng_w > 0.0) else 0.0
            rk_sc = ex_lp + rp_w * cum_rp + ng_w * ng_sc + ch_b * len(cand) + pack_bonus_of(pieces)
            scored.append((rk_sc, cand, pieces))
        scored.sort(key=lambda x: -x[0])
        return [(text, pieces, 0) for _, text, pieces in scored if len(pieces) > 1][:keep]
