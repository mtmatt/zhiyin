"""Orders the candidates of one input. Within a cost, by

    P = a·P_lm(w | text so far)
        + P(keys | w)·(b·P_personal(w) + c·P_personal(w | previous word)
                       + d·P_recent(w) + e·P_screen(w))

(a, b, c: tuning.MIXTURE_WEIGHTS; d: RECENT_WEIGHT; e: SCREEN_WEIGHT).
P(keys | w) is relative to the word that explains the keys best; P_lm has it
too, among its adjustments. Only the top_k words by personal and corpus
frequency, every word the user has typed before and every candidate that is
no lexicon word are scored by the LM; the rest follow by corpus frequency.
P_lm of a Chinese word is first adjusted by the n-gram and the typing model
(ngram.py). When the user types in the middle of a sentence, the n-gram also
scores how each word runs into the Chinese text after the cursor, and the LM
ranks the first few again by it (RIGHT_NGRAM_WEIGHT, RIGHT_LM_TOP).

The LM is what costs time, so words of several tokens start with an upper
bound of their score, which is free (lm_scores.py), and only those that could
reach page one get exact ones.
"""

import math
import time

from char_ngram import toneless

from . import fuzzy, reorder, tuning
from .lexicon import is_traditional
from .mixed import is_mixed_cjk_latin
from .zhuyin import has_tone


def _polish_char_table(lex, toned):
    """Build or return the cached syllable -> ordered characters table used by
    `_homophone_polish`."""
    cache_attr = "_polish_toned_chars" if toned else "_polish_toneless_chars"
    syl_chars = getattr(lex, cache_attr, None)
    if syl_chars is None:
        tmp = {}
        for ch, rs in lex.readings.items():
            if len(ch) != 1 or not is_traditional(ch):
                continue
            c_occ = lex.occ.get(ch, 0)
            for (syl,) in rs:
                if not lex.reading_in_use(ch, syl):
                    continue
                k = syl if toned else toneless(syl)
                tmp.setdefault(k, {})[ch] = max(tmp.get(k, {}).get(ch, -1), c_occ)
        syl_chars = {
            k: tuple(sorted(v, key=lambda x: -v[x]))
            for k, v in tmp.items()
        }
        setattr(lex, cache_attr, syl_chars)
    return syl_chars


def warmup_polish_tables(lex):
    """Pre-build both toned and toneless homophone-polish lookup tables off
    the keystroke path (called at daemon startup)."""
    _polish_char_table(lex, False)
    _polish_char_table(lex, True)


def rank(engine, symbols, raw_keys=None):
    """Ranked candidates and timings in ms: {'total', 'lm', 'scored'}."""
    ranked, costs, timing = _rank_all(engine, symbols, raw_keys)
    words = engine.personal.words
    if words.blocked:  # again: fuzzy.py and reorder.py offer more words than engine.candidates
        ranked = [word for word in ranked if word not in words.blocked]
    if words.custom:
        ranked = _with_custom_on_first_page(ranked, costs, words.custom)
    return ranked, timing


def _with_custom_on_first_page(ranked, costs, custom):
    """`ranked` with the first few words the user added that are typed so but
    fell below page one moved to its end: a name typed by its initials
    alone is too unlikely to the LM to get there by its score."""
    below = [word for word in ranked[tuning.CUSTOM_PAGE:] if word in custom and costs.get(word) == 0]
    moved = below[:tuning.CUSTOM_PAGE_SLOTS]
    if not moved:
        return ranked
    kept = ranked[:tuning.CUSTOM_PAGE - len(moved)]
    return kept + moved + [word for word in ranked[len(kept):] if word not in moved]


def _rank_all(engine, symbols, raw_keys):
    """rank() before the user's own words have their say: (ranked, costs, timing)."""
    start = time.perf_counter()
    costs = engine.candidates(symbols, raw_keys=raw_keys)
    if not costs:
        return [], costs, {"total": 0.0, "lm": 0.0, "scored": 0}
    scores = engine.scores
    if scores:
        scores.seconds = 0.0
    ranking = Ranking(engine, symbols, costs)
    ranked = ranking.order()
    # A name of a pack or the user's typed as is looks mistyped to the LM, which hardly knows it.
    if costs[ranked[0]] == 0 and engine.lexicon.pack_bonus_in(ranked[0]):
        return ranked, costs, _timing(start, scores, ranking)
    rescued_swap = False
    if scores and engine.swaps and len(symbols) >= 2:
        ranked, rescued_swap = reorder.rescue(engine, symbols, ranked, costs)
    if not rescued_swap and scores and engine.fuzzy and len(symbols) >= 3 and not any(is_mixed_cjk_latin(w) for w in ranked[:4]):
        ranked = fuzzy.rescue(engine, symbols, ranked, costs=costs)
    return ranked, costs, _timing(start, scores, ranking)


def _timing(start, scores, ranking):
    return {
        "total": 1000 * (time.perf_counter() - start),
        "lm": 1000 * scores.seconds if scores else 0.0,
        "scored": len(ranking.scored),
    }


class Ranking:
    def __init__(self, engine, symbols, costs):
        self.engine = engine  # read only, but for the scores it remembers
        self.symbols = symbols
        self.costs = costs
        self.occ = engine.lexicon.occ
        self.personal = engine.personal
        self.scores = engine.scores
        self.fusion = engine.fusion
        self.prev = engine.prev
        self.recent = engine.session.recent
        self.on_screen = engine.on_screen
        self._custom = engine.personal.words.custom  # the words the user added
        copied = engine.copied.active()
        self.scored = self._words_to_score(copied)
        self._scored_set = set(self.scored)
        if self.scores is None:
            return  # frequency alone orders them (key), which needs nothing below
        self.scores.look_up(self.scored)
        self._total = self.personal.total
        self._prev_count = self.personal.uni[self.prev] if self.prev else 0
        typed = "".join(symbols)
        self._picked = self.personal.picks.get(typed, {}) if len(symbols) >= tuning.PICK_MIN_SYMBOLS else {}
        # Nats added to each word's LM score, and its variant spellings
        # (NgramFusion.adjustments and variant_groups).
        self._adjust, self._variants, self._right = {}, {}, ""
        self._commit_bonus = {}
        self._single_override = {}
        # How well each word explains the keys, 1 for the best: what the
        # user writes often should not win for keys it is rarely typed as.
        self._fit = {}
        self._keys_logps = {}
        if self.fusion is not None:
            self._right = self.fusion.right_text(engine.after)
            keys_logps = self.fusion.keys_logps(self.scored, costs, symbols)
            self._keys_logps = keys_logps
            best = max(keys_logps.values(), default=0.0)
            self._fit = {w: math.exp(logp - best) for w, logp in keys_logps.items()}
            self._adjust = self.fusion.adjustments(self.scored, keys_logps, self._right, self.scores)
            self._variants = self.fusion.variant_groups(self.scored, self._right)
        for word in copied:
            if word in self._scored_set:
                self._adjust[word] = self._adjust.get(word, 0.0) + tuning.BOOST_BONUS
        if engine.lexicon.pack_bonus or self._custom:
            for word in self.scored:
                bonus = self._added_word_bonus(word)
                if bonus:
                    self._adjust[word] = self._adjust.get(word, 0.0) + bonus
        if tuning.FULL_CHAR_BONUS > 0.0 and not has_tone(symbols) and not getattr(engine, "_last_abbreviated", True):
            cb = tuning.FULL_CHAR_BONUS
            for word in self.scored:
                if costs.get(word, 1) == 0 and word and "\u3400" <= word[0] <= "\u9fff" and not is_mixed_cjk_latin(word):
                    self._adjust[word] = self._adjust.get(word, 0.0) + cb * len(word)
        if tuning.PRONOUN_PREFER_DEFAULT and tuning.PRONOUN_DEFAULT_NATS > 0.0:
            ctx = engine.context
            pen = tuning.PRONOUN_DEFAULT_NATS
            pen_ta = ("她" not in ctx) and (self.personal.uni["她"] == 0)
            pen_ni = ("妳" not in ctx) and (self.personal.uni["妳"] == 0)
            if pen_ta or pen_ni:
                for word in self.scored:
                    delta = 0.0
                    if pen_ta and "她" in word and word.replace("她", "他") in self._scored_set:
                        delta -= pen * word.count("她")
                    if pen_ni and "妳" in word and word.replace("妳", "你") in self._scored_set:
                        delta -= pen * word.count("妳")
                    if delta:
                        self._adjust[word] = self._adjust.get(word, 0.0) + delta

    def _added_word_bonus(self, word):
        """What `word` gains as one the user added (tuning.CUSTOM_BONUS), and
        for the added words in it, theirs or the domain packs'."""
        custom = tuning.CUSTOM_BONUS if word in self._custom and self.costs[word] == 0 else 0.0
        return custom + self._pack_bonus(word)

    def _pack_bonus(self, word):
        """What `word` gains for the domain packs' words in it (see tuning.PACK_BONUS)."""
        bonus = self.engine.lexicon.pack_bonus_in(word)
        if not bonus or self.fusion is None or self.costs[word] > 0:
            return 0.0
        alignment = self.fusion.typing.alignment(word, "".join(self.symbols))
        if alignment is None:
            return 0.0
        return bonus * (1 - (alignment.first_only + alignment.part) / len(word))

    def _words_to_score(self, copied):
        uni, readings, top_k = self.personal.uni, self.engine.lexicon.readings, self.engine.top_k
        words = sorted(
            (w for w in self.costs if w in readings),
            key=lambda w: (self.costs[w], -uni[w], -self.occ.get(w, 0), w),
        )
        return (
            words[:top_k]
            + [w for w in words[top_k:] if uni[w] > 0 or w in copied or w in self._custom]
            + [w for w in self.costs if w not in readings]
        )

    # ------------------------------------------------------------ a word's key

    def key(self, word, bounds=True):
        """What `word` sorts by, highest first: typed-in-order matches first;
        within them the scored words by the mixture, then the rest by
        frequency. With `bounds`, a word without an exact score yet counts
        with its upper bound; without, among the rest, so that no loose bound
        outranks an exact score."""
        frequency = math.log(self.occ.get(word, 0) or 0.5)
        logp = self._word_logp(word, bounds) if self.scores and word in self._scored_set else None
        uni = self.personal.uni[word]
        if logp is None:
            return (-self.costs[word], 0, uni, frequency)
        lm_weight, uni_weight, bi_weight = self.engine.weights
        if tuning.V03_RANKING and getattr(self.engine, "v03", None) and self.engine.v03.ready:
            # In v0.3, apply bounded log-scale piece-level personal/recent/screen
            # bonuses directly in nats (zero linear-probability scale mismatch,
            # strictly monotone-increasing for exact deletion monotonicity).
            personal_nats = self.engine.v03.personal_log_bonus(self, word)
            bonus = tuning.PICK_BONUS * math.log1p(self._picked[word]) if word in self._picked else 0.0
            return (-self.costs[word], 1, logp + personal_nats + bonus, frequency)
        # How much the user, and the text on the screen, uses the word.
        use = uni_weight * uni / self._total if self._total else 0.0
        if self._prev_count:
            use += bi_weight * self.personal.bi[(self.prev, word)] / self._prev_count
        use += tuning.RECENT_WEIGHT * self.recent.share(word) + tuning.SCREEN_WEIGHT * self.on_screen.share(word)
        p = lm_weight * math.exp(logp) + self._fit.get(word, 1.0) * use
        bonus = tuning.PICK_BONUS * math.log1p(self._picked[word]) if word in self._picked else 0.0
        return (-self.costs[word], 1, math.log(max(p, 1e-300)) + bonus, frequency)

    def _own_logp(self, word, bounds):
        """The LM's log-probability of `word`, or its bound if `bounds` (else
        None) until scored, adjusted."""
        logp = self.scores.exact.get(word)
        if logp is None:
            if not bounds:
                return None
            logp = self.scores.bounds[word]
        return logp + self._adjust.get(word, 0.0) + self._commit_bonus.get(word, 0.0)

    def _word_logp(self, word, bounds):
        """_own_logp; for a variant spelling, its group's best instead, less
        how far the n-gram puts it below the group's best spelling. Siblings
        count with bounds only as the word does, so a key with bounds still
        bounds the key once all are scored."""
        override = self._single_override.get(word)
        if override is not None:
            return override + self._commit_bonus.get(word, 0.0)
        own = self._own_logp(word, bounds)
        if own is None or word not in self._variants:
            return own
        group, best_spelling = self._variants[word]
        best = max(s for s in (self._own_logp(v, bounds) for v in group) if s is not None)
        return best + tuning.VARIANT_NGRAM_WEIGHT * (self.fusion.spelling_logp(word, self._right) - best_spelling)

    def _unscored_spellings(self, words):
        """The words still bounded that the keys of `words` come from: the
        words themselves and their variant spellings, each once."""
        return list(dict.fromkeys(
            v for w in words for v in (self._variants[w][0] if w in self._variants else (w,))
            if v in self.scores.bounds
        ))

    def _is_final(self, word):
        """Whether scoring can no longer lower the word's key."""
        return not self._unscored_spellings([word])

    # ------------------------------------------------------------ the order

    def _sorted(self, bounds=True):
        return sorted(self.costs, key=lambda w: self.key(w, bounds), reverse=True)

    def order(self):
        """All candidates, best first; page one (Engine.exact_top) as if every
        word had an exact score."""
        ranked = self._sorted()
        if self.scores is None:
            return ranked
        exact_top = self.engine.exact_top
        page = len(ranked) if exact_top is None else min(exact_top, len(ranked))
        by_bounds = True  # whether words below page one are sorted by bounds
        if not all(map(self._is_final, ranked[:page])):
            by_bounds = self._score_page(ranked, page)
            ranked = self._sorted(by_bounds)
        right = self.engine.after[:max(0, tuning.RIGHT_LM_CHARS)]
        if right and tuning.RIGHT_LM_TOP > 0:
            ranked = self._run_into(right, ranked, by_bounds)
        elif (
            not right
            and tuning.COMMIT_TOP > 0
            and tuning.COMMIT_WEIGHT > 0
            and getattr(self.scores.lm, "commit_token_id", None) is not None
        ):
            ranked = self._commit_boundary(ranked, by_bounds)
        if not right and tuning.HOMOPHONE_POLISH and len(ranked) >= 1:
            ranked = self._homophone_polish(ranked)
        if not right and getattr(tuning, "SINGLE_CHAR_POLISH", False) and len(ranked) >= 2:
            ranked = self._polish_single_chars(ranked, by_bounds)
        if not right and tuning.V03_RANKING and getattr(self.engine, "v03", None) and self.engine.v03.ready:
            ranked = self.engine.v03.rerank(
                self, ranked, self.symbols,
                copy_scores=getattr(self.engine, "_last_copy_scores", None),
            )
        return ranked

    def _polish_single_chars(self, ranked, by_bounds):
        """Plan C: Order-statistic (slot-preserving) traditional standalone
        single-character ordering ONLY when the user explicitly typed a complete
        toned single Zhuyin syllable with no CJK left context.

        Invariants verified against Carbon audit:
          - Untoned input (including all 224 two-key abbreviations & 2-letter
            English) is 100% untouched (gated by `has_tone(typed)`).
          - Uses `self._single_override` instead of mutating `_adjust` or
            popping `_variants` (0/92 VARIANT_CLASSES flips; BidiReranker safe).
          - Filters `singles` against the non-personal floor `outside_ceil` of
            `ranked[top_n:]` so low-rank personalized words never pollute slots
            or create page-1 `#8 < #9` inversions.
          - Works identically when `COMMIT_TOP == 0` or `COMMIT_WEIGHT == 0`.
          - Reading-conditioned traditional key (`log1p(occ)` paired with
            `keys_logp` + `VARIANT_CLASSES` max-pooling) prevents polyphone
            leaks (`的` on `ㄉㄧˋ`, `沒` on `ㄇㄛˋ`, `把` on `ㄅㄚˋ`).
        """
        if self.scores is None or self.fusion is None or self.fusion._left:
            return ranked
        typed = "".join(self.symbols)
        if not has_tone(typed) or toneless(typed) not in self.engine.lexicon.syllables:
            return ranked

        page = min(self.engine.exact_top or 9, len(ranked))
        cw = tuning.COMMIT_WEIGHT
        use_commit = (
            cw > 0.0
            and tuning.COMMIT_TOP > 0
            and bool(self.scores._commit)
            and getattr(self.scores.lm, "commit_token_id", None) is not None
        )
        top_n = min(page, tuning.COMMIT_TOP) if use_commit else page
        head = ranked[:top_n]
        if len(head) < 2:
            return ranked

        # Non-personal score ceiling outside `head` (before `_commit_bonus`,
        # apples-to-apples). Any candidate in `head` below this ceiling only
        # reached page 1 via personal/pick bonuses and must NOT enter `slots`.
        outside_ceil = max(
            (
                wl for u in ranked[top_n:]
                if self.costs.get(u, 1) == 0 and u in self._scored_set
                for wl in (self._word_logp(u, bounds=by_bounds),)
                if wl is not None
            ),
            default=-1e9,
        )

        singles = []
        for w in head:
            if (
                len(w) == 1
                and self.costs.get(w, 1) == 0
                and w in self._keys_logps
                and w in self.scores.exact
                and (not use_commit or w in self.scores._commit)
            ):
                raw_no_cm = self._word_logp(w, bounds=False)
                if raw_no_cm is not None and raw_no_cm >= outside_ceil:
                    singles.append(w)
        if len(singles) < 2:
            return ranked

        # Capture exact original non-personal `_word_logp` slots BEFORE applying
        # temporary `_commit_bonus`, so slots remain on the exact same scale as
        # `outside_ceil` and `ranked[top_n:]` (guaranteeing min(slots) >= outside_ceil
        # and zero `#8 < #9` cross-page slot inversions).
        slots = sorted(
            (self._word_logp(w, bounds=False) for w in singles),
            reverse=True,
        )

        saved_cm = dict(self._commit_bonus)
        try:
            if use_commit:
                for sw, sclp in self.scores._commit.items():
                    self._commit_bonus[sw] = cw * float(sclp)

            w_lm = getattr(tuning, "SINGLE_CHAR_LM_WEIGHT", 0.20)
            w_occ = getattr(tuning, "SINGLE_CHAR_OCC_WEIGHT", 0.80)
            w_klp = getattr(tuning, "SINGLE_CHAR_KEYS_WEIGHT", 1.15)
            ctx = self.engine.context
            pen = tuning.PRONOUN_DEFAULT_NATS if tuning.PRONOUN_PREFER_DEFAULT else 0.0
            pen_ta = pen > 0.0 and ("她" not in ctx) and (self.personal.uni["她"] == 0) and ("他" in singles)
            pen_ni = pen > 0.0 and ("妳" not in ctx) and (self.personal.uni["妳"] == 0) and ("你" in singles)

            # Step 1: Raw reading-conditioned traditional score per single char
            # (using `_own_logp` so VARIANT_CLASSES max-pooling is applied cleanly once;
            # variant-group siblings pool their shared corpus counts so 裡/里/裏
            # is not penalized by corpus spelling fragmentation).
            raw_sc = {}
            for w in singles:
                own = self._own_logp(w, bounds=False)
                if w in self._variants:
                    group, _ = self._variants[w]
                    eff_occ = sum(self.occ.get(v, 0) for v in group)
                else:
                    eff_occ = self.occ.get(w, 0)
                sc = (
                    w_lm * own
                    + w_occ * math.log1p(eff_occ)
                    + w_klp * self._keys_logps.get(w, 0.0)
                )
                if pen_ta and w == "她":
                    sc -= pen
                elif pen_ni and w == "妳":
                    sc -= pen
                raw_sc[w] = sc

            # Step 2: Preserve VARIANT_CLASSES group max-pooling (`裡 > 里`, etc.).
            final_sc = {}
            for w in singles:
                if w in self._variants:
                    group, best_spelling = self._variants[w]
                    g_best = max(raw_sc[v] for v in group if v in raw_sc)
                    final_sc[w] = g_best + tuning.VARIANT_NGRAM_WEIGHT * (
                        self.fusion.spelling_logp(w, self._right) - best_spelling
                    )
                else:
                    final_sc[w] = raw_sc[w]

            ordered = sorted(
                singles,
                key=lambda w: (final_sc[w], self.occ.get(w, 0), w),
                reverse=True,
            )

            # Map ordered[k] 1-to-1 onto slots[k] via `_single_override` (leaving
            # `_adjust` and `_variants` untouched). Synchronize every member of
            # any touched VARIANT_CLASSES group (both inside `singles` and in
            # `ranked[top_n:]`) to its group anchor slot so variant gaps are
            # never compressed or inverted by downstream rerankers.
            assigned_slot = dict(zip(ordered, slots))
            touched_groups = {}
            for w in ordered:
                if w in self._variants:
                    group, best_spelling = self._variants[w]
                    g_key = tuple(group)
                    if g_key not in touched_groups:
                        touched_groups[g_key] = (w, best_spelling)

            for w, target_slot in assigned_slot.items():
                self._single_override[w] = target_slot - self._commit_bonus.get(w, 0.0)

            for g_key, (w_rep, best_spelling) in touched_groups.items():
                rep_sp = self.fusion.spelling_logp(w_rep, self._right)
                g_slot = assigned_slot[w_rep] - tuning.VARIANT_NGRAM_WEIGHT * (rep_sp - best_spelling)
                for v in g_key:
                    if v == w_rep:
                        continue
                    v_var_slot = g_slot + tuning.VARIANT_NGRAM_WEIGHT * (
                        self.fusion.spelling_logp(v, self._right) - best_spelling
                    )
                    if v in assigned_slot:
                        # Preserve full VARIANT_NGRAM_WEIGHT gap below w_rep
                        # without inflating v above its assigned slot.
                        v_slot = min(assigned_slot[v], v_var_slot)
                        self._single_override[v] = v_slot - self._commit_bonus.get(v, 0.0)
                    elif v in self._scored_set:
                        # Tail variant sibling in ranked[top_n:]: anchor strictly
                        # below w_rep both with and without `_commit_bonus`.
                        self._single_override[v] = v_var_slot - self._commit_bonus.get(v, 0.0)

            reordered_head = sorted(head, key=lambda w: self.key(w, bounds=by_bounds), reverse=True)
            return reordered_head + ranked[top_n:]
        finally:
            self._commit_bonus.clear()
            self._commit_bonus.update(saved_cm)

    def _homophone_polish(self, ranked):
        """Rescue 1-char left-context beam drops on whole sentences (>= 6 chars)
        in ONE batched score_tree pass (~2 ms; 0 ms on 2-5 char inputs)."""
        top1 = ranked[0]
        if (
            len(top1) < tuning.HOMOPHONE_POLISH_MIN_CHARS
            or self.costs.get(top1, 1) != 0
            or self.scores is None
            or not self.scores.lm.has_tree_kernel()
            or getattr(self.engine, "_last_abbreviated", True)
            or not all("\u3400" <= ch <= "\u9fff" for ch in top1)
        ):
            return ranked

        typed = "".join(self.symbols)
        toned = has_tone(self.symbols)
        lex = self.engine.lexicon
        syl_chars = _polish_char_table(lex, toned)

        # Align `top1` characters to exact syllables in `typed` via DP
        n_ch = len(top1)
        n_ty = len(typed)
        dp = {0: ()}
        for ci, ch in enumerate(top1):
            rs = lex.readings.get(ch)
            if not rs:
                return ranked
            opts = tuple(dict.fromkeys((r[0] if toned else toneless(r[0])) for r in rs))
            nxt = {}
            for pos, path in dp.items():
                for syl in opts:
                    end = pos + len(syl)
                    if end <= n_ty and typed[pos:end] == syl and end not in nxt:
                        nxt[end] = path + (syl,)
            dp = nxt
            if not dp:
                return ranked
        syls = dp.get(n_ty)
        if syls is None or len(syls) != n_ch:
            return ranked

        # Identify the worst positions using exact cached token-level LM surprise
        # mapped onto characters + right-neighbor blame propagation (a wrong
        # character at i often looks plausible from the left and spikes surprise
        # at i+1, e.g. 之潭 / 維斯特法倫 / 部分組人 / 條碼前追). Zero extra GPU calls
        # when top1's prefixes are already cached!
        lm = self.scores.lm
        fusion = self.fusion
        ng = fusion.ngram if fusion is not None else None
        top1_ids = lm.encode_cand(top1)
        need_p = [tuple(top1_ids[:d]) for d in range(1, len(top1_ids)) if tuple(top1_ids[:d]) not in lm._prefix_lp]
        if need_p:
            lm._eval_prefixes(need_p)

        # Map exact per-token LM log-probs onto character indices 0..n_ch-1
        tok_lp = []
        for ti, tid in enumerate(top1_ids):
            if ti == 0:
                lp = float(lm._last_lp_np[tid]) - lm._space_logz
            else:
                dist_t = lm._prefix_lp.get(tuple(top1_ids[:ti]))
                lp = float(dist_t[tid]) if dist_t is not None else 0.0
            tok_lp.append(lp)

        char_lm = [0.0] * n_ch
        n_tok = len(top1_ids)
        if n_tok > 0:
            # Assign each character i to the token(s) covering top1[:i+1]
            # (backend-agnostic: no tokenizer.decode required).
            pref_lens = [0] + [len(lm.encode_cand(top1[: k + 1])) for k in range(n_ch)]
            i = 0
            while i < n_ch:
                start_t = pref_lens[i]
                j = i + 1
                while j < n_ch and pref_lens[j] == start_t:
                    j += 1
                end_t = min(n_tok, max(start_t + 1, pref_lens[j]))
                seg_lp = sum(tok_lp[start_t:end_t])
                share = seg_lp / max(1, j - i)
                for k in range(i, j):
                    char_lm[k] = share
                i = j

        char_ng = [0.0] * n_ch
        if ng is not None:
            for i in range(n_ch):
                left = (fusion._left + top1[:i])[-2:]
                char_ng[i] = ng.char_logp(left, top1[i])

        # Blame position i for both its own surprise and the surprise it causes at i+1.
        # Only perturb positions with genuine LM or n-gram surprise (so already-fluent
        # sentences like 今天天氣不錯 skip the GPU tree pass in ~0.1 ms instead of 20-44 ms).
        pos_scores = []
        for i in range(n_ch):
            lm_blame = char_lm[i] + (1.25 * char_lm[i + 1] if i + 1 < n_ch else 0.0)
            ng_blame = char_ng[i] + (1.5 * char_ng[i + 1] if i + 1 < n_ch else 0.0)
            suspicious = (
                char_lm[i] < -3.8
                or (i + 1 < n_ch and char_lm[i + 1] < -4.2)
                or (ng is not None and char_ng[i] < -6.2)
            )
            if suspicious:
                pos_scores.append((lm_blame + 0.5 * ng_blame, i))
        pos_scores.sort(key=lambda x: x[0])
        n_pos = min(len(pos_scores), 3)
        pick_pos = [i for _, i in pos_scores[:n_pos]]

        # Generate 1-char homophone perturbations not yet exact-scored:
        # (a) First, rescue any homophone forming an exact bigram seen in `ctx_text`
        #     (e.g. repeated technical term / proper noun like 條碼前綴; ~0.02 ms CPU).
        new_cands = []
        seen = set(ranked)
        ctx_text = self.engine.context or ""
        if ctx_text:
            ctx_added = 0
            for i in range(n_ch):
                if ctx_added >= 4:
                    break
                left1 = top1[i - 1] if i > 0 else ctx_text[-1]
                right1 = top1[i + 1] if i + 1 < n_ch else ""
                for alt in syl_chars.get(syls[i], ()):
                    if alt == top1[i]:
                        continue
                    if (left1 and (left1 + alt) in ctx_text) or (right1 and (alt + right1) in ctx_text):
                        cand = top1[:i] + alt + top1[i + 1 :]
                        if cand not in seen:
                            seen.add(cand)
                            new_cands.append(cand)
                            ctx_added += 1
                            if ctx_added >= 4:
                                break

        # (b) Second, propose top LM+right-bigram homophones at the worst positions
        base_per = tuning.HOMOPHONE_POLISH_PER_POS
        for rank_idx, i in enumerate(pick_pos):
            alters = [ch for ch in syl_chars.get(syls[i], ()) if ch != top1[i]]
            if not alters:
                continue
            pref_str = top1[:i]
            if pref_str:
                dist = lm._prefix_lp.get(tuple(lm.encode_cand(pref_str)))
                spaced = False
            else:
                dist = lm._last_lp_np
                spaced = True
            left1 = top1[i - 1] if i > 0 else (ctx_text[-1] if ctx_text else "")
            right1 = top1[i + 1] if i + 1 < n_ch else ""
            right2 = top1[i + 1 : i + 3] if i + 1 < n_ch else ""
            left = (fusion._left + top1[:i])[-2:] if fusion is not None else ""

            def _alt_score(a):
                s = 0.0
                if ctx_text:
                    if left1 and (left1 + a) in ctx_text:
                        s += 12.0
                    if right1 and (a + right1) in ctx_text:
                        s += 12.0
                if dist is not None:
                    tok = lm.encode_cand(a)[0] if spaced else lm.encode(a)[0]
                    s += 0.6 * float(dist[tok])
                if ng is not None:
                    s += ng.char_logp(left, a)
                    if right1:
                        s += 2.2 * ng.char_logp((left + a)[-2:], right1)
                    if len(right2) == 2:
                        s += 1.5 * ng.char_logp((a + right2[0]), right2[1])
                return s

            per_pos = 3 if rank_idx == 0 else 2
            alters = sorted(alters[:64], key=_alt_score, reverse=True)
            for alt in alters[:per_pos]:
                cand = top1[:i] + alt + top1[i + 1 :]
                if cand not in seen:
                    seen.add(cand)
                    new_cands.append(cand)
                if len(new_cands) >= 8:
                    break
            if len(new_cands) >= 8:
                break

        if not new_cands:
            return ranked

        # Score all perturbations in ONE batched tree pass (only compute commit
        # logps for the few contenders that can realistically overtake top1!).
        new_lps = self.scores.of(new_cands)

        # Register into Ranking state with consistent adjustments & exact scores
        for cand, lp in new_lps.items():
            self.costs[cand] = 0
            self.scores.exact[cand] = lp
            self._scored_set.add(cand)
        if fusion is not None:
            ng_w = fusion.ngram_weight()
            new_k = fusion.keys_logps(new_cands, self.costs, self.symbols)
            self._keys_logps.update(new_k)
            best_k = max(self._keys_logps.values(), default=0.0)
            for w in new_cands:
                self._fit[w] = math.exp(self._keys_logps.get(w, 0.0) - best_k)
                nats = ng_w * fusion.logp(w) + self._keys_logps.get(w, 0.0)
                self._adjust[w] = nats
            # Apply the exact same shift as top1 so scores are 100% comparable!
            # (Its bonus for added words is its own: a homophone may break the word.)
            base_top1_raw = ng_w * fusion.logp(top1) + self._keys_logps.get(top1, 0.0) + self._added_word_bonus(top1)
            top1_shift = self._adjust.get(top1, 0.0) - base_top1_raw
            if tuning.FULL_CHAR_BONUS > 0.0 and not toned and not getattr(self.engine, "_last_abbreviated", True):
                top1_shift -= tuning.FULL_CHAR_BONUS * len(top1)
            for w in new_cands:
                self._adjust[w] += top1_shift + self._added_word_bonus(w)
        if tuning.FULL_CHAR_BONUS > 0.0 and not toned and not getattr(self.engine, "_last_abbreviated", True):
            cb = tuning.FULL_CHAR_BONUS
            for w in new_cands:
                self._adjust[w] = self._adjust.get(w, 0.0) + cb * len(w)
        if tuning.PRONOUN_PREFER_DEFAULT and tuning.PRONOUN_DEFAULT_NATS > 0.0:
            ctx = self.engine.context
            pen = tuning.PRONOUN_DEFAULT_NATS
            pen_ta = ("她" not in ctx) and (self.personal.uni["她"] == 0)
            pen_ni = ("妳" not in ctx) and (self.personal.uni["妳"] == 0)
            if pen_ta or pen_ni:
                for w in new_cands:
                    delta = 0.0
                    if pen_ta and "她" in w and w.replace("她", "他") in self._scored_set:
                        delta -= pen * w.count("她")
                    if pen_ni and "妳" in w and w.replace("妳", "你") in self._scored_set:
                        delta -= pen * w.count("妳")
                    if delta:
                        self._adjust[w] = self._adjust.get(w, 0.0) + delta

        if self.scores._commit and tuning.COMMIT_WEIGHT > 0.0:
            top1_raw = self.key(top1, bounds=False)[2]
            contenders = [
                w for w in new_cands
                if self.key(w, bounds=False)[2] >= top1_raw - 1.5
            ]
            if contenders:
                self.scores.commit_logps(contenders)

        if self.scores._commit and tuning.COMMIT_WEIGHT > 0.0:
            cw = tuning.COMMIT_WEIGHT
            for sw, sclp in self.scores._commit.items():
                self._commit_bonus[sw] = cw * float(sclp)
        try:
            top1_sc = self.key(top1, bounds=False)[2]
            margin = getattr(tuning, "HOMOPHONE_POLISH_MARGIN", 0.8)
            # Only let freshly synthesized polish candidates displace top1 when
            # they win by >= margin nats (eliminates razor-thin proper-noun jitter
            # while keeping all real +3..+19 nat left-context beam rescues).
            accepted = [
                w for w in new_cands
                if (self.key(w, bounds=False)[2] - top1_sc) >= margin
                or self.key(w, bounds=False)[2] <= top1_sc - 0.05
            ]
            pool = list(dict.fromkeys(ranked[: max(tuning.EXACT_TOP, 12)] + accepted))
            tail = [w for w in ranked if w not in set(pool)]
            pool.sort(key=lambda w: self.key(w, bounds=False), reverse=True)
            return pool + tail
        finally:
            self._commit_bonus.clear()

    def _score_page(self, ranked, page):
        """Score what page one needs. Returns whether the bounds of the other
        words may still order them."""
        scores, budget = self.scores, self.engine.prefix_budget
        in_full = self.engine.exact_top is None
        max_cost = math.inf if in_full else self.costs[ranked[page - 1]]
        contenders = self._contenders(page, max_cost)
        if in_full or budget is None:
            scores.score(contenders)
            return True
        if scores.fit(contenders, budget):
            scores.score(contenders)
            scores.tighten(self.scored)
            return True
        # Too much for one pass: first the words the budget is best spent on,
        # then the contenders those left, fewer now that page one's exact
        # keys are higher. Without this second pass they fell to the
        # frequency tier (進度 for ㄐㄉ went from 3rd to 33rd).
        scores.score(self._best_within(budget, max_cost, contenders))
        scores.tighten(self.scored)
        scores.score(self._contenders(page, max_cost))
        return False

    def _contenders(self, page, max_cost):
        """The bounded words to score so that page one's keys are final: the
        bounded spellings of each word (within max_cost) whose key is not
        final yet and reaches the page-th of the keys words are sure to
        reach. No other word can change page one, since scoring only lowers a
        key."""
        # The keys words are sure to reach: without bounds, of the words not
        # bounded themselves. That is the final key, or for a word whose
        # variant spelling is still bounded, what its scored spellings give
        # it, which scoring can only raise. With bounds, that sibling's could
        # lift the word, and so the floor, above where scoring leaves it, and
        # words that belong on the page would go unscored.
        reached = sorted(
            (self.key(w, bounds=False) for w in self.costs if w not in self.scores.bounds), reverse=True
        )
        floor = reached[page - 1] if len(reached) >= page else None
        return self._unscored_spellings(
            w for w in self._sorted()
            if self.costs[w] <= max_cost and not self._is_final(w) and (floor is None or self.key(w) >= floor)
        )

    def _best_within(self, budget, max_cost, contenders):
        """The words to score with at most `budget` token prefixes: by the
        first token's score, the n-gram and frequency, best first, as long as
        their prefixes fit; then the contenders those prefixes complete.

        Prefixes already evaluated count against the budget too: when
        precomputing covered the best words, there is nothing left to
        evaluate here, and the second pass has less to do."""
        uni, bi, scores = self.personal.uni, self.personal.bi, self.scores

        def priority(word):
            after_prev = bi[(self.prev, word)] if self._prev_count else 0
            count = (self.occ.get(word, 0) or 0.5) + 100 * uni[word] + 500 * after_prev
            logp = scores.first_logp(word) + self._adjust.get(word, 0.0)
            return self.costs[word], -(logp + tuning.PRIORITY_COUNT_WEIGHT * math.log(count))

        pool = [w for w in self.scored if self.costs[w] <= max_cost and scores.prefixes(w)]
        spent = set()
        chosen = {}  # in order
        for word in sorted(pool, key=priority):
            prefixes = scores.prefixes(word)
            if not spent or len(spent | prefixes) <= budget:
                spent |= prefixes
                if word in scores.bounds:
                    chosen[word] = True
        for word in contenders:
            if all(p in spent or scores.evaluated(p) for p in scores.prefixes(word)):
                chosen[word] = True
        return list(chosen)

    def _run_into(self, right, ranked, by_bounds):
        """The first RIGHT_LM_TOP ranked again, by their keys with the LM's
        log P(`right`, the text after the cursor | context + word) added to
        the mixture's score. Those the LM did not score keep their keys, and
        equal keys their order."""
        head, rest = ranked[:tuning.RIGHT_LM_TOP], ranked[tuning.RIGHT_LM_TOP:]
        # Below page one, an order by bounds may hold a word by its
        # first-token bound, which the right text's term would carry up past
        # exact scores: score those first, so every key here is exact.
        if by_bounds:
            self.scores.score(self._unscored_spellings(head))
        keys = {w: self.key(w, bounds=False) for w in head}
        scored = [w for w in head if keys[w][1] == 1]
        for word, logp in zip(scored, self.scores.right_logps(scored, right)):
            cost, tier, score, frequency = keys[word]
            keys[word] = (cost, tier, score + tuning.RIGHT_LM_WEIGHT * logp, frequency)
        return sorted(head, key=keys.__getitem__, reverse=True) + rest

    def _commit_boundary(self, ranked, by_bounds):
        """The first COMMIT_TOP ranked again, with COMMIT_WEIGHT *
        log P(<|commit|> | context + word) folded into each scored candidate's
        LM log-probability (leaving personal/recent/screen shares untouched)."""
        head, rest = ranked[:tuning.COMMIT_TOP], ranked[tuning.COMMIT_TOP:]
        if by_bounds:
            self.scores.score(self._unscored_spellings(head))
        spellings = list(dict.fromkeys(
            v for w in head if w in self._scored_set
            for v in (self._variants[w][0] if w in self._variants else (w,))
            if v in self.scores.exact
        ))
        if not spellings:
            return ranked
        cw = tuning.COMMIT_WEIGHT
        cjk_spellings = (
            [v for v in spellings if v and "\u3400" <= v[-1] <= "\u9fff"]
            if getattr(tuning, "CONTEXT_ENGLISH_BOOST", False)
            else spellings
        )
        if not cjk_spellings:
            return ranked
        cjk_lps = self.scores.commit_logps(cjk_spellings)
        for v, lp in zip(cjk_spellings, cjk_lps):
            self._commit_bonus[v] = cw * lp
        if len(cjk_spellings) < len(spellings):
            # ASCII/English candidates were never followed by <|commit|> in
            # training (-20 nats); give them the batch's median CJK commit lp
            # so <|commit|> stays neutral between Chinese and English.
            sorted_lps = sorted(cjk_lps)
            med_lp = sorted_lps[len(sorted_lps) // 2]
            cjk_set = set(cjk_spellings)
            for v in spellings:
                if v not in cjk_set:
                    self._commit_bonus[v] = cw * med_lp
                    self.scores._commit[v] = med_lp
        try:
            keys = {w: self.key(w, bounds=False) for w in head}
            return sorted(head, key=keys.__getitem__, reverse=True) + rest
        finally:
            self._commit_bonus.clear()
