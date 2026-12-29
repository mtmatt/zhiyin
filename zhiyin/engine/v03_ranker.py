"""Zhiyin v0.3 production ranking & recall module (pure Python + NumPy, zero
PyTorch / LightGBM runtime dependencies).

Implements the validated v0.3 stack on top of the frozen Zhiyin-1-Motif-0.1B
backbone, aligned 100% with live MLX / llama.cpp Ranking internals:
  - A0829: Vectorized pure-NumPy monotone LightGBM LambdaRank evaluator (0
    deletion-monotonicity violations on all personal / ephemeral features).
    Consumes Ranking._word_logp (which preserves VARIANT_GROUPS, BOOST_BONUS,
    NgramFusion adjustments, and _commit_bonus) and full PICK_BONUS.
  - Phase 0 #3 piece-level personal feature aggregation: aggregates personal
    unigram, bigram (including internal piece transitions), recent, and
    on-screen shares across `engine.pieces[word]` / `lexicon.cut(word)` on a
    log scale while preserving strict deletion monotonicity.
  - A0615: In-memory Dachen first-symbol span trie over screen text, clipboard,
    and recent session context (zero persistence; verified with can_spell).
  - A0572: 44x44 Dirichlet-Multinomial personal keystroke slip channel.
"""

import math
import os
import re

import numpy as np

from char_ngram import toneless

from . import paths, tuning
from .zhuyin import DACHEN, has_tone

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_ALL_ZHUYIN = tuple(DACHEN.values())
_SYM_TO_IDX = {s: i for i, s in enumerate(_ALL_ZHUYIN)}
_IDX_INS = len(_ALL_ZHUYIN)
_IDX_DEL = len(_ALL_ZHUYIN) + 1
_CHANNEL_DIM = len(_ALL_ZHUYIN) + 2

# Exact 20-column live MLX-aligned feature schema (v2):
#   0..13: strictly monotone (+1)
#   14..19: unconstrained context / structural (0)
V03_FEATURES = (
    ("word_logp", 1),
    ("base_score", 1),
    ("commit_logp", 1),
    ("right_lm_logp", 1),
    ("keys_logp", 1),
    ("ngram_logp", 1),
    ("right_ngram_logp", 1),
    ("personal_uni_log", 1),
    ("personal_bi_log", 1),
    ("personal_pick_log", 1),
    ("recent_share_log", 1),
    ("screen_share_log", 1),
    ("a0615_copy_score", 1),
    ("neg_base_rank_log", 1),
    ("rel_word_logp", 0),
    ("pool_entropy", 0),
    ("lm_gap_top2", 0),
    ("diff_char_ngram_delta", 0),
    ("style_id_norm", 0),
    ("is_lexicon_word", 0),
)
V03_MONOTONE_MASK = [m for _, m in V03_FEATURES]
V03_PERSONAL_COLS = (7, 8, 9, 10, 11, 12)


class PureNumpyLGBM:
    """Zero-dependency vectorized evaluator for LightGBM v4 text tree models."""

    def __init__(self, model_path):
        raw_trees, max_feat = self._parse_lgbm_txt(model_path)
        self.num_trees = len(raw_trees)
        self.num_features = max_feat + 1 if max_feat >= 0 else 0
        self._base_bias = 0.0
        split_trees = []
        for t in raw_trees:
            if t[0] is None:
                self._base_bias += float(t[5][0])
            else:
                split_trees.append(t)
        self._t_count = len(split_trees)
        if self._t_count == 0:
            self._sf = None
            return
        max_n = max(len(t[0]) for t in split_trees)
        max_l = max(len(t[5]) for t in split_trees)
        self._sf = np.zeros((self._t_count, max_n), dtype=np.int32)
        self._th = np.zeros((self._t_count, max_n), dtype=np.float64)
        self._lc = np.zeros((self._t_count, max_n), dtype=np.int32)
        self._rc = np.zeros((self._t_count, max_n), dtype=np.int32)
        self._dl = np.zeros((self._t_count, max_n), dtype=bool)
        self._lv = np.zeros((self._t_count, max_l), dtype=np.float64)
        for i, (sf, th, lc, rc, dl, lv) in enumerate(split_trees):
            m = len(sf)
            self._sf[i, :m] = sf
            self._th[i, :m] = th
            self._lc[i, :m] = lc
            self._rc[i, :m] = rc
            self._dl[i, :m] = dl
            self._lv[i, : len(lv)] = lv
        self._tree_idx = np.arange(self._t_count, dtype=np.int32)[None, :]
        self._max_depth = max(self._tree_depth(t[2], t[3]) for t in split_trees)

    @staticmethod
    def _tree_depth(lc, rc):
        depth = 0
        frontier = [0]
        while frontier:
            nxt = []
            for nd in frontier:
                if lc[nd] >= 0:
                    nxt.append(int(lc[nd]))
                if rc[nd] >= 0:
                    nxt.append(int(rc[nd]))
            depth += 1
            frontier = nxt
        return depth

    @staticmethod
    def _parse_lgbm_txt(path):
        trees = []
        cur = None
        max_feat = -1
        with open(path, encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith("max_feature_idx="):
                    max_feat = int(line.split("=", 1)[1])
                elif line.startswith("Tree="):
                    if cur is not None:
                        trees.append(PureNumpyLGBM._finalize_tree(cur))
                    cur = {}
                elif cur is not None and "=" in line:
                    k, v = line.split("=", 1)
                    if k in ("split_feature", "left_child", "right_child", "decision_type"):
                        cur[k] = np.fromstring(v, sep=" ", dtype=np.int32)
                    elif k in ("threshold", "leaf_value"):
                        cur[k] = np.fromstring(v, sep=" ", dtype=np.float64)
                    elif k == "num_leaves":
                        cur[k] = int(v)
        if cur is not None:
            trees.append(PureNumpyLGBM._finalize_tree(cur))
        return trees, max_feat

    @staticmethod
    def _finalize_tree(cur):
        if cur.get("num_leaves", 1) <= 1 or "split_feature" not in cur:
            return (None, None, None, None, None, cur["leaf_value"])
        default_left = (cur["decision_type"] & 2) != 0
        return (
            cur["split_feature"],
            cur["threshold"],
            cur["left_child"],
            cur["right_child"],
            default_left,
            cur["leaf_value"],
        )

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float32)
        if self._sf is None:
            return np.full(n, self._base_bias, dtype=np.float32)
        t_idx = self._tree_idx
        row_idx = np.arange(n, dtype=np.int32)[:, None]
        node = np.zeros((n, self._t_count), dtype=np.int32)
        for _ in range(self._max_depth):
            active = node >= 0
            if not active.any():
                break
            safe_nd = np.where(active, node, 0)
            sf = self._sf[t_idx, safe_nd]
            th = self._th[t_idx, safe_nd]
            vals = X[row_idx, sf]
            go_left = np.where(np.isnan(vals), self._dl[t_idx, safe_nd], vals <= th)
            nxt = np.where(go_left, self._lc[t_idx, safe_nd], self._rc[t_idx, safe_nd])
            node = np.where(active, nxt, node)
        leaf_idx = ~node
        out = self._lv[t_idx, leaf_idx].sum(axis=1) + self._base_bias
        return out.astype(np.float32)


class DachenCopyTrie:
    """A0615: In-memory key-indexed span cache over screen, clipboard, and
    recent session context. Never persisted to disk."""

    def __init__(self, lexicon):
        self._lexicon = lexicon
        self._char_firsts = {}

    def _first_syms(self, ch):
        cached = self._char_firsts.get(ch)
        if cached is not None:
            return cached
        rs = self._lexicon.readings.get(ch)
        if not rs:
            self._char_firsts[ch] = ()
            return ()
        out = tuple(dict.fromkeys(r[0][0] for r in rs if r and r[0]))
        self._char_firsts[ch] = out
        return out

    def _extract_spans(self, text, source_weight, out_scores):
        if not text:
            return
        for run in _CJK_RE.findall(text[-600:]):
            n = len(run)
            for i in range(n):
                for L in range(2, min(7, n - i + 1)):
                    span = run[i : i + L]
                    prev = out_scores.get(span, 0.0)
                    if source_weight > prev:
                        out_scores[span] = source_weight

    def match_spans(self, splits, screen_text, copied_words, context_text):
        """Return {span: copy_score} for spans in screen/clipboard/context
        whose first-symbol signature matches any segmentation in `splits`."""
        pool = {}
        if screen_text:
            self._extract_spans(screen_text, 1.0, pool)
        if copied_words:
            for w in copied_words:
                if 2 <= len(w) <= 6 and _CJK_RE.fullmatch(w):
                    pool[w] = max(pool.get(w, 0.0), 1.35)
        if context_text:
            self._extract_spans(context_text[-240:], 0.70, pool)
        if not pool:
            return {}

        sig_to_cost = {}
        for groups, split_cost in splits[:8]:
            if 2 <= len(groups) <= 6:
                sig = "".join(g[0] for g in groups if g)
                if len(sig) == len(groups) and split_cost < sig_to_cost.get(sig, math.inf):
                    sig_to_cost[sig] = split_cost
        if not sig_to_cost:
            return {}

        matched = {}
        for span, weight in pool.items():
            slen = len(span)
            char_opts = [self._first_syms(ch) for ch in span]
            if not all(char_opts):
                continue
            for sig, scost in sig_to_cost.items():
                if len(sig) != slen:
                    continue
                if all(sig[k] in char_opts[k] for k in range(slen)):
                    score = weight / (1.0 + 0.5 * scost)
                    if score > matched.get(span, 0.0):
                        matched[span] = score
                    break
        return matched


class DirichletSlipChannel:
    """A0572: 44x44 Dirichlet-Multinomial personal slip channel."""

    def __init__(self, npz_path=None):
        if npz_path and os.path.exists(npz_path):
            d = np.load(npz_path)
            self.prior_alpha = d["prior_alpha"].astype(np.float32)
            self.counts = d["counts"].astype(np.int32)
            self.log_post = d["log_post"].astype(np.float32)
        else:
            self.prior_alpha = np.full((_CHANNEL_DIM, _CHANNEL_DIM), 0.25, dtype=np.float32)
            np.fill_diagonal(self.prior_alpha, 24.0)
            self.counts = np.zeros((_CHANNEL_DIM, _CHANNEL_DIM), dtype=np.int32)
            self._recompute()

    def _recompute(self):
        post = self.prior_alpha + self.counts.astype(np.float32)
        row_sum = np.maximum(post.sum(axis=1, keepdims=True), 1e-6)
        self.log_post = np.log(post / row_sum).astype(np.float32)

    def channel_logp(self, canonical_syms, observed_syms):
        if not canonical_syms or not observed_syms:
            return -6.0
        n, m = len(canonical_syms), len(observed_syms)
        lp = 0.0
        for i in range(min(n, m)):
            ci = _SYM_TO_IDX.get(canonical_syms[i], _IDX_DEL)
            oi = _SYM_TO_IDX.get(observed_syms[i], _IDX_INS)
            lp += float(self.log_post[ci, oi])
        if m > n:
            lp += (m - n) * float(self.log_post[_IDX_INS, _IDX_INS])
        elif n > m:
            lp += (n - m) * float(self.log_post[_IDX_DEL, _IDX_DEL])
        return lp


def infer_style_id_norm(symbols, lexicon):
    """Infer normalized typing style ID in [0.0, 1.0]:
    first=0.0, lastfull=0.2, mixedT=0.4, butlast=0.6, full=0.8, tones=1.0."""
    if not symbols:
        return 0.8
    if has_tone(symbols):
        return 1.0
    from .zhuyin import segmentations
    splits = segmentations(symbols)
    if not splits:
        return 0.4
    groups = splits[0][0]
    if len(groups) <= 1:
        return 0.8 if len(symbols) >= 2 else 0.0
    lens = [len(toneless(g)) for g in groups]
    full_flags = [toneless(g) in lexicon.syllables for g in groups]
    if all(L == 1 for L in lens):
        return 0.0
    if all(full_flags) and any(L >= 2 for L in lens):
        return 0.8
    if all(full_flags[:-1]) and lens[-1] == 1:
        return 0.6
    if all(L == 1 for L in lens[:-1]) and full_flags[-1]:
        return 0.2
    return 0.4


def _resolve_v03_model_dir():
    """Locate data/models/v03 across dev checkouts, bundled macOS/Linux/Windows
    installs, and synthetic ZHIYIN_DATA test environments."""
    primary = paths.V03_MODELS
    if os.path.isfile(os.path.join(primary, "a0829_monotone_lgbm.txt")):
        return primary
    if paths.BUNDLED:
        bundled_dir = os.path.join(os.path.dirname(paths.ROOT), "data", "models", "v03")
        if os.path.isfile(os.path.join(bundled_dir, "a0829_monotone_lgbm.txt")):
            return bundled_dir
    repo_dir = os.path.join(paths.ROOT, "data", "models", "v03")
    if os.path.isfile(os.path.join(repo_dir, "a0829_monotone_lgbm.txt")):
        return repo_dir
    return primary


class V03Ranker:
    """Production v0.3 ranker attached to Engine when tuning.V03_RANKING is True."""

    def __init__(self, lexicon, model_dir=None):
        self.lexicon = lexicon
        self.model_dir = model_dir if model_dir is not None else _resolve_v03_model_dir()
        self.lgbm = None
        self.copy_trie = DachenCopyTrie(lexicon)
        self.channel = DirichletSlipChannel(os.path.join(self.model_dir, "a0572_dirichlet_channel.npz"))
        self._last_screen_text = ""

        lgbm_path = os.path.join(self.model_dir, "a0829_monotone_lgbm.txt")
        if os.path.exists(lgbm_path):
            cand = PureNumpyLGBM(lgbm_path)
            if cand.num_features == len(V03_FEATURES):
                self.lgbm = cand

    @property
    def ready(self):
        return self.lgbm is not None

    def set_screen_text(self, text):
        self._last_screen_text = text or ""

    def copy_matches(self, engine, splits):
        copied = engine.copied.active() if hasattr(engine, "copied") else {}
        return self.copy_trie.match_spans(splits, self._last_screen_text, copied, engine.context)

    def _pieces_for_personal(self, engine, word):
        """Return lexicon pieces for `word` so multi-word spans get piece-level
        personal/recent/screen signals (Phase 0 #3 finding)."""
        if word in engine.pieces:
            return engine.pieces[word]
        if word in engine.lexicon.readings:
            return (word,)
        cut = engine.lexicon.cut(word)
        return cut if cut else (word,)

    def personal_log_bonus(self, ranking_obj, word):
        """Bounded, strictly monotone log1p bonus in nats for online learning
        (uni/bi/recent) and on-screen text. Zero when personal/screen counts
        are empty; never causes linear-probability scale explosion."""
        eng = ranking_obj.engine
        pers = ranking_obj.personal
        pieces = self._pieces_for_personal(eng, word)
        total_u = pers.total
        uni_rate = 0.0
        if total_u > 0:
            exact_uni = pers.uni[word]
            piece_uni = sum(pers.uni[p] for p in pieces) / max(len(pieces), 1)
            uni_rate = max(exact_uni, piece_uni) / total_u

        prev = ranking_obj.prev
        prev_u = ranking_obj._prev_count
        bi_rate = 0.0
        if prev_u > 0:
            exact_bi = pers.bi[(prev, word)]
            p0_bi = pers.bi[(prev, pieces[0])] if pieces else 0
            bi_rate = max(exact_bi, p0_bi) / prev_u
        if len(pieces) >= 2:
            internal_bi = 0.0
            for i in range(len(pieces) - 1):
                p_cnt = pers.uni[pieces[i]]
                if p_cnt > 0:
                    internal_bi += pers.bi[(pieces[i], pieces[i + 1])] / p_cnt
            bi_rate = max(bi_rate, internal_bi / (len(pieces) - 1))

        rec = ranking_obj.recent
        rec_share = max(rec.share(word), sum(rec.share(p) for p in pieces) / max(len(pieces), 1))
        scr = ranking_obj.on_screen
        scr_share = max(scr.share(word), sum(scr.share(p) for p in pieces) / max(len(pieces), 1))
        if len(word) >= 2 and self._last_screen_text and word in self._last_screen_text:
            scr_share = max(scr_share, 0.08)

        fit = ranking_obj._fit.get(word, 1.0)
        nats = (
            0.40 * math.log1p(uni_rate * 120.0)
            + tuning.V03_UNI_COLD_BONUS * (uni_rate * uni_rate)
            + 0.55 * math.log1p(bi_rate * 35.0)
            + 0.95 * math.log1p(rec_share * 15.0)
            + 1.50 * math.log1p(scr_share * 30.0)
        )
        return fit * nats

    def build_features(self, ranking_obj, cands, symbols, copy_scores=None):
        """Build the 20-column live-aligned float32 feature matrix for A0829."""
        eng = ranking_obj.engine
        pers = ranking_obj.personal
        lex = eng.lexicon
        fusion = ranking_obj.fusion
        scores = ranking_obj.scores
        recent = ranking_obj.recent
        on_screen = ranking_obj.on_screen
        prev = ranking_obj.prev
        total_u = max(pers.total, 1)
        prev_u = pers.uni[prev] if prev else 0
        picks = ranking_obj._picked
        keys_lps = getattr(ranking_obj, "_keys_logps", {})
        right_ng = ranking_obj._right
        right_txt = eng.after[: max(0, tuning.RIGHT_LM_CHARS)]
        style_norm = infer_style_id_norm(symbols, lex)
        copy_scores = copy_scores or {}
        cw = tuning.COMMIT_WEIGHT

        # Compute Ranking._word_logp (includes exact LM, NgramFusion adjustments,
        # VARIANT_GROUPS sibling best-spelling, BOOST_BONUS, and commit bonus).
        # Set _commit_bonus for ALL commit-scored words simultaneously before
        # querying _word_logp so variant-spelling siblings cannot bypass the
        # commit term and steal a free +2..+3 nat bonus.
        word_lps = []
        cm_lps = []
        base_scs = []
        saved_commit_bonus = dict(ranking_obj._commit_bonus)
        try:
            if scores is not None and cw > 0.0 and not right_txt:
                for sw, sclp in scores._commit.items():
                    ranking_obj._commit_bonus[sw] = cw * float(sclp)
            for w in cands:
                cm_lp = float(scores._commit.get(w, 0.0)) if (scores is not None and w in scores._commit) else 0.0
                cm_lps.append(cm_lp)
                wlp = ranking_obj._word_logp(w, bounds=False)
                if wlp is None:
                    wlp = ranking_obj._word_logp(w, bounds=True)
                wlp = float(wlp) if wlp is not None else -30.0
                k_tuple = ranking_obj.key(w, bounds=False)
                b_sc = float(k_tuple[2]) if k_tuple[1] == 1 else wlp
                word_lps.append(wlp)
                base_scs.append(b_sc)
        finally:
            ranking_obj._commit_bonus.clear()
            ranking_obj._commit_bonus.update(saved_commit_bonus)

        arr = np.asarray(word_lps, dtype=np.float64)
        mx = float(arr.max()) if len(arr) else 0.0
        ex = np.exp(np.clip(arr - mx, -30.0, 0.0))
        probs = ex / max(float(ex.sum()), 1e-12)
        entropy = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
        sorted_lm = np.sort(arr)[::-1]
        top_gap = float(sorted_lm[0] - sorted_lm[1]) if len(sorted_lm) >= 2 else 0.0

        lead_word = cands[0] if cands else ""
        lead_ng = float(fusion.logp(lead_word)) if (fusion and lead_word and _CJK_RE.fullmatch(lead_word)) else -6.0

        rows = []
        for idx, w in enumerate(cands):
            is_lex = w in lex.readings
            is_cjk_w = bool(_CJK_RE.fullmatch(w))
            wlp = word_lps[idx]
            b_sc = base_scs[idx]
            cm_lp = cm_lps[idx]
            rlm_lp = float(scores._right.get((w, right_txt), 0.0)) if (right_txt and scores is not None) else 0.0
            k_lp = float(keys_lps.get(w, -2.0))
            if is_cjk_w and k_lp < -4.5 and symbols:
                rs = lex.readings.get(w)
                if rs:
                    syls_tl = [toneless(s) for s in next(iter(rs))]
                    if syls_tl and all(syls_tl):
                        butlast_canon = [ch for s in syls_tl[:-1] for ch in s] + [syls_tl[-1][0]]
                        k_lp = max(k_lp, 0.5 * k_lp + 0.5 * self.channel.channel_logp(butlast_canon, symbols))
            ng_lp = float(fusion.logp(w)) if (fusion and is_cjk_w) else -6.0
            rng_lp = float(fusion.right_logp(w, right_ng)) if (fusion and is_cjk_w and right_ng) else 0.0

            if len(w) == len(lead_word) and sum(1 for a, b in zip(w, lead_word) if a != b) == 1:
                diff_ng = ng_lp - lead_ng
            else:
                diff_ng = 0.0

            pieces = self._pieces_for_personal(eng, w)
            exact_uni = pers.uni[w]
            piece_uni = sum(pers.uni[p] for p in pieces) / max(len(pieces), 1)
            uni_rate = max(exact_uni, piece_uni) / total_u

            exact_bi = pers.bi[(prev, w)] if prev_u > 0 else 0
            p0_bi = pers.bi[(prev, pieces[0])] if (prev_u > 0 and pieces) else 0
            internal_bi = 0.0
            if len(pieces) >= 2:
                for i in range(len(pieces) - 1):
                    p_cnt = pers.uni[pieces[i]]
                    if p_cnt > 0:
                        internal_bi += pers.bi[(pieces[i], pieces[i + 1])] / p_cnt
                internal_bi /= (len(pieces) - 1)
            bi_rate = max(max(exact_bi, p0_bi) / max(prev_u, 1), internal_bi)

            rec_share = max(recent.share(w), sum(recent.share(p) for p in pieces) / max(len(pieces), 1))
            scr_share = max(on_screen.share(w), sum(on_screen.share(p) for p in pieces) / max(len(pieces), 1))
            if len(w) >= 2 and self._last_screen_text and w in self._last_screen_text:
                scr_share = max(scr_share, 0.05)

            uni_log = math.log(uni_rate + 1e-6)
            bi_log = math.log(bi_rate + 1e-6)
            pick_log = math.log1p(picks.get(w, 0))
            rec_log = math.log(rec_share + 1e-5)
            scr_log = math.log(scr_share + 1e-5)
            c_a0615 = float(copy_scores.get(w, 0.0))
            neg_base_rk = -math.log1p(idx)

            rows.append([
                wlp,
                b_sc,
                cm_lp,
                rlm_lp,
                k_lp,
                ng_lp,
                rng_lp,
                uni_log,
                bi_log,
                pick_log,
                rec_log,
                scr_log,
                c_a0615,
                neg_base_rk,
                wlp - mx,
                entropy,
                top_gap,
                diff_ng,
                style_norm,
                1.0 if is_lex else 0.0,
            ])
        return np.asarray(rows, dtype=np.float32)

    def rerank(self, ranking_obj, ranked, symbols, copy_scores=None):
        """Rerank top V03_RERANK_TOP exact-scored candidates while respecting
        cost tiers and preserving PICK_BONUS / BOOST_BONUS / VARIANT_GROUPS."""
        if not self.ready or len(ranked) < 2 or ranking_obj.scores is None:
            return ranked
        top_n = min(tuning.V03_RERANK_TOP, len(ranked))
        head, rest = ranked[:top_n], ranked[top_n:]
        best_cost = ranking_obj.costs.get(head[0], 0)
        exact = ranking_obj.scores.exact
        commit = ranking_obj.scores._commit
        have_commit = bool(commit)
        tier_head = [
            w for w in head
            if ranking_obj.costs.get(w, 0) == best_cost
            and w in exact
            and (not have_commit or w in commit)
        ]
        if len(tier_head) < 2:
            return ranked
        tier_set = set(tier_head)
        tail_head = [w for w in head if w not in tier_set]
        X = self.build_features(ranking_obj, tier_head, symbols, copy_scores=copy_scores)
        scores = self.score_matrix(X)
        order = np.argsort(-scores, kind="stable")
        return [tier_head[int(i)] for i in order] + tail_head + rest

    def score_matrix(self, X):
        """Residual monotone scoring in nats: anchors directly on X[:, 1]
        (base_score = logp + personal_nats + PICK_BONUS) plus a bounded
        PureNumpyLGBM refinement, preserving 0-violation deletion monotonicity
        and scale invariance regardless of LightGBM tree count."""
        base_nats = X[:, 1].astype(np.float64)
        lgbm_delta = self.lgbm.predict(X).astype(np.float64)
        return (base_nats + tuning.V03_LGBM_WEIGHT * lgbm_delta).astype(np.float32)

    def verify_deletion_monotonicity(self, X):
        """Verify that lowering any personal/ephemeral feature column NEVER
        increases any candidate's score."""
        if not self.ready or len(X) == 0:
            return {"passed": True, "violations": 0, "max_upward_drift": 0.0}
        base = self.score_matrix(X)
        violations = 0
        max_drift = 0.0
        for col in V03_PERSONAL_COLS:
            X_del = X.copy()
            X_del[:, col] -= 2.5
            after = self.score_matrix(X_del)
            diff = after - base
            violations += int((diff > 1e-4).sum())
            max_drift = max(max_drift, float(diff.max()))
        return {"passed": violations == 0, "violations": violations, "max_upward_drift": max_drift}
