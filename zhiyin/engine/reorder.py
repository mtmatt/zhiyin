"""Recovers Zhuyin typed out of order within or across syllables.

Standard Dachen input splits hands between left-hand initials/tones and
right-hand medials/finals, so fast typing frequently transposes symbols inside
a syllable (e.g. ㄉㄢㄧˋ -> ㄉㄧㄢˋ, ㄗˇㄣ -> ㄗㄣˇ, ㄛㄨˇ -> ㄨㄛˇ,
ㄉˋㄧㄢ -> ㄉㄧㄢˋ, ㄧㄢㄐˋ -> ㄐㄧㄢˋ) or lets a tone slip past the next
syllable's initial (ㄋㄧㄏˇㄠˇ -> ㄋㄧˇㄏㄠˇ).

Because first-symbol abbreviation lets out-of-order keys parse as nonsense
multi-character joins at cost 0 (e.g. 單一腦, 子恩麼, 喔舞), putting swapped
matches at cost 1 alone buries them behind dozens of exact-cost joins.

This module provides:
  1. `canonicalize_syllables(symbols, lexicon)`: fast DP over 1..4-symbol
     chunks with distinct Zhuyin categories (initial < medial < final < tone),
     finding canonical syllable parses that strictly reduce the chunk count
     compared to in-order parsing.
  2. `reorder_variants(symbols, lexicon)`: combines canonical intra-syllable
     reorderings with cross-boundary tone/key adjacent swaps.
  3. `rescue(engine, symbols, ranked, costs)`: LM-gated rescue that promotes
     high-confidence reordered words or joined phrases to the top while
     protecting common lexicon words (preserving first-symbol abbreviations
     like ㄧㄐ -> 以及/已經, ㄇㄨ -> 木, ㄨㄇ -> 我們), personal words,
     copied words, and English.
"""

import math

import collision_stats as cs
from char_ngram import toneless

from . import tuning
from .joining import JoinJob, join_by_frequency
from .lexicon import is_traditional
from .zhuyin import KEY_OF, category, has_tone, segmentations


def _syllable_tables(lexicon):
    """Lazily cache valid toned syllables and valid toneless syllable prefixes
    on `lexicon` (built once, ~1 ms)."""
    tables = getattr(lexicon, "_reorder_tables", None)
    if tables is not None:
        return tables
    toned = set()
    for word, rs in lexicon.readings.items():
        if len(word) != 1 or not is_traditional(word):
            continue
        for (syl,) in rs:
            toned.add(syl)
    prefixes = set()
    for syl in lexicon.syllables:
        for k in range(1, len(syl) + 1):
            prefixes.add(syl[:k])
    tables = (toned, lexicon.syllables, prefixes)
    lexicon._reorder_tables = tables
    return tables


def _inversions(cats):
    inv = 0
    for i in range(len(cats)):
        ci = cats[i]
        for j in range(i + 1, len(cats)):
            if ci > cats[j]:
                inv += 1
    return inv


def _min_inorder_chunks(symbols, toned_syls, plain_syls, prefixes):
    """Minimum number of valid in-order chunks covering `symbols`, or math.inf
    if no legal in-order syllable/prefix segmentation exists."""
    n = len(symbols)
    dp = [math.inf] * (n + 1)
    dp[0] = 0
    cats = [category(s) for s in symbols]
    for i in range(n):
        if dp[i] == math.inf or cats[i] == 3:
            continue
        prev_cat = -1
        for L in range(1, min(4, n - i) + 1):
            c = cats[i + L - 1]
            if c <= prev_cat:
                break
            prev_cat = c
            chunk = "".join(symbols[i : i + L])
            if L == 1:
                valid = True
            elif c == 3:
                valid = chunk in toned_syls
            else:
                valid = chunk in plain_syls or chunk in prefixes
            if valid and dp[i] + 1 < dp[i + L]:
                dp[i + L] = dp[i] + 1
    return dp[n]


def canonicalize_syllables(symbols, lexicon, limit=4):
    """Find canonical Zhuyin syllable sequences produced by reordering symbols
    within 2..4-symbol syllables (distinct categories {0,1,2,3}) that strictly
    reduce the syllable count compared to in-order parsing.

    Returns [(groups_tuple, reordered_chunks, total_inversions)].
    """
    n = len(symbols)
    if n < 2 or not all(s in KEY_OF for s in symbols):
        return []
    toned_syls, plain_syls, prefixes = _syllable_tables(lexicon)
    base_chunks = _min_inorder_chunks(symbols, toned_syls, plain_syls, prefixes)
    cats = [category(s) for s in symbols]
    max_reorders = min(tuning.SWAP_MAX_REORDERS, max(1, (n + 2) // 3))

    # Precompute valid edges from each start index i.
    # Edge: (end_idx, canon_str, is_reordered, inversions)
    edges = [[] for _ in range(n)]
    for i in range(n):
        seen_cats = 0
        chunk_syms = []
        chunk_cats = []
        for L in range(1, min(4, n - i) + 1):
            sym = symbols[i + L - 1]
            c = cats[i + L - 1]
            bit = 1 << c
            if seen_cats & bit:
                break  # duplicate category cannot be one syllable
            seen_cats |= bit
            chunk_syms.append(sym)
            chunk_cats.append(c)
            if L == 1:
                if c != 3:
                    edges[i].append((i + 1, sym, 0, 0))
                continue
            inv = _inversions(chunk_cats)
            if inv == 0:
                canon = "".join(chunk_syms)
                if c == 3:
                    ok = canon in toned_syls
                else:
                    ok = canon in plain_syls or canon in prefixes
                if ok:
                    edges[i].append((i + L, canon, 0, 0))
            else:
                ordered = [s for _, s in sorted(zip(chunk_cats, chunk_syms))]
                canon = "".join(ordered)
                if seen_cats & (1 << 3):
                    ok = canon in toned_syls
                else:
                    ok = canon in plain_syls
                if ok:
                    edges[i].append((i + L, canon, 1, inv))

    # Beam DP over positions 0..n: keep top states ordered by
    # (chunks, reordered_chunks, total_inversions).
    beam_width = 6
    # State: (chunks, reorders, inversions, groups_tuple, reordered_mask_tuple)
    dp = [[] for _ in range(n + 1)]
    dp[0] = [(0, 0, 0, (), ())]
    for i in range(n):
        states = dp[i]
        if not states or not edges[i]:
            continue
        for ch_cnt, reord, invs, groups, rmask in states:
            for end, canon, is_r, e_inv in edges[i]:
                n_reord = reord + is_r
                if n_reord > max_reorders:
                    continue
                n_chunks = ch_cnt + 1
                if n_chunks >= base_chunks:
                    continue
                dp[end].append((n_chunks, n_reord, invs + e_inv, groups + (canon,), rmask + (bool(is_r),)))
        # Prune states at positions ahead? We prune when reaching each j below.
        if i + 1 <= n and len(dp[i + 1]) > beam_width:
            dp[i + 1].sort(key=lambda s: (s[0], s[1], s[2]))
            # Deduplicate identical group tuples while keeping best
            dedup = []
            seen_g = set()
            for st in dp[i + 1]:
                if st[3] not in seen_g:
                    seen_g.add(st[3])
                    dedup.append(st)
                    if len(dedup) >= beam_width:
                        break
            dp[i + 1] = dedup

    results = []
    seen = set()
    for ch_cnt, reord, invs, groups, rmask in sorted(dp[n], key=lambda s: (s[0], s[1], s[2])):
        if reord >= 1 and ch_cnt < base_chunks and groups not in seen:
            seen.add(groups)
            results.append((groups, reord, invs, rmask))
            if len(results) >= limit:
                break
    return results


def _cross_boundary_tone_swaps(symbols, lexicon, limit=3):
    """Catch a tone mark that slipped past the next syllable's initial
    (e.g. ㄋㄧㄏˇㄠˇ -> ㄋㄧˇㄏㄠˇ, ㄨㄛㄇˇㄣ˙ -> ㄨㄛˇㄇㄣ˙,
    ㄨㄛˇㄅㄨㄓˋㄉㄠˋ -> ㄨㄛˇㄅㄨˋㄓㄉㄠˋ).

    Returns [(groups_tuple, reordered_chunks, inversions)].
    """
    n = len(symbols)
    if n < 3 or not all(s in KEY_OF for s in symbols):
        return []
    toned_syls, plain_syls, prefixes = _syllable_tables(lexicon)
    base_chunks = _min_inorder_chunks(symbols, toned_syls, plain_syls, prefixes)
    cats = [category(s) for s in symbols]
    out = []
    seen = set()
    for i in range(1, n - 1):
        # Initial (or medial) immediately followed by tone, preceded by a non-tone symbol
        if cats[i] in (0, 1) and cats[i + 1] == 3 and cats[i - 1] != 3:
            swapped = symbols[:i] + [symbols[i + 1], symbols[i]] + symbols[i + 2 :]
            c_swapped = _min_inorder_chunks(swapped, toned_syls, plain_syls, prefixes)
            if c_swapped == math.inf or c_swapped > base_chunks:
                continue
            splits = segmentations(swapped, limit=8)
            for groups, split_cost in splits:
                if split_cost > 0 or groups in seen:
                    continue
                if all(
                    (g in toned_syls) if has_tone(g) else (g in plain_syls or len(g) == 1)
                    for g in groups
                ):
                    seen.add(groups)
                    out.append((groups, 1, 1, (False,) * len(groups)))
                    break
            if len(out) >= limit:
                break
    return out


def _cross_boundary_final_swaps(symbols, lexicon, limit=3):
    """Catch a final that slipped past the next syllable's initial when the
    user typed an abbreviated trailing syllable (e.g. ㄗㄇㄣ -> ㄗㄣㄇ 怎麼,
    ㄩㄑㄝㄕㄇㄣ -> ㄑㄩㄝㄕㄣㄇ 缺什麼).

    Strictly gated to `(prev_init_or_med, initial, final)` patterns where
    moving `final` left completes a valid toneless syllable in `plain_syls`.
    """
    n = len(symbols)
    if n < 3 or not all(s in KEY_OF for s in symbols):
        return []
    toned_syls, plain_syls, prefixes = _syllable_tables(lexicon)
    cats = [category(s) for s in symbols]
    valid = lexicon.syllable_subseqs
    out = []
    seen = set()
    for i in range(1, n - 1):
        if cats[i] == 0 and cats[i + 1] == 2 and cats[i - 1] in (0, 1):
            # Check that pulling symbols[i+1] left forms a valid plain syllable
            cand_syl = symbols[i - 1] + symbols[i + 1]
            cand_syl2 = (symbols[i - 2] + cand_syl) if (i >= 2 and cats[i - 2] == 0 and cats[i - 1] == 1) else ""
            if cand_syl not in plain_syls and cand_syl2 not in plain_syls:
                continue
            swapped = symbols[:i] + [symbols[i + 1], symbols[i]] + symbols[i + 2 :]
            # First try canonicalizing any remaining intra-syllable reorder
            # (e.g. ㄩㄑㄝㄕㄣㄇ -> ㄑㄩㄝ ㄕㄣ ㄇ).
            canon_hits = canonicalize_syllables(swapped, lexicon, limit=2)
            for groups, reord, invs, rmask in canon_hits:
                if groups not in seen:
                    seen.add(groups)
                    out.append((groups, reord + 1, invs + 1, rmask))
                    if len(out) >= limit:
                        return out
            # Otherwise segment `swapped` directly with valid syllable subseqs.
            for groups, split_cost in segmentations(swapped, limit=8, valid_groups=valid):
                if split_cost > 0 or groups in seen:
                    continue
                if all(
                    (g in toned_syls) if has_tone(g) else (g in plain_syls or len(g) == 1)
                    for g in groups
                ):
                    seen.add(groups)
                    out.append((groups, 1, 1, (False,) * len(groups)))
                    break
            if len(out) >= limit:
                break
    return out


def reorder_variants(symbols, lexicon, limit=4, include_final_swaps=False):
    """Top canonical Zhuyin syllable reorderings for `symbols`."""
    variants = canonicalize_syllables(symbols, lexicon, limit=limit)
    seen = {g for g, *_ in variants}
    for item in _cross_boundary_tone_swaps(symbols, lexicon, limit=limit):
        if item[0] not in seen:
            seen.add(item[0])
            variants.append(item)
            if len(variants) >= limit:
                break
    if include_final_swaps and getattr(tuning, "SURPRISE_TYPO_RESCUE", False):
        # Strictly gated to high-surprise or cost>0 rescues (never called from
        # candidates._add_swapped) so fluent / no_ctx inputs pay 0 ms overhead.
        extra = sorted(_cross_boundary_final_swaps(symbols, lexicon, limit=4), key=lambda x: (len(x[0]), x[1], x[2]))
        added = 0
        for item in extra:
            if item[0] not in seen:
                seen.add(item[0])
                variants.append(item)
                added += 1
                if added >= 2:
                    break
    return variants


def _reordered_positions_spelled(lexicon, word, groups, rmask):
    """Verify every syllable that required reordering matches a COMPLETE
    syllable of `word` (never an abbreviated prefix like ㄐㄧ -> 就 ㄐㄧㄡˋ)."""
    if not any(rmask) or len(word) != len(groups):
        return True
    for ch, g, was_reordered in zip(word, groups, rmask):
        if not was_reordered:
            continue
        rs = lexicon.readings.get(ch)
        if not rs:
            return False
        if has_tone(g):
            if not any(r[0] == g for r in rs):
                return False
        else:
            if not any(toneless(r[0]) == g for r in rs):
                return False
    return True


def _candidates_for_groups(engine, groups, rmask=None):
    """Collect candidate words or joined phrases matching canonical `groups`."""
    lexicon = engine.lexicon
    found = []
    seen = set()

    def add(word):
        if word in seen:
            return
        if rmask and not _reordered_positions_spelled(lexicon, word, groups, rmask):
            return
        seen.add(word)
        found.append(word)

    # 1. Exact lexicon & learned phrase matches (quality 0 first).
    # For single syllables, take up to SWAP_RESCUE_MAX_CANDS; for multi-char
    # words, take top lexicon matches.
    limit_lex = tuning.SWAP_RESCUE_MAX_CANDS if len(groups) == 1 else 8
    for word, quality, _ in lexicon.match(groups):
        if quality > 0:
            continue
        # For single toned syllables, filter archaic readings out of the pool
        # unless the user has personal history with them.
        if len(groups) == 1 and has_tone(groups[0]):
            if not lexicon.reading_in_use(word, groups[0]) and engine.personal.uni.get(word, 0) == 0:
                continue
        add(word)
        if len(found) >= limit_lex:
            break

    # 2. Multi-word joins when the canonical sequence has 2+ syllables and
    # may be a phrase or sentence not in the lexicon (e.g. 我不知道, 很好吃).
    if len(groups) >= 2:
        for text, _, quality in join_by_frequency(lexicon, groups):
            if quality == 0:
                add(text)
            if len(found) >= tuning.SWAP_RESCUE_MAX_CANDS:
                break
        if (
            len(groups) >= tuning.LM_MIN_GROUPS
            and engine.joiner is not None
            and engine.joiner.lm.has_tree_kernel()
        ):
            whole = len(groups) > tuning.LM_MAX_ABBREVIATED_GROUPS
            joined = engine.joiner.join([JoinJob(groups, beam=4, keep=4, whole=whole)])
            for text, _, quality in joined[0]:
                if quality == 0:
                    add(text)
        typed_v = "".join(groups)
        if (
            engine.fusion is not None
            and not has_tone(typed_v)
            and all(toneless(g) in lexicon.syllables for g in groups)
        ):
            for _, text in engine.fusion.lattice.nbest(typed_v, 4):
                if len(text) == len(groups):
                    add(text)

    return found[: tuning.SWAP_RESCUE_MAX_CANDS]


def _score_candidate(engine, word, variant_typed, lm_lp, fusion):
    """Combined score (LM + n-gram + reading prior) for comparing rescued
    reordered candidates against `ranked[0]`."""
    sc = lm_lp
    if fusion is not None and word and cs.is_cjk(word[0]):
        sc += fusion.ngram_weight() * fusion.logp(word)
        sc += fusion.typing.prior_logp(word, variant_typed)
    return sc


def rescue(engine, symbols, ranked, costs):
    """Promote high-confidence out-of-order Zhuyin words/phrases when the
    in-order top candidate is a poor match (e.g. a nonsense join like 單一腦,
    子恩麼, 喔舞, 喜和屋, or a cost>=1 fallback like 其 on ㄧㄐˉ).

    Returns (new_ranked, did_rescue).

    Strict safety gate:
      - Never hijacks when `ranked[0]` is a cost-0 common lexicon word
        (occ >= SWAP_RESCUE_GATE_OCC), a personal word, a copied word, or
        pure ASCII English — keeping first-symbol abbreviations (ㄧㄐ -> 以及,
        ㄇㄨ -> 木, ㄨㄇ -> 我們, ㄓㄠㄉ -> 找到) 100% intact.
    """
    if not ranked or len(symbols) < 2 or not all(s in KEY_OF for s in symbols):
        return ranked, False
    first = ranked[0]
    lexicon = engine.lexicon
    first_cost = costs.get(first, 1)
    if (
        engine.personal.uni.get(first, 0) > 0
        or first in engine.copied.active()
        or (first.isascii() and any(ch.isalpha() for ch in first))
    ):
        return ranked, False

    known_first = engine.scores.exact.get(first)
    common_lex = first_cost == 0 and first in lexicon.readings and lexicon.occ.get(first, 0) >= tuning.SWAP_RESCUE_GATE_OCC
    high_surprise = (
        getattr(tuning, "SURPRISE_TYPO_RESCUE", False)
        and bool(engine.context.strip())
        and known_first is not None
        and len(first) >= 2
        and (known_first / len(first)) < getattr(tuning, "SURPRISE_FUZZY_THRESHOLD", -5.8)
    )
    if common_lex and not high_surprise:
        return ranked, False
    first_is_cjk = bool(first) and all(cs.is_cjk(ch) for ch in first)
    if (
        first_cost == 0
        and first_is_cjk
        and len(first) >= 4
        and known_first is not None
        and (known_first / len(first)) > -4.2
    ):
        return ranked, False

    variants = reorder_variants(
        symbols, lexicon, include_final_swaps=(high_surprise or first_cost > 0)
    )
    if not variants:
        return ranked, False

    # Gather candidate -> (best variant_typed, best groups) across variants,
    # budgeting multi-syllable variants so later distinct parses aren't starved
    # while letting single-syllable variants fill their full homophone pool.
    cand_info = {}
    multi_cap = max(4, tuning.SWAP_RESCUE_MAX_CANDS // max(1, len(variants)))
    for groups, reord, _, rmask in variants:
        variant_typed = "".join(groups)
        per_var = tuning.SWAP_RESCUE_MAX_CANDS if len(groups) == 1 else multi_cap
        added_v = 0
        for word in _candidates_for_groups(engine, groups, rmask=rmask):
            if word not in cand_info:
                cand_info[word] = (variant_typed, groups, reord)
                added_v += 1
            if added_v >= per_var or len(cand_info) >= tuning.SWAP_RESCUE_MAX_CANDS:
                break
        if len(cand_info) >= tuning.SWAP_RESCUE_MAX_CANDS:
            break

    if not cand_info:
        return ranked, False

    # When first itself is already one of the canonical candidates AND had
    # cost > 0 (e.g. ㄠㄏˇ -> 好 already ranked #1 at cost 1), only re-order
    # if a better canonical reading exists (e.g. ㄧㄐˉ -> 其 loses to 機/基).
    words_to_eval = list(cand_info.keys())
    known_first = engine.scores.exact.get(first)
    need_lm = list(words_to_eval)
    if known_first is None and first not in cand_info:
        need_lm.append(first)
    logps = engine.scores.of(need_lm)
    first_lm = known_first if known_first is not None else logps[first]

    fusion = engine.fusion
    orig_typed = "".join(symbols)
    first_is_cjk = bool(first) and all(cs.is_cjk(ch) for ch in first)
    if first_is_cjk and fusion is not None:
        first_score = first_lm + fusion.ngram_weight() * fusion.logp(first)
        if first_cost == 0:
            first_score += fusion.typing.prior_logp(first, orig_typed)
        elif first in cand_info:
            first_score += fusion.typing.prior_logp(first, cand_info[first][0])
        elif variants:
            # First came from a cost>=1 fallback (e.g. 其 on ㄧㄐˉ): apply
            # reading prior against the primary canonical reading if it aligns.
            v0_typed = "".join(variants[0][0])
            if fusion.typing.alignment(first, v0_typed) is not None:
                first_score += fusion.typing.prior_logp(first, v0_typed)
    else:
        first_score = first_lm

    # Margin required to promote a reordered candidate above `first`:
    # - Cost-0 exact match (even non-lexicon join like 我不知道 on ㄨㄅㄓㄉ):
    #   must beat it by SWAP_RESCUE_PENALTY nats (~55x more likely).
    # - Cost>=1 fallback with a non-lexicon garbage join (e.g. 代言腦, 我不我知道):
    #   can rescue with a small positive margin (1.0 nat).
    # - Cost>=1 fallback that IS a lexicon word (e.g. 其 on ㄧㄐˉ, 研究 on ㄧㄢㄐˋ):
    #   must beat its reading-prior-adjusted score by 1.5 nats.
    if first_cost == 0:
        margin = getattr(tuning, "FUZZY_SURPRISE_PENALTY", 5.5) if common_lex else tuning.SWAP_RESCUE_PENALTY
    elif first in lexicon.readings:
        margin = 1.5
    else:
        margin = 1.0

    # Score every canonical candidate, adding a tiny extra penalty per extra
    # reordered syllable beyond the first. Also protect fluent long cost-0
    # sentences (len >= 4, avg LM logp > -4.8 nats/char) from being hijacked
    # purely because a shorter candidate saves sequence-length log-prob.
    first_fluent_long = (
        first_cost == 0
        and first_is_cjk
        and len(first) >= 4
        and (first_lm / len(first)) > -4.8
    )
    scored = []
    for word, (v_typed, groups, reord) in cand_info.items():
        if word == first:
            continue
        if first_fluent_long and len(word) < len(first):
            continue
        sc = _score_candidate(engine, word, v_typed, logps[word], fusion)
        extra_pen = 0.5 * max(0, reord - 1)
        if sc - margin - extra_pen > first_score:
            scored.append((word, sc - extra_pen, v_typed, groups))

    if not scored:
        return ranked, False

    # For standalone toned single syllables with no CJK left context (e.g.
    # ㄧㄐˉ -> ㄐㄧˉ), order rescued single chars by the same reading-conditioned
    # balance as Plan C so everyday characters (機, 基, 雞) lead cleanly.
    if (
        fusion is not None
        and not fusion._left
        and all(len(w) == 1 and len(g) == 1 and has_tone(g[0]) for w, _, _, g in scored)
    ):
        w_lm = getattr(tuning, "SINGLE_CHAR_LM_WEIGHT", 0.20)
        w_occ = getattr(tuning, "SINGLE_CHAR_OCC_WEIGHT", 0.80)
        w_klp = getattr(tuning, "SINGLE_CHAR_KEYS_WEIGHT", 1.15)
        occ = lexicon.occ

        def _single_key(item):
            w, _, v_typed, _ = item
            prior = fusion.typing.prior_logp(w, v_typed)
            return w_lm * (logps[w] + fusion.ngram_weight() * fusion.logp(w)) + w_occ * math.log1p(occ.get(w, 0)) + w_klp * prior

        scored.sort(key=_single_key, reverse=True)
    else:
        scored.sort(key=lambda item: (-item[1], -lexicon.occ.get(item[0], 0)))

    rescued = [w for w, _, _, _ in scored]
    rescued_set = set(rescued)
    return rescued + [w for w in ranked if w not in rescued_set], True
