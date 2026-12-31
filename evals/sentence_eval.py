#!/usr/bin/env python3
"""Whole-sentence Zhuyin evaluation and cross-IME head-to-head benchmark.

Evaluates whole-clause / whole-sentence conversion across four leak-free
Traditional Chinese (Taiwan) domains and three sentence-length tiers:

  Domains:
    gsd       UD Chinese GSD dev+test (formal written / Wikipedia clauses
              aligned to GSD word boundaries).
    ptt       Held-out 2016+ PTT posts (data/corpora/ptt/test.jsonl),
              filtered via typing_eval.windows_in_train against train.txt.
    tw_news   Held-out Taiwan news/web/wiki articles from val_texts.jsonl
              (tw_c4, tw_cc, wiki_tw; zero gradient updates in Stage 1/2),
              scrubbed of ad/SEO boilerplate.
    tw_chat   Held-out Taiwan conversational/assistant/speech sentences from
              val_texts.jsonl (chat_tw, colloquial_tw).

  Length buckets (balanced stratified sampling per domain):
    short     4-8 characters
    medium    9-16 characters (straddles the 40-symbol frontend buffer boundary)
    long      17-28 characters (exceeds 40 Zhuyin symbols in toned input)

  Context conditions:
    no_ctx    Empty preceding context (primary standalone whole-sentence test)
    with_ctx  Up to CLIENT_CONTEXT_CHARS (200) characters of real preceding text

  Input styles:
    tones        Full Zhuyin + standard tones (lexicalized neutral tones as ˙)
    tones_habit  Full Zhuyin + habitual Taiwan tones (word-internal neutral
                 tones typed in their base lexical tone, e.g. 這個 -> ㄓㄜˋ ㄍㄜˋ)
    full         Full Zhuyin without tones
    butlast      Toneless full syllables except last syllable's initial

  Metrics:
    - Variant-Folded Sentence Top-1 (folds tuning.VARIANT_CANONICAL, e.g. 台/臺)
    - Strict Exact Sentence Top-1
    - Character Error Rate (CER, folded Levenshtein / total chars) and 1 - CER
    - Failure attribution: Search-Pruned (target missing from candidate list)
      vs Rerank-Miss (target present in candidate list at rank >= 2)
    - Sentence Top-4, MRR, Commit p50/p95 latency (ms), and Peak RSS (MB)
    - Paired head-to-head comparison: Wins / Losses, Accuracy Delta, Error
      Ratio, and two-sided exact McNemar binomial p-value
    - Frozen TSV export (--export-tsv) and external black-box IME TSV import
      (--import-tsv, e.g. Project Key, macOS built-in Zhuyin, Zhiyin.app)
"""

import argparse
import collections
import gc
import hashlib
import itertools
import json
import math
import os
import random
import re
import resource
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "zhiyin"))
sys.path.insert(0, HERE)

import collision_stats as cs  # noqa: E402
import context_eval as ce  # noqa: E402
import engine as eg  # noqa: E402
import modern_corpus as mc  # noqa: E402
import typing_eval as te  # noqa: E402
from char_ngram import toneless  # noqa: E402
from engine.zhuyin import KEY_OF  # noqa: E402

DOMAINS = ("gsd", "ptt", "tw_news", "tw_chat")
BUCKETS = (
    ("short", 4, 8),
    ("medium", 9, 16),
    ("long", 17, 28),
)
BUCKET_MAP = {name: (lo, hi) for name, lo, hi in BUCKETS}
CONDITIONS = ("no_ctx", "with_ctx")
ALL_STYLES = ("tones", "tones_habit", "full", "butlast")

VAL_JSONL = os.path.join(ROOT, "data", "corpora", "tw_rerank_01b", "val_texts.jsonl")
SPAM_RE = re.compile(
    r"二胎|借款|房貸|車貸|信貸|當舖|免留車|客服電話|購物網|痞客邦|PIXNET"
    r"|分享\s*facebook|更多.{0,15}報導|延伸閱讀|點我訂閱"
)

SentenceCase = collections.namedtuple(
    "SentenceCase",
    "case_id domain bucket context target reading reading_habit prev guessed",
)


def fold_variants(text):
    """Fold standard Traditional Chinese orthographic variants (台/臺, 裡/裏, 線/綫)."""
    return text.translate(eg.tuning.VARIANT_CANONICAL)


def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = cur
    return prev[-1]


def mcnemar_p(b, c):
    """Two-sided exact binomial p-value for discordant pairs (b wins vs c losses)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum 2 * sum_{i=0..k} C(n, i) * 0.5^n in log space to avoid overflow
    log_half_n = -n * math.log(2.0)
    log_terms = []
    log_comb = 0.0
    for i in range(k + 1):
        if i > 0:
            log_comb += math.log(n - i + 1) - math.log(i)
        log_terms.append(log_comb + log_half_n)
    m = max(log_terms)
    half_tail = math.exp(m) * sum(math.exp(t - m) for t in log_terms)
    return min(1.0, 2.0 * half_tail)


def p95(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, int(0.95 * (len(s) - 1)))]


def peak_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS ru_maxrss is in bytes; Linux is in kilobytes
    if sys.platform == "darwin":
        return rss / (1024 * 1024)
    return rss / 1024.0


def make_habit_reading(readings, occ):
    """Like typing_eval.make_fair_reading, except multi-character words whose
    lexicon lists a neutral-tone reading prefer the character's commonest
    base lexical tone instead (e.g. 這個 -> ㄓㄜˋ ㄍㄜˋ, 石頭 -> ㄕˊ ㄊㄡˊ, 覺得 -> ㄐㄩㄝˊ ㄉㄜˊ),
    while standalone single-character particles (的, 了, 嗎) keep their
    standard reading."""
    standalone = {ch: rs[0] for ch, rs in eg.tuning.STANDALONE_READINGS.items()}
    use = collections.defaultdict(collections.Counter)
    toned_use = collections.defaultdict(collections.Counter)
    base_toned_use = collections.defaultdict(collections.Counter)
    for word, rs in readings.items():
        w_occ = occ.get(word, 0)
        if len(word) == 1 and w_occ > 0:
            for (syl,) in rs:
                if not syl.endswith("˙"):
                    base_toned_use[word][syl] += w_occ
        elif len(word) > 1 and w_occ > 0:
            for r in rs:
                for ch, syl in zip(word, r):
                    use[ch][toneless(syl)] += w_occ
                    toned_use[ch][syl] += w_occ
                    if not syl.endswith("˙"):
                        base_toned_use[ch][syl] += w_occ

    def share(ch, syl, alone):
        syl = toneless(syl)
        if alone and ch in standalone:
            return 1.0 if syl == toneless(standalone[ch]) else 1e-6
        counts = use.get(ch)
        if not counts:
            return 1.0
        return max(counts[syl] / sum(counts.values()), 1e-6)

    def base_tone_for_char(ch, base_key):
        """Commonest non-neutral toned syllable for `ch` matching `base_key`."""
        cands = {
            syl: cnt
            for syl, cnt in base_toned_use.get(ch, {}).items()
            if toneless(syl) == base_key
        }
        if not cands:
            for (syl,) in readings.get(ch, ()):
                if toneless(syl) == base_key and not syl.endswith("˙"):
                    cands[syl] = occ.get(ch, 0) + 1
        if not cands:
            return None
        return max(cands, key=lambda s: cands[s])

    fair_base = te.make_fair_reading(readings, occ)

    def habit_reading(words):
        syllables = []
        for word in words:
            r = fair_base([word])
            if r is None:
                return None
            if len(word) > 1:
                converted = []
                for ch, syl in zip(word, r):
                    if syl.endswith("˙"):
                        alt = base_tone_for_char(ch, toneless(syl))
                        converted.append(alt if alt is not None else syl)
                    else:
                        converted.append(syl)
                r = converted
            syllables += r
        return syllables

    return habit_reading


def style_symbols(case, style):
    if style == "tones":
        return te.STYLES["tones"](case.reading)
    if style == "tones_habit":
        return te.STYLES["tones"](case.reading_habit)
    return te.STYLES[style](case.reading)


def symbols_to_dachen(symbols):
    return "".join(KEY_OF[s] for s in symbols)


# ------------------------------------------------------------ candidate pools


def _bucket_of(n_chars):
    for name, lo, hi in BUCKETS:
        if lo <= n_chars <= hi:
            return name
    return None


def _draw_gsd_pool(lexicon):
    by_bkt = {b: [] for b, _, _ in BUCKETS}
    cjk_run = re.compile(f"[{te.CJK_CHARS}]+")
    for path in te.GSD_FILES:
        for sent in ce.read_conllu(path):
            forms = [form for form, _ in sent]
            text = "".join(forms)
            boundaries = set(itertools.accumulate(map(len, forms), initial=0))
            for m in cjk_run.finditer(text):
                clause = m.group()
                bkt = _bucket_of(len(clause))
                if (
                    bkt is not None
                    and m.start() in boundaries
                    and m.end() in boundaries
                    and all(map(cs.is_cjk, clause))
                    and eg.is_traditional(clause)
                ):
                    by_bkt[bkt].append((text, m.start(), lexicon.segment(clause)))
    return by_bkt


def _draw_ptt_pool(lexicon):
    path = os.path.join(mc.PTT, "test.jsonl")
    if not os.path.exists(path):
        sys.exit(f"{path} missing")
    found = []
    min_lo = BUCKETS[0][1]
    max_hi = BUCKETS[-1][2]
    with open(path, encoding="utf-8") as f:
        for line in f:
            post = json.loads(line)
            if post["year"] < te.PTT_FROM_YEAR:
                continue
            text = post["title"] + "\n" + post["body"]
            typed = mc.TITLE_MARKS.sub(lambda m: " " * len(m.group()), post["title"]) + "\n" + post["body"]
            inserted = [m.span() for m in te.PTT_INSERTED.finditer(typed)]
            bracketed = [m.span() for m in te.BRACKETED.finditer(typed)]
            clauses = [m for m in mc.CLAUSE.finditer(typed) if mc.CJK.search(m.group())]
            for i, m in enumerate(clauses):
                clause = m.group()
                if not (
                    min_lo <= len(clause) <= max_hi
                    and all(map(cs.is_cjk, clause))
                    and eg.is_traditional(clause)
                ):
                    continue
                if m.start() < len(post["title"]):
                    continue
                if any(s < m.end() and m.start() < e for s, e in inserted):
                    continue
                if any(s < m.start() and m.end() < e for s, e in bracketed):
                    continue
                if te.LABEL_END.match(typed, m.end()):
                    continue
                if te.KANA.search(typed, max(0, m.start() - te.KANA_BEFORE), m.end() + te.KANA_AFTER):
                    continue
                before = clauses[i - 1].group() if i else None
                after = clauses[i + 1].group() if i + 1 < len(clauses) else None
                found.append((text, m.start(), clause, (before, clause, after)))
    in_train = te.windows_in_train({w for *_, w in found})
    by_bkt = {b: [] for b, _, _ in BUCKETS}
    for text, start, clause, w in found:
        if w not in in_train:
            bkt = _bucket_of(len(clause))
            if bkt is not None:
                by_bkt[bkt].append((text, start, lexicon.segment(clause)))
    return by_bkt


def _draw_val_domain_pool(lexicon, allowed_sources):
    if not os.path.exists(VAL_JSONL):
        sys.exit(f"{VAL_JSONL} missing")
    by_bkt = {b: [] for b, _, _ in BUCKETS}
    seen_clauses = set()
    with open(VAL_JSONL, encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            if doc.get("source") not in allowed_sources:
                continue
            text = doc.get("text", "")
            if SPAM_RE.search(text):
                continue
            if te.KANA.search(text):
                continue
            for m in mc.CLAUSE.finditer(text):
                clause = m.group()
                bkt = _bucket_of(len(clause))
                if bkt is None:
                    continue
                if not (all(map(cs.is_cjk, clause)) and eg.is_traditional(clause)):
                    continue
                if te.LABEL_END.match(text, m.end()):
                    continue
                if clause in seen_clauses:
                    continue
                seen_clauses.add(clause)
                by_bkt[bkt].append((text, m.start(), lexicon.segment(clause)))
    return by_bkt


def build_cases(domains, cases_per_domain, seed, buckets_filter=None):
    """Draw stratified whole-sentence cases across requested domains and length buckets."""
    lexicon = te.Lexicon()
    habit_fn = make_habit_reading(lexicon.readings, lexicon.occ)
    active_buckets = [b for b, _, _ in BUCKETS if not buckets_filter or b in buckets_filter]

    all_cases = []
    for domain in domains:
        if domain == "gsd":
            by_bkt = _draw_gsd_pool(lexicon)
        elif domain == "ptt":
            by_bkt = _draw_ptt_pool(lexicon)
        elif domain == "tw_news":
            by_bkt = _draw_val_domain_pool(lexicon, {"tw_c4", "tw_cc", "wiki_tw"})
        elif domain == "tw_chat":
            by_bkt = _draw_val_domain_pool(lexicon, {"chat_tw", "colloquial_tw"})
        else:
            sys.exit(f"Unknown domain {domain!r}; choose from {DOMAINS}")

        base_quota = cases_per_domain // len(active_buckets)
        rem = cases_per_domain % len(active_buckets)

        domain_picked = []
        for b_idx, bkt in enumerate(active_buckets):
            quota = base_quota + (1 if b_idx < rem else 0)
            pool = by_bkt[bkt]
            # Independent deterministic RNG per (domain, bucket, seed)
            tag = int(hashlib.sha256(f"{domain}:{bkt}:{seed}".encode()).hexdigest()[:8], 16)
            rng = random.Random(tag)
            picked = []
            for text, start, words in rng.sample(pool, len(pool)):
                reading = lexicon.fair_reading(words)
                reading_habit = habit_fn(words)
                if reading is None or reading_habit is None:
                    continue
                context = text[:start][-te.CONTEXT_CHARS:]
                target = "".join(words)
                guessed = any(te.differs_beyond_tones(w, lexicon.readings) for w in words)
                cid = f"{domain}_{bkt}_{len(picked):03d}"
                picked.append(
                    SentenceCase(
                        cid,
                        domain,
                        bkt,
                        context,
                        target,
                        reading,
                        reading_habit,
                        lexicon.last_word(context),
                        guessed,
                    )
                )
                if len(picked) == quota:
                    break
            domain_picked.extend(picked)
        b_summary = ", ".join(f"{b}={sum(c.bucket == b for c in domain_picked)}" for b in active_buckets)
        print(f"[sentence_eval] {domain}: {len(domain_picked)} cases ({b_summary})", flush=True)
        all_cases.extend(domain_picked)
    return all_cases


def cases_digest(cases):
    h = hashlib.sha256()
    for c in cases:
        h.update(
            "\t".join([c.case_id, c.context, c.target, " ".join(c.reading), " ".join(c.reading_habit)]).encode()
            + b"\n"
        )
    return h.hexdigest()[:16]


# ------------------------------------------------------------ worker & TSV export


def run_worker(args):
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    b_filter = {b.strip() for b in args.buckets.split(",") if b.strip()} if args.buckets else None

    cases = build_cases(domains, args.cases, args.seed, buckets_filter=b_filter)
    digest = cases_digest(cases)

    ov = json.loads(args.override) if args.override else {}
    for k, v in (ov.get("const") or {}).items():
        if not hasattr(eg.tuning, k):
            sys.exit(f"Unknown tuning constant {k!r}")
        setattr(eg.tuning, k, v)

    cfg = te.CONFIGS[args.config]
    for k, v in cfg.get("const", {}).items():
        if k not in (ov.get("const") or {}):
            setattr(eg.tuning, k, v)
    if "MODERN_WEIGHT" not in (ov.get("const") or {}):
        eg.tuning.MODERN_WEIGHT = cfg["modern_weight"]

    eng_kw = {"ngram_fusion": cfg["ngram_fusion"], **(ov.get("engine") or {})}
    if args.model:
        eng_kw["model_id"] = os.path.abspath(args.model) if os.path.exists(args.model) else args.model

    personal = eg.PersonalModel(os.devnull + ".none")
    t_load0 = time.perf_counter()
    engine = eg.Engine(personal, **eng_kw)
    load_s = time.perf_counter() - t_load0

    label = args.label or args.config
    cap = args.cap_symbols
    print(
        f"[worker:{label}] loaded in {load_s:.1f}s (RSS={peak_rss_mb():.1f} MB, cap_symbols={cap or 'none'}, "
        f"per_key={args.per_key})",
        flush=True,
    )

    results = {}
    t_all0 = time.perf_counter()
    for cond in conditions:
        results[cond] = {}
        for st in styles:
            preds, ranks, top4s, mss, n_syms = [], [], [], [], []
            tones_prev = results[cond].get("tones") if (st == "tones_habit" and not args.per_key) else None
            no_ctx_prev = results.get("no_ctx", {}).get(st) if (cond == "with_ctx" and not args.per_key) else None
            for idx, case in enumerate(cases):
                raw_keys = style_symbols(case, st)
                if tones_prev is not None and raw_keys == style_symbols(case, "tones"):
                    preds.append(tones_prev["pred"][idx])
                    ranks.append(tones_prev["folded_rank"][idx])
                    top4s.append(tones_prev["top4"][idx])
                    mss.append(tones_prev["ms"][idx])
                    n_syms.append(tones_prev["n_symbols"][idx])
                    continue
                if no_ctx_prev is not None and not case.context:
                    preds.append(no_ctx_prev["pred"][idx])
                    ranks.append(no_ctx_prev["folded_rank"][idx])
                    top4s.append(no_ctx_prev["top4"][idx])
                    mss.append(no_ctx_prev["ms"][idx])
                    n_syms.append(no_ctx_prev["n_symbols"][idx])
                    continue
                ctx = case.context if cond == "with_ctx" else ""
                prev = case.prev if cond == "with_ctx" else None
                te.start_typing(engine, ctx, prev, "")
                keys = raw_keys[:cap] if (cap and cap > 0) else raw_keys
                n_syms.append(len(raw_keys))

                if args.per_key:
                    ranked = []
                    for k_i in range(1, len(keys) + 1):
                        ranked, timing = engine.rank(keys[:k_i])
                        mss.append(timing["total"])
                else:
                    ranked, timing = engine.rank(keys)
                    mss.append(timing["total"])

                pred = ranked[0] if ranked else ""
                f_tgt = fold_variants(case.target)
                # Rank under variant folding (0-indexed; None if missing from pool)
                f_rank = next((i for i, cand in enumerate(ranked) if fold_variants(cand) == f_tgt), None)
                preds.append(pred)
                ranks.append(f_rank)
                top4s.append(ranked[:4])

            f_acc = sum(fold_variants(p) == fold_variants(c.target) for p, c in zip(preds, cases)) / max(1, len(cases))
            print(
                f"  [{label}] {cond} / {st}: folded_top1={f_acc:.1%}, p50={statistics.median(mss):.0f}ms, "
                f"rss={peak_rss_mb():.1f}MB",
                flush=True,
            )
            results[cond][st] = {
                "pred": preds,
                "folded_rank": ranks,
                "top4": top4s,
                "ms": [round(x, 2) for x in mss],
                "n_symbols": n_syms,
            }

    payload = {
        "label": label,
        "config": args.config,
        "override": ov,
        "model": eng_kw.get("model_id", "default"),
        "cap_symbols": cap,
        "per_key": args.per_key,
        "seed": args.seed,
        "cases_per_domain": args.cases,
        "domains": domains,
        "conditions": conditions,
        "styles": styles,
        "digest": digest,
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "elapsed_s": round(time.perf_counter() - t_all0, 2),
        "cases": [
            {
                "case_id": c.case_id,
                "domain": c.domain,
                "bucket": c.bucket,
                "context": c.context,
                "target": c.target,
                "reading": c.reading,
                "reading_habit": c.reading_habit,
                "guessed": c.guessed,
            }
            for c in cases
        ],
        "results": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[worker:{label}] saved -> {args.out}", flush=True)
    del engine
    gc.collect()


def export_tsv(args):
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    b_filter = {b.strip() for b in args.buckets.split(",") if b.strip()} if args.buckets else None
    cases = build_cases(domains, args.cases, args.seed, buckets_filter=b_filter)

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, f"cases_s{args.seed}_c{args.cases}.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": args.seed,
                "cases_per_domain": args.cases,
                "domains": domains,
                "digest": cases_digest(cases),
                "cases": [c._asdict() for c in cases],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    for cond in conditions:
        for st in styles:
            tsv_path = os.path.join(out_dir, f"input_{cond}_{st}.tsv")
            with open(tsv_path, "w", encoding="utf-8") as f:
                f.write("case_id\tdomain\tbucket\tcontext\tzhuyin\tdachen_keys\ttarget\n")
                for c in cases:
                    syms = style_symbols(c, st)
                    dkeys = symbols_to_dachen(syms)
                    ctx = (c.context if cond == "with_ctx" else "").replace("\t", " ").replace("\n", "\\n")
                    f.write(
                        f"{c.case_id}\t{c.domain}\t{c.bucket}\t{ctx}\t{''.join(syms)}\t{dkeys}\t{c.target}\n"
                    )
            print(f"[export-tsv] wrote {len(cases)} rows -> {tsv_path}", flush=True)


def import_tsv(args):
    """Convert external black-box IME TSV outputs into a compare-compatible JSON."""
    ref = json.load(open(args.reference_json, encoding="utf-8"))
    cases = ref["cases"]
    id_order = [c["case_id"] for c in cases]

    results = collections.defaultdict(dict)
    peak_rss = 0.0
    for spec in args.tsv:
        # Format: cond:style=PATH.tsv
        lhs, path = spec.split("=", 1)
        cond, st = lhs.split(":", 1)
        pred_map, ms_map = {}, {}
        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f):
                line = line.rstrip("\r\n")
                if not line or (line_no == 0 and line.startswith("case_id\t")):
                    continue
                parts = line.split("\t")
                cid = parts[0]
                pred_map[cid] = parts[1] if len(parts) > 1 else ""
                if len(parts) > 2 and parts[2]:
                    ms_map[cid] = float(parts[2])
                if len(parts) > 3 and parts[3]:
                    peak_rss = max(peak_rss, float(parts[3]))
        preds, ranks, mss, n_syms = [], [], [], []
        for idx, cid in enumerate(id_order):
            if cid not in pred_map:
                sys.exit(f"Missing case_id {cid!r} in {path}")
            p = pred_map[cid]
            tgt = cases[idx]["target"]
            preds.append(p)
            ranks.append(0 if fold_variants(p) == fold_variants(tgt) else None)
            mss.append(ms_map.get(cid, 0.0))
            n_syms.append(0)
        results[cond][st] = {
            "pred": preds,
            "folded_rank": ranks,
            "top4": [[p] for p in preds],
            "ms": mss,
            "n_symbols": n_syms,
            "external_blackbox": True,
        }

    payload = {
        "label": args.label,
        "config": "external",
        "override": {},
        "model": args.label,
        "cap_symbols": 0,
        "per_key": False,
        "seed": ref["seed"],
        "cases_per_domain": ref["cases_per_domain"],
        "domains": ref["domains"],
        "conditions": list(results.keys()),
        "styles": sorted({st for d in results.values() for st in d}),
        "digest": ref["digest"],
        "peak_rss_mb": round(peak_rss, 1),
        "cases": cases,
        "results": dict(results),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[import-tsv] wrote {args.label} -> {args.out}", flush=True)


# ------------------------------------------------------------ comparison report


def _subset_metrics(cases, res_block, indices):
    if not indices:
        return None
    n = len(indices)
    folded_hits = 0
    strict_hits = 0
    top4_hits = 0
    mrr_sum = 0.0
    missing = 0
    rerank_miss = 0
    char_edits = 0
    char_total = 0
    is_ext = res_block.get("external_blackbox", False)

    for i in indices:
        tgt = cases[i]["target"]
        pred = res_block["pred"][i]
        f_tgt = fold_variants(tgt)
        f_pred = fold_variants(pred)
        if pred == tgt:
            strict_hits += 1
        if f_pred == f_tgt:
            folded_hits += 1
        char_edits += levenshtein(f_tgt, f_pred)
        char_total += len(f_tgt)

        r = res_block["folded_rank"][i]
        if r is not None:
            if r < 4:
                top4_hits += 1
            mrr_sum += 1.0 / (r + 1)
            if r > 0:
                rerank_miss += 1
        else:
            missing += 1

    cer = char_edits / max(1, char_total)
    ms_list = res_block.get("ms") or [0.0]
    return {
        "n": n,
        "folded_top1": folded_hits / n,
        "strict_top1": strict_hits / n,
        "cer": cer,
        "char_acc": 1.0 - cer,
        "top4": None if is_ext else top4_hits / n,
        "mrr": None if is_ext else mrr_sum / n,
        "missing": None if is_ext else missing / n,
        "rerank_miss": None if is_ext else rerank_miss / n,
        "p50_ms": statistics.median(ms_list) if ms_list else 0.0,
        "p95_ms": p95(ms_list),
    }


def render_comparison(runs, examples=6):
    base = runs[0]
    digest = base["digest"]
    for r in runs[1:]:
        if r["digest"] != digest:
            sys.exit(f"Digest mismatch: {base['label']} ({digest}) vs {r['label']} ({r['digest']})")

    cases = base["cases"]
    all_idx = list(range(len(cases)))
    domains = base["domains"]
    conditions = [c for c in base["conditions"] if all(c in r["results"] for r in runs)]
    styles = [
        s
        for s in base["styles"]
        if all(all(s in r["results"].get(c, {}) for c in conditions) for r in runs)
    ]

    lines = [
        f"# Whole-Sentence Zhuyin Evaluation Report (seed={base['seed']}, N={len(cases)} sentences, digest=`{digest}`)",
        "",
        "## Systems Under Test",
        "",
        "| System | Model / Config | Symbol Cap | Peak RSS (MB) |",
        "|---|---|---:|---:|",
    ]
    for r in runs:
        cap_s = str(r.get("cap_symbols") or "uncapped")
        lines.append(f"| `{r['label']}` | `{os.path.basename(str(r.get('model', '')))}` | {cap_s} | {r.get('peak_rss_mb', 0.0):.1f} |")
    lines.append("")

    for st in styles:
        for cond in conditions:
            lines.append(f"## Condition: `{cond}` / Style: `{st}`")
            lines.append("")
            lines.append(
                "| System | Folded Top-1 | Strict Top-1 | CER | 1 - CER | Top-4 | MRR | Search-Pruned | Rerank-Miss | Commit p50/p95 ms |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in runs:
                m = _subset_metrics(cases, r["results"][cond][st], all_idx)
                t4_s = "-" if m["top4"] is None else f"{m['top4']:.1%}"
                mrr_s = "-" if m["mrr"] is None else f"{m['mrr']:.4f}"
                miss_s = "-" if m["missing"] is None else f"{m['missing']:.1%}"
                rm_s = "-" if m["rerank_miss"] is None else f"{m['rerank_miss']:.1%}"
                lines.append(
                    f"| `{r['label']}` | {m['folded_top1']:.1%} | {m['strict_top1']:.1%} | "
                    f"{m['cer']:.2%} | {m['char_acc']:.2%} | {t4_s} | {mrr_s} | "
                    f"{miss_s} | {rm_s} | {m['p50_ms']:.0f} / {m['p95_ms']:.0f} |"
                )
            lines.append("")

            # Length-bucket breakdown
            lines.append(f"### By Sentence Length (`{cond}` / `{st}`)")
            lines.append("")
            lines.append("| System | 4-8 chars (Folded / CER) | 9-16 chars (Folded / CER) | 17-28 chars (Folded / CER) |")
            lines.append("|---|---:|---:|---:|")
            for r in runs:
                cells = []
                for b_name, _, _ in BUCKETS:
                    b_idx = [i for i, c in enumerate(cases) if c["bucket"] == b_name]
                    bm = _subset_metrics(cases, r["results"][cond][st], b_idx)
                    cells.append("-" if bm is None else f"{bm['folded_top1']:.1%} / {bm['cer']:.2%}")
                lines.append(f"| `{r['label']}` | {cells[0]} | {cells[1]} | {cells[2]} |")
            lines.append("")

            # Domain breakdown
            lines.append(f"### By Domain (`{cond}` / `{st}`)")
            lines.append("")
            hdr = "| System | " + " | ".join(f"`{d}`" for d in domains) + " |"
            sep = "|---|" + "|".join("---:" for _ in domains) + "|"
            lines.append(hdr)
            lines.append(sep)
            for r in runs:
                d_cells = []
                for d in domains:
                    d_idx = [i for i, c in enumerate(cases) if c["domain"] == d]
                    dm = _subset_metrics(cases, r["results"][cond][st], d_idx)
                    d_cells.append("-" if dm is None else f"{dm['folded_top1']:.1%}")
                lines.append(f"| `{r['label']}` | " + " | ".join(d_cells) + " |")
            lines.append("")

            # Paired statistical comparison vs first run
            if len(runs) > 1:
                lines.append(f"### Paired Comparison vs `{base['label']}` (`{cond}` / `{st}`)")
                lines.append("")
                lines.append(
                    f"| Challenger | Challenger Wins | `{base['label']}` Wins | Delta Folded Top-1 | Error Ratio | McNemar p (2-sided) |"
                )
                lines.append("|---|---:|---:|---:|---:|---:|")
                base_preds = base["results"][cond][st]["pred"]
                base_ok = [fold_variants(p) == fold_variants(c["target"]) for p, c in zip(base_preds, cases)]
                base_errs = sum(not ok for ok in base_ok)
                for r in runs[1:]:
                    c_preds = r["results"][cond][st]["pred"]
                    c_ok = [fold_variants(p) == fold_variants(c["target"]) for p, c in zip(c_preds, cases)]
                    c_wins = sum((not b) and ck for b, ck in zip(base_ok, c_ok))
                    b_wins = sum(b and (not ck) for b, ck in zip(base_ok, c_ok))
                    c_errs = sum(not ok for ok in c_ok)
                    delta = (sum(c_ok) - sum(base_ok)) / max(1, len(cases))
                    err_ratio = (c_errs / base_errs) if base_errs > 0 else 0.0
                    pval = mcnemar_p(c_wins, b_wins)
                    lines.append(
                        f"| `{r['label']}` | {c_wins} | {b_wins} | {delta:+.1%} | {err_ratio:.2f} | {pval:.3g} |"
                    )
                lines.append("")

            # Diagnostic misses on the last run
            last = runs[-1]
            last_blk = last["results"][cond][st]
            misses = [
                i
                for i, c in enumerate(cases)
                if fold_variants(last_blk["pred"][i]) != fold_variants(c["target"])
            ]
            if examples > 0 and misses:
                lines.append(
                    f"### Sample Misses on `{last['label']}` (`{cond}` / `{st}`, `{len(misses)}/{len(cases)}` total)"
                )
                lines.append("")
                # Show up to `examples` stratified across buckets
                shown = []
                for b_name, _, _ in BUCKETS:
                    b_m = [i for i in misses if cases[i]["bucket"] == b_name]
                    shown.extend(b_m[: max(1, examples // 3)])
                for i in shown[:examples]:
                    c = cases[i]
                    pred_l = last_blk["pred"][i]
                    rk_l = last_blk["folded_rank"][i]
                    cause = "SEARCH-PRUNED" if rk_l is None else f"RERANK-MISS(rank={rk_l + 1})"
                    ctx_tail = (c["context"][-18:].replace("\n", " ") + " ") if cond == "with_ctx" and c["context"] else ""
                    b_pred = base["results"][cond][st]["pred"][i]
                    lines.append(
                        f"- [`{c['case_id']}` / `{cause}`] {ctx_tail}**[{c['target']}]** -> "
                        f"`{last['label']}`=`{pred_l}` | `{base['label']}`=`{b_pred}`"
                    )
                lines.append("")

    # Context leverage summary if both no_ctx and with_ctx were run
    if "no_ctx" in conditions and "with_ctx" in conditions:
        lines.append("## Context Leverage Summary (`with_ctx` minus `no_ctx` Folded Top-1)")
        lines.append("")
        lines.append("| System | Style | `no_ctx` | `with_ctx` | Context Gain | Context Wins / Losses |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for st in styles:
            for r in runs:
                p_no = r["results"]["no_ctx"][st]["pred"]
                p_wi = r["results"]["with_ctx"][st]["pred"]
                ok_no = [fold_variants(p) == fold_variants(c["target"]) for p, c in zip(p_no, cases)]
                ok_wi = [fold_variants(p) == fold_variants(c["target"]) for p, c in zip(p_wi, cases)]
                n = max(1, len(cases))
                wins = sum((not a) and b for a, b in zip(ok_no, ok_wi))
                losses = sum(a and (not b) for a, b in zip(ok_no, ok_wi))
                lines.append(
                    f"| `{r['label']}` | `{st}` | {sum(ok_no)/n:.1%} | {sum(ok_wi)/n:.1%} | "
                    f"{(sum(ok_wi)-sum(ok_no))/n:+.1%} | +{wins} / -{losses} |"
                )
        lines.append("")

    return "\n".join(lines)


def cmd_compare(args):
    runs = [json.load(open(p, encoding="utf-8")) for p in args.runs]
    txt = render_comparison(runs, examples=args.examples)
    print(txt, flush=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
        print(f"[compare] wrote report -> {args.out}", flush=True)


def cmd_suite(args):
    """Run multiple worker configurations in isolated subprocesses, then compare."""
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    specs = [
        ("zhiyin_06b_cap40", "new", None, 40, {}),
        ("zhiyin_06b_uncapped", "new", None, 0, {}),
    ]
    if args.model_01b:
        m_abs = os.path.abspath(args.model_01b)
        specs.append(
            (
                args.label_01b,
                "new",
                m_abs,
                0,
                {"const": {"COMMIT_WEIGHT": args.commit_weight}},
            )
        )

    json_paths = []
    for label, cfg_name, m_path, cap, ov in specs:
        j_path = os.path.join(out_dir, f"s{args.seed}_c{args.cases}_{label}.json")
        json_paths.append(j_path)
        if args.reuse and os.path.exists(j_path):
            print(f"[suite] Reusing {j_path}", flush=True)
            continue
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "worker",
            "--label",
            label,
            "--config",
            cfg_name,
            "--cap-symbols",
            str(cap),
            "--domains",
            args.domains,
            "--conditions",
            args.conditions,
            "--styles",
            args.styles,
            "--cases",
            str(args.cases),
            "--seed",
            str(args.seed),
            "--out",
            j_path,
        ]
        if args.buckets:
            cmd += ["--buckets", args.buckets]
        if m_path:
            cmd += ["--model", m_path]
        if ov:
            cmd += ["--override", json.dumps(ov)]
        if args.per_key:
            cmd.append("--per-key")
        subprocess.run(cmd, check=True)

    for ext_json in args.extra_runs or []:
        json_paths.append(ext_json)

    runs = [json.load(open(p, encoding="utf-8")) for p in json_paths]
    report_txt = render_comparison(runs, examples=args.examples)
    print("\n" + report_txt, flush=True)
    rep_out = args.report_out or os.path.join(out_dir, f"sentence_eval_s{args.seed}_c{args.cases}.md")
    with open(rep_out, "w", encoding="utf-8") as f:
        f.write(report_txt + "\n")
    print(f"[suite] wrote markdown scoreboard -> {rep_out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Whole-sentence Zhuyin & cross-IME evaluation benchmark.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_sampling_args(p):
        p.add_argument("--domains", default="gsd,ptt,tw_news,tw_chat")
        p.add_argument("--buckets", default="short,medium,long")
        p.add_argument("--conditions", default="no_ctx,with_ctx")
        p.add_argument("--styles", default="tones,tones_habit,full")
        p.add_argument("--cases", type=int, default=45, help="Sentences per domain (default 45 = 15 per length bucket, 180 total)")
        p.add_argument("--seed", type=int, default=1, help="1 = dev set, 0 = held-out blind test set")

    p_w = sub.add_parser("worker", help="Run a single engine configuration in an isolated process")
    add_sampling_args(p_w)
    p_w.add_argument("--label", help="Display label for this run")
    p_w.add_argument("--config", choices=tuple(te.PYTHON_CONFIGS), default="new")
    p_w.add_argument("--model", help="Local MLX folder or HF model ID")
    p_w.add_argument("--override", help="JSON dict of {'const': {...}, 'engine': {...}}")
    p_w.add_argument("--cap-symbols", type=int, default=0, help="Simulate frontend symbol cap (e.g. 40 for Zhiyin v0.1.9)")
    p_w.add_argument("--per-key", action="store_true", help="Rank every keystroke instead of final sentence commit")
    p_w.add_argument("--out", required=True, help="Output JSON path")
    p_w.set_defaults(func=run_worker)

    p_ex = sub.add_parser("export-tsv", help="Export frozen test TSVs for black-box external macOS IME testing")
    add_sampling_args(p_ex)
    p_ex.add_argument("--out-dir", required=True)
    p_ex.set_defaults(func=export_tsv)

    p_im = sub.add_parser("import-tsv", help="Import external black-box IME output TSVs (e.g. Project Key) into JSON")
    p_im.add_argument("--label", required=True, help="External IME label (e.g. ProjectKey-0.21.4)")
    p_im.add_argument("--reference-json", required=True, help="A sentence_eval worker JSON with matching cases/digest")
    p_im.add_argument("--tsv", action="append", required=True, help="cond:style=PATH.tsv (may be passed multiple times)")
    p_im.add_argument("--out", required=True)
    p_im.set_defaults(func=import_tsv)

    p_cm = sub.add_parser("compare", help="Compare two or more saved JSON runs side by side")
    p_cm.add_argument("runs", nargs="+")
    p_cm.add_argument("--examples", type=int, default=6)
    p_cm.add_argument("--out")
    p_cm.set_defaults(func=cmd_compare)

    p_su = sub.add_parser("suite", help="Run baseline 0.6B (cap40 vs uncapped) + 0.1B in separate workers and compare")
    add_sampling_args(p_su)
    p_su.add_argument("--model-01b", help="Path to MLX Zhiyin-0.1B folder")
    p_su.add_argument("--label-01b", default="zhiyin_01b_uncapped")
    p_su.add_argument("--commit-weight", type=float, default=0.0)
    p_su.add_argument("--per-key", action="store_true")
    p_su.add_argument("--reuse", action="store_true")
    p_su.add_argument("--extra-runs", nargs="*", help="Additional imported external IME JSONs (e.g. Project Key)")
    p_su.add_argument("--examples", type=int, default=6)
    p_su.add_argument("--out-dir", default=os.path.join(ROOT, "build", "reranker_01b", "sentence_eval"))
    p_su.add_argument("--report-out")
    p_su.set_defaults(func=cmd_suite)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
