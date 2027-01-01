#!/usr/bin/env python3
"""Merge curated Taiwan modern/tech/quant words (`tools/supplement_words.txt`)
and optional high-precision cross-corpus Taiwan words (PTT ∩ FineWeb2) into
`data/corpora/domain/{lexicon.txt,counts.occ}`, then optionally re-export
`build/native_models/lexicon.zylx`.

Usage:
  .venv/bin/python tools/build_supplement_lexicon.py [--mine] [--export build/native_models/lexicon.zylx]
"""

from __future__ import annotations

import argparse
import collections
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "zhiyin"))
sys.path.insert(0, str(ROOT / "tools"))

import collision_stats as cs  # noqa: E402
from engine import lexicon as lex_mod  # noqa: E402
from lm import make_segmenter  # noqa: E402
import modern_corpus  # noqa: E402

SUPPLEMENT = ROOT / "tools" / "supplement_words.txt"
DOMAIN_DIR = ROOT / "data" / "corpora" / "domain"
PTT_DIR = ROOT / "data" / "corpora" / "ptt"
FW2_DIR = ROOT / "data" / "corpora" / "exp_fw2_150m"

# Strict linguistic/editorial filters for auto-mined cross-corpus words.
BAD_START = set(
    "的了在是有很第於等與及或而為以從對將把被給讓向往到至也就要都還才又再更最"
    "其此該本這那他她它我你您們個張名種幅棵條位歲元日年月時分秒且但卻雖因所若"
    "如則既便即並另各每某些數長之係皆仍率號科任占"
)
BAD_END = set(
    "的了在是有很第於等與及或而為以從對將把被給讓向往到至不也就要都還才又再更最"
    "其此該本這那他她它我你您們已仍曾較沒嗎呢喔吧啊呀嘛啦囉兩三四五六七八九十"
    "男長姓副由"
)
SURNAME_PREFIX = set("陳林黃張李王吳劉蔡楊許鄭謝郭洪曾邱廖賴周徐蘇葉莊呂江何蕭羅高")
TITLE_PREFIXES = ("記者", "院長", "部長", "局長", "市長", "縣長", "校長", "總統", "立委", "議員", "教授", "醫師", "律師")
NON_TW_BLACKLIST = {
    "游戲", "對于", "怎么", "那么", "收獲", "平臺", "國足", "軟件", "硬件", "視頻", "網絡",
    "信息", "內存", "服務器", "數據庫", "鼠標", "打印機", "激光", "優盤", "公交", "出租車",
    "地鐵站", "小區", "保安", "物業", "快遞", "外賣", "盒飯", "洗手間", "采訪", "哪裏", "哪里",
    "塑料", "科醫", "平易近", "宇文", "德爾", "恩斯", "倫斯", "爾曼", "威斯", "布爾", "斯堡",
    "萊斯", "瑪格", "麗緻", "諾斯", "夏普", "萊德", "萊爾", "德魯",
}


def load_curated(path: Path) -> tuple[dict[str, list[tuple[str, ...]]], dict[str, int]]:
    readings: dict[str, list[tuple[str, ...]]] = {}
    counts: dict[str, int] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            raise ValueError(f"{path}:{lineno}: expected 3 tab-separated columns, got {line!r}")
        word, reading_str, count_str = parts[0].strip(), parts[1].strip(), parts[2].strip()
        syls = tuple(reading_str.split())
        if len(syls) != len(word):
            raise ValueError(f"{path}:{lineno}: {word!r} has {len(word)} chars but {len(syls)} syllables")
        if not lex_mod.is_traditional(word):
            raise ValueError(f"{path}:{lineno}: {word!r} is not cp950 Traditional")
        for s in syls:
            norm = cs.normalize_syllable(s)
            if norm is None or norm != s:
                raise ValueError(f"{path}:{lineno}: invalid or non-canonical Zhuyin syllable {s!r} in {word!r}")
        count = int(count_str)
        if count < 1:
            raise ValueError(f"{path}:{lineno}: count must be >= 1 for {word!r}, got {count}")
        readings.setdefault(word, [])
        if syls not in readings[word]:
            readings[word].append(syls)
        counts[word] = max(counts.get(word, 0), count)
    return readings, counts


def mine_cross_corpus(existing: set[str], max_words: int = 2000) -> tuple[dict[str, list[tuple[str, ...]]], dict[str, int]]:
    ptt_ng_path = PTT_DIR / "ngrams.pkl"
    fw_ng_path = FW2_DIR / "ngrams.pkl"
    fw_nw_path = FW2_DIR / "new_words.tsv"
    if not (ptt_ng_path.exists() and fw_ng_path.exists() and fw_nw_path.exists()):
        print("Skipping cross-corpus mining: corpora ngrams not all present.", file=sys.stderr)
        return {}, {}

    print("Loading PTT & FineWeb2 n-grams for cross-corpus mining...", file=sys.stderr)
    with open(ptt_ng_path, "rb") as f:
        ptt_ng = pickle.load(f)
    with open(fw_ng_path, "rb") as f:
        fw_ng = pickle.load(f)

    cands: dict[str, tuple[int, int, float, float]] = {}
    with open(fw_nw_path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            w, fc, fcoh, fent = parts[0], int(parts[1]), float(parts[2]), float(parts[3])
            if w in existing or w in NON_TW_BLACKLIST or not (2 <= len(w) <= 4):
                continue
            if not all("\u4e00" <= c <= "\u9fff" for c in w) or not lex_mod.is_traditional(w):
                continue
            if w[0] in BAD_START or w[-1] in BAD_END:
                continue
            if len(w) == 2 and w[0] in SURNAME_PREFIX:
                continue
            if len(w) == 3 and w[:2] in TITLE_PREFIXES:
                continue
            pc = ptt_ng.get(w, 0)
            if pc >= 35 and fc >= 70 and fcoh >= 2.8 and fent >= 2.1:
                cands[w] = (pc, fc, fcoh, fent)

    # Per-corpus boundary dominance: reject fragments where a single left or right
    # character accounts for >30% of occurrences in EITHER corpus (e.g. 平易近 -> 人).
    max_l_ptt: dict[str, int] = collections.defaultdict(int)
    max_r_ptt: dict[str, int] = collections.defaultdict(int)
    max_l_fw: dict[str, int] = collections.defaultdict(int)
    max_r_fw: dict[str, int] = collections.defaultdict(int)
    for ng, ml, mr in ((ptt_ng, max_l_ptt, max_r_ptt), (fw_ng, max_l_fw, max_r_fw)):
        for s, c in ng.items():
            n = len(s)
            if 3 <= n <= 5:
                sub_r = s[:-1]
                if sub_r in cands and c > mr[sub_r]:
                    mr[sub_r] = c
                sub_l = s[1:]
                if sub_l in cands and c > ml[sub_l]:
                    ml[sub_l] = c

    ranked = []
    for w, (pc, fc, _fcoh, _fent) in cands.items():
        if max_l_ptt[w] / pc > 0.30 or max_r_ptt[w] / pc > 0.30:
            continue
        if max_l_fw[w] / fc > 0.30 or max_r_fw[w] / fc > 0.30:
            continue
        ranked.append((min(pc, fc), pc, fc, w))
    ranked.sort(reverse=True)
    selected = [w for _, _, _, w in ranked[:max_words]]

    base_readings, base_occ = modern_corpus._lexicon()
    # Include PTT readings so segmenter knows PTT words too
    ptt_lex = PTT_DIR / "lexicon.txt"
    if ptt_lex.exists():
        for w, rs in cs.load_readings(str(ptt_lex), None).items():
            base_readings.setdefault(w, rs)
    segment = make_segmenter(base_readings, base_occ)
    mined_readings = modern_corpus.new_word_readings(selected, base_readings, base_occ, segment)
    # Keep conservative counts (10..50) so auto-mined words help abbreviation/DAG
    # recall without overpowering core McBopomofo unigram priors.
    mined_counts: dict[str, int] = {}
    for score, _, _, w in ranked[:max_words]:
        if w in mined_readings:
            mined_counts[w] = max(10, min(50, int(score ** 0.5)))
    print(f"Mined {len(mined_readings)} clean cross-corpus words (from {len(cands)} candidates).", file=sys.stderr)
    return mined_readings, mined_counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mine", action="store_true", help="Also mine clean cross-corpus PTT ∩ FW2 words")
    ap.add_argument("--max-mined", type=int, default=1500, help="Cap on auto-mined words")
    ap.add_argument("--export", type=Path, help="Re-export lexicon.zylx to this path")
    args = ap.parse_args()

    # Existing base (McBopomofo + PTT) without domain
    _base_occ, base_readings = lex_mod.load_lexicon(domain_weight=0.0)
    dom_lex_path = DOMAIN_DIR / "lexicon.txt"
    dom_occ_path = DOMAIN_DIR / "counts.occ"

    # Load existing domain entries (keeping them intact!)
    dom_readings: dict[str, list[tuple[str, ...]]] = {}
    dom_counts: dict[str, int] = {}
    if dom_lex_path.exists():
        dom_readings = {w: list(rs) for w, rs in cs.load_readings(str(dom_lex_path), None).items()}
    if dom_occ_path.exists():
        dom_counts = {w: int(c) for w, c in cs.load_occ(str(dom_occ_path)).items()}

    before_domain = len(dom_readings)

    # 1. Curated supplement (always overrides/adds into domain if not already in base)
    curated_r, curated_c = load_curated(SUPPLEMENT)
    added_curated = 0
    for w, rs in curated_r.items():
        if w not in base_readings:
            if w not in dom_readings:
                added_curated += 1
            dom_readings[w] = rs
            dom_counts[w] = max(dom_counts.get(w, 0), curated_c[w])

    # 2. Optional clean cross-corpus mining
    added_mined = 0
    if args.mine:
        known = set(base_readings) | set(dom_readings)
        mined_r, mined_c = mine_cross_corpus(known, max_words=args.max_mined)
        for w, rs in mined_r.items():
            if w not in known:
                dom_readings[w] = rs
                dom_counts[w] = mined_c[w]
                added_mined += 1

    # Backup original domain files once if no backup exists yet
    for p in (dom_lex_path, dom_occ_path):
        bak = p.with_suffix(p.suffix + ".orig")
        if p.exists() and not bak.exists():
            shutil.copy2(p, bak)

    DOMAIN_DIR.mkdir(parents=True, exist_ok=True)
    with open(dom_lex_path.with_suffix(".txt.tmp"), "w", encoding="utf-8") as f:
        for w in sorted(dom_readings):
            for r in dom_readings[w]:
                f.write(f"{w} {' '.join(r)}\n")
    os.replace(dom_lex_path.with_suffix(".txt.tmp"), dom_lex_path)

    with open(dom_occ_path.with_suffix(".occ.tmp"), "w", encoding="utf-8") as f:
        for w in sorted(dom_counts):
            f.write(f"{w} {dom_counts[w]}\n")
    os.replace(dom_occ_path.with_suffix(".occ.tmp"), dom_occ_path)

    print(
        f"Domain lexicon: {before_domain} -> {len(dom_readings)} words "
        f"(+{added_curated} curated, +{added_mined} mined)"
    )

    if args.export:
        cmd = [sys.executable, str(ROOT / "tools" / "export_lexicon.py"), "--out", str(args.export)]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
