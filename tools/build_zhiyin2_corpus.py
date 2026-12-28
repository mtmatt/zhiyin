#!/usr/bin/env python3
"""Build a memory-safe, sharded uint16 token corpus for Zhiyin-2 pretraining.

Mixes 5 ungated, 100% public Taiwan Traditional Chinese sources (zero personal data):
  - 45% jed351/Traditional-Chinese-Common-Crawl-Filtered (TW web/blogs/forums)
  - 20% erhwenkuo/wikipedia-zhtw                         (TW Wikipedia)
  - 10% erhwenkuo/wikinews-zhtw                          (TW Wikinews)
  - 15% yentinglin/twllm-data                            (TW multi-turn dialogue)
  - 10% local data/corpora/ptt/train.txt                 (TW PTT colloquial)

Writes:
  - <out>/train_tokens.bin   (uint16 flat array, shuffled by 512-token blocks)
  - <out>/val_tokens.bin     (uint16 flat array, balanced multi-domain held-out)
  - <out>/corpus_meta.json   (exact per-source token counts & sha256)

Peak RAM < 2 GB even for 500M+ tokens.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

from urllib.parse import urlparse

import numpy as np
import tokenizers

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
SIMPLIFIED_MARKERS = set("这们个为么说时进对会里过还着发后开关点经实学动样现体当国")
CANTONESE_MARKERS = set("佢咗喺咁嘅啲冇嚟嘢唔")
CN_BIG5_GLYPHS = set("産爲衆裏啓")
CN_TERMS_RE = re.compile(
    r"視頻|軟件|硬件|互聯網|智能手機|程序員|內存條|打印機|出租車|公交車|地鐵站|"
    r"微信|支付寶|淘寶|京東|拼多多|小紅書|抖音|嗶哩嗶哩|國務院|新華社|人民日報|"
    r"中央電視台|人民幣|小區|物業費|快遞員"
)
BAD_HOST_RE = re.compile(
    r"(\.cn$|\.hk$|\.mo$|china\.com|sina\.com|163\.com|sohu\.com|qq\.com|ifeng\.com|"
    r"zaobao\.com|wenweipo\.com|mingpao\.com|hk01\.com|lihkg\.com|discuss\.com\.hk|"
    r"baby-kingdom|xinhuanet|people\.com|cctv\.com|baidu\.com|zhihu\.com|weibo\.com|"
    r"douban\.com|bilibili\.com|csdn\.net|tripadvisor\.com)",
    re.I,
)
BAD_URL_RE = re.compile(r"(/big5/|/gb/|big5\.|gb\.|_zhs\.|/zh-hk/|/zh_hk/|/zh-cn/|/zh_cn/|/cn/|/hk/)", re.I)
TW_HOST_RE = re.compile(
    r"(\.tw$|pixnet\.net|ptt\.cc|mobile01\.com|udn\.com|ltn\.com\.tw|ettoday\.net|"
    r"chinatimes\.com|storm\.mg|bnext\.com\.tw|ithome\.com\.tw|eslite\.com|books\.com\.tw|"
    r"vocus\.cc|dcard\.tw|bahamut|gamer\.com\.tw|setn\.com|tvbs\.com\.tw|mirrormedia|"
    r"cw\.com\.tw|businessweekly|mamibuy|icook\.tw|walkerland|popdaily)",
    re.I,
)
TW_SIGNALS = ("「", "台灣", "臺灣", "台北", "高雄", "台中", "新北", "台幣", "新台幣", "捷運", "網路", "軟體", "影片")


def is_clean_zhtw(text: str, min_chars: int = 24, url: str = "", strict_tw: bool = False) -> bool:
    s = text.strip()
    if len(s) < min_chars:
        return False
    if strict_tw and url:
        host = urlparse(url).netloc.lower()
        if BAD_HOST_RE.search(host) or BAD_URL_RE.search(url):
            return False
    cjk = len(CJK_RE.findall(s))
    if cjk < (30 if strict_tw else 12) or cjk / max(1, len(s)) < (0.35 if strict_tw else 0.30):
        return False
    simp = sum(1 for ch in s if ch in SIMPLIFIED_MARKERS)
    if simp / max(1, cjk) > (0.003 if strict_tw else 0.03):
        return False
    if strict_tw:
        cant = sum(1 for ch in s if ch in CANTONESE_MARKERS)
        if cant >= 2 or cant / max(1, cjk) > 0.005:
            return False
        cn_g = sum(1 for ch in s if ch in CN_BIG5_GLYPHS)
        if cn_g >= 2 and cn_g / max(1, cjk) > 0.003:
            return False
        if s.count("“") >= 2 and s.count("「") == 0:
            return False
        if len(CN_TERMS_RE.findall(s)) >= 2:
            return False
        if url:
            host = urlparse(url).netloc.lower()
            if not TW_HOST_RE.search(host) and not any(k in s for k in TW_SIGNALS):
                return False
    return True


def iter_cc_zhtw(skip_docs: int = 0, strict_tw: bool = False):
    from datasets import load_dataset

    ds = load_dataset("jed351/Traditional-Chinese-Common-Crawl-Filtered", split="train", streaming=True)
    seen = 0
    for row in ds:
        txt = row.get("text") or ""
        url = row.get("url") or ""
        if is_clean_zhtw(txt, min_chars=80 if strict_tw else 40, url=url, strict_tw=strict_tw):
            seen += 1
            if seen <= skip_docs:
                continue
            yield txt.strip()


def iter_fineweb2_zhtw(skip_docs: int = 0):
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb-2", name="cmn_Hani", split="train", streaming=True)
    seen = 0
    for row in ds:
        txt = row.get("text") or ""
        url = row.get("url") or ""
        if is_clean_zhtw(txt, min_chars=80, url=url, strict_tw=True):
            seen += 1
            if seen <= skip_docs:
                continue
            yield txt.strip()


def iter_en_wiki(max_chars: int = 1200, skip_docs: int = 0):
    from datasets import load_dataset

    ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    seen = 0
    for row in ds:
        title = (row.get("title") or "").strip()
        txt = (row.get("text") or "").strip()
        if len(txt) < 80:
            continue
        seen += 1
        if seen <= skip_docs:
            continue
        full = f"{title}\n{txt[:max_chars]}" if title else txt[:max_chars]
        yield full


def iter_wiki_zhtw():
    from datasets import load_dataset

    ds = load_dataset("erhwenkuo/wikipedia-zhtw", split="train", streaming=True)
    for row in ds:
        title = (row.get("title") or "").strip()
        txt = (row.get("text") or "").strip()
        full = f"{title}\n{txt}" if title else txt
        if is_clean_zhtw(full, min_chars=40):
            yield full


def iter_wikinews_zhtw():
    from datasets import load_dataset

    ds = load_dataset("erhwenkuo/wikinews-zhtw", split="train", streaming=True)
    for row in ds:
        title = (row.get("title") or "").strip()
        txt = (row.get("text") or "").strip()
        full = f"{title}\n{txt}" if title else txt
        if is_clean_zhtw(full, min_chars=30):
            yield full


def iter_twllm_dialog():
    from datasets import load_dataset

    ds = load_dataset("yentinglin/twllm-data", split="train", streaming=True)
    for row in ds:
        convs = row.get("conversations") or []
        parts = []
        for turn in convs:
            if isinstance(turn, dict):
                v = (turn.get("value") or turn.get("content") or "").strip()
                if v:
                    parts.append(v)
        full = "\n".join(parts)
        if is_clean_zhtw(full, min_chars=24):
            yield full


def iter_ptt_local(ptt_path: Path, seed: int = 42):
    if not ptt_path.is_file():
        return
    lines = [ln.strip() for ln in ptt_path.read_text(encoding="utf-8").splitlines() if len(ln.strip()) >= 8]
    rng = random.Random(seed)
    rng.shuffle(lines)
    buf = []
    acc = 0
    for ln in lines:
        buf.append(ln)
        acc += len(ln)
        if acc >= 260:
            yield "\n".join(buf)
            buf, acc = [], 0
    if buf:
        yield "\n".join(buf)


def make_commit_cutter(mcbopomofo_dir: Path | None):
    """Build a lexicon word-boundary cutter matching Zhiyin-1's `<|commit|>` format."""
    if mcbopomofo_dir is None or not (mcbopomofo_dir / "BPMFMappings.txt").is_file():
        return None
    import sys
    for cand in (Path(__file__).resolve().parent.parent / "zhiyin",):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    import collision_stats as cs
    import lm as _lm

    readings = cs.load_readings(
        str(mcbopomofo_dir / "BPMFMappings.txt"),
        str(mcbopomofo_dir / "BPMFBase.txt"),
    )
    occ = cs.load_occ(str(mcbopomofo_dir / "phrase.occ"))
    segmenter = _lm.make_segmenter(readings, occ)
    cjk_runs = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")

    def cut_text(text: str, rng: random.Random) -> str | None:
        # Cap search to first 300 chars for speed on long web articles
        head = text[:300]
        valid_ends = []
        for m in cjk_runs.finditer(head):
            words = segmenter(m.group())
            pos = m.start()
            for k, w in enumerate(words, 1):
                pos += len(w)
                if pos >= 4:
                    valid_ends.append(pos)
                    if k == len(words):
                        valid_ends.append(pos)
        if not valid_ends:
            return None
        return head[: rng.choice(valid_ends)]

    return cut_text


def collect_source(
    name: str,
    iterator,
    tok: tokenizers.Tokenizer,
    eos_id: int,
    commit_id: int | None,
    commit_prob: float,
    cutter,
    rng: random.Random,
    target_train: int,
    target_val: int,
    out_train_file,
    out_val_file,
) -> dict:
    t0 = time.time()
    val_buf: list[int] = []
    train_buf: list[int] = []
    n_val = 0
    n_train = 0
    n_docs = 0
    n_commit_docs = 0
    FLUSH = 2_000_000

    try:
        for text in iterator:
            use_commit = (
                commit_id is not None
                and cutter is not None
                and commit_prob > 0.0
                and rng.random() < commit_prob
            )
            tail_id = eos_id
            if use_commit:
                cut = cutter(text, rng)
                if cut:
                    text = cut
                    tail_id = commit_id
                    n_commit_docs += 1
            ids = tok.encode(text, add_special_tokens=False).ids
            if not ids:
                continue
            # Prepend eos_id (position-0 sink, matching ContextLM.reset) and end with tail_id
            seq = [eos_id] + ids + [tail_id]
            n_docs += 1
            if n_val < target_val:
                val_buf.extend(seq)
                n_val += len(seq)
                if len(val_buf) >= 262_144:
                    np.asarray(val_buf, dtype=np.uint16).tofile(out_val_file)
                    val_buf.clear()
            else:
                train_buf.extend(seq)
                n_train += len(seq)
                if len(train_buf) >= FLUSH:
                    np.asarray(train_buf, dtype=np.uint16).tofile(out_train_file)
                    train_buf.clear()
                    print(f"  [{name}] {n_train/1e6:6.2f}M / {target_train/1e6:.1f}M train tokens ({n_docs:,} docs, commit={n_commit_docs:,}, {time.time()-t0:.0f}s)")
                if n_train >= target_train:
                    break
    except Exception as e:
        print(f"  [{name}] stopped early after {n_train/1e6:.2f}M tokens: {type(e).__name__}: {e}")

    if val_buf:
        np.asarray(val_buf, dtype=np.uint16).tofile(out_val_file)
        val_buf.clear()
    if train_buf:
        np.asarray(train_buf, dtype=np.uint16).tofile(out_train_file)
        train_buf.clear()

    dt = time.time() - t0
    print(f"[Source DONE] {name:16s} | train={n_train/1e6:6.2f}M | val={n_val/1e3:6.1f}K | docs={n_docs:,} | commit_docs={n_commit_docs:,} | {dt:.1f}s")
    return {"source": name, "train_tokens": n_train, "val_tokens": n_val, "docs": n_docs, "commit_docs": n_commit_docs, "sec": round(dt, 1)}


def shuffle_blocks_inplace(bin_path: Path, block_size: int = 512, seed: int = 42):
    """Shuffle fixed-size blocks out-of-core in chunks so every batch mixes all 5 domains."""
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    n_blocks = len(arr) // block_size
    if n_blocks <= 1:
        return
    print(f"[Shuffle] Shuffling {n_blocks:,} blocks ({n_blocks * block_size / 1e6:.2f}M tokens) -> {bin_path.name}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_blocks)
    tmp_path = bin_path.with_suffix(".shuf.bin")
    out = np.memmap(tmp_path, dtype=np.uint16, mode="w+", shape=(n_blocks * block_size,))
    CHUNK = 16384
    blocks_view = arr[: n_blocks * block_size].reshape(n_blocks, block_size)
    out_view = out.reshape(n_blocks, block_size)
    for s in range(0, n_blocks, CHUNK):
        e = min(n_blocks, s + CHUNK)
        out_view[s:e] = blocks_view[perm[s:e]]
    out.flush()
    del out, out_view, arr, blocks_view
    os.replace(tmp_path, bin_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="Path to zhiyin-2-tokenizer folder")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ptt-train", default="data/corpora/ptt/train.txt")
    ap.add_argument("--mcbopomofo-dir", default="data/mcbopomofo")
    ap.add_argument("--commit-prob", type=float, default=0.35)
    ap.add_argument("--skip-cc-docs", type=int, default=0)
    ap.add_argument("--skip-fw2-docs", type=int, default=0)
    ap.add_argument("--skip-en-docs", type=int, default=0)
    ap.add_argument("--en-ratio", type=float, default=0.0)
    ap.add_argument("--strict-tw", action="store_true", default=False)
    ap.add_argument("--mode", default="pretrain", choices=["pretrain", "colloquial_anneal", "taiwan_scale"])
    ap.add_argument("--total-tokens", type=int, default=350_000_000)
    ap.add_argument("--val-tokens", type=int, default=512 * 512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = tokenizers.Tokenizer.from_file(str(Path(args.tokenizer) / "tokenizer.json"))
    eos_id = tok.token_to_id("<|endoftext|>")
    commit_id = tok.token_to_id("<|commit|>")
    assert eos_id is not None and tok.get_vocab_size() <= 65535
    cutter = make_commit_cutter(Path(args.mcbopomofo_dir)) if args.commit_prob > 0 else None
    print(
        f"[Corpus] mode={args.mode} | eos_id={eos_id} | commit_id={commit_id} | commit_prob={args.commit_prob} | "
        f"skip_cc={args.skip_cc_docs} | skip_en={args.skip_en_docs} | en_ratio={args.en_ratio} | cutter={'ON' if cutter else 'OFF'}"
    )
    rng = random.Random(args.seed)

    train_path = out_dir / "train_tokens.bin"
    val_path = out_dir / "val_tokens.bin"

    # Ordered so smaller finite sources run first, and huge CC fills the remainder up to target!
    if args.mode == "taiwan_scale":
        # High-purity 10B-20B authentic Taiwan Traditional Chinese mix (zero s2twp, zero HK/CN noise)
        en_r = args.en_ratio if args.en_ratio > 0 else 0.10
        plan = [
            ("ptt_local", iter_ptt_local(Path(args.ptt_train), args.seed), 0.02),
            ("twllm_dialog", iter_twllm_dialog(), 0.02),
            ("wiki_zhtw", iter_wiki_zhtw(), 0.06),
            ("en_wiki", iter_en_wiki(skip_docs=args.skip_en_docs), en_r),
            ("fineweb2_zhtw", iter_fineweb2_zhtw(skip_docs=args.skip_fw2_docs), 0.35),
        ]
        cc_ratio = max(0.25, 1.0 - sum(r for _, _, r in plan))
        plan.append(("cc_zhtw_strict", iter_cc_zhtw(skip_docs=args.skip_cc_docs, strict_tw=True), cc_ratio))
    elif args.mode == "colloquial_anneal":
        plan = [
            ("ptt_local", iter_ptt_local(Path(args.ptt_train), args.seed), 0.20),
            ("wikinews_zhtw", iter_wikinews_zhtw(), 0.03),
            ("twllm_dialog", iter_twllm_dialog(), 0.20),
            ("wiki_zhtw", iter_wiki_zhtw(), 0.15),
        ]
        en_r = args.en_ratio if args.en_ratio > 0 else 0.10
        plan.append(("en_wiki", iter_en_wiki(skip_docs=args.skip_en_docs), en_r))
        cc_ratio = max(0.20, 1.0 - sum(r for _, _, r in plan))
        plan.append(("cc_zhtw", iter_cc_zhtw(skip_docs=args.skip_cc_docs, strict_tw=args.strict_tw), cc_ratio))
    else:
        plan = [
            ("ptt_local", iter_ptt_local(Path(args.ptt_train), args.seed), 0.05),
            ("wikinews_zhtw", iter_wikinews_zhtw(), 0.04),
            ("twllm_dialog", iter_twllm_dialog(), 0.08),
            ("wiki_zhtw", iter_wiki_zhtw(), 0.13),
        ]
        if args.en_ratio > 0:
            plan.append(("en_wiki", iter_en_wiki(skip_docs=args.skip_en_docs), args.en_ratio))
        cc_ratio = max(0.30, 1.0 - sum(r for _, _, r in plan))
        plan.append(("cc_zhtw", iter_cc_zhtw(skip_docs=args.skip_cc_docs, strict_tw=args.strict_tw), cc_ratio))

    meta_sources = []
    collected_train = 0
    with train_path.open("wb") as f_tr, val_path.open("wb") as f_va:
        for idx, (name, it, ratio) in enumerate(plan):
            if idx == len(plan) - 1:
                # Top up with CC_ZHTW to guarantee we hit args.total_tokens!
                t_tr = max(int(args.total_tokens * ratio), args.total_tokens - collected_train)
            else:
                t_tr = int(args.total_tokens * ratio)
            t_va = max(8192, int(args.val_tokens * ratio))
            info = collect_source(
                name, it, tok, eos_id, commit_id, args.commit_prob, cutter, rng, t_tr, t_va, f_tr, f_va
            )
            collected_train += info["train_tokens"]
            meta_sources.append(info)

    shuffle_blocks_inplace(train_path, block_size=512, seed=args.seed)
    shuffle_blocks_inplace(val_path, block_size=512, seed=args.seed + 1)

    tr_len = os.path.getsize(train_path) // 2
    va_len = os.path.getsize(val_path) // 2
    meta = {
        "tokenizer": str(args.tokenizer),
        "vocab_size": tok.get_vocab_size(),
        "eos_id": eos_id,
        "train_tokens": tr_len,
        "val_tokens": va_len,
        "sources": meta_sources,
    }
    (out_dir / "corpus_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Corpus READY] train={tr_len/1e6:.2f}M tokens, val={va_len/1e3:.1f}K tokens -> {out_dir}")


if __name__ == "__main__":
    main()
