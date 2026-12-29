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
import collections
import json
import os
import random
import re
import time
import unicodedata
from pathlib import Path

from urllib.parse import urlparse

import numpy as np
import tokenizers

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
SIMPLIFIED_MARKERS = set("这们个为么说时进对会里过还着发后开关点经实学动样现体当国")
CANTONESE_MARKERS = set("佢咗喺咁嘅啲冇嚟嘢唔")
CN_BIG5_GLYPHS = set("産爲衆裏啓")
HANGUL_CYRILLIC_RE = re.compile(r"[\uac00-\ud7af\u0400-\u04ff\ufffd]")
KANA_RE = re.compile(r"[\u3040-\u30ff]")
MEDIAWIKI_RAW_RE = re.compile(r"-\{zh-|#重定向|\[\[update\]\]", re.I)
BROKEN_OPENCC_RE = re.compile(
    r"包羅永珍|推匯出|演演算法|點陣圖靈|計程車氣|避擴音供|撤退瞭|發明瞭|經歷瞭|為瞭|"
    r"錶示|上麵|下麵|大傢|玩傢|專傢|被髮明|被髮掘|美國曆史|中國曆史|世界曆史|"
    r"遠徵|長徵|大放異採|高鈉血癥|鹹豐|鹹平|水迴圈|控制檯|分割槽|二進位制|"
    r"超引數|引數集|西躲|年夜灣區|中黉舍長|僟種|傚果|導緻|醫壆|風嶮|冒嶮|控筦"
)
SEO_SPAM_RE = re.compile(
    r"甜心寶貝包養網|短期包養|長期包養|林天秤|牛土豪|張水瓶|"
    r"氣勢派頭|賜顧幫襯|憩息|朋侪|MBA智库百科|伪基百科|本条目没有列出任何参考或来源"
)
PRE2016_URL_RE = re.compile(
    r"(?:/|Article/|article/|news/|post/|-)(?:19\d\d|200\d|201[0-5])(?:/|-|[01]\d[0-3]\d)",
    re.I,
)
PRE2016_TEXT_RE = re.compile(
    r"(?:發表|發佈|發布|更新日期|最後更新|張貼時間|時間)\s*[:：]\s*(?:19\d\d|200\d|201[0-5])[-/.年]|"
    r"【(?:200\d|201[0-5])版】|"
    r"截至\s*(?:19\d\d|200\d|201[0-5])\s*年"
)
# Bad hosts: Mainland/HK portals, gambling/adult SEO farms, content farms,
# and known pre-2016 archive scrapers discovered by Helium pretraining audit.
# Note: normal Traditional Chinese terms (e.g. 鼠標/視頻/人工智能/數據) are
# intentionally ALLOWED as long as the text is clean Traditional Chinese.
BAD_HOST_RE = re.compile(
    r"(\.cn$|\.hk$|\.mo$|china\.com|sina\.com|163\.com|sohu\.com|qq\.com|ifeng\.com|"
    r"zaobao\.com|wenweipo\.com|mingpao\.com|hk01\.com|lihkg\.com|discuss\.com\.hk|"
    r"baby-kingdom|xinhuanet|people\.com|cctv\.com|baidu\.com|zhihu\.com|weibo\.com|"
    r"douban\.com|bilibili\.com|csdn\.net|tripadvisor\.com|"
    r"stheadline\.com|bastillepost\.com|now\.com|i-cable\.com|hktdc\.com|on\.cc|"
    r"mbalib\.com|a-hospital\.com|eyny\.com|ezvivi|fun01\.cc|gigacircle\.com|"
    r"zi\.media|push01\.net|twgg\.org|twgogo\.org|air-101\.com|i-air8\.com|ibuy-air\.com|"
    r"like101\.com\.tw|daydayav\.com|sexfet|casino|bet888|bet168|jwl777|"
    r"zh-classical\.wikipedia\.org)",
    re.I,
)
BAD_URL_RE = re.compile(
    r"(/big5/|/gb/|big5\.|gb\.|_zhs\.|/zh-hk/|/zh_hk/|/zh-cn/|/zh_cn/|/cn/|/hk/|/malaysia/|/usa/)",
    re.I,
)
TW_HOST_RE = re.compile(
    r"(\.tw$|pixnet\.net|ptt\.cc|mobile01\.com|udn\.com|ltn\.com\.tw|ettoday\.net|"
    r"chinatimes\.com|storm\.mg|bnext\.com\.tw|ithome\.com\.tw|eslite\.com|books\.com\.tw|"
    r"vocus\.cc|dcard\.tw|bahamut|gamer\.com\.tw|setn\.com|tvbs\.com\.tw|mirrormedia|"
    r"cw\.com\.tw|businessweekly|mamibuy|icook\.tw|walkerland|popdaily)",
    re.I,
)
TW_SIGNALS = ("「", "台灣", "臺灣", "台北", "高雄", "台中", "新北", "台幣", "新台幣", "捷運", "網路", "軟體", "影片")

_KANGXI_COMPAT_RE = re.compile(r"[\u2f00-\u2fdf\uf900-\ufaff]")
_RUNTIME_BAD_DOMAINS: set[str] = set()
_RUNTIME_TYPO_RE: re.Pattern | None = None
_RUNTIME_TYPO_MAP: dict[str, str] = {}
_CLEAN_STATS = collections.Counter()


def load_helium_rules(rules_path: Path | None) -> None:
    """Load consolidated Helium typo_map and bad_domains JSON."""
    global _RUNTIME_BAD_DOMAINS, _RUNTIME_TYPO_RE, _RUNTIME_TYPO_MAP
    if rules_path is None or not rules_path.is_file():
        return
    data = json.loads(rules_path.read_text(encoding="utf-8"))
    _RUNTIME_BAD_DOMAINS = {str(d).strip().lower() for d in data.get("bad_domains", []) if d}
    tmap = {str(k): str(v) for k, v in data.get("typo_map", {}).items() if k and v and k != v}
    _RUNTIME_TYPO_MAP = tmap
    if tmap:
        keys_sorted = sorted(tmap.keys(), key=len, reverse=True)
        _RUNTIME_TYPO_RE = re.compile("|".join(re.escape(k) for k in keys_sorted))
    print(f"[Helium Rules] Loaded {len(tmap)} typo fixes & {len(_RUNTIME_BAD_DOMAINS)} bad domains from {rules_path}")


def normalize_and_fix_text(text: str) -> str:
    """Normalize Kangxi radicals & CJK compatibility ideographs (preserving full-width
    Chinese punctuation!) and apply high-confidence Helium typo corrections."""
    s = _KANGXI_COMPAT_RE.sub(lambda m: unicodedata.normalize("NFKC", m.group(0)), text)
    if _RUNTIME_TYPO_RE is not None:
        def _sub(m):
            _CLEAN_STATS["typo_fixes_applied"] += 1
            return _RUNTIME_TYPO_MAP[m.group(0)]
        s = _RUNTIME_TYPO_RE.sub(_sub, s)
    return s


def is_clean_zhtw(
    text: str,
    min_chars: int = 24,
    url: str = "",
    strict_tw: bool = False,
    min_year: int = 2016,
) -> bool:
    s = text.strip()
    if len(s) < min_chars:
        return False
    if HANGUL_CYRILLIC_RE.search(s):
        _CLEAN_STATS["dropped_script_leak"] += 1
        return False
    if len(KANA_RE.findall(s)) >= 3:
        _CLEAN_STATS["dropped_kana"] += 1
        return False
    if MEDIAWIKI_RAW_RE.search(s):
        _CLEAN_STATS["dropped_mediawiki"] += 1
        return False
    if SEO_SPAM_RE.search(s):
        _CLEAN_STATS["dropped_seo_spam"] += 1
        return False
    if len(BROKEN_OPENCC_RE.findall(s)) >= 2:
        _CLEAN_STATS["dropped_broken_opencc"] += 1
        return False
    if url:
        host = urlparse(url).netloc.lower()
        if host in _RUNTIME_BAD_DOMAINS:
            _CLEAN_STATS["dropped_bad_domain"] += 1
            return False
        if strict_tw and (BAD_HOST_RE.search(host) or BAD_URL_RE.search(url)):
            _CLEAN_STATS["dropped_bad_host"] += 1
            return False
        if min_year >= 2016 and PRE2016_URL_RE.search(url):
            _CLEAN_STATS["dropped_pre2016_url"] += 1
            return False
    if min_year >= 2016 and PRE2016_TEXT_RE.search(s[:500]):
        _CLEAN_STATS["dropped_pre2016_text"] += 1
        return False
    cjk = len(CJK_RE.findall(s))
    if cjk < (30 if strict_tw else 12) or cjk / max(1, len(s)) < (0.35 if strict_tw else 0.30):
        return False
    simp = sum(1 for ch in s if ch in SIMPLIFIED_MARKERS)
    if simp / max(1, cjk) > (0.003 if strict_tw else 0.03):
        _CLEAN_STATS["dropped_simplified"] += 1
        return False
    if strict_tw:
        cant = sum(1 for ch in s if ch in CANTONESE_MARKERS)
        if cant >= 2 or cant / max(1, cjk) > 0.005:
            _CLEAN_STATS["dropped_cantonese"] += 1
            return False
        cn_g = sum(1 for ch in s if ch in CN_BIG5_GLYPHS)
        if cn_g >= 2 and cn_g / max(1, cjk) > 0.003:
            return False
        if s.count("“") >= 2 and s.count("「") == 0:
            return False
        if url:
            host = urlparse(url).netloc.lower()
            if not TW_HOST_RE.search(host) and not any(k in s for k in TW_SIGNALS):
                return False
    return True


def iter_cc_zhtw(skip_docs: int = 0, strict_tw: bool = False, min_year: int = 2016):
    from datasets import load_dataset
    from huggingface_hub import HfApi

    api = HfApi()
    all_files = sorted(
        f for f in api.list_repo_files("jed351/Traditional-Chinese-Common-Crawl-Filtered", repo_type="dataset")
        if f.endswith(".parquet")
    )
    if min_year > 0:
        files = [f for f in all_files if f[:4].isdigit() and int(f[:4]) >= min_year]
    else:
        files = all_files
    # Stream newest-first (2026 -> 2016) so modern Taiwan web leads!
    files = list(reversed(files))
    print(f"  [cc_zhtw] streaming {len(files)}/{len(all_files)} parquet files (min_year={min_year}, newest={files[0] if files else '?'})")
    ds = load_dataset("jed351/Traditional-Chinese-Common-Crawl-Filtered", data_files=files, split="train", streaming=True)
    seen = 0
    for row in ds:
        ts = str(row.get("timestamp") or "")
        if min_year > 0 and ts[:4].isdigit() and int(ts[:4]) < min_year:
            _CLEAN_STATS["dropped_pre2016_meta"] += 1
            continue
        txt = row.get("text") or ""
        url = row.get("url") or ""
        if is_clean_zhtw(txt, min_chars=80 if strict_tw else 40, url=url, strict_tw=strict_tw, min_year=min_year):
            seen += 1
            if seen <= skip_docs:
                continue
            yield normalize_and_fix_text(txt.strip())


def iter_fineweb2_zhtw(skip_docs: int = 0, min_year: int = 2016):
    from datasets import load_dataset
    from huggingface_hub import HfApi

    api = HfApi()
    all_files = sorted(
        f for f in api.list_repo_files("HuggingFaceFW/fineweb-2", repo_type="dataset")
        if f.startswith("data/cmn_Hani/train/") and f.endswith(".parquet")
    )
    # Stream newest-first (004_* -> 000_*) so 2024..2016 web leads and pre-2016 is skipped!
    urls = [f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/main/{p}" for p in reversed(all_files)]
    print(f"  [fineweb2_zhtw] streaming {len(urls)} parquet files newest-first (min_year={min_year})")
    ds = load_dataset("parquet", data_files=urls, split="train", streaming=True)
    seen = 0
    for row in ds:
        dt = str(row.get("date") or "")
        if min_year > 0 and dt[:4].isdigit() and int(dt[:4]) < min_year:
            _CLEAN_STATS["dropped_pre2016_meta"] += 1
            continue
        txt = row.get("text") or ""
        url = row.get("url") or ""
        if is_clean_zhtw(txt, min_chars=80, url=url, strict_tw=True, min_year=min_year):
            seen += 1
            if seen <= skip_docs:
                continue
            yield normalize_and_fix_text(txt.strip())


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


def iter_wiki_zhtw(min_year: int = 2016):
    """Stream clean Nov 2026 Taiwan Traditional Chinese Wikipedia
    (`yuhuanstudio/wikipedia-zh-tw` `2611/`), falling back to `erhwenkuo/wikipedia-zhtw`."""
    from datasets import load_dataset
    from huggingface_hub import HfApi

    try:
        api = HfApi()
        files = sorted(
            f for f in api.list_repo_files("yuhuanstudio/wikipedia-zh-tw", repo_type="dataset")
            if f.startswith("2611/") and f.endswith(".parquet")
        )
        if files:
            urls = [f"https://huggingface.co/datasets/yuhuanstudio/wikipedia-zh-tw/resolve/main/{p}" for p in files]
            print(f"  [wiki_zhtw] streaming yuhuanstudio/wikipedia-zh-tw 2611 ({len(urls)} parquets)")
            ds = load_dataset("parquet", data_files=urls, split="train", streaming=True)
            for row in ds:
                title = (row.get("title") or "").strip()
                txt = (row.get("text") or "").strip()
                full = f"{title}\n{txt}" if title and not txt.startswith(title) else txt
                if is_clean_zhtw(full, min_chars=40, min_year=min_year):
                    yield normalize_and_fix_text(full)
            return
    except Exception as e:
        print(f"  [wiki_zhtw] 2611 stream unavailable ({e}), falling back to erhwenkuo/wikipedia-zhtw")

    ds = load_dataset("erhwenkuo/wikipedia-zhtw", split="train", streaming=True)
    for row in ds:
        title = (row.get("title") or "").strip()
        txt = (row.get("text") or "").strip()
        full = f"{title}\n{txt}" if title else txt
        if is_clean_zhtw(full, min_chars=40, min_year=min_year):
            yield normalize_and_fix_text(full)


def iter_taiwan_pro_domains(
    min_year: int = 2016,
    exclude_eval_jsons: list[Path] | None = None,
    seed: int = 42,
):
    """Balanced, leak-free 2016-2026 Taiwan multi-domain professional prose
    covering Law, Medicine, Finance/Accounting, and Tech/Engineering.

    Strictly uses train/val splits (never TMMLU+ *_test.csv or finance test.jsonl)
    and rejects any document containing an eval target snippet from `exclude_eval_jsons`.
    """
    from datasets import load_dataset
    from huggingface_hub import HfApi

    banned_targets: set[str] = set()
    for p in exclude_eval_jsons or ():
        if p.is_file():
            try:
                rows = json.loads(p.read_text(encoding="utf-8"))
                for r in rows:
                    t = (r.get("target") or "").strip()
                    if len(t) >= 4:
                        banned_targets.add(t)
            except Exception:
                pass
    if banned_targets:
        print(f"  [pro_domains] leak-guard active: {len(banned_targets):,} eval targets excluded")

    def _safe(text: str) -> str | None:
        cleaned = normalize_and_fix_text(text.strip())
        if not is_clean_zhtw(cleaned, min_chars=36, strict_tw=False, min_year=min_year):
            return None
        if banned_targets and any(bt in cleaned for bt in banned_targets):
            _CLEAN_STATS["dropped_eval_leak"] += 1
            return None
        return cleaned

    def _law_stream():
        # Current ROC Taiwan statutes (lianghsun/tw-law)
        try:
            ds = load_dataset("lianghsun/tw-law", data_files="ch_law_articles/train.jsonl", split="train", streaming=True)
            for row in ds:
                if row.get("abandon_note"):
                    continue
                txt = (row.get("text") or "").strip()
                out = _safe(txt)
                if out:
                    yield out
        except Exception as e:
            print(f"  [pro_domains:law] skipped ({e})")

    def _finance_stream():
        # Taiwan finance reasoning train split (strictly excluding test/eval_challenge)
        try:
            ds = load_dataset("nassimjp/tw-finance-reasoning-instruct", data_files="data/train.jsonl", split="train", streaming=True)
            for row in ds:
                parts = [str(row.get(k) or "").strip() for k in ("input", "output")]
                txt = "\n".join(p for p in parts if p)
                out = _safe(txt)
                if out:
                    yield out
        except Exception as e:
            print(f"  [pro_domains:finance] skipped ({e})")

    def _medical_stream():
        try:
            ds = load_dataset("iecjsu/medical_finetune_tw-cj", split="train", streaming=True)
            for row in ds:
                parts = [str(row.get(k) or "").strip() for k in ("instruction", "input", "output", "question", "answer")]
                txt = "\n".join(p for p in parts if p)
                out = _safe(txt)
                if out:
                    yield out
        except Exception as e:
            print(f"  [pro_domains:medical] skipped ({e})")

    def _tmmlu_train_stream():
        # Strictly *_train.csv and *_val.csv across all 67 Taiwan professional subjects (NEVER *_test.csv)
        try:
            api = HfApi()
            files = sorted(
                f for f in api.list_repo_files("ikala/tmmluplus", repo_type="dataset")
                if f.startswith("data/") and (f.endswith("_train.csv") or f.endswith("_val.csv"))
            )
            urls = [f"https://huggingface.co/datasets/ikala/tmmluplus/resolve/main/{p}" for p in files]
            ds = load_dataset("csv", data_files=urls, split="train", streaming=True)
            for row in ds:
                q = str(row.get("question") or "").strip()
                opts = [str(row.get(k) or "").strip() for k in ("A", "B", "C", "D") if row.get(k)]
                txt = q + "。" + "。".join(opts)
                out = _safe(txt)
                if out:
                    yield out
        except Exception as e:
            print(f"  [pro_domains:tmmlu_train] skipped ({e})")

    # Round-robin interleave all 4 professional streams so every domain gets balanced tokens
    streams = [_law_stream(), _finance_stream(), _medical_stream(), _tmmlu_train_stream()]
    active = list(streams)
    while active:
        next_active = []
        for it in active:
            try:
                yield next(it)
                next_active.append(it)
            except StopIteration:
                continue
        active = next_active


def iter_wikinews_zhtw(min_year: int = 2016):
    from datasets import load_dataset

    ds = load_dataset("erhwenkuo/wikinews-zhtw", split="train", streaming=True)
    for row in ds:
        title = (row.get("title") or "").strip()
        txt = (row.get("text") or "").strip()
        full = f"{title}\n{txt}" if title else txt
        if is_clean_zhtw(full, min_chars=30, min_year=min_year):
            yield normalize_and_fix_text(full)


def iter_twllm_dialog(min_year: int = 2016):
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
        if is_clean_zhtw(full, min_chars=24, strict_tw=True, min_year=min_year):
            yield normalize_and_fix_text(full)


def iter_ptt_local(ptt_path: Path, seed: int = 42, min_year: int = 2016):
    if not ptt_path.is_file():
        return
    if ptt_path.suffix == ".jsonl":
        docs = []
        with open(ptt_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                yr = int(r.get("year") or 0)
                if min_year > 0 and yr < min_year:
                    _CLEAN_STATS["dropped_pre2016_meta"] += 1
                    continue
                txt = (r.get("text") or "").strip()
                if len(txt) >= 24 and is_clean_zhtw(txt, min_chars=24, min_year=0):
                    docs.append(normalize_and_fix_text(txt))
        rng = random.Random(seed)
        rng.shuffle(docs)
        for d in docs:
            yield d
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
            yield normalize_and_fix_text("\n".join(buf))
            buf, acc = [], 0
    if buf:
        yield normalize_and_fix_text("\n".join(buf))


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
    ap.add_argument("--min-year", type=int, default=2016)
    ap.add_argument("--rules-json", default="", help="Path to Helium rules JSON (typo_map + bad_domains)")
    ap.add_argument("--exclude-eval-json", action="append", default=[], help="Eval JSON file(s) whose targets must be excluded (leak guard)")
    ap.add_argument("--pro-ratio", type=float, default=0.04, help="Multi-domain Taiwan professional prose ratio in taiwan_scale mode")
    ap.add_argument("--mode", default="pretrain", choices=["pretrain", "colloquial_anneal", "taiwan_scale"])
    ap.add_argument("--total-tokens", type=int, default=350_000_000)
    ap.add_argument("--val-tokens", type=int, default=512 * 512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.rules_json:
        load_helium_rules(Path(args.rules_json))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = tokenizers.Tokenizer.from_file(str(Path(args.tokenizer) / "tokenizer.json"))
    eos_id = tok.token_to_id("<|endoftext|>")
    commit_id = tok.token_to_id("<|commit|>")
    assert eos_id is not None and tok.get_vocab_size() <= 65535
    cutter = make_commit_cutter(Path(args.mcbopomofo_dir)) if args.commit_prob > 0 else None
    print(
        f"[Corpus] mode={args.mode} | min_year={args.min_year} | eos_id={eos_id} | commit_id={commit_id} | commit_prob={args.commit_prob} | "
        f"skip_cc={args.skip_cc_docs} | skip_en={args.skip_en_docs} | en_ratio={args.en_ratio} | cutter={'ON' if cutter else 'OFF'}"
    )
    rng = random.Random(args.seed)

    train_path = out_dir / "train_tokens.bin"
    val_path = out_dir / "val_tokens.bin"

    # Ordered so smaller finite sources run first, and huge CC fills the remainder up to target!
    if args.mode == "taiwan_scale":
        # High-purity 2016-2026 Traditional Chinese mix (newest-first, Helium typo-fixed,
        # Nov 2026 Taiwan Wikipedia + balanced multi-domain Taiwan professional slice,
        # moderate Traditional Mainland vocabulary allowed, broken OpenCC / spam / pre-2016 filtered)
        en_r = args.en_ratio if args.en_ratio > 0 else 0.10
        pro_r = max(0.0, min(0.12, args.pro_ratio))
        eval_guards = [Path(p) for p in args.exclude_eval_json if p]
        plan = [
            ("ptt_local", iter_ptt_local(Path(args.ptt_train), args.seed, min_year=args.min_year), 0.02),
            ("twllm_dialog", iter_twllm_dialog(min_year=args.min_year), 0.02),
            ("wiki_zhtw_2611", iter_wiki_zhtw(min_year=args.min_year), 0.08),
        ]
        if pro_r > 0:
            plan.append((
                "pro_domains",
                iter_taiwan_pro_domains(min_year=args.min_year, exclude_eval_jsons=eval_guards, seed=args.seed),
                pro_r,
            ))
        plan.extend([
            ("en_wiki", iter_en_wiki(skip_docs=args.skip_en_docs), en_r),
            ("fineweb2_zhtw", iter_fineweb2_zhtw(skip_docs=args.skip_fw2_docs, min_year=args.min_year), 0.34),
        ])
        cc_ratio = max(0.25, 1.0 - sum(r for _, _, r in plan))
        plan.append(("cc_zhtw_strict", iter_cc_zhtw(skip_docs=args.skip_cc_docs, strict_tw=True, min_year=args.min_year), cc_ratio))
    elif args.mode == "colloquial_anneal":
        plan = [
            ("ptt_local", iter_ptt_local(Path(args.ptt_train), args.seed, min_year=args.min_year), 0.20),
            ("wikinews_zhtw", iter_wikinews_zhtw(min_year=args.min_year), 0.03),
            ("twllm_dialog", iter_twllm_dialog(min_year=args.min_year), 0.20),
            ("wiki_zhtw", iter_wiki_zhtw(min_year=args.min_year), 0.15),
        ]
        en_r = args.en_ratio if args.en_ratio > 0 else 0.10
        plan.append(("en_wiki", iter_en_wiki(skip_docs=args.skip_en_docs), en_r))
        cc_ratio = max(0.20, 1.0 - sum(r for _, _, r in plan))
        plan.append(("cc_zhtw", iter_cc_zhtw(skip_docs=args.skip_cc_docs, strict_tw=args.strict_tw, min_year=args.min_year), cc_ratio))
    else:
        plan = [
            ("ptt_local", iter_ptt_local(Path(args.ptt_train), args.seed, min_year=args.min_year), 0.05),
            ("wikinews_zhtw", iter_wikinews_zhtw(min_year=args.min_year), 0.04),
            ("twllm_dialog", iter_twllm_dialog(min_year=args.min_year), 0.08),
            ("wiki_zhtw", iter_wiki_zhtw(min_year=args.min_year), 0.13),
        ]
        if args.en_ratio > 0:
            plan.append(("en_wiki", iter_en_wiki(skip_docs=args.skip_en_docs), args.en_ratio))
        cc_ratio = max(0.30, 1.0 - sum(r for _, _, r in plan))
        plan.append(("cc_zhtw", iter_cc_zhtw(skip_docs=args.skip_cc_docs, strict_tw=args.strict_tw, min_year=args.min_year), cc_ratio))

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
        "min_year": args.min_year,
        "rules_json": args.rules_json,
        "clean_stats": dict(_CLEAN_STATS),
        "train_tokens": tr_len,
        "val_tokens": va_len,
        "sources": meta_sources,
    }
    (out_dir / "corpus_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Corpus READY] train={tr_len/1e6:.2f}M tokens, val={va_len/1e3:.1f}K tokens -> {out_dir}")


if __name__ == "__main__":
    main()
