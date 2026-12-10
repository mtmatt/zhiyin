#!/usr/bin/env python3
"""Prepare Taiwanese Traditional Chinese training data for Qwen3-0.6B LoRA fine-tuning on Colab.

Samples clean, natural Taiwanese paragraphs from:
  - PTT train.txt (colloquial / forum Taiwanese, sampled from the 95% training split)
  - FineWeb-2 Taiwan train.txt (modern Taiwanese blogs / articles, ODC-By)
  - Wikipedia zh-tw shard 0 (lead paragraphs of notable Taiwanese / public-figure articles, CC BY-SA 4.0)
  - Optional (--with-personal): personal messages (off by default)

Outputs a compact tar.gz (default: build/zhiyin-lora-data.tar.gz) containing:
  - train.jsonl  ({"text": "...", "source": "ptt"|"fw2"|"wiki"|"personal"})
  - val.jsonl    (held-out validation paragraphs for perplexity tracking)
  - meta.json    (counts, char stats, seed)

Usage:
  .venv/bin/python colab/prepare_lora_data.py
  .venv/bin/python colab/prepare_lora_data.py --samples 40000 --out build/zhiyin-lora-data.tar.gz
"""

import argparse
import collections
import hashlib
import json
import os
import random
import re
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PTT_TRAIN = os.path.join(ROOT, "data", "corpora", "ptt", "train.txt")
FW2_TRAIN = os.path.join(ROOT, "data", "corpora", "exp_fw2_150m", "train.txt")
WIKI_CACHE_GLOB = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--yuhuanstudio--wikipedia-zh-tw/snapshots/*/train-00000-of-00007.parquet"
)
DEFAULT_OUT = os.path.join(ROOT, "build", "zhiyin-lora-data.tar.gz")

CJK = re.compile(r"[\u4e00-\u9fff]")
CJK_TITLE = re.compile(r"^[\u4e00-\u9fff]{2,4}$")
WIKI_CN = re.compile(r"數據|程序|網絡|軟件|硬件|信息|視頻")
WIKI_PERSON_OR_TW = re.compile(
    r"臺灣|台灣|中華民國|臺北|台北|高雄|臺中|台中|新竹|臺南|台南|"
    r"政治人物|歌手|演員|企業家|作家|導演|運動員|球員|主持人|創辦人|執行長|總統|藝人|YouTuber|金曲獎|金馬獎"
)
SIMP_ONLY = set("这们为个时来会说对还经国学体实机发动与关过现问无从当进种开让没点给后见")
TRAD_ONLY = set("這們為個時來會說對還經國學體實機發動與關過現問無從當進種開讓沒點給後見")
# Boilerplate / noisy lines often seen in web scrapes or forum templates
NOISE = re.compile(
    r"跳到主文|部落格全站分類|延伸閱讀|加入最愛|回首頁|版權所有|轉載請註明|發信站|批踢踢實業坊|"
    r"來自:|編輯:|推 |噓 |包養|娛樂城|百家樂|運彩"
)


def is_clean_tw(text, min_chars=40, max_chars=480):
    if not (min_chars <= len(text) <= max_chars):
        return False
    cjk_cnt = len(CJK.findall(text))
    if cjk_cnt < min_chars * 0.65:
        return False
    if NOISE.search(text):
        return False
    t_cnt = sum(1 for ch in text if ch in TRAD_ONLY)
    s_cnt = sum(1 for ch in text if ch in SIMP_ONLY)
    if s_cnt > 0 and s_cnt * 20 > max(t_cnt, 1):
        return False
    return True


def reservoir_sample_train_txt(path, target_n, rng, source_name):
    """Reservoir-sample clean paragraphs from a tab-separated clauses train.txt."""
    if not os.path.exists(path):
        print(f"Warning: {path} not found, skipping {source_name}")
        return []
    reservoir = []
    seen_hashes = set()
    eligible = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            clauses = [c.strip() for c in line.rstrip("\n").split("\t") if c.strip()]
            if len(clauses) < 3:
                continue
            # Join clauses with a space (matches natural Taiwanese spacing in informal writing
            # while avoiding inventing punctuation) and cap at ~450 chars.
            chunks = []
            cur = []
            cur_len = 0
            for c in clauses:
                if cur_len + len(c) + 1 > 420 and cur:
                    chunks.append(" ".join(cur))
                    cur = [c]
                    cur_len = len(c)
                else:
                    cur.append(c)
                    cur_len += len(c) + 1
            if cur:
                chunks.append(" ".join(cur))

            # Take at most 2 chunks per document so one long doc doesn't dominate
            for text in chunks[:2]:
                if not is_clean_tw(text):
                    continue
                h = hashlib.blake2b(text[:80].encode("utf-8"), digest_size=8).digest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                eligible += 1
                item = {"text": text, "source": source_name}
                if len(reservoir) < target_n:
                    reservoir.append(item)
                else:
                    j = rng.randrange(eligible)
                    if j < target_n:
                        reservoir[j] = item
    print(f"  {source_name}: sampled {len(reservoir)} from {eligible} clean chunks")
    return reservoir


def load_personal_chunks(min_chars=25, max_chars=400):
    """Optional: reconstruct short natural utterances from personal messages.jsonl."""
    path = os.path.join(ROOT, "data", "personal", "messages.jsonl")
    if not os.path.exists(path):
        return []
    out = []
    seen = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            text = (d.get("text") or "").strip()
            if min_chars <= len(text) <= max_chars and len(CJK.findall(text)) >= min_chars * 0.5:
                if text not in seen:
                    seen.add(text)
                    out.append({"text": text, "source": "personal"})
    print(f"  personal: loaded {len(out)} messages")
    return out


def sample_wiki_leads(target_n, rng):
    """Sample natural lead paragraphs of notable Taiwanese / public-figure Wikipedia articles."""
    import glob
    paths = sorted(glob.glob(WIKI_CACHE_GLOB))
    if not paths or target_n <= 0:
        if target_n > 0:
            print("Warning: cached wikipedia-zh-tw parquet not found, skipping wiki")
        return []
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(paths[-1])
    tw_priority = []
    general = []
    for batch in pf.iter_batches(batch_size=8192, columns=["title", "text"]):
        for title, text in zip(batch.column("title").to_pylist(), batch.column("text").to_pylist()):
            if not title or not text or len(text) < 1200:
                continue
            t = title.strip()
            if not CJK_TITLE.match(t) or WIKI_CN.search(t):
                continue
            paras = [p.strip() for p in text.split("\n\n") if p.strip()]
            lead = paras[1] if len(paras) >= 2 and paras[0] == t else paras[0]
            if not is_clean_tw(lead, min_chars=45, max_chars=450):
                continue
            if WIKI_PERSON_OR_TW.search(lead[:220]):
                tw_priority.append((len(text), lead))
            elif len(text) >= 3000:
                general.append((len(text), lead))

    # Prefer notable (longer) Taiwanese / public-figure entries first, then top general entries
    tw_priority.sort(key=lambda x: -x[0])
    general.sort(key=lambda x: -x[0])
    selected = [lead for _, lead in tw_priority[:target_n]]
    if len(selected) < target_n:
        need = target_n - len(selected)
        pool = general[: need * 2]
        rng.shuffle(pool)
        selected.extend(lead for _, lead in pool[:need])
    print(f"  wiki: sampled {len(selected)} leads ({min(len(tw_priority), target_n)} TW/people + {max(0, len(selected) - len(tw_priority))} notable)")
    return [{"text": s, "source": "wiki"} for s in selected]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--samples", type=int, default=40000, help="total train samples (default 40000)")
    ap.add_argument("--val", type=int, default=2000, help="validation samples (default 2000)")
    ap.add_argument("--ptt-ratio", type=float, default=0.55, help="fraction from PTT (default 0.55)")
    ap.add_argument("--wiki-ratio", type=float, default=0.10, help="fraction from Wikipedia people/TW leads (default 0.10)")
    ap.add_argument("--with-personal", action="store_true", help="include data/personal/messages.jsonl (private!)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    total_needed = args.samples + args.val
    has_fw2 = os.path.exists(FW2_TRAIN)
    wiki_items = sample_wiki_leads(int(total_needed * args.wiki_ratio), rng)
    rem = total_needed - len(wiki_items)
    if has_fw2:
        non_wiki_ratio = max(1e-6, 1.0 - args.wiki_ratio)
        ptt_frac = min(1.0, max(0.0, args.ptt_ratio / non_wiki_ratio))
        ptt_n = int(rem * ptt_frac)
    else:
        ptt_n = rem
    fw2_n = rem - ptt_n

    print(f"Preparing {args.samples} train + {args.val} val samples (seed={args.seed})...", flush=True)
    items = list(wiki_items)
    if ptt_n > 0:
        items.extend(reservoir_sample_train_txt(PTT_TRAIN, ptt_n, rng, "ptt"))
    if fw2_n > 0:
        items.extend(reservoir_sample_train_txt(FW2_TRAIN, fw2_n, rng, "fw2"))
    if args.with_personal:
        items.extend(load_personal_chunks())

    rng.shuffle(items)
    val_items = items[: args.val]
    train_items = items[args.val :]

    stage_dir = os.path.join(ROOT, "build", "lora_data_stage")
    os.makedirs(stage_dir, exist_ok=True)
    train_path = os.path.join(stage_dir, "train.jsonl")
    val_path = os.path.join(stage_dir, "val.jsonl")
    meta_path = os.path.join(stage_dir, "meta.json")

    for path, rows in ((train_path, train_items), (val_path, val_items)):
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "seed": args.seed,
        "train_count": len(train_items),
        "val_count": len(val_items),
        "train_chars": sum(len(r["text"]) for r in train_items),
        "val_chars": sum(len(r["text"]) for r in val_items),
        "train_sources": dict(collections.Counter(r["source"] for r in train_items)),
        "val_sources": dict(collections.Counter(r["source"] for r in val_items)),
        "with_personal": args.with_personal,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with tarfile.open(args.out, "w:gz") as tar:
        tar.add(train_path, arcname="train.jsonl")
        tar.add(val_path, arcname="val.jsonl")
        tar.add(meta_path, arcname="meta.json")

    size_mb = os.path.getsize(args.out) / 1e6
    print(f"\nWrote {args.out} ({size_mb:.1f} MB)")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
