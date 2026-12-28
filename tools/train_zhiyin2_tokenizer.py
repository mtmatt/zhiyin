#!/usr/bin/env python3
"""Train and benchmark the unified Zhiyin-2 32K Taiwan-first Byte-Level BPE tokenizer.

Designed for the Zhiyin-2 model family (Tone-30M, Motif-0.1B, future Phrase-2B):
  - Vocab size: 32,768 (100% compatible with Zhiyin-1 special token IDs:
      32765 = <|key|>, 32766 = <|endoftext|>, 32767 = <|commit|>)
  - Maximizes single-token coverage of Taiwan Traditional Chinese 2-4 char words
    to shrink prefix-tree node counts and boost PLE 2-gram/3-gram hit rates.
  - Preserves ASCII/English/CLI word boundaries and 100% lossless UTF-8 round-trip.
  - Zero personal data: uses only public PTT train.txt + public McBopomofo/PTT lexicons
    (+ optional public --extra-text files).

Usage:
  .venv/bin/python tools/train_zhiyin2_tokenizer.py \
      --out data/models/zhiyin-2-tokenizer
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import tokenizers
from tokenizers import Regex, decoders, models, pre_tokenizers, processors, trainers

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "zhiyin"))
import collision_stats as cs  # noqa: E402

VOCAB_SIZE = 32768
SPECIAL_TOKENS = ["<|key|>", "<|endoftext|>", "<|commit|>"]  # -> IDs 32765, 32766, 32767

# Qwen2/GPT-4 style split regex, tuned so CJK runs stay together for multi-char
# Taiwan word merges while digits stay single-character and English keeps leading spaces.
PRETOKENIZE_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+"
    r"|[^\r\n\p{L}\p{N}]?[A-Za-z]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# All 41 Dachen Zhuyin symbols guaranteed in initial alphabet
ZHUYIN_ALPHABET = list("ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙㄧㄨㄩㄚㄛㄜㄝㄞㄟㄠㄡㄢㄣㄤㄥㄦˊˇˋ˙ˉ")


def iter_training_corpus(
    ptt_train: Path,
    occ_files: list[Path],
    extra_texts: list[Path],
    max_ptt_lines: int = 800_000,
):
    """Yield public Taiwan Traditional Chinese text chunks for BPE training."""
    # 1. Public PTT training clauses (pre-segmented into words/phrases via
    # whitespace + lexicon segmenter so BPE trains in ~5s and never wastes
    # vocab slots on 8-char random sentence fragments)
    if ptt_train.is_file():
        import lm as _lm
        readings = cs.load_readings(
            str(ROOT / "data" / "mcbopomofo" / "BPMFMappings.txt"),
            str(ROOT / "data" / "mcbopomofo" / "BPMFBase.txt"),
        )
        occ_all = cs.load_occ(str(ROOT / "data" / "mcbopomofo" / "phrase.occ"))
        seg = _lm.make_segmenter(readings, occ_all)
        cjk_re = __import__("re").compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")

        n = 0
        with ptt_train.open(encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if len(s) >= 2:
                    # Insert spaces between segmented CJK words so BPE learns clean 1-4 char Taiwan words
                    yield cjk_re.sub(lambda m: " ".join(seg(m.group(0))), s)
                    n += 1
                    if n >= max_ptt_lines:
                        break
        print(f"[Tokenizer] Streamed & segmented {n:,} lines from {ptt_train}")

    # 2. Public Taiwan lexicon phrases (log-weighted so high-freq Taiwan 2-4 char words merge cleanly)
    lex_chunks = 0
    for occ_path in occ_files:
        if not occ_path.is_file():
            continue
        occ = cs.load_occ(str(occ_path))
        buf = []
        for word, cnt in occ.items():
            if not word or cnt <= 0:
                continue
            # Keep Traditional Big5/Taiwan characters and common ASCII
            try:
                word.encode("cp950")
            except UnicodeEncodeError:
                continue
            reps = max(1, min(12, int(round(math.log1p(cnt)))))
            for _ in range(reps):
                buf.append(word)
            if len(buf) >= 256:
                yield " ".join(buf)
                buf.clear()
                lex_chunks += 1
        if buf:
            yield " ".join(buf)
            lex_chunks += 1
    print(f"[Tokenizer] Streamed {lex_chunks:,} weighted lexicon chunks")

    # 3. Optional extra public text files
    for p in extra_texts:
        if not p.is_file():
            continue
        cnt = 0
        with p.open(encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    yield s
                    cnt += 1
        print(f"[Tokenizer] Streamed {cnt:,} lines from {p}")

    # 4. Ensure Zhuyin symbols and basic CLI/punctuation appear
    yield "".join(ZHUYIN_ALPHABET)
    yield "git status commit push pull diff log checkout branch merge rebase uv pip python cargo rustc"


def train_tokenizer(args) -> Path:
    t0 = time.time()
    tok = tokenizers.Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(PRETOKENIZE_PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)

    # Train 32,768 - len(SPECIAL_TOKENS) base tokens first, then append special tokens
    # at exact fixed IDs 32765, 32766, 32767.
    base_vocab = VOCAB_SIZE - len(SPECIAL_TOKENS)
    initial_alphabet = pre_tokenizers.ByteLevel.alphabet()
    trainer = trainers.BpeTrainer(
        vocab_size=base_vocab,
        min_frequency=args.min_freq,
        initial_alphabet=initial_alphabet,
        special_tokens=[],
        max_token_length=12,  # 12 UTF-8 bytes = up to 4 CJK chars per token
        show_progress=False,
    )

    occ_files = [
        ROOT / "data" / "mcbopomofo" / "phrase.occ",
        ROOT / "data" / "corpora" / "ptt" / "counts.occ",
    ]
    extra_texts = [Path(p) for p in args.extra_text]
    tok.train_from_iterator(
        iter_training_corpus(
            ROOT / "data" / "corpora" / "ptt" / "train.txt",
            occ_files,
            extra_texts,
            max_ptt_lines=args.max_ptt_lines,
        ),
        trainer=trainer,
    )

    # Append special tokens at exact IDs 32765, 32766, 32767
    added = [tokenizers.AddedToken(s, special=True, single_word=False, lstrip=False, rstrip=False, normalized=False) for s in SPECIAL_TOKENS]
    tok.add_special_tokens(added)

    assert tok.get_vocab_size() == VOCAB_SIZE, f"Expected {VOCAB_SIZE}, got {tok.get_vocab_size()}"
    assert tok.token_to_id("<|key|>") == 32765
    assert tok.token_to_id("<|endoftext|>") == 32766
    assert tok.token_to_id("<|commit|>") == 32767

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_dir / "tokenizer.json"))

    # Write HuggingFace / transformers / mlx_lm compatible tokenizer_config.json
    tok_cfg = {
        "add_bos_token": False,
        "add_prefix_space": False,
        "added_tokens_decoder": {
            str(tok.token_to_id(s)): {
                "content": s,
                "lstrip": False,
                "normalized": False,
                "rstrip": False,
                "single_word": False,
                "special": True,
            }
            for s in SPECIAL_TOKENS
        },
        "additional_special_tokens": ["<|key|>", "<|commit|>"],
        "bos_token": None,
        "clean_up_tokenization_spaces": False,
        "eos_token": "<|endoftext|>",
        "errors": "replace",
        "model_max_length": 32768,
        "pad_token": "<|endoftext|>",
        "split_special_tokens": False,
        "tokenizer_class": "Qwen2Tokenizer",
        "unk_token": None,
    }
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(tok_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[Tokenizer] Saved Zhiyin-2 32K tokenizer to {out_dir} in {time.time() - t0:.1f}s")
    return out_dir


def benchmark_vs_v1(v2_dir: Path, v1_dir: Path, pools_path: Path):
    t1 = tokenizers.Tokenizer.from_file(str(v1_dir / "tokenizer.json"))
    t2 = tokenizers.Tokenizer.from_file(str(v2_dir / "tokenizer.json"))

    rows = []
    with pools_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    def eval_tok(tok, name):
        cand_toks = 0
        cand_n = 0
        ctx_toks = 0
        ctx_chars = 0
        single_by_len = {2: [0, 0], 3: [0, 0], 4: [0, 0]}
        rt_errors = 0
        for r in rows:
            ctx = r.get("context", "") or ""
            if ctx:
                ids = tok.encode(ctx, add_special_tokens=False).ids
                ctx_toks += len(ids)
                ctx_chars += len(ctx)
                if tok.decode(ids, skip_special_tokens=False) != ctx:
                    rt_errors += 1
            for item in r.get("pool") or []:
                w = item[0] if isinstance(item, list) else item["word"]
                ids = tok.encode(w, add_special_tokens=False).ids
                cand_toks += len(ids)
                cand_n += 1
                lw = len(w)
                if lw in single_by_len:
                    single_by_len[lw][1] += 1
                    if len(ids) == 1:
                        single_by_len[lw][0] += 1
        s2 = 100.0 * single_by_len[2][0] / max(1, single_by_len[2][1])
        s3 = 100.0 * single_by_len[3][0] / max(1, single_by_len[3][1])
        s4 = 100.0 * single_by_len[4][0] / max(1, single_by_len[4][1])
        print(
            f"{name:18s} | cand_toks/word={cand_toks/cand_n:.3f} | "
            f"ctx_toks/char={ctx_toks/ctx_chars:.3f} | "
            f"1-tok(2c/3c/4c)={s2:5.1f}% / {s3:5.1f}% / {s4:5.1f}% | "
            f"roundtrip_err={rt_errors}"
        )

    print(f"\n=== Tokenizer Benchmark on pools_public.jsonl ({len(rows)} queries) ===")
    eval_tok(t1, "Zhiyin-1 (32K)")
    eval_tok(t2, "Zhiyin-2 (32K)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "models" / "zhiyin-2-tokenizer"))
    ap.add_argument("--v1-dir", default=str(ROOT / "data" / "models" / "zhiyin-1-motif-0.1b-mlx-8bit"))
    ap.add_argument("--pools", default=str(ROOT / "results" / "ranking-design" / "colab_qwen4" / "pools_public.jsonl"))
    ap.add_argument("--min-freq", type=int, default=3)
    ap.add_argument("--max-ptt-lines", type=int, default=800_000)
    ap.add_argument("--extra-text", nargs="*", default=[])
    args = ap.parse_args()

    out_dir = train_tokenizer(args)
    if Path(args.v1_dir, "tokenizer.json").is_file() and Path(args.pools).is_file():
        benchmark_vs_v1(out_dir, Path(args.v1_dir), Path(args.pools))


if __name__ == "__main__":
    main()
