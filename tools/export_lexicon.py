#!/usr/bin/env python3
"""Export the merged base lexicon (McBopomofo's, the modern words and the
domain terminology) into one read-only file (`ZYLX0001`) that the native engine
maps instead of reading the text files: `Lexicon::from_mmap` in
rust/zhiyin-core/src/lexicon.rs.

What the words mean is asked of the engine itself (zhiyin/engine/lexicon.py);
this only lays it out. The layout is described in
rust/zhiyin-core/src/lexicon/zylx.rs, whose `encode` writes the same bytes
(rust/zhiyin-core/tests/lexicon_parity.rs compares them).

The file depends on the data and on tuning.MODERN_WEIGHT and DOMAIN_WEIGHT:
export it again when either changes. It is not to be committed.

Usage:
  .venv/bin/python tools/export_lexicon.py --out build/lexicon.zylex [--data DIR]
"""

import argparse
import collections
import math
import os
from pathlib import Path
import struct
import sys
import types

ROOT = Path(__file__).resolve().parent.parent

MAGIC = b"ZYLX0001"
VERSION = 2
HEADER_BYTES = 96
BLOCK_WORDS = 16
SYLLABLE_BYTES = 16
MAX_PIECE = 4
NEVER_ALONE = -1.0  # no character by itself is read as this syllable


def symbol_code(symbol):
    """A Zhuyin letter as 1..37."""
    return ord(symbol) - ord("ㄅ") + 1


def bucket_key(first):
    """FNV-1a over the codes of the first symbols."""
    key = 0xCBF29CE484222325
    for symbol in first:
        key = ((key ^ symbol_code(symbol)) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return key


def pack(kind, numbers):
    """The numbers little-endian: B, H, I, Q (unsigned, 1 to 8 bytes) or d."""
    numbers = list(numbers)
    return struct.pack(f"<{len(numbers)}{kind}", *numbers)


def encode(lexicon):
    """The bytes of the file for an engine Lexicon without packs and phrases."""
    occ, readings = lexicon.occ, lexicon.readings
    words = sorted(set(readings) | set(occ))  # by code point, which is also by UTF-8 bytes
    word_numbers = {word: n for n, word in enumerate(words)}
    syllables = sorted({syl for rs in readings.values() for r in rs for syl in r})
    syllable_numbers = {syl: n for n, syl in enumerate(syllables)}
    counts = sorted({float(occ.get(word, 0)) for word in words})
    count_numbers = {count: n for n, count in enumerate(counts)}
    count_width = 2 if len(counts) <= 1 << 16 else 4
    if len(words) > 1 << 24 or len(syllables) > 1 << 16:
        raise ValueError("the lexicon has too many words or syllables for the format")

    # The words' texts, readings and counts.
    blocks, lengths, refs, texts, text_bytes = [], [], [], [], 0
    for n, word in enumerate(words):
        if n % BLOCK_WORDS == 0:
            blocks += [text_bytes, len(refs)]
        text = word.encode("utf-8")
        word_refs = [syllable_numbers[syl] for r in readings.get(word, ()) for syl in r]
        if len(text) > 255 or len(word_refs) > 255:
            raise ValueError(f"{word} or its readings are too long")
        lengths += [len(text), len(word_refs)]
        refs += word_refs
        texts.append(text)
        text_bytes += len(text)
    padded_syllables = [syl.encode("utf-8").ljust(SYLLABLE_BYTES, b"\0") for syl in syllables]
    if any(len(syl) > SYLLABLE_BYTES for syl in padded_syllables):
        raise ValueError("a syllable is too long")

    # The words by their first symbols, as Lexicon._index_words found them.
    reading_numbers = {(word, r): n for word, rs in readings.items() for n, r in enumerate(rs)}
    buckets = {bucket_key(first): entries for first, entries in lexicon._index.items() if entries}
    if len(buckets) != sum(map(bool, lexicon._index.values())):
        raise ValueError("two sequences of first symbols have one key")
    bucket_keys = sorted(buckets)
    bucket_starts, entries = [0], []
    for key in bucket_keys:
        entries += [word_numbers[word] << 8 | reading_numbers[word, r] for word, r in buckets[key]]
        bucket_starts.append(len(entries))
    leads = [
        number
        for symbol in sorted(lexicon.leads)
        for char, count in lexicon.leads[symbol].items()
        for number in (symbol_code(symbol) << 24 | ord(char), count_numbers[count])
    ]

    # What Lexicon._judge_characters judges by.
    commonest = [NEVER_ALONE] * len(syllables)
    for word, rs in readings.items():
        if len(word) == 1:
            for (syl,) in rs:
                n = syllable_numbers[syl]
                commonest[n] = max(commonest[n], occ.get(word, 0), 0.0)
    use_chars, use_syllables, use_counts = [], [], []
    for char in sorted(lexicon.reading_use):
        use_chars += [ord(char), len(use_counts)]
        for syl, count in lexicon.reading_use[char].items():
            use_syllables.append(syllable_numbers[syl])
            use_counts.append(count)
    use_chars += [0, len(use_counts)]  # where the last character's end

    # Pre-baked base WholeSyllableIndex for zero-copy mmap DAG joins (version 2).
    if str(ROOT / "zhiyin") not in sys.path:
        sys.path.insert(0, str(ROOT / "zhiyin"))
    from char_ngram import toneless
    from engine import tuning
    from engine.lexicon import is_traditional

    standalone = {
        (ch, syl) for ch, syls in tuning.STANDALONE_READINGS.items() for syl in syls
    }
    dag_candidates = []
    for word, rs in readings.items():
        if len(word) > MAX_PIECE or not is_traditional(word):
            continue
        count = float(occ.get(word, 0))
        if len(word) > 1 and count <= 0.0:
            continue
        dag_candidates.append((count, word, rs))
    dag_candidates.sort(key=lambda item: -item[0])

    joinable = lexicon.joinable
    spellings = []
    for rank, (_, word, rs) in enumerate(dag_candidates):
        is_single = len(word) == 1
        for r in rs:
            if is_single and (word, r[0]) not in joinable and (word, r[0]) not in standalone:
                continue
            spellings.append((toneless("".join(r)), rank))
    spellings.sort()

    dag_keys_parts, dag_keys_ends, dag_keys_bytes = [], [], 0
    dag_words_parts, dag_words_ends, dag_words_bytes = [], [], 0
    dag_first_words = []
    dag_longest = 0
    last = None
    for key, rank in spellings:
        if last == (key, rank):
            continue
        if last is None or last[0] != key:
            if len(key) > dag_longest:
                dag_longest = len(key)
            key_bytes = key.encode("utf-8")
            dag_keys_parts.append(key_bytes)
            dag_keys_bytes += len(key_bytes)
            dag_keys_ends.append(dag_keys_bytes)
            dag_first_words.append(len(dag_words_ends))
        word_bytes = dag_candidates[rank][1].encode("utf-8")
        dag_words_parts.append(word_bytes)
        dag_words_bytes += len(word_bytes)
        dag_words_ends.append(dag_words_bytes)
        last = (key, rank)
    dag_first_words.append(len(dag_words_ends))

    dag_meta = struct.pack(
        "<ddII",
        float(tuning.LM_CHAR_SHARE),
        float(tuning.LM_READING_SHARE),
        dag_longest,
        MAX_PIECE,
    )

    sections = [
        pack("d", counts),
        pack("Q", bucket_keys),
        pack("d", commonest),
        pack("d", use_counts),
        pack("I", blocks),
        pack("I", bucket_starts),
        pack("I", entries),
        pack("I", (word_numbers[word] for word in readings)),
        pack("I", use_chars),
        pack("I", leads),
        b"".join(padded_syllables),
        pack("B", lengths),
        pack("H" if count_width == 2 else "I", (count_numbers[float(occ.get(word, 0))] for word in words)),
        pack("H", refs),
        pack("H", use_syllables),
        b"".join(texts),
        dag_meta,
        pack("I", dag_keys_ends),
        pack("I", dag_words_ends),
        pack("I", dag_first_words),
        b"".join(dag_keys_parts),
        b"".join(dag_words_parts),
    ]
    body = b"".join(section.ljust(-(-len(section) // 8) * 8, b"\0") for section in sections)
    header = MAGIC + pack("I", [
        VERSION, count_width, len(words), len(readings), len(counts), text_bytes, len(refs), len(syllables),
        len(bucket_keys), len(entries), len(use_chars) // 2 - 1, len(use_counts), len(leads) // 2,
        lexicon._base_max_chars,
    ])
    total = math.fsum(count for count in occ.values() if count > 0)
    header += pack("d", [total]) + pack("Q", [HEADER_BYTES + len(body)])
    header += pack("I", [len(dag_keys_ends), len(dag_words_ends), dag_keys_bytes, dag_words_bytes])
    return header.ljust(HEADER_BYTES, b"\0") + body


def export_lexicon(lexicon, out_path):
    """Write the engine Lexicon to `out_path`; returns the size in bytes."""
    data = encode(lexicon)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Moved into place: an engine may have the old file mapped.
    aside = out_path.with_name(out_path.name + ".tmp")
    aside.write_bytes(data)
    os.replace(aside, out_path)
    return len(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="the .zylex file to write")
    ap.add_argument("--data", help="the folder holding mcbopomofo/ and corpora/ (default: the engine's, ZHIYIN_DATA)")
    args = ap.parse_args()
    if args.data:
        os.environ["ZHIYIN_DATA"] = os.path.abspath(args.data)  # read when the engine is imported
    sys.path.insert(0, str(ROOT / "zhiyin"))
    from engine.lexicon import Lexicon

    nobody = types.SimpleNamespace(uni=collections.Counter())  # no learned phrases
    size = export_lexicon(Lexicon(nobody), args.out)
    print(f"{args.out}: {size / (1 << 20):.2f} MiB")


if __name__ == "__main__":
    main()
