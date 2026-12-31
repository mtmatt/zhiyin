#!/usr/bin/env python3
"""Export the engine's read-only data to the formats that the native core
(rust/zhiyin-core) maps from disk.

--ngram: the character n-gram table (tools/modern_corpus.py chartable's
char3.pkl) as a `ZYNG0001` file, whose layout is described in
rust/zhiyin-core/src/char_ngram.rs. It holds char_ngram.pack's arrays, with
the characters sorted, and those after each history too, so that the core
can look them up in place.

Usage:
  python3 tools/export_core_data.py --ngram \\
      --in  data/corpora/ptt/char3.pkl \\
      --out data/corpora/ptt/char3.zyng
"""

from __future__ import annotations

import argparse
import os
import pickle
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "zhiyin"))

import char_ngram  # noqa: E402

NGRAM_MAGIC = b"ZYNG0001"
# magic; order, flags, n_chars, n_histories, n_nexts, reserved; backoff,
# unseen_count; total_chars, total_size
NGRAM_HEADER = struct.Struct("<8s6I2d2Q")
SECTION_ALIGN = 64


def _align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def ngram_sections(counts: dict[str, int]) -> list[np.ndarray]:
    """The arrays of a ZYNG0001 file, in the file's order, of the table
    `counts` (a dict from text to count)."""
    packed = char_ngram.pack(counts)
    by_char = np.argsort(packed["chars"])
    starts = packed["starts"]
    history_of_next = np.repeat(np.arange(len(packed["histories"])), np.diff(starts))
    by_next = np.lexsort((packed["nexts"], history_of_next))
    return [
        packed["chars"][by_char].astype("<u4"),
        packed["char_counts"][by_char].astype("<u4"),
        packed["histories"].astype("<i8"),
        starts.astype("<u4"),
        packed["nexts"][by_next].astype("<u4"),
        packed["next_counts"][by_next].astype("<u4"),
    ]


def export_ngram(in_path: Path, out_path: Path) -> dict[str, int]:
    """Convert the pickled table at `in_path` into a ZYNG0001 file. Returns
    what its header counts."""
    # Unpickling can run code: only for a table built on this machine from
    # the corpus in data/corpora/ptt, never for a downloaded one.
    with open(in_path, "rb") as f:
        counts = pickle.load(f)
    longest = max(map(len, counts), default=0)
    if longest > char_ngram.ORDER:
        raise ValueError(f"{in_path}: strings of {longest} characters, expected up to {char_ngram.ORDER}")

    sections = ngram_sections(counts)
    chars, char_counts, histories, _, nexts, _ = sections
    offsets = []
    end = NGRAM_HEADER.size
    for section in sections:
        offsets.append(_align_up(end, SECTION_ALIGN))
        end = offsets[-1] + section.nbytes
    info = {
        "n_chars": len(chars),
        "n_histories": len(histories),
        "n_nexts": len(nexts),
        "total_chars": int(char_counts.sum(dtype=np.uint64)),
        "total_size": end,
    }
    header = NGRAM_HEADER.pack(
        NGRAM_MAGIC,
        char_ngram.ORDER,
        0,  # flags
        info["n_chars"],
        info["n_histories"],
        info["n_nexts"],
        0,  # reserved
        char_ngram.BACKOFF,
        char_ngram.UNSEEN_COUNT,
        info["total_chars"],
        info["total_size"],
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    try:
        with open(tmp_path, "wb") as f:
            f.write(header)
            for offset, section in zip(offsets, sections):
                f.write(b"\0" * (offset - f.tell()))
                f.write(section.tobytes())
        # Replaced whole, never rewritten: a running engine may have the old
        # file mapped.
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Export the engine's data for the native core.")
    # Which export to run; the only one so far, so it is not looked at below.
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--ngram", action="store_true", help="the character n-gram: char3.pkl to char3.zyng")
    ap.add_argument("--in", dest="in_path", type=Path, required=True, help="input file")
    ap.add_argument("--out", dest="out_path", type=Path, help="output file (default: beside the input, .zyng)")
    args = ap.parse_args()
    out_path = args.out_path or args.in_path.with_suffix(".zyng")
    info = export_ngram(args.in_path, out_path)
    print(
        f"[export_core_data] Wrote {out_path} ({info['total_size'] / (1024 * 1024):.2f} MiB) | "
        f"chars={info['n_chars']} histories={info['n_histories']} nexts={info['n_nexts']} "
        f"total_chars={info['total_chars']}"
    )


if __name__ == "__main__":
    main()
