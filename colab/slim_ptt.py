#!/usr/bin/env python3
"""The PTT case sources typing_eval reads, cut down for the Colab bundle.

typing_eval draws the ptt set's cases from test.jsonl and leaves out the
clauses that train.txt holds beside their neighbours (windows_in_train): a
590 MB file read only for that. This writes, into DST:

  test.jsonl  the posts from typing_eval.PTT_FROM_YEAR on (ptt_candidates
              skips the older ones), each line as it was;
  train.txt   only the posts that hold a clause asked about, with or
              without --edit, and in them every clause that is neither one
              asked about nor a neighbour of one blanked to "" (no clause
              is empty, so a blank matches nothing, and a post's clauses
              keep their positions).

windows_in_train counts only posts that hold a clause asked about, and in
them only the clauses next to it, so it gives the same answer on either
file. That is checked rather than assumed: ptt_candidates, with and without
--edit, must return the same list from DST as from SRC, or this exits with
an error and the bundle is not made.

Usage: .venv/bin/python colab/slim_ptt.py SRC_DIR DST_DIR
(SRC_DIR: data/corpora/ptt)
"""

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "zhiyin"))
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, os.path.join(HERE, "evals"))
import modern_corpus as mc  # noqa: E402
import typing_eval as te  # noqa: E402


def asked_windows(lexicon, src):
    """Every window (before, clause, after) that ptt_candidates asks
    windows_in_train about, with and without --edit, reading SRC; and the
    candidates themselves, {edit: list}."""
    asked = set()
    found = {}
    real = te.windows_in_train

    def recording(windows):
        asked.update(windows)
        return real(windows)

    te.windows_in_train = recording
    try:
        mc.PTT = src
        for edit in (False, True):
            found[edit] = te.ptt_candidates(lexicon, edit)
    finally:
        te.windows_in_train = real
    return asked, found


def write_test(src, dst):
    kept = total = 0
    with open(os.path.join(src, "test.jsonl"), encoding="utf-8") as f, \
            open(os.path.join(dst, "test.jsonl"), "w", encoding="utf-8") as out:
        for line in f:
            total += 1
            if json.loads(line)["year"] >= te.PTT_FROM_YEAR:
                out.write(line)
                kept += 1
    return kept, total


def write_train(src, dst, windows):
    clauses = {clause for _, clause, _ in windows}
    named = clauses | {c for before, _, after in windows for c in (before, after) if c is not None}
    kept = total = 0
    with open(os.path.join(src, "train.txt"), encoding="utf-8") as f, \
            open(os.path.join(dst, "train.txt"), "w", encoding="utf-8") as out:
        for line in f:
            total += 1
            post = line.rstrip("\n").split("\t")
            if not any(clause in clauses for clause in post):
                continue
            out.write("\t".join(c if c in named else "" for c in post) + "\n")
            kept += 1
    return kept, total


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__.split("Usage: ")[1])
    src, dst = map(os.path.abspath, sys.argv[1:])
    if src == dst:
        sys.exit("SRC_DIR and DST_DIR must differ")
    os.makedirs(dst, exist_ok=True)
    started = time.monotonic()
    lexicon = te.Lexicon()
    windows, before = asked_windows(lexicon, src)
    kept, total = write_test(src, dst)
    print(f"   test.jsonl: {kept} of {total} posts (from {te.PTT_FROM_YEAR} on)", flush=True)
    kept, total = write_train(src, dst, windows)
    print(f"   train.txt: {kept} of {total} posts, for {len(windows)} windows", flush=True)
    mc.PTT = dst
    for edit in (False, True):
        if te.ptt_candidates(lexicon, edit) != before[edit]:
            sys.exit(f"the cut-down files give other ptt candidates (edit={edit}): not bundling them")
    print(f"   checked: the same ptt candidates with and without --edit ({time.monotonic() - started:.0f} s)",
          flush=True)


if __name__ == "__main__":
    main()
