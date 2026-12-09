"""Modern written Chinese for the lexicon: PTT posts (data/corpora/ptt).

  prepare   Split the posts into clauses (runs between punctuation/spaces),
            dropping headers and URLs; a fixed 5% of posts (by a hash of the
            text) is held out as the test set. Writes
            data/corpora/ptt/train.txt, one post per line, clauses separated
            by tabs, and data/corpora/ptt/test.jsonl, one held-out post per
            line as {"year", "title", "body"}: its text with URLs removed,
            otherwise as written (the dataset has spaces for line breaks), so
            evals/typing_eval.py can type a clause after the real text before it.
            Posts are held out, not text: reposts, templates and quotes put
            one passage on both sides. evals/typing_eval.py leaves a clause out
            of its cases when train.txt has it between the same two
            clauses, or next to the same clause on one side NEIGHBOUR_MIN
            times or more (a template's fields, lists, boards' logs).

  ngrams    Count every 1..5-character string of the training clauses, in
            SHARDS shards (strings seen once in a shard are dropped).
            Writes data/corpora/ptt/ngrams.pkl.

  discover  New words: 2-4 character strings not in the lexicon, frequent,
            cohesive (each split is far likelier together than apart) and
            free at both ends (varied neighbours). Writes
            data/corpora/ptt/new_words.tsv (word, count, cohesion, entropy).

  build     Readings for the new words (the first reading of each lexicon
            word they contain, e.g. 行動支付 = 行動 + 支付; else each
            character's commonest reading in the lexicon) and the count of
            every lexicon or new word in the training clauses, segmented by
            maximum probability. Writes data/corpora/ptt/{lexicon.txt,
            counts.occ}: what engine.load_lexicon merges with McBopomofo's.

  chartable The character n-gram table the engine fuses with the LM: every
            string of ngrams.pkl of up to char_ngram.ORDER characters seen
            at least CHAR_MIN_COUNT times, and every character. Writes
            char_ngram.TABLE_NAME in data/corpora/ptt (a pickled dict,
            string -> count).

Usage: .venv/bin/python tools/modern_corpus.py prepare|ngrams|discover|build|chartable
           [--processes N]

ngrams and build run their shards in up to N processes at once (default:
default_processes(), from the machine's memory); N does not change what they
write. tools/fetch_data.sh runs the five steps, skipping those whose
outputs are newer than their inputs.
"""

import argparse
import collections
import hashlib
import json
import math
import multiprocessing
import os
import pickle
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the checkout
sys.path.insert(0, os.path.join(ROOT, "zhiyin"))
import char_ngram  # noqa: E402
import collision_stats as cs  # noqa: E402
from lm import make_segmenter  # noqa: E402

PTT = os.path.join(ROOT, "data", "corpora", "ptt")

URL = re.compile(r"(?:https?://|www\.)\S+")
# What counts as Chinese here (CJK Unified Ideographs and Extension A): one
# class for the clauses, the n-grams and the segmented words, so that they
# agree on which characters they hold.
CJK_CLASS = "\u3400-\u4dbf\u4e00-\u9fff"
# A clause ends at punctuation, whitespace or anything not CJK/ASCII letter
# or digit; a clause is kept if it has a CJK character.
SPLIT = re.compile(f"[^{CJK_CLASS}A-Za-z0-9]+")
CLAUSE = re.compile(f"[{CJK_CLASS}A-Za-z0-9]+")  # SPLIT's complement: the clauses, where they are
CJK = re.compile(f"[{CJK_CLASS}]")
# The runs of a clause that ngrams counts and build segments: ASCII words are
# not typed in Zhuyin.
CJK_RUN = re.compile(f"[{CJK_CLASS}]+")
YEAR = re.compile(r"時間: \w{3} \w{3} +\d{1,2} [\d:]{8} (\d{4})")
# What PTT adds to a title, not its author: Re:/Fw: and the [category] picked
# from a menu when posting.
TITLE_MARKS = re.compile(r"^(Re|Fw): *|\[[^\]]*\]")


def posts(path):
    """The text of each post in the JSON array, streamed (the file is ~0.85 GB)."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith('"text":'):
                yield json.loads(line[len('"text":'):].strip())


def title_and_body(text):
    """A post's title (None if it has no 標題: header) and its body (the
    text after 內文:, with a leading space)."""
    head, _, body = text.partition("內文:")
    title = re.search(r"標題: (.*)", head)
    return (title.group(1) if title else None), body


def clauses(title, body):
    """The clauses of a post that have a CJK character, title first."""
    parts = ([TITLE_MARKS.sub("", title)] if title is not None else []) + [body]
    out = []
    for part in parts:
        for c in SPLIT.split(URL.sub(" ", part)):
            if CJK.search(c):
                out.append(c)
    return out


def prepare():
    n = {"train": 0, "test": 0}
    train_path = os.path.join(PTT, "train.txt")
    test_path = os.path.join(PTT, "test.jsonl")
    # Written aside and moved into place at the end, so an interrupted run
    # leaves the previous files whole (ngrams.pkl and the rest come from them).
    with open(train_path + ".tmp", "w", encoding="utf-8") as tr, \
            open(test_path + ".tmp", "w", encoding="utf-8") as te:
        for text in posts(os.path.join(PTT, "ppt_pretrain.json")):
            title, body = title_and_body(text)
            post_clauses = clauses(title, body)
            if not post_clauses:
                continue
            held = hashlib.sha1(text.encode()).digest()[0] < 13  # ~5%
            if held:
                m = YEAR.search(text)
                te.write(json.dumps({
                    "year": int(m.group(1)) if m else 0,
                    "title": URL.sub("", title or "").strip(),
                    "body": URL.sub("", body).strip(),
                }, ensure_ascii=False) + "\n")
            else:
                tr.write("\t".join(post_clauses) + "\n")
            n["test" if held else "train"] += 1
    os.replace(train_path + ".tmp", train_path)
    os.replace(test_path + ".tmp", test_path)
    print(n)


MAX_N = 5  # n-grams up to this length: words up to MAX_N - 1 get both neighbours
# ngrams and build split train.txt into SHARDS shards, every SHARDS-th post.
# The number is part of what ngrams.pkl holds (a string seen once in a shard
# is dropped), so changing it changes the output; how many shards run at
# once does not.
SHARDS = 8
# Peak memory of one ngrams process: its shard's counts of every 1..5-gram
# (about 25 million strings) just before the ones seen once are dropped.
# build's processes need far less.
SHARD_PROCESS_GB = 3.5


def default_processes():
    """Shards run at once by default: as many as half the machine's memory
    holds at SHARD_PROCESS_GB each (1 on 8 GB, 2 on 16 GB, 3 on 24 GB),
    leaving the rest to the system and to merging the shards' counts."""
    memory_gb = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
    return max(1, min(SHARDS, int(memory_gb / 2 / SHARD_PROCESS_GB)))


def _over_shards(work, processes, start_method):
    """The sum of `work`'s Counter over the SHARDS shards of train.txt, at
    most `processes` shards at a time. The Counters are merged in shard
    order, so the sum is the same, insertion order included, whatever
    `processes` is."""
    print(f"{processes} of {SHARDS} shards at a time", flush=True)
    path = os.path.join(PTT, "train.txt")
    total = collections.Counter()
    with multiprocessing.get_context(start_method).Pool(processes) as pool:
        for part in pool.imap(work, [(path, shard, SHARDS) for shard in range(SHARDS)]):
            total.update(part)
    return total


def _count_shard(args):
    path, shard, shards = args
    counts = collections.Counter()
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            if line_no % shards != shard:
                continue
            for c in line.rstrip("\n").split("\t"):
                for run in CJK_RUN.findall(c):
                    counts.update(run[start:start + n] for n in range(1, MAX_N + 1)
                                  for start in range(len(run) - n + 1))
    return collections.Counter({k: v for k, v in counts.items() if v > 1})


def ngrams(processes):
    total = _over_shards(_count_shard, processes, "spawn")
    path = os.path.join(PTT, "ngrams.pkl")
    # Written aside and moved into place at the end, like every step's
    # output: fetch_data.sh takes an output newer than its inputs as done.
    with open(path + ".tmp", "wb") as f:
        pickle.dump(dict(total), f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(path + ".tmp", path)
    print(len(total), "n-grams;", sum(v for k, v in total.items() if len(k) == 1), "characters")


def _entropy(counts, total):
    """Entropy of a word's neighbours; occurrences at a clause end count as
    distinct neighbours (an end is as free as it gets)."""
    seen = sum(counts)
    h = -sum(c / total * math.log(c / total) for c in counts)
    ends = total - seen
    if ends > 0:
        h += ends / total * math.log(total)
    return h


# Two characters: common characters pair up by chance often, so cohesion is
# low even for real words (貼文 2.2, 沒差 1.9); they must be frequent instead.
MIN_COUNT = {2: 300, 3: 100, 4: 100}
MIN_COHESION = {2: 1.5, 3: 4.0, 4: 4.0}
# Particles and function words: a two-character string starting or ending in
# one is mostly a piece of a longer phrase (了一, 樣的, 得更).
FUNCTION_CHARS = set("的了著得地之而與及和一是在也就都又再才但若")


def discover(min_entropy=1.5):
    known, _ = _lexicon()
    with open(os.path.join(PTT, "ngrams.pkl"), "rb") as f:
        g = pickle.load(f)
    n_chars = sum(v for k, v in g.items() if len(k) == 1)
    cand = {w: c for w, c in g.items() if 2 <= len(w) < MAX_N and c >= MIN_COUNT[len(w)] and w not in known}
    left, right = collections.defaultdict(list), collections.defaultdict(list)
    for w, c in g.items():
        if len(w) >= 3:
            if w[1:] in cand:
                left[w[1:]].append(c)
            if w[:-1] in cand:
                right[w[:-1]].append(c)
    out = []
    for w, c in cand.items():
        p = c / n_chars
        coh = min(math.log(p / ((g.get(w[:i], 0) or 1) / n_chars * (g.get(w[i:], 0) or 1) / n_chars))
                  for i in range(1, len(w)))
        if len(w) == 2 and (w[0] in FUNCTION_CHARS or w[1] in FUNCTION_CHARS):
            continue
        if coh < MIN_COHESION[len(w)]:
            continue
        ent = min(_entropy(left[w], c), _entropy(right[w], c))
        if ent < min_entropy:
            continue
        out.append((w, c, coh, ent))
    out.sort(key=lambda x: -x[1])
    path = os.path.join(PTT, "new_words.tsv")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        for w, c, coh, ent in out:
            f.write(f"{w}\t{c}\t{coh:.2f}\t{ent:.2f}\n")
    os.replace(path + ".tmp", path)  # as in ngrams
    print(len(out), "new words")


def _lexicon():
    """McBopomofo's lexicon: word -> readings, and word -> count."""
    lex = os.path.join(ROOT, "data", "mcbopomofo")
    readings = cs.load_readings(os.path.join(lex, "BPMFMappings.txt"), os.path.join(lex, "BPMFBase.txt"))
    occ = cs.load_occ(os.path.join(lex, "phrase.occ"))
    return readings, occ


def new_word_readings(words, readings, occ, segment):
    """word -> [reading]: its lexicon words' first readings (行動支付: 行動 +
    支付), and for a character on its own the reading most frequent among
    the lexicon's entries holding it, single characters included, each
    entry weighted by its count plus one. A word with a character the
    lexicon cannot read is left out."""
    weight = collections.defaultdict(collections.Counter)
    for w, rs in readings.items():
        for r in rs:
            for ch, syl in zip(w, r):
                weight[ch][syl] += occ.get(w, 0) + 1
    out = {}
    for w in words:
        reading = []
        for piece in segment(w):
            if len(piece) > 1 and piece in readings:
                reading += readings[piece][0]
            else:
                for ch in piece:
                    if not weight[ch]:
                        break
                    reading.append(weight[ch].most_common(1)[0][0])
        if len(reading) == len(w):
            out[w] = [tuple(reading)]
    return out


# The longest word build's segmenter tries; the few longer McBopomofo
# phrases are never counted as one word.
MAX_WORD_CHARS = 8
# word -> log weight for the segmenter: set by build before its workers fork.
_SEG_WORDS = None


def _segment_shard(args):
    path, shard, shards = args
    counts = collections.Counter()
    words = _SEG_WORDS
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            if line_no % shards != shard:
                continue
            for c in line.rstrip("\n").split("\t"):
                for run in CJK_RUN.findall(c):
                    n = len(run)
                    best = [0.0] + [-1e18] * n
                    back = [0] * (n + 1)
                    for j in range(1, n + 1):
                        for k in range(max(0, j - MAX_WORD_CHARS), j):
                            lp = words.get(run[k:j])
                            if lp is None and j - k == 1:
                                lp = -25.0  # unknown character
                            if lp is not None and best[k] + lp > best[j]:
                                best[j], back[j] = best[k] + lp, k
                    j = n
                    while j > 0:
                        counts[run[back[j]:j]] += 1
                        j = back[j]
    return counts


def _check_loads_back(path, new_readings):
    """Exit, leaving the old lexicon.txt in place, unless the lexicon written
    to `path` loads back as `new_readings` through
    collision_stats.load_readings, which engine.load_lexicon reads it with:
    that leaves out a line it cannot parse without a word, so the words
    would be missing from the engine and nothing would say so."""
    loaded = cs.load_readings(path, None)
    lost = [w for w, rs in new_readings.items() if loaded.get(w) != rs]
    if lost:
        os.remove(path)
        sys.exit(f"{len(lost)} of {len(new_readings)} new words do not load back from lexicon.txt "
                 f"as written (the first: {lost[0]} {' '.join(new_readings[lost[0]][0])}); "
                 "lexicon.txt and counts.occ are left as they were")


def build(processes):
    global _SEG_WORDS
    readings, occ = _lexicon()
    with open(os.path.join(PTT, "new_words.tsv"), encoding="utf-8") as f:
        new = [line.split("\t")[0] for line in f]
    new_readings = new_word_readings(new, readings, occ, make_segmenter(readings, occ))
    with open(os.path.join(PTT, "ngrams.pkl"), "rb") as f:
        g = pickle.load(f)
    # Segmentation weights: the n-gram count of each lexicon or new word
    # (overcounts a word inside a longer one, but only ranks segmentations).
    vocab = set(readings) | set(new_readings)
    total = sum(v for k, v in g.items() if len(k) == 1)
    _SEG_WORDS = {w: math.log((g.get(w, 0) + 0.5) / total) for w in vocab if all(map(CJK.match, w))}
    del g  # the whole n-gram table: freed before segmenting, which needs only _SEG_WORDS
    counts = _over_shards(_segment_shard, processes, "fork")  # forked: the workers share _SEG_WORDS
    lexicon_path = os.path.join(PTT, "lexicon.txt")
    counts_path = os.path.join(PTT, "counts.occ")
    with open(lexicon_path + ".tmp", "w", encoding="utf-8") as f:
        for w, rs in new_readings.items():
            for r in rs:
                f.write(w + " " + " ".join(r) + "\n")
    _check_loads_back(lexicon_path + ".tmp", new_readings)
    with open(counts_path + ".tmp", "w", encoding="utf-8") as f:
        for w, c in counts.most_common():
            if w in vocab:
                f.write(f"{w} {c}\n")
    # Written aside and moved into place at the end: every engine start reads
    # both (engine.load_lexicon), and a cut-off counts.occ would load without
    # an error, its commonest words scaled up by what is missing. counts.occ
    # goes last, as the engine merges only when it is there.
    os.replace(lexicon_path + ".tmp", lexicon_path)
    os.replace(counts_path + ".tmp", counts_path)
    print(len(new_readings), "new words with readings;", len(counts), "words counted")


# The character n-gram table: strings up to char_ngram.ORDER characters seen
# at least CHAR_MIN_COUNT times (the setting the engine's n-gram fusion was
# tuned with; ~15 MB against ngrams.pkl's ~245 MB), and every character, so
# that any text gets a probability.
CHAR_MIN_COUNT = 20


def chartable():
    with open(os.path.join(PTT, "ngrams.pkl"), "rb") as f:
        g = pickle.load(f)
    table = {s: c for s, c in g.items()
             if len(s) == 1 or (len(s) <= char_ngram.ORDER and c >= CHAR_MIN_COUNT)}
    path = os.path.join(PTT, char_ngram.TABLE_NAME)  # engine.NGRAM
    with open(path + ".tmp", "wb") as f:
        pickle.dump(table, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(path + ".tmp", path)  # the engine may be reading the old one
    print(len(table), "strings;", sum(len(s) == 1 for s in table), "characters")


def main():
    steps = {"prepare": prepare, "ngrams": ngrams, "discover": discover, "build": build,
             "chartable": chartable}
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=steps)
    ap.add_argument("--processes", type=int,
                    help="shards that ngrams and build run at once (default: default_processes())")
    args = ap.parse_args()
    if args.processes is not None and args.processes < 1:
        ap.error("--processes must be at least 1")
    if args.step in ("ngrams", "build"):
        steps[args.step](args.processes or default_processes())
    else:
        steps[args.step]()


if __name__ == "__main__":
    main()
