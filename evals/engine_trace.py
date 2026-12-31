#!/usr/bin/env python3
"""Record everything the engine answers over a fixed script of typing, and
compare two recordings: for changes that must not change a single ranking
(moving code, caching, another backend of the same model).

The script (seeded) types words of UD Chinese GSD sentences key by key in
several styles (whole syllables, first symbols, mixed, with tones, with two
keys swapped, English words, random symbols), in contexts with and without
text after the cursor, and does what the daemon and the user do between
keys: precomputing, commits, picks, punctuation, English, undo, deletions in
the app, copied text, another machine's counts arriving. After each step it
records the whole ranking, every candidate's cost, the LM's exact scores of
the first candidates, and the engine's context and learned counts.

  .venv/bin/python evals/engine_trace.py record before.jsonl
  (change the engine)
  .venv/bin/python evals/engine_trace.py record after.jsonl
  .venv/bin/python evals/engine_trace.py compare before.jsonl after.jsonl

Record both on the same machine: the LM's scores differ in their last bits
between GPUs. Scores that differ alone are no difference; compare prints them
where the first candidates differ, to tell a tie broken by rounding from
anything else. --override sets constants of engine/tuning.py and Engine's keyword
arguments, as in evals/typing_eval.py.

--rust records the Rust engine (evals/rust_engine.py) over the same script, to
compare with Python's. Without an LM every step must agree; with one, both
must use the same GGUF file:

  .venv/bin/python evals/engine_trace.py record python.jsonl --override '{"engine": {"use_lm": false}}'
  .venv/bin/python evals/engine_trace.py record rust.jsonl --rust --override '{"engine": {"use_lm": false}}'
  export ZHIYIN_LM_BACKEND=llama ZHIYIN_GGUF=MODEL.gguf
  .venv/bin/python evals/engine_trace.py record python.jsonl
  .venv/bin/python evals/engine_trace.py record rust.jsonl --rust

A core without the debug_learn request (see rust_engine.py) cannot take another
machine's counts: leave that out of both recordings with --no-merged-counts.
"""

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "zhiyin"), HERE]
import context_eval as ce  # noqa: E402
import engine as eg  # noqa: E402
import rust_engine  # noqa: E402
from typing_eval import PAGE, parse_overrides  # noqa: E402

GSD = os.path.join(eg.DATA, "ud_gsd", "zh_gsd-ud-dev.conllu")
SHOWN = 12  # candidates written out per step, for reading a difference; the rest as a hash
ENGLISH = {"rust": "Rust", "dma": "DMA", "md": "md"}  # the engine's English terms: not the user's own
# What a step ranked from: where these agree, a difference is of that step's
# own making, and not carried over from one before. Counts are never reset:
# after a step that left them different, all later ones count as carried over.
RANKED_FROM = ("op", "keys", "context", "prev", "after", "history", "counts")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def keys_of(engine, word, style, rng):
    """`word` as typed in `style`, or None if the lexicon has no reading."""
    readings = engine.readings.get(word)
    if not readings:
        return None
    keys = []
    for i, syl in enumerate(rng.choice(readings)):
        plain = [s for s in syl if s not in eg.TONE_SYMBOLS]
        whole = {
            "full": True, "toned": True, "first": False, "butlast": i < len(word) - 1,
        }.get(style, rng.random() < 0.5)
        if not whole:
            keys.append(plain[0])
        elif style == "toned" or (style == "mixed toned" and rng.random() < 0.5):
            keys += list(syl)
        else:
            keys += plain
    if style == "swapped" and len(keys) > 1:
        i = rng.randrange(len(keys) - 1)
        keys[i], keys[i + 1] = keys[i + 1], keys[i]
    return keys


STYLES = ("full", "first", "butlast", "mixed", "toned", "mixed toned", "swapped")


def make_engine(args):
    """The engine to record, without the user's counts or terms."""
    if args.rust:
        return rust_engine.engine_from_arguments(args, args.override, english=ENGLISH)
    engine = eg.Engine(eg.PersonalModel(os.devnull + ".none"), **args.override.get("engine", {}))
    engine.english = ENGLISH
    return engine


def exact_lm_scores(engine, words):
    """{word: log P(word | context)} for those of `words` that the latest
    ranking has an exact score of."""
    if isinstance(engine, rust_engine.RustEngine):
        scores = engine.last_lm_scores()
    else:
        scores = engine.scores.exact if engine.scores else {}
    return {word: float(scores[word]) for word in words if word in scores}


def record(args):
    for name, value in args.override.get("const", {}).items():
        setattr(eg.tuning, name, value)
    engine = make_engine(args)
    rng = random.Random(args.seed)
    sentences = ["".join(form for form, _ in s) for s in ce.read_conllu(GSD)]
    sentences = [s for s in sentences if len(s) >= 12]
    words = sorted(w for w in engine.readings if len(w) <= 4 and eg.is_traditional(w))
    toneless = sorted({s for s in eg.KEY_OF if s not in eg.TONE_SYMBOLS})
    out = open(args.file, "w", encoding="utf-8")
    latencies = []

    def write(op, **fields):
        out.write(json.dumps({
            "op": op, **fields, "context": digest(engine.context), "prev": engine.prev, "after": engine.after,
            "history": len(engine.history), "counts": digest(engine.personal.own.to_json()),
        }, ensure_ascii=False) + "\n")

    def type_keys(keys):
        """Rank each longer prefix of `keys`, precomputing between them as
        the daemon does (or not, when the next key comes at once)."""
        ranked = []
        for n in range(1, len(keys) + 1):
            ranked, timing = engine.rank(keys[:n])
            latencies.append(timing["total"])
            lm_scores = exact_lm_scores(engine, ranked[:SHOWN])
            # As floats, and in no order: neither survives the Rust engine's
            # JSON, and an order that matters shows in the ranking.
            costs = {word: float(cost) for word, cost in engine.candidates(keys[:n]).items()}
            write("rank", keys="".join(keys[:n]), scored=timing["scored"], top=ranked[:SHOWN],
                  ranking=digest(ranked), costs=digest(costs),
                  pieces=digest({w: list(p) for w, p in engine.pieces.items()}), lm_scores=lm_scores)
            if rng.random() < 0.7:
                if n == 1:
                    engine.precompute_for_symbol(keys[0])
                else:
                    engine.precompute_for_candidates(ranked[:16])
        return ranked

    for _ in range(args.cases):
        sentence = rng.choice(sentences)
        cut = rng.randrange(len(sentence) - 6)
        after = rng.choice([None, "", sentence[cut + 4:cut + 14]])
        before = rng.choice(["", sentence[:cut], sentence[:cut] + " Rust ", "".join(rng.sample(sentences, 6))[-300:]])
        engine.observe_context(before)
        write("set_context", back=engine.set_context(before, after=after, deleted=0))
        if rng.random() < 0.2:
            engine.boost_text(rng.choice(sentences))
        run = "".join(re.findall("[\u4e00-\u9fff]+", sentence[cut:]))
        targets = [rng.choice(words), rng.choice(words)] + [run[:2], run[2:5], run[5:9]]
        for target in rng.sample(targets, 3):
            style = rng.choice(STYLES)
            pieces = [target] if target in engine.readings else list(target)
            typed = [keys_of(engine, piece, style, rng) for piece in pieces]
            keys = [k for piece in typed if piece for k in piece]
            kind = rng.random()
            if kind < 0.06:
                keys = [eg.DACHEN[c] for c in rng.choice(["rust", "dma", "md", "python", "kernel", "git"])]
            elif kind < 0.12:
                keys = rng.choices(toneless, k=rng.randint(1, 7))
            if not keys:
                continue
            if rng.random() < 0.5:
                engine.precompute_after_context()
            ranked = type_keys(keys[:14])
            action = rng.random()
            if ranked and action < 0.75:
                word = target if target in ranked else ranked[min(rng.randrange(6), len(ranked) - 1)]
                engine.commit(word, symbols="".join(keys) if ranked[0] != word else None)
                write("commit", word=word)
            elif action < 0.85:
                engine.commit_text(rng.choice("，。？"))
                write("commit_text")
            elif action < 0.9:
                engine.commit_english(rng.choice(["Rust", "use the MLX backend", "kernel"]))
                write("commit_english")
            chance = rng.random()
            if chance < 0.12:
                write("undo", back=engine.undo())
            elif chance < 0.24 and engine.history and engine.context:
                gone = len(engine.history[-1].text)
                write("deleted", back=engine.set_context(engine.context[:-gone], after=after, deleted=1))
            elif chance < 0.3:
                merged = rng.choice(words) + rng.choice(words)  # drawn even when unused: the script stays the same
                if args.merged_counts:
                    engine.personal.learn(merged, None)  # as another machine's
                    engine.counts_changed()
                    write("counts_changed")
    out.close()
    q = statistics.quantiles(latencies, n=20)
    print(f"{len(latencies)} keys, median {statistics.median(latencies):.1f} ms, p95 {q[-1]:.1f} ms -> {args.file}")


def lm_deltas(before, after):
    """{word: score after - before} for the words both steps have scores of."""
    x, y = before.get("lm_scores", {}), after.get("lm_scores", {})
    return {word: y[word] - x[word] for word in x if word in y}


def print_moved_scores(before, after):
    """The LM's scores of the candidates shown at another place, or in one
    recording only."""
    x, y = before.get("top", []), after.get("top", [])
    moved = [word for word in dict.fromkeys(x + y)
             if word not in x or word not in y or x.index(word) != y.index(word)]
    deltas = lm_deltas(before, after)
    for word in moved:
        if word in deltas:
            print(f"  LM {word}: {before['lm_scores'][word]:.6f} -> {after['lm_scores'][word]:.6f} "
                  f"({deltas[word]:+.1e})")
        else:
            print(f"  LM {word}: no exact score in both")


def print_difference(number, before, after):
    print(f"step {number}: {before['op']} {before.get('keys', '')}")
    for field in sorted((set(before) | set(after)) - {"lm_scores"}):
        if before.get(field) != after.get(field):
            print(f"  {field}: {before.get(field)}\n  {' ' * len(field)}  {after.get(field)}")
    print_moved_scores(before, after)


def steps_differ(before, after):
    """Whether two steps differ in more than the LM's scores."""
    return any(before.get(field) != after.get(field) for field in (set(before) | set(after)) - {"lm_scores"})


def print_first_pages(steps):
    """How many rankings show another first page, and how many of those were
    ranked from the same state (RANKED_FROM): the others may only follow from
    an earlier difference."""
    ranks = [(x, y) for x, y in steps if x["op"] == "rank" == y["op"]]
    pages = [(x, y) for x, y in ranks if x["top"][:PAGE] != y["top"][:PAGE]]
    own = [(x, y) for x, y in pages if all(x.get(field) == y.get(field) for field in RANKED_FROM)]
    if ranks:
        print(f"first page (top {PAGE}) differs in {len(pages)} of {len(ranks)} rankings "
              f"({len(pages) / len(ranks):.3%}), {len(own)} of them from the same context and counts")
    deltas = [abs(delta) for x, y in ranks if x["keys"] == y["keys"] and x["context"] == y["context"]
              for delta in lm_deltas(x, y).values()]
    if deltas:
        print(f"LM scores in both: {len(deltas)}, differing by at most {max(deltas):.1e}")


def compare(args):
    with open(args.before, encoding="utf-8") as a, open(args.after, encoding="utf-8") as b:
        before, after = list(map(json.loads, a)), list(map(json.loads, b))
    if len(before) != len(after):
        print(f"{len(before)} steps against {len(after)}")
    steps = list(zip(before, after))
    differ = [i for i, (x, y) in enumerate(steps) if steps_differ(x, y)]
    for i in differ[: args.show]:
        print_difference(i + 1, *steps[i])
    print(f"{len(before)} steps, {len(differ)} differ")
    print_first_pages(steps)
    return 1 if differ or len(before) != len(after) else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("file")
    rec.add_argument("--cases", type=int, default=150)
    rec.add_argument("--seed", type=int, default=0)
    rec.add_argument("--override", type=parse_overrides, default={}, metavar="JSON",
                     help='e.g. {"const": {"LM_BEAM_ABBREVIATED": 16}, "engine": {"exact_top": null}}')
    rec.add_argument("--no-merged-counts", dest="merged_counts", action="store_false",
                     help="leave out another machine's counts arriving")
    rust_engine.add_arguments(rec, "record the Rust engine instead of Python's")
    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("before")
    cmp_.add_argument("after")
    cmp_.add_argument("--show", type=int, default=5, help="differences to print")
    args = ap.parse_args()
    if args.command == "record":
        rust_engine.check_arguments(ap, args)
    sys.exit(record(args) if args.command == "record" else compare(args))


if __name__ == "__main__":
    main()
