"""How the Python engine ranks, for ranking_parity.rs to compare.

Usage: ranking_trace.py NGRAM TRACE

Writes the character n-gram to NGRAM with tools/export_core_data.py, and to
TRACE, as JSON, rankings of made-up inputs under several settings: what each was
given (its candidates, and the joins its rescues asked for) and what came out.
All of the engine is the real one but the LM: FakeLM's answers are cheap,
arbitrary and the same in Rust. Floats are the hexadecimal digits of their bits.
The data is ZHIYIN_DATA's; every choice is seeded. ZHIYIN_RANKING_INPUTS is how
many inputs each setting gets.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import random
import re
import struct
import sys
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "zhiyin"), str(ROOT / "tools")]

import engine as eg  # noqa: E402
from engine import fuzzy, joining, mixed, paths, ranking, reorder, tuning  # noqa: E402
from engine.zhuyin import INITIALS  # noqa: E402
import export_core_data  # noqa: E402

if not hasattr(mixed, "_ALNUM_WITH_ALPHA_RE"):  # lost in 819d42f, which some inputs trip over; main has it again
    mixed._ALNUM_WITH_ALPHA_RE = re.compile(r"^(?=.*[a-zA-Z])(?=.*\d)[a-zA-Z0-9]+$")

INPUTS = int(os.environ.get("ZHIYIN_RANKING_INPUTS", "8"))
PROCESSES = 4
MASK = 0xFFFFFFFF
VOCAB = 1024
COMMIT = 1


def bits(number):
    return struct.pack(">d", number).hex()


def fold(seed, values):
    for value in values:
        seed = ((seed * 1000003) ^ value) & MASK
    return seed


class FakeLM:
    """What the engine uses of lm.ContextLM. Its tokens are characters, pairs of
    them, or halves of one; its log-probabilities, hashes of what precedes."""

    tail_healing = False
    _pending_space = False
    _space_logz = 0.0
    _tokens = np.arange(VOCAB, dtype=np.uint64)

    def __init__(self, commit_token_id=COMMIT):
        self.commit_token_id = commit_token_id
        self._prefix_lp = {}
        self.reset("")

    def reset(self, text):
        self.seed = 7
        self.feed(text)

    def feed(self, text):
        self.seed = fold(self.seed, map(ord, text))
        self._last_lp_np = self._after(())

    def _after(self, prefix):
        seed = np.uint64(fold(self.seed, prefix))
        hashed = ((self._tokens * np.uint64(2654435761) ^ seed) * np.uint64(2246822519)) & np.uint64(MASK)
        steps = (hashed >> np.uint64(20)) % np.uint64(64)
        return (-(steps * steps).astype(np.float32) / np.float32(320) - np.float32(0.0625)).astype(np.float32)

    def encode(self, text):
        codes = list(map(ord, text))
        ids, i = [], 0
        while i < len(codes):
            code = codes[i]
            pair = code * 31 + codes[i + 1] if i + 1 < len(codes) else None
            if pair is not None and pair % 5 == 0:
                ids.append(2 + pair % (VOCAB - 2))
                i += 2
                continue
            if code % 11 == 0:
                ids.append(2 + code // 3 % (VOCAB - 2))
            ids.append(2 + code % (VOCAB - 2))
            i += 1
        return ids

    encode_cand = encode

    def has_tree_kernel(self):
        return True

    def tail_heal_active(self):
        return False

    def clear_prefix_cache(self):
        self._prefix_lp.clear()

    def _eval_prefixes(self, prefixes):
        for prefix in prefixes:
            for end in range(1, len(prefix) + 1):
                if prefix[:end] not in self._prefix_lp:
                    self._prefix_lp[prefix[:end]] = self._after(prefix[:end])

    def first_token(self, phrases):
        ids = [self.encode(phrase) for phrase in phrases]
        return [float(self._last_lp_np[i[0]]) for i in ids], [len(i) for i in ids]

    def partial_score(self, phrase, commit_weight=0.0):
        ids = self.encode(phrase)
        score, exact = float(self._last_lp_np[ids[0]]), True
        for end in range(1, len(ids)):
            after = self._prefix_lp.get(tuple(ids[:end]))
            if after is None:
                exact = False
            else:
                score += float(after[ids[end]])
        if commit_weight and self.commit_token_id is not None:
            after = self._prefix_lp.get(tuple(ids))
            if after is None:
                exact = False
            else:
                score += commit_weight * float(after[self.commit_token_id])
        return score, exact

    def score_cached(self, phrases):
        return [self.partial_score(phrase)[0] for phrase in phrases]

    def score_tree(self, phrases, commit_weight=0.0):
        ends = 1 if commit_weight and self.commit_token_id is not None else 0
        for phrase in phrases:
            ids = tuple(self.encode(phrase))
            self._eval_prefixes([ids[:end] for end in range(1, len(ids) + ends)])
        return [self.partial_score(phrase, commit_weight)[0] for phrase in phrases]


# ---------------------------------------------------------------- inputs

STYLES = ("tones", "tones", "full", "full", "first", "but_last", "mixed", "part", "swapped", "mistyped", "late_tone")


def keys_for(rng, reading):
    """The symbols someone may type for the syllables of `reading`."""
    style = rng.choice(STYLES)
    plain = [syllable[:-1] for syllable in reading]
    typed = {
        "first": [syllable[0] for syllable in plain],
        "but_last": plain[:-1] + [plain[-1][0]],
        "mixed": [rng.choice((syllable, syllable[0])) for syllable in plain],
        "part": [rng.choice((syllable, syllable[0] + syllable[-1])) if len(syllable) > 1 else syllable for syllable in plain],
        "tones": reading,
        "swapped": rng.choice((reading, plain)),
        "late_tone": [rng.choice((full, short)) for full, short in zip(reading, plain)],
    }.get(style, plain)
    symbols = list("".join(typed))
    if style == "swapped" and len(symbols) > 1:
        at = rng.randrange(len(symbols) - 1)
        symbols[at], symbols[at + 1] = symbols[at + 1], symbols[at]
    if style == "mistyped":
        at = rng.randrange(len(symbols))
        if symbols[at] in INITIALS:
            symbols[at] = rng.choice(sorted(fuzzy.NEIGHBORS[symbols[at]]) or [symbols[at]])
    return symbols


class Inputs:
    """Made-up inputs, of words drawn by how common they are."""

    def __init__(self, lexicon):
        self.lexicon = lexicon
        words = [w for w in lexicon.readings if ranking.is_traditional(w) and lexicon.occ.get(w, 0) >= 20]
        self.words = sorted(words)
        self.weights = [lexicon.occ[w] ** 0.5 for w in self.words]
        self.syllables = sorted(
            r[0] for w in words if len(w) == 1 for r in lexicon.readings[w] if lexicon.reading_in_use(w, r[0])
        )

    def draw(self, rng):
        """(context, after, previous word, symbols)"""
        words = rng.choices(self.words, self.weights, k=rng.choice((1, 1, 2, 3, 4, 5)))
        text = "".join(words)
        kind = rng.random()
        if kind < 0.3:
            symbols = list(rng.choice(self.syllables))
        elif kind < 0.36:
            symbols = mixed.raw_keys_to_zhuyin(rng.choice(("arm", "git status", "test", "docker", "--cask", "md")))
        else:
            symbols = keys_for(rng, [s for w in words for s in self.lexicon.readings_by_use(w)[0]])
        before = "".join(rng.choices(self.words, self.weights, k=2))
        context = rng.choice(("", "", "「", "   ", before, before, before + "，", "用 Python ", text + "。" + before, "跟她說妳" + before))
        if kind < 0.2:  # where the characters are put in their everyday order
            context = rng.choice(("", "「"))
        after = "".join(rng.choices(self.words, self.weights, k=2)) if rng.random() < 0.2 else ""
        prev = rng.choice((None, rng.choice(words)))
        return context, after, prev, symbols


# ---------------------------------------------------------------- settings

def learn(rng, engine, inputs):
    """Give the user a past: words used before, picked and blocked."""
    personal = engine.personal
    for context, after, prev, symbols in inputs:
        engine.set_context(context, after)
        ranked, _ = engine.rank(symbols)
        for word in rng.sample(ranked[:30], min(len(ranked), rng.choice((0, 1, 3)))):
            for _ in range(rng.choice((1, 1, 5))):
                personal.learn(word, prev)
                engine.session.recent.add(word)
        if len(ranked) > 3 and rng.random() < 0.5:
            for _ in range(rng.choice((1, 4))):
                personal.learn_pick("".join(symbols), rng.choice(ranked[1:20]))
        if len(ranked) > 6 and rng.random() < 0.2:
            personal.block(rng.choice(ranked[:6]))
    engine.counts_changed()


def add_names(engine, inputs, rng):
    """Words the user added: some known, some that are no words."""
    for _ in range(12):
        words = rng.choices(inputs.words, inputs.weights, k=2)
        reading = [s for w in words for s in engine.lexicon.readings_by_use(w)[0]]
        engine.personal.add_custom("".join(words), [tuple(reading)])
    engine.counts_changed()


SETTINGS = [
    {"name": "default"},
    {"name": "past", "past": True},
    {"name": "classic", "past": True, "tuning": {"V03_RANKING": False}},
    {"name": "names", "past": True, "names": True, "packs": ["acg", "medical", "taiwan_local"]},
    {"name": "commit in every score", "past": True, "tuning": {"COMMIT_TOP": 0}},
    {"name": "no commit token", "commit": False, "tuning": {"PRONOUN_PREFER_DEFAULT": False, "FULL_CHAR_BONUS": 0.0}},
    {"name": "all exact", "exact_top": None, "prefix_budget": None},
    {"name": "no cap", "prefix_budget": None, "past": True},
    {"name": "tight", "past": True, "exact_top": 5, "prefix_budget": 2, "top_k": 12,
     "tuning": {"CONTEXT_ENGLISH_BOOST": False, "SINGLE_CHAR_POLISH": False}},
    {"name": "no n-gram", "past": True, "names": True, "ngram": False},
    {"name": "no lm", "past": True, "names": True, "lm": False},
    {"name": "no rescue", "swaps": False, "fuzzy": False, "tuning": {"HOMOPHONE_POLISH": False}},
]


def _texts_and_qualities(joined):
    return [[text, quality] for text, _, quality in joined]


class Recorder:
    """The rankings of one engine."""

    def __init__(self, engine):
        self.engine = engine
        self.rankings = []
        self.given = None
        self.by_frequency = self.by_lm = None  # set while the rescues may ask for joins
        candidates = engine.candidates
        engine.candidates = lambda *args, **kwargs: self._record_candidates(candidates(*args, **kwargs))
        if engine.joiner is not None:
            join = engine.joiner.join
            engine.joiner.join = lambda jobs: self._record_joins(jobs, join(jobs))

    def _record_candidates(self, costs):
        engine = self.engine
        # The native engine's are whole: the one half there is, -0.5, comes with -1.
        scale = 2 if any(cost % 1 for cost in costs.values()) else 1
        self.given = {
            "costs": [(word, int(cost * scale if cost < 0 else cost)) for word, cost in costs.items()],
            "pieces": {word: list(pieces) for word, pieces in engine.pieces.items()},
            "abbreviated": engine._last_abbreviated,
            "copy_scores": {word: bits(score) for word, score in engine._last_copy_scores.items()},
            "evaluated": [list(prefix) for prefix in engine.lm._prefix_lp] if engine.lm else [],
        }
        self.by_frequency, self.by_lm = [], []
        return costs

    def _record_joins(self, jobs, joined):
        if self.by_lm is not None:
            (job,), (texts,) = jobs, joined  # the rescues ask for one at a time
            self.by_lm.append([job.groups, job.beam, job.keep, job.whole, _texts_and_qualities(texts)])
        return joined

    def join_by_frequency(self, lexicon, groups):
        """joining.join_by_frequency, for the rescues to use instead."""
        joined = joining.join_by_frequency(lexicon, groups)
        if self.by_frequency is not None:
            self.by_frequency.append([list(groups), _texts_and_qualities(joined)])
        return joined

    def rank(self, symbols, is_new_context):
        engine = self.engine
        ranked, timing = engine.rank(symbols)
        scores = engine.scores
        self.rankings.append({
            "context": engine.context, "after": engine.after, "prev": engine.prev, "symbols": "".join(symbols),
            "is_new_context": is_new_context, "seed": engine.lm.seed if engine.lm else 0,
            **self.given, "by_frequency": self.by_frequency, "by_lm": self.by_lm,
            "ranked": ranked, "scored": timing["scored"],
            "exact": {word: bits(score) for word, score in scores.exact.items()} if scores else {},
        })
        self.by_frequency = self.by_lm = None


def record_rankings(engine, inputs, rng):
    recorder = Recorder(engine)
    with (
        mock.patch.object(fuzzy, "join_by_frequency", recorder.join_by_frequency),
        mock.patch.object(reorder, "join_by_frequency", recorder.join_by_frequency),
    ):
        for context, after, prev, symbols in inputs:
            engine.forget_scores()
            engine.set_context(context, after)
            engine.prev = prev
            # As typed, key by key: the scores of one key are there for the next.
            is_new_context = True
            for end in range(max(1, len(symbols) - rng.choice((0, 0, 2))), len(symbols) + 1):
                recorder.rank(symbols[:end], is_new_context)
                is_new_context = False
    return recorder.rankings


def record(setting, parts, seed):
    """What ranking_parity.rs calls a Setting."""
    rng = random.Random(f"{setting['name']} {seed}")
    options = {name: setting[name] for name in ("exact_top", "prefix_budget", "top_k", "swaps", "fuzzy") if name in setting}
    engine = eg.Engine(eg.PersonalModel(os.devnull + ".none"), use_lm=False, packs=setting.get("packs", ()), **options)
    if setting.get("lm", True):
        engine.attach_lm(FakeLM(COMMIT if setting.get("commit", True) else None))
        if setting.get("ngram", True):
            engine.attach_ngram(parts)

    source = Inputs(engine.lexicon)
    inputs = [source.draw(rng) for _ in range(INPUTS)]
    if setting.get("names"):
        add_names(engine, source, rng)
        names = list(engine.personal.words.custom.values())
        for _ in range(INPUTS // 4):
            inputs.append(("", "", None, keys_for(rng, list(rng.choice(names).readings[0]))))

    screen = copied = ""
    with mock.patch.dict(vars(tuning), setting.get("tuning", {})):
        if setting.get("past"):
            learn(rng, engine, inputs)
            screen = "，".join(rng.choices(source.words, source.weights, k=40)) + "這個模型的條碼前綴"
            copied = "。".join(w for w in rng.choices(source.words, k=20) if len(w) > 1)
        engine.set_screen_text(screen)
        engine.boost_text(copied)
        rankings = record_rankings(engine, inputs, rng)

    personal = engine.personal
    return {
        "name": setting["name"],
        "tuning": setting.get("tuning", {}),
        "has_lm": setting.get("lm", True),
        "has_commit": setting.get("commit", True),
        "has_ngram": setting.get("ngram", True),
        "packs": setting.get("packs", []),
        "top_k": engine.top_k, "exact_top": engine.exact_top, "prefix_budget": engine.prefix_budget,
        "swaps": engine.swaps, "fuzzy": engine.fuzzy,
        "uni": dict(personal.uni),
        "bi": [[prev, word, n] for (prev, word), n in personal.bi.items()],
        "picks": {symbols: dict(words) for symbols, words in personal.picks.items()},
        "custom": {word: entry.readings for word, entry in personal.words.custom.items()},
        "blocked": list(personal.words.blocked),
        "recent": list(engine.session.recent._words),
        "screen": screen, "copied": copied,
        "copied_words": sorted(engine.copied.active()),
        "rankings": rankings,
    }


def record_all(names):
    """The settings of these names. Each process loads the data once."""
    parts = eg.Engine(eg.PersonalModel(os.devnull + ".none"), use_lm=False).load_ngram()
    seed = os.environ.get("ZHIYIN_RANKING_SEED", "20270101")
    return [record(setting, parts, seed) for setting in SETTINGS if setting["name"] in names]


def main():
    ngram, trace = map(Path, sys.argv[1:])
    names = [setting["name"] for setting in SETTINGS]
    with ProcessPoolExecutor(PROCESSES) as pool:
        recorded = pool.map(record_all, [names[i::PROCESSES] for i in range(PROCESSES)])
        export_core_data.export_ngram(Path(paths.NGRAM), ngram)
        settings = [setting for part in recorded for setting in part]
    trace.write_text(json.dumps(settings, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
