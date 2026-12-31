"""What the Python engine joins and offers, for candidates_parity.rs to compare.

Usage: candidates_trace.py OUT

Writes to the folder OUT the lexicon (lexicon.zylex, tools/export_lexicon.py),
the n-gram (ngram.zyng, tools/export_core_data.py) and trace.json: typed keys
after some contexts, each with the candidates of CandidateSearch, and joins
asked of LmJoiner. The engine is the real one, on ZHIYIN_DATA, but for the LM: a
made-up one, which tests/common/fake_lm.rs has too. The user's own files are not
read; every choice is seeded.
"""

import json
from pathlib import Path
import random
import sys
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "zhiyin"), str(ROOT / "tools")]

import engine as eg  # noqa: E402
from engine import candidates, core, joining, packs, tuning  # noqa: E402
from engine.paths import NGRAM  # noqa: E402
from engine.zhuyin import DACHEN, segmentations  # noqa: E402
import export_core_data  # noqa: E402
import export_lexicon  # noqa: E402

PACKS = ("acg", "medical", "taiwan_local")
USER_TERMS = {"mlx": "MLX", "macos": "macOS", "md": "md", "rust": "Rust"}
LEARNED_TERMS = {"zhiyin": {"Zhiyin": 3}, "gpu": {"GPU": 2}}
SCREEN = "明天的會議改到下午三點，請記得帶簡報資料。陳怡君說 PyTorch 的版本要更新。"
COPIED = "林書豪 台積電 黃仁勳 iPhone 蔡依林的演唱會門票"
SHOWN = "陳怡君 簡報資料 版本要更新 會議改到下午 林書豪 黃仁勳 演唱會門票 蔡依林的 今天的天氣".split()  # there or in the context
CONTEXTS = ("", "我覺得", "今天的天氣", "the ", "我用 Rust ", "會議改到下午三點，", "x = ")
ENGLISH_KEYS = """
hello|git status|git commit -m|localhost|i dont know|i cant|run on mlx and macos|v0.2.1|gpt-4|main.py|mlx|md|gpu
zhiyin|test|the|file|good|2k7|--cask|/opt/zhiyin|rust is good|see you tomorrow|up |rm -rf|macos|ab|xyz|data|word
""".strip().replace("\n", "|").split("|")
MIXED_KEYS = """
ji3m/4 gpu tjp4xu04|ji3 PyTorch 2k7|gpu g4|a93 iPhone 17|5p4 v0.4.0 2k7 llama.cpp|w96j0 mlx|MLX 5p4g4|ji m/ rust vup
2k7 README.md|su3cl3 world|ji3 vu04y94 m, claude code|ul4 wi-fi|j up macos g/|sm3 a|rup wu0 wu0 fu45p cl3
""".strip().replace("\n", "|").split("|")
SWAPPED = "ㄧㄐ ㄇㄨ ㄨㄇ ㄛㄨˇ ㄋㄧㄏˇㄠˇ ㄉㄢㄧˋㄋㄠˇ ㄇ˙ㄣ ㄨㄛˇㄅㄨㄓˋㄉㄠˋ ㄏˇㄣㄏㄠˇ ㄐㄣㄧˉㄊㄢㄧˉ ㄆㄥㄡㄧ ㄗㄇㄣ".split()
SPLIT_WORDS = "ㄅㄨㄎ ㄧㄣㄒㄧㄥ ㄓㄍㄜˋ ㄅㄨㄏㄨㄟˋ ㄨㄛㄇㄧㄑ ㄐㄧㄢㄇㄧㄢ ㄒㄧㄢㄗㄧㄥㄍㄧㄐㄅㄨㄏㄨㄟㄕㄢˇ ㄋㄧㄗㄨㄟㄋㄧㄡㄅㄧ".split()


class FakeLm:
    """engine.lm of tests/common/fake_lm.rs."""

    tokens = np.arange(1024, dtype=np.uint32)
    commit_token_id = None

    def __init__(self):
        self.reset("")

    def reset(self, text):
        self._pending_space = len(text) > 1 and text.endswith(" ")
        self._context = self._hash(7, self.encode(text[:-1] if self._pending_space else text))
        self._last_lp_np = self._distribution(())
        self._space_logz = float(self._last_lp_np[self.encode(" ")[0]]) if self._pending_space else 0.0
        self._prefix_lp = {}

    @staticmethod
    def _hash(value, tokens):
        for token in tokens:
            value = (value * 31 + token + 1) * 16777619 & 0xFFFFFFFF
        return value

    def _distribution(self, prefix):
        x = np.uint32(self._hash(self._context, prefix)) ^ (self.tokens * np.uint32(2654435761))
        x ^= x >> np.uint32(15)
        x *= np.uint32(2246822519)
        x ^= x >> np.uint32(13)
        return (-(x % np.uint32(1024)).astype(np.float32) / 64).astype(np.float16)

    def has_tree_kernel(self):
        return True

    def encode(self, text):
        return [t for code in map(ord, text)
                for t in ((code % 61, 64 + code % 191) if code % 3 == 0 else (256 + code % 768,))]

    def encode_cand(self, text):
        return self.encode(" " + text if self._pending_space else text)

    def clear_prefix_cache(self):
        self._prefix_lp.clear()

    def _eval_prefixes(self, prefixes):
        for prefix in prefixes:
            for end in range(1, len(prefix) + 1):
                if prefix[:end] not in self._prefix_lp:
                    self._prefix_lp[prefix[:end]] = self._distribution(prefix[:end])

    def score_cached(self, texts):
        scores = []
        for text in texts:
            tokens = self.encode_cand(text)
            score = float(self._last_lp_np[tokens[0]]) - self._space_logz
            for i in range(1, len(tokens)):
                score += float(self._prefix_lp[tuple(tokens[:i])][tokens[i]])
            scores.append(score)
        return scores

    def score_tree(self, texts):
        self._eval_prefixes([tuple(self.encode_cand(text)[:-1]) for text in texts])
        return self.score_cached(texts)


def typed(rng, reading, how):
    """The symbols that type a sentence's reading."""
    symbols = []
    for i, syllable in enumerate(reading):
        whole = syllable if how == "toned" else syllable[:-1]
        first = (how == "first" or (how == "but last" and i == len(reading) - 1)
                 or (how == "mixed" and rng.random() < 0.5))
        symbols += syllable[0] if first else whole
    if how == "some tones":
        symbols += reading[-1][-1]
    return symbols


def sentences(rng, lexicon, words, count):
    """[symbols]: sentences of a few words, typed in all ways, some of them key by key at the end."""
    cases = []
    for i in range(count):
        reading = [syl for word in rng.sample(words, rng.randint(1, 4)) for syl in rng.choice(lexicon.readings[word])]
        symbols = typed(rng, reading, ("whole", "but last", "mixed", "first", "toned", "some tones")[i % 6])
        for left_out in ((3, 2, 1, 0, 1) if i % 4 == 0 else (0,)):
            if left_out < len(symbols):
                cases.append(symbols[: len(symbols) - left_out])
    return cases


def shown(rng, lexicon):
    """[symbols]: the texts SHOWN, each typed in some way."""
    ways = ("whole", "but last", "mixed", "first", "toned", "some tones")
    return [typed(rng, [rng.choice(lexicon.readings[char])[0] for char in text], rng.choice(ways)) for text in SHOWN]


def searched(engine, symbols, raw_keys):
    search = candidates.CandidateSearch(engine, symbols, raw_keys=raw_keys)
    return {
        "symbols": "".join(symbols),
        "raw_keys": raw_keys,
        "costs": [[text, float(cost)] for text, cost in search.costs.items()],
        "pieces": search.pieces,
        "abbreviated": search.abbreviated,
        "copy_scores": engine._last_copy_scores,
    }


def joined(rng, engine, symbols):
    """Joins asked of the joiner itself, with settings that the search does not use."""
    splits = [groups for groups, _ in segmentations(
        symbols, limit=6, valid_groups=engine.lexicon.syllable_subseqs) if groups][:3]
    jobs = [joining.JoinJob(groups, rng.choice((1, 4, 8)), rng.choice((2, 8)), rng.random() < 0.3)
            for groups in splits]
    typed_keys = "".join(symbols)
    beam, keep = rng.choice(((8, 10), (2, 3)))
    return {
        "jobs": [job._asdict() for job in jobs],
        "joins": engine.joiner.join(jobs) if jobs else [],
        "by_frequency": [joining.join_by_frequency(engine.lexicon, groups, 5, 9) for groups in splits],
        "typed": typed_keys,
        "beam": beam,
        "keep": keep,
        "dag": engine.joiner.dag_join(typed_keys, False, beam, keep),
    }


def ask(rng, engine, words):
    """What is typed after each context, and what the engine makes of it; in
    this order, as the joiner remembers what it was asked for the context."""
    asked = []
    for i, context in enumerate(CONTEXTS):
        engine.set_context(context)
        plain = sentences(rng, engine.lexicon, words, 5)
        others = shown(rng, engine.lexicon)[i % 3::3] + [list(s) for s in (SWAPPED + SPLIT_WORDS)[i % 4::4]]
        cases = [(symbols, None) for symbols in plain + others]
        for keys in ENGLISH_KEYS[i % 3::3] + MIXED_KEYS[i % 3::3]:
            cases.append(([DACHEN.get(key.lower(), key.lower()) for key in keys], keys))
        asked.append({
            "context": engine.context,
            "searches": [searched(engine, *case) for case in cases],
            "joins": [joined(rng, engine, symbols) for symbols in plain[::3]] if engine.lm else [],
        })
    return asked


def main():
    out = Path(sys.argv[1])
    rng = random.Random(20270102)
    (out / "personal.json").write_text(json.dumps({"english": LEARNED_TERMS}), encoding="utf-8")
    with mock.patch.object(core, "MESSAGES", None):
        engine = eg.Engine(eg.PersonalModel(str(out / "personal.json")), use_lm=False)
    lexicon = engine.lexicon
    export_lexicon.export_lexicon(lexicon, out / "lexicon.zylex")
    export_core_data.export_ngram(Path(NGRAM), out / "ngram.zyng")
    engine.english = USER_TERMS

    common = sorted((w for w in lexicon.readings if lexicon.is_offered(w)), key=lambda w: (-lexicon.occ.get(w, 0), w))
    words = common[:6000]
    uni = {word: rng.randint(1, 30) for word in rng.sample(words, 300)}
    uni.update(("".join(rng.sample(words, 2)), rng.randint(1, 9)) for _ in range(300))
    # Sorted: Rust's counts have no order.
    engine.personal.uni.update(dict(sorted(uni.items())))
    engine.counts_changed()

    # Without an LM; then with one; then with the n-gram; then with packs too.
    stages = [ask(rng, engine, words)]
    engine.attach_lm(FakeLm())
    engine.set_screen_text(SCREEN)
    engine.boost_text(COPIED)
    stages.append(ask(rng, engine, words))
    engine.attach_ngram(engine.load_ngram())
    stages.append(ask(rng, engine, words))
    shipped = packs.load_packs(PACKS)
    shipped = packs.PackWords(dict(sorted(shipped.readings.items())), shipped.occ)
    engine.use_pack_words(shipped)
    stages.append(ask(rng, engine, rng.sample(words, 300) + rng.sample(sorted(shipped.readings), 300)))

    (out / "trace.json").write_text(json.dumps({
        "uni": uni,
        "english": LEARNED_TERMS,
        "terms": USER_TERMS,
        "packs": PACKS,
        "screen": SCREEN,
        "copied": COPIED,
        "v03_ready": bool(tuning.V03_RANKING and engine.v03.ready),
        "stages": stages,
    }, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
