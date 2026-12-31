#!/usr/bin/env python3
"""Record what the Python engine does with mixed Chinese-English keys, for the
Rust port to be tested against.

Writes rust/zhiyin-core/tests/fixtures/mixed.json, which the unit tests of
mixed.rs replay:

  syllables  lexicon.syllables
  words      {word: what the English word lists say of it}, see word_flags()
  matches    {groups: quality of the first of lexicon.match(groups), or null}
  costs      {keys of a Chinese span: CandidateSearch costs, the first COSTS}
  weights    {candidate in costs: its frequency}
  terms, copied, screens, contexts   what the user may have seen
  cases      the keys, which of those four were there, and what mixed.py makes
             of them

The LM is a made-up score, the same in mixed.rs, so that the order of the
candidates is tested without a model. The personal counts start empty and no
message file is read: nothing of the user's is recorded.

Usage: ZHIYIN_DATA=<data> .venv/bin/python tools/gen_rust_mixed_fixtures.py
"""

import json
import os
import random
import re
import sys
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "zhiyin"))

import engine as eg  # noqa: E402
from char_ngram import toneless  # noqa: E402
from engine import candidates, core, english, mixed  # noqa: E402
from engine.candidates import CandidateSearch  # noqa: E402
from engine.zhuyin import KEY_OF  # noqa: E402

OUT = os.path.join(ROOT, "rust", "zhiyin-core", "tests", "fixtures", "mixed.json")
COSTS = 45  # more than the 32 readings of a span that the LM scores
SEED = 20261231

# Lost in 819d42f, though _casing_options still uses it (NameError on gpt4).
if not hasattr(mixed, "_ALNUM_WITH_ALPHA_RE"):
    mixed._ALNUM_WITH_ALPHA_RE = re.compile(r"(?=[a-z0-9]*[a-z])(?=[a-z0-9]*\d)[a-z0-9]+", re.IGNORECASE)

# Keys of tests/test_mixed_code_switching.py, and what else its rules name.
KEYS = """
ji3m/4 gpu vmp4xu04|5k2j0 code u. bug|rup wu0 gpu cp3a04|rup wu0  gpu cp3a04|ji3m/4 PyTorch vmp4xu04
a93 iPhone 17|hk4 HbA1c gj456|f,42l4 macOS|rup su06 Q3|a93 M4 Pro|5k42j04 snake_case|ru42l4 matt@gmail.com
183 v0.4.0 2k7 llama.cpp|ji3m/4 zq34-xj|m/4 figma c84wj6|j03g;4283 valorant|fm4t  omakase|rup wu0 wu0 f45p cl3|ji3m4vmp4xu04
20g clone dksg1uvm2k|20g clone dksgcuvmul|1jeji454gljiap2k7 english uru/u.1urulclx|suc9dkuvu.uv5ke bug
su1jcjo53j;4 Anthropic|su1jcjo53j;4 |rup wu0  |ji3m/4 gpt4 vmp4xu04|ji3m/4 h2o|ji3 500mg|ji3 4k|ji3m/4 m4|a93 q3 b12|a93 ipad2024
""".strip().replace("\n", "|").split("|")

ISLANDS = """
a|i|go|up|rm|vm|no|ui|cp|so|h|b|ok|js|id|db|xz|zz|gi|gpu|code|bug|git|branch|commits|stopped|running|quickly|figma
valorant|omakase|amoxicillin|dksgc|rhythm|xyzzy|kub|kubec|pyto|hba1c|ct|typescript|pytorch|iphone|rust|mlx|qwen3
gpt4|gpt4o|gpt4o1|m4|q3|b12|h2o|k8s|4k|3d|500mg|12345mg|word2019|abc1234|x86|s3|17|2026|1234567|3.14|0.5b|v0.4.0|v1|v1.2-rc1|v2.x
wi-fi|utf-8|e-mail|x-ray|gpt-4|mlx-lm|a-b-c-d-e|foo-|-x|--help|u-|ru-|1-2|a-1.5|zq34-xj|llama.cpp|main.py|readme.md|a.b
u.|2k.|q.j|foo.bar|1.py|a.b.c.d.py|.env|x..y|git/hub|a/b|24/7|tcp/ip|ci/cd|src/main.py|src/v1.2|u/|m/|a/b/c/d
opt/zhiyin.zip|verylongsegment/a|PyTorch|iPhone|GPU|M4|HbA1c|snake_case|a@b.tw|c++|c#|10%|_|@|A|gjmo|su3|cl3|ji3|ek7
u.1u|uru/|xup6|dj|2k7|tj;|zp|vul3a8|中文|ㄅ|naïve
""".strip().replace("\n", "|").split("|")

# Mostly nothing; the first is nothing.
TERMS = [{}, {}, {"rust": "Rust", "mlx": "MLX", "ct": "CT", "wi-fi": "Wi-Fi", "qwen": "Qwen", "u.": "U."}]
COPIED = [{}, {}, {"typescript": "TypeScript", "up": "UP", "mlx": "mlx", "git/hub": "Git/Hub"}]
SCREENS = [
    "", "", "這個病人的 HbA1c 跟 CT 報告正常", "Use PyTorch: iPhone. (GPU) a.b... x 12:30 v2.x, @foo -bar kubectl",
    "Figma " + "字" * 1394, "Figma " + "字" * 1395,  # just inside the tail that is read, just outside
]
CONTEXTS = ["", "", "用 pytorch 跑 Omakase Id", "GO " + "好" * 237, "GO " + "好" * 238]
POOLS = {"terms": TERMS, "copied": COPIED, "screens": SCREENS, "contexts": CONTEXTS}


def fake_lm(text):
    """A score that depends on every character, with ties; as in mixed.rs."""
    h = 0
    for ch in text:
        h = (h * 131 + ord(ch)) % 1_000_003
    return -float(h % 97)


class FakeLm:
    def has_tree_kernel(self):
        return True

    def score_tree(self, texts):
        return [fake_lm(t) for t in texts]


def spans(lexicon, rng):
    """Keys of Chinese spans: words of the lexicon typed with tones, without,
    but for the last character, or as first symbols."""
    words = sorted(w for w in lexicon.readings if 1 <= len(w) <= 4 and lexicon.occ.get(w, 0) > 3000)
    while True:
        out = ""
        style = rng.randrange(4)
        for word in rng.sample(words, rng.randint(1, 2)):
            reading = sorted(lexicon.readings[word])[0]
            for i, syl in enumerate(reading):
                if style == 1 or (style == 2 and i < len(reading) - 1):
                    syl = toneless(syl)
                elif style >= 2:
                    syl = syl[0]
                out += "".join(KEY_OF[s] for s in syl)
        yield out.rstrip(" ") if rng.random() < 0.5 else out


def word_flags(word, english_dict):
    """Which of the lists have it: 1 known word, 2 system dictionary, 4 short
    token, 8 file extension, 16 start of a known word."""
    return (
        english.is_known_english_word(word, mixed._ALL_ENGLISH_BASE)
        + 2 * (word in english_dict)
        + 4 * (word in english.SHORT_TECH_TOKENS)
        + 8 * (word in english.KNOWN_EXTENSIONS)
        + 16 * english._has_sorted_prefix(english._SORTED_TECH_WORDS, word)
    )


class Recorder:
    def __init__(self, engine):
        self.engine = engine
        self.lexicon = engine.lexicon
        # The same everywhere, unlike the system word list.
        self.english_dict = english.load_english_dict(os.devnull + ".none")
        self.words, self.matches, self.costs, self.weights = {}, {}, {}, {}

    def match(self, groups):
        found = self.lexicon.match(groups)
        self.matches[" ".join(groups)] = found[0][1] if found else None
        return found

    def search(self, _engine, symbols, raw_keys, allow_mixed):
        """In place of CandidateSearch, for mixed.py."""
        assert not allow_mixed
        if raw_keys not in self.costs:
            costs = CandidateSearch(self.engine, symbols, raw_keys, allow_mixed=False).costs
            self.costs[raw_keys] = dict(list(costs.items())[:COSTS])
            for word in self.costs[raw_keys]:
                self.weights[word] = self.lexicon.occ.get(word, 0)
        return types.SimpleNamespace(costs=self.costs[raw_keys])

    def case(self, keys, seen, decode, lm):
        seen = dict.fromkeys(POOLS, 0) | seen
        terms, copied, screen, context = (POOLS[name][i] for name, i in seen.items())
        lexicon = types.SimpleNamespace(
            syllables=self.lexicon.syllables, syllable_subseqs=self.lexicon.syllable_subseqs,
            match=self.match, occ=self.lexicon.occ,
        )
        engine = types.SimpleNamespace(
            lexicon=lexicon, english_dict=self.english_dict, english=terms, personal=self.engine.personal,
            copied=types.SimpleNamespace(active_english=lambda: copied),
            on_screen=types.SimpleNamespace(active_text=lambda: screen),
            context=context, lm=FakeLm() if lm else None,
        )
        for token in keys.lower().split(" "):
            for word in [token, *(part for sep in "-./" for part in token.split(sep)), *re.split(r"[-./]", token)]:
                self.words[word] = word_flags(word, self.english_dict)
        segments = mixed.parse_mixed_segments(keys, engine)
        case = {"keys": keys, "seen": seen}
        case["segments"] = segments and [
            ["en", s["raw"], s["strong_lock"], mixed._casing_options(s)]
            if s["kind"] == "en" else ["zh", s["raw"], s["allow_tone1_opt"]]
            for s in segments
        ]
        if decode:
            with mock.patch.object(candidates, "CandidateSearch", self.search):
                case["lm"] = lm
                case["candidates"] = mixed.mixed_candidates(engine, keys)
        return case


def main():
    rng = random.Random(SEED)
    with mock.patch.object(core, "load_english", lambda path: {}):
        engine = eg.Engine(eg.PersonalModel(os.devnull + ".none"), use_lm=False)
    rec = Recorder(engine)
    cases = [rec.case(k, {}, decode=True, lm=lm) for k in KEYS for lm in (False, True)]
    cases += [
        rec.case("hk4 hba1c ek ct", {"screens": 2}, decode=True, lm=False),
        *(rec.case("ji3m/4 figma", {"screens": i}, decode=False, lm=False) for i in (4, 5)),
        *(rec.case("ji3m/4 go", {"contexts": i}, decode=False, lm=False) for i in (3, 4)),
        rec.case("m4 typescript d9 z8", {"copied": 2}, decode=True, lm=False),
    ]
    zh = spans(engine.lexicon, rng)
    for i in range(1200):
        decode = i < 60
        parts = [next(zh) if rng.random() < 0.45 else rng.choice(ISLANDS) for _ in range(rng.randint(2, 5))]
        if decode:
            parts = [next(zh), rng.choice(ISLANDS), next(zh)][: rng.randint(2, 3)]
        keys = "".join(p + " " * rng.choice([1, 1, 1, 2]) for p in parts)
        keys = " " * (rng.random() < 0.05) + keys.rstrip(" ") + " " * rng.choice([0, 0, 0, 1, 2])
        seen = {name: rng.randrange(len(pool)) for name, pool in POOLS.items()}
        cases.append(rec.case(keys, seen, decode=decode, lm=rng.random() < 0.7))

    out = {
        "syllables": sorted(engine.lexicon.syllables),
        "words": rec.words, "matches": rec.matches, "costs": {k: list(v.items()) for k, v in rec.costs.items()},
        "weights": rec.weights, **POOLS, "cases": cases,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)

    def dump(value):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    lines = [f'"{k}":{dump(v)}' for k, v in out.items() if k != "cases"]
    lines.append('"cases":[\n' + ",\n".join(map(dump, cases)) + "\n]")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("{\n" + ",\n".join(lines) + "\n}\n")
    mixed_cases = sum(c["segments"] is not None for c in cases)
    print(f"{len(cases)} cases, {mixed_cases} mixed, {sum(bool(c.get('candidates')) for c in cases)} with candidates")


if __name__ == "__main__":
    main()
