#!/usr/bin/env python3
"""Record what the Python engine does, for the Rust port to be tested against.

Writes rust/zhiyin-core/tests/fixtures/english_reorder_fuzzy.json, which the
unit tests of english.rs, reorder.rs and fuzzy.rs replay:

  english   match_english_string() on typed keys, without and with a lexicon word
  variants  reorder_variants() on typed symbols
  reorder   reorder.rescue() with everything it asked the engine for
  fuzzy     fuzzy.rescue(), likewise

The rescues run inside a real Engine.rank() with the LM and the n-gram, so this
needs the full data (ZHIYIN_DATA) and the LM's Python environment. The personal
counts start empty and no message file is read: nothing of the user's is
recorded.

Usage: ZHIYIN_DATA=<data> .venv/bin/python tools/gen_rust_rescue_fixtures.py [--scale 1] [--seed N] [--out FILE]
"""

import argparse
import json
import os
import random
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "zhiyin"))

import engine as eg  # noqa: E402
from engine import core, english, fuzzy, joining, reorder  # noqa: E402
from engine.zhuyin import DACHEN, segmentations  # noqa: E402

OUT = os.path.join(ROOT, "rust", "zhiyin-core", "tests", "fixtures", "english_reorder_fuzzy.json")

USER_TERMS = {"mlx": "MLX", "macos": "macOS", "rust": "Rust"}

# tests/test_english_phrases.py and test_v070_upgrades.py
ENGLISH_KEYS = """
i mean|i dont know|im not sure|i cant|for i in|i have 3 dogs|im 20 years old|find out what im doing
make sure i know|go up|run on mlx and macos|project key|git commit -m|docker compose up -d
pip install mlx-lm|ssh meow2.csie.ntu.edu.tw|lsof -i|cd ..|utf-8|gpt-4|e-mail|x-ray|t-shirt|ci/cd|tcp/ip
gpl-3.0-or-later|x86-64|llama.cpp|readme.md|main.py|app.py|ime/server.py|/opt/zhiyin|./install.sh|v0.2.1
q/u.|sm-|2.1|a/b|rup wu0 |rup w|j152|5 2|5 c|5 c.2k|up jou.|0 fm0vu/|28 q|0 f|vm f|vm0 1|up jw|up wa|rm ac
15 |gup |am/4|rs55/|rs5j/|see you tomorrow|it works out of the box|im tired|stack overflow
segmentation fault|i forgot my password|git checkout -b main|--cask|--help|--|--c|-m|arm|localhost
up to|up and|up |rm |rm -rf|rm -rf /|rm foo|gen0 |cd ../src|cd ../|ls ./a|a/b c|git a/b|i|cant|we cant
think i|so i|3 dogs|v0.|v1|v0.2.1-rc1|python3 main.py|src/main.rs|a.b.c|foo.c|test.c|main.p|main.|e-m|e-ma
utf-|utf|x-|t-shi|mlx-l|gpt-4o|gpt4o|gpt4o-mini|e/|./|/|.|..|../|-|kubectl get pods|ssh a.bc.tw|ssh a1.bc.tw
the 3.5 v1.2|npm run build --|curl -|git push origin main|rust is good|use rust|macos app|run -|stopping it
""".strip().replace("\n", "|").split("|")

# tests/test_zhuyin_reorder.py and test_v070_upgrades.py: (context, symbols)
RESCUE_CASES = [("", s) for s in """
ㄧㄐˉ ㄠㄏ ㄠㄏˇ ㄏˇㄠ ㄛㄨ ㄛㄨˇ ㄨˇㄛ ㄇ˙ㄣ ㄨㄛˇㄇ˙ㄣ ㄛㄨˇㄇㄣ˙ ㄛㄨㄇㄣ ㄨㄛㄣㄇ ㄨㄛㄇˇㄣ˙ ㄋㄧˇㄠㄏˇ ㄋㄧˇㄏˇㄠ ㄋㄧㄏˇㄠˇ
ㄒㄧˇㄏㄢㄨˉ ㄒㄧˇㄏㄨˉㄢ ㄒㄧㄏㄢㄨ ㄒㄝㄧˋㄒㄧㄝˋ ㄒㄝㄧㄒㄧㄝ ㄉㄢㄧˋㄋㄠˇ ㄉㄧˋㄢㄋㄠˇ ㄉˋㄧㄢㄋㄠˇ ㄉㄢㄧㄋㄠ ㄗˇㄣㄇㄜ˙ ㄇㄟˊㄡㄧˇ
ㄇㄟㄡㄧ ㄨㄛˇㄅˋㄨㄓㄉㄠˋ ㄨㄛˇㄅㄨㄓˋㄉㄠˋ ㄨㄛˇˋㄅㄨ ㄐㄧㄣˉㄊㄢㄧˉ ㄐㄧㄣㄊㄢㄧ ㄐㄣㄧˉㄊㄢㄧˉ ㄆㄥㄡㄧ ㄜㄎㄧ ㄏˇㄣㄏㄠˇㄔˉ
ㄨㄛˇㄐㄝㄩˊㄉㄜ˙ ㄐㄧㄣˉㄊㄢㄧˉㄊㄢㄧˉㄑㄧˋㄏˇㄣㄏㄠˇ ㄧㄐ ㄇㄨ ㄨㄇ ㄨㄅㄓㄉ ㄌㄐ ㄓㄉ ㄐㄊ ㄇㄧ ㄉㄧ ㄓㄠㄉ ㄌㄧㄠˇㄐ
ㄒㄧㄢㄗㄧㄥㄍㄧㄐㄅㄨㄏㄨㄟㄕㄢ ㄒㄧㄢㄗㄧㄥㄍㄧㄐㄅㄨㄏㄨㄟㄕㄢˇ
""".split()] + [
    ("我看", "ㄧㄢㄐˋ"),
    ("我們的這套控制系統還", "ㄩㄑㄝㄕㄇㄣ"),
    ("裡面我要", "ㄗㄇㄣ"),
    ("我覺得其他", "ㄅㄧㄈ"),
    ("", "".join(DACHEN[key] for key in "git status")),
]
# Cases whose answer changes with a rule the ones above do not reach.
RESCUE_CASES += [
    ("我覺得", "ㄠㄧˉ"),  # Chinese before a single syllable: not ordered as standing alone
    ("裡面我要", "ㄦㄋㄧㄢ"),  # fuzzy joins only splits of up to 4 characters
    ("the ", "ㄨㄢˇㄘㄢˉ"),  # fuzzy leaves out the first 4 ranked, not only the first
]
BEAM_CASE = "ㄤㄙㄣㄩㄑㄘㄟㄨㄚㄒㄧㄘˋㄚ"  # reorder's beam drops a reading
CONTEXTS = ("", "我覺得", "今天的天氣", "這個問題", "the ", "裡面我要", "我們的這套控制系統還")


def random_english(rng, words):
    """Something typed in English, whole or cut short, or close to it."""

    def token():
        word = rng.choice(words)
        kind = rng.random()
        if kind < 0.55:
            return word
        if kind < 0.65:
            return word + rng.choice(("s", "es", "ed", "ing", "er", "ly", "ies"))
        if kind < 0.72:
            return word + str(rng.randrange(2000)) + rng.choice(("", "", "a"))
        if kind < 0.80:
            return "".join(rng.choice("0123456789.") for _ in range(rng.randint(1, 5)))
        if kind < 0.88:
            return rng.choice(("-", "--", "/", "./", "../", "..", "v0.", "v1.2")) + word
        return word[: rng.randint(1, len(word))]

    separator = rng.choice((" ", " ", " ", "-", "/", ".", None))
    parts = [token() for _ in range(rng.randint(1, 4))]
    keys = parts[0]
    for part in parts[1:]:
        keys += (separator or rng.choice(" -/.")) + part
    if rng.random() < 0.2:
        keys = keys[: rng.randint(1, len(keys))]
    if rng.random() < 0.1:
        keys += rng.choice(" -/.")
    return keys


def random_zhuyin(rng, lexicon, words):
    """A few words' keys, some cut to abbreviations, with keys swapped,
    dropped or mistyped."""
    symbols = []
    toned = rng.random() < 0.5
    for word in rng.sample(words, rng.randint(1, 2)):
        for syllable in rng.choice(lexicon.readings[word]):
            whole = syllable if toned else syllable[:-1]
            symbols += whole if rng.random() < 0.7 else whole[:1]
    for _ in range(rng.randint(0, 2)):
        i = rng.randrange(len(symbols))
        kind = rng.random()
        if kind < 0.7 and i + 1 < len(symbols):
            symbols[i], symbols[i + 1] = symbols[i + 1], symbols[i]
        elif kind < 0.85:
            symbols[i] = rng.choice(fuzzy.NEIGHBORS.get(symbols[i], symbols[i]))
        elif len(symbols) > 2:
            del symbols[i]
    return "".join(symbols)


class Recorder:
    """Stands in for the engine in one rescue, noting each answer it gives."""

    def __init__(self, engine):
        self.engine = engine
        self.words = {}  # word -> what the engine says of it
        self.matches = {}  # groups -> the matches read, then None if there were no more
        self.joins = {}
        self.lm_joins = {}
        self.nbest = {}
        self.score_calls = []

        real = engine.lexicon
        note = self._note
        personal = types.SimpleNamespace(get=lambda w, d: note("count", w, engine.personal.uni.get(w, 0)))
        self.personal = types.SimpleNamespace(uni=personal)
        self.copied = types.SimpleNamespace(active=dict)
        self.context = engine.context
        self.scores = types.SimpleNamespace(
            exact=types.SimpleNamespace(get=lambda w: note("exact", w, engine.scores.exact.get(w))),
            of=self._scores_of,
        )
        self.lexicon = types.SimpleNamespace(
            readings=_Readings(self),
            occ=types.SimpleNamespace(get=lambda w, d: note("occ", w, real.occ.get(w, 0))),
            match=self._match,
            reading_in_use=lambda w, s: note(f"in_use {s}", w, real.reading_in_use(w, s)),
            syllables=real.syllables,
            syllable_subseqs=real.syllable_subseqs,
            _reorder_tables=reorder._syllable_tables(real),
        )
        fusion = engine.fusion
        self.fusion = types.SimpleNamespace(
            ngram_weight=fusion.ngram_weight,
            logp=lambda w: note("ngram", w, fusion.logp(w)),
            _left=fusion._left,
            typing=types.SimpleNamespace(
                prior_logp=lambda w, t: note(f"prior {t}", w, fusion.typing.prior_logp(w, t)),
                alignment=self._alignment,
            ),
            lattice=types.SimpleNamespace(nbest=self._nbest),
        )
        self.joiner = types.SimpleNamespace(lm=engine.joiner.lm, join=self._join)

    def _note(self, question, word, answer):
        self.words.setdefault(word, {})[question] = answer
        return answer

    def _scores_of(self, words):
        self.score_calls.append(list(words))
        scores = self.engine.scores.of(words)
        for word, logp in scores.items():
            self._note("lm", word, logp)
        return scores

    def _match(self, groups):
        read = self.matches.setdefault(" ".join(groups), [])
        read.clear()
        for word, quality, logp in self.engine.lexicon.match(groups):
            read.append([word, quality])
            yield word, quality, logp
        read.append(None)

    def join_by_frequency(self, _, groups):
        joins = joining.join_by_frequency(self.engine.lexicon, groups)
        self.joins[" ".join(groups)] = [[text, quality] for text, _, quality in joins]
        return joins

    def _join(self, jobs):
        joined = self.engine.joiner.join(jobs)
        for job, joins in zip(jobs, joined):
            key = f"{' '.join(job.groups)}|{job.beam}|{job.keep}|{str(job.whole).lower()}"
            self.lm_joins[key] = [[text, quality] for text, _, quality in joins]
        return joined

    def _alignment(self, word, typed):
        alignment = self.engine.fusion.typing.alignment(word, typed)
        self._note(f"aligns {typed}", word, alignment is not None)
        return alignment

    def _nbest(self, typed, k):
        best = self.engine.fusion.lattice.nbest(typed, k)
        self.nbest[f"{typed}|{k}"] = [text for _, text in best]
        return best

    def trace(self):
        return {
            "context": self.context,
            "words": self.words,
            # Most variants of mistyped keys match nothing: those are only counted.
            "match_queries": len(self.matches),
            "join_queries": len(self.joins),
            "matches": {g: read for g, read in self.matches.items() if read != [None]},
            "joins": {g: joins for g, joins in self.joins.items() if joins},
            "lm_joins": self.lm_joins,
            "nbest": self.nbest,
            "scored": self.score_calls,
            "ngram_weight": self.fusion.ngram_weight(),
            "has_left": bool(self.fusion._left),
        }


class _Readings:
    """`lexicon.readings` for a Recorder."""

    def __init__(self, recorder):
        self.recorder = recorder
        self.real = recorder.engine.lexicon.readings

    def __contains__(self, word):
        return self.recorder._note("known", word, word in self.real)

    def get(self, char):
        readings = self.real.get(char)
        self.recorder._note("readings", char, [r[0] for r in readings or ()])
        return readings


def record_rescues(engine, cases):
    """{"reorder": [...], "fuzzy": [...]}: each rescue run while ranking the cases."""
    traces = {"reorder": [], "fuzzy": []}

    def recording(name, module, real):
        def rescue(real_engine, symbols, ranked, costs):
            recorder = Recorder(real_engine)
            # The rest of `ranked` is only passed through: record its head alone.
            head = ranked[:6]
            with mock.patch.object(module, "join_by_frequency", recorder.join_by_frequency):
                answer = real(recorder, symbols, head, costs)
            traces[name].append({
                "symbols": "".join(symbols),
                "ranked": head,
                "first_cost": costs.get(head[0]),
                "expected": answer,
                **recorder.trace(),
            })
            return real(real_engine, symbols, ranked, costs)

        return rescue

    with (
        mock.patch.object(reorder, "rescue", recording("reorder", reorder, reorder.rescue)),
        mock.patch.object(fuzzy, "rescue", recording("fuzzy", fuzzy, fuzzy.rescue)),
    ):
        for context, symbols in cases:
            engine.set_context(context)
            engine.set_after("")
            engine.rank(list(symbols))
    return traces


def strictly_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def write(path, sections):
    """JSON with one case per line, so changes to the fixture can be read."""
    lines = []
    for name, value in sections.items():
        if isinstance(value, list) and value and isinstance(value[0], (list, dict)):
            body = ",\n".join(strictly_json(case) for case in value)
            lines.append(f"{strictly_json(name)}:[\n{body}\n]")
        else:
            lines.append(f"{strictly_json(name)}:{strictly_json(value)}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("{\n" + ",\n".join(lines) + "\n}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scale", type=int, default=1, help="times as many random cases")
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(core, "MESSAGES", None):
        engine = eg.Engine(eg.PersonalModel(os.path.join(tmp, "personal.json")))
        lexicon = engine.lexicon
        toned, syllables, _ = reorder._syllable_tables(lexicon)
        common = sorted((w for w in lexicon.readings if len(w) >= 2), key=lambda w: (-lexicon.occ.get(w, 0), w))[:3000]
        typed = [random_zhuyin(rng, lexicon, common) for _ in range(300 * args.scale)]

        writer = types.SimpleNamespace(
            english=USER_TERMS,
            personal=types.SimpleNamespace(english={}, english_form=lambda low: None),
            lexicon=lexicon,
        )
        vocabulary = sorted(english.PHRASE_BASE_WORDS | english.SHORT_TECH_TOKENS | english.CLI_BINARIES)
        keys = ENGLISH_KEYS + [random_english(rng, vocabulary) for _ in range(900 * args.scale)]
        english_cases = []
        for raw in dict.fromkeys(keys):
            symbols = [DACHEN[key] for key in raw]
            splits = segmentations(symbols, valid_groups=lexicon.syllable_subseqs)
            english_cases.append([raw] + [
                english.match_english_string(writer, symbols, splits, has_lexicon_word)
                for has_lexicon_word in (False, True)
            ])

        variant_cases = []
        for symbols in dict.fromkeys([s for _, s in RESCUE_CASES] + [BEAM_CASE] + typed):
            found = reorder.reorder_variants(list(symbols), lexicon, include_final_swaps=True)
            variant_cases.append([symbols, found])

        cases = RESCUE_CASES + [(rng.choice(CONTEXTS), symbols) for symbols in typed[: 40 * args.scale]]
        rescues = record_rescues(engine, cases)

        word_lists = {
            "phrase_base": english.PHRASE_BASE_WORDS,
            "phrase": english._SORTED_PHRASE_WORDS,
            "tech": english._SORTED_TECH_WORDS,
        }
        write(args.out, {
            "word_lists": {
                name: [len(words), english.occurrence_key("".join(sorted(words)))] for name, words in word_lists.items()
            },
            "neighbors": {initial: "".join(others) for initial, others in fuzzy.NEIGHBORS.items()},
            "syllables": " ".join(sorted(syllables)),
            "reorder_toned": " ".join(sorted(toned)),
            "english_toned": " ".join(sorted(english._lexicon_syllable_tables(lexicon)[0])),
            "english": english_cases,
            "variants": variant_cases,
            **rescues,
        })


if __name__ == "__main__":
    main()
