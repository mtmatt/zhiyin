#!/usr/bin/env python3
"""The native core's character n-gram (rust/zhiyin-core/src/char_ngram.rs)
against zhiyin/char_ngram.py: the same counts, scores to the last bit, and
texts in the same order from both lattices.

A table is exported by tools/export_core_data.py, and the queries go to the
Rust example char_ngram_scores as JSON. A made-up table of few characters and
counts, where equal scores are common, always runs; the PTT table and the
engine's own characters, only where the data is (ZHIYIN_DATA, or data/).
"""

import json
import math
import os
import pickle
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "zhiyin"))
sys.path.insert(0, str(ROOT / "tools"))

import char_ngram  # noqa: E402
from char_ngram import CharNgram, PrefixLattice, SyllableLattice, toneless  # noqa: E402
from engine import tuning  # noqa: E402
from engine.paths import MODERN, NGRAM  # noqa: E402
from export_core_data import export_ngram  # noqa: E402

RUST = ROOT / "rust"
# Lattice settings as the engine has them (engine.ngram.load_parts).
SETTINGS = {
    "per_syllable": tuning.NGRAM_PER_SYLLABLE,
    "but_last_per_first": tuning.BUT_LAST_PER_FIRST,
    "syllable_beam": tuning.NGRAM_BEAM,
    "per_whole": tuning.PREFIX_PER_WHOLE,
    "per_first": tuning.PREFIX_PER_FIRST,
    "prefix_beam": tuning.PREFIX_BEAM,
    "log_first": math.log(1 - tuning.CHAR_WHOLE - tuning.CHAR_PART),
    "log_whole": math.log(tuning.CHAR_WHOLE),
    "k": 100,
}


def python_answers(ngram, queries):
    """What the Rust example prints for `queries`, by zhiyin/char_ngram.py."""
    syllables = SyllableLattice(
        ngram, queries["chars"], queries["per_syllable"], queries["but_last_per_first"], queries["syllable_beam"]
    )
    prefixes = PrefixLattice(
        ngram, queries["chars"], queries["per_whole"], queries["per_first"], queries["prefix_beam"],
        log_first=queries["log_first"], log_whole=queries["log_whole"],
    )
    k = queries["k"]
    lattices = []
    for left, typed in queries["typed"]:
        syllables.set_left(left)
        prefixes.set_left(left)
        lattices.append({
            "syllable": syllables.nbest(typed, k),
            "but_last": syllables.nbest_but_last(typed, k),
            "prefix": prefixes.nbest(typed, k),
        })
    return {
        "counts": [ngram.count(text) for text in queries["counts"]],
        "logps": [ngram.logp(text, left) for text, left in queries["logps"]],
        "lattices": lattices,
    }


def ways_to_type(rng, syllables):
    """`syllables` (toneless) typed whole, whole but the last, by first
    symbols, and some of each."""
    firsts = [syllable[0] for syllable in syllables]
    return [
        "".join(syllables),
        "".join(syllables[:-1]) + firsts[-1],
        "".join(firsts),
        "".join(rng.choice(pair) for pair in zip(syllables, firsts)),
    ]


@unittest.skipUnless(os.name == "posix" and shutil.which("cargo"), "needs cargo, and mmap as the core uses it")
class TestCoreNgramParity(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def check(self, table, queries):
        """Ask both for `queries` of the pickled table at `table`; the
        answers must be equal, floats included."""
        zyng = self.folder / "char3.zyng"
        export_ngram(table, zyng)
        queries = {**SETTINGS, **queries, "table": str(zyng)}
        query_file = self.folder / "queries.json"
        query_file.write_text(json.dumps(queries), encoding="utf-8")
        run = subprocess.run(
            ["cargo", "run", "--quiet", "--release", "-p", "zhiyin-core", "--example", "char_ngram_scores",
             "--manifest-path", str(RUST / "Cargo.toml"), "--", str(query_file)],
            capture_output=True, text=True,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        rust = json.loads(run.stdout)
        with open(table, "rb") as f:
            python = python_answers(CharNgram(char_ngram.pack(pickle.load(f))), queries)

        self.assertEqual(rust["counts"], python["counts"])
        self.assertEqual(rust["logps"], python["logps"])
        found = ties = 0
        for query, ours, theirs in zip(queries["typed"], rust["lattices"], python["lattices"], strict=True):
            for lattice, expected in theirs.items():
                self.assertEqual([tuple(best) for best in ours[lattice]], expected, (lattice, query))
                found += len(expected)
                ties += sum(a[0] == b[0] for a, b in zip(expected, expected[1:]))
        print(
            f"\n{self.id().rsplit('.', 1)[-1]}: identical: {len(python['counts'])} counts, "
            f"{len(python['logps'])} scores, {3 * len(queries['typed'])} lattice searches "
            f"({found} texts, {ties} tied with the one before)"
        )
        return ties

    def test_a_table_full_of_ties(self):
        rng = random.Random(1)
        alphabet = "一丁七万丈三上下𠮷𠀀"
        syllables = ["ㄧˉ", "ㄅㄚˊ", "ㄅㄚˇ", "ㄅˉ", "ㄚˋ", "ㄧㄚ˙", "ㄅㄧㄢˋ"]
        counts = {char: rng.choice([4, 8]) for char in alphabet[:-1]}
        for length, how_many in ((2, 30), (3, 60)):
            for _ in range(how_many):
                counts["".join(rng.choices(alphabet, k=length))] = rng.choice([1, 2, 4])
        table = self.folder / "char3.pkl"
        table.write_bytes(pickle.dumps(counts))
        texts = ["".join(rng.choices(alphabet, k=rng.randint(1, 5))) for _ in range(500)]
        lefts = ["", "一", "丁七", "我丁七"]
        typed = [
            (rng.choice(lefts), keys)
            for _ in range(100)
            for keys in ways_to_type(rng, [toneless(s) for s in rng.choices(syllables, k=rng.randint(1, 5))])
        ]
        ties = self.check(table, {
            "chars": [(char, syl) for char in alphabet for syl in rng.sample(syllables, 3)],
            "syllable_beam": 7,
            "prefix_beam": 11,
            "counts": texts,
            "logps": [(text, rng.choice(lefts)) for text in texts],
            "typed": typed,
        })
        self.assertGreater(ties, 100)

    @unittest.skipUnless(os.path.exists(NGRAM), "needs the PTT table")
    def test_the_ptt_table(self):
        from engine.lexicon import Lexicon, is_traditional
        from engine.personal import PersonalModel

        # The characters of engine.ngram.load_parts, for a user with no counts.
        lexicon = Lexicon(PersonalModel(str(self.folder / "personal.json")))
        chars = [
            (char, syl)
            for char, readings in lexicon.readings.items()
            if len(char) == 1 and is_traditional(char)
            for (syl,) in readings
            if lexicon.reading_in_use(char, syl)
        ]
        chars += [(char, syl) for char, syls in tuning.STANDALONE_READINGS.items() for syl in syls]
        syllable_of = {char: toneless(syl) for char, syl in reversed(chars)}

        rng = random.Random(2)
        with open(os.path.join(MODERN, "test.txt"), encoding="utf-8") as f:
            clauses = [line for line in f.read().split() if all(char in syllable_of for char in line)]
        texts = [clause[:12] for clause in rng.sample(clauses, 5000)]
        typed = []
        for clause in rng.sample([clause for clause in clauses if len(clause) >= 4], 250):
            left = clause[: rng.randint(0, 2)]
            read = clause[len(left):][: rng.randint(1, 8)]
            typed += [(left, keys) for keys in ways_to_type(rng, [syllable_of[char] for char in read])]
        self.check(Path(NGRAM), {
            "chars": chars,
            "counts": [text[:n] for text in texts for n in (1, 2, 3)],
            "logps": [(text[2:], text[:2]) for text in texts] + [(text, "") for text in texts],
            "typed": typed,
        })


if __name__ == "__main__":
    unittest.main()
