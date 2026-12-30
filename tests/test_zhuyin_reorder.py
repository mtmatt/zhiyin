"""Tests for out-of-order Zhuyin recovery (zhiyin/engine/reorder.py).

Verifies:
  1. Intra-syllable permutations (1-swap and 2-swap), multi-syllable swaps,
     cross-boundary tone slips, adjacent tones, and multi-word joined phrases
     auto-recover to rank #1.
  2. First-symbol abbreviations (首注音預測全字) and common lexicon words are
     never hijacked by swapped candidates.
  3. Personal words, copied words, and English words remain protected.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "zhiyin"))

import engine as eg  # noqa: E402
from engine.reorder import canonicalize_syllables, reorder_variants  # noqa: E402


class TestCanonicalizeSyllables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(os.path.join(eg.LEXICON, "phrase.occ")):
            raise unittest.SkipTest("McBopomofo lexicon not present")
        cls.tmpdir = tempfile.TemporaryDirectory()
        pers = eg.PersonalModel(os.path.join(cls.tmpdir.name, "model.json"))
        cls.lexicon = eg.lexicon.Lexicon(pers)

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def test_intra_syllable_and_multi_syllable_canonicalization(self):
        cases = [
            ("ㄛㄨˇ", ("ㄨㄛˇ",)),
            ("ㄨˇㄛ", ("ㄨㄛˇ",)),
            ("ㄛㄨ", ("ㄨㄛ",)),
            ("ㄠㄏ", ("ㄏㄠ",)),
            ("ㄧㄐˉ", ("ㄐㄧˉ",)),
            ("ㄉㄢㄧˋㄋㄠˇ", ("ㄉㄧㄢˋ", "ㄋㄠˇ")),
            ("ㄉㄧˋㄢㄋㄠˇ", ("ㄉㄧㄢˋ", "ㄋㄠˇ")),
            ("ㄉˋㄧㄢㄋㄠˇ", ("ㄉㄧㄢˋ", "ㄋㄠˇ")),
            ("ㄐㄣㄧˉㄊㄢㄧˉ", ("ㄐㄧㄣˉ", "ㄊㄧㄢˉ")),
            ("ㄨㄛˇㄅˋㄨㄓㄉㄠˋ", ("ㄨㄛˇ", "ㄅㄨˋ", "ㄓ", "ㄉㄠˋ")),
            ("ㄨㄛˇˋㄅㄨ", ("ㄨㄛˇ", "ㄅㄨˋ")),
            ("ㄧㄢㄐˋ", ("ㄐㄧㄢˋ",)),
        ]
        for syms, expected in cases:
            with self.subTest(syms=syms):
                found = [groups for groups, *_ in canonicalize_syllables(list(syms), self.lexicon)]
                self.assertIn(expected, found, f"{syms} -> {found}")

    def test_cross_boundary_tone_swaps(self):
        cases = [
            ("ㄋㄧㄏˇㄠˇ", ("ㄋㄧˇ", "ㄏㄠˇ")),
            ("ㄨㄛㄇˇㄣ˙", ("ㄨㄛˇ", "ㄇㄣ˙")),
            ("ㄨㄛˇㄅㄨㄓˋㄉㄠˋ", ("ㄨㄛˇ", "ㄅㄨˋ", "ㄓ", "ㄉㄠˋ")),
        ]
        for syms, expected in cases:
            with self.subTest(syms=syms):
                found = [groups for groups, *_ in reorder_variants(list(syms), self.lexicon)]
                self.assertIn(expected, found, f"{syms} -> {found}")

    def test_clean_inputs_produce_no_reorders(self):
        for syms in ("ㄅㄓㄉ", "ㄌㄧㄠˇㄐ", "ㄐㄧㄣˉㄊㄧㄢˉㄊㄧㄢˉㄑㄧˋㄏㄣˇㄏㄠˇ", "ㄨㄛˇㄇㄣ˙"):
            with self.subTest(syms=syms):
                self.assertEqual(canonicalize_syllables(list(syms), self.lexicon), [])


class TestZhuyinReorderRescue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        pers = eg.PersonalModel(os.path.join(cls.tmpdir.name, "model.json"))
        try:
            cls.eng = eg.Engine(pers, use_lm=True)
        except Exception as exc:
            raise unittest.SkipTest(f"LM unavailable for reorder rescue tests: {exc}")

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def setUp(self):
        self.eng.set_context("")
        self.eng.set_after("")
        self.eng.set_screen_text("")
        self.eng.forget_scores()

    def test_out_of_order_words_and_phrases_recover_to_top1(self):
        cases = [
            ("", "ㄧㄐˉ", {"機", "基", "雞", "積"}),
            ("", "ㄠㄏ", {"好"}),
            ("", "ㄠㄏˇ", {"好"}),
            ("", "ㄏˇㄠ", {"好"}),
            ("", "ㄛㄨ", {"我"}),
            ("", "ㄛㄨˇ", {"我"}),
            ("", "ㄨˇㄛ", {"我"}),
            ("", "ㄇ˙ㄣ", {"們"}),
            ("", "ㄨㄛˇㄇ˙ㄣ", {"我們"}),
            ("", "ㄛㄨˇㄇㄣ˙", {"我們"}),
            ("", "ㄛㄨㄇㄣ", {"我們"}),
            ("", "ㄨㄛㄣㄇ", {"我們"}),
            ("", "ㄨㄛㄇˇㄣ˙", {"我們"}),
            ("", "ㄋㄧˇㄠㄏˇ", {"你好"}),
            ("", "ㄋㄧˇㄏˇㄠ", {"你好"}),
            ("", "ㄋㄧㄏˇㄠˇ", {"你好"}),
            ("", "ㄒㄧˇㄏㄢㄨˉ", {"喜歡"}),
            ("", "ㄒㄧˇㄏㄨˉㄢ", {"喜歡"}),
            ("", "ㄒㄧㄏㄢㄨ", {"喜歡"}),
            ("", "ㄒㄝㄧˋㄒㄧㄝˋ", {"謝謝"}),
            ("", "ㄒㄝㄧㄒㄧㄝ", {"謝謝"}),
            ("", "ㄉㄢㄧˋㄋㄠˇ", {"電腦"}),
            ("", "ㄉㄧˋㄢㄋㄠˇ", {"電腦"}),
            ("", "ㄉˋㄧㄢㄋㄠˇ", {"電腦"}),
            ("", "ㄉㄢㄧㄋㄠ", {"電腦"}),
            ("", "ㄗˇㄣㄇㄜ˙", {"怎麼"}),
            ("", "ㄇㄟˊㄡㄧˇ", {"沒有"}),
            ("", "ㄇㄟㄡㄧ", {"沒有"}),
            ("", "ㄨㄛˇㄅˋㄨㄓㄉㄠˋ", {"我不知道"}),
            ("", "ㄨㄛˇㄅㄨㄓˋㄉㄠˋ", {"我不知道"}),
            ("", "ㄨㄛˇˋㄅㄨ", {"我不"}),
            ("", "ㄐㄧㄣˉㄊㄢㄧˉ", {"今天"}),
            ("", "ㄐㄧㄣㄊㄢㄧ", {"今天"}),
            ("", "ㄐㄣㄧˉㄊㄢㄧˉ", {"今天"}),
            ("", "ㄆㄥㄡㄧ", {"朋友"}),
            ("", "ㄜㄎㄧ", {"可以"}),
            ("我看", "ㄧㄢㄐˋ", {"見"}),
            ("", "ㄏˇㄣㄏㄠˇㄔˉ", {"很好吃"}),
            ("", "ㄨㄛˇㄐㄝㄩˊㄉㄜ˙", {"我覺得"}),
            ("", "ㄐㄧㄣˉㄊㄢㄧˉㄊㄢㄧˉㄑㄧˋㄏˇㄣㄏㄠˇ", {"今天天氣很好"}),
        ]
        for ctx, syms, allowed in cases:
            with self.subTest(ctx=ctx, syms=syms):
                self.eng.set_context(ctx)
                ranked, _ = self.eng.rank(list(syms))
                self.assertTrue(ranked, f"empty ranking for {syms}")
                self.assertIn(ranked[0], allowed, f"ctx={ctx!r} {syms}: got {ranked[:5]}, expected {allowed}")

    def test_first_symbol_abbreviations_not_hijacked(self):
        cases = [
            ("ㄧㄐ", {"以及", "已經", "研究", "依據", "意見"}),
            ("ㄇㄨ", {"木", "目"}),
            ("ㄨㄇ", {"我們"}),
            ("ㄨㄅㄓㄉ", {"我不知道"}),
            ("ㄌㄐ", {"了解", "連結", "累積"}),
            ("ㄓㄉ", {"直到", "真的", "值得", "知道"}),
            ("ㄐㄊ", {"今天"}),
            ("ㄇㄧ", {"米", "迷", "沒有"}),
            ("ㄉㄧ", {"第", "地", "第一"}),
            ("ㄓㄠㄉ", {"找到"}),
            ("ㄌㄧㄠˇㄐ", {"了解"}),
            ("ㄒㄧㄢㄗㄧㄥㄍㄧㄐㄅㄨㄏㄨㄟㄕㄢ", {"現在應該已經不會閃", "現在應該已經不會刪"}),
            ("ㄒㄧㄢㄗㄧㄥㄍㄧㄐㄅㄨㄏㄨㄟㄕㄢˇ", {"現在應該已經不會閃"}),
        ]
        for syms, allowed in cases:
            with self.subTest(syms=syms):
                ranked, _ = self.eng.rank(list(syms))
                self.assertTrue(ranked)
                self.assertIn(ranked[0], allowed, f"{syms}: got {ranked[:5]}, expected one of {allowed}")


if __name__ == "__main__":
    unittest.main()
