"""Unit tests for v0.7.0 engine upgrades (all 5 feature-flagged pillars)."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "zhiyin"))

import engine as eg  # noqa: E402
from engine import tuning  # noqa: E402
from engine.mixed import raw_keys_to_zhuyin  # noqa: E402


def _has_runtime_data() -> bool:
    return os.path.exists(os.path.join(ROOT, "data/mcbopomofo/BPMFBase.txt"))


@unittest.skipUnless(_has_runtime_data(), "runtime lexicon/model data absent")
class TestV070Upgrades(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.engine = eg.Engine(
            personal=eg.PersonalModel(os.path.join(cls._tmpdir.name, "personal.json"))
        )

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def setUp(self):
        # Reset flags to defaults before each test
        tuning.BPE_TOKEN_HEALING = True
        tuning.CONTEXT_ENGLISH_BOOST = True
        tuning.SURPRISE_TYPO_RESCUE = True
        tuning.EXACT_SYLLABLE_PRIOR = True

    def test_p1_bpe_cross_commit_token_healing(self):
        """Pillar 1: Splitting a multi-char BPE word across commits must still
        rank the natural continuation #1 via exact Bayes token healing."""
        cases = [
            ("眼", "ㄐㄧㄥˉ", "睛"),
            ("可以，同", "ㄕˊ", "時"),
            ("這真的是多", "ㄧˋ", "益"),
            ("先以這個方案為", "ㄓㄨㄥˋ", "重"),
        ]
        for ctx, syms, want in cases:
            self.engine.set_context(ctx)
            cands, _ = self.engine.rank(list(syms))
            self.assertEqual(cands[0], want, f"ctx={ctx!r} {syms}: got {cands[:4]}, expected {want}")

        # Multi-syllable abbreviated join after a healable CJK context tail must
        # never trigger KeyError between LmJoiner._eval_prefixes and score_cached.
        self.engine.set_context("可以，同")
        cands_join, _ = self.engine.rank(list("ㄕㄐㄧㄐㄅㄨ"))
        self.assertTrue(len(cands_join) > 0)

    def test_p2_context_english_and_cli_flags(self):
        """Pillar 2: Neutral <|commit|> + context-aware English lets `arm` win
        after trailing space while keeping `滅絕` in pure Chinese context, and
        supports `--flag` CLI tokens."""
        self.engine.set_context("你可以先跑在 ")
        cands, _ = self.engine.rank(raw_keys_to_zhuyin("arm"), raw_keys="arm")
        self.assertEqual(cands[0], "arm", f"Expected arm #1 after space, got {cands[:4]}")

        self.engine.set_context("世界即將")
        cands_zh, _ = self.engine.rank(raw_keys_to_zhuyin("arm"), raw_keys="arm")
        self.assertEqual(cands_zh[0], "滅絕", f"Expected 滅絕 #1 in Chinese ctx, got {cands_zh[:4]}")

        self.engine.set_context("我們執行 brew install ")
        cands_flag, _ = self.engine.rank(raw_keys_to_zhuyin("--cask"), raw_keys="--cask")
        self.assertEqual(cands_flag[0], "--cask", f"Expected --cask #1, got {cands_flag[:4]}")

    def test_p3_surprise_typo_and_cross_boundary_final_reorder(self):
        """Pillar 3: Rescues high-surprise adjacent-key typos and cross-boundary
        initial-final transpositions without hijacking normal abbreviations."""
        self.engine.set_context("我們的這套控制系統還")
        cands1, _ = self.engine.rank(list("ㄩㄑㄝㄕㄇㄣ"))
        self.assertEqual(cands1[0], "缺什麼", f"got {cands1[:5]}")

        self.engine.set_context("裡面我要")
        cands2, _ = self.engine.rank(list("ㄗㄇㄣ"))
        self.assertEqual(cands2[0], "怎麼", f"got {cands2[:5]}")

        self.engine.set_context("我覺得其他")
        cands3, _ = self.engine.rank(list("ㄅㄧㄈ"))
        self.assertEqual(cands3[0], "地方", f"got {cands3[:5]}")

        # Normal abbreviations must remain untouched
        self.engine.set_context("")
        cands_abbr, _ = self.engine.rank(list("ㄨㄇ"))
        self.assertEqual(cands_abbr[0], "我們")

    def test_p5_exact_syllable_prior_on_mixed_partial_tone(self):
        """Pillar 5: On mixed partial-tone inputs, exact syllables beat partial
        prefix abbreviations (ㄋㄧ -> 你 over 年)."""
        self.engine.set_context("")
        cands, _ = self.engine.rank(list("ㄋㄧㄍㄞˇㄏㄠ"))
        self.assertEqual(cands[0], "你改好", f"got {cands[:4]}")

    def test_mid_sentence_abbreviation_in_mostly_full_sentence(self):
        """Casually abbreviating one syllable mid-sentence (ㄇㄟㄧ for 沒有) must
        not suffer a -20 nat cliff against exact-syllable 沒一/每一, while exact
        phrases (每一個人 / 每一天) remain intact."""
        self.engine.set_context("我們的 token 還蠻多的 ")
        c1, _ = self.engine.rank(list("ㄍㄣㄇㄛㄒㄧㄥㄇㄟㄧㄍㄨㄢㄌㄧㄢㄉㄜㄎㄜㄧ"))
        self.assertEqual(c1[0], "跟模型沒有關聯的可以", f"got {c1[:5]}")

        self.engine.set_context("")
        c2, _ = self.engine.rank(list("ㄨㄛㄐㄩㄝㄉㄜㄓㄜㄍㄜㄨㄣㄊㄧㄇㄟㄧㄅㄢㄈㄚㄐㄧㄝㄐㄩㄝ"))
        self.assertEqual(c2[0], "我覺得這個問題沒有辦法解決", f"got {c2[:5]}")

        c3, _ = self.engine.rank(list("ㄇㄟㄧㄍㄜㄖㄣ"))
        self.assertEqual(c3[0], "每一個人", f"got {c3[:4]}")
        c4, _ = self.engine.rank(list("ㄇㄟㄧㄊㄧㄢ"))
        self.assertEqual(c4[0], "每一天", f"got {c4[:4]}")

    def test_dag_join_prefix_cache_eviction_no_keyerror(self):
        """When lm._prefix_lp is at capacity (_MAX_PREFIX_CACHE), dag_join must
        protect active parent prefixes in keep so _eval_prefixes never evicts
        a prefix right before lookup."""
        lm = self.engine.lm
        orig_cap = lm._MAX_PREFIX_CACHE
        try:
            self.engine.set_context("今天")
            # Tight cap forces eviction on every _eval_prefixes call inside dag_join.
            lm._MAX_PREFIX_CACHE = 32
            for zh in (
                "ㄨㄛㄇㄣㄧㄠㄑㄩㄔㄈㄢ",
                "ㄊㄚㄇㄣㄕㄨㄛㄓㄜㄍㄜㄏㄣㄏㄠ",
                "ㄐㄧㄣㄊㄧㄢㄊㄧㄢㄑㄧㄓㄣㄉㄜㄏㄣㄏㄠ",
            ):
                ranked, _ = self.engine.rank(list(zh))
                self.assertTrue(ranked, f"empty ranking for {zh}")
        finally:
            lm._MAX_PREFIX_CACHE = orig_cap


if __name__ == "__main__":
    unittest.main()
