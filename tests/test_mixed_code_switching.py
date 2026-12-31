"""Unit & integration tests for space-delimited mixed Chinese-English input
(zhiyin/engine/mixed.py, candidates.py, ngram.py, ranking.py, ime/server.py)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "zhiyin"), str(ROOT / "ime")):
    if p not in sys.path:
        sys.path.insert(0, p)

import engine as eg  # noqa: E402
from engine.mixed import (  # noqa: E402
    _casing_options,
    cjk_runs,
    is_mixed_cjk_latin,
    join_pangu,
    mixed_candidates,
    parse_mixed_segments,
    raw_keys_to_zhuyin,
)
from engine.zhuyin import DACHEN  # noqa: E402
from server import Service  # noqa: E402


def _keys_to_symbols(raw: str) -> list[str]:
    """Simulate macOS InputController mapping raw keys to symbols (preserving
    uppercase Shift letters and _@: literally)."""
    return [DACHEN.get(ch, ch) for ch in raw]


class TestMixedHelpers(unittest.TestCase):
    def test_pangu_spacing_rules(self):
        self.assertEqual(join_pangu(join_pangu("我用", "GPU"), "訓練"), "我用 GPU 訓練")
        self.assertEqual(join_pangu("我用 GPU", "。"), "我用 GPU。")
        self.assertEqual(join_pangu("這段 code", "，"), "這段 code，")
        self.assertEqual(join_pangu("把", join_pangu("git", "branch")), "把 git branch")
        self.assertEqual(join_pangu("GPU", "記憶體"), "GPU 記憶體")

    def test_is_mixed_and_cjk_runs(self):
        self.assertTrue(is_mixed_cjk_latin("我用 GPU 訓練"))
        self.assertTrue(is_mixed_cjk_latin("買 iPhone 17"))
        self.assertFalse(is_mixed_cjk_latin("今天天氣真好"))
        self.assertFalse(is_mixed_cjk_latin("git status"))
        self.assertEqual(cjk_runs("這段 code 有 bug"), ["這段", "有"])

    def test_casing_options_alnum_with_alpha(self):
        # Regression guard for _ALNUM_WITH_ALPHA_RE in _casing_options()
        base = {"locked_case": False, "personal_forms": {}, "ctx_forms": {}}
        self.assertEqual(_casing_options({**base, "raw": "m4"}), ["m4", "M4"])
        self.assertEqual(_casing_options({**base, "raw": "q3"}), ["q3", "Q3"])
        self.assertEqual(_casing_options({**base, "raw": "gpt4"}), ["gpt4", "Gpt4", "GPT4"])
        self.assertEqual(_casing_options({**base, "raw": "500mg"}), ["500mg", "500MG"])
        self.assertEqual(_casing_options({**base, "raw": "v0.4.0"}), ["v0.4.0"])


class TestMixedEngineNoLM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(os.path.join(eg.LEXICON, "phrase.occ")):
            raise unittest.SkipTest("McBopomofo lexicon not present")
        cls.personal = eg.PersonalModel(os.devnull + ".none")
        cls.eng = eg.Engine(cls.personal, use_lm=False)

    def setUp(self):
        self.eng.set_context("")
        self.eng.set_screen_text("")

    def test_toned_and_toneless_space_islands(self):
        # Toned: 我用 gpu 訓練 (ji3m/4 gpu vmp4xu04)
        segs = parse_mixed_segments("ji3m/4 gpu vmp4xu04", self.eng)
        self.assertIsNotNone(segs)
        self.assertEqual([s["kind"] for s in segs], ["zh", "en", "zh"])
        self.assertEqual(segs[1]["raw"], "gpu")

        # Toneless: 這段 code 有 bug (5k2j0 code u. bug)
        segs2 = parse_mixed_segments("5k2j0 code u. bug", self.eng)
        self.assertIsNotNone(segs2)
        self.assertEqual([s["kind"] for s in segs2], ["zh", "en", "zh", "en"])
        self.assertEqual([s["raw"] for s in segs2 if s["kind"] == "en"], ["code", "bug"])

    def test_tone1_single_and_double_space(self):
        # 今天 gpu 很慢: both single space after 天 (wu0 ) and double space (wu0  )
        for raw in ("rup wu0 gpu cp3a04", "rup wu0  gpu cp3a04"):
            segs = parse_mixed_segments(raw, self.eng)
            self.assertIsNotNone(segs, raw)
            self.assertEqual([s["kind"] for s in segs], ["zh", "en", "zh"], raw)
            self.assertEqual(segs[1]["raw"], "gpu")

    def test_shift_exact_case_universal_camelcase_and_alnum(self):
        cases = [
            ("ji3m/4 PyTorch vmp4xu04", "PyTorch"),
            ("a93 iPhone 17", "iPhone"),
            ("hk4 HbA1c gj456", "HbA1c"),
            ("f,42l4 macOS", "macOS"),
            ("rup su06 Q3", "Q3"),
            ("a93 M4 Pro", "M4"),
        ]
        for raw, expected_en in cases:
            segs = parse_mixed_segments(raw, self.eng)
            self.assertIsNotNone(segs, raw)
            en_tokens = [s["raw"] for s in segs if s["kind"] == "en"]
            self.assertIn(expected_en, en_tokens, raw)
            cands = mixed_candidates(self.eng, raw)
            self.assertTrue(any(expected_en in w for w, _ in cands), f"{raw} -> {cands}")

    def test_universal_structural_and_non_zhuyin_symbols(self):
        # snake_case, email, version, dotted filename, lowercase alnum casing options
        for raw, expected in [
            ("5k42j04 snake_case", "snake_case"),
            ("ru42l4 matt@gmail.com", "matt@gmail.com"),
            ("183 v0.4.0 2k7 llama.cpp", "v0.4.0"),
            ("ji3m/4 k8s 1j4gj3", "k8s"),
            ("a93 b12", "b12"),
        ]:
            cands = mixed_candidates(self.eng, raw)
            self.assertTrue(any(expected.lower() in w.lower() for w, _ in cands), f"{raw} -> {cands}")

    def test_open_vocabulary_non_dictionary_words(self):
        # Words not in standard English dictionaries: figma, valorant, omakase
        for raw, tok in [
            ("m/4 figma c84wj6", "figma"),
            ("j03g;4283 valorant", "valorant"),
            ("fm4t  omakase", "omakase"),
        ]:
            segs = parse_mixed_segments(raw, self.eng)
            self.assertIsNotNone(segs, raw)
            self.assertIn(tok, [s["raw"] for s in segs if s["kind"] == "en"])

    def test_dynamic_screen_and_clipboard_casing(self):
        # Screen has medical terms HbA1c and CT -> lowercase typing recovers exact casing
        self.eng.set_screen_text("這個病人的 HbA1c 跟 CT 報告正常")
        cands = mixed_candidates(self.eng, "hk4 hba1c ek ct")
        self.assertTrue(any("HbA1c" in w and "CT" in w for w, _ in cands), cands)

        # Clipboard has TypeScript -> lowercase typing recovers exact casing
        self.eng.boost_text("使用 TypeScript 開發前端")
        cands2 = mixed_candidates(self.eng, "m4 typescript d9 z8")
        self.assertTrue(any("TypeScript" in w for w, _ in cands2), cands2)

    def test_pure_chinese_zero_false_positives(self):
        # 今天天氣真好 (rup wu0 wu0 f45p cl3) has Tone-1 spaces and must NOT trigger mixed mode
        self.assertIsNone(parse_mixed_segments("rup wu0 wu0 f45p cl3", self.eng))
        # Normal toneless pure Chinese without spaces returns None immediately
        self.assertIsNone(parse_mixed_segments("ji3m4vmp4xu04", self.eng))
        # Abbreviated Chinese containing Dachen digit keys (1=ㄅ, 2=ㄉ) or consonant runs
        # immediately after an English word must stay Chinese, never hijacked as English alnum/open-vocab.
        segs = parse_mixed_segments("20g clone dksg1uvm2k", self.eng)
        self.assertIsNotNone(segs)
        self.assertEqual([(s["kind"], s["raw"]) for s in segs], [("zh", "20g"), ("en", "clone"), ("zh", "dksg1uvm2k")])
        segs2 = parse_mixed_segments("20g clone dksgcuvmul", self.eng)
        self.assertIsNotNone(segs2)
        self.assertEqual([(s["kind"], s["raw"]) for s in segs2], [("zh", "20g"), ("en", "clone"), ("zh", "dksgcuvmul")])

    def test_server_ipc_rank_accepts_raw_keys(self):
        svc = Service(self.eng, log_path=None, precompute=False)
        try:
            raw = "ji3m/4 PyTorch vmp4xu04"
            reply = svc.handle({
                "op": "rank",
                "symbols": "".join(_keys_to_symbols(raw)),
                "raw_keys": raw,
                "context": "",
            })
            self.assertTrue(reply["ok"])
            self.assertTrue(any("PyTorch" in c for c in reply["candidates"]), reply["candidates"][:5])
        finally:
            svc.stop_background()


class TestMixedWithRealLM(unittest.TestCase):
    """End-to-end mixed code-switching test on real Zhiyin-2.1 0.1B MLX LM."""

    @classmethod
    def setUpClass(cls):
        staged = ROOT / "data/models/zhiyin-2.1-motif-0.1b-mlx-8bit"
        if not staged.is_dir():
            staged = ROOT / "data/models/zhiyin-2-motif-0.1b-mlx-8bit"
        if not staged.is_dir():
            raise unittest.SkipTest("Zhiyin-2.1 MLX model not present")
        cls.personal = eg.PersonalModel(os.devnull + ".none")
        cls.eng = eg.Engine(cls.personal, model_id=str(staged))

    def test_real_lm_mixed_sentences_and_casing(self):
        self.eng.set_context("")
        self.eng.set_screen_text("")

        # 1. Toned mixed with LM-driven casing: 我用 GPU 訓練
        raw1 = "ji3m/4 gpu vmp4xu04"
        ranked1, _ = self.eng.rank(_keys_to_symbols(raw1), raw_keys=raw1)
        self.assertTrue(ranked1, "empty candidates")
        self.assertEqual(ranked1[0], "我用 GPU 訓練", ranked1[:5])

        # 2. Shift exact camelCase: 我用 PyTorch 訓練
        raw2 = "ji3m/4 PyTorch vmp4xu04"
        ranked2, _ = self.eng.rank(_keys_to_symbols(raw2), raw_keys=raw2)
        self.assertEqual(ranked2[0], "我用 PyTorch 訓練", ranked2[:5])

        # 3. Toneless mixed with multiple English islands: 這段 code 有 bug
        raw3 = "5k2j0 code u. bug"
        ranked3, _ = self.eng.rank(_keys_to_symbols(raw3), raw_keys=raw3)
        self.assertTrue(any("code" in c.lower() and "bug" in c.lower() for c in ranked3[:3]), ranked3[:5])

        # 4. Pure Chinese regression guard: 今天天氣真好
        raw4 = "rup wu0 wu0 f45p cl3"
        ranked4, _ = self.eng.rank(_keys_to_symbols(raw4), raw_keys=raw4)
        self.assertEqual(ranked4[0], "今天天氣真好", ranked4[:5])

        # 5. Regression guard: Dachen `.` (ㄡ) and `/` (ㄥ) + abbreviated syllables
        #    must NEVER be misclassified as English dotted/slashed tech compounds!
        #    (a) 不過至少我們的 English 已經有比較好了 (`uru/u.1urulclx` has `/` and `.` and trailing `ㄌ`)
        raw5 = "1jeji454gljiap2k7 english uru/u.1urulclx"
        ranked5, _ = self.eng.rank(_keys_to_symbols(raw5), raw_keys=raw5)
        self.assertEqual(ranked5[0], "不過至少我們的 English 已經有比較好了", ranked5[:5])

        #    (b) 你還可以修一下這個 bug (`suc9dkuvu.uv5ke` has `.` and abbreviated `ㄒ`/`ㄍ`)
        raw6 = "suc9dkuvu.uv5ke bug"
        ranked6, _ = self.eng.rank(_keys_to_symbols(raw6), raw_keys=raw6)
        self.assertEqual(ranked6[0], "你還可以修一下這個 bug", ranked6[:5])

        # 6. Regression guard: trailing Space (`ˉ`) typed right after a tone mark
        #    before starting an English word (e.g. `ㄋㄧㄅㄨㄏㄨㄟㄓˇㄨㄤˋˉ` or `ㄐㄧㄣˉㄊㄧㄢˉˉ`)
        #    must stay populated instead of returning [] and dumping raw Zhuyin!
        self.eng.set_context("「畢竟，")
        raw7_pre = "su1jcjo53j;4 "
        ranked7_pre, _ = self.eng.rank(_keys_to_symbols(raw7_pre), raw_keys=raw7_pre)
        self.assertTrue(ranked7_pre, "trailing space after tone must not yield empty candidates")
        self.assertEqual(ranked7_pre[0], "你不會指望", ranked7_pre[:5])

        raw7_full = "su1jcjo53j;4 Anthropic"
        ranked7_full, _ = self.eng.rank(_keys_to_symbols(raw7_full), raw_keys=raw7_full)
        self.assertEqual(ranked7_full[0], "你不會指望 Anthropic", ranked7_full[:5])

        self.eng.set_context("")
        raw8 = "rup wu0  "
        ranked8, _ = self.eng.rank(_keys_to_symbols(raw8), raw_keys=raw8)
        self.assertTrue(ranked8)
        self.assertEqual(ranked8[0], "今天", ranked8[:5])


if __name__ == "__main__":
    unittest.main()
