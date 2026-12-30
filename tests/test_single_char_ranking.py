"""Regression tests for Plan C: slot-preserving traditional single-character
ordering ONLY on complete toned single syllables (`has_tone(typed)`) with no
CJK left context.

Covers all Carbon audit invariants across both Motif-0.1B and Tone-30M:
  - 100% bit-for-bit no-op on ALL untoned inputs (2-key abbreviations & 2-letter English)
  - Everyday toned single-char order + polyphone protection (ㄉㄧˋ, ㄇㄛˋ, ㄅㄚˋ)
  - VARIANT_CLASSES preservation (0 flips, including 「 + ㄌㄧˇ -> 裡 ahead of 里)
  - Personalization cross-page boundary immunity (0 #8 < #9 inversions)
  - COMMIT_TOP == 0 compatibility
  - 2-token character statelessness across repeated calls
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "zhiyin"))

import engine as eg  # noqa: E402
from engine.ranking import Ranking  # noqa: E402


class TestPlanCTonedSingleCharRanking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engines = []
        candidates = [
            ("Zhiyin-2.1-Motif", ROOT / "data/models/zhiyin-2.1-motif-0.1b-mlx-8bit"),
            ("Zhiyin-2.1-Tone30M", ROOT / "data/models/zhiyin-2.1-tone-30m-mlx-8bit"),
            ("Zhiyin-2-Motif-0.1B", ROOT / "data/models/zhiyin-2-motif-0.1b-mlx-8bit"),
        ]
        for name, path in candidates:
            if path.is_dir():
                pers = eg.PersonalModel(os.devnull + ".none")
                cls.engines.append((name, eg.Engine(pers, model_id=str(path))))
        if not cls.engines:
            raise unittest.SkipTest("No MLX models present for single-char test")

    def setUp(self):
        eg.tuning.SINGLE_CHAR_POLISH = True
        for _, eng in self.engines:
            eng.set_context("")
            eng.set_after("")
            eng.set_screen_text("")
            eng.forget_scores()

    def test_untoned_inputs_are_bit_for_bit_unchanged(self):
        # Plan C only activates when an explicit tone mark is typed.
        untoned = ["ㄒㄧㄥ", "ㄐㄧ", "ㄒㄧ", "ㄊㄧ", "ㄉㄧ", "ㄅㄧ", "ㄌㄩ", "ㄍㄨ", "ㄕㄨ", "ㄗㄨ", "ㄇㄧ"]
        for name, eng in self.engines:
            for ctx in ("", "「"):
                for syl in untoned:
                    eng.set_context(ctx)
                    eg.tuning.SINGLE_CHAR_POLISH = False
                    eng.forget_scores()
                    r_off, _ = eng.rank(list(syl))
                    eg.tuning.SINGLE_CHAR_POLISH = True
                    eng.forget_scores()
                    r_on, _ = eng.rank(list(syl))
                    self.assertEqual(r_on[:9], r_off[:9], f"{name} ctx={ctx!r} {syl}: off={r_off[:6]} on={r_on[:6]}")

    def test_toned_everyday_single_chars_and_polyphones(self):
        for name, eng in self.engines:
            eng.set_context("")
            for syl, expected_top1 in [
                ("ㄒㄧㄥˊ", "行"),
                ("ㄒㄧㄥˉ", "星"),
                ("ㄕˊ", "時"),
                ("ㄔㄥˊ", "成"),
                ("ㄉㄧㄢˋ", "電"),
                ("ㄉㄨˉ", "都"),
                ("ㄐㄧㄚˉ", "家"),
                ("ㄅㄚˋ", "爸"),
                ("ㄏㄠˇ", "好"),
                ("ㄉㄨㄟˋ", "對"),
                ("ㄋㄚˇ", "哪"),
                ("ㄋㄚˋ", "那"),
                ("ㄋㄟˇ", "哪"),
                ("ㄋㄟˋ", "內"),
            ]:
                ranked, _ = eng.rank(list(syl))
                self.assertEqual(ranked[0], expected_top1, f"{name} {syl}: {ranked[:6]}")

            # Explicit 3rd-tone 哪 compounds must never lose to archaic 3rd-tone 那
            # readings in McBopomofo, while habitual neutral-tone base tones stay intact.
            for syms, expected_top1 in [
                ("ㄋㄚˇㄅㄧㄢˉ", "哪邊"),
                ("ㄋㄚˇㄧㄤˋ", "哪樣"),
                ("ㄋㄚˇㄍㄜ˙", "哪個"),
                ("ㄋㄚˇㄒㄧㄝˉ", "哪些"),
                ("ㄋㄚˇㄕˊㄏㄡˋ", "哪時候"),
                ("ㄋㄚˋㄅㄧㄢˉ", "那邊"),
                ("ㄋㄚˋㄧㄤˋ", "那樣"),
                ("ㄋㄚˋㄍㄜ˙", "那個"),
                ("ㄓㄜˋㄍㄜˋ", "這個"),
                ("ㄗㄨㄛˋㄗㄞˋㄋㄚˋㄅㄧㄢˉ", "坐在那邊"),
                ("ㄧˇㄑㄧㄢˊㄋㄚˋㄧㄤˋ", "以前那樣"),
                ("ㄐㄧˋㄉㄜˊㄋㄚˋㄕˊ", "記得那時"),
                ("ㄕㄤˋㄇㄧㄢˋㄋㄚˋㄆㄧㄢˉ", "上面那篇"),
                ("ㄉㄚˋㄌㄨˋㄋㄚˋㄅㄧㄢˉ", "大陸那邊"),
            ]:
                ranked, _ = eng.rank(list(syms))
                self.assertEqual(ranked[0], expected_top1, f"{name} {syms}: {ranked[:6]}")

            # Untoned ㄋㄟ after 在 must stay 內 (never hijacked by 哪=ㄋㄟˇ).
            eng.set_context("包括台灣在")
            r_nei, _ = eng.rank(list("ㄋㄟ"))
            self.assertEqual(r_nei[0], "內", f"{name} 包括台灣在+ㄋㄟ: {r_nei[:6]}")
            eng.set_context("")

            # Polyphone protection: 的 stays behind 第 & 地 on ㄉㄧˋ; 沒 stays behind 末 & 莫 on ㄇㄛˋ.
            r_di, _ = eng.rank(list("ㄉㄧˋ"))
            self.assertIn(r_di[0], ("第", "地"), f"{name} ㄉㄧˋ: {r_di[:6]}")
            self.assertLess(r_di.index("第"), r_di.index("的"), f"{name} ㄉㄧˋ: {r_di[:6]}")
            self.assertLess(r_di.index("地"), r_di.index("的"), f"{name} ㄉㄧˋ: {r_di[:6]}")

            r_mo, _ = eng.rank(list("ㄇㄛˋ"))
            self.assertIn(r_mo[0], ("末", "莫"), f"{name} ㄇㄛˋ: {r_mo[:6]}")
            if "沒" in r_mo[:8]:
                self.assertLess(r_mo.index("末"), r_mo.index("沒"), f"{name} ㄇㄛˋ: {r_mo[:6]}")

            # With CJK left context, Plan C must NOT fire.
            eng.set_context("看這顆")
            r_ctx, _ = eng.rank(list("ㄒㄧㄥˉ"))
            self.assertEqual(r_ctx[0], "星")

    def test_variant_classes_preserved_on_toned_singles(self):
        # 裡 must stay ahead of both 李 and 里 on ㄌㄧˇ under "" and "「" across all models,
        # and tail variant siblings in ranked[top_n:] stay strictly below their canonical rep.
        for name, eng in self.engines:
            for ctx in ("", "「"):
                eng.set_context(ctx)
                r, _ = eng.rank(list("ㄌㄧˇ"))
                self.assertIn("裡", r[:4], f"{name} ctx={ctx!r} ㄌㄧˇ: {r[:6]}")
                self.assertLess(r.index("裡"), r.index("李"), f"{name} ctx={ctx!r} ㄌㄧˇ: {r[:6]}")
                if "里" in r[:9]:
                    self.assertLess(r.index("裡"), r.index("里"), f"{name} ctx={ctx!r} ㄌㄧˇ: {r[:6]}")

            # Check tail variant synchronization on "「" + ㄩˋ (欲 vs 慾) and "「" + ㄨㄟˋ (餵 vs 喂).
            for syms, canon, var in [("ㄩˋ", "欲", "慾"), ("ㄨㄟˋ", "餵", "喂")]:
                eng.set_context("「")
                slist = list(syms)
                costs = eng.candidates(slist)
                rk = Ranking(eng, slist, costs)
                ranked = rk.order()
                if canon in ranked and var in ranked:
                    self.assertLess(ranked.index(canon), ranked.index(var), f"{name} {syms}: {ranked[:10]}")
                    w_c = rk._word_logp(canon, bounds=False)
                    w_v = rk._word_logp(var, bounds=False)
                    if w_c is not None and w_v is not None:
                        self.assertGreater(w_c, w_v, f"{name} {syms} _word_logp inversion: {canon}={w_c} <= {var}={w_v}")

    def test_personal_pick_cross_page_no_slot_inversion(self):
        # Picking a low-rank single char (rank >= 10) must NOT enter `_single_override`
        # or drag its low raw `_word_logp` into slots to invert #8 below #9.
        syls = ["ㄌㄧˋ", "ㄒㄧㄥˊ", "ㄔㄥˊ", "ㄉㄧㄢˋ", "ㄕㄨˋ", "ㄐㄧㄚˉ", "ㄇㄛˋ"]
        for name, eng in self.engines:
            eng.set_context("")
            for s in syls:
                syl = list(s)
                base, _ = eng.rank(syl)
                low_chars = [w for w in base[9:] if len(w) == 1]
                if not low_chars:
                    continue
                low_char = low_chars[0]
                typed = "".join(syl)
                try:
                    for picks in (1, 3, 5):
                        eng.personal.picks[typed] = {low_char: picks}
                        eng.forget_scores()
                        costs = eng.candidates(syl)
                        r = Ranking(eng, syl, costs)
                        ranked = r.order()
                        self.assertNotIn(
                            low_char,
                            r._single_override,
                            f"{name} {s} picks={picks}: low-rank picked char {low_char} leaked into _single_override",
                        )
                        unpicked_head = [w for w in ranked[:8] if w != low_char]
                        if unpicked_head and len(ranked) > 8 and ranked[8] != low_char:
                            k_last_in = r.key(unpicked_head[-1], bounds=False)
                            k_next = r.key(ranked[8], bounds=False)
                            self.assertGreaterEqual(
                                k_last_in,
                                k_next,
                                f"{name} {s} picks={picks}: #8 {unpicked_head[-1]}={k_last_in} < #9 {ranked[8]}={k_next}",
                            )
                finally:
                    eng.personal.picks.pop(typed, None)

    def test_commit_top_zero_compatibility(self):
        name, eng = self.engines[0]
        old_ct = eg.tuning.COMMIT_TOP
        try:
            eg.tuning.COMMIT_TOP = 0
            eng.set_context("")
            for syl, expected in [("ㄕˊ", "時"), ("ㄔㄥˊ", "成"), ("ㄉㄧㄢˋ", "電"), ("ㄒㄧㄥˊ", "行")]:
                eng.forget_scores()
                r, _ = eng.rank(list(syl))
                self.assertEqual(r[0], expected, f"{name} COMMIT_TOP=0 {syl}: {r[:6]}")
        finally:
            eg.tuning.COMMIT_TOP = old_ct

    def test_stateless_repeated_ranking_on_two_token_chars(self):
        for name, eng in self.engines:
            for syl in ("ㄇㄥˊ", "ㄙㄨㄟˋ", "ㄐㄩㄢˋ", "ㄎㄜˉ", "ㄒㄧㄥˊ", "ㄌㄧˇ"):
                eng.set_context("")
                eng.forget_scores()
                r1, _ = eng.rank(list(syl))
                r2, _ = eng.rank(list(syl))
                self.assertEqual(r1[:9], r2[:9], f"{name} stateful drift on {syl}: {r1[:9]} vs {r2[:9]}")


if __name__ == "__main__":
    unittest.main()
