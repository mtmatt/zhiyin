"""evals/ux_metrics.py 的測試：計分、題目讀取、報告，以及（有資料時）真實引擎的煙霧測試。"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "evals"))
sys.path.insert(0, os.path.join(ROOT, "zhiyin"))

import ux_metrics as ux  # noqa: E402

I_AM_HERE = ux.UxCase("我在這", ("ㄨㄛˇ", "ㄗㄞˋ", "ㄓㄜˋ"))  # 聲調全打 9 鍵，不打聲調 6 鍵


class FakeLexicon:
    """只認得「我在」的詞庫。"""

    def words(self, text):
        return [text]

    def fair_reading(self, words):
        return ["ㄨㄛˇ", "ㄗㄞˋ"] if words == ["我在"] else None

    def last_word(self, context):
        return context[-2:] or None


class FakeEngine:
    """不論打什麼都排出同樣候選的引擎；記下每次排序時的前文和按鍵。"""

    def __init__(self, ranked):
        self.ranked = ranked
        self.context = ""
        self.prev = None
        self.calls = []

    def set_context(self, text, after=None):
        self.context = text

    def forget_scores(self):
        pass

    def rank(self, symbols):
        self.calls.append((self.context, self.prev, "".join(symbols)))
        return self.ranked, {"total": 5.0}


class TestAlignEdits(unittest.TestCase):
    def test_same_text_needs_no_edit(self):
        self.assertEqual(ux.align_edits("我在這", "我在這"), [])

    def test_wrong_characters_are_paired_in_order(self):
        self.assertEqual(ux.align_edits("我在那裡", "我再哪裡"), [("在", "再"), ("那", "哪")])

    def test_missing_and_extra_characters(self):
        self.assertEqual(ux.align_edits("我在這", "我這"), [("在", None)])
        self.assertEqual(ux.align_edits("我這", "我在這"), [(None, "在")])

    def test_nothing_typed_needs_every_character(self):
        self.assertEqual(ux.align_edits("我在", ""), [("我", None), ("在", None)])

    def test_variants_count_as_the_same_character_only_when_asked(self):
        self.assertEqual(ux.align_edits("台灣", "臺灣"), [("台", "臺")])
        self.assertEqual(ux.align_edits("台灣", "臺灣", ux.same_ignoring_variants), [])


class TestConfusions(unittest.TestCase):
    def test_known_confusions(self):
        for target, typed, name in (
            ("在", "再", "在／再"),
            ("得", "的", "的／得／地"),
            ("哪", "那", "哪／那"),
            ("嚐", "常", "常／嚐"),
        ):
            self.assertEqual(ux.confusion_of(target, typed), name)

    def test_other_errors(self):
        self.assertEqual(ux.confusion_of("在", "的"), ux.OTHER_CONFUSION)
        self.assertEqual(ux.confusion_of("在", None), ux.LENGTH_CONFUSION)
        self.assertEqual(ux.confusion_of(None, "在"), ux.LENGTH_CONFUSION)


class TestKeystrokes(unittest.TestCase):
    def test_typed_keys_per_style(self):
        typed = {style: ux.score_case(I_AM_HERE, style, ["我在這"], 1.0).typed_keys for style in ux.STYLES}
        self.assertEqual(typed, {"tones": 9, "full": 6, "butlast": 5, "first": 3})

    def test_first_tone_costs_the_space_key(self):
        sky = ux.UxCase("天", ("ㄊㄧㄢˉ",))
        self.assertEqual(ux.score_case(sky, "first", ["天"], 1.0).toned_keys, 4)

    def test_correction_keys(self):
        for rank, keys in ((0, 0), (1, 1), (3, 1), (4, 2), (8, 3), (None, 10)):
            self.assertEqual(ux.correction_keys(rank, toned_keys=9), keys, f"rank {rank}")


class TestSummarize(unittest.TestCase):
    def test_two_cases(self):
        right = ux.score_case(I_AM_HERE, "full", ["我在這"], 10.0)
        second_choice = ux.score_case(I_AM_HERE, "full", ["我再這", "我在這"], 20.0)
        summary = ux.summarize([right, second_choice])
        self.assertEqual(summary["chars"], 6)
        self.assertAlmostEqual(summary["edits_per_100_chars"], 100 / 6)
        self.assertEqual(summary["top1_pct"], 50)
        self.assertEqual(summary["top4_pct"], 100)
        self.assertAlmostEqual(summary["keys_saved_pct"], 100 * (1 - 12 / 18))
        self.assertAlmostEqual(summary["keys_saved_with_corrections_pct"], 100 * (1 - 13 / 18))
        self.assertEqual(summary["confusions"], {"在／再": 1})
        self.assertEqual(summary["common_edits"], [{"target": "在", "typed": "再", "count": 1}])

    def test_variant_spelling_is_right_except_in_the_strict_count(self):
        taiwan = ux.UxCase("台灣", ("ㄊㄞˊ", "ㄨㄢˉ"))
        summary = ux.summarize([ux.score_case(taiwan, "full", ["臺灣"], 1.0)])
        self.assertEqual(summary["top1_pct"], 100)
        self.assertEqual(summary["edits_per_100_chars"], 0)
        self.assertEqual(summary["strict_edits_per_100_chars"], 50)

    def test_no_candidates_at_all(self):
        summary = ux.summarize([ux.score_case(I_AM_HERE, "first", [], 1.0)])
        self.assertEqual(summary["edits_per_100_chars"], 100)
        self.assertEqual(summary["top4_pct"], 0)


class TestTypeCases(unittest.TestCase):
    case = ux.UxCase("我在", ("ㄨㄛˇ", "ㄗㄞˋ"), context="今天", prev="今天")

    def test_context_reaches_the_engine_only_when_asked(self):
        engine = FakeEngine(["我在"])
        ux.type_cases(engine, [self.case], "full", with_context=True)
        ux.type_cases(engine, [self.case], "full", with_context=False)
        self.assertEqual(engine.calls, [("今天", "今天", "ㄨㄛㄗㄞ"), ("", None, "ㄨㄛㄗㄞ")])

    def test_report_shows_the_two_metrics(self):
        results = ux.type_cases(FakeEngine(["我再", "我在"]), [self.case], "full", with_context=True)
        report = ux.render_report("測試", {"with_ctx": {"full": ux.summarize(results)}})
        self.assertIn("每 100 字修正次數", report)
        self.assertIn("| 不打聲調（`full`） | 50.0 |", report)
        self.assertIn("33.3%", report)  # 6 鍵省下 2 鍵
        self.assertIn("在→再 1 次", report)


class TestCases(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "cases.jsonl")

    def write_rows(self, *rows):
        with open(self.path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)

    def test_reading_is_optional(self):
        self.write_rows({"target": "我在"}, {"target": "他", "context": "今天", "reading": ["ㄊㄚˉ"]})
        cases = ux.read_jsonl_cases(self.path, FakeLexicon())
        self.assertEqual(cases[0].reading, ("ㄨㄛˇ", "ㄗㄞˋ"))
        self.assertEqual(cases[1], ux.UxCase("他", ("ㄊㄚˉ",), "今天", "今天"))

    def test_saved_cases_read_back_the_same(self):
        cases = [ux.UxCase("他", ("ㄊㄚˉ",), "今天", "今天")]
        ux.write_jsonl_cases(cases, self.path)
        self.assertEqual(ux.read_jsonl_cases(self.path, FakeLexicon()), cases)

    def test_bad_rows_name_their_line(self):
        for bad_row in (
            {"context": "沒有目標"},
            {"target": "他", "reading": ["ㄊㄚˉ", "ㄊㄚˉ"]},
            {"target": "他", "reading": ["ㄊㄚ"]},
            {"target": "他", "reading": ["ˇ"]},
            {"target": "他", "reading": ["abcˉ"]},
            {"target": "他", "reading": [1]},
            {"target": "他", "reading": "ㄊ"},
            {"target": "他", "context": 5, "reading": ["ㄊㄚˉ"]},
            {"target": "詞庫沒有"},
        ):
            self.write_rows({"target": "我在"}, bad_row)
            with self.assertRaisesRegex(SystemExit, "第 2 行"):
                ux.read_jsonl_cases(self.path, FakeLexicon())

    def test_tuning_set_is_refused(self):
        for name in ("dev180", "some/folder/dev180.jsonl"):
            with self.assertRaisesRegex(SystemExit, "dev180"):
                ux.load_cases(name)

    def test_personal_data_is_refused_under_any_spelling(self):
        folder = os.path.dirname(self.path)
        os.makedirs(os.path.join(folder, "data"))
        os.symlink(folder, os.path.join(folder, "data", "personal"))
        self.write_rows({"target": "我在"})
        for personal in (
            os.path.join(ROOT, "data", "personal", "messages.jsonl"),
            os.path.join(ROOT, "Data", "Personal", "messages.jsonl"),
            os.path.join(folder, "data", "personal", "cases.jsonl"),  # 連結指向別的資料夾
        ):
            with self.assertRaisesRegex(SystemExit, "個人資料"):
                ux.read_jsonl_cases(personal, FakeLexicon())
        model = os.path.join(folder, "model.json")
        with mock.patch.object(ux.eg, "PERSONAL", model), self.assertRaisesRegex(SystemExit, "個人資料"):
            ux.read_jsonl_cases(self.path, FakeLexicon())  # 個人資料夾不叫 data/personal 時

    def test_spread_covers_the_whole_set(self):
        self.assertEqual(ux.spread(list(range(10)), 5), [0, 2, 4, 6, 8])
        self.assertEqual(ux.spread([1, 2], None), [1, 2])
        self.assertEqual(ux.spread([1, 2], 9), [1, 2])


class TestCleanEngine(unittest.TestCase):
    def test_personal_messages_are_never_the_source(self):
        seen = []
        with (
            mock.patch.object(ux.engine_core, "MESSAGES", "messages.jsonl"),
            mock.patch.object(ux.eg, "Engine", lambda personal: seen.append(ux.engine_core.MESSAGES)),
        ):
            ux.make_clean_engine()
            self.assertEqual(ux.engine_core.MESSAGES, "messages.jsonl")  # 用完要還原
        self.assertEqual(seen, [""])


def _has_runtime_data():
    lexicon = os.path.join(ux.eg.LEXICON, "BPMFBase.txt")
    model = os.path.join(ux.eg.MLX_MODEL, "config.json") if ux.eg.lm_backend() == "mlx" else ux.eg.gguf_model()
    return os.path.exists(lexicon) and os.path.exists(model)


@unittest.skipUnless(_has_runtime_data(), "沒有詞庫或模型")
class TestRealEngine(unittest.TestCase):
    def test_everyday_sentence_on_a_clean_engine(self):
        engine = ux.make_clean_engine()
        self.assertFalse(engine.personal.uni)
        self.assertFalse(engine.english)
        case = ux.UxCase("我們", ("ㄨㄛˇ", "ㄇㄣ˙"))
        for style in ux.STYLES:
            (result,) = ux.type_cases(engine, [case], style, with_context=False)
            self.assertEqual(result.rank, 0, f"{style}: {result.top1}")


if __name__ == "__main__":
    unittest.main()
