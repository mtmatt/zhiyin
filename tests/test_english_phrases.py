#!/usr/bin/env python3
"""Unit tests for blind-typed multi-word English phrases, CLI commands, and technical tokens."""

import os
import sys
import tempfile
import unittest
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(REPO, "zhiyin"), os.path.join(REPO, "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

import engine as eg  # noqa: E402
from synthetic_data import write_synthetic_data  # noqa: E402


class TestEnglishPhrases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        data_dir = os.path.join(cls._tmp.name, "data")
        write_synthetic_data(data_dir)
        mc = os.path.join(data_dir, "mcbopomofo")
        with open(os.path.join(mc, "BPMFBase.txt"), "a", encoding="utf-8") as f:
            f.write(
                "朋 ㄆㄥˊ peng2 q/6 big5\n"
                "友 ㄧㄡˇ you3 u.3 big5\n"
                "女 ㄋㄩˇ nv3 sm3 big5\n"
                "兒 ㄦˊ er2 -6 big5\n"
                "都 ㄉㄡ dou1 2. big5\n"
                "猛 ㄇㄥˇ meng3 a/3 big5\n"
                "然 ㄖㄢˊ ran2 b06 big5\n"
                "今 ㄐㄧㄣ jin1 rup big5\n"
                "天 ㄊㄧㄢ tian1 wu0 big5\n"
                "之 ㄓ zhi1 5 big5\n"
                "後 ㄏㄡˋ hou4 c.4 big5\n"
                "因 ㄧㄣ yin1 up big5\n"
                "為 ㄨㄟˋ wei4 jo4 big5\n"
                "有 ㄧㄡˇ you3 u.3 big5\n"
                "安 ㄢ an1 0 big5\n"
                "全 ㄑㄩㄢˊ quan2 fm06 big5\n"
                "性 ㄒㄧㄥˋ xing4 vu/4 big5\n"
                "搭 ㄉㄚ da1 28 big5\n"
                "配 ㄆㄟˋ pei4 qo4 big5\n"
                "聲 ㄕㄥ sheng1 g/ big5\n"
                "音 ㄧㄣ yin1 up big5\n"
                "沒 ㄇㄟˊ mei2 ao6 big5\n"
                "用 ㄩㄥˋ yong4 m/4 big5\n"
                "需 ㄒㄩ xu1 vm big5\n"
                "求 ㄑㄧㄡˊ qiu2 fu.6 big5\n"
                "宣 ㄒㄩㄢ xuan1 vm0 big5\n"
                "布 ㄅㄨˋ bu4 1j4 big5\n"
                "九 ㄐㄧㄡˇ jiu3 ru.3 big5\n"
                "年 ㄋㄧㄢˊ nian2 su06 big5\n"
                "戰 ㄓㄢˋ zhan4 504 big5\n"
                "爭 ㄓㄥ zheng1 5/ big5\n"
                "艱 ㄐㄧㄢ jian1 ru0 big5\n"
                "難 ㄋㄢˊ nan2 s06 big5\n"
                "中 ㄓㄨㄥ zhong1 5j/ big5\n"
                "他 ㄊㄚ ta1 w8 big5\n"
                "它 ㄊㄚ ta1 w8 big5\n"
                "們 ㄇㄣ˙ men5 ap7 big5\n"
                "居 ㄐㄩ ju1 rm big5\n"
                "民 ㄇㄧㄣˊ min2 aup6 big5\n"
                "還 ㄏㄞˊ hai2 c96 big5\n"
            )
        with open(os.path.join(mc, "BPMFMappings.txt"), "a", encoding="utf-8") as f:
            f.write(
                "朋友 ㄆㄥˊ ㄧㄡˇ\n"
                "女兒 ㄋㄩˇ ㄦˊ\n"
                "都不 ㄉㄡ ㄅㄨˋ\n"
                "猛然 ㄇㄥˇ ㄖㄢˊ\n"
                "今天 ㄐㄧㄣ ㄊㄧㄢ\n"
                "之後 ㄓ ㄏㄡˋ\n"
                "因為 ㄧㄣ ㄨㄟˋ\n"
                "安全 ㄢ ㄑㄩㄢˊ\n"
                "搭配 ㄉㄚ ㄆㄟˋ\n"
                "不知 ㄅㄨˋ ㄓ\n"
                "聲音 ㄕㄥ ㄧㄣ\n"
                "沒用 ㄇㄟˊ ㄩㄥˋ\n"
                "需求 ㄒㄩ ㄑㄧㄡˊ\n"
                "宣布 ㄒㄩㄢ ㄅㄨˋ\n"
                "九年 ㄐㄧㄡˇ ㄋㄧㄢˊ\n"
                "戰爭 ㄓㄢˋ ㄓㄥ\n"
                "艱難 ㄐㄧㄢ ㄋㄢˊ\n"
                "它們 ㄊㄚ ㄇㄣ˙\n"
                "居民 ㄐㄩ ㄇㄧㄣˊ\n"
            )
        with open(os.path.join(mc, "phrase.occ"), "a", encoding="utf-8") as f:
            f.write(
                "朋友 9000\n女兒 7000\n都不 8500\n猛然 4000\n今天 9500\n"
                "之後 9200\n因為 9800\n有 9600\n的 9900\n安全 8800\n性 7500\n"
                "搭配 6500\n不知 6200\n聲音 7800\n沒用 5400\n需求 7900\n宣布 6800\n"
                "九年 4200\n戰爭 6100\n艱難 4500\n中 8900\n"
                "他 9400\n它們 5100\n居民 6300\n還 7400\n"
            )
        cls.data_dir = data_dir

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _make_engine(self):
        import engine.core as eng_core_mod
        import engine.lexicon as eng_lex_mod

        personal = eg.PersonalModel(os.path.join(self._tmp.name, "personal_none.json"))
        mc_dir = os.path.join(self.data_dir, "mcbopomofo")
        no_mod = os.path.join(self.data_dir, "no_modern")
        no_msg = os.path.join(self._tmp.name, "no_messages.jsonl")
        with (
            mock.patch.multiple(eng_lex_mod, LEXICON=mc_dir, MODERN=no_mod),
            mock.patch.object(eng_core_mod, "MESSAGES", no_msg),
        ):
            engine = eg.Engine(personal, use_lm=False, ngram_fusion=False)
        engine.english = {"mlx": "MLX", "macos": "macOS", "rust": "Rust"}
        return engine

    def _rank_keys(self, engine, raw_keys: str) -> list[str]:
        syms = [eg.DACHEN[ch] for ch in raw_keys]
        ranked, _ = engine.rank(syms)
        return ranked

    def test_conversational_and_smart_casing(self):
        engine = self._make_engine()
        self.assertEqual(self._rank_keys(engine, "i mean")[0], "I mean")
        self.assertIn("i mean", self._rank_keys(engine, "i mean")[:3])
        self.assertEqual(self._rank_keys(engine, "i dont know")[0], "I don't know")
        self.assertEqual(self._rank_keys(engine, "im not sure")[0], "I'm not sure")
        self.assertEqual(self._rank_keys(engine, "i cant")[0], "I can't")
        self.assertEqual(self._rank_keys(engine, "for i in")[0], "for i in")
        self.assertEqual(self._rank_keys(engine, "i have 3 dogs")[0], "I have 3 dogs")
        self.assertEqual(self._rank_keys(engine, "im 20 years old")[0], "I'm 20 years old")
        self.assertEqual(self._rank_keys(engine, "find out what im doing")[0], "find out what I'm doing")
        self.assertEqual(self._rank_keys(engine, "make sure i know")[0], "make sure I know")
        self.assertEqual(self._rank_keys(engine, "go up")[0], "go up")
        self.assertEqual(self._rank_keys(engine, "run on mlx and macos")[0], "run on MLX and macOS")
        self.assertEqual(self._rank_keys(engine, "project key")[0], "project key")

    def test_cli_and_technical_strings(self):
        engine = self._make_engine()
        for raw in (
            "git commit -m",
            "docker compose up -d",
            "pip install mlx-lm",
            "ssh meow2.csie.ntu.edu.tw",
            "lsof -i",
            "cd ..",
            "utf-8",
            "gpt-4",
            "e-mail",
            "x-ray",
            "t-shirt",
            "ci/cd",
            "tcp/ip",
            "gpl-3.0-or-later",
            "x86-64",
            "llama.cpp",
            "readme.md",
            "main.py",
            "app.py",
            "ime/server.py",
            "/opt/zhiyin",
            "./install.sh",
            "v0.2.1",
        ):
            with self.subTest(raw=raw):
                ranked = self._rank_keys(engine, raw)
                self.assertTrue(ranked, f"no candidates for {raw!r}")
                self.assertEqual(ranked[0], raw)

    def test_chinese_pure_and_mixed_styles_not_hijacked(self):
        engine = self._make_engine()
        cases = [
            # Pure styles containing '/', '.', '-', and ' '
            ("q/u.", "朋友"),
            ("sm-", "女兒"),
            ("2.1", "都不"),
            ("a/b", "猛然"),
            ("rup wu0 ", "今天"),
            ("rup w", "今天"),
            ("j152", "我不知道"),
            # Mixed toned-first + abbreviated (mixedT)
            ("5 2", "知道"),
            ("5 c", "之後"),
            ("5 c.2k", "之後的"),
            ("up jou.", "因為有"),
            ("0 fm0vu/", "安全性"),
            ("28 q", "搭配"),
            ("0 f", "安全"),
            ("vm f", "需求"),
            ("vm0 1", "宣布"),
            ("up jw", "因為他"),
            ("up wa", "因它們"),
            ("rm ac", "居民還"),
            # Mixed abbreviated + toned-last (lastfull)
            ("15 ", "不知"),
            ("gup ", "聲音"),
            ("am/4", "沒用"),
            # Mixed abbreviated + full-last with '/'
            ("rs55/", "艱難戰爭"),
            ("rs5j/", "艱難中"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw, expected=expected):
                ranked = self._rank_keys(engine, raw)
                self.assertTrue(ranked, f"no candidates for {raw!r}")
                self.assertEqual(ranked[0], expected, f"got {ranked[:3]} for {raw!r}")

    def test_fuzzy_rescue_skips_english_winner(self):
        engine = self._make_engine()

        class StubScores:
            exact = {}

            @staticmethod
            def of(words):
                return {w: (-1.0 if not w.isascii() else -50.0) for w in words}

        engine.scores = StubScores()
        syms = [eg.DACHEN[ch] for ch in "git status"]
        rescued = eg.fuzzy.rescue(engine, syms, ["git status"])
        self.assertEqual(rescued[0], "git status")

    def test_commit_privacy_no_fragment_learning_and_undo(self):
        engine = self._make_engine()
        engine.commit("你好")
        self.assertEqual(engine.prev, "你好")

        # Committing technical strings with symbols does NOT pollute picks, uni, or english terms
        for _ in range(3):
            syms = "".join(eg.DACHEN[ch] for ch in "utf-8")
            engine.commit("utf-8", symbols=syms)
            syms2 = "".join(eg.DACHEN[ch] for ch in "sha-256")
            engine.commit("sha-256", symbols=syms2)
        self.assertNotIn("utf", engine.personal.english)
        self.assertNotIn("sha", engine.personal.english)
        self.assertNotIn("utf-8", engine.personal.uni)
        self.assertEqual(len(engine.personal.picks), 0)

        # Committing a multi-word CLI command with host/path saves neither uni nor picks
        host_cmd = "ssh meow2.csie.ntu.edu.tw"
        host_syms = "".join(eg.DACHEN[ch] for ch in host_cmd)
        engine.commit(host_cmd, symbols=host_syms)
        self.assertIsNone(engine.prev)
        self.assertNotIn(host_cmd, engine.personal.uni)
        self.assertNotIn(host_syms, engine.personal.picks)

        undone = engine.undo()
        self.assertEqual(undone, host_cmd)

    def test_windows_fallback_without_system_dict(self):
        fake_path = "/nonexistent/dict/words_win_test"
        self.addCleanup(eg.english._english_dict_cache.pop, fake_path, None)
        engine = self._make_engine()
        engine.english_dict = eg.english.load_english_dict(fake_path)
        for raw, expected in (
            ("i dont know", "I don't know"),
            ("see you tomorrow", "see you tomorrow"),
            ("it works out of the box", "it works out of the box"),
            ("im tired", "I'm tired"),
            ("stack overflow", "stack overflow"),
            ("segmentation fault", "segmentation fault"),
            ("i forgot my password", "I forgot my password"),
            ("git checkout -b main", "git checkout -b main"),
            ("utf-8", "utf-8"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(self._rank_keys(engine, raw)[0], expected)


if __name__ == "__main__":
    unittest.main()
