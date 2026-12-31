#!/usr/bin/env python3
"""The words the user adds, blocks and has forgotten (engine/user_words.py):
their readings, the counts file and sync, the daemon's operations, ime/settings.py
words, and, where the data and the model are installed, the rankings.

Everything runs in a temporary home folder: neither the user's counts nor
their running daemon is touched.

Usage: .venv/bin/python -m unittest -v tests/test_user_lexicon.py
"""

import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import time
import unittest

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "zhiyin"), str(REPO / "ime"), str(REPO / "tests")]

import engine as eg  # noqa: E402
from engine import tuning, user_words  # noqa: E402
from engine.lexicon import Lexicon  # noqa: E402
from engine.user_words import CustomWord, UserWordError, UserWords  # noqa: E402
import platforms  # noqa: E402
import sync  # noqa: E402
from test_packs import HAS_LEXICON, HAS_MODEL, DaemonHome, TemporaryHome  # noqa: E402

READINGS = (("ㄓˉ", "ㄧㄣˉ"),)  # of 知音


# ---------------------------------------------------------------- the record

class TestUserWords(unittest.TestCase):
    def test_nothing_said_leaves_the_counts_file_as_it_was(self):
        self.assertEqual(UserWords().to_json(), {})
        old = {"unigram": {"我們": 3}, "bigram": {}, "english": {}, "picks": {}}
        self.assertEqual(eg.Counts.from_json(old).to_json(), old)

    def test_a_round_trip(self):
        words = UserWords()
        words.custom["知音"] = CustomWord(READINGS, 5)
        words.blocked["烏梅"] = 6
        words.drop(user_words.LEARNED, "指引", 7)
        text = json.dumps(words.to_json(), ensure_ascii=False)
        again = UserWords.from_json(json.loads(text))
        self.assertEqual((again.custom, again.blocked, again.dropped), (words.custom, words.blocked, words.dropped))
        self.assertNotIn("指引", text)  # a forgotten word is kept nowhere

    def test_the_newest_choice_wins_in_either_order(self):
        for added, removed, kept in ((1, 2, False), (3, 2, True), (2, 2, False)):
            adder, remover = UserWords(), UserWords()
            adder.custom["知音"] = CustomWord(READINGS, added)
            remover.drop(user_words.CUSTOM, "知音", removed)
            for machines in ([adder, remover], [remover, adder]):
                with self.subTest(added=added, removed=removed, first=machines[0] is adder):
                    merged = UserWords()
                    for words in machines:
                        merged.merge(words)
                    self.assertEqual("知音" in merged.custom, kept)

    def test_a_choice_is_later_than_one_of_a_machine_whose_clock_is_ahead(self):
        words = UserWords()
        words.blocked["烏梅"] = ahead = 10 ** 15
        self.assertGreater(words.next_time(), ahead)


# ---------------------------------------------------------------- the counts file and sync

class TestPersonalModel(TemporaryHome):
    def setUp(self):
        super().setUp()
        self.file = self.home / "model.json"

    def write(self, name, **counts):
        (self.home / name).write_text(json.dumps(counts, ensure_ascii=False), encoding="utf-8")

    def model(self):
        return eg.PersonalModel(str(self.file))

    def machine(self, ident):
        """The model of one of the machines that share their counts in the home folder."""
        return eg.PersonalModel(str(self.home / f"model-{ident}.json"), shared_dir=str(self.home))

    def test_kept_for_this_user_only(self):
        self.addCleanup(os.umask, os.umask(0o022))
        model = self.model()
        model.add_custom("知音", READINGS)
        model.block("烏梅")
        model.save()
        self.assertEqual(self.model().words.custom["知音"].readings, READINGS)
        self.assertIn("烏梅", self.model().words.blocked)
        if not platforms.WINDOWS:
            self.assertEqual(stat.S_IMODE(self.file.stat().st_mode), 0o600)

    def test_forgetting_takes_out_every_trace(self):
        self.write(
            "model.json", unigram={"指引": 4, "我們": 9},
            bigram={"我們\t指引": 2, "指引\t我們": 1, "我們\t我們": 1},
            english={"rust": {"Rust": 3, "rust": 1}}, picks={"ㄓㄧ": {"指引": 2}, "ㄨㄇ": {"我們": 1}},
        )
        model = self.model()
        self.assertEqual(model.learned_words(), [
            {"word": "我們", "count": 9, "picks": 1},
            {"word": "指引", "count": 4, "picks": 2},
            {"word": "Rust", "count": 4, "picks": 0},
        ])
        model.forget("指引")
        model.forget("RUST")
        model.save()
        self.assertEqual([entry["word"] for entry in self.model().learned_words()], ["我們"])
        self.assertEqual(dict(self.model().bi), {("我們", "我們"): 1})
        text = self.file.read_text(encoding="utf-8").lower()
        self.assertNotIn("指引", text)
        self.assertNotIn("rust", text)

    def test_a_word_forgotten_on_one_machine_is_forgotten_on_the_others(self):
        self.write("model-a.json", unigram={"指引": 4})
        self.write("model-b.json", unigram={"指引": 4})
        one = self.machine("a")
        self.assertEqual(one.uni["指引"], 8)
        one.forget("指引")
        self.assertEqual(one.uni["指引"], 0)
        one.save()
        other = self.machine("b")
        self.assertEqual(other.uni["指引"], 0)
        other.own.uni["指引"] += 1  # written again since then: this counts
        other.save()
        self.assertEqual([self.machine(ident).uni["指引"] for ident in "ab"], [1, 1])

    def test_words_are_shared_between_machines(self):
        one = self.machine("a")
        one.add_custom("知音", READINGS)
        one.block("烏梅")
        one.save()
        other = self.machine("b")
        self.assertEqual((list(other.words.custom), list(other.words.blocked)), (["知音"], ["烏梅"]))
        other.remove_custom("知音")
        other.unblock("烏梅")
        other.save()
        self.assertEqual((self.machine("a").words.custom, self.machine("a").words.blocked), ({}, {}))

    def test_adding_a_word_overrules_a_block_not_seen_yet(self):
        adder = self.machine("b")
        blocker = self.machine("a")
        blocker.block("知音")
        blocker.save()
        time.sleep(0.002)  # the times are in milliseconds
        adder.add_custom("知音", READINGS)
        adder.save()
        for ident in "ab":
            words = self.machine(ident).words
            self.assertEqual((list(words.custom), words.blocked), (["知音"], {}))

    def test_a_damaged_file_of_another_machine_is_passed_over(self):
        self.write("model-b.json", custom_words={"知音": {"at": 1}})
        self.assertEqual(self.machine("a").words.custom, {})

    def test_merge_max_keeps_the_newest_choice(self):
        dropped = {user_words.drop_key(user_words.LEARNED, "指引"): 9}
        custom = {"知音": {"readings": ["ㄓˉ ㄧㄣˉ"], "at": 3}}
        a = {"unigram": {"我們": 2}, "custom_words": custom, "dropped_words": dropped, "english_seen": ["x"]}
        b = {"unigram": {"我們": 5, "指引": 4}, "blocked_words": {"烏梅": 4}, "english_seen": ["y", "x"]}
        for merged in (sync.merge_max(a, b), sync.merge_max(b, a)):
            self.assertEqual(merged["unigram"], {"我們": 5})
            self.assertEqual(merged["custom_words"], custom)
            self.assertEqual(merged["blocked_words"], {"烏梅": 4})
            self.assertEqual(merged["dropped_words"], dropped)
            self.assertEqual(set(merged["english_seen"]), {"x", "y"})
        self.assertNotIn("custom_words", sync.merge_max({"unigram": {}}, {"unigram": {}}))


# ---------------------------------------------------------------- readings

@unittest.skipUnless(HAS_LEXICON, "the lexicon data is not installed")
class TestReadings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lexicon = Lexicon(eg.PersonalModel(os.devnull + ".none"))

    def parse(self, word, text):
        return " ".join(user_words.parse_reading(self.lexicon, word, text))

    def test_zhuyin_or_keys_with_or_without_spaces_and_tones(self):
        for text in ("ㄓˉ ㄧㄣˉ", "ㄓ ㄧㄣ", "ㄓㄧㄣ", "ㄓˉㄧㄣˉ", "5 up ", "5 up", "5up", " ㄓ  一ㄣ "):
            with self.subTest(text=text):
                self.assertEqual(self.parse("知音", text), "ㄓˉ ㄧㄣˉ")
        for text in ("ㄋㄧˇ ㄏㄠˇ", "ㄋㄧˇㄏㄠˇ", "ㄋㄧ ㄏㄠ", "su3cl3", "su3 cl3", "SU3CL3", "ㄋㄧˇˉㄏㄠˇ"):
            with self.subTest(text=text):
                self.assertEqual(self.parse("你好", text), "ㄋㄧˇ ㄏㄠˇ")

    def test_an_ambiguous_cut_follows_the_characters(self):
        self.assertEqual(self.parse("西安", "ㄒㄧㄢ"), "ㄒㄧˉ ㄢˉ")

    def test_a_reading_the_characters_lack_is_taken_as_written(self):
        self.assertEqual(self.parse("知音", "ㄅㄚˊ ㄅㄚ"), "ㄅㄚˊ ㄅㄚˉ")

    def test_what_is_not_the_zhuyin_of_the_word_is_refused(self):
        for text in ("ㄓ", "ㄓ ㄧㄣ ㄓ", "ㄓㄓㄓ", "知音", "ˇ ˇ"):
            with self.subTest(text=text), self.assertRaises(UserWordError) as refused:
                self.parse("知音", text)
            self.assertEqual(refused.exception.reason, "reading")

    def test_a_text_that_can_be_cut_many_ways_is_quick(self):
        start = time.monotonic()
        user_words.parse_reading(self.lexicon, "霜" * 20, "ㄕㄨㄤ" * 12)
        self.assertLess(time.monotonic() - start, 1)

    def test_guessed_readings(self):
        self.assertEqual(user_words.guess_readings(self.lexicon, "你好")[0], ("ㄋㄧˇ", "ㄏㄠˇ"))
        self.assertEqual(user_words.guess_readings(self.lexicon, "青嵐軒")[0], ("ㄑㄧㄥˉ", "ㄌㄢˊ", "ㄒㄩㄢˉ"))
        self.assertLessEqual(len(user_words.guess_readings(self.lexicon, "行行行行行")), tuning.CUSTOM_READINGS)


# ---------------------------------------------------------------- the daemon and the CLI

class TestDaemonAndSettings(DaemonHome):
    WORD, KEYS = "稻你好", "ㄉㄠㄋㄧㄏㄠ"  # in syllables the tiny lexicon has, whose 稻 it lacks

    def setUp(self):
        super().setUp()
        # As the installed app, whose counts are in the home folder: without a
        # daemon the CLI must not change those of the checkout.
        self.env["ZHIYIN_BUNDLED"] = "1"
        found = self.python("-c", "import sys; sys.path.insert(0, 'zhiyin'); import engine; print(engine.PERSONAL)")
        self.counts = Path(found.stdout.strip())
        self.assertIn(self.home, self.counts.parents)

    def words(self, *args):
        return self.settings("words", *args)

    def wait_until_saved(self, path, key, word):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if path.exists() and word in json.loads(path.read_text(encoding="utf-8")).get(key, {}):
                return
            time.sleep(0.05)
        self.fail(f"{word} was not saved in {key}")

    def test_the_daemon_changes_words_at_once(self):
        self.start_daemon()
        saved = self.home / "personal.json"
        inputs = [self.KEYS, "ㄉㄋㄏ", "ㄋㄧㄏㄠ", "ㄓㄉ", "ㄨㄅㄓㄉ"]
        before = [self.rank(keys) for keys in inputs]
        self.assertNotIn(self.WORD, before[0])

        reply = self.ask(op="add_custom_word", word=self.WORD, reading="ㄉㄠˋ ㄋㄧˇ ㄏㄠˇ")
        self.assertEqual((reply["ok"], reply["changed"]), (True, True))
        self.assertEqual(reply["custom"], [{"word": self.WORD, "readings": ["ㄉㄠˋ ㄋㄧˇ ㄏㄠˇ"]}])
        for keys in (self.KEYS, "ㄉㄠˋㄋㄧˇㄏㄠˇ", "ㄉㄋㄏ"):  # without tones, with them, first symbols alone
            with self.subTest(keys=keys):
                self.assertEqual(self.rank(keys)[0], self.WORD)
        self.wait_until_saved(saved, "custom_words", self.WORD)
        self.assertFalse(self.ask(op="add_custom_word", word=self.WORD, reading="ㄉㄠˋㄋㄧˇㄏㄠˇ")["changed"])

        self.assertEqual(self.ask(op="block_word", word="知道")["blocked"], ["知道"])
        self.assertNotIn("知道", self.rank("ㄓㄉ"))
        self.wait_until_saved(saved, "blocked_words", "知道")
        self.assertEqual(self.ask(op="unblock_word", word="知道")["blocked"], [])
        self.ask(op="remove_custom_word", word=self.WORD)
        self.assertEqual([self.rank(keys) for keys in inputs], before)

    def test_blocking_and_adding_the_same_word(self):
        self.start_daemon()
        self.ask(op="add_custom_word", word=self.WORD, reading="ㄉㄠˋ ㄋㄧˇ ㄏㄠˇ")
        self.ask(op="block_word", word=self.WORD)
        self.assertNotIn(self.WORD, self.rank(self.KEYS))
        reply = self.ask(op="add_custom_word", word=self.WORD, reading="ㄉㄠˋ ㄋㄧˇ ㄏㄠˇ")
        self.assertEqual((reply["changed"], reply["blocked"]), (True, []))
        self.assertIn(self.WORD, self.rank(self.KEYS))

    def test_a_word_added_again_with_other_zhuyin_is_read_so_alone(self):
        self.start_daemon()
        self.ask(op="add_custom_word", word=self.WORD, reading="ㄇㄚ ㄋㄧˇ ㄏㄠˇ")
        self.assertFalse(self.ask(op="add_custom_word", word=self.WORD)["changed"])
        reply = self.ask(op="add_custom_word", word=self.WORD, reading="ㄉㄠˋ ㄋㄧˇ ㄏㄠˇ")
        self.assertEqual(reply["custom"], [{"word": self.WORD, "readings": ["ㄉㄠˋ ㄋㄧˇ ㄏㄠˇ"]}])
        self.assertNotIn(self.WORD, self.rank("ㄇㄚㄋㄧㄏㄠ"))

    def test_the_daemon_forgets_a_learned_word(self):
        self.start_daemon()
        before = self.rank("ㄓㄉ")
        for word in ("知道", "知道", "不是"):
            self.ask(op="commit", word=word, symbols="ㄓㄉ", rank=1)
        listed = self.ask(op="list_user_words", limit=1)
        self.assertEqual(listed["learned_total"], 2)
        self.assertEqual([(entry["word"], entry["count"]) for entry in listed["learned"]], [("知道", 2)])
        self.assertEqual(self.ask(op="list_user_words", query="是")["learned_total"], 1)
        for word in ("知道", "不是"):
            self.assertTrue(self.ask(op="forget_word", word=word)["changed"])
        self.assertFalse(self.ask(op="forget_word", word="知道")["changed"])
        self.assertEqual(self.ask(op="list_user_words")["learned"], [])
        self.assertEqual(self.rank("ㄓㄉ"), before)

    def test_the_daemon_refuses_with_a_reason(self):
        self.start_daemon()
        for word, reading, reason in (
            ("", None, "word"), (None, None, "word"), ("好", None, "word"), ("Rust好", None, "word"),
            ("好" * (tuning.CUSTOM_MAX_CHARS + 1), None, "word"), ("你\n好", None, "word"),
            (self.WORD, "ㄉㄠˋ", "reading"), (self.WORD, None, "unknown_reading"),
        ):
            with self.subTest(word=word, reading=reading):
                reply = self.ask(op="add_custom_word", word=word, reading=reading)
                self.assertEqual((reply["ok"], reply["reason"]), (False, reason))
        self.assertEqual(self.ask(op="list_user_words")["custom"], [])

    def test_the_cli_reaches_a_running_daemon(self):
        self.start_daemon()
        self.assertIn("ㄉㄠˋ ㄋㄧˇ ㄏㄠˇ", self.words("add", self.WORD, "ㄉㄠˋ", "ㄋㄧˇ", "ㄏㄠˇ"))
        self.assertIn(self.WORD, self.rank(self.KEYS))
        self.words("block", "知道")
        self.assertNotIn("知道", self.rank("ㄓㄉ"))
        self.assertIn("never offered: 1\n  知道", self.words("list"))
        self.assertFalse(self.counts.exists())  # the daemon's to write

    def test_the_cli_without_a_daemon(self):
        self.assertIn("added by you: 0", self.words("list"))
        self.words("add", self.WORD, "2l4su3cl3")
        self.assertIn("added already", self.words("add", self.WORD, "ㄉㄠˋ ㄋㄧˇ ㄏㄠˇ"))
        self.words("block", "知道")
        self.assertIn(f"{self.WORD}  ㄉㄠˋ ㄋㄧˇ ㄏㄠˇ", self.words("list", "稻"))
        self.assertNotIn("知道", self.words("list", "稻"))
        if not platforms.WINDOWS:
            self.assertEqual(stat.S_IMODE(self.counts.stat().st_mode), 0o600)
        self.words("remove", self.WORD)
        self.words("unblock", "知道")
        self.assertIn("never learned", self.words("forget", "知道"))
        saved = json.loads(self.counts.read_text(encoding="utf-8"))
        self.assertFalse({"custom_words", "blocked_words"} & saved.keys())
        for wrong in ([], ["turn"], ["add"], ["add", "好"], ["add", self.WORD, "ㄉㄠˋ"], ["block", "知道", "ㄓ"]):
            with self.subTest(args=wrong):
                self.assertNotEqual(self.python("ime/settings.py", "words", *wrong).returncode, 0)


# ---------------------------------------------------------------- the real engine

@unittest.skipUnless(HAS_MODEL, "the MLX model or the lexicon data is not installed")
class TestRankings(unittest.TestCase):
    INPUTS = ("ㄑㄧㄥˉㄌㄢˊㄒㄩㄢˉ", "ㄑㄧㄥㄌㄢㄒㄩㄢ", "ㄑㄌㄒ", "ㄓㄧㄣ", "ㄓㄧ", "ㄌㄩㄢ", "ㄨㄇ", "ㄅㄤㄨㄛㄉㄧㄥ")

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.engine = eg.Engine(eg.PersonalModel(os.path.join(folder.name, "personal.json")))

    def ask(self, op, word, reading=""):
        reply = eg.answer_user_words(self.engine, {"op": op, "word": word, "reading": reading})
        self.assertTrue(reply["ok"] and reply["changed"], reply)

    def rank(self, keys):
        self.engine.set_context("")
        return self.engine.rank(list(keys))[0]

    def offered(self, keys):
        """The first page, and all there is: the order far down changes from
        one ranking to the next, with what the LM has scored before."""
        ranked = self.rank(keys)
        return ranked[:tuning.CUSTOM_PAGE], set(ranked)

    def test_added_words_are_on_the_first_page_and_leave_no_trace(self):
        before = [self.offered(keys) for keys in self.INPUTS]
        self.ask("add_custom_word", "青嵐軒", "ㄑㄧㄥ ㄌㄢ ㄒㄩㄢ")
        self.ask("add_custom_word", "知音")
        self.ask("add_custom_word", "林予安")
        for word, keys in (("青嵐軒", "ㄑㄧㄥˉㄌㄢˊㄒㄩㄢˉ"), ("青嵐軒", "ㄑㄧㄥㄌㄢㄒㄩㄢ"), ("知音", "ㄓㄧㄣ")):
            with self.subTest(keys=keys):
                self.assertEqual(self.rank(keys)[0], word)
        for word, keys in (("青嵐軒", "ㄑㄌㄒ"), ("知音", "ㄓㄧ"), ("林予安", "ㄌㄩㄢ")):
            with self.subTest(keys=keys):
                ranked = self.rank(keys)
                self.assertIn(word, ranked[:tuning.CUSTOM_PAGE])
                self.assertEqual(len(set(ranked)), len(ranked))
        for word in ("青嵐軒", "知音", "林予安"):
            self.ask("remove_custom_word", word)
        self.assertEqual([self.offered(keys) for keys in self.INPUTS], before)

    def test_a_blocked_word_is_gone_until_unblocked(self):
        before = self.offered("ㄨㄇ")
        self.assertIn("我們", before[0])
        self.ask("block_word", "我們")
        self.assertNotIn("我們", self.rank("ㄨㄇ"))
        self.assertNotIn("我們", self.rank("ㄨㄛˇㄇㄣ˙"))
        self.ask("unblock_word", "我們")
        self.assertEqual(self.offered("ㄨㄇ"), before)


if __name__ == "__main__":
    unittest.main()
