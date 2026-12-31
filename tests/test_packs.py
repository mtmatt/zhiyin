#!/usr/bin/env python3
"""The optional domain packs: the pack folders, the settings and the CLI, the
daemon's list_packs / set_packs / reload_packs, tools/build_packs.py, and,
where the data and the model are installed, the rankings with the packs that
ship with the app.

Everything runs in a temporary home folder: neither the user's settings nor
their running daemon is touched.

Usage: .venv/bin/python -m unittest -v tests/test_packs.py
"""

import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "zhiyin"), str(REPO / "tests"), str(REPO / "tools")]

import build_packs  # noqa: E402
import engine as eg  # noqa: E402
from engine import config, packs, paths  # noqa: E402
from engine.english import _lexicon_syllable_tables  # noqa: E402
from engine.lexicon import Lexicon  # noqa: E402
import platforms  # noqa: E402
from test_cross_platform import write_synthetic_data  # noqa: E402

SHIPPED = ("acg", "medical", "taiwan_local")
HAS_LEXICON = os.path.isfile(os.path.join(paths.DATA, "mcbopomofo", "BPMFBase.txt"))
HAS_MODEL = HAS_LEXICON and os.path.isdir(paths.MLX_MODEL) and sys.platform == "darwin"


def write_pack(folder, ident="demo", lexicon="稻你好 ㄉㄠˋ ㄋㄧˇ ㄏㄠˇ\n知你 ㄓ ㄋㄧˇ\n", counts="稻你好 30\n", **meta):
    """A pack in `folder`/<ident>; returns its folder."""
    folder = Path(folder) / ident
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"id": ident, "name": "示範", "description": "測試用", "version": "1", "count": 2, **meta}
    (folder / packs.META).write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    (folder / packs.WORDS).write_text(lexicon, encoding="utf-8")
    (folder / packs.COUNTS).write_text(counts, encoding="utf-8")
    return folder


class TemporaryHome(unittest.TestCase):
    """A test with a home folder of its own. The daemon's socket goes in it,
    and a socket's path must be short, so on macOS and Linux it is in /tmp."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="zy", dir=None if platforms.WINDOWS else "/tmp")
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)


# ---------------------------------------------------------------- pack folders and settings

class TestPackFolders(TemporaryHome):
    def setUp(self):
        super().setUp()
        self.builtin, self.own = self.home / "builtin", self.home / "own"
        self.config = self.home / "config.json"
        for target, name, value in (
            (packs, "BUILTIN_PACKS", self.builtin), (packs, "USER_PACKS", self.own),
            (config, "CONFIG", self.config), (config, "SUPPORT", self.home),
        ):
            patch = mock.patch.object(target, name, str(value))
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(config, "adopt_old_support")
        patch.start()
        self.addCleanup(patch.stop)

    def test_none_is_on_by_default(self):
        self.assertEqual(packs.enabled_packs(), [])
        self.assertEqual(packs.load_packs(packs.enabled_packs()), ({}, {}))

    def test_the_choice_is_kept_beside_the_other_settings(self):
        write_pack(self.builtin, "one")
        write_pack(self.builtin, "two")
        self.config.write_text('{"log": true}', encoding="utf-8")
        packs.enable_pack("two")
        packs.enable_pack("one")
        packs.enable_pack("two")
        self.assertEqual(json.loads(self.config.read_text(encoding="utf-8")),
                         {"log": True, "enabled_packs": ["two", "one"]})
        packs.disable_pack("two")
        self.assertEqual(packs.enabled_packs(), ["one"])
        with self.assertRaises(eg.PackError):
            packs.enable_packs(["one", "absent"])
        self.assertEqual(packs.enabled_packs(), ["one"])

    def test_a_damaged_setting_or_pack_turns_nothing_on(self):
        self.config.write_text('{"enabled_packs": "acg"}', encoding="utf-8")
        self.assertEqual(packs.enabled_packs(), [])
        write_pack(self.builtin, "good")
        write_pack(self.builtin, "named", id="other")
        (self.builtin / "empty").mkdir()
        with contextlib.redirect_stderr(io.StringIO()) as said:
            self.assertEqual(list(packs.find_packs()), ["good"])
            self.assertEqual(packs.load_packs(["absent"]), ({}, {}))
        for name in ("named", "empty", "absent"):
            self.assertIn(name, said.getvalue())

    def test_only_traditional_words_of_two_characters_are_read(self):
        folder = write_pack(self.builtin, lexicon="座 ㄗㄨㄛˋ\n国会 ㄍㄨㄛˊ ㄏㄨㄟˋ\n竈門 ㄗㄠˋ ㄇㄣˊ\n", counts="")
        self.assertEqual(packs.read_words(str(folder)), ({"竈門": [("ㄗㄠˋ", "ㄇㄣˊ")]}, {"竈門": packs.UNCOUNTED}))

    def test_import_and_remove(self):
        write_pack(self.builtin, "acg")
        source = write_pack(self.home / "downloads", "mine", count=99)
        pack = packs.import_pack(str(source))
        self.assertEqual((pack.id, pack.count, pack.builtin), ("mine", 2, False))
        self.assertEqual(packs.find_packs()["mine"].count, 2)  # counted, not believed
        self.assertEqual(packs.enabled_packs(), [])
        packs.enable_pack("mine")
        packs.import_pack(str(source))  # again, over the first
        self.assertEqual([p.name for p in self.own.iterdir()], ["mine"])
        packs.remove_pack("mine")
        self.assertEqual((list(self.own.iterdir()), packs.enabled_packs()), ([], []))
        self.assertTrue(source.is_dir())

        for ident, folder in (("acg", None), ("../own", None), ("absent", None)):
            with self.subTest(remove=ident), self.assertRaises(eg.PackError):
                packs.remove_pack(ident)
        refused = (
            write_pack(self.home / "downloads", "acg"),  # a built-in pack's id
            write_pack(self.home / "downloads", "bad", id="../../escape"),
            write_pack(self.home / "downloads", "simplified", lexicon="国会 ㄍㄨㄛˊ ㄏㄨㄟˋ\n"),
            self.home / "downloads",
        )
        for folder in refused:
            with self.subTest(folder=folder.name), self.assertRaises(eg.PackError):
                packs.import_pack(str(folder))
        self.assertEqual(list(self.own.iterdir()), [])


# ---------------------------------------------------------------- the daemon and the CLI

class DaemonHome(TemporaryHome):
    """A test with a daemon of its own, without the LM and on a tiny lexicon."""

    def setUp(self):
        super().setUp()
        write_synthetic_data(str(self.home / "data"))
        self.env = {
            **os.environ, "HOME": str(self.home), "LOCALAPPDATA": str(self.home), "XDG_DATA_HOME": str(self.home),
            "ZHIYIN_DATA": str(self.home / "data"), "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
        }
        found = self.python("-c", "import sys; sys.path.insert(0, 'zhiyin'); import platforms; print(platforms.SUPPORT)")
        self.support = Path(found.stdout.strip())
        self.assertIn(self.home, self.support.parents)

    def python(self, *args):
        return subprocess.run(
            [sys.executable, *args], cwd=REPO, env=self.env, capture_output=True, text=True, encoding="utf-8", timeout=60)

    def settings(self, *args):
        """The output of ime/settings.py ..., which must succeed."""
        done = self.python("ime/settings.py", *args)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout

    def start_daemon(self):
        self.support.mkdir(parents=True, exist_ok=True)
        self.socket = str(self.support / "engine.sock")
        log = open(self.home / "daemon.log", "w+", encoding="utf-8")
        self.addCleanup(log.close)
        daemon = subprocess.Popen(
            [sys.executable, "ime/server.py", "--no-lm", "--no-log", "--personal", str(self.home / "personal.json")],
            cwd=REPO, env=self.env, stdout=log, stderr=log,
        )
        self.addCleanup(daemon.wait)
        self.addCleanup(daemon.terminate)
        for _ in range(150):
            with contextlib.suppress(OSError, ValueError):
                if self.ask(op="ping")["ok"]:
                    return
            with contextlib.suppress(subprocess.TimeoutExpired):
                daemon.wait(0.1)
                break
        log.seek(0)
        self.fail(f"the daemon did not start:\n{log.read()}")

    def ask(self, **request):
        return platforms.request(request, timeout=10, path=self.socket)

    def rank(self, keys):
        return self.ask(op="rank", symbols=keys, context=None)["candidates"]


class TestDaemonAndSettings(DaemonHome):
    """A daemon without the LM, on a tiny lexicon, and ime/settings.py."""

    WORD, KEYS = "稻你好", "ㄉㄠㄋㄧㄏㄠ"  # of write_pack's; in syllables the tiny lexicon has

    def setUp(self):
        super().setUp()
        self.source = write_pack(self.home / "downloads")

    def packs(self, *args):
        return self.settings("packs", *args)

    def enabled(self):
        """The settings file's choice."""
        return json.loads((self.support / "config.json").read_text(encoding="utf-8"))["enabled_packs"]

    def test_the_daemon_turns_packs_on_and_off_at_once(self):
        self.packs("import", str(self.source))
        self.start_daemon()
        keys = [self.KEYS, "ㄓㄋㄧ", "ㄓㄋ", "ㄨㄅㄓㄉ", "ㄋㄧㄏㄠ"]
        before = [self.rank(k) for k in keys]
        self.assertNotIn(self.WORD, before[0])

        listed = {p["id"]: p for p in self.ask(op="list_packs")["packs"]}
        self.assertEqual(set(listed), {*SHIPPED, "demo"})
        self.assertFalse(any(p["enabled"] for p in listed.values()))
        self.assertEqual(listed["demo"], {
            "id": "demo", "name": "示範", "description": "測試用", "version": "1", "count": 2,
            "builtin": False, "enabled": False,
        })

        reply = self.ask(op="set_packs", enabled=["demo"])
        self.assertEqual([p["id"] for p in reply["packs"] if p["enabled"]], ["demo"])
        self.assertIn(self.WORD, self.rank(self.KEYS))
        self.assertIn("知你", self.rank("ㄓㄋ"))
        self.assertEqual(self.enabled(), ["demo"])

        for wrong in (["demo", "absent"], "demo", [1], None):
            with self.subTest(enabled=wrong):
                self.assertFalse(self.ask(op="set_packs", enabled=wrong)["ok"])
        self.assertEqual(self.enabled(), ["demo"])
        self.assertIn(self.WORD, self.rank(self.KEYS))

        self.assertTrue(self.ask(op="set_packs", enabled=[])["ok"])
        self.assertEqual([self.rank(k) for k in keys], before)
        self.assertEqual(self.enabled(), [])

    def test_the_cli_reaches_a_running_daemon(self):
        self.start_daemon()
        self.assertIn("[off] acg", self.packs("list"))
        self.assertIn("turn it on", self.packs("import", str(self.source)))
        self.assertNotIn(self.WORD, self.rank(self.KEYS))
        self.assertIn("uses the change now", self.packs("enable", "demo"))
        self.assertIn(self.WORD, self.rank(self.KEYS))
        self.assertIn("[on ] demo", self.packs("list"))
        self.packs("disable", "demo")
        self.assertNotIn(self.WORD, self.rank(self.KEYS))

        self.packs("enable", "demo")
        (self.source / packs.WORDS).write_text("知你 ㄓ ㄋㄧˇ\n", encoding="utf-8")
        self.packs("import", str(self.source))  # a new version of a pack in use
        self.assertNotIn(self.WORD, self.rank(self.KEYS))
        self.packs("remove", "demo")
        self.assertNotIn("demo", self.packs("list"))
        self.assertEqual(self.enabled(), [])

    def test_the_cli_without_a_daemon(self):
        self.assertIn("not running", self.packs("enable", "medical"))
        self.assertEqual(self.enabled(), ["medical"])
        self.assertIn("domain packs: medical", self.python("ime/settings.py", "status").stdout)
        for wrong in (["enable", "absent"], ["remove", "acg"], ["import", str(self.home)], ["enable"], ["list", "acg"], ["turn"]):
            with self.subTest(args=wrong):
                self.assertNotEqual(self.python("ime/settings.py", "packs", *wrong).returncode, 0)
        self.assertEqual(self.enabled(), ["medical"])


# ---------------------------------------------------------------- the build tool and the packs that ship

class TestBuildTool(TemporaryHome):
    def parse(self, text):
        source = self.home / "list.txt"
        source.write_text(text, encoding="utf-8")
        return build_packs.parse_list(str(source))

    def test_a_list_is_read(self):
        header, entries = self.parse(
            "# a comment\nname: 示範\ncount: 7\n\n猗窩座 30  # upper moon three\n善胃得 | ㄕㄢˋ ㄨㄟˋ ㄉㄜˊ\n")
        self.assertEqual(header, {"name": "示範", "count": "7"})
        self.assertEqual(entries, [("猗窩座", 30, ()), ("善胃得", 7, (("ㄕㄢˋ", "ㄨㄟˋ", "ㄉㄜˊ"),))])

    def test_wrong_lines_stop_the_build(self):
        for line in ("国会", "胜利", "座", "Rust語言", "猗窩座 0", "猗窩座 | ㄧ ㄨㄛ", "猗窩座\n猗窩座"):
            with self.subTest(line=line), self.assertRaises(build_packs.ListError):
                self.parse(f"name: 示範\n\n{line}\n")

    def test_personal_data_is_refused(self):
        for path in (REPO / "data" / "personal" / "words.txt", self.home / "data" / "personal"):
            with self.subTest(path=path), self.assertRaises(build_packs.ListError):
                build_packs.refuse_personal(str(path))

    def test_the_shipped_packs_are_sound(self):
        for ident in SHIPPED:
            with self.subTest(pack=ident):
                folder = REPO / "packs" / ident
                pack, words = packs.read_pack(str(folder), builtin=True), packs.read_words(str(folder))
                listed = {line.split()[0] for line in (folder / packs.WORDS).read_text(encoding="utf-8").splitlines()}
                self.assertEqual((pack.id, pack.count), (ident, len(listed)))
                self.assertEqual(set(words.readings), listed)  # the engine refuses none
                self.assertTrue(all(len(r) == len(word) for word, rs in words.readings.items() for r in rs))

    @unittest.skipUnless(HAS_LEXICON, "the lexicon data is not installed")
    def test_the_tool_gives_the_shipped_packs_and_checks_readings(self):
        done = subprocess.run([sys.executable, "tools/build_packs.py", "--check"], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        annotator = build_packs.Annotator(Lexicon(eg.PersonalModel(str(self.home / "none.json"))))
        self.assertEqual(annotator.readings("銀行員"), (("ㄧㄣˊ", "ㄏㄤˊ", "ㄩㄢˊ"),))
        with self.assertRaisesRegex(ValueError, "行"):  # ㄏㄤˊ or ㄒㄧㄥˊ
            annotator.readings("猗行座")


# ---------------------------------------------------------------- the lexicon

@unittest.skipUnless(HAS_LEXICON, "the lexicon data is not installed")
class TestLexicon(unittest.TestCase):
    WORDS = packs.PackWords({"港墘": [("ㄍㄤˇ", "ㄑㄧㄢ˙")], "耐適恩": [("ㄋㄞˋ", "ㄕˋ", "ㄣˉ")]}, {"港墘": 5, "耐適恩": 5})

    @classmethod
    def setUpClass(cls):
        cls.lexicon = Lexicon(eg.PersonalModel(os.devnull + ".none"))

    def tearDown(self):
        self.lexicon.use_packs(packs.PackWords({}, {}))

    def test_a_reading_only_a_pack_has_goes_with_it(self):
        self.assertNotIn("ㄑㄧㄢ˙", _lexicon_syllable_tables(self.lexicon)[0])
        self.lexicon.use_packs(self.WORDS)
        self.assertIn(("ㄍㄤˇ", "ㄑㄧㄢ˙"), self.lexicon.readings["港墘"])
        self.assertIn("ㄑㄧㄢ˙", _lexicon_syllable_tables(self.lexicon)[0])
        self.lexicon.use_packs(packs.PackWords({}, {}))
        self.assertNotIn("ㄑㄧㄢ˙", _lexicon_syllable_tables(self.lexicon)[0])

    def test_learned_phrases_do_not_make_the_change_slow(self):
        """Each phrase indexed looks through the matches remembered, so these
        go first: with both many, the daemon would stop answering for seconds."""
        self.lexicon.match(("ㄋ", "ㄕ"))
        self.assertTrue(self.lexicon._raw_matches)
        remembered = []
        index = self.lexicon.index_learned_phrases
        with mock.patch.object(self.lexicon, "index_learned_phrases",
                               side_effect=lambda: (remembered.append(len(self.lexicon._raw_matches)), index())):
            self.lexicon.use_packs(self.WORDS)
        self.assertEqual(remembered, [0])


# ---------------------------------------------------------------- the real engine

@unittest.skipUnless(HAS_MODEL, "the MLX model or the lexicon data is not installed")
class TestRankings(unittest.TestCase):
    SENTENCE = "ㄅㄤˉ ㄨㄛˇ ㄉㄧㄥˋ ㄔㄤˊ ㄑㄧˊ ㄕㄨㄤˇ ㄕˋ ㄍㄨㄥˉ ㄗㄞˇ ㄨㄛˇ ㄗㄞˋ ㄓㄨㄢˇ ㄓㄤˋ"
    AKAZA = "ㄍㄤˉ ㄑㄩˋ ㄦˋ ㄕㄨㄚˉ ㄧˉ ㄨㄛˉ ㄗㄨㄛˋ ㄉㄚˇ ㄉㄜ˙ ㄊㄞˋ ㄕㄨㄞˋ ㄌㄜ˙"

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.engine = eg.Engine(eg.PersonalModel(os.path.join(folder.name, "personal.json")))

    def rank(self, keys, toned=True, context=""):
        self.engine.set_context(context)
        keys = keys.replace(" ", "")
        return self.engine.rank([k for k in keys if toned or k not in eg.TONE_SYMBOLS])[0]

    def test_packs_put_names_first_and_leave_no_trace(self):
        everyday = ["ㄋㄕㄣ", "ㄕㄨㄤㄕ", "ㄐㄊㄊㄑㄏㄏ", "ㄨㄛㄇㄣㄑㄩㄔㄈㄢ", "ㄅㄤㄨㄛㄉㄧㄥ"]
        names = [
            ("幫我訂長崎爽世公仔我再轉帳", self.SENTENCE),
            ("耐適恩", "ㄋㄞˋ ㄕˋ ㄣˉ"),
            ("淡水禮萊", "ㄉㄢˋ ㄕㄨㄟˇ ㄌㄧˇ ㄌㄞˊ"),
            ("猗窩座", "ㄧˉ ㄨㄛˉ ㄗㄨㄛˋ"),
        ]
        inputs = [(keys, toned) for _, keys in names for toned in (True, False)] + [(keys, False) for keys in everyday]
        self.engine.reload_packs([])
        before = [self.rank(keys, toned) for keys, toned in inputs]
        self.assertNotIn("耐適恩", before[2][:1])

        self.engine.reload_packs(SHIPPED)
        for name, keys in names:
            for toned in (True, False):
                with self.subTest(name=name, toned=toned):
                    self.assertEqual(self.rank(keys, toned)[0], name)
        for keys, ranked in zip(everyday, before[-len(everyday):]):
            with self.subTest(everyday=keys):
                self.assertEqual(self.rank(keys, toned=False)[0], ranked[0])

        self.engine.reload_packs([])
        self.assertEqual([self.rank(keys, toned) for keys, toned in inputs], before)

    def test_a_name_inside_a_sentence(self):
        """猗窩座 comes first wherever it is typed. Whether 打得 or 打的 follows
        is the LM's choice, the same without packs, so the whole sentence is
        only among the first two."""
        self.engine.reload_packs(["acg"])
        sentence = "剛去二刷猗窩座打得太帥了"
        ranked = self.rank(self.AKAZA)
        self.assertIn(sentence, ranked[:2])
        self.assertIn("二刷猗窩座", ranked[0])
        self.assertIn("二刷猗窩座", self.rank(self.AKAZA, toned=False)[0])
        for toned in (True, False):
            self.assertEqual(self.rank("ㄧˉ ㄨㄛˉ ㄗㄨㄛˋ", toned, context="剛去二刷")[0], "猗窩座")
        self.engine.reload_packs([])


if __name__ == "__main__":
    unittest.main()
