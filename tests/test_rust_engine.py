"""Tests of evals/rust_engine.py, which drives rust/zhiyin-core from Python, and of what
evals/engine_trace.py, ux_metrics.py and typing_eval.py do with it.

None needs the core itself. The declarations are checked against zhiyin_core.h by a C compiler, the
calls against a stub built from it, and the session kept on the Python side against PythonCore: the
interface answered by the Python engine, whose recording must then equal the engine's own."""

from __future__ import annotations

import contextlib
import ctypes
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "evals"))
sys.path.insert(0, os.path.join(ROOT, "zhiyin"))

import engine_trace  # noqa: E402
import rust_engine  # noqa: E402
import typing_eval as te  # noqa: E402
import ux_metrics as ux  # noqa: E402

eg = rust_engine.eg
INCLUDE = os.path.join(ROOT, "rust", "zhiyin-core", "include")
CC = shutil.which("cc")

ENUMS = {
    "ZyStatus": {"ZY_OK": rust_engine.Status.OK, **{f"ZY_ERR_{s.name}": s for s in rust_engine.Status if s != rust_engine.Status.OK}},
    "ZyBackendMode": {f"ZY_BACKEND_{mode.name}": mode for mode in rust_engine.BackendMode},
    "ZyTrimLevel": {f"ZY_TRIM_{level.name}": level for level in rust_engine.TrimLevel},
    "ZyPrecomputeKind": {f"ZY_PRECOMPUTE_{kind.name}": kind for kind in rust_engine.PrecomputeKind},
}
STRUCTURES = {"ZyEngineConfig": rust_engine.EngineConfig, "ZyRankResult": rust_engine.RankResult}
# A type of the header, without const and spaces -> the ctypes one
C_TYPES = {
    "void": None, "bool": ctypes.c_bool, "double": ctypes.c_double, "int32_t": ctypes.c_int32,
    "uint32_t": ctypes.c_uint32, "size_t": ctypes.c_size_t, "ZyStatus": ctypes.c_int,
    "char*": ctypes.c_char_p, "char**": ctypes.POINTER(ctypes.c_char_p), "ZyEngine*": ctypes.c_void_p,
    "ZyEngine**": ctypes.POINTER(ctypes.c_void_p), "ZyLm*": ctypes.c_void_p,
    "ZyLm**": ctypes.POINTER(ctypes.c_void_p), "ZyNgram*": ctypes.c_void_p,
    "ZyNgram**": ctypes.POINTER(ctypes.c_void_p), "ZyEngineConfig": rust_engine.EngineConfig,
    "ZyEngineConfig*": ctypes.POINTER(rust_engine.EngineConfig),
    "ZyRankResult**": ctypes.POINTER(ctypes.POINTER(rust_engine.RankResult)),
}

# Answers every call with something the test can recognize: the configuration
# it was given comes back in the state's counts.
STUB = r"""
#include <stdio.h>
#include <string.h>
#include "zhiyin_core.h"
struct ZyEngine { char state[4096]; bool has_lm; ZyRankResult result; };
static const char *const CANDIDATES[] = {"我們", "臥們"};
#define TEXT(s) ((s) ? (s) : "NULL")
uint32_t zy_api_version(void) { return ZY_API_VERSION; }
ZyEngineConfig zy_engine_default_config(void) {
    ZyEngineConfig c;
    memset(&c, 0, sizeof c);
    c.top_k = 50; c.exact_top = -1; c.prefix_budget = -1; c.max_prefix_cache = 512;
    c.enable_swaps = c.enable_fuzzy = c.enable_ngram_fusion = c.load_enabled_packs = true;
    return c;
}
const char *zy_engine_last_error(const ZyEngine *e) { return e ? "stub error" : "no engine"; }
ZyStatus zy_engine_create(const ZyEngineConfig *c, ZyEngine **out) {
    static ZyEngine e;
    if (!c->data_dir) return ZY_ERR_INVALID_ARG;
    snprintf(e.state, sizeof e.state,
        "{\"context\": \"\", \"prev\": null, \"after\": \"\", \"history_len\": 0,"
        " \"last_costs\": {\"我們\": 0}, \"last_pieces\": {}, \"last_lm_scores\": {\"我們\": -1.5},"
        " \"counts\": {\"api_version\": %u, \"personal_path\": \"%s\", \"overrides_json\": %s, \"top_k\": %d,"
        " \"exact_top\": %d, \"prefix_budget\": %d, \"swaps\": %d, \"fuzzy\": %d, \"fusion\": %d, \"packs\": %d}}",
        c->api_version, TEXT(c->personal_path), c->overrides_json ? c->overrides_json : "null", c->top_k,
        c->exact_top, c->prefix_budget, c->enable_swaps, c->enable_fuzzy, c->enable_ngram_fusion, c->load_enabled_packs);
    e.has_lm = false;
    *out = &e;
    return ZY_OK;
}
void zy_engine_destroy(ZyEngine *e) { (void)e; }
ZyStatus zy_lm_create(const char *g, const char *p, const char *t, int32_t b, int32_t n, int32_t m, ZyLm **out) {
    (void)g; (void)p; (void)t; (void)b; (void)n; (void)m;
    if (out) *out = NULL;
    return ZY_OK;
}
void zy_lm_destroy(ZyLm *lm) { (void)lm; }
ZyStatus zy_engine_set_lm(ZyEngine *e, ZyLm *lm) { (void)e; (void)lm; return ZY_OK; }
ZyStatus zy_ngram_open(const char *p, ZyNgram **out) { (void)p; if (out) *out = NULL; return ZY_OK; }
void zy_ngram_destroy(ZyNgram *ng) { (void)ng; }
ZyStatus zy_engine_set_ngram(ZyEngine *e, ZyNgram *ng) { (void)e; (void)ng; return ZY_OK; }
ZyStatus zy_engine_attach_lm(ZyEngine *e, const char *g, const char *p, const char *t, int32_t b, int32_t n, int32_t m) {
    e->has_lm = g && !p && !t && b == ZY_BACKEND_METAL && n == 0 && m == 0;
    return ZY_OK;
}
ZyStatus zy_engine_attach_ngram(ZyEngine *e, const char *p) { return ZY_OK; }
bool zy_engine_has_lm(const ZyEngine *e) { return e->has_lm; }
bool zy_engine_is_degraded(const ZyEngine *e) { return false; }
ZyStatus zy_engine_rank(ZyEngine *e, const char *s, const char *r, const ZyRankResult **out) {
    if (!strcmp(s, "ㄅ")) return ZY_ERR_DEGRADED;
    e->result = (ZyRankResult){CANDIDATES, 2, 3.5, 1.25, 7, !strcmp(s, "ㄆ")};
    *out = &e->result;
    return ZY_OK;
}
ZyStatus zy_engine_set_context(ZyEngine *e, const char *b, const char *a, int32_t d, int32_t c) { return ZY_OK; }
ZyStatus zy_engine_observe_context(ZyEngine *e, const char *b, int32_t c) { return ZY_OK; }
ZyStatus zy_engine_commit(ZyEngine *e, const char *w, const char *s) { return ZY_OK; }
ZyStatus zy_engine_commit_english(ZyEngine *e, const char *t) { return ZY_OK; }
ZyStatus zy_engine_commit_text(ZyEngine *e, const char *t) { return ZY_OK; }
ZyStatus zy_engine_undo(ZyEngine *e, const char **out) { *out = NULL; return ZY_OK; }
ZyStatus zy_engine_boost_text(ZyEngine *e, const char *t, double ttl) { return ttl == 600.0 ? ZY_OK : ZY_ERR_INVALID_ARG; }
ZyStatus zy_engine_set_screen_text(ZyEngine *e, const char *t) { return ZY_OK; }
ZyStatus zy_engine_save(ZyEngine *e) { return ZY_ERR_IO; }
ZyStatus zy_engine_trim(ZyEngine *e, int32_t level) { return ZY_OK; }
ZyStatus zy_engine_precompute(ZyEngine *e, int32_t kind, const char *p) {
    return kind == ZY_PRECOMPUTE_FOR_CANDIDATES && !strcmp(p, "我們\n臥們") ? ZY_OK : ZY_ERR_INVALID_ARG;
}
ZyStatus zy_engine_request_json(ZyEngine *e, const char *r, const char **out) {
    *out = "{\"ok\": false, \"error\": \"unknown op\"}";
    return ZY_OK;
}
ZyStatus zy_engine_state_json(ZyEngine *e, const char **out) { *out = e->state; return ZY_OK; }
"""


def header_text():
    """zhiyin_core.h without comments and preprocessor lines."""
    with open(os.path.join(INCLUDE, "zhiyin_core.h"), encoding="utf-8") as f:
        text = re.sub(r"/\*.*?\*/", "", f.read(), flags=re.S)
    return re.sub(r"^\s*#.*$", "", text, flags=re.M)


def ctypes_of(declared):
    """The ctypes type of a C type, or of a parameter with its name."""
    words = re.sub(r"\bconst\b", "", declared).replace("*", " * ").split()
    if len(words) > 1 and words[-1] != "*":
        words.pop()  # the parameter's name
    return C_TYPES["".join(words)]


class TestDeclarations(unittest.TestCase):
    """PROTOTYPES, the structures and the enums are those of zhiyin_core.h."""

    def test_functions(self):
        found = {}
        for result, name, arguments in re.findall(r"([\w \t*]+?)\s*\b(zy_\w+)\s*\(([^)]*)\)\s*;", header_text()):
            arguments = [] if arguments.strip() == "void" else arguments.split(",")
            found[name] = (ctypes_of(result), [ctypes_of(a) for a in arguments])
        self.assertEqual(found, rust_engine.PROTOTYPES)

    def test_every_field_and_constant_is_declared(self):
        for name, structure in STRUCTURES.items():
            body = re.search(r"typedef struct %s \{(.*?)\}" % name, header_text(), re.S).group(1)
            self.assertEqual(re.findall(r"(\w+)\s*;", body), [field[0] for field in structure._fields_])
        for name, constants in ENUMS.items():
            body = re.search(r"typedef enum %s \{(.*?)\}" % name, header_text(), re.S).group(1)
            self.assertEqual(set(re.findall(r"\bZY_\w+", body)), set(constants))

    @unittest.skipUnless(CC, "no C compiler")
    def test_layout_and_values(self):
        """What the compiler makes of the header: each field's offset and size, each constant."""
        expected = {f"sizeof({name})": ctypes.sizeof(structure) for name, structure in STRUCTURES.items()}
        for name, structure in STRUCTURES.items():
            for field, _ in structure._fields_:
                expected[f"offsetof({name}, {field})"] = getattr(structure, field).offset
                expected[f"sizeof((({name} *)0)->{field})"] = getattr(structure, field).size
        for constants in ENUMS.values():
            expected.update({name: int(value) for name, value in constants.items()})
        expected["ZY_API_VERSION"] = rust_engine.API_VERSION
        lines = "".join(f'printf("%lld\\n", (long long)({expression}));' for expression in expected)
        with tempfile.TemporaryDirectory() as folder:
            program = os.path.join(folder, "layout")
            source = f'#include <stdio.h>\n#include "zhiyin_core.h"\nint main(void) {{ {lines} return 0; }}'
            subprocess.run([CC, "-I", INCLUDE, "-x", "c", "-", "-o", program], input=source, text=True, check=True)
            output = subprocess.run([program], capture_output=True, text=True, check=True).stdout
        self.assertEqual(dict(zip(expected, map(int, output.split()))), expected)


@unittest.skipUnless(CC, "no C compiler")
class TestCalls(unittest.TestCase):
    """Calls reach a real library, and its answers come back."""

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.library = os.path.join(folder.name, "stub.dylib")
        cls.model = os.path.join(folder.name, "model.gguf")
        open(cls.model, "w").close()
        subprocess.run([CC, "-shared", "-fPIC", "-w", "-I", INCLUDE, "-x", "c", "-", "-o", cls.library],
                       input=STUB, text=True, check=True)

    def engine(self, **kwargs):
        engine = rust_engine.RustEngine(data_dir=ROOT, library_path=self.library, **kwargs)
        self.addCleanup(engine.close)
        return engine

    def test_defaults(self):
        config = self.engine().personal.own.to_json()
        self.assertEqual(config, {
            "api_version": 1, "personal_path": "NULL", "overrides_json": None, "top_k": 50, "exact_top": -1,
            "prefix_budget": -1, "swaps": 1, "fuzzy": 1, "fusion": 0, "packs": 0,  # no LM: no fusion either
        })

    def test_overrides(self):
        engine = self.engine(gguf_path=self.model, backend_mode="metal", overrides={
            "const": {"NGRAM_NBEST": 20},
            "engine": {"top_k": 80, "exact_top": None, "prefix_budget": 4, "swaps": False, "weights": [1, 0, 0]},
        })
        config = engine.personal.own.to_json()
        self.assertEqual(config["overrides_json"], {"const": {"NGRAM_NBEST": 20}, "engine": {"weights": [1, 0, 0]}})
        self.assertEqual([config[k] for k in ("top_k", "exact_top", "prefix_budget", "swaps", "fusion")], [80, 0, 4, 0, 1])
        with self.assertRaisesRegex(ValueError, "model_id"):
            self.engine(overrides={"engine": {"model_id": "x"}})
        with self.assertRaisesRegex(ValueError, "exact_top"):
            self.engine(overrides={"engine": {"exact_top": 0}})

    def test_rank(self):
        engine = self.engine()
        self.assertEqual(engine.rank(["ㄨ", "ㄇ"]), (["我們", "臥們"], {"total": 3.5, "lm": 1.25, "scored": 7}))
        self.assertEqual(engine.candidates(["ㄨ", "ㄇ"]), {"我們": 0})
        self.assertEqual(engine.last_lm_scores(), {"我們": -1.5})
        engine.boost_text("知音")
        engine.precompute_for_candidates(["我們", "臥們"])
        self.assertIsNone(engine.undo())

    def test_errors_are_raised(self):
        engine = self.engine(gguf_path=self.model, backend_mode="metal")
        with self.assertRaisesRegex(rust_engine.RustEngineError, "zy_engine_rank: DEGRADED: stub error"):
            engine.rank(["ㄅ"])
        with self.assertRaisesRegex(rust_engine.RustEngineError, "without its LM"):
            engine.rank(["ㄆ"])
        with self.assertRaisesRegex(rust_engine.RustEngineError, "debug_learn: unknown op"):
            engine.personal.learn("我們", None)
        with self.assertRaisesRegex(ValueError, "NUL"):
            engine.set_context("前\0文")
        with self.assertRaisesRegex(rust_engine.RustEngineError, "no LM"):
            self.engine(gguf_path=self.model, backend_mode="cpu")  # the stub's attaches on metal only
        engine.close()
        with self.assertRaisesRegex(rust_engine.RustEngineError, "closed"):
            engine.rank(["ㄆ"])

    def test_a_library_without_the_interface_is_refused(self):
        old = os.path.join(os.path.dirname(self.library), "old.dylib")
        subprocess.run([CC, "-shared", "-x", "c", "-", "-o", old], input="int zy_api_version(void) { return 1; }",
                       text=True, check=True)
        with self.assertRaisesRegex(rust_engine.RustEngineError, "without 28 functions"):
            rust_engine.load_library(old)

    def test_the_environment_names_the_library(self):
        with mock.patch.dict(os.environ, {rust_engine.LIBRARY_ENV: self.library}):
            self.assertEqual(rust_engine.find_library(), self.library)
        with mock.patch.dict(os.environ, {rust_engine.LIBRARY_ENV: "/nowhere"}), self.assertRaises(rust_engine.RustEngineError):
            rust_engine.find_library()


class PythonCore:
    """The interface's functions, answered by the Python engine: called as
    ctypes functions are, without ctypes in between."""

    HANDLE = 1

    def zy_engine_default_config(self):
        return rust_engine.EngineConfig(exact_top=-1, prefix_budget=-1)

    def zy_engine_last_error(self, _):
        return b"none"

    def zy_engine_create(self, config, out):
        config = config._obj
        personal = eg.PersonalModel((config.personal_path or b"/nowhere").decode())
        use_lm = config.enable_ngram_fusion  # RustEngine asks for fusion with an LM only
        self.engine = eg.Engine(personal, use_lm=use_lm, swaps=config.enable_swaps, fuzzy=config.enable_fuzzy)
        self.engine.english = eg.load_english((config.messages_path or b"").decode())
        self.costs, self.lm_scores = {}, {}
        out._obj.value = self.HANDLE
        return 0

    def zy_lm_create(self, *_):
        return 0

    def zy_lm_destroy(self, *_):
        pass

    def zy_engine_set_lm(self, *_):
        return 0

    def zy_ngram_open(self, *_):
        return 0

    def zy_ngram_destroy(self, *_):
        pass

    def zy_engine_set_ngram(self, *_):
        return 0

    def zy_engine_attach_lm(self, *_):
        return 0

    def zy_engine_has_lm(self, _):
        return self.engine.lm is not None

    def zy_engine_destroy(self, _):
        self.engine = None

    def zy_engine_rank(self, _, symbols, raw_keys, out):
        ranked, timing = self.engine.rank(list(symbols.decode()), raw_keys and raw_keys.decode())
        self.lm_scores = {w: float(s) for w, s in self.engine.scores.exact.items()} if self.engine.scores else {}
        self.costs = self.engine.candidates(list(symbols.decode()), raw_keys and raw_keys.decode())
        texts = (ctypes.c_char_p * len(ranked))(*[word.encode() for word in ranked])
        out._obj.contents = rust_engine.RankResult(texts, len(ranked), timing["total"], timing["lm"], timing["scored"], False)
        return 0

    def zy_engine_set_context(self, _, before, after, deleted, cut):
        self.engine.set_context(before.decode(), after=None if after is None else after.decode(),
                                deleted=None if deleted < 0 else deleted)
        return 0

    def zy_engine_observe_context(self, _, before, cut):
        self.engine.observe_context(before.decode(), None if cut < 0 else bool(cut))
        return 0

    def zy_engine_commit(self, _, word, symbols):
        self.engine.commit(word.decode(), symbols=symbols and symbols.decode())
        return 0

    def zy_engine_commit_english(self, _, text):
        self.engine.commit_english(text.decode())
        return 0

    def zy_engine_commit_text(self, _, text):
        self.engine.commit_text(text.decode())
        return 0

    def zy_engine_undo(self, _, out):
        text = self.engine.undo()
        out._obj.value = None if text is None else text.encode()
        return 0

    def zy_engine_boost_text(self, _, text, ttl):
        self.engine.boost_text(text.decode(), ttl)
        return 0

    def zy_engine_trim(self, _, level):
        self.engine.forget_scores()
        return 0

    def zy_engine_precompute(self, _, kind, payload):
        if kind == rust_engine.PrecomputeKind.AFTER_CONTEXT:
            self.engine.precompute_after_context()
        elif kind == rust_engine.PrecomputeKind.FOR_SYMBOL:
            self.engine.precompute_for_symbol(payload.decode())
        else:
            self.engine.precompute_for_candidates(payload.decode().split("\n"))
        return 0

    def zy_engine_request_json(self, _, request, out):
        request = json.loads(request)
        if request["op"] == "debug_learn":
            self.engine.personal.learn(request["word"], request["prev"])
            self.engine.counts_changed()
        elif request["op"] == "debug_set_prev":
            self.engine.prev = request["prev"]
        out._obj.value = b'{"ok": true}'
        return 0

    def zy_engine_state_json(self, _, out):
        engine = self.engine
        out._obj.value = json.dumps({
            "context": engine.context, "prev": engine.prev, "after": engine.after, "history_len": len(engine.history),
            "counts": engine.personal.own.to_json(), "last_costs": self.costs, "last_pieces": engine.pieces,
            "last_lm_scores": self.lm_scores,
        }).encode()
        return 0


@contextlib.contextmanager
def python_core():
    """RustEngine drives a PythonCore while this lasts."""
    with (mock.patch.object(rust_engine, "find_library", lambda: "PythonCore"),
          mock.patch.object(rust_engine, "load_library", lambda path: PythonCore())):
        yield


def run_main(module, *arguments):
    """What `module`.main() prints, and its exit code."""
    out = io.StringIO()
    with mock.patch.object(sys, "argv", [module.__name__, *arguments]), contextlib.redirect_stdout(out):
        try:
            module.main()
            code = 0
        except SystemExit as stop:
            code = stop.code or 0
    return out.getvalue(), code


NO_LM = json.dumps({"engine": {"use_lm": False}})


@unittest.skipUnless(os.path.exists(os.path.join(eg.LEXICON, "BPMFBase.txt")) and os.path.exists(engine_trace.GSD),
                     "no lexicon or no GSD sentences")
class TestAgainstPythonEngine(unittest.TestCase):
    def test_recordings_of_the_same_engine_are_equal(self):
        with tempfile.TemporaryDirectory() as folder:
            python, rust = os.path.join(folder, "python.jsonl"), os.path.join(folder, "rust.jsonl")
            script = ("--cases", "25", "--override", NO_LM)
            self.assertEqual(run_main(engine_trace, "record", python, *script)[1], 0)
            with python_core():
                self.assertEqual(run_main(engine_trace, "record", rust, "--rust", *script)[1], 0)
            report, code = run_main(engine_trace, "compare", python, rust)
            with open(rust, encoding="utf-8") as f:
                operations = {json.loads(line)["op"] for line in f}
        self.assertEqual(code, 0, report)
        self.assertIn(" 0 differ", report)
        self.assertLessEqual({"rank", "commit", "undo", "deleted", "counts_changed"}, operations)

    def test_personal_counts_and_the_previous_word(self):
        personal = eg.PersonalModel(os.devnull + ".none")
        for _ in range(3):
            personal.learn("我們", None)
        with python_core(), rust_engine.RustEngine(personal=personal, english={"rust": "Rust"}) as engine:
            te.start_typing(engine, "昨天我們", "我們")
            self.assertEqual(engine.prev, "我們")
            self.assertEqual(engine.personal.own.to_json(), personal.own.to_json())
            self.assertEqual(engine._lib.engine.english, {"rust": "Rust"})


class TestHistory(unittest.TestCase):
    """RustEngine.set_context tells from the state alone what became of the history."""

    def follow(self, entries, old_context, context, length, unlearned=True):
        engine = object.__new__(rust_engine.RustEngine)  # only its history and the state read last
        engine._history = list(entries)
        engine._state_read = {"context": context, "history_len": length}
        taken_back = engine._follow_history(old_context, unlearned)
        return taken_back, [entry.text for entry in engine._history]

    COMMITTED = [rust_engine.HistoryEntry("今天", True), rust_engine.HistoryEntry("，", False), rust_engine.HistoryEntry("天氣", True)]

    def test_taken_back(self):
        self.assertEqual(self.follow(self.COMMITTED, "今天，天氣", "今天，", 2), (["天氣"], ["今天", "，"]))
        self.assertEqual(self.follow(self.COMMITTED, "今天，天氣", "今天", 1), (["天氣"], ["今天"]))
        self.assertEqual(self.follow(self.COMMITTED, "我：今天，天氣", "我：", 0), (["今天", "天氣"], []))

    def test_text_added_in_the_app(self):
        self.assertEqual(self.follow(self.COMMITTED, "今天，天氣", "今天，天氣 ok", 4), ([], ["今天", "，", "天氣", " ok"]))

    def test_replaced(self):
        self.assertEqual(self.follow(self.COMMITTED, "今天，天氣", "別的", 0, unlearned=False), ([], []))
        # The cursor moved back over every entry: nothing was taken back.
        self.assertEqual(self.follow(self.COMMITTED, "我：今天，天氣", "我：", 0, unlearned=False), ([], []))

    def test_a_state_nothing_explains(self):
        with self.assertRaises(rust_engine.RustEngineError):
            self.follow(self.COMMITTED, "今天，天氣", "別的", 2)


class TestCompareTraces(unittest.TestCase):
    def step(self, top, scores, counts="same"):
        return {"op": "rank", "keys": "ㄨㄇ", "context": "c", "prev": None, "after": "", "history": 0,
                "counts": counts, "top": top, "lm_scores": scores}

    def compare(self, before, after):
        with tempfile.TemporaryDirectory() as folder:
            paths = [os.path.join(folder, name) for name in ("a.jsonl", "b.jsonl")]
            for path, steps in zip(paths, (before, after)):
                with open(path, "w", encoding="utf-8") as f:
                    f.writelines(json.dumps(step) + "\n" for step in steps)
            return run_main(engine_trace, "compare", *paths)

    def test_scores_alone_are_no_difference(self):
        report, code = self.compare([self.step(["我們"], {"我們": -1.0})], [self.step(["我們"], {"我們": -1.0001})])
        self.assertEqual(code, 0)
        self.assertIn("LM scores in both: 1, differing by at most 1.0e-04", report)

    def test_a_swap_shows_the_scores_of_both(self):
        before = self.step(["我們", "臥們", "握"], {"我們": -1.0, "臥們": -1.00001, "握": -3.0})
        after = self.step(["臥們", "我們", "握"], {"我們": -1.00002, "臥們": -1.00001})
        report, code = self.compare([before, before], [after, {**after, "counts": "other"}])
        self.assertEqual(code, 1)
        self.assertIn("LM 我們: -1.000000 -> -1.000020 (-2.0e-05)", report)
        self.assertIn("LM 臥們: -1.000010 -> -1.000010 (+0.0e+00)", report)
        self.assertNotIn("LM 握", report)
        self.assertIn("differs in 2 of 2 rankings (100.000%), 1 of them from the same", report)


class TestComparedMetrics(unittest.TestCase):
    CASE = ux.UxCase("我們", ("ㄨㄛˇ", "ㄇㄣ˙"))

    def output(self, edits, **changes):
        summaries = {"with_ctx": {"full": {"edits_per_100_chars": edits}}}
        return {"engine": "python", "lm": "llama a.gguf", "cases_digest": "d", "summaries": summaries, **changes}

    def test_a_tenth_is_the_most_allowed(self):
        self.assertTrue(ux.is_within_delta(7.3, 7.4))
        self.assertFalse(ux.is_within_delta(7.3, 7.41))
        report = ux.render_comparison(self.output(7.3), self.output(7.5, engine="rust"))
        self.assertIn("| 7.30 | 7.50 | +0.20 | **否** |", report)
        self.assertNotIn("語言模型不同", report)
        self.assertIn("語言模型不同", ux.render_comparison(self.output(7.3, lm="mlx x"), self.output(7.3)))

    def test_only_the_same_cases_and_styles_compare(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(self.output(7.3), f)
            f.flush()
            ux.load_baseline(f.name, "d", ["with_ctx"], ["full"])
            with self.assertRaisesRegex(SystemExit, "同一批題目"):
                ux.load_baseline(f.name, "other", ["with_ctx"], ["full"])
            with self.assertRaisesRegex(SystemExit, "with_ctx/first"):
                ux.load_baseline(f.name, "d", ["with_ctx"], ["full", "first"])
        self.assertNotEqual(ux.cases_digest([self.CASE]), ux.cases_digest([self.CASE, self.CASE]))


class TestTypingEval(unittest.TestCase):
    def test_edits(self):
        self.assertEqual(te.count_edits("台灣的", "臺灣得"), 1)
        run = {"edits": [1, 0], "chars": 8}
        self.assertEqual(te.edits_per_100(run), "12.50")
        self.assertEqual(te.edits_per_100({"rank": [0]}), "-")

    def test_rust_worker_gets_the_options(self):
        """--rust runs Python's new, then rust, both on the same GGUF file."""
        workers = []

        def run(command, **_):
            workers.append((command, os.environ.get("ZHIYIN_LM_BACKEND"), os.environ.get("ZHIYIN_GGUF")))
            return types.SimpleNamespace(returncode=9)  # stops there

        with tempfile.NamedTemporaryFile(suffix=".gguf") as model, mock.patch.dict(os.environ):
            for configs in (["new"], ["rust"]):
                with mock.patch.object(te.subprocess, "run", run):
                    _, code = run_main(te, "--rust", "--rust-gguf", model.name, "--configs", *configs)
                self.assertEqual(code, 9)
            (new, *new_lm), (rust, *rust_lm) = workers
            self.assertNotIn("--rust", new)
            self.assertEqual(rust[-3:], ["--rust", "--rust-gguf", model.name])
            self.assertEqual([new_lm, rust_lm], [["llama", model.name]] * 2)


if __name__ == "__main__":
    unittest.main()
