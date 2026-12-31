#!/usr/bin/env python3
"""The Rust engine (rust/zhiyin-core) behind the interface of zhiyin/engine's
Engine that the evaluations use, so that evals/engine_trace.py,
evals/ux_metrics.py and evals/typing_eval.py can drive either one. For
development only: nothing that ships loads the core from Python.

Everything goes through the C interface front ends use,
rust/zhiyin-core/include/zhiyin_core.h; PROTOTYPES and the structures below
follow it declaration by declaration (tests/test_rust_engine.py compiles the
header and checks them). The library is $ZHIYIN_CORE_LIB if set, else what
cargo built in rust/target/release, else rust/target/debug:

  cargo build --release --manifest-path rust/Cargo.toml -p zhiyin-core
  .venv/bin/python evals/rust_engine.py ㄋㄏ          # what the core ranks for some keys

What the header leaves open, and this file relies on:

  zy_engine_state_json  an object with
      context, after      text
      prev                text or null
      history_len         a number
      counts              this machine's learned counts, as PersonalModel.own.to_json() gives them
      last_costs          {candidate: cost} of the latest zy_engine_rank as Engine.candidates()
                          gives them: before the rescues of reorder.py and fuzzy.py add theirs
      last_pieces         {candidate: [the words it joins]} (Engine.pieces)
      last_lm_scores      {candidate: log P(candidate | context)}, exact scores only (LmScores.exact)
  overrides_json        an object as evals/typing_eval.py's --override:
      {"const": {a constant of engine/tuning.py: value}, "engine": {"weights": [...]}}
  zy_engine_request_json  two requests that ime/server.py does not have, for the evaluations. Without
      them the core answers {"ok": false}, and only what needs them fails (RustEngineError):
      {"op": "debug_learn", "word": ..., "prev": ... | null}   PersonalModel.learn, then Engine.counts_changed
      {"op": "debug_set_prev", "prev": ... | null}             Engine.prev = ...
"""

import argparse
import collections
import ctypes
import enum
import functools
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "zhiyin")]
import engine as eg  # noqa: E402
from engine.session import overlap  # noqa: E402

API_VERSION = 1
LIBRARY_ENV = "ZHIYIN_CORE_LIB"
LIBRARY_NAME = {"darwin": "libzhiyin_core.dylib", "win32": "zhiyin_core.dll"}.get(sys.platform, "libzhiyin_core.so")
HISTORY_LIMIT = 50  # as Session.history's


# ------------------------------------------------------------ the C interface


class Status(enum.IntEnum):
    OK = 0
    INVALID_ARG = -1
    IO = -2
    MODEL = -3
    PANIC = -4
    DEGRADED = -5
    INTERNAL = -6


class BackendMode(enum.IntEnum):
    CPU = 0
    METAL = 1
    AUTO = 2


class TrimLevel(enum.IntEnum):
    LIGHT = 0
    AGGRESSIVE = 1
    UNLOAD_LM = 2


class PrecomputeKind(enum.IntEnum):
    AFTER_CONTEXT = 0
    FOR_SYMBOL = 1
    FOR_CANDIDATES = 2


class EngineConfig(ctypes.Structure):
    """ZyEngineConfig."""

    _fields_ = [
        ("api_version", ctypes.c_uint32),
        ("data_dir", ctypes.c_char_p),
        ("lexicon_mmap", ctypes.c_char_p),
        ("ngram_mmap", ctypes.c_char_p),
        ("personal_path", ctypes.c_char_p),
        ("config_path", ctypes.c_char_p),
        ("builtin_packs_dir", ctypes.c_char_p),
        ("user_packs_dir", ctypes.c_char_p),
        ("messages_path", ctypes.c_char_p),
        ("log_path", ctypes.c_char_p),
        ("v03_dir", ctypes.c_char_p),
        ("overrides_json", ctypes.c_char_p),
        ("top_k", ctypes.c_int32),
        ("exact_top", ctypes.c_int32),
        ("prefix_budget", ctypes.c_int32),
        ("max_prefix_cache", ctypes.c_int32),
        ("enable_swaps", ctypes.c_bool),
        ("enable_fuzzy", ctypes.c_bool),
        ("enable_ngram_fusion", ctypes.c_bool),
        ("load_enabled_packs", ctypes.c_bool),
    ]


class RankResult(ctypes.Structure):
    """ZyRankResult."""

    _fields_ = [
        ("candidates", ctypes.POINTER(ctypes.c_char_p)),
        ("count", ctypes.c_size_t),
        ("total_ms", ctypes.c_double),
        ("lm_ms", ctypes.c_double),
        ("scored", ctypes.c_int32),
        ("degraded", ctypes.c_bool),
    ]


_ENGINE = ctypes.c_void_p  # ZyEngine *, opaque
_TEXT = ctypes.c_char_p
_TEXT_OUT = ctypes.POINTER(ctypes.c_char_p)
_STATUS = ctypes.c_int
_INT = ctypes.c_int32

# function -> (what it returns, its arguments), in the header's order
PROTOTYPES = {
    "zy_api_version": (ctypes.c_uint32, []),
    "zy_engine_default_config": (EngineConfig, []),
    "zy_engine_last_error": (_TEXT, [_ENGINE]),
    "zy_engine_create": (_STATUS, [ctypes.POINTER(EngineConfig), ctypes.POINTER(_ENGINE)]),
    "zy_engine_destroy": (None, [_ENGINE]),
    "zy_lm_create": (_STATUS, [_TEXT, _TEXT, _TEXT, _INT, _INT, _INT, ctypes.POINTER(_ENGINE)]),
    "zy_lm_destroy": (None, [_ENGINE]),
    "zy_engine_set_lm": (_STATUS, [_ENGINE, _ENGINE]),
    "zy_ngram_open": (_STATUS, [_TEXT, ctypes.POINTER(_ENGINE)]),
    "zy_ngram_destroy": (None, [_ENGINE]),
    "zy_engine_set_ngram": (_STATUS, [_ENGINE, _ENGINE]),
    "zy_engine_attach_lm": (_STATUS, [_ENGINE, _TEXT, _TEXT, _TEXT, _INT, _INT, _INT]),
    "zy_engine_attach_ngram": (_STATUS, [_ENGINE, _TEXT]),
    "zy_engine_has_lm": (ctypes.c_bool, [_ENGINE]),
    "zy_engine_is_degraded": (ctypes.c_bool, [_ENGINE]),
    "zy_engine_rank": (_STATUS, [_ENGINE, _TEXT, _TEXT, ctypes.POINTER(ctypes.POINTER(RankResult))]),
    "zy_engine_set_context": (_STATUS, [_ENGINE, _TEXT, _TEXT, _INT, _INT]),
    "zy_engine_observe_context": (_STATUS, [_ENGINE, _TEXT, _INT]),
    "zy_engine_commit": (_STATUS, [_ENGINE, _TEXT, _TEXT]),
    "zy_engine_commit_english": (_STATUS, [_ENGINE, _TEXT]),
    "zy_engine_commit_text": (_STATUS, [_ENGINE, _TEXT]),
    "zy_engine_undo": (_STATUS, [_ENGINE, _TEXT_OUT]),
    "zy_engine_boost_text": (_STATUS, [_ENGINE, _TEXT, ctypes.c_double]),
    "zy_engine_set_screen_text": (_STATUS, [_ENGINE, _TEXT]),
    "zy_engine_save": (_STATUS, [_ENGINE]),
    "zy_engine_trim": (_STATUS, [_ENGINE, _INT]),
    "zy_engine_precompute": (_STATUS, [_ENGINE, _INT, _TEXT]),
    "zy_engine_request_json": (_STATUS, [_ENGINE, _TEXT, _TEXT_OUT]),
    "zy_engine_state_json": (_STATUS, [_ENGINE, _TEXT_OUT]),
}


class RustEngineError(RuntimeError):
    """The core, or its library, did not do what was asked."""


def find_library():
    """The path of the core's library (see the module's docstring)."""
    chosen = os.environ.get(LIBRARY_ENV)
    if chosen:
        if not os.path.isfile(chosen):
            raise RustEngineError(f"{LIBRARY_ENV} is {chosen}, which does not exist")
        return chosen
    built = [os.path.join(ROOT, "rust", "target", profile, LIBRARY_NAME) for profile in ("release", "debug")]
    for path in built:
        if os.path.isfile(path):
            return path
    raise RustEngineError(
        f"no {LIBRARY_NAME} in {' or '.join(map(os.path.dirname, built))}: build it with\n"
        "  cargo build --release --manifest-path rust/Cargo.toml -p zhiyin-core\n"
        f"or set {LIBRARY_ENV}")


@functools.cache
def load_library(path):
    """The library at `path`, its functions declared as in PROTOTYPES."""
    library = ctypes.CDLL(path)
    missing = [name for name in PROTOTYPES if not hasattr(library, name)]
    if missing:
        raise RustEngineError(f"{path} was built without {len(missing)} functions of zhiyin_core.h: "
                              f"{', '.join(missing)}")
    for name, (result, arguments) in PROTOTYPES.items():
        function = getattr(library, name)
        function.restype, function.argtypes = result, arguments
    version = library.zy_api_version()
    if version != API_VERSION:
        raise RustEngineError(f"{path} has version {version} of the interface; this file has {API_VERSION}")
    return library


def to_c(text):
    """`text` as the core takes it; None is NULL."""
    if text is None:
        return None
    if "\0" in text:
        raise ValueError("the core takes no text with a NUL character: it would be cut there")
    return text.encode()


def optional_bool(value):
    """The interface's int for a bool that may be unknown (None)."""
    return -1 if value is None else int(value)


# ------------------------------------------------------------ the engine

HistoryEntry = collections.namedtuple("HistoryEntry", "text committed")
# What Engine takes that the core takes too (Engine.__init__ documents them);
# `weights` goes in overrides_json, the others in ZyEngineConfig.
ENGINE_OPTIONS = {"top_k", "exact_top", "prefix_budget", "swaps", "fuzzy", "ngram_fusion", "use_lm", "weights"}


class RustEngine:
    """The core as zhiyin/engine's Engine; see it for what each method does.
    Use it from one thread. close(), or leaving a `with`, frees the core."""

    _handle = None  # what close() looks at, however far __init__ came
    _temporary = None

    def __init__(self, data_dir=None, lexicon_mmap=None, ngram_mmap=None, gguf_path=None, ple_path=None,
                 tokenizer_path=None, backend_mode="auto", personal_path=None, overrides=None,
                 personal=None, english=None, n_threads=0, library_path=None):
        """data_dir: default eg.DATA. lexicon_mmap, ngram_mmap: None leaves it
        to the core what to read in data_dir. gguf_path: the LM; None ranks
        without one. ple_path, tokenizer_path: default the files beside
        gguf_path (find_beside). backend_mode: "cpu", "metal" or "auto".
        personal_path: a model.json to start from; or `personal`, a
        PersonalModel whose counts are copied. overrides: as typing_eval.py's
        --override. english: {lowercase: form}, the user's English terms
        (Engine.english; none by default). n_threads: 0 for the core's choice."""
        self._state_read = None
        self._ranked_keys = None  # (symbols, raw keys) of the latest rank()
        self._history = collections.deque(maxlen=HISTORY_LIMIT)
        if personal is not None and personal_path is not None:
            raise ValueError("give personal or personal_path, not both")

        overrides = overrides or {}
        options = overrides.get("engine", {})
        unknown = sorted(set(options) - ENGINE_OPTIONS)
        if unknown:
            raise ValueError(f"the Rust engine takes no {', '.join(unknown)} "
                             f"(it takes {', '.join(sorted(ENGINE_OPTIONS))})")
        if not options.get("use_lm", True):
            gguf_path = None
        if gguf_path:
            ple_path = ple_path or find_beside(gguf_path, "ple_layer0.zyple")
            tokenizer_path = tokenizer_path or find_beside(gguf_path, "tokenizer.json")
        for path in (data_dir, lexicon_mmap, ngram_mmap, gguf_path, ple_path, tokenizer_path, personal_path):
            if path and not os.path.exists(path):
                raise FileNotFoundError(path)
        self.gguf_path, self.ple_path, self.tokenizer_path = gguf_path, ple_path, tokenizer_path
        self.backend_mode = BackendMode[backend_mode.upper()]

        self.library_path = library_path or find_library()
        self._lib = load_library(self.library_path)
        self._temporary = tempfile.TemporaryDirectory(prefix="zhiyin-rust-engine-")
        if personal is not None:
            personal_path = self._write_personal(personal)
        config = self._lib.zy_engine_default_config()
        config.api_version = API_VERSION
        config.data_dir = to_c(data_dir or eg.DATA)
        config.lexicon_mmap = to_c(lexicon_mmap)
        config.ngram_mmap = to_c(ngram_mmap)
        config.personal_path = to_c(personal_path)
        config.messages_path = to_c(self._write_messages(english) if english else None)
        config.overrides_json = to_c(core_overrides(overrides))
        config.load_enabled_packs = False  # Engine's default too: the user's choice is not the evaluations'
        config.enable_swaps = options.get("swaps", True)
        config.enable_fuzzy = options.get("fuzzy", True)
        # Engine.fusion is None without an LM, whatever ngram_fusion says.
        config.enable_ngram_fusion = options.get("ngram_fusion", True) and gguf_path is not None
        if "top_k" in options:
            config.top_k = options["top_k"]
        for name in ("exact_top", "prefix_budget"):
            if name in options:
                setattr(config, name, zero_for_no_limit(name, options[name]))

        try:
            self._create(config)
            if gguf_path:
                self._attach_lm(n_threads)
        except BaseException:
            self.close()
            raise

    def _create(self, config):
        handle = _ENGINE()
        status = self._lib.zy_engine_create(ctypes.byref(config), ctypes.byref(handle))
        self._handle = handle.value
        self._check(status, "zy_engine_create")
        if not self._handle:
            raise RustEngineError("zy_engine_create gave no engine")

    def _attach_lm(self, n_threads):
        self._call("zy_engine_attach_lm", to_c(self.gguf_path), to_c(self.ple_path), to_c(self.tokenizer_path),
                   self.backend_mode, n_threads, 0)
        if not self._lib.zy_engine_has_lm(self._handle):
            raise RustEngineError(f"the core has no LM after attaching {self.gguf_path}")

    def _write_personal(self, personal):
        """`personal`'s own counts as a model.json only this engine reads."""
        path = os.path.join(self._temporary.name, "model.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({**personal.own.to_json(), "english_seen": list(personal.seen)}, f, ensure_ascii=False)
        return path

    def _write_messages(self, english):
        """A messages.jsonl whose English terms (load_english) are `english`:
        the interface takes the messages, not the terms."""
        texts = [f"用 {form} 寫" for form in english.values()] * 2  # a term is one written twice
        if eg.english_vocabulary(texts) != english:
            raise ValueError("english has words that no message would teach as terms")
        path = os.path.join(self._temporary.name, "messages.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps({"text": text}, ensure_ascii=False) + "\n" for text in texts)
        return path

    # ------------------------------------------------------------ calls

    def _check(self, status, function):
        """Raise what the core says went wrong, if anything did."""
        if status == Status.OK:
            return
        name = Status(status).name if status in set(Status) else str(status)
        message = self._lib.zy_engine_last_error(self._handle)
        raise RustEngineError(f"{function}: {name}: {message.decode() if message else 'no message'}")

    def _call(self, function, *arguments):
        """Call one of the interface's functions that change the engine."""
        if not self._handle:
            raise RustEngineError(f"{function} on a closed engine")
        self._state_read = None
        self._check(getattr(self._lib, function)(self._handle, *arguments), function)

    def _state(self, field):
        """A field of zy_engine_state_json, read once between changes."""
        if self._state_read is None:
            out = ctypes.c_char_p()
            self._call("zy_engine_state_json", ctypes.byref(out))
            self._state_read = json.loads(out.value)
        if field not in self._state_read:
            raise RustEngineError(f"zy_engine_state_json gives no {field!r}")
        return self._state_read[field]

    def request(self, request):
        """The core's answer to one of ime/server.py's requests."""
        out = ctypes.c_char_p()
        self._call("zy_engine_request_json", to_c(json.dumps(request, ensure_ascii=False)), ctypes.byref(out))
        return json.loads(out.value)

    def _debug_request(self, request):
        """A request only the evaluations make (see the module's docstring)."""
        answer = self.request(request)
        if not answer.get("ok"):
            raise RustEngineError(f"the core did not do {request['op']}: {answer.get('error', 'no message')}")

    def close(self):
        """Free the core and what was written for it; nothing is saved."""
        if self._handle:
            self._lib.zy_engine_destroy(self._handle)
            self._handle = None
        if self._temporary:
            self._temporary.cleanup()
            self._temporary = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()

    # ------------------------------------------------------------ ranking

    def rank(self, symbols, raw_keys=None):
        """Ranked candidates, and timings in ms: {'total', 'lm', 'scored'}.
        Raises when the core fell back to ranking without its LM: that is
        not the engine under test."""
        keys = ("".join(symbols), None if raw_keys is None else "".join(raw_keys))
        self._ranked_keys = None
        result = ctypes.POINTER(RankResult)()
        self._call("zy_engine_rank", to_c(keys[0]), to_c(keys[1]), ctypes.byref(result))
        found = result.contents
        if self.gguf_path and found.degraded:
            raise RustEngineError("the core ranked without its LM")
        self._ranked_keys = keys
        # Copied: the core's memory is good until the next call only.
        ranked = [found.candidates[i].decode() for i in range(found.count)]
        return ranked, {"total": found.total_ms, "lm": found.lm_ms, "scored": found.scored}

    def candidates(self, symbols, raw_keys=None):
        """{candidate: cost}, unranked. The core gives those of its latest
        ranking, so keys other than its are ranked first."""
        if self._ranked_keys != ("".join(symbols), None if raw_keys is None else "".join(raw_keys)):
            self.rank(symbols, raw_keys)
        return self._state("last_costs")

    def last_lm_scores(self):
        """{candidate: log P(candidate | context)} of the latest ranking, for
        those with an exact score."""
        return self._state("last_lm_scores")

    @property
    def pieces(self):
        return {word: tuple(pieces) for word, pieces in self._state("last_pieces").items()}

    def boost_text(self, text, ttl=eg.tuning.BOOST_TTL):
        self._call("zy_engine_boost_text", to_c(text), ttl)

    def set_screen_text(self, text):
        self._call("zy_engine_set_screen_text", to_c(text))

    def precompute_after_context(self):
        self._precompute(PrecomputeKind.AFTER_CONTEXT)

    def precompute_for_symbol(self, symbol):
        self._precompute(PrecomputeKind.FOR_SYMBOL, symbol)

    def precompute_for_candidates(self, candidates):
        self._precompute(PrecomputeKind.FOR_CANDIDATES, "\n".join(candidates))

    def _precompute(self, kind, payload=None):
        self._call("zy_engine_precompute", kind, to_c(payload))

    def forget_scores(self):
        """Empty the core's caches (no ranking may depend on them)."""
        self._call("zy_engine_trim", TrimLevel.LIGHT)

    # ------------------------------------------------------------ the session

    def commit(self, word, symbols=None):
        self._call("zy_engine_commit", to_c(word), to_c("".join(symbols) if symbols else None))
        self._history.append(HistoryEntry(word, committed=True))

    def commit_english(self, text):
        self._call("zy_engine_commit_english", to_c(text))
        self._history.append(HistoryEntry(text, committed=True))

    def commit_text(self, text):
        self._call("zy_engine_commit_text", to_c(text))
        self._history.append(HistoryEntry(text, committed=False))

    def undo(self):
        out = ctypes.c_char_p()
        self._call("zy_engine_undo", ctypes.byref(out))
        if out.value is None:
            return None
        if self._history:
            self._history.pop()
        return out.value.decode()

    def set_context(self, before, after=None, deleted=None, cut=None):
        """Returns the words taken back, as Engine.set_context, but for two
        rare cases, both leaving no history, that cannot be told from
        outside: words taken back right before the whole context was
        replaced, and words that had taught nothing ("the")."""
        old_context, old_length, old_counts = self.context, self._state("history_len"), self._state("counts")
        self._call("zy_engine_set_context", to_c(before), to_c(after),
                   -1 if deleted is None else deleted, optional_bool(cut))
        if self.context == old_context and self._state("history_len") == old_length:
            return []
        return self._follow_history(old_context, unlearned=self._state("counts") != old_counts)

    def _follow_history(self, old_context, unlearned):
        """Bring _history up to what zy_engine_set_context did to the core's:
        dropped it all (a new context), or took back its last few entries,
        then perhaps added one for text the app has beyond ours. `unlearned`:
        whether the learned counts changed, as they do when commits are taken
        back: that tells dropping every entry from taking every one back.
        Returns the commits taken back."""
        length, context = self._state("history_len"), self.context
        if length == 0 and not unlearned:
            self._history.clear()
            return []
        entries, kept = list(self._history), old_context
        for remaining in range(len(entries), -1, -1):
            if remaining < len(entries):
                kept = kept[:max(0, len(kept) - len(entries[remaining].text))]
            shared = overlap(kept, context)
            # Past MAX_CONTEXT_CHARS the session keeps only the last CLIENT_CONTEXT_CHARS.
            was_cut = shared > 0 and len(context) == eg.tuning.CLIENT_CONTEXT_CHARS
            added = [HistoryEntry(context[shared:], committed=False)] if context[shared:] else []
            if (shared == len(kept) or was_cut) and length == min(remaining + len(added), HISTORY_LIMIT):
                self._history = collections.deque(entries[:remaining] + added, maxlen=HISTORY_LIMIT)
                return [entry.text for entry in entries[remaining:] if entry.committed]
        if length == 0:  # taken back, then replaced: which ones is not known
            self._history.clear()
            return []
        raise RustEngineError(f"zy_engine_set_context left {length} history entries, "
                              f"which nothing it may do to the {len(entries)} before explains")

    def observe_context(self, before, cut=None):
        self._call("zy_engine_observe_context", to_c(before), optional_bool(cut))

    @property
    def history(self):
        """The session's entries, newest last (HistoryEntry). The core tells
        only how many it has, so they are followed here, and checked."""
        length = self._state("history_len")
        if length != len(self._history):
            raise RustEngineError(f"the core has {length} history entries where Engine has {len(self._history)}")
        return self._history

    @property
    def context(self):
        return self._state("context")

    @property
    def after(self):
        return self._state("after")

    @property
    def prev(self):
        return self._state("prev") or None

    @prev.setter
    def prev(self, word):
        """Nothing is asked of the core when it makes no difference: the
        previous word counts only by what was typed after it before."""
        learned = self._state("counts").get("unigram", {})
        if word != self.prev and (learned.get(word) or learned.get(self.prev)):
            self._debug_request({"op": "debug_set_prev", "prev": word})

    # ------------------------------------------------------------ what it knows

    @functools.cached_property
    def readings(self):
        """{word: its readings}, as Engine.readings: the checkout's lexicon
        read by Python, since the core does not give its own."""
        return eg.load_lexicon()[1]

    @property
    def personal(self):
        return RustPersonal(self)

    def counts_changed(self):
        """Nothing: RustPersonal.learn tells the core already."""


class RustPersonal:
    """What the evaluations use of PersonalModel, on the core's counts."""

    def __init__(self, engine):
        self._engine = engine

    @property
    def own(self):
        return self

    def to_json(self):
        return self._engine._state("counts")

    def learn(self, word, prev):
        self._engine._debug_request({"op": "debug_learn", "word": word, "prev": prev})


def core_overrides(overrides):
    """ZyEngineConfig.overrides_json for `overrides`; None for none."""
    rest = {"const": overrides.get("const", {}),
            "engine": {k: v for k, v in overrides.get("engine", {}).items() if k == "weights"}}
    rest = {part: values for part, values in rest.items() if values}
    return json.dumps(rest, ensure_ascii=False) if rest else None


def zero_for_no_limit(name, value):
    """A limit as ZyEngineConfig has it, where 0 stands for Engine's None."""
    if value is None:
        return 0
    if value < 1:
        raise ValueError(f"the Rust engine takes no {name} of {value}")
    return value


def find_beside(gguf_path, name):
    """The model's companion file `name`: MODEL.NAME beside MODEL.gguf, else
    NAME in the same folder, else None."""
    stem = os.path.splitext(gguf_path)[0]
    for path in (f"{stem}.{name}", os.path.join(os.path.dirname(gguf_path), name)):
        if os.path.isfile(path):
            return path
    return None


# ------------------------------------------------------------ the evaluations' options

# option -> its help
FILE_OPTIONS = {
    "--rust-gguf": "the LM for the Rust engine (default: what Python's llama.cpp backend uses, $ZHIYIN_GGUF or "
                   f"{os.path.basename(eg.GGUF_MODEL)} in data/models)",
    "--rust-ple": "its PLE table, ZYPLE001 (default: MODEL.ple_layer0.zyple or ple_layer0.zyple beside it)",
    "--rust-tokenizer": "its tokenizer.json (default: MODEL.tokenizer.json or tokenizer.json beside it)",
    "--rust-ngram": "the character n-gram, ZYNG0001 (default: the core's choice)",
    "--rust-lexicon": "the lexicon, ZYLX0001 (default: the text files in data/)",
}


def existing_file(path):
    if not os.path.isfile(path):
        raise argparse.ArgumentTypeError(f"no file {path}")
    return os.path.abspath(path)


def add_arguments(parser, rust_help):
    """--rust (`rust_help`: what it does there) and the --rust-* options."""
    group = parser.add_argument_group("the Rust engine", f"evals/rust_engine.py; ${LIBRARY_ENV} sets its library")
    group.add_argument("--rust", action="store_true", help=rust_help)
    for option, text in FILE_OPTIONS.items():
        group.add_argument(option, type=existing_file, metavar="FILE", help=text)
    group.add_argument("--rust-backend", choices=[mode.name.lower() for mode in BackendMode],
                       help="where its LM runs (default: auto)")


def given_arguments(args):
    """The --rust-* options given, as arguments for another process."""
    options = [*FILE_OPTIONS, "--rust-backend"]
    values = {option: getattr(args, option[2:].replace("-", "_")) for option in options}
    return [part for option, value in values.items() if value is not None for part in (option, value)]


def check_arguments(parser, args):
    """Refuse --rust-* options that nothing would read."""
    if not args.rust and given_arguments(args):
        parser.error(f"{given_arguments(args)[0]} needs --rust")


def chosen_gguf(args, overrides=None):
    """The LM file the arguments choose; None when `overrides` leave the LM out."""
    if not (overrides or {}).get("engine", {}).get("use_lm", True):
        return None
    return args.rust_gguf or eg.gguf_model()


def engine_from_arguments(args, overrides=None, personal=None, english=None):
    """The RustEngine that the --rust-* options describe; exits with the
    reason when it cannot be had. Says on stderr which files it uses."""
    gguf = chosen_gguf(args, overrides)
    if gguf and not os.path.isfile(gguf):
        sys.exit(f"{gguf} missing: give the Rust engine an LM with --rust-gguf")
    try:
        engine = RustEngine(
            lexicon_mmap=args.rust_lexicon, ngram_mmap=args.rust_ngram, gguf_path=gguf, ple_path=args.rust_ple,
            tokenizer_path=args.rust_tokenizer, backend_mode=args.rust_backend or "auto",
            overrides=overrides, personal=personal, english=english)
    except (RustEngineError, OSError, ValueError) as error:
        sys.exit(f"the Rust engine did not start: {error}")
    files = {"library": engine.library_path, "LM": engine.gguf_path, "PLE": engine.ple_path,
             "tokenizer": engine.tokenizer_path, "n-gram": args.rust_ngram, "lexicon": args.rust_lexicon}
    used = ", ".join(f"{name} {path or 'not given'}" for name, path in files.items())
    print(f"Rust engine: {used}; backend {engine.backend_mode.name.lower()}", file=sys.stderr, flush=True)
    return engine


def main():
    parser = argparse.ArgumentParser(description="Rank some keys with the Rust engine.")
    parser.add_argument("symbols", help="Zhuyin symbols, e.g. ㄋㄏ")
    parser.add_argument("--context", default="", help="the text before the cursor")
    parser.add_argument("--no-lm", action="store_true", help="rank by the lexicon alone")
    add_arguments(parser, "implied here")
    args = parser.parse_args()
    overrides = {"engine": {"use_lm": False}} if args.no_lm else {}
    with engine_from_arguments(args, overrides) as engine:
        engine.set_context(args.context)
        ranked, timing = engine.rank(args.symbols)
        scores = engine.last_lm_scores()
        for word in ranked[:12]:
            print(word, f"{scores[word]:.4f}" if word in scores else "")
        print(f"{len(ranked)} candidates, {timing['total']:.1f} ms, {timing['lm']:.1f} ms in the LM")


if __name__ == "__main__":
    main()
