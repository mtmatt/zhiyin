#!/usr/bin/env python3
"""Candidate engine for abbreviated Zhuyin input, as measured in evals/personal_eval.py.

The user types (Dachen keyboard) each character as its first Zhuyin symbol
followed by any of its remaining symbols in order: the first symbol only, the
whole syllable, or anything between, character by character. Candidates are
every lexicon word consistent with some split of the typed symbols into
characters, plus joins of several words when the text is no single word and,
for Zhuyin typed without tones, the texts a character n-gram of Taiwanese
writing reads the keys as (each character typed as its whole syllable, or as
its first symbol: see PREFIX_LATTICE), ranked by

    P = 0.7·P_lm(w | text so far) + 0.1·P_personal(w) + 0.2·P_personal(w | previous word)

(the cache-LM mixture that won in evals/personal_eval.py). Only the top-K by
personal/corpus frequency plus every word the user has typed before are scored
by the LM; the rest follow by corpus frequency. P_lm of a Chinese word is
first adjusted by a character n-gram of Taiwanese writing, by how common the
readings typed are for its characters where the word leaves them open and,
for Zhuyin typed without tones, by a model of how the keys were typed (see
NGRAM_WEIGHT). When the user types in the middle of a sentence, the n-gram
also scores how each word runs into the Chinese text after the cursor, and
the LM can re-rank the first few by it (RIGHT_NGRAM_WEIGHT, RIGHT_LM_TOP).
Every commit updates the personal counts, which are saved as JSON.

Self-test (correctness and latency, no UI):
  .venv/bin/python zhiyin/engine.py --selftest 200
"""

import argparse
import collections
import hashlib
import itertools
import json
import math
import os
import re
import socket
import statistics
import subprocess
import sys
import time
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import char_ngram  # noqa: E402
import collision_stats as cs  # noqa: E402
import platforms  # noqa: E402
from lm import ContextLM, make_segmenter, read_messages  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# The folder holding this one (zhiyin/) and ime/: the checkout, or the app's
# Contents/Resources/engine.
ROOT = os.path.dirname(HERE)
# Two ways to run: from this checkout (a "repo run", the developer's setup),
# or from the installed app (a "bundled run": release/build_app.sh copies
# zhiyin/ and ime/'s Python files to Zhiyin.app/Contents/Resources/engine and
# the data they read to Contents/Resources/data, both read-only and signed).
# A bundled run is one with ZHIYIN_BUNDLED=1 in the environment (the app and
# its login agent set it) or with the BUNDLED_MARK file that build_app.sh
# writes in ROOT, beside zhiyin/ (so the bundled ime/sync.py works when run
# by hand). It keeps the user's own files in SUPPORT instead of
# data/personal/.
BUNDLED_MARK = os.path.join(ROOT, "BUNDLED")
BUNDLED = os.environ.get("ZHIYIN_BUNDLED") == "1" or os.path.exists(BUNDLED_MARK)
# Where the read-only data lives (lexicons, the n-gram table, the LM):
# ZHIYIN_DATA if set, else the checkout's data/; in the app, data/ beside
# ROOT (Resources/data beside Resources/engine). A checkout never looks
# above ROOT: a sibling data/ there is someone else's.
DATA = os.environ.get("ZHIYIN_DATA") or (
    os.path.join(os.path.dirname(ROOT), "data")
    if BUNDLED and not os.path.isdir(os.path.join(ROOT, "data"))
    else os.path.join(ROOT, "data")
)
LEXICON = os.path.join(DATA, "mcbopomofo")
# Words and counts from modern writing (tools/modern_corpus.py build), merged with
# McBopomofo's when present: its words, and its counts scaled to the same
# total times MODERN_WEIGHT added to McBopomofo's.
MODERN = os.path.join(DATA, "corpora", "ptt")
MODERN_WEIGHT = float(os.environ.get("ZHIYIN_MODERN_WEIGHT", "1"))  # 0 leaves them out
SUPPORT = platforms.SUPPORT
# Where SUPPORT was before the input method was renamed 知音 (adopt_old_support).
OLD_SUPPORT = platforms.OLD_SUPPORT
CONFIG = os.path.join(SUPPORT, "config.json")  # {"sync_dir": "...", "log": ...}; see read_config
# The user's own files, unless sync moves the counts (storage()): the
# checkout's data/personal/ for a repo run (never under ZHIYIN_DATA, which
# may point at a copy of the public data only), SUPPORT for a bundled run.
PERSONAL_DIR = SUPPORT if BUNDLED else os.path.join(ROOT, "data", "personal")
PERSONAL = os.path.join(PERSONAL_DIR, "model.json")
MESSAGES = os.path.join(PERSONAL_DIR, "messages.jsonl")
# The typing log (ime/server.py, ime/log_report.py), written only when turned
# on: see log_path().
DEFAULT_LOG = os.path.join(PERSONAL_DIR, "ime_log.jsonl")


def read_config():
    """The settings in CONFIG ({} when there are none). Keys:
      sync_dir  the shared folder for the counts (ime/sync.py enable)
      log       true: keep the typing log at DEFAULT_LOG; a path: keep it
                there; false or absent: no log (ime/settings.py log on|off)
    """
    adopt_old_support()
    try:
        with open(CONFIG, encoding="utf-8") as f:
            config = json.load(f)
    except FileNotFoundError:
        return {}
    return config if isinstance(config, dict) else {}


def write_config(**changes):
    """Set the given keys of CONFIG (None removes one), keeping the others;
    written aside and moved into place, so a reader never sees half a file."""
    config = read_config()
    for key, value in changes.items():
        if value is None:
            config.pop(key, None)
        else:
            config[key] = value
    os.makedirs(SUPPORT, mode=0o700, exist_ok=True)
    tmp = CONFIG + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False)
    os.replace(tmp, CONFIG)


def log_path(config=None):
    """Where the typing log goes, or None when it is off (the default).

    It is on only when CONFIG says "log": true (DEFAULT_LOG) or names a file
    ("log": "~/somewhere/ime_log.jsonl"). ime/server.py writes it and
    ime/log_report.py reads it from here."""
    setting = (read_config() if config is None else config).get("log")
    if isinstance(setting, str) and setting:
        return os.path.abspath(os.path.expanduser(setting))
    return DEFAULT_LOG if setting is True else None


def adopt_old_support():
    """Move the files that outlive a restart (the sync setting, this machine's
    id, the shared-counts mark) from OLD_SUPPORT into SUPPORT, where SUPPORT
    has none of its own: without them a machine that synced would fall back
    to its own counts under a new id. read_config() (so storage()) and
    machine_id() run it first, so no entry point reads either before it."""
    if not os.path.isdir(OLD_SUPPORT):
        return
    os.makedirs(SUPPORT, mode=0o700, exist_ok=True)
    for name in ("config.json", "machine-id", "shared-counts"):
        old, new = os.path.join(OLD_SUPPORT, name), os.path.join(SUPPORT, name)
        if os.path.exists(old) and not os.path.exists(new):
            os.replace(old, new)


# Standard Dachen (大千) layout. Space is the first tone.
DACHEN = {
    "1": "ㄅ", "q": "ㄆ", "a": "ㄇ", "z": "ㄈ",
    "2": "ㄉ", "w": "ㄊ", "s": "ㄋ", "x": "ㄌ",
    "3": "ˇ", "e": "ㄍ", "d": "ㄎ", "c": "ㄏ",
    "4": "ˋ", "r": "ㄐ", "f": "ㄑ", "v": "ㄒ",
    "5": "ㄓ", "t": "ㄔ", "g": "ㄕ", "b": "ㄖ",
    "6": "ˊ", "y": "ㄗ", "h": "ㄘ", "n": "ㄙ",
    "7": "˙", "u": "ㄧ", "j": "ㄨ", "m": "ㄩ",
    "8": "ㄚ", "i": "ㄛ", "k": "ㄜ", ",": "ㄝ",
    "9": "ㄞ", "o": "ㄟ", "l": "ㄠ", ".": "ㄡ",
    "0": "ㄢ", "p": "ㄣ", ";": "ㄤ", "/": "ㄥ",
    "-": "ㄦ", " ": cs.TONE1,
}
KEY_OF = {sym: key for key, sym in DACHEN.items()}
TONE_SYMBOLS = set(cs.TONE_MARKS + cs.TONE1)

_INITIALS = tuple("ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙ")
_PHONETIC_PAIRS = (
    ("ㄋ", "ㄌ"), ("ㄓ", "ㄗ"), ("ㄔ", "ㄘ"), ("ㄕ", "ㄙ"),
    ("ㄈ", "ㄏ"), ("ㄅ", "ㄈ"), ("ㄉ", "ㄗ"),
)


def _build_fuzzy_neighbors():
    """Map each Zhuyin initial to nearby initials on a grid-aligned QWERTY
    layout (same row adjacent column, or same column adjacent row — ignoring
    physical row stagger) plus common Taiwanese phonetic confusions."""
    rows = ("1234567890-", "qwertyuiop", "asdfghjkl;", "zxcvbnm,./")
    pos = {ch: (r, c) for r, row in enumerate(rows) for c, ch in enumerate(row)}
    neighbors = {s: set() for s in _INITIALS}
    for s1 in _INITIALS:
        p1 = pos.get(KEY_OF[s1])
        if not p1:
            continue
        for s2 in _INITIALS:
            if s1 == s2:
                continue
            p2 = pos.get(KEY_OF[s2])
            if p2 and abs(p1[0] - p2[0]) + abs(p1[1] - p2[1]) == 1:
                neighbors[s1].add(s2)
    for a, b in _PHONETIC_PAIRS:
        neighbors[a].add(b)
        neighbors[b].add(a)
    return {k: tuple(sorted(v)) for k, v in neighbors.items()}


_FUZZY_NEIGHBORS = _build_fuzzy_neighbors()

FUZZY_PENALTY = 4.0     # nats penalty: fuzzy candidate must be >e^4 (~55x) likelier in LM
FUZZY_MIN_OCC = 10      # minimum corpus count for a fuzzy lexicon match (unless user typed it)
FUZZY_GATE_OCC = 50     # skip fuzzy rescue if exact top-1 is already a lexicon word >= this count
FUZZY_MAX_CANDS = 15    # cap on fuzzy candidates scored by the LM
FUZZY_PERSONAL_WEIGHT = 100  # personal count multiplier matching _match()

# In-memory working-set boost (e.g. recently copied clipboard text): never
# persisted to disk or logs; expires after BOOST_TTL seconds.
BOOST_TTL = 600.0
BOOST_MAX_WORDS = 64
BOOST_BONUS = 8.0       # nats added to LM mixture score so copied rare nouns beat common words
BOOST_COMMON_OCC = 2_000  # skip common lexicon words when extracting from long text
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
_INVISIBLE_RE = re.compile(r"[\ufeff\u200b\u200c\u200d\u2060]")


def _strip_invisible(text):
    """Strip BOM / zero-width invisible chars inserted by Electron/Chromium editors."""
    return _INVISIBLE_RE.sub("", text) if text else ""
MAX_CONTEXT_CHARS = 400  # past this, the LM is re-primed with the last CLIENT_CONTEXT_CHARS
# How much text before the cursor the input method sends; must match the 200
# in textBeforeCursor (ime/macos/InputController.swift).
CLIENT_CONTEXT_CHARS = 200
ENGLISH_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*")
ENGLISH_MAX_LEN = 20  # longer tokens are hashes, base64, paths: never terms
# Common English function words: never terms, even beside Chinese text.
ENGLISH_STOPWORDS = frozenset(
    "a an and are as at be but by can do for from had has have he her his i if in "
    "into is it its me my no not of on or our she so than that the their them then "
    "there these they this to too us was we were what when which who will with you your"
    .split()
)
_SPACES = " \t\u3000"
ENGLISH_FALLBACK = True
ENGLISH_DICT_PATH = "/usr/share/dict/words"
# Modern dev/tool words missing from /usr/share/dict/words (alpha, len >= 3).
DEV_ENGLISH_WORDS = frozenset(
    "api bash claude cli conda diff docker ecpay gguf git github gitlab gui http "
    "https json jwt linux llm lora macos mcp mlx npm npx nvim oauth orm pip pnpm "
    "puml repo sdk sql ssh tls toml uri url venv vim vscode yaml zsh"
    .split()
)


def english_terms(text):
    """English words in text that read as terms inside Chinese, as regex matches.

    A term sits right next to a Chinese character (spaces between allowed) on
    at least one side, like Rust in 「我用 Rust 寫」; words inside an English
    sentence are not terms. Stopwords and over-long tokens are left out.
    """
    for m in ENGLISH_WORD.finditer(text):
        word = m.group()
        if not 2 <= len(word) <= ENGLISH_MAX_LEN or word.lower() in ENGLISH_STOPWORDS:
            continue
        before = text[: m.start()].rstrip(_SPACES)[-1:]
        after = text[m.end():].lstrip(_SPACES)[:1]
        if (before and cs.is_cjk(before)) or (after and cs.is_cjk(after)):
            yield m


def load_english(messages_path):
    """The user's own English terms (english_vocabulary) in the messages at
    `messages_path`; none if there are none."""
    if not messages_path or not os.path.exists(messages_path):
        return {}
    with open(messages_path, encoding="utf-8") as f:
        return english_vocabulary(json.loads(line)["text"] for line in f)


def english_vocabulary(texts):
    """{lowercase: form to insert}: the terms (see english_terms) written at
    least twice in `texts` (rust, kernel, DMA), in the casing used most; not
    general English, which this input method is not for."""
    forms = collections.defaultdict(collections.Counter)
    for text in texts:
        for m in english_terms(text):
            forms[m.group().lower()][m.group()] += 1
    return {low: counts.most_common(1)[0][0] for low, counts in forms.items() if sum(counts.values()) >= 2}


_english_dict_cache: dict[str, frozenset[str]] = {}


def load_english_dict(path=None):
    """Cached frozenset of lowercase 3+ letter ASCII English words for
    forgotten-mode fallback, combining the system wordlist with dev terms."""
    dict_path = ENGLISH_DICT_PATH if path is None else str(path)
    cached = _english_dict_cache.get(dict_path)
    if cached is not None:
        return cached
    words = set(DEV_ENGLISH_WORDS)
    try:
        with open(dict_path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                w = line.strip().lower()
                if len(w) >= 3 and w.isascii() and w.isalpha():
                    words.add(w)
    except OSError:
        pass
    frozen = frozenset(words)
    _english_dict_cache[dict_path] = frozen
    return frozen


INITIALS = set("ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙ")
MEDIALS = set("ㄧㄨㄩ")


def category(sym):
    """Position class inside a syllable: initial < medial < final < tone."""
    if sym in INITIALS:
        return 0
    if sym in MEDIALS:
        return 1
    return 3 if sym in TONE_SYMBOLS else 2


def segmentations(symbols, limit=256):
    """Ways to split typed symbols into per-character groups, with their cost.

    A symbol joins the current group only if it comes later in a syllable than
    the group's last symbol (initial < medial < final < tone); a tone mark
    never starts a group. ㄨㄛˇㄇ → (ㄨㄛˇ, ㄇ) or (ㄨ, ㄛˇ, ㄇ).

    When a tone was typed (the user is spelling syllables out), the cost
    counts the symbols that could have joined the previous group but start a
    new one instead, so extra symbols read first as more of the character
    before (ㄍㄣˉ is 跟 before 感恩). Without a tone the splits cost the same
    and the ranking decides: ㄇㄧ must find 沒有 as readily as 米 (measured
    from the IME log: with the cost, abbreviations like ㄇㄧ, ㄌㄨ, ㄊㄢ put
    沒有, 另外, 圖案 past the first page). Returns [(groups, cost)].
    """
    out = []
    spelled_out = any(category(sym) == 3 for sym in symbols)

    def walk(i, groups, cost):
        if len(out) >= limit:
            return
        if i == len(symbols):
            out.append((tuple(groups), cost))
            return
        sym = symbols[i]
        can_join = bool(groups) and category(sym) > category(groups[-1][-1])
        if can_join:
            walk(i + 1, groups[:-1] + [groups[-1] + sym], cost)
        if category(sym) != 3:
            walk(i + 1, groups + [sym], cost + (can_join and spelled_out))

    walk(0, [], 0)
    # Fewer characters first among equal costs: the first few splits (word
    # joins use 16) stay the plausible ones when typing without tones.
    return sorted(out, key=lambda x: (x[1], len(x[0])))


ENGLISH_MIN_COUNT = 2  # sightings before a learned English term becomes a candidate
SEEN_LIMIT = 5000  # remembered English occurrences in context, for dedup
ENGLISH_LIMIT = 3000  # learned terms kept; past it, ones seen only once are dropped
OCCURRENCE_PREFIX = 16  # characters before a term that identify its occurrence
EXACT_TOP = 9  # candidates ranked exactly (one page); the rest by an upper bound
PREFIX_BUDGET = 12  # max unique trie prefixes scored per keystroke in fast mode
PRECOMPUTE_PREFIXES = 16  # top 1st-token prefixes speculatively precomputed after key 1
LM_BEAM = 8  # partial texts kept per position when the LM joins words (_lm_compose)
LM_KEEP = 8  # joined texts it offers per split
# With n-gram fusion, for keys that no split reads as whole syllables
# throughout (abbreviated input, or a syllable not finished yet), these
# instead (None: LM_BEAM, LM_KEEP); for keys typed in full a wider beam only
# costs time, on the splits that misread them (ㄨㄛ|ㄇ|ㄣ for ㄨㄛㄇㄣ). Of the
# targets that evals/typing_eval.py's abbreviated styles never offered (seed 1), a
# fifth were cut by the beam of 8. At 16 (seed 1, 150 cases per set), its
# styles first, lastfull and mixedT gained 1.2 points of top-1 (24 cases
# fixed, 5 broken), but a keystroke of abbreviated input took 35-40 ms more
# at the median and 85-120 ms more at p95 (to about 120 and 250 ms), and one
# within a syllable typed in full 180-200 ms more at p95: off until cheaper.
LM_BEAM_ABBREVIATED = None
LM_KEEP_ABBREVIATED = None
LM_SPLITS = 2  # splits of the typed symbols it joins words for
# Characters it joins for: from 3 (for two, a join such as 剪面 can outscore
# the lexicon's 見面 at the same cost). Past 6, only words spelled out in
# whole syllables join: longer input is rarely abbreviated, and abbreviated
# characters each let in dozens of words to estimate.
LM_MIN_GROUPS = 3
LM_MAX_ABBREVIATED_GROUPS = 6
LM_CHAR_SHARE = 0.02  # a character it joins: this share of its commonest homophone's frequency
# And a reading it joins it with, as the n-gram's lattices read it too
# (Engine._reading_in_use): this share of the character's use in words.
LM_READING_SHARE = 0.005
# A word chosen before for the same Zhuyin: its score gains PICK_BONUS *
# log(1 + times chosen) nats (one pick ~2, three ~4), for input of at least
# PICK_MIN_SYMBOLS symbols; shorter abbreviations (ㄓㄉ) mean too many things.
PICK_BONUS = 3.0
PICK_MIN_SYMBOLS = 3
# Committed words deleted in the app are taken back (unlearned) when it looks
# like a correction: at most CORRECTION_MAX_WORDS of them, the newest
# committed at most CORRECTION_SECONDS before new input starts. Deleting a
# longer stretch, or a while later (typing words only to choose them, then
# clearing them), keeps what they taught.
CORRECTION_MAX_WORDS = 2
CORRECTION_SECONDS = 30
PHRASE_READINGS = 16  # readings indexed per learned phrase (its pieces' combined, commonest first)
QUANTIZE_BITS = 4  # default MLX weight quantization for ContextLM (None = full precision)
# Each scoring round covers this many pages of bounded words: a forward pass
# costs about the same for 1 word or 40, so fewer, larger rounds are faster.
LOOKAHEAD = 2
SWAP_COST = 1  # extra cost of a candidate found by swapping two adjacent keys
CONTEXT_OVERLAP_MIN = 8  # shared characters needed to extend the LM context instead of re-priming
TYPED_MEMORY = 20  # commits a typed term waits to be seen in context before it is forgotten

# N-gram fusion (see char_ngram.py and Engine.rank): whatever was typed, the
# LM scores of Chinese candidates are adjusted by a character n-gram of
# Taiwanese writing (PTT), and spellings of one word are ranked by it
# (VARIANT_CLASSES), and by the reading prior below; for Zhuyin typed
# without tones, also by a model of how the keys were typed, and the best
# texts the n-gram reads the keys as (its lattices) join the candidates.
# Top-1 in evals/typing_eval.py (seed 0, 300 cases per set), configs base /
# lexicon -> the n-gram's first version (whole-syllable lattice only):
#             typed in full, no tones    with tones
#   messages  81.0 / 80.3 -> 89.0%       89.7 / 89.7 -> 93.3%
#   GSD       78.3 / 78.0 -> 86.3%       92.0 / 91.3 -> 93.7%
#   PTT       62.3 / 64.0 -> 74.7%       82.3 / 81.7 -> 86.0%
NGRAM = os.path.join(MODERN, char_ngram.TABLE_NAME)
NGRAM_WEIGHT = 0.3  # nats added to a candidate's LM score per nat of its n-gram log-probability
# Whole-syllable lattice (char_ngram.SyllableLattice): every character typed
# as its whole syllable.
NGRAM_NBEST = 12  # its best texts (of 2+ characters) added as candidates
NGRAM_BEAM = 20  # partial texts it keeps per typed position
NGRAM_PER_SYLLABLE = 40  # characters it tries per syllable, commonest in PTT first
# Prefix lattice (char_ngram.PrefixLattice): each character typed as its
# whole syllable or its first symbol, scored by the n-gram and the typing
# model's per-character terms (CHAR_WHOLE). Abbreviated input is rarely one
# lexicon word, and the joins (_compose, _lm_compose) follow a few splits by
# frequency or the LM: in evals/typing_eval.py's styles first, lastfull and
# mixedT (seed 1), the target was no candidate at all for 30-55% of cases,
# and this lattice offers a quarter of those. Its best texts join the
# candidates: PREFIX_NBEST for abbreviated keys (that no split reads as whole
# syllables throughout), PREFIX_NBEST_SPELLED for the others (the
# whole-syllable lattice has texts too, and full input rarely needs these; 0
# skips the search for such keys, and its time). False leaves it out.
PREFIX_LATTICE = True
PREFIX_NBEST = 20
PREFIX_NBEST_SPELLED = 8
PREFIX_BEAM = 100  # partial texts it keeps per typed position
PREFIX_PER_WHOLE = 40  # characters a piece tries as their whole syllable, commonest in PTT first
PREFIX_PER_FIRST = 100  # and as their syllable's first symbol
# The lattices also read a character in its STANDALONE_READINGS, which
# _reading_in_use leaves out by their share in words (誰 ㄕㄨㄟˊ, 和 ㄏㄢˋ,
# 呢 ㄋㄜ˙): 你是誰, 和狗.
LATTICE_STANDALONE_READINGS = True
# Typing model, for toneless input and candidates at cost 0: the LM score
# gains log P(keys | candidate), where
#   P = TYPED_IN_FULL · [every syllable typed whole]
#       + TYPED_BUT_LAST · [every syllable typed whole but the last
#         character's, typed by its first symbol (ㄓㄜㄍ for 這個)]
#       + (1 - TYPED_IN_FULL - TYPED_BUT_LAST) · Π over the characters of:
#         CHAR_WHOLE for a whole syllable of 2+ symbols, CHAR_PART for some
#         of its symbols, 1 - CHAR_WHOLE - CHAR_PART for its first symbol
#         only, and 1 for a syllable of one symbol (ㄦ, ㄗ, ㄚ), which
#         leaves no choice,
# taking the likeliest way the keys split into the candidate's readings: its
# pieces' for a text of 2+ characters (itself if a lexicon word, a learned
# phrase's own, else the lexicon's segmentation of it), each lexicon word of
# 2+ characters in one of its own readings; else, or if none of those
# spells the keys, its characters' (Engine._alignment). The second term is
# how the user types about 45% of their words of 2+ characters (the input
# method's log); without it the product alone gives such keys little, and a
# rival that reads them as whole syllables, the last of one symbol (ㄖ for
# 日, ㄙ for 斯), takes TYPED_IN_FULL and the first place. Such a last
# syllable counts as typed whole only, not for this term too, though its
# first symbol is all of it: the rival would keep the lead. A single
# character typed by its first symbol takes this term. 0 leaves it out.
TYPED_IN_FULL = 0.5
TYPED_BUT_LAST = 0.3
CHAR_WHOLE = 0.10
CHAR_PART = 0.05
# Reading prior, for the readings a candidate leaves open: those of its
# single characters (alone, or pieces of a learned phrase, a join, a lattice
# text), and of every character of a text whose pieces' readings do not
# spell the keys (銀行 typed ㄧㄣㄒㄧㄥ). A lexicon word of 2+ characters
# typed as one of its readings gets none, alone or as a piece: within the
# word the reading is known (的 in 目的 is ㄉㄧˋ, however rarely 的 alone
# is). Added with the typing model (and alone for input with tones, for
# candidates at cost 0): READING_PRIOR_WEIGHT · the log share, among the
# lexicon's words holding the character, of the reading each character was
# typed in (會 typed ㄎㄨㄞ: in 會計 only), add-λ smoothed by
# READING_PRIOR_SMOOTHING of the character's total and floored at
# READING_PRIOR_FLOOR.
READING_PRIOR_WEIGHT = 1.0
READING_PRIOR_FLOOR = -7.0
READING_PRIOR_SMOOTHING = 1e-3
ALIGNMENT_PRIOR_WEIGHT = 0.3  # its weight when choosing how the keys split into readings
ALIGNMENT_MEMO_LIMIT = 50000  # (word, typed keys) pairs whose alignment is remembered
# The readings a character has on its own, where its use in words points
# elsewhere: the prior gives each of them 0, every other reading
# log(STANDALONE_OTHER_SHARE). The first is its commonest on its own, the
# one evals/typing_eval.py's typist types. Three kinds belong here: particles (的
# alone is ㄉㄜ˙, though 目的 has ㄉㄧˋ; 了 is ㄌㄜ˙, though 了解 has
# ㄌㄧㄠˇ); characters whose reading alone differs from their commonest in
# words (爪 is ㄓㄨㄚˇ alone, ㄓㄠˇ in most of its words, 爪牙); and a
# second reading of the character itself, used in Taiwan, that the
# lexicon's words rarely spell (by its share in them its prior would be -5
# to -7): 和 ㄏㄢˋ (the Ministry of Education's dictionary gives it as the
# conjunction's 語音) and 誰 ㄕㄨㄟˊ (its 讀音). Not a reading only some
# words have (和 ㄏㄨㄛˋ, 和麵); nor 這 ㄓㄟˋ or 那 ㄋㄟˋ, which the
# dictionary gives as contractions of 這一 and 那一; nor 血 ㄒㄩㄝˋ, a 讀音
# too: at 0 it went above 雪 after 下, and above 學 after 上. Not 地: alone
# it is mostly ㄉㄧˋ, its commonest reading in words too, so its share
# already gives the particle ㄉㄜ˙ (慢慢地) little.
STANDALONE_READINGS = {
    "呢": ("ㄋㄜ˙",), "麼": ("ㄇㄜ˙",), "了": ("ㄌㄜ˙",), "著": ("ㄓㄜ˙",), "的": ("ㄉㄜ˙",),
    "嗎": ("ㄇㄚ˙",), "吧": ("ㄅㄚ˙",), "啊": ("ㄚ˙",), "喔": ("ㄛˉ",), "爪": ("ㄓㄨㄚˇ",),
    "得": ("ㄉㄜ˙",), "啦": ("ㄌㄚ˙",), "嘛": ("ㄇㄚ˙",), "哦": ("ㄛˊ",),
    "和": ("ㄏㄜˊ", "ㄏㄢˋ"), "誰": ("ㄕㄟˊ", "ㄕㄨㄟˊ"),
}
STANDALONE_OTHER_SHARE = 0.02
# Traditional characters that one Simplified character stands for, read
# alike (板/闆, 于/於, 里/裡/裏). Candidates that differ only by characters of
# one class are one word spelled two ways, which the LM (trained mostly on
# Simplified text) tells apart poorly: the word scores as its best spelling,
# and among the spellings the n-gram, at VARIANT_NGRAM_WEIGHT, decides.
# Hand-written; a fuller table would come from OpenCC's STCharacters.txt
# (rows with 2+ Traditional forms that share a reading in the lexicon). Every
# class here shares a toneless reading in it (吁籲, 种種, 術朮 do not, and
# were left out), and holds only characters in Big5, as no other is ever a
# candidate (is_traditional): 床牀, 群羣, 線綫 and 峰峯 would keep one, and
# were left out too.
VARIANT_CLASSES = (
    "板闆", "于於", "里裡裏", "周週賙", "臟髒", "后後", "只隻祇", "面麵", "干乾幹", "台臺檯颱",
    "占佔", "布佈", "制製", "准準", "系係繫", "松鬆", "游遊", "云雲", "發髮", "余餘", "向嚮",
    "志誌", "谷穀", "丑醜", "斗鬥", "范範", "划劃", "回迴", "伙夥", "几幾", "姜薑", "借藉",
    "克剋", "困睏", "霉黴", "蒙矇濛懞", "辟闢", "朴樸", "舍捨", "涂塗", "團糰", "喂餵", "咸鹹",
    "須鬚", "郁鬱", "御禦", "愿願", "岳嶽", "折摺", "征徵", "症癥", "致緻", "朱硃", "筑築",
    "鐘鍾", "表錶", "采採", "升昇陞", "托託", "卷捲", "杯盃", "注註", "仆僕", "曲麴", "家傢",
    "彩綵", "沖衝", "丰豐", "刮颳", "胡鬍", "匯彙", "獲穫", "飢饑", "盡儘", "歷曆", "簾帘",
    "了瞭", "彌瀰", "蔑衊", "千韆", "秋鞦", "确確", "灑洒", "體体", "萬万", "嘗嚐", "煙菸",
    "跡蹟", "污汙", "欲慾", "佑祐", "贊讚", "扎紮",
)
VARIANT_NGRAM_WEIGHT = 1.0
# Each class's characters -> its first: candidates that map alike are variants.
VARIANT_CANONICAL = str.maketrans({ch: cls[0] for cls in VARIANT_CLASSES for ch in cls[1:]})

# Right context: the text after the cursor, when the user types in the
# middle of a sentence (the front end sends up to 10 characters of it). Only
# the Chinese characters right after the cursor count, at most
# RIGHT_CONTEXT_CHARS of them (Engine.set_after): none when it starts with
# punctuation, a space or Latin text. Without it, ranking is as before.
RIGHT_CONTEXT_CHARS = 6
# With n-gram fusion, a Chinese candidate's LM score also gains
# RIGHT_NGRAM_WEIGHT · the n-gram's log-probability of the first
# RIGHT_NGRAM_CHARS characters after the cursor following the candidate (and
# the context before it), in _ngram_adjustments, beside NGRAM_WEIGHT's term:
# how well the candidate joins what follows. The same log-probability counts
# among variant spellings (裡面 over 里面). 0 leaves it out. Tuned on
# typing_eval --edit, seed 1, 100 cases per set, styles full, first and
# butlast: of 0.3, 0.6 and 1.0, 0.6 ranked the most targets first; 1
# character after the cursor did worse than 2. On the held-out seed 0 (150
# cases per set) it moved 48 targets into first place and 18 out of it, against 0 (sign
# test p = 0.0003), with no measurable cost per keystroke.
RIGHT_NGRAM_WEIGHT = 0.6
RIGHT_NGRAM_CHARS = 2
# After ranking, the first RIGHT_LM_TOP candidates are ranked again among
# themselves, each with its score plus RIGHT_LM_WEIGHT · the LM's log P(the
# first RIGHT_LM_CHARS characters after the cursor | context + candidate)
# (Engine._right_lm_logps); the rest keep their order. It costs a tree pass
# over the text after the cursor for each of them on every keystroke, and
# beyond page one (EXACT_TOP) the exact scores of those still bounded. 0
# leaves it out. Tuned with llama.cpp on a Colab A100 (colab/README.md): on
# typing_eval --edit --seed 1, weight 1 beat 0.5 and 2 (about +36 net
# targets moved into first place, against +26 and +21), and top 8 beat 4
# and 16 by a little. On the held-out seed 0 (300 cases per set) top 8 at
# weight 1 moved 101 targets into first place and 32 out of it, against 0
# (sign test p = 1.6e-9), most when only the first symbol of each character
# is typed (+5 to +7 points), for about 25-30 ms more per keystroke at the
# median on that GPU.
RIGHT_LM_TOP = 8
RIGHT_LM_WEIGHT = 1.0
RIGHT_LM_CHARS = 4


def is_traditional(word):
    """True if every character is in Big5 as used on Taiwanese systems (cp950).

    It leaves out simplified forms (会 没 个 们) and rare extension
    characters (䂺) while keeping characters Traditional text also uses (后
    台 里 干, and cp950's 裏 恒 碁); a few Traditional variants outside it
    (峯 堃) are lost too.
    """
    try:
        word.encode("cp950")
    except UnicodeEncodeError:
        return False
    return True


def deleted_to(rest, text):
    """Whether the app's text before the cursor, `text`, is our context with
    its end deleted, leaving `rest`. An empty field is more likely a new one
    (a message sent) than all text deleted, and a short text must match
    exactly; `text` may run further back than `rest` when our context was
    cut to the app's window."""
    if not text:
        return False
    if len(text) < CONTEXT_OVERLAP_MIN:
        return rest == text
    return rest.endswith(text) or (len(rest) >= CONTEXT_OVERLAP_MIN and text.endswith(rest))


OCCURRENCE_HASH = re.compile(r"[0-9a-f]{16}")


def occurrence_key(text):
    """What an English term's occurrence is remembered by: a hash of it and
    the characters before it, so the synced counts file holds no text."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def looks_like_term(word):
    """A word that reads as a name inside English text: a capital or digit
    past its first letter (PyTorch, MLX, Qwen3), not just a sentence's
    capital (Use)."""
    return any(c.isupper() or c.isdigit() for c in word[1:])


def logsumexp(xs):
    """log Σ exp(x) over xs, without overflow."""
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def overlap(old, new):
    """Length of the longest end of `old` that `new` starts with."""
    for n in range(min(len(old), len(new)), 0, -1):
        if old.endswith(new[:n]):
            return n
    return 0


class HistoryEntry(
    collections.namedtuple(
        "HistoryEntry", "text prev learned english pick committed_at", defaults=(None, None)
    )
):
    """One piece of the context: its text, the previous word before it, the
    (word, prev) pairs it taught, the English terms it counted (a tuple), the
    (symbols, word) pick it recorded, if any, and when it was committed
    (time.monotonic(); None for text the input method did not commit)."""


class Counts:
    """One machine's learned counts: unigram, bigram, English term forms, and
    picks (the Zhuyin typed -> the words chosen for it)."""

    def __init__(self):
        self.uni = collections.Counter()
        self.bi = collections.Counter()
        self.english = collections.defaultdict(collections.Counter)
        self.picks = collections.defaultdict(collections.Counter)

    @classmethod
    def from_json(cls, data):
        counts = cls()
        counts.uni.update(data.get("unigram", {}))
        for key, count in data.get("bigram", {}).items():
            prev, word = key.split("\t")
            counts.bi[(prev, word)] = count
        for low, forms in data.get("english", {}).items():
            counts.english[low].update(forms)
        for symbols, words in data.get("picks", {}).items():
            counts.picks[symbols].update(words)
        return counts

    def to_json(self):
        return {
            "unigram": dict(self.uni),
            "bigram": {f"{p}\t{w}": c for (p, w), c in self.bi.items()},
            "english": {low: dict(forms) for low, forms in self.english.items()},
            "picks": {symbols: dict(words) for symbols, words in self.picks.items()},
        }

    def add(self, other):
        self.uni.update(other.uni)
        self.bi.update(other.bi)
        for low, forms in other.english.items():
            self.english[low].update(forms)
        for symbols, words in other.picks.items():
            self.picks[symbols].update(words)


SHARED_FILE = re.compile(r"model-[A-Za-z0-9-]+\.json")  # not "model-x 2.json" (sync conflicts)


SHARED_MARK = os.path.join(SUPPORT, "shared-counts")  # the shared counts file this machine wrote


def remember_shared_file(path):
    """Note that this machine's counts file exists in the shared folder."""
    if saved_shared_file(path):
        return
    os.makedirs(SUPPORT, mode=0o700, exist_ok=True)
    with open(SHARED_MARK, "w", encoding="utf-8") as f:
        f.write(path)


def forget_shared_file():
    """Forget which shared counts file this machine wrote (sync turned off,
    or its file is gone for good)."""
    try:
        os.remove(SHARED_MARK)
    except FileNotFoundError:
        pass


def saved_shared_file(path):
    """Whether this machine saved its counts at `path` before."""
    try:
        with open(SHARED_MARK, encoding="utf-8") as f:
            return f.read() == path
    except OSError:
        return False


def evicted_name(name):
    """The file an iCloud placeholder (.<name>.icloud) stands for, else None."""
    if name.startswith(".") and name.endswith(".icloud"):
        return name[1 : -len(".icloud")]
    return None


def fetch_from_icloud(path, wait=True):
    """If iCloud evicted `path` (leaving .<name>.icloud), ask for it back.

    Returns False only if it is still just a placeholder (after waiting up to
    10 seconds, or at once with wait=False); True otherwise (present, or
    simply not there yet).
    """
    folder, name = os.path.split(path)
    placeholder = os.path.join(folder, f".{name}.icloud")
    if os.path.exists(path) or not os.path.exists(placeholder) or not platforms.MAC:
        return True
    subprocess.Popen(["brctl", "download", path],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not wait:
        return False
    for _ in range(100):
        if os.path.exists(path):
            return True
        time.sleep(0.1)
    return False


class PersonalModel:
    """Counts of what the user wrote: Chinese words (unigram, bigram) and English terms.

    `english` maps a lowercased term to the forms it was written in, with how
    often (DMA: {"DMA": 3}). `seen` remembers which occurrences in the text
    before the cursor were already counted, so rereading a document does not
    count its words again.

    Several machines can share their learning through `shared_dir` (a synced
    folder): each writes only its own file there, `path`, and reads every
    other model-<machine>.json in it, so no file is ever written from two
    places. `summed` adds all of them up and is what ranking reads (`uni`,
    `bi`, `english`); learning changes this machine's `own` counts and
    `summed` alike.
    """

    def __init__(self, path, shared_dir=None):
        self.path = path
        self.shared_dir = shared_dir
        self.own = Counts()
        self.seen = collections.OrderedDict()
        if shared_dir and not fetch_from_icloud(path):
            # Starting empty would overwrite this machine's history at the next save.
            raise RuntimeError(f"{path} is still in iCloud; keep the folder downloaded")
        if shared_dir and not os.path.exists(path) and saved_shared_file(path):
            # It was there before: the folder is not synced yet (iCloud signed
            # out, still downloading). Starting empty would write a file that
            # then fights the real one.
            raise RuntimeError(
                f"{path} is missing though counts were saved there; is iCloud Drive ready? "
                "If the file is really gone, run ime/sync.py disable, then enable."
            )
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            self.own = Counts.from_json(data)
            # Older files kept the text itself; it is hashed from now on.
            self.seen.update(
                (key if OCCURRENCE_HASH.fullmatch(key) else occurrence_key(key), None)
                for key in data.get("english_seen", []) if isinstance(key, str)
            )
        self.summed = Counts()
        self._others = {}  # path -> (mtime, Counts) of the other machines' files
        # At start-up, wait for evicted files: summing without them could make
        # a new machine re-seed from messages another machine already counted.
        self.refresh_others(force=True, wait=True)

    @property
    def uni(self):
        return self.summed.uni

    @property
    def bi(self):
        return self.summed.bi

    @property
    def english(self):
        return self.summed.english

    @property
    def picks(self):
        return self.summed.picks

    def learn_pick(self, symbols, word, sign=1):
        """Count `word` chosen for the Zhuyin `symbols` (sign -1 to undo)."""
        for counts in (self.own, self.summed):
            words = counts.picks[symbols]
            words[word] += sign
            if words[word] <= 0:
                del words[word]
            if not words:
                del counts.picks[symbols]

    def _sum(self):
        summed = Counts()
        summed.add(self.own)
        for _, counts in self._others.values():
            summed.add(counts)
        self.summed = summed

    def refresh_others(self, force=False, wait=False):
        """Reload the other machines' files that changed; re-sum if any did.

        An evicted file is requested from iCloud; with `wait` it is read once
        it arrives, otherwise (while typing) it joins at a later refresh.
        """
        changed = force
        if self.shared_dir and os.path.isdir(self.shared_dir):
            mine = os.path.basename(self.path)
            current = {}
            names = set(os.listdir(self.shared_dir))
            for name in list(names):
                real = evicted_name(name)
                if real and real != mine and SHARED_FILE.fullmatch(real):
                    path = os.path.join(self.shared_dir, real)
                    if fetch_from_icloud(path, wait=wait) and os.path.exists(path):
                        names.add(real)
            for name in names:
                other = os.path.join(self.shared_dir, name)
                if name == mine or not SHARED_FILE.fullmatch(name):
                    continue
                try:
                    mtime = os.path.getmtime(other)
                    if other in self._others and self._others[other][0] == mtime:
                        current[other] = self._others[other]
                        continue
                    with open(other, encoding="utf-8") as f:
                        current[other] = (mtime, Counts.from_json(json.load(f)))
                    changed = True
                except (OSError, ValueError, AttributeError, TypeError):
                    continue  # mid-sync or not a counts file: try again next time
            if set(current) != set(self._others):
                changed = True
            self._others = current
        if changed:
            self._sum()

    def learn_english(self, word, sign=1):
        """Count one sighting of an English term, in the form it was written.

        Returns False, counting nothing, for what is never a term: a stopword,
        or a token too short, too long or not a word. Undoing (sign -1) always
        applies.
        """
        is_term = 2 <= len(word) <= ENGLISH_MAX_LEN and ENGLISH_WORD.fullmatch(word)
        if not is_term or (sign > 0 and word.lower() in ENGLISH_STOPWORDS):
            return False
        for counts in (self.own, self.summed):
            forms = counts.english[word.lower()]
            forms[word] += sign
            if forms[word] <= 0:
                del forms[word]
            if not forms:
                del counts.english[word.lower()]
        return True

    def english_form(self, low):
        """The usual form of a learned term once it has enough sightings, else None."""
        forms = self.english.get(low)
        if forms and sum(forms.values()) >= ENGLISH_MIN_COUNT:
            return forms.most_common(1)[0][0]
        return None

    def first_sighting(self, key):
        """True once per occurrence key; remembers the last SEEN_LIMIT keys."""
        if key in self.seen:
            return False
        self.seen[key] = None
        while len(self.seen) > SEEN_LIMIT:
            self.seen.popitem(last=False)
        return True

    @property
    def total(self):
        return sum(self.uni.values())

    def learn(self, word, prev, sign=1):
        for counts in (self.own, self.summed):
            counts.uni[word] += sign
            if prev:
                counts.bi[(prev, word)] += sign
            if counts.uni[word] <= 0:
                del counts.uni[word]
            if prev and counts.bi[(prev, word)] <= 0:
                del counts.bi[(prev, word)]

    def snapshot_for_save(self):
        """Prepare a self-contained snapshot of this machine's counts and known
        peer mtimes so disk/iCloud I/O can run off the main engine lock."""
        pruned = False
        if len(self.own.english) > ENGLISH_LIMIT:
            for low in [k for k, forms in self.own.english.items() if sum(forms.values()) < 2]:
                del self.own.english[low]
                pruned = True
        data = self.own.to_json()
        data["english_seen"] = list(self.seen)
        known_mtimes = {p: m for p, (m, _) in self._others.items()}
        return (self.path, data, self.shared_dir, known_mtimes, pruned)

    @staticmethod
    def write_and_scan(snapshot, wait=False):
        """Perform the blocking write and peer scan for a snapshot (no lock needed)."""
        path, data, shared_dir, known_mtimes, pruned = snapshot
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        if shared_dir:
            remember_shared_file(path)

        updates = {}
        present = set()
        if shared_dir and os.path.isdir(shared_dir):
            mine = os.path.basename(path)
            names = set(os.listdir(shared_dir))
            for name in list(names):
                real = evicted_name(name)
                if real and real != mine and SHARED_FILE.fullmatch(real):
                    other = os.path.join(shared_dir, real)
                    if fetch_from_icloud(other, wait=wait) and os.path.exists(other):
                        names.add(real)
            for name in names:
                other = os.path.join(shared_dir, name)
                if name == mine or not SHARED_FILE.fullmatch(name):
                    continue
                try:
                    mtime = os.path.getmtime(other)
                    present.add(other)
                    if known_mtimes.get(other) == mtime:
                        continue
                    with open(other, encoding="utf-8") as f:
                        updates[other] = (mtime, Counts.from_json(json.load(f)))
                except (OSError, ValueError, AttributeError, TypeError):
                    continue
        removed = set(known_mtimes) - present
        return (updates, removed, pruned)

    def apply_others(self, scan_result):
        """Merge peer updates from `write_and_scan` back under lock; returns
        whether summed counts changed."""
        updates, removed, pruned = scan_result
        changed = pruned or bool(updates) or bool(removed)
        for p in removed:
            self._others.pop(p, None)
        self._others.update(updates)
        if changed:
            self._sum()
        return changed

    def save(self):
        """Write this machine's counts, then pick up the other machines'."""
        snapshot = self.snapshot_for_save()
        result = self.write_and_scan(snapshot, wait=False)
        self.apply_others(result)

    def bootstrap(self, messages_path, readings, occ):
        """Seed the counts from the user's past messages (segmented by the lexicon)."""
        older, newer = read_messages(messages_path, make_segmenter(readings, occ))
        for sent in older + newer:
            prev = None
            for form, _ in sent:
                if all(map(cs.is_cjk, form)) and form in readings:
                    self.learn(form, prev)
                    prev = form
                else:
                    prev = None


GGUF_MODEL = os.path.join(DATA, "models", "qwen3-0.6b-base-q4_k_m.gguf")
LM_ID = "Qwen/Qwen3-0.6B-Base"
# The same LM saved already quantized to QUANTIZE_BITS for MLX by
# tools/quantize_mlx.py (weights identical to quantizing at load time); the
# release ships it, so the installed app never reaches the network.
MLX_MODEL = os.path.join(DATA, "models", "qwen3-0.6b-base-mlx-4bit")


def lm_backend():
    """Which runtime the LM uses: ZHIYIN_LM_BACKEND if set ("mlx" or
    "llama"), else MLX on a Mac where it is installed (Apple silicon), else
    llama.cpp (MLX on Linux runs on the CPU only)."""
    choice = os.environ.get("ZHIYIN_LM_BACKEND")
    if choice:
        if choice not in ("mlx", "llama"):
            raise ValueError(f'ZHIYIN_LM_BACKEND is {choice!r}: "mlx" or "llama"')
        return choice
    if sys.platform != "darwin":
        return "llama"
    try:
        import mlx.core  # noqa: F401
        return "mlx"
    except ImportError:
        return "llama"


def gguf_model():
    """The GGUF file the llama.cpp backend loads: ZHIYIN_GGUF, else GGUF_MODEL."""
    return os.environ.get("ZHIYIN_GGUF") or GGUF_MODEL


def load_lm(model_id=LM_ID, mlx_cache_mb=512, quantize_bits=QUANTIZE_BITS, backend=None):
    """The context LM on `backend` (default lm_backend()). With MLX, from
    MLX_MODEL when it holds the default model already quantized as asked;
    else from the local Hugging Face cache without asking the network
    whether it changed (about 1 s faster, and works offline), online only
    when it is not cached yet, and never for a bundled run. With llama.cpp,
    from the GGUF file gguf_model(), quantized as that file is (model_id,
    mlx_cache_mb and quantize_bits do not apply)."""
    if (backend or lm_backend()) == "llama":
        import llama_lm
        return llama_lm.LlamaContextLM(gguf_model())
    import huggingface_hub.constants as hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    os.environ["HF_HUB_OFFLINE"] = "1"
    hub.HF_HUB_OFFLINE = True  # read at import time; set it for this process too
    if model_id == LM_ID and quantize_bits == QUANTIZE_BITS and os.path.isdir(MLX_MODEL):
        # Saved quantized: ContextLM sees QuantizedLinear layers and leaves them.
        return ContextLM(MLX_MODEL, 64, mlx_cache_mb, quantize_bits=quantize_bits)
    try:
        return ContextLM(model_id, 64, mlx_cache_mb, quantize_bits=quantize_bits)
    except LocalEntryNotFoundError:  # not in the cache: fetch it once
        if BUNDLED:  # the app promises no network: a missing model is a broken install
            raise FileNotFoundError(f"{MLX_MODEL} is missing; reinstall 知音") from None
        os.environ.pop("HF_HUB_OFFLINE", None)
        hub.HF_HUB_OFFLINE = False
        return ContextLM(model_id, 64, mlx_cache_mb, quantize_bits=quantize_bits)


def load_lexicon(modern_weight=None):
    """(occ, readings): McBopomofo's lexicon, with the modern words and
    counts merged in when MODERN holds both files (see MODERN_WEIGHT)."""
    occ = cs.load_occ(os.path.join(LEXICON, "phrase.occ"))
    readings = cs.load_readings(
        os.path.join(LEXICON, "BPMFMappings.txt"), os.path.join(LEXICON, "BPMFBase.txt")
    )
    weight = MODERN_WEIGHT if modern_weight is None else modern_weight
    lexicon_path = os.path.join(MODERN, "lexicon.txt")
    counts_path = os.path.join(MODERN, "counts.occ")
    if weight <= 0 or not (os.path.exists(lexicon_path) and os.path.exists(counts_path)):
        return occ, readings
    for word, rs in cs.load_readings(lexicon_path, None).items():
        if word not in readings:
            readings[word] = rs
    modern = cs.load_occ(counts_path)
    scale = weight * sum(c for c in occ.values() if c > 0) / max(1, sum(modern.values()))
    for word, c in modern.items():
        occ[word] = occ.get(word, 0) + c * scale
    return occ, readings


def reading_prior(readings, reading_use):
    """{character: {toneless syllable: log prior}}: the log share of each
    of a character's readings among its uses in the lexicon's words
    (`reading_use`: character -> syllable -> frequency), as described at
    READING_PRIOR_WEIGHT and STANDALONE_READINGS; 0 for every reading of a
    character no word uses."""
    prior = {}
    for char, rs in readings.items():
        if len(char) != 1:
            continue
        use = reading_use.get(char, {})
        shares = collections.Counter()  # toneless: tones are not typed
        for (syl,) in rs:
            shares[char_ngram.toneless(syl)] += use.get(syl, 0)
        total = sum(shares.values())
        if char in STANDALONE_READINGS:
            alone = {char_ngram.toneless(syl) for syl in STANDALONE_READINGS[char]}
            other = math.log(STANDALONE_OTHER_SHARE)
            prior[char] = {syl: 0.0 if syl in alone else other for syl in shares}
        elif total <= 0:
            prior[char] = {syl: 0.0 for syl in shares}
        else:
            smoothing = READING_PRIOR_SMOOTHING * total
            norm = total * (1 + READING_PRIOR_SMOOTHING * len(shares))
            prior[char] = {
                syl: max(math.log((n + smoothing) / norm), READING_PRIOR_FLOOR)
                for syl, n in shares.items()
            }
    return prior


def toned_reading_prior(readings, reading_use):
    """{character: {toned syllable: log prior}}: per-reading prior keeping
    tones distinct, so explicit tone input penalizes archaic tone-only
    readings (e.g. 有=ㄧㄡˋ when typing ㄧㄡˋ)."""
    prior = {}
    for char, rs in readings.items():
        if len(char) != 1:
            continue
        use = reading_use.get(char, {})
        shares = {syl: use.get(syl, 0) for (syl,) in rs}
        total = sum(shares.values())
        if char in STANDALONE_READINGS:
            alone = set(STANDALONE_READINGS[char])
            other = math.log(STANDALONE_OTHER_SHARE)
            prior[char] = {
                syl: (
                    0.0
                    if syl in alone
                    or (syl.endswith("ˉ") and syl[:-1] + "˙" in alone)
                    or (char == "得" and syl == "ㄉㄜˊ")
                    else other
                )
                for syl in shares
            }
        elif total <= 0:
            prior[char] = {syl: 0.0 for syl in shares}
        else:
            smoothing = READING_PRIOR_SMOOTHING * total
            norm = total * (1 + READING_PRIOR_SMOOTHING * len(shares))
            prior[char] = {
                syl: max(math.log((n + smoothing) / norm), READING_PRIOR_FLOOR)
                for syl, n in shares.items()
            }
    return prior


class NgramParts(
    collections.namedtuple(
        "NgramParts", "ngram lattice prefix_lattice reading_prior toned_reading_prior",
        defaults=(None,),
    )
):
    """What n-gram fusion needs (Engine.load_ngram): the character n-gram
    (char_ngram.CharNgram), its SyllableLattice and PrefixLattice (None
    unless PREFIX_LATTICE), reading_prior(), and toned_reading_prior()."""


class Alignment(collections.namedtuple("Alignment", "logp first_only part prior last_first_only")):
    """How typed keys split into a candidate's characters (Engine._align):
    logp, the log of the typing model's product over the characters (see
    TYPED_IN_FULL); how many characters were typed by their first symbol
    only, and by some of their symbols; the sum of the reading priors of
    the readings typed; and whether the last character so far was typed by
    its first symbol only."""


class Engine:
    def __init__(self, personal, model_id=LM_ID, use_lm=True,
                 top_k=50, weights=(0.7, 0.1, 0.2), mlx_cache_mb=512,
                 exact_top=EXACT_TOP, swaps=True, quantize_bits=QUANTIZE_BITS,
                 prefix_budget=PREFIX_BUDGET, ngram_fusion=True, fuzzy=True):
        """exact_top: how many leading candidates get exact LM scores (None:
        all); swaps: also offer words found by swapping two adjacent keys;
        quantize_bits: MLX weight quantization (default 4, None for full precision);
        prefix_budget: cap on unique trie prefixes per keystroke (None: exhaustive);
        ngram_fusion: with the LM, rank with the PTT n-gram too (see
        NGRAM_WEIGHT; loaded here, or later by load_ngram and attach_ngram
        when the LM is), and search wider for abbreviated input (its
        lattices, LM_BEAM_ABBREVIATED). False, or no NGRAM file, ranks
        exactly as without it."""
        self.occ, self.readings = load_lexicon()
        self.personal = personal
        self.top_k = top_k
        self.weights = weights
        self.exact_top = exact_top
        self.swaps = swaps
        self.fuzzy = fuzzy
        self._boosted = {}  # {word: (expiry_monotonic, [reading_tuple, ...])}
        self.prefix_budget = prefix_budget
        self.ngram_fusion = ngram_fusion
        # NgramParts' fields, once attached (attach_ngram); the n-gram's left
        # context and its scores of candidates after it, until it changes;
        # (word, toneless keys) -> its _alignment, until a reading it draws
        # on changes (attach_ngram, _add_phrase, _remove_phrase).
        self.ngram = None
        self._lattice = None
        self._prefix_lattice = None
        self._reading_prior = None
        self._toned_reading_prior = None
        self._ngram_left = ""
        self._ngram_logps = {}
        self._alignments = {}
        self._toned_alignments = {}
        # The Chinese text right after the cursor (set_after), and the
        # n-gram's and the LM's scores of it after a candidate: {(candidate,
        # text): log-probability}, until the context changes. Keyed by the
        # text too, so a score never outlives the text it is of.
        self.after = ""
        self._right_ngram_logps = {}
        self._right_lm_logps_memo = {}
        # key0 (first symbol of each char) -> [(word, reading)], every lexicon
        # word in Traditional characters: a word with no corpus frequency still
        # shows, ranked low; simplified and rare forms never do.
        self.index = collections.defaultdict(list)
        # First Zhuyin symbol -> {lead char of 2+ char words: max corpus occ},
        # used to pick which 1st-token prefixes to precompute after key 1.
        self._sym_lead_occ = collections.defaultdict(dict)
        for word, rs in self.readings.items():
            if not is_traditional(word):
                continue
            occ_w = self.occ.get(word, 0)
            for r in rs:
                self.index[tuple(s[0] for s in r)].append((word, r))
                if len(word) >= 2:
                    leads = self._sym_lead_occ[r[0][0]]
                    ch0 = word[0]
                    if occ_w > leads.get(ch0, -1):
                        leads[ch0] = occ_w
        # (character, syllable) pairs _lm_compose may join. The character
        # must be at least LM_CHAR_SHARE as frequent as the commonest one read
        # so: the LM, trained mostly on Simplified text, would otherwise pick
        # 气 for 氣 and 后 for 後 (Big5 has both; Taiwanese text uses the
        # second). And the reading must be one the character is used with
        # (_reading_in_use).
        commonest = collections.Counter()
        used = collections.defaultdict(collections.Counter)  # char -> syllable -> occ
        for word, rs in self.readings.items():
            if len(word) == 1:
                for r in rs:
                    commonest[r[0]] = max(commonest[r[0]], self.occ.get(word, 0))
            elif self.occ.get(word, 0) > 0:
                for r in rs:
                    for ch, syl in zip(word, r):
                        used[ch][syl] += self.occ[word]
        self._reading_use = used
        # Every toneless syllable a character is read as: keys that no split
        # reads as these alone are abbreviated (candidates).
        self._syllables = {
            char_ngram.toneless(syl) for word, rs in self.readings.items() if len(word) == 1 for (syl,) in rs
        }
        self._joinable = set()
        for word, rs in self.readings.items():
            if len(word) != 1:
                continue
            for (syl,) in rs:
                frequent = self.occ.get(word, 0) >= LM_CHAR_SHARE * commonest[syl] > 0
                if frequent and self._reading_in_use(word, syl):
                    self._joinable.add((word, syl))
        self.lm = (
            load_lm(model_id, mlx_cache_mb, quantize_bits=quantize_bits)
            if use_lm
            else None
        )
        self.context = ""
        self.prev = None
        # One HistoryEntry per piece of context since the last re-prime (older
        # ones may already have scrolled out of a context cut to the window), for
        # undo; bounded, as the daemon runs for days.
        self.history = collections.deque(maxlen=50)
        self.pieces = {}  # composed candidate -> the lexicon words it joins
        self._lm_scores = {}  # word -> exact log P(word | context)
        self._lm_bounds = {}  # word -> upper bound of it, until scored exactly
        # Structural match cache (groups -> [(word, quality)]) is static and
        # never cleared; _matches holds frequency-sorted tuples and is
        # invalidated only for key0 buckets touched by a commit/undo.
        self._raw_matches = {}
        self._matches = {}
        self._matches_by_key0 = collections.defaultdict(set)
        self._sym_lead_toks = {}  # lazy (pending_space, sym) -> [(tok_id, ch0, max_occ)]
        self._first_tok = {}  # word -> (its first LM token, whether it has more, sharing key)
        self._first_tok_sp = {}  # same when LM has a pending trailing space
        self._beam_states = {}  # (whole, beam, groups[:i]) -> _lm_compose's states at i, this context
        self._beam_steps = {}  # (whole, text, groups) -> _steps after text, this context
        # Phrases the user committed that the lexicon lacks (站起來了, 好喔),
        # learned whole and indexed like lexicon words: phrase -> (pieces,
        # readings). Seeded from the personal counts.
        self._phrases = {}
        self._segment = make_segmenter(self.readings, self.occ)
        self.index_learned_phrases()
        # Terms counted when typed, with the commit number they were typed at,
        # whose occurrence the text before the cursor has not shown yet: that
        # sighting must not count again. Forgotten after TYPED_MEMORY commits.
        self._typed_unseen = collections.defaultdict(collections.deque)
        self._commits = 0
        self._log_total = math.log(sum(c for c in self.occ.values() if c > 0))
        self.english = load_english(MESSAGES)
        self._english_dict = load_english_dict()
        if self.lm:
            self.lm.reset("")
            self.lm.warmup_tree()
            parts = self.load_ngram()
            if parts is not None:
                self.attach_ngram(parts)

    def attach_lm(self, lm):
        """Start ranking with `lm` (loaded after the engine started serving)."""
        self.lm = lm
        self._sym_lead_toks.clear()
        self._first_tok.clear()
        self._first_tok_sp.clear()
        self._forget_scores()
        lm.reset(self.context[-CLIENT_CONTEXT_CHARS:])

    def _reading_in_use(self, char, syl):
        """Whether `char` is used with the reading `syl`, judged by the
        lexicon's words containing it: at least LM_READING_SHARE of their
        frequency, when it is in any. Not 兒 read ㄋㄧˊ or 會 read ㄎㄨㄞˋ,
        which the LM and the n-gram, blind to readings, take for 兒 and 會:
        neither _lm_compose (through _joinable) nor the lattices offer a
        character in another reading (but see LATTICE_STANDALONE_READINGS).
        It looks up self._reading_use with get() only, so load_ngram can
        call it off the daemon's lock."""
        use = self._reading_use.get(char, {})
        in_words = sum(use.values())
        return not in_words or use.get(syl, 0) >= LM_READING_SHARE * in_words

    def load_ngram(self):
        """The NgramParts for n-gram fusion (under a second, about 170 MB),
        or None when ngram_fusion is off or NGRAM is missing; attach_ngram
        puts them to use. It iterates only self.readings, which nothing
        changes after start, and looks up self._reading_use with get(), so
        the daemon calls it off its lock."""
        if not self.ngram_fusion or not os.path.exists(NGRAM):
            return None
        ngram = char_ngram.CharNgram.load(NGRAM)
        chars = [
            (char, syl)
            for char, rs in self.readings.items()
            if len(char) == 1 and is_traditional(char)
            for (syl,) in rs
            if self._reading_in_use(char, syl)
        ]
        if LATTICE_STANDALONE_READINGS:
            chars += [(char, syl) for char, syls in STANDALONE_READINGS.items() for syl in syls]
        lattice = char_ngram.SyllableLattice(ngram, chars, NGRAM_PER_SYLLABLE, NGRAM_BEAM)
        prefix_lattice = None
        if PREFIX_LATTICE:
            prefix_lattice = char_ngram.PrefixLattice(
                ngram, chars, PREFIX_PER_WHOLE, PREFIX_PER_FIRST, PREFIX_BEAM,
                log_first=math.log(1 - CHAR_WHOLE - CHAR_PART), log_whole=math.log(CHAR_WHOLE),
            )
        return NgramParts(
            ngram, lattice, prefix_lattice,
            reading_prior(self.readings, self._reading_use),
            toned_reading_prior(self.readings, self._reading_use),
        )

    def attach_ngram(self, parts):
        """Start n-gram fusion with `parts` (from load_ngram); it takes
        effect once there is an LM too (see _fusing)."""
        self.ngram, self._lattice, self._prefix_lattice, self._reading_prior, self._toned_reading_prior = parts
        self._alignments.clear()
        self._toned_alignments.clear()
        self._ngram_context_changed()

    @property
    def _fusing(self):
        """Whether n-gram fusion is on: it needs the n-gram, and the LM whose
        scores it adjusts."""
        return self.ngram is not None and self.lm is not None

    def _ngram_context_changed(self):
        """Condition the n-gram on the end of the context; its scores and the
        lattices' beams after the old one are stale."""
        if self.ngram is None:
            return
        # The characters before the cursor that a next character's n-gram
        # sees: those after the last non-Chinese one (the table counts
        # clauses, which punctuation and Latin text end).
        history = self.ngram.order - 1
        left = ""
        for ch in reversed(self.context[max(0, len(self.context) - history):]):
            if not cs.is_cjk(ch):
                break
            left = ch + left
        self._ngram_left = left
        self._ngram_logps.clear()
        self._right_ngram_logps.clear()
        self._lattice.set_left(left)
        if self._prefix_lattice is not None:
            self._prefix_lattice.set_left(left)

    # ------------------------------------------------------------ candidates

    def _readings_of(self, word):
        """A lexicon word's readings, or a learned phrase's."""
        hit = self.readings.get(word)
        if hit is not None:
            return hit
        return self._phrases[word][1] if word in self._phrases else ()

    def index_learned_phrases(self):
        """Index every phrase in the personal counts not indexed yet: at start,
        and when another machine's counts arrive (ime/server.py)."""
        for word in list(self.personal.uni):
            if word not in self.readings and word not in self._phrases:
                self._add_phrase(word)

    def _add_phrase(self, text, pieces=None):
        """Index a learned phrase made of lexicon words, so typing it finds it
        and its personal count ranks it (`pieces`: how it was joined, maybe
        from learned phrases; else the lexicon's segmentation)."""
        if (
            text in self.readings or text in self._phrases or len(text) < 2
            or not all(map(cs.is_cjk, text)) or not is_traditional(text)
        ):
            return
        pieces = tuple(
            q for p in (pieces or self._segment(text))
            for q in (self._phrases[p][0] if p in self._phrases else (p,))
        )
        if not all(p in self.readings for p in pieces):
            return
        # Commonest readings first, so the cap keeps those (行 is ㄒㄧㄥˊ far
        # more often than the lexicon's first, ㄏㄤˋ).
        combos = itertools.islice(
            itertools.product(*(self._readings_by_use(p) for p in pieces)), PHRASE_READINGS
        )
        readings = [tuple(syl for r in combo for syl in r) for combo in combos]
        self._phrases[text] = (pieces, readings)
        self._alignments.clear()  # the text had no readings of its own
        self._toned_alignments.clear()
        key0s = set()
        for r in readings:
            key0 = tuple(s[0] for s in r)
            self.index[key0].append((text, r))
            key0s.add(key0)
        for groups in [g for g in self._raw_matches if tuple(x[0] for x in g) in key0s]:
            del self._raw_matches[groups]
        self._invalidate_matches((text,))

    def _remove_phrase(self, text):
        """Stop offering a learned phrase (its count went back to nothing)."""
        _, readings = self._phrases.pop(text)
        self._alignments.clear()
        self._toned_alignments.clear()
        key0s = {tuple(s[0] for s in r) for r in readings}
        for key0 in key0s:
            self.index[key0] = [(w, r) for w, r in self.index[key0] if w != text]
            for groups in self._matches_by_key0.pop(key0, ()):
                self._matches.pop(groups, None)
        for groups in [g for g in self._raw_matches if tuple(x[0] for x in g) in key0s]:
            del self._raw_matches[groups]
        self._beam_states.clear()
        self._beam_steps.clear()

    def _readings_by_use(self, word):
        """A lexicon word's readings; a character's commonest in words first."""
        rs = self.readings[word]
        if len(word) != 1:
            return rs
        return sorted(rs, key=lambda r: -self._reading_use[word][r[0]])

    def _invalidate_matches(self, pieces=None):
        """Drop frequency-sorted `_matches` entries affected by `pieces`
        (or all entries when `pieces is None`), keeping static `_raw_matches`."""
        if pieces is None:
            self._matches.clear()
            self._matches_by_key0.clear()
            self._beam_states.clear()  # built from _match's order
            self._beam_steps.clear()
            return
        key0s = {
            tuple(s[0] for s in r)
            for piece in pieces
            for r in self._readings_of(piece)
        }
        for key0 in key0s:
            for groups in self._matches_by_key0.pop(key0, ()):
                self._matches.pop(groups, None)

    def _match(self, groups):
        """Words whose i-th syllable matches groups[i], best first.

        A group matches a syllable when it starts with the syllable's first
        symbol and the rest is an ordered subsequence of it. Quality 0: every
        group is a prefix of its syllable (typed in order, maybe cut short);
        1: some group skips a symbol (e.g. ㄇ˙ for ㄇㄣ˙). Returns
        [(word, quality, frequency score)] sorted by quality, then frequency.
        """
        groups = tuple(groups)
        hit = self._matches.get(groups)
        if hit is not None:
            return hit
        key0 = tuple(g[0] for g in groups)
        raw = self._raw_matches.get(groups)
        if raw is None:
            best = {}
            for word, reading in self.index.get(key0, ()):
                quality = 0
                for g, syl in zip(groups, reading):
                    if syl.startswith(g):
                        continue
                    if not cs.is_subsequence(g, syl):
                        break
                    quality = 1
                else:
                    best[word] = min(best.get(word, 1), quality)
            raw = list(best.items())
            if len(self._raw_matches) > 20000:
                self._raw_matches.clear()
            self._raw_matches[groups] = raw
        uni = self.personal.uni
        # A log-probability (negative), so joining more pieces costs more.
        hit = sorted(
            (
                (w, q, math.log((self.occ.get(w, 0) or 0.5) + 100 * uni[w]) - self._log_total)
                for w, q in raw
            ),
            key=lambda x: (x[1], -x[2]),
        )
        if len(self._matches) > 20000:
            self._matches.clear()
            self._matches_by_key0.clear()
        self._matches[groups] = hit
        self._matches_by_key0[key0].add(groups)
        return hit

    def _spells(self, groups, word):
        """Whether the groups spell out one of the word's readings, every
        syllable whole (its tone may be left out)."""

        # Every lexicon syllable ends in exactly one tone mark (see
        # collision_stats.normalize_syllable), and a group never starts with one.
        return any(
            len(r) == len(groups) and all(g in (syl, syl[:-1]) for g, syl in zip(groups, r))
            for r in self._readings_of(word)
        )

    def _reads_as(self, groups, word):
        """Whether the groups match one of the word's readings, tones aside."""
        toneless = char_ngram.toneless
        for reading in self.readings.get(word, ()):
            if len(reading) == len(groups) and all(
                toneless(g)[0] == syl[0] and cs.is_subsequence(toneless(g), toneless(syl))
                for g, syl in zip(groups, reading)
            ):
                return True
        return False

    def _compose(self, groups, beam=4, max_piece=4, keep=6):
        """Join lexicon words to cover all groups, for text that is no single word."""
        n = len(groups)
        paths = [[] for _ in range(n + 1)]  # paths[i]: (score, pieces, quality) for groups[:i]
        paths[0] = [(0.0, (), 0)]
        for i in range(n):
            paths[i] = sorted(paths[i], key=lambda x: (x[2], -x[0]))[:beam]
            for j in range(i + 1, min(n, i + max_piece) + 1):
                for word, q, freq in self._match(groups[i:j])[:beam]:
                    for score, pieces, quality in paths[i]:
                        paths[j].append((score + freq, pieces + (word,), max(q, quality)))
        done = sorted((p for p in paths[n] if len(p[1]) > 1), key=lambda x: (x[2], -x[0]))
        return [("".join(pieces), pieces, quality) for _, pieces, quality in done[:keep]]

    def _lm_compose(self, groups, beam, keep, max_piece=4, whole=False):
        """_compose led by the LM instead of frequency: a beam search over
        the groups in which each step may extend a partial text with any
        lexicon word matching the next groups, ranked by the LM's next-token
        distribution after that text, so a rarer character the context calls
        for (逼 in 你最牛逼, ㄋㄧㄗㄨㄟㄋㄧㄡㄅㄧ) is not cut by frequency.

        A partial text's exact score plus the next word's first-token log-
        probability estimates the longer text's (only an estimate: tokens can
        merge across the join, as 想象 does); the best 2*beam estimates at
        each position get exact scores (one tree pass) and the best `beam` of
        those go on. Returns [(text, pieces, 0)], the best `keep` joins of
        two or more words typed in order (_compose still offers the rest).
        `whole`: only words whose every character is spelled out (a whole
        syllable, tone optional).
        """
        lm = self.lm
        n = len(groups)
        # ends[i]: (estimated score, text, pieces) of partial texts covering groups[:i]
        ends = [[] for _ in range(n + 1)]
        ends[0] = [(0.0, "", ())]
        # The states at position i depend only on groups[:i] and the beam,
        # and a word's estimate after a text only on the text and the word's
        # groups; the next key changes only the last group or adds one, so
        # both are kept (until the context changes) and a key costs a pass or
        # two, not two per character.
        for i in range(n):
            if not ends[i]:
                continue
            if i:
                key = (whole, beam, groups[:i])
                states = self._beam_states.get(key)
                if states is None:
                    states = self._beam_states[key] = self._exact_best(ends[i], beam)
            else:
                states = ends[0]
            spans = [groups[i:j] for j in range(i + 1, min(n, i + max_piece) + 1)]
            todo = [
                t for _, t, _ in states
                if t and any((whole, t, span) not in self._beam_steps for span in spans)
            ]
            if todo:
                lm._eval_prefixes([tuple(lm.encode_cand(t)) for t in todo])
            for score, text, pieces in states:
                for span in spans:
                    steps = self._beam_steps.get((whole, text, span))
                    if steps is None:
                        if len(self._beam_steps) > 20000:
                            self._beam_steps.clear()
                        dist = lm._prefix_lp[tuple(lm.encode_cand(text))] if text else lm._last_lp_np
                        steps = self._beam_steps[(whole, text, span)] = self._steps(span, dist, whole, at_start=not text)
                    for delta, word in steps:
                        ends[i + len(span)].append((score + delta, text + word, pieces + (word,)))
        joins = [s for s in ends[n] if len(s[2]) > 1]  # single words: _match has them
        return [(text, pieces, 0) for _, text, pieces in self._exact_best(joins, keep)]

    def _steps(self, span, dist, whole, at_start=False):
        """[(estimated log-probability, word)] of the words that may extend a
        text over the groups `span`, from the LM's next-token distribution
        `dist` after that text (see _lm_compose)."""
        out = []
        # Words of several tokens share their first token's estimate: a rare
        # character's first byte token is shared by dozens. The commonest two
        # per first token go on.
        sharing = collections.Counter()
        space_logz = getattr(self.lm, "_space_logz", 0.0) if at_start else 0.0
        for word, q, _ in self._match(span):
            if q:
                break  # _match sorts quality 0 first, then by frequency
            # A character only in a reading it is joinable in, among those
            # its group matched at quality 0 (the group starts the syllable).
            if len(word) == 1 and not any(
                (word, syl) in self._joinable for (syl,) in self.readings[word] if syl.startswith(span[0])
            ):
                continue
            if whole and not self._spells(span, word):
                continue
            tok, multi, share_key = self._first_token(word, at_start=at_start)
            if multi:
                sharing[share_key] += 1
                if sharing[share_key] > 2:
                    continue
            out.append((float(dist[tok]) - space_logz, word))
        return out

    def _exact_best(self, states, k):
        """The best k (score, text, pieces) by exact LM score, taken from the
        best 2k by the given (estimated) score; one tree pass."""
        best = {}
        for state in sorted(states, key=lambda s: -s[0]):
            if state[1] not in best:
                best[state[1]] = state
                if len(best) == 2 * k:
                    break
        texts = list(best)
        exact = self.lm.score_tree(texts)
        ranked = sorted(zip(exact, texts), key=lambda x: -x[0])[:k]
        return [(score, text, best[text][2]) for score, text in ranked]

    @staticmethod
    def _likely_split(groups, fewest):
        """Whether the LM should join words for this split: one with the
        fewest characters, or one more where a character is a lone medial
        right after a lone initial (ㄨㄛ|ㄇ|ㄧ|ㄑ, 我們以前). Without tones
        every split costs the same, and joins on the others (ㄐㄧ|ㄢ|ㄇㄧㄢ or
        ㄐ|ㄧㄢ|ㄇㄧㄢ for 見面) only cost time and push real words down."""
        if len(groups) == fewest:
            return True
        return len(groups) == fewest + 1 and any(
            len(prev) == 1 and category(prev) == 0 and len(g) == 1 and category(g) == 1
            for prev, g in zip(groups, groups[1:])
        )

    def _first_token(self, word, at_start=False):
        """(the word's first LM token, whether it has more than one, sharing key)."""
        spaced = at_start and getattr(self.lm, "_pending_space", False)
        cache = self._first_tok_sp if spaced else self._first_tok
        hit = cache.get(word)
        if hit is None:
            ids = self.lm.encode_cand(word) if spaced else self.lm.encode(word)
            multi = len(ids) > 1
            share_key = (tuple(ids[:2]) if multi else ids[0]) if spaced else ids[0]
            hit = cache[word] = (ids[0], multi, share_key)
        return hit

    def candidates(self, symbols):
        """{candidate: cost} over every way to split the symbols into characters.

        Cost = the split's cost (see segmentations) + 1 if a symbol had to be
        skipped to match, + SWAP_COST if two adjacent keys had to be swapped;
        lower cost ranks first, the LM orders within a cost.
        """
        found = {}
        self.pieces = {}  # only the latest ranking's joins can be committed
        segs = segmentations(symbols)
        for groups, split_cost in segs:
            for word, q, _ in self._match(groups):
                found[word] = min(found.get(word, 99), split_cost + q)
        has_lex0 = any(cost == 0 for cost in found.values())
        # Keys that no split reads as whole syllables throughout: an
        # abbreviation, or a syllable typed in full but not finished yet.
        # With the n-gram, they get the wider searches (LM_BEAM_ABBREVIATED,
        # PREFIX_NBEST).
        abbreviated = not any(
            all(char_ngram.toneless(g) in self._syllables for g in groups) for groups, _ in segs
        )
        lm_beam, lm_keep = LM_BEAM, LM_KEEP
        if self._fusing and abbreviated:
            lm_beam, lm_keep = LM_BEAM_ABBREVIATED or LM_BEAM, LM_KEEP_ABBREVIATED or LM_KEEP
        lm_splits = LM_SPLITS if self.lm is not None and self.lm.has_tree_kernel() else 0
        fewest = min(len(g) for g, _ in segs) if segs else 0
        for groups, split_cost in segs[:16]:
            if len(groups) < 2:
                continue
            joined = self._compose(groups)
            if lm_splits and len(groups) >= LM_MIN_GROUPS and self._likely_split(groups, fewest):
                lm_splits -= 1
                whole = len(groups) > LM_MAX_ABBREVIATED_GROUPS
                # Spelled-out words only: the wider beam is for abbreviations.
                beam, keep = (LM_BEAM, LM_KEEP) if whole else (lm_beam, lm_keep)
                joined = self._lm_compose(groups, beam, keep, whole=whole) + joined
            for text, pieces, q in joined:
                # A lexicon word joined from pieces read some other way (不 +
                # 會 read ㄎㄨㄞˋ, for ㄅㄨㄎ) is not that word as typed: one
                # tier down. Unless only the tones differ (這個 is ㄓㄜˋ ㄍㄜ˙
                # in the lexicon; ㄓㄍㄜˋ means it all the same).
                if text in self.readings and not self._reads_as(groups, text):
                    q += 1
                if split_cost + q < found.get(text, 99):
                    found[text] = split_cost + q
                    self.pieces[text] = pieces
        # Two adjacent keys typed in the wrong order (ㄧㄐ for ㄐㄧ, ㄇ˙ㄣ for
        # ㄇㄣ˙, ㄇㄨ for ㄨㄇ): words matching the swapped keys, one tier down.
        if self.swaps:
            for i in range(len(symbols) - 1):
                if symbols[i] == symbols[i + 1]:
                    continue
                swapped = symbols[:i] + [symbols[i + 1], symbols[i]] + symbols[i + 2:]
                for groups, split_cost in segmentations(swapped):
                    for word, q, _ in self._match(groups):
                        cost = split_cost + q + SWAP_COST
                        if cost < found.get(word, 99):
                            found[word] = cost
        # Without tones, the n-gram's best readings of the keys as whole
        # syllables, at cost 0: typed in full, the text is often no lexicon
        # word, and the joins above follow a few splits by frequency or the
        # LM, which misses Taiwanese phrasing. Single characters are found
        # above already. A lexicon word or learned phrase none of whose own
        # readings spells the keys is that text read some other way (銀行,
        # ㄧㄣˊㄏㄤˊ, for ㄧㄣㄒㄧㄥ): one tier down, as for the joins above.
        typed = "".join(symbols)
        if self._fusing and not any(sym in TONE_SYMBOLS for sym in symbols):
            for _, text in self._lattice.nbest(typed, NGRAM_NBEST):
                if len(text) < 2:
                    continue
                own = self._readings_of(text)
                spelled = not own or any("".join(map(char_ngram.toneless, r)) == typed for r in own)
                cost = 0 if spelled else 1
                if cost < found.get(text, 99):
                    found[text] = cost
                    if not own:
                        self.pieces[text] = tuple(self._segment(text))
            # The best readings of the keys with characters typed as their
            # first symbol too (PREFIX_LATTICE): abbreviated input is rarely
            # a word or a join found above. Their characters may be read in
            # any reading, so a text comes in at cost 0 only if its own
            # readings can be typed so (_pieces_spell), else one tier down.
            # A text found above keeps its cost, which counts symbols
            # skipped inside a syllable (_match) that _pieces_spell lets by.
            k = PREFIX_NBEST if abbreviated else PREFIX_NBEST_SPELLED
            if self._prefix_lattice is not None and k > 0:
                for _, text in self._prefix_lattice.nbest(typed, k):
                    if len(text) < 2 or text in found:
                        continue
                    found[text] = 0 if self._pieces_spell(text, typed) else 1
                    if not self._readings_of(text):
                        self.pieces[text] = tuple(self._segment(text))
        # The same keys read as letters: one of the user's English terms. A
        # term of 3+ letters goes first (a Chinese abbreviation rarely spells
        # one); a 2-letter one (md) competes at the best cost and the LM
        # decides (n-gram fusion leaves its score alone: _ngram_adjustments).
        letters = "".join(KEY_OF[s] for s in symbols)
        word = None
        if letters.isascii() and letters.isalnum():
            word = self.english.get(letters) or self.personal.english_form(letters)
        if word:
            found[word] = -1 if len(letters) >= 3 else 0
        elif (
            ENGLISH_FALLBACK
            and not has_lex0
            and len(letters) >= 3
            and letters.isascii()
            and letters.isalpha()
            and letters in self._english_dict
        ):
            # Forgotten-mode English fallback: when keys match a general English
            # word and the Zhuyin lexicon has no cost-0 word, add at cost 0 so
            # the LM picks genuine English over split Chinese compositions.
            found[letters] = 0
        # In-memory working-set boosted words (e.g. recently copied proper nouns):
        # match against typed symbol splits at cost 0 without mutating the lexicon.
        for word, cost in self._boosted_matches(segs).items():
            if cost < found.get(word, 99):
                found[word] = cost
        return found

    @staticmethod
    def _reading_quality(groups, reading):
        """Return 0 if every group prefixes its syllable, 1 if some group is an
        ordered subsequence with the same first symbol, or None if no match."""
        quality = 0
        for g, syl in zip(groups, reading):
            if g[0] != syl[0]:
                return None
            if syl.startswith(g):
                continue
            if not cs.is_subsequence(g, syl):
                return None
            quality = 1
        return quality

    def _boosted_matches(self, segs):
        """Return {word: cost} for active working-set words matching `segs`."""
        boosted = self._active_boosted()
        if not boosted:
            return {}
        matches = {}
        for groups, split_cost in segs:
            n = len(groups)
            if n < 2:
                continue
            for word, readings in boosted.items():
                if len(word) != n:
                    continue
                qualities = [
                    q for r in readings
                    if (q := self._reading_quality(groups, r)) is not None
                ]
                if qualities:
                    cost = split_cost + min(qualities)
                    if cost < matches.get(word, 99):
                        matches[word] = cost
        return matches

    def _active_boosted(self):
        """Drop expired working-set words and return {word: readings}."""
        if not self._boosted:
            return {}
        now = time.monotonic()
        expired = [w for w, (exp, _) in self._boosted.items() if exp <= now]
        for w in expired:
            del self._boosted[w]
        return {w: rs for w, (_, rs) in self._boosted.items()}

    def _infer_readings(self, word):
        """Readings for `word`: from the lexicon if known, else each
        character's commonest reading (for out-of-lexicon proper nouns).
        Note: heteronyms (e.g. 行/長/樂) in OOV proper nouns use their
        commonest single-character reading and may not match alternate
        pronunciations."""
        if word in self.readings:
            return self.readings[word]
        syls = []
        for ch in word:
            rs = self._readings_by_use(ch) if ch in self.readings else None
            if not rs:
                return ()
            syls.append(rs[0][0])
        return (tuple(syls),)

    def boost_text(self, text, ttl=BOOST_TTL):
        """Extract Chinese proper nouns / rare lexicon words from `text` into
        the in-memory working set for `ttl` seconds. Never persisted or logged.
        Re-validates length (up to 2000 chars) independently of the client."""
        if not isinstance(text, str) or len(text) < 2:
            return
        self._active_boosted()
        expiry = time.monotonic() + ttl
        added = []
        for run in _CJK_RUN_RE.findall(text[:2000]):
            if 2 <= len(run) <= 6 and (
                run not in self.readings or self.occ.get(run, 0) < BOOST_COMMON_OCC
            ):
                added.append(run)
            if len(run) >= 4:
                i = 0
                n = len(run)
                while i < n:
                    matched = None
                    for length in range(min(6, n - i), 1, -1):
                        sub = run[i : i + length]
                        if sub in self.readings and self.occ.get(sub, 0) < BOOST_COMMON_OCC:
                            matched = sub
                            break
                    if matched:
                        added.append(matched)
                        i += len(matched)
                    else:
                        i += 1
        for w in added:
            rs = self._infer_readings(w)
            if rs:
                self._boosted[w] = (expiry, rs)
        if len(self._boosted) > BOOST_MAX_WORDS:
            # Evict oldest entries first (insertion order breaks ties on equal expiry).
            excess = len(self._boosted) - BOOST_MAX_WORDS
            oldest = sorted(self._boosted.items(), key=lambda kv: kv[1][0])[:excess]
            for w, _ in oldest:
                del self._boosted[w]

    def precompute_for_symbol(self, sym, k=PRECOMPUTE_PREFIXES):
        """Speculatively evaluate the top-k 1st-token prefixes for a single
        leading Zhuyin symbol during idle time between key 1 and key 2."""
        if not self.lm or self.lm._last_lp_np is None or k <= 0:
            return 0
        spaced = bool(getattr(self.lm, "_pending_space", False))
        cache_key = (spaced, sym)
        toks = self._sym_lead_toks.get(cache_key)
        if toks is None:
            best = {}  # tok_id -> (max_occ, ch0)
            for ch0, occ_w in self._sym_lead_occ.get(sym, {}).items():
                ids = self.lm.encode_cand(ch0) if spaced else self.lm.encode(ch0)
                if not ids:
                    continue
                t0 = ids[0]
                prev = best.get(t0)
                if prev is None or occ_w > prev[0]:
                    best[t0] = (occ_w, ch0)
            toks = [(t0, ch0, occ_w) for t0, (occ_w, ch0) in best.items()]
            self._sym_lead_toks[cache_key] = toks
        if not toks:
            return 0
        lp0 = self.lm._last_lp_np
        uni = self.personal.uni
        ranked = sorted(
            toks,
            key=lambda item: float(lp0[item[0]]) + 0.30 * math.log((item[2] or 0.5) + 100 * uni[item[1]]),
            reverse=True,
        )
        return self.lm.precompute_tokens([item[0] for item in ranked[:k]])

    # ------------------------------------------------------------ n-gram fusion

    def _ngram_logp(self, text):
        """The n-gram's log-probability of `text` after the context
        (remembered until the context changes)."""
        logp = self._ngram_logps.get(text)
        if logp is None:
            logp = self._ngram_logps[text] = self.ngram.logp(text, self._ngram_left)
        return logp

    def _right_ngram_text(self):
        """What RIGHT_NGRAM_WEIGHT's term scores: the first RIGHT_NGRAM_CHARS
        characters after the cursor; "" when the term is off."""
        return self.after[:RIGHT_NGRAM_CHARS] if RIGHT_NGRAM_WEIGHT and RIGHT_NGRAM_CHARS > 0 else ""

    def _right_ngram_logp(self, word, right):
        """The n-gram's log-probability of `right`, the text after the
        cursor, right after the context and `word` (remembered until the
        context changes)."""
        logp = self._right_ngram_logps.get((word, right))
        if logp is None:
            logp = self.ngram.logp(right, self._ngram_left + word)
            self._right_ngram_logps[word, right] = logp
        return logp

    def _spelling_logp(self, word, right):
        """The n-gram's log-probability of a variant spelling in its place:
        after the context, and with `right` (the text after the cursor, or
        "") following it."""
        logp = self._ngram_logp(word)
        return logp + self._right_ngram_logp(word, right) if right else logp

    def _ngram_adjustments(self, scored, cands, symbols):
        """{word: nats added to its LM log-probability} for the scored words
        in Chinese: NGRAM_WEIGHT · its n-gram log-probability, plus for words
        at cost 0 the reading prior of the readings typed (none for the
        characters of a lexicon word typed in one of its own, alone or within
        the text: _alignment): for toneless input with the typing model's
        log P(keys | word) (_typing_logp), for input with tones alone
        (_reading_prior_logp), as the n-gram, blind to readings, would
        otherwise favour a common character typed in a reading it rarely
        has (和 for ㄏㄨㄛˋ). With text after the cursor (set_after), also
        RIGHT_NGRAM_WEIGHT · the n-gram's log-probability of its first
        RIGHT_NGRAM_CHARS characters after the word (_right_ngram_logp).

        All are then shifted alike so that those with an exact LM score
        when rank() calls this keep the probability mass the LM gave them
        together: the mixture's personal terms weigh as before. Words still
        bounded are left out, as a first-token bound can overstate a word's
        mass by several nats. The shift stays fixed for the rank() call:
        bounded_reaching_page relies on keys only falling as words get
        scored. It still depends on which words of several tokens this
        context's earlier keystrokes scored, and is less accurate (by up to
        several nats) when the words still bounded hold most of the mass.
        With no word exact yet (rare: right after the context changed, every
        candidate of several tokens), every word's bound stands in for its
        score: for the one pair of initials (of 441) where a check found
        that, the shift then missed the exact one by under a nat; with no
        shift, every Chinese word would sit about 4 nats lower against the
        personal and English terms than on the next rank of the same keys.
        Other words (the user's English terms) get no adjustment and no
        shift, so that the LM alone weighs them against the Chinese ones:
        both parts are negative, so the shift is positive, and it alone
        would lift a 2-letter term 3 to 5 nats above every Chinese
        candidate."""
        toneless_input = not any(sym in TONE_SYMBOLS for sym in symbols)
        typed = "".join(symbols)
        right = self._right_ngram_text()
        adjust = {}
        for w in scored:
            if not cs.is_cjk(w[0]):
                continue
            nats = NGRAM_WEIGHT * self._ngram_logp(w)
            if right:
                nats += RIGHT_NGRAM_WEIGHT * self._right_ngram_logp(w, right)
            if cands[w] == 0:
                if toneless_input:
                    nats += self._typing_logp(w, typed)
                else:
                    nats += self._reading_prior_logp(w, typed)
            adjust[w] = nats
        if not adjust:
            return adjust
        words = [w for w in adjust if w in self._lm_scores]
        if words:
            lps = [self._lm_scores[w] for w in words]
        else:
            words = list(adjust)
            lps = [self._lm_bounds[w] for w in words]
        shift = logsumexp(lps) - logsumexp([lp + adjust[w] for lp, w in zip(lps, words)])
        return {w: nats + shift for w, nats in adjust.items()}

    def _typing_logp(self, word, typed):
        """log P(keys `typed` | word) under the typing model (see
        TYPED_IN_FULL), plus READING_PRIOR_WEIGHT · the reading prior of the
        readings the keys spell, by the word's _alignment."""
        alignment = self._alignment(word, typed)
        if alignment is None:
            # Neither the word's readings nor its characters' spell the keys:
            # as if every character was typed by its first symbol.
            product = 1 - TYPED_IN_FULL - TYPED_BUT_LAST
            return math.log(product * (1 - CHAR_WHOLE - CHAR_PART) ** len(word))
        return self._alignment_logp(alignment)

    @staticmethod
    def _alignment_logp(alignment):
        """log P(keys | the readings the alignment types) under the typing
        model (see TYPED_IN_FULL), plus READING_PRIOR_WEIGHT · their reading
        prior."""
        all_whole = alignment.first_only == 0 and alignment.part == 0
        but_last = alignment.first_only == 1 and alignment.part == 0 and alignment.last_first_only
        p = (
            TYPED_IN_FULL * all_whole + TYPED_BUT_LAST * but_last
            + (1 - TYPED_IN_FULL - TYPED_BUT_LAST) * math.exp(alignment.logp)
        )
        return math.log(p) + READING_PRIOR_WEIGHT * alignment.prior

    def _reading_prior_logp(self, word, typed):
        """READING_PRIOR_WEIGHT · the reading prior of the readings that the
        keys `typed` spell for the word (distinguishing tones when `typed` has
        tone marks); 0 when no reading spells them."""
        if any(c in TONE_SYMBOLS for c in typed):
            alignment = self._toned_alignment(word, typed)
        else:
            alignment = self._alignment(word, typed)
        return 0.0 if alignment is None else READING_PRIOR_WEIGHT * alignment.prior

    def _toned_alignment(self, word, typed):
        """Like _alignment, for raw `typed` containing tone symbols."""
        if self._toned_reading_prior is None:
            return self._alignment(word, char_ngram.toneless(typed))
        key = (word, typed)
        if key in self._toned_alignments:
            return self._toned_alignments[key]
        best = None
        for char_priors in self._pieces_to_align_toned(word):
            alignment = self._align_toned(char_priors, typed)
            if alignment is not None and (
                best is None or self._alignment_logp(alignment) > self._alignment_logp(best)
            ):
                best = alignment
        if best is None:
            best = self._align_toned(
                [(self._reading_prior.get(char), self._toned_reading_prior.get(char)) for char in word],
                typed,
            )
        if len(self._toned_alignments) > ALIGNMENT_MEMO_LIMIT:
            self._toned_alignments.clear()
        self._toned_alignments[key] = best
        return best

    def _pieces_to_align_toned(self, word):
        """Like _pieces_to_align, returning (toneless_prior, toned_prior) pairs
        per character so mixed toned/toneless pieces align cleanly."""
        if len(word) < 2:
            return
        if word in self.readings:
            pieces = (word,)
        elif word in self._phrases:
            pieces = self._phrases[word][0]
        else:
            pieces = self._segment(word)
        options = [
            dict.fromkeys(self.readings[piece])
            for piece in pieces
            if len(piece) > 1
        ]
        if not options:
            return
        for combo in itertools.islice(itertools.product(*options), PHRASE_READINGS):
            readings = iter(combo)
            char_priors = []
            for piece in pieces:
                if len(piece) > 1:
                    char_priors += [
                        ({char_ngram.toneless(syl): 0.0}, {syl: 0.0})
                        for syl in next(readings)
                    ]
                else:
                    char_priors.append(
                        (self._reading_prior.get(piece), self._toned_reading_prior.get(piece))
                    )
            yield char_priors

    @staticmethod
    def _align_toned(char_priors, typed):
        """Like _align, for raw `typed` containing tone symbols: a slice ending
        in a tone mark matches toned readings, otherwise toneless ones."""
        log_first = math.log(1 - CHAR_WHOLE - CHAR_PART)
        log_whole = math.log(CHAR_WHOLE)
        log_part = math.log(CHAR_PART)

        def merit(alignment):
            return alignment.logp + ALIGNMENT_PRIOR_WEIGHT * alignment.prior

        n = len(typed)
        best = {0: Alignment(0.0, 0, 0, 0.0, False)}
        for tl_priors, t_priors in char_priors:
            if not tl_priors and not t_priors:
                return None
            reached = {}
            for pos, done in best.items():
                if pos >= n:
                    continue
                first_sym = typed[pos]
                max_len = 0
                if tl_priors:
                    max_len = max(max_len, max((len(s) for s in tl_priors if s[0] == first_sym), default=0))
                if t_priors:
                    max_len = max(max_len, max((len(s) for s in t_priors if s[0] == first_sym), default=0))
                if max_len == 0:
                    continue
                logp, first_only, part, prior_done, _ = done
                for length in range(1, min(max_len, n - pos) + 1):
                    keys = typed[pos : pos + length]
                    if any(c in TONE_SYMBOLS for c in keys[:-1]):
                        break  # a tone only ends a syllable; longer slices cross syllables
                    if keys[-1] in TONE_SYMBOLS:
                        if not t_priors:
                            continue
                        for syl, syl_prior in t_priors.items():
                            if syl[0] != first_sym or syl[-1] != keys[-1]:
                                continue
                            if keys == syl:
                                step = Alignment(logp + log_whole, first_only, part, prior_done + syl_prior, False)
                            elif cs.is_subsequence(keys, syl):
                                step = Alignment(logp + log_part, first_only, part + 1, prior_done + syl_prior, False)
                            else:
                                continue
                            old = reached.get(pos + length)
                            if old is None or merit(step) > merit(old):
                                reached[pos + length] = step
                    else:
                        if not tl_priors:
                            continue
                        for syl, syl_prior in tl_priors.items():
                            if syl[0] != first_sym or length > len(syl):
                                continue
                            if keys == syl:
                                if len(syl) == 1:
                                    step = Alignment(logp, first_only, part, prior_done + syl_prior, False)
                                else:
                                    step = Alignment(logp + log_whole, first_only, part, prior_done + syl_prior, False)
                            elif length == 1:
                                step = Alignment(logp + log_first, first_only + 1, part, prior_done + syl_prior, True)
                            elif cs.is_subsequence(keys, syl):
                                step = Alignment(logp + log_part, first_only, part + 1, prior_done + syl_prior, False)
                            else:
                                continue
                            old = reached.get(pos + length)
                            if old is None or merit(step) > merit(old):
                                reached[pos + length] = step
            best = reached
            if not best:
                return None
        return best.get(n)

    def _alignment(self, word, typed):
        """The Alignment of the toneless keys `typed` that P(keys | word)
        takes, or None if none spells them; remembered per (word, typed)
        until the readings it draws on change.

        A text of 2+ characters is typed as its pieces (_pieces_to_align): a
        piece of 2+ characters as one of its own readings, a single
        character in any of its readings. The characters of a piece of 2+
        carry no reading prior: within the word the reading is known, and
        how rarely a character alone has it (的 in 目的, 目的是) says nothing
        of the word. A single character's do (會 in 我會去). Of the
        combinations of the pieces' readings that spell the keys, the
        likeliest (_alignment_logp). If none does (銀行 for ㄧㄣㄒㄧㄥ, a join
        of 銀 and 行 then), or the text has no piece of 2+ characters, each
        character in any of its readings, with their priors."""
        key = (word, typed)
        if key in self._alignments:
            return self._alignments[key]
        best = None
        for char_readings in self._pieces_to_align(word):
            alignment = self._align(char_readings, typed)
            if alignment is not None and (
                best is None or self._alignment_logp(alignment) > self._alignment_logp(best)
            ):
                best = alignment
        if best is None:
            best = self._align([self._reading_prior.get(char) for char in word], typed)
        if len(self._alignments) > ALIGNMENT_MEMO_LIMIT:
            self._alignments.clear()
        self._alignments[key] = best
        return best

    def _pieces_to_align(self, word):
        """For _alignment and _pieces_spell: each character's {toneless
        syllable: reading prior}, once per combination of the toneless
        readings of the word's pieces of 2+ characters (the first
        PHRASE_READINGS). A character of such a piece has the one syllable
        the piece's reading gives it, at prior 0; a single-character piece,
        each of its readings with its prior. The pieces: a lexicon word is
        one; a learned phrase has those it was learned with; any other text
        (a join, a lattice text) the lexicon's segmentation of it, which
        depends on the text alone, as the remembered alignment must: however
        the text was joined. Nothing for a text with no piece of 2+
        characters."""
        if len(word) < 2:
            return
        if word in self.readings:
            pieces = (word,)
        elif word in self._phrases:
            pieces = self._phrases[word][0]
        else:
            pieces = self._segment(word)
        options = [
            dict.fromkeys(tuple(map(char_ngram.toneless, r)) for r in self.readings[piece])
            for piece in pieces
            if len(piece) > 1
        ]
        if not options:
            return
        for combo in itertools.islice(itertools.product(*options), PHRASE_READINGS):
            readings = iter(combo)
            char_readings = []
            for piece in pieces:
                if len(piece) > 1:
                    char_readings += [{syl: 0.0} for syl in next(readings)]
                else:
                    char_readings.append(self._reading_prior.get(piece))
            yield char_readings

    def _pieces_spell(self, text, typed):
        """Whether the toneless keys `typed` can be `text` typed in readings
        of its own (_pieces_to_align: a lexicon word's or a learned
        phrase's, else those of the lexicon words it is cut into, a single
        character in any of its readings), each character as its first
        symbol, some of its symbols or all of them. True for a text cut into
        single characters only: their readings are all their own."""
        combos = list(self._pieces_to_align(text))
        return not combos or any(self._align(readings, typed) is not None for readings in combos)

    @staticmethod
    def _align(char_readings, typed):
        """The likeliest Alignment of the toneless keys `typed` with a text's
        characters, the i-th typed as one of char_readings[i] ({toneless
        syllable: its reading prior}): its first symbol, some of its symbols
        in order, or all of them. Likeliest by the Alignment's logp plus
        ALIGNMENT_PRIOR_WEIGHT · its prior; None if no such split spells
        `typed`."""
        log_first = math.log(1 - CHAR_WHOLE - CHAR_PART)
        log_whole = math.log(CHAR_WHOLE)
        log_part = math.log(CHAR_PART)

        def merit(alignment):
            return alignment.logp + ALIGNMENT_PRIOR_WEIGHT * alignment.prior

        n = len(typed)
        best = {0: Alignment(0.0, 0, 0, 0.0, False)}  # keys used -> the best alignment so far
        for reading_priors in char_readings:
            if not reading_priors:
                return None
            reached = {}
            for pos, done in best.items():
                if pos >= n:
                    continue
                for syl, syl_prior in reading_priors.items():
                    if typed[pos] != syl[0]:
                        continue
                    logp, first_only, part, prior, _ = done
                    prior += syl_prior
                    for length in range(1, min(len(syl), n - pos) + 1):
                        keys = typed[pos:pos + length]
                        if keys == syl:
                            if len(syl) == 1:  # a lone symbol leaves no choice of how much to type
                                step = Alignment(logp, first_only, part, prior, False)
                            else:
                                step = Alignment(logp + log_whole, first_only, part, prior, False)
                        elif length == 1:
                            step = Alignment(logp + log_first, first_only + 1, part, prior, True)
                        elif cs.is_subsequence(keys, syl):
                            step = Alignment(logp + log_part, first_only, part + 1, prior, False)
                        else:
                            continue
                        old = reached.get(pos + length)
                        if old is None or merit(step) > merit(old):
                            reached[pos + length] = step
            best = reached
            if not best:
                return None
        return best.get(n)

    def _variant_groups(self, words, right):
        """{word: (its variant spellings among `words`, itself included,
        their best n-gram log-probability)} for the words that have some
        (see VARIANT_CLASSES); with `right`, the text after the cursor that
        follows them (_spelling_logp)."""
        by_canonical = collections.defaultdict(list)
        for w in words:
            by_canonical[w.translate(VARIANT_CANONICAL)].append(w)
        groups = {}
        for spellings in by_canonical.values():
            if len(spellings) > 1:
                best_ngram = max(self._spelling_logp(w, right) for w in spellings)
                for w in spellings:
                    groups[w] = (spellings, best_ngram)
        return groups

    def rank(self, symbols):
        """Ranked candidates and timings in ms: {'total', 'lm', 'scored'}."""
        t0 = time.perf_counter()
        cands = self.candidates(symbols)
        if not cands:
            return [], {"total": 0.0, "lm": 0.0, "scored": 0}
        uni = self.personal.uni
        boosted = self._active_boosted()
        composed = [w for w in cands if w not in self.readings]
        order = sorted(
            (w for w in cands if w in self.readings),
            key=lambda w: (cands[w], -uni[w], -self.occ.get(w, 0), w),
        )
        scored = order[: self.top_k] + [w for w in order[self.top_k:] if uni[w] > 0 or w in boosted] + composed
        scored_set = set(scored)
        lm_ms = 0.0
        if self.lm:
            t = time.perf_counter()
            fresh = [w for w in scored if w not in self._lm_scores and w not in self._lm_bounds]
            if fresh:
                firsts, lengths = self.lm.first_token(fresh)
                for w, lp, n in zip(fresh, firsts, lengths):
                    (self._lm_scores if n == 1 else self._lm_bounds)[w] = lp
            # Resolve any bounded words whose prefixes are already cached (0 GPU work).
            free = [w for w in scored if w in self._lm_bounds and self.lm.has_all_prefixes(w)]
            if free:
                for w, lp in zip(free, self.lm.score_cached(free)):
                    self._lm_scores[w] = lp
                    del self._lm_bounds[w]
            lm_ms += time.perf_counter() - t

        a, b, c = self.weights
        total = self.personal.total
        prev_n = uni[self.prev] if self.prev else 0
        typed = "".join(symbols)
        picked = self.personal.picks.get(typed, {}) if len(symbols) >= PICK_MIN_SYMBOLS else {}
        # With n-gram fusion: nats added to each scored word's LM score, and
        # its variant spellings (see _ngram_adjustments, VARIANT_CLASSES).
        adjust = self._ngram_adjustments(scored, cands, symbols) if self._fusing else {}
        if boosted:
            for w in boosted:
                if w in scored_set:
                    adjust[w] = adjust.get(w, 0.0) + BOOST_BONUS
        right = self._right_ngram_text() if self._fusing else ""
        variants = self._variant_groups(scored, right) if self._fusing else {}

        def lm_score(w, allow_bounds):
            """w's LM log-probability, or until scored its bound if allowed
            (else None), plus its n-gram adjustment and working-set boost."""
            lp = self._lm_scores.get(w)
            if lp is None:
                if not allow_bounds:
                    return None
                lp = self._lm_bounds[w]
            return lp + adjust.get(w, 0.0)

        def word_score(w, allow_bounds):
            """lm_score; for a variant spelling, its group's best instead,
            less how far the n-gram puts it below the group's best spelling.
            Siblings count with bounds only as w does, so a key with bounds
            still bounds the key once all are scored."""
            own = lm_score(w, allow_bounds)
            if own is None or w not in variants:
                return own
            group, best_ngram = variants[w]
            best = max(s for s in (lm_score(v, allow_bounds) for v in group) if s is not None)
            return best + VARIANT_NGRAM_WEIGHT * (self._spelling_logp(w, right) - best_ngram)

        def key(w, allow_bounds=True):
            # Typed-in-order matches first; within them the LM mixture, then
            # the rest by frequency. Before scoring, bounded words use their
            # first-token upper bound; after a budgeted pass, remaining
            # unscored words fall back to the frequency tier so loose upper
            # bounds never outrank exact LM scores.
            freq = math.log(self.occ.get(w, 0) or 0.5)
            if not self.lm or w not in scored_set:
                return (-cands[w], 0, uni[w], freq)
            lp = word_score(w, allow_bounds)
            if lp is None:
                return (-cands[w], 0, uni[w], freq)
            p = a * math.exp(lp)
            if total:
                p += b * uni[w] / total
            if prev_n:
                p += c * self.personal.bi[(self.prev, w)] / prev_n
            bonus = PICK_BONUS * math.log1p(picked[w]) if w in picked else 0.0
            return (-cands[w], 1, math.log(max(p, 1e-300)) + bonus, freq)

        def score_now(words):
            nonlocal lm_ms
            if not words:
                return
            t = time.perf_counter()
            for w, lp in zip(words, self.lm.score_tree(words)):
                self._lm_scores[w] = lp
                del self._lm_bounds[w]
            lm_ms += time.perf_counter() - t

        ranked = sorted(cands, key=key, reverse=True)
        final_bounds = True  # whether the order holds bounds (for the right LM's keys below)
        top = len(ranked) if self.exact_top is None else min(self.exact_top, len(ranked))

        def spellings(w):
            """The words w's LM score comes from: its variant spellings
            (word_score), itself included."""
            return variants[w][0] if w in variants else (w,)

        def key_is_final(w):
            """Whether scoring can no longer lower w's key: no spelling it
            scores by is still bounded."""
            return not any(v in self._lm_bounds for v in spellings(w))

        def bounded_reaching_page(cut_cost):
            """The bounded words to score so that page one's keys are final:
            the bounded spellings of each word (within cut_cost) whose key is
            not final yet and reaches the top-th of the keys words are sure to
            reach. No other word can change page one, since scoring only
            lowers a key."""
            # The keys words are sure to reach: without bounds, of the words
            # not bounded themselves. That is the final key, or for a word
            # whose variant spelling is still bounded, what its scored
            # spellings give it, which scoring can only raise. With bounds,
            # that sibling's could lift the word, and so the floor, above
            # where scoring leaves it, and words that belong on the page
            # would go unscored.
            reached = sorted(
                (key(w, allow_bounds=False) for w in cands if w not in self._lm_bounds), reverse=True
            )
            floor = reached[top - 1] if len(reached) >= top else None
            reaching = [
                w for w in sorted(cands, key=key, reverse=True)
                if not key_is_final(w)
                and cands[w] <= cut_cost
                and (floor is None or key(w) >= floor)
            ]
            # Each bounded spelling once: variant siblings share them.
            return list(dict.fromkeys(v for w in reaching for v in spellings(w) if v in self._lm_bounds))

        if self.lm and not all(key_is_final(w) for w in ranked[:top]):
            cut_cost = cands[ranked[top - 1]] if self.exact_top is not None and top > 0 else 99
            eligible = bounded_reaching_page(cut_cost)
            if self.exact_top is not None and self.prefix_budget is not None and eligible:
                # Budgeted tree scoring, then a second pass for whatever page-one
                # contenders the budget missed. The budget allocates up to `prefix_budget`
                # unique trie prefixes across BOTH cached and uncached multi-token
                # candidates (ordered by first-token LM + frequency prior). When
                # post-key-1 precompute already covered the top prefixes, zero GPU
                # passes are needed.
                lp0 = self.lm._last_lp_np
                pfx_cache = self.lm._prefix_lp
                pool = [
                    w for w in scored
                    if cands[w] <= cut_cost
                    and (w in self._lm_bounds or (w in self._lm_scores and len(self.lm.encode_cand(w)) > 1))
                ]

                def prio(w):
                    s = self.lm.encode_cand(w)
                    flp = (
                        float(lp0[s[0]]) - getattr(self.lm, "_space_logz", 0.0)
                        if lp0 is not None
                        else self._lm_bounds.get(w, self._lm_scores[w])
                    )
                    flp += adjust.get(w, 0.0)  # the n-gram also orders what the budget is spent on
                    bi_w = self.personal.bi[(self.prev, w)] if prev_n else 0
                    return (
                        cands[w],
                        -(flp + 0.30 * math.log((self.occ.get(w, 0) or 0.5) + 100 * uni[w] + 500 * bi_w)),
                    )

                pool.sort(key=prio)
                budget_prefixes = set()
                to_score = []
                for w in pool:
                    s = self.lm.encode_cand(w)
                    w_pfxs = {tuple(s[:d]) for d in range(1, len(s))}
                    if len(budget_prefixes | w_pfxs) <= self.prefix_budget or not budget_prefixes:
                        budget_prefixes |= w_pfxs
                        if w in self._lm_bounds:
                            to_score.append(w)
                avail = budget_prefixes | set(pfx_cache)
                to_score_set = set(to_score)
                for w in eligible:
                    if w not in to_score_set:
                        s = self.lm.encode_cand(w)
                        if all(tuple(s[:d]) in avail for d in range(1, len(s))):
                            to_score.append(w)
                score_now(to_score)
                # Second pass, only when needed: a word the budget left out
                # still belongs on page one if its bound reaches the page.
                # Scoring those keeps page one's words exact (their order up
                # to batch noise); without it they fell to the frequency tier
                # (進度 for ㄐㄉ went from 3rd to 33rd).
                score_now(bounded_reaching_page(cut_cost))
                ranked = sorted(cands, key=lambda w: key(w, allow_bounds=False), reverse=True)
                final_bounds = False
            else:
                score_now(eligible)
                ranked = sorted(cands, key=key, reverse=True)
        right_lm = self.after[:RIGHT_LM_CHARS] if self.lm and RIGHT_LM_TOP > 0 and RIGHT_LM_CHARS > 0 else ""
        if right_lm:
            # The first RIGHT_LM_TOP again, by their keys with the LM's
            # log P(text after the cursor | context + word) added to the
            # mixture's score (only those the LM scored: the others keep
            # their keys, and stable sorting keeps equal keys in order).
            # Only page one's keys are sure to be exact: below it, an order
            # sorted with bounds may hold a word by its first-token upper
            # bound, which would carry the right LM's term up past exact
            # scores. Those are scored first, so every key here is exact.
            head = ranked[:RIGHT_LM_TOP]
            if final_bounds:
                score_now(list(dict.fromkeys(v for w in head for v in spellings(w) if v in self._lm_bounds)))
            t = time.perf_counter()
            keys = {w: key(w, allow_bounds=False) for w in head}
            rescored = [w for w in head if keys[w][1] == 1]
            for w, lp in zip(rescored, self._right_lm_logps(rescored, right_lm)):
                cost, tier, score, freq = keys[w]
                keys[w] = (cost, tier, score + RIGHT_LM_WEIGHT * lp, freq)
            ranked = sorted(head, key=keys.__getitem__, reverse=True) + ranked[RIGHT_LM_TOP:]
            lm_ms += time.perf_counter() - t
        if self.fuzzy and self.lm and len(symbols) >= 3:
            t_fz = time.perf_counter()
            ranked = self._fuzzy_rescue(symbols, ranked)
            lm_ms += time.perf_counter() - t_fz
        t3 = time.perf_counter()
        ms = lambda x: 1000 * x  # noqa: E731
        return ranked, {"total": ms(t3 - t0), "lm": ms(lm_ms), "scored": len(scored)}

    @staticmethod
    def _fuzzy_variants(symbols):
        """1-symbol variants of `symbols`: substitute one initial with a
        neighbor/phonetic pair, or prepend an initial if `symbols[0]` is a
        medial or final."""
        variants = []
        for i, s in enumerate(symbols):
            for alt in _FUZZY_NEIGHBORS.get(s, ()):
                variants.append(symbols[:i] + [alt] + symbols[i + 1:])
        if category(symbols[0]) in (1, 2):
            for init in _INITIALS:
                variants.append([init] + symbols)
        return variants

    def _fuzzy_hits(self, variants, exclude):
        """Return up to FUZZY_MAX_CANDS lexicon words (len >= 2) matching any
        variant with zero split/skip cost, ranked by corpus + personal count."""
        hits = {}
        for var in variants:
            for groups, split_cost in segmentations(var):
                if split_cost > 0 or len(groups) < 2:
                    continue
                for word, q, _ in self._match(groups):
                    if q != 0 or len(word) < 2 or word in exclude:
                        continue
                    occ_w = self.occ.get(word, 0)
                    pers_w = self.personal.uni.get(word, 0)
                    if occ_w >= FUZZY_MIN_OCC or pers_w > 0:
                        score_w = occ_w + pers_w * FUZZY_PERSONAL_WEIGHT
                        if score_w > hits.get(word, -1):
                            hits[word] = score_w
        return [w for w, _ in sorted(hits.items(), key=lambda x: -x[1])[:FUZZY_MAX_CANDS]]

    def _fuzzy_rescue(self, symbols, ranked):
        """Promote fuzzy typo-rescue words without reordering exact candidates.

        Runs after exact/right-LM ranking. Skips entirely when exact top-1 is
        already a common lexicon word, a previously committed personal word, or
        an active boosted word. Otherwise scores fuzzy lexicon hits via
        `score_tree` (supported by both MLX and llama backends) and promotes
        only those beating exact top-1's LM score by at least FUZZY_PENALTY.
        """
        top1 = ranked[0] if ranked else ""
        if top1 and (
            (top1 in self.readings and self.occ.get(top1, 0) >= FUZZY_GATE_OCC)
            or self.personal.uni.get(top1, 0) > 0
            or top1 in self._active_boosted()
        ):
            return ranked
        exact_set = set(ranked[:4])
        fuzzy_cands = self._fuzzy_hits(self._fuzzy_variants(symbols), exact_set)
        if not fuzzy_cands:
            return ranked
        # Score fuzzy candidates (and exact top-1 if not already cached in _lm_scores)
        to_score = list(fuzzy_cands)
        need_top1 = bool(top1) and top1 not in self._lm_scores
        if need_top1:
            to_score.append(top1)
        lps = dict(zip(to_score, self.lm.score_tree(to_score)))
        top1_lp = lps[top1] if need_top1 else self._lm_scores.get(top1, -1e9)
        winners = sorted(
            ((lps[w] - FUZZY_PENALTY, w) for w in fuzzy_cands if lps[w] - FUZZY_PENALTY > top1_lp),
            key=lambda x: -x[0],
        )
        if not winners:
            return ranked
        promoted = [w for _, w in winners]
        promoted_set = set(promoted)
        return promoted + [w for w in ranked if w not in promoted_set]

    def _right_lm_logps(self, words, right):
        """The LM's log P(`right` | context + word) for each of `words`
        (remembered until the context changes): the tokens of `right`
        scored after the word's own, through the prefixes after the
        context that both backends evaluate as one tree (_eval_prefixes,
        cached in _prefix_lp, as rank() scores candidates), so the words'
        own prefixes are mostly cached already. The word and `right` are
        tokenized apart: every word is followed by the same tokens, which
        keeps their scores comparable, though a token across the boundary
        is never tried. Without a tree pass (no context fed yet: rare), the
        LM's score of each word with `right`, tokenized together, less the
        word's alone, which costs two passes."""
        memo = self._right_lm_logps_memo
        todo = [w for w in dict.fromkeys(words) if (w, right) not in memo]
        if todo:
            lm = self.lm
            if lm.has_tree_kernel():
                tail = lm.encode(right)
                seqs = {w: lm.encode_cand(w) + tail for w in todo}
                lm._eval_prefixes(list(dict.fromkeys(
                    tuple(s[:d]) for s in seqs.values() for d in range(len(s) - len(tail), len(s))
                )))
                pfx = lm._prefix_lp
                for w, s in seqs.items():
                    memo[w, right] = sum(
                        float(pfx[tuple(s[:d])][s[d]]) for d in range(len(s) - len(tail), len(s))
                    )
            else:
                both = lm.score_tree([w + right for w in todo])
                for w, lp, lp_word in zip(todo, both, lm.score_tree(todo)):
                    memo[w, right] = lp - lp_word
        return [memo[w, right] for w in words]

    # ------------------------------------------------------------ commits

    def _forget_scores(self):
        """The context changed: every LM score and bound is stale, and so
        are the n-gram's. Call it once self.context holds the new text: it
        conditions the n-gram on the context's end (_ngram_context_changed)."""
        self._lm_scores.clear()
        self._lm_bounds.clear()
        self._right_lm_logps_memo.clear()
        self._beam_states.clear()
        self._beam_steps.clear()
        if self.lm:
            self.lm.clear_prefix_cache()
        self._ngram_context_changed()

    def _append_context(self, text):
        """A commit's text joins the context (and counts as a commit)."""
        self._commits += 1
        self._extend_context(text)

    def _extend_context(self, text):
        """Text joins the context: the LM is fed it, or re-primed past the cap."""
        self.context += text
        self._forget_scores()
        if len(self.context) > MAX_CONTEXT_CHARS:
            self.context = self.context[-CLIENT_CONTEXT_CHARS:]
            if self.lm:
                self.lm.reset(self.context)
        elif self.lm:
            self.lm.feed(text)

    def observe_english(self, word):
        """The user typed an English term (Shift+letter, or picked a candidate).
        Returns whether it counted (stopwords and non-words do not)."""
        if not self.personal.learn_english(word):
            return False
        self._typed_unseen[word].append(self._commits)
        return True

    def _take_typed(self, word):
        """True if `word` was typed recently and not yet seen in context; consumes it."""
        typed = self._typed_unseen.get(word)
        while typed and typed[0] < self._commits - TYPED_MEMORY:
            typed.popleft()  # the app never showed it: forget
        if not typed:
            self._typed_unseen.pop(word, None)
            return False
        typed.popleft()
        if not typed:
            del self._typed_unseen[word]
        return True

    def observe_context(self, text, cut=None):
        """Learn English terms from the text before the cursor, each occurrence once.

        An occurrence is identified by the term and the OCCURRENCE_PREFIX
        characters before it, which stay the same as the user keeps typing
        after it. In a full window, terms too close to its start are skipped
        (their prefix shifts as the window slides), as is a term ending at the
        cursor (it may be half typed). The first sighting of a term just typed
        is that same occurrence, already counted. `cut`: whether the front
        end cut the text at its window; None (unknown) judges by length, which
        an emoji (two UTF-16 units there, one character here) can fool.
        """
        text = _strip_invisible(text)
        full = cut if cut is not None else len(text) >= CLIENT_CONTEXT_CHARS
        for m in english_terms(text):
            if (full and m.start() < OCCURRENCE_PREFIX) or m.end() == len(text):
                continue
            word = m.group()
            key = occurrence_key(text[max(0, m.start() - OCCURRENCE_PREFIX): m.start()] + word)
            if not self.personal.first_sighting(key):
                continue
            if not self._take_typed(word):
                self.personal.learn_english(word)

    # self.history holds one HistoryEntry per piece of context since the last
    # re-prime, newest last, so undo() can take back the latest commit.

    def _pieces_of(self, word):
        """The lexicon words a committed candidate is learned as."""
        if word in self.readings:
            return (word,)
        if word in self.pieces:  # joined in the latest ranking
            return self.pieces[word]
        if word in self._phrases:  # a learned phrase, found as a whole
            return self._phrases[word][0]
        return (word,)  # an English term, or a word no ranking joined

    def commit(self, word, symbols=None):
        """Commit a candidate: it becomes context, and its words are learned.
        With `symbols`, the Zhuyin it was typed as, that choice is recorded
        too, so it ranks first for them next time (the daemon passes them
        only for a word that was not ranked first: the picks stay few)."""
        learned = []
        pieces = self._pieces_of(word)
        english = (word,) if ENGLISH_WORD.fullmatch(word) and self.observe_english(word) else ()
        for piece in pieces:
            self.personal.learn(piece, self.prev)
            learned.append((piece, self.prev))
            self.prev = piece
        if len(pieces) > 1:
            # The phrase itself too, so the next time it is typed it ranks
            # by how often it was chosen, not only its pieces.
            self.personal.learn(word, None)
            learned.append((word, None))
            self._add_phrase(word, pieces)
        pick = None
        if symbols and len(symbols) >= PICK_MIN_SYMBOLS:
            pick = (symbols, word)
            self.personal.learn_pick(symbols, word)
        self.history.append(HistoryEntry(word, learned[0][1], learned, english, pick, time.monotonic()))
        self._invalidate_matches(pieces + (word,))
        self._append_context(word)

    def commit_english(self, text):
        """Commit English typed outside the candidates (Shift+letter): a word,
        counted as a term, or with the front end's "English until Enter" a
        phrase, of which only the words that look like names count (see
        looks_like_term): the rest is ordinary English, not the user's terms."""
        words = [m.group() for m in ENGLISH_WORD.finditer(text)]
        if len(words) > 1:
            words = [w for w in words if looks_like_term(w)]
        english = tuple(w for w in words if self.observe_english(w))
        self.history.append(HistoryEntry(text, self.prev, [], english, None, time.monotonic()))
        self.prev = None
        self._append_context(text)

    def commit_text(self, text):
        """Commit raw text (punctuation): context only, not learned."""
        self.history.append(HistoryEntry(text, self.prev, [], ()))
        self.prev = None
        self._append_context(text)

    def set_after(self, after):
        """The text after the cursor in the app (None if it does not say):
        its Chinese characters up to the first other one (punctuation, a
        space, Latin text), at most RIGHT_CONTEXT_CHARS of them, are what
        the candidates should run into (RIGHT_NGRAM_WEIGHT, RIGHT_LM_TOP).
        Scores of it are remembered by the text, so nothing needs
        forgetting when it changes."""
        after = _strip_invisible(after)
        right = ""
        for ch in after[:max(0, RIGHT_CONTEXT_CHARS)]:
            if not cs.is_cjk(ch):
                break
            right += ch
        self.after = right

    def set_context(self, text, after=None, deleted=None):
        """Align the LM's context with the text before the cursor in the app.

        No-op when it already ends that way (our own commits). When it lacks
        our last commits: if a deleting key reached the app (`deleted`, how
        many since our last commit, counted by the front end; None if
        unknown), they were deleted there and may be taken back (see
        _take_back); if not, the app has not shown them yet, and our context
        stays. When it is our context plus more (a space or English typed
        past the input method), only the addition is fed; otherwise the LM is
        re-primed. The previous word is kept only if the text still ends with
        it. `after`: the first few characters after the cursor, if the app
        says; when it starts with our missing entries, the cursor was moved
        back over them, and the LM is re-primed; the candidates are ranked
        to run into it too (set_after). Returns the words taken back.
        """
        text = _strip_invisible(text)
        after = _strip_invisible(after) if after is not None else None
        self.set_after(after)
        text = text[-CLIENT_CONTEXT_CHARS:]
        if self.context.endswith(text) and (text or not self.context):
            return []
        taken_back = []
        trailing = self._trailing_entries(text)
        if trailing is not None:
            k, commits = trailing
            gone = "".join(e.text for e in list(self.history)[-k:])
            if after and gone[: len(after)] == after[: len(gone)]:
                pass  # the cursor was moved back over them: re-primed below
            elif not (deleted and deleted > 0):
                return []  # the app has not shown our last commits yet: keep our context
            else:
                taken_back = self._take_back(k, commits)
        if self.context.endswith(text) and (text or not self.context):
            return taken_back
        shared = overlap(self.context, text)
        if text and shared >= min(len(text), CONTEXT_OVERLAP_MIN):
            self.prev = None  # something now sits between the last word and the next
            self.history.append(HistoryEntry(text[shared:], None, [], ()))
            self._extend_context(text[shared:])
            return taken_back
        self.context = text
        self.history.clear()  # it no longer lines up with the context
        self._forget_scores()
        if self.prev and not text.endswith(self.prev):
            self.prev = None
        if self.lm:
            self.lm.reset(text)
        return taken_back

    def _trailing_entries(self, text):
        """If the app's text `text` is our context without its last few
        history entries (at most CORRECTION_MAX_WORDS of them commits), the
        app does not show those: (how many, the commits among them, newest
        first); else None. Deleted there, or not shown yet."""
        removed = 0
        commits = []
        for k, entry in enumerate(reversed(self.history), 1):
            removed += len(entry.text)
            if entry.committed_at is not None:
                commits.append(entry)
            if len(commits) > CORRECTION_MAX_WORDS or removed > len(self.context):
                return None
            if deleted_to(self.context[: len(self.context) - removed], text):
                return k, commits
        return None

    def _take_back(self, k, commits):
        """The last k history entries were deleted in the app (the caller saw
        a deleting key, and they are not right after the cursor). Their
        commits are unlearned when it looks like a correction: the newest at
        most CORRECTION_SECONDS old now that new input starts. Returns the
        words taken back, oldest first."""
        if not commits or time.monotonic() - commits[0].committed_at > CORRECTION_SECONDS:
            return []
        for _ in range(k):
            self._pop_entry()
        self._forget_scores()
        if self.lm:
            self.lm.reset(self.context[-CLIENT_CONTEXT_CHARS:])
        return [c.text for c in reversed(commits)]

    def _unlearn(self, entry):
        for piece, piece_prev in reversed(entry.learned):
            self.personal.learn(piece, piece_prev, sign=-1)
            if piece in self._phrases and self.personal.uni[piece] <= 0:
                self._remove_phrase(piece)
        if entry.pick:
            self.personal.learn_pick(*entry.pick, sign=-1)
        for term in entry.english:
            self.personal.learn_english(term, sign=-1)
            typed = self._typed_unseen.get(term)
            if typed:
                typed.pop()
                if not typed:
                    del self._typed_unseen[term]

    def undo(self):
        """Take back the last commit, and what it taught."""
        if not self.history:
            return None
        entry = self._pop_entry()
        self._forget_scores()
        if self.lm:
            self.lm.reset(self.context[-CLIENT_CONTEXT_CHARS:])
        return entry.text

    def _pop_entry(self):
        """Drop the last history entry from the context and unlearn what it
        taught (the caller forgets the LM scores and re-primes the LM)."""
        entry = self.history.pop()
        self._unlearn(entry)
        self.prev = entry.prev
        self.context = self.context[: max(0, len(self.context) - len(entry.text))]
        self._invalidate_matches([p for p, _ in entry.learned])
        return entry


class Storage(collections.namedtuple("Storage", "path shared_dir machine")):
    """Where this machine's counts live: its file, the shared folder (None
    when sync is off) and this machine's id (None when sync is off)."""


def storage():
    """The configured Storage: PERSONAL (data/personal/model.json, or in
    SUPPORT for a bundled run), or with sync on (see
    ime/sync.py) this machine's model-<machine>.json in the shared folder."""
    shared = read_config().get("sync_dir")
    if not shared:
        return Storage(PERSONAL, None, None)
    ident = machine_id()
    return Storage(os.path.join(shared, f"model-{ident}.json"), shared, ident)


def hardware_uuid():
    return platforms.hardware_uuid()


def machine_id():
    """A stable name for this machine: host name plus a random tag, made once.

    It is remade if the hardware changed (a Mac restored from another's
    backup must not share that one's file).
    """
    adopt_old_support()
    path = os.path.join(SUPPORT, "machine-id")
    hw = hardware_uuid()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            lines = f.read().split()
        if lines and (len(lines) < 2 or not hw or lines[1] == hw):
            return lines[0]  # (an ioreg failure is no reason to change ids)
    host = re.sub(r"[^A-Za-z0-9-]", "", socket.gethostname().split(".")[0]) or "mac"
    ident = f"{host}-{uuid.uuid4().hex[:6]}"
    os.makedirs(SUPPORT, mode=0o700, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{ident}\n{hw}\n")
    return ident


def load_personal(path=None, messages=MESSAGES, readings=None, occ=None):
    """The saved personal model, or one seeded from past messages on first run.

    With sync on (see ime/sync.py) the counts live in the shared folder, one
    file per machine; with no `path` given, the configured place is used.
    """
    shared = None
    if path is None:
        path, shared, _ = storage()
    personal = PersonalModel(path, shared_dir=shared)
    # Only when no machine has counts yet: another one's file may already hold
    # the same messages.
    if not personal.uni and messages and os.path.exists(messages):
        if readings is None:
            occ, readings = load_lexicon()
        personal.bootstrap(messages, readings, occ)
        personal.save()
    return personal


def abbreviation(reading):
    """Symbols a user types for a reading with only first symbols."""
    return [s[0] for s in reading]


def selftest(n_words, use_lm):
    """Type the newest messages word by word; report top-1 rate and latency."""
    personal = PersonalModel(os.devnull + ".none")  # start empty: no leakage
    engine = Engine(personal, use_lm=use_lm)
    older, newer = read_messages(MESSAGES, make_segmenter(engine.readings, engine.occ))
    for sent in older:  # learn the older half, then type the newer half
        prev = None
        for form, _ in sent:
            if all(map(cs.is_cjk, form)) and form in engine.readings:
                personal.learn(form, prev)
                prev = form
            else:
                prev = None

    latencies, lm_ms, top1, tried = [], [], 0, 0
    for sent in newer:
        for form, _ in sent:
            if tried >= n_words:
                break
            if not (all(map(cs.is_cjk, form)) and form in engine.readings):
                engine.commit_text(form)
                continue
            symbols = []
            for sym in abbreviation(engine.readings[form][0]):
                symbols.append(sym)
                ranked, t = engine.rank(symbols)  # per keystroke, as typed
                latencies.append(t["total"])
                lm_ms.append(t["lm"])
            tried += 1
            top1 += bool(ranked) and ranked[0] == form
            if tried <= 15:
                keys = "".join(KEY_OF[s] for s in symbols)
                print(f"  {keys!r:>8} {''.join(symbols):<6} → {' '.join(ranked[:5])}   目標：{form}")
            engine.commit(form)
    q = statistics.quantiles(latencies, n=20)
    print(f"\n{tried} 詞，只打首注音的首選命中 {100 * top1 / tried:.1f}%")
    print(f"每次按鍵排序延遲：中位數 {statistics.median(latencies):.0f} ms，"
          f"p95 {q[-1]:.0f} ms，最大 {max(latencies):.0f} ms；"
          f"其中 LM 中位數 {statistics.median(lm_ms):.0f} ms")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", type=int, metavar="N", help="type N words of the newest messages")
    ap.add_argument("--no-lm", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest(args.selftest, not args.no_lm)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
