#!/usr/bin/env python3
"""Typing benchmark: engine configurations side by side on the same cases.

Each case is a target and the real text before it. The target is typed in
each style, every keystroke ranked as the input method does, and its rank
after the last key is what counts.

Sets:
  ptt       held-out PTT posts from 2016 on (tools/modern_corpus.py prepare): whole
            clauses of 2-6 Traditional characters that the author typed,
            after the post's text before them, leaving out labels and what
            the training posts hold too: passages they repeat whole, and a
            template's text, lists and logs, which they hold beside the
            same clause again and again (see ptt_candidates). Empty
            personal counts, no English terms.
  gsd       UD Chinese GSD dev+test (Wikipedia): spans of 2-3 lexicon words,
            3-6 characters, starting and ending at GSD's own word boundaries,
            after the text before them in the same sentence (none for a span
            at its start). Empty personal counts, no English terms.
  personal  the user's messages: the older half learned into personal counts
            and English terms kept in memory (never saved), spans of 2-3
            words of the newer half after the text before them in the same
            message (none for a span at its start), so no target is in the
            counts yet. Reported as numbers only, never text.

Styles: full (every symbol, no tones), first (each syllable's first symbol),
lastfull (first symbols, the last syllable in full without its tone), mixedT
(the first syllable in full without its tone, then first symbols), butlast
(every syllable in full without its tone but the last, its first symbol
only: how the user types most words of 2+ characters), tones (every symbol
and each syllable's tone, the first tone typed as a space).

Cases do not depend on the configuration: they are drawn with a fixed seed,
segmented and read with McBopomofo's lexicon alone (engine.load_lexicon(0)),
each in the reading a typist would use (make_fair_reading).

Each configuration runs in its own process (a worker), one after another,
and stops with an error when what it asks for did not load (the PTT
lexicon, the n-gram, its lattices). --override sets engine/tuning.py constants
and Engine's kwargs in every worker, for tuning, leaving the cases as they
are; the output records it, and a constant that the engine reads only as it
loads, which setting would not change, is refused. The report gives, per set, how many
cases hold a word whose readings differ beyond tones (the typist's reading
is then a guess), and per style and configuration, the top-1, top-4 (first
page) and missing rates, the median and p95 latency of a keystroke, and how
many cases it fixed and broke against the first configuration, with a sign
test's p (two-sided: how often a split that uneven comes about if each
changed case could have gone either way); for ptt and gsd, a few of the
cases missed or broken. --compare gives the same report on workers' saved
outputs (--worker, --out) over the same cases, the first file against the
others.

With --edit, each case is typed as an edit in the middle of its sentence:
the text after the target in its source (AFTER_CHARS characters, as the
front end sends it) follows the cursor, and the engine ranks with what of
it is Chinese (RIGHT_NGRAM_WEIGHT, RIGHT_LM_TOP). Only cases that
Chinese text follows are drawn (so other cases than without --edit, for
the same seed); for ptt, whose clauses never have any, word spans inside
longer clauses (see ptt_candidates). Without --edit nothing follows the
cursor and cases are drawn as before.

The LM runs on MLX or llama.cpp (engine.lm_backend; --backend, --gguf).
On llama.cpp nothing here imports MLX, so the benchmark runs where MLX
does not (Linux with an NVIDIA GPU, with a CUDA build of llama-cpp-python).
Each output records its LM, and --compare refuses runs whose LMs differ
unless --mixed-lm: a different backend or quantization alone moves ranks.

--rust adds the configuration rust: the Rust engine (evals/rust_engine.py)
with every default, as new is Python's. Python's configurations then run on
llama.cpp with the same GGUF file unless --backend or --gguf say otherwise.
Of what the Rust engine loaded only its LM can be checked. The personal set
needs a core with the debug_set_prev request (see rust_engine.py).

The report's edits/100 is how many characters per 100 of the targets must be
changed, added or removed in the first candidate, variant spellings counted as
right, as in evals/ux_metrics.py.

Usage: .venv/bin/python evals/typing_eval.py [--sets ptt,gsd,personal]
           [--styles full,first,lastfull,mixedT,butlast,tones]
           [--configs base,lexicon,whole,new] [--cases 200] [--seed 0] [--examples 5]
           [--override '{"const": {"NGRAM_NBEST": 20}, "engine": {"top_k": 80}}']
           [--backend mlx|llama] [--gguf FILE.gguf] [--edit]
       .venv/bin/python evals/typing_eval.py --rust [--rust-gguf FILE.gguf] [--rust-ple FILE.zyple]
           [--rust-backend cpu|metal|auto] [--configs new] ...    # Python's new against rust
       .venv/bin/python evals/typing_eval.py --worker CONFIG --out FILE.json [--sets ...]
           [--styles ...] [--cases ...] [--seed ...] [--override ...] [--backend ...] [--gguf ...]
           [--edit]
       .venv/bin/python evals/typing_eval.py --compare FIRST.json OTHER.json...
           [--sets ...] [--styles ...] [--examples ...] [--mixed-lm]
"""

import argparse
import ast
import collections
import glob
import hashlib
import inspect
import itertools
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # the checkout: zhiyin/, tools/ and data/ are in it
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "zhiyin"))
sys.path.insert(0, HERE)
import collision_stats as cs  # noqa: E402
import context_eval as ce  # noqa: E402
import engine as eg  # noqa: E402
import modern_corpus as mc  # noqa: E402
import rust_engine  # noqa: E402
from lm import make_segmenter, read_messages  # noqa: E402
from char_ngram import toneless  # noqa: E402
from progress import ProgressFile  # noqa: E402

# name -> MODERN_WEIGHT (the PTT words and counts merged into the
# lexicon), Engine's ngram_fusion (PTT character n-grams with the LM), and
# engine/tuning.py constants it sets (as --override does, whose own win). whole:
# the n-gram as first built (d74c314), its lattice reading whole syllables
# only; new: every default; rust: the same in the Rust engine (--rust).
WHOLE_SYLLABLES_ONLY = {
    "PREFIX_LATTICE": False, "LATTICE_STANDALONE_READINGS": False, "TYPED_BUT_LAST": 0.0,
    "BUT_LAST_NBEST": 0, "LM_BEAM_ABBREVIATED": None, "LM_KEEP_ABBREVIATED": None,
}
CONFIGS = {
    "base": {"modern_weight": 0.0, "ngram_fusion": False},
    "lexicon": {"modern_weight": 1.0, "ngram_fusion": False},
    "whole": {"modern_weight": 1.0, "ngram_fusion": True, "const": WHOLE_SYLLABLES_ONLY},
    "new": {"modern_weight": 1.0, "ngram_fusion": True},
    "rust": {"modern_weight": 1.0, "ngram_fusion": True},
}
RUST_CONFIG = "rust"
PYTHON_CONFIGS = [name for name in CONFIGS if name != RUST_CONFIG]
SETS = ("ptt", "gsd", "personal")
QUOTABLE_SETS = {"ptt", "gsd"}  # public text; the personal set is the user's own
PTT_FROM_YEAR = 2016  # older posts are written unlike today's
GSD_FILES = [os.path.join(ROOT, "data", "ud_gsd", f"zh_gsd-ud-{part}.conllu") for part in ("dev", "test")]
CONTEXT_CHARS = eg.tuning.CLIENT_CONTEXT_CHARS  # what the front end sends of the text before the cursor
PAGE = 4  # candidates on the first page (Shift+1..4)


# Reading (a list of syllables, each ending in its tone, ˉ for the first) ->
# the Zhuyin symbols typed for it.
STYLES = {
    "full": lambda reading: [s for syl in reading for s in toneless(syl)],
    "first": lambda reading: [syl[0] for syl in reading],
    "lastfull": lambda reading: [syl[0] for syl in reading[:-1]] + list(toneless(reading[-1])),
    "mixedT": lambda reading: list(toneless(reading[0])) + [syl[0] for syl in reading[1:]],
    "butlast": lambda reading: [s for syl in reading[:-1] for s in toneless(syl)] + [reading[-1][0]],
    "tones": lambda reading: [s for syl in reading for s in syl],
}

# context: the text before the target (its last CONTEXT_CHARS characters);
# reading: the target's syllables; prev: the lexicon word the context ends
# with, or None (see start_typing); guessed: whether a word of the target
# has readings that differ beyond tones (differs_beyond_tones); after: with
# --edit, the text after the target (its first AFTER_CHARS characters, as
# the front end sends them), else "".
Case = collections.namedtuple("Case", "context target reading prev guessed after", defaults=("",))
# What the front end sends of the text after the cursor (textAfterCursor in
# ime/macos/InputController.swift); the engine keeps what of it is Chinese
# (engine.Engine.set_after).
AFTER_CHARS = 10


def differs_beyond_tones(word, readings):
    """Whether `word`, of 2+ characters, has lexicon readings that differ
    beyond tones (不了: ㄅㄨˋ ㄌㄜ˙ or ㄅㄨˋ ㄌㄧㄠˇ). Which one is meant
    depends on the sentence, which make_fair_reading does not look at: for
    these the reading typed is a guess."""
    return len(word) > 1 and len({tuple(map(toneless, r)) for r in readings.get(word, ())}) > 1


def make_fair_reading(readings, occ):
    """A function from a target's lexicon words to the syllables a typist
    would type for it (None if a character has no reading).

    A character on its own that STANDALONE_READINGS lists is typed
    in the first reading given there, its commonest on its own (see the
    comment at it: 了 alone is ㄌㄜ˙, though 了解 has ㄌㄧㄠˇ). Inside a
    word the table does not apply: it is about characters on their own,
    and the engine's reading prior takes it too, so a typist reading words
    by it would type only what the prior expects.

    For the rest, the lexicon's first reading is often not the usual one:
    BPMFBase.txt lists a character's readings by key sequence (家 ㄍㄨ
    before ㄐㄧㄚ, 這 ㄓㄟˋ before ㄓㄜˋ). Of a word's readings this takes
    the one whose syllables its characters are most used with in the
    lexicon's words (weighted by their counts; tones ignored, as the
    toneless styles do not type them).

    Among the readings that differ from it only in tones, the lexicon does
    not say which is commoner: BPMFMappings.txt is sorted byte by byte, so
    a word's readings come in the order of their tone marks' code points
    (the first tone, unmarked there, then ˇ ˊ ˋ ˙), and phrase.occ counts
    words, not readings. A word of 2+ characters that lists a neutral tone
    where another of its readings has a full one is typed with the neutral
    tone: it is the word's own reading, Taiwan's standard (the Ministry of
    Education's dictionary: 我們 ㄨㄛˇ ˙ㄇㄣ, 覺得 ㄐㄩㄝˊ ˙ㄉㄜ, 媽媽 ㄇㄚ
    ˙ㄇㄚ, 石頭 ㄕˊ ˙ㄊㄡ), while the full tone is the character's tone
    elsewhere, which counting the characters' tones would pick (們 is read
    ㄇㄣˊ and ㄇㄣ˙ alike in the lexicon's words, 得 mostly ㄉㄜˊ as in
    獲得). It errs for the few words whose full tone is the usual reading
    (下水, into the water, ㄒㄧㄚˋ ㄕㄨㄟˇ). Otherwise the tones are chosen
    like the keys, by the toned syllables' use (和 in words is mostly ㄏㄜˊ,
    rarely ㄏㄜˋ; 不會 is typed ㄅㄨˋ ㄏㄨㄟˋ, the tone of 不 in most words,
    not its sandhi ㄅㄨˊ), so the `tones` style types what a typist would;
    the toneless styles' keys stay as they are. A word missing from the
    lexicon is read character by character, each as on its own.
    """
    standalone = {ch: rs[0] for ch, rs in eg.tuning.STANDALONE_READINGS.items()}  # char -> the reading typed
    use = collections.defaultdict(collections.Counter)  # char -> toneless syllable -> count
    toned_use = collections.defaultdict(collections.Counter)  # char -> syllable with its tone -> count
    for word, rs in readings.items():
        if len(word) > 1 and occ.get(word, 0) > 0:
            for r in rs:
                for ch, syl in zip(word, r):
                    use[ch][toneless(syl)] += occ[word]
                    toned_use[ch][syl] += occ[word]

    def share(ch, syl, alone):
        """The share of the character's use in words that reads `syl`; for
        a character `alone` in `standalone`, 1 for its reading."""
        syl = toneless(syl)
        if alone and ch in standalone:
            return 1.0 if syl == toneless(standalone[ch]) else 1e-6
        counts = use.get(ch)
        if not counts:
            return 1.0
        return max(counts[syl] / sum(counts.values()), 1e-6)  # floor: products stay comparable

    def tone_share(ch, syl, alone):
        """The share of the character's use in words that reads `syl`, tone
        included; for a character `alone` in `standalone`, 1 for its
        syllable, 0.5 for the same one in another tone."""
        if alone and ch in standalone:
            want = standalone[ch]
            return 1.0 if syl == want else 0.5 if toneless(syl) == toneless(want) else 1e-6
        counts = toned_use.get(ch)
        if not counts:
            return 1.0
        return max(counts[syl] / sum(counts.values()), 1e-6)

    def word_reading(word):
        alone = len(word) == 1
        best, best_score = None, None
        for r in readings.get(word, ()):
            score = math.prod(share(ch, syl, alone) for ch, syl in zip(word, r))
            if best_score is None or score > best_score * 1.0001:  # near-ties keep the lexicon's order
                best, best_score = r, score
        if best is None:
            return None
        keys = [toneless(syl) for syl in best]
        alike = [r for r in readings[word] if [toneless(syl) for syl in r] == keys]

        def preference(r):
            """More neutral tones first (for a word, see above), then the
            commoner tones."""
            neutral = 0 if alone else sum(syl.endswith("˙") for syl in r)
            return neutral, math.prod(tone_share(ch, syl, alone) for ch, syl in zip(word, r))

        # max keeps the first of equals: the lexicon's (byte) order
        return max(alike, key=preference)

    def fair_reading(words):
        syllables = []
        for word in words:
            r = word_reading(word)
            if r is None:
                chars = [word_reading(ch) for ch in word]
                if None in chars:
                    return None
                r = [syl for rc in chars for syl in rc]
            syllables += r
        return syllables

    return fair_reading


# ------------------------------------------------------------ cases

CJK_CHARS = "㐀-鿿豈-﫿"  # as lm.read_messages
RUNS = re.compile(f"[{CJK_CHARS}]+|[^{CJK_CHARS}]+")
TRAILING_CJK = re.compile(f"[{CJK_CHARS}]+\\Z")


class Lexicon:
    """McBopomofo's lexicon alone (engine.load_lexicon(0)): what cases are
    cut into words and read with, whatever the configuration under test."""

    def __init__(self):
        self.occ, self.readings = eg.load_lexicon(0)
        self.segment = make_segmenter(self.readings, self.occ)
        self.fair_reading = make_fair_reading(self.readings, self.occ)

    def words(self, text):
        """`text` as lexicon words (its CJK runs segmented) and the runs of
        other characters between them."""
        return [w for run in RUNS.findall(text) for w in (self.segment(run) if cs.is_cjk(run[0]) else [run])]

    def last_word(self, context):
        """The lexicon word `context` ends with; None when it ends in
        anything else (punctuation, a space, English, a character outside
        the lexicon)."""
        run = TRAILING_CJK.search(context)
        if not run:
            return None
        word = self.segment(run.group())[-1]
        return word if word in self.readings else None


# Each set's candidates are (text, start, words): a target, the lexicon words
# `words`, found at `start` in `text`, typed after text[:start].


# Text PTT writes into a post itself, or that is copied from its screens.
PTT_INSERTED = re.compile(
    r"※ ?引述 ?《[^》]*》 ?之銘言"  # a reply's quote header: ※ 引述《id (nick)》之銘言
    r"|※ ?\[ ?本文轉錄自[^\]]*\]"  # a repost's: ※ [本文轉錄自 board 看板 #id ]
    r"|文章代碼\(AID\)"  # a post's code
    # A post's line in a board's list (□ [category] title, □ ［category］
    # title, or □ title on a board without categories), as moderators'
    # notices quote it; the dataset has spaces for line breaks, so the title
    # is taken as the 45 characters a list line shows at most, up to the next
    # line's box (or a match would swallow that line's head). A box with no
    # bracket after it counts only after a space or at the start: templates
    # put boxes right after a field's name (電池/續航力□ 6 cells), before
    # what the author filled in.
    r"|□ (?:\[[^\]]*\]|［[^］]*］)[^□]{0,45}"
    r"|(?<!\S)□ [^□]{0,45}"
)
# Japanese kana: text near them is Japanese (quoted news, game notices), whose
# kanji words nobody typed in Zhuyin.
KANA = re.compile("[\u3040-\u30ff]")
KANA_BEFORE, KANA_AFTER = 15, 20  # characters around a clause looked at for kana
# What follows a field's label: nearly always one of a board's post template
# (交易方式：, ★【交易方式】：, 工作地點︰), or of PTT's own lines (文章網址:).
LABEL_END = re.compile(r"\s*[\]】》）)」』］〕〉]*\s*[:：︰]")
# A label in brackets, colon or not: a template's fields ([規格], 【物品內容】,
# ★《聯絡資訊》) and PTT's screens (《上次上站》). Titles in 《》 go with them.
# At most 20 characters inside, so that a bracket left open does not reach
# the next one's close across what the author wrote.
BRACKETED = re.compile(r"\[[^\[\]]{1,20}\]|【[^【】]{1,20}】|《[^《》]{1,20}》|［[^［］]{1,20}］")
# A clause that train.txt holds next to the same clause, on one side, at
# least this many times is left out (see windows_in_train). Nearly all such
# clauses are a template's text or what authors fill into it (交易方式：面交),
# copied lists (rosters, a game's items), boards' logs (暫停 id 發言, 恭喜 id
# 買了 1 張) or quotes; about one in ten is a common turn of phrase (以上，
# 對了). 3 rather than 1: two authors may write a pair alike once or twice by
# chance.
NEIGHBOUR_MIN = 3


def ptt_candidates(lexicon, edit=False):
    """Clauses of 2-6 Traditional characters that authors typed in the
    held-out posts from PTT_FROM_YEAR on; with `edit`, word spans inside
    longer such clauses instead, as gsd's (word_spans), that more of the
    clause follows (a clause ends at punctuation or a space, so no
    Chinese text ever follows a whole one).

    A post's text is its title, a line break, then its body. Some of it is
    context, never a target: the title (every reply repeats it, and its
    [category] is picked from a menu), PTT_INSERTED, a field's label (a
    clause before LABEL_END, or inside BRACKETED), and Japanese text (KANA
    nearby). So is a clause that train.txt holds next to its neighbours
    (windows_in_train): the split holds out posts, not text, and reposts,
    board templates, moderators' notices and quotes carry one passage into
    both sides, where the PTT lexicon and n-gram would have learned it. A
    clause is left out when a training post has it between the same two
    clauses, or when training posts have it next to the same clause on one
    side NEIGHBOUR_MIN times or more: a template's text and what authors
    fill into it, copied lists and boards' logs. A passage that train.txt
    holds beside the same clause fewer times than that, and never between
    the same two, still gets through.
    """
    path = os.path.join(mc.PTT, "test.jsonl")
    if not os.path.exists(path):
        sys.exit(f"{path} missing: run tools/modern_corpus.py prepare (see tools/fetch_data.sh)")
    found = []  # (text, start, clause, window)
    left_out = collections.Counter()  # reason -> clauses
    with open(path, encoding="utf-8") as f:
        for line in f:
            post = json.loads(line)
            if post["year"] < PTT_FROM_YEAR:
                continue
            text = post["title"] + "\n" + post["body"]
            # What the author typed: `text` with the title's marks blanked
            # out, so that clauses keep their positions in `text`.
            typed = mc.TITLE_MARKS.sub(lambda m: " " * len(m.group()), post["title"]) + "\n" + post["body"]
            inserted = [m.span() for m in PTT_INSERTED.finditer(typed)]
            bracketed = [m.span() for m in BRACKETED.finditer(typed)]
            # The post's clauses as train.txt has them (modern_corpus.clauses).
            clauses = [m for m in mc.CLAUSE.finditer(typed) if mc.CJK.search(m.group())]
            for i, m in enumerate(clauses):
                clause = m.group()
                sizes = (4, len(clause)) if edit else (2, 6)  # a span of 3+ with text after it
                if not (sizes[0] <= len(clause) <= sizes[1] and all(map(cs.is_cjk, clause))
                        and eg.is_traditional(clause)):
                    continue
                in_inserted = any(start < m.end() and m.start() < end for start, end in inserted)
                in_brackets = any(start < m.start() and m.end() < end for start, end in bracketed)
                if m.start() < len(post["title"]):
                    left_out["in a title"] += 1
                elif in_inserted or in_brackets or LABEL_END.match(typed, m.end()):
                    left_out["PTT's text or a label"] += 1
                elif KANA.search(typed, max(0, m.start() - KANA_BEFORE), m.end() + KANA_AFTER):
                    left_out["in Japanese text"] += 1
                else:
                    before = clauses[i - 1].group() if i else None
                    after = clauses[i + 1].group() if i + 1 < len(clauses) else None
                    found.append((text, m.start(), clause, (before, clause, after)))
    in_train = windows_in_train({window for *_, window in found})
    out = []
    for text, start, clause, window in found:
        if window in in_train:
            left_out[in_train[window]] += 1
        elif edit:
            out += [(text, start + offset, span) for offset, span in word_spans(lexicon.segment(clause),
                                                                                lexicon.readings)
                    if offset + sum(map(len, span)) < len(clause)]
        else:
            out.append((text, start, lexicon.segment(clause)))
    reasons = ", ".join(f"{n} {reason}" for reason, n in left_out.items())
    print(f"   ptt: {len(out)} {'spans' if edit else 'clauses'} to draw from; left out {reasons}", flush=True)
    return out


def windows_in_train(windows):
    """{window: why it is left out} for the windows that train.txt holds:
    each window is a clause with the clauses before and after it in its
    post (None past either end), and each line of train.txt a post's
    clauses (modern_corpus.clauses). A window is held whole when a post has
    its clause between the same two clauses, and beside a neighbour when
    posts have it right after the same clause, or right before the same
    clause, NEIGHBOUR_MIN times or more (a post's end is no neighbour: many
    posts end in 謝謝). One pass over the file (about 5 s)."""
    path = os.path.join(mc.PTT, "train.txt")
    if not os.path.exists(path):
        sys.exit(f"{path} missing: run tools/modern_corpus.py prepare (see tools/fetch_data.sh)")
    # clause -> the (before, after) pairs asked about, the befores, the afters
    wanted = collections.defaultdict(lambda: (set(), set(), set()))
    for before, clause, after in windows:
        pairs, befores, afters = wanted[clause]
        pairs.add((before, after))
        befores.add(before)
        afters.add(after)
    whole = set()
    after_same = collections.Counter()  # (before, clause) -> times
    before_same = collections.Counter()  # (clause, after) -> times
    with open(path, encoding="utf-8") as f:
        for line in f:
            post = line.rstrip("\n").split("\t")
            for i, clause in enumerate(post):
                asked = wanted.get(clause)
                if not asked:
                    continue
                pairs, befores, afters = asked
                before = post[i - 1] if i else None
                after = post[i + 1] if i + 1 < len(post) else None
                if (before, after) in pairs:
                    whole.add((before, clause, after))
                if before is not None and before in befores:
                    after_same[before, clause] += 1
                if after is not None and after in afters:
                    before_same[clause, after] += 1
    held = {}
    for window in windows:
        before, clause, after = window
        beside = max(after_same[before, clause], before_same[clause, after])  # 0 for a None neighbour
        if window in whole:
            held[window] = "in train.txt"
        elif beside >= NEIGHBOUR_MIN:
            held[window] = f"next to the same clause {NEIGHBOUR_MIN}+ times in train.txt"
    return held


def word_spans(words, readings):
    """(offset, span) for every 2 or 3 consecutive lexicon words in `words`
    that make 3-6 Traditional characters."""
    offsets = list(itertools.accumulate(map(len, words), initial=0))
    for i in range(len(words)):
        for n in (2, 3):
            span = words[i:i + n]
            if len(span) < n or not 3 <= sum(map(len, span)) <= 6:
                continue
            if all(w in readings and all(map(cs.is_cjk, w)) and eg.is_traditional(w) for w in span):
                yield offsets[i], span


def gsd_candidates(lexicon):
    """Word spans of the GSD sentences, cut into words by the lexicon, after
    the text before them in the same sentence (none for a span at its
    start). A span must also start and end where one of GSD's own words
    does: one that cuts a GSD word (弗[雷格首先], [澤田俊]郎) is no unit
    anybody types, and its context would end inside a name."""
    out = []
    cuts_a_word = 0
    for path in GSD_FILES:
        for sent in ce.read_conllu(path):
            forms = [form for form, _ in sent]
            text = "".join(forms)
            boundaries = set(itertools.accumulate(map(len, forms), initial=0))
            for start, span in word_spans(lexicon.words(text), lexicon.readings):
                if start in boundaries and start + sum(map(len, span)) in boundaries:
                    out.append((text, start, span))
                else:
                    cuts_a_word += 1
    print(f"   gsd: {len(out)} spans to draw from; left out {cuts_a_word} that cut a GSD word", flush=True)
    return out


def personal_candidates(newer, readings):
    """Word spans of the newer messages, after the text before them in the
    same message (none for a span at its start)."""
    out = []
    for sent in newer:
        words = [form for form, _ in sent]
        text = "".join(words)
        out += [(text, start, span) for start, span in word_spans(words, readings)]
    return out


def learn_older(personal, older, readings):
    """Count the older messages' words into `personal`, as typed one after
    another (PersonalModel.bootstrap, but for the older half only)."""
    for sent in older:
        prev = None
        for form, _ in sent:
            if all(map(cs.is_cjk, form)) and form in readings:
                personal.learn(form, prev)
                prev = form
            else:
                prev = None


def text_after(text, start, words):
    """The text after a candidate's target, as the front end sends it
    (AFTER_CHARS characters)."""
    end = start + sum(map(len, words))
    return text[end:end + AFTER_CHARS]


def sample(candidates, n, seed, lexicon, edit=False):
    """n cases drawn at random (fixed seed) among the candidates that have a
    reading; with `edit`, among those that Chinese text follows too (the
    rest are skipped), each with that text (Case.after). The same seed
    draws the same cases without `edit` as before it existed."""
    rng = random.Random(seed)
    cases = []
    for text, start, words in rng.sample(candidates, len(candidates)):
        after = text_after(text, start, words) if edit else ""
        if edit and not (after and cs.is_cjk(after[0])):
            continue
        reading = lexicon.fair_reading(words)
        if reading is None:
            continue
        context = text[:start][-CONTEXT_CHARS:]
        guessed = any(differs_beyond_tones(w, lexicon.readings) for w in words)
        cases.append(Case(context, "".join(words), reading, lexicon.last_word(context), guessed, after))
        if len(cases) == n:
            break
    return cases


def cases_digest(cases):
    """A short hash of the cases, to check every configuration typed the same
    (the text after them only in --edit, so that other digests stay as
    they were)."""
    h = hashlib.sha256()
    for case in cases:
        fields = [case.context, case.target, " ".join(case.reading)] + ([case.after] if case.after else [])
        h.update("\t".join(fields).encode() + b"\n")
    return h.hexdigest()[:16]


# ------------------------------------------------------------ typing


def start_typing(engine, context, prev, after=""):
    """Make `engine` rank after `context` alone, with `prev` as the word
    typed last, and `after` (the front end's text after the cursor; "" for
    none) following the cursor.

    set_context keeps the engine's context when it already ends with the new
    text (the app showing our own commits) and only feeds what follows an
    overlap, which would leave text of the case before in the LM; an empty
    text field always re-primes. LM scores are kept as long as the context
    stays, so they are dropped too: no case or style starts from scores
    another one left.

    In real typing the previous word is the last one committed through the
    input method (Engine.commit sets it), and the personal bigram term
    P(word | previous word) counts in the ranking. set_context only ever
    clears it and nothing is committed here, so it is set by hand to the
    word the context ends with, as if that word had been typed (as
    ime/log_report.py's replay sets the logged one).
    """
    engine.set_context("")
    engine.set_context(context, after=after or None)
    # When the context is empty and so was the engine's, both calls above
    # change nothing and the scores of the style before would stay.
    engine.forget_scores()
    engine.prev = prev


def count_edits(target, typed):
    """How many characters to change, add or remove to make `typed` the
    `target`, variant spellings being the same (as evals/ux_metrics.py)."""
    import sentence_eval as se  # here: it imports this module

    return se.levenshtein(se.fold_variants(target), se.fold_variants(typed))


def type_cases(engine, cases, styles, quotable, progress, done):
    """Type every case in every style, ranking each keystroke. Returns, per
    style, the target's rank after the last key (None: not a candidate), the
    edits its first candidate needs (count_edits) out of `chars` characters,
    and each keystroke's latency in ms; with `quotable`, also the keys typed and
    the first three candidates. `done`: cases typed before, for `progress`."""
    fields = ("rank", "edits", "ms", "keys", "top") if quotable else ("rank", "edits", "ms")
    out = {style: {field: [] for field in fields} for style in styles}
    for style in styles:
        out[style]["chars"] = sum(len(case.target) for case in cases)
    for i, case in enumerate(cases):
        for style in styles:
            start_typing(engine, case.context, case.prev, case.after)
            if case.after and not engine.after:
                sys.exit("a case's text after the cursor did not reach the engine (Engine.set_after: "
                         "RIGHT_CONTEXT_CHARS 0?)")
            keys = STYLES[style](case.reading)
            for k in range(1, len(keys) + 1):
                ranked, timing = engine.rank(keys[:k])
                out[style]["ms"].append(timing["total"])
            out[style]["rank"].append(ranked.index(case.target) if case.target in ranked else None)
            out[style]["edits"].append(count_edits(case.target, ranked[0] if ranked else ""))
            if quotable:
                out[style]["keys"].append("".join(keys))
                out[style]["top"].append(ranked[:3])
        progress.update(done + i + 1)
    return out


def describe(parts):
    """{part: whether on} (asked_parts, loaded_parts) as text."""
    return ", ".join(f"{part} {'on' if on else 'off'}" for part, on in parts.items())


def asked_parts(settings):
    """{part: whether on} for what a configuration's settings (settings_of)
    ask the engine to load: the PTT lexicon, the n-gram and, with it, the
    prefix lattice and the lattices' standalone readings."""
    fusion = settings["ngram_fusion"]
    consts = settings["const"]
    return {
        "PTT lexicon": settings["modern_weight"] > 0,
        "n-gram fusion": fusion,
        "prefix lattice": fusion and consts.get("PREFIX_LATTICE", eg.tuning.PREFIX_LATTICE),
        "standalone readings": fusion and consts.get(
            "LATTICE_STANDALONE_READINGS", eg.tuning.LATTICE_STANDALONE_READINGS),
    }


def loaded_parts(engine, lexicon):
    """{part: whether on} for what `engine` loaded of asked_parts' parts;
    `lexicon`: McBopomofo's alone."""
    fusion = engine.fusion
    return {
        "PTT lexicon": len(engine.readings) > len(lexicon.readings),
        "n-gram fusion": fusion is not None,
        "prefix lattice": fusion is not None and fusion.prefix_lattice is not None,
        # 誰 read ㄕㄨㄟˊ, its 讀音, which words rarely spell (Lexicon.reading_in_use)
        "standalone readings": fusion is not None and "誰" in fusion.lattice.chars.get("ㄕㄨㄟ", ()),
    }


def right_context_parts(settings, use_lm):
    """{part: whether on} for the ways the engine ranks with the text after
    the cursor, by engine/tuning.py's constants as set (settings_of's "const" are
    set before this is called): the n-gram's (RIGHT_NGRAM_WEIGHT, with
    n-gram fusion) and the LM's (RIGHT_LM_TOP)."""
    return {
        "right n-gram": settings["ngram_fusion"] and eg.tuning.RIGHT_NGRAM_WEIGHT != 0 and eg.tuning.RIGHT_NGRAM_CHARS > 0
                        and eg.tuning.RIGHT_CONTEXT_CHARS > 0,
        "right LM": use_lm and eg.tuning.RIGHT_LM_TOP > 0 and eg.tuning.RIGHT_LM_CHARS > 0 and eg.tuning.RIGHT_CONTEXT_CHARS > 0,
    }


def lm_label(backend, overrides, gguf=None):
    """The LM a run ranks with, as text: the backend and its model (and
    for MLX the quantization, which Engine's kwargs may override). Runs
    with different labels rank differently for that alone; --compare
    refuses to set them side by side unless asked."""
    if backend == "llama":
        return f"llama {os.path.basename(gguf)}"
    defaults = inspect.signature(eg.Engine).parameters
    kwargs = overrides.get("engine", {})
    model = kwargs.get("model_id", defaults["model_id"].default)
    bits = kwargs.get("quantize_bits", defaults["quantize_bits"].default)
    return f"mlx {model} {f'{bits}-bit' if bits else 'full precision'}"


def run_lm_label(results):
    """lm_label of a worker's output; one written before it was recorded
    ran on MLX, the only backend then."""
    run = results.get("run", {})
    return run.get("lm") or lm_label("mlx", run.get("overrides", {}))


def constants_read_on_load():
    """{constant: where} for engine/tuning.py's constants that the engine
    reads as it loads: in a function's default (Engine's
    exact_top=tuning.EXACT_TOP), at a module's top level, or in tuning.py
    itself (VARIANT_CANONICAL is built from VARIANT_CLASSES). Setting one
    afterwards would not change what was read."""
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    found = {}
    for path in sorted(glob.glob(os.path.join(os.path.dirname(eg.__file__), "*.py"))):
        module = os.path.basename(path)
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read())

        def note(node, where):
            for part in ast.walk(node):
                if isinstance(part, ast.Attribute) and getattr(part.value, "id", None) == "tuning":
                    found.setdefault(part.attr, where)
                elif module == "tuning.py" and isinstance(part, ast.Name) and isinstance(part.ctx, ast.Load):
                    found.setdefault(part.id, where)

        for node in ast.walk(tree):
            if isinstance(node, functions):
                for default in node.args.defaults + [d for d in node.args.kw_defaults if d is not None]:
                    note(default, f"{module}, a default of {node.name}()")
        for node in tree.body:
            if not isinstance(node, functions + (ast.ClassDef,)):
                note(node, f"{module} line {node.lineno}")
    return found


def constant_problem(name, on_load):
    """Why --override or a configuration may not set engine/tuning.py's constant
    `name` (on_load: constants_read_on_load()), or None if it may: it must
    be one the engine reads when it ranks, not only as it loads."""
    if not (name.isupper() and hasattr(eg.tuning, name)):
        return f"engine/tuning.py has no constant {name}"
    if name in on_load:
        return f"the engine reads {name} as it loads ({on_load[name]}): setting it later would not change that"
    return None


def parse_overrides(text):
    """--override's JSON, {"const": {NAME: value}, "engine": {kwarg: value}},
    checked against the engine: a constant as constant_problem says, a kwarg
    one that Engine takes."""
    try:
        overrides = json.loads(text)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"not JSON: {e}")
    if (not isinstance(overrides, dict) or set(overrides) - {"const", "engine"}
            or not all(isinstance(v, dict) for v in overrides.values())):
        raise argparse.ArgumentTypeError('expected {"const": {NAME: value}, "engine": {kwarg: value}}')
    on_load = constants_read_on_load()
    for name in overrides.get("const", {}):
        problem = constant_problem(name, on_load)
        if problem:
            raise argparse.ArgumentTypeError(problem)
    kwargs = inspect.signature(eg.Engine).parameters
    for kwarg in overrides.get("engine", {}):
        if kwarg not in kwargs or kwarg == "personal":
            raise argparse.ArgumentTypeError(f"Engine takes no {kwarg} (it takes {', '.join(list(kwargs)[1:])})")
    return overrides


def settings_of(name, overrides):
    """Configuration `name`'s settings with what `overrides` changes of
    them: modern_weight (MODERN_WEIGHT), ngram_fusion, and "const", the
    engine/tuning.py constants either sets."""
    config = CONFIGS[name]
    consts = {**config.get("const", {}), **overrides.get("const", {})}
    return {
        "modern_weight": consts.get("MODERN_WEIGHT", config["modern_weight"]),
        "ngram_fusion": overrides.get("engine", {}).get("ngram_fusion", config["ngram_fusion"]),
        "const": consts,
    }


def check_in_effect(name, engine, lexicon, overrides):
    """What `engine` loaded (loaded_parts), and the overrides, described;
    exits when that is not what configuration `name` with `overrides` asks
    for (asked_parts). A missing file is not an error to the engine
    (load_lexicon then leaves the PTT lexicon out, load_ngram the n-gram),
    and the configuration would rank like the one before it, its report
    looking no different. Of the overridden kwargs, those the engine keeps
    (top_k, weights, use_lm as its LM, ...) must have the values given."""
    settings = settings_of(name, overrides)
    asked, loaded = asked_parts(settings), loaded_parts(engine, lexicon)
    if loaded != asked:
        if asked["n-gram fusion"] and engine.lm is None:
            why = "The n-gram is fused with the LM, and use_lm leaves the engine without one"
        elif any(asked[part] != loaded[part] for part in ("PTT lexicon", "n-gram fusion")):
            why = (f"tools/modern_corpus.py build writes the PTT lexicon ({eg.MODERN}: lexicon.txt, counts.occ), "
                   f"chartable the n-gram ({eg.NGRAM}); see tools/fetch_data.sh")
        else:
            why = "Engine.load_ngram did not build the lattices as engine/tuning.py's constants ask"
        sys.exit(f"{name} asks for {describe(asked)}, but the engine has {describe(loaded)}. {why}")
    for kwarg, value in overrides.get("engine", {}).items():
        if kwarg == "use_lm":
            kept = engine.lm is not None
        elif hasattr(engine, kwarg):
            kept = getattr(engine, kwarg)
        else:
            continue  # not kept as given (model_id, quantize_bits): nothing to look at
        if kept != value:
            sys.exit(f"{name}: Engine was given {kwarg}={value!r} but has {kept!r}")
    ptt_words = len(engine.readings) - len(lexicon.readings)
    described = describe(loaded) + (f" ({ptt_words} words from PTT)" if ptt_words else "")
    return described + (f"; overrides {json.dumps(overrides, ensure_ascii=False)}" if overrides else "")


def make_rust_engine(args, settings, personal, english):
    """The Rust engine with the settings (settings_of) of its configuration."""
    overrides = {"const": settings["const"], "engine": args.override.get("engine", {})}
    return rust_engine.engine_from_arguments(args, overrides, personal=personal, english=english)


def run_config(name, args, out_path):
    """Rank every set's cases with configuration `name` and args.override
    (in this process) and write the results to `out_path` as JSON."""
    overrides = args.override
    settings = settings_of(name, overrides)
    eg.tuning.MODERN_WEIGHT = settings["modern_weight"]  # read by load_lexicon when an Engine starts
    consts = f"; constants {json.dumps(settings['const'])}" if settings["const"] else ""
    print(f"-- {name}: {describe(asked_parts(settings))}"
          f" (PTT weight {settings['modern_weight']:g}{consts})", flush=True)
    lexicon = Lexicon()
    # Only now, after the lexicon that draws and reads the cases: they never
    # depend on an override (of STANDALONE_READINGS, say).
    for const, value in settings["const"].items():
        setattr(eg.tuning, const, value)
    kwargs = {"ngram_fusion": settings["ngram_fusion"], **overrides.get("engine", {})}
    is_rust = name == RUST_CONFIG
    backend = "llama" if is_rust else eg.lm_backend()
    gguf = args.rust_gguf if is_rust and args.rust_gguf else eg.gguf_model()
    if backend == "llama" and kwargs.get("use_lm", True) and not os.path.exists(gguf):
        sys.exit(f"{gguf} missing: the llama backend needs the GGUF model "
                 f"(tools/quantize_gguf.py; or set ZHIYIN_GGUF, --gguf)")
    lm = lm_label(backend, overrides, gguf) if kwargs.get("use_lm", True) else "none"
    print(f"   LM: {lm}", flush=True)
    right = right_context_parts(settings, kwargs.get("use_lm", True))
    if args.edit:
        print(f"   edit mode, text after the target: {describe(right)}", flush=True)
        if eg.tuning.RIGHT_LM_TOP > 0 and not right["right LM"]:
            why = ("use_lm leaves the engine without an LM" if not kwargs.get("use_lm", True) else
                   f"RIGHT_LM_CHARS is {eg.tuning.RIGHT_LM_CHARS} and RIGHT_CONTEXT_CHARS {eg.tuning.RIGHT_CONTEXT_CHARS}:"
                   " the LM sees no text after the cursor")
            sys.exit(f"{name}: RIGHT_LM_TOP is {eg.tuning.RIGHT_LM_TOP}, but {why}")
    elif any(right.values()):
        print("   (no text after the cursor without --edit: the right context changes nothing)", flush=True)
    results = {"run": {"config": name, "seed": args.seed, "overrides": overrides, "lm": lm, "edit": args.edit}}
    progress = ProgressFile("typing_eval", f"typing_eval {name}", args.cases * len(args.sets), "cases")
    for set_index, set_name in enumerate(args.sets):
        personal = eg.PersonalModel(os.devnull + ".none")  # never saved
        # The user's English terms: Engine reads them from all their
        # messages, which would put the personal set's targets in them and
        # make the public sets' results depend on this machine. None for
        # those; the older half's for the personal set, like its counts.
        english = {}
        if set_name == "ptt":
            candidates = ptt_candidates(lexicon, args.edit)
        elif set_name == "gsd":
            candidates = gsd_candidates(lexicon)
        else:
            if not os.path.exists(eg.MESSAGES):
                sys.exit(f"{eg.MESSAGES} missing: the personal set needs the user's messages")
            older, newer = read_messages(eg.MESSAGES, lexicon.segment)
            learn_older(personal, older, lexicon.readings)
            english = eg.english_vocabulary("".join(form for form, _ in sent) for sent in older)
            candidates = personal_candidates(newer, lexicon.readings)
        if args.edit:
            followed = sum(bool(after) and cs.is_cjk(after[0]) for after in itertools.starmap(text_after, candidates))
            print(f"   {set_name}: Chinese text follows {followed} of {len(candidates)} to draw from; "
                  f"only those are drawn", flush=True)
        cases = sample(candidates, args.cases, args.seed, lexicon, args.edit)
        quotable = set_name in QUOTABLE_SETS
        if is_rust:
            engine = make_rust_engine(args, settings, personal, english)
            loaded = "not known but for the LM"
        else:
            engine = eg.Engine(personal, **kwargs)
            loaded = check_in_effect(name, engine, lexicon, overrides)
            engine.english = english
        print(f"   {name} {set_name}: typing {len(cases)} cases; loaded: {loaded}", flush=True)
        typed = type_cases(engine, cases, args.styles, quotable, progress, set_index * args.cases)
        del engine  # its LM, before the next set's loads
        results[set_name] = {"digest": cases_digest(cases), "styles": typed,
                             "guessed": sum(case.guessed for case in cases),
                             "after": sum(bool(case.after) for case in cases)}
        if quotable:
            results[set_name]["cases"] = [[c.context, c.target] + ([c.after] if c.after else []) for c in cases]
    progress.finish()
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)


# ------------------------------------------------------------ report


def p95(values):
    if len(values) < 2:
        return values[0]
    return statistics.quantiles(values, n=20, method="inclusive")[-1]


def sign_test(fixed, broken):
    """Two-sided exact sign test: the chance of a split of the changed cases
    at least as uneven as `fixed` against `broken` if each were as likely
    to go either way."""
    n = fixed + broken
    tail = sum(math.comb(n, i) for i in range(min(fixed, broken) + 1)) / 2**n
    return min(1.0, 2 * tail)


def edits_per_100(run):
    """A style's edits per 100 characters, as text; - for an output from
    before they were counted."""
    return f"{100 * sum(run['edits']) / run['chars']:.2f}" if "edits" in run else "-"


def report(set_name, results, configs, styles, seed, examples):
    """Print one set's table, and for a quotable set a few failures.
    `results`: configuration (or run) name -> a worker's output; `seed`,
    None when not known, goes in the header."""
    first = configs[0]
    digests = {results[c][set_name]["digest"] for c in configs}
    if len(digests) > 1:
        sys.exit(f"{set_name}: the runs typed different cases ({', '.join(sorted(digests))})")
    n = len(results[first][set_name]["styles"][styles[0]]["rank"])
    drawn = f"seed {seed}, " if seed is not None else ""
    after = results[first][set_name].get("after", 0)  # outputs from before --edit have none
    edit = f", {after} with Chinese text after them (--edit)" if after else ""
    print(f"\n== {set_name}: {n} cases ({drawn}digest {digests.pop()}{edit}), every keystroke ranked; "
          f"{results[first][set_name]['guessed']} hold a word read more than one way beyond tones")
    if not n:
        return
    width = max(9, *map(len, configs))
    compare = f"vs {first}: fixed"
    print(f"{'style':9} {'config':{width}} {'top-1':>7} {'top-4':>7} {'missing':>8} {'edits/100':>9} "
          f"{'key ms p50':>11} {'p95':>6}   {compare} broken {'p':>6}")
    for style in styles:
        first_ranks = results[first][set_name]["styles"][style]["rank"]
        for config in configs:
            run = results[config][set_name]["styles"][style]
            ranks, ms = run["rank"], run["ms"]
            line = (f"{style:9} {config:{width}} {sum(r == 0 for r in ranks) / n:7.1%} "
                    f"{sum(r is not None and r < PAGE for r in ranks) / n:7.1%} "
                    f"{sum(r is None for r in ranks) / n:8.1%} {edits_per_100(run):>9} "
                    f"{statistics.median(ms):11.0f} {p95(ms):6.0f}")
            if config != first:
                fixed = sum(r == 0 and b != 0 for r, b in zip(ranks, first_ranks))
                broken = sum(b == 0 and r != 0 for r, b in zip(ranks, first_ranks))
                line += f"   {fixed:>{len(compare)}} {broken:>6} {sign_test(fixed, broken):>6.2g}"
            print(line)
    if set_name in QUOTABLE_SETS and examples:
        print_examples(set_name, results, configs, styles, examples)


def print_examples(set_name, results, configs, styles, k):
    """Up to k cases per style that the first configuration missed and that
    each other one broke: the end of the context, [the target], the keys,
    and the first three candidates."""
    first = configs[0]
    cases = results[first][set_name]["cases"]
    for style in styles:
        first_ranks = results[first][set_name]["styles"][style]["rank"]
        for config in configs:
            run = results[config][set_name]["styles"][style]
            if config == first:
                label, picked = f"{first} misses", [i for i, r in enumerate(first_ranks) if r != 0]
            else:
                label = f"{config} broke"
                picked = [i for i, (r, b) in enumerate(zip(run["rank"], first_ranks)) if b == 0 and r != 0]
            if not picked:
                continue
            print(f"  {style}, {label}:")
            for i in picked[:k]:
                context, target, *after = cases[i]
                tail = context[-12:].replace("\n", " ")
                head = "".join(after)[:6].replace("\n", " ")
                print(f"    …{tail}[{target}]{head} {run['keys'][i]} → {' / '.join(run['top'][i])}")


def load_runs(paths):
    """{label: results} of workers' outputs, each labelled by its file name
    (by its path when two share a name)."""
    names = [os.path.splitext(os.path.basename(path))[0] for path in paths]
    runs = {}
    for path, name in zip(paths, names):
        label = name if names.count(name) == 1 else path
        if label in runs:
            sys.exit(f"{path} given twice")
        with open(path, encoding="utf-8") as f:
            runs[label] = json.load(f)
    return runs


def compare_runs(args):
    """Report on the workers' outputs args.compare, over the sets and styles
    that all of them hold (of args.sets and args.styles, when given)."""
    runs = load_runs(args.compare)
    for label, results in runs.items():
        run = results.get("run", {})  # outputs from before it was recorded have none
        print(f"{label}: config {run.get('config', '?')}, seed {run.get('seed', '?')}, "
              f"LM {run_lm_label(results)}, "
              f"overrides {json.dumps(run.get('overrides', {}), ensure_ascii=False)}")
    lms = {run_lm_label(results) for results in runs.values()}
    if len(lms) > 1 and not args.mixed_lm:
        sys.exit(f"the runs ranked with different LMs ({'; '.join(sorted(lms))}), which alone changes "
                 f"their ranks: --mixed-lm to compare them anyway")
    seeds = {results.get("run", {}).get("seed") for results in runs.values()}
    seed = seeds.pop() if len(seeds) == 1 else None
    sets = [s for s in (args.sets or SETS) if all(s in results for results in runs.values())]
    if not sets:
        sys.exit("no set is in every file")
    for set_name in sets:
        held = [set(results[set_name]["styles"]) for results in runs.values()]
        styles = [st for st in (args.styles or STYLES) if all(st in h for h in held)]
        if not styles:
            sys.exit(f"{set_name}: no style is in every file")
        report(set_name, runs, list(runs), styles, seed, args.examples)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sets", help=f"default: {','.join(SETS)}")
    ap.add_argument("--styles", help=f"default: {','.join(STYLES)}")
    ap.add_argument("--configs", help=f"the first is the one the others are compared with; default: "
                    f"{','.join(PYTHON_CONFIGS)}, with --rust new,{RUST_CONFIG}")
    ap.add_argument("--cases", type=int, default=200, help="cases per set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--examples", type=int, default=5, help="failures shown per style and config (ptt, gsd)")
    ap.add_argument("--override", type=parse_overrides, default={}, metavar="JSON",
                    help='for every configuration, engine/tuning.py constants and Engine kwargs: '
                         '{"const": {"NGRAM_NBEST": 20}, "engine": {"top_k": 80}}')
    ap.add_argument("--worker", metavar="CONFIG", help="run one configuration in this process, "
                    "writing its results to --out")
    ap.add_argument("--out", metavar="JSON", help="where --worker writes")
    ap.add_argument("--compare", nargs="+", metavar="JSON",
                    help="report on --worker outputs instead of running, the first compared with the others; "
                         "over the cases they all typed")
    ap.add_argument("--edit", action="store_true",
                    help="type each case as an edit: the text after it in its source follows the cursor "
                         "(only cases that Chinese text follows are drawn; ptt draws word spans inside clauses)")
    ap.add_argument("--mixed-lm", action="store_true",
                    help="let --compare set side by side runs whose LMs differ (backend or model)")
    ap.add_argument("--backend", choices=("mlx", "llama"),
                    help="the LM's runtime (sets ZHIYIN_LM_BACKEND; default: engine.lm_backend(), "
                         "MLX on a Mac that has it, else llama.cpp)")
    ap.add_argument("--gguf", metavar="FILE",
                    help=f"the llama backend's model (sets ZHIYIN_GGUF; default: {eg.GGUF_MODEL})")
    rust_engine.add_arguments(ap, f"add the configuration {RUST_CONFIG}, the Rust engine")
    args = ap.parse_args()
    if args.worker == RUST_CONFIG:
        args.rust = True
    rust_engine.check_arguments(ap, args)
    if args.rust and not (args.worker or args.compare):
        # The same LM for both engines, unless asked otherwise.
        args.backend = args.backend or "llama"
        args.gguf = args.gguf or args.rust_gguf
    # In the environment, so the workers have them too.
    if args.backend:
        os.environ["ZHIYIN_LM_BACKEND"] = args.backend
    if args.gguf:
        os.environ["ZHIYIN_GGUF"] = os.path.abspath(args.gguf)
    if args.cases < 1:
        ap.error("--cases must be at least 1")
    for option, known in (("sets", SETS), ("styles", STYLES), ("configs", CONFIGS)):
        names = getattr(args, option)
        if names is None:
            continue
        names = names.split(",")
        unknown = [x for x in names if x not in known]
        if unknown:
            ap.error(f"unknown {option}: {', '.join(unknown)} (known: {', '.join(known)})")
        setattr(args, option, names)
    if args.configs is None:
        args.configs = ["new"] if args.rust else list(PYTHON_CONFIGS)
    if args.rust and RUST_CONFIG not in args.configs:
        args.configs.append(RUST_CONFIG)
    if RUST_CONFIG in args.configs and not args.rust:
        ap.error(f"the configuration {RUST_CONFIG} needs --rust")

    if args.compare:
        if len(args.compare) < 2:
            ap.error("--compare needs two files or more")
        compare_runs(args)
        return
    args.sets = args.sets or list(SETS)
    args.styles = args.styles or list(STYLES)
    on_load = constants_read_on_load()
    for config in args.configs if not args.worker else [args.worker]:
        for const in CONFIGS.get(config, {}).get("const", {}):
            problem = constant_problem(const, on_load)
            if problem:
                sys.exit(f"configuration {config}: {problem}")
    if args.worker:
        if args.worker not in CONFIGS:
            ap.error(f"unknown configuration {args.worker} (known: {', '.join(CONFIGS)})")
        if not args.out:
            ap.error("--worker needs --out")
        run_config(args.worker, args, args.out)
        return

    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for config in args.configs:  # each worker prints its own header
            out = os.path.join(tmp, f"{config}.json")
            worker = subprocess.run([
                sys.executable, os.path.abspath(__file__), "--worker", config, "--out", out,
                "--sets", ",".join(args.sets), "--styles", ",".join(args.styles),
                "--cases", str(args.cases), "--seed", str(args.seed),
                "--override", json.dumps(args.override, ensure_ascii=False),
            ] + (["--edit"] if args.edit else [])
              + (["--rust", *rust_engine.given_arguments(args)] if config == RUST_CONFIG else []))
            if worker.returncode:
                sys.exit(worker.returncode)  # it has said why
            with open(out, encoding="utf-8") as f:
                results[config] = json.load(f)
    for set_name in args.sets:
        report(set_name, results, args.configs, args.styles, args.seed, args.examples)


if __name__ == "__main__":
    main()
