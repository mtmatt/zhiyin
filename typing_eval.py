#!/usr/bin/env python3
"""Typing benchmark: engine configurations side by side on the same cases.

Each case is a target and the real text before it. The target is typed in
each style, every keystroke ranked as the input method does, and its rank
after the last key is what counts.

Sets:
  ptt       held-out PTT posts from 2016 on (modern_corpus.py prepare): whole
            clauses of 2-6 Traditional characters that the author typed,
            after the post's text before them, leaving out most of what the
            training posts hold too (see ptt_candidates). Empty personal
            counts, no English terms.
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
(the first syllable in full without its tone, then first symbols), tones
(every symbol and each syllable's tone, the first tone typed as a space).

Cases do not depend on the configuration: they are drawn with a fixed seed,
segmented and read with McBopomofo's lexicon alone (engine.load_lexicon(0)),
each in the reading a typist would use (make_fair_reading).

Each configuration runs in its own process, one after another, and stops
with an error when what it asks for did not load (the PTT lexicon, the
n-gram). The report gives, per set, how many cases hold a word whose
readings differ beyond tones (the typist's reading is then a guess), and
per style and configuration, the top-1, top-4 (first page) and missing
rates, the median and p95 latency of a keystroke, and how many cases it
fixed and broke against the first configuration; for ptt and gsd, a few of
the cases missed or broken.

Usage: .venv/bin/python typing_eval.py [--sets ptt,gsd,personal]
           [--styles full,first,lastfull,mixedT,tones]
           [--configs base,lexicon,new] [--cases 200] [--seed 0] [--examples 5]
"""

import argparse
import collections
import hashlib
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
sys.path.insert(0, HERE)
import collision_stats as cs  # noqa: E402
import context_eval as ce  # noqa: E402
import engine as eg  # noqa: E402
import modern_corpus as mc  # noqa: E402
from char_ngram import toneless  # noqa: E402
from progress import ProgressFile  # noqa: E402

# name -> engine.MODERN_WEIGHT (the PTT words and counts merged into the
# lexicon) and Engine's ngram_fusion (PTT character n-grams with the LM).
CONFIGS = {
    "base": {"modern_weight": 0.0, "ngram_fusion": False},
    "lexicon": {"modern_weight": 1.0, "ngram_fusion": False},
    "new": {"modern_weight": 1.0, "ngram_fusion": True},
}
SETS = ("ptt", "gsd", "personal")
QUOTABLE_SETS = {"ptt", "gsd"}  # public text; the personal set is the user's own
PTT_FROM_YEAR = 2016  # older posts are written unlike today's
GSD_FILES = [os.path.join(HERE, "data", "ud_gsd", f"zh_gsd-ud-{part}.conllu") for part in ("dev", "test")]
CONTEXT_CHARS = eg.CLIENT_CONTEXT_CHARS  # what the front end sends of the text before the cursor
PAGE = 4  # candidates on the first page (Shift+1..4)


# Reading (a list of syllables, each ending in its tone, ˉ for the first) ->
# the Zhuyin symbols typed for it.
STYLES = {
    "full": lambda reading: [s for syl in reading for s in toneless(syl)],
    "first": lambda reading: [syl[0] for syl in reading],
    "lastfull": lambda reading: [syl[0] for syl in reading[:-1]] + list(toneless(reading[-1])),
    "mixedT": lambda reading: list(toneless(reading[0])) + [syl[0] for syl in reading[1:]],
    "tones": lambda reading: [s for syl in reading for s in syl],
}

# context: the text before the target (its last CONTEXT_CHARS characters);
# reading: the target's syllables; prev: the lexicon word the context ends
# with, or None (see start_typing); guessed: whether a word of the target
# has readings that differ beyond tones (differs_beyond_tones).
Case = collections.namedtuple("Case", "context target reading prev guessed")


def differs_beyond_tones(word, readings):
    """Whether `word`, of 2+ characters, has lexicon readings that differ
    beyond tones (不了: ㄅㄨˋ ㄌㄜ˙ or ㄅㄨˋ ㄌㄧㄠˇ). Which one is meant
    depends on the sentence, which make_fair_reading does not look at: for
    these the reading typed is a guess."""
    return len(word) > 1 and len({tuple(map(toneless, r)) for r in readings.get(word, ())}) > 1


def make_fair_reading(readings, occ):
    """A function from a target's lexicon words to the syllables a typist
    would type for it (None if a character has no reading).

    A character on its own that engine.STANDALONE_READINGS lists is typed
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
    toneless styles do not type them). Among the readings that differ from
    it only in tones, the tones are chosen the same way, by the toned
    syllables' use (和 in words is mostly ㄏㄜˊ, rarely ㄏㄜˋ), so the
    `tones` style types what a typist would; the toneless styles' keys stay
    as they are. A word missing from the lexicon is read character by
    character, each as on its own.
    """
    standalone = {ch: rs[0] for ch, rs in eg.STANDALONE_READINGS.items()}  # char -> the reading typed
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
        # max keeps the first of equals: the lexicon's order
        return max(alike, key=lambda r: math.prod(tone_share(ch, syl, alone) for ch, syl in zip(word, r)))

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

CJK_CHARS = "㐀-鿿豈-﫿"  # as context_eval.read_messages
RUNS = re.compile(f"[{CJK_CHARS}]+|[^{CJK_CHARS}]+")
TRAILING_CJK = re.compile(f"[{CJK_CHARS}]+\\Z")


class Lexicon:
    """McBopomofo's lexicon alone (engine.load_lexicon(0)): what cases are
    cut into words and read with, whatever the configuration under test."""

    def __init__(self):
        self.occ, self.readings = eg.load_lexicon(0)
        self.segment = ce.make_segmenter(self.readings, self.occ)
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
    # A post's line in a board's list (□ [category] title), as moderators'
    # notices quote it; the dataset has spaces for line breaks, so the title
    # is taken as the 45 characters a list line shows at most, up to the next
    # line's box (or a match would swallow that line's head).
    r"|□ \[[^\]]*\][^□]{0,45}"
)
# Japanese kana: text near them is Japanese (quoted news, game notices), whose
# kanji words nobody typed in Zhuyin.
KANA = re.compile("[\u3040-\u30ff]")
KANA_BEFORE, KANA_AFTER = 15, 20  # characters around a clause looked at for kana
# What follows a field's label: nearly always one of a board's post template
# (交易方式：, 新聞來源：), or of PTT's own lines (文章網址:).
LABEL_END = re.compile(r"\s*[:：]")


def ptt_candidates(lexicon):
    """Clauses of 2-6 Traditional characters that authors typed in the
    held-out posts from PTT_FROM_YEAR on.

    A post's text is its title, a line break, then its body. Some of it is
    context, never a target: the title (every reply repeats it, and its
    [category] is picked from a menu), PTT_INSERTED, a field's label (a
    clause before LABEL_END), and Japanese text (KANA nearby). So is a
    clause that train.txt holds together with the clauses on either side
    (windows_in_train): the split holds out posts, not text, and reposts,
    board templates, moderators' notices and quotes carry one passage into
    both sides, where the PTT lexicon and n-gram would have learned it.
    Only a clause whose neighbours on both sides match is left out, so
    template text next to what the author filled in can still get through.
    """
    path = os.path.join(mc.PTT, "test.jsonl")
    if not os.path.exists(path):
        sys.exit(f"{path} missing: run modern_corpus.py prepare (see scripts/fetch_data.sh)")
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
            # The post's clauses as train.txt has them (modern_corpus.clauses).
            clauses = [m for m in mc.CLAUSE.finditer(typed) if mc.CJK.search(m.group())]
            for i, m in enumerate(clauses):
                clause = m.group()
                if not (2 <= len(clause) <= 6 and all(map(cs.is_cjk, clause)) and eg.is_traditional(clause)):
                    continue
                in_inserted = any(start < m.end() and m.start() < end for start, end in inserted)
                if m.start() < len(post["title"]):
                    left_out["in a title"] += 1
                elif in_inserted or LABEL_END.match(typed, m.end()):
                    left_out["PTT's text or a label"] += 1
                elif KANA.search(typed, max(0, m.start() - KANA_BEFORE), m.end() + KANA_AFTER):
                    left_out["in Japanese text"] += 1
                else:
                    before = clauses[i - 1].group() if i else None
                    after = clauses[i + 1].group() if i + 1 < len(clauses) else None
                    found.append((text, m.start(), clause, (before, clause, after)))
    in_train = windows_in_train({window for *_, window in found})
    out = [(text, start, lexicon.segment(clause)) for text, start, clause, window in found if window not in in_train]
    left_out["in train.txt"] = len(found) - len(out)
    reasons = ", ".join(f"{n} {reason}" for reason, n in left_out.items())
    print(f"   ptt: {len(out)} clauses to draw from; left out {reasons}", flush=True)
    return out


def windows_in_train(windows):
    """The windows that train.txt holds: each window is a clause with the
    clauses before and after it in its post (None past either end), and
    each line of train.txt a post's clauses (modern_corpus.clauses). One
    pass over the file (about 6 s)."""
    path = os.path.join(mc.PTT, "train.txt")
    if not os.path.exists(path):
        sys.exit(f"{path} missing: run modern_corpus.py prepare (see scripts/fetch_data.sh)")
    wanted = collections.defaultdict(set)  # clause -> the (before, after) pairs asked about
    for before, clause, after in windows:
        wanted[clause].add((before, after))
    found = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            post = line.rstrip("\n").split("\t")
            for i, clause in enumerate(post):
                pairs = wanted.get(clause)
                if not pairs:
                    continue
                before = post[i - 1] if i else None
                after = post[i + 1] if i + 1 < len(post) else None
                if (before, after) in pairs:
                    found.add((before, clause, after))
    return found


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


def sample(candidates, n, seed, lexicon):
    """n cases drawn at random (fixed seed) among the candidates that have a
    reading."""
    rng = random.Random(seed)
    cases = []
    for text, start, words in rng.sample(candidates, len(candidates)):
        reading = lexicon.fair_reading(words)
        if reading is None:
            continue
        context = text[:start][-CONTEXT_CHARS:]
        guessed = any(differs_beyond_tones(w, lexicon.readings) for w in words)
        cases.append(Case(context, "".join(words), reading, lexicon.last_word(context), guessed))
        if len(cases) == n:
            break
    return cases


def cases_digest(cases):
    """A short hash of the cases, to check every configuration typed the same."""
    h = hashlib.sha256()
    for case in cases:
        h.update("\t".join([case.context, case.target, " ".join(case.reading)]).encode() + b"\n")
    return h.hexdigest()[:16]


# ------------------------------------------------------------ typing


def start_typing(engine, context, prev):
    """Make `engine` rank after `context` alone, with `prev` as the word
    typed last.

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
    engine.set_context(context)
    # When the context is empty and so was the engine's, both calls above
    # change nothing and the scores of the style before would stay.
    engine._forget_scores()
    engine.prev = prev


def type_cases(engine, cases, styles, quotable, progress, done):
    """Type every case in every style, ranking each keystroke. Returns, per
    style, the target's rank after the last key (None: not a candidate) and
    each keystroke's latency in ms; with `quotable`, also the keys typed and
    the first three candidates. `done`: cases typed before, for `progress`."""
    fields = ("rank", "ms", "keys", "top") if quotable else ("rank", "ms")
    out = {style: {field: [] for field in fields} for style in styles}
    for i, case in enumerate(cases):
        for style in styles:
            start_typing(engine, case.context, case.prev)
            keys = STYLES[style](case.reading)
            for k in range(1, len(keys) + 1):
                ranked, timing = engine.rank(keys[:k])
                out[style]["ms"].append(timing["total"])
            out[style]["rank"].append(ranked.index(case.target) if case.target in ranked else None)
            if quotable:
                out[style]["keys"].append("".join(keys))
                out[style]["top"].append(ranked[:3])
        progress.update(done + i + 1)
    return out


def describe(ptt_lexicon, ngram_fusion):
    return (f"PTT lexicon {'on' if ptt_lexicon else 'off'}, "
            f"n-gram fusion {'on' if ngram_fusion else 'off'}")


def check_in_effect(name, engine, lexicon):
    """What `engine` loaded of the PTT data, described; exits when that is
    not what configuration `name` asks for. A missing file is not an error
    to the engine (load_lexicon then leaves the PTT lexicon out, load_ngram
    the n-gram), and the configuration would rank like the one before it,
    its report looking no different."""
    settings = CONFIGS[name]
    ptt_words = len(engine.readings) - len(lexicon.readings)  # lexicon: McBopomofo's alone
    asked = (settings["modern_weight"] > 0, settings["ngram_fusion"])
    loaded = (ptt_words > 0, engine.ngram is not None)
    if loaded != asked:
        sys.exit(f"{name} asks for {describe(*asked)}, but the engine has {describe(*loaded)}. "
                 f"modern_corpus.py build writes the PTT lexicon ({eg.MODERN}: lexicon.txt, "
                 f"counts.occ), chartable the n-gram ({eg.NGRAM}); see scripts/fetch_data.sh")
    return describe(*loaded) + (f" ({ptt_words} words from PTT)" if ptt_words else "")


def run_config(name, args, out_path):
    """Rank every set's cases with configuration `name` (in this process) and
    write the results to `out_path` as JSON."""
    settings = CONFIGS[name]
    eg.MODERN_WEIGHT = settings["modern_weight"]  # read by load_lexicon when an Engine starts
    print(f"-- {name}: {describe(settings['modern_weight'] > 0, settings['ngram_fusion'])}"
          f" (PTT weight {settings['modern_weight']:g})", flush=True)
    lexicon = Lexicon()
    results = {}
    progress = ProgressFile("typing_eval", f"typing_eval {name}", args.cases * len(args.sets), "cases")
    for set_index, set_name in enumerate(args.sets):
        personal = eg.PersonalModel(os.devnull + ".none")  # never saved
        # The user's English terms: Engine reads them from all their
        # messages, which would put the personal set's targets in them and
        # make the public sets' results depend on this machine. None for
        # those; the older half's for the personal set, like its counts.
        english = {}
        if set_name == "ptt":
            candidates = ptt_candidates(lexicon)
        elif set_name == "gsd":
            candidates = gsd_candidates(lexicon)
        else:
            if not os.path.exists(eg.MESSAGES):
                sys.exit(f"{eg.MESSAGES} missing: the personal set needs the user's messages")
            older, newer = ce.read_messages(eg.MESSAGES, lexicon.segment)
            learn_older(personal, older, lexicon.readings)
            english = eg.english_vocabulary("".join(form for form, _ in sent) for sent in older)
            candidates = personal_candidates(newer, lexicon.readings)
        cases = sample(candidates, args.cases, args.seed, lexicon)
        quotable = set_name in QUOTABLE_SETS
        engine = eg.Engine(personal, ngram_fusion=settings["ngram_fusion"])
        loaded = check_in_effect(name, engine, lexicon)
        print(f"   {name} {set_name}: typing {len(cases)} cases; loaded: {loaded}", flush=True)
        engine.english = english
        typed = type_cases(engine, cases, args.styles, quotable, progress, set_index * args.cases)
        del engine  # its LM, before the next set's loads
        results[set_name] = {"digest": cases_digest(cases), "styles": typed,
                             "guessed": sum(case.guessed for case in cases)}
        if quotable:
            results[set_name]["cases"] = [[c.context, c.target] for c in cases]
    progress.finish()
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)


# ------------------------------------------------------------ report


def p95(values):
    if len(values) < 2:
        return values[0]
    return statistics.quantiles(values, n=20, method="inclusive")[-1]


def report(set_name, results, configs, styles, seed, examples):
    """Print one set's table, and for a quotable set a few failures."""
    first = configs[0]
    digests = {results[c][set_name]["digest"] for c in configs}
    if len(digests) > 1:
        sys.exit(f"{set_name}: the configurations typed different cases ({digests}); a bug")
    n = len(results[first][set_name]["styles"][styles[0]]["rank"])
    print(f"\n== {set_name}: {n} cases (seed {seed}), every keystroke ranked; "
          f"{results[first][set_name]['guessed']} hold a word read more than one way beyond tones")
    if not n:
        return
    compare = f"vs {first}: fixed"
    print(f"{'style':9} {'config':9} {'top-1':>7} {'top-4':>7} {'missing':>8} "
          f"{'key ms p50':>11} {'p95':>6}   {compare} broken")
    for style in styles:
        first_ranks = results[first][set_name]["styles"][style]["rank"]
        for config in configs:
            run = results[config][set_name]["styles"][style]
            ranks, ms = run["rank"], run["ms"]
            line = (f"{style:9} {config:9} {sum(r == 0 for r in ranks) / n:7.1%} "
                    f"{sum(r is not None and r < PAGE for r in ranks) / n:7.1%} "
                    f"{sum(r is None for r in ranks) / n:8.1%} "
                    f"{statistics.median(ms):11.0f} {p95(ms):6.0f}")
            if config != first:
                fixed = sum(r == 0 and b != 0 for r, b in zip(ranks, first_ranks))
                broken = sum(b == 0 and r != 0 for r, b in zip(ranks, first_ranks))
                line += f"   {fixed:>{len(compare)}} {broken:>6}"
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
                context, target = cases[i]
                tail = context[-12:].replace("\n", " ")
                print(f"    …{tail}[{target}] {run['keys'][i]} → {' / '.join(run['top'][i])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--styles", default=",".join(STYLES))
    ap.add_argument("--configs", default=",".join(CONFIGS),
                    help="the first is the one the others are compared with")
    ap.add_argument("--cases", type=int, default=200, help="cases per set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--examples", type=int, default=5, help="failures shown per style and config (ptt, gsd)")
    ap.add_argument("--worker", metavar="CONFIG", help=argparse.SUPPRESS)  # one configuration's process
    ap.add_argument("--out", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.cases < 1:
        ap.error("--cases must be at least 1")
    for option, known in (("sets", SETS), ("styles", STYLES), ("configs", CONFIGS)):
        names = getattr(args, option).split(",")
        unknown = [x for x in names if x not in known]
        if unknown:
            ap.error(f"unknown {option}: {', '.join(unknown)} (known: {', '.join(known)})")
        setattr(args, option, names)

    if args.worker:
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
            ])
            if worker.returncode:
                sys.exit(worker.returncode)  # it has said why
            with open(out, encoding="utf-8") as f:
                results[config] = json.load(f)
    for set_name in args.sets:
        report(set_name, results, args.configs, args.styles, args.seed, args.examples)


if __name__ == "__main__":
    main()
