#!/usr/bin/env python3
"""Summarise the input method's typing log (ime_log.jsonl).

The log is the one engine.log_path() names: data/personal/ime_log.jsonl by
default, once turned on with `ime/settings.py log on` (it is off unless so).

Prints a Markdown report on the commits of the last N whole days (ending at
local midnight, so a daily run reports yesterday; --now ends at this moment),
next to the N days before them: how often the first candidate was the word,
how often it was typed in the middle of a sentence (Chinese text right after
the cursor) and how often the first candidate was the word then, how much of
each word was typed (first symbol per character, mixed, or spelled out), keys
per character, how words were picked, Backspace use, latency, the words that
ranked worst, the commits redone (another word typed the same right after: a
wrong pick taken back), the commits deleted in the app right before new input
(which the daemon unlearns), and the words given up before commit (Esc, or
every symbol deleted), each with its retry (the text it was meant to type,
found among the words committed within a minute: one its symbols spell, or
spell with one symbol mistyped or extra) and the abandon rate of each way of
typing, counting only abandons retried so (a lone symbol given up is not; see
retry_target for the limits). The report quotes typed words, so keep its
output private (results/ is not tracked).

With --replay, the commits and abandoned words logged with their context
(the text they were ranked after) are ranked again by the engine as it is
now, to show what a change to the ranking would have done to real typing;
for an abandoned word, where its retry ranks for the symbols given up (the
fixed ones, for a typo): on the first page, later, or not a candidate at all.
It loads the LM (a few seconds) and takes about a tenth of a second a word.
The personal counts it uses already include the words being replayed, which
flatters the result a little, and the logged rank came from a ranking with
its own per-key caches and budgets: to judge a change, compare two replays,
before and after it, over the same days (consecutive contexts overlap, so a
word's replay also depends on which ones came before it).

Usage: .venv/bin/python ime/log_report.py [--days N] [--now] [--replay] [--log PATH] [--worst K]
"""

import argparse
import bisect
import collections
import functools
import glob
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "zhiyin"))
import char_ngram  # noqa: E402
import engine as eg  # noqa: E402

# Where the daemon writes the log; where it would, when the log is off now
# (one kept before it was turned off is still reported).
LOG = eg.log_path() or eg.DEFAULT_LOG
PAGE = 4  # candidates per page (pageSize in ime/macos/InputController.swift)
PICK_KEYS = set("!@#$%^&*(")
MOVE_KEYS = {"⇥", "⇤", "↓", "↑"}
PAGE_KEYS = {"→", "←"}
RETRY_MS = 60_000  # an abandoned word's retry: found in the commits within a minute
RETRY_COMMITS = 6  # ... the first of them at most
RETRY_CHARS = 8  # ... a run of at most this many characters
MIN_RETRY_SYMBOLS = 2  # a lone symbol given up is a slip, not a word tried
MIN_TYPO_SYMBOLS = 4  # fewer abandoned symbols are not matched with one fixed:
# with one changed, two or three initials match too many unrelated words
# A commit counts as redone when the next one, within this time, has the same
# Zhuyin but another word.
REDO_MS = 30_000
HOW = {"esc": "Esc", "backspace": "退格刪光", "clear": "Shift+⌫"}
SHOWN_ABANDONS = 20  # latest abandoned words listed


def lines(paths):
    for path in paths:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                yield from f
        except FileNotFoundError:  # moved aside by a rotation meanwhile
            continue


def log_files(path, since_ms):
    """The log and those of its monthly archives (<name>-2026-11.jsonl, made
    by ime/server.py) that may hold lines from `since_ms` on, oldest first:
    from that month on, and the one before it too (in another time zone, a
    month's last hours may be later than `since_ms` here)."""
    stem, ext = os.path.splitext(path)
    since = time.strftime("%Y-%m", time.localtime(since_ms / 1000))
    months = {}
    for p in glob.glob(f"{glob.escape(stem)}-[0-9][0-9][0-9][0-9]-[0-9][0-9]{glob.escape(ext)}"):
        months[p[len(stem) + 1 : len(stem) + 8]] = p
    later = [m for m in sorted(months) if m >= since]
    earlier = [m for m in sorted(months) if m < since][-1:]
    return [months[m] for m in earlier + later] + ([path] if os.path.exists(path) else [])


def load(paths):
    """Commits (entries with a word), abandoned words, and commits taken
    back (deleted right before new input; see engine.Engine.set_context),
    each oldest first, from the log files `paths`."""
    entries, abandons, taken_back = [], [], []
    for line in lines(paths):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(entry, dict) or not isinstance(entry.get("ts"), (int, float)):
            continue
        # The daemon logs what the front end sent: fields of the wrong
        # type are dropped rather than trusted.
        for field, kind in (("symbols", str), ("how", str), ("context", str), ("prev", str)):
            if field in entry and not isinstance(entry[field], kind):
                del entry[field]
        keys = entry.get("keys")
        if not (isinstance(keys, list) and all(isinstance(k, str) for k in keys)):
            entry["keys"] = []
        if entry.get("event") == "taken_back":
            words = entry.get("words")
            if isinstance(words, list) and words and all(isinstance(w, str) for w in words):
                taken_back.append(entry)
        elif entry.get("event") == "abandon":
            if isinstance(entry.get("symbols"), str) and entry["symbols"]:
                shown = entry.get("shown")
                if not (isinstance(shown, list) and all(isinstance(w, str) for w in shown)):
                    entry["shown"] = []
                abandons.append(entry)
        elif (
            isinstance(entry.get("word"), str)
            and entry["word"]
            and isinstance(entry.get("rank") or 0, int)
        ):
            entries.append(entry)
    entries.sort(key=lambda e: e["ts"])
    abandons.sort(key=lambda e: e["ts"])
    taken_back.sort(key=lambda e: e["ts"])
    return entries, abandons, taken_back


@functools.cache
def lexicon_readings():
    """Word -> its readings (tuples of syllables), from the lexicon."""
    return eg.cs.load_readings(
        os.path.join(eg.LEXICON, "BPMFMappings.txt"), os.path.join(eg.LEXICON, "BPMFBase.txt")
    )


@functools.cache
def character_initials():
    """Character -> the first Zhuyin symbols of its readings (the lexicon's)."""
    out = collections.defaultdict(set)
    for word, rs in lexicon_readings().items():
        if len(word) == 1:
            out[word].update(r[0][0] for r in rs)
    return out


def first_symbols(char):
    return character_initials().get(char, set())


def char_syllables(text):
    """For each character of `text`, {toneless syllable: 0.0} (the shape
    engine.Engine._align takes): the text's own readings if the lexicon has
    it as a word, else each character's readings."""
    readings = lexicon_readings()
    out = [{} for _ in text]
    for reading in readings.get(text, ()):
        if len(reading) == len(text):
            for i, syl in enumerate(reading):
                out[i][char_ngram.toneless(syl)] = 0.0
    for i, char in enumerate(text):
        if not out[i]:
            for reading in readings.get(char, ()):
                out[i][char_ngram.toneless(reading[0])] = 0.0
    return out


def spells(symbols, text):
    """Whether toneless `symbols` type `text`, each character as its first
    symbol, some of its symbols in order or all of them."""
    syllables = char_syllables(text)
    return all(syllables) and eg.Engine._align(syllables, symbols) is not None


def one_typo_fixes(symbols, text):
    """`symbols` with one symbol replaced by one of `text`'s, or left out:
    the keys meant, had one been mistyped or pressed by mistake."""
    used = {c for syllables in char_syllables(text) for syl in syllables for c in syl}
    for i in range(len(symbols)):
        yield symbols[:i] + symbols[i + 1:]
        for c in used - {symbols[i]}:
            yield symbols[:i] + c + symbols[i + 1:]


def retry_target(symbols, texts):
    """(text, n, keys) for the text the abandoned toneless `symbols` were meant
    to type, looked for in `texts` (the words committed after it, oldest
    first): a run of characters starting at a word's start, up to
    RETRY_CHARS of them, that the keys spell, the earliest and then the
    longest; else, for keys of MIN_TYPO_SYMBOLS or more, one they spell
    with one symbol mistyped or extra. n: the index of the word it starts
    at; keys: the keys that spell it (fixed, if one was). None if
    neither."""
    joined = "".join(texts)
    starts = [0]
    for word in texts[:-1]:
        starts.append(starts[-1] + len(word))
    runs = [
        (joined[a:b], n)
        for n, a in enumerate(starts)
        # a character takes a key at least (a fix never adds one)
        for b in range(min(len(joined), a + RETRY_CHARS, a + len(symbols)), a, -1)
        if not joined[a:b].isascii()
    ]
    for run, n in runs:
        if spells(symbols, run):
            return run, n, symbols
    if len(symbols) >= MIN_TYPO_SYMBOLS:
        for run, n in runs:
            for fixed in one_typo_fixes(symbols, run):
                if fixed and spells(fixed, run):
                    return run, n, fixed
    return None


def retries(abandons, commits):
    """[(abandon, its retry or None)]: what the abandoned word was meant to
    be, found in the words committed within RETRY_MS after it (retry_target;
    the abandoned symbols without tones). A retry is the commit the text
    found starts at, with "word" set to that text, "keys_meant" to the
    toneless symbols that spell it, and "typo" to whether one symbol had to
    be fixed for that (the first RETRY_COMMITS commits are searched). None
    when none of those words is spelled by the keys (the user moved on to
    something else, and the abandon says nothing about the ranking), or for
    fewer than MIN_RETRY_SYMBOLS symbols."""
    times = [c["ts"] for c in commits]
    out = []
    for a in abandons:
        i = bisect.bisect_right(times, a["ts"])
        after = []
        while i < len(commits) and commits[i]["ts"] - a["ts"] <= RETRY_MS and len(after) < RETRY_COMMITS:
            after.append(commits[i])
            i += 1
        symbols = char_ngram.toneless(a["symbols"])
        found = None
        if after and len(symbols) >= MIN_RETRY_SYMBOLS:
            found = retry_target(symbols, [c["word"] for c in after])
        if found is None:
            out.append((a, None))
            continue
        text, n, keys = found
        out.append((a, dict(after[n], word=text, keys_meant=keys, typo=keys != symbols)))
    return out


def abandon_report(pairs, commits):
    print("## 放棄的輸入\n")
    if not pairs:
        print("沒有。\n")
        return
    how = collections.Counter(HOW.get(a.get("how"), "其他") for a, _ in pairs)
    print(f"共 {len(pairs)} 次（" + "、".join(f"{h} {n}" for h, n in how.most_common()) + "）。")
    retried = [(a, c) for a, c in pairs if c is not None]
    typos = sum(c["typo"] for _, c in retried)
    print(
        f"其中 {len(retried)} 次在一分鐘內送出的字裡，找得到放棄的注音拼得出的詞"
        f"（{typos} 次要先改掉一個打錯或多按的符號），算進放棄率；"
        f"其餘 {len(pairs) - len(retried)} 次之後改打別的或沒再打，不算。\n"
    )
    given_up = collections.Counter(attempt_style(a["symbols"], c) for a, c in retried)
    done = collections.Counter(style(c) for c in commits)
    print("| 打法 | 送出 | 放棄 | 放棄率 |")
    print("| --- | --- | --- | --- |")
    for name in ("首碼", "混打", "全打"):
        n = given_up[name]
        print(f"| {name} | {done[name]} | {n} | {pct(n, done[name] + n)} |")
    if given_up[None]:
        print(f"| 無法判斷（英文等） | – | {given_up[None]} | – |")
    print()
    print(f"最近 {min(len(pairs), SHOWN_ABANDONS)} 次：\n")
    print("| 放棄的注音 | 當時第一頁 | 要打的詞 | 打法 | 方式 |")
    print("| --- | --- | --- | --- | --- |")
    for a, c in pairs[-SHOWN_ABANDONS:]:
        shown = "、".join(a["shown"]) or "–"
        print(
            f"| {a['symbols']} | {shown} | {retry_cell(c)} "
            f"| {attempt_style(a['symbols'], c) or '–'} | {HOW.get(a.get('how'), '其他')} |"
        )
    print()


def retry_cell(retry):
    if retry is None:
        return "–"
    return retry["word"] + ("（打錯一鍵）" if retry["typo"] else "")


def style(entry):
    """首碼 (one symbol per character), 全打 (every character ends in a tone),
    混打 (anything between), or None for an English term or symbols that do
    not split into one group per character."""
    if entry["word"].isascii():
        return None
    n = len(entry["word"])
    for groups, _ in eg.segmentations(list(entry.get("symbols") or ""), limit=4096):
        if len(groups) == n:
            return groups_style(groups)
    return None


def attempt_style(symbols, retry):
    """The way an abandoned word was typed. It may stop short of the word
    retyped after it, so the lowest-cost split with at most the retry's
    characters decides, the one with more characters among equals (a split
    costs more where a symbol could have joined a spelled-out syllable)."""
    if retry is not None and retry["word"].isascii():
        return None
    limit = len(retry["word"]) if retry is not None else len(symbols)
    splits = [s for s in eg.segmentations(list(symbols), limit=4096) if len(s[0]) <= limit]
    if not splits:
        return None
    groups, _ = min(splits, key=lambda s: (s[1], -len(s[0])))
    return groups_style(groups)


def groups_style(groups):
    if all(len(g) == 1 for g in groups):
        return "首碼"
    if all(eg.category(g[-1]) == 3 for g in groups):
        return "全打"
    return "混打"


def pct(part, whole):
    return f"{100 * part / whole:.1f}%" if whole else "–"


def keys_of(entry):
    return entry.get("keys") or []


def moved_highlight(keys):
    """Whether the highlight was moved or the page turned after the last
    symbol typed or deleted (either resets the highlight to the first)."""
    for key in reversed(keys):
        if key in MOVE_KEYS or key in PAGE_KEYS:
            return True
        if key == "⌫" or key in eg.DACHEN:
            return False
    return False


def redone(entries):
    """[(commit, the commit that replaced it)]: the next commit came within
    REDO_MS with the same Zhuyin but another word, so the first was a wrong
    pick taken back in the app (entries oldest first)."""
    return [
        (a, b) for a, b in zip(entries, entries[1:])
        if b["ts"] - a["ts"] <= REDO_MS and a.get("symbols") and a["symbols"] == b.get("symbols")
        and a["word"] != b["word"]
    ]


RECENT_ABANDON_MS = 10_000  # abandon within this window before a commit counts as friction


def summary(entries, wrong, abandons, taken_back):
    """Display rows {metric: value}, and a Counter of how words were picked.

    `wrong`: ids of the commits redone (see redone), over the whole log.
    `abandons`: all abandon events across the log (used to detect an abandon
        within RECENT_ABANDON_MS before each commit).
    `taken_back`: deletion events within the current window.
    """
    n = len(entries)
    ranks = [e.get("rank") or 0 for e in entries]
    styles = collections.Counter(style(e) for e in entries)
    chars = sum(len(e["word"]) for e in entries)
    symbols = sum(len(e.get("symbols") or "") for e in entries)
    keys = sum(len(keys_of(e)) for e in entries)
    backspaces = sum(keys_of(e).count("⌫") for e in entries)
    had_backspace = ["⌫" in keys_of(e) for e in entries]
    abandon_times = sorted(a["ts"] for a in abandons)
    had_recent_abandon = []
    for e in entries:
        idx = bisect.bisect_right(abandon_times, e["ts"])
        had_recent_abandon.append(idx > 0 and e["ts"] - abandon_times[idx - 1] <= RECENT_ABANDON_MS)
    one_shot = sum(
        r == 1 and id(e) not in wrong and not used_bs and not had_ab
        for e, r, used_bs, had_ab in zip(entries, ranks, had_backspace, had_recent_abandon)
    )
    ms = sorted(e["ms"] for e in entries if isinstance(e.get("ms"), (int, float)))
    # Logged since the daemon ranks with the text after the cursor: how many
    # Chinese characters of it there were (0: none), not the text. The
    # commits typed so, mid-sentence, and the first candidate's hits among
    # them, tell whether that text helps.
    logged = [e for e in entries if isinstance(e.get("after_chars"), int)]
    mid = [e.get("rank") or 0 for e in logged if e["after_chars"] > 0]
    picks = collections.Counter()
    for e in entries:
        k = keys_of(e)
        last = k[-1] if k else ""
        if last in PICK_KEYS:
            picks["Shift+數字"] += 1
        elif last == "⏎":
            picks["移動後 Enter" if moved_highlight(k) else "直接 Enter"] += 1
        else:
            picks["其他（標點或英文送出）"] += 1
    kept = [r for e, r in zip(entries, ranks) if id(e) not in wrong]
    rows = {
        "送出次數": n,
        "首選命中": pct(sum(r == 1 for r in ranks), n),
        # A redone commit is left out: the retyped word is the one that counts.
        "首選命中（扣掉誤送出）": pct(sum(r == 1 for r in kept), len(kept)),
        "一次到位命中（無選字/退格/剛放棄）": pct(one_shot, n),
        "組字途中按過退格": pct(sum(had_backspace), n),
        "送出前 10 秒內剛放棄": pct(sum(had_recent_abandon), n),
        "誤送出後重打": n - len(kept),
        "送出後刪掉（取消學習）": len(taken_back),
        "前三名": pct(sum(1 <= r <= 3 for r in ranks), n),
        "第一頁外": pct(sum(r > PAGE for r in ranks), n),
        "首碼": pct(styles["首碼"], n),
        "混打": pct(styles["混打"], n),
        "全打": pct(styles["全打"], n),
        "無法分段（英文等）": pct(styles[None], n),
        "注音鍵／字": f"{symbols / chars:.2f}" if chars else "–",
        "總按鍵／字": f"{keys / chars:.2f}" if chars else "–",
        "退格／送出": f"{backspaces / n:.2f}" if n else "–",
        "延遲中位數 ms": f"{statistics.median(ms):.0f}" if ms else "–",
        "延遲 p95 ms": f"{p95(ms):.0f}" if ms else "–",
        "游標後接著中文（句中插入）": pct(len(mid), len(logged)),
        "首選命中（句中插入）": pct(sum(r == 1 for r in mid), len(mid)),
    }
    return rows, picks


def p95(values):
    if len(values) < 2:
        return values[0]
    return statistics.quantiles(values, n=20, method="inclusive")[-1]


def table(now, before):
    rows = ["| 指標 | 這段期間 | 前一段 |", "| --- | --- | --- |"]
    for key in now:
        rows.append(f"| {key} | {now[key]} | {before[key]} |")
    return "\n".join(rows)


def replay_report(commits, pairs, shown):
    """Ranks logged words again (see the module docstring); prints a section."""
    commits = [
        c for c in commits
        if isinstance(c.get("context"), str) and c.get("symbols") and isinstance(c.get("rank"), int)
    ]
    pairs = [(a, c) for a, c in pairs if c and isinstance(a.get("context"), str)]
    print("## 重播：用目前的排序重跑\n")
    if not commits and not pairs:
        print("沒有記下前文的紀錄可以重播。\n")
        return
    engine = eg.Engine(eg.load_personal(messages=None), use_lm=True)

    def rank_now(entry, word):
        engine.set_context(entry["context"])
        engine.prev = entry.get("prev")  # after set_context, which may clear it
        ranked, _ = engine.rank(list(entry["symbols"]))
        return ranked.index(word) + 1 if word in ranked else None

    then, now_ = [], []
    changed = []
    for c in commits:
        r = rank_now(c, c["word"])
        then.append(c["rank"])
        now_.append(r)
        if r != c["rank"]:
            changed.append((c, r))
    n = len(commits)
    if n:
        print(f"{n} 次送出（記錄時 → 現在）：\n")
        print("| 指標 | 記錄時 | 現在 |")
        print("| --- | --- | --- |")
        for label, test in (
            ("首選命中", lambda r: r == 1),
            ("第一頁", lambda r: r is not None and r <= PAGE),
            ("不在候選", lambda r: r is None),
        ):
            print(f"| {label} | {pct(sum(map(test, then)), n)} | {pct(sum(map(test, now_)), n)} |")
        print()
        worse = [(c, r) for c, r in changed if r is None or r > c["rank"]]
        better = [(c, r) for c, r in changed if r is not None and r < c["rank"]]
        for title, rows in (("變差", worse), ("變好", better)):
            print(f"{title} {len(rows)} 次" + ("：\n" if rows else "。\n"))
            if rows:
                print("| 詞 | 注音 | 記錄時 | 現在 |")
                print("| --- | --- | --- | --- |")
                for c, r in rows[:shown]:
                    print(f"| {c['word']} | {c['symbols']} | {c['rank']} | {r or '不在'} |")
                print()
    if pairs:
        # Typed right, the keys as logged (tones and all); with one symbol
        # fixed, the fixed keys, without tones.
        for title, group in (
            ("沒打錯", [(a, c) for a, c in pairs if not c["typo"]]),
            ("改掉一個打錯的符號後", [(a, c) for a, c in pairs if c["typo"]]),
        ):
            if not group:
                continue
            then_hits = sum(c["word"] in (a.get("shown") or [])[:PAGE] for a, c in group)
            now_, later = collections.Counter(), []
            for a, c in group:
                keys = c["keys_meant"] if c["typo"] else a["symbols"]
                r = rank_now(dict(a, symbols=keys), c["word"])
                if r is not None and r > PAGE:
                    later.append(r)
                if r is None:
                    where = "不在候選"
                elif r <= PAGE:
                    where = "第一頁"
                else:
                    where = "後面幾頁"
                now_[where] += 1
            ranks = f"（第 {'、'.join(map(str, sorted(later)))} 名）" if later else ""
            print(
                f"放棄後一分鐘內打出的 {len(group)} 個詞（{title}），用放棄時的注音重排："
                f"當時在第一頁 {then_hits} 個；現在第一頁 {now_['第一頁']} 個、"
                f"後面幾頁 {now_['後面幾頁']} 個{ranks}、完全不在候選 {now_['不在候選']} 個。\n"
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--days", type=int, default=1, help="window length in days (default 1)")
    ap.add_argument("--now", action="store_true", help="end the window now, not at midnight")
    ap.add_argument("--log", default=LOG, help=f"the log (default: {LOG})")
    ap.add_argument("--worst", type=int, default=15, help="worst-ranked commits to list")
    ap.add_argument("--replay", action="store_true", help="rank the logged words again with the engine as it is now")
    args = ap.parse_args()
    if args.days <= 0:
        ap.error("--days must be positive")
    if args.worst < 0:
        ap.error("--worst must not be negative")

    if args.now:
        end = time.time() * 1000
        start = end - args.days * 86400 * 1000
        earlier = start - args.days * 86400 * 1000
    else:  # local midnights, so a day across a DST change stays a whole day
        y, m, d = time.localtime()[:3]

        def midnight(days_back):
            return time.mktime((y, m, d - days_back, 0, 0, 0, 0, 0, -1)) * 1000

        end, start, earlier = midnight(0), midnight(args.days), midnight(2 * args.days)
    entries, abandons, taken_back = load(log_files(args.log, earlier))
    now = [e for e in entries if start <= e["ts"] < end]
    before = [e for e in entries if earlier <= e["ts"] < start]
    gave_up = [a for a in abandons if start <= a["ts"] < end]

    def day(ms):
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(ms / 1000))

    print(f"# 打字紀錄報告（{day(start)} → {day(end)}）\n")
    print(f"讀了 {len(entries)} 筆送出紀錄；這段期間 {len(now)} 筆，前一段 {len(before)} 筆。\n")
    if not now:
        print("這段期間沒有送出紀錄。\n")
        abandon_report(retries(gave_up, entries), now)
        return
    # Paired over the whole log, so a pair across a window's edge counts in
    # the window of its wrong commit.
    all_redos = redone(entries)
    wrong = {id(a) for a, _ in all_redos}
    deleted = [t for t in taken_back if start <= t["ts"] < end]
    deleted_before = [t for t in taken_back if earlier <= t["ts"] < start]
    (rows_now, picks), (rows_before, _) = (
        summary(now, wrong, abandons, deleted),
        summary(before, wrong, abandons, deleted_before),
    )
    print(table(rows_now, rows_before) + "\n")

    print("## 選字方式\n")
    for how, count in picks.most_common():
        print(f"- {how}：{count}（{pct(count, len(now))}）")
    print()

    in_now = {id(e) for e in now}
    redos = [(a, b) for a, b in all_redos if id(a) in in_now]
    print("## 誤送出後重打\n")
    if redos:
        print(f"{REDO_MS // 1000} 秒內用同一串注音改送出別的詞，前一次當作選錯（不算進「扣掉誤送出」的首選命中）：\n")
        print("| 注音 | 先送出 | 名次 | 改送出 | 名次 | 間隔 |")
        print("| --- | --- | --- | --- | --- | --- |")
        for a, b in redos:
            gap = round((b["ts"] - a["ts"]) / 1000)
            print(
                f"| {a['symbols']} | {a['word']} | {a.get('rank') or '–'} "
                f"| {b['word']} | {b.get('rank') or '–'} | {gap} 秒 |"
            )
    else:
        print("沒有。")
    print()
    print("## 送出後刪掉、接著又打字（已取消學習）\n")
    if deleted:
        words = collections.Counter(w for t in deleted for w in t["words"])
        listed = "、".join(w + (f" ×{n}" if n > 1 else "") for w, n in words.most_common())
        print(f"{len(deleted)} 次，共 {sum(words.values())} 個詞：{listed}\n")
    else:
        print("沒有。\n")
    abandon_report(retries(gave_up, entries), now)
    if args.replay:
        replay_report(now, retries(gave_up, entries), args.worst)

    misses = [e for e in now if (e.get("rank") or 0) > 1]
    worst = sorted(misses, key=lambda e: -e["rank"])[: args.worst]
    print(f"## 排名最差的 {len(worst)} 次送出\n")
    if not misses:
        print("沒有：每個詞都排第一。")
    elif worst:
        print("| 詞 | 注音 | 名次 | 候選數 | 方式 |")
        print("| --- | --- | --- | --- | --- |")
    for e in worst:
        print(
            f"| {e['word']} | {e.get('symbols') or ''} | {e['rank']} "
            f"| {e.get('candidates', '')} | {style(e) or '–'} |"
        )
    print()

    missed = collections.Counter(e["word"] for e in misses)
    repeated = [(w, c) for w, c in missed.most_common() if c >= 2]
    print("## 重複沒排第一的詞\n")
    if repeated:
        for word, count in repeated[:20]:
            print(f"- {word}：{count} 次")
    else:
        print("沒有。")


if __name__ == "__main__":
    main()
