"""What the user says about words: which to add, which never to offer, and
which of the learned ones to forget.

UserWords is that record. It lives in the counts file (personal.py), so it is
shared between the user's machines the same way: each machine writes only its
own, and what counts is the newest thing said about a word on any of them.

`answer` is the protocol of the daemon and of ime/settings.py words: it looks
the readings up, changes the personal model and tells the engine."""

import functools
import hashlib
import itertools
import re
import time
from typing import NamedTuple

import collision_stats as cs
from char_ngram import toneless

from . import tuning
from .packs import PackWords
from .zhuyin import DACHEN

OPS = ("list_user_words", "add_custom_word", "remove_custom_word", "block_word", "unblock_word", "forget_word")
LONGEST_SYLLABLE = 4  # symbols, with the tone: ㄓㄨㄤˋ
_FIRST_TONE_AFTER_TONE = re.compile(f"(?<=[{cs.TONE_MARKS}{cs.TONE1}]){cs.TONE1}")  # a space typed to separate
CUSTOM, BLOCKED, LEARNED = "custom", "blocked", "learned"  # the kinds of drop_key


class UserWordError(Exception):
    """A request refused. `reason` is for programs: "word" (no word that can
    be added), "reading" (the Zhuyin does not fit it) or "unknown_reading"
    (none was given and a character's is not known)."""

    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


def drop_key(kind, word):
    """What a dropped word is remembered by: a hash, so that the file does not
    keep the very word the user wanted gone. What was learned is dropped
    in every letter case, as English terms are counted by their lowercase."""
    text = word.lower() if kind == LEARNED else word
    return hashlib.sha256(f"{kind}:{text}".encode()).hexdigest()[:16]


class CustomWord(NamedTuple):
    readings: tuple  # each a tuple of syllables
    at: int  # when it was added


class UserWords:
    """custom: {word: CustomWord}
    blocked: {word: when it was blocked}
    dropped: {drop_key: when it was removed, unblocked or forgotten}

    Times are milliseconds since 1970; a word is in `custom` or `blocked` only
    while no newer drop of it is known (settle)."""

    def __init__(self):
        self.custom = {}
        self.blocked = {}
        self.dropped = {}

    @classmethod
    def from_json(cls, data):
        words = cls()
        for word, entry in data.get("custom_words", {}).items():
            words.custom[word] = CustomWord(tuple(tuple(r.split()) for r in entry["readings"]), entry["at"])
        words.blocked.update(data.get("blocked_words", {}))
        words.dropped.update(data.get("dropped_words", {}))
        return words

    def to_json(self):
        """Its keys of the counts file: only those with something in them, so
        the file of a user who never uses this stays as it was."""
        data = {
            "custom_words": {
                word: {"readings": [" ".join(r) for r in entry.readings], "at": entry.at}
                for word, entry in self.custom.items()
            },
            "blocked_words": dict(self.blocked),
            "dropped_words": dict(self.dropped),
        }
        return {key: value for key, value in data.items() if value}

    def merge(self, other):
        """Take what `other` knows that is newer."""
        for word, entry in other.custom.items():
            if word not in self.custom or self.custom[word].at < entry.at:
                self.custom[word] = entry
        for word, at in other.blocked.items():
            self.blocked[word] = max(at, self.blocked.get(word, 0))
        for key, at in other.dropped.items():
            self.dropped[key] = max(at, self.dropped.get(key, 0))
        self.settle()

    def settle(self):
        """Take out the words dropped after they were added or blocked."""
        for word, entry in list(self.custom.items()):
            if self.dropped.get(drop_key(CUSTOM, word), 0) >= entry.at:
                del self.custom[word]
        for word, at in list(self.blocked.items()):
            if self.dropped.get(drop_key(BLOCKED, word), 0) >= at:
                del self.blocked[word]

    def drop(self, kind, word, at):
        self.dropped[drop_key(kind, word)] = at
        self.settle()

    def next_time(self):
        """Now, but later than anything recorded: another machine's clock may
        be ahead, and the user's latest word must win."""
        known = [entry.at for entry in self.custom.values()] + [*self.blocked.values(), *self.dropped.values()]
        return max([int(time.time() * 1000), *(at + 1 for at in known)])


def with_custom_words(pack_words, custom):
    """The packs' words and the user's together, for Lexicon.use_packs."""
    readings, occ = dict(pack_words.readings), dict(pack_words.occ)
    for word, entry in custom.items():
        others = readings.get(word, [])
        readings[word] = [*entry.readings, *(r for r in others if r not in entry.readings)]
        occ[word] = max(occ.get(word, 0), tuning.CUSTOM_COUNT)
    return PackWords(readings, occ)


# ---------------------------------------------------------------- readings

def guess_readings(lexicon, word):
    """The readings of a word added without any: the lexicon's if it has the
    word, else those of the words it is made of, the commonest first."""
    if word in lexicon.readings:
        return tuple(lexicon.readings[word])
    choices = []
    for piece in lexicon.segment(word):
        if piece not in lexicon.readings:
            raise UserWordError("unknown_reading", f"the reading of {piece} is not known; give the word's Zhuyin")
        readings = lexicon.readings_by_use(piece)
        if len(piece) == 1:
            readings = [r for r in readings if lexicon.reading_in_use(piece, r[0])] or readings
        choices.append(readings)
    combinations = itertools.islice(itertools.product(*choices), tuning.CUSTOM_READINGS)
    return tuple(tuple(syl for reading in combination for syl in reading) for combination in combinations)


def parse_reading(lexicon, word, text):
    """The reading of `word` written in `text`: Zhuyin ("ㄓˉ ㄧㄣˉ") or the
    keys of the Dachen layout ("5 up "), with or without spaces between the
    syllables. A syllable without a tone gets the one its character has
    when read so, else the first."""
    parts = _zhuyin_of(text).split()
    splits = [_best_cut(lexicon, word, "".join(parts))]
    if len(parts) == len(word) and all(_is_syllable(lexicon, part) for part in parts):
        splits.insert(0, parts)  # as written, unless another cut fits the characters better
    splits = [split for split in splits if split]
    if not splits:
        raise UserWordError("reading", f"{text!r} is not the Zhuyin of the {len(word)} characters of {word}")
    best = max(splits, key=lambda split: sum(_is_read_so(lexicon, char, syl) for char, syl in zip(word, split)))
    return tuple(_with_tone(lexicon, char, syl) for char, syl in zip(word, best))


def _zhuyin_of(text):
    """`text` in Zhuyin symbols, from Zhuyin or from Dachen keys."""
    text = text.strip().replace("一", "ㄧ")  # the character for the symbol: they look the same
    if not any(char in cs.ZHUYIN for char in text):
        text = "".join(DACHEN.get(key, key) for key in text.lower())
    return _FIRST_TONE_AFTER_TONE.sub(" ", text)


def _is_syllable(lexicon, part):
    """Whether `part` is a syllable, its tone optional."""
    body = toneless(part)
    return body in lexicon.syllables and part in (body, *(body + tone for tone in cs.TONE_MARKS + cs.TONE1))


def _is_read_so(lexicon, char, syllable):
    """Whether `char` has the reading `syllable`, or if that is toneless one like it."""
    return any(syllable in (reading, toneless(reading)) for (reading,) in lexicon.readings.get(char, ()))


def _best_cut(lexicon, word, symbols):
    """`symbols` cut into a syllable per character of `word`, as many as
    possible the way it is read and of equals the longest first; None if
    they cannot be cut so."""

    @functools.cache  # or a long text that can be cut many ways would take forever
    def cut(start, index):
        """(how many characters are read so, the syllables) from symbols[start] and word[index] on."""
        if index == len(word):
            return (0, ()) if start == len(symbols) else None
        best = None
        for end in range(min(len(symbols), start + LONGEST_SYLLABLE), start, -1):
            syllable = symbols[start:end]
            rest = cut(end, index + 1) if _is_syllable(lexicon, syllable) else None
            if rest is None:
                continue
            fits = rest[0] + _is_read_so(lexicon, word[index], syllable)
            if best is None or fits > best[0]:
                best = fits, (syllable, *rest[1])
        return best

    best = cut(0, 0)
    return best and best[1]


def _with_tone(lexicon, char, syllable):
    if syllable != toneless(syllable):
        return syllable
    first_tone = syllable + cs.TONE1
    known = [r for (r,) in lexicon.readings_by_use(char)] if char in lexicon.readings else []
    same = [r for r in known if toneless(r) == syllable]
    return first_tone if first_tone in same or not same else same[0]


# ---------------------------------------------------------------- the protocol

def answer(engine, request):
    """The reply to one of OPS, as described in ime/server.py."""
    changed = False
    if request["op"] != "list_user_words":
        word = _text(request, "word")
        try:
            changed = _change(engine, request["op"], word, _text(request, "reading"))
        except UserWordError as exc:
            return {"ok": False, "error": str(exc), "reason": exc.reason}
    query, limit = _text(request, "query").lower(), request.get("limit")
    words = engine.personal.words
    learned = [entry for entry in engine.personal.learned_words() if query in entry["word"].lower()]
    return {
        "ok": True, "changed": changed,
        "custom": [
            {"word": word, "readings": [" ".join(r) for r in entry.readings]}
            for word, entry in sorted(words.custom.items(), key=lambda item: -item[1].at)
            if query in word.lower()
        ],
        "blocked": [
            word for word, _ in sorted(words.blocked.items(), key=lambda item: -item[1]) if query in word.lower()
        ],
        "learned": learned[:limit] if isinstance(limit, int) and limit >= 0 else learned,
        "learned_total": len(learned),
    }


def _text(request, key):
    value = request.get(key)
    return value.strip() if isinstance(value, str) else ""


def _change(engine, op, word, reading):
    """Do one of OPS; returns whether it changed anything."""
    personal, words = engine.personal, engine.personal.words
    if not word or not word.isprintable():
        raise UserWordError("word", "bad word")
    if op == "add_custom_word":
        if not 2 <= len(word) <= tuning.CUSTOM_MAX_CHARS or not all(map(cs.is_cjk, word)):
            raise UserWordError("word", f"a word to add is 2 to {tuning.CUSTOM_MAX_CHARS} Chinese characters")
        added = words.custom.get(word)
        if reading:
            readings = (parse_reading(engine.lexicon, word, reading),)
        elif added:
            readings = added.readings
        else:
            readings = guess_readings(engine.lexicon, word)
        changed = word in words.blocked or added is None or added.readings != readings
        if changed:
            personal.add_custom(word, readings)
    elif op == "remove_custom_word":
        changed = word in words.custom
        if changed:
            personal.remove_custom(word)
            engine.counts_changed()  # now, so that the lexicon has it below only if it is not just the user's
            if word not in engine.lexicon.readings:
                personal.forget(word)  # or it would still be offered, as a phrase learned from its use
    elif op == "block_word":
        changed = word not in words.blocked
        if changed:
            personal.block(word)
    elif op == "unblock_word":
        changed = word in words.blocked
        if changed:
            personal.unblock(word)
    else:
        changed = personal.has_learned(word)
        if changed:
            personal.forget(word)
            engine.session.recent.forget(word)
    if changed:
        engine.counts_changed()
    return changed
