#!/usr/bin/env python3
"""Build optional domain packs (zhiyin/engine/packs.py) from word lists.

Each list, tools/pack_sources/<id>.txt, becomes packs/<id>/{pack.json,
lexicon.txt, counts.occ}. A list starts with "key: value" lines (name,
description, version, count: the count of words that give none), then after
an empty line has one word a line, "#" starting a comment:

  猗窩座 30                      word, count (optional)
  善胃得 | ㄕㄢˋ ㄨㄟˋ ㄉㄜˊ       its reading, where it cannot be told; a word
                                 read two ways has two lines

Words are annotated by the engine's lexicon: by the words of it they are made
of, in each of their readings (銀行 in 銀行員), else character by character.
A character used in more than one reading, in no known word, stops the build
until the list gives the word's reading (the check for 破音字). So does a word
with a simplified character, a syllable no character is read as, a reading of
the wrong length, or a word listed twice. Words typed like a common word
(爽世, 雙手) are reported: with the pack on, they get in its way.

The same lists and lexicon give the same files, byte for byte; --check
compares instead of writing. It reads the public lexicons alone, and refuses
lists from or packs into data/personal/.

Usage: .venv/bin/python tools/build_packs.py [--check] [--out DIR] [LIST ...]
"""

import argparse
import collections
import itertools
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "zhiyin"))
import collision_stats as cs  # noqa: E402
from char_ngram import toneless  # noqa: E402
from engine import packs, tuning  # noqa: E402
from engine.lexicon import Lexicon  # noqa: E402
from engine.personal import PersonalModel  # noqa: E402

SOURCES = os.path.join(ROOT, "tools", "pack_sources")
DEFAULT_COUNT = 20  # on phrase.occ's scale: a rare word
# A character read some other way in at least this share of the text it is in
# (by the lexicon's words) needs its reading given.
AMBIGUOUS_SHARE = 0.03
COMMON_COUNT = 500  # a homophone this common is reported
# Simplified characters that Big5 has too, so packs.is_pack_word lets them by
# (from OpenCC's STCharacters.txt, without those Taiwan writes in some word,
# such as 庄, 台 and 岩).
SIMPLIFIED_IN_BIG5 = frozenset("万与价优体党厂圣复宁异怀怜惊扰据机极构柜气洁洒涂炖痒确离种网胜触赶适茧蚕听坏")


class ListError(Exception):
    """What is wrong with a word list, every problem on a line of its own."""


class Entry(collections.namedtuple("Entry", "word count readings")):
    """A word of a list; `readings` is empty when the list gives none."""


def refuse_personal(path):
    """Stop if `path` is in data/personal/, whose words must not get into a pack."""
    folders = os.path.realpath(path).split(os.sep)
    if ("data", "personal") in zip(folders, folders[1:]):  # of any checkout
        raise ListError(f"{path} is in data/personal/, which packs must never be made from or written to")


def parse_list(path):
    """(the list's header as a dict, its Entries in order)."""
    header, entries, problems = {}, {}, []
    in_header = True
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            line = line.partition("#")[0].strip()
            if in_header:
                if line:
                    key, _, value = line.partition(":")
                    header[key.strip()] = value.strip()
                else:
                    in_header = not header  # it ends at the first empty line after it
                continue
            if not line:
                continue
            try:
                word, count, reading = parse_entry(line, int(header.get("count", DEFAULT_COUNT)))
            except ValueError as exc:
                problems.append(f"line {number}: {exc}")
                continue
            known = entries.get(word)
            if known and (reading is None or not known.readings or reading in known.readings):
                problems.append(f"line {number}: {word} is listed twice")
                continue
            readings = (known.readings if known else ()) + ((reading,) if reading else ())
            entries[word] = Entry(word, max(count, known.count if known else 0), readings)
    if not header.get("name"):
        problems.append("the header has no name")
    if problems:
        raise ListError("\n".join(problems))
    return header, list(entries.values())


def parse_entry(line, default_count):
    """(word, count, reading or None) of a list's line; ValueError if it is wrong."""
    left, bar, right = line.partition("|")
    fields = left.split()
    if not 1 <= len(fields) <= 2:
        raise ValueError(f"not 'word [count] [| reading]': {line}")
    word = fields[0]
    count = int(fields[1]) if len(fields) == 2 else default_count
    if count < 1:
        raise ValueError(f"{word}: the count must be at least 1")
    if not packs.is_pack_word(word) or not all(map(cs.is_cjk, word)):
        raise ValueError(f"{word} is not two or more Traditional Chinese characters")
    simplified = SIMPLIFIED_IN_BIG5.intersection(word)
    if simplified:
        raise ValueError(f"{word}: {'、'.join(sorted(simplified))} is simplified")
    if not bar:
        return word, count, None
    reading = tuple(cs.normalize_syllable(token) for token in right.split())
    if None in reading or len(reading) != len(word):
        raise ValueError(f"{word}: '{right.strip()}' is not {len(word)} Zhuyin syllables")
    return word, count, reading


class Annotator:
    """Reads words by the lexicon."""

    def __init__(self, lexicon):
        self.lexicon = lexicon
        self.syllables = {syl for char, rs in lexicon.readings.items() if len(char) == 1 for (syl,) in rs}
        # Toneless keys -> the common words typed so.
        self.common = collections.defaultdict(list)
        for word, count in lexicon.occ.items():
            if count >= COMMON_COUNT and len(word) > 1:
                for reading in lexicon.readings.get(word, ()):
                    self.common["".join(map(toneless, reading))].append(word)

    def readings(self, word):
        """The word's readings; ValueError when they cannot be told."""
        options = [
            self.lexicon.readings[piece] if len(piece) > 1 else [(self._character(piece, word),)]
            for piece in self.lexicon.cut(word)
        ]
        combinations = itertools.islice(itertools.product(*options), tuning.PHRASE_READINGS)
        return tuple(tuple(syl for piece in combination for syl in piece) for combination in combinations)

    def _character(self, char, word):
        readings = [syl for (syl,) in self.lexicon.readings.get(char, ())]
        if not readings:
            raise ValueError(f"{word}: the lexicon has no reading of {char}; give the word's")
        use = self.lexicon.reading_use.get(char, {})
        total = sum(use.values())
        likely = [syl for syl in readings if not total or use.get(syl, 0) >= AMBIGUOUS_SHARE * total]
        if len(likely) != 1:
            raise ValueError(f"{word}: {char} may be read {'、'.join(likely or readings)}; give the word's reading")
        return likely[0]

    def homophones(self, word, reading):
        """The common words that toneless keys for `word` spell too."""
        return [w for w in self.common.get("".join(map(toneless, reading)), ()) if w != word]


def annotate(entries, annotator):
    """({word: readings}, notes on common homophones); ListError if a reading
    cannot be told or holds a syllable that is none."""
    readings, problems, notes = {}, [], []
    for entry in entries:
        try:
            readings[entry.word] = entry.readings or annotator.readings(entry.word)
        except ValueError as exc:
            problems.append(str(exc))
            continue
        for reading in readings[entry.word]:
            unknown = [syl for syl in reading if syl not in annotator.syllables]
            if unknown:
                problems.append(f"{entry.word}: no character is read {'、'.join(unknown)}")
            common = annotator.homophones(entry.word, reading)
            note = f"{entry.word} is typed like {'、'.join(common)}"
            if common and note not in notes:
                notes.append(note)
    if problems:
        raise ListError("\n".join(problems))
    return readings, notes


def build(source, out, annotator):
    """Write the pack of the list `source` in the folder `out`/<id>; returns
    (the Pack, notes)."""
    header, entries = parse_list(source)
    readings, notes = annotate(entries, annotator)
    ident = os.path.splitext(os.path.basename(source))[0]
    if not packs.PACK_ID.fullmatch(ident):
        raise ListError(f"the file's name, {ident}, is no pack id: lowercase letters, digits, - and _")
    folder = os.path.join(out, ident)
    os.makedirs(folder, exist_ok=True)
    pack = packs.Pack(
        ident, header["name"], header.get("description", ""), header.get("version", "1"),
        len(entries), folder, builtin=True,
    )
    packs.write_meta(folder, pack)
    with open(os.path.join(folder, packs.WORDS), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{word} {' '.join(reading)}\n" for word, rs in readings.items() for reading in rs)
    with open(os.path.join(folder, packs.COUNTS), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{entry.word} {entry.count}\n" for entry in entries)
    return pack, notes


def differing_files(folder, other):
    """The pack files that are not the same in both folders."""
    def content(path):
        try:
            with open(path, "rb") as f:
                return f.read()
        except FileNotFoundError:
            return None
    return [name for name in packs.PACK_FILES
            if content(os.path.join(folder, name)) != content(os.path.join(other, name))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("lists", nargs="*", metavar="LIST", help=f"word lists (default: every one in {SOURCES})")
    ap.add_argument("--out", default=packs.BUILTIN_PACKS, metavar="DIR", help="where the packs go (default: %(default)s)")
    ap.add_argument("--check", action="store_true", help="write nothing; fail if the packs in DIR are not what the lists give")
    args = ap.parse_args()
    lists = args.lists or sorted(
        os.path.join(SOURCES, name) for name in os.listdir(SOURCES) if name.endswith(".txt")
    )
    annotator = Annotator(Lexicon(PersonalModel(os.devnull + ".none")))  # no such file: no personal counts
    failed = False
    with tempfile.TemporaryDirectory() as scratch:
        for source in lists:
            try:
                refuse_personal(source)
                refuse_personal(args.out)
                pack, notes = build(source, scratch if args.check else args.out, annotator)
            except (ListError, OSError) as exc:
                print(f"{source}:\n{exc}", file=sys.stderr)
                failed = True
                continue
            for note in notes:
                print(f"{pack.id}: {note}")
            stale = differing_files(pack.folder, os.path.join(args.out, pack.id)) if args.check else []
            failed = failed or bool(stale)
            state = f"differs from {args.out}: {', '.join(stale)}" if stale else f"{pack.count} words"
            print(f"{pack.id}（{pack.name}）: {state}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
