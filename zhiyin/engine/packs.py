"""Optional domain packs: words of one field (anime, medicine, places) that
would get in most people's way, so they are off until the user turns them on.

A pack is a folder named by its id, holding

  pack.json     {"id", "name", "description", "version", "count"}
  lexicon.txt   one "word syllable syllable ..." per line, as in
                data/corpora/domain/; a word read two ways has two lines
  counts.occ    one "word count" per line, on the scale of McBopomofo's phrase.occ

in BUILTIN_PACKS (ships with the app; tools/build_packs.py makes them) or in
USER_PACKS (the user's own, imported with ime/settings.py). Which ones are on
is "enabled_packs" in CONFIG, a list of ids. Lexicon.use_packs merges them.
"""

import collections
import json
import os
import re
import shutil
import sys

import collision_stats as cs

from .config import read_config, write_config
from .lexicon import is_traditional
from .paths import BUILTIN_PACKS, USER_PACKS

META, WORDS, COUNTS = "pack.json", "lexicon.txt", "counts.occ"
PACK_FILES = (META, WORDS, COUNTS)
PACK_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")  # also a safe folder name
# Characters outside Big5 (is_traditional) that Taiwanese writing keeps in
# Japanese names: 竈門禰豆子, 藍染惣右介, 鬼舞辻無慘, 狛治, 凪誠士郎, 紫咲詩音.
NAME_CHARACTERS = "竈惣辻狛凪瑠咲"
UNCOUNTED = 1  # the count of a word that counts.occ leaves out


class PackError(Exception):
    """A folder that is no usable pack, or a change to the packs refused."""


class Pack(collections.namedtuple("Pack", "id name description version count folder builtin")):
    """A pack's metadata, its folder, and whether it ships with the app."""


class PackWords(collections.namedtuple("PackWords", "readings occ")):
    """The words of some packs: {word: [reading]} and {word: count}."""


def is_pack_word(word):
    """Whether a pack may add `word`: two or more characters (the engine
    judges how characters are read by its own lexicon alone), Traditional
    but for NAME_CHARACTERS."""
    return len(word) > 1 and is_traditional(word.translate({ord(c): None for c in NAME_CHARACTERS}))


# ---------------------------------------------------------------- reading

def read_pack(folder, builtin=False):
    """The Pack in `folder`; PackError if its files or metadata are not a pack's."""
    for name in PACK_FILES:
        if not os.path.isfile(os.path.join(folder, name)):
            raise PackError(f"{folder} has no {name}")
    try:
        with open(os.path.join(folder, META), encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError) as exc:
        raise PackError(f"{os.path.join(folder, META)} cannot be read: {exc}") from exc
    if not isinstance(meta, dict):
        raise PackError(f"{os.path.join(folder, META)} is not a JSON object")
    ident, name = meta.get("id"), meta.get("name")
    if not isinstance(ident, str) or not PACK_ID.fullmatch(ident):
        raise PackError(f"{folder}: the id {ident!r} is not lowercase letters, digits, - and _")
    if not isinstance(name, str) or not name.strip():
        raise PackError(f"{folder}: pack.json has no name")
    count = meta.get("count")
    return Pack(
        ident, name, str(meta.get("description") or ""), str(meta.get("version") or ""),
        count if isinstance(count, int) else 0, folder, builtin,
    )


def find_packs():
    """{id: Pack} of every pack there is, the built-in ones first. The user's
    own replaces a built-in one of the same id. Folders that are no pack are
    reported on stderr and left out."""
    packs = {}
    for root, builtin in ((BUILTIN_PACKS, True), (USER_PACKS, False)):
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            folder = os.path.join(root, name)
            if name.startswith(".") or not os.path.isdir(folder):
                continue
            try:
                pack = read_pack(folder, builtin)
                if pack.id != name:
                    raise PackError(f"{folder}: the folder is not named by its id, {pack.id}")
            except PackError as exc:
                print(f"domain pack left out: {exc}", file=sys.stderr, flush=True)
                continue
            packs[pack.id] = pack
    return packs


def read_words(folder):
    """The PackWords in `folder`, without the words is_pack_word refuses."""
    try:
        readings = cs.load_readings(os.path.join(folder, WORDS), None)
        counts = cs.load_occ(os.path.join(folder, COUNTS))
    except (OSError, UnicodeDecodeError) as exc:
        raise PackError(f"{folder} cannot be read: {exc}") from exc
    # load_readings makes an entry, maybe empty, for each word it looks at.
    readings = {word: rs for word, rs in readings.items() if rs and is_pack_word(word)}
    return PackWords(readings, {word: max(UNCOUNTED, counts.get(word, 0)) for word in readings})


def load_packs(ids):
    """The PackWords of the packs `ids` together. One that is missing or
    damaged is reported on stderr and left out, so that it cannot keep the
    input method from starting."""
    readings, occ = {}, {}
    packs = find_packs() if ids else {}
    for ident in ids:
        if ident not in packs:
            print(f"domain pack {ident!r} is on but not installed", file=sys.stderr, flush=True)
            continue
        try:
            words = read_words(packs[ident].folder)
        except PackError as exc:
            print(f"domain pack left out: {exc}", file=sys.stderr, flush=True)
            continue
        for word, rs in words.readings.items():
            known = readings.setdefault(word, [])
            known += [r for r in rs if r not in known]
            occ[word] = max(occ.get(word, 0), words.occ[word])
    return PackWords(readings, occ)


# ---------------------------------------------------------------- which are on

def enabled_packs():
    """The ids of the packs turned on in CONFIG, [] by default."""
    ids = read_config().get("enabled_packs")
    return list(dict.fromkeys(i for i in ids if isinstance(i, str))) if isinstance(ids, list) else []


def enable_pack(ident):
    """Turn one more pack on in CONFIG; PackError if it does not exist."""
    if ident not in find_packs():
        raise PackError(f"no such domain pack: {ident}")
    write_config(enabled_packs=list(dict.fromkeys(enabled_packs() + [ident])))


def disable_pack(ident):
    """Turn one pack off in CONFIG, whether it is still installed or not."""
    write_config(enabled_packs=[i for i in enabled_packs() if i != ident])


def enable_packs(ids):
    """Turn on exactly the packs `ids` in CONFIG; PackError if one does not exist."""
    unknown = sorted(set(ids) - set(find_packs()))
    if unknown:
        raise PackError(f"no such domain pack: {', '.join(unknown)}")
    write_config(enabled_packs=list(dict.fromkeys(ids)))


# ---------------------------------------------------------------- the user's own

def import_pack(source):
    """Copy the pack in the folder `source` into USER_PACKS, replacing the
    user's earlier one of the same id. Its count becomes the number of words
    the engine takes. Returns the Pack; it is not turned on."""
    pack = read_pack(source)
    target = os.path.join(USER_PACKS, pack.id)
    if os.path.realpath(source) == os.path.realpath(target):
        raise PackError(f"{source} is already where it would be imported to")
    if os.path.isdir(os.path.join(BUILTIN_PACKS, pack.id)):
        raise PackError(f"{pack.id} is a built-in pack; give yours another id")
    count = len(read_words(source).readings)
    if not count:
        raise PackError(f"{source} holds no usable word (two or more Traditional characters and their readings)")
    # Written aside and moved into place, so no reader sees half a pack.
    staging = os.path.join(USER_PACKS, f".{pack.id}.new")
    shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging, mode=0o700)
    for name in (WORDS, COUNTS):
        shutil.copyfile(os.path.join(source, name), os.path.join(staging, name))
    write_meta(staging, pack._replace(count=count))
    _delete(target)
    os.replace(staging, target)
    return pack._replace(count=count, folder=target)


def write_meta(folder, pack):
    """Write `pack`'s pack.json in `folder`."""
    meta = {key: getattr(pack, key) for key in ("id", "name", "description", "version", "count")}
    with open(os.path.join(folder, META), "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")


def remove_pack(ident):
    """Turn a pack of the user's own off and delete it; a built-in one can
    only be turned off."""
    if not PACK_ID.fullmatch(ident) or not os.path.lexists(os.path.join(USER_PACKS, ident)):
        builtin = ident in find_packs()
        raise PackError(f"{ident} is a built-in pack: disable it instead" if builtin else f"no such domain pack: {ident}")
    disable_pack(ident)
    _delete(os.path.join(USER_PACKS, ident))


def _delete(folder):
    """Delete a pack's folder, if there; of a link, only the link."""
    if os.path.islink(folder):
        os.unlink(folder)
    elif os.path.exists(folder):
        shutil.rmtree(folder)
