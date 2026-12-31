"""What the Python engine's lexicon answers, for lexicon_parity.rs to compare.

Usage: lexicon_trace.py EXPORTED TRACE

Writes the lexicon to EXPORTED with tools/export_lexicon.py, and to TRACE, as
JSON, what was asked and answered: with learned phrases, then with the shipped
packs and some made-up words too, then with the packs off and some phrases
forgotten. Floats are the hexadecimal digits of their bits. The data is
ZHIYIN_DATA's; every choice is seeded.
"""

import collections
import json
from pathlib import Path
import random
import struct
import sys
import types

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "zhiyin"), str(ROOT / "tools")]

from engine import packs  # noqa: E402
from engine.lexicon import Lexicon, is_traditional  # noqa: E402
import export_lexicon  # noqa: E402

PACKS = ("acg", "medical", "taiwan_local")
rng = random.Random(20270101)


def bits(number):
    return struct.pack(">d", number).hex()


def typed(reading):
    """Groups that may be typed for a reading, a few of them wrongly."""
    groups = []
    for syl in reading:
        kept = rng.choice((syl[0], syl[0], syl, syl[:-1], syl[:rng.randint(1, len(syl))],
                              syl[0] + "".join(c for c in syl[1:] if rng.random() < 0.5)))
        if rng.random() < 0.03:
            kept = syl[:-1] + rng.choice("ˊˇˋ˙ˉ")
        groups.append(kept)
    return tuple(groups)


def ask(lexicon, words):
    """The answers about `words` and what may be typed for them."""
    asked = {"matches": [], "readings": [], "compared": [], "texts": []}
    for word in words:
        asked["readings"].append([
            word, lexicon.readings_of(word), lexicon.readings_by_use(word) if word in lexicon.readings else [],
            bits(lexicon.occ.get(word, 0)), word in lexicon.readings, lexicon.is_offered(word),
            bits(lexicon.pack_bonus.get(word, 0)),
        ])
        for reading in lexicon.readings_of(word)[:2]:
            groups = typed(reading)
            matches = [[w, quality, bits(score)] for w, quality, score in lexicon.match(groups)]
            asked["matches"].append([groups, lexicon.has_pack_word_like(groups), matches])
            for other in {word, rng.choice(matches)[0] if matches else word}:
                asked["compared"].append([
                    groups, other, lexicon.spells(groups, other),
                    bits(lexicon.share_spelled(groups, other) if other in lexicon.readings else 0),
                    lexicon.reads_as(groups, other), lexicon.reads_as_toned(groups, other),
                ])
    for _ in range(len(words) // 2):
        text = "".join(rng.choices(words, k=rng.randint(1, 5)))
        cut_at = rng.randrange(len(text))
        text = rng.choice((text, text[cut_at:], text[:cut_at] + "ㄅ" + text[cut_at:]))
        asked["texts"].append([text, lexicon.segment(text), lexicon.cut(text), bits(lexicon.pack_bonus_in(text))])
    asked["max_word_symbols"] = lexicon.max_word_symbols()
    asked["phrases"] = list(lexicon._phrases)
    return asked


def main():
    exported, trace = sys.argv[1:]
    nobody = types.SimpleNamespace(uni=collections.Counter())
    lexicon = Lexicon(nobody)
    export_lexicon.export_lexicon(lexicon, exported)
    known = list(lexicon.readings)
    common = [word for word in known if lexicon.occ.get(word, 0) > 50]
    whole = {
        "words": known,
        "syllables": sorted(lexicon.syllables),
        "syllable_subseqs": sorted(lexicon.syllable_subseqs),
        "joinable": sorted(lexicon.joinable),
        "in_use": [[char, syl, lexicon.reading_in_use(char, syl)]
                   for char in known if len(char) == 1 for (syl,) in lexicon.readings[char]],
        "leads": {symbol: [[char, bits(count)] for char, count in leads.items()]
                  for symbol, leads in lexicon.leads.items()},
    }

    # Personal counts of words and of phrases made of them, sorted: Rust's have no order.
    uni = {word: rng.randint(1, 5) for word in rng.sample(common, 500)}
    for _ in range(800):
        uni["".join(rng.choices(common, k=rng.randint(2, 3)))] = rng.randint(1, 5)
    nobody.uni.update(dict(sorted(uni.items())))
    lexicon.index_learned_phrases()
    lexicon.counts_changed()
    phrases = list(lexicon._phrases)

    # The packs' words, and some more: words the lexicon has, read otherwise, in Traditional characters or not.
    simplified = [word for word in known if len(word) > 1 and not is_traditional(word)]
    made_up = {}
    for word in rng.sample(common, 100) + rng.sample(simplified, 100):
        reading = rng.choice(lexicon.readings[word])
        other = tuple(syl[:-1] + rng.choice("ˊˇˋ˙ˉ") for syl in reading)
        made_up[word] = [other, reading]
    shipped = packs.load_packs(PACKS)
    readings = {**shipped.readings, **made_up}
    occ = {**shipped.occ, **{word: rng.randint(1, 10**6) for word in made_up}}
    pack_words = packs.PackWords(dict(sorted(readings.items())), occ)

    sample = rng.sample(known, 1200) + rng.sample(common, 800) + rng.sample(phrases, 200)
    in_packs = rng.sample(sorted(shipped.readings), 300) + sorted(made_up)
    stages = [ask(lexicon, sample)]
    lexicon.use_packs(pack_words)
    stages.append(ask(lexicon, sample[::2] + in_packs))
    lexicon.use_packs(packs.PackWords({}, {}))
    forgotten = rng.sample(phrases, 100)
    for phrase in forgotten:
        del nobody.uni[phrase]
    lexicon.drop_forgotten_phrases()
    stages.append(ask(lexicon, sample[::3] + in_packs[::3] + forgotten))

    Path(trace).write_text(json.dumps({
        "whole": whole, "personal": uni, "packs": PACKS,
        "made_up": {word: [occ[word], rs] for word, rs in made_up.items()},
        "forgotten": forgotten, "stages": stages,
    }, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
