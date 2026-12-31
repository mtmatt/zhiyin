"""Writes the parity cases of the Rust v0.3 ranker: random rankings and what
zhiyin/engine/v03_ranker.py makes of them.

    python tools/export_v03_golden.py [cases] [seed] > rust/zhiyin-core/src/v03_ranker/golden.json

Needs data/models/v03. Doubles are written as strings (repr) and float32s as
their bits, so that the Rust test compares them exactly.
"""

import itertools
import json
import os
import random
import struct
import sys
from collections import Counter
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "zhiyin"))

from engine import tuning  # noqa: E402
from engine.ranking import Ranking  # noqa: E402
from engine.v03_ranker import DirichletSlipChannel, V03Ranker, infer_style_id_norm  # noqa: E402
from engine.zhuyin import DACHEN, segmentations  # noqa: E402

READINGS = {
    "時": ["ㄕˊ"], "間": ["ㄐㄧㄢˉ", "ㄐㄧㄢˋ"], "世": ["ㄕˋ"], "界": ["ㄐㄧㄝˋ"], "設": ["ㄕㄜˋ"],
    "計": ["ㄐㄧˋ"], "事": ["ㄕˋ"], "件": ["ㄐㄧㄢˋ"], "知": ["ㄓˉ"], "道": ["ㄉㄠˋ"], "音": ["ㄧㄣˉ"],
    "測": ["ㄘㄜˋ"], "試": ["ㄕˋ"], "這": ["ㄓㄜˋ", "ㄓㄟˋ"], "個": ["ㄍㄜ˙", "ㄍㄜˋ"], "行": ["ㄒㄧㄥˊ", "ㄏㄤˊ"],
    "時間": ["ㄕˊ ㄐㄧㄢˉ"], "世界": ["ㄕˋ ㄐㄧㄝˋ"], "設計": ["ㄕㄜˋ ㄐㄧˋ"], "事件": ["ㄕˋ ㄐㄧㄢˋ"],
    "知道": ["ㄓˉ ㄉㄠˋ"], "這個": ["ㄓㄜˋ ㄍㄜ˙"], "測試": ["ㄘㄜˋ ㄕˋ"], "知音": ["ㄓˉ ㄧㄣˉ"], "世間": ["ㄕˋ ㄐㄧㄢˉ"],
}
READINGS = {word: [tuple(r.split()) for r in rs] for word, rs in READINGS.items()}
TONES = str.maketrans("", "", "ˊˇˋ˙ˉ")


class Lexicon:
    readings = READINGS
    occ = {}
    syllables = {syl.translate(TONES) for rs in READINGS.values() for r in rs for syl in r}

    def cut(self, text):
        """Greedy, longest word first."""
        pieces = []
        while text:
            size = next((n for n in (2, 1) if text[:n] in READINGS), 1)
            pieces.append(text[:size])
            text = text[size:]
        return tuple(pieces)


class Shares(dict):
    def share(self, word):
        return self.get(word, 0.0)


def bits(values):
    return [struct.unpack("<I", struct.pack("<f", float(v)))[0] for v in values]


def text_values(mapping):
    return {key: repr(float(value)) for key, value in mapping.items()}


def ranking_case(rng, ranker, lexicon):
    words = list(READINGS)
    phrases = ["".join(rng.sample(words, rng.randint(2, 3))) for _ in range(6)]
    pool = words + phrases + ["iPhone", "用iPhone", "未知", "知音測試"]
    cands = rng.sample(pool, rng.randint(2, 12))
    if rng.random() < 0.5:  # two words that differ in one character
        cands = list(dict.fromkeys(rng.sample(["世界", "世間", "時間", "事件", "設計"], 3) + cands))

    def some(share, value):
        return {w: value() for w in cands if rng.random() < share}

    symbols = list(rng.choice(["ㄕㄐ", "ㄕˊㄐㄧㄢˉ", "ㄓㄉ", "ㄓㄉㄠ", "ㄓㄜㄍ", "ㄕㄜㄐㄧ", "ㄘㄜㄕㄐ", "ㄓ", "ㄓㄜ", "ㄕㄐㄕㄐㄧㄝ"]))
    spelled = {"ㄕㄐ": "時間", "ㄓㄉ": "知道", "ㄓㄜㄍ": "這個", "ㄕㄜㄐㄧ": "設計"}.get("".join(symbols))
    if spelled and spelled not in cands:
        cands.append(spelled)
    uni, bi = Counter(), Counter()
    prev = rng.choice(["", "知道", "這個", "時間"])
    if rng.random() < 0.8:
        for word in rng.sample(words + cands, 12):
            uni[word] += rng.choice([1, 2, 5, 37])
        for _ in range(12):
            bi[(rng.choice([prev or "知", *words]), rng.choice(words + cands))] += rng.choice([1, 2, 9])
        for phrase in cands:  # what the user typed inside the phrases
            for pair in itertools.pairwise(lexicon.cut(phrase)):
                if rng.random() < 0.4:
                    uni[pair[0]] += 2
                    bi[pair] += rng.choice([1, 2])
    after = rng.choice(["", "", "", "的時候再說", "吧"])
    right = after[:tuning.RIGHT_LM_CHARS]
    logps = {w: rng.uniform(-14, -0.5) for w in cands}
    unscored = set(some(0.1, bool))
    scores = SimpleNamespace(
        exact={w: lp for w, lp in logps.items() if w not in unscored},
        bounds={w: lp for w, lp in logps.items() if w in unscored},
        _commit={} if rng.random() < 0.3 else some(0.9, lambda: rng.uniform(-9, -0.1)),
        _right={(w, right): rng.uniform(-9, -0.1) for w in cands if right and rng.random() < 0.8},
    )
    ngram, right_ngram = some(1, lambda: rng.uniform(-25, -2)), some(1, lambda: rng.uniform(-9, -1))
    fusion = None if rng.random() < 0.3 else SimpleNamespace(
        logp=ngram.__getitem__, right_logp=lambda word, right: right_ngram[word]
    )
    screen = "".join(rng.sample(pool, 4)) if rng.random() < 0.6 else ""
    ranker.set_screen_text(screen)
    pieces = {w: lexicon.cut(w) for w in cands if w not in READINGS and rng.random() < 0.5}

    ranking = Ranking.__new__(Ranking)  # its real key() and _word_logp(), on made-up scores
    ranking.engine = SimpleNamespace(
        lexicon=lexicon, pieces=pieces, after=after, v03=ranker, weights=tuning.MIXTURE_WEIGHTS
    )
    ranking.personal = SimpleNamespace(uni=uni, bi=bi, total=sum(uni.values()))
    ranking.symbols, ranking.occ, ranking.scores, ranking.fusion = symbols, {}, scores, fusion
    ranking.costs = {w: rng.choice([0, 0, 0, 1]) for w in cands}
    ranking.prev, ranking._prev_count = prev, uni[prev] if prev else 0
    ranking.recent = Shares({w: rng.randint(1, 9) / 400 for w in words + cands if rng.random() < 0.4})
    ranking.on_screen = Shares({w: rng.randint(1, 9) / 53 for w in words + cands if rng.random() < 0.3})
    ranking._scored_set = set(cands)
    ranking._picked = some(0.2, lambda: rng.randint(1, 4))
    ranking._adjust = some(0.7, lambda: rng.uniform(-3, 3))
    ranking._keys_logps = some(0.9, lambda: rng.uniform(-12, -0.1))
    if spelled:  # near the threshold below which the slip channel has a say
        ranking._keys_logps[spelled] = rng.uniform(-5.5, -3.5)
    ranking._fit = some(0.9, rng.random)
    ranking._variants, ranking._single_override, ranking._commit_bonus = {}, {}, {}
    ranking._right = right if fusion else ""
    copy_scores = some(0.2, lambda: rng.choice([1.0, 1.35, 0.7, 0.9]))

    bonuses = [repr(ranker.personal_log_bonus(ranking, w)) for w in cands]
    features = ranker.build_features(ranking, cands, symbols, copy_scores=copy_scores)
    return {
        "symbols": "".join(symbols), "cands": cands, "prev": prev, "after": after, "screen_text": screen,
        "pieces": pieces, "costs": ranking.costs,
        "uni": uni, "bi": [[a, b, n] for (a, b), n in bi.items()], "picked": ranking._picked,
        "recent": text_values(ranking.recent), "on_screen": text_values(ranking.on_screen),
        "exact": text_values(scores.exact), "bounds": text_values(scores.bounds),
        "commit": text_values(scores._commit),
        "right_lm": text_values({w: lp for (w, _), lp in scores._right.items()}),
        "ngram": text_values(ngram) if fusion else None,
        "right_ngram": text_values(right_ngram) if fusion and right else None,
        "adjust": text_values(ranking._adjust), "keys_logps": text_values(ranking._keys_logps),
        "fit": text_values(ranking._fit), "copy_scores": text_values(copy_scores),
        "want_bonuses": bonuses,
        "want_features": [bits(row) for row in features],
        "want_scores": bits(ranker.score_matrix(features)),
        "want_ranked": ranker.rerank(ranking, cands, symbols, copy_scores=copy_scores),
    }


def span_case(rng, ranker):
    symbols = rng.choice(["ㄓㄧㄘㄕ", "ㄕㄐ", "ㄕˊㄐㄧㄢˉ", "ㄕㄐㄧ", "ㄓㄉㄠˋ", "ㄓㄜㄍㄜㄕㄐ", "ㄒ", "ㄏㄐ"])

    def text(count):
        return "".join(rng.choice([*READINGS, "，", "a", "未"]) for _ in range(count))

    screen, context = text(rng.choice([0, 20, 700])), text(rng.choice([0, 20, 300]))
    copied = rng.sample([*READINGS, "知音測試", "iPhone", "世界时"], 5)
    return span_result(ranker, symbols, screen, context, copied)


def window_case(ranker, outside):
    """Words at the very start of what is read of the screen and the context,
    or one character `outside` it."""
    return span_result(ranker, "ㄕㄐ", "時間".ljust(600 + outside, "，"), "世界".ljust(240 + outside, "，"), [])


def span_result(ranker, symbols, screen, context, copied):
    splits = segmentations(list(symbols))
    ranker.set_screen_text(screen)
    engine = SimpleNamespace(copied=SimpleNamespace(active=lambda: dict.fromkeys(copied)), context=context)
    matched = ranker.copy_matches(engine, splits)
    return {
        "symbols": symbols, "screen": screen, "context": context, "copied": copied,
        "want": [[span, repr(score)] for span, score in matched.items()],
    }


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 7)
    lexicon = Lexicon()
    ranker = V03Ranker(lexicon, os.path.join(ROOT, "data", "models", "v03"))
    fallback = DirichletSlipChannel()
    fallback.counts[0, :9] = range(9)
    fallback._recompute()
    keys = [*DACHEN.values(), "?"]
    slips = [("".join(rng.choices(keys, k=rng.randint(0, 6))), "".join(rng.choices(keys, k=rng.randint(0, 6))))
             for _ in range(2 * count)]
    styles = ["", "ㄕ", "ㄕㄐ", "ㄕㄜ", "ㄕㄜㄐㄧ", "ㄕㄜㄐ", "ㄕㄐㄧㄝ", "ㄓㄕㄜㄐ", "ㄕˊㄐ", "ㄣㄤ", "ㄕㄨㄐㄧ"]
    json.dump({
        "readings": READINGS,
        "syllables": sorted(lexicon.syllables),
        "channel_log_post": bits(fallback.log_post[0]) + bits(fallback.log_post[1]),
        "slips": [[a, b, repr(ranker.channel.channel_logp(list(a), list(b)))] for a, b in slips],
        "styles": [[s, repr(infer_style_id_norm(list(s), lexicon))] for s in styles],
        "spans": [window_case(ranker, 0), window_case(ranker, 1)] + [span_case(rng, ranker) for _ in range(count)],
        "rankings": [ranking_case(rng, ranker, lexicon) for _ in range(count)],
    }, sys.stdout, ensure_ascii=False, separators=(",", ":"))
    print()


if __name__ == "__main__":
    main()
