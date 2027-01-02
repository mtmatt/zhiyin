"""Rescues mistyped input: words one wrong or missing key away, when the LM
finds them far likelier than anything the keys spell."""

from . import tuning
from .joining import join_by_frequency
from .zhuyin import INITIALS, KEY_OF, category, segmentations

_KEY_ROWS = ("1234567890-", "qwertyuiop", "asdfghjkl;", "zxcvbnm,./")
_SOUND_ALIKE = (
    ("ㄋ", "ㄌ"), ("ㄓ", "ㄗ"), ("ㄔ", "ㄘ"), ("ㄕ", "ㄙ"),
    ("ㄈ", "ㄏ"), ("ㄅ", "ㄈ"), ("ㄉ", "ㄗ"),
)


def _neighbors():
    """{initial: the initials it is easily mistaken for}: those one key away
    in the same row or column (the rows taken as a grid, not staggered), and
    those often confused in Taiwanese Mandarin."""
    place = {key: (r, c) for r, row in enumerate(_KEY_ROWS) for c, key in enumerate(row)}
    neighbors = {a: set() for a in INITIALS}
    for a in INITIALS:
        for b in INITIALS:
            (row_a, col_a), (row_b, col_b) = place[KEY_OF[a]], place[KEY_OF[b]]
            if abs(row_a - row_b) + abs(col_a - col_b) == 1:
                neighbors[a].add(b)
    for a, b in _SOUND_ALIKE:
        neighbors[a].add(b)
        neighbors[b].add(a)
    return {initial: sorted(others) for initial, others in neighbors.items()}


NEIGHBORS = _neighbors()


def rescue(engine, symbols, ranked, costs=None):
    """`ranked`, with the words one key away in front that beat its first by
    FUZZY_PENALTY nats of LM score. Nothing to rescue when the first is a
    common lexicon word (unless high-surprise in context under
    SURPRISE_TYPO_RESCUE), a fluent cost-0 multi-char sentence, one the user
    committed before, or a copied one."""
    first = ranked[0]
    lexicon = engine.lexicon
    if (
        len(symbols) > 24
        or engine.personal.uni.get(first, 0) > 0
        or first in engine.copied.active()
        or (first.isascii() and any(ch.isalpha() for ch in first))
    ):
        return ranked
    known = engine.scores.exact.get(first)
    first_cost = costs.get(first, 0) if costs is not None else 0
    if (
        first_cost == 0
        and len(first) >= 4
        and known is not None
        and (known / len(first)) > -4.2
    ):
        return ranked
    common_lex = first in lexicon.readings and lexicon.occ.get(first, 0) >= tuning.FUZZY_GATE_OCC
    high_surprise = (
        getattr(tuning, "SURPRISE_TYPO_RESCUE", False)
        and bool(engine.context.strip())
        and known is not None
        and len(first) >= 2
        and (known / len(first)) < getattr(tuning, "SURPRISE_FUZZY_THRESHOLD", -5.8)
    )
    if common_lex and not high_surprise:
        return ranked
    candidates = _words_near(engine, symbols, exclude=ranked[:4], allow_joins=high_surprise)
    if not candidates:
        return ranked
    words = [w for w, _ in candidates]
    logps = engine.scores.of(words if known is not None else words + [first])
    to_beat = logps[first] if known is None else known
    penalty = getattr(tuning, "FUZZY_SURPRISE_PENALTY", 5.5) if (common_lex or high_surprise) else tuning.FUZZY_PENALTY
    scores = {w: logps[w] + prior for w, prior in candidates}
    rescued = sorted((w for w in words if scores[w] - penalty > to_beat), key=lambda w: -scores[w])
    return rescued + [w for w in ranked if w not in rescued]


def _reading_prior(engine, word, variant_typed):
    """Log-probability reading prior (<= 0) of `word` read as `variant_typed`,
    or 0.0 when no typing model is attached."""
    fusion = getattr(engine, "fusion", None)
    if fusion is None:
        return 0.0
    al = fusion.typing.alignment(word, variant_typed)
    return al.prior if al is not None else 0.0


def _words_near(engine, symbols, exclude, allow_joins=False):
    """Up to FUZZY_MAX_CANDS (word, best_reading_prior) pairs (and short 2-word
    joins when `allow_joins` is True) of 2+ characters that some variant of the
    symbols types in order, the most used first."""
    lexicon, uni = engine.lexicon, engine.personal.uni
    valid = lexicon.syllable_subseqs
    counts = {}
    priors = {}
    can_join = allow_joins and len(symbols) <= 8
    for variant in _variants(symbols):
        variant_typed = "".join(variant)
        for groups, split_cost in segmentations(variant, limit=16, valid_groups=valid):
            if split_cost > 0 or len(groups) < 2:
                continue
            for word, quality, _ in lexicon.match(groups):
                if quality or word in exclude:
                    continue
                corpus, own = lexicon.occ.get(word, 0), uni.get(word, 0)
                if corpus >= tuning.FUZZY_MIN_OCC or own > 0:
                    counts[word] = max(counts.get(word, 0), corpus + own * tuning.FUZZY_PERSONAL_WEIGHT)
                    rp = _reading_prior(engine, word, variant_typed)
                    priors[word] = max(priors[word], rp) if word in priors else rp
            if can_join and len(groups) <= 4:
                added_j = 0
                for text, _, quality in join_by_frequency(lexicon, groups):
                    if quality or text in exclude or text in counts:
                        continue
                    counts[text] = max(counts.get(text, 0), tuning.FUZZY_MIN_OCC)
                    rp = _reading_prior(engine, text, variant_typed)
                    priors[text] = max(priors[text], rp) if text in priors else rp
                    added_j += 1
                    if added_j >= 2:
                        break
    top = sorted(counts, key=lambda w: -counts[w])[:tuning.FUZZY_MAX_CANDS]
    return [(w, priors[w]) for w in top]


def _variants(symbols):
    """The symbols with one initial mistaken for a neighbor, or with the first
    initial left out, when they start with none."""
    for i, symbol in enumerate(symbols):
        for other in NEIGHBORS.get(symbol, ()):
            yield symbols[:i] + [other] + symbols[i + 1:]
    if category(symbols[0]) in (1, 2):
        for initial in INITIALS:
            yield [initial] + symbols
