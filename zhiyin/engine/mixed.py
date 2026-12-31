"""Space-delimited Mixed Chinese-English (Code-Switching) Decoder.

Supports natural space-bounded English/alphanumeric/technical islands inside
a single Zhuyin composition (both toned and toneless, with or without Shift):

  - User types space around English islands (e.g. `我用 gpu 訓練`,
    `這段 code 有 bug`, `我用 PyTorch 訓練`, `買 iPhone 17`, `測 HbA1c 數值`,
    `跑 v0.4.0 的 llama.cpp`, `這份 figma 設計稿`).
  - Domain-agnostic recognition (no profession-specific whitelist required):
      1. Exact-case lock when user presses Shift+letter (`PyTorch`, `iPhone`,
         `HbA1c`, `M4`, `Q3`) or non-Zhuyin symbols (`_`, `@`, `:`).
      2. Universal structural patterns (`v0.4.0`, `m4`, `q3`, `500mg`,
         `kebab-case`, `file.ext`, `a/b`, decimals).
      3. Zero-config live domain adaptation from personal history, screen
         text (`ScreenReader`), clipboard (`CopiedWords`), and input context.
      4. Open-vocabulary anti-Zhuyin detection + 0.1B ContextLM competition
         (unknown words like `figma`, `valorant`, `omakase` compete fairly
         against pure Chinese via the shared 32K BPE LM).
  - Automatic Pangu spacing (`我用 GPU 訓練`) with no extra space before CJK
    punctuation (`我用 GPU。`).
  - 4-tier casing priority: Shift exact > Personal > Screen/Clipboard/Context >
    LM-selected among `[lower, Title, UPPER]`.
"""

from __future__ import annotations

import re

import collision_stats as cs
from char_ngram import toneless

from . import tuning
from .english import (
    COMMON_ENGLISH_WORDS,
    DEV_ENGLISH_WORDS,
    ENGLISH_STOPWORDS,
    KNOWN_EXTENSIONS,
    PHRASE_BASE_WORDS,
    SHORT_PHRASE_WORDS,
    SHORT_TECH_TOKENS,
    _has_sorted_prefix,
    _SORTED_TECH_WORDS,
    is_known_english_word,
)
from .joining import join_by_frequency
from .zhuyin import DACHEN, KEY_OF, has_tone, segmentations

# Non-Zhuyin ASCII characters that unambiguously identify a non-Chinese island.
_NON_ZHUYIN_ASCII = frozenset("_@:~\\#$%^&*+=<>?|")
_CJK_PUNCT = frozenset("，。！？、；：「」『』（）《》〈〉【】…—～")

_DYNAMIC_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]*")
_VERSION_RE = re.compile(r"v\d+(?:\.\d+)+[a-z0-9-]*", re.IGNORECASE)
_DECIMAL_RE = re.compile(r"\d+\.\d+(?:[a-z]+)?", re.IGNORECASE)
_SHORT_ALNUM_RE = re.compile(r"(?:[a-z]{1,4}\d{1,4}|\d{1,4}[a-z]{1,3}|[a-z]\d[a-z])", re.IGNORECASE)
_ALNUM_WITH_ALPHA_RE = re.compile(r"^(?=.*[a-zA-Z])(?=.*\d)[a-zA-Z0-9]+$")
_CONSONANT_RUN_RE = re.compile(r"[bcdfghjklmnpqrstvwxz]{4,}", re.IGNORECASE)
_COMPOUND_HYPHEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9.]+)+", re.IGNORECASE)
_COMPOUND_DOT_RE = re.compile(r"[a-z][a-z0-9_-]*(?:\.[a-z0-9_-]+)+", re.IGNORECASE)
_COMPOUND_SLASH_RE = re.compile(r"[a-z0-9._-]+(?:/[a-z0-9._-]+)+", re.IGNORECASE)
_VOWEL_RE = re.compile(r"[aeiouy]", re.IGNORECASE)
_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")

# Single-syllable Dachen collisions (exact computed set of all 10 1-2 letter
# English tokens that spell a valid single Zhuyin syllable).
_SINGLE_SYL_COLLISIONS = frozenset({"cp", "go", "h", "i", "no", "rm", "so", "ui", "up", "vm"})

_ALL_ENGLISH_BASE = PHRASE_BASE_WORDS | SHORT_PHRASE_WORDS | SHORT_TECH_TOKENS | DEV_ENGLISH_WORDS


def is_mixed_cjk_latin(text: str) -> bool:
    """True when `text` contains BOTH CJK characters and ASCII alphanumerics."""
    has_cjk = False
    has_asc = False
    for ch in text:
        if cs.is_cjk(ch):
            has_cjk = True
        elif ch.isascii() and ch.isalnum():
            has_asc = True
        if has_cjk and has_asc:
            return True
    return False


def cjk_runs(text: str) -> list[str]:
    """Return contiguous CJK character runs inside `text`."""
    return _CJK_RUN_RE.findall(text)


def join_pangu(left: str, right: str) -> str:
    """Concatenate `left` and `right` with automatic Pangu spacing:
    insert one ASCII space between CJK and ASCII alphanumeric, or between two
    ASCII tokens, and never insert space before CJK punctuation."""
    if not left:
        return right
    if not right:
        return left
    a = left[-1]
    b = right[0]
    if b in _CJK_PUNCT or a in " \t\n":
        return left + right
    if b in " \t\n":
        return left + right
    a_cjk = cs.is_cjk(a)
    b_cjk = cs.is_cjk(b)
    a_asc = a.isascii() and (a.isalnum() or a in "_./-+")
    b_asc = b.isascii() and (b.isalnum() or b in "_./-+")
    if (a_cjk and b_asc) or (a_asc and b_cjk):
        return left + " " + right
    if a_asc and b_asc:
        return left + " " + right
    return left + right


def symbols_to_raw_keys(symbols) -> str:
    """Reconstruct raw keystrokes from Dachen symbols (preserving any literal
    ASCII chars that were already kept in `symbols`)."""
    return "".join(KEY_OF.get(s, s) for s in symbols)


def raw_keys_to_zhuyin(raw: str) -> list[str] | None:
    """Map an ASCII keystroke slice to Dachen Zhuyin symbols, or None if any
    character is not a Dachen Zhuyin key."""
    out = []
    for ch in raw:
        sym = DACHEN.get(ch)
        if sym is None:
            return None
        out.append(sym)
    return out


def _collect_dynamic_forms(engine) -> tuple[dict[str, str], dict[str, str]]:
    """Return `(personal_forms, context_screen_forms)` mapping lowercase token
    -> exact observed casing from personal memory and screen/clipboard/context."""
    personal_forms: dict[str, str] = {}
    for low, form in getattr(engine, "english", {}).items():
        personal_forms[low] = form
    pers = getattr(engine, "personal", None)
    if pers is not None and hasattr(pers, "english_forms"):
        for low, form in getattr(pers, "english_forms", {}).items():
            personal_forms.setdefault(low, form)

    ctx_forms: dict[str, str] = {}

    def _scan(text: str):
        if not text:
            return
        for m in _DYNAMIC_TOKEN_RE.finditer(text):
            tok = m.group().strip(".,;:!?()[]{}<>\"'")
            if len(tok) < 2 or len(tok) > 32:
                continue
            if not any(ch.isalpha() for ch in tok):
                continue
            low = tok.lower()
            # Keep the first (highest-priority source) observed casing
            if low not in ctx_forms:
                ctx_forms[low] = tok

    # Priority: clipboard -> screen text -> recent input context
    copied = getattr(engine, "copied", None)
    if copied is not None and hasattr(copied, "active_english"):
        for low, form in copied.active_english().items():
            if low not in ctx_forms:
                ctx_forms[low] = form

    on_scr = getattr(engine, "on_screen", None)
    screen_txt = on_scr.active_text() if (on_scr is not None and hasattr(on_scr, "active_text")) else ""
    if not screen_txt:
        v03 = getattr(engine, "v03", None)
        screen_txt = getattr(v03, "_last_screen_text", "") if v03 is not None else ""
    if screen_txt:
        _scan(screen_txt[-1400:])

    ctx = getattr(engine, "context", "") or ""
    if ctx:
        _scan(ctx[-240:])

    return personal_forms, ctx_forms


def _is_plausible_whole_zhuyin(raw_lower: str, lexicon) -> bool:
    """True if `raw_lower` can be spelled as valid whole Zhuyin syllables
    (using lexicon.syllables), matches a direct lexicon word at cost 0, or is a
    mostly-whole Mandarin phrase where >=50% of keys form complete multi-symbol
    Mandarin syllables (e.g. `dksg1uvm2k` = 可能是必須的, `dksgcuvmul` = 可能會需要)."""
    syms = raw_keys_to_zhuyin(raw_lower)
    if not syms:
        return False
    splits = segmentations(syms, limit=32, valid_groups=lexicon.syllable_subseqs)
    if not splits:
        return False
    syls = lexicon.syllables
    n_keys = len(syms)
    for groups, scost in splits[:12]:
        if scost > 0:
            continue
        if all(toneless(g) in syls for g in groups):
            return True
        if n_keys >= 5:
            multi_keys = sum(len(g) for g in groups if len(toneless(g)) >= 2 and toneless(g) in syls)
            if multi_keys * 2 >= n_keys:
                return True
        if len(groups) <= 4:
            for _, q, _ in lexicon.match(groups)[:1]:
                if q == 0:
                    return True
    return False


def _is_plausible_zhuyin_any(raw_lower: str, lexicon) -> bool:
    """True if `raw_lower` is a valid Dachen Zhuyin sequence (whole syllables
    or normal Taiwanese abbreviated initials such as ㄌ/ㄒ/ㄍ)."""
    syms = raw_keys_to_zhuyin(raw_lower)
    if not syms:
        return False
    splits = segmentations(syms, limit=16)
    if not splits:
        return False
    return any(scost == 0 for _, scost in splits[:8])


def _is_known_english_part(part: str, english_dict, personal_forms: dict[str, str], ctx_forms: dict[str, str]) -> bool:
    if not part:
        return False
    if part.isdigit():
        return True
    if part in personal_forms or part in ctx_forms:
        return True
    if len(part) == 1 and part.isalpha():
        return True
    if part in SHORT_PHRASE_WORDS or part in SHORT_TECH_TOKENS or part in english_dict:
        return True
    return is_known_english_word(part, _ALL_ENGLISH_BASE, personal_forms)


def _is_known_or_dynamic_prefix(low: str, dynamic_keys) -> bool:
    if len(low) < 2:
        return False
    if _has_sorted_prefix(_SORTED_TECH_WORDS, low):
        return True
    return any(k.startswith(low) for k in dynamic_keys)


def classify_english_island(
    tok: str,
    *,
    is_start: bool,
    is_end: bool,
    unambiguous_left: bool,
    prev_is_english: bool,
    buffer_has_tones: bool,
    lexicon,
    english_dict,
    personal_forms: dict[str, str],
    ctx_forms: dict[str, str],
) -> tuple[bool, bool, bool]:
    """Classify a space-bounded token `tok`.

    Returns `(is_english, locked_exact_case, strong_lock)`:
      - `is_english`: whether `tok` is an English/alphanumeric/technical island.
      - `locked_exact_case`: preserve user's exact Shift casing / symbols.
      - `strong_lock`: true when Zhuyin cannot legally spell this token at all
        (uppercase Shift, non-Zhuyin `_@:`, or version/decimal), allowing cost=-1
        when no valid pure-Chinese reading exists.
    """
    if not tok or not tok.isascii():
        return False, False, False

    low = tok.lower()
    has_upper = any("A" <= ch <= "Z" for ch in tok)
    has_non_zh = any(ch in _NON_ZHUYIN_ASCII for ch in tok)
    has_alpha = any(ch.isalpha() for ch in tok)
    has_digit = any(ch.isdigit() for ch in tok)

    # Tier 0: Exact-case Shift lock or non-Zhuyin ASCII symbol (`_`, `@`, `:`)
    if has_upper and (has_alpha or has_digit):
        return True, True, True
    if has_non_zh and (has_alpha or has_digit):
        return True, True, True

    # Tier 1: Universal structural patterns (domain-agnostic)
    if _VERSION_RE.fullmatch(low) or _DECIMAL_RE.fullmatch(low):
        return True, False, True

    # Compact alphanumeric codes/units (m4, q3, 500mg, b12, gpt4, 4k, 3d, k8s, h2o).
    # CRITICAL: Digits 0-9 are all Dachen Zhuyin keys (1=ㄅ, 2=ㄉ, 5=ㄓ, 8=ㄚ, 9=ㄞ, 0=ㄢ,
    # 3/4/6/7=tones). Restrict unshifted lowercase alnum to compact structured patterns
    # (len <= 7, single alpha<->digit boundary or `a1a`), and never hijack multi-syllable
    # Chinese phrases like `dksg1uvm2k` (可能是必須的) following an English word.
    if has_alpha and has_digit and len(low) <= 7 and _SHORT_ALNUM_RE.fullmatch(low):
        # Protect normal toned Zhuyin syllables like `ji3`, `m4`, `a93`, `5p4`:
        # allow lowercase alnum ONLY when preceded by an unambiguous separator
        # (tone+Space, double-space, start, or another English island) or when
        # the token cannot be parsed as legal toned Zhuyin.
        syms = raw_keys_to_zhuyin(low)
        is_valid_toned_zh = False
        if syms:
            for groups, scost in segmentations(syms, limit=16, valid_groups=lexicon.syllable_subseqs):
                if scost == 0 and all(toneless(g) in lexicon.syllables for g in groups):
                    is_valid_toned_zh = True
                    break
        if not is_valid_toned_zh and (unambiguous_left or prev_is_english or not buffer_has_tones):
            return True, False, False

    # Bare numbers ONLY immediately following an English island (e.g. `iPhone 17`, `IFRS 16`)
    if tok.isdigit() and prev_is_english and len(tok) <= 6:
        return True, True, False

    # Hyphenated / dotted / slashed compounds (kebab-case, wi-fi, llama.cpp, main.py, a/b, 24/7).
    # CRITICAL: In Dachen Zhuyin, `.` = ㄡ, `/` = ㄥ, `-` = ㄦ are high-frequency vowels!
    # Never classify a valid (even abbreviated) Dachen Zhuyin sequence such as
    # `uru/u.1urulclx` (已經有比較好了) or `suc9dkuvu.uv5ke` (你還可以修一下這個) as
    # an English tech compound!
    if low in personal_forms or low in ctx_forms:
        if any(ch in low for ch in "-./"):
            return True, False, False

    if "-" in low and _COMPOUND_HYPHEN_RE.fullmatch(low) and "/" not in low and "." not in low:
        parts = low.split("-")
        if len(parts) <= 4 and all(
            _is_known_english_part(p, english_dict, personal_forms, ctx_forms) for p in parts
        ) and not _is_plausible_whole_zhuyin(low, lexicon):
            return True, False, False
        if not _is_plausible_zhuyin_any(low, lexicon):
            return True, False, False

    if "." in low and _COMPOUND_DOT_RE.fullmatch(low) and "/" not in low:
        segs = low.split(".")
        if (
            len(segs) <= 4
            and segs[-1] in KNOWN_EXTENSIONS
            and all(re.fullmatch(r"[a-z0-9_-]+", s) for s in segs)
            and any(ch.isalpha() for ch in segs[0])
        ):
            return True, False, True
        if not _is_plausible_zhuyin_any(low, lexicon) and all(
            _is_known_english_part(s, english_dict, personal_forms, ctx_forms) for s in segs
        ):
            return True, False, False

    if "/" in low and _COMPOUND_SLASH_RE.fullmatch(low):
        segs = low.split("/")
        # Allow path ending in a known extension (e.g. src/main.py)
        if "." in segs[-1]:
            ext = segs[-1].rsplit(".", 1)[-1]
            if ext in KNOWN_EXTENSIONS and all(re.fullmatch(r"[a-z0-9._-]+", s) for s in segs):
                return True, False, True
        elif (
            len(segs) <= 3
            and all(len(s) <= 8 for s in segs)
            and all(_is_known_english_part(s, english_dict, personal_forms, ctx_forms) for s in segs)
            and not _is_plausible_whole_zhuyin(low, lexicon)
        ):
            return True, False, False

    # Tier 2: Dynamic personal / screen / clipboard / context terms
    in_dynamic = (low in personal_forms) or (low in ctx_forms)
    if in_dynamic:
        if len(low) >= 3:
            return True, False, False
        if len(low) == 2 and (
            unambiguous_left
            or prev_is_english
            or not buffer_has_tones
            or low not in _SINGLE_SYL_COLLISIONS
        ):
            return True, False, False

    # Tier 3: Dictionary + Open-Vocabulary Anti-Zhuyin Detector (all-alpha lowercase)
    if low.isalpha():
        if len(low) >= 3:
            if is_known_english_word(low, _ALL_ENGLISH_BASE, personal_forms) or low in english_dict:
                return True, False, False
            # Open-vocabulary: NOT in any dictionary (e.g. figma, valorant, omakase, amoxicillin).
            # Require plausible English phonotactics (has a vowel, no 4+ consonant gibberish
            # run like `dksgc` from abbreviated Dachen Zhuyin) and not a mostly-whole Zhuyin phrase.
            if (
                not _is_plausible_whole_zhuyin(low, lexicon)
                and _VOWEL_RE.search(low) is not None
                and _CONSONANT_RUN_RE.search(low) is None
            ):
                return True, False, False
            # Live mid-word preview at end of buffer right after an explicit boundary
            if is_end and (unambiguous_left or prev_is_english) and _is_known_or_dynamic_prefix(
                low, personal_forms.keys() | ctx_forms.keys()
            ):
                return True, False, False
        elif len(low) == 2:
            # 2-letter lowercase word: never hijack a single-syllable Dachen
            # collision (`up ` = 因, `rm ` = 居, `vm ` = 需) at sentence start!
            # Require a true non-Tone1 separator (`tone+Space`, double-space, or
            # adjacent English word), unless not a single-syllable collision.
            strict_sep = (not is_start) and (unambiguous_left or prev_is_english)
            if (strict_sep or (not buffer_has_tones and low not in _SINGLE_SYL_COLLISIONS)) and (
                low in SHORT_PHRASE_WORDS or low in SHORT_TECH_TOKENS
            ):
                if low not in _SINGLE_SYL_COLLISIONS or strict_sep:
                    return True, False, False
            if is_end and prev_is_english and _is_known_or_dynamic_prefix(
                low, personal_forms.keys() | ctx_forms.keys()
            ):
                return True, False, False
        elif len(low) == 1 and is_end and prev_is_english and low in "abcdefghijklmnopqrstuvwxyz":
            # Mid-typing next English word after an English word (e.g. `git b`)
            return True, False, False

    return False, False, False


def parse_mixed_segments(raw_keys: str, engine) -> list[dict] | None:
    """Parse `raw_keys` into alternating Chinese / English segments.

    Returns None when `raw_keys` does not contain a mixed Chinese+English
    partition (fast path for pure Chinese or pure English).
    """
    if not raw_keys or len(raw_keys) < 2:
        return None
    # Ultra-fast exit for normal pure Chinese without space, uppercase, or non-Zhuyin symbols
    has_space = " " in raw_keys
    has_upper = any("A" <= ch <= "Z" for ch in raw_keys)
    has_non_zh = any(ch in _NON_ZHUYIN_ASCII for ch in raw_keys)
    if not (has_space or has_upper or has_non_zh):
        return None

    # Split into runs of non-space tokens, recording exact space counts between them
    tokens: list[str] = []
    spaces_before: list[int] = []
    i = 0
    n = len(raw_keys)
    sp = 0
    while i < n:
        if raw_keys[i] == " ":
            sp += 1
            i += 1
        else:
            j = i
            while j < n and raw_keys[j] != " ":
                j += 1
            tokens.append(raw_keys[i:j])
            spaces_before.append(sp)
            sp = 0
            i = j
    trailing_spaces = sp

    if not tokens:
        return None

    lexicon = engine.lexicon
    english_dict = engine.english_dict
    personal_forms, ctx_forms = _collect_dynamic_forms(engine)

    # Check if the buffer contains explicit Zhuyin tone digits (3/4/6/7) outside obvious English
    buffer_has_tones = any(
        any(ch in "3467" for ch in tok) and not any("A" <= c <= "Z" for c in tok)
        for tok in tokens
    )

    # Classify each space-separated token
    classified = []
    prev_is_en = False
    for idx, tok in enumerate(tokens):
        sp_before = spaces_before[idx]
        prev_tok = tokens[idx - 1] if idx > 0 else ""
        prev_ended_tone = bool(prev_tok) and (prev_tok[-1] in "3467")
        unambig = (
            idx == 0
            or sp_before >= 2
            or (sp_before >= 1 and prev_ended_tone)
            or prev_is_en
        )
        is_en, locked_case, strong_lock = classify_english_island(
            tok,
            is_start=(idx == 0),
            is_end=(idx == len(tokens) - 1),
            unambiguous_left=unambig,
            prev_is_english=prev_is_en,
            buffer_has_tones=buffer_has_tones,
            lexicon=lexicon,
            english_dict=english_dict,
            personal_forms=personal_forms,
            ctx_forms=ctx_forms,
        )
        classified.append({
            "tok": tok,
            "sp_before": sp_before,
            "is_en": is_en,
            "locked_case": locked_case,
            "strong_lock": strong_lock,
        })
        prev_is_en = is_en

    has_en = any(c["is_en"] for c in classified)
    has_zh = any(not c["is_en"] for c in classified)
    if not (has_en and has_zh):
        return None

    # Merge adjacent non-English tokens back into Chinese spans (re-inserting
    # their internal Tone-1 spaces!), and keep English tokens as individual
    # islands. Track if a Chinese span right before an English island may have
    # ended on a Tone-1 syllable with a single shared space.
    segments: list[dict] = []
    idx = 0
    while idx < len(classified):
        c = classified[idx]
        if c["is_en"]:
            segments.append({
                "kind": "en",
                "raw": c["tok"],
                "locked_case": c["locked_case"],
                "strong_lock": c["strong_lock"],
                "personal_forms": personal_forms,
                "ctx_forms": ctx_forms,
            })
            idx += 1
        else:
            parts = [c["tok"]]
            j = idx + 1
            while j < len(classified) and not classified[j]["is_en"]:
                parts.append(" " * classified[j]["sp_before"] + classified[j]["tok"])
                j += 1
            zh_raw = "".join(parts)
            # Check trailing Tone-1 space possibility:
            # - If next token is English with sp_before >= 2, one space belongs to Tone 1!
            # - If next token is English with sp_before == 1 and buffer has tones and
            #   zh_raw doesn't already end in 3/4/6/7, test BOTH zh_raw and zh_raw + " ".
            next_sp = classified[j]["sp_before"] if j < len(classified) else trailing_spaces
            ended_tone = bool(zh_raw) and (zh_raw[-1] in "3467")
            allow_tone1_opt = (not ended_tone) and (
                (j < len(classified) and next_sp == 1 and buffer_has_tones)
                or (j == len(classified) and trailing_spaces >= 1)
            )
            force_tone1 = (not ended_tone) and (j < len(classified) and next_sp >= 2)
            if force_tone1:
                zh_raw = zh_raw + " "
            segments.append({
                "kind": "zh",
                "raw": zh_raw,
                "allow_tone1_opt": allow_tone1_opt,
            })
            idx = j

    return segments


def _casing_options(seg: dict) -> list[str]:
    """4-tier domain-agnostic casing options for an English island:
    1. Shift exact-case / non-Zhuyin symbol lock -> exact raw string
    2. Personal learned casing -> personal form (+ raw if different)
    3. Screen / clipboard / context casing -> observed form (+ raw if different)
    4. LM-driven `[lower, Title, UPPER]` (zero hardcoded brand tables!)
    """
    raw = seg["raw"]
    if seg["locked_case"]:
        return [raw]
    low = raw.lower()
    p_form = seg["personal_forms"].get(low)
    if p_form:
        return list(dict.fromkeys([p_form, low]))
    c_form = seg["ctx_forms"].get(low)
    if c_form:
        return list(dict.fromkeys([c_form, low]))
    if not any(ch.isalpha() for ch in low):
        return [raw]
    # For dot/slash/hyphen technical strings (e.g. llama.cpp, v0.4.0, main.py), keep lowercase
    if any(ch in low for ch in "./-") and not _SHORT_ALNUM_RE.fullmatch(low):
        return [low]
    opts = [low]
    if low.isalpha() or _ALNUM_WITH_ALPHA_RE.fullmatch(low):
        cap = low[0].upper() + low[1:]
        up = low.upper()
        if cap not in opts:
            opts.append(cap)
        if up not in opts and len(low) <= 6:
            opts.append(up)
    return opts


def _decode_zh_segment(engine, zh_raw: str, allow_tone1_opt: bool, max_cands: int = 8) -> list[str]:
    """Decode one Chinese keystroke slice into top `max_cands` Chinese candidates
    using the engine's full pure-Chinese CandidateSearch (prefix lattice,
    abbreviated LM joiner, DAG, lexicon) with mixed recursion disabled."""
    from .candidates import CandidateSearch

    variants = [zh_raw]
    if allow_tone1_opt and not zh_raw.endswith(" "):
        variants.append(zh_raw + " ")

    pool: dict[str, int] = {}
    lex = engine.lexicon

    for raw_v in variants:
        syms = raw_keys_to_zhuyin(raw_v)
        if not syms:
            continue
        search = CandidateSearch(engine, syms, raw_keys=raw_v, allow_mixed=False)
        for w, c in search.costs.items():
            # Keep only Chinese candidates (no ASCII-only English fallbacks inside a zh span)
            if not any(cs.is_cjk(ch) for ch in w):
                continue
            if c < pool.get(w, 999):
                pool[w] = c

    if not pool:
        return []
    best_cost = min(pool.values())
    tier = [w for w, c in pool.items() if c <= best_cost + 1]
    # Pre-rank by LM/frequency to keep beam tight
    if engine.lm is not None and len(tier) > max_cands:
        if engine.lm.has_tree_kernel():
            tier.sort(key=lambda w: (pool[w], -(lex.occ.get(w, 0) + 100 * engine.personal.uni[w])))
            head = tier[:32]
            lps = engine.lm.score_tree(head)
            tier = [w for _, w in sorted(zip(lps, head), key=lambda x: -x[0])][:max_cands]
        else:
            tier.sort(key=lambda w: (pool[w], -(lex.occ.get(w, 0) + 100 * engine.personal.uni[w])))
            tier = tier[:max_cands]
    else:
        tier.sort(key=lambda w: (pool[w], -(lex.occ.get(w, 0) + 100 * engine.personal.uni[w])))
        tier = tier[:max_cands]
    return tier


def mixed_candidates(engine, raw_keys: str, beam: int = 4, max_out: int = 6) -> list[tuple[str, int]]:
    """Generate left-to-right contextually scored mixed Chinese-English full
    sentence candidates `[(text, cost)]` for `raw_keys`.

    Every right-hand Chinese segment is scored via `lm.score_tree` conditioned
    on `context + left_chinese + english_island`, so the 0.1B LM sees the full
    bilingual context.
    """
    segments = parse_mixed_segments(raw_keys, engine)
    if not segments:
        return []

    has_strong_lock = any(seg["kind"] == "en" and seg["strong_lock"] for seg in segments)
    lm = engine.lm
    use_tree = lm is not None and lm.has_tree_kernel()

    # Beam holds partial sentence strings (best first)
    partials = [""]
    for seg in segments:
        if seg["kind"] == "en":
            opts = _casing_options(seg)
        else:
            opts = _decode_zh_segment(engine, seg["raw"], seg["allow_tone1_opt"], max_cands=6)
            if not opts:
                return []

        expanded = []
        seen = set()
        for p in partials:
            for o in opts:
                cand = join_pangu(p, o)
                if cand not in seen:
                    seen.add(cand)
                    expanded.append(cand)
        if not expanded:
            return []

        if use_tree and len(expanded) > 1:
            lps = lm.score_tree(expanded)
            order = sorted(range(len(expanded)), key=lambda idx: -lps[idx])
            partials = [expanded[idx] for idx in order[:beam]]
        else:
            partials = expanded[:beam]

    # Cost -1 ONLY when an unambiguous non-Zhuyin/Shift lock makes pure Chinese impossible;
    # otherwise cost 0 so mixed candidates compete fairly head-to-head with pure Chinese!
    out_cost = -1 if has_strong_lock else 0
    return [(w, out_cost) for w in partials[:max_out] if is_mixed_cjk_latin(w)]
