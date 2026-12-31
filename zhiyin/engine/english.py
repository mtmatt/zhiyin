"""English inside Chinese: user terms, multi-word / CLI / technical strings, and word lists."""

import bisect
import collections
import hashlib
import json
import os
import re

from char_ngram import toneless
import collision_stats as cs

from . import tuning
from .english_wordlist import COMMON_ENGLISH_WORDS
from .zhuyin import KEY_OF, TONE_SYMBOLS, has_tone

ENGLISH_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*")
# Common English function words: never terms, even beside Chinese text.
ENGLISH_STOPWORDS = frozenset(
    "a an and are as at be but by can do for from had has have he her his i if in "
    "into is it its me my no not of on or our she so than that the their them then "
    "there these they this to too us was we were what when which who will with you your"
    .split()
)
_SPACES = " \t\u3000"
OCCURRENCE_HASH = re.compile(r"[0-9a-f]{16}")  # what occurrence_key returns
ENGLISH_DICT_PATH = "/usr/share/dict/words"

# Modern dev, CLI, and conversational words missing from BSD /usr/share/dict/words
# (and cross-platform vocabulary when /usr/share/dict/words is absent on Windows).
DEV_ENGLISH_WORDS = frozenset(
    """
    am ok hi oh hey yep nope yeah plz pls thx btw imo tbh idk lmk asap wip poc
    dont cant wont isnt arent doesnt didnt wasnt werent havent hasnt hadnt
    wouldnt couldnt shouldnt thats whats heres theres wheres lets youre theyre weve ive
    api app apps arg args arm arm64 aarch64 amd64 apache auth auto aux base64
    bash benchmark benchmarks bf16 bin bisect blame bool branch branches brew
    build builds cache cargo cd checkout cherry chmod chown chr cli clone cls
    cmd cmake colab commit commits comp compose conda conf config configs const
    copy cp cpu cpus crate cron csie csv cuda curl daemon data db debug def del
    dep deps dest dev dict diff dir dirs dist dmg doc docker docs download
    driver dst ecpay email env envs err eval evals exe exec exit exp ext fault
    feat fetch file files fix flag flags fmt fn folder forgot fp fp16 fp32
    framework frontend func gb gcc gdb gen gguf gh git github gitlab go gpt
    gpt4 gpt4o gpu gpus gpl grep gui gz head hf home host htop html http http2
    http3 https hub ibus id ids idx image images ime img init install int int4
    int8 io ip ipc ipv4 ipv6 iter java js json jsonl jwt kb key keys kill
    kubectl kv lang latency launch ld lib libs linux llama llama3 llm llms
    local localhost lock log logs lora ls lsof mac macos main make max mb mcp
    md mem merge meta min mkdir ml mlx mode model models mp3 mp4 msg mv nano
    net next nginx node npm npx ntu null num nvim oauth oauth2 obj onnx opt
    opts org origin orm os osx out overflow pack pacman param params password
    path paths pdf perf php pid pime pip pkg pkgs pkl plist png pnpm port ports
    pr prev proc prod proj proto prs ps pt pth pull puml push pwd py pytest
    python python3 pytorch quant quantize qwen qwen2 qwen3 xray rb readme
    rebase release releases remote repo repos req reqs res reset restore rev rg
    rm root rpc rs rsync run runs rust rustup safetensors scp sdk sec sed seed
    segmentation self server servers service set settings sh sha sha256 shell
    shirt show silicon sim size skip so sock socket spec specs sql src ssh
    stack stash stat stats status std str struct sub submodule sudo switch
    swift swiftc sync sys systemctl tag tags tail tar task tasks tcp temp
    terraform test testing tests tired tls tmp tmux tok token tokens toml top
    torch touch train tree ts tsx tsv tty txt type types ubuntu ui uint uname
    undo unix unittest unzip up update uri url urls usr utf utf8 util utils uv
    val var vars venv ver version vim vm vocab vscode wait warn wasm wav web
    web3 webp wheel wheels wget which whoami win windows work worktree x64 x86
    xcode xcodebuild xcrun xml xz yaml yml yarn zip zhiyin zsh zst
    """.split()
)

# 1- and 2-letter words safe inside general space-separated English phrases
# (excludes Zhuyin-colliding 2-letter tech tags like `vm` = ㄒㄩ, `rs` = ㄐㄋ).
SHORT_PHRASE_WORDS = frozenset(
    """
    a i am an as at be by do go he hi if im in is it me my no of oh ok on or so to up us we vs
    cd cp df du gh ls mv ps rm uv
    """.split()
)

# 2-letter technical tokens allowed inside slash/dot/hyphen compounds or CLI args.
SHORT_TECH_TOKENS = SHORT_PHRASE_WORDS | frozenset(
    "ci cc cs db ec eg go h id ie io ip js kt kv ln md ml os pi pr py rb re rg rs s3 sh ts ui vi vm xz".split()
)

# Single-letter prefixes valid in standard hyphenated English words (e-mail, x-ray, t-shirt, p-value, n-gram).
HYPHEN_SINGLE_PREFIXES = frozenset("c e g k m n p s t u v x z".split())

# Explicit short alphanumeric tech tokens (avoids matching Zhuyin keys with tone/ㄢ digits like rs55, am4, vm0).
KNOWN_SHORT_ALNUM = frozenset(
    "x86 x64 s3 ec2 m1 m2 m3 m4 v1 v2 v3 v4 fp16 bf16 fp32 mp3 mp4 h264 h265".split()
)

# File extensions, archive formats, and common TLDs for dotted technical strings.
KNOWN_EXTENSIONS = frozenset(
    """
    py js ts jsx tsx mjs cjs rs go cpp cc cxx hpp h swift kt java rb php cs
    sh bash zsh fish ps1 bat cmd md rst txt json jsonl yaml yml toml xml html htm
    css scss csv tsv sql log lock env ini cfg conf plist pkg dmg zip tar gz tgz
    xz bz2 zst whl gguf safetensors pt pth bin onnx npz npy pkl pdf png jpg jpeg
    gif webp svg ico mp3 mp4 mov wav flac app exe dll so dylib wasm service sock
    example local dev com org net edu gov tw io ai co me us uk jp hk
    """.split()
)

# Dedicated CLI command binaries (excludes ordinary English verbs like make/find/cat/head/top/touch/echo).
CLI_BINARIES = frozenset(
    """
    apt bash brew cargo cd chmod chown clang cmake codesign conda cp curl df
    dnf docker gh git grep htop journalctl kubectl ln ls lsof mkdir mv nano npm
    npx nvim pacman pip pkill pkgbuild pnpm productbuild ps pwd python python3
    rg rm rsync rustup scp sed sh ssh sudo swiftc systemctl tar terraform tmux
    uname unzip uv vim wget whoami xcodebuild xcrun yarn zsh
    """.split()
)

# Contractions safe to expand even at the end of an input.
_SAFE_END_CONTRACTIONS = {
    "dont": "don't",
    "doesnt": "doesn't",
    "didnt": "didn't",
    "isnt": "isn't",
    "arent": "aren't",
    "wasnt": "wasn't",
    "werent": "weren't",
    "havent": "haven't",
    "hasnt": "hasn't",
    "hadnt": "hadn't",
    "wouldnt": "wouldn't",
    "couldnt": "couldn't",
    "shouldnt": "shouldn't",
    "wont": "won't",
}
# Contractions expanded once followed by a space (otherwise prefixes of import/image/let/canter/etc.).
_PRE_SPACE_CONTRACTIONS = {
    "im": "I'm",
    "ive": "I've",
    "cant": "can't",
    "thats": "that's",
    "whats": "what's",
    "heres": "here's",
    "theres": "there's",
    "wheres": "where's",
    "lets": "let's",
    "youre": "you're",
    "theyre": "they're",
    "weve": "we've",
}
_CANT_SUBJECTS = frozenset("i you we they he she it who that there".split())
_I_FOLLOWERS = frozenset(
    """
    am was were have had will would shall should can could may might must do
    did dont doesnt didnt cant wont havent hadnt wouldnt couldnt shouldnt
    mean meant think thought know knew see saw feel felt guess suppose hope
    wish want wanted need needed like liked love loved hate prefer believe
    agree understand remember forgot forget wonder bet tried try use used
    just also still really actually only never always often usually already
    """.split()
)

# Clean curated vocabulary used for multi-word phrase matching (avoids archaic
# 3-letter BSD /usr/share/dict/words entries like `gup`, `uru`, `cel`).
PHRASE_BASE_WORDS = COMMON_ENGLISH_WORDS | DEV_ENGLISH_WORDS | ENGLISH_STOPWORDS
_SORTED_PHRASE_WORDS = tuple(sorted(PHRASE_BASE_WORDS | SHORT_PHRASE_WORDS))
_SORTED_TECH_WORDS = tuple(sorted(PHRASE_BASE_WORDS | SHORT_TECH_TOKENS))
_EXT_PREFIXES = frozenset(
    e[:k] for e in (KNOWN_EXTENSIONS | {"c"}) for k in range(1, len(e) + 1)
)

_ALNUM_3PLUS_RE = re.compile(r"([a-z]{3,})\d{1,4}[a-z]?")
_CLI_FLAG_RE = re.compile(r"--?[a-z][a-z0-9-]*")
_CLI_FLAG_PREF_RE = re.compile(r"--?[a-z0-9-]*")
_NUM_ARG_RE = re.compile(r"\d+(?:\.\d+)*")
_NUM_PREF_RE = re.compile(r"\d+[0-9.]*")
_VER_FULL_RE = re.compile(r"v\d+(?:\.\d+)+[a-z0-9-]*")
_VER_ACTIVE_RE = re.compile(r"v\d+\.[0-9][0-9.a-z-]*")
_VER_PREF_RE = re.compile(r"v\d+\.[0-9.a-z-]*")
_SLASH_LETTER_PAIR_RE = re.compile(r"[a-z]/[a-z]")


def english_terms(text):
    """English words in text that read as terms inside Chinese, as regex matches.

    A term sits right next to a Chinese character (spaces between allowed) on
    at least one side, like Rust in 「我用 Rust 寫」; words inside an English
    sentence are not terms. Stopwords and over-long tokens are left out.
    """
    for m in ENGLISH_WORD.finditer(text):
        word = m.group()
        if not 2 <= len(word) <= tuning.ENGLISH_MAX_LEN or word.lower() in ENGLISH_STOPWORDS:
            continue
        before = text[: m.start()].rstrip(_SPACES)[-1:]
        after = text[m.end():].lstrip(_SPACES)[:1]
        if (before and cs.is_cjk(before)) or (after and cs.is_cjk(after)):
            yield m


def load_english(messages_path):
    """The user's own English terms (english_vocabulary) in the messages at
    `messages_path`; none if there are none."""
    if not messages_path or not os.path.exists(messages_path):
        return {}
    with open(messages_path, encoding="utf-8") as f:
        return english_vocabulary(json.loads(line)["text"] for line in f)


def english_vocabulary(texts):
    """{lowercase: form to insert}: the terms (see english_terms) written at
    least twice in `texts` (rust, kernel, DMA), in the casing used most; not
    general English, which this input method is not for."""
    forms = collections.defaultdict(collections.Counter)
    for text in texts:
        for m in english_terms(text):
            forms[m.group().lower()][m.group()] += 1
    return {low: counts.most_common(1)[0][0] for low, counts in forms.items() if sum(counts.values()) >= 2}


_english_dict_cache: dict[str, frozenset[str]] = {}
_lexicon_syl_cache: dict[int, tuple[dict, frozenset[str], frozenset[str]]] = {}


def load_english_dict(path=None):
    """Cached frozenset of lowercase 3+ letter ASCII English words for
    single-word forgotten-mode fallback, combining the bundled wordlist, dev
    terms, and the system wordlist when present."""
    dict_path = ENGLISH_DICT_PATH if path is None else str(path)
    cached = _english_dict_cache.get(dict_path)
    if cached is not None:
        return cached
    words = set(COMMON_ENGLISH_WORDS) | set(DEV_ENGLISH_WORDS) | set(ENGLISH_STOPWORDS)
    try:
        with open(dict_path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                w = line.strip()
                # Skip capitalized-only proper/archaic 3-letter entries in BSD web2 (e.g. Uru, Ber, Cro).
                if len(w) >= 3 and w.isascii() and w.isalpha() and (len(w) >= 4 or w.islower()):
                    words.add(w.lower())
    except OSError:
        pass
    frozen = frozenset(words)
    _english_dict_cache[dict_path] = frozen
    return frozen


def _has_sorted_prefix(sorted_words: tuple[str, ...], prefix: str) -> bool:
    """O(log N) prefix check with zero extra memory allocation."""
    idx = bisect.bisect_left(sorted_words, prefix)
    return idx < len(sorted_words) and sorted_words[idx].startswith(prefix)


def is_known_english_word(
    w: str,
    word_set: frozenset[str] = PHRASE_BASE_WORDS,
    user_terms=(),
    allow_tech_short: bool = False,
) -> bool:
    """True if lowercase `w` is a known English/dev word or regular inflection."""
    if not w:
        return False
    if w in user_terms:
        return True
    if len(w) <= 2:
        return w in (SHORT_TECH_TOKENS if allow_tech_short else SHORT_PHRASE_WORDS)
    if w in word_set or w in KNOWN_SHORT_ALNUM:
        return True
    m = _ALNUM_3PLUS_RE.fullmatch(w)
    if m:
        stem = m.group(1)
        return stem in word_set or stem in user_terms
    if not w.isalpha():
        return False
    n = len(w)
    if w.endswith("s") and n >= 4:
        if w[:-1] in word_set or (w.endswith("es") and w[:-2] in word_set):
            return True
        if w.endswith("ies") and (w[:-3] + "y") in word_set:
            return True
    if w.endswith("ed") and n >= 5:
        if w[:-2] in word_set or w[:-1] in word_set:
            return True
        if w.endswith("ied") and (w[:-3] + "y") in word_set:
            return True
    if w.endswith("ing") and n >= 5:
        if w[:-3] in word_set or (w[:-3] + "e") in word_set:
            return True
        if n >= 6 and w[-4] == w[-5] and w[:-4] in word_set:
            return True
    if w.endswith("ly") and n >= 5 and w[:-2] in word_set:
        return True
    if w.endswith("er") and n >= 5 and (w[:-2] in word_set or w[:-1] in word_set):
        return True
    return False


def _lexicon_syllable_tables(lexicon) -> tuple[frozenset[str], frozenset[str]]:
    """(toned_syllables, toneless_syllable_prefixes) cached for `lexicon`."""
    key = id(lexicon)
    cached = _lexicon_syl_cache.get(key)
    if cached is not None and cached[0] is lexicon.readings:  # another dict with other packs on
        return cached[1], cached[2]
    toned = {syl for rs in lexicon.readings.values() for r in rs for syl in r}
    syl_prefs = {s[:k] for s in lexicon.syllables for k in range(1, len(s) + 1)}
    res = (frozenset(toned), frozenset(syl_prefs))
    _lexicon_syl_cache[key] = (lexicon.readings, res[0], res[1])
    return res


def _is_plausible_zhuyin(symbols, splits, lexicon) -> bool:
    """True if `symbols` has a cost-0 Zhuyin segmentation where every non-final
    group is a complete Mandarin syllable (carrying a valid tone when toned
    input is used) and the final group is a valid Mandarin syllable prefix."""
    toned = has_tone(symbols)
    syllables = lexicon.syllables
    toned_syls, syl_prefs = _lexicon_syllable_tables(lexicon)
    for groups, split_cost in splits:
        if split_cost != 0 or not groups:
            continue
        if toned:
            # Every tone-bearing group must be an actual toned Mandarin syllable
            # (e.g. ㄕㄟˉ is not in toned_syls because 誰 is ㄕㄟˊ).
            if not all((g in toned_syls) for g in groups if g[-1] in TONE_SYMBOLS):
                continue
            # Standard toned typing (including mid-typing where the final group is a syllable prefix):
            if all((g[-1] in TONE_SYMBOLS) for g in groups[:-1]) and toneless(groups[-1]) in syl_prefs:
                return True
        else:
            if all(toneless(g) in syllables for g in groups[:-1]):
                if toneless(groups[-1]) in syl_prefs:
                    return True
    return False


def _looks_like_cli_command(raw: str, parts: list[str]) -> bool:
    """True when `raw` should stay exact lowercase as a CLI command or technical token."""
    if " " not in raw:
        return any(ch in raw for ch in "-/.")
    first = parts[0]
    if first in CLI_BINARIES:
        return True
    for tok in parts[1:]:
        if not tok:
            continue
        if tok.startswith(("-", "/", "./")) or tok == "..":
            return True
        if "/" in tok and not _SLASH_LETTER_PAIR_RE.fullmatch(tok):
            return True
        if "." in tok and not tok.replace(".", "").isdigit():
            return True
    return False


def _format_english_candidates(raw: str, engine) -> list[tuple[str, float]]:
    """Return `[(candidate_text, cost), ...]` for an unambiguous English/CLI/technical string."""
    parts = raw.split(" ")
    if _looks_like_cli_command(raw, parts):
        return [(raw, -1.0)]

    smart_parts = []
    n_parts = len(parts)
    for idx, tok in enumerate(parts):
        if not tok:
            smart_parts.append("")
            continue
        before_space = idx < n_parts - 1
        prev_low = parts[idx - 1] if idx > 0 else ""
        next_low = parts[idx + 1] if idx + 1 < n_parts else ""
        learned = engine.english.get(tok) or engine.personal.english_form(tok)
        should_cap_i = tok == "i" and (
            (idx == 0 and before_space)
            or next_low in _I_FOLLOWERS
            or (idx == n_parts - 1 and prev_low in ("and", "but", "or", "so", "think", "guess", "hope", "know"))
        )
        if should_cap_i:
            smart_parts.append("I")
        elif tok == "cant" and (before_space or prev_low in _CANT_SUBJECTS):
            smart_parts.append("can't")
        elif before_space and tok in _PRE_SPACE_CONTRACTIONS:
            smart_parts.append(_PRE_SPACE_CONTRACTIONS[tok])
        elif tok in _SAFE_END_CONTRACTIONS:
            smart_parts.append(_SAFE_END_CONTRACTIONS[tok])
        elif learned:
            smart_parts.append(learned)
        else:
            smart_parts.append(tok)
    smart = " ".join(smart_parts)
    if smart != raw:
        return [(smart, -1.0), (raw, -0.5)]
    return [(raw, -1.0)]


def match_english_string(engine, symbols, splits, has_lexicon_word: bool) -> list[tuple[str, float]]:
    """Detect unambiguous blind-typed multi-word English phrases, CLI commands,
    and hyphen/slash/dot technical strings from Dachen `symbols`.

    `has_lexicon_word` is True when a single Chinese lexicon word or learned
    phrase already matches `symbols` (exact or partial abbreviation, cost <= 1).
    Returns `[(candidate, cost), ...]` (empty when `symbols` is not clearly English).
    """
    if not symbols:
        return []
    raw = "".join(KEY_OF[s] for s in symbols)
    if not raw.isascii() or any(ch in raw for ch in ",;"):
        return []
    if raw[0] == " " or "  " in raw:
        return []

    user_terms = set(engine.english) | set(engine.personal.english)
    lexicon = engine.lexicon

    def is_word(w: str, tech_short: bool = False) -> bool:
        return is_known_english_word(w, PHRASE_BASE_WORDS, user_terms, allow_tech_short=tech_short)

    def is_pref(w: str, tech_short: bool = False) -> bool:
        if not w:
            return False
        table = _SORTED_TECH_WORDS if tech_short else _SORTED_PHRASE_WORDS
        return _has_sorted_prefix(table, w) or is_word(w, tech_short=tech_short) or any(
            t.startswith(w) for t in user_terms
        )

    def is_done_tok(tok: str, in_space: bool = False, allow_num: bool = False) -> bool:
        if not tok:
            return False
        if is_word(tok, tech_short=not in_space):
            return True
        if in_space and (tok in SHORT_TECH_TOKENS and allow_num):
            return True
        if in_space and (tok == ".." or tok.startswith("../")):
            rest = tok[3:] if tok.startswith("../") else ""
            return rest == "" or is_done_tok(rest, in_space=True, allow_num=True)
        if in_space and _SLASH_LETTER_PAIR_RE.fullmatch(tok):
            return True
        if in_space and _CLI_FLAG_RE.fullmatch(tok):
            return True
        if in_space and allow_num and _NUM_ARG_RE.fullmatch(tok):
            return True
        if _VER_FULL_RE.fullmatch(tok):
            return True
        if "/" in tok and re.fullmatch(r"\.?/[a-z][a-z0-9._/-]*|[a-z][a-z0-9._-]*(?:/[a-z0-9._-]+)+", tok):
            segs = [s for s in tok.lstrip(".").split("/") if s]
            return bool(segs) and all(
                is_word(s, tech_short=True)
                or _VER_FULL_RE.fullmatch(s) is not None
                or (
                    "." in s
                    and all(
                        is_word(p, tech_short=True) or p in KNOWN_EXTENSIONS or p == "c" or p.isdigit()
                        for p in s.split(".")
                        if p
                    )
                )
                or ("-" in s and is_done_tok(s, in_space=False, allow_num=True))
                for s in segs
            )
        if "." in tok and re.fullmatch(r"[a-z][a-z0-9_-]*(?:\.[a-z0-9_-]+)+", tok):
            segs = tok.split(".")
            if len(segs) >= 3 and all(re.fullmatch(r"[a-z][a-z0-9_-]+", s) for s in segs) and segs[-1] in KNOWN_EXTENSIONS:
                return True
            return is_word(segs[0], tech_short=True) and all(
                is_word(s, tech_short=True) or s in KNOWN_EXTENSIONS or s == "c" for s in segs[1:]
            )
        if "-" in tok and re.fullmatch(r"[a-z][a-z0-9.]*(?:-[a-z0-9.]+)+", tok):
            segs = tok.split("-")
            head_ok = is_word(segs[0], tech_short=True) or (
                len(segs) == 2 and segs[0] in HYPHEN_SINGLE_PREFIXES and len(segs[1]) >= 3 and is_word(segs[1])
            )
            return head_ok and all(
                is_word(s, tech_short=True) or re.fullmatch(r"\d+(?:\.\d+)*[a-z]?", s) is not None
                for s in segs[1:]
            )
        return False

    def is_live_tok(tok: str, in_space: bool = False, allow_num: bool = False) -> bool:
        if tok == "":
            return True
        if is_done_tok(tok, in_space=in_space, allow_num=allow_num) or is_pref(tok, tech_short=allow_num):
            return True
        if in_space and (
            tok in ("-", "--", "/", "./", ".", "..", "../")
            or _CLI_FLAG_PREF_RE.fullmatch(tok)
        ):
            return True
        if in_space and allow_num and _NUM_PREF_RE.fullmatch(tok):
            return True
        if _VER_PREF_RE.fullmatch(tok):
            return True
        if "/" in tok and re.fullmatch(r"\.?/[a-z0-9._/-]*|[a-z][a-z0-9._-]*(?:/[a-z0-9._-]*)+", tok):
            if tok.startswith(("/", "./")):
                body = tok[1:] if tok.startswith("/") else tok[2:]
                segs = body.split("/")
            else:
                segs = tok.split("/")
            return all(is_done_tok(s, in_space=True, allow_num=True) for s in segs[:-1]) and (
                segs[-1] == "" or is_live_tok(segs[-1], in_space=True, allow_num=True)
            )
        if "." in tok and re.fullmatch(r"[a-z][a-z0-9_-]*(?:\.[a-z0-9_-]*)+", tok):
            segs = tok.split(".")
            last = segs[-1]
            if len(segs) >= 3 and all(re.fullmatch(r"[a-z][a-z0-9_-]+", s) for s in segs[:-1]):
                if last == "" or last in _EXT_PREFIXES or re.fullmatch(r"[a-z][a-z0-9_-]*", last):
                    return True
            if not is_word(segs[0], tech_short=True):
                return False
            if not all(is_word(s, tech_short=True) or s in KNOWN_EXTENSIONS for s in segs[1:-1]):
                return False
            return last == "" or last in _EXT_PREFIXES or is_pref(last, tech_short=True)
        if "-" in tok and re.fullmatch(r"[a-z][a-z0-9.]*(?:-[a-z0-9.]*)+", tok):
            segs = tok.split("-")
            head_ok = is_word(segs[0], tech_short=True) or (
                len(segs) == 2 and segs[0] in HYPHEN_SINGLE_PREFIXES
            )
            if not head_ok:
                return False
            if not all(
                is_word(s, tech_short=True) or re.fullmatch(r"\d+(?:\.\d+)*[a-z]?", s) is not None
                for s in segs[1:-1]
            ):
                return False
            last = segs[-1]
            if segs[0] in HYPHEN_SINGLE_PREFIXES and len(segs) == 2 and not is_word(segs[0], tech_short=True):
                return len(last) >= 2 and is_pref(last)
            return last == "" or is_pref(last, tech_short=True) or bool(re.fullmatch(r"\d+[0-9.a-z]*", last))
        return False

    # Pure single-word 5+ letter English (e.g. localhost) when not plausible Zhuyin.
    if raw.isalpha():
        if (
            tuning.ENGLISH_FALLBACK
            and len(raw) >= 5
            and not has_lexicon_word
            and is_word(raw)
            and not _is_plausible_zhuyin(symbols, splits, lexicon)
        ):
            term = engine.english.get(raw) or engine.personal.english_form(raw) or raw
            return [(term, -1.0)]
        return []

    if not any(ch in raw for ch in " -/."):
        return []

    # 1) Space-separated multi-word English phrase or CLI command.
    if " " in raw:
        parts = raw.split(" ")
        first = parts[0]
        # Never start an English phrase with a bare digit (e.g. Zhuyin `5 2` = 知道, `0 f` = 安全, `28 q` = 搭配).
        if not first or not (first[0].isalpha() or first.startswith(("/", "./"))):
            return []
        if has_lexicon_word or (has_tone(symbols) and _is_plausible_zhuyin(symbols, splits, lexicon)):
            return []
        completed, last = parts[:-1], parts[-1]
        is_cli_head = first in CLI_BINARIES
        # `up ` is ㄧㄣˉ (因/音): only allow `up` at phrase start when followed by `to` or `and`.
        if first == "up":
            if len(parts) < 2 or parts[1] not in ("to", "and"):
                return []
        # `rm ` is ㄐㄩˉ (居): before a 3+ char word is typed, require a flag/path start (`-`, `/`, `.`).
        if first == "rm" and len(parts) == 2 and not last.startswith(("-", "/", ".")) and len(last) < 3:
            return []
        # First token must be a phrase word or CLI binary (never a bare number); subsequent tokens may take numbers.
        if not is_done_tok(completed[0], in_space=True, allow_num=False):
            return []
        if not all(is_done_tok(t, in_space=True, allow_num=True) for t in completed[1:]):
            return []
        if not is_live_tok(last, in_space=True, allow_num=True):
            return []
        # Do not trigger on a single token + trailing space when it is <=2 chars (non-CLI) or contains digits (e.g. gen0  = 升高三).
        if len(completed) == 1 and last == "":
            if (len(first) <= 2 and not is_cli_head) or (any(ch.isdigit() for ch in first) and not is_cli_head):
                return []
        return _format_english_candidates(raw, engine)

    # 2) Leading filesystem path (/opt/zhiyin, ./install.sh) or long CLI flag (--cask, --help)
    if raw.startswith("/") or raw.startswith("./"):
        body = raw[1:] if raw.startswith("/") else raw[2:]
        if len(body) >= 1 and re.fullmatch(r"[a-z][a-z0-9._/-]*", body):
            return [(raw, -1.0)]
        return []
    if getattr(tuning, "CONTEXT_ENGLISH_BOOST", False) and raw.startswith("--"):
        # `--` is `ㄦㄦ` in Dachen (never valid Chinese); allow `--flag` CLI tokens.
        if len(raw) >= 4 and re.fullmatch(r"--[a-z][a-z0-9-]*", raw):
            return [(raw, -1.0)]
        return []

    if has_lexicon_word:
        return []

    # 3) Version tag: v0.2.1
    if _VER_ACTIVE_RE.fullmatch(raw):
        return [(raw, -1.0)]

    plausible_zh = _is_plausible_zhuyin(symbols, splits, lexicon)

    # 4) Dotted filename, module, or domain: llama.cpp, readme.md, main.py, app.py, config.json
    if "." in raw and "/" not in raw and "-" not in raw:
        if not re.fullmatch(r"[a-z][a-z0-9_]*(?:\.[a-z0-9_]*)+", raw):
            return []
        segs = raw.split(".")
        if len(segs[0]) < 2 or not is_word(segs[0], tech_short=True):
            return []
        if not all(is_word(s, tech_short=True) or s in KNOWN_EXTENSIONS for s in segs[1:-1]):
            return []
        last = segs[-1]
        # Even if `app.py` (`ㄇ|ㄣ|ㄣ|ㄡ|ㄣ|ㄗ`) happens to have single-symbol syllables in `plausible_zh`,
        # a >=3-letter English word + `.` + complete known extension (`main.py`, `app.py`) is unambiguously a filename.
        if plausible_zh:
            ok = len(segs[0]) >= 3 and is_word(segs[0]) and last in KNOWN_EXTENSIONS and len(last) >= 2
        elif len(segs) >= 3:
            ok = last == "" or last in _EXT_PREFIXES or is_pref(last, tech_short=True)
        else:
            ok = (
                last in KNOWN_EXTENSIONS
                or (last == "c" and len(segs[0]) >= 4)
                or (len(segs[0]) >= 3 and (last == "" or last in _EXT_PREFIXES))
            )
        return [(raw, -1.0)] if ok else []

    # 5) Slash compound or relative path: ci/cd, tcp/ip, ime/server.py
    if "/" in raw:
        if not re.fullmatch(r"[a-z][a-z0-9._-]*(?:/[a-z0-9._-]*)+", raw):
            return []
        segs = raw.split("/")
        if len(segs[0]) < 2 or not is_done_tok(segs[0], in_space=False, allow_num=False):
            return []
        if not all(is_done_tok(s, in_space=False, allow_num=False) for s in segs[1:-1]):
            return []
        if plausible_zh:
            # Allow only when at least two segments are complete >=2-char known words/extensions (e.g. ime/server.py, tcp/ip).
            ok = len(segs) >= 2 and len(segs[-1]) >= 2 and is_done_tok(segs[-1], in_space=False, allow_num=False)
        else:
            ok = is_live_tok(segs[-1], in_space=False, allow_num=False)
        return [(raw, -1.0)] if ok else []

    # 6) Hyphenated English or technical word: utf-8, gpt-4, e-mail, x-ray, t-shirt, mlx-lm, gpl-3.0-or-later
    if "-" in raw:
        if plausible_zh:
            return []
        if not re.fullmatch(r"[a-z][a-z0-9.]*(?:-[a-z0-9.]*)+", raw):
            return []
        segs = raw.split("-")
        single_pref = len(segs) == 2 and segs[0] in HYPHEN_SINGLE_PREFIXES and not is_word(segs[0], tech_short=True)
        if not single_pref and (len(segs[0]) < 2 or not is_word(segs[0], tech_short=True)):
            return []
        for s in segs[1:-1]:
            if not (is_word(s, tech_short=True) or re.fullmatch(r"\d+(?:\.\d+)*[a-z]?", s)):
                return []
        last = segs[-1]
        if single_pref:
            ok = len(last) >= 3 and is_word(last)
        elif last == "":
            ok = len(segs[0]) >= 3 or len(segs) >= 3
        else:
            ok = is_pref(last, tech_short=True) or bool(re.fullmatch(r"\d+[0-9.a-z]*", last))
        return [(raw, -1.0)] if ok else []

    return []


def occurrence_key(text):
    """What an English term's occurrence is remembered by: a hash of it and
    the characters before it, so the synced counts file holds no text."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def looks_like_term(word):
    """A word that reads as a name inside English text: a capital or digit
    past its first letter (PyTorch, MLX, Qwen3), not just a sentence's
    capital (Use)."""
    return any(c.isupper() or c.isdigit() for c in word[1:])
