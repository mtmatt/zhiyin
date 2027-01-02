"""Every constant the ranking depends on, with what it was measured to do.

Each is read as `tuning.NAME` when it is used, so an evaluation can set one
before (or, unless noted, after) making an Engine: evals/typing_eval.py
--override. Not all can be set after:

As the package loads, for good: VARIANT_CLASSES (into VARIANT_CANONICAL) and
the defaults of arguments (Engine's: EXACT_TOP, PREFIX_BUDGET, QUANTIZE_BITS,
MLX_CACHE_MB, MIXTURE_WEIGHTS; BOOST_TTL, PRECOMPUTE_PREFIXES).
As an Engine is made: what builds the lexicon and the lattices (MODERN_WEIGHT,
PHRASE_READINGS, LM_CHAR_SHARE, LM_READING_SHARE, BUT_LAST_PER_FIRST,
LATTICE_STANDALONE_READINGS, STANDALONE_READINGS, STANDALONE_OTHER_SHARE, the
NGRAM_, PREFIX_, CHAR_ and READING_PRIOR_ constants they are built with).
Remembered by an Engine once used: CHAR_, ALIGNMENT_PRIOR_WEIGHT and
PHRASE_READINGS, in the alignments (TypingModel.alignment).
"""

import os

# ------------------------------------------------------------ the lexicon

# The words and counts from modern writing (paths.MODERN) are merged with
# McBopomofo's: its words, and its counts scaled to the same total times this,
# added to McBopomofo's. 0 leaves them out.
MODERN_WEIGHT = float(os.environ.get("ZHIYIN_MODERN_WEIGHT", "1"))
# Clean modern multi-domain terminology (data/corpora/domain/{lexicon.txt,counts.occ}):
# additive only for words absent from McBopomofo & PTT, on McBopomofo's phrase.occ scale.
DOMAIN_WEIGHT = float(os.environ.get("ZHIYIN_DOMAIN_WEIGHT", "1"))
# Nats a word that only an optional domain pack knows (packs.py) gains per
# character after its first, times the share of syllables typed whole: the
# whole text's where candidates are ranked, the word's own while the LM joins
# words. The LM and the n-gram have hardly seen such names, so without it the
# commoner homophones win (奈世恩 over 耐適恩). None for the first
# character, as short words collide the most (爽世 with 雙手), and none for
# initials alone, which say too little to prefer a rare name (ㄋㄕㄣ is 女神).
PACK_BONUS = float(os.environ.get("ZHIYIN_PACK_BONUS", "5"))
# Words the user added (user_words.py) gain PACK_BONUS too where the lexicon
# lacks them.
# Nats such a word gains besides, when it is the whole candidate and fits the
# keys as typed (cost 0), first symbols alone included: the user asked for it
# (知音 for ㄓㄧ goes from 22nd to 3rd).
CUSTOM_BONUS = float(os.environ.get("ZHIYIN_CUSTOM_BONUS", "4"))
# The corpus count it gets, on the scale of phrase.occ: a common word's.
CUSTOM_COUNT = 2000
# Names typed by their initials still fall far below (王樂萌 for ㄨㄌㄇ: 31st),
# so up to CUSTOM_PAGE_SLOTS of them are moved to the end of the first
# CUSTOM_PAGE candidates, a front end's page.
CUSTOM_PAGE = 4
CUSTOM_PAGE_SLOTS = 2
CUSTOM_MAX_CHARS = 20  # the longest word that can be added
CUSTOM_READINGS = 8  # most readings kept of a word added without any
PHRASE_READINGS = 16  # readings indexed per learned phrase (its pieces' combined, commonest first)

# ------------------------------------------------------------ the LM

QUANTIZE_BITS = 8  # default MLX weight quantization for ContextLM (None = full precision)
# Freed GPU buffers MLX keeps for reuse, at most. Typing 426 keys of GSD text
# (M4 Pro), 64 took as long per key as 512 (median 14.5 ms, p95 58 ms) with the
# same first nine candidates on every key, and 380 MB less memory; 0 took
# about 1 ms more per key.
MLX_CACHE_MB = 64
EXACT_TOP = 9  # candidates ranked exactly (one page); the rest by an upper bound
PREFIX_BUDGET = 12  # max unique trie prefixes scored per keystroke in fast mode
PRECOMPUTE_PREFIXES = 32  # top 1st-token prefixes speculatively precomputed after key 1
# Which words the budget is spent on, and what is precomputed, first: by the
# first token's log-probability plus this times the log of their count.
PRIORITY_COUNT_WEIGHT = 0.30
# Weight on log P(<|commit|> | context + candidate) when the LM's vocabulary
# defines <|commit|> (Zhiyin 1 Motif 0.1B reranker): penalizes incomplete word/idiom
# prefixes (無可救, 簽名的). 0.0 leaves standard causal LM scoring unchanged.
# With COMMIT_TOP > 0, only the leading COMMIT_TOP candidates (when no text
# follows the cursor) evaluate <|commit|>, keeping single-token words O(1) free.
COMMIT_WEIGHT = 0.35
COMMIT_TOP = 8

# ------------------------------------------------------------ joining words (joining.py)

LM_BEAM = 8  # partial texts kept per position when the LM joins words (LmJoiner)
LM_KEEP = 8  # joined texts it offers per split
# With n-gram fusion, for keys that no split reads as whole syllables
# throughout (abbreviated input, or a syllable not finished yet), these
# instead (None: LM_BEAM, LM_KEEP); for keys typed in full a wider beam only
# costs time, on the splits that misread them (ㄨㄛ|ㄇ|ㄣ for ㄨㄛㄇㄣ). Of the
# targets that evals/typing_eval.py's abbreviated styles never offered (seed 1), a
# fifth were cut by the beam of 8. At 16 (seed 1, 150 cases per set), its
# styles first, lastfull and mixedT gained 1.2 points of top-1 (24 cases
# fixed, 5 broken), but a keystroke of abbreviated input took 35-40 ms more
# at the median and 85-120 ms more at p95 (to about 120 and 250 ms), and one
# within a syllable typed in full 180-200 ms more at p95: off until cheaper.
LM_BEAM_ABBREVIATED = None
LM_KEEP_ABBREVIATED = None
# Pure first-symbol abbreviations (every syllable typed as 1 symbol, 3..6 groups):
# 16/16 gains +1.6% Top-1 / +4.0% Top-4 (p=0.0008) with zero latency cost on
# tones/full/butlast typing.
LM_BEAM_FIRST_SYMBOL = 16
LM_KEEP_FIRST_SYMBOL = 16
LM_SPLITS = 2  # splits of the typed symbols it joins words for
# Characters it joins for: from 3 (for two, a join such as 剪面 can outscore
# the lexicon's 見面 at the same cost). Past 6, only words spelled out in
# whole syllables join: longer input is rarely abbreviated, and abbreviated
# characters each let in dozens of words to estimate.
LM_MIN_GROUPS = 3
LM_MAX_ABBREVIATED_GROUPS = 6
LM_CHAR_SHARE = 0.0005  # a character it joins: lowered from 0.02 now that Zhiyin-2/3 is 100% Traditional TW
# And a reading it joins it with, as the n-gram's lattices read it too
# (Lexicon.reading_in_use): this share of the character's use in words.
LM_READING_SHARE = 0.005

# Unified Exact Phonetic-DAG inside LmJoiner for whole-syllable inputs (both
# toned and toneless): searches all legal syllable splits in a single cached DP
# instead of LM_SPLITS separate pre-split beams, eliminating split-merge drops
# (不是網紅 vs 不爽紅) and segmentations(limit=256) truncation at <= v0.4 latency.
DAG_WHOLE_SYLLABLE = True
# Extend the cached whole-syllable DAG by one trailing first-symbol key for
# `butlast` typing (whole syllables + final initial/medial), covering both
# standalone-ending and non-standalone-ending inputs in one LM pass.
DAG_BUT_LAST = True
DAG_BEAM = 8
DAG_KEEP = 10
DAG_READING_PRIOR_WEIGHT = 1.0
DAG_NGRAM_WEIGHT = 0.15
DAG_CHAR_BONUS = 0.50
FULL_CHAR_BONUS = 0.50

# ------------------------------------------------------------ other candidates

SWAP_COST = 1  # extra cost of a candidate found by swapping two adjacent keys
SWAP_RESCUE_PENALTY = 4.0  # nats margin a reordered candidate must beat a cost-0 non-lexicon top-1 by
SWAP_RESCUE_GATE_OCC = 200  # skip swap rescue when cost-0 top-1 is already a lexicon word >= this count
SWAP_RESCUE_MAX_CANDS = 16  # cap on reordered candidates scored by the LM
SWAP_MAX_REORDERS = 3  # max reordered syllables within one composition
FUZZY_PENALTY = 4.0     # nats penalty: fuzzy candidate must be >e^4 (~55x) likelier in LM
FUZZY_MIN_OCC = 10      # minimum corpus count for a fuzzy lexicon match (unless user typed it)
FUZZY_GATE_OCC = 50     # skip fuzzy rescue if exact top-1 is already a lexicon word >= this count
FUZZY_MAX_CANDS = 15    # cap on fuzzy candidates scored by the LM
FUZZY_PERSONAL_WEIGHT = 100  # personal count multiplier matching Lexicon.match()

# Words of recently copied text (copied.py): never persisted to disk or
# logs; they expire after BOOST_TTL seconds.
BOOST_TTL = 600.0
BOOST_MAX_WORDS = 64
BOOST_BONUS = 8.0       # nats added to LM mixture score so copied rare nouns beat common words
BOOST_COMMON_OCC = 2_000  # skip common lexicon words when extracting from long text

ENGLISH_FALLBACK = True  # offer general English words the keys spell when no lexicon word matches
MIXED_CODE_SWITCHING = True  # space-delimited mixed Chinese-English with Shift casing & Pangu spacing
ENGLISH_MAX_LEN = 20  # longer tokens are hashes, base64, paths: never terms
ENGLISH_MIN_COUNT = 2  # sightings before a learned English term becomes a candidate
SEEN_LIMIT = 5000  # remembered English occurrences in context, for dedup
ENGLISH_LIMIT = 3000  # learned terms kept; past it, ones seen only once are dropped
OCCURRENCE_PREFIX = 16  # characters before a term that identify its occurrence

# ------------------------------------------------------------ the user's choices and the context

# The shares of a candidate's score (ranking.py): the LM's, the user's own use
# of the word, and that after the previous word. (0.7, 0.1, 0.2) won in
# evals/personal_eval.py, before the user's part was weighed by how the keys
# fit the word. With that, on the user's own words typed "but last" after at
# most one word (evals/personal_loo.py, seed 61) these ranked 12 of 1500 more
# first and 4 fewer; (0.5, 0.2, 0.3) a few more still, but it lost more on
# writing that is not the user's (PTT, with the same counts: 9 of 500 fewer
# first, 2 more).
MIXTURE_WEIGHTS = (0.6, 0.15, 0.25)

# The share of the words the user committed last (recent.py), which outlive the
# context: a new message starts with an empty text field. On the user's own
# messages after all the text before each word (evals/personal_loo.py
# --messages), against 0: words typed "but last" 86.4 -> 87.0% first in the
# newer messages, not tuned on (15 of 1524 more, 6 fewer), single characters
# 88.5 -> 89.1% in all of them (19 of 2500 more, 3 fewer), nothing slower.
# Windows of 200 to 600 words and weights 0.03 to 0.1 did about the same, as
# did letting older words fade; giving the LM the message before as context
# did nothing (29 more, 23 fewer).
RECENT_WORDS = 400
RECENT_WEIGHT = 0.05

# The share of the words above the text field (on_screen.py; only when the user
# lets the input method read them): in the last SCREEN_CHARS characters, about
# what a chat window shows (`wanted` in ime/macos/ScreenText.swift), out of at
# least SCREEN_MIN_WORDS words, so that a short text does not count for much.
# On the user's own messages after what they answered (evals/personal_loo.py
# --messages, with replies), against 0: words typed "but last" 87.6 -> 89.0%
# first in the newer messages, not tuned on (23 of 1448 more, 3 fewer), whole
# syllables 96.1 -> 96.6% (7 more, none fewer), single characters 89.5 ->
# 90.0% in all of them (17 of 2500 more, 5 fewer), nothing slower. Weights of
# 0.03 to 0.1, 300 to 3000 characters (of longer replies than
# extract_personal.py keeps), and counting a word wherever its characters
# stand did about the same. Not used after SCREEN_TTL seconds.
SCREEN_CHARS = 1400
SCREEN_WEIGHT = 0.05
SCREEN_MIN_WORDS = 50
SCREEN_TTL = 600.0

# A word chosen before for the same Zhuyin: its score gains PICK_BONUS *
# log(1 + times chosen) nats (one pick ~2, three ~4), for input of at least
# PICK_MIN_SYMBOLS symbols; shorter abbreviations (ㄓㄉ) mean too many things.
PICK_BONUS = 3.0
PICK_MIN_SYMBOLS = 3
# Committed words deleted in the app are taken back (unlearned) when it looks
# like a correction: at most CORRECTION_MAX_WORDS of them, the newest
# committed at most CORRECTION_SECONDS before new input starts. Deleting a
# longer stretch, or a while later (typing words only to choose them, then
# clearing them), keeps what they taught.
CORRECTION_MAX_WORDS = 2
CORRECTION_SECONDS = 30
MAX_CONTEXT_CHARS = 400  # past this, the LM is re-primed with the last CLIENT_CONTEXT_CHARS
# How much text before the cursor the input method sends; must match the 200
# in textBeforeCursor (ime/macos/InputController.swift).
CLIENT_CONTEXT_CHARS = 200
CONTEXT_OVERLAP_MIN = 8  # shared characters needed to extend the LM context instead of re-priming
TYPED_MEMORY = 20  # commits a typed term waits to be seen in context before it is forgotten

# ------------------------------------------------------------ n-gram fusion (ngram.py)

# N-gram fusion (see char_ngram.py and ngram.py): whatever was typed, the
# LM scores of Chinese candidates are adjusted by a character n-gram of
# Taiwanese writing (PTT), and spellings of one word are ranked by it
# (VARIANT_CLASSES), and by the reading prior below; for Zhuyin typed
# without tones, also by a model of how the keys were typed, and the best
# texts the n-gram reads the keys as (its lattices) join the candidates.
# Top-1 in evals/typing_eval.py (seed 0, 300 cases per set), configs base /
# lexicon -> the n-gram's first version (whole-syllable lattice only):
#             typed in full, no tones    with tones
#   messages  81.0 / 80.3 -> 89.0%       89.7 / 89.7 -> 93.3%
#   GSD       78.3 / 78.0 -> 86.3%       92.0 / 91.3 -> 93.7%
#   PTT       62.3 / 64.0 -> 74.7%       82.3 / 81.7 -> 86.0%
NGRAM_WEIGHT = 0.15  # nats added to a candidate's LM score per nat of its n-gram log-probability
NGRAM_WEIGHT_NO_CTX = 0.22  # slightly stronger n-gram prior when there is no left context
# Whole-syllable lattice (char_ngram.SyllableLattice): every character typed
# as its whole syllable.
NGRAM_NBEST = 12  # its best texts (of 2+ characters) added as candidates
NGRAM_BEAM = 20  # partial texts it keeps per typed position
NGRAM_PER_SYLLABLE = 40  # characters it tries per syllable, commonest in PTT first
# And the same with the last character typed by its first symbol only
# (TYPED_BUT_LAST), for texts of BUT_LAST_MIN_CHARS and more (shorter ones only
# push words off page one). The prefix lattice below also reads such keys, but
# rates a whole syllable less likely than a first symbol, so others crowd them
# out: on 400 spans each of GSD and PTT typed so (seed 74), 30 texts put 5 and
# 3 more targets first (none and 1 fewer) and 10 more on page one, in both;
# 16 did about half of that. On single words nothing changed. 0 skips it.
BUT_LAST_NBEST = 30
BUT_LAST_MIN_CHARS = 3
BUT_LAST_PER_FIRST = 300  # characters that symbol stands for, commonest in PTT first
# Prefix lattice (char_ngram.PrefixLattice): each character typed as its
# whole syllable or its first symbol, scored by the n-gram and the typing
# model's per-character terms (CHAR_WHOLE). Abbreviated input is rarely one
# lexicon word, and the joins (joining.py) follow a few splits by
# frequency or the LM: in evals/typing_eval.py's styles first, lastfull and
# mixedT (seed 1), the target was no candidate at all for 30-55% of cases,
# and this lattice offers a quarter of those. Its best texts join the
# candidates: PREFIX_NBEST for abbreviated keys (that no split reads as whole
# syllables throughout), PREFIX_NBEST_SPELLED for the others (the
# whole-syllable lattice has texts too, and full input rarely needs these; 0
# skips the search for such keys, and its time). False leaves it out.
PREFIX_LATTICE = True
PREFIX_NBEST = 20
PREFIX_NBEST_SPELLED = 8
PREFIX_BEAM = 100  # partial texts it keeps per typed position
PREFIX_PER_WHOLE = 40  # characters a piece tries as their whole syllable, commonest in PTT first
PREFIX_PER_FIRST = 100  # and as their syllable's first symbol
# The lattices also read a character in its STANDALONE_READINGS, which
# reading_in_use leaves out by their share in words (誰 ㄕㄨㄟˊ, 和 ㄏㄢˋ,
# 呢 ㄋㄜ˙): 你是誰, 和狗.
LATTICE_STANDALONE_READINGS = True

# ------------------------------------------------------------ the typing model (typing_model.py)

# Typing model, for toneless input and candidates at cost 0: the LM score
# gains log P(keys | candidate), where
#   P = TYPED_IN_FULL · [every syllable typed whole]
#       + TYPED_BUT_LAST · [every syllable typed whole but the last
#         character's, typed by its first symbol (ㄓㄜㄍ for 這個)]
#       + (1 - TYPED_IN_FULL - TYPED_BUT_LAST) · Π over the characters of:
#         CHAR_WHOLE for a whole syllable of 2+ symbols, CHAR_PART for some
#         of its symbols, 1 - CHAR_WHOLE - CHAR_PART for its first symbol
#         only, and 1 for a syllable of one symbol (ㄦ, ㄗ, ㄚ), which
#         leaves no choice,
# taking the likeliest way the keys split into the candidate's readings: its
# pieces' for a text of 2+ characters (itself if a lexicon word, a learned
# phrase's own, else the lexicon's segmentation of it), each lexicon word of
# 2+ characters in one of its own readings; else, or if none of those
# spells the keys, its characters' (TypingModel.alignment). The second term is
# how the user types about 45% of their words of 2+ characters (the input
# method's log); without it the product alone gives such keys little, and a
# rival that reads them as whole syllables, the last of one symbol (ㄖ for
# 日, ㄙ for 斯), takes TYPED_IN_FULL and the first place. Such a last
# syllable counts as typed whole only, not for this term too, though its
# first symbol is all of it: the rival would keep the lead. A single
# character typed by its first symbol takes this term. 0 leaves it out.
# Of the user's own words typed "but last" (evals/personal_loo.py), 0.45 each
# instead of 0.5 and 0.3 ranked 12 of 1500 more first and 4 fewer, and of those
# typed in full 2 of 500 fewer; 0.1 and 0.8 did worse for both.
TYPED_IN_FULL = 0.45
TYPED_BUT_LAST = 0.45
# Fourth mixture component: a mostly-whole typist who casually drops a vowel/final
# on one or two characters mid-sentence (e.g. ㄇㄟㄧ for 沒有 inside a 10-char
# toneless sentence). Without this component, falling into the abbreviated-typist
# branch (CHAR_WHOLE=0.10) penalizes EVERY whole syllable by log(0.10) = -2.3 nats,
# creating a -20+ nat cliff that overrides a +12 nat LM preference.
TYPED_MOSTLY_FULL = 0.04
MOSTLY_FULL_WHOLE = 0.85
MOSTLY_FULL_FIRST = 0.12
MOSTLY_FULL_PART = 0.03
CHAR_WHOLE = 0.10
CHAR_PART = 0.05
# Reading prior, for the readings a candidate leaves open: those of its
# single characters (alone, or pieces of a learned phrase, a join, a lattice
# text), and of every character of a text whose pieces' readings do not
# spell the keys (銀行 typed ㄧㄣㄒㄧㄥ). A lexicon word of 2+ characters
# typed as one of its readings gets none, alone or as a piece: within the
# word the reading is known (的 in 目的 is ㄉㄧˋ, however rarely 的 alone
# is). Added with the typing model (and alone for input with tones, for
# candidates at cost 0): READING_PRIOR_WEIGHT · the log share, among the
# lexicon's words holding the character, of the reading each character was
# typed in (會 typed ㄎㄨㄞ: in 會計 only), add-λ smoothed by
# READING_PRIOR_SMOOTHING of the character's total and floored at
# READING_PRIOR_FLOOR.
READING_PRIOR_WEIGHT = 1.0
READING_PRIOR_FLOOR = -7.0
READING_PRIOR_SMOOTHING = 1e-3
ALIGNMENT_PRIOR_WEIGHT = 0.3  # its weight when choosing how the keys split into readings
ALIGNMENT_MEMO_LIMIT = 50000  # (word, typed keys) pairs whose alignment is remembered
# The readings a character has on its own, where its use in words points
# elsewhere: the prior gives each of them 0, every other reading
# log(STANDALONE_OTHER_SHARE). The first is its commonest on its own, the
# one evals/typing_eval.py's typist types. Three kinds belong here: particles (的
# alone is ㄉㄜ˙, though 目的 has ㄉㄧˋ; 了 is ㄌㄜ˙, though 了解 has
# ㄌㄧㄠˇ); characters whose reading alone differs from their commonest in
# words (爪 is ㄓㄨㄚˇ alone, ㄓㄠˇ in most of its words, 爪牙); and a
# second reading of the character itself, used in Taiwan, that the
# lexicon's words rarely spell (by its share in them its prior would be -5
# to -7): 和 ㄏㄢˋ (the Ministry of Education's dictionary gives it as the
# conjunction's 語音) and 誰 ㄕㄨㄟˊ (its 讀音). Not a reading only some
# words have (和 ㄏㄨㄛˋ, 和麵); nor 這 ㄓㄟˋ or 那 ㄋㄟˋ, which the
# dictionary gives as contractions of 這一 and 那一; nor 血 ㄒㄩㄝˋ, a 讀音
# too: at 0 it went above 雪 after 下, and above 學 after 上. Not 地: alone
# it is mostly ㄉㄧˋ, its commonest reading in words too, so its share
# already gives the particle ㄉㄜ˙ (慢慢地) little.
STANDALONE_READINGS = {
    "呢": ("ㄋㄜ˙",), "麼": ("ㄇㄜ˙",), "了": ("ㄌㄜ˙",), "著": ("ㄓㄜ˙",), "的": ("ㄉㄜ˙",),
    "嗎": ("ㄇㄚ˙",), "吧": ("ㄅㄚ˙",), "啊": ("ㄚ˙",), "喔": ("ㄛˉ",), "爪": ("ㄓㄨㄚˇ",),
    "得": ("ㄉㄜ˙",), "啦": ("ㄌㄚ˙",), "嘛": ("ㄇㄚ˙",), "哦": ("ㄛˊ",),
    "和": ("ㄏㄜˊ", "ㄏㄢˋ"), "誰": ("ㄕㄟˊ", "ㄕㄨㄟˊ"),
    "那": ("ㄋㄚˋ",), "哪": ("ㄋㄚˇ",),
}
STANDALONE_OTHER_SHARE = 0.02

# ------------------------------------------------------------ variant spellings

# Traditional characters that one Simplified character stands for, read
# alike (板/闆, 于/於, 里/裡/裏). Candidates that differ only by characters of
# one class are one word spelled two ways, which the LM (trained mostly on
# Simplified text) tells apart poorly: the word scores as its best spelling,
# and among the spellings the n-gram, at VARIANT_NGRAM_WEIGHT, decides.
# Hand-written; a fuller table would come from OpenCC's STCharacters.txt
# (rows with 2+ Traditional forms that share a reading in the lexicon). Every
# class here shares a toneless reading in it (吁籲, 种種, 術朮 do not, and
# were left out), and holds only characters in Big5, as no other is ever a
# candidate (is_traditional): 床牀, 群羣, 線綫 and 峰峯 would keep one, and
# were left out too.
VARIANT_CLASSES = (
    "板闆", "于於", "里裡裏", "周週賙", "臟髒", "后後", "只隻祇", "面麵", "干乾幹", "台臺檯颱",
    "占佔", "布佈", "制製", "准準", "系係繫", "松鬆", "游遊", "云雲", "發髮", "余餘", "向嚮",
    "志誌", "谷穀", "丑醜", "斗鬥", "范範", "划劃", "回迴", "伙夥", "几幾", "姜薑", "借藉",
    "克剋", "困睏", "霉黴", "蒙矇濛懞", "辟闢", "朴樸", "舍捨", "涂塗", "團糰", "喂餵", "咸鹹",
    "須鬚", "郁鬱", "御禦", "愿願", "岳嶽", "折摺", "征徵", "症癥", "致緻", "朱硃", "筑築",
    "鐘鍾", "表錶", "采採", "升昇陞", "托託", "卷捲", "杯盃", "注註", "仆僕", "曲麴", "家傢",
    "彩綵", "沖衝", "丰豐", "刮颳", "胡鬍", "匯彙", "獲穫", "飢饑", "盡儘", "歷曆", "簾帘",
    "了瞭", "彌瀰", "蔑衊", "千韆", "秋鞦", "确確", "灑洒", "體体", "萬万", "嘗嚐", "煙菸",
    "跡蹟", "污汙", "欲慾", "佑祐", "贊讚", "扎紮",
)
VARIANT_NGRAM_WEIGHT = 1.0
# Each class's characters -> its first: candidates that map alike are variants.
VARIANT_CANONICAL = str.maketrans({ch: cls[0] for cls in VARIANT_CLASSES for ch in cls[1:]})

# ------------------------------------------------------------ the text after the cursor

# Right context: the text after the cursor, when the user types in the
# middle of a sentence (the front end sends up to 10 characters of it). Only
# the Chinese characters right after the cursor count, at most
# RIGHT_CONTEXT_CHARS of them (Session.set_after): none when it starts with
# punctuation, a space or Latin text. Without it, ranking is as before.
RIGHT_CONTEXT_CHARS = 6
# With n-gram fusion, a Chinese candidate's LM score also gains
# RIGHT_NGRAM_WEIGHT · the n-gram's log-probability of the first
# RIGHT_NGRAM_CHARS characters after the cursor following the candidate (and
# the context before it), in NgramFusion.adjustments, beside NGRAM_WEIGHT's term:
# how well the candidate joins what follows. The same log-probability counts
# among variant spellings (裡面 over 里面). 0 leaves it out. Tuned on
# typing_eval --edit, seed 1, 100 cases per set, styles full, first and
# butlast: of 0.3, 0.6 and 1.0, 0.6 ranked the most targets first; 1
# character after the cursor did worse than 2. On the held-out seed 0 (150
# cases per set) it moved 48 targets into first place and 18 out of it, against 0 (sign
# test p = 0.0003), with no measurable cost per keystroke.
RIGHT_NGRAM_WEIGHT = 0.6
RIGHT_NGRAM_CHARS = 2
# After ranking, the first RIGHT_LM_TOP candidates are ranked again among
# themselves, each with its score plus RIGHT_LM_WEIGHT · the LM's log P(the
# first RIGHT_LM_CHARS characters after the cursor | context + candidate)
# (LmScores.right_logps); the rest keep their order. It costs a tree pass
# over the text after the cursor for each of them on every keystroke, and
# beyond page one (EXACT_TOP) the exact scores of those still bounded. 0
# leaves it out. Tuned with llama.cpp on a Colab A100 (colab/README.md): on
# typing_eval --edit --seed 1, weight 1 beat 0.5 and 2 (about +36 net
# targets moved into first place, against +26 and +21), and top 8 beat 4
# and 16 by a little. On the held-out seed 0 (300 cases per set) top 8 at
# weight 1 moved 101 targets into first place and 32 out of it, against 0
# (sign test p = 1.6e-9), most when only the first symbol of each character
# is typed (+5 to +7 points), for about 25-30 ms more per keystroke at the
# median on that GPU.
RIGHT_LM_TOP = 8
RIGHT_LM_WEIGHT = 1.0
RIGHT_LM_CHARS = 4

# v0.3 learned monotonic ranking head (A0829 local MLX NDCG@4 + A0615 verified + A0572 + piece-level personal features)
V03_RANKING = True
V03_RERANK_TOP = 8
V03_LGBM_WEIGHT = 0.08
# Cold-start quadratic personal unigram term (`V03_UNI_COLD_BONUS * uni_rate^2` in nats).
# Strictly monotone in uni_rate: contributes < 0.002 nats in steady-state personal models
# (uni_rate <= 0.03, zero drift on personal_1000) while adding +1.70 nats at uni_rate = 1.0
# so 5x empty-context commits lift 2-key #4 candidates to #1 on sharper Zhiyin-2.1 logits.
V03_UNI_COLD_BONUS = 1.70

# Context-aware default gender-neutral pronoun preference: prefer 他 over 她 and
# 你 over 妳 when neither context nor PersonalModel indicates 她/妳.
PRONOUN_PREFER_DEFAULT = True
PRONOUN_DEFAULT_NATS = 0.35

# Plan C: Slot-preserving traditional single-character ordering ONLY when the
# user explicitly types a complete toned single syllable (`has_tone(typed)`)
# with no CJK left context. Preserves 0/224 untoned 2-key abbreviation drift,
# 0/92 VARIANT_CLASSES flips, 0 cross-page personalization slot pollution, and
# works identically when COMMIT_TOP == 0.
SINGLE_CHAR_POLISH = True
SINGLE_CHAR_LM_WEIGHT = 0.20
SINGLE_CHAR_OCC_WEIGHT = 0.80
SINGLE_CHAR_KEYS_WEIGHT = 1.15

# Fast 1-pass right-context homophone polish on whole sentences (>= 6 chars):
# rescues single-character left-context beam drops (漁業 vs 與業, 前綴 vs 前追,
# 直潭 vs 之潭, 族人 vs 組人, 威斯特法倫 vs 維斯特法倫) in one batched
# score_tree pass (~2.5 ms; 0 ms on everyday 2-5 char phrases).
HOMOPHONE_POLISH = True
HOMOPHONE_POLISH_MIN_CHARS = 6
HOMOPHONE_POLISH_POS = 5
HOMOPHONE_POLISH_PER_POS = 3
HOMOPHONE_POLISH_MARGIN = 0.8

# ------------------------------------------------------------ v0.7.0 upgrades (ablatable)

# Pillar 1: Exact Bayes BPE cross-commit token healing when context ends on a
# CJK token that merges with the candidate into a multi-char BPE token
# (e.g. 眼+睛 -> [眼睛], 同+時 -> [同時], 為+重 -> [為重]).
BPE_TOKEN_HEALING = True

# Pillar 2: Context-aware short English boost (allow curated English words at
# cost 0 when context ends in space/ASCII even if Zhuyin collides, support
# `--flag` CLI flags, and keep low-cost ASCII escape hatch).
CONTEXT_ENGLISH_BOOST = True

# Pillar 3: Surprise-gated adjacent-key typo rescue (fuzzy.py) and cross-boundary
# initial-final reorder rescue (reorder.py, e.g. ㄗㄇㄣ -> 怎麼, ㄩㄑㄝㄕㄇㄣ -> 缺什麼).
SURPRISE_TYPO_RESCUE = True
SURPRISE_FUZZY_THRESHOLD = -5.8
FUZZY_SURPRISE_PENALTY = 5.5

# Pillar 5: Exact-syllable vs partial-abbreviation prior calibration on mixed
# partial-tone inputs (ㄋㄧㄍㄞˇㄏㄠ -> 你改好 vs 年改好, ㄉㄧˋㄙㄗㄨ -> 第四組 vs 第三組).
EXACT_SYLLABLE_PRIOR = True
MIXED_TONE_PART_PENALTY = 1.2
MIXED_TONE_FIRST_PENALTY = 0.7
