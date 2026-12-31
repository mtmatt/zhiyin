"""The Engine: owns one of each part and passes changes between them."""

from collision_stats import TONE1

from . import ngram, ranking, tuning
from .backend import load_lm
from .candidates import CandidateSearch
from .copied import CopiedWords
from .english import load_english, load_english_dict
from .joining import LmJoiner
from .lexicon import Lexicon
from .lm_scores import LmScores
from .on_screen import OnScreenWords
from .packs import PackWords, enabled_packs, load_packs
from .paths import LM_ID, MESSAGES
from .precompute import Precomputer
from .session import Session
from .user_words import with_custom_words
from .v03_ranker import V03Ranker
from .zhuyin import category


def _strip_trailing_space_delimiter(symbols, raw_keys=None):
    """Strip a trailing Space (`ˉ`) immediately after a tone mark (e.g.
    `ㄋㄧㄅㄨㄏㄨㄟㄓˇㄨㄤˋˉ`, `ㄐㄧㄣˉㄊㄧㄢˉˉ`). A tone cannot follow a tone
    in Mandarin, so the trailing `ˉ` is unambiguously a space delimiter typed
    before an English word or before committing/switching; stripping it keeps
    the Chinese candidates populated instead of flashing empty or dumping raw
    Zhuyin on commit."""
    if len(symbols) >= 2 and symbols[-1] == TONE1 and category(symbols[-2]) == 3:
        n = len(symbols)
        while n >= 2 and symbols[n - 1] == TONE1 and category(symbols[n - 2]) == 3:
            n -= 1
        symbols = symbols[:n]
        if raw_keys is not None and len(raw_keys) >= n:
            raw_keys = raw_keys[:n]
    return symbols, raw_keys


class Engine:
    """What the daemon and the evaluations use. Not safe to call from two
    threads at once, except load_ngram()."""

    def __init__(self, personal, model_id=LM_ID, use_lm=True,
                 top_k=50, weights=tuning.MIXTURE_WEIGHTS, mlx_cache_mb=tuning.MLX_CACHE_MB,
                 exact_top=tuning.EXACT_TOP, swaps=True, quantize_bits=tuning.QUANTIZE_BITS,
                 prefix_budget=tuning.PREFIX_BUDGET, ngram_fusion=True, fuzzy=True, packs=()):
        """top_k, weights: see ranking.py; exact_top: how many leading
        candidates get exact LM scores (None: all); swaps: also offer words
        found by swapping two adjacent keys; quantize_bits: MLX weight
        quantization (default 4, None for full precision); prefix_budget: cap
        on token prefixes evaluated per keystroke before a second pass (None:
        no cap); ngram_fusion: with the LM, rank with the PTT n-gram too (see
        NGRAM_WEIGHT; loaded here, or later by load_ngram and attach_ngram
        when the LM is), and search wider for abbreviated input (its
        lattices, LM_BEAM_ABBREVIATED). False, or no n-gram file, ranks
        exactly as without it; fuzzy: rescue mistyped input (fuzzy.py);
        packs: ids of the domain packs to use (packs.py), none unless asked:
        the daemon passes the user's, enabled_packs()."""
        self.top_k = top_k
        self.weights = weights
        self.exact_top = exact_top
        self.swaps = swaps
        self.prefix_budget = prefix_budget
        self.ngram_fusion = ngram_fusion
        self.fuzzy = fuzzy

        self.personal = personal
        self.lexicon = Lexicon(personal)
        self._pack_words = load_packs(packs) if packs else PackWords({}, {})
        self._custom_used = {}  # the user's words (UserWords.custom) the lexicon has now
        if packs or personal.words.custom:
            self._give_lexicon_added_words()
        self.session = Session(self.lexicon, personal, self._context_changed)
        self.copied = CopiedWords(self.lexicon)
        self.on_screen = OnScreenWords(self.lexicon.segment)
        self.v03 = V03Ranker(self.lexicon)
        self._last_copy_scores = {}
        self.english = load_english(MESSAGES)  # {lowercase: form} the user's terms
        self.english_dict = load_english_dict()
        self.pieces = {}  # candidate of the latest ranking -> the words it joins
        # With an LM (attach_lm); the n-gram's fusion needs one too.
        self.lm = self.scores = self.joiner = self._precomputer = None
        self._fusion = None
        if use_lm:
            lm = load_lm(model_id, mlx_cache_mb, quantize_bits=quantize_bits)
            self.attach_lm(lm)
            lm.warmup_tree()
            if tuning.DAG_WHOLE_SYLLABLE:
                self.joiner._ensure_dag_index()
            self.attach_ngram(self.load_ngram())

    # ------------------------------------------------------------ parts loaded later

    def attach_lm(self, lm):
        """Start ranking with `lm` (loaded after the engine started serving)."""
        self.lm = lm
        self.scores = LmScores(lm)
        self.joiner = LmJoiner(self.lexicon, lm)
        self._precomputer = Precomputer(self.lexicon, self.personal, lm)
        self._context_changed(None)

    def load_ngram(self):
        """What attach_ngram takes (under a second), or None when ngram_fusion
        is off or the n-gram's file is missing. The daemon calls it off its
        lock."""
        return ngram.load_parts(self.lexicon) if self.ngram_fusion else None

    def attach_ngram(self, parts):
        """Start n-gram fusion with `parts` (from load_ngram; None: nothing);
        it takes effect once there is an LM too."""
        if parts is not None:
            self._fusion = ngram.NgramFusion(parts, self.lexicon)
            self._fusion.set_context(self.context)

    @property
    def fusion(self):
        """The NgramFusion ranking uses: None without the n-gram, or without
        the LM whose scores it adjusts."""
        return self._fusion if self.lm is not None else None

    # ------------------------------------------------------------ domain packs

    def reload_packs(self, ids=None):
        """Use the domain packs `ids` (None: those turned on in CONFIG), read
        from disk again, instead of those in use."""
        self.use_pack_words(load_packs(enabled_packs() if ids is None else ids))

    def use_pack_words(self, words):
        """reload_packs with the words already read (load_packs), which the
        daemon does off its lock."""
        self._pack_words = words
        self._replace_added_words()

    def _give_lexicon_added_words(self):
        """Have the lexicon know the packs' words and the user's own."""
        custom = self.personal.words.custom
        self.lexicon.use_packs(with_custom_words(self._pack_words, custom))
        self._custom_used = dict(custom)

    def _replace_added_words(self):
        """The packs' or the user's words changed: tell the lexicon, and what
        was made from it."""
        self._give_lexicon_added_words()
        self.on_screen.use_segmenter(self.lexicon.segment)
        if self.joiner is not None and tuning.DAG_WHOLE_SYLLABLE:
            self.joiner._ensure_dag_index()  # now, not on the next key
        # What was scored for the words before would still decide which others
        # get scored: nothing of a pack turned off may linger.
        self.forget_scores()

    # ------------------------------------------------------------ ranking

    def rank(self, symbols, raw_keys=None):
        """Ranked candidates for the typed symbols (a list), and timings in ms:
        {'total', 'lm', 'scored'}."""
        symbols, raw_keys = _strip_trailing_space_delimiter(symbols, raw_keys)
        return ranking.rank(self, symbols, raw_keys=raw_keys)

    def candidates(self, symbols, raw_keys=None):
        """{candidate: cost} (CandidateSearch), unranked, without the words
        the user blocked."""
        symbols, raw_keys = _strip_trailing_space_delimiter(symbols, raw_keys)
        search = CandidateSearch(self, symbols, raw_keys=raw_keys)
        self.pieces = search.pieces
        self._last_abbreviated = search.abbreviated
        for word in self.personal.words.blocked:
            search.costs.pop(word, None)
        return search.costs

    def boost_text(self, text, ttl=tuning.BOOST_TTL):
        """Offer the names and rare words of `text`, just copied, first for
        `ttl` seconds."""
        self.copied.add_text(text, ttl)

    def set_screen_text(self, text):
        """The text above the text field now being typed in ("": none, or
        unknown), whose words rank higher for a while (on_screen.py)."""
        self.on_screen.set_text(text)
        self.v03.set_screen_text(text)

    def precompute_after_context(self, k=16):
        return self._precomputer.after_context(k) if self.lm else 0

    def precompute_for_symbol(self, symbol, k=tuning.PRECOMPUTE_PREFIXES):
        return self._precomputer.for_symbol(symbol, k) if self.lm else 0

    def precompute_for_candidates(self, candidates, k=16):
        return self._precomputer.for_candidates(candidates, k) if self.lm else 0

    # ------------------------------------------------------------ what changes a ranking

    def _context_changed(self, added):
        """The session's context changed: `added` at its end, or None if it is
        another one."""
        self.forget_scores()
        if self.lm and added is None:
            self.lm.reset(self.context[-tuning.CLIENT_CONTEXT_CHARS:])
        elif self.lm:
            self.lm.feed(added)

    def forget_scores(self):
        """Forget everything remembered for the context."""
        if self.lm:
            self.scores.forget()
            self.joiner.forget()
        if self._fusion is not None:
            self._fusion.set_context(self.context)

    def counts_changed(self):
        """The personal counts changed other than by a commit: another
        machine's were merged into them, or the user added, blocked or had
        forgotten a word."""
        if self.personal.words.custom != self._custom_used:
            self._replace_added_words()
        self.lexicon.drop_forgotten_phrases()
        self.lexicon.index_learned_phrases()
        self.lexicon.counts_changed()

    # ------------------------------------------------------------ the session

    def commit(self, word, symbols=None):
        """Commit a candidate: it becomes context, and its words are learned.
        With `symbols`, the Zhuyin it was typed as, that choice is recorded
        too, so it ranks first for them next time (the daemon passes them
        only for a word that was not ranked first: the picks stay few)."""
        self.session.commit(word, self._pieces_of(word), symbols)

    def _pieces_of(self, word):
        """The lexicon words a committed candidate is learned as."""
        if word not in self.readings and word in self.pieces:  # joined in the latest ranking
            return self.pieces[word]
        if word in self.readings or self.lexicon.is_phrase(word):
            return self.lexicon.cut(word)
        return (word,)  # an English term, or a word no ranking joined

    def commit_english(self, text):
        self.session.commit_english(text)

    def commit_text(self, text):
        self.session.commit_text(text)

    def undo(self):
        return self.session.undo()

    def set_context(self, text, after=None, deleted=None):
        return self.session.set_context(text, after, deleted)

    def set_after(self, after):
        self.session.set_after(after)

    def observe_context(self, text, cut=None):
        self.session.observe_context(text, cut)

    @property
    def context(self):
        return self.session.context

    @property
    def after(self):
        return self.session.after

    @property
    def history(self):
        return self.session.history

    @property
    def prev(self):
        return self.session.prev

    @prev.setter
    def prev(self, word):
        self.session.prev = word

    @property
    def readings(self):
        return self.lexicon.readings

    @property
    def occ(self):
        return self.lexicon.occ
