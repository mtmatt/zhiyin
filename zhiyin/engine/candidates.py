"""What the typed symbols may mean: every candidate, and how well it matches."""

import math

from char_ngram import toneless

from . import tuning
from .english import PHRASE_BASE_WORDS, is_known_english_word, match_english_string
from .joining import JoinJob, join_by_frequency
from .mixed import mixed_candidates, symbols_to_raw_keys
from .reorder import reorder_variants
from .zhuyin import KEY_OF, category, has_tone, segmentations

JOINED_SPLITS = 16  # splits that words are joined for


class CandidateSearch:
    """The candidates for one input, once made:

    costs: {candidate: cost} over every way to split the symbols into
        characters. Cost = the split's cost (see segmentations) + 1 if a
        symbol had to be skipped to match, + SWAP_COST if two adjacent keys
        had to be swapped; lower cost ranks first, ranking.py orders within
        a cost.
    pieces: {candidate found by joining: the lexicon words it joins}.

    Each _add_ method is one source of candidates, in the order of __init__;
    one found by several keeps its lowest cost, of equals the first (but an
    English term gets _add_english's).
    """

    def __init__(self, engine, symbols, raw_keys=None, allow_mixed=True):
        self.engine = engine  # read only
        self.lexicon = engine.lexicon
        self.symbols = symbols
        self.raw_keys = raw_keys if raw_keys is not None else symbols_to_raw_keys(symbols)
        self.typed = "".join(symbols)
        self.splits = (
            segmentations(symbols, valid_groups=self.lexicon.syllable_subseqs)
            if all(s in KEY_OF for s in symbols)
            else []
        )
        # Keys that no split reads as whole syllables throughout: an
        # abbreviation, or a syllable typed in full but not finished yet.
        # With the n-gram, they get the wider searches (LM_BEAM_ABBREVIATED,
        # PREFIX_NBEST).
        self.abbreviated = not any(
            all(toneless(group) in self.lexicon.syllables for group in groups) for groups, _ in self.splits
        )
        self.costs = {}
        self.pieces = {}
        self._add_words()
        spelled_word = 0 in self.costs.values()
        has_lexicon_word = any(c <= 1 for c in self.costs.values())
        self._english_phrase = self._add_english_phrases(has_lexicon_word) if allow_mixed else False
        self._mixed = self._add_mixed() if allow_mixed else False
        self._add_joins()
        if engine.swaps and not self._english_phrase and all(s in KEY_OF for s in self.symbols):
            self._add_swapped()
        if engine.fusion is not None and not (self._english_phrase and len(symbols) >= 8):
            if not has_tone(symbols):
                self._add_lattice_texts(engine.fusion)
            elif (not self.costs or self.abbreviated) and engine.fusion.prefix_lattice is not None:
                self._add_toned_prefix_lattice_texts(engine.fusion)
        self._add_english(spelled_word)
        self._add_copied()
        self._add_v03_copy_spans()

    def _add_v03_copy_spans(self):
        v03 = getattr(self.engine, "v03", None)
        if not tuning.V03_RANKING or v03 is None or not v03.ready:
            self.engine._last_copy_scores = {}
            return
        matched = v03.copy_matches(self.engine, self.splits)
        fusion = self.engine.fusion
        verified = {}
        for span, sc in matched.items():
            if fusion is not None and not fusion.typing.can_spell(span, self.typed):
                continue
            verified[span] = sc
            pieces = None if span in self.lexicon.readings else self.lexicon.cut(span)
            self._offer(span, 0, pieces)
        self.engine._last_copy_scores = verified

    def _offer(self, word, cost, pieces=None):
        if cost < self.costs.get(word, math.inf):
            self.costs[word] = cost
            if pieces:
                self.pieces[word] = pieces

    def _add_words(self):
        """Lexicon words and learned phrases."""
        for groups, split_cost in self.splits:
            for word, quality, _ in self.lexicon.match(groups):
                self._offer(word, split_cost + quality)

    def _add_joins(self):
        """Several words joined: by frequency for the first splits, and by the
        LM for the likely ones of those (or unified exact phonetic-DAG for
        whole-syllable inputs)."""
        dag_used = False
        fewest = min((len(groups) for groups, _ in self.splits), default=0)
        if (
            tuning.DAG_WHOLE_SYLLABLE
            and not has_tone(self.symbols)
            and fewest >= tuning.LM_MIN_GROUPS
            and not (self._english_phrase and len(self.symbols) >= 6)
            and self.engine.joiner is not None
            and self.engine.joiner.lm.has_tree_kernel()
        ):
            has_whole_dag = False
            if not self.abbreviated:
                dag_joins = self.engine.joiner.dag_join(
                    self.typed, False, tuning.DAG_BEAM, tuning.DAG_KEEP, fusion=self.engine.fusion
                )
                if dag_joins:
                    has_whole_dag = True
                    for text, pieces, quality in dag_joins:
                        if text in self.lexicon.readings:
                            own = self.lexicon.readings_of(text)
                            spelled = any("".join(map(toneless, r)) == self.typed for r in own)
                            if not spelled:
                                quality += 1
                        self._offer(text, quality, pieces)

            has_butlast_dag = False
            # Standalone initials/medials (`ㄕ`, `ㄧ`, `ㄨ`, `ㄩ`) parse as whole syllables
            # so `dag_join` succeeds, yet may also start an unfinished final syllable
            # (e.g. `ㄉㄢㄧㄍㄨㄤㄕ` -> `單一光束`); run `dag_join_butlast` alongside it.
            last_starts_syllable = bool(self.symbols) and category(self.symbols[-1]) in (0, 1)
            # Skip inputs with a likely pure first-symbol split (e.g. `ㄓㄕㄎ`, `ㄅㄨㄨㄍ`):
            # they belong to `_joined_by_lm`'s wider 16/16 first-symbol beam, not `butlast`.
            if (
                tuning.DAG_BUT_LAST
                and (not has_whole_dag or last_starts_syllable)
                and not any(
                    likely_split(groups, fewest) and all(len(g) == 1 for g in groups)
                    for groups, _ in self.splits[:JOINED_SPLITS]
                )
            ):
                bl_joins = self.engine.joiner.dag_join_butlast(
                    self.typed, False, tuning.DAG_BEAM, tuning.DAG_KEEP, fusion=self.engine.fusion
                )
                if bl_joins:
                    has_butlast_dag = True
                    fusion = self.engine.fusion
                    for text, pieces, quality in bl_joins:
                        if text in self.lexicon.readings:
                            can_spell = fusion is None or fusion.typing.can_spell(text, self.typed)
                            if not can_spell:
                                quality += 1
                        self._offer(text, quality, pieces)

            dag_used = has_whole_dag or has_butlast_dag

        splits = [split for split in self.splits[: (4 if dag_used else JOINED_SPLITS)] if len(split[0]) >= 2]
        by_lm = {} if dag_used else self._joined_by_lm(splits)
        for groups, split_cost in splits:
            for text, pieces, quality in by_lm.get(groups, []) + join_by_frequency(self.lexicon, groups):
                # A lexicon word joined from pieces read some other way (不 +
                # 會 read ㄎㄨㄞˋ, for ㄅㄨㄎ) is not that word as typed: one
                # tier down. Unless only the tones differ (這個 is ㄓㄜˋ ㄍㄜ˙
                # in the lexicon; ㄓㄍㄜˋ means it all the same).
                if text in self.lexicon.readings and not self.lexicon.reads_as_toned(groups, text):
                    quality += 1
                self._offer(text, split_cost + quality, pieces)

    def _joined_by_lm(self, splits):
        """{groups: LmJoiner's joins} for the first LM_SPLITS likely splits."""
        if self._english_phrase and len(self.symbols) >= 6:
            return {}
        joiner = self.engine.joiner
        if joiner is None or not joiner.lm.has_tree_kernel():
            return {}
        wider = self.engine.fusion is not None and self.abbreviated
        fewest = min((len(groups) for groups, _ in self.splits), default=0)
        # For 2-character toned whole-syllable inputs (e.g. `ㄅㄧˋㄕㄨˉ` -> `必輸`),
        # tones already separate homophones like `剪面` vs `見面`, so let `LmJoiner`
        # cover OOV 2-character phrases that `join_by_frequency`'s beam=4/keep=6 drops.
        min_groups = (
            min(tuning.LM_MIN_GROUPS, 2)
            if (has_tone(self.symbols) and not self.abbreviated)
            else tuning.LM_MIN_GROUPS
        )
        jobs = {}
        for groups, _ in splits:
            if len(jobs) == tuning.LM_SPLITS:
                break
            if len(groups) < min_groups or not likely_split(groups, fewest):
                continue
            beam, keep = tuning.LM_BEAM, tuning.LM_KEEP
            # Past this, spelled-out words only: the wider beam is for abbreviations.
            whole = len(groups) > tuning.LM_MAX_ABBREVIATED_GROUPS
            if wider and not whole:
                all_first_symbol = all(len(g) == 1 for g in groups)
                if tuning.LM_BEAM_ABBREVIATED:
                    beam = tuning.LM_BEAM_ABBREVIATED
                elif all_first_symbol and tuning.LM_BEAM_FIRST_SYMBOL:
                    beam = tuning.LM_BEAM_FIRST_SYMBOL
                if tuning.LM_KEEP_ABBREVIATED:
                    keep = tuning.LM_KEEP_ABBREVIATED
                elif all_first_symbol and tuning.LM_KEEP_FIRST_SYMBOL:
                    keep = tuning.LM_KEEP_FIRST_SYMBOL
            jobs[groups] = JoinJob(groups, beam, keep, whole)
        return dict(zip(jobs, joiner.join(list(jobs.values())))) if jobs else {}

    def _add_swapped(self):
        """Words matching the keys with two adjacent ones swapped or
        intra-syllable symbols reordered, one tier down: typed in the wrong
        order (ㄧㄐ for ㄐㄧ, ㄇ˙ㄣ for ㄇㄣ˙, ㄉˋㄧㄢ for ㄉㄧㄢˋ, ㄇㄨ for ㄨㄇ)."""
        symbols = self.symbols
        if len(symbols) > self.lexicon.max_word_symbols():
            return
        # Multi-word sentences (> 12 keys) that already have valid cost-0
        # candidates don't need O(N) single-lexicon-word adjacent swaps on
        # every keystroke (multi-word out-of-order recovery runs in reorder.py).
        if len(symbols) > 12 and any(c == 0 for c in self.costs.values()):
            return
        valid = self.lexicon.syllable_subseqs
        for i in range(len(symbols) - 1):
            if symbols[i] == symbols[i + 1]:
                continue
            swapped = symbols[:i] + [symbols[i + 1], symbols[i]] + symbols[i + 2:]
            for groups, split_cost in segmentations(swapped, limit=16, valid_groups=valid):
                for word, quality, _ in self.lexicon.match(groups):
                    self._offer(word, split_cost + quality + tuning.SWAP_COST)
        for groups, _, _, _ in reorder_variants(symbols, self.lexicon):
            for word, quality, _ in self.lexicon.match(groups):
                self._offer(word, quality + tuning.SWAP_COST)

    def _add_lattice_texts(self, fusion):
        """The n-gram's best readings of toneless keys, as texts of 2+
        characters (single ones are found above already): typed in full, the
        text is often no lexicon word, and the joins follow a few splits by
        frequency or the LM, which misses Taiwanese phrasing."""
        # As whole syllables. A lexicon word or learned phrase none of whose
        # own readings spells the keys is that text read some other way
        # (銀行, ㄧㄣˊㄏㄤˊ, for ㄧㄣㄒㄧㄥ): one tier down, as for the joins.
        for _, text in fusion.lattice.nbest(self.typed, tuning.NGRAM_NBEST):
            if len(text) < 2:
                continue
            own = self.lexicon.readings_of(text)
            spelled = not own or any("".join(map(toneless, reading)) == self.typed for reading in own)
            self._offer(text, 0 if spelled else 1, None if own else self.lexicon.cut(text))
        # But for the last character, by its first symbol: how many words are
        # typed, which the search below knows no more likely than any other
        # mix.
        if tuning.BUT_LAST_NBEST > 0:
            for _, text in fusion.lattice.nbest_but_last(self.typed, tuning.BUT_LAST_NBEST):
                if len(text) >= tuning.BUT_LAST_MIN_CHARS:
                    self._offer_lattice_text(fusion, text)
        # With characters typed as their first symbol too (PREFIX_LATTICE):
        # abbreviated input is rarely a word or a join found above. Long
        # whole-syllable inputs (>= 12 symbols) are already covered by dag_join
        # and the whole-syllable / but-last lattices above; running the wider
        # prefix lattice over them adds 1M+ dict lookups on CPU with no benefit.
        if not self.abbreviated and len(self.typed) >= 12:
            return
        k = tuning.PREFIX_NBEST if self.abbreviated else tuning.PREFIX_NBEST_SPELLED
        if fusion.prefix_lattice is None or k <= 0:
            return
        for _, text in fusion.prefix_lattice.nbest(self.typed, k):
            if len(text) >= 2:
                self._offer_lattice_text(fusion, text)

    def _add_toned_prefix_lattice_texts(self, fusion):
        """When the user types an abbreviated/mixed sentence and adds one or
        more tone marks (e.g. ㄒㄧㄢㄗㄧㄥㄍㄧㄐㄅㄨㄏㄨㄟㄕㄢˇ), query the
        toneless prefix lattice and keep only candidates whose readings honor
        every typed tone mark."""
        plain = toneless(self.typed)
        k = tuning.PREFIX_NBEST if self.abbreviated else tuning.PREFIX_NBEST_SPELLED
        if not plain or k <= 0:
            return
        for _, text in fusion.prefix_lattice.nbest(plain, k):
            if len(text) < 2 or text in self.costs:
                continue
            al = fusion.typing.alignment(text, self.typed)
            if al is not None and al.part == 0:
                pieces = None if self.lexicon.readings_of(text) else self.lexicon.cut(text)
                self._offer(text, 0, pieces)

    def _offer_lattice_text(self, fusion, text):
        """A text of abbreviated keys. Its characters may be read in any
        reading, so it comes in at cost 0 only if its own readings can be
        typed so (can_spell), else one tier down. A text found before keeps
        its cost, which counts symbols skipped inside a syllable
        (Lexicon.match) that can_spell lets by."""
        if text in self.costs:
            return
        pieces = None if self.lexicon.readings_of(text) else self.lexicon.cut(text)
        self._offer(text, 0 if fusion.typing.can_spell(text, self.typed) else 1, pieces)

    def _add_english_phrases(self, has_lexicon_word):
        """Multi-word English phrases, CLI commands, and hyphen/slash/dot
        technical strings typed without switching out of Zhuyin."""
        if not all(s in KEY_OF for s in self.symbols):
            return False
        matched = match_english_string(self.engine, self.symbols, self.splits, has_lexicon_word)
        for text, cost in matched:
            if cost < self.costs.get(text, math.inf):
                self.costs[text] = cost
        return bool(matched)

    def _add_mixed(self):
        """Space-delimited mixed Chinese-English sentences with automatic Pangu
        spacing and exact Shift-case / dynamic-domain support."""
        if not getattr(tuning, "MIXED_CODE_SWITCHING", True):
            return False
        matched = mixed_candidates(self.engine, self.raw_keys)
        for text, cost in matched:
            if cost < self.costs.get(text, math.inf):
                self.costs[text] = cost
        return bool(matched)

    def _add_english(self, spelled_word):
        """The same keys read as letters: one of the user's English terms. A
        term of 3+ letters goes first (a Chinese abbreviation rarely spells
        one); a 2-letter one (md) competes at the best cost and the LM
        decides (n-gram fusion leaves its score alone: adjustments()).

        Else a general English word, if no lexicon word is typed as is
        (`spelled_word`): the user forgot to switch, and the LM picks genuine
        English over the Chinese joins at the same cost."""
        if not all(s in KEY_OF for s in self.symbols):
            return
        letters = "".join(KEY_OF[s] for s in self.symbols)
        if not (letters.isascii() and letters.isalnum()):
            return
        term = self.engine.english.get(letters) or self.engine.personal.english_form(letters)
        if term:
            self.costs[term] = -1 if len(letters) >= 3 else 0
        elif (
            tuning.ENGLISH_FALLBACK
            and len(letters) >= 3 and letters.isalpha()
            and letters not in self.costs
        ):
            ctx = self.engine.context
            ctx_en = bool(ctx) and (ctx[-1] in " /(-[=" or ("A" <= ctx[-1] <= "Z") or ("a" <= ctx[-1] <= "z"))
            if not spelled_word and is_known_english_word(letters, self.engine.english_dict):
                self.costs[letters] = 0
            elif getattr(tuning, "CONTEXT_ENGLISH_BOOST", False) and letters in PHRASE_BASE_WORDS:
                # Pillar 2: When left context signals English (trailing space / ASCII)
                # or on 4+ letter keys that have no whole-syllable Chinese parse,
                # allow curated English words to compete at cost 0 (LM decides).
                if ctx_en or (len(letters) >= 4 and self.abbreviated):
                    self.costs[letters] = 0

    def _add_copied(self):
        for word, cost in self.engine.copied.matches(self.splits).items():
            self._offer(word, cost)


def likely_split(groups, fewest):
    """Whether the LM should join words for this split: one with the fewest
    characters, or one more where a character is a lone medial right after a
    lone initial (ㄨㄛ|ㄇ|ㄧ|ㄑ, 我們以前). Without tones every split costs the
    same, and joins on the others (ㄐㄧ|ㄢ|ㄇㄧㄢ or ㄐ|ㄧㄢ|ㄇㄧㄢ for 見面)
    only cost time and push real words down."""
    if len(groups) == fewest:
        return True
    return len(groups) == fewest + 1 and any(
        len(before) == 1 and category(before) == 0 and len(group) == 1 and category(group) == 1
        for before, group in zip(groups, groups[1:])
    )
