//! What the typed symbols may mean: every candidate, and how well it matches.
//! Port of `zhiyin/engine/candidates.py`.

use std::borrow::Cow;
use std::collections::HashMap;
use std::rc::Rc;

use crate::adapters::{CountedLexicon, EngineTerms};
use crate::english::{
    is_known_english_word, is_short_tech_token, match_english_string, UserTerms, WordSet,
    KNOWN_EXTENSIONS, PHRASE_BASE_WORDS, TECH_WORDS,
};
use crate::joining::{join_by_frequency, Join, JoinJob, JoinSources, LmJoiner};
use crate::joining::{JOIN_BEAM, JOIN_KEEP};
use crate::lexicon::Lexicon;
use crate::lm_scores::ContextLm;
use crate::mixed::{mixed_candidates, symbols_to_raw_keys, MixedHost};
use crate::ngram::NgramFusion;
use crate::personal::{toneless, PersonalModel};
use crate::reorder::{reorder_variants, VARIANT_LIMIT};
use crate::session::CopiedWords;
use crate::tuning::Tuning;
use crate::v03_ranker::V03Ranker;
use crate::zhuyin::{category, has_tone, key_of, segmentations, INITIAL, MEDIAL};

/// Splits that words are joined for.
pub const JOINED_SPLITS: usize = 16;
/// The same where [`LmJoiner::dag_join`] has joined words for every split.
const JOINED_SPLITS_AFTER_DAG: usize = 4;
/// Splits looked at: of the keys, and of the keys with two swapped.
const SPLITS: usize = 256;
const SWAPPED_SPLITS: usize = 16;

/// Keys split into characters, and the split's cost.
type Split = (Vec<String>, i32);

// ---------------------------------------------------------------- the engine

/// What the search reads of the engine. Its memos change, nothing else does.
pub struct CandidateSources<'a> {
    pub lexicon: &'a Lexicon,
    pub personal: &'a PersonalModel,
    pub tuning: &'a Tuning,
    /// The text before the cursor.
    pub context: &'a str,
    /// Whether to offer words with two adjacent keys swapped.
    pub swaps: bool,
    /// The user's own terms, `{lowercase: form}` (`english::load_english`).
    pub english: &'a HashMap<String, String>,
    /// `english::load_english_dict`.
    pub english_dict: &'a WordSet,
    pub copied: &'a mut CopiedWords,
    /// `OnScreenWords::active_text`.
    pub screen_text: &'a str,
    pub v03: Option<&'a V03Ranker>,
    pub lm: Option<LmParts<'a>>,
    /// Python's `engine.fusion`: `None` without an LM too.
    pub fusion: Option<&'a mut NgramFusion>,
}

/// The LM and the joiner that belongs to it.
pub struct LmParts<'a> {
    pub lm: &'a mut dyn ContextLm,
    pub joiner: &'a mut LmJoiner,
}

impl CandidateSources<'_> {
    fn terms(&self) -> EngineTerms<'_> {
        EngineTerms {
            english: self.english,
            personal: self.personal,
        }
    }

    /// The joiner and what it reads, if there is an LM with a tree kernel.
    fn joiner(&mut self) -> Option<(&mut LmJoiner, JoinSources<'_>)> {
        let parts = self.lm.as_mut().filter(|p| p.lm.has_tree_kernel())?;
        let sources = JoinSources {
            lexicon: self.lexicon,
            personal: self.personal,
            tuning: self.tuning,
            lm: &mut *parts.lm,
        };
        Some((&mut *parts.joiner, sources))
    }
}

// ---------------------------------------------------------------- the result

/// The candidates of one input (Python's `CandidateSearch`, once made).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CandidateOutput {
    /// Each candidate's lowest cost over every way to split the symbols into
    /// characters: the split's cost (see `segmentations`), + 1 if a symbol had
    /// to be skipped to match, + `Tuning::swap_cost` if two adjacent keys had to
    /// be swapped. The lower ranks first; the ranking orders within a cost.
    ///
    /// Python's costs, but for an English phrase offered both in the user's
    /// spelling (-1) and as typed (-0.5): then every negative cost is doubled.
    /// Only their order and their sign mean anything.
    pub costs: HashMap<String, i32>,
    /// Whether the negative `costs` are twice Python's.
    pub has_doubled_costs: bool,
    /// The candidates in the order found (that of Python's dict), which breaks
    /// the ranking's ties.
    pub order: Vec<String>,
    /// The lexicon words that each candidate found by joining joins.
    pub pieces: HashMap<String, Vec<String>>,
    /// Whether no split reads the keys as whole syllables throughout: an
    /// abbreviation, or a syllable typed in full but not finished yet. With the
    /// n-gram, those get the wider searches (`lm_beam_abbreviated`,
    /// `prefix_nbest`).
    pub abbreviated: bool,
    /// How well each candidate matches a text on the screen, copied, or in the
    /// context (`V03Ranker::copy_matches`).
    pub copy_scores: HashMap<String, f64>,
}

impl CandidateOutput {
    /// What Python has for a cost of `costs`.
    pub fn python_cost(&self, cost: i32) -> f64 {
        if self.has_doubled_costs && cost < 0 {
            f64::from(cost) / 2.0
        } else {
            f64::from(cost)
        }
    }
}

/// The candidates while they are found, in order.
#[derive(Default)]
struct Found {
    /// Python's costs, one of which is -0.5.
    costs: Vec<(String, f64)>,
    places: HashMap<String, usize>,
    pieces: HashMap<String, Vec<String>>,
}

impl Found {
    fn cost(&self, text: &str) -> Option<f64> {
        self.places.get(text).map(|&place| self.costs[place].1)
    }

    fn contains(&self, text: &str) -> bool {
        self.places.contains_key(text)
    }

    fn has_cost(&self, is_wanted: impl Fn(f64) -> bool) -> bool {
        self.costs.iter().any(|&(_, cost)| is_wanted(cost))
    }

    /// Set the cost; a candidate already there keeps its place.
    fn set(&mut self, text: &str, cost: f64) {
        match self.places.get(text) {
            Some(&place) => self.costs[place].1 = cost,
            None => {
                self.places.insert(text.to_string(), self.costs.len());
                self.costs.push((text.to_string(), cost));
            }
        }
    }

    /// A candidate found once more keeps its lowest cost, and of equals the first.
    fn offer(&mut self, text: &str, cost: f64) -> bool {
        let is_better = self.cost(text).is_none_or(|known| cost < known);
        if is_better {
            self.set(text, cost);
        }
        is_better
    }

    /// Offer a text made of `pieces`; empty for one that has none to tell.
    fn offer_joined(&mut self, text: &str, cost: i32, pieces: impl FnOnce() -> Vec<String>) {
        if self.offer(text, f64::from(cost)) {
            let pieces = pieces();
            if !pieces.is_empty() {
                self.pieces.insert(text.to_string(), pieces);
            }
        }
    }

    fn into_output(self, abbreviated: bool, copy_scores: HashMap<String, f64>) -> CandidateOutput {
        let has_half = self.has_cost(|cost| cost.fract() != 0.0);
        let whole = |cost: f64| {
            if has_half && cost < 0.0 {
                (2.0 * cost) as i32
            } else {
                cost as i32
            }
        };
        CandidateOutput {
            order: self.costs.iter().map(|(text, _)| text.clone()).collect(),
            costs: self
                .costs
                .into_iter()
                .map(|(text, cost)| (text, whole(cost)))
                .collect(),
            has_doubled_costs: has_half,
            pieces: self.pieces,
            abbreviated,
            copy_scores,
        }
    }
}

// ---------------------------------------------------------------- the search

/// Every candidate for the typed `symbols`, the words the user blocked included.
///
/// `raw_keys`: the keys as typed, Shift included, if the front end tells.
/// `allow_mixed`: look for English phrases and mixed Chinese-English sentences
/// too; not within a sentence's Chinese spans, which are searched by this too.
///
/// If the LM fails, words are joined by frequency alone.
pub fn search_candidates(
    engine: &mut CandidateSources,
    symbols: &[char],
    raw_keys: Option<&str>,
    allow_mixed: bool,
) -> CandidateOutput {
    let is_zhuyin = symbols.iter().all(|&symbol| key_of(symbol).is_some());
    let lexicon = engine.lexicon;
    let splits = if is_zhuyin {
        segmentations(symbols, SPLITS, Some(lexicon.syllable_subseqs()))
    } else {
        Vec::new()
    };
    let is_whole = |group: &String| lexicon.syllables().contains(&toneless(group));
    let abbreviated = !splits.iter().any(|(groups, _)| groups.iter().all(is_whole));
    let mut search = Search {
        engine,
        symbols,
        is_zhuyin,
        typed: symbols.iter().collect(),
        splits: splits.into(),
        abbreviated,
        is_english_phrase: false,
        found: Found::default(),
    };

    // Each source of candidates, in Python's order: it decides which of two
    // equal costs keeps its pieces, and in which order the ranking sees them.
    search.add_words();
    let spelled_word = search.found.has_cost(|cost| cost == 0.0);
    let has_lexicon_word = search.found.has_cost(|cost| cost <= 1.0);
    if allow_mixed {
        search.add_english_phrases(has_lexicon_word);
        let raw_keys = raw_keys.map_or_else(|| symbols_to_raw_keys(symbols), str::to_string);
        search.add_mixed(&raw_keys);
    }
    search.add_joins();
    if search.engine.swaps && !search.is_english_phrase && is_zhuyin {
        search.add_swapped();
    }
    if !(search.is_english_phrase && symbols.len() >= 8) {
        if !has_tone(symbols) {
            search.add_lattice_texts();
        } else if search.found.costs.is_empty() || abbreviated {
            search.add_toned_prefix_lattice_texts();
        }
    }
    search.add_english(spelled_word);
    search.add_copied();
    let copy_scores = search.add_v03_copy_spans();
    search.found.into_output(abbreviated, copy_scores)
}

struct Search<'s, 'a> {
    engine: &'s mut CandidateSources<'a>,
    symbols: &'s [char],
    /// Whether every symbol is a key's.
    is_zhuyin: bool,
    typed: String,
    splits: Rc<[Split]>,
    abbreviated: bool,
    is_english_phrase: bool,
    found: Found,
}

impl Search<'_, '_> {
    /// Lexicon words and learned phrases.
    fn add_words(&mut self) {
        for (groups, split_cost) in self.splits.iter() {
            let matches = self
                .engine
                .lexicon
                .match_groups(self.engine.personal, groups);
            for found in matches {
                let cost = split_cost + i32::from(found.quality);
                self.found.offer(found.word, f64::from(cost));
            }
        }
    }

    /// Multi-word English phrases, CLI commands, and hyphen/slash/dot technical
    /// strings typed without switching out of Zhuyin.
    fn add_english_phrases(&mut self, has_lexicon_word: bool) {
        if !self.is_zhuyin {
            return;
        }
        let matched = match_english_string(
            &self.engine.terms(),
            self.engine.lexicon,
            self.engine.tuning,
            self.symbols,
            &self.splits,
            has_lexicon_word,
        );
        self.is_english_phrase = !matched.is_empty();
        for (text, cost) in matched {
            self.found.offer(&text, cost);
        }
    }

    /// Space-delimited mixed Chinese-English sentences with automatic Pangu
    /// spacing and the casing typed with Shift.
    fn add_mixed(&mut self, raw_keys: &str) {
        if !self.engine.tuning.mixed_code_switching {
            return;
        }
        let copied_english = self.engine.copied.active_english();
        let mut host = Host {
            engine: self.engine,
            copied_english,
        };
        for (text, cost) in mixed_candidates(&mut host, raw_keys) {
            self.found.offer(&text, f64::from(cost));
        }
    }

    /// Several words joined: by frequency for the first splits, and by the LM for
    /// the likely ones of those, or over all splits at once for whole syllables
    /// ([`LmJoiner::dag_join`]).
    fn add_joins(&mut self) {
        let fewest = self.splits.iter().map(|(groups, _)| groups.len()).min();
        let fewest = fewest.unwrap_or(0);
        let has_dag_joins = self.add_dag_joins(fewest);
        let limit = if has_dag_joins {
            JOINED_SPLITS_AFTER_DAG
        } else {
            JOINED_SPLITS
        };
        let all_splits = self.splits.clone();
        let splits: Vec<&Split> = all_splits
            .iter()
            .take(limit)
            .filter(|(groups, _)| groups.len() >= 2)
            .collect();
        let mut by_lm = if has_dag_joins {
            HashMap::new()
        } else {
            self.joined_by_lm(&splits, fewest)
        };
        let (lexicon, personal) = (self.engine.lexicon, self.engine.personal);
        for (groups, split_cost) in splits {
            let by_frequency = join_by_frequency(lexicon, personal, groups, JOIN_BEAM, JOIN_KEEP);
            let joins = by_lm.remove(groups).unwrap_or_default();
            for (text, pieces, quality) in joins.into_iter().chain(by_frequency) {
                // A lexicon word joined from pieces read some other way (不 + 會
                // read ㄎㄨㄞˋ, for ㄅㄨㄎ) is not that word as typed: one tier
                // down. Unless only the tones differ (這個 is ㄓㄜˋ ㄍㄜ˙ in the
                // lexicon; ㄓㄍㄜˋ means it all the same).
                let is_misread = lexicon.contains(&text) && !lexicon.reads_as_toned(groups, &text);
                let cost = split_cost + quality + i32::from(is_misread);
                self.found.offer_joined(&text, cost, || pieces);
            }
        }
    }

    /// Returns whether there are any.
    fn add_dag_joins(&mut self, fewest: usize) -> bool {
        let tuning = self.engine.tuning;
        if !tuning.dag_whole_syllable
            || has_tone(self.symbols)
            || fewest < tuning.lm_min_groups
            || (self.is_english_phrase && self.symbols.len() >= 6)
        {
            return false;
        }
        let mut has_whole_dag = false;
        if !self.abbreviated {
            let joins = self.run_dag_join(DagMode::Whole);
            has_whole_dag = !joins.is_empty();
            for (text, pieces, quality) in joins {
                let is_misread = self.engine.lexicon.contains(&text) && !self.is_spelled(&text);
                let cost = quality + i32::from(is_misread);
                self.found.offer_joined(&text, cost, || pieces);
            }
        }

        let mut has_butlast_dag = false;
        // Standalone initials/medials (`ㄕ`, `ㄧ`, `ㄨ`, `ㄩ`) parse as whole syllables
        // so `Whole` succeeds, yet may also start an unfinished final syllable
        // (e.g. `ㄉㄢㄧㄍㄨㄤㄕ` -> `單一光束`); run `ButLast` alongside `Whole` for them.
        let last_starts_syllable = self
            .symbols
            .last()
            .is_some_and(|&c| matches!(category(c), INITIAL | MEDIAL));
        // Skip inputs with a likely pure first-symbol split (e.g. `ㄓㄕㄎ`, `ㄅㄨㄨㄍ`):
        // they belong to `joined_by_lm`'s wider 16/16 first-symbol beam, not `butlast`.
        if tuning.dag_but_last
            && !has_likely_first_symbol_split(&self.splits, fewest)
            && (!has_whole_dag || last_starts_syllable)
        {
            let joins = self.run_dag_join(DagMode::ButLast);
            has_butlast_dag = !joins.is_empty();
            for (text, pieces, quality) in joins {
                let is_misread = self.engine.lexicon.contains(&text) && !self.can_spell(&text);
                let cost = quality + i32::from(is_misread);
                self.found.offer_joined(&text, cost, || pieces);
            }
        }
        has_whole_dag || has_butlast_dag
    }

    fn run_dag_join(&mut self, mode: DagMode) -> Vec<Join> {
        let tuning = self.engine.tuning;
        let mut fusion = self.engine.fusion.take();
        let joins = match self.engine.joiner() {
            Some((joiner, mut sources)) => {
                let (beam, keep) = (tuning.dag_beam, tuning.dag_keep);
                let fusion = fusion.as_deref_mut();
                let res = match mode {
                    DagMode::Whole => {
                        joiner.dag_join(&mut sources, &self.typed, beam, keep, fusion)
                    }
                    DagMode::ButLast => {
                        joiner.dag_join_butlast(&mut sources, &self.typed, beam, keep, fusion)
                    }
                };
                res.unwrap_or_default()
            }
            None => Vec::new(),
        };
        self.engine.fusion = fusion;
        joins
    }

    /// Whether one of the text's own readings is the keys, tones aside.
    fn is_spelled(&self, text: &str) -> bool {
        let readings = self.engine.lexicon.readings_of(text);
        let mut spellings = readings.iter().map(|reading| toneless(&reading.concat()));
        spellings.any(|spelling| spelling == self.typed)
    }

    /// The LM's joins for the first `lm_splits` likely splits.
    fn joined_by_lm(
        &mut self,
        splits: &[&Split],
        fewest: usize,
    ) -> HashMap<Vec<String>, Vec<Join>> {
        if self.is_english_phrase && self.symbols.len() >= 6 {
            return HashMap::new();
        }
        let tuning = self.engine.tuning;
        let is_wider = self.engine.fusion.is_some() && self.abbreviated;
        let Some((joiner, mut sources)) = self.engine.joiner() else {
            return HashMap::new();
        };
        // For 2-character toned whole-syllable inputs (e.g. `ㄅㄧˋㄕㄨˉ` -> `必輸`),
        // tones already separate homophones like `剪面` vs `見面`, so let `LmJoiner`
        // cover OOV 2-character phrases that `join_by_frequency`'s beam=4/keep=6 drops.
        let min_groups = if has_tone(self.symbols) && !self.abbreviated {
            tuning.lm_min_groups.min(2)
        } else {
            tuning.lm_min_groups
        };
        let jobs: Vec<JoinJob> = splits
            .iter()
            .map(|(groups, _)| groups)
            .filter(|groups| groups.len() >= min_groups && likely_split(groups, fewest))
            .take(tuning.lm_splits)
            .map(|groups| lm_join_job(groups, tuning, is_wider))
            .collect();
        let joined = joiner.join(&mut sources, &jobs).unwrap_or_default();
        jobs.into_iter().map(|job| job.groups).zip(joined).collect()
    }

    /// Words matching the keys with two adjacent ones swapped or the symbols of a
    /// syllable reordered, one tier down: typed in the wrong order (ㄧㄐ for ㄐㄧ,
    /// ㄇ˙ㄣ for ㄇㄣ˙, ㄉˋㄧㄢ for ㄉㄧㄢˋ, ㄇㄨ for ㄨㄇ).
    fn add_swapped(&mut self) {
        let CandidateSources {
            lexicon,
            personal,
            tuning,
            ..
        } = *self.engine;
        let symbols = self.symbols;
        // For a sentence with candidates already, too slow for every key;
        // `reorder` recovers several words typed out of order.
        if symbols.len() > lexicon.max_word_symbols()
            || (symbols.len() > 12 && self.found.has_cost(|cost| cost == 0.0))
        {
            return;
        }
        let mut offer = |groups: &[String], split_cost: i32| {
            for found in lexicon.match_groups(personal, groups) {
                let cost = split_cost + i32::from(found.quality) + tuning.swap_cost;
                self.found.offer(found.word, f64::from(cost));
            }
        };
        let valid_groups = Some(lexicon.syllable_subseqs());
        for i in 1..symbols.len() {
            if symbols[i - 1] == symbols[i] {
                continue;
            }
            let mut swapped = symbols.to_vec();
            swapped.swap(i - 1, i);
            for (groups, split_cost) in segmentations(&swapped, SWAPPED_SPLITS, valid_groups) {
                offer(&groups, split_cost);
            }
        }
        let counted = CountedLexicon { lexicon, personal };
        for variant in reorder_variants(symbols, &counted, tuning, VARIANT_LIMIT, false) {
            offer(&variant.groups, 0);
        }
    }

    /// The n-gram's best readings of toneless keys, as texts of 2+ characters
    /// (single ones are found above already): typed in full, the text is often no
    /// lexicon word, and the joins follow a few splits by frequency or the LM,
    /// which misses Taiwanese phrasing.
    fn add_lattice_texts(&mut self) {
        let tuning = self.engine.tuning;
        let Some(fusion) = self.engine.fusion.as_deref_mut() else {
            return;
        };
        let whole = fusion.lattice.nbest(&self.typed, tuning.ngram_nbest);
        // But for the last character, by its first symbol: how many words are
        // typed, which the search below knows no more likely than any other mix.
        let but_last = match tuning.but_last_nbest {
            0 => Vec::new(),
            k => fusion.lattice.nbest_but_last(&self.typed, k),
        };
        // With characters typed as their first symbol too: abbreviated input is
        // rarely a word or a join found above. For long whole syllables the joins
        // and the texts above are enough, and this search would be slow.
        let k = if self.abbreviated {
            tuning.prefix_nbest
        } else if self.symbols.len() < 12 {
            tuning.prefix_nbest_spelled
        } else {
            0
        };
        let by_prefix = match &mut fusion.prefix_lattice {
            Some(lattice) if k > 0 => lattice.nbest(&self.typed, k),
            _ => Vec::new(),
        };

        // As whole syllables. A lexicon word or learned phrase none of whose own
        // readings spells the keys is that text read some other way (銀行,
        // ㄧㄣˊㄏㄤˊ, for ㄧㄣㄒㄧㄥ): one tier down, as for the joins.
        for text in whole.into_iter().map(|found| found.text) {
            if text.chars().count() < 2 {
                continue;
            }
            let is_known = !self.engine.lexicon.readings_of(&text).is_empty();
            let is_misread = is_known && !self.is_spelled(&text);
            self.offer_cut(&text, i32::from(is_misread));
        }
        for text in but_last.into_iter().map(|found| found.text) {
            if text.chars().count() >= tuning.but_last_min_chars {
                self.offer_lattice_text(&text);
            }
        }
        for text in by_prefix.into_iter().map(|found| found.text) {
            if text.chars().count() >= 2 {
                self.offer_lattice_text(&text);
            }
        }
    }

    /// Offer a text; one that is no word or phrase itself, as those it is cut into.
    fn offer_cut(&mut self, text: &str, cost: i32) {
        let lexicon = self.engine.lexicon;
        self.found.offer_joined(text, cost, || {
            if lexicon.contains(text) || lexicon.is_phrase(text) {
                Vec::new()
            } else {
                lexicon.cut(text)
            }
        });
    }

    /// A text of abbreviated keys. Its characters may be read in any reading, so
    /// it comes in at cost 0 only if its own readings can be typed so, else one
    /// tier down. A text found before keeps its cost, which counts symbols
    /// skipped inside a syllable that `can_spell` lets by.
    fn offer_lattice_text(&mut self, text: &str) {
        if !self.found.contains(text) {
            self.offer_cut(text, i32::from(!self.can_spell(text)));
        }
    }

    /// Whether the keys can be `text` in its own readings; true without an n-gram.
    fn can_spell(&self, text: &str) -> bool {
        let CandidateSources {
            lexicon,
            tuning,
            ref fusion,
            ..
        } = *self.engine;
        fusion
            .as_ref()
            .is_none_or(|f| f.typing.can_spell(lexicon, text, &self.typed, tuning))
    }

    /// An abbreviated or mixed sentence with a tone mark or more
    /// (ㄒㄧㄢㄗㄧㄥㄍㄧㄐㄅㄨㄏㄨㄟㄕㄢˇ): of the toneless keys' texts, those whose
    /// readings honor every tone typed.
    fn add_toned_prefix_lattice_texts(&mut self) {
        let CandidateSources {
            lexicon, tuning, ..
        } = *self.engine;
        let Some(fusion) = self.engine.fusion.as_deref_mut() else {
            return;
        };
        let Some(lattice) = &mut fusion.prefix_lattice else {
            return;
        };
        let plain = toneless(&self.typed);
        let k = if self.abbreviated {
            tuning.prefix_nbest
        } else {
            tuning.prefix_nbest_spelled
        };
        if plain.is_empty() || k == 0 {
            return;
        }
        let honors_tones = |text: &String| {
            let alignment = fusion.typing.alignment(lexicon, text, &self.typed, tuning);
            alignment.is_some_and(|alignment| alignment.part == 0)
        };
        let texts: Vec<String> = lattice
            .nbest(&plain, k)
            .into_iter()
            .map(|found| found.text)
            .filter(|text| text.chars().count() >= 2 && !self.found.contains(text))
            .filter(honors_tones)
            .collect();
        for text in texts {
            self.offer_cut(&text, 0);
        }
    }

    /// The same keys read as letters: one of the user's English terms. A term of
    /// 3+ letters goes first (a Chinese abbreviation rarely spells one); a
    /// 2-letter one (md) competes at the best cost and the LM decides.
    ///
    /// Else a general English word, if no lexicon word is typed as is
    /// (`spelled_word`): the user forgot to switch, and the LM picks genuine
    /// English over the Chinese joins at the same cost.
    fn add_english(&mut self, spelled_word: bool) {
        let letters = self.symbols.iter().map(|&symbol| key_of(symbol));
        let Some(letters) = letters.collect::<Option<String>>() else {
            return;
        };
        if letters.is_empty() || !letters.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return;
        }
        let long = letters.len() >= 3;
        if let Some(term) = self.engine.terms().form(&letters) {
            self.found.set(&term, if long { -1.0 } else { 0.0 });
            return;
        }
        let tuning = self.engine.tuning;
        if !tuning.english_fallback
            || !long
            || !letters.bytes().all(|b| b.is_ascii_alphabetic())
            || self.found.contains(&letters)
        {
            return;
        }
        let forgot_to_switch = !spelled_word
            && is_known_english_word(&letters, self.engine.english_dict, |_| false, false);
        // Where the context is English, or no whole syllables are typed, a common
        // English word competes with a lexicon word too.
        let is_english = |c: char| c.is_ascii_alphabetic() || " /(-[=".contains(c);
        let is_expected =
            self.engine.context.ends_with(is_english) || (letters.len() >= 4 && self.abbreviated);
        let competes =
            tuning.context_english_boost && is_expected && PHRASE_BASE_WORDS.contains(&letters);
        if forgot_to_switch || competes {
            self.found.set(&letters, 0.0);
        }
    }

    fn add_copied(&mut self) {
        for (word, cost) in self.engine.copied.matches_in_order(&self.splits) {
            self.found.offer(&word, f64::from(cost));
        }
    }

    /// Texts on the screen, copied or in the context that the keys may stand for,
    /// in the order of `copy_matches`. Returns their scores.
    fn add_v03_copy_spans(&mut self) -> HashMap<String, f64> {
        let ranker = self.engine.v03.filter(|ranker| ranker.ready());
        let Some(ranker) = ranker.filter(|_| self.engine.tuning.v03_ranking) else {
            return HashMap::new();
        };
        let CandidateSources {
            lexicon, context, ..
        } = *self.engine;
        let copied = self.engine.copied.active_in_order();
        let mut scores = HashMap::new();
        for (span, score) in ranker.copy_matches(lexicon, &self.splits, &copied, context) {
            if !self.can_spell(&span) {
                continue;
            }
            self.found.offer_joined(&span, 0, || {
                if lexicon.contains(&span) {
                    Vec::new()
                } else {
                    lexicon.cut(&span)
                }
            });
            scores.insert(span, score);
        }
        scores
    }
}

/// Whether the LM should join words for this split: one with the fewest
/// characters, or one more where a character is a lone medial right after a lone
/// initial (ㄨㄛ|ㄇ|ㄧ|ㄑ, 我們以前). Without tones every split costs the same, and
/// joins on the others (ㄐㄧ|ㄢ|ㄇㄧㄢ or ㄐ|ㄧㄢ|ㄇㄧㄢ for 見面) only cost time and
/// push real words down.
pub fn likely_split(groups: &[String], fewest: usize) -> bool {
    let is_lone = |group: &str, wanted: u8| {
        let mut symbols = group.chars();
        symbols
            .next()
            .is_some_and(|symbol| category(symbol) == wanted)
            && symbols.next().is_none()
    };
    groups.len() == fewest
        || (groups.len() == fewest + 1
            && groups
                .windows(2)
                .any(|pair| is_lone(&pair[0], INITIAL) && is_lone(&pair[1], MEDIAL)))
}

// ---------------------------------------------------------------- mixed sentences

/// The engine as `mixed` sees it.
struct Host<'h, 'a> {
    engine: &'h mut CandidateSources<'a>,
    copied_english: HashMap<String, String>,
}

impl MixedHost for Host<'_, '_> {
    fn syllables(&self) -> &std::collections::HashSet<String> {
        self.engine.lexicon.syllables()
    }

    fn syllable_subseqs(&self) -> &std::collections::HashSet<String> {
        self.engine.lexicon.syllable_subseqs()
    }

    fn best_match_quality(&self, groups: &[String]) -> Option<i32> {
        let lexicon = self.engine.lexicon;
        let matches = lexicon.match_groups(self.engine.personal, groups);
        matches.first().map(|found| i32::from(found.quality))
    }

    fn word_weight(&self, word: &str) -> f64 {
        self.engine.lexicon.occ(word) + 100.0 * self.engine.personal.unigram(word) as f64
    }

    fn is_known_english_word(&self, word: &str, is_user_term: &dyn Fn(&str) -> bool) -> bool {
        is_known_english_word(word, &TECH_WORDS, is_user_term, false)
    }

    fn in_english_dict(&self, word: &str) -> bool {
        self.engine.english_dict.contains(word)
    }

    fn is_short_tech_token(&self, word: &str) -> bool {
        is_short_tech_token(word)
    }

    fn is_known_extension(&self, extension: &str) -> bool {
        KNOWN_EXTENSIONS.contains(&extension)
    }

    fn has_tech_word_prefix(&self, prefix: &str) -> bool {
        TECH_WORDS.has_prefix(prefix)
    }

    fn english_terms(&self) -> &HashMap<String, String> {
        self.engine.english
    }

    fn copied_english(&self) -> HashMap<String, String> {
        self.copied_english.clone()
    }

    fn screen_text(&self) -> Cow<'_, str> {
        let of_ranker = || self.engine.v03.map_or("", V03Ranker::screen_text);
        Cow::Borrowed(match self.engine.screen_text {
            "" => of_ranker(),
            text => text,
        })
    }

    fn context(&self) -> &str {
        self.engine.context
    }

    fn chinese_costs(&mut self, symbols: &[char], raw_keys: &str) -> Vec<(String, i32)> {
        let found = search_candidates(self.engine, symbols, Some(raw_keys), false);
        let CandidateOutput { order, costs, .. } = found;
        order
            .into_iter()
            .map(|text| {
                let cost = costs[&text];
                (text, cost)
            })
            .collect()
    }

    fn score_tree(&mut self, texts: &[&str]) -> Option<Vec<f64>> {
        let healing = self.engine.tuning.bpe_token_healing;
        let parts = self.engine.lm.as_mut()?;
        if !parts.lm.has_tree_kernel() {
            return None;
        }
        parts.lm.set_tail_healing(healing);
        parts.lm.score_tree(texts, 0.0).ok()
    }
}

/// Build an LM beam-search job for one segmentation `groups`, choosing wider
/// beam/keep widths for abbreviated or pure first-symbol inputs.
fn lm_join_job(groups: &[String], tuning: &Tuning, is_wider: bool) -> JoinJob {
    // Past this, spelled-out words only: the wider beam is for abbreviations.
    let whole = groups.len() > tuning.lm_max_abbreviated_groups;
    let all_first_symbol = groups.iter().all(|g| g.chars().count() == 1);
    let wider = |abbr: Option<usize>, first_sym: Option<usize>, usual: usize| {
        if !is_wider || whole {
            return usual;
        }
        if let Some(beam) = abbr.filter(|&beam| beam > 0) {
            return beam;
        }
        if all_first_symbol {
            if let Some(beam) = first_sym.filter(|&beam| beam > 0) {
                return beam;
            }
        }
        usual
    };
    JoinJob {
        groups: groups.to_vec(),
        beam: wider(
            tuning.lm_beam_abbreviated,
            tuning.lm_beam_first_symbol,
            tuning.lm_beam,
        ),
        keep: wider(
            tuning.lm_keep_abbreviated,
            tuning.lm_keep_first_symbol,
            tuning.lm_keep,
        ),
        whole,
    }
}

#[derive(Clone, Copy)]
enum DagMode {
    Whole,
    ButLast,
}

/// Whether any likely split among the top `JOINED_SPLITS` segmentations is a
/// pure first-symbol abbreviation (every group has length 1).
fn has_likely_first_symbol_split(splits: &[(Vec<String>, i32)], fewest: usize) -> bool {
    splits.iter().take(JOINED_SPLITS).any(|(groups, _)| {
        likely_split(groups, fewest) && groups.iter().all(|g| g.chars().count() == 1)
    })
}

#[cfg(test)]
mod tests;
