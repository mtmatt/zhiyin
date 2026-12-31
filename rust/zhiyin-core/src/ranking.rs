//! Orders the candidates of one input. Exact port of `zhiyin/engine/ranking.py`.
//! Within a cost, by
//!
//! ```text
//! P = a·P_lm(w | text so far)
//!     + P(keys | w)·(b·P_personal(w) + c·P_personal(w | previous word)
//!                    + d·P_recent(w) + e·P_screen(w))
//! ```
//!
//! (a, b, c: `Tuning::mixture_weights`; d: `recent_weight`; e: `screen_weight`),
//! or, with the v0.3 ranker, by the LM's score plus the nats of
//! `V03Ranker::personal_log_bonus`. P(keys | w) is relative to the word that
//! explains the keys best; P_lm has it too, among its adjustments. Only the
//! `top_k` words by personal and corpus frequency, every word the user has typed
//! before and every candidate that is no lexicon word are scored by the LM; the
//! rest follow by corpus frequency. P_lm of a Chinese word is first adjusted by
//! the n-gram and the typing model (`ngram`). When the user types in the middle of
//! a sentence, the n-gram also scores how each word runs into the Chinese text
//! after the cursor, and the LM ranks the first few again by it.
//!
//! The LM is what costs time, so words of several tokens start with an upper bound
//! of their score, which is free (`lm_scores`), and only those that could reach
//! page one get exact ones.
//!
//! What finds the candidates (`candidates`, `joining`) is not used here: the
//! caller passes their costs, and the joins the rescues need ([`RescueJoins`]).

mod homophones;
mod rescue;

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

use crate::lexicon::Lexicon;
use crate::lm_scores::{ContextLm, LmScores, PrefixKey};
use crate::mixed::is_mixed_cjk_latin;
use crate::ngram::NgramFusion;
use crate::personal::{toneless, PersonalModel};
use crate::reorder::ReorderTables;
use crate::session::{CopiedWords, OnScreenWords, RecentWords};
use crate::tuning::Tuning;
use crate::typing_model::TypingLexicon;
use crate::v03_ranker::{python_sum, V03Lexicon, V03Ranker, V03RankingView};
use crate::zhuyin::has_tone;

pub use homophones::{warmup_polish_tables, PolishCharTables};
pub use rescue::RescueJoins;

/// Spellings of 他 and 你 that only a user who writes them gets first
/// (`Tuning::pronoun_prefer_default`), each with its default.
const MARKED_PRONOUNS: [(&str, &str); 2] = [("她", "他"), ("妳", "你")];

/// The options of Python's `Engine` that ranking reads.
#[derive(Debug, Clone, PartialEq)]
pub struct RankConfig {
    /// How many lexicon words, the most used first, the LM scores.
    pub top_k: usize,
    /// How many leading candidates get exact LM scores (`None`: all).
    pub exact_top: Option<usize>,
    /// Token prefixes evaluated before a second pass (`None`: no cap).
    pub prefix_budget: Option<usize>,
    /// The weights of the LM, the personal unigram and the personal bigram.
    pub weights: (f64, f64, f64),
    /// Whether to rescue keys typed out of order (`reorder`).
    pub swaps: bool,
    /// Whether to rescue mistyped keys (`fuzzy`).
    pub fuzzy: bool,
}

impl RankConfig {
    pub fn from_tuning(tuning: &Tuning) -> Self {
        Self {
            top_k: 50,
            exact_top: tuning.exact_top,
            prefix_budget: tuning.prefix_budget,
            weights: tuning.mixture_weights,
            swaps: true,
            fuzzy: true,
        }
    }
}

impl Default for RankConfig {
    fn default() -> Self {
        Self::from_tuning(&Tuning::default())
    }
}

/// One input to rank: its candidates, and what they are judged by.
pub struct RankInput<'a> {
    pub symbols: &'a [char],
    /// Each candidate and how badly it matches the keys: 0 if typed as is, more if
    /// worse, less than 0 for English that comes first. Only their order and their
    /// signs count. Python also has -0.5, below its -1 (`english.rs`): pass -1 for
    /// it, and then -2 for -1. As 0, it would pass for a word typed as is.
    pub costs: HashMap<String, i32>,
    /// The candidates in the order they were found, which breaks ties, as the
    /// order of Python's dict does. Those of `costs` left out come last, by text.
    pub found_order: Vec<String>,
    /// Each candidate found by joining, and the words it joins.
    pub pieces: HashMap<String, Vec<String>>,
    /// Whether no split of the keys reads as whole syllables throughout.
    pub abbreviated: bool,
    /// The spans copied from the screen or the context (`V03Ranker::copy_matches`).
    pub copy_scores: HashMap<String, f64>,

    pub lexicon: &'a Lexicon,
    /// `lexicon`, as the typing model and the v0.3 ranker read it.
    pub typing_lexicon: &'a dyn TypingLexicon,
    pub v03_lexicon: &'a dyn V03Lexicon,
    pub personal: &'a PersonalModel,
    /// Without it, frequency alone orders the candidates.
    pub lm: Option<(&'a mut dyn ContextLm, &'a mut LmScores)>,
    /// In use only with an LM.
    pub fusion: Option<&'a mut NgramFusion>,
    pub v03: Option<&'a V03Ranker>,
    pub recent: &'a RecentWords,
    pub on_screen: &'a OnScreenWords,
    pub copied: &'a mut CopiedWords,

    /// The text before the cursor, the word right before it, and the text after.
    pub context: &'a str,
    pub prev: Option<&'a str>,
    pub after: &'a str,

    pub tuning: &'a Tuning,
    pub config: RankConfig,
    pub polish_tables: &'a PolishCharTables,
    pub reorder_tables: &'a ReorderTables,
    pub joins: &'a mut dyn RescueJoins,
}

/// How long a ranking took, and how many words it had the LM look at.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RankTiming {
    pub total_ms: f64,
    pub lm_ms: f64,
    pub scored: usize,
}

/// The candidates, best first.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Ranked {
    pub words: Vec<String>,
    pub timing: RankTiming,
}

/// Rank the candidates of one input.
pub fn rank(input: RankInput) -> Ranked {
    let start = Instant::now();
    if input.costs.is_empty() {
        return Ranked::default();
    }
    let mut ranking = Ranking::new(input);
    let mut ranked = ranking.order();
    if !ranking.is_added_name(&ranked[0]) {
        ranked = ranking.rescue(ranked);
    }
    let timing = RankTiming {
        total_ms: 1000.0 * start.elapsed().as_secs_f64(),
        lm_ms: ranking
            .lm
            .as_ref()
            .map_or(0.0, |lm| 1000.0 * lm.scores.seconds),
        scored: ranking.scored.len(),
    };

    let words = ranking.personal.words();
    if !words.blocked.is_empty() {
        // The rescues and the homophones offer more words than the caller's costs.
        ranked.retain(|word| !words.is_blocked(word));
    }
    if !words.custom.is_empty() {
        ranked = with_custom_on_first_page(ranked, ranking.tuning, |word| {
            words.custom.contains_key(word) && ranking.costs.get(word) == Some(&0)
        });
    }
    Ranked {
        words: ranked,
        timing,
    }
}

/// `ranked` with the first few words the user added that are typed so
/// (`is_custom`) but fell below page one moved to its end: a name typed by its
/// initials alone is too unlikely to the LM to get there by its score.
fn with_custom_on_first_page(
    mut ranked: Vec<String>,
    tuning: &Tuning,
    is_custom: impl Fn(&str) -> bool,
) -> Vec<String> {
    if ranked.len() <= tuning.custom_page {
        return ranked;
    }
    let mut below = ranked.split_off(tuning.custom_page);
    let mut moved = Vec::new();
    below.retain(|word| {
        let moves = moved.len() < tuning.custom_page_slots && is_custom(word);
        if moves {
            moved.push(word.clone());
        }
        !moves
    });
    let pushed_down = ranked.split_off(ranked.len().saturating_sub(moved.len()));
    ranked.extend(moved);
    ranked.extend(pushed_down);
    ranked.extend(below);
    ranked
}

// ---------------------------------------------------------------- the ranking

/// What a word sorts by, highest first.
#[derive(Debug, Clone, Copy)]
struct Key {
    cost: i32,
    /// Whether the LM scored the word, whose `score` is then in nats. Else it is
    /// how often the user typed the word.
    has_logp: bool,
    score: f64,
    /// The log of the word's corpus count.
    frequency: f64,
}

impl Key {
    /// The order of Python's tuples `(-cost, tier, score, frequency)`.
    fn compare(&self, other: &Self) -> Ordering {
        (other.cost.cmp(&self.cost))
            .then(self.has_logp.cmp(&other.has_logp))
            .then_with(|| compare(self.score, other.score))
            .then_with(|| compare(self.frequency, other.frequency))
    }
}

/// Numbers in order, 0.0 and -0.0 alike.
fn compare(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b).unwrap_or_else(|| a.total_cmp(&b))
}

/// `words` by their keys, highest first; equals stay as they are.
fn sorted_by_key(words: Vec<String>, key: impl Fn(&str) -> Key) -> Vec<String> {
    let mut keyed: Vec<(Key, String)> = words.into_iter().map(|w| (key(&w), w)).collect();
    sort_keyed(&mut keyed);
    keyed.into_iter().map(|(_, word)| word).collect()
}

fn sort_keyed(keyed: &mut [(Key, String)]) {
    keyed.sort_by(|(a, _), (b, _)| b.compare(a));
}

/// The LM with what it said of the words so far.
struct Lm<'a> {
    model: &'a mut dyn ContextLm,
    scores: &'a mut LmScores,
    tuning: &'a Tuning,
}

impl Lm<'_> {
    fn look_up(&mut self, words: &[String]) {
        self.scores.look_up(self.model, words, self.tuning);
    }

    fn score(&mut self, words: &[String]) {
        self.scores.score(self.model, words, self.tuning);
    }

    fn tighten(&mut self, words: &[String]) {
        self.scores.tighten(self.model, words, self.tuning);
    }

    fn fit(&mut self, words: &[String], budget: usize) -> bool {
        self.scores.fit(self.model, words, budget, self.tuning)
    }

    fn first_logp(&mut self, word: &str) -> f64 {
        self.scores.first_logp(self.model, word, self.tuning)
    }

    fn prefixes(&mut self, word: &str) -> HashSet<PrefixKey> {
        self.scores.prefixes(self.model, word, self.tuning)
    }

    fn is_evaluated(&self, prefix: &PrefixKey) -> bool {
        self.scores.evaluated(self.model, prefix)
    }

    fn commit_logps(&mut self, words: &[String]) -> Vec<f64> {
        self.scores.commit_logps(self.model, words, self.tuning)
    }

    fn right_logps(&mut self, words: &[String], right: &str) -> Vec<f64> {
        self.scores
            .right_logps(self.model, words, right, self.tuning)
    }
}

/// The variant spellings of a word that are candidates, itself included, and
/// their best n-gram log-probability (`NgramFusion::variant_groups`).
type VariantGroup = (Vec<String>, f64);

/// The ranking of one input in progress.
struct Ranking<'a> {
    symbols: &'a [char],
    typed: String,
    costs: HashMap<String, i32>,
    /// The words of `costs`, in the order found.
    candidates: Vec<String>,
    /// The log of each candidate's corpus count, which is slow to look up.
    frequencies: HashMap<String, f64>,
    pieces: HashMap<String, Vec<String>>,
    abbreviated: bool,
    copy_scores: HashMap<String, f64>,

    lexicon: &'a Lexicon,
    typing_lexicon: &'a dyn TypingLexicon,
    v03_lexicon: &'a dyn V03Lexicon,
    personal: &'a PersonalModel,
    lm: Option<Lm<'a>>,
    /// Remembers what it is asked, hence the cell. No borrow outlives a call.
    fusion: Option<RefCell<&'a mut NgramFusion>>,
    /// Only if it is turned on and ready.
    v03: Option<&'a V03Ranker>,
    recent: &'a RecentWords,
    on_screen: &'a OnScreenWords,
    copied: HashSet<String>,
    context: &'a str,
    prev: Option<&'a str>,
    after: &'a str,
    tuning: &'a Tuning,
    config: RankConfig,
    polish_tables: &'a PolishCharTables,
    reorder_tables: &'a ReorderTables,
    joins: &'a mut dyn RescueJoins,

    /// The words the LM looks at, in order.
    scored: Vec<String>,
    /// Those and the homophones found later.
    scored_set: HashSet<String>,
    personal_total: i64,
    prev_count: i64,
    /// How often each word was picked for these very keys.
    picked: Option<&'a HashMap<String, i64>>,
    /// Nats added to each word's LM score.
    adjust: HashMap<String, f64>,
    variants: HashMap<String, VariantGroup>,
    /// The text after the cursor, as far as the n-gram reads it.
    right: String,
    /// What each word gains for the LM's P(<|commit|>) after it, while in use.
    commit_bonus: HashMap<String, f64>,
    /// The scores of the characters `polish_single_chars` placed.
    single_override: HashMap<String, f64>,
    /// How well each word explains the keys, 1 for the best: what the user
    /// writes often should not win for keys it is rarely typed as.
    fit: HashMap<String, f64>,
    keys_logps: HashMap<String, f64>,
}

impl<'a> Ranking<'a> {
    fn new(input: RankInput<'a>) -> Self {
        let tuning = input.tuning;
        let candidates = in_found_order(&input.costs, input.found_order);
        let frequencies = candidates
            .iter()
            .map(|word| (word.clone(), log_count(input.lexicon.occ(word))))
            .collect();
        let has_lm = input.lm.is_some();
        let prev = input.prev.filter(|prev| !prev.is_empty());
        let typed: String = input.symbols.iter().collect();
        let picked = input
            .personal
            .picks_for(&typed)
            .filter(|_| input.symbols.len() >= tuning.pick_min_symbols);
        let mut ranking = Self {
            symbols: input.symbols,
            typed,
            costs: input.costs,
            candidates,
            frequencies,
            pieces: input.pieces,
            abbreviated: input.abbreviated,
            copy_scores: input.copy_scores,
            lexicon: input.lexicon,
            typing_lexicon: input.typing_lexicon,
            v03_lexicon: input.v03_lexicon,
            personal: input.personal,
            lm: input.lm.map(|(model, scores)| Lm {
                model,
                scores,
                tuning,
            }),
            fusion: input.fusion.filter(|_| has_lm).map(RefCell::new),
            v03: input.v03.filter(|v03| tuning.v03_ranking && v03.ready()),
            recent: input.recent,
            on_screen: input.on_screen,
            copied: input.copied.active().into_keys().collect(),
            context: input.context,
            prev,
            after: input.after,
            tuning,
            config: input.config,
            polish_tables: input.polish_tables,
            reorder_tables: input.reorder_tables,
            joins: input.joins,
            scored: Vec::new(),
            scored_set: HashSet::new(),
            personal_total: input.personal.total(),
            prev_count: prev.map_or(0, |prev| input.personal.unigram(prev)),
            picked,
            adjust: HashMap::new(),
            variants: HashMap::new(),
            right: String::new(),
            commit_bonus: HashMap::new(),
            single_override: HashMap::new(),
            fit: HashMap::new(),
            keys_logps: HashMap::new(),
        };
        ranking.scored = ranking.words_to_score();
        ranking.scored_set = ranking.scored.iter().cloned().collect();
        ranking.look_up_scores();
        ranking
    }

    /// The words worth the LM's time, the most used first.
    fn words_to_score(&self) -> Vec<String> {
        let (known, unknown): (Vec<&String>, Vec<&String>) = self
            .candidates
            .iter()
            .partition(|word| self.lexicon.contains(word));
        struct Known<'w> {
            word: &'w String,
            cost: i32,
            own: i64,
            occ: f64,
        }
        let mut known: Vec<Known> = known
            .into_iter()
            .map(|word| Known {
                word,
                cost: self.costs[word],
                own: self.personal.unigram(word),
                occ: self.lexicon.occ(word),
            })
            .collect();
        known.sort_by(|a, b| {
            (a.cost.cmp(&b.cost))
                .then(b.own.cmp(&a.own))
                .then_with(|| compare(b.occ, a.occ))
                .then_with(|| a.word.cmp(b.word))
        });
        let known = known
            .into_iter()
            .enumerate()
            .filter(|(place, known)| {
                *place < self.config.top_k
                    || known.own > 0
                    || self.copied.contains(known.word)
                    || self.is_custom(known.word)
            })
            .map(|(_, known)| known.word);
        known.chain(unknown).cloned().collect()
    }

    /// Give each word to score its score or its bound, and what adjusts them.
    fn look_up_scores(&mut self) {
        let Some(lm) = &mut self.lm else {
            return; // frequency alone orders the candidates
        };
        lm.scores.seconds = 0.0;
        lm.look_up(&self.scored);
        if let Some(fusion) = &mut self.fusion {
            let fusion = fusion.get_mut();
            self.right = NgramFusion::right_text(self.after, self.tuning);
            self.keys_logps = fusion.keys_logps(
                self.typing_lexicon,
                &self.scored,
                &self.costs,
                self.symbols,
                self.tuning,
            );
            self.adjust = fusion.adjustments(
                &self.scored,
                &self.keys_logps,
                &self.right,
                lm.scores,
                self.tuning,
            );
            self.variants = fusion.variant_groups(&self.scored, &self.right);
            let best = self.best_keys_logp();
            self.fit = (self.keys_logps.iter())
                .map(|(word, logp)| (word.clone(), (logp - best).exp()))
                .collect();
        }
        let scored = std::mem::take(&mut self.scored);
        for word in scored.iter().filter(|word| self.copied.contains(*word)) {
            *self.adjust.entry(word.clone()).or_default() += self.tuning.boost_bonus;
        }
        if self.lexicon.has_pack_bonus() || !self.personal.words().custom.is_empty() {
            for word in &scored {
                let bonus = self.added_word_bonus(word);
                self.add_nats(word, bonus);
            }
        }
        if self.rewards_full_chars() {
            for word in &scored {
                let spelled_out = self.costs[word] == 0
                    && word.starts_with(is_basic_cjk)
                    && !is_mixed_cjk_latin(word);
                if spelled_out {
                    self.add_nats(word, self.full_char_bonus(word));
                }
            }
        }
        self.prefer_default_pronouns(&scored);
        self.scored = scored;
    }

    fn add_nats(&mut self, word: &str, nats: f64) {
        if nats != 0.0 {
            *self.adjust.entry(word.to_string()).or_default() += nats;
        }
    }

    fn best_keys_logp(&self) -> f64 {
        let logps = self.keys_logps.values().copied();
        logps.reduce(f64::max).unwrap_or(0.0)
    }

    /// Whether the keys are whole syllables without tones, where longer texts
    /// would lose for their length alone (`Tuning::full_char_bonus`).
    fn rewards_full_chars(&self) -> bool {
        self.tuning.full_char_bonus > 0.0 && !has_tone(self.symbols) && !self.abbreviated
    }

    fn full_char_bonus(&self, word: &str) -> f64 {
        self.tuning.full_char_bonus * word.chars().count() as f64
    }

    /// The marked pronouns the user never wrote and the context lacks, each with
    /// its default.
    fn unused_pronouns(&self) -> impl Iterator<Item = (&'static str, &'static str)> + '_ {
        let penalized =
            self.tuning.pronoun_prefer_default && self.tuning.pronoun_default_nats > 0.0;
        let unused =
            |marked: &str| !self.context.contains(marked) && self.personal.unigram(marked) == 0;
        MARKED_PRONOUNS
            .into_iter()
            .filter(move |(marked, _)| penalized && unused(marked))
    }

    /// Put 她 below 他 and 妳 below 你 where both spellings are candidates.
    fn prefer_default_pronouns(&mut self, words: &[String]) {
        let pronouns: Vec<_> = self.unused_pronouns().collect();
        if pronouns.is_empty() {
            return;
        }
        for word in words {
            let mut nats = 0.0;
            for (marked, default) in &pronouns {
                let times = word.matches(marked).count();
                if times > 0 && self.scored_set.contains(&word.replace(marked, default)) {
                    nats -= self.tuning.pronoun_default_nats * times as f64;
                }
            }
            self.add_nats(word, nats);
        }
    }

    fn is_custom(&self, word: &str) -> bool {
        self.personal.words().custom.contains_key(word)
    }

    /// Whether `word`, typed as is, is or has a name of a pack or the user's: it
    /// looks mistyped to the LM, which hardly knows the name.
    fn is_added_name(&self, word: &str) -> bool {
        self.costs[word] == 0 && self.lexicon.pack_bonus_in(word) != 0.0
    }

    /// What `word` gains as one the user added (`Tuning::custom_bonus`), and for
    /// the added words in it, theirs or the domain packs'.
    fn added_word_bonus(&self, word: &str) -> f64 {
        let custom = if self.is_custom(word) && self.costs[word] == 0 {
            self.tuning.custom_bonus
        } else {
            0.0
        };
        custom + self.pack_bonus(word)
    }

    /// What `word` gains for the domain packs' words in it (`Tuning::pack_bonus`).
    fn pack_bonus(&self, word: &str) -> f64 {
        let bonus = self.lexicon.pack_bonus_in(word);
        let Some(fusion) = &self.fusion else {
            return 0.0;
        };
        if bonus == 0.0 || self.costs[word] > 0 {
            return 0.0;
        }
        let mut fusion = fusion.borrow_mut();
        let alignment =
            (fusion.typing).alignment(self.typing_lexicon, word, &self.typed, self.tuning);
        alignment.map_or(0.0, |alignment| {
            let abbreviated = (alignment.first_only + alignment.part) as f64;
            bonus * (1.0 - abbreviated / word.chars().count() as f64)
        })
    }

    // ------------------------------------------------------------ a word's key

    /// What `word` sorts by: typed-in-order matches first; within them the scored
    /// words by the mixture, then the rest by frequency. With `bounds`, a word
    /// without an exact score yet counts with its upper bound; without, among the
    /// rest, so that no loose bound outranks an exact score.
    fn key(&self, word: &str, bounds: bool) -> Key {
        let score = self
            .word_logp(word, bounds)
            .filter(|_| self.scored_set.contains(word))
            .map(|logp| self.mixture(word, logp) + self.pick_bonus(word));
        Key {
            cost: self.costs[word],
            has_logp: score.is_some(),
            score: score.unwrap_or_else(|| self.personal.unigram(word) as f64),
            frequency: self.frequency(word),
        }
    }

    fn frequency(&self, word: &str) -> f64 {
        let known = self.frequencies.get(word).copied();
        known.unwrap_or_else(|| log_count(self.lexicon.occ(word)))
    }

    fn pick_bonus(&self, word: &str) -> f64 {
        let picked = self.picked.and_then(|picked| picked.get(word));
        picked.map_or(0.0, |&times| {
            self.tuning.pick_bonus * (times as f64).ln_1p()
        })
    }

    /// `logp` with how much the user, and the text on the screen, uses the word.
    fn mixture(&self, word: &str, logp: f64) -> f64 {
        if let Some(v03) = self.v03 {
            // In nats, for the pieces of the word too: grows with each count, so
            // that forgetting a word never lifts it.
            return logp + v03.personal_log_bonus(self, word, self.tuning);
        }
        let (lm_weight, uni_weight, bi_weight) = self.config.weights;
        let mut used = 0.0;
        if self.personal_total != 0 {
            let own = self.personal.unigram(word) as f64;
            used = uni_weight * own / self.personal_total as f64;
        }
        if let Some(prev) = self.prev.filter(|_| self.prev_count != 0) {
            let after_prev = self.personal.bigram(prev, word) as f64;
            used += bi_weight * after_prev / self.prev_count as f64;
        }
        used += self.tuning.recent_weight * self.recent.share(word)
            + self.tuning.screen_weight * self.on_screen.share_ref(word);
        let p = lm_weight * logp.exp() + self.fit_of(word) * used;
        p.max(1e-300).ln()
    }

    fn fit_of(&self, word: &str) -> f64 {
        self.fit.get(word).copied().unwrap_or(1.0)
    }

    /// The LM's adjusted log-probability of `word`, or its bound if `bounds`
    /// (else `None`) until scored.
    fn own_logp(&self, word: &str, bounds: bool) -> Option<f64> {
        let scores = &*self.lm.as_ref()?.scores;
        let bound = || scores.bounds.get(word).filter(|_| bounds);
        let logp = scores.exact.get(word).or_else(bound)?;
        Some(logp + value_of(&self.adjust, word) + value_of(&self.commit_bonus, word))
    }

    /// `own_logp`; for a variant spelling, its group's best instead, less how far
    /// the n-gram puts it below the group's best spelling. Siblings count with
    /// bounds only as the word does, so a key with bounds still bounds the key
    /// once all are scored.
    fn word_logp(&self, word: &str, bounds: bool) -> Option<f64> {
        if let Some(score) = self.single_override.get(word) {
            return Some(score + value_of(&self.commit_bonus, word));
        }
        let own = self.own_logp(word, bounds)?;
        let Some((group, _)) = self.variants.get(word) else {
            return Some(own);
        };
        let best = (group.iter())
            .filter_map(|spelling| self.own_logp(spelling, bounds))
            .fold(own, f64::max);
        Some(best + self.spelling_nats(word))
    }

    /// What `word` loses to the best spelling of its variant group: 0 for that
    /// one and for a word without variants, else negative.
    fn spelling_nats(&self, word: &str) -> f64 {
        match (self.variants.get(word), &self.fusion) {
            (Some((_, best_spelling)), Some(fusion)) => {
                let spelling = fusion.borrow_mut().spelling_logp(word, &self.right);
                self.tuning.variant_ngram_weight * (spelling - best_spelling)
            }
            _ => 0.0,
        }
    }

    /// `word` and its variant spellings.
    fn spellings<'w>(&'w self, word: &'w String) -> &'w [String] {
        match self.variants.get(word) {
            Some((group, _)) => group,
            None => std::slice::from_ref(word),
        }
    }

    /// The words still bounded that the keys of `words` come from: the words
    /// themselves and their variant spellings, each once.
    fn unscored_spellings<'w>(&self, words: impl IntoIterator<Item = &'w String>) -> Vec<String> {
        let Some(lm) = &self.lm else {
            return Vec::new();
        };
        let mut seen = HashSet::new();
        let mut unscored = Vec::new();
        for word in words {
            for spelling in self.spellings(word) {
                if lm.scores.bounds.contains_key(spelling) && seen.insert(spelling.clone()) {
                    unscored.push(spelling.clone());
                }
            }
        }
        unscored
    }

    /// Whether scoring can no longer lower the word's key.
    fn is_final(&self, word: &String) -> bool {
        let bounds = self.lm.as_ref().map(|lm| &lm.scores.bounds);
        bounds.is_none_or(|bounds| !self.spellings(word).iter().any(|w| bounds.contains_key(w)))
    }

    // ------------------------------------------------------------ the order

    fn sorted(&self, bounds: bool) -> Vec<String> {
        sorted_by_key(self.candidates.clone(), |word| self.key(word, bounds))
    }

    /// All candidates, best first; page one (`RankConfig::exact_top`) as if every
    /// word had an exact score.
    fn order(&mut self) -> Vec<String> {
        let mut ranked = self.sorted(true);
        let Some(lm) = &self.lm else {
            return ranked;
        };
        let has_commit = lm.model.commit_token_id().is_some();
        let page = self.config.exact_top.unwrap_or(ranked.len());
        let page = page.min(ranked.len());
        let mut by_bounds = true; // whether words below page one are sorted by bounds
        if !ranked[..page].iter().all(|word| self.is_final(word)) {
            by_bounds = self.score_page(&ranked, page);
            ranked = self.sorted(by_bounds);
        }
        let tuning = self.tuning;
        let right: String = self.after.chars().take(tuning.right_lm_chars).collect();
        if !right.is_empty() {
            if tuning.right_lm_top > 0 {
                ranked = self.run_into(&right, ranked, by_bounds);
            }
            return ranked;
        }
        if tuning.commit_top > 0 && tuning.commit_weight > 0.0 && has_commit {
            ranked = self.commit_boundary(ranked, by_bounds);
        }
        if tuning.homophone_polish {
            ranked = self.homophone_polish(ranked);
        }
        if tuning.single_char_polish && ranked.len() >= 2 {
            ranked = self.polish_single_chars(ranked, by_bounds);
        }
        if let Some(v03) = self.v03 {
            let copy_scores = std::mem::take(&mut self.copy_scores);
            let symbols = self.symbols;
            ranked = v03.rerank(self, ranked, symbols, &copy_scores, tuning);
        }
        ranked
    }

    /// Score what page one needs. Returns whether the bounds of the other words
    /// may still order them.
    fn score_page(&mut self, ranked: &[String], page: usize) -> bool {
        let max_cost = match self.config.exact_top {
            Some(_) => self.costs[&ranked[page - 1]],
            None => i32::MAX,
        };
        let contenders = self.contenders(page, max_cost);
        let budget = (self.config.prefix_budget).filter(|_| self.config.exact_top.is_some());
        let Some(lm) = &mut self.lm else {
            return true;
        };
        let Some(budget) = budget else {
            lm.score(&contenders);
            return true;
        };
        if lm.fit(&contenders, budget) {
            lm.score(&contenders);
            lm.tighten(&self.scored);
            return true;
        }
        // Too much for one pass: first the words the budget is best spent on, then
        // the contenders those left, fewer now that page one's exact keys are
        // higher. Without this second pass they fell to the frequency tier (進度
        // for ㄐㄉ went from 3rd to 33rd).
        let first = self.best_within(budget, max_cost, &contenders);
        if let Some(lm) = &mut self.lm {
            lm.score(&first);
            lm.tighten(&self.scored);
        }
        let rest = self.contenders(page, max_cost);
        if let Some(lm) = &mut self.lm {
            lm.score(&rest);
        }
        false
    }

    /// The bounded words to score so that page one's keys are final: the bounded
    /// spellings of each word (within `max_cost`) whose key is not final yet and
    /// reaches the `page`-th of the keys words are sure to reach. No other word
    /// can change page one, since scoring only lowers a key.
    fn contenders(&self, page: usize, max_cost: i32) -> Vec<String> {
        let Some(lm) = &self.lm else {
            return Vec::new();
        };
        // The keys words are sure to reach: without bounds, of the words not
        // bounded themselves. That is the final key, or for a word whose variant
        // spelling is still bounded, what its scored spellings give it, which
        // scoring can only raise. With bounds, that sibling's could lift the word,
        // and so the floor, above where scoring leaves it, and words that belong
        // on the page would go unscored.
        let mut reached: Vec<Key> = self
            .candidates
            .iter()
            .filter(|word| !lm.scores.bounds.contains_key(*word))
            .map(|word| self.key(word, false))
            .collect();
        reached.sort_by(|a, b| b.compare(a));
        let floor = page.checked_sub(1).and_then(|last| reached.get(last));

        let mut keyed: Vec<(Key, String)> = self
            .candidates
            .iter()
            .filter(|word| self.costs[*word] <= max_cost && !self.is_final(word))
            .map(|word| (self.key(word, true), word.clone()))
            .filter(|(key, _)| floor.is_none_or(|floor| key.compare(floor).is_ge()))
            .collect();
        sort_keyed(&mut keyed);
        self.unscored_spellings(keyed.iter().map(|(_, word)| word))
    }

    /// The words to score with at most `budget` token prefixes: by the first
    /// token's score, the n-gram and frequency, best first, as long as their
    /// prefixes fit; then the contenders those prefixes complete.
    ///
    /// Prefixes already evaluated count against the budget too: when precomputing
    /// covered the best words, there is nothing left to evaluate here, and the
    /// second pass has less to do.
    fn best_within(&mut self, budget: usize, max_cost: i32, contenders: &[String]) -> Vec<String> {
        let Some(lm) = &mut self.lm else {
            return Vec::new();
        };
        let mut pool = Vec::new();
        for word in self.scored.iter().filter(|w| self.costs[*w] <= max_cost) {
            let prefixes = lm.prefixes(word);
            if prefixes.is_empty() {
                continue;
            }
            let after_prev = (self.prev)
                .filter(|_| self.prev_count != 0)
                .map_or(0, |prev| self.personal.bigram(prev, word));
            let own = self.personal.unigram(word);
            let corpus = or_half(self.lexicon.occ(word));
            let count = corpus + (100 * own) as f64 + (500 * after_prev) as f64;
            let logp = lm.first_logp(word) + value_of(&self.adjust, word);
            let priority = -(logp + self.tuning.priority_count_weight * count.ln());
            pool.push((self.costs[word], priority, word, prefixes));
        }
        pool.sort_by(|(cost, priority, ..), (other_cost, other_priority, ..)| {
            (cost.cmp(other_cost)).then_with(|| compare(*priority, *other_priority))
        });

        let mut spent: HashSet<PrefixKey> = HashSet::new();
        let mut chosen: Vec<String> = Vec::new();
        for (_, _, word, prefixes) in pool {
            let added = prefixes.difference(&spent).count();
            if spent.is_empty() || spent.len() + added <= budget {
                spent.extend(prefixes);
                if lm.scores.bounds.contains_key(word) {
                    chosen.push(word.clone());
                }
            }
        }
        for word in contenders {
            let prefixes = lm.prefixes(word);
            let is_ready = (prefixes.iter()).all(|p| spent.contains(p) || lm.is_evaluated(p));
            if is_ready && !chosen.contains(word) {
                chosen.push(word.clone());
            }
        }
        chosen
    }

    /// Give the first words exact scores if bounds ordered them. Below page one,
    /// an order by bounds may hold a word by its first-token bound, which a term
    /// for what follows the word would carry up past exact scores.
    fn score_head(&mut self, head: &[String], by_bounds: bool) {
        if by_bounds {
            let unscored = self.unscored_spellings(head);
            if let Some(lm) = &mut self.lm {
                lm.score(&unscored);
            }
        }
    }

    /// The first `right_lm_top` ranked again, by their keys with the LM's log
    /// P(`right`, the text after the cursor | context + word) added to the
    /// mixture's score. Those the LM did not score keep their keys, and equal keys
    /// their order.
    fn run_into(&mut self, right: &str, mut ranked: Vec<String>, by_bounds: bool) -> Vec<String> {
        let rest = ranked.split_off(self.tuning.right_lm_top.min(ranked.len()));
        self.score_head(&ranked, by_bounds);
        let mut keyed: Vec<(Key, String)> = ranked
            .into_iter()
            .map(|word| (self.key(&word, false), word))
            .collect();
        let scored: Vec<String> = keyed
            .iter()
            .filter(|(key, _)| key.has_logp)
            .map(|(_, word)| word.clone())
            .collect();
        if let Some(lm) = &mut self.lm {
            let logps = lm.right_logps(&scored, right);
            let keys = keyed.iter_mut().map(|(key, _)| key);
            for (key, logp) in keys.filter(|key| key.has_logp).zip(logps) {
                key.score += self.tuning.right_lm_weight * logp;
            }
        }
        sort_keyed(&mut keyed);
        keyed
            .into_iter()
            .map(|(_, word)| word)
            .chain(rest)
            .collect()
    }

    /// The first `commit_top` ranked again, with `commit_weight` · log
    /// P(<|commit|> | context + word) folded into each scored candidate's LM
    /// log-probability (leaving the personal, recent and screen shares untouched).
    fn commit_boundary(&mut self, mut ranked: Vec<String>, by_bounds: bool) -> Vec<String> {
        let rest = ranked.split_off(self.tuning.commit_top.min(ranked.len()));
        self.score_head(&ranked, by_bounds);
        if self.fold_in_commit(&ranked) {
            ranked = sorted_by_key(ranked, |word| self.key(word, false));
            self.commit_bonus.clear();
        }
        ranked.extend(rest);
        ranked
    }

    /// Give the words of `head` their commit bonus. Returns whether any has one.
    fn fold_in_commit(&mut self, head: &[String]) -> bool {
        let Some(lm) = &self.lm else {
            return false;
        };
        let mut seen = HashSet::new();
        let spellings: Vec<String> = head
            .iter()
            .filter(|word| self.scored_set.contains(*word))
            .flat_map(|word| self.spellings(word))
            .filter(|spelling| lm.scores.exact.contains_key(*spelling))
            .filter(|spelling| seen.insert(*spelling))
            .cloned()
            .collect();
        let (chinese, others): (Vec<String>, Vec<String>) =
            spellings.into_iter().partition(|spelling| {
                !self.tuning.context_english_boost || spelling.ends_with(is_basic_cjk)
            });
        let Some(lm) = self.lm.as_mut().filter(|_| !chinese.is_empty()) else {
            return false;
        };
        let weight = self.tuning.commit_weight;
        let mut logps = lm.commit_logps(&chinese);
        for (word, logp) in chinese.into_iter().zip(&logps) {
            self.commit_bonus.insert(word, weight * logp);
        }
        // English was never followed by <|commit|> in training (-20 nats): it gets
        // the median of the Chinese ones, so that <|commit|> stays neutral between
        // the two.
        logps.sort_by(|a, b| compare(*a, *b));
        let median = logps[logps.len() / 2];
        for word in others {
            self.commit_bonus.insert(word.clone(), weight * median);
            lm.scores.commit.insert(word, median);
        }
        true
    }

    /// Give every word with a commit score its bonus for it, until the caller
    /// clears them.
    fn set_commit_bonuses(&mut self) {
        if let Some(lm) = &self.lm {
            let weight = self.tuning.commit_weight;
            for (word, logp) in &lm.scores.commit {
                self.commit_bonus.insert(word.clone(), weight * logp);
            }
        }
    }

    // ------------------------------------------------------------ single characters

    /// Plan C: the everyday order of characters, but only for one complete
    /// syllable typed with its tone and with no Chinese right before it. There the
    /// LM knows too little to order them; the corpus counts do, with how often each
    /// character is read so (which keeps 的 below 第 for ㄉㄧˋ).
    ///
    /// Only places are exchanged: the characters of page one that earned their
    /// place without the user's own counts get each other's scores
    /// (`single_override`), so what follows page one stays below it. As in Python,
    /// those scores lack the commit bonus that the other words of page one have
    /// here, and may lift the characters above such a word.
    fn polish_single_chars(&mut self, ranked: Vec<String>, by_bounds: bool) -> Vec<String> {
        let (Some(lm), Some(fusion)) = (&self.lm, &self.fusion) else {
            return ranked;
        };
        let is_toned_syllable =
            has_tone(self.symbols) && self.lexicon.syllables().contains(&toneless(&self.typed));
        if !is_toned_syllable || !fusion.borrow().left().is_empty() {
            return ranked;
        }
        let tuning = self.tuning;
        let use_commit = tuning.commit_weight > 0.0
            && tuning.commit_top > 0
            && !lm.scores.commit.is_empty()
            && lm.model.commit_token_id().is_some();
        let page = self.config.exact_top.filter(|&top| top > 0).unwrap_or(9);
        let mut head_len = page.min(ranked.len());
        if use_commit {
            head_len = head_len.min(tuning.commit_top);
        }
        let (head, rest) = ranked.split_at(head_len);
        let Some((singles, slots)) = self.exchangeable_singles(head, rest, by_bounds, use_commit)
        else {
            return ranked;
        };

        if use_commit {
            self.set_commit_bonuses();
        }
        let ordered = self.by_everyday_use(&singles);
        self.assign_slots(&ordered, &slots);
        let mut polished = sorted_by_key(head.to_vec(), |word| self.key(word, by_bounds));
        self.commit_bonus.clear();
        polished.extend_from_slice(rest);
        polished
    }

    /// The characters of `head` that may exchange places, and their scores, the
    /// highest first; `None` if there are fewer than two. A character below what
    /// `rest` scores is in `head` by the user's counts alone: its score would drag
    /// another one below the words after page one.
    fn exchangeable_singles(
        &self,
        head: &[String],
        rest: &[String],
        by_bounds: bool,
        use_commit: bool,
    ) -> Option<(Vec<String>, Vec<f64>)> {
        const NO_CEILING: f64 = -1e9;
        let scores = &*self.lm.as_ref()?.scores;
        // Without any commit bonus, like the slots.
        let outside_ceiling = rest
            .iter()
            .filter(|word| self.costs[*word] == 0 && self.scored_set.contains(*word))
            .filter_map(|word| self.word_logp(word, by_bounds))
            .reduce(f64::max)
            .unwrap_or(NO_CEILING);
        let may_exchange = |word: &&String| {
            word.chars().count() == 1
                && self.costs[*word] == 0
                && self.keys_logps.contains_key(*word)
                && scores.exact.contains_key(*word)
                && (!use_commit || scores.commit.contains_key(*word))
        };
        let (singles, mut slots): (Vec<String>, Vec<f64>) = head
            .iter()
            .filter(may_exchange)
            .filter_map(|word| Some((word.clone(), self.word_logp(word, false)?)))
            .filter(|(_, logp)| *logp >= outside_ceiling)
            .unzip();
        slots.sort_by(|a, b| compare(*b, *a));
        (singles.len() >= 2).then_some((singles, slots))
    }

    /// `singles`, by the LM, the corpus counts and how likely each is read so.
    fn by_everyday_use(&self, singles: &[String]) -> Vec<String> {
        let tuning = self.tuning;
        let is_single = |word: &str| singles.iter().any(|single| single == word);
        let penalized: Vec<&str> = self
            .unused_pronouns()
            .filter(|(_, default)| is_single(default))
            .map(|(marked, _)| marked)
            .collect();
        let raw: HashMap<&str, f64> = singles
            .iter()
            .map(|word| {
                // The spellings of one character share their counts, so that 裡 does
                // not lose for being written 里 and 裏 too.
                let spellings = self.spellings(word).iter();
                let occ = python_sum(spellings.map(|spelling| self.lexicon.occ(spelling)));
                let logp = self.own_logp(word, false).unwrap_or(f64::NEG_INFINITY);
                let mut score = tuning.single_char_lm_weight * logp
                    + tuning.single_char_occ_weight * occ.ln_1p()
                    + tuning.single_char_keys_weight * value_of(&self.keys_logps, word);
                if penalized.contains(&word.as_str()) {
                    score -= tuning.pronoun_default_nats;
                }
                (word.as_str(), score)
            })
            .collect();
        let mut scored: Vec<(f64, f64, &String)> = singles
            .iter()
            .map(|word| {
                let best = self
                    .spellings(word)
                    .iter()
                    .filter_map(|spelling| raw.get(spelling.as_str()).copied())
                    .fold(raw[word.as_str()], f64::max);
                let score = best + self.spelling_nats(word);
                (score, self.lexicon.occ(word), word)
            })
            .collect();
        scored.sort_by(|(score, occ, word), (other_score, other_occ, other)| {
            (compare(*other_score, *score))
                .then_with(|| compare(*other_occ, *occ))
                .then_with(|| other.cmp(word))
        });
        scored
            .into_iter()
            .map(|(_, _, word)| word.clone())
            .collect()
    }

    /// Give each of `ordered` the slot at its place, and the other spellings of a
    /// character, wherever they are, a score as far below its slot as the n-gram
    /// puts them, so that what reranks later keeps their order.
    fn assign_slots(&mut self, ordered: &[String], slots: &[f64]) {
        let assigned: HashMap<&String, f64> = ordered.iter().zip(slots.iter().copied()).collect();
        let mut overrides: HashMap<String, f64> = assigned
            .iter()
            .map(|(word, slot)| (word.to_string(), *slot))
            .collect();
        let mut settled: HashSet<&String> = HashSet::new();
        for word in ordered.iter().filter(|w| self.variants.contains_key(*w)) {
            if settled.contains(word) {
                continue; // a better spelling of it came first
            }
            let group = self.spellings(word);
            settled.extend(group);
            let group_slot = assigned[word] - self.spelling_nats(word);
            for spelling in group.iter().filter(|spelling| *spelling != word) {
                let below = group_slot + self.spelling_nats(spelling);
                let slot = assigned.get(spelling).map_or(below, |slot| slot.min(below));
                if self.scored_set.contains(spelling) {
                    overrides.insert(spelling.clone(), slot);
                }
            }
        }
        for (word, slot) in overrides {
            let score = slot - value_of(&self.commit_bonus, &word);
            self.single_override.insert(word, score);
        }
    }
}

/// The words of `costs` as `found_order` has them, then the others by text.
fn in_found_order(costs: &HashMap<String, i32>, found_order: Vec<String>) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::with_capacity(costs.len());
    let mut candidates: Vec<String> = found_order
        .into_iter()
        .filter(|word| costs.contains_key(word) && seen.insert(word.clone()))
        .collect();
    let mut others: Vec<&String> = costs.keys().filter(|w| !seen.contains(*w)).collect();
    others.sort_unstable();
    candidates.extend(others.into_iter().cloned());
    candidates
}

/// A corpus count, with half a use for none (Python's `count or 0.5`).
fn or_half(count: f64) -> f64 {
    if count == 0.0 {
        0.5
    } else {
        count
    }
}

fn log_count(count: f64) -> f64 {
    or_half(count).ln()
}

fn value_of(map: &HashMap<String, f64>, word: &str) -> f64 {
    map.get(word).copied().unwrap_or(0.0)
}

/// Python's `"\u3400" <= ch <= "\u9fff"`; `zhuyin::is_cjk` takes more.
fn is_basic_cjk(ch: char) -> bool {
    matches!(ch, '\u{3400}'..='\u{9fff}')
}

impl V03RankingView for Ranking<'_> {
    fn lexicon(&self) -> &dyn V03Lexicon {
        self.v03_lexicon
    }
    fn personal(&self) -> &PersonalModel {
        self.personal
    }
    fn personal_total(&self) -> i64 {
        self.personal_total
    }
    fn scores(&self) -> Option<&LmScores> {
        self.lm.as_ref().map(|lm| &*lm.scores)
    }
    fn prev(&self) -> Option<&str> {
        self.prev
    }
    fn after(&self) -> &str {
        self.after
    }
    fn pieces(&self, word: &str) -> Option<&[String]> {
        self.pieces.get(word).map(Vec::as_slice)
    }
    fn cost(&self, word: &str) -> Option<i32> {
        self.costs.get(word).copied()
    }
    fn recent_share(&self, word: &str) -> f64 {
        self.recent.share(word)
    }
    fn screen_share(&self, word: &str) -> f64 {
        self.on_screen.share_ref(word)
    }
    fn pick_count(&self, word: &str) -> i64 {
        let picked = self.picked.and_then(|picked| picked.get(word));
        picked.copied().unwrap_or(0)
    }
    fn fit(&self, word: &str) -> f64 {
        self.fit_of(word)
    }
    fn keys_logp(&self, word: &str) -> Option<f64> {
        self.keys_logps.get(word).copied()
    }
    fn ngram_logp(&self, word: &str) -> Option<f64> {
        let fusion = self.fusion.as_ref()?;
        Some(fusion.borrow_mut().logp(word))
    }
    fn right_ngram_logp(&self, word: &str) -> Option<f64> {
        let fusion = self.fusion.as_ref().filter(|_| !self.right.is_empty())?;
        Some(fusion.borrow_mut().right_logp(word, &self.right))
    }
    fn word_logp(&self, word: &str, bounds: bool) -> Option<f64> {
        Ranking::word_logp(self, word, bounds)
    }
    fn key_score(&self, word: &str) -> Option<f64> {
        let key = self.key(word, false);
        key.has_logp.then_some(key.score)
    }
    fn commit_bonus_mut(&mut self) -> &mut HashMap<String, f64> {
        &mut self.commit_bonus
    }
}

#[cfg(test)]
mod tests;
