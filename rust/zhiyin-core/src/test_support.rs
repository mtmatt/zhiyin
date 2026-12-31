//! Replays what the Python engine did, recorded by
//! `tools/gen_rust_rescue_fixtures.py`, for the tests of `english`, `reorder`
//! and `fuzzy`; and a small lexicon, n-gram and LM ([`small`]) for those of
//! `joining`, `candidates` and `adapters`.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::ControlFlow;
use std::sync::LazyLock;

use serde::Deserialize;
use serde_json::Value;

use crate::english::{EnglishLexicon, EnglishSyllables};
use crate::fuzzy::{FuzzyEngine, FuzzyLexicon};
use crate::reorder::{ReorderEngine, ReorderFusion, ReorderLexicon, ReorderTables};
use crate::tuning::Tuning;
use crate::zhuyin::build_valid_groups;

pub mod small;

/// `(text, quality)` or `(text, cost)` pairs.
type Scored<T> = Vec<(String, T)>;
/// A `reorder::Variant`: groups, reorders, inversions, reordered.
type VariantFields = (Vec<String>, usize, usize, Vec<bool>);

#[derive(Deserialize)]
pub struct Fixture {
    /// name -> how many words, and the `occurrence_key` of them all, sorted.
    pub word_lists: HashMap<String, (usize, String)>,
    pub neighbors: HashMap<char, String>,
    syllables: String,
    reorder_toned: String,
    english_toned: String,
    /// Keys, and what they match without and with a lexicon word.
    pub english: Vec<(String, Scored<f64>, Scored<f64>)>,
    /// Symbols, and their variants.
    pub variants: Vec<(String, Vec<VariantFields>)>,
    pub reorder: Vec<Trace<(Vec<String>, bool)>>,
    pub fuzzy: Vec<Trace<Vec<String>>>,
}

/// One rescue: its input, what it asked the engine for, and what it returned.
#[derive(Deserialize)]
pub struct Trace<R> {
    pub symbols: String,
    pub ranked: Vec<String>,
    pub first_cost: Option<f64>,
    pub expected: R,
    #[serde(flatten)]
    pub answers: Answers,
}

#[derive(Deserialize)]
pub struct Answers {
    context: String,
    /// word -> question -> answer.
    words: HashMap<String, HashMap<String, Value>>,
    match_queries: usize,
    join_queries: usize,
    /// groups -> the matches read, then `None` if there were no more.
    matches: HashMap<String, Vec<Option<(String, i32)>>>,
    joins: HashMap<String, Scored<i32>>,
    lm_joins: HashMap<String, Scored<i32>>,
    nbest: HashMap<String, Vec<String>>,
    scored: Vec<Vec<String>>,
    ngram_weight: f64,
    has_left: bool,
}

pub static FIXTURE: LazyLock<Fixture> = LazyLock::new(|| {
    let bundled = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/english_reorder_fuzzy.json"
    );
    // A larger recording (--scale) can be checked without replacing the bundled one.
    let path = std::env::var("ZHIYIN_RESCUE_FIXTURE").unwrap_or(bundled.to_string());
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
});

/// The trace of ranking `symbols` after `context`.
pub fn find_trace<'a, R>(traces: &'a [Trace<R>], context: &str, symbols: &str) -> &'a Trace<R> {
    traces
        .iter()
        .find(|t| t.answers.context == context && t.symbols == symbols)
        .unwrap_or_else(|| panic!("no recording of {symbols} after {context:?}"))
}

/// The syllables of the real lexicon.
pub struct Syllables {
    plain: HashSet<String>,
    pub subseqs: HashSet<String>,
    reorder: ReorderTables,
    english: EnglishSyllables,
}

pub static SYLLABLES: LazyLock<Syllables> = LazyLock::new(|| {
    let plain = || FIXTURE.syllables.split(' ');
    Syllables {
        plain: plain().map(str::to_string).collect(),
        subseqs: build_valid_groups(plain()),
        reorder: ReorderTables::new(FIXTURE.reorder_toned.split(' '), plain()),
        english: EnglishSyllables::new(FIXTURE.english_toned.split(' '), plain()),
    }
});

impl EnglishLexicon for Syllables {
    fn syllables(&self) -> &HashSet<String> {
        &self.plain
    }

    fn english_syllables(&self) -> &EnglishSyllables {
        &self.english
    }
}

/// An engine that knows only the recorded answers, and panics when asked for
/// anything Python did not ask; [`Replay::assert_same_queries`] checks the rest.
pub struct Replay<'a> {
    answers: &'a Answers,
    pub tuning: Tuning,
    /// Words to pretend the user committed or copied.
    pub committed: Vec<String>,
    pub copied: Vec<String>,
    match_queries: RefCell<BTreeSet<String>>,
    join_queries: RefCell<BTreeSet<String>>,
    score_calls: RefCell<Vec<Vec<String>>>,
}

impl<'a> Replay<'a> {
    pub fn new(answers: &'a Answers) -> Self {
        Self {
            answers,
            tuning: Tuning::default(),
            committed: Vec::new(),
            copied: Vec::new(),
            match_queries: RefCell::default(),
            join_queries: RefCell::default(),
            score_calls: RefCell::default(),
        }
    }

    fn answer(&self, word: &str, question: &str) -> &'a Value {
        self.answers
            .words
            .get(word)
            .and_then(|answers| answers.get(question))
            .unwrap_or_else(|| panic!("Python did not ask for {question:?} of {word:?}"))
    }

    fn number(&self, word: &str, question: &str) -> f64 {
        self.answer(word, question).as_f64().unwrap()
    }

    fn flag(&self, word: &str, question: &str) -> bool {
        self.answer(word, question).as_bool().unwrap()
    }

    /// Whether no match, join or LM score was asked for.
    pub fn asked_nothing(&self) -> bool {
        self.match_queries.borrow().is_empty()
            && self.join_queries.borrow().is_empty()
            && self.score_calls.borrow().is_empty()
    }

    /// Checks that the rescue asked for as many matches and joins as Python did
    /// (those with no answer are not recorded, only counted), and for the same
    /// LM scores.
    pub fn assert_same_queries(&self) {
        let matched = self.match_queries.borrow().len();
        assert_eq!(matched, self.answers.match_queries);
        let joined = self.join_queries.borrow().len();
        assert_eq!(joined, self.answers.join_queries);
        assert_eq!(*self.score_calls.borrow(), self.answers.scored);
    }
}

impl FuzzyLexicon for Replay<'_> {
    fn contains(&self, word: &str) -> bool {
        self.flag(word, "known")
    }

    fn occ(&self, word: &str) -> f64 {
        self.number(word, "occ")
    }

    fn visit_matches(
        &self,
        groups: &[String],
        visit: &mut dyn FnMut(&str, i32) -> ControlFlow<()>,
    ) {
        let key = groups.join(" ");
        self.match_queries.borrow_mut().insert(key.clone());
        let Some(read) = self.answers.matches.get(&key) else {
            return;
        };
        for item in read {
            let Some((word, quality)) = item else {
                return;
            };
            if visit(word, *quality).is_break() {
                return;
            }
        }
        panic!("Python stopped reading the matches of {key:?} earlier");
    }

    fn join_by_frequency(&self, groups: &[String]) -> Vec<(String, i32)> {
        let key = groups.join(" ");
        let joins = self.answers.joins.get(&key).cloned();
        self.join_queries.borrow_mut().insert(key);
        joins.unwrap_or_default()
    }

    fn syllable_subseqs(&self) -> &HashSet<String> {
        &SYLLABLES.subseqs
    }
}

impl ReorderLexicon for Replay<'_> {
    fn syllables(&self) -> &HashSet<String> {
        &SYLLABLES.plain
    }

    fn reorder_tables(&self) -> &ReorderTables {
        &SYLLABLES.reorder
    }

    fn char_readings(&self, ch: char) -> Vec<String> {
        serde_json::from_value(self.answer(&ch.to_string(), "readings").clone()).unwrap()
    }

    fn reading_in_use(&self, ch: &str, syllable: &str) -> bool {
        self.flag(ch, &format!("in_use {syllable}"))
    }
}

impl FuzzyEngine for Replay<'_> {
    type Lexicon = Self;

    fn lexicon(&self) -> &Self {
        self
    }

    fn tuning(&self) -> &Tuning {
        &self.tuning
    }

    fn context(&self) -> &str {
        &self.answers.context
    }

    fn personal_count(&self, word: &str) -> i64 {
        if self.committed.iter().any(|w| w == word) {
            return 1;
        }
        self.answer(word, "count").as_i64().unwrap()
    }

    fn is_copied(&self, word: &str) -> bool {
        self.copied.iter().any(|w| w == word)
    }

    fn exact_score(&self, word: &str) -> Option<f64> {
        self.answer(word, "exact").as_f64()
    }

    fn score(&self, words: &[String]) -> HashMap<String, f64> {
        self.score_calls.borrow_mut().push(words.to_vec());
        words
            .iter()
            .map(|w| (w.clone(), self.number(w, "lm")))
            .collect()
    }
}

impl ReorderFusion for Replay<'_> {
    fn ngram_weight(&self) -> f64 {
        self.answers.ngram_weight
    }

    fn logp(&self, text: &str) -> f64 {
        self.number(text, "ngram")
    }

    fn has_left(&self) -> bool {
        self.answers.has_left
    }

    fn prior_logp(&self, word: &str, typed: &str) -> f64 {
        self.number(word, &format!("prior {typed}"))
    }

    fn aligns(&self, word: &str, typed: &str) -> bool {
        self.flag(word, &format!("aligns {typed}"))
    }

    fn lattice_nbest(&self, typed: &str, k: usize) -> Vec<String> {
        self.answers.nbest[&format!("{typed}|{k}")].clone()
    }
}

impl ReorderEngine for Replay<'_> {
    type Fusion = Self;

    fn fusion(&self) -> Option<&Self> {
        Some(self)
    }

    fn lm_join(
        &self,
        groups: &[String],
        beam: usize,
        keep: usize,
        whole: bool,
    ) -> Vec<(String, i32)> {
        self.answers.lm_joins[&format!("{}|{beam}|{keep}|{whole}", groups.join(" "))].clone()
    }
}
