//! What each module asks of the lexicon, the n-gram and the personal model,
//! answered by the real ones.
//!
//! The modules were ported one by one, each behind small traits of its own. A
//! trait that needs no more than the [`Lexicon`] is implemented on it. The
//! others get a view that holds the rest of what they need:
//!
//!   - [`CountedLexicon`]: the personal counts, which order the matches;
//!   - [`FusionView`]: the lexicon and the tuning, and the `&mut` that the
//!     n-gram's memos take behind the `&self` of [`ReorderFusion`];
//!   - [`EngineTerms`]: the user's own terms, which come before those learned.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;

use crate::cp950::is_traditional;
use crate::english::{EnglishLexicon, EnglishSyllables, TermMemory, UserTerms};
use crate::fuzzy::FuzzyLexicon;
use crate::joining::{join_by_frequency, JOIN_BEAM, JOIN_KEEP};
use crate::lexicon::Lexicon;
use crate::ngram::{NgramFusion, NgramLexicon};
use crate::personal::{LexiconView, PersonalModel};
use crate::reorder::{ReorderFusion, ReorderLexicon, ReorderTables};
use crate::session::SessionLexicon;
use crate::tuning::Tuning;
use crate::typing_model::TypingLexicon;
use crate::v03_ranker::V03Lexicon;

// ---------------------------------------------------------------- the lexicon alone

/// The syllables a single character is read as; none if it is no lexicon word.
fn char_syllables(lexicon: &Lexicon, character: &str) -> Vec<String> {
    lexicon
        .readings_of(character)
        .iter()
        .filter_map(|reading| reading.first())
        .map(|syllable| syllable.to_string())
        .collect()
}

/// The lexicon's words of one character, in its order.
fn single_chars(lexicon: &Lexicon) -> impl Iterator<Item = (char, &str)> {
    lexicon.words().filter_map(|word| {
        let mut characters = word.chars();
        let character = characters.next()?;
        characters.next().is_none().then_some((character, word))
    })
}

impl TypingLexicon for Lexicon {
    fn readings_version(&self) -> u64 {
        Lexicon::readings_version(self)
    }

    /// None for a learned phrase either: `cut` never returns one, and Python
    /// looks the pieces up in `lexicon.readings`.
    fn readings_of_word(&self, word: &str) -> &[Vec<String>] {
        LexiconView::word_readings(self, word).unwrap_or(&[])
    }

    fn single_char_readings(&self) -> Vec<(char, Vec<String>)> {
        single_chars(self)
            .map(|(character, word)| (character, char_syllables(self, word)))
            .collect()
    }

    fn reading_use_for(&self, ch: char, syl: &str) -> f64 {
        self.reading_use(ch.encode_utf8(&mut [0; 4]))
            .iter()
            .find(|(syllable, _)| *syllable == syl)
            .map_or(0.0, |&(_, count)| count)
    }

    fn reading_use_total(&self, ch: char) -> f64 {
        self.reading_use(ch.encode_utf8(&mut [0; 4]))
            .iter()
            .map(|(_, count)| count)
            .sum()
    }

    fn cut(&self, text: &str) -> Vec<String> {
        Lexicon::cut(self, text)
    }
}

impl NgramLexicon for Lexicon {
    fn reading_in_use(&self, ch: char, syl: &str) -> bool {
        Lexicon::reading_in_use(self, ch.encode_utf8(&mut [0; 4]), syl)
    }
}

impl SessionLexicon for Lexicon {
    fn occ(&self, word: &str) -> f64 {
        Lexicon::occ(self, word)
    }

    fn word_readings(&self, word: &str) -> Option<&[Vec<String>]> {
        LexiconView::word_readings(self, word)
    }

    fn readings_by_use(&self, word: &str) -> Vec<Vec<String>> {
        LexiconView::readings_by_use(self, word)
    }

    fn leads_for(&self, symbol: char) -> Vec<(char, f64)> {
        self.leads(symbol)
    }

    fn is_phrase(&self, word: &str) -> bool {
        Lexicon::is_phrase(self, word)
    }

    fn add_phrase(&mut self, word: &str, pieces: &[String]) {
        Lexicon::add_phrase(self, word, Some(pieces));
    }

    fn remove_phrase(&mut self, word: &str) {
        Lexicon::remove_phrase(self, word);
    }

    fn counts_changed(&mut self, words: &[String]) {
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        Lexicon::counts_changed(self, Some(&words));
    }
}

impl V03Lexicon for Lexicon {
    fn readings(&self, word: &str) -> Option<&[Vec<String>]> {
        LexiconView::word_readings(self, word)
    }

    fn is_syllable(&self, toneless_syllable: &str) -> bool {
        self.syllables().contains(toneless_syllable)
    }

    fn cut(&self, text: &str) -> Vec<String> {
        Lexicon::cut(self, text)
    }
}

impl EnglishLexicon for Lexicon {
    fn syllables(&self) -> &HashSet<String> {
        Lexicon::syllables(self)
    }

    fn english_syllables(&self) -> &EnglishSyllables {
        self.english_syllables.get_or_init(|| {
            let syllables = Lexicon::syllables(self).iter().map(String::as_str);
            EnglishSyllables::new(self.toned_syllables(), syllables)
        })
    }
}

// ---------------------------------------------------------------- the lexicon and the counts

/// The lexicon with the personal counts that order its matches.
#[derive(Clone, Copy)]
pub struct CountedLexicon<'a> {
    pub lexicon: &'a Lexicon,
    pub personal: &'a PersonalModel,
}

impl FuzzyLexicon for CountedLexicon<'_> {
    fn contains(&self, word: &str) -> bool {
        self.lexicon.contains(word)
    }

    fn occ(&self, word: &str) -> f64 {
        self.lexicon.occ(word)
    }

    fn visit_matches(
        &self,
        groups: &[String],
        visit: &mut dyn FnMut(&str, i32) -> ControlFlow<()>,
    ) {
        for found in self.lexicon.match_groups(self.personal, groups) {
            if visit(found.word, i32::from(found.quality)).is_break() {
                return;
            }
        }
    }

    fn join_by_frequency(&self, groups: &[String]) -> Vec<(String, i32)> {
        join_by_frequency(self.lexicon, self.personal, groups, JOIN_BEAM, JOIN_KEEP)
            .into_iter()
            .map(|(text, _, quality)| (text, quality))
            .collect()
    }

    fn syllable_subseqs(&self) -> &HashSet<String> {
        self.lexicon.syllable_subseqs()
    }
}

impl ReorderLexicon for CountedLexicon<'_> {
    fn syllables(&self) -> &HashSet<String> {
        self.lexicon.syllables()
    }

    fn reorder_tables(&self) -> &ReorderTables {
        let lexicon = self.lexicon;
        lexicon.reorder_tables.get_or_init(|| {
            let toned: Vec<String> = single_chars(lexicon)
                .filter(|(_, word)| is_traditional(word))
                .flat_map(|(_, word)| char_syllables(lexicon, word))
                .collect();
            ReorderTables::new(
                toned.iter().map(String::as_str),
                lexicon.syllables().iter().map(String::as_str),
            )
        })
    }

    fn char_readings(&self, ch: char) -> Vec<String> {
        char_syllables(self.lexicon, ch.encode_utf8(&mut [0; 4]))
    }

    fn reading_in_use(&self, ch: &str, syllable: &str) -> bool {
        self.lexicon.reading_in_use(ch, syllable)
    }
}

// ---------------------------------------------------------------- the n-gram

/// The n-gram fusion with what its typing model reads.
pub struct FusionView<'a> {
    fusion: RefCell<&'a mut NgramFusion>,
    lexicon: &'a Lexicon,
    tuning: &'a Tuning,
}

impl<'a> FusionView<'a> {
    pub fn new(fusion: &'a mut NgramFusion, lexicon: &'a Lexicon, tuning: &'a Tuning) -> Self {
        Self {
            fusion: RefCell::new(fusion),
            lexicon,
            tuning,
        }
    }
}

impl ReorderFusion for FusionView<'_> {
    fn ngram_weight(&self) -> f64 {
        self.fusion.borrow().ngram_weight(self.tuning)
    }

    fn logp(&self, text: &str) -> f64 {
        self.fusion.borrow_mut().logp(text)
    }

    fn has_left(&self) -> bool {
        !self.fusion.borrow().left().is_empty()
    }

    fn prior_logp(&self, word: &str, typed: &str) -> f64 {
        let typing = &mut self.fusion.borrow_mut().typing;
        typing.prior_logp(self.lexicon, word, typed, self.tuning)
    }

    fn aligns(&self, word: &str, typed: &str) -> bool {
        let typing = &mut self.fusion.borrow_mut().typing;
        typing
            .alignment(self.lexicon, word, typed, self.tuning)
            .is_some()
    }

    fn lattice_nbest(&self, typed: &str, k: usize) -> Vec<String> {
        let best = self.fusion.borrow_mut().lattice.nbest(typed, k);
        best.into_iter().map(|found| found.text).collect()
    }
}

// ---------------------------------------------------------------- the user's terms

/// The terms learned from the text the user types in.
impl UserTerms for PersonalModel {
    fn contains(&self, low: &str) -> bool {
        self.english().contains_key(low)
    }

    fn has_prefix(&self, prefix: &str) -> bool {
        self.english().keys().any(|low| low.starts_with(prefix))
    }

    fn form(&self, low: &str) -> Option<String> {
        self.english_form(low).map(str::to_string)
    }
}

/// The personal model alone does not know what was just typed, so to it no term
/// was: the session, which does, has its own `observe_context`.
impl TermMemory for PersonalModel {
    fn first_sighting(&mut self, key: &str) -> bool {
        PersonalModel::first_sighting(self, key)
    }

    fn take_typed(&mut self, _word: &str) -> bool {
        false
    }

    fn learn_english(&mut self, word: &str) {
        PersonalModel::learn_english(self, word, 1);
    }
}

/// `engine.english`, the terms in the user's messages, before those learned.
#[derive(Clone, Copy)]
pub struct EngineTerms<'a> {
    pub english: &'a HashMap<String, String>,
    pub personal: &'a PersonalModel,
}

impl UserTerms for EngineTerms<'_> {
    fn contains(&self, low: &str) -> bool {
        self.english.contains_key(low) || UserTerms::contains(self.personal, low)
    }

    fn has_prefix(&self, prefix: &str) -> bool {
        self.english.has_prefix(prefix) || self.personal.has_prefix(prefix)
    }

    fn form(&self, low: &str) -> Option<String> {
        let own = self.english.get(low).filter(|form| !form.is_empty());
        own.cloned().or_else(|| self.personal.form(low))
    }
}

#[cfg(test)]
mod tests;
