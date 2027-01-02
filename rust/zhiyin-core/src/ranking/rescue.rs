//! The ranking as the rescues of mistyped keys read it: `reorder`, then `fuzzy`.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;

use super::{Lm, Ranking};
use crate::fuzzy::{self, FuzzyEngine, FuzzyLexicon};
use crate::lexicon::Lexicon;
use crate::lm_scores::ContextLm;
use crate::mixed::is_mixed_cjk_latin;
use crate::ngram::NgramFusion;
use crate::personal::PersonalModel;
use crate::reorder::{self, ReorderEngine, ReorderFusion, ReorderLexicon, ReorderTables};
use crate::tuning::Tuning;
use crate::typing_model::TypingLexicon;

/// The joins of several words the rescues ask for (`joining.py`): each text with
/// its quality, 0 if every group is the start of its syllable, best first.
pub trait RescueJoins {
    /// `join_by_frequency(lexicon, groups)`, with its default beam and keep.
    fn by_frequency(&mut self, groups: &[String]) -> Vec<(String, i32)>;

    /// `LmJoiner.join([JoinJob(groups, beam, keep, whole)])[0]`
    /// (see `ReorderEngine::lm_join`); empty without a joiner.
    fn led_by_lm(
        &mut self,
        lm: &mut dyn ContextLm,
        groups: &[String],
        beam: usize,
        keep: usize,
        whole: bool,
    ) -> Vec<(String, i32)>;
}

type Joins<'c> = RefCell<&'c mut dyn RescueJoins>;

struct RescueLexicon<'c> {
    lexicon: &'c Lexicon,
    personal: &'c PersonalModel,
    tables: &'c ReorderTables,
    joins: &'c Joins<'c>,
}

struct RescueFusion<'c> {
    fusion: RefCell<&'c mut NgramFusion>,
    lexicon: &'c dyn TypingLexicon,
    tuning: &'c Tuning,
}

/// What a rescue reads. No borrow of a cell outlives the call that makes it.
struct RescueEngine<'c> {
    lexicon: RescueLexicon<'c>,
    fusion: Option<RescueFusion<'c>>,
    lm: RefCell<Lm<'c>>,
    copied: &'c HashSet<String>,
    context: &'c str,
    tuning: &'c Tuning,
}

impl Ranking<'_> {
    /// `ranked` with the words in front that the keys spell in another order or
    /// with one key mistaken, if the LM finds them far likelier than the first.
    pub(super) fn rescue(&mut self, ranked: Vec<String>) -> Vec<String> {
        const SHORTEST_SWAPPED: usize = 2;
        const SHORTEST_MISTYPED: usize = 3;
        let Some(lm) = &mut self.lm else {
            return ranked;
        };
        let joins: Joins = RefCell::new(&mut *self.joins);
        let engine = RescueEngine {
            lexicon: RescueLexicon {
                lexicon: self.lexicon,
                personal: self.personal,
                tables: self.reorder_tables,
                joins: &joins,
            },
            fusion: self.fusion.as_mut().map(|fusion| RescueFusion {
                fusion: RefCell::new(&mut **fusion.get_mut()),
                lexicon: self.typing_lexicon,
                tuning: self.tuning,
            }),
            lm: RefCell::new(Lm {
                model: &mut *lm.model,
                scores: &mut *lm.scores,
                tuning: self.tuning,
            }),
            copied: &self.copied,
            context: self.context,
            tuning: self.tuning,
        };
        let first_cost = self.costs.get(&ranked[0]).copied().map(f64::from);
        let mut ranked = ranked;
        if self.config.swaps && self.symbols.len() >= SHORTEST_SWAPPED {
            let is_rescued;
            (ranked, is_rescued) = reorder::rescue(&engine, self.symbols, ranked, first_cost);
            if is_rescued {
                return ranked;
            }
        }
        let is_mixed = ranked.iter().take(4).any(|word| is_mixed_cjk_latin(word));
        if self.config.fuzzy && self.symbols.len() >= SHORTEST_MISTYPED && !is_mixed {
            ranked = fuzzy::rescue(&engine, self.symbols, ranked, first_cost);
        }
        ranked
    }
}

impl FuzzyLexicon for RescueLexicon<'_> {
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
        self.joins.borrow_mut().by_frequency(groups)
    }

    fn syllable_subseqs(&self) -> &HashSet<String> {
        self.lexicon.syllable_subseqs()
    }
}

impl ReorderLexicon for RescueLexicon<'_> {
    fn syllables(&self) -> &HashSet<String> {
        self.lexicon.syllables()
    }

    fn reorder_tables(&self) -> &ReorderTables {
        self.tables
    }

    fn char_readings(&self, ch: char) -> Vec<String> {
        let readings = self.lexicon.readings_of(ch.encode_utf8(&mut [0; 4]));
        readings
            .into_iter()
            .map(|reading| reading.concat())
            .collect()
    }

    fn reading_in_use(&self, ch: &str, syllable: &str) -> bool {
        self.lexicon.reading_in_use(ch, syllable)
    }
}

impl<'c> FuzzyEngine for RescueEngine<'c> {
    type Lexicon = RescueLexicon<'c>;

    fn lexicon(&self) -> &Self::Lexicon {
        &self.lexicon
    }

    fn tuning(&self) -> &Tuning {
        self.tuning
    }

    fn context(&self) -> &str {
        self.context
    }

    fn personal_count(&self, word: &str) -> i64 {
        self.lexicon.personal.unigram(word)
    }

    fn is_copied(&self, word: &str) -> bool {
        self.copied.contains(word)
    }

    fn exact_score(&self, word: &str) -> Option<f64> {
        self.lm.borrow().scores.exact.get(word).copied()
    }

    /// Never kept in `LmScores::exact`: a word scored for a rescue would else be
    /// ranked by that score for keys that do not spell it. A word the LM failed to
    /// score is hopeless.
    fn score(&self, words: &[String]) -> HashMap<String, f64> {
        let lm = &mut *self.lm.borrow_mut();
        let mut logps = lm.scores.of(lm.model, words, self.tuning);
        for word in words {
            logps.entry(word.clone()).or_insert(f64::NEG_INFINITY);
        }
        logps
    }

    fn reading_prior(&self, word: &str, variant_typed: &str) -> f64 {
        let Some(fusion) = &self.fusion else {
            return 0.0;
        };
        fusion
            .fusion
            .borrow_mut()
            .typing
            .alignment(fusion.lexicon, word, variant_typed, fusion.tuning)
            .map_or(0.0, |al| al.prior)
    }
}

impl ReorderFusion for RescueFusion<'_> {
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
        let texts = self.fusion.borrow_mut().lattice.nbest(typed, k);
        texts.into_iter().map(|scored| scored.text).collect()
    }
}

impl<'c> ReorderEngine for RescueEngine<'c> {
    type Fusion = RescueFusion<'c>;

    fn fusion(&self) -> Option<&Self::Fusion> {
        self.fusion.as_ref()
    }

    fn lm_join(
        &self,
        groups: &[String],
        beam: usize,
        keep: usize,
        whole: bool,
    ) -> Vec<(String, i32)> {
        let lm = &mut *self.lm.borrow_mut();
        if !lm.model.has_tree_kernel() {
            return Vec::new();
        }
        let mut joins = self.lexicon.joins.borrow_mut();
        joins.led_by_lm(lm.model, groups, beam, keep, whole)
    }
}
