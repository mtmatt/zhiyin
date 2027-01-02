//! Rescues mistyped input: words one wrong or missing key away, when the LM
//! finds them far likelier than anything the keys spell.
//! Matches `zhiyin/engine/fuzzy.py` 1-for-1.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;
use std::sync::LazyLock;

use crate::tuning::Tuning;
use crate::zhuyin::{category, key_of, segmentations, FINAL, MEDIAL};

/// `zhuyin.INITIALS`, in the order the variants are tried.
pub const INITIALS: [char; 21] = [
    'ㄅ', 'ㄆ', 'ㄇ', 'ㄈ', 'ㄉ', 'ㄊ', 'ㄋ', 'ㄌ', 'ㄍ', 'ㄎ', 'ㄏ', 'ㄐ', 'ㄑ', 'ㄒ', 'ㄓ', 'ㄔ',
    'ㄕ', 'ㄖ', 'ㄗ', 'ㄘ', 'ㄙ',
];

const KEY_ROWS: [&str; 4] = ["1234567890-", "qwertyuiop", "asdfghjkl;", "zxcvbnm,./"];

const SOUND_ALIKE: [(char, char); 7] = [
    ('ㄋ', 'ㄌ'),
    ('ㄓ', 'ㄗ'),
    ('ㄔ', 'ㄘ'),
    ('ㄕ', 'ㄙ'),
    ('ㄈ', 'ㄏ'),
    ('ㄅ', 'ㄈ'),
    ('ㄉ', 'ㄗ'),
];

/// Longer inputs are never rescued.
const MAX_SYMBOLS: usize = 24;
/// A fluent sentence: at least this many characters, above this LM score per character.
const FLUENT_MIN_CHARS: usize = 4;
const FLUENT_LOGP_PER_CHAR: f64 = -4.2;

/// What the rescues read of `Lexicon`.
pub trait FuzzyLexicon {
    /// `word in lexicon.readings`.
    fn contains(&self, word: &str) -> bool;

    /// `lexicon.occ.get(word, 0)`: fractional once the modern counts are merged in.
    fn occ(&self, word: &str) -> f64;

    /// `lexicon.match(groups)`: calls `visit(word, quality)` for the words typed
    /// by the groups, one per character, until it breaks. Quality 0: every
    /// group is a prefix of its syllable; 1: some group skips a symbol of it.
    /// Best first: all of quality 0 before those of 1, then by frequency.
    ///
    /// `visit` calls other methods of the lexicon and the engine, so hold no
    /// exclusive borrow meanwhile.
    fn visit_matches(&self, groups: &[String], visit: &mut dyn FnMut(&str, i32) -> ControlFlow<()>);

    /// `joining.join_by_frequency(lexicon, groups)` with its default beam and
    /// keep: `(text, quality)`, best first, with the worst quality of the words
    /// joined.
    fn join_by_frequency(&self, groups: &[String]) -> Vec<(String, i32)>;

    /// `lexicon.syllable_subseqs`: the `valid_groups` of [`segmentations`].
    fn syllable_subseqs(&self) -> &HashSet<String>;
}

/// What the rescues read of `Engine`. Methods take `&self`, so an
/// implementation keeps its memos behind interior mutability.
pub trait FuzzyEngine {
    type Lexicon: FuzzyLexicon;

    fn lexicon(&self) -> &Self::Lexicon;

    fn tuning(&self) -> &Tuning;

    /// `engine.context`: the text before the cursor.
    fn context(&self) -> &str;

    /// `engine.personal.uni.get(word, 0)`.
    fn personal_count(&self, word: &str) -> i64;

    /// `word in engine.copied.active()`.
    fn is_copied(&self, word: &str) -> bool;

    /// `engine.scores.exact.get(word)`.
    fn exact_score(&self, word: &str) -> Option<f64>;

    /// `engine.scores.of(words)`: log P(word | context) for every word asked
    /// for. Not remembered as exact scores: `exact_score` answers as before.
    fn score(&self, words: &[String]) -> HashMap<String, f64>;

    /// Log-probability reading prior (<= 0) of `word` read as `variant_typed`,
    /// or `0.0` when no typing model is attached. Keeps archaic secondary
    /// readings (e.g. `的` read `ㄉㄧˋ`) from winning fuzzy rescue on their
    /// dominant reading's LM score (`ㄉㄜ˙`).
    fn reading_prior(&self, _word: &str, _variant_typed: &str) -> f64 {
        0.0
    }
}

/// Each initial with the initials it is easily mistaken for: those one key
/// away in the same row or column (the rows taken as a grid, not staggered),
/// and those often confused in Taiwanese Mandarin.
static NEIGHBORS: LazyLock<Vec<(char, Vec<char>)>> = LazyLock::new(|| {
    INITIALS
        .iter()
        .map(|&a| {
            let mut others: Vec<char> = INITIALS
                .iter()
                .copied()
                .filter(|&b| is_adjacent(a, b) || is_sound_alike(a, b))
                .collect();
            others.sort_unstable();
            (a, others)
        })
        .collect()
});

fn key_place(symbol: char) -> Option<(usize, usize)> {
    let key = key_of(symbol)?;
    KEY_ROWS
        .iter()
        .enumerate()
        .find_map(|(row, keys)| keys.find(key).map(|col| (row, col)))
}

fn is_adjacent(a: char, b: char) -> bool {
    match (key_place(a), key_place(b)) {
        (Some((row_a, col_a)), Some((row_b, col_b))) => {
            row_a.abs_diff(row_b) + col_a.abs_diff(col_b) == 1
        }
        _ => false,
    }
}

fn is_sound_alike(a: char, b: char) -> bool {
    SOUND_ALIKE.contains(&(a, b)) || SOUND_ALIKE.contains(&(b, a))
}

/// The initials `symbol` is easily mistaken for, sorted; empty for anything else.
pub fn neighbors(symbol: char) -> &'static [char] {
    NEIGHBORS
        .iter()
        .find(|(initial, _)| *initial == symbol)
        .map_or(&[], |(_, others)| others)
}

/// Whether the rescues must leave `first` in front: a word the user committed
/// before, a copied one, or English.
pub(crate) fn is_protected<E: FuzzyEngine>(engine: &E, first: &str) -> bool {
    engine.personal_count(first) > 0
        || engine.is_copied(first)
        || (first.is_ascii() && first.bytes().any(|b| b.is_ascii_alphabetic()))
}

/// Whether the LM finds `first`, of 2+ characters and with the exact score
/// `known`, surprising in its context (`SURPRISE_TYPO_RESCUE`).
pub(crate) fn is_high_surprise<E: FuzzyEngine>(
    engine: &E,
    first: &str,
    known: Option<f64>,
) -> bool {
    let tuning = engine.tuning();
    let chars = first.chars().count();
    tuning.surprise_typo_rescue
        && !engine.context().trim().is_empty()
        && chars >= 2
        && known.is_some_and(|logp| logp / (chars as f64) < tuning.surprise_fuzzy_threshold)
}

/// Whether `text` is a sentence the LM finds fluent, given its exact score.
pub(crate) fn is_fluent_sentence(text: &str, known: Option<f64>) -> bool {
    let chars = text.chars().count();
    chars >= FLUENT_MIN_CHARS
        && known.is_some_and(|logp| logp / (chars as f64) > FLUENT_LOGP_PER_CHAR)
}

/// Order of two scores, highest first.
pub(crate) fn descending(a: f64, b: f64) -> Ordering {
    b.partial_cmp(&a).unwrap_or(Ordering::Equal)
}

/// `rescued`, then the rest of `ranked`.
pub(crate) fn with_in_front(rescued: Vec<String>, ranked: Vec<String>) -> Vec<String> {
    let mut out = rescued;
    let n_rescued = out.len();
    for word in ranked {
        if !out[..n_rescued].contains(&word) {
            out.push(word);
        }
    }
    out
}

/// `ranked`, with the words one key away in front that beat its first by
/// `FUZZY_PENALTY` nats of LM score. Nothing to rescue when the first is a
/// common lexicon word (unless high-surprise in context under
/// `SURPRISE_TYPO_RESCUE`), a fluent cost-0 multi-char sentence, one the user
/// committed before, or a copied one.
///
/// `first_cost` is Python's `costs.get(ranked[0])`; `None` counts as 0.
pub fn rescue<E: FuzzyEngine>(
    engine: &E,
    symbols: &[char],
    ranked: Vec<String>,
    first_cost: Option<f64>,
) -> Vec<String> {
    let Some(first) = ranked.first() else {
        return ranked;
    };
    if symbols.len() > MAX_SYMBOLS || is_protected(engine, first) {
        return ranked;
    }
    let (lexicon, tuning) = (engine.lexicon(), engine.tuning());
    let known = engine.exact_score(first);
    if first_cost.unwrap_or(0.0) == 0.0 && is_fluent_sentence(first, known) {
        return ranked;
    }
    let common_lex = lexicon.contains(first) && lexicon.occ(first) >= tuning.fuzzy_gate_occ as f64;
    let high_surprise = is_high_surprise(engine, first, known);
    if common_lex && !high_surprise {
        return ranked;
    }
    let candidates = words_near(
        engine,
        symbols,
        &ranked[..ranked.len().min(4)],
        high_surprise,
    );
    if candidates.is_empty() {
        return ranked;
    }
    let mut to_score: Vec<String> = candidates.iter().map(|c| c.word.clone()).collect();
    if known.is_none() {
        to_score.push(first.clone());
    }
    let logps = engine.score(&to_score);
    let to_beat = known.unwrap_or_else(|| logps[first.as_str()]);
    // A common first gets here only when it is high-surprise.
    let penalty = if high_surprise {
        tuning.fuzzy_surprise_penalty
    } else {
        tuning.fuzzy_penalty
    };
    let mut rescued: Vec<(String, f64)> = candidates
        .into_iter()
        .filter_map(|c| {
            let score = logps[c.word.as_str()] + c.reading_prior;
            (score - penalty > to_beat).then_some((c.word, score))
        })
        .collect();
    rescued.sort_by(|a, b| descending(a.1, b.1));
    let rescued = rescued.into_iter().map(|(word, _)| word).collect();
    with_in_front(rescued, ranked)
}

struct FuzzyCandidate {
    word: String,
    weight: f64,
    reading_prior: f64,
}

/// Words found so far with their weights and best reading priors, in the order found.
#[derive(Default)]
struct WeightedWords {
    items: Vec<FuzzyCandidate>,
    index: HashMap<String, usize>,
}

impl WeightedWords {
    fn contains(&self, word: &str) -> bool {
        self.index.contains_key(word)
    }

    /// Keep the larger of the word's weights and best reading prior across variants.
    fn raise(&mut self, word: &str, weight: f64, reading_prior: f64) {
        if let Some(&i) = self.index.get(word) {
            self.items[i].weight = self.items[i].weight.max(weight);
            self.items[i].reading_prior = self.items[i].reading_prior.max(reading_prior);
        } else {
            self.index.insert(word.to_string(), self.items.len());
            self.items.push(FuzzyCandidate {
                word: word.to_string(),
                weight,
                reading_prior,
            });
        }
    }

    /// The `limit` heaviest words with their best reading priors, equals in the order found.
    fn heaviest(mut self, limit: usize) -> Vec<FuzzyCandidate> {
        self.items.sort_by(|a, b| descending(a.weight, b.weight));
        self.items.truncate(limit);
        self.items
    }
}

/// Up to `FUZZY_MAX_CANDS` lexicon words (and short 2-word joins when
/// `allow_joins`) of 2+ characters that some variant of the symbols types in
/// order, the most used first, paired with their best reading prior.
fn words_near<E: FuzzyEngine>(
    engine: &E,
    symbols: &[char],
    exclude: &[String],
    allow_joins: bool,
) -> Vec<FuzzyCandidate> {
    let (lexicon, tuning) = (engine.lexicon(), engine.tuning());
    let excluded = |word: &str| exclude.iter().any(|w| w == word);
    let can_join = allow_joins && symbols.len() <= 8;
    let mut found = WeightedWords::default();
    for variant in variants(symbols) {
        let variant_typed: String = variant.iter().collect();
        for (groups, split_cost) in segmentations(&variant, 16, Some(lexicon.syllable_subseqs())) {
            if split_cost > 0 || groups.len() < 2 {
                continue;
            }
            lexicon.visit_matches(&groups, &mut |word, quality| {
                if quality != 0 || excluded(word) {
                    return ControlFlow::Continue(());
                }
                let (corpus, own) = (lexicon.occ(word), engine.personal_count(word));
                if corpus >= tuning.fuzzy_min_occ as f64 || own > 0 {
                    let prior = engine.reading_prior(word, &variant_typed);
                    found.raise(
                        word,
                        corpus + (own * tuning.fuzzy_personal_weight) as f64,
                        prior,
                    );
                }
                ControlFlow::Continue(())
            });
            if can_join && groups.len() <= 4 {
                let mut added = 0;
                for (text, quality) in lexicon.join_by_frequency(&groups) {
                    if quality != 0 || excluded(&text) || found.contains(&text) {
                        continue;
                    }
                    let prior = engine.reading_prior(&text, &variant_typed);
                    found.raise(&text, tuning.fuzzy_min_occ as f64, prior);
                    added += 1;
                    if added >= 2 {
                        break;
                    }
                }
            }
        }
    }
    found.heaviest(tuning.fuzzy_max_cands)
}

/// The symbols with one initial mistaken for a neighbor, or with the first
/// initial left out, when they start with none.
fn variants(symbols: &[char]) -> Vec<Vec<char>> {
    let mut out = Vec::new();
    for (i, &symbol) in symbols.iter().enumerate() {
        for &other in neighbors(symbol) {
            let mut variant = symbols.to_vec();
            variant[i] = other;
            out.push(variant);
        }
    }
    if symbols
        .first()
        .is_some_and(|&s| matches!(category(s), MEDIAL | FINAL))
    {
        for initial in INITIALS {
            let mut variant = Vec::with_capacity(symbols.len() + 1);
            variant.push(initial);
            variant.extend_from_slice(symbols);
            out.push(variant);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{find_trace, Replay, Trace, FIXTURE};
    use crate::zhuyin::dachen_symbol;

    type FuzzyTrace = Trace<Vec<String>>;

    fn run(engine: &Replay, trace: &FuzzyTrace) -> Vec<String> {
        let symbols: Vec<char> = trace.symbols.chars().collect();
        rescue(engine, &symbols, trace.ranked.clone(), trace.first_cost)
    }

    /// 比分 typed where 地方 fits (test_v070_upgrades.py, pillar 3).
    fn typo() -> &'static FuzzyTrace {
        find_trace(&FIXTURE.fuzzy, "我覺得其他", "ㄅㄧㄈ")
    }

    #[test]
    fn neighbors_match_python() {
        assert_eq!(FIXTURE.neighbors.len(), INITIALS.len());
        for (&initial, others) in &FIXTURE.neighbors {
            assert_eq!(&neighbors(initial).iter().collect::<String>(), others);
        }
        assert!(neighbors('ㄧ').is_empty());
    }

    #[test]
    fn rescues_match_python() {
        for trace in &FIXTURE.fuzzy {
            let engine = Replay::new(&trace.answers);
            assert_eq!(run(&engine, trace), trace.expected, "{}", trace.symbols);
            engine.assert_same_queries();
        }
    }

    #[test]
    fn surprising_typo_is_rescued() {
        let trace = typo();
        let mut engine = Replay::new(&trace.answers);
        assert_eq!(run(&engine, trace)[0], "地方");

        engine.tuning.surprise_typo_rescue = false;
        assert_eq!(run(&engine, trace), trace.ranked);
    }

    #[test]
    fn committed_and_copied_words_stay_first() {
        let trace = typo();
        let first = &trace.ranked[..1];

        let mut engine = Replay::new(&trace.answers);
        engine.committed = first.to_vec();
        assert_eq!(run(&engine, trace), trace.ranked);

        let mut engine = Replay::new(&trace.answers);
        engine.copied = first.to_vec();
        assert_eq!(run(&engine, trace), trace.ranked);
    }

    /// test_english_phrases.py, `test_fuzzy_rescue_skips_english_winner`.
    #[test]
    fn english_winner_stays_first() {
        let symbols: String = "git status".chars().filter_map(dachen_symbol).collect();
        let trace = find_trace(&FIXTURE.fuzzy, "", &symbols);
        let ranked = run(&Replay::new(&trace.answers), trace);
        assert_eq!(ranked[0], "git status");
        assert_eq!(ranked, trace.ranked);
    }

    #[test]
    fn long_input_is_left_alone() {
        let trace = typo();
        let engine = Replay::new(&trace.answers);
        let symbols = vec!['ㄅ'; 25];
        let ranked = rescue(&engine, &symbols, trace.ranked.clone(), trace.first_cost);
        assert_eq!(ranked, trace.ranked);
        assert!(engine.asked_nothing());
    }

    #[test]
    fn variants_replace_one_initial_or_add_the_first() {
        let of = |s: &str| -> Vec<String> {
            let symbols: Vec<char> = s.chars().collect();
            let found = variants(&symbols).into_iter();
            found.map(|v| v.into_iter().collect()).collect()
        };
        assert_eq!(of("ㄇㄚ").len(), neighbors('ㄇ').len());
        let no_initial = of("ㄚㄅ");
        assert_eq!(no_initial.len(), neighbors('ㄅ').len() + INITIALS.len());
        assert_eq!(no_initial.last().unwrap(), "ㄙㄚㄅ");
        assert!(of("").is_empty());
    }

    #[test]
    fn archaic_reading_prior_blocks_fuzzy_hijack() {
        struct Penalized<'a> {
            inner: Replay<'a>,
            penalized_word: &'static str,
            prior: f64,
        }
        impl<'a> FuzzyEngine for Penalized<'a> {
            type Lexicon = Replay<'a>;
            fn lexicon(&self) -> &Self::Lexicon {
                self.inner.lexicon()
            }
            fn tuning(&self) -> &Tuning {
                self.inner.tuning()
            }
            fn context(&self) -> &str {
                self.inner.context()
            }
            fn personal_count(&self, word: &str) -> i64 {
                self.inner.personal_count(word)
            }
            fn is_copied(&self, word: &str) -> bool {
                self.inner.is_copied(word)
            }
            fn exact_score(&self, word: &str) -> Option<f64> {
                self.inner.exact_score(word)
            }
            fn score(&self, words: &[String]) -> HashMap<String, f64> {
                self.inner.score(words)
            }
            fn reading_prior(&self, word: &str, _variant_typed: &str) -> f64 {
                if word == self.penalized_word {
                    self.prior
                } else {
                    0.0
                }
            }
        }

        let trace = typo();
        let symbols: Vec<char> = trace.symbols.chars().collect();
        let engine = Penalized {
            inner: Replay::new(&trace.answers),
            penalized_word: "地方",
            prior: -10.0,
        };
        let out = rescue(&engine, &symbols, trace.ranked.clone(), trace.first_cost);
        assert_ne!(out[0], "地方", "penalized archaic reading must not hijack");
    }
}
