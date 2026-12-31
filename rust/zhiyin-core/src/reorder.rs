//! Recovers Zhuyin typed out of order within or across syllables.
//! Matches `zhiyin/engine/reorder.py` 1-for-1.
//!
//! Standard Dachen input splits hands between left-hand initials/tones and
//! right-hand medials/finals, so fast typing often transposes symbols inside a
//! syllable (ㄉㄢㄧˋ -> ㄉㄧㄢˋ, ㄛㄨˇ -> ㄨㄛˇ) or lets a tone or a final slip past
//! the next syllable's initial (ㄋㄧㄏˇㄠˇ -> ㄋㄧˇㄏㄠˇ, ㄗㄇㄣ -> ㄗㄣㄇ).
//!
//! First-symbol abbreviation lets out-of-order keys parse as nonsense joins at
//! cost 0 (單一腦, 子恩麼, 喔舞), so [`rescue`] promotes a reordered reading by its
//! LM score, and leaves common words, personal words, copied words and English
//! alone.
//!
//! The calls of [`segmentations`] differ on purpose, as in Python: the tone
//! swaps pass no `valid_groups`, the final swaps pass the lexicon's
//! `syllable_subseqs`.

use std::collections::HashSet;
use std::ops::ControlFlow;

use crate::fuzzy::{
    descending, is_fluent_sentence, is_high_surprise, is_protected, with_in_front, FuzzyEngine,
    FuzzyLexicon,
};
use crate::tuning::Tuning;
use crate::zhuyin::{
    category, is_cjk, is_tone, key_of, segmentations, strip_tone, FINAL, INITIAL, MEDIAL, TONE,
};

/// `reorder_variants`' default `limit`.
pub const VARIANT_LIMIT: usize = 4;

/// A syllable has at most one symbol of each category.
const MAX_SYLLABLE: usize = 4;
const BEAM_WIDTH: usize = 6;
/// The beam and the number of joins asked of the LM for one variant.
const LM_JOIN_BEAM: usize = 4;
const LM_JOIN_KEEP: usize = 4;
/// "No in-order parse", Python's `math.inf`.
const UNPARSED: usize = usize::MAX;
/// A long cost-0 first above this LM score per character yields to no shorter text.
const LONG_FIRST_LOGP_PER_CHAR: f64 = -4.8;

/// The syllables `_syllable_tables` caches on the lexicon. Like there, they are
/// built once and not renewed when packs change.
pub struct ReorderTables {
    toned: HashSet<String>,
    prefixes: HashSet<String>,
}

impl ReorderTables {
    /// `toned`: every reading of the lexicon's single characters that are in
    /// cp950 (`lexicon.is_traditional`). `syllables`: `lexicon.syllables`.
    pub fn new<'a>(
        toned: impl IntoIterator<Item = &'a str>,
        syllables: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        Self {
            toned: toned.into_iter().map(str::to_string).collect(),
            prefixes: syllable_prefixes(syllables),
        }
    }
}

/// Every non-empty prefix of the syllables, themselves included.
pub(crate) fn syllable_prefixes<'a>(
    syllables: impl IntoIterator<Item = &'a str>,
) -> HashSet<String> {
    let mut prefixes = HashSet::new();
    for syl in syllables {
        for (i, c) in syl.char_indices() {
            prefixes.insert(syl[..i + c.len_utf8()].to_string());
        }
    }
    prefixes
}

/// What reorder.py reads of `Lexicon`, besides what fuzzy.py does.
pub trait ReorderLexicon: FuzzyLexicon {
    /// `lexicon.syllables`: every toneless syllable a character is read as.
    fn syllables(&self) -> &HashSet<String>;

    /// `_syllable_tables(lexicon)`.
    fn reorder_tables(&self) -> &ReorderTables;

    /// The readings of a single character, `lexicon.readings.get(ch, ())`.
    fn char_readings(&self, ch: char) -> Vec<String>;

    /// `lexicon.reading_in_use(ch, syllable)`.
    fn reading_in_use(&self, ch: &str, syllable: &str) -> bool;
}

/// What reorder.py reads of `NgramFusion`.
pub trait ReorderFusion {
    /// `fusion.ngram_weight()`.
    fn ngram_weight(&self) -> f64;

    /// `fusion.logp(text)`.
    fn logp(&self, text: &str) -> f64;

    /// `bool(fusion._left)`: whether there is Chinese right before the cursor.
    fn has_left(&self) -> bool;

    /// `fusion.typing.prior_logp(word, typed)`.
    fn prior_logp(&self, word: &str, typed: &str) -> f64;

    /// `fusion.typing.alignment(word, typed) is not None`.
    fn aligns(&self, word: &str, typed: &str) -> bool;

    /// The texts of `fusion.lattice.nbest(typed, k)`, best first.
    fn lattice_nbest(&self, typed: &str, k: usize) -> Vec<String>;
}

/// What reorder.py reads of `Engine`, besides what fuzzy.py does.
pub trait ReorderEngine: FuzzyEngine<Lexicon: ReorderLexicon> {
    type Fusion: ReorderFusion;

    /// `engine.fusion`.
    fn fusion(&self) -> Option<&Self::Fusion>;

    /// `engine.joiner.join([JoinJob(groups, beam, keep, whole)])[0]` as
    /// `(text, quality)`, the quality as in [`FuzzyLexicon::visit_matches`]; empty
    /// without a joiner or its LM's tree kernel.
    ///
    /// `beam` partial texts go on per position and the best `keep` joins come
    /// back. `whole`: join only words whose every syllable is spelled out (its
    /// tone optional).
    fn lm_join(
        &self,
        groups: &[String],
        beam: usize,
        keep: usize,
        whole: bool,
    ) -> Vec<(String, i32)>;
}

/// One reading of the symbols in another order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Variant {
    /// The syllables, each in its canonical order.
    pub groups: Vec<String>,
    /// How many of them were typed out of order, plus the swaps across syllables.
    pub reorders: usize,
    /// Pairs of symbols typed in the wrong order.
    pub inversions: usize,
    /// Which groups were typed out of order.
    pub reordered: Vec<bool>,
}

impl Variant {
    /// One pair of symbols swapped across two syllables, each in order itself.
    fn swapped_across(groups: Vec<String>) -> Self {
        let reordered = vec![false; groups.len()];
        Self {
            groups,
            reorders: 1,
            inversions: 1,
            reordered,
        }
    }

    fn sort_key(&self) -> (usize, usize, usize) {
        (self.groups.len(), self.reorders, self.inversions)
    }
}

fn on_keyboard(symbols: &[char]) -> bool {
    symbols.iter().all(|&s| key_of(s).is_some())
}

fn has_tone(group: &str) -> bool {
    group.chars().any(is_tone)
}

fn has_groups(variants: &[Variant], groups: &[String]) -> bool {
    variants.iter().any(|v| v.groups == groups)
}

fn count_inversions(cats: &[u8]) -> usize {
    cats.iter()
        .enumerate()
        .map(|(i, a)| cats[i + 1..].iter().filter(|b| a > b).count())
        .sum()
}

/// Minimum number of valid in-order chunks covering `symbols`, or [`UNPARSED`]
/// if no legal in-order syllable/prefix segmentation exists.
fn min_inorder_chunks<L: ReorderLexicon>(symbols: &[char], lexicon: &L) -> usize {
    let tables = lexicon.reorder_tables();
    let n = symbols.len();
    let mut fewest = vec![UNPARSED; n + 1];
    fewest[0] = 0;
    for i in 0..n {
        if fewest[i] == UNPARSED || category(symbols[i]) == TONE {
            continue;
        }
        let mut chunk = String::new();
        let mut prev_cat = None;
        for (len, &symbol) in (1..=MAX_SYLLABLE).zip(&symbols[i..]) {
            let cat = category(symbol);
            if prev_cat.is_some_and(|prev| cat <= prev) {
                break;
            }
            prev_cat = Some(cat);
            chunk.push(symbol);
            let valid = len == 1
                || if cat == TONE {
                    tables.toned.contains(&chunk)
                } else {
                    // Syllables are prefixes of themselves.
                    tables.prefixes.contains(&chunk)
                };
            if valid {
                fewest[i + len] = fewest[i + len].min(fewest[i] + 1);
            }
        }
    }
    fewest[n]
}

/// A chunk of the symbols as one syllable.
struct Edge {
    end: usize,
    syllable: String,
    reordered: bool,
    inversions: usize,
}

/// The chunks starting at `start` that are a syllable, in order or not.
fn syllable_edges<L: ReorderLexicon>(symbols: &[char], start: usize, lexicon: &L) -> Vec<Edge> {
    let tables = lexicon.reorder_tables();
    let mut edges = Vec::new();
    let mut chunk: Vec<(u8, char)> = Vec::with_capacity(MAX_SYLLABLE);
    for (len, &symbol) in (1..=MAX_SYLLABLE).zip(&symbols[start..]) {
        let cat = category(symbol);
        if chunk.iter().any(|&(c, _)| c == cat) {
            break; // a repeated category cannot be one syllable
        }
        chunk.push((cat, symbol));
        let cats: Vec<u8> = chunk.iter().map(|&(c, _)| c).collect();
        let inversions = count_inversions(&cats);
        let mut ordered = chunk.clone();
        ordered.sort_unstable();
        let syllable: String = ordered.iter().map(|&(_, s)| s).collect();
        let is_syllable = if len == 1 {
            cat != TONE
        } else if cats.contains(&TONE) {
            tables.toned.contains(&syllable)
        } else if inversions == 0 {
            tables.prefixes.contains(&syllable)
        } else {
            lexicon.syllables().contains(&syllable)
        };
        if is_syllable {
            edges.push(Edge {
                end: start + len,
                syllable,
                reordered: inversions > 0,
                inversions,
            });
        }
    }
    edges
}

/// Find canonical Zhuyin syllable sequences produced by reordering symbols
/// within 2..4-symbol syllables (distinct categories) that strictly reduce the
/// syllable count compared to in-order parsing.
pub fn canonicalize_syllables<L: ReorderLexicon>(
    symbols: &[char],
    lexicon: &L,
    tuning: &Tuning,
    limit: usize,
) -> Vec<Variant> {
    let n = symbols.len();
    if n < 2 || !on_keyboard(symbols) {
        return Vec::new();
    }
    let base_chunks = min_inorder_chunks(symbols, lexicon);
    let max_reorders = tuning.swap_max_reorders.min(n.div_ceil(3));

    // Beam search over positions: beams[i] holds partial readings of symbols[..i].
    let mut beams: Vec<Vec<Variant>> = vec![Vec::new(); n + 1];
    beams[0].push(Variant {
        groups: Vec::new(),
        reorders: 0,
        inversions: 0,
        reordered: Vec::new(),
    });
    for i in 0..n {
        let edges = syllable_edges(symbols, i, lexicon);
        // Leaves beams[i + 1] unpruned, as Python's `continue` does.
        if beams[i].is_empty() || edges.is_empty() {
            continue;
        }
        for state in std::mem::take(&mut beams[i]) {
            if state.groups.len() + 1 >= base_chunks {
                continue;
            }
            for edge in &edges {
                let reorders = state.reorders + usize::from(edge.reordered);
                if reorders > max_reorders {
                    continue;
                }
                let mut next = state.clone();
                next.groups.push(edge.syllable.clone());
                next.reorders = reorders;
                next.inversions += edge.inversions;
                next.reordered.push(edge.reordered);
                beams[edge.end].push(next);
            }
        }
        if beams[i + 1].len() > BEAM_WIDTH {
            beams[i + 1] = best_distinct(std::mem::take(&mut beams[i + 1]), BEAM_WIDTH);
        }
    }
    let complete = std::mem::take(&mut beams[n]);
    best_distinct(
        complete.into_iter().filter(|v| v.reorders >= 1).collect(),
        limit,
    )
}

/// The first `limit` variants of distinct groups by (syllables, reorders, inversions).
fn best_distinct(mut variants: Vec<Variant>, limit: usize) -> Vec<Variant> {
    variants.sort_by_key(Variant::sort_key);
    let mut best: Vec<Variant> = Vec::new();
    for variant in variants {
        if best.len() >= limit {
            break;
        }
        if !has_groups(&best, &variant.groups) {
            best.push(variant);
        }
    }
    best
}

/// The first cost-0 split not in `found` whose groups are all whole syllables
/// or single symbols.
fn first_whole_split<L: ReorderLexicon>(
    splits: Vec<(Vec<String>, i32)>,
    found: &[Variant],
    lexicon: &L,
) -> Option<Vec<String>> {
    let toned = &lexicon.reorder_tables().toned;
    let is_whole = |g: &String| {
        if has_tone(g) {
            toned.contains(g)
        } else {
            lexicon.syllables().contains(g) || g.chars().count() == 1
        }
    };
    splits
        .into_iter()
        .find(|(groups, cost)| {
            *cost <= 0 && !has_groups(found, groups) && groups.iter().all(is_whole)
        })
        .map(|(groups, _)| groups)
}

/// Catch a tone mark that slipped past the next syllable's initial
/// (ㄋㄧㄏˇㄠˇ -> ㄋㄧˇㄏㄠˇ, ㄨㄛˇㄅㄨㄓˋㄉㄠˋ -> ㄨㄛˇㄅㄨˋㄓㄉㄠˋ).
fn cross_boundary_tone_swaps<L: ReorderLexicon>(
    symbols: &[char],
    lexicon: &L,
    limit: usize,
) -> Vec<Variant> {
    let n = symbols.len();
    let mut found = Vec::new();
    if n < 3 || !on_keyboard(symbols) {
        return found;
    }
    let base_chunks = min_inorder_chunks(symbols, lexicon);
    for i in 1..n - 1 {
        // An initial (or medial) right before a tone, after a symbol that is none.
        if !matches!(category(symbols[i]), INITIAL | MEDIAL)
            || category(symbols[i + 1]) != TONE
            || category(symbols[i - 1]) == TONE
        {
            continue;
        }
        let mut swapped = symbols.to_vec();
        swapped.swap(i, i + 1);
        let chunks = min_inorder_chunks(&swapped, lexicon);
        if chunks == UNPARSED || chunks > base_chunks {
            continue;
        }
        // Without valid_groups, as in Python.
        let splits = segmentations(&swapped, 8, None);
        if let Some(groups) = first_whole_split(splits, &found, lexicon) {
            found.push(Variant::swapped_across(groups));
        }
        if found.len() >= limit {
            break;
        }
    }
    found
}

/// Catch a final that slipped past the next syllable's initial when the user
/// typed an abbreviated trailing syllable (ㄗㄇㄣ -> ㄗㄣㄇ 怎麼, ㄩㄑㄝㄕㄇㄣ ->
/// ㄑㄩㄝㄕㄣㄇ 缺什麼).
///
/// Strictly gated to (initial or medial, initial, final) patterns where moving
/// the final left completes a valid toneless syllable.
fn cross_boundary_final_swaps<L: ReorderLexicon>(
    symbols: &[char],
    lexicon: &L,
    tuning: &Tuning,
    limit: usize,
) -> Vec<Variant> {
    let n = symbols.len();
    let mut found: Vec<Variant> = Vec::new();
    if n < 3 || !on_keyboard(symbols) {
        return found;
    }
    let cats: Vec<u8> = symbols.iter().map(|&s| category(s)).collect();
    let is_syllable = |parts: &[char]| {
        lexicon
            .syllables()
            .contains(&parts.iter().collect::<String>())
    };
    for i in 1..n - 1 {
        let is_pattern =
            matches!(cats[i - 1], INITIAL | MEDIAL) && cats[i] == INITIAL && cats[i + 1] == FINAL;
        if !is_pattern {
            continue;
        }
        let (before, last) = (symbols[i - 1], symbols[i + 1]);
        let completes = is_syllable(&[before, last])
            || (i >= 2
                && cats[i - 2] == INITIAL
                && cats[i - 1] == MEDIAL
                && is_syllable(&[symbols[i - 2], before, last]));
        if !completes {
            continue;
        }
        let mut swapped = symbols.to_vec();
        swapped.swap(i, i + 1);
        // First canonicalize any reorder left inside a syllable
        // (ㄩㄑㄝㄕㄣㄇ -> ㄑㄩㄝ ㄕㄣ ㄇ).
        for mut variant in canonicalize_syllables(&swapped, lexicon, tuning, 2) {
            if !has_groups(&found, &variant.groups) {
                variant.reorders += 1;
                variant.inversions += 1;
                found.push(variant);
                if found.len() >= limit {
                    return found;
                }
            }
        }
        // Also split the swapped symbols as they are, with valid_groups.
        let splits = segmentations(&swapped, 8, Some(lexicon.syllable_subseqs()));
        if let Some(groups) = first_whole_split(splits, &found, lexicon) {
            found.push(Variant::swapped_across(groups));
        }
        if found.len() >= limit {
            break;
        }
    }
    found
}

/// Top canonical Zhuyin syllable reorderings for `symbols`.
///
/// `include_final_swaps` is for high-surprise or cost > 0 rescues only, so
/// fluent inputs pay nothing for it.
pub fn reorder_variants<L: ReorderLexicon>(
    symbols: &[char],
    lexicon: &L,
    tuning: &Tuning,
    limit: usize,
    include_final_swaps: bool,
) -> Vec<Variant> {
    let mut variants = canonicalize_syllables(symbols, lexicon, tuning, limit);
    for variant in cross_boundary_tone_swaps(symbols, lexicon, limit) {
        if !has_groups(&variants, &variant.groups) {
            variants.push(variant);
            if variants.len() >= limit {
                break;
            }
        }
    }
    if include_final_swaps && tuning.surprise_typo_rescue {
        let mut extra = cross_boundary_final_swaps(symbols, lexicon, tuning, 4);
        extra.sort_by_key(Variant::sort_key);
        let mut added = 0;
        for variant in extra {
            if !has_groups(&variants, &variant.groups) {
                variants.push(variant);
                added += 1;
                if added >= 2 {
                    break;
                }
            }
        }
    }
    variants
}

/// Whether every syllable that was reordered is a COMPLETE syllable of `word`
/// (never an abbreviated prefix like ㄐㄧ -> 就 ㄐㄧㄡˋ).
fn spells_reordered<L: ReorderLexicon>(lexicon: &L, word: &str, variant: &Variant) -> bool {
    if word.chars().count() != variant.groups.len() {
        return true;
    }
    word.chars()
        .zip(&variant.groups)
        .zip(&variant.reordered)
        .filter(|(_, &reordered)| reordered)
        .all(|((ch, group), _)| {
            let toned = has_tone(group);
            lexicon.char_readings(ch).iter().any(|r| {
                if toned {
                    r == group
                } else {
                    strip_tone(r) == group
                }
            })
        })
}

/// Candidate words or joined phrases matching the variant's groups.
fn candidates_for<E: ReorderEngine>(engine: &E, variant: &Variant) -> Vec<String> {
    let (lexicon, tuning) = (engine.lexicon(), engine.tuning());
    let groups = &variant.groups;
    let max_cands = tuning.swap_rescue_max_cands;
    let mut found: Vec<String> = Vec::new();
    let add = |word: &str, found: &mut Vec<String>| {
        if !found.iter().any(|w| w == word) && spells_reordered(lexicon, word, variant) {
            found.push(word.to_string());
        }
    };

    // 1. Lexicon words and learned phrases. A single syllable fills the pool
    // with its homophones, but for archaic readings the user has no history with.
    let limit = if groups.len() == 1 { max_cands } else { 8 };
    let toned_syllable = groups.len() == 1 && has_tone(&groups[0]);
    lexicon.visit_matches(groups, &mut |word, quality| {
        if quality > 0
            || (toned_syllable
                && !lexicon.reading_in_use(word, &groups[0])
                && engine.personal_count(word) == 0)
        {
            return ControlFlow::Continue(());
        }
        add(word, &mut found);
        if found.len() >= limit {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    });

    // 2. Joins of several words, for phrases the lexicon lacks (我不知道, 很好吃).
    if groups.len() >= 2 {
        for (text, quality) in lexicon.join_by_frequency(groups) {
            if quality == 0 {
                add(&text, &mut found);
            }
            if found.len() >= max_cands {
                break;
            }
        }
        if groups.len() >= tuning.lm_min_groups {
            let whole = groups.len() > tuning.lm_max_abbreviated_groups;
            for (text, quality) in engine.lm_join(groups, LM_JOIN_BEAM, LM_JOIN_KEEP, whole) {
                if quality == 0 {
                    add(&text, &mut found);
                }
            }
        }
        if let Some(fusion) = engine.fusion() {
            // Syllables carry no tone, so this leaves toned input out too.
            if groups.iter().all(|g| lexicon.syllables().contains(g)) {
                for text in fusion.lattice_nbest(&groups.concat(), 4) {
                    if text.chars().count() == groups.len() {
                        add(&text, &mut found);
                    }
                }
            }
        }
    }
    found.truncate(max_cands);
    found
}

/// A word some variant of the symbols types.
struct Rescuable {
    word: String,
    /// The first variant that types it, as symbols and as an index.
    typed: String,
    variant: usize,
}

/// The words the variants type, each with its first variant. Multi-syllable
/// variants share the budget, so later parses are not starved, while a
/// single-syllable one may fill its whole homophone pool.
fn gather_words<E: ReorderEngine>(engine: &E, variants: &[Variant]) -> Vec<Rescuable> {
    let max_cands = engine.tuning().swap_rescue_max_cands;
    let shared = (max_cands / variants.len().max(1)).max(4);
    let mut words: Vec<Rescuable> = Vec::new();
    for (index, variant) in variants.iter().enumerate() {
        let budget = if variant.groups.len() == 1 {
            max_cands
        } else {
            shared
        };
        let mut added = 0;
        for word in candidates_for(engine, variant) {
            if !words.iter().any(|w| w.word == word) {
                words.push(Rescuable {
                    word,
                    typed: variant.groups.concat(),
                    variant: index,
                });
                added += 1;
            }
            if added >= budget || words.len() >= max_cands {
                break;
            }
        }
        if words.len() >= max_cands {
            break;
        }
    }
    words
}

/// The LM score of `first` with the n-gram and the reading prior, to compare
/// with the rescued words' [`score_word`].
fn score_first<E: ReorderEngine>(
    engine: &E,
    first: &str,
    first_lm: f64,
    first_cost: f64,
    symbols: &[char],
    variants: &[Variant],
    words: &[Rescuable],
) -> f64 {
    let Some(fusion) = engine.fusion() else {
        return first_lm;
    };
    if !first.chars().all(is_cjk) {
        return first_lm;
    }
    let score = first_lm + fusion.ngram_weight() * fusion.logp(first);
    if first_cost == 0.0 {
        return score + fusion.prior_logp(first, &symbols.iter().collect::<String>());
    }
    if let Some(found) = words.iter().find(|w| w.word == first) {
        return score + fusion.prior_logp(first, &found.typed);
    }
    // A cost >= 1 fallback (其 on ㄧㄐˉ): the prior of the primary canonical
    // reading, if it aligns.
    let primary = variants[0].groups.concat();
    if fusion.aligns(first, &primary) {
        score + fusion.prior_logp(first, &primary)
    } else {
        score
    }
}

/// `_score_candidate`: LM, n-gram and reading prior together.
fn score_word<F: ReorderFusion>(fusion: Option<&F>, word: &str, typed: &str, lm_logp: f64) -> f64 {
    match fusion {
        Some(fusion) if word.starts_with(is_cjk) => {
            lm_logp + fusion.ngram_weight() * fusion.logp(word) + fusion.prior_logp(word, typed)
        }
        _ => lm_logp,
    }
}

/// Promote high-confidence out-of-order Zhuyin words/phrases when the in-order
/// top candidate is a poor match (a nonsense join like 單一腦 or 喔舞, or a
/// cost >= 1 fallback like 其 on ㄧㄐˉ). Returns the new ranking and whether
/// anything was rescued.
///
/// Never hijacks a cost-0 common lexicon word (`SWAP_RESCUE_GATE_OCC`), unless
/// it is high-surprise in context, nor a personal word, a copied word or
/// English: first-symbol abbreviations (ㄧㄐ -> 以及, ㄨㄇ -> 我們) stay intact.
///
/// `first_cost` is Python's `costs.get(ranked[0])`; `None` counts as 1.
pub fn rescue<E: ReorderEngine>(
    engine: &E,
    symbols: &[char],
    ranked: Vec<String>,
    first_cost: Option<f64>,
) -> (Vec<String>, bool) {
    match rescued_words(engine, symbols, &ranked, first_cost.unwrap_or(1.0)) {
        Some(rescued) => (with_in_front(rescued, ranked), true),
        None => (ranked, false),
    }
}

/// The words [`rescue`] puts in front, best first; `None` if there are none.
fn rescued_words<E: ReorderEngine>(
    engine: &E,
    symbols: &[char],
    ranked: &[String],
    first_cost: f64,
) -> Option<Vec<String>> {
    let first = ranked.first()?;
    if symbols.len() < 2 || !on_keyboard(symbols) || is_protected(engine, first) {
        return None;
    }
    let (lexicon, tuning) = (engine.lexicon(), engine.tuning());
    let known = engine.exact_score(first);
    let common_lex = first_cost == 0.0
        && lexicon.contains(first)
        && lexicon.occ(first) >= tuning.swap_rescue_gate_occ as f64;
    let high_surprise = is_high_surprise(engine, first, known);
    if common_lex && !high_surprise {
        return None;
    }
    let first_is_cjk = first.chars().all(is_cjk);
    if first_cost == 0.0 && first_is_cjk && is_fluent_sentence(first, known) {
        return None;
    }

    let variants = reorder_variants(
        symbols,
        lexicon,
        tuning,
        VARIANT_LIMIT,
        high_surprise || first_cost > 0.0,
    );
    let words = gather_words(engine, &variants);
    if words.is_empty() {
        return None;
    }

    let mut to_score: Vec<String> = words.iter().map(|w| w.word.clone()).collect();
    if known.is_none() && !to_score.contains(first) {
        to_score.push(first.clone());
    }
    let logps = engine.score(&to_score);
    let first_lm = known.unwrap_or_else(|| logps[first.as_str()]);
    let first_score = score_first(
        engine, first, first_lm, first_cost, symbols, &variants, &words,
    );

    // Nats a reordered word must beat `first` by: a cost-0 match is what the
    // keys say, a cost >= 1 lexicon word a weak one, any other join garbage.
    let margin = if first_cost == 0.0 {
        if common_lex {
            tuning.fuzzy_surprise_penalty
        } else {
            tuning.swap_rescue_penalty
        }
    } else if lexicon.contains(first) {
        1.5
    } else {
        1.0
    };

    // A shorter text saves sequence log-probability: not a reason to replace a
    // fluent long sentence.
    let first_chars = first.chars().count();
    let first_fluent_long = first_cost == 0.0
        && first_is_cjk
        && first_chars >= 4
        && first_lm / (first_chars as f64) > LONG_FIRST_LOGP_PER_CHAR;

    let fusion = engine.fusion();
    let mut scored: Vec<(&Rescuable, f64)> = Vec::new();
    for found in &words {
        if found.word == *first || (first_fluent_long && found.word.chars().count() < first_chars) {
            continue;
        }
        let score = score_word(fusion, &found.word, &found.typed, logps[&found.word]);
        let reorders = variants[found.variant].reorders;
        let extra_penalty = 0.5 * reorders.saturating_sub(1) as f64;
        if score - margin - extra_penalty > first_score {
            scored.push((found, score - extra_penalty));
        }
    }
    if scored.is_empty() {
        return None;
    }

    // Toned single syllables with no Chinese on the left are ordered by the
    // reading-conditioned balance of single-character ranking, so everyday
    // characters (機, 基, 雞) lead.
    let single_char = |found: &Rescuable| {
        let groups = &variants[found.variant].groups;
        found.word.chars().count() == 1 && groups.len() == 1 && has_tone(&groups[0])
    };
    match fusion {
        Some(fusion) if !fusion.has_left() && scored.iter().all(|(w, _)| single_char(w)) => {
            for (found, score) in &mut scored {
                let word = &found.word;
                let lm = logps[word] + fusion.ngram_weight() * fusion.logp(word);
                *score = tuning.single_char_lm_weight * lm
                    + tuning.single_char_occ_weight * lexicon.occ(word).ln_1p()
                    + tuning.single_char_keys_weight * fusion.prior_logp(word, &found.typed);
            }
            scored.sort_by(|a, b| descending(a.1, b.1));
        }
        _ => scored.sort_by(|a, b| {
            descending(a.1, b.1)
                .then_with(|| descending(lexicon.occ(&a.0.word), lexicon.occ(&b.0.word)))
        }),
    }
    Some(scored.into_iter().map(|(w, _)| w.word.clone()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{find_trace, Replay, Trace, FIXTURE};

    type ReorderTrace = Trace<(Vec<String>, bool)>;

    fn chars(s: &str) -> Vec<char> {
        s.chars().collect()
    }

    fn groups(s: &str) -> Vec<String> {
        s.split(' ').map(str::to_string).collect()
    }

    /// Any recorded engine: they all have the real lexicon's syllables.
    fn lexicon() -> Replay<'static> {
        Replay::new(&FIXTURE.reorder[0].answers)
    }

    fn canonicalize(symbols: &str) -> Vec<Variant> {
        let tuning = Tuning::default();
        canonicalize_syllables(&chars(symbols), &lexicon(), &tuning, VARIANT_LIMIT)
    }

    fn variants(symbols: &str, include_final_swaps: bool) -> Vec<Variant> {
        reorder_variants(
            &chars(symbols),
            &lexicon(),
            &Tuning::default(),
            VARIANT_LIMIT,
            include_final_swaps,
        )
    }

    fn run(engine: &Replay, trace: &ReorderTrace) -> (Vec<String>, bool) {
        let symbols = chars(&trace.symbols);
        rescue(engine, &symbols, trace.ranked.clone(), trace.first_cost)
    }

    /// The first word after the rescue, and whether anything was rescued.
    fn first_after_rescue(context: &str, symbols: &str) -> (String, bool) {
        let trace = find_trace(&FIXTURE.reorder, context, symbols);
        let (mut ranked, rescued) = run(&Replay::new(&trace.answers), trace);
        (ranked.swap_remove(0), rescued)
    }

    fn assert_one_of(first: &str, allowed: &str, symbols: &str) {
        assert!(
            allowed.split(' ').any(|w| w == first),
            "{symbols} -> {first}"
        );
    }

    #[test]
    fn variants_match_python() {
        for (symbols, expected) in &FIXTURE.variants {
            let found: Vec<_> = variants(symbols, true)
                .into_iter()
                .map(|v| (v.groups, v.reorders, v.inversions, v.reordered))
                .collect();
            assert_eq!(&found, expected, "{symbols}");
        }
    }

    #[test]
    fn rescues_match_python() {
        for trace in &FIXTURE.reorder {
            let engine = Replay::new(&trace.answers);
            assert_eq!(run(&engine, trace), trace.expected, "{}", trace.symbols);
            engine.assert_same_queries();
        }
    }

    // ---- tests/test_zhuyin_reorder.py

    #[test]
    fn intra_syllable_and_multi_syllable_canonicalization() {
        for (symbols, expected) in [
            ("ㄛㄨˇ", "ㄨㄛˇ"),
            ("ㄨˇㄛ", "ㄨㄛˇ"),
            ("ㄛㄨ", "ㄨㄛ"),
            ("ㄠㄏ", "ㄏㄠ"),
            ("ㄧㄐˉ", "ㄐㄧˉ"),
            ("ㄉㄢㄧˋㄋㄠˇ", "ㄉㄧㄢˋ ㄋㄠˇ"),
            ("ㄉㄧˋㄢㄋㄠˇ", "ㄉㄧㄢˋ ㄋㄠˇ"),
            ("ㄉˋㄧㄢㄋㄠˇ", "ㄉㄧㄢˋ ㄋㄠˇ"),
            ("ㄐㄣㄧˉㄊㄢㄧˉ", "ㄐㄧㄣˉ ㄊㄧㄢˉ"),
            ("ㄨㄛˇㄅˋㄨㄓㄉㄠˋ", "ㄨㄛˇ ㄅㄨˋ ㄓ ㄉㄠˋ"),
            ("ㄨㄛˇˋㄅㄨ", "ㄨㄛˇ ㄅㄨˋ"),
            ("ㄧㄢㄐˋ", "ㄐㄧㄢˋ"),
        ] {
            let found = canonicalize(symbols);
            let expected = groups(expected);
            assert!(has_groups(&found, &expected), "{symbols} -> {found:?}");
        }
    }

    #[test]
    fn tones_typed_after_the_next_initial_are_moved_back() {
        for (symbols, expected) in [
            ("ㄋㄧㄏˇㄠˇ", "ㄋㄧˇ ㄏㄠˇ"),
            ("ㄨㄛㄇˇㄣ˙", "ㄨㄛˇ ㄇㄣ˙"),
            ("ㄨㄛˇㄅㄨㄓˋㄉㄠˋ", "ㄨㄛˇ ㄅㄨˋ ㄓ ㄉㄠˋ"),
        ] {
            let found = variants(symbols, false);
            let expected = groups(expected);
            assert!(has_groups(&found, &expected), "{symbols} -> {found:?}");
        }
    }

    #[test]
    fn clean_inputs_produce_no_reorders() {
        for symbols in [
            "ㄅㄓㄉ",
            "ㄌㄧㄠˇㄐ",
            "ㄐㄧㄣˉㄊㄧㄢˉㄊㄧㄢˉㄑㄧˋㄏㄣˇㄏㄠˇ",
            "ㄨㄛˇㄇㄣ˙",
        ] {
            assert_eq!(canonicalize(symbols), [], "{symbols}");
        }
    }

    #[test]
    fn out_of_order_words_and_phrases_recover_to_top1() {
        for (context, symbols, allowed) in [
            ("", "ㄧㄐˉ", "機 基 雞 積"),
            ("", "ㄠㄏ", "好"),
            ("", "ㄠㄏˇ", "好"),
            ("", "ㄏˇㄠ", "好"),
            ("", "ㄛㄨ", "我"),
            ("", "ㄛㄨˇ", "我"),
            ("", "ㄨˇㄛ", "我"),
            ("", "ㄇ˙ㄣ", "們"),
            ("", "ㄨㄛˇㄇ˙ㄣ", "我們"),
            ("", "ㄛㄨˇㄇㄣ˙", "我們"),
            ("", "ㄛㄨㄇㄣ", "我們"),
            ("", "ㄨㄛㄣㄇ", "我們"),
            ("", "ㄨㄛㄇˇㄣ˙", "我們"),
            ("", "ㄋㄧˇㄠㄏˇ", "你好"),
            ("", "ㄋㄧˇㄏˇㄠ", "你好"),
            ("", "ㄋㄧㄏˇㄠˇ", "你好"),
            ("", "ㄒㄧˇㄏㄢㄨˉ", "喜歡"),
            ("", "ㄒㄧˇㄏㄨˉㄢ", "喜歡"),
            ("", "ㄒㄧㄏㄢㄨ", "喜歡"),
            ("", "ㄒㄝㄧˋㄒㄧㄝˋ", "謝謝"),
            ("", "ㄒㄝㄧㄒㄧㄝ", "謝謝"),
            ("", "ㄉㄢㄧˋㄋㄠˇ", "電腦"),
            ("", "ㄉㄧˋㄢㄋㄠˇ", "電腦"),
            ("", "ㄉˋㄧㄢㄋㄠˇ", "電腦"),
            ("", "ㄉㄢㄧㄋㄠ", "電腦"),
            ("", "ㄗˇㄣㄇㄜ˙", "怎麼"),
            ("", "ㄇㄟˊㄡㄧˇ", "沒有"),
            ("", "ㄇㄟㄡㄧ", "沒有"),
            ("", "ㄨㄛˇㄅˋㄨㄓㄉㄠˋ", "我不知道"),
            ("", "ㄨㄛˇㄅㄨㄓˋㄉㄠˋ", "我不知道"),
            ("", "ㄨㄛˇˋㄅㄨ", "我不"),
            ("", "ㄐㄧㄣˉㄊㄢㄧˉ", "今天"),
            ("", "ㄐㄧㄣㄊㄢㄧ", "今天"),
            ("", "ㄐㄣㄧˉㄊㄢㄧˉ", "今天"),
            ("", "ㄆㄥㄡㄧ", "朋友"),
            ("", "ㄜㄎㄧ", "可以"),
            ("我看", "ㄧㄢㄐˋ", "見"),
            ("", "ㄏˇㄣㄏㄠˇㄔˉ", "很好吃"),
            ("", "ㄨㄛˇㄐㄝㄩˊㄉㄜ˙", "我覺得"),
            ("", "ㄐㄧㄣˉㄊㄢㄧˉㄊㄢㄧˉㄑㄧˋㄏˇㄣㄏㄠˇ", "今天天氣很好"),
        ] {
            let (first, _) = first_after_rescue(context, symbols);
            assert_one_of(&first, allowed, symbols);
        }
    }

    #[test]
    fn first_symbol_abbreviations_are_not_hijacked() {
        for (symbols, allowed) in [
            ("ㄧㄐ", "以及 已經 研究 依據 意見"),
            ("ㄇㄨ", "木 目"),
            ("ㄨㄇ", "我們"),
            ("ㄨㄅㄓㄉ", "我不知道"),
            ("ㄌㄐ", "了解 連結 累積"),
            ("ㄓㄉ", "直到 真的 值得 知道"),
            ("ㄐㄊ", "今天"),
            ("ㄇㄧ", "米 迷 沒有"),
            ("ㄉㄧ", "第 地 第一"),
            ("ㄓㄠㄉ", "找到"),
            ("ㄌㄧㄠˇㄐ", "了解"),
            (
                "ㄒㄧㄢㄗㄧㄥㄍㄧㄐㄅㄨㄏㄨㄟㄕㄢ",
                "現在應該已經不會閃 現在應該已經不會刪",
            ),
            ("ㄒㄧㄢㄗㄧㄥㄍㄧㄐㄅㄨㄏㄨㄟㄕㄢˇ", "現在應該已經不會閃"),
        ] {
            let (first, rescued) = first_after_rescue("", symbols);
            assert!(!rescued, "{symbols}");
            assert_one_of(&first, allowed, symbols);
        }
    }

    // ---- tests/test_v070_upgrades.py, pillar 3

    #[test]
    fn finals_typed_after_the_next_initial_are_rescued() {
        for (context, symbols, expected) in [
            ("我們的這套控制系統還", "ㄩㄑㄝㄕㄇㄣ", "缺什麼"),
            ("裡面我要", "ㄗㄇㄣ", "怎麼"),
            ("", "ㄨㄇ", "我們"),
        ] {
            assert_eq!(first_after_rescue(context, symbols).0, expected);
        }
    }

    #[test]
    fn final_swaps_need_the_caller_and_the_flag() {
        let swapped = groups("ㄗㄣ ㄇ");
        assert!(has_groups(&variants("ㄗㄇㄣ", true), &swapped));
        assert!(!has_groups(&variants("ㄗㄇㄣ", false), &swapped));

        let off = Tuning {
            surprise_typo_rescue: false,
            ..Tuning::default()
        };
        let found = reorder_variants(&chars("ㄗㄇㄣ"), &lexicon(), &off, VARIANT_LIMIT, true);
        assert!(!has_groups(&found, &swapped));
    }

    // ---- what is left alone

    #[test]
    fn committed_and_copied_words_stay_first() {
        let trace = find_trace(&FIXTURE.reorder, "", "ㄛㄨˇ");
        let first = &trace.ranked[..1];
        let unchanged = (trace.ranked.clone(), false);
        assert_ne!(trace.expected, unchanged);

        let mut engine = Replay::new(&trace.answers);
        engine.committed = first.to_vec();
        assert_eq!(run(&engine, trace), unchanged);

        let mut engine = Replay::new(&trace.answers);
        engine.copied = first.to_vec();
        assert_eq!(run(&engine, trace), unchanged);
    }

    #[test]
    fn unusable_input_is_left_alone() {
        let engine = lexicon();
        let ranked = groups("期 其");
        for symbols in ["", "ㄧ", "ㄧA"] {
            let result = rescue(&engine, &chars(symbols), ranked.clone(), None);
            assert_eq!(result, (ranked.clone(), false), "{symbols}");
        }
        let nothing = rescue(&engine, &chars("ㄧㄐ"), Vec::new(), None);
        assert_eq!(nothing, (Vec::new(), false));
        assert_eq!(canonicalize("ㄧA"), []);
    }
}
