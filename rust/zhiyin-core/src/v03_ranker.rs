//! Exact port of `zhiyin/engine/v03_ranker.py`: the v0.3 ranking and recall stack.
//!
//!   - [`V03Ranker`] (A0829): a monotone LightGBM refinement of the ranking's own
//!     score, over the 20 columns of [`V03_FEATURES`], and the log-scale personal
//!     bonus, which counts a phrase by its pieces.
//!   - [`DachenCopyTrie`] (A0615): recalls spans of the screen, the clipboard and
//!     the context by the first symbols typed. Kept in memory only.
//!   - [`DirichletSlipChannel`] (A0572): the 44x44 personal keystroke slip channel.
//!
//! The ranker sees the lexicon and the ranking in progress through [`V03Lexicon`]
//! and [`V03RankingView`]. Numbers match Python's bit for bit where NumPy takes `exp`
//! and `log` from the C library (checked on macOS arm64), which takes NumPy's
//! summation order ([`pairwise_sum`]) and CPython's ([`python_sum`]).

mod npz;

#[cfg(test)]
mod tests;

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fs;
use std::ops::Add;
use std::path::{Path, PathBuf};

use crate::lgbm::LgbmModel;
use crate::lm_scores::LmScores;
use crate::personal::{toneless, PersonalModel};
use crate::tuning::Tuning;
use crate::zhuyin::{has_tone, segmentations, DACHEN};

pub const V03_LGBM_FILE: &str = "a0829_monotone_lgbm.txt";
pub const V03_CHANNEL_FILE: &str = "a0572_dirichlet_channel.npz";

pub const V03_NUM_FEATURES: usize = 20;

/// The model's columns and whether each is constrained to be monotone (1) or not (0).
pub const V03_FEATURES: [(&str, i8); V03_NUM_FEATURES] = [
    ("word_logp", 1),
    ("base_score", 1),
    ("commit_logp", 1),
    ("right_lm_logp", 1),
    ("keys_logp", 1),
    ("ngram_logp", 1),
    ("right_ngram_logp", 1),
    ("personal_uni_log", 1),
    ("personal_bi_log", 1),
    ("personal_pick_log", 1),
    ("recent_share_log", 1),
    ("screen_share_log", 1),
    ("a0615_copy_score", 1),
    ("neg_base_rank_log", 1),
    ("rel_word_logp", 0),
    ("pool_entropy", 0),
    ("lm_gap_top2", 0),
    ("diff_char_ngram_delta", 0),
    ("style_id_norm", 0),
    ("is_lexicon_word", 0),
];

/// The columns that hold what the user did or sees; deleting it lowers them.
pub const V03_PERSONAL_COLS: [usize; 6] = [7, 8, 9, 10, 11, 12];

const BASE_SCORE_COL: usize = 1;

/// One candidate's features, in the order of [`V03_FEATURES`].
pub type FeatureRow = [f32; V03_NUM_FEATURES];

// ---------------------------------------------------------------- what the ranker reads

/// What the ranker needs to know of the lexicon.
pub trait V03Lexicon {
    /// The word's readings, each a list of toned syllables; None if it is no lexicon word.
    fn readings(&self, word: &str) -> Option<&[Vec<String>]>;
    /// Whether `toneless_syllable` is a whole syllable (`lexicon.syllables`).
    fn is_syllable(&self, toneless_syllable: &str) -> bool;
    /// The lexicon words `text` is made of (`lexicon.cut`).
    fn cut(&self, text: &str) -> Vec<String>;
}

/// The ranking of one input in progress (`ranking.Ranking` and its engine).
pub trait V03RankingView {
    fn lexicon(&self) -> &dyn V03Lexicon;
    fn personal(&self) -> &PersonalModel;
    /// `personal().total()`, which the ranking computes once: it is read for every word.
    fn personal_total(&self) -> i64;
    /// The LM's scores; None without an LM.
    fn scores(&self) -> Option<&LmScores>;
    /// The previous word, if any.
    fn prev(&self) -> Option<&str>;
    /// The text after the cursor.
    fn after(&self) -> &str;
    /// The pieces `word` was joined from, if it was offered as several (`engine.pieces`).
    fn pieces(&self, word: &str) -> Option<&[String]>;
    fn cost(&self, word: &str) -> Option<i32>;

    /// `session.recent.share(word)`.
    fn recent_share(&self, word: &str) -> f64;
    /// `on_screen.share(word)`.
    fn screen_share(&self, word: &str) -> f64;
    /// How often `word` was picked for these very keys; 0 if they are too few to count.
    fn pick_count(&self, word: &str) -> i64;

    /// How well `word` explains the keys, 1 for the best and for words unknown to the model.
    fn fit(&self, word: &str) -> f64;
    /// The typing model's log P(keys | word), if it scored `word`.
    fn keys_logp(&self, word: &str) -> Option<f64>;
    /// `fusion.logp(word)`; None without an n-gram.
    fn ngram_logp(&self, word: &str) -> Option<f64>;
    /// `fusion.right_logp(word, right)`; None without an n-gram or Chinese text after the cursor.
    fn right_ngram_logp(&self, word: &str) -> Option<f64>;

    /// `Ranking._word_logp`: the adjusted LM score, including `commit_bonus_mut()`.
    /// With `bounds`, a word without an exact score counts with its upper bound.
    fn word_logp(&self, word: &str, bounds: bool) -> Option<f64>;
    /// The score in `Ranking.key(word, bounds=False)`: `word_logp` plus
    /// [`V03Ranker::personal_log_bonus`] and the pick bonus; None if the key has none.
    fn key_score(&self, word: &str) -> Option<f64>;
    /// `Ranking._commit_bonus`. `build_features` fills it in while it reads the
    /// two scores above, then puts it back.
    fn commit_bonus_mut(&mut self) -> &mut HashMap<String, f64>;
}

// ---------------------------------------------------------------- text and sums

/// Whether `ch` is in the ranges of Python's `_CJK_RE`. Narrower than
/// `zhuyin::is_cjk`, which takes compatibility and astral ideographs too.
fn is_cjk(ch: char) -> bool {
    matches!(ch, '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}')
}

/// `_CJK_RE.fullmatch(word)`.
fn is_cjk_word(word: &str) -> bool {
    !word.is_empty() && word.chars().all(is_cjk)
}

/// `text[-count:]`, in characters.
fn last_chars(text: &str, count: usize) -> &str {
    match text.char_indices().rev().take(count).last() {
        Some((start, _)) => &text[start..],
        None => "",
    }
}

/// The sum as NumPy computes it (`pairwise_sum` in its `loops_utils.h`).
fn pairwise_sum<T: Copy + Default + Add<Output = T>>(values: &[T]) -> T {
    const LANES: usize = 8;
    const BLOCK: usize = 128;
    let n = values.len();
    if n < LANES {
        return values.iter().fold(T::default(), |sum, &v| sum + v);
    }
    if n > BLOCK {
        let half = n / 2;
        let (left, right) = values.split_at(half - half % LANES);
        return pairwise_sum(left) + pairwise_sum(right);
    }
    let (whole, rest) = values.split_at(n - n % LANES);
    let mut lanes = [T::default(); LANES];
    lanes.copy_from_slice(&whole[..LANES]);
    for chunk in whole[LANES..].chunks_exact(LANES) {
        for (lane, &v) in lanes.iter_mut().zip(chunk) {
            *lane = *lane + v;
        }
    }
    let [a, b, c, d, e, f, g, h] = lanes;
    let sum = ((a + b) + (c + d)) + ((e + f) + (g + h));
    rest.iter().fold(sum, |sum, &v| sum + v)
}

/// The sum as CPython's `sum()` computes it for floats since 3.12 (Neumaier's
/// compensated summation).
pub(crate) fn python_sum(values: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut compensation) = (0.0_f64, 0.0_f64);
    for v in values {
        let next = sum + v;
        compensation += if sum.abs() >= v.abs() {
            (sum - next) + v
        } else {
            (v - next) + sum
        };
        sum = next;
    }
    if compensation != 0.0 && compensation.is_finite() {
        sum + compensation
    } else {
        sum
    }
}

// ---------------------------------------------------------------- A0615

const MIN_SPAN_CHARS: usize = 2;
const MAX_SPAN_CHARS: usize = 6;

/// Spans and their scores, in the order first seen (a Python dict).
#[derive(Default)]
struct SpanPool<'t> {
    spans: Vec<(&'t str, f64)>,
    positions: HashMap<&'t str, usize>,
}

impl<'t> SpanPool<'t> {
    /// Give `span` at least `weight`.
    fn raise(&mut self, span: &'t str, weight: f64) {
        let position = *self.positions.entry(span).or_insert_with(|| {
            self.spans.push((span, weight));
            self.spans.len() - 1
        });
        let known = &mut self.spans[position].1;
        *known = known.max(weight);
    }

    /// Add every span of 2 to 6 characters in the last 600 characters of `text`.
    fn extract(&mut self, text: &'t str, weight: f64) {
        for run in last_chars(text, 600).split(|ch| !is_cjk(ch)) {
            let mut bounds: Vec<usize> = run.char_indices().map(|(at, _)| at).collect();
            bounds.push(run.len());
            for start in 0..bounds.len() {
                let ends = bounds.iter().skip(start + MIN_SPAN_CHARS);
                for &end in ends.take(MAX_SPAN_CHARS - MIN_SPAN_CHARS + 1) {
                    self.raise(&run[bounds[start]..end], weight);
                }
            }
        }
    }
}

/// A0615: finds the spans of the screen, the clipboard and the context whose
/// characters start with the symbols typed. Holds nothing between calls.
///
/// Python keeps each character's first symbols for the engine's life, even when
/// a domain pack later gives the character more readings; here they are looked
/// up anew for each call.
#[derive(Debug, Clone, Copy, Default)]
pub struct DachenCopyTrie;

impl DachenCopyTrie {
    const SCREEN_WEIGHT: f64 = 1.0;
    const COPIED_WEIGHT: f64 = 1.35;
    const CONTEXT_WEIGHT: f64 = 0.70;
    const CONTEXT_CHARS: usize = 240;
    const MAX_SPLITS: usize = 8;

    /// The matching spans and their scores, in Python's dict order (the order in
    /// which they become candidates). `splits` is what `segmentations()` returns.
    pub fn match_spans(
        &self,
        lexicon: &dyn V03Lexicon,
        splits: &[(Vec<String>, i32)],
        screen_text: &str,
        copied_words: &[String],
        context_text: &str,
    ) -> Vec<(String, f64)> {
        let signatures = Self::signatures(splits);
        if signatures.is_empty() {
            return Vec::new();
        }
        let mut pool = SpanPool::default();
        pool.extract(screen_text, Self::SCREEN_WEIGHT);
        for word in copied_words {
            let chars = word.chars().count();
            if (MIN_SPAN_CHARS..=MAX_SPAN_CHARS).contains(&chars) && is_cjk_word(word) {
                pool.raise(word, Self::COPIED_WEIGHT);
            }
        }
        let context = last_chars(context_text, Self::CONTEXT_CHARS);
        pool.extract(context, Self::CONTEXT_WEIGHT);

        let mut first_symbols: HashMap<char, Vec<char>> = HashMap::new();
        let mut matched = Vec::new();
        for (span, weight) in pool.spans {
            for ch in span.chars() {
                first_symbols
                    .entry(ch)
                    .or_insert_with(|| Self::first_symbols(lexicon, ch));
            }
            let spells = |signature: &[char]| {
                signature.len() == span.chars().count()
                    && signature
                        .iter()
                        .zip(span.chars())
                        .all(|(symbol, ch)| first_symbols[&ch].contains(symbol))
            };
            if let Some((_, cost)) = signatures.iter().find(|(sig, _)| spells(sig)) {
                matched.push((span.to_string(), weight / (1.0 + 0.5 * f64::from(*cost))));
            }
        }
        matched
    }

    /// The first symbols of the first few splits, each with its least cost.
    fn signatures(splits: &[(Vec<String>, i32)]) -> Vec<(Vec<char>, i32)> {
        let mut signatures: Vec<(Vec<char>, i32)> = Vec::new();
        for (groups, cost) in splits.iter().take(Self::MAX_SPLITS) {
            if !(MIN_SPAN_CHARS..=MAX_SPAN_CHARS).contains(&groups.len()) {
                continue;
            }
            let signature: Vec<char> = groups.iter().filter_map(|g| g.chars().next()).collect();
            if signature.len() != groups.len() {
                continue;
            }
            match signatures.iter_mut().find(|(known, _)| *known == signature) {
                Some((_, least)) => *least = (*least).min(*cost),
                None => signatures.push((signature, *cost)),
            }
        }
        signatures
    }

    fn first_symbols(lexicon: &dyn V03Lexicon, ch: char) -> Vec<char> {
        let readings = lexicon.readings(ch.encode_utf8(&mut [0; 4])).unwrap_or(&[]);
        readings
            .iter()
            .filter_map(|reading| reading.first()?.chars().next())
            .collect()
    }
}

// ---------------------------------------------------------------- A0572

/// The symbols of the keyboard, then one row and column each for an inserted
/// and a deleted symbol.
pub const CHANNEL_DIM: usize = DACHEN.len() + 2;
const INSERTED: usize = DACHEN.len();
const DELETED: usize = DACHEN.len() + 1;

/// A0572: how likely each symbol is typed for each symbol meant (row: meant,
/// column: typed), a Dirichlet prior plus the user's own counts.
#[derive(Debug, Clone)]
pub struct DirichletSlipChannel {
    /// Each of the three is `CHANNEL_DIM` rows of `CHANNEL_DIM`.
    prior_alpha: Vec<f32>,
    counts: Vec<i32>,
    log_post: Vec<f32>,
}

impl Default for DirichletSlipChannel {
    /// The channel of someone who seldom slips and has typed nothing yet.
    fn default() -> Self {
        let mut prior_alpha = vec![0.25; CHANNEL_DIM * CHANNEL_DIM];
        for i in 0..CHANNEL_DIM {
            prior_alpha[i * CHANNEL_DIM + i] = 24.0;
        }
        let mut channel = Self {
            prior_alpha,
            counts: vec![0; CHANNEL_DIM * CHANNEL_DIM],
            log_post: Vec::new(),
        };
        channel.recompute();
        channel
    }
}

impl DirichletSlipChannel {
    /// The channel saved at `path` (an `.npz`), or the default one if there is no such file.
    pub fn open(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_npz(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn from_npz(bytes: &[u8]) -> Result<Self, String> {
        let arrays = npz::read_npz(bytes)?;
        let array = |name: &str| {
            let array = arrays.get(name).ok_or(format!("no array {name}"))?;
            if array.shape != [CHANNEL_DIM, CHANNEL_DIM] {
                return Err(format!("{name} has shape {:?}", array.shape));
            }
            Ok(array)
        };
        Ok(Self {
            prior_alpha: array("prior_alpha")?.to_f32()?,
            counts: array("counts")?.to_i32()?,
            log_post: array("log_post")?.to_f32()?,
        })
    }

    /// Update the log-probabilities after a change of `prior_alpha` or `counts`.
    fn recompute(&mut self) {
        self.log_post.clear();
        let rows = self.prior_alpha.chunks_exact(CHANNEL_DIM);
        for (alpha, counts) in rows.zip(self.counts.chunks_exact(CHANNEL_DIM)) {
            let post: Vec<f32> = alpha
                .iter()
                .zip(counts)
                .map(|(a, &c)| a + c as f32)
                .collect();
            let sum = pairwise_sum(&post).max(1e-6);
            self.log_post.extend(post.iter().map(|p| (p / sum).ln()));
        }
    }

    /// The log-probability of typing column `typed` for row `meant`.
    fn logp(&self, meant: usize, typed: usize) -> f64 {
        f64::from(self.log_post[meant * CHANNEL_DIM + typed])
    }

    /// The log-probability of typing `observed` for `canonical`, symbol by
    /// symbol, with any difference in length inserted or deleted at the end.
    pub fn channel_logp(&self, canonical: &[char], observed: &[char]) -> f64 {
        if canonical.is_empty() || observed.is_empty() {
            return -6.0;
        }
        let index = |symbol: char| DACHEN.iter().position(|&(_, s)| s == symbol);
        let mut logp = 0.0;
        for (&meant, &typed) in canonical.iter().zip(observed) {
            logp += self.logp(
                index(meant).unwrap_or(DELETED),
                index(typed).unwrap_or(INSERTED),
            );
        }
        let (n, m) = (canonical.len(), observed.len());
        match m.cmp(&n) {
            Ordering::Greater => logp += (m - n) as f64 * self.logp(INSERTED, INSERTED),
            Ordering::Less => logp += (n - m) as f64 * self.logp(DELETED, DELETED),
            Ordering::Equal => {}
        }
        logp
    }
}

// ---------------------------------------------------------------- typing style

/// How the input is typed, from 0 to 1: first symbols only (0.0), the last
/// syllable in full (0.2), mixed (0.4), all but the last in full (0.6), in full
/// (0.8), with tones (1.0).
pub fn infer_style_id_norm(symbols: &[char], lexicon: &dyn V03Lexicon) -> f64 {
    const FIRST_ONLY: f64 = 0.0;
    const LAST_FULL: f64 = 0.2;
    const MIXED: f64 = 0.4;
    const BUT_LAST: f64 = 0.6;
    const FULL: f64 = 0.8;
    const TONES: f64 = 1.0;

    if symbols.is_empty() {
        return FULL;
    }
    if has_tone(symbols) {
        return TONES;
    }
    let splits = segmentations(symbols, 256, None);
    let Some((groups, _)) = splits.first() else {
        return MIXED;
    };
    if groups.len() <= 1 {
        return if symbols.len() >= 2 { FULL } else { FIRST_ONLY };
    }
    // No tone was typed, so the groups are toneless as they are.
    let is_first: Vec<bool> = groups.iter().map(|g| g.chars().count() == 1).collect();
    let is_full: Vec<bool> = groups.iter().map(|g| lexicon.is_syllable(g)).collect();
    let last = groups.len() - 1;
    let all = |flags: &[bool]| flags.iter().all(|&flag| flag);
    if all(&is_first) {
        FIRST_ONLY
    } else if all(&is_full) {
        FULL
    } else if all(&is_full[..last]) && is_first[last] {
        BUT_LAST
    } else if all(&is_first[..last]) && is_full[last] {
        LAST_FULL
    } else {
        MIXED
    }
}

// ---------------------------------------------------------------- A0829

/// Where the v0.3 models are: `primary` (`paths.V03_MODELS`) if they are there,
/// else beside `root` (a bundled install) or in its `data/` (a checkout).
pub fn resolve_v03_model_dir(primary: &Path, root: &Path, bundled: bool) -> PathBuf {
    let models = Path::new("data").join("models").join("v03");
    let beside_root = root.parent().filter(|_| bundled).map(|p| p.join(&models));
    [
        Some(primary.to_path_buf()),
        beside_root,
        Some(root.join(&models)),
    ]
    .into_iter()
    .flatten()
    .find(|dir| dir.join(V03_LGBM_FILE).is_file())
    .unwrap_or_else(|| primary.to_path_buf())
}

/// How much the user uses a word: the larger of its own share and the average
/// of its pieces', so that a phrase of known words is not unknown.
struct PersonalRates {
    /// Of all words the user typed.
    uni: f64,
    /// Of what follows the previous word, or its pieces each other.
    bi: f64,
    recent: f64,
    screen: f64,
}

/// What [`V03Ranker::verify_deletion_monotonicity`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct MonotonicityReport {
    pub passed: bool,
    pub violations: usize,
    pub max_upward_drift: f64,
}

/// The v0.3 ranker, in use while `Tuning::v03_ranking` is set and it is [`ready`](Self::ready).
pub struct V03Ranker {
    lgbm: Option<LgbmModel>,
    copy_trie: DachenCopyTrie,
    pub channel: DirichletSlipChannel,
    screen_text: String,
}

impl V03Ranker {
    /// Load the models in `model_dir`. Without the LightGBM file, or if it is of
    /// another feature schema, the ranker is not ready; a corrupt file is an error.
    pub fn open(model_dir: &Path) -> Result<Self, String> {
        let channel = DirichletSlipChannel::open(&model_dir.join(V03_CHANNEL_FILE))?;
        let lgbm_path = model_dir.join(V03_LGBM_FILE);
        let lgbm = if lgbm_path.exists() {
            let model = LgbmModel::from_file(&lgbm_path.to_string_lossy())?;
            Some(model).filter(|m| m.num_features() == V03_NUM_FEATURES)
        } else {
            None
        };
        Ok(Self {
            lgbm,
            copy_trie: DachenCopyTrie,
            channel,
            screen_text: String::new(),
        })
    }

    pub fn ready(&self) -> bool {
        self.lgbm.is_some()
    }

    pub fn screen_text(&self) -> &str {
        &self.screen_text
    }

    pub fn set_screen_text(&mut self, text: &str) {
        self.screen_text = text.to_string();
    }

    /// The spans on the screen, copied (`copied.active()`, in order) or in the
    /// context that the keys may stand for; see [`DachenCopyTrie::match_spans`].
    pub fn copy_matches(
        &self,
        lexicon: &dyn V03Lexicon,
        splits: &[(Vec<String>, i32)],
        copied: &[String],
        context: &str,
    ) -> Vec<(String, f64)> {
        self.copy_trie
            .match_spans(lexicon, splits, &self.screen_text, copied, context)
    }

    fn personal_rates(&self, view: &dyn V03RankingView, word: &str) -> PersonalRates {
        let pieces = match view.pieces(word) {
            Some(pieces) => pieces.to_vec(),
            None if view.lexicon().readings(word).is_some() => vec![word.to_string()],
            None => view.lexicon().cut(word),
        };
        let pieces = if pieces.is_empty() {
            vec![word.to_string()]
        } else {
            pieces
        };
        let piece_count = pieces.len() as f64;
        let personal = view.personal();

        let mut uni = 0.0;
        let total = view.personal_total();
        if total > 0 {
            let by_piece: i64 = pieces.iter().map(|p| personal.unigram(p)).sum();
            let count = (personal.unigram(word) as f64).max(by_piece as f64 / piece_count);
            uni = count / total as f64;
        }

        let mut bi = 0.0;
        if let Some(prev) = view.prev().filter(|prev| !prev.is_empty()) {
            let prev_count = personal.unigram(prev);
            if prev_count > 0 {
                let count = personal
                    .bigram(prev, word)
                    .max(personal.bigram(prev, &pieces[0]));
                bi = count as f64 / prev_count as f64;
            }
        }
        if pieces.len() >= 2 {
            let mut internal = 0.0;
            for pair in pieces.windows(2) {
                let count = personal.unigram(&pair[0]);
                if count > 0 {
                    internal += personal.bigram(&pair[0], &pair[1]) as f64 / count as f64;
                }
            }
            bi = f64::max(bi, internal / (piece_count - 1.0));
        }

        let share = |of: &dyn Fn(&str) -> f64| {
            of(word).max(python_sum(pieces.iter().map(|p| of(p))) / piece_count)
        };
        PersonalRates {
            uni,
            bi,
            recent: share(&|w| view.recent_share(w)),
            screen: share(&|w| view.screen_share(w)),
        }
    }

    /// Whether a word of two characters or more is in the raw text of the
    /// screen, wherever the segmenter cut it.
    fn is_on_screen(&self, word: &str) -> bool {
        word.chars().nth(1).is_some() && self.screen_text.contains(word)
    }

    /// The nats `word` gains by what the user typed before and what the screen
    /// shows. It grows with each of them, so forgetting a word never lifts it,
    /// and is 0 without any.
    pub fn personal_log_bonus(
        &self,
        view: &dyn V03RankingView,
        word: &str,
        tuning: &Tuning,
    ) -> f64 {
        const ON_SCREEN_SHARE: f64 = 0.08;
        let rates = self.personal_rates(view, word);
        let screen = if self.is_on_screen(word) {
            rates.screen.max(ON_SCREEN_SHARE)
        } else {
            rates.screen
        };
        let nats = 0.40 * (rates.uni * 120.0).ln_1p()
            + tuning.v03_uni_cold_bonus * (rates.uni * rates.uni)
            + 0.55 * (rates.bi * 35.0).ln_1p()
            + 0.95 * (rates.recent * 15.0).ln_1p()
            + 1.50 * (screen * 30.0).ln_1p();
        view.fit(word) * nats
    }

    /// The features of `cands`, which are in the order of the ranking so far.
    pub fn build_features(
        &self,
        view: &mut dyn V03RankingView,
        cands: &[String],
        symbols: &[char],
        copy_scores: &HashMap<String, f64>,
        tuning: &Tuning,
    ) -> Vec<FeatureRow> {
        let right_text: String = view.after().chars().take(tuning.right_lm_chars).collect();
        let with_commit = right_text.is_empty() && tuning.commit_weight > 0.0;
        let base = base_scores(view, cands, with_commit.then_some(tuning.commit_weight));
        let view = &*view;

        let word_logps: Vec<f64> = base.iter().map(|b| b.word_logp).collect();
        let pool = PoolStats::of(&word_logps);
        let style = infer_style_id_norm(symbols, view.lexicon());
        let ngram_logp = |word: &str| {
            let logp = is_cjk_word(word).then(|| view.ngram_logp(word));
            logp.flatten().unwrap_or(NO_NGRAM_LOGP)
        };
        let lead = cands.first().map_or("", String::as_str);
        let lead_ngram = ngram_logp(lead);

        let mut rows = Vec::with_capacity(cands.len());
        for (rank, (word, base)) in cands.iter().zip(&base).enumerate() {
            let scores = view.scores();
            let commit_logp = scores.and_then(|s| s.commit.get(word)).copied();
            let right_lm_logp = scores
                .filter(|_| !right_text.is_empty())
                .and_then(|s| s.right.get(&(word.clone(), right_text.clone())))
                .copied();
            let right_ngram_logp = is_cjk_word(word).then(|| view.right_ngram_logp(word));
            let ngram = ngram_logp(word);
            let ngram_delta = if differs_in_one_char(word, lead) {
                ngram - lead_ngram
            } else {
                0.0
            };

            const ON_SCREEN_SHARE: f64 = 0.05;
            let rates = self.personal_rates(view, word);
            let screen = if self.is_on_screen(word) {
                rates.screen.max(ON_SCREEN_SHARE)
            } else {
                rates.screen
            };
            let is_lexicon_word = view.lexicon().readings(word).is_some();

            let row: [f64; V03_NUM_FEATURES] = [
                base.word_logp,
                base.score,
                commit_logp.unwrap_or(0.0),
                right_lm_logp.unwrap_or(0.0),
                self.keys_logp(view, word, symbols),
                ngram,
                right_ngram_logp.flatten().unwrap_or(0.0),
                (rates.uni + 1e-6).ln(),
                (rates.bi + 1e-6).ln(),
                (view.pick_count(word) as f64).ln_1p(),
                (rates.recent + 1e-5).ln(),
                (screen + 1e-5).ln(),
                copy_scores.get(word).copied().unwrap_or(0.0),
                -(rank as f64).ln_1p(),
                base.word_logp - pool.best,
                pool.entropy,
                pool.top_gap,
                ngram_delta,
                style,
                f64::from(u8::from(is_lexicon_word)),
            ];
            rows.push(row.map(|value| value as f32));
        }
        rows
    }

    /// The typing model's log P(keys | word), softened by the slip channel if it
    /// finds the keys unlikely: it compares them with all but the last syllable
    /// in full.
    fn keys_logp(&self, view: &dyn V03RankingView, word: &str, symbols: &[char]) -> f64 {
        const UNKNOWN: f64 = -2.0;
        const UNLIKELY: f64 = -4.5;
        let logp = view.keys_logp(word).unwrap_or(UNKNOWN);
        if logp >= UNLIKELY || symbols.is_empty() || !is_cjk_word(word) {
            return logp;
        }
        let Some(reading) = view.lexicon().readings(word).and_then(|rs| rs.first()) else {
            return logp;
        };
        let mut syllables: Vec<String> = reading.iter().map(|s| toneless(s)).collect();
        if syllables.iter().any(String::is_empty) {
            return logp;
        }
        let Some(last) = syllables.pop() else {
            return logp;
        };
        let canonical: Vec<char> = syllables
            .iter()
            .flat_map(|s| s.chars())
            .chain(last.chars().next())
            .collect();
        logp.max(0.5 * logp + 0.5 * self.channel.channel_logp(&canonical, symbols))
    }

    /// `ranked` with its first `v03_rerank_top` words reordered: those of the
    /// best cost that the LM scored exactly, then the others of them.
    pub fn rerank(
        &self,
        view: &mut dyn V03RankingView,
        ranked: Vec<String>,
        symbols: &[char],
        copy_scores: &HashMap<String, f64>,
        tuning: &Tuning,
    ) -> Vec<String> {
        let Some(lm_scores) = view.scores().filter(|_| self.ready() && ranked.len() >= 2) else {
            return ranked;
        };
        let head = &ranked[..tuning.v03_rerank_top.min(ranked.len())];
        let best_cost = view.cost(&ranked[0]).unwrap_or(0);
        let commit = &lm_scores.commit;
        let (tier, others): (Vec<String>, Vec<String>) = head.iter().cloned().partition(|w| {
            view.cost(w).unwrap_or(0) == best_cost
                && lm_scores.exact.contains_key(w)
                && (commit.is_empty() || commit.contains_key(w))
        });
        if tier.len() < 2 {
            return ranked;
        }
        let rows = self.build_features(view, &tier, symbols, copy_scores, tuning);
        let Some(scores) = self.score_rows(&rows, tuning) else {
            return ranked;
        };
        let mut order: Vec<usize> = (0..tier.len()).collect();
        order.sort_by(|&a, &b| descending(scores[a], scores[b])); // stable

        let mut out: Vec<String> = order.into_iter().map(|i| tier[i].clone()).collect();
        out.extend(others);
        out.extend_from_slice(&ranked[head.len()..]);
        out
    }

    /// Each row's score in nats: its `base_score` plus a small LightGBM
    /// refinement. None if the ranker is not ready. (`score_matrix` in Python.)
    pub fn score_rows(&self, rows: &[FeatureRow], tuning: &Tuning) -> Option<Vec<f32>> {
        let lgbm = self.lgbm.as_ref()?;
        rows.iter()
            .map(|row| {
                let refinement = f64::from(lgbm.predict_row_checked(row).ok()?);
                let base = f64::from(row[BASE_SCORE_COL]);
                Some((base + tuning.v03_lgbm_weight * refinement) as f32)
            })
            .collect()
    }

    /// Check that lowering any personal column never raises a row's score.
    pub fn verify_deletion_monotonicity(
        &self,
        rows: &[FeatureRow],
        tuning: &Tuning,
    ) -> MonotonicityReport {
        const DROP: f32 = 2.5;
        const TOLERANCE: f32 = 1e-4;
        let mut violations = 0;
        let mut max_upward_drift = 0.0_f64;
        if let Some(before) = self.score_rows(rows, tuning) {
            for col in V03_PERSONAL_COLS {
                let mut lowered = rows.to_vec();
                for row in &mut lowered {
                    row[col] -= DROP;
                }
                let after = self.score_rows(&lowered, tuning).unwrap_or_default();
                for (after, before) in after.iter().zip(&before) {
                    let drift = after - before;
                    violations += usize::from(drift > TOLERANCE);
                    max_upward_drift = max_upward_drift.max(f64::from(drift));
                }
            }
        }
        MonotonicityReport {
            passed: violations == 0,
            violations,
            max_upward_drift,
        }
    }
}

/// `ngram_logp` without an n-gram, or for a word it does not cover.
const NO_NGRAM_LOGP: f64 = -6.0;

struct BaseScores {
    word_logp: f64,
    score: f64,
}

/// `word_logp` and `key_score` of each candidate. With a `commit_weight`, all
/// words with a commit score get their bonus for it first: a variant spelling's
/// score is its group's best, which must not come from one still without it.
fn base_scores(
    view: &mut dyn V03RankingView,
    cands: &[String],
    commit_weight: Option<f64>,
) -> Vec<BaseScores> {
    const UNSCORED_LOGP: f64 = -30.0;
    let bonuses: Vec<(String, f64)> = match (view.scores(), commit_weight) {
        (Some(scores), Some(weight)) => scores
            .commit
            .iter()
            .map(|(word, logp)| (word.clone(), weight * logp))
            .collect(),
        _ => Vec::new(),
    };
    let saved = view.commit_bonus_mut().clone();
    view.commit_bonus_mut().extend(bonuses);
    let base = cands
        .iter()
        .map(|word| {
            let word_logp = view
                .word_logp(word, false)
                .or_else(|| view.word_logp(word, true))
                .unwrap_or(UNSCORED_LOGP);
            let score = view.key_score(word).unwrap_or(word_logp);
            BaseScores { word_logp, score }
        })
        .collect();
    *view.commit_bonus_mut() = saved;
    base
}

/// What the LM scores of all candidates look like together.
struct PoolStats {
    best: f64,
    entropy: f64,
    /// How far the best is above the second.
    top_gap: f64,
}

impl PoolStats {
    fn of(logps: &[f64]) -> Self {
        let mut sorted = logps.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let best = sorted.first().copied().unwrap_or(0.0);
        let odds: Vec<f64> = logps
            .iter()
            .map(|logp| (logp - best).clamp(-30.0, 0.0).exp())
            .collect();
        let total = pairwise_sum(&odds).max(1e-12);
        let terms: Vec<f64> = odds
            .iter()
            .map(|odds| odds / total)
            .map(|p| p * p.max(1e-12).ln())
            .collect();
        Self {
            best,
            entropy: -pairwise_sum(&terms),
            top_gap: sorted.get(1).map_or(0.0, |second| best - second),
        }
    }
}

fn differs_in_one_char(a: &str, b: &str) -> bool {
    a.chars().count() == b.chars().count()
        && a.chars().zip(b.chars()).filter(|(x, y)| x != y).count() == 1
}

/// Highest first and NaN last, as `np.argsort(-scores)` orders.
fn descending(a: f32, b: f32) -> Ordering {
    b.partial_cmp(&a)
        .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}
