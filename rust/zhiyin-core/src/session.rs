//! Session state, short-term memory, clipboard boost, and speculative
//! precomputation for Zhiyin v1.0.
//!
//! Direct 1-for-1 port of:
//!   - `zhiyin/engine/recent.py` (`RecentWords`)
//!   - `zhiyin/engine/on_screen.py` (`OnScreenWords`)
//!   - `zhiyin/engine/copied.py` (`CopiedWords`, `TEXT_LIMIT`, `LONGEST_WORD`)
//!   - `zhiyin/engine/session.py` (`HistoryEntry`, `Session`, `strip_invisible`, `overlap`, `deleted_to`)
//!   - `zhiyin/engine/precompute.py` (`Precomputer`)

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::sync::OnceLock;
use std::time::Instant;

use zhiyin_lm::backend::EvalBase;

use crate::lm_scores::ContextLm;
use crate::personal::{is_english_stopword, is_english_word, occurrence_key, PersonalModel};
use crate::tuning::Tuning;
use crate::zhuyin::{is_cjk, is_subsequence};

// ============================================================================
// Constants & Monotonic Clock Helper
// ============================================================================

/// Characters of a copied text that are looked at (`copied.TEXT_LIMIT`).
pub const TEXT_LIMIT: usize = 2000;

/// Maximum CJK word length extracted from copied text (`copied.LONGEST_WORD`).
pub const LONGEST_WORD: usize = 6;

/// Maximum history entries kept for undo/correction (`Session.history` maxlen).
pub const HISTORY_MAXLEN: usize = 50;

const LATIN_STRIP_CHARS: &str = ".,;:!?()[]{}<>\"'";

static CLOCK_ORIGIN: OnceLock<Instant> = OnceLock::new();

/// Process-local monotonic clock in seconds (matching Python's `time.monotonic()`).
#[inline]
pub fn monotonic_now() -> f64 {
    CLOCK_ORIGIN
        .get_or_init(Instant::now)
        .elapsed()
        .as_secs_f64()
}

// ============================================================================
// UTF-8 Character-Indexed Slicing & Text Helpers
// ============================================================================

#[inline]
fn is_cjk_unified(ch: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&ch)
}

/// First `max_chars` Unicode scalar values of `s`.
fn head_chars(s: &str, max_chars: usize) -> &str {
    if max_chars == 0 {
        return "";
    }
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &s[..byte_idx],
        None => s,
    }
}

/// Last `max_chars` Unicode scalar values of `s`.
fn tail_chars(s: &str, max_chars: usize) -> &str {
    if max_chars == 0 {
        return "";
    }
    let total = s.chars().count();
    if total <= max_chars {
        return s;
    }
    let skip = total - max_chars;
    match s.char_indices().nth(skip) {
        Some((byte_idx, _)) => &s[byte_idx..],
        None => "",
    }
}

/// Substring of `s` starting after `n_chars` Unicode scalar values.
fn skip_chars(s: &str, n_chars: usize) -> &str {
    if n_chars == 0 {
        return s;
    }
    match s.char_indices().nth(n_chars) {
        Some((byte_idx, _)) => &s[byte_idx..],
        None => "",
    }
}

/// Exact port of `session.strip_invisible(text)`: removes BOM (`\uFEFF`),
/// ZWSP (`\u200B`), ZWNJ (`\u200C`), ZWJ (`\u200D`), and WJ (`\u2060`).
pub fn strip_invisible(text: &str) -> String {
    text.chars()
        .filter(|&ch| !matches!(ch, '\u{feff}' | '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{2060}'))
        .collect()
}

/// Exact port of `session.overlap(old, new)`: length in Unicode characters of
/// the longest suffix of `old` that `new` starts with.
pub fn overlap(old: &str, new: &str) -> usize {
    let old_chars: Vec<char> = old.chars().collect();
    let new_chars: Vec<char> = new.chars().collect();
    let max_n = old_chars.len().min(new_chars.len());
    for n in (1..=max_n).rev() {
        if old_chars[old_chars.len() - n..] == new_chars[..n] {
            return n;
        }
    }
    0
}

/// Exact port of `session.deleted_to(rest, text)` using `Tuning::default().context_overlap_min`.
pub fn deleted_to(rest: &str, text: &str) -> bool {
    deleted_to_with_min(rest, text, Tuning::default().context_overlap_min)
}

/// Parameterized `deleted_to(rest, text)` with explicit `context_overlap_min`.
pub fn deleted_to_with_min(rest: &str, text: &str, overlap_min: usize) -> bool {
    if text.is_empty() {
        return false;
    }
    let text_len = text.chars().count();
    if text_len < overlap_min {
        return rest == text;
    }
    rest.ends_with(text) || (rest.chars().count() >= overlap_min && text.ends_with(rest))
}

/// Exact port of `english.looks_like_term(word)`: a capital or digit past the
/// first letter (`PyTorch`, `MLX`, `Qwen3`), not just a sentence capital (`Use`).
pub fn looks_like_term(word: &str) -> bool {
    word.chars()
        .skip(1)
        .any(|c| c.is_uppercase() || c.is_ascii_digit())
}

/// Byte spans `(start, end, word)` of every `[A-Za-z][A-Za-z0-9]*` token in `text`.
fn find_english_words(text: &str) -> Vec<(usize, usize, &str)> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                i += 1;
            }
            out.push((start, i, &text[start..i]));
        } else {
            i += 1;
        }
    }
    out
}

/// Exact port of `english.english_terms(text)`: returns `(byte_start, byte_end, word)`
/// for English words adjacent to CJK (allowing ASCII/fullwidth spaces between),
/// excluding stopwords and tokens outside `2..=english_max_len`.
pub fn english_terms_with_max(text: &str, max_len: usize) -> Vec<(usize, usize, &str)> {
    let mut out = Vec::new();
    for (start, end, word) in find_english_words(text) {
        if !(2..=max_len).contains(&word.len()) {
            continue;
        }
        let low = word.to_ascii_lowercase();
        if is_english_stopword(&low) {
            continue;
        }
        let before = text[..start]
            .trim_end_matches([' ', '\t', '\u{3000}'])
            .chars()
            .next_back();
        let after = text[end..]
            .trim_start_matches([' ', '\t', '\u{3000}'])
            .chars()
            .next();
        if before.is_some_and(is_cjk) || after.is_some_and(is_cjk) {
            out.push((start, end, word));
        }
    }
    out
}

/// Exact port of `english.english_terms(text)` using `Tuning::default().english_max_len`.
pub fn english_terms(text: &str) -> Vec<(usize, usize, &str)> {
    english_terms_with_max(text, Tuning::default().english_max_len)
}

/// Exact port of `lexicon.first_symbols(reading)`.
pub fn first_symbols<S: AsRef<str>>(reading: &[S]) -> Vec<char> {
    reading
        .iter()
        .filter_map(|syl| syl.as_ref().chars().next())
        .collect()
}

/// Exact port of `lexicon.match_quality(groups, reading)`:
/// `Some(0)` if every group starts its syllable, `Some(1)` if some group skips
/// symbols of its syllable (ordered subsequence with same first symbol), `None`
/// if any group does not match.
pub fn match_quality<G: AsRef<str>, R: AsRef<str>>(groups: &[G], reading: &[R]) -> Option<i32> {
    if groups.len() != reading.len() {
        return None;
    }
    let mut quality = 0;
    for (g, syl) in groups.iter().zip(reading.iter()) {
        let g = g.as_ref();
        let syl = syl.as_ref();
        if syl.starts_with(g) {
            continue;
        }
        if !is_subsequence(g, syl) {
            return None;
        }
        quality = 1;
    }
    Some(quality)
}

// ============================================================================
// Minimal SessionLexicon Trait
// ============================================================================

/// Minimal lexicon interface required by `Session`, `CopiedWords`, and `Precomputer`.
/// Implemented trivially by `Lexicon` in Wave 2.
pub trait SessionLexicon {
    /// Corpus frequency / occurrence count of `word` (`0.0` if absent).
    fn occ(&self, word: &str) -> f64;

    /// Lexicon readings of `word`, if `word` is in `lexicon.readings`.
    fn word_readings(&self, word: &str) -> Option<&[Vec<String>]>;

    /// Readings of `word` ordered with the commonest in-word reading first.
    fn readings_by_use(&self, word: &str) -> Vec<Vec<String>>;

    /// Lead characters of 2+-char lexicon words starting with `symbol`, with
    /// their max corpus counts (matching `Lexicon.leads[symbol]`).
    fn leads_for(&self, symbol: char) -> Vec<(char, f64)>;

    /// Whether `word` is currently indexed as a learned phrase.
    fn is_phrase(&self, word: &str) -> bool;

    /// Index a learned phrase made of `pieces`.
    fn add_phrase(&mut self, word: &str, pieces: &[String]);

    /// Remove a learned phrase whose personal count dropped to <= 0.
    fn remove_phrase(&mut self, word: &str);

    /// Notify the lexicon that personal counts changed for `words`.
    fn counts_changed(&mut self, words: &[String]);
}

// ============================================================================
// 1. RecentWords (`zhiyin/engine/recent.py`)
// ============================================================================

/// Sliding window of the last `RECENT_WORDS` committed Chinese words.
#[derive(Debug, Clone)]
pub struct RecentWords {
    words: VecDeque<String>,
    counts: HashMap<String, usize>,
    window: usize,
}

impl Default for RecentWords {
    fn default() -> Self {
        Self::new()
    }
}

impl RecentWords {
    pub fn new() -> Self {
        Self::with_window(Tuning::default().recent_words)
    }

    pub fn with_window(window: usize) -> Self {
        Self {
            words: VecDeque::new(),
            counts: HashMap::new(),
            window,
        }
    }

    pub fn from_words<I, S>(words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut recent = Self::new();
        for w in words {
            recent.add(w.as_ref());
        }
        recent
    }

    pub fn add(&mut self, word: &str) {
        let Some(first) = word.chars().next() else {
            return;
        };
        if !is_cjk(first) {
            return;
        }
        self.words.push_back(word.to_string());
        *self.counts.entry(word.to_string()).or_insert(0) += 1;
        if self.words.len() > self.window {
            if let Some(old) = self.words.pop_front() {
                if let Some(c) = self.counts.get_mut(&old) {
                    *c -= 1;
                    if *c == 0 {
                        self.counts.remove(&old);
                    }
                }
            }
        }
    }

    /// `word`, the last one added, was not meant.
    pub fn take_back(&mut self, word: &str) {
        if self.words.back().map(|s| s.as_str()) == Some(word) {
            if let Some(popped) = self.words.pop_back() {
                if let Some(c) = self.counts.get_mut(&popped) {
                    *c -= 1;
                    if *c == 0 {
                        self.counts.remove(&popped);
                    }
                }
            }
        }
    }

    /// Drop every occurrence of `word`, which the user had forgotten.
    pub fn forget(&mut self, word: &str) {
        self.words.retain(|w| w != word);
        self.counts.remove(word);
    }

    /// Share of the full `RECENT_WORDS` window occupied by `word`.
    pub fn share(&self, word: &str) -> f64 {
        if self.window == 0 {
            return 0.0;
        }
        self.counts.get(word).copied().unwrap_or(0) as f64 / self.window as f64
    }
}

// ============================================================================
// 2. OnScreenWords (`zhiyin/engine/on_screen.py`)
// ============================================================================

type SegmentFn = Box<dyn Fn(&str) -> Vec<String> + Send + Sync>;

/// The words of the text last given to `set_text`, valid for `SCREEN_TTL` seconds.
pub struct OnScreenWords {
    segmenter: Option<SegmentFn>,
    raw_text: String,
    counts: HashMap<String, usize>,
    total: usize,
    expiry: f64,
    screen_chars: usize,
    screen_min_words: usize,
    screen_ttl: f64,
}

impl Default for OnScreenWords {
    fn default() -> Self {
        Self::new()
    }
}

impl OnScreenWords {
    /// Construct without a stored segmenter (callers pass a segmenter to
    /// `set_text_with` / `recount_with`, or install one with `use_segmenter`).
    pub fn new() -> Self {
        Self::with_tuning(&Tuning::default())
    }

    pub fn with_tuning(tuning: &Tuning) -> Self {
        let mut s = Self {
            segmenter: None,
            raw_text: String::new(),
            counts: HashMap::new(),
            total: tuning.screen_min_words,
            expiry: monotonic_now() + tuning.screen_ttl,
            screen_chars: tuning.screen_chars,
            screen_min_words: tuning.screen_min_words,
            screen_ttl: tuning.screen_ttl,
        };
        s.set_text_at("", monotonic_now());
        s
    }

    /// Construct with a stored segmenter closure (exact match for Python's
    /// `OnScreenWords(segment)`).
    pub fn with_segmenter<F>(segment: F) -> Self
    where
        F: Fn(&str) -> Vec<String> + Send + Sync + 'static,
    {
        let mut s = Self::new();
        s.segmenter = Some(Box::new(segment));
        s.set_text_at("", monotonic_now());
        s
    }

    /// Replace the stored segmenter and re-count the current raw screen window
    /// (matches `OnScreenWords.use_segmenter`).
    pub fn use_segmenter<F>(&mut self, segment: F)
    where
        F: Fn(&str) -> Vec<String> + Send + Sync + 'static,
    {
        self.segmenter = Some(Box::new(segment));
        self.count_words_with_stored();
    }

    /// Re-count the current raw screen window using a borrowed segmenter
    /// (for `Engine` where `lexicon` is a sibling field).
    pub fn recount_with<F>(&mut self, mut segment: F)
    where
        F: FnMut(&str) -> Vec<String>,
    {
        self.count_words_using(&mut segment);
    }

    /// Set screen text using the stored segmenter.
    pub fn set_text(&mut self, text: &str) {
        self.set_text_at(text, monotonic_now());
    }

    /// Deterministic-clock version of `set_text`.
    pub fn set_text_at(&mut self, text: &str, now: f64) {
        self.raw_text = if text.is_empty() {
            String::new()
        } else {
            tail_chars(text, self.screen_chars).to_string()
        };
        self.count_words_with_stored();
        self.expiry = now + self.screen_ttl;
    }

    /// Set screen text using a caller-supplied segmenter closure.
    pub fn set_text_with<F>(&mut self, text: &str, segment: F)
    where
        F: FnMut(&str) -> Vec<String>,
    {
        self.set_text_with_at(text, segment, monotonic_now());
    }

    /// Deterministic-clock version of `set_text_with`.
    pub fn set_text_with_at<F>(&mut self, text: &str, mut segment: F, now: f64)
    where
        F: FnMut(&str) -> Vec<String>,
    {
        self.raw_text = if text.is_empty() {
            String::new()
        } else {
            tail_chars(text, self.screen_chars).to_string()
        };
        self.count_words_using(&mut segment);
        self.expiry = now + self.screen_ttl;
    }

    fn count_words_with_stored(&mut self) {
        let mut counts = HashMap::new();
        let mut sum = 0usize;
        if let Some(ref seg) = self.segmenter {
            for run in cjk_unified_runs(&self.raw_text, 1) {
                for word in seg(run) {
                    *counts.entry(word).or_insert(0) += 1;
                    sum += 1;
                }
            }
        } else {
            for run in cjk_unified_runs(&self.raw_text, 1) {
                for ch in run.chars() {
                    *counts.entry(ch.to_string()).or_insert(0) += 1;
                    sum += 1;
                }
            }
        }
        self.counts = counts;
        self.total = sum.max(self.screen_min_words);
    }

    fn count_words_using<F>(&mut self, segment: &mut F)
    where
        F: FnMut(&str) -> Vec<String>,
    {
        let mut counts = HashMap::new();
        let mut sum = 0usize;
        for run in cjk_unified_runs(&self.raw_text, 1) {
            for word in segment(run) {
                *counts.entry(word).or_insert(0) += 1;
                sum += 1;
            }
        }
        self.counts = counts;
        self.total = sum.max(self.screen_min_words);
    }

    /// Raw recent screen window while non-expired (memory only, never logged).
    pub fn active_text(&mut self) -> &str {
        self.active_text_at(monotonic_now())
    }

    pub fn active_text_at(&mut self, now: f64) -> &str {
        if !self.raw_text.is_empty() && now > self.expiry {
            self.counts.clear();
            self.raw_text.clear();
        }
        &self.raw_text
    }

    /// Read-only view of `active_text` (returns `""` if expired).
    pub fn active_text_ref(&self) -> &str {
        self.active_text_ref_at(monotonic_now())
    }

    pub fn active_text_ref_at(&self, now: f64) -> &str {
        if !self.raw_text.is_empty() && now > self.expiry {
            ""
        } else {
            &self.raw_text
        }
    }

    /// Share of the screen text that is `word`.
    pub fn share(&mut self, word: &str) -> f64 {
        self.share_at(word, monotonic_now())
    }

    pub fn share_at(&mut self, word: &str, now: f64) -> f64 {
        if !self.counts.is_empty() && now > self.expiry {
            self.counts.clear();
            self.raw_text.clear();
        }
        if self.total == 0 {
            return 0.0;
        }
        self.counts.get(word).copied().unwrap_or(0) as f64 / self.total as f64
    }

    /// Read-only view of `share` (returns `0.0` if expired).
    pub fn share_ref(&self, word: &str) -> f64 {
        self.share_ref_at(word, monotonic_now())
    }

    pub fn share_ref_at(&self, word: &str, now: f64) -> f64 {
        if (!self.counts.is_empty() && now > self.expiry) || self.total == 0 {
            return 0.0;
        }
        self.counts.get(word).copied().unwrap_or(0) as f64 / self.total as f64
    }
}

/// Extract contiguous runs of `[\u4e00-\u9fff]` with at least `min_chars` characters.
fn cjk_unified_runs(text: &str, min_chars: usize) -> Vec<&str> {
    let mut runs = Vec::new();
    let mut start: Option<usize> = None;
    let mut count = 0usize;
    for (idx, ch) in text.char_indices() {
        if is_cjk_unified(ch) {
            if start.is_none() {
                start = Some(idx);
                count = 0;
            }
            count += 1;
        } else if let Some(s) = start.take() {
            if count >= min_chars {
                runs.push(&text[s..idx]);
            }
            count = 0;
        }
    }
    if let Some(s) = start {
        if count >= min_chars {
            runs.push(&text[s..]);
        }
    }
    runs
}

/// Extract `[A-Za-z0-9][A-Za-z0-9._:/@+-]*` slices from `text`.
fn latin_tokens(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphanumeric() {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric()
                    || matches!(bytes[i], b'.' | b'_' | b':' | b'/' | b'@' | b'+' | b'-'))
            {
                i += 1;
            }
            out.push(&text[start..i]);
        } else {
            i += 1;
        }
    }
    out
}

// ============================================================================
// 3. CopiedWords (`zhiyin/engine/copied.py`)
// ============================================================================

/// Words of recently copied text, offered and ranked up for a while.
/// Kept in memory only; never saved or logged.
#[derive(Debug, Clone)]
pub struct CopiedWords {
    /// word -> (expiry, insertion_seq, readings)
    words: HashMap<String, (f64, u64, Vec<Vec<String>>)>,
    /// lowercase -> (expiry, insertion_seq, exact_form)
    english: HashMap<String, (f64, u64, String)>,
    next_seq: u64,
    boost_max_words: usize,
    boost_common_occ: i64,
}

impl Default for CopiedWords {
    fn default() -> Self {
        Self::new()
    }
}

impl CopiedWords {
    pub fn new() -> Self {
        Self::with_tuning(&Tuning::default())
    }

    pub fn with_tuning(tuning: &Tuning) -> Self {
        Self {
            words: HashMap::new(),
            english: HashMap::new(),
            next_seq: 0,
            boost_max_words: tuning.boost_max_words,
            boost_common_occ: tuning.boost_common_occ,
        }
    }

    /// `{word: readings}` of non-expired copied Chinese words.
    pub fn active(&mut self) -> HashMap<String, Vec<Vec<String>>> {
        self.active_at(monotonic_now())
    }

    pub fn active_at(&mut self, now: f64) -> HashMap<String, Vec<Vec<String>>> {
        self.words.retain(|_, (expiry, _, _)| *expiry > now);
        self.words
            .iter()
            .map(|(w, (_, _, readings))| (w.clone(), readings.clone()))
            .collect()
    }

    /// The words of `active()` in the order they were copied (a Python dict's).
    pub fn active_in_order(&mut self) -> Vec<String> {
        self.active_in_order_at(monotonic_now())
    }

    pub fn active_in_order_at(&mut self, now: f64) -> Vec<String> {
        self.words.retain(|_, (expiry, _, _)| *expiry > now);
        self.entries_in_order()
            .into_iter()
            .map(|(word, _)| word.to_string())
            .collect()
    }

    /// Every word, expired or not, and its readings, in the order copied.
    fn entries_in_order(&self) -> Vec<(&str, &[Vec<String>])> {
        let mut entries: Vec<_> = self.words.iter().collect();
        entries.sort_unstable_by_key(|(_, (_, seq, _))| *seq);
        entries
            .into_iter()
            .map(|(word, (_, _, readings))| (word.as_str(), readings.as_slice()))
            .collect()
    }

    /// `{lowercase: exact_form}` of non-expired copied Latin/alnum tokens.
    pub fn active_english(&mut self) -> HashMap<String, String> {
        self.active_english_at(monotonic_now())
    }

    pub fn active_english_at(&mut self, now: f64) -> HashMap<String, String> {
        self.english.retain(|_, (expiry, _, _)| *expiry > now);
        self.english
            .iter()
            .map(|(low, (_, _, form))| (low.clone(), form.clone()))
            .collect()
    }

    /// `{word: cost}` of active copied Chinese words matched by `splits`
    /// (`zhuyin::segmentations`), at `split_cost + match_quality`.
    pub fn matches(&mut self, splits: &[(Vec<String>, i32)]) -> HashMap<String, i32> {
        self.matches_at(splits, monotonic_now())
    }

    pub fn matches_at(&mut self, splits: &[(Vec<String>, i32)], now: f64) -> HashMap<String, i32> {
        self.matches_in_order_at(splits, now).into_iter().collect()
    }

    /// `matches()` in the order found (a Python dict's), in which they become
    /// candidates.
    pub fn matches_in_order(&mut self, splits: &[(Vec<String>, i32)]) -> Vec<(String, i32)> {
        self.matches_in_order_at(splits, monotonic_now())
    }

    pub fn matches_in_order_at(
        &mut self,
        splits: &[(Vec<String>, i32)],
        now: f64,
    ) -> Vec<(String, i32)> {
        self.words.retain(|_, (expiry, _, _)| *expiry > now);
        let active = self.entries_in_order();
        let mut costs: Vec<(String, i32)> = Vec::new();
        if active.is_empty() {
            return costs;
        }
        for (groups, split_cost) in splits {
            if groups.len() < 2 {
                continue;
            }
            let group_firsts = first_symbols(groups);
            for &(word, readings) in &active {
                if word.chars().count() != groups.len() {
                    continue;
                }
                let quality = readings
                    .iter()
                    .filter(|reading| first_symbols(reading) == group_firsts)
                    .filter_map(|reading| match_quality(groups, reading))
                    .min();
                let Some(cost) = quality.map(|quality| split_cost + quality) else {
                    continue;
                };
                match costs.iter_mut().find(|(found, _)| found == word) {
                    Some((_, least)) => *least = (*least).min(cost),
                    None => costs.push((word.to_string(), cost)),
                }
            }
        }
        costs
    }

    /// Take the proper nouns, rare lexicon words, and Latin/alnum tokens of
    /// `text` for `ttl` seconds.
    pub fn add_text(&mut self, lexicon: &dyn SessionLexicon, text: &str, ttl: f64) {
        self.add_text_at(lexicon, text, ttl, monotonic_now());
    }

    pub fn add_text_at(&mut self, lexicon: &dyn SessionLexicon, text: &str, ttl: f64, now: f64) {
        if text.chars().count() < 2 {
            return;
        }
        let expiry = now + ttl;
        let limited = head_chars(text, TEXT_LIMIT);

        for word in self.words_of(lexicon, limited) {
            let readings = self.readings_of(lexicon, &word);
            if !readings.is_empty() {
                // Preserve original insertion order on update, matching Python dict.
                if let Some((exp, _, rs)) = self.words.get_mut(&word) {
                    *exp = expiry;
                    *rs = readings;
                } else {
                    let seq = self.next_seq;
                    self.next_seq += 1;
                    self.words.insert(word, (expiry, seq, readings));
                }
            }
        }

        for raw_tok in latin_tokens(limited) {
            let tok = raw_tok.trim_matches(|c| LATIN_STRIP_CHARS.contains(c));
            if (2..=32).contains(&tok.len()) && tok.bytes().any(|b| b.is_ascii_alphabetic()) {
                let low = tok.to_ascii_lowercase();
                if let Some((exp, _, form)) = self.english.get_mut(&low) {
                    *exp = expiry;
                    *form = tok.to_string();
                } else {
                    let seq = self.next_seq;
                    self.next_seq += 1;
                    self.english.insert(low, (expiry, seq, tok.to_string()));
                }
            }
        }

        if self.english.len() > self.boost_max_words {
            let excess = self.english.len() - self.boost_max_words;
            let mut order: Vec<(f64, u64, String)> = self
                .english
                .iter()
                .map(|(low, (exp, seq, _))| (*exp, *seq, low.clone()))
                .collect();
            order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for (_, _, low) in order.into_iter().take(excess) {
                self.english.remove(&low);
            }
        }

        if self.words.len() > self.boost_max_words {
            let excess = self.words.len() - self.boost_max_words;
            let mut order: Vec<(f64, u64, String)> = self
                .words
                .iter()
                .map(|(w, (exp, seq, _))| (*exp, *seq, w.clone()))
                .collect();
            order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for (_, _, w) in order.into_iter().take(excess) {
                self.words.remove(&w);
            }
        }
    }

    #[inline]
    fn is_common(&self, lexicon: &dyn SessionLexicon, word: &str) -> bool {
        lexicon.occ(word) >= self.boost_common_occ as f64
    }

    fn words_of(&self, lexicon: &dyn SessionLexicon, text: &str) -> Vec<String> {
        let mut words = Vec::new();
        for run in cjk_unified_runs(text, 2) {
            let chars: Vec<char> = run.chars().collect();
            let run_len = chars.len();
            if run_len <= LONGEST_WORD
                && (lexicon.word_readings(run).is_none() || !self.is_common(lexicon, run))
            {
                words.push(run.to_string());
            }
            if run_len >= 4 {
                let mut i = 0;
                while i < run_len {
                    let max_n = LONGEST_WORD.min(run_len - i);
                    let mut found: Option<String> = None;
                    for n in (2..=max_n).rev() {
                        let cand: String = chars[i..i + n].iter().collect();
                        if lexicon.word_readings(&cand).is_some() && !self.is_common(lexicon, &cand)
                        {
                            found = Some(cand);
                            break;
                        }
                    }
                    if let Some(word) = found {
                        let wlen = word.chars().count();
                        words.push(word);
                        i += wlen;
                    } else {
                        i += 1;
                    }
                }
            }
        }
        words
    }

    fn readings_of(&self, lexicon: &dyn SessionLexicon, word: &str) -> Vec<Vec<String>> {
        if let Some(existing) = lexicon.word_readings(word) {
            return existing.to_vec();
        }
        let mut buf = [0u8; 4];
        for ch in word.chars() {
            let s = ch.encode_utf8(&mut buf);
            if lexicon.word_readings(s).is_none() {
                return Vec::new();
            }
        }
        let mut synthesized = Vec::with_capacity(word.chars().count());
        for ch in word.chars() {
            let s = ch.encode_utf8(&mut buf);
            let readings = lexicon.readings_by_use(s);
            let Some(syl) = readings.first().and_then(|r| r.first()) else {
                return Vec::new();
            };
            synthesized.push(syl.clone());
        }
        vec![synthesized]
    }
}

// ============================================================================
// 4. Session & HistoryEntry (`zhiyin/engine/session.py`)
// ============================================================================

/// One piece of the context: its text, the previous word before it, the
/// `(word, prev)` pairs it taught, the English terms it counted, the
/// `(symbols, word)` pick it recorded (if any), and when it was committed
/// (`None` for text the input method did not commit).
#[derive(Debug, Clone, PartialEq)]
pub struct HistoryEntry {
    pub text: String,
    pub prev: Option<String>,
    pub learned: Vec<(String, Option<String>)>,
    pub english: Vec<String>,
    pub pick: Option<(String, String)>,
    pub committed_at: Option<f64>,
}

impl HistoryEntry {
    pub fn raw(text: String, prev: Option<String>) -> Self {
        Self {
            text,
            prev,
            learned: Vec::new(),
            english: Vec::new(),
            pick: None,
            committed_at: None,
        }
    }
}

/// What the user wrote so far in the current place: the text before the cursor,
/// each commit in it and what it taught, so it can be taken back.
///
/// Every change of `context` is announced via the `on_change(added, context)`
/// callback passed to mutating methods: `Some(added)` when text was appended
/// at its end, or `None` when `context` was replaced or shortened.
#[derive(Debug, Clone)]
pub struct Session {
    pub context: String,
    pub prev: Option<String>,
    pub after: String,
    pub recent: RecentWords,
    pub history: VecDeque<HistoryEntry>,
    typed_unseen: HashMap<String, VecDeque<usize>>,
    commits: usize,
    tuning: Tuning,
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}

impl Session {
    pub fn new() -> Self {
        Self::with_tuning(Tuning::default())
    }

    pub fn with_tuning(tuning: Tuning) -> Self {
        let recent = RecentWords::with_window(tuning.recent_words);
        Self {
            context: String::new(),
            prev: None,
            after: String::new(),
            recent,
            history: VecDeque::with_capacity(HISTORY_MAXLEN),
            typed_unseen: HashMap::new(),
            commits: 0,
            tuning,
        }
    }

    fn push_history(&mut self, entry: HistoryEntry) {
        if self.history.len() >= HISTORY_MAXLEN {
            self.history.pop_front();
        }
        self.history.push_back(entry);
    }

    // ------------------------------------------------------------ commits

    /// Exact port of `Session.commit(word, pieces, symbols=None)`.
    pub fn commit<F>(
        &mut self,
        lexicon: &mut dyn SessionLexicon,
        personal: &mut PersonalModel,
        word: &str,
        pieces: &[String],
        symbols: Option<&str>,
        on_change: F,
    ) where
        F: FnMut(Option<&str>, &str),
    {
        self.commit_at(
            lexicon,
            personal,
            word,
            pieces,
            symbols,
            monotonic_now(),
            on_change,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn commit_at<F>(
        &mut self,
        lexicon: &mut dyn SessionLexicon,
        personal: &mut PersonalModel,
        word: &str,
        pieces: &[String],
        symbols: Option<&str>,
        now: f64,
        mut on_change: F,
    ) where
        F: FnMut(Option<&str>, &str),
    {
        if word.is_ascii() && !is_english_word(word) {
            let old_prev = self.prev.clone();
            let words: Vec<&str> = if word.contains(' ') && !word.contains('/') && !word.contains('.')
            {
                find_english_words(word)
                    .into_iter()
                    .map(|(_, _, w)| w)
                    .filter(|w| looks_like_term(w))
                    .collect()
            } else {
                Vec::new()
            };
            let english: Vec<String> = words
                .into_iter()
                .filter(|w| self.learn_typed(personal, w))
                .map(|w| w.to_string())
                .collect();
            self.prev = None;
            self.push_history(HistoryEntry {
                text: word.to_string(),
                prev: old_prev,
                learned: Vec::new(),
                english,
                pick: None,
                committed_at: Some(now),
            });
            self.commits += 1;
            self.append_context(word, &mut on_change);
            return;
        }

        let old_prev = self.prev.clone();
        let mut learned: Vec<(String, Option<String>)> = Vec::new();
        let english: Vec<String> =
            if is_english_word(word) && self.learn_typed(personal, word) {
                vec![word.to_string()]
            } else {
                Vec::new()
            };
        for piece in pieces {
            learned.push((piece.clone(), self.prev.clone()));
            self.prev = Some(piece.clone());
        }
        if pieces.len() > 1 {
            learned.push((word.to_string(), None));
            lexicon.add_phrase(word, pieces);
        }
        for (taught, prev) in &learned {
            personal.learn(taught, prev.as_deref());
            self.recent.add(taught);
        }
        let pick = match symbols {
            Some(syms) if !syms.is_empty() && syms.chars().count() >= self.tuning.pick_min_symbols => {
                personal.learn_pick(syms, word, 1);
                Some((syms.to_string(), word.to_string()))
            }
            _ => None,
        };
        let entry_prev = learned
            .first()
            .map(|(_, p)| p.clone())
            .unwrap_or(old_prev);
        self.push_history(HistoryEntry {
            text: word.to_string(),
            prev: entry_prev,
            learned,
            english,
            pick,
            committed_at: Some(now),
        });
        let mut changed: Vec<String> = pieces.to_vec();
        changed.push(word.to_string());
        lexicon.counts_changed(&changed);
        self.commits += 1;
        self.append_context(word, &mut on_change);
    }

    /// Exact port of `Session.commit_english(text)`.
    pub fn commit_english<F>(
        &mut self,
        personal: &mut PersonalModel,
        text: &str,
        on_change: F,
    ) where
        F: FnMut(Option<&str>, &str),
    {
        self.commit_english_at(personal, text, monotonic_now(), on_change);
    }

    pub fn commit_english_at<F>(
        &mut self,
        personal: &mut PersonalModel,
        text: &str,
        now: f64,
        mut on_change: F,
    ) where
        F: FnMut(Option<&str>, &str),
    {
        let mut words: Vec<&str> = find_english_words(text)
            .into_iter()
            .map(|(_, _, w)| w)
            .collect();
        if words.len() > 1 {
            words.retain(|w| looks_like_term(w));
        }
        let english: Vec<String> = words
            .into_iter()
            .filter(|w| self.learn_typed(personal, w))
            .map(|w| w.to_string())
            .collect();
        let old_prev = self.prev.take();
        self.push_history(HistoryEntry {
            text: text.to_string(),
            prev: old_prev,
            learned: Vec::new(),
            english,
            pick: None,
            committed_at: Some(now),
        });
        self.commits += 1;
        self.append_context(text, &mut on_change);
    }

    /// Exact port of `Session.commit_text(text)` (raw punctuation: context only, not learned).
    pub fn commit_text<F>(&mut self, text: &str, mut on_change: F)
    where
        F: FnMut(Option<&str>, &str),
    {
        let old_prev = self.prev.take();
        self.push_history(HistoryEntry::raw(text.to_string(), old_prev));
        self.commits += 1;
        self.append_context(text, &mut on_change);
    }

    fn append_context<F>(&mut self, text: &str, on_change: &mut F)
    where
        F: FnMut(Option<&str>, &str),
    {
        self.context.push_str(text);
        if self.context.chars().count() > self.tuning.max_context_chars {
            self.context = tail_chars(&self.context, self.tuning.client_context_chars).to_string();
            on_change(None, &self.context);
        } else {
            on_change(Some(text), &self.context);
        }
    }

    /// Exact port of `Session.undo()`: take back the last commit and what it
    /// taught; returns its text, or `None` if history is empty.
    pub fn undo<F>(
        &mut self,
        lexicon: &mut dyn SessionLexicon,
        personal: &mut PersonalModel,
        mut on_change: F,
    ) -> Option<String>
    where
        F: FnMut(Option<&str>, &str),
    {
        let entry = self.pop_entry(lexicon, personal)?;
        on_change(None, &self.context);
        Some(entry.text)
    }

    /// Exact port of `Session._pop_entry()`.
    pub fn pop_entry(
        &mut self,
        lexicon: &mut dyn SessionLexicon,
        personal: &mut PersonalModel,
    ) -> Option<HistoryEntry> {
        let entry = self.history.pop_back()?;
        for (word, prev) in entry.learned.iter().rev() {
            personal.learn_with_sign(word, prev.as_deref(), -1);
            self.recent.take_back(word);
            if lexicon.is_phrase(word) && personal.unigram(word) <= 0 {
                lexicon.remove_phrase(word);
            }
        }
        if let Some((ref syms, ref word)) = entry.pick {
            personal.learn_pick(syms, word, -1);
        }
        for term in &entry.english {
            personal.learn_english(term, -1);
            let remove_key = if let Some(typed) = self.typed_unseen.get_mut(term) {
                typed.pop_back();
                typed.is_empty()
            } else {
                false
            };
            if remove_key {
                self.typed_unseen.remove(term);
            }
        }
        let learned_words: Vec<String> = entry.learned.iter().map(|(w, _)| w.clone()).collect();
        lexicon.counts_changed(&learned_words);
        self.prev = entry.prev.clone();
        let keep = self
            .context
            .chars()
            .count()
            .saturating_sub(entry.text.chars().count());
        self.context = head_chars(&self.context, keep).to_string();
        Some(entry)
    }

    // ------------------------------------------------------------ English terms

    fn learn_typed(&mut self, personal: &mut PersonalModel, word: &str) -> bool {
        if !personal.learn_english(word, 1) {
            return false;
        }
        self.typed_unseen
            .entry(word.to_string())
            .or_default()
            .push_back(self.commits);
        true
    }

    fn take_typed(&mut self, word: &str) -> bool {
        let min_commit = self.commits.saturating_sub(self.tuning.typed_memory);
        let (taken, remove_key) = if let Some(typed) = self.typed_unseen.get_mut(word) {
            while let Some(&c) = typed.front() {
                if c < min_commit {
                    typed.pop_front();
                } else {
                    break;
                }
            }
            let taken = typed.pop_front().is_some();
            (taken, typed.is_empty())
        } else {
            (false, false)
        };
        if remove_key {
            self.typed_unseen.remove(word);
        }
        taken
    }

    /// Exact port of `Session.observe_context(text, cut=None)`.
    pub fn observe_context(
        &mut self,
        personal: &mut PersonalModel,
        text: &str,
        cut: Option<bool>,
    ) {
        let cleaned = strip_invisible(text);
        let full = cut.unwrap_or_else(|| cleaned.chars().count() >= self.tuning.client_context_chars);
        let matches: Vec<(usize, usize, String)> =
            english_terms_with_max(&cleaned, self.tuning.english_max_len)
                .into_iter()
                .map(|(s, e, w)| (s, e, w.to_string()))
                .collect();
        for (start, end, word) in matches {
            let chars_before = cleaned[..start].chars().count();
            if (full && chars_before < self.tuning.occurrence_prefix) || end == cleaned.len() {
                continue;
            }
            let before = tail_chars(&cleaned[..start], self.tuning.occurrence_prefix);
            let mut key_input = String::with_capacity(before.len() + word.len());
            key_input.push_str(before);
            key_input.push_str(&word);
            let key = occurrence_key(&key_input);
            if personal.first_sighting(&key) && !self.take_typed(&word) {
                personal.learn_english(&word, 1);
            }
        }
    }

    // ------------------------------------------------------------ app context

    /// Exact port of `Session.set_after(after)`.
    pub fn set_after(&mut self, after: Option<&str>) {
        let cleaned = after.map(strip_invisible).unwrap_or_default();
        let mut right = String::new();
        for ch in cleaned.chars().take(self.tuning.right_context_chars) {
            if !is_cjk(ch) {
                break;
            }
            right.push(ch);
        }
        self.after = right;
    }

    /// Exact port of `Session.set_context(text, after=None, deleted=None)`.
    /// Returns the words taken back, oldest first.
    pub fn set_context<F>(
        &mut self,
        lexicon: &mut dyn SessionLexicon,
        personal: &mut PersonalModel,
        text: &str,
        after: Option<&str>,
        deleted: Option<i64>,
        on_change: F,
    ) -> Vec<String>
    where
        F: FnMut(Option<&str>, &str),
    {
        self.set_context_at(
            lexicon,
            personal,
            text,
            after,
            deleted,
            monotonic_now(),
            on_change,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_context_at<F>(
        &mut self,
        lexicon: &mut dyn SessionLexicon,
        personal: &mut PersonalModel,
        text: &str,
        after: Option<&str>,
        deleted: Option<i64>,
        now: f64,
        mut on_change: F,
    ) -> Vec<String>
    where
        F: FnMut(Option<&str>, &str),
    {
        self.set_after(after);
        let after_clean = after.map(strip_invisible).unwrap_or_default();
        let cleaned_text = strip_invisible(text);
        let text = tail_chars(&cleaned_text, self.tuning.client_context_chars).to_string();
        if self.shows(&text) {
            return Vec::new();
        }
        let mut taken_back = Vec::new();
        let missing_count = self.missing_entries_count(&text);
        if missing_count > 0 {
            let start = self.history.len() - missing_count;
            let mut gone = String::new();
            for entry in self.history.iter().skip(start) {
                gone.push_str(&entry.text);
            }
            let moved_back = !after_clean.is_empty()
                && (gone.starts_with(&after_clean) || after_clean.starts_with(&gone));
            if !moved_back {
                if !deleted.is_some_and(|d| d > 0) {
                    return Vec::new();
                }
                taken_back = self.take_back(lexicon, personal, missing_count, now, &mut on_change);
                if self.shows(&text) {
                    return taken_back;
                }
            }
        }
        let shared = overlap(&self.context, &text);
        let text_chars = text.chars().count();
        if !text.is_empty() && shared >= text_chars.min(self.tuning.context_overlap_min) {
            let added = skip_chars(&text, shared).to_string();
            self.prev = None;
            self.push_history(HistoryEntry::raw(added.clone(), None));
            self.append_context(&added, &mut on_change);
            return taken_back;
        }
        self.context = text;
        self.history.clear();
        if let Some(ref p) = self.prev {
            if !p.is_empty() && !self.context.ends_with(p.as_str()) {
                self.prev = None;
            }
        }
        on_change(None, &self.context);
        taken_back
    }

    /// Clear context and commit history when focus moves to an empty text field,
    /// without unlearning words committed in the previous field.
    pub fn reset_empty_context<F>(&mut self, mut on_change: F)
    where
        F: FnMut(Option<&str>, &str),
    {
        let was_non_empty = !self.context.is_empty();
        self.context.clear();
        self.history.clear();
        self.prev = None;
        self.after.clear();
        if was_non_empty {
            on_change(None, "");
        }
    }

    #[inline]
    fn shows(&self, text: &str) -> bool {
        self.context.ends_with(text) && (!text.is_empty() || self.context.is_empty())
    }

    /// Returns how many trailing `self.history` entries are missing from `text`,
    /// or `0` if none match (exact port of `Session._missing_entries`).
    fn missing_entries_count(&self, text: &str) -> usize {
        let ctx_chars = self.context.chars().count();
        let mut count = 0usize;
        let mut length = 0usize;
        let mut commits = 0usize;
        for entry in self.history.iter().rev() {
            count += 1;
            length += entry.text.chars().count();
            if entry.committed_at.is_some() {
                commits += 1;
            }
            if commits > self.tuning.correction_max_words || length > ctx_chars {
                break;
            }
            let rest = head_chars(&self.context, ctx_chars - length);
            if deleted_to_with_min(rest, text, self.tuning.context_overlap_min) {
                return count;
            }
        }
        0
    }

    fn take_back<F>(
        &mut self,
        lexicon: &mut dyn SessionLexicon,
        personal: &mut PersonalModel,
        missing_count: usize,
        now: f64,
        on_change: &mut F,
    ) -> Vec<String>
    where
        F: FnMut(Option<&str>, &str),
    {
        let start = self.history.len() - missing_count;
        let commits: Vec<(String, f64)> = self
            .history
            .iter()
            .skip(start)
            .filter_map(|e| e.committed_at.map(|ts| (e.text.clone(), ts)))
            .collect();
        let Some((_, newest_ts)) = commits.last() else {
            return Vec::new();
        };
        if now - *newest_ts > self.tuning.correction_seconds {
            return Vec::new();
        }
        for _ in 0..missing_count {
            self.pop_entry(lexicon, personal);
        }
        on_change(None, &self.context);
        commits.into_iter().map(|(text, _)| text).collect()
    }
}

// ============================================================================
// 5. Precomputer (`zhiyin/engine/precompute.py`)
// ============================================================================

#[derive(Copy, Clone, Debug)]
struct MinLpEntry {
    lp: f32,
    token: u32,
}

impl PartialEq for MinLpEntry {
    fn eq(&self, other: &Self) -> bool {
        self.lp.total_cmp(&other.lp) == Ordering::Equal && self.token == other.token
    }
}
impl Eq for MinLpEntry {}

// Reversed ordering so `BinaryHeap` acts as a min-heap (smallest lp at top,
// tie-broken by larger token id evicted first).
impl Ord for MinLpEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .lp
            .total_cmp(&self.lp)
            .then_with(|| self.token.cmp(&other.token))
    }
}

impl PartialOrd for MinLpEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

type LeadToken = (u32, String, f64);

/// Evaluates token prefixes the next key will likely need while the user is
/// between two keys (`zhiyin/engine/precompute.py`).
#[derive(Debug, Clone)]
pub struct Precomputer {
    /// `(pending_space, symbol)` -> `[(first_token, commonest_char, count)]`
    leads: HashMap<(bool, char), Vec<LeadToken>>,
    priority_count_weight: f64,
}

impl Default for Precomputer {
    fn default() -> Self {
        Self::new()
    }
}

impl Precomputer {
    pub fn new() -> Self {
        Self::with_tuning(&Tuning::default())
    }

    pub fn with_tuning(tuning: &Tuning) -> Self {
        Self {
            leads: HashMap::new(),
            priority_count_weight: tuning.priority_count_weight,
        }
    }

    /// Clear cached lead-token tables (call if lexicon or LM changes).
    pub fn clear_leads(&mut self) {
        self.leads.clear();
    }

    /// The `k` likeliest next tokens, right after the context changed.
    pub fn after_context(&mut self, lm: &mut dyn ContextLm, k: usize) -> usize {
        if !lm.has_tree_kernel() || k == 0 {
            return 0;
        }
        let Some(logps) = lm.last_lp() else {
            return 0;
        };
        let k = k.min(logps.len());
        if k == 0 {
            return 0;
        }
        let mut heap: BinaryHeap<MinLpEntry> = BinaryHeap::with_capacity(k + 1);
        for (idx, &lp) in logps.iter().enumerate() {
            let entry = MinLpEntry {
                lp,
                token: idx as u32,
            };
            if heap.len() < k {
                heap.push(entry);
            } else if let Some(&worst) = heap.peek() {
                if lp.total_cmp(&worst.lp) == Ordering::Greater {
                    heap.pop();
                    heap.push(entry);
                }
            }
        }
        let mut winners: Vec<MinLpEntry> = heap.into_vec();
        winners.sort_by(|a, b| {
            b.lp.total_cmp(&a.lp)
                .then_with(|| a.token.cmp(&b.token))
        });
        let tokens: Vec<u32> = winners.into_iter().map(|e| e.token).collect();
        lm.precompute_tokens(&tokens).unwrap_or(0)
    }

    /// After the first key: the first tokens of the `k` likeliest characters
    /// that words read from `symbol` start with.
    pub fn for_symbol(
        &mut self,
        lexicon: &dyn SessionLexicon,
        personal: &PersonalModel,
        lm: &mut dyn ContextLm,
        symbol: char,
        k: usize,
    ) -> usize {
        if k == 0 {
            return 0;
        }
        let leads = self.lead_tokens(lexicon, lm, symbol).to_vec();
        if leads.is_empty() {
            return 0;
        }
        let Some(logps) = lm.last_lp() else {
            return 0;
        };
        let weight = self.priority_count_weight;
        let mut scored: Vec<(f64, u32)> = leads
            .iter()
            .map(|(token, ch, count)| {
                let lp = logps.get(*token as usize).copied().unwrap_or(0.0) as f64;
                let base = if *count != 0.0 { *count } else { 0.5 };
                let uni = personal.unigram(ch) as f64;
                let pri = lp + weight * (base + 100.0 * uni).ln();
                (pri, *token)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let tokens: Vec<u32> = scored.into_iter().take(k).map(|(_, tok)| tok).collect();
        lm.precompute_tokens(&tokens).unwrap_or(0)
    }

    /// After a short word keystroke: the first `k` short candidates (`<= 4` chars)
    /// in full, as the next key may extend one of them.
    pub fn for_candidates<S: AsRef<str>>(
        &mut self,
        lm: &mut dyn ContextLm,
        candidates: &[S],
        k: usize,
    ) -> usize {
        if k == 0 || !lm.has_tree_kernel() {
            return 0;
        }
        let mut seen: HashSet<Vec<u32>> = HashSet::new();
        let mut new_prefixes: Vec<Vec<u32>> = Vec::new();
        for cand in candidates.iter().take(k) {
            let w = cand.as_ref();
            if w.chars().count() > 4 {
                continue;
            }
            let encoded = lm.encode_cand(w);
            if encoded.is_empty() || !seen.insert(encoded.clone()) {
                continue;
            }
            if !lm.has_prefix(&encoded, EvalBase::Current) {
                new_prefixes.push(encoded);
            }
        }
        if new_prefixes.is_empty() {
            return 0;
        }
        lm.eval_prefixes(&new_prefixes, EvalBase::Current).unwrap_or(0)
    }

    fn lead_tokens(
        &mut self,
        lexicon: &dyn SessionLexicon,
        lm: &dyn ContextLm,
        symbol: char,
    ) -> &[(u32, String, f64)] {
        let key = (lm.pending_space(), symbol);
        self.leads.entry(key).or_insert_with(|| {
            let mut best: HashMap<u32, (u32, String, f64)> = HashMap::new();
            let mut buf = [0u8; 4];
            for (ch, count) in lexicon.leads_for(symbol) {
                let ch_str = ch.encode_utf8(&mut buf);
                let ids = lm.encode_cand(ch_str);
                let Some(&token) = ids.first() else {
                    continue;
                };
                match best.get_mut(&token) {
                    None => {
                        best.insert(token, (token, ch_str.to_string(), count));
                    }
                    Some(cur) if count > cur.2 => {
                        *cur = (token, ch_str.to_string(), count);
                    }
                    _ => {}
                }
            }
            let mut out: Vec<(u32, String, f64)> = best.into_values().collect();
            out.sort_by_key(|&(tok, _, _)| tok);
            out
        })
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zhuyin::segmentations;
    use zhiyin_lm::backend::TrimLevel;

    // ---- Test doubles ----

    #[derive(Default)]
    struct MockLexicon {
        occ: HashMap<String, f64>,
        readings: HashMap<String, Vec<Vec<String>>>,
        by_use: HashMap<String, Vec<Vec<String>>>,
        leads: HashMap<char, Vec<(char, f64)>>,
        phrases: HashSet<String>,
        added_phrases: Vec<(String, Vec<String>)>,
        removed_phrases: Vec<String>,
        counts_changed_calls: Vec<Vec<String>>,
    }

    impl MockLexicon {
        fn add_word(&mut self, word: &str, occ: f64, readings: &[&[&str]]) {
            self.occ.insert(word.to_string(), occ);
            let rs: Vec<Vec<String>> = readings
                .iter()
                .map(|r| r.iter().map(|s| s.to_string()).collect())
                .collect();
            self.readings.insert(word.to_string(), rs);
        }

        fn set_readings_by_use(&mut self, word: &str, readings: &[&[&str]]) {
            let rs: Vec<Vec<String>> = readings
                .iter()
                .map(|r| r.iter().map(|s| s.to_string()).collect())
                .collect();
            self.by_use.insert(word.to_string(), rs);
        }
    }

    impl SessionLexicon for MockLexicon {
        fn occ(&self, word: &str) -> f64 {
            self.occ.get(word).copied().unwrap_or(0.0)
        }

        fn word_readings(&self, word: &str) -> Option<&[Vec<String>]> {
            self.readings.get(word).map(|v| v.as_slice())
        }

        fn readings_by_use(&self, word: &str) -> Vec<Vec<String>> {
            if let Some(rs) = self.by_use.get(word) {
                return rs.clone();
            }
            self.readings.get(word).cloned().unwrap_or_default()
        }

        fn leads_for(&self, symbol: char) -> Vec<(char, f64)> {
            self.leads.get(&symbol).cloned().unwrap_or_default()
        }

        fn is_phrase(&self, word: &str) -> bool {
            self.phrases.contains(word)
        }

        fn add_phrase(&mut self, word: &str, pieces: &[String]) {
            self.phrases.insert(word.to_string());
            self.added_phrases.push((word.to_string(), pieces.to_vec()));
        }

        fn remove_phrase(&mut self, word: &str) {
            self.phrases.remove(word);
            self.removed_phrases.push(word.to_string());
        }

        fn counts_changed(&mut self, words: &[String]) {
            self.counts_changed_calls.push(words.to_vec());
        }
    }

    struct MockLm {
        tree_kernel: bool,
        pending_space: bool,
        last_lp: Option<Vec<f32>>,
        vocab: HashMap<String, Vec<u32>>,
        cached_prefixes: HashSet<Vec<u32>>,
        precomputed_tokens: Vec<Vec<u32>>,
        evaluated_prefixes: Vec<Vec<Vec<u32>>>,
    }

    impl MockLm {
        fn new(last_lp: Vec<f32>) -> Self {
            Self {
                tree_kernel: true,
                pending_space: false,
                last_lp: Some(last_lp),
                vocab: HashMap::new(),
                cached_prefixes: HashSet::new(),
                precomputed_tokens: Vec::new(),
                evaluated_prefixes: Vec::new(),
            }
        }
    }

    impl ContextLm for MockLm {
        fn has_tree_kernel(&self) -> bool {
            self.tree_kernel
        }
        fn commit_token_id(&self) -> Option<u32> {
            None
        }
        fn set_tail_healing(&mut self, _enabled: bool) {}
        fn tail_heal_active(&mut self) -> bool {
            false
        }
        fn healed_cand(&mut self, phrase: &str) -> (bool, Vec<u32>) {
            (false, self.encode_cand(phrase))
        }
        fn encode(&self, text: &str) -> Vec<u32> {
            self.encode_cand(text)
        }
        fn encode_cand(&self, phrase: &str) -> Vec<u32> {
            if let Some(ids) = self.vocab.get(phrase) {
                return ids.clone();
            }
            phrase.chars().map(|c| c as u32 % 16).collect()
        }
        fn reset_text(&mut self, _text: &str) -> Result<(), String> {
            Ok(())
        }
        fn feed_text(&mut self, _text: &str) -> Result<(), String> {
            Ok(())
        }
        fn clear_prefix_cache(&mut self) {
            self.cached_prefixes.clear();
        }
        fn trim(&mut self, _level: TrimLevel) {}
        fn first_token(&mut self, _phrases: &[&str]) -> Result<(Vec<f64>, Vec<usize>), String> {
            Ok((vec![], vec![]))
        }
        fn partial_score(&mut self, _phrase: &str, _commit_weight: f64) -> Option<(f64, bool)> {
            None
        }
        fn score_tree(&mut self, _phrases: &[&str], _commit_weight: f64) -> Result<Vec<f64>, String> {
            Ok(vec![])
        }
        fn score_cached(&mut self, _phrases: &[&str]) -> Result<Vec<f64>, String> {
            Ok(vec![])
        }
        fn eval_prefixes(&mut self, prefixes: &[Vec<u32>], _base: EvalBase) -> Result<usize, String> {
            self.evaluated_prefixes.push(prefixes.to_vec());
            for p in prefixes {
                self.cached_prefixes.insert(p.clone());
            }
            Ok(prefixes.len())
        }
        fn precompute_tokens(&mut self, tokens: &[u32]) -> Result<usize, String> {
            self.precomputed_tokens.push(tokens.to_vec());
            Ok(tokens.len())
        }
        fn pending_space(&self) -> bool {
            self.pending_space
        }
        fn space_logz(&self) -> f64 {
            0.0
        }
        fn last_lp(&self) -> Option<&[f32]> {
            self.last_lp.as_deref()
        }
        fn prev_last_lp(&self) -> Option<&[f32]> {
            None
        }
        fn prefix_lp_at(&self, _prefix: &[u32], _token_id: u32, _base: EvalBase) -> Option<f32> {
            None
        }
        fn has_prefix(&self, prefix: &[u32], _base: EvalBase) -> bool {
            self.cached_prefixes.contains(prefix)
        }
    }

    fn pairs(run: &str) -> Vec<String> {
        let chars: Vec<char> = run.chars().collect();
        chars.chunks(2).map(|c| c.iter().collect()).collect()
    }

    fn svec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    // ========================================================================
    // Ported from tests/test_short_memory.py: TestRecentWords
    // ========================================================================

    #[test]
    fn test_recent_share_is_out_of_a_full_window() {
        let recent = RecentWords::from_words(["程式", "記憶", "程式"]);
        let window = Tuning::default().recent_words as f64;
        assert_eq!(recent.share("程式"), 2.0 / window);
        assert_eq!(recent.share("城市"), 0.0);
    }

    #[test]
    fn test_recent_old_words_leave() {
        let n = Tuning::default().recent_words;
        let mut words = Vec::with_capacity(n + 1);
        words.push("程式");
        words.extend(std::iter::repeat_n("記憶", n));
        let recent = RecentWords::from_words(words);
        assert_eq!(recent.share("程式"), 0.0);
        assert_eq!(recent.share("記憶"), 1.0);
    }

    #[test]
    fn test_recent_only_the_last_word_is_taken_back() {
        let mut recent = RecentWords::from_words(["程式", "記憶"]);
        recent.take_back("程式");
        assert!(recent.share("程式") > 0.0);
        recent.take_back("記憶");
        assert_eq!(recent.share("記憶"), 0.0);
    }

    #[test]
    fn test_recent_english_does_not_count() {
        let recent = RecentWords::from_words(["Rust"]);
        assert_eq!(recent.share("Rust"), 0.0);
    }

    #[test]
    fn test_recent_forget_drops_all_occurrences() {
        let mut recent = RecentWords::from_words(["程式", "記憶", "程式"]);
        recent.forget("程式");
        assert_eq!(recent.share("程式"), 0.0);
        assert!(recent.share("記憶") > 0.0);
    }

    #[test]
    fn test_undoing_a_commit_takes_its_words_back() {
        let mut lex = MockLexicon::default();
        let mut personal = PersonalModel::in_memory();
        let mut session = Session::new();
        session.commit(&mut lex, &mut personal, "程式", &svec(&["程式"]), None, |_, _| {});
        session.commit(
            &mut lex,
            &mut personal,
            "記憶體",
            &svec(&["記憶", "體"]),
            None,
            |_, _| {},
        );
        let undone = session.undo(&mut lex, &mut personal, |_, _| {});
        assert_eq!(undone.as_deref(), Some("記憶體"));
        assert_eq!(
            [
                session.recent.share("記憶"),
                session.recent.share("體"),
                session.recent.share("記憶體"),
            ],
            [0.0, 0.0, 0.0]
        );
        assert!(session.recent.share("程式") > 0.0);
        // Phrase learned by multi-piece commit was removed when uni dropped to 0.
        assert!(!lex.is_phrase("記憶體"));
        assert_eq!(lex.removed_phrases, vec!["記憶體".to_string()]);
    }

    // ========================================================================
    // Ported from tests/test_short_memory.py: TestOnScreenWords
    // ========================================================================

    #[test]
    fn test_on_screen_share_of_a_long_and_a_short_text() {
        let tuning = Tuning::default();
        let mut words = OnScreenWords::with_segmenter(pairs);
        words.set_text("程式，記憶 Rust 程式");
        assert_eq!(words.share("程式"), 2.0 / tuning.screen_min_words as f64);
        assert_eq!(words.share("式記"), 0.0); // not across punctuation
        let long = "程式。".repeat(100);
        words.set_text(&long);
        assert_eq!(words.share("程式"), 1.0);
    }

    #[test]
    fn test_on_screen_a_new_text_replaces_the_old() {
        let mut words = OnScreenWords::with_segmenter(pairs);
        words.set_text("程式");
        words.set_text("");
        assert_eq!(words.share("程式"), 0.0);
    }

    #[test]
    fn test_on_screen_only_the_end_of_a_text_counts() {
        let tuning = Tuning::default();
        let mut words = OnScreenWords::with_segmenter(pairs);
        let text = format!("程式{}", "，".repeat(tuning.screen_chars));
        words.set_text(&text);
        assert_eq!(words.share("程式"), 0.0);
    }

    #[test]
    fn test_on_screen_forgotten_after_a_while() {
        let tuning = Tuning::default();
        let mut words = OnScreenWords::with_segmenter(pairs);
        let t0 = 100.0;
        words.set_text_at("程式", t0);
        assert!(words.share_at("程式", t0 + tuning.screen_ttl) > 0.0);
        assert_eq!(words.active_text_at(t0 + tuning.screen_ttl), "程式");
        let later = t0 + tuning.screen_ttl + 1.0;
        assert_eq!(words.share_at("程式", later), 0.0);
        assert_eq!(words.active_text_at(later), "");
    }

    #[test]
    fn test_on_screen_use_segmenter_recounts_existing_window() {
        let mut words = OnScreenWords::with_segmenter(pairs);
        words.set_text_at("程式記憶", 10.0);
        assert!(words.share_at("程式", 10.0) > 0.0);
        assert_eq!(words.share_at("程式記憶", 10.0), 0.0);
        // Switch segmenter to keep whole run as one word (e.g., domain pack added).
        words.use_segmenter(|run| vec![run.to_string()]);
        assert_eq!(words.share_at("程式", 10.0), 0.0);
        assert!(words.share_at("程式記憶", 10.0) > 0.0);
    }

    // ========================================================================
    // CopiedWords tests (clipboard boost parity)
    // ========================================================================

    #[test]
    fn test_copied_words_cjk_extraction_and_common_filter() {
        let mut lex = MockLexicon::default();
        // Common word (>= BOOST_COMMON_OCC = 2000)
        lex.add_word("台灣", 50_000.0, &[&["ㄊㄞˊ", "ㄨㄢˉ"]]);
        // Rare word (< 2000)
        lex.add_word("知音", 100.0, &[&["ㄓˉ", "ㄧㄣˉ"]]);
        // Single chars for OOV proper noun synthesis
        lex.add_word("林", 5000.0, &[&["ㄌㄧㄣˊ"]]);
        lex.add_word("行", 5000.0, &[&["ㄏㄤˋ"], &["ㄒㄧㄥˊ"]]);
        lex.set_readings_by_use("行", &[&["ㄒㄧㄥˊ"], &["ㄏㄤˋ"]]);
        lex.add_word("長", 5000.0, &[&["ㄓㄤˇ"], &["ㄔㄤˊ"]]);
        lex.set_readings_by_use("長", &[&["ㄔㄤˊ"], &["ㄓㄤˇ"]]);

        let mut copied = CopiedWords::new();
        // Short common word is skipped; short OOV proper name uses readings_by_use[0][0];
        // rare lexicon word inside a >=4 char run is extracted.
        copied.add_text_at(&lex, "台灣 林行長 這是台灣知音測試", 600.0, 10.0);

        let active = copied.active_at(10.0);
        assert!(!active.contains_key("台灣"));
        assert_eq!(
            active.get("林行長"),
            Some(&vec![svec(&["ㄌㄧㄣˊ", "ㄒㄧㄥˊ", "ㄔㄤˊ"])])
        );
        assert_eq!(active.get("知音"), Some(&vec![svec(&["ㄓˉ", "ㄧㄣˉ"])]));

        // Expiry at exactly expiry (<= now) drops entries.
        assert!(copied.active_at(610.0).is_empty());
    }

    #[test]
    fn test_copied_words_matches_splits_and_quality() {
        let mut lex = MockLexicon::default();
        lex.add_word("知音", 50.0, &[&["ㄓˉ", "ㄧㄣˉ"]]);
        lex.add_word("測試", 50.0, &[&["ㄘㄜˋ", "ㄕˋ"]]);
        let mut copied = CopiedWords::new();
        copied.add_text_at(&lex, "知音 測試", 600.0, 1.0);

        // Exact prefix match -> quality 0
        let syms: Vec<char> = "ㄓㄧㄣ".chars().collect();
        let splits = segmentations(&syms, 256, None);
        let m = copied.matches_at(&splits, 2.0);
        assert_eq!(m.get("知音"), Some(&0));

        // Subsequence match skipping medial/final -> quality 1 (`ㄓˉ` + `ㄧˉ` skipping `ㄣ`)
        let sub_splits = vec![(svec(&["ㄓˉ", "ㄧˉ"]), 0), (svec(&["ㄓ"]), 0)];
        let m2 = copied.matches_at(&sub_splits, 2.0);
        assert_eq!(m2.get("知音"), Some(&1));

        // Single-group splits never match
        let single = vec![(svec(&["ㄓ"]), 0)];
        assert!(copied.matches_at(&single, 2.0).is_empty());
    }

    #[test]
    fn test_copied_words_latin_extraction_and_eviction() {
        let lex = MockLexicon::default();
        let mut copied = CopiedWords::new();
        copied.add_text_at(
            &lex,
            "使用 TypeScript, HbA1c! 12345 (v0.7.0) a",
            600.0,
            10.0,
        );
        let en = copied.active_english_at(10.0);
        assert_eq!(en.get("typescript").map(String::as_str), Some("TypeScript"));
        assert_eq!(en.get("hba1c").map(String::as_str), Some("HbA1c"));
        assert_eq!(en.get("v0.7.0").map(String::as_str), Some("v0.7.0"));
        // Pure digits and single-letter tokens are ignored
        assert!(!en.contains_key("12345"));
        assert!(!en.contains_key("a"));

        // Eviction past BOOST_MAX_WORDS keeps newest (evicts earliest expiry / insertion seq)
        let small_tuning = Tuning {
            boost_max_words: 2,
            ..Default::default()
        };
        let mut bounded = CopiedWords::with_tuning(&small_tuning);
        bounded.add_text_at(&lex, "Alpha Beta Gamma", 600.0, 10.0);
        let active_en = bounded.active_english_at(10.0);
        assert_eq!(active_en.len(), 2);
        assert!(!active_en.contains_key("alpha"));
        assert!(active_en.contains_key("beta"));
        assert!(active_en.contains_key("gamma"));
    }

    #[test]
    fn test_copied_words_text_limit_is_in_unicode_chars() {
        let mut lex = MockLexicon::default();
        lex.add_word("知音", 50.0, &[&["ㄓˉ", "ㄧㄣˉ"]]);
        let mut copied = CopiedWords::new();
        // Put 知音 right after TEXT_LIMIT CJK characters so it must be ignored.
        let prefix = "，".repeat(TEXT_LIMIT);
        let text = format!("{prefix}知音");
        copied.add_text_at(&lex, &text, 600.0, 1.0);
        assert!(copied.active_at(1.0).is_empty());
    }

    // ========================================================================
    // Session tests (commits, undo, observe_context, set_after, set_context)
    // ========================================================================

    #[test]
    fn test_strip_invisible_and_overlap_and_deleted_to() {
        let dirty = "\u{feff}你\u{200b}好\u{200c}世\u{200d}界\u{2060}!";
        assert_eq!(strip_invisible(dirty), "你好世界!");

        assert_eq!(overlap("今天天氣很好", "氣很好耶"), 3);
        assert_eq!(overlap("abc", "def"), 0);
        assert_eq!(overlap("你好", "你好世界"), 2);

        // deleted_to: empty -> false; short (<8) -> exact; long (>=8) -> suffix
        assert!(!deleted_to("你好", ""));
        assert!(deleted_to("你好", "你好"));
        assert!(!deleted_to("今天你好", "你好"));
        assert!(deleted_to("一二三四五六七八九十", "三四五六七八九十"));
        assert!(deleted_to("三四五六七八九十", "一二三四五六七八九十"));
    }

    #[test]
    fn test_session_commit_pick_min_symbols_counts_chars_not_bytes() {
        let mut lex = MockLexicon::default();
        let mut personal = PersonalModel::in_memory();
        let mut session = Session::new();

        // 2 Zhuyin symbols = 6 UTF-8 bytes, but < PICK_MIN_SYMBOLS (3) chars -> no pick!
        session.commit(&mut lex, &mut personal, "我", &svec(&["我"]), Some("ㄨㄛ"), |_, _| {});
        assert_eq!(personal.pick_count("ㄨㄛ", "我"), 0);

        // 3 Zhuyin symbols -> recorded as pick, then undone cleanly.
        session.commit(
            &mut lex,
            &mut personal,
            "我",
            &svec(&["我"]),
            Some("ㄨㄛˇ"),
            |_, _| {},
        );
        assert_eq!(personal.pick_count("ㄨㄛˇ", "我"), 1);

        session.undo(&mut lex, &mut personal, |_, _| {});
        assert_eq!(personal.pick_count("ㄨㄛˇ", "我"), 0);
    }

    #[test]
    fn test_session_commit_ascii_phrase_and_cli_privacy() {
        let mut lex = MockLexicon::default();
        let mut personal = PersonalModel::in_memory();
        let mut session = Session::new();

        // Multi-word ASCII phrase: never saved to uni/picks; only looks_like_term goes to english
        session.commit(
            &mut lex,
            &mut personal,
            "Use PyTorch Qwen3 today",
            &svec(&["Use PyTorch Qwen3 today"]),
            Some("abcdef"),
            |_, _| {},
        );
        assert_eq!(personal.unigram("Use PyTorch Qwen3 today"), 0);
        assert_eq!(personal.pick_count("abcdef", "Use PyTorch Qwen3 today"), 0);
        assert!(personal.english().contains_key("pytorch"));
        assert!(personal.english().contains_key("qwen3"));
        assert!(!personal.english().contains_key("use"));
        assert!(!personal.english().contains_key("today"));

        // Path / dotted CLI strings are not saved anywhere in personal counts
        session.commit(
            &mut lex,
            &mut personal,
            "cat /tmp/MyFile.txt",
            &svec(&["cat /tmp/MyFile.txt"]),
            None,
            |_, _| {},
        );
        assert!(!personal.english().contains_key("myfile"));

        // commit_english single word learns lowercase term; multi-word filters by looks_like_term
        session.commit_english(&mut personal, "rust", |_, _| {});
        assert!(personal.english().contains_key("rust"));
        session.commit_english(&mut personal, "hello World MLX", |_, _| {});
        assert!(!personal.english().contains_key("hello"));
        assert!(!personal.english().contains_key("world"));
        assert!(personal.english().contains_key("mlx"));
    }

    #[test]
    fn test_session_observe_context_dedup_typed_and_window_rules() {
        let mut lex = MockLexicon::default();
        let mut personal = PersonalModel::in_memory();
        let mut session = Session::new();

        // Typed English term should NOT be double-counted when first seen in context.
        session.commit(&mut lex, &mut personal, "Rust", &svec(&["Rust"]), None, |_, _| {});
        assert_eq!(
            personal.english().get("rust").and_then(|m| m.get("Rust")).copied(),
            Some(1)
        );
        session.observe_context(&mut personal, "我用 Rust 寫", Some(false));
        assert_eq!(
            personal.english().get("rust").and_then(|m| m.get("Rust")).copied(),
            Some(1)
        );

        // Same occurrence seen again does not increment.
        session.observe_context(&mut personal, "我用 Rust 寫程式", Some(false));
        assert_eq!(
            personal.english().get("rust").and_then(|m| m.get("Rust")).copied(),
            Some(1)
        );

        // Term ending at cursor is skipped (may be half-typed).
        session.observe_context(&mut personal, "我用 Zig", Some(false));
        assert!(!personal.english().contains_key("zig"));

        // Once followed by CJK/space, it is learned.
        session.observe_context(&mut personal, "我用 Zig ", Some(false));
        assert_eq!(
            personal.english().get("zig").and_then(|m| m.get("Zig")).copied(),
            Some(1)
        );

        // In a full window (cut=Some(true)), terms within OCCURRENCE_PREFIX chars of start are skipped.
        session.observe_context(&mut personal, "我用 Swift 寫", Some(true));
        assert!(!personal.english().contains_key("swift"));
        let pad = "哈".repeat(Tuning::default().occurrence_prefix);
        session.observe_context(&mut personal, &format!("{pad} Swift 寫"), Some(true));
        assert_eq!(
            personal.english().get("swift").and_then(|m| m.get("Swift")).copied(),
            Some(1)
        );
    }

    #[test]
    fn test_session_set_after_and_set_context_correction_and_cursor_move() {
        let mut lex = MockLexicon::default();
        let mut personal = PersonalModel::in_memory();
        let mut session = Session::new();
        let mut events: Vec<Option<String>> = Vec::new();

        session.commit_at(
            &mut lex,
            &mut personal,
            "今天",
            &svec(&["今天"]),
            None,
            10.0,
            |added, _| events.push(added.map(str::to_string)),
        );
        session.commit_at(
            &mut lex,
            &mut personal,
            "天氣",
            &svec(&["天氣"]),
            None,
            11.0,
            |added, _| events.push(added.map(str::to_string)),
        );
        assert_eq!(session.context, "今天天氣");
        assert_eq!(events, vec![Some("今天".into()), Some("天氣".into())]);

        // set_after strips invisible chars and stops at first non-CJK, capping at RIGHT_CONTEXT_CHARS
        session.set_after(Some("\u{200b}真好啊！後面"));
        assert_eq!(session.after, "真好啊");
        session.set_after(Some("一二三四五六七八九"));
        assert_eq!(session.after, "一二三四五六");

        // App hasn't shown "天氣" yet (deleted=0): keep our context, no change event.
        events.clear();
        let back = session.set_context_at(
            &mut lex,
            &mut personal,
            "今天",
            None,
            Some(0),
            12.0,
            |added, _| events.push(added.map(str::to_string)),
        );
        assert!(back.is_empty());
        assert_eq!(session.context, "今天天氣");
        assert!(events.is_empty());

        // Cursor moved left over "天氣" (after starts with "天氣"): do NOT unlearn even if deleted=1.
        let back = session.set_context_at(
            &mut lex,
            &mut personal,
            "今天",
            Some("天氣真好"),
            Some(1),
            12.0,
            |added, _| events.push(added.map(str::to_string)),
        );
        assert!(back.is_empty());
        assert_eq!(session.context, "今天");
        assert_eq!(session.after, "天氣真好");
        assert_eq!(personal.unigram("天氣"), 1);
        assert_eq!(events, vec![None]);

        // Commit again and delete within CORRECTION_SECONDS with deleted=1 -> unlearned!
        session.commit_at(
            &mut lex,
            &mut personal,
            "很熱",
            &svec(&["很熱"]),
            None,
            20.0,
            |_, _| {},
        );
        session.commit_text("，", |_, _| {});
        assert_eq!(session.context, "今天很熱，");
        assert_eq!(personal.unigram("很熱"), 1);
        let back = session.set_context_at(
            &mut lex,
            &mut personal,
            "今天",
            None,
            Some(2),
            25.0,
            |_, _| {},
        );
        assert_eq!(back, vec!["很熱".to_string()]);
        assert_eq!(session.context, "今天");
        assert_eq!(personal.unigram("很熱"), 0);

        // Delete AFTER CORRECTION_SECONDS -> NOT unlearned, context replaced.
        session.commit_at(
            &mut lex,
            &mut personal,
            "很冷",
            &svec(&["很冷"]),
            None,
            30.0,
            |_, _| {},
        );
        let back = session.set_context_at(
            &mut lex,
            &mut personal,
            "今天",
            None,
            Some(1),
            30.0 + Tuning::default().correction_seconds + 1.0,
            |_, _| {},
        );
        assert!(back.is_empty());
        assert_eq!(session.context, "今天");
        assert_eq!(personal.unigram("很冷"), 1);
    }

    #[test]
    fn test_session_set_context_overlap_append_and_overflow() {
        let mut lex = MockLexicon::default();
        let mut personal = PersonalModel::in_memory();
        let mut session = Session::new();

        // < CONTEXT_OVERLAP_MIN (6 < 8) -> full replacement (None)
        session.commit(
            &mut lex,
            &mut personal,
            "今天天氣很好",
            &svec(&["今天天氣很好"]),
            None,
            |_, _| {},
        );
        let mut events = Vec::new();
        session.set_context(
            &mut lex,
            &mut personal,
            "今天天氣很好 ABC",
            None,
            Some(0),
            |added, _| events.push(added.map(str::to_string)),
        );
        assert_eq!(session.context, "今天天氣很好 ABC");
        assert_eq!(events, vec![None]);

        // >= CONTEXT_OVERLAP_MIN (8 >= 8) -> incremental append via overlap (Some(" XYZ"))
        let mut session2 = Session::new();
        session2.commit(
            &mut lex,
            &mut personal,
            "今天天氣真的很好",
            &svec(&["今天天氣真的很好"]),
            None,
            |_, _| {},
        );
        let mut events2 = Vec::new();
        session2.set_context(
            &mut lex,
            &mut personal,
            "今天天氣真的很好 XYZ",
            None,
            Some(0),
            |added, _| events2.push(added.map(str::to_string)),
        );
        assert_eq!(session2.context, "今天天氣真的很好 XYZ");
        assert_eq!(session2.prev, None);
        assert_eq!(events2, vec![Some(" XYZ".to_string())]);

        // Overflow past MAX_CONTEXT_CHARS trims to CLIENT_CONTEXT_CHARS and signals None
        let tuning = Tuning {
            max_context_chars: 10,
            client_context_chars: 5,
            ..Default::default()
        };
        let mut short_sess = Session::with_tuning(tuning);
        let mut ov_events = Vec::new();
        short_sess.commit_text("一二三四五六七八九十", |added, _| {
            ov_events.push(added.map(str::to_string))
        });
        assert_eq!(ov_events, vec![Some("一二三四五六七八九十".to_string())]);
        short_sess.commit_text("甲", |added, _| ov_events.push(added.map(str::to_string)));
        assert_eq!(short_sess.context, "七八九十甲");
        assert_eq!(ov_events.last(), Some(&None));
    }

    #[test]
    fn test_session_correction_max_words_typed_memory_and_history_cap() {
        let mut lex = MockLexicon::default();
        let mut personal = PersonalModel::in_memory();
        let mut session = Session::new();

        // Commit 3 words, delete last 2 -> both taken back in oldest-first order
        session.commit_at(&mut lex, &mut personal, "保留", &svec(&["保留"]), None, 1.0, |_, _| {});
        session.commit_at(&mut lex, &mut personal, "第一", &svec(&["第一"]), None, 2.0, |_, _| {});
        session.commit_at(&mut lex, &mut personal, "第二", &svec(&["第二"]), None, 3.0, |_, _| {});
        let back = session.set_context_at(&mut lex, &mut personal, "保留", None, Some(2), 4.0, |_, _| {});
        assert_eq!(back, vec!["第一".to_string(), "第二".to_string()]);
        assert_eq!(personal.unigram("第一"), 0);
        assert_eq!(personal.unigram("第二"), 0);

        // Commit 3 words past "保留", delete all 3 (> CORRECTION_MAX_WORDS=2) -> none taken back
        session.commit_at(&mut lex, &mut personal, "甲甲", &svec(&["甲甲"]), None, 5.0, |_, _| {});
        session.commit_at(&mut lex, &mut personal, "乙乙", &svec(&["乙乙"]), None, 6.0, |_, _| {});
        session.commit_at(&mut lex, &mut personal, "丙丙", &svec(&["丙丙"]), None, 7.0, |_, _| {});
        let back3 = session.set_context_at(&mut lex, &mut personal, "保留", None, Some(3), 8.0, |_, _| {});
        assert!(back3.is_empty());
        assert_eq!(personal.unigram("甲甲"), 1);
        assert_eq!(personal.unigram("丙丙"), 1);

        // TYPED_MEMORY expiry: type "Cargo", then make TYPED_MEMORY + 1 commits without seeing it
        session.commit_english_at(&mut personal, "Cargo", 10.0, |_, _| {});
        assert_eq!(
            personal.english().get("cargo").and_then(|m| m.get("Cargo")).copied(),
            Some(1)
        );
        for _ in 0..=Tuning::default().typed_memory {
            session.commit_text("。", |_, _| {});
        }
        // Now observing "Cargo" in context counts as a new occurrence because typed_unseen expired
        session.observe_context(&mut personal, "我用 Cargo 編譯", Some(false));
        assert_eq!(
            personal.english().get("cargo").and_then(|m| m.get("Cargo")).copied(),
            Some(2)
        );

        // History deque stays bounded at HISTORY_MAXLEN (50)
        for _ in 0..60 {
            session.commit_text("！", |_, _| {});
        }
        assert_eq!(session.history.len(), HISTORY_MAXLEN);
    }

    #[test]
    fn test_copied_words_oov_missing_char_and_zero_count_precomputer() {
        let mut lex = MockLexicon::default();
        lex.add_word("知", 100.0, &[&["ㄓˉ"]]);
        // Missing char '音' in lexicon -> OOV "知音" has no readings and is skipped
        let mut copied = CopiedWords::new();
        copied.add_text_at(&lex, "知音", 600.0, 1.0);
        assert!(copied.active_at(1.0).is_empty());

        // Precomputer caches separately by pending_space and falls back count=0.0 -> 0.5
        lex.leads.insert('ㄓ', vec![('知', 0.0)]);
        let personal = PersonalModel::in_memory();
        let mut lm = MockLm::new(vec![-2.0, -1.0, -0.5]);
        lm.vocab.insert("知".into(), vec![1]);
        let mut pre = Precomputer::new();
        assert_eq!(pre.for_symbol(&lex, &personal, &mut lm, 'ㄓ', 1), 1);
        assert_eq!(lm.precomputed_tokens.last(), Some(&vec![1]));

        lm.pending_space = true;
        lm.vocab.insert("知".into(), vec![2]);
        assert_eq!(pre.for_symbol(&lex, &personal, &mut lm, 'ㄓ', 1), 1);
        assert_eq!(lm.precomputed_tokens.last(), Some(&vec![2]));
    }

    // ========================================================================
    // Precomputer tests
    // ========================================================================

    #[test]
    fn test_precomputer_after_context_for_symbol_and_for_candidates() {
        let mut lex = MockLexicon::default();
        lex.leads.insert('ㄓ', vec![('知', 100.0), ('中', 500.0), ('之', 50.0)]);
        let mut personal = PersonalModel::in_memory();
        // Boost 知 strongly via personal unigram count
        for _ in 0..20 {
            personal.learn("知", None);
        }

        // Token logps: token 0 = -5.0, token 1 = -1.0, token 2 = -3.0, token 3 = -0.5, token 4 = -2.0
        let mut lm = MockLm::new(vec![-5.0, -1.0, -3.0, -0.5, -2.0]);
        lm.vocab.insert("知".into(), vec![2]);
        lm.vocab.insert("中".into(), vec![1]);
        lm.vocab.insert("之".into(), vec![1]); // same first token as 中 -> 中 wins with higher count
        lm.vocab.insert("知道".into(), vec![2, 4]);
        lm.vocab.insert("中文".into(), vec![1, 3]);
        lm.vocab.insert("中文複".into(), vec![1, 3]); // duplicate prefix of 中文
        lm.vocab.insert("五個字以上".into(), vec![0, 1, 2]); // > 4 chars -> skipped

        let mut pre = Precomputer::new();

        // 1) after_context(3) -> top 3 tokens by logp: [3 (-0.5), 1 (-1.0), 4 (-2.0)]
        assert_eq!(pre.after_context(&mut lm, 3), 3);
        assert_eq!(lm.precomputed_tokens.last(), Some(&vec![3, 1, 4]));

        // 2) for_symbol('ㄓ', 2) -> ranks token 1 (中) vs token 2 (知) by lp + w*ln(count + 100*uni)
        //    中: -1.0 + 0.30 * ln(500) = -1.0 + 1.864 = +0.864
        //    知: -3.0 + 0.30 * ln(100 + 2000) = -3.0 + 2.295 = -0.705
        assert_eq!(pre.for_symbol(&lex, &personal, &mut lm, 'ㄓ', 2), 2);
        assert_eq!(lm.precomputed_tokens.last(), Some(&vec![1, 2]));

        // 3) for_candidates: skips >4 chars, deduplicates prefixes, skips cached
        let cands = ["知道", "中文", "中文複", "五個字以上"];
        assert_eq!(pre.for_candidates(&mut lm, &cands, 4), 2);
        assert_eq!(
            lm.evaluated_prefixes.last(),
            Some(&vec![vec![2, 4], vec![1, 3]])
        );
        // Second call sees both already cached -> evaluates 0
        assert_eq!(pre.for_candidates(&mut lm, &cands, 4), 0);

        // Without tree kernel, after_context & for_candidates return 0
        lm.tree_kernel = false;
        assert_eq!(pre.after_context(&mut lm, 3), 0);
        assert_eq!(pre.for_candidates(&mut lm, &["知道"], 1), 0);
    }
}
