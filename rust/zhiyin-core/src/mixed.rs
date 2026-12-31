//! Space-delimited mixed Chinese-English (code-switching) input. Matches
//! `zhiyin/engine/mixed.py` 1-for-1.
//!
//! The user types English, alphanumeric and technical islands between spaces
//! inside one Zhuyin composition, toned or not, with or without Shift
//! (`我用 gpu 訓練`, `買 iPhone 17`, `跑 v0.4.0 的 llama.cpp`):
//!
//!   1. [`parse_mixed_segments`] cuts the keys into Chinese spans and English
//!      islands ([`classify_english_island`] judges each token);
//!   2. [`mixed_candidates`] decodes the Chinese spans, tries the casings of
//!      the islands, and joins them left to right with Pangu spacing, led by
//!      the LM.
//!
//! What this needs of the engine is behind [`MixedHost`]. Python's regular
//! expressions are hand-written matchers here: they see ASCII only.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use crate::zhuyin::{dachen_symbol, is_cjk, key_of, segmentations, strip_tone};

/// Partial sentences kept after each segment, so also the candidates returned
/// at most (Python's `max_out=6` never cuts any).
const BEAM: usize = 4;
/// Readings of one Chinese span that go on.
const SPAN_CANDIDATES: usize = 6;
/// Readings of one Chinese span the LM scores to choose those.
const SPAN_SCORED: usize = 32;
/// A reading of a Chinese span must cost less than this.
const COST_LIMIT: i32 = 999;

/// Characters at the end of the screen text, and of the context, that are
/// searched for English tokens.
const SCREEN_TAIL: usize = 1400;
const CONTEXT_TAIL: usize = 240;

/// ASCII characters that are no Dachen key: they mark an island as not Chinese.
const NON_ZHUYIN_ASCII: &str = "_@:~\\#$%^&*+=<>?|";
const CJK_PUNCT: &str = "，。！？、；：「」『』（）《》〈〉【】…—～";
const TONE_DIGITS: &str = "3467";

/// The 1- and 2-letter English tokens that spell a whole Zhuyin syllable.
const SINGLE_SYL_COLLISIONS: [&str; 10] =
    ["cp", "go", "h", "i", "no", "rm", "so", "ui", "up", "vm"];

/// What mixed.py reads of `Engine`. Words and prefixes asked about are
/// lowercase.
pub trait MixedHost {
    // -------------------------------------------------------------- lexicon

    /// `lexicon.syllables`: the toneless Mandarin syllables.
    fn syllables(&self) -> &HashSet<String>;

    /// `lexicon.syllable_subseqs`: their ordered subsequences.
    fn syllable_subseqs(&self) -> &HashSet<String>;

    /// The quality of the first of `lexicon.match(groups)`, if any.
    fn best_match_quality(&self, groups: &[String]) -> Option<i32>;

    /// `lexicon.occ.get(word, 0) + 100 * personal.uni[word]`.
    fn word_weight(&self, word: &str) -> f64;

    // -------------------------------------------------------------- English

    /// `is_known_english_word(word, _ALL_ENGLISH_BASE, user_terms)`, where
    /// `_ALL_ENGLISH_BASE` is every word of `_SORTED_TECH_WORDS` and
    /// `is_user_term` stands for `in user_terms`.
    fn is_known_english_word(&self, word: &str, is_user_term: &dyn Fn(&str) -> bool) -> bool;

    /// `word in engine.english_dict`.
    fn in_english_dict(&self, word: &str) -> bool;

    /// `word in SHORT_TECH_TOKENS`, which includes `SHORT_PHRASE_WORDS`.
    fn is_short_tech_token(&self, word: &str) -> bool;

    /// `extension in KNOWN_EXTENSIONS`.
    fn is_known_extension(&self, extension: &str) -> bool;

    /// `_has_sorted_prefix(_SORTED_TECH_WORDS, prefix)`.
    fn has_tech_word_prefix(&self, prefix: &str) -> bool;

    // -------------------------------------------------------------- the user's words

    /// `engine.english`: {lowercase: form} of the user's own terms.
    fn english_terms(&self) -> &HashMap<String, String>;

    /// `engine.personal.english_forms`, for terms not in [`Self::english_terms`].
    /// Python's `PersonalModel` has no such attribute, so its terms never
    /// count here: keep the default to rank as Python does.
    fn personal_english_forms(&self) -> Option<&HashMap<String, String>> {
        None
    }

    /// `engine.copied.active_english()`: {lowercase: form}.
    fn copied_english(&self) -> HashMap<String, String>;

    /// `engine.on_screen.active_text()`, or if empty `engine.v03._last_screen_text`.
    fn screen_text(&self) -> Cow<'_, str>;

    /// `engine.context`.
    fn context(&self) -> &str;

    // -------------------------------------------------------------- decoding

    /// `CandidateSearch(engine, symbols, raw_keys, allow_mixed=False).costs`,
    /// in the order the candidates were found (which breaks ties). The search
    /// covers the joins (`join_by_frequency`) that mixed.py leaves to it.
    fn chinese_costs(&mut self, symbols: &[char], raw_keys: &str) -> Vec<(String, i32)>;

    /// `engine.lm.score_tree(texts)`, or `None` without an LM that has a tree
    /// kernel.
    fn score_tree(&mut self, texts: &[&str]) -> Option<Vec<f64>>;
}

// ------------------------------------------------------------ text helpers

/// Whether `text` has both CJK characters and ASCII letters or digits.
pub fn is_mixed_cjk_latin(text: &str) -> bool {
    text.contains(is_cjk) && text.contains(|c: char| c.is_ascii_alphanumeric())
}

/// The runs of CJK characters in `text` (the BMP ones, extension A included).
pub fn cjk_runs(text: &str) -> Vec<&str> {
    text.split(|c| !matches!(c, '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}'))
        .filter(|run| !run.is_empty())
        .collect()
}

/// `left` and `right` with Pangu spacing: one space between CJK and ASCII, or
/// between two ASCII tokens, but none before CJK punctuation.
pub fn join_pangu(left: &str, right: &str) -> String {
    let (Some(a), Some(b)) = (left.chars().next_back(), right.chars().next()) else {
        return format!("{left}{right}");
    };
    let is_space = |c| matches!(c, ' ' | '\t' | '\n');
    let is_latin = |c: char| c.is_ascii_alphanumeric() || "_./-+".contains(c);
    let spaced = !CJK_PUNCT.contains(b)
        && !is_space(a)
        && !is_space(b)
        && ((is_cjk(a) && is_latin(b)) || (is_latin(a) && (is_cjk(b) || is_latin(b))));
    format!("{left}{}{right}", if spaced { " " } else { "" })
}

/// The keys that type `symbols`; ASCII characters kept among them stay.
pub fn symbols_to_raw_keys(symbols: &[char]) -> String {
    symbols.iter().map(|&s| key_of(s).unwrap_or(s)).collect()
}

/// The symbols that `raw` types, or `None` if some character is no Dachen key.
pub fn raw_keys_to_zhuyin(raw: &str) -> Option<Vec<char>> {
    raw.chars().map(dachen_symbol).collect()
}

/// The last `n` characters of `text`.
fn tail(text: &str, n: usize) -> &str {
    match text.char_indices().rev().take(n).last() {
        Some((start, _)) => &text[start..],
        None => "",
    }
}

/// Hand-written equivalents of mixed.py's regular expressions. Each takes
/// lowercase ASCII text and matches it whole, unless it says otherwise.
mod pattern {
    fn all_in(s: &str, extra: &[u8]) -> bool {
        !s.is_empty()
            && s.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || extra.contains(&b))
    }

    fn letters(s: &str) -> bool {
        s.bytes().all(|b| b.is_ascii_lowercase())
    }

    /// `s` cut after its leading digits.
    fn split_digits(s: &str) -> (&str, &str) {
        s.split_at(s.bytes().take_while(u8::is_ascii_digit).count())
    }

    /// `v\d+(?:\.\d+)+[a-z0-9-]*`
    pub fn version(s: &str) -> bool {
        let Some(rest) = s.strip_prefix('v') else {
            return false;
        };
        let (major, mut rest) = split_digits(rest);
        let mut minors = 0;
        while let Some(after_dot) = rest.strip_prefix('.') {
            let (minor, after) = split_digits(after_dot);
            if minor.is_empty() {
                return false;
            }
            minors += 1;
            rest = after;
        }
        !major.is_empty() && minors > 0 && (rest.is_empty() || all_in(rest, b"-"))
    }

    /// `\d+\.\d+(?:[a-z]+)?`
    pub fn decimal(s: &str) -> bool {
        let (whole, rest) = split_digits(s);
        let Some(rest) = rest.strip_prefix('.') else {
            return false;
        };
        let (fraction, unit) = split_digits(rest);
        !whole.is_empty() && !fraction.is_empty() && letters(unit)
    }

    /// `[a-z]{1,4}\d{1,4}|\d{1,4}[a-z]{1,3}|[a-z]\d[a-z]`
    pub fn short_alnum(s: &str) -> bool {
        let (digits, unit) = split_digits(s);
        if !digits.is_empty() {
            return digits.len() <= 4 && (1..=3).contains(&unit.len()) && letters(unit);
        }
        let (word, rest) = s.split_at(s.bytes().take_while(u8::is_ascii_lowercase).count());
        let (digits, last) = split_digits(rest);
        match last.len() {
            0 => (1..=4).contains(&word.len()) && (1..=4).contains(&digits.len()),
            1 => word.len() == 1 && digits.len() == 1 && letters(last),
            _ => false,
        }
    }

    /// `(?=[a-z0-9]*[a-z])(?=[a-z0-9]*\d)[a-z0-9]+`
    pub fn alnum_with_alpha(s: &str) -> bool {
        all_in(s, b"")
            && s.bytes().any(|b| b.is_ascii_digit())
            && s.bytes().any(|b| b.is_ascii_lowercase())
    }

    /// Whether `[bcdfghjklmnpqrstvwxz]{4,}` is found anywhere.
    pub fn has_consonant_run(s: &str) -> bool {
        s.split(|c: char| !c.is_ascii_lowercase() || is_vowel(c))
            .any(|run| run.len() >= 4)
    }

    /// Whether `[aeiouy]` is found anywhere.
    pub fn has_vowel(s: &str) -> bool {
        s.contains(is_vowel)
    }

    fn is_vowel(c: char) -> bool {
        "aeiouy".contains(c)
    }

    /// `[a-z0-9]+(?:-[a-z0-9.]+)+`
    pub fn hyphen_compound(s: &str) -> bool {
        s.split_once('-').is_some_and(|(first, rest)| {
            all_in(first, b"") && rest.split('-').all(|part| all_in(part, b"."))
        })
    }

    /// `[a-z][a-z0-9_-]*(?:\.[a-z0-9_-]+)+`
    pub fn dot_compound(s: &str) -> bool {
        s.contains('.')
            && s.starts_with(|c: char| c.is_ascii_lowercase())
            && s.split('.').all(|part| all_in(part, b"_-"))
    }

    /// `[a-z0-9._-]+(?:/[a-z0-9._-]+)+`
    pub fn slash_compound(s: &str) -> bool {
        s.contains('/') && s.split('/').all(|part| all_in(part, b"._-"))
    }
}

// ------------------------------------------------------------ forms seen before

/// The casings that English terms were seen in.
pub struct KnownForms<'a> {
    english: &'a HashMap<String, String>,
    personal: Option<&'a HashMap<String, String>>,
    /// From the clipboard, the screen and the context, in that priority.
    observed: HashMap<String, String>,
}

impl<'a> KnownForms<'a> {
    /// `_collect_dynamic_forms`.
    pub fn collect(host: &'a impl MixedHost) -> Self {
        let mut observed = host.copied_english();
        observe_tokens(tail(&host.screen_text(), SCREEN_TAIL), &mut observed);
        observe_tokens(tail(host.context(), CONTEXT_TAIL), &mut observed);
        Self {
            english: host.english_terms(),
            personal: host.personal_english_forms(),
            observed,
        }
    }

    /// The user's own form of `low`.
    fn personal(&self, low: &str) -> Option<&str> {
        self.english
            .get(low)
            .or_else(|| self.personal?.get(low))
            .map(String::as_str)
    }

    fn observed(&self, low: &str) -> Option<&str> {
        self.observed.get(low).map(String::as_str)
    }

    fn contains(&self, low: &str) -> bool {
        self.personal(low).is_some() || self.observed(low).is_some()
    }

    fn has_prefix(&self, prefix: &str) -> bool {
        self.english
            .keys()
            .chain(self.personal.into_iter().flat_map(HashMap::keys))
            .chain(self.observed.keys())
            .any(|low| low.starts_with(prefix))
    }
}

/// Add the English tokens of `text` (`[A-Za-z0-9][A-Za-z0-9._:/@+-]*`) to
/// `forms`, which keeps the casing it has.
fn observe_tokens(text: &str, forms: &mut HashMap<String, String>) {
    for run in text.split(|c: char| !(c.is_ascii_alphanumeric() || "._:/@+-".contains(c))) {
        let token = run
            .trim_start_matches(|c: char| !c.is_ascii_alphanumeric())
            .trim_end_matches(['.', ':']);
        if (2..=32).contains(&token.len()) && token.contains(|c: char| c.is_ascii_alphabetic()) {
            forms
                .entry(token.to_ascii_lowercase())
                .or_insert_with(|| token.to_string());
        }
    }
}

// ------------------------------------------------------------ could it be Zhuyin?

/// Whether `low` spells whole Zhuyin syllables, a lexicon word typed in order,
/// or a mostly whole phrase: at least half its keys in complete syllables of
/// two or more symbols (`dksg1uvm2k`, 可能是必須的).
fn is_plausible_whole_zhuyin(low: &str, host: &impl MixedHost) -> bool {
    let Some(symbols) = raw_keys_to_zhuyin(low).filter(|s| !s.is_empty()) else {
        return false;
    };
    let is_whole = |group: &String| host.syllables().contains(strip_tone(group));
    segmentations(&symbols, 32, Some(host.syllable_subseqs()))
        .iter()
        .take(12)
        .filter(|(_, cost)| *cost == 0)
        .any(|(groups, _)| {
            let keys_in_syllables = || -> usize {
                groups
                    .iter()
                    .filter(|g| strip_tone(g).chars().count() >= 2 && is_whole(g))
                    .map(|g| g.chars().count())
                    .sum()
            };
            groups.iter().all(is_whole)
                || (symbols.len() >= 5 && keys_in_syllables() * 2 >= symbols.len())
                || (groups.len() <= 4 && host.best_match_quality(groups) == Some(0))
        })
}

/// Whether `low` is a Dachen sequence at all: whole syllables or the usual
/// abbreviations. Unlike the other checks, this one splits without
/// `valid_groups`, as Python does.
fn is_plausible_zhuyin_any(low: &str) -> bool {
    raw_keys_to_zhuyin(low)
        .filter(|symbols| !symbols.is_empty())
        .is_some_and(|symbols| {
            segmentations(&symbols, 16, None)
                .iter()
                .take(8)
                .any(|(_, cost)| *cost == 0)
        })
}

/// Whether `low` spells whole syllables throughout, each tone in its place.
fn is_whole_syllables(low: &str, host: &impl MixedHost) -> bool {
    raw_keys_to_zhuyin(low).is_some_and(|symbols| {
        segmentations(&symbols, 16, Some(host.syllable_subseqs()))
            .iter()
            .any(|(groups, cost)| {
                *cost == 0
                    && groups
                        .iter()
                        .all(|g| host.syllables().contains(strip_tone(g)))
            })
    })
}

// ------------------------------------------------------------ is it English?

/// Where a token stands in the keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenPlace {
    pub is_start: bool,
    pub is_end: bool,
    /// The space before it is a separator, not a first tone.
    pub unambiguous_left: bool,
    pub prev_is_english: bool,
    /// Some token without capitals has a tone digit.
    pub buffer_has_tones: bool,
}

impl TokenPlace {
    /// Whether what comes before it cannot be Zhuyin that runs on into it.
    fn is_separated(self) -> bool {
        self.unambiguous_left || self.prev_is_english
    }
}

/// An English, alphanumeric or technical island.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Island {
    /// Keep the casing as typed.
    pub locked_case: bool,
    /// Zhuyin cannot spell it (capitals, `_@:`, a version, a file name): the
    /// mixed reading goes before pure Chinese.
    pub strong_lock: bool,
}

impl Island {
    const LOCKED: Self = Self {
        locked_case: true,
        strong_lock: true,
    };
    const TECHNICAL: Self = Self {
        locked_case: false,
        strong_lock: true,
    };
    const NUMBER: Self = Self {
        locked_case: true,
        strong_lock: false,
    };
    const WORD: Self = Self {
        locked_case: false,
        strong_lock: false,
    };
}

fn has_capital(token: &str) -> bool {
    token.bytes().any(|b| b.is_ascii_uppercase())
}

fn is_also_syllable(low: &str) -> bool {
    SINGLE_SYL_COLLISIONS.contains(&low)
}

fn ends_in_tone(token: &str) -> bool {
    token.ends_with(|c| TONE_DIGITS.contains(c))
}

/// Judge a token between spaces; `None`: not English.
pub fn classify_english_island(
    token: &str,
    place: TokenPlace,
    host: &impl MixedHost,
    forms: &KnownForms,
) -> Option<Island> {
    if token.is_empty() || !token.is_ascii() {
        return None;
    }
    let low = token.to_ascii_lowercase();
    let low = low.as_str();
    let has_alpha = low.bytes().any(|b| b.is_ascii_lowercase());
    let has_digit = low.bytes().any(|b| b.is_ascii_digit());

    // Shift, or a symbol that is no Zhuyin key.
    if has_capital(token)
        || ((has_alpha || has_digit) && token.contains(|c| NON_ZHUYIN_ASCII.contains(c)))
    {
        return Some(Island::LOCKED);
    }
    if pattern::version(low) || pattern::decimal(low) {
        return Some(Island::TECHNICAL);
    }

    let separated = place.is_separated();
    // Short codes and units (m4, 500mg, h2o). The digits are Zhuyin keys too,
    // so not what reads as whole syllables, and with tones about only after a
    // clear separator.
    if has_alpha
        && has_digit
        && low.len() <= 7
        && pattern::short_alnum(low)
        && (separated || !place.buffer_has_tones)
        && !is_whole_syllables(low, host)
    {
        return Some(Island::WORD);
    }
    // A bare number only right after English (iPhone 17).
    if place.prev_is_english && low.len() <= 6 && low.bytes().all(|b| b.is_ascii_digit()) {
        return Some(Island::NUMBER);
    }
    if let Some(island) = classify_compound(low, host, forms) {
        return Some(island);
    }

    // Terms of the user's own, or on the clipboard, the screen, in the context.
    let is_term = forms.contains(low)
        && match low.len() {
            0 | 1 => false,
            2 => separated || !place.buffer_has_tones || !is_also_syllable(low),
            _ => true,
        };
    let is_letters = low.bytes().all(|b| b.is_ascii_lowercase());
    if is_term || (is_letters && is_english_letters(low, place, host, forms)) {
        return Some(Island::WORD);
    }
    None
}

/// Compounds with `-`, `.` or `/` (wi-fi, llama.cpp, src/main.py). These three
/// are the common finals ㄦ, ㄡ and ㄥ, so never what may be Zhuyin, even
/// abbreviated: `uru/u.1urulclx` is 已經有比較好了.
fn classify_compound(low: &str, host: &impl MixedHost, forms: &KnownForms) -> Option<Island> {
    let (hyphen, dot, slash) = (low.contains('-'), low.contains('.'), low.contains('/'));
    if !(hyphen || dot || slash) {
        return None;
    }
    if forms.contains(low) {
        return Some(Island::WORD);
    }
    let all_known = |parts: &[&str]| parts.iter().all(|p| is_known_part(p, host, forms));

    if hyphen && !dot && !slash && pattern::hyphen_compound(low) {
        let parts: Vec<&str> = low.split('-').collect();
        if (parts.len() <= 4 && all_known(&parts) && !is_plausible_whole_zhuyin(low, host))
            || !is_plausible_zhuyin_any(low)
        {
            return Some(Island::WORD);
        }
    }
    if dot && !slash && pattern::dot_compound(low) {
        let parts: Vec<&str> = low.split('.').collect();
        if parts.len() <= 4 && host.is_known_extension(parts[parts.len() - 1]) {
            return Some(Island::TECHNICAL);
        }
        if !is_plausible_zhuyin_any(low) && all_known(&parts) {
            return Some(Island::WORD);
        }
    }
    if slash && pattern::slash_compound(low) {
        let parts: Vec<&str> = low.split('/').collect();
        if let Some((_, extension)) = parts[parts.len() - 1].rsplit_once('.') {
            if host.is_known_extension(extension) {
                return Some(Island::TECHNICAL);
            }
        } else if parts.len() <= 3
            && parts.iter().all(|p| p.len() <= 8)
            && all_known(&parts)
            && !is_plausible_whole_zhuyin(low, host)
        {
            return Some(Island::WORD);
        }
    }
    None
}

/// `_is_known_english_part`: one part of a compound.
fn is_known_part(part: &str, host: &impl MixedHost, forms: &KnownForms) -> bool {
    !part.is_empty()
        && (part.bytes().all(|b| b.is_ascii_digit())
            || forms.contains(part)
            || (part.len() == 1 && part.bytes().all(|b| b.is_ascii_lowercase()))
            || host.is_short_tech_token(part)
            || host.in_english_dict(part)
            || is_known_word(part, host, forms))
}

fn is_known_word(low: &str, host: &impl MixedHost, forms: &KnownForms) -> bool {
    host.is_known_english_word(low, &|w| forms.personal(w).is_some())
}

/// Whether letters only, seen nowhere before, are English.
fn is_english_letters(
    low: &str,
    place: TokenPlace,
    host: &impl MixedHost,
    forms: &KnownForms,
) -> bool {
    let separated = place.is_separated();
    // Midway through a word at the end of the keys.
    let starts_word = || host.has_tech_word_prefix(low) || forms.has_prefix(low);
    match low.len() {
        1 => place.is_end && place.prev_is_english,
        2 => {
            // `up ` is also 因 and `rm ` 居: a word that is a syllable too needs
            // a true separator before it, the start being none.
            let strictly = !place.is_start && separated;
            ((strictly || (!place.buffer_has_tones && !is_also_syllable(low)))
                && host.is_short_tech_token(low))
                || (place.is_end && place.prev_is_english && starts_word())
        }
        _ => {
            is_known_word(low, host, forms)
                || host.in_english_dict(low)
                // In no word list (figma, omakase): it must look like English,
                // not like abbreviated Zhuyin (dksgc).
                || (pattern::has_vowel(low)
                    && !pattern::has_consonant_run(low)
                    && !is_plausible_whole_zhuyin(low, host))
                || (place.is_end && separated && starts_word())
        }
    }
}

// ------------------------------------------------------------ segments

/// A part of the keys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Segment {
    Chinese {
        raw: String,
        /// The space after it may be a first tone: try it with one too.
        maybe_tone1: bool,
    },
    English {
        raw: String,
        strong_lock: bool,
        /// The casings to try.
        casings: Vec<String>,
    },
}

impl Segment {
    pub fn raw(&self) -> &str {
        match self {
            Self::Chinese { raw, .. } | Self::English { raw, .. } => raw,
        }
    }

    pub fn is_english(&self) -> bool {
        matches!(self, Self::English { .. })
    }
}

struct Token<'a> {
    text: &'a str,
    spaces_before: usize,
}

/// The tokens of `raw_keys` between spaces, and how many spaces trail.
fn tokens(raw_keys: &str) -> (Vec<Token<'_>>, usize) {
    let mut tokens = Vec::new();
    let mut spaces = 0;
    for piece in raw_keys.split(' ') {
        if !piece.is_empty() {
            tokens.push(Token {
                text: piece,
                spaces_before: spaces,
            });
            spaces = 0;
        }
        spaces += 1;
    }
    (tokens, spaces - 1)
}

/// The Chinese spans and English islands of `raw_keys`; `None` unless it has
/// both.
pub fn parse_mixed_segments(raw_keys: &str, host: &impl MixedHost) -> Option<Vec<Segment>> {
    let may_mix = |c: char| c == ' ' || c.is_ascii_uppercase() || NON_ZHUYIN_ASCII.contains(c);
    if raw_keys.chars().count() < 2 || !raw_keys.contains(may_mix) {
        return None;
    }
    let (tokens, trailing_spaces) = tokens(raw_keys);
    let forms = KnownForms::collect(host);
    let buffer_has_tones = tokens
        .iter()
        .any(|t| t.text.contains(|c| TONE_DIGITS.contains(c)) && !has_capital(t.text));

    let mut islands: Vec<Option<Island>> = Vec::with_capacity(tokens.len());
    for (i, token) in tokens.iter().enumerate() {
        let prev_is_english = islands.last().is_some_and(Option::is_some);
        let place = TokenPlace {
            is_start: i == 0,
            is_end: i + 1 == tokens.len(),
            unambiguous_left: i == 0
                || token.spaces_before >= 2
                || ends_in_tone(tokens[i - 1].text)
                || prev_is_english,
            prev_is_english,
            buffer_has_tones,
        };
        islands.push(classify_english_island(token.text, place, host, &forms));
    }
    if islands.iter().all(Option::is_some) || islands.iter().all(Option::is_none) {
        return None;
    }

    let mut segments = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if let Some(island) = islands[i] {
            let raw = tokens[i].text;
            segments.push(Segment::English {
                raw: raw.to_string(),
                strong_lock: island.strong_lock,
                casings: casing_options(raw, island.locked_case, &forms),
            });
            i += 1;
            continue;
        }
        // A span goes on to the next island, first-tone spaces included.
        let mut raw = tokens[i].text.to_string();
        i += 1;
        while i < tokens.len() && islands[i].is_none() {
            raw.push_str(&" ".repeat(tokens[i].spaces_before));
            raw.push_str(tokens[i].text);
            i += 1;
        }
        // Of two spaces before an island, one is a first tone; a single one
        // may be either.
        let mut maybe_tone1 = false;
        if !ends_in_tone(&raw) {
            match tokens.get(i).map(|t| t.spaces_before) {
                Some(1) => maybe_tone1 = buffer_has_tones,
                Some(_) => raw.push(' '),
                None => maybe_tone1 = trailing_spaces >= 1,
            }
        }
        segments.push(Segment::Chinese { raw, maybe_tone1 });
    }
    Some(segments)
}

/// The casings to try for an island, by priority: as typed with Shift, the
/// user's own, the one last seen, or all of lower, Title and UPPER for the LM
/// to choose from.
fn casing_options(raw: &str, locked_case: bool, forms: &KnownForms) -> Vec<String> {
    if locked_case {
        return vec![raw.to_string()];
    }
    let low = raw.to_ascii_lowercase();
    let known = [forms.personal(&low), forms.observed(&low)];
    if let Some(form) = known.into_iter().flatten().find(|form| !form.is_empty()) {
        let mut options = vec![form.to_string()];
        if form != low {
            options.push(low);
        }
        return options;
    }
    // Python lost the definition of _ALNUM_WITH_ALPHA_RE in 819d42f and raises
    // NameError here for gpt4; this follows the definition it had.
    let is_plain = low.bytes().all(|b| b.is_ascii_lowercase()) || pattern::alnum_with_alpha(&low);
    if !is_plain {
        return vec![low];
    }
    let upper = low.to_ascii_uppercase();
    let title = format!("{}{}", &upper[..1], &low[1..]);
    let mut options = vec![low, title];
    if raw.len() <= 6 {
        options.push(upper);
    }
    options.dedup(); // 4k has no title case; a single letter has one capital
    options
}

// ------------------------------------------------------------ candidates

/// `items` ordered by `scores`, best first; equals stay in order.
fn best_first(items: Vec<String>, scores: &[f64]) -> Vec<String> {
    let mut scored: Vec<(f64, String)> = scores.iter().copied().zip(items).collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored.into_iter().map(|(_, item)| item).collect()
}

fn score_tree(host: &mut impl MixedHost, texts: &[String]) -> Option<Vec<f64>> {
    let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
    host.score_tree(&texts)
}

/// `_decode_zh_segment`: the best readings of a Chinese span, by the engine's
/// search for pure Chinese.
fn decode_chinese(host: &mut impl MixedHost, raw: &str, maybe_tone1: bool) -> Vec<String> {
    let mut variants = vec![raw.to_string()];
    if maybe_tone1 && !raw.ends_with(' ') {
        variants.push(format!("{raw} "));
    }

    // In the order found, each at its lowest cost.
    let mut pool: Vec<(String, i32)> = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();
    for variant in &variants {
        let Some(symbols) = raw_keys_to_zhuyin(variant) else {
            continue;
        };
        for (word, cost) in host.chinese_costs(&symbols, variant) {
            if cost >= COST_LIMIT || !word.contains(is_cjk) {
                continue;
            }
            if let Some(&i) = index.get(&word) {
                pool[i].1 = pool[i].1.min(cost);
            } else {
                index.insert(word.clone(), pool.len());
                pool.push((word, cost));
            }
        }
    }

    let Some(best) = pool.iter().map(|(_, cost)| *cost).min() else {
        return Vec::new();
    };
    let mut tier: Vec<(i32, f64, String)> = pool
        .into_iter()
        .filter(|(_, cost)| *cost <= best + 1)
        .map(|(word, cost)| (cost, host.word_weight(&word), word))
        .collect();
    tier.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
    let mut words: Vec<String> = tier.into_iter().map(|(_, _, word)| word).collect();
    if words.len() > SPAN_CANDIDATES {
        words.truncate(SPAN_SCORED);
        if let Some(scores) = score_tree(host, &words) {
            words = best_first(words, &scores);
        }
        words.truncate(SPAN_CANDIDATES);
    }
    words
}

/// Whole mixed sentences for `raw_keys`, `[(text, cost)]`, best first; empty
/// when it is not mixed.
///
/// The segments are joined left to right, and the LM scores the text so far
/// after each, so that a Chinese span is judged after the English before it.
pub fn mixed_candidates(host: &mut impl MixedHost, raw_keys: &str) -> Vec<(String, i32)> {
    let Some(segments) = parse_mixed_segments(raw_keys, host) else {
        return Vec::new();
    };
    // Before pure Chinese only where that cannot spell the keys.
    let locked = |s: &Segment| matches!(s, Segment::English { strong_lock, .. } if *strong_lock);
    let cost = if segments.iter().any(locked) { -1 } else { 0 };

    let mut partials = vec![String::new()];
    for segment in segments {
        let options = match segment {
            Segment::English { casings, .. } => casings,
            Segment::Chinese { raw, maybe_tone1 } => decode_chinese(host, &raw, maybe_tone1),
        };
        let mut seen = HashSet::new();
        let mut expanded: Vec<String> = partials
            .iter()
            .flat_map(|left| options.iter().map(move |right| join_pangu(left, right)))
            .filter(|text| seen.insert(text.clone()))
            .collect();
        if expanded.is_empty() {
            return Vec::new();
        }
        if expanded.len() > 1 {
            if let Some(scores) = score_tree(host, &expanded) {
                expanded = best_first(expanded, &scores);
            }
        }
        expanded.truncate(BEAM);
        partials = expanded;
    }
    partials.retain(|text| is_mixed_cjk_latin(text));
    partials.into_iter().map(|text| (text, cost)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    /// An engine that answers as the Python one did when
    /// tools/gen_rust_mixed_fixtures.py asked it. A question Python never had
    /// to ask panics: the port strayed.
    struct Recorded {
        data: Value,
        syllables: HashSet<String>,
        subseqs: HashSet<String>,
        terms: HashMap<String, String>,
        copied: HashMap<String, String>,
        screen: String,
        context: String,
        lm: bool,
    }

    fn string_map(value: &Value) -> HashMap<String, String> {
        serde_json::from_value(value.clone()).unwrap()
    }

    fn string(value: &Value) -> String {
        value.as_str().unwrap().to_string()
    }

    impl Recorded {
        fn new() -> Self {
            let data: Value =
                serde_json::from_str(include_str!("../tests/fixtures/mixed.json")).unwrap();
            let syllables: HashSet<String> =
                serde_json::from_value(data["syllables"].clone()).unwrap();
            let subseqs = crate::zhuyin::build_valid_groups(syllables.iter().map(String::as_str));
            Self {
                data,
                syllables,
                subseqs,
                terms: HashMap::new(),
                copied: HashMap::new(),
                screen: String::new(),
                context: String::new(),
                lm: false,
            }
        }

        fn word_flag(&self, word: &str, flag: u64) -> bool {
            let flags = self.data["words"][word].as_u64();
            flags.unwrap_or_else(|| panic!("asked about {word:?}")) & flag != 0
        }
    }

    impl MixedHost for Recorded {
        fn syllables(&self) -> &HashSet<String> {
            &self.syllables
        }
        fn syllable_subseqs(&self) -> &HashSet<String> {
            &self.subseqs
        }
        fn best_match_quality(&self, groups: &[String]) -> Option<i32> {
            let groups = groups.join(" ");
            let quality = self.data["matches"].get(&groups);
            let quality = quality.unwrap_or_else(|| panic!("matched {groups}"));
            quality.as_i64().map(|q| q as i32)
        }
        fn word_weight(&self, word: &str) -> f64 {
            self.data["weights"][word].as_f64().unwrap()
        }
        fn is_known_english_word(&self, word: &str, is_user_term: &dyn Fn(&str) -> bool) -> bool {
            let stem = word.trim_end_matches(|c: char| c.is_ascii_digit());
            is_user_term(word)
                || self.word_flag(word, 1)
                || (stem.len() >= 3 && stem.len() < word.len() && is_user_term(stem))
        }
        fn in_english_dict(&self, word: &str) -> bool {
            self.word_flag(word, 2)
        }
        fn is_short_tech_token(&self, word: &str) -> bool {
            self.word_flag(word, 4)
        }
        fn is_known_extension(&self, extension: &str) -> bool {
            self.word_flag(extension, 8)
        }
        fn has_tech_word_prefix(&self, prefix: &str) -> bool {
            self.word_flag(prefix, 16)
        }
        fn english_terms(&self) -> &HashMap<String, String> {
            &self.terms
        }
        fn copied_english(&self) -> HashMap<String, String> {
            self.copied.clone()
        }
        fn screen_text(&self) -> Cow<'_, str> {
            Cow::Borrowed(&self.screen)
        }
        fn context(&self) -> &str {
            &self.context
        }
        fn chinese_costs(&mut self, symbols: &[char], raw_keys: &str) -> Vec<(String, i32)> {
            assert_eq!(symbols_to_raw_keys(symbols), raw_keys);
            let costs = self.data["costs"].get(raw_keys);
            let costs = costs.unwrap_or_else(|| panic!("decoded {raw_keys:?}"));
            serde_json::from_value(costs.clone()).unwrap()
        }
        /// fake_lm() of the generator.
        fn score_tree(&mut self, texts: &[&str]) -> Option<Vec<f64>> {
            let score = |text: &&str| {
                let hash = |h: u64, ch| (h * 131 + u64::from(ch as u32)) % 1_000_003;
                -((text.chars().fold(0, hash) % 97) as f64)
            };
            self.lm.then(|| texts.iter().map(score).collect())
        }
    }

    /// Each segment as (whether it is English, its keys).
    fn parse(host: &Recorded, keys: &str) -> Option<Vec<(bool, String)>> {
        let segments = parse_mixed_segments(keys, host)?;
        let pair = |s: &Segment| (s.is_english(), s.raw().to_string());
        Some(segments.iter().map(pair).collect())
    }

    fn assert_segments(host: &Recorded, keys: &str, expected: &[(bool, &str)]) {
        let expected = expected.iter().map(|&(en, raw)| (en, raw.to_string()));
        assert_eq!(parse(host, keys), Some(expected.collect()), "{keys}");
    }

    fn assert_offers(host: &mut Recorded, keys: &str, expected: &[&str]) {
        let found = mixed_candidates(host, keys);
        assert!(
            found
                .iter()
                .any(|(w, _)| expected.iter().all(|e| w.contains(e))),
            "{keys} -> {found:?}"
        );
    }

    #[test]
    fn matches_python() {
        let mut host = Recorded::new();
        let cases = std::mem::take(&mut host.data["cases"]);
        for case in cases.as_array().unwrap() {
            let keys = case["keys"].as_str().unwrap();
            let seen = |pool: &str| &host.data[pool][case["seen"][pool].as_u64().unwrap() as usize];
            let terms = string_map(seen("terms"));
            let copied = string_map(seen("copied"));
            let screen = string(seen("screens"));
            let context = string(seen("contexts"));
            (host.terms, host.copied) = (terms, copied);
            (host.screen, host.context) = (screen, context);

            let segments = parse_mixed_segments(keys, &host).map(|segments| {
                let to_json = |s| match s {
                    Segment::Chinese { raw, maybe_tone1 } => {
                        serde_json::json!(["zh", raw, maybe_tone1])
                    }
                    Segment::English {
                        raw,
                        strong_lock,
                        casings,
                    } => serde_json::json!(["en", raw, strong_lock, casings]),
                };
                segments.into_iter().map(to_json).collect::<Vec<_>>()
            });
            assert_eq!(serde_json::json!(segments), case["segments"], "{case}");

            if let Some(expected) = case.get("candidates") {
                host.lm = case["lm"].as_bool().unwrap();
                let found = mixed_candidates(&mut host, keys);
                assert_eq!(serde_json::json!(found), *expected, "{case}");
            }
        }
    }

    // The cases of tests/test_mixed_code_switching.py.

    #[test]
    fn pangu_spacing_rules() {
        assert_eq!(
            join_pangu(&join_pangu("我用", "GPU"), "訓練"),
            "我用 GPU 訓練"
        );
        assert_eq!(join_pangu("我用 GPU", "。"), "我用 GPU。");
        assert_eq!(join_pangu("這段 code", "，"), "這段 code，");
        assert_eq!(
            join_pangu("把", &join_pangu("git", "branch")),
            "把 git branch"
        );
        assert_eq!(join_pangu("GPU", "記憶體"), "GPU 記憶體");
        assert_eq!(join_pangu("", "GPU"), "GPU");
        assert_eq!(join_pangu("我用 ", "GPU"), "我用 GPU");
    }

    #[test]
    fn mixed_text_and_cjk_runs() {
        assert!(is_mixed_cjk_latin("我用 GPU 訓練"));
        assert!(is_mixed_cjk_latin("買 iPhone 17"));
        assert!(!is_mixed_cjk_latin("今天天氣真好"));
        assert!(!is_mixed_cjk_latin("git status"));
        assert_eq!(cjk_runs("這段 code 有 bug"), ["這段", "有"]);
    }

    #[test]
    fn raw_keys_round_trip() {
        let symbols = raw_keys_to_zhuyin("ji3 ").unwrap();
        assert_eq!(symbols, ['ㄨ', 'ㄛ', 'ˇ', 'ˉ']);
        assert_eq!(symbols_to_raw_keys(&symbols), "ji3 ");
        assert_eq!(symbols_to_raw_keys(&['ㄨ', 'G', '_']), "jG_");
        assert_eq!(raw_keys_to_zhuyin("jG"), None);
    }

    #[test]
    fn toned_and_toneless_space_islands() {
        let host = Recorded::new();
        let toned = [(false, "ji3m/4"), (true, "gpu"), (false, "vmp4xu04")];
        assert_segments(&host, "ji3m/4 gpu vmp4xu04", &toned);
        let toneless = [
            (false, "5k2j0"),
            (true, "code"),
            (false, "u."),
            (true, "bug"),
        ];
        assert_segments(&host, "5k2j0 code u. bug", &toneless);
    }

    #[test]
    fn tone1_single_and_double_space() {
        let host = Recorded::new();
        let single = [(false, "rup wu0"), (true, "gpu"), (false, "cp3a04")];
        assert_segments(&host, "rup wu0 gpu cp3a04", &single);
        let double = [(false, "rup wu0 "), (true, "gpu"), (false, "cp3a04")];
        assert_segments(&host, "rup wu0  gpu cp3a04", &double);
    }

    #[test]
    fn shift_keeps_the_exact_case() {
        let mut host = Recorded::new();
        for (keys, island) in [
            ("ji3m/4 PyTorch vmp4xu04", "PyTorch"),
            ("a93 iPhone 17", "iPhone"),
            ("hk4 HbA1c gj456", "HbA1c"),
            ("f,42l4 macOS", "macOS"),
            ("rup su06 Q3", "Q3"),
            ("a93 M4 Pro", "M4"),
        ] {
            let segments = parse(&host, keys).unwrap();
            assert!(segments.contains(&(true, island.to_string())), "{keys}");
            assert_offers(&mut host, keys, &[island]);
        }
    }

    #[test]
    fn structural_patterns_and_non_zhuyin_symbols() {
        let mut host = Recorded::new();
        assert_offers(&mut host, "5k42j04 snake_case", &["snake_case"]);
        assert_offers(&mut host, "ru42l4 matt@gmail.com", &["matt@gmail.com"]);
        assert_offers(
            &mut host,
            "183 v0.4.0 2k7 llama.cpp",
            &["v0.4.0", "llama.cpp"],
        );
    }

    #[test]
    fn open_vocabulary_words() {
        let host = Recorded::new();
        for (keys, island) in [
            ("m/4 figma c84wj6", "figma"),
            ("j03g;4283 valorant", "valorant"),
            ("fm4t  omakase", "omakase"),
        ] {
            let segments = parse(&host, keys).unwrap();
            assert!(segments.contains(&(true, island.to_string())), "{keys}");
        }
    }

    #[test]
    fn screen_and_clipboard_give_the_casing() {
        let mut host = Recorded::new();
        host.screen = "這個病人的 HbA1c 跟 CT 報告正常".to_string();
        assert_offers(&mut host, "hk4 hba1c ek ct", &["HbA1c", "CT"]);

        let mut host = Recorded::new();
        host.copied = HashMap::from([("typescript".to_string(), "TypeScript".to_string())]);
        assert_offers(&mut host, "m4 typescript d9 z8", &["TypeScript"]);
    }

    #[test]
    fn casing_priority() {
        let form = |form: &str| HashMap::from([("mlx".to_string(), form.to_string())]);
        let mut host = Recorded::new();
        let options =
            |host: &Recorded, raw, locked| casing_options(raw, locked, &KnownForms::collect(host));
        assert_eq!(options(&host, "mlx", false), ["mlx", "Mlx", "MLX"]);
        host.context = "Mlx".to_string();
        assert_eq!(options(&host, "mlx", false), ["Mlx", "mlx"]);
        host.screen = "mLx".to_string();
        assert_eq!(options(&host, "mlx", false), ["mLx", "mlx"]);
        host.copied = form("mlX");
        assert_eq!(options(&host, "mlx", false), ["mlX", "mlx"]);
        host.terms = form("MLX");
        assert_eq!(options(&host, "mlx", false), ["MLX", "mlx"]);
        assert_eq!(options(&host, "mLX", true), ["mLX"]);
        // No UPPER past six letters; technical strings stay lowercase.
        assert_eq!(options(&host, "omakase", false), ["omakase", "Omakase"]);
        assert_eq!(options(&host, "gpt4", false), ["gpt4", "Gpt4", "GPT4"]);
        assert_eq!(options(&host, "llama.cpp", false), ["llama.cpp"]);
    }

    #[test]
    fn pure_chinese_is_never_mixed() {
        let host = Recorded::new();
        for keys in [
            "rup wu0 wu0 f45p cl3",
            "ji3m4vmp4xu04",
            "su1jcjo53j;4 ",
            "rup wu0  ",
        ] {
            assert_eq!(parse(&host, keys), None, "{keys}");
        }
        for zh in ["dksg1uvm2k", "dksgcuvmul"] {
            let expected = [(false, "20g"), (true, "clone"), (false, zh)];
            assert_segments(&host, &format!("20g clone {zh}"), &expected);
        }
    }

    /// The splits behind the regressions of TestMixedWithRealLM, whose ranking
    /// needs the model.
    #[test]
    fn vowel_keys_are_not_technical_compounds() {
        let host = Recorded::new();
        let keys = "1jeji454gljiap2k7 english uru/u.1urulclx";
        let expected = [
            (false, "1jeji454gljiap2k7"),
            (true, "english"),
            (false, "uru/u.1urulclx"),
        ];
        assert_segments(&host, keys, &expected);
        let expected = [(false, "suc9dkuvu.uv5ke"), (true, "bug")];
        assert_segments(&host, "suc9dkuvu.uv5ke bug", &expected);
        let expected = [(false, "su1jcjo53j;4"), (true, "Anthropic")];
        assert_segments(&host, "su1jcjo53j;4 Anthropic", &expected);
    }
}
