//! How likely the keys typed are for a candidate: which of its characters
//! were typed whole, and in which readings.
//!
//! Exact 1-to-1 port of `zhiyin/engine/typing_model.py`.

use std::borrow::Borrow;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

use crate::tuning::{self, Tuning};
use crate::zhuyin;

/// Alignments that `TypingModel` remembers, whatever `Tuning::alignment_memo_limit` allows.
const MEMO_LIMIT: usize = 4_096;
/// The same where memory is short.
const LOW_MEMORY_MEMO_LIMIT: usize = 512;

/// Minimal lexicon interface required by `reading_prior` and `TypingModel`.
pub trait TypingLexicon {
    /// Monotonic version bumped whenever word/phrase readings change.
    fn readings_version(&self) -> u64;

    /// All normalized (toned) readings of `word` (empty slice if absent).
    /// Each reading has one normalized syllable per character of `word`.
    fn readings_of_word(&self, word: &str) -> &[Vec<String>];

    /// All single-character lexicon entries as `(char, list of toned syllables)`.
    fn single_char_readings(&self) -> Vec<(char, Vec<String>)>;

    /// Total corpus count of multi-character words in which `ch` is read as `syl`.
    fn reading_use_for(&self, ch: char, syl: &str) -> f64;

    /// Total corpus count of multi-character words containing `ch` across all readings.
    fn reading_use_total(&self, ch: char) -> f64;

    /// Segment `text` into lexicon pieces (itself if a lexicon word, a learned
    /// phrase's pieces, else the likeliest segmentation).
    fn cut(&self, text: &str) -> Vec<String>;
}

/// Remove all Zhuyin tone marks (`ˊ`, `ˇ`, `ˋ`, `˙`, `ˉ`), matching `char_ngram.toneless`.
#[inline]
pub fn toneless(syl: &str) -> String {
    syl.chars().filter(|&c| !zhuyin::is_tone(c)).collect()
}

#[inline]
fn standalone_readings_for(ch: char) -> Option<&'static [&'static str]> {
    let mut buf = [0u8; 4];
    let s = ch.encode_utf8(&mut buf);
    for &(entry_ch, readings) in tuning::STANDALONE_READINGS {
        if entry_ch == s {
            return Some(readings);
        }
    }
    None
}

/// `{character: {syllable: log prior}}`, read-only, in flat arrays: a map for each of
/// the lexicon's 20,000 characters would take 20 times the memory.
#[derive(Debug, Clone, Default)]
pub struct ReadingPrior {
    /// Each syllable once, and each log prior: few differ, as most characters are
    /// read one way. `entries` have their places here.
    syllables: Vec<Box<str>>,
    priors: Vec<f64>,
    /// Sorted: a character, and where its readings start in `entries`. They end
    /// where the next one's start.
    chars: Vec<(char, u32)>,
    /// (syllable, log prior), a character's in the order of the syllables' text.
    entries: Vec<(u16, u16)>,
}

impl ReadingPrior {
    fn readings(&self, ch: char) -> Option<PriorReadings<'_>> {
        let place = self.chars.binary_search_by_key(&ch, |&(c, _)| c).ok()?;
        let start = self.chars[place].1 as usize;
        let next = self.chars.get(place + 1);
        let end = next.map_or(self.entries.len(), |&(_, start)| start as usize);
        Some(PriorReadings {
            prior: self,
            entries: &self.entries[start..end],
        })
    }

    /// The log prior of `ch` read as `syl`.
    pub fn get(&self, ch: char, syl: &str) -> Option<f64> {
        self.iter_char(ch)
            .find_map(|(syllable, prior)| (syllable == syl).then_some(prior))
    }

    /// The readings of `ch` with their log priors, sorted by syllable.
    pub fn iter_char(&self, ch: char) -> impl Iterator<Item = (&str, f64)> {
        self.readings(ch).into_iter().flat_map(PriorReadings::iter)
    }

    pub fn has_char(&self, ch: char) -> bool {
        self.readings(ch).is_some()
    }
}

/// One character's readings in a [`ReadingPrior`].
#[derive(Debug, Clone, Copy)]
pub struct PriorReadings<'a> {
    prior: &'a ReadingPrior,
    entries: &'a [(u16, u16)],
}

impl<'a> PriorReadings<'a> {
    fn iter(self) -> impl Iterator<Item = (&'a str, f64)> {
        let ReadingPrior {
            syllables, priors, ..
        } = self.prior;
        self.entries.iter().map(|&(syllable, prior)| {
            let syllable = &*syllables[usize::from(syllable)];
            (syllable, priors[usize::from(prior)])
        })
    }
}

/// Puts a [`ReadingPrior`] together, a character at a time.
#[derive(Default)]
struct PriorBuilder {
    prior: ReadingPrior,
    /// Places in `ReadingPrior::syllables`, and in `priors` by their bits.
    syllables: HashMap<Box<str>, u16>,
    priors: HashMap<u64, u16>,
}

/// The next place in `items`, as `ReadingPrior::entries` have it.
fn next_place<T>(items: &[T]) -> u16 {
    u16::try_from(items.len()).expect("a lexicon has under 65,536 syllables and priors")
}

impl PriorBuilder {
    /// Characters come sorted, and each syllable of one only once.
    fn add(&mut self, ch: char, mut readings: Vec<(String, f64)>) {
        readings.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
        let prior = &mut self.prior;
        prior.chars.push((ch, prior.entries.len() as u32));
        for (syllable, logp) in readings {
            let syllable_place = *self
                .syllables
                .entry(syllable.into_boxed_str())
                .or_insert_with_key(|syllable| {
                    let place = next_place(&prior.syllables);
                    prior.syllables.push(syllable.clone());
                    place
                });
            let logp_place = *self.priors.entry(logp.to_bits()).or_insert_with(|| {
                let place = next_place(&prior.priors);
                prior.priors.push(logp);
                place
            });
            prior.entries.push((syllable_place, logp_place));
        }
    }

    fn build(self) -> ReadingPrior {
        let mut prior = self.prior;
        prior.syllables.shrink_to_fit();
        prior.priors.shrink_to_fit();
        prior.chars.shrink_to_fit();
        prior.entries.shrink_to_fit();
        prior
    }
}

/// The log share of each of a character's readings among its uses in the lexicon's
/// words, matching `typing_model.reading_prior`.
///
/// Syllables without their tones (`toned == false`), or with them (`toned == true`),
/// so that input with tones penalizes archaic tone-only readings.
pub fn reading_prior(lex: &dyn TypingLexicon, toned: bool, tuning: &Tuning) -> ReadingPrior {
    reading_prior_of(lex, &lex.single_char_readings(), toned, tuning)
}

/// [`reading_prior`] with the lexicon's `single_char_readings` already at hand.
pub(crate) fn reading_prior_of(
    lex: &dyn TypingLexicon,
    readings: &[(char, Vec<String>)],
    toned: bool,
    tuning: &Tuning,
) -> ReadingPrior {
    let mut sorted: Vec<&(char, Vec<String>)> = readings.iter().collect();
    sorted.sort_unstable_by_key(|(ch, _)| *ch);
    let mut prior = PriorBuilder::default();
    let other_log = tuning.standalone_other_share.ln();

    for &(ch, ref rs) in sorted {
        // In the order of the readings, as Python's dict: it decides how the sum rounds.
        let mut shares: Vec<(String, f64)> = Vec::with_capacity(rs.len());
        for syl in rs {
            let shown = if toned { syl.clone() } else { toneless(syl) };
            let u = lex.reading_use_for(ch, syl);
            match shares.iter_mut().find(|(syllable, _)| *syllable == shown) {
                Some((_, share)) => *share += u,
                None => shares.push((shown, u)),
            }
        }
        let total: f64 = shares.iter().map(|(_, share)| share).sum();

        if let Some(standalone) = standalone_readings_for(ch) {
            let mut alone: HashSet<String> = standalone
                .iter()
                .map(|&syl| {
                    if toned {
                        syl.to_string()
                    } else {
                        toneless(syl)
                    }
                })
                .collect();
            if toned {
                // The first tone stands in for a neutral one; 得 is ㄉㄜˊ and 哪 is ㄋㄟˇ too.
                let neutral_as_tone1: Vec<String> = alone
                    .iter()
                    .filter_map(|syl| {
                        syl.strip_suffix('˙')
                            .map(|base| format!("{base}{}", zhuyin::TONE1))
                    })
                    .collect();
                alone.extend(neutral_as_tone1);
                if ch == '得' {
                    alone.insert("ㄉㄜˊ".to_string());
                } else if ch == '哪' {
                    alone.insert("ㄋㄟˇ".to_string());
                }
            }
            let entry = shares
                .into_iter()
                .map(|(syl, _)| {
                    let v = if alone.contains(&syl) { 0.0 } else { other_log };
                    (syl, v)
                })
                .collect();
            prior.add(ch, entry);
        } else if total <= 0.0 {
            let entry = shares.into_iter().map(|(syl, _)| (syl, 0.0)).collect();
            prior.add(ch, entry);
        } else {
            let smoothing = tuning.reading_prior_smoothing * total;
            let norm = total * (1.0 + tuning.reading_prior_smoothing * (shares.len() as f64));
            let entry = shares
                .into_iter()
                .map(|(syl, n)| {
                    let lp = ((n + smoothing) / norm)
                        .ln()
                        .max(tuning.reading_prior_floor);
                    (syl, lp)
                })
                .collect();
            prior.add(ch, entry);
        }
    }

    prior.build()
}

/// How typed keys split into a candidate's characters, matching `typing_model.Alignment`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Alignment {
    /// Log of the abbreviated typing model's product over the characters.
    pub logp: f64,
    /// Number of multi-symbol characters typed whole.
    pub whole: usize,
    /// Number of characters typed by their first symbol only.
    pub first_only: usize,
    /// Number of characters typed by some (strict subsequence, len >= 2) of their symbols.
    pub part: usize,
    /// Sum of the log reading priors of the readings typed.
    pub prior: f64,
    /// Whether the last character aligned so far was typed by its first symbol only.
    pub last_first_only: bool,
}

impl Alignment {
    /// `log P(keys | the readings typed)` under the typing model, plus
    /// `READING_PRIOR_WEIGHT * self.prior`.
    pub fn logp_of_keys(&self, tuning: &Tuning) -> f64 {
        let all_whole = self.first_only == 0 && self.part == 0;
        let but_last = self.first_only == 1 && self.part == 0 && self.last_first_only;
        let w_mf = tuning.typed_mostly_full;
        let w_ab = (1.0 - tuning.typed_in_full - tuning.typed_but_last - w_mf).max(1e-6);
        let mut p = if all_whole { tuning.typed_in_full } else { 0.0 }
            + if but_last { tuning.typed_but_last } else { 0.0 }
            + w_ab * self.logp.exp();
        if w_mf > 0.0 {
            p += w_mf
                * tuning.mostly_full_whole.powi(self.whole as i32)
                * tuning.mostly_full_first.powi(self.first_only as i32)
                * tuning.mostly_full_part.powi(self.part as i32);
        }
        p.ln() + tuning.reading_prior_weight * self.prior
    }
}

/// Syllable-to-prior lookup table for one character slot in `align()`.
#[derive(Debug, Clone)]
pub enum ReadingTable<'a> {
    /// A character's readings in a `ReadingPrior`.
    Prior(PriorReadings<'a>),
    /// A single fixed syllable with its log prior (of `pieces_readings`).
    Single(String, f64),
}

impl<'a> ReadingTable<'a> {
    #[inline]
    pub fn is_empty(&self) -> bool {
        match self {
            ReadingTable::Prior(readings) => readings.entries.is_empty(),
            ReadingTable::Single(s, _) => s.is_empty(),
        }
    }

    fn push_matching<'b>(&'b self, first: char, out: &mut Vec<(&'b str, usize, f64)>) {
        match self {
            ReadingTable::Prior(readings) => {
                for (syl, prior) in readings.iter() {
                    if syl.starts_with(first) {
                        out.push((syl, syl.chars().count(), prior));
                    }
                }
            }
            ReadingTable::Single(syl, prior) => {
                if syl.chars().next() == Some(first) {
                    out.push((syl.as_str(), syl.chars().count(), *prior));
                }
            }
        }
    }
}

/// Plain (toneless) and toned reading tables for a single character position in `align()`.
#[derive(Debug, Clone)]
pub struct CharReadings<'a> {
    pub plain: Option<ReadingTable<'a>>,
    pub toned: Option<ReadingTable<'a>>,
}

impl<'a> CharReadings<'a> {
    #[inline]
    fn from_priors(plain: Option<PriorReadings<'a>>, toned: Option<PriorReadings<'a>>) -> Self {
        Self {
            plain: plain.map(ReadingTable::Prior),
            toned: toned.map(ReadingTable::Prior),
        }
    }

    #[inline]
    pub fn fixed_plain(plain_syl: impl Into<String>) -> Self {
        Self {
            plain: Some(ReadingTable::Single(plain_syl.into(), 0.0)),
            toned: None,
        }
    }

    #[inline]
    pub fn fixed_toned(plain_syl: impl Into<String>, toned_syl: impl Into<String>) -> Self {
        Self {
            plain: Some(ReadingTable::Single(plain_syl.into(), 0.0)),
            toned: Some(ReadingTable::Single(toned_syl.into(), 0.0)),
        }
    }

    #[inline]
    fn has_any(&self) -> bool {
        self.plain.as_ref().is_some_and(|t| !t.is_empty())
            || self.toned.as_ref().is_some_and(|t| !t.is_empty())
    }
}

/// The likeliest `Alignment` of the keys `typed` with a text's characters, or
/// `None` if no split of the keys spells them.
///
/// Exact port of `typing_model.align`:
/// - Keys ending in a tone mark match `toned`; others match `plain`.
/// - Each character is typed whole (0.0 for 1-symbol syllables, `CHAR_WHOLE` for 2+),
///   first symbol only (`1 - CHAR_WHOLE - CHAR_PART`), or subsequence (`CHAR_PART`).
/// - Likeliest by `logp + ALIGNMENT_PRIOR_WEIGHT * prior`; ties keep the first found.
/// - A tone mark terminates the syllable (`break`).
pub fn align(characters: &[CharReadings<'_>], typed: &str, tuning: &Tuning) -> Option<Alignment> {
    let log_first = (1.0 - tuning.char_whole - tuning.char_part).ln();
    let log_whole = tuning.char_whole.ln();
    let log_part = tuning.char_part.ln();
    let prior_weight = tuning.alignment_prior_weight;

    let mut typed_chars: Vec<char> = Vec::new();
    let mut byte_offsets: Vec<usize> = Vec::new();
    for (byte_idx, ch) in typed.char_indices() {
        typed_chars.push(ch);
        byte_offsets.push(byte_idx);
    }
    byte_offsets.push(typed.len());
    let n = typed_chars.len();

    let mut best: Vec<Option<(f64, Alignment)>> = vec![None; n + 1];
    best[0] = Some((
        0.0,
        Alignment {
            logp: 0.0,
            whole: 0,
            first_only: 0,
            part: 0,
            prior: 0.0,
            last_first_only: false,
        },
    ));

    let mut plain_here: Vec<(&str, usize, f64)> = Vec::new();
    let mut toned_here: Vec<(&str, usize, f64)> = Vec::new();

    for ch_readings in characters {
        if !ch_readings.has_any() {
            return None;
        }
        let mut reached: Vec<Option<(f64, Alignment)>> = vec![None; n + 1];
        let mut any_reached = false;

        for start in 0..n {
            let Some((_, so_far)) = best[start] else {
                continue;
            };
            let first = typed_chars[start];
            plain_here.clear();
            toned_here.clear();
            if let Some(ref plain) = ch_readings.plain {
                plain.push_matching(first, &mut plain_here);
            }
            if let Some(ref toned) = ch_readings.toned {
                toned.push_matching(first, &mut toned_here);
            }
            let longest = plain_here
                .iter()
                .chain(toned_here.iter())
                .map(|&(_, len, _)| len)
                .max()
                .unwrap_or(0);
            let max_end = (start + longest).min(n);

            for end in (start + 1)..=max_end {
                let keys = &typed[byte_offsets[start]..byte_offsets[end]];
                let tone = zhuyin::is_tone(typed_chars[end - 1]);
                let candidates = if tone { &toned_here } else { &plain_here };

                for &(syl, syl_len, syl_prior) in candidates {
                    let mut whole = false;
                    let mut first_only = false;
                    let mut part = false;
                    let log_typed = if keys == syl {
                        // A lone symbol leaves no choice of how much to type.
                        if syl_len > 1 {
                            whole = true;
                            log_whole
                        } else {
                            0.0
                        }
                    } else if end == start + 1 {
                        first_only = true;
                        log_first
                    } else if zhuyin::is_subsequence(keys, syl) {
                        part = true;
                        log_part
                    } else {
                        continue;
                    };

                    let logp = so_far.logp + log_typed;
                    let prior = so_far.prior + syl_prior;
                    let merit = logp + prior_weight * prior;

                    let should_update = match reached[end] {
                        None => true,
                        Some((old_merit, _)) => merit > old_merit,
                    };
                    if should_update {
                        reached[end] = Some((
                            merit,
                            Alignment {
                                logp,
                                whole: so_far.whole + usize::from(whole),
                                first_only: so_far.first_only + usize::from(first_only),
                                part: so_far.part + usize::from(part),
                                prior,
                                last_first_only: first_only,
                            },
                        ));
                        any_reached = true;
                    }
                }
                if tone {
                    break; // a tone ends the syllable
                }
            }
        }

        best = reached;
        if !any_reached {
            return None;
        }
    }

    best[n].map(|(_, al)| al)
}

// Zero-allocation lookup key for `HashMap<MemoKey, Option<Alignment>>`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct MemoKey {
    word: String,
    typed: String,
}

trait MemoKeyRef {
    fn key_parts(&self) -> (&str, &str);
}

impl MemoKeyRef for MemoKey {
    #[inline]
    fn key_parts(&self) -> (&str, &str) {
        (&self.word, &self.typed)
    }
}

impl MemoKeyRef for (&str, &str) {
    #[inline]
    fn key_parts(&self) -> (&str, &str) {
        (self.0, self.1)
    }
}

impl Hash for MemoKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key_parts().hash(state);
    }
}

impl<'a> Borrow<dyn MemoKeyRef + 'a> for MemoKey {
    #[inline]
    fn borrow(&self) -> &(dyn MemoKeyRef + 'a) {
        self
    }
}

impl PartialEq for dyn MemoKeyRef + '_ {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.key_parts() == other.key_parts()
    }
}

impl Eq for dyn MemoKeyRef + '_ {}

impl Hash for dyn MemoKeyRef + '_ {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key_parts().hash(state);
    }
}

/// Scores keys against candidates, by the lexicon's readings.
///
/// Exact port of `zhiyin/engine/typing_model.py::TypingModel`.
pub struct TypingModel {
    prior: ReadingPrior,
    toned_prior: ReadingPrior,
    alignments: HashMap<MemoKey, Option<Alignment>>,
    memo_limit: usize,
    version: u64,
}

impl TypingModel {
    /// Construct from the `reading_prior` without tones and with them.
    pub fn new(lex: &dyn TypingLexicon, prior: ReadingPrior, toned_prior: ReadingPrior) -> Self {
        Self {
            prior,
            toned_prior,
            alignments: HashMap::new(),
            memo_limit: MEMO_LIMIT,
            version: lex.readings_version(),
        }
    }

    /// Remember fewer alignments, if `low_memory`.
    pub fn with_low_memory(mut self, low_memory: bool) -> Self {
        self.memo_limit = if low_memory {
            LOW_MEMORY_MEMO_LIMIT
        } else {
            MEMO_LIMIT
        };
        self
    }

    /// Convenience constructor that makes both `reading_prior`s from `lex`.
    pub fn from_lexicon(lex: &dyn TypingLexicon, tuning: &Tuning) -> Self {
        let readings = lex.single_char_readings();
        let prior = reading_prior_of(lex, &readings, false, tuning);
        let toned_prior = reading_prior_of(lex, &readings, true, tuning);
        Self::new(lex, prior, toned_prior)
    }

    pub fn prior(&self) -> &ReadingPrior {
        &self.prior
    }

    pub fn toned_prior(&self) -> &ReadingPrior {
        &self.toned_prior
    }

    /// Forget the alignments, and give back their memory.
    pub fn trim(&mut self) {
        self.alignments = HashMap::new();
    }

    pub fn cached_alignments_len(&self) -> usize {
        self.alignments.len()
    }

    pub fn readings_version(&self) -> u64 {
        self.version
    }

    /// `log P(toneless keys typed | word)`, plus the reading prior of the readings they spell.
    pub fn logp(
        &mut self,
        lex: &dyn TypingLexicon,
        word: &str,
        typed: &str,
        tuning: &Tuning,
    ) -> f64 {
        match self.alignment(lex, word, typed, tuning) {
            Some(alignment) => alignment.logp_of_keys(tuning),
            None => {
                // Neither the word's readings nor its characters' spell the keys:
                // as if every character was typed by its first symbol.
                let product = 1.0 - tuning.typed_in_full - tuning.typed_but_last;
                let char_first = 1.0 - tuning.char_whole - tuning.char_part;
                (product * char_first.powi(word.chars().count() as i32)).ln()
            }
        }
    }

    /// `READING_PRIOR_WEIGHT * alignment.prior`; `0.0` when no reading spells them.
    ///
    /// Under `EXACT_SYLLABLE_PRIOR`, also penalizes partial/first-only abbreviations
    /// when mixed partial-tone keys match exact syllables.
    pub fn prior_logp(
        &mut self,
        lex: &dyn TypingLexicon,
        word: &str,
        typed: &str,
        tuning: &Tuning,
    ) -> f64 {
        let Some(alignment) = self.alignment(lex, word, typed, tuning) else {
            return 0.0;
        };
        let mut sc = tuning.reading_prior_weight * alignment.prior;
        if tuning.exact_syllable_prior {
            if alignment.part > 0 {
                sc -= tuning.mixed_tone_part_penalty * (alignment.part as f64);
            }
            if alignment.first_only > 0 {
                sc -= tuning.mixed_tone_first_penalty * (alignment.first_only as f64);
            }
        }
        sc
    }

    /// The `Alignment` of `typed` that `P(keys | word)` takes, or `None` if none spells them.
    ///
    /// Memoized up to `Tuning::alignment_memo_limit` or the model's own limit, the smaller, and
    /// invalidated whenever `lex.readings_version()` changes.
    pub fn alignment(
        &mut self,
        lex: &dyn TypingLexicon,
        word: &str,
        typed: &str,
        tuning: &Tuning,
    ) -> Option<Alignment> {
        let cur_ver = lex.readings_version();
        let limit = tuning.alignment_memo_limit.min(self.memo_limit);
        if self.version != cur_ver || self.alignments.len() > limit {
            self.alignments.clear();
            self.version = cur_ver;
        }
        let lookup: &dyn MemoKeyRef = &(word, typed);
        if let Some(&cached) = self.alignments.get(lookup) {
            return cached;
        }

        let toned = typed.chars().any(zhuyin::is_tone);
        let mut best: Option<Alignment> = None;
        let mut best_score = f64::NEG_INFINITY;
        for characters in self.pieces_readings(lex, word, toned, tuning) {
            if let Some(al) = align(&characters, typed, tuning) {
                let sc = al.logp_of_keys(tuning);
                if best.is_none() || sc > best_score {
                    best = Some(al);
                    best_score = sc;
                }
            }
        }
        if best.is_none() {
            let char_readings: Vec<CharReadings<'_>> = word
                .chars()
                .map(|ch| self.any_reading(ch, toned))
                .collect();
            best = align(&char_readings, typed, tuning);
        }

        self.alignments.insert(
            MemoKey {
                word: word.to_string(),
                typed: typed.to_string(),
            },
            best,
        );
        best
    }

    /// Whether the toneless keys `typed` can be `text` typed in readings of its own
    /// (`pieces_readings`). Always `true` for a text cut into single characters only.
    pub fn can_spell(
        &self,
        lex: &dyn TypingLexicon,
        text: &str,
        typed: &str,
        tuning: &Tuning,
    ) -> bool {
        let combos = self.pieces_readings(lex, text, false, tuning);
        combos.is_empty()
            || combos
                .iter()
                .any(|characters| align(characters, typed, tuning).is_some())
    }

    #[inline]
    fn any_reading(&self, ch: char, toned: bool) -> CharReadings<'_> {
        let toned_prior = toned.then_some(&self.toned_prior);
        CharReadings::from_priors(
            self.prior.readings(ch),
            toned_prior.and_then(|prior| prior.readings(ch)),
        )
    }

    /// `align()`'s characters for `text`, once per combination of the readings of
    /// its pieces of 2+ characters (`lex.cut`; up to `PHRASE_READINGS` combinations).
    ///
    /// Exact port of `TypingModel._pieces_readings`.
    pub fn pieces_readings(
        &self,
        lex: &dyn TypingLexicon,
        text: &str,
        toned: bool,
        tuning: &Tuning,
    ) -> Vec<Vec<CharReadings<'_>>> {
        if text.chars().count() < 2 {
            return Vec::new();
        }
        let pieces = lex.cut(text);
        let mut options: Vec<Vec<Vec<String>>> = Vec::new();
        for piece in &pieces {
            if piece.chars().count() > 1 {
                let raw_readings = lex.readings_of_word(piece);
                let mut seen: HashSet<Vec<String>> = HashSet::with_capacity(raw_readings.len());
                let mut unique: Vec<Vec<String>> = Vec::with_capacity(raw_readings.len());
                for r in raw_readings {
                    let mapped: Vec<String> = if toned {
                        r.clone()
                    } else {
                        r.iter().map(|s| toneless(s)).collect()
                    };
                    if seen.insert(mapped.clone()) {
                        unique.push(mapped);
                    }
                }
                if unique.is_empty() {
                    return Vec::new();
                }
                options.push(unique);
            }
        }
        if options.is_empty() || tuning.phrase_readings == 0 {
            return Vec::new();
        }

        let mut result: Vec<Vec<CharReadings<'_>>> = Vec::new();
        let mut indices = vec![0usize; options.len()];
        let text_len = text.chars().count();

        while result.len() < tuning.phrase_readings {
            let mut opt_idx = 0usize;
            let mut characters: Vec<CharReadings<'_>> = Vec::with_capacity(text_len);
            for piece in &pieces {
                let mut piece_chars = piece.chars();
                let Some(first_ch) = piece_chars.next() else {
                    continue;
                };
                if piece_chars.next().is_none() {
                    characters.push(self.any_reading(first_ch, toned));
                } else {
                    let reading = &options[opt_idx][indices[opt_idx]];
                    opt_idx += 1;
                    if toned {
                        for syl in reading {
                            characters.push(CharReadings::fixed_toned(toneless(syl), syl.clone()));
                        }
                    } else {
                        for syl in reading {
                            characters.push(CharReadings::fixed_plain(syl.clone()));
                        }
                    }
                }
            }
            result.push(characters);

            // Advance Cartesian odometer from the rightmost dimension (matches itertools.product).
            let mut pos = options.len();
            let mut advanced = false;
            while pos > 0 {
                pos -= 1;
                indices[pos] += 1;
                if indices[pos] < options[pos].len() {
                    advanced = true;
                    break;
                }
                indices[pos] = 0;
            }
            if !advanced {
                break;
            }
        }

        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic mock lexicon for unit tests.
    struct MockLexicon {
        version: u64,
        readings: HashMap<String, Vec<Vec<String>>>,
        reading_use: HashMap<char, HashMap<String, f64>>,
        cuts: HashMap<String, Vec<String>>,
    }

    impl MockLexicon {
        fn new() -> Self {
            Self {
                version: 0,
                readings: HashMap::new(),
                reading_use: HashMap::new(),
                cuts: HashMap::new(),
            }
        }

        fn add_char(&mut self, ch: char, syls: &[&str]) {
            let key = ch.to_string();
            let entry = self.readings.entry(key).or_default();
            for &s in syls {
                let r = vec![s.to_string()];
                if !entry.contains(&r) {
                    entry.push(r);
                }
            }
        }

        fn add_word(&mut self, word: &str, readings: &[&[&str]]) {
            let entry = self.readings.entry(word.to_string()).or_default();
            for &r in readings {
                let vec: Vec<String> = r.iter().map(|&s| s.to_string()).collect();
                if !entry.contains(&vec) {
                    entry.push(vec);
                }
            }
        }

        fn set_use(&mut self, ch: char, syl: &str, count: f64) {
            self.reading_use
                .entry(ch)
                .or_default()
                .insert(syl.to_string(), count);
        }

        fn set_cut(&mut self, text: &str, pieces: &[&str]) {
            self.cuts.insert(
                text.to_string(),
                pieces.iter().map(|&s| s.to_string()).collect(),
            );
        }
    }

    impl TypingLexicon for MockLexicon {
        fn readings_version(&self) -> u64 {
            self.version
        }

        fn readings_of_word(&self, word: &str) -> &[Vec<String>] {
            self.readings.get(word).map_or(&[], Vec::as_slice)
        }

        fn single_char_readings(&self) -> Vec<(char, Vec<String>)> {
            let mut out = Vec::new();
            for (word, rs) in &self.readings {
                let mut chars = word.chars();
                if let (Some(ch), None) = (chars.next(), chars.next()) {
                    let syls: Vec<String> = rs
                        .iter()
                        .filter_map(|r| r.first().cloned())
                        .collect();
                    out.push((ch, syls));
                }
            }
            out
        }

        fn reading_use_for(&self, ch: char, syl: &str) -> f64 {
            self.reading_use
                .get(&ch)
                .and_then(|m| m.get(syl))
                .copied()
                .unwrap_or(0.0)
        }

        fn reading_use_total(&self, ch: char) -> f64 {
            self.reading_use
                .get(&ch)
                .map(|m| m.values().copied().sum())
                .unwrap_or(0.0)
        }

        fn cut(&self, text: &str) -> Vec<String> {
            if let Some(pieces) = self.cuts.get(text) {
                return pieces.clone();
            }
            if self.readings.contains_key(text) {
                return vec![text.to_string()];
            }
            text.chars().map(|c| c.to_string()).collect()
        }
    }

    /// The prior of a made-up character 字 with this one reading.
    fn only_reading(syllable: &str) -> ReadingPrior {
        let mut prior = PriorBuilder::default();
        prior.add('字', vec![(syllable.to_string(), 0.0)]);
        prior.build()
    }

    fn assert_close(a: f64, b: f64, tol: f64) {
        assert!(
            (a - b).abs() <= tol,
            "expected {a} to be within {tol} of {b} (diff = {})",
            (a - b).abs()
        );
    }

    #[test]
    fn test_reading_prior_standalone_and_special_cases() {
        let mut lex = MockLexicon::new();
        // 的: neutral tone -> TONE1 when toned=true
        lex.add_char('的', &["ㄉㄜ˙", "ㄉㄜˉ", "ㄉㄧˋ", "ㄉㄧˊ"]);
        lex.set_use('的', "ㄉㄧˋ", 5000.0);
        lex.set_use('的', "ㄉㄜ˙", 10.0);

        // 得: neutral tone + TONE1 + special ㄉㄜˊ when toned=true
        lex.add_char('得', &["ㄉㄜ˙", "ㄉㄜˉ", "ㄉㄜˊ", "ㄉㄟˇ"]);
        lex.set_use('得', "ㄉㄜˊ", 1000.0);
        lex.set_use('得', "ㄉㄟˇ", 500.0);

        // 哪: ㄋㄚˇ + special ㄋㄟˇ when toned=true
        lex.add_char('哪', &["ㄋㄚˇ", "ㄋㄟˇ", "ㄋㄚ˙", "ㄋㄜˊ"]);
        lex.set_use('哪', "ㄋㄚˇ", 1000.0);

        // 和: two standalone readings ㄏㄜˊ and ㄏㄢˋ
        lex.add_char('和', &["ㄏㄜˊ", "ㄏㄢˋ", "ㄏㄨㄛˋ", "ㄏㄜˋ"]);
        lex.set_use('和', "ㄏㄜˊ", 5000.0);
        lex.set_use('和', "ㄏㄢˋ", 5.0);

        let tuning = Tuning::default();
        let other = tuning.standalone_other_share.ln();

        // Toneless prior
        let plain = reading_prior(&lex, false, &tuning);
        assert_close(plain.get('的', "ㄉㄜ").unwrap(), 0.0, 1e-12);
        assert_close(plain.get('的', "ㄉㄧ").unwrap(), other, 1e-12);
        assert_close(plain.get('得', "ㄉㄜ").unwrap(), 0.0, 1e-12);
        assert_close(plain.get('得', "ㄉㄟ").unwrap(), other, 1e-12);
        assert_close(plain.get('哪', "ㄋㄚ").unwrap(), 0.0, 1e-12);
        assert_close(plain.get('哪', "ㄋㄟ").unwrap(), other, 1e-12);
        assert_close(plain.get('和', "ㄏㄜ").unwrap(), 0.0, 1e-12);
        assert_close(plain.get('和', "ㄏㄢ").unwrap(), 0.0, 1e-12);
        assert_close(plain.get('和', "ㄏㄨㄛ").unwrap(), other, 1e-12);

        // Toned prior
        let toned = reading_prior(&lex, true, &tuning);
        assert_close(toned.get('的', "ㄉㄜ˙").unwrap(), 0.0, 1e-12);
        assert_close(toned.get('的', "ㄉㄜˉ").unwrap(), 0.0, 1e-12); // neutral -> TONE1
        assert_close(toned.get('的', "ㄉㄧˋ").unwrap(), other, 1e-12);
        assert_close(toned.get('的', "ㄉㄧˊ").unwrap(), other, 1e-12);

        assert_close(toned.get('得', "ㄉㄜ˙").unwrap(), 0.0, 1e-12);
        assert_close(toned.get('得', "ㄉㄜˉ").unwrap(), 0.0, 1e-12);
        assert_close(toned.get('得', "ㄉㄜˊ").unwrap(), 0.0, 1e-12); // special 得 -> ㄉㄜˊ
        assert_close(toned.get('得', "ㄉㄟˇ").unwrap(), other, 1e-12);

        assert_close(toned.get('哪', "ㄋㄚˇ").unwrap(), 0.0, 1e-12);
        assert_close(toned.get('哪', "ㄋㄟˇ").unwrap(), 0.0, 1e-12); // special 哪 -> ㄋㄟˇ
        assert_close(toned.get('哪', "ㄋㄚ˙").unwrap(), other, 1e-12);
        assert_close(toned.get('哪', "ㄋㄜˊ").unwrap(), other, 1e-12);

        assert_close(toned.get('和', "ㄏㄜˊ").unwrap(), 0.0, 1e-12);
        assert_close(toned.get('和', "ㄏㄢˋ").unwrap(), 0.0, 1e-12);
        assert_close(toned.get('和', "ㄏㄨㄛˋ").unwrap(), other, 1e-12);
        assert_close(toned.get('和', "ㄏㄜˋ").unwrap(), other, 1e-12);
    }

    #[test]
    fn test_reading_prior_lookups() {
        let mut lex = MockLexicon::new();
        // Neither the characters nor the readings in order.
        lex.add_char('行', &["ㄒㄧㄥˊ", "ㄏㄤˊ"]);
        lex.add_char('一', &["ㄧˉ"]);
        lex.add_char('航', &["ㄏㄤˊ"]);
        lex.set_use('行', "ㄒㄧㄥˊ", 900.0);
        lex.set_use('行', "ㄏㄤˊ", 100.0);
        let tuning = Tuning::default();
        let toned = reading_prior(&lex, true, &tuning);

        let of_hang: Vec<&str> = toned.iter_char('行').map(|(syl, _)| syl).collect();
        assert_eq!(of_hang, ["ㄏㄤˊ", "ㄒㄧㄥˊ"]);
        assert!(toned.get('行', "ㄒㄧㄥˊ") > toned.get('行', "ㄏㄤˊ"));
        // The first, and the last, which no other ends.
        for (ch, syllable) in [('一', "ㄧˉ"), ('航', "ㄏㄤˊ")] {
            assert_eq!(toned.iter_char(ch).collect::<Vec<_>>(), [(syllable, 0.0)]);
        }
        assert!(toned.has_char('行') && !toned.has_char('銀'));
        assert_eq!((toned.get('一', "ㄏㄤˊ"), toned.get('銀', "ㄧㄣˊ")), (None, None));
        assert_eq!(toned.iter_char('銀').count(), 0);
        // Each syllable is kept once.
        assert_eq!(toned.syllables.len(), 3);
    }

    #[test]
    fn test_low_memory_remembers_fewer_alignments() {
        let mut lex = MockLexicon::new();
        lex.add_char('行', &["ㄒㄧㄥˊ"]);
        let mut tuning = Tuning::default();
        let most_kept = |low_memory: bool, tuning: &Tuning| {
            let mut model = TypingModel::from_lexicon(&lex, tuning).with_low_memory(low_memory);
            let kept = (0..3 * MEMO_LIMIT).map(|n| {
                model.alignment(&lex, "行", &n.to_string(), tuning);
                model.cached_alignments_len()
            });
            kept.max().unwrap()
        };
        assert_eq!(most_kept(false, &tuning), MEMO_LIMIT + 1);
        assert_eq!(most_kept(true, &tuning), LOW_MEMORY_MEMO_LIMIT + 1);
        tuning.alignment_memo_limit = 7;
        assert_eq!(most_kept(true, &tuning), 8);
    }

    #[test]
    fn test_reading_prior_smoothing_floor_unused_and_toneless_collapse() {
        let mut lex = MockLexicon::new();
        // Normal char 會 with two readings
        lex.add_char('會', &["ㄏㄨㄟˋ", "ㄎㄨㄞˋ"]);
        lex.set_use('會', "ㄏㄨㄟˋ", 9900.0);
        lex.set_use('會', "ㄎㄨㄞˋ", 100.0);

        // Unused char (total == 0)
        lex.add_char('罕', &["ㄏㄢˇ", "ㄏㄢˋ"]);

        // Char with multiple toned readings collapsing to one toneless syllable
        lex.add_char('好', &["ㄏㄠˇ", "ㄏㄠˋ"]);
        lex.set_use('好', "ㄏㄠˇ", 800.0);
        lex.set_use('好', "ㄏㄠˋ", 200.0);

        // Char that triggers floor when smoothing is small
        lex.add_char('有', &["ㄧㄡˇ", "ㄧㄡˋ"]);
        lex.set_use('有', "ㄧㄡˇ", 1_000_000.0);
        lex.set_use('有', "ㄧㄡˋ", 0.0);

        let mut tuning = Tuning::default();
        let plain = reading_prior(&lex, false, &tuning);
        let toned = reading_prior(&lex, true, &tuning);

        // Check add-lambda formula on 會
        let total = 10_000.0;
        let sm = tuning.reading_prior_smoothing * total;
        let norm = total * (1.0 + tuning.reading_prior_smoothing * 2.0);
        assert_close(
            toned.get('會', "ㄏㄨㄟˋ").unwrap(),
            ((9900.0 + sm) / norm).ln(),
            1e-12,
        );
        assert_close(
            toned.get('會', "ㄎㄨㄞˋ").unwrap(),
            ((100.0 + sm) / norm).ln(),
            1e-12,
        );

        // Unused char gets 0.0 for every reading
        assert_close(toned.get('罕', "ㄏㄢˇ").unwrap(), 0.0, 1e-12);
        assert_close(toned.get('罕', "ㄏㄢˋ").unwrap(), 0.0, 1e-12);
        assert_close(plain.get('罕', "ㄏㄢ").unwrap(), 0.0, 1e-12);

        // Collapsed toneless reading 好 has only 1 entry in shares -> (1000 + sm) / (1000*(1+sm/1000)) = 1.0 -> ln(1) = 0.0
        assert_close(plain.get('好', "ㄏㄠ").unwrap(), 0.0, 1e-12);
        assert!(toned.get('好', "ㄏㄠˇ").unwrap() > toned.get('好', "ㄏㄠˋ").unwrap());

        // Floor clamp check with smaller smoothing
        tuning.reading_prior_smoothing = 1e-5;
        let toned_floored = reading_prior(&lex, true, &tuning);
        assert_close(toned_floored.get('有', "ㄧㄡˋ").unwrap(), tuning.reading_prior_floor, 1e-12);
    }

    #[test]
    fn test_alignment_styles_full_but_last_mostly_full_abbreviated() {
        let mut lex = MockLexicon::new();
        lex.add_char('這', &["ㄓㄜˋ"]);
        lex.add_char('個', &["ㄍㄜ˙"]);
        lex.add_char('日', &["ㄖˋ"]);
        lex.add_char('人', &["ㄖㄣˊ"]);
        lex.add_word("這個", &[&["ㄓㄜˋ", "ㄍㄜ˙"]]);
        lex.add_word("這日", &[&["ㄓㄜˋ", "ㄖˋ"]]);
        lex.add_word("這人", &[&["ㄓㄜˋ", "ㄖㄣˊ"]]);

        let tuning = Tuning::default();
        let mut model = TypingModel::from_lexicon(&lex, &tuning);

        // 1. Full typing: ㄓㄜㄍㄜ -> 這個
        let al_full = model.alignment(&lex, "這個", "ㄓㄜㄍㄜ", &tuning).unwrap();
        assert_eq!(al_full.whole, 2);
        assert_eq!(al_full.first_only, 0);
        assert_eq!(al_full.part, 0);
        assert!(!al_full.last_first_only);
        assert_close(al_full.logp, 2.0 * tuning.char_whole.ln(), 1e-12);
        let w_ab = 1.0 - tuning.typed_in_full - tuning.typed_but_last - tuning.typed_mostly_full;
        let expected_full = (tuning.typed_in_full
            + w_ab * al_full.logp.exp()
            + tuning.typed_mostly_full * tuning.mostly_full_whole.powi(2))
        .ln();
        assert_close(al_full.logp_of_keys(&tuning), expected_full, 1e-12);

        // 2. But-last typing: ㄓㄜㄍ -> 這個
        let al_bl = model.alignment(&lex, "這個", "ㄓㄜㄍ", &tuning).unwrap();
        assert_eq!(al_bl.whole, 1);
        assert_eq!(al_bl.first_only, 1);
        assert_eq!(al_bl.part, 0);
        assert!(al_bl.last_first_only);
        let expected_bl = (tuning.typed_but_last
            + w_ab * al_bl.logp.exp()
            + tuning.typed_mostly_full * tuning.mostly_full_whole * tuning.mostly_full_first)
        .ln();
        assert_close(al_bl.logp_of_keys(&tuning), expected_bl, 1e-12);

        // 3. Single-symbol last syllable (日=ㄖ) gets TYPED_IN_FULL, NOT TYPED_BUT_LAST;
        //    這人 (人=ㄖㄣ) typed ㄓㄜㄖ gets TYPED_BUT_LAST.
        let al_day = model.alignment(&lex, "這日", "ㄓㄜㄖ", &tuning).unwrap();
        assert_eq!(al_day.whole, 1); // ㄖ has len 1 -> log_typed = 0, whole not incremented
        assert_eq!(al_day.first_only, 0);
        assert!(!al_day.last_first_only);
        let al_person = model.alignment(&lex, "這人", "ㄓㄜㄖ", &tuning).unwrap();
        assert_eq!(al_person.whole, 1);
        assert_eq!(al_person.first_only, 1);
        assert!(al_person.last_first_only);

        // 4. First-only on NON-last char (ㄓㄍㄜ -> 這個): last_first_only = false -> NO TYPED_BUT_LAST
        let al_nonlast = model.alignment(&lex, "這個", "ㄓㄍㄜ", &tuning).unwrap();
        assert_eq!(al_nonlast.whole, 1);
        assert_eq!(al_nonlast.first_only, 1);
        assert!(!al_nonlast.last_first_only);
        let expected_nonlast = (w_ab * al_nonlast.logp.exp()
            + tuning.typed_mostly_full * tuning.mostly_full_whole * tuning.mostly_full_first)
        .ln();
        assert_close(al_nonlast.logp_of_keys(&tuning), expected_nonlast, 1e-12);
        assert!(al_bl.logp_of_keys(&tuning) > al_nonlast.logp_of_keys(&tuning));

        // 5. Abbreviated all-initials: ㄓㄍ -> 這個
        let al_abbr = model.alignment(&lex, "這個", "ㄓㄍ", &tuning).unwrap();
        assert_eq!(al_abbr.whole, 0);
        assert_eq!(al_abbr.first_only, 2);
        assert_eq!(al_abbr.part, 0);
        assert!(al_abbr.last_first_only);
        let log_first = (1.0 - tuning.char_whole - tuning.char_part).ln();
        assert_close(al_abbr.logp, 2.0 * log_first, 1e-12);

        // 6. Mid-sentence casual abbreviation benefits massively from TYPED_MOSTLY_FULL
        let al_long_mf = Alignment {
            logp: 9.0 * tuning.char_whole.ln() + log_first,
            whole: 9,
            first_only: 1,
            part: 0,
            prior: 0.0,
            last_first_only: false,
        };
        let mut tuning_no_mf = tuning.clone();
        tuning_no_mf.typed_mostly_full = 0.0;
        let sc_with_mf = al_long_mf.logp_of_keys(&tuning);
        let sc_without_mf = al_long_mf.logp_of_keys(&tuning_no_mf);
        // Without mostly_full, 9 whole syllables suffer 9 * ln(0.10) ≈ -20.7 nats cliff.
        assert!(sc_with_mf - sc_without_mf > 15.0);
    }

    #[test]
    fn test_align_partial_subsequence_and_tone_breaks_loop() {
        let tuning = Tuning::default();
        // Partial subsequence: ㄇ˙ matches ㄇㄣ˙ (toned) and ㄐㄣ matches ㄐㄧㄣ (plain)
        let plain_jin = only_reading("ㄐㄧㄣ");
        let toned_men = only_reading("ㄇㄣ˙");
        let plain_men = only_reading("ㄇㄣ");

        let chars = vec![
            CharReadings::from_priors(plain_jin.readings('字'), None),
            CharReadings::from_priors(plain_men.readings('字'), toned_men.readings('字')),
        ];
        let al = align(&chars, "ㄐㄣㄇ˙", &tuning).unwrap();
        assert_eq!(al.whole, 0);
        assert_eq!(al.first_only, 0);
        assert_eq!(al.part, 2);
        assert!(!al.last_first_only);

        // Tone breaks loop: even if a toned syllable has length 3, a tone at index 1
        // must stop the syllable so subsequent keys belong to the next character.
        let plain_wo = only_reading("ㄨㄛ");
        let toned_wo = only_reading("ㄨㄛˇ");
        let chars_single = vec![CharReadings::from_priors(
            plain_wo.readings('字'),
            toned_wo.readings('字'),
        )];
        // "ㄨˇㄛ" has tone at index 1: cannot extend to index 2 to match "ㄨㄛˇ"
        assert!(align(&chars_single, "ㄨˇㄛ", &tuning).is_none());
        // Two chars: first matches "ㄨˇ" (part of "ㄨㄛˇ") and stops at tone; second matches "ㄨㄛ"
        let chars_two = vec![
            CharReadings::from_priors(plain_wo.readings('字'), toned_wo.readings('字')),
            CharReadings::from_priors(plain_wo.readings('字'), toned_wo.readings('字')),
        ];
        let al2 = align(&chars_two, "ㄨˇㄨㄛ", &tuning).unwrap();
        assert_eq!(al2.part, 1);
        assert_eq!(al2.whole, 1);
        assert_eq!(al2.first_only, 0);
    }

    #[test]
    fn test_align_tie_breaking_first_found_among_equals() {
        // Construct two splits of "ㄅㄚㄅㄚ" across 2 chars that achieve identical merit:
        // Char 0 can match "ㄅ" (first_only of "ㄅㄚ") or "ㄅㄚ" (whole of "ㄅㄚ").
        // Char 1 can match "ㄚㄅㄚ" (part of "ㄚㄅㄚ") or "ㄅㄚ" (whole of "ㄅㄚ").
        // To force an exact merit tie with different alignments:
        // Set char_whole == char_part == 0.25 (so log_whole == log_part == ln(0.25)),
        // Char 0: "ㄅㄚ" (whole on "ㄅㄚ") and "ㄅㄚㄅ" (part on "ㄅㄚ", or whole on "ㄅㄚㄅ")
        // Easier: Char 0 has "ㄅㄚ" (prior 0) -> end=2 (whole, log_whole), or end=1 (first_only, log_first).
        // Make log_first == log_whole by setting char_whole = 0.45, char_part = 0.10 => 1 - 0.45 - 0.10 = 0.45!
        let mut tuning = Tuning::default();
        tuning.char_whole = 0.45;
        tuning.char_part = 0.10; // log_first == ln(0.45) == log_whole!

        // Input: "ㄅㄅ" (len 2)
        // Char 0: plain = {"ㄅㄅ": 0.0} ->
        //   start=0, end=1 ("ㄅ"): first_only=1, whole=0, logp=ln(0.45)
        // Char 1: plain = {"ㄅㄅ": 0.0}
        // Let's do Input "ㄅㄅㄅ" (len 3), 2 chars:
        // Char 0: plain = {"ㄅㄅ": 0.0} ->
        //   start=0, end=1 ("ㄅ"): first_only=1, whole=0, merit=ln(0.45)
        //   start=0, end=2 ("ㄅㄅ"): first_only=0, whole=1, merit=ln(0.45)
        // Char 1: plain = {"ㄅㄅ": 0.0} ->
        //   from start=1 -> end=3 ("ㄅㄅ"): whole=1, first_only=1, last_first_only=false, merit=2*ln(0.45)
        //   from start=2 -> end=3 ("ㄅ"):   whole=1, first_only=1, last_first_only=true,  merit=2*ln(0.45)
        // Both paths reach end=3 with identical merit 2*ln(0.45)!
        // First found is from start=1 (last_first_only == false).
        let m = only_reading("ㄅㄅ");
        let chars = vec![
            CharReadings::from_priors(m.readings('字'), None),
            CharReadings::from_priors(m.readings('字'), None),
        ];
        let al = align(&chars, "ㄅㄅㄅ", &tuning).unwrap();
        assert_eq!(al.whole, 1);
        assert_eq!(al.first_only, 1);
        assert!(!al.last_first_only, "tie must keep first found (start=1 -> last_first_only=false)");
    }

    #[test]
    fn test_pillar5_mixed_partial_tone_exact_syllable_prior() {
        let mut lex = MockLexicon::new();
        lex.add_char('你', &["ㄋㄧˇ"]);
        lex.add_char('年', &["ㄋㄧㄢˊ"]);
        lex.add_char('改', &["ㄍㄞˇ"]);
        lex.add_char('好', &["ㄏㄠˇ"]);

        lex.add_char('第', &["ㄉㄧˋ"]);
        lex.add_char('四', &["ㄙˋ"]);
        lex.add_char('三', &["ㄙㄢˉ"]);
        lex.add_char('組', &["ㄗㄨˇ"]);

        let mut tuning = Tuning::default();
        let mut model = TypingModel::from_lexicon(&lex, &tuning);

        // Case 1: ㄋㄧㄍㄞˇㄏㄠ -> 你改好 (exact ㄋㄧ) vs 年改好 (part ㄋㄧ of ㄋㄧㄢ)
        let al_ni = model.alignment(&lex, "你改好", "ㄋㄧㄍㄞˇㄏㄠ", &tuning).unwrap();
        let al_nian = model.alignment(&lex, "年改好", "ㄋㄧㄍㄞˇㄏㄠ", &tuning).unwrap();
        assert_eq!((al_ni.whole, al_ni.part, al_ni.first_only), (3, 0, 0));
        assert_eq!((al_nian.whole, al_nian.part, al_nian.first_only), (2, 1, 0));

        let p_ni = model.prior_logp(&lex, "你改好", "ㄋㄧㄍㄞˇㄏㄠ", &tuning);
        let p_nian = model.prior_logp(&lex, "年改好", "ㄋㄧㄍㄞˇㄏㄠ", &tuning);
        assert_close(p_ni, 0.0, 1e-12);
        assert_close(p_nian, -tuning.mixed_tone_part_penalty, 1e-12);
        assert!(p_ni > p_nian);

        // Case 2: ㄉㄧˋㄙㄗㄨ -> 第四組 (exact 1-symbol ㄙ) vs 第三組 (first-only ㄙ of ㄙㄢ)
        let al_four = model.alignment(&lex, "第四組", "ㄉㄧˋㄙㄗㄨ", &tuning).unwrap();
        let al_three = model.alignment(&lex, "第三組", "ㄉㄧˋㄙㄗㄨ", &tuning).unwrap();
        assert_eq!((al_four.whole, al_four.part, al_four.first_only), (2, 0, 0));
        assert_eq!((al_three.whole, al_three.part, al_three.first_only), (2, 0, 1));

        let p_four = model.prior_logp(&lex, "第四組", "ㄉㄧˋㄙㄗㄨ", &tuning);
        let p_three = model.prior_logp(&lex, "第三組", "ㄉㄧˋㄙㄗㄨ", &tuning);
        assert_close(p_four, 0.0, 1e-12);
        assert_close(p_three, -tuning.mixed_tone_first_penalty, 1e-12);
        assert!(p_four > p_three);

        // Disabling EXACT_SYLLABLE_PRIOR removes both penalties
        tuning.exact_syllable_prior = false;
        assert_close(model.prior_logp(&lex, "年改好", "ㄋㄧㄍㄞˇㄏㄠ", &tuning), 0.0, 1e-12);
        assert_close(model.prior_logp(&lex, "第三組", "ㄉㄧˋㄙㄗㄨ", &tuning), 0.0, 1e-12);
    }

    #[test]
    fn test_toned_reading_prior_penalizes_archaic_tone_only_reading() {
        let mut lex = MockLexicon::new();
        lex.add_char('有', &["ㄧㄡˇ", "ㄧㄡˋ"]);
        lex.set_use('有', "ㄧㄡˇ", 10000.0);
        lex.set_use('有', "ㄧㄡˋ", 1.0);

        let tuning = Tuning::default();
        let mut model = TypingModel::from_lexicon(&lex, &tuning);

        let sc_common = model.prior_logp(&lex, "有", "ㄧㄡˇ", &tuning);
        let sc_archaic = model.prior_logp(&lex, "有", "ㄧㄡˋ", &tuning);
        assert!(sc_common > sc_archaic + 5.0);
    }

    #[test]
    fn test_multi_piece_cut_vs_char_fallback_and_can_spell() {
        let mut lex = MockLexicon::new();
        lex.add_char('目', &["ㄇㄨˋ"]);
        lex.add_char('的', &["ㄉㄜ˙", "ㄉㄧˋ"]);
        lex.add_char('是', &["ㄕˋ"]);
        lex.add_char('銀', &["ㄧㄣˊ"]);
        lex.add_char('行', &["ㄒㄧㄥˊ", "ㄏㄤˊ"]);
        lex.set_use('行', "ㄒㄧㄥˊ", 8000.0);
        lex.set_use('行', "ㄏㄤˊ", 2000.0);
        lex.set_use('是', "ㄕˋ", 5000.0);

        lex.add_word("目的", &[&["ㄇㄨˋ", "ㄉㄧˋ"]]);
        lex.add_word("銀行", &[&["ㄧㄣˊ", "ㄏㄤˊ"]]);
        lex.set_cut("目的是", &["目的", "是"]);

        let tuning = Tuning::default();
        let mut model = TypingModel::from_lexicon(&lex, &tuning);

        // 目的 as a 2-char lexicon word carries prior 0.0 (NOT 的's standalone penalty for ㄉㄧ)
        let al_mudi = model.alignment(&lex, "目的", "ㄇㄨㄉㄧ", &tuning).unwrap();
        assert_close(al_mudi.prior, 0.0, 1e-12);
        assert!(model.can_spell(&lex, "目的", "ㄇㄨㄉㄧ", &tuning));
        assert!(model.can_spell(&lex, "目的", "ㄇㄉ", &tuning));
        assert!(!model.can_spell(&lex, "目的", "ㄇㄨㄉㄜ", &tuning));

        // 目的是 cut into ["目的", "是"]: 目的 has prior 0.0, 是 has its single-char prior (0.0)
        let al_mudishi = model.alignment(&lex, "目的是", "ㄇㄨㄉㄧㄕ", &tuning).unwrap();
        assert_close(al_mudishi.prior, 0.0, 1e-12);
        assert_eq!(al_mudishi.whole, 2); // ㄇㄨ, ㄉㄧ (ㄕ is 1-symbol)
        assert_eq!(al_mudishi.first_only, 0);

        // 銀行 typed ㄧㄣㄏㄤ matches piece reading (prior 0.0)
        let al_bank_ok = model.alignment(&lex, "銀行", "ㄧㄣㄏㄤ", &tuning).unwrap();
        assert_close(al_bank_ok.prior, 0.0, 1e-12);
        assert!(model.can_spell(&lex, "銀行", "ㄧㄣㄏㄤ", &tuning));

        // 銀行 typed ㄧㄣㄒㄧㄥ does NOT match piece reading -> can_spell is false,
        // and alignment falls back to per-character readings with their priors!
        assert!(!model.can_spell(&lex, "銀行", "ㄧㄣㄒㄧㄥ", &tuning));
        let al_bank_fb = model.alignment(&lex, "銀行", "ㄧㄣㄒㄧㄥ", &tuning).unwrap();
        assert_close(al_bank_fb.prior, model.prior().get('行', "ㄒㄧㄥ").unwrap(), 1e-12);
        assert!(al_bank_fb.prior < 0.0);

        // Single-char text or text cut into only single chars: can_spell is always true
        assert!(model.can_spell(&lex, "目", "ㄅㄆ", &tuning));
        assert!(model.can_spell(&lex, "目是", "ㄅㄆ", &tuning));

        // Completely unalignable keys: logp uses fallback formula, prior_logp returns 0.0
        assert!(model.alignment(&lex, "目的", "ㄅㄆ", &tuning).is_none());
        let expected_fallback = ((1.0 - tuning.typed_in_full - tuning.typed_but_last)
            * (1.0 - tuning.char_whole - tuning.char_part).powi(2))
        .ln();
        assert_close(model.logp(&lex, "目的", "ㄅㄆ", &tuning), expected_fallback, 1e-12);
        assert_close(model.prior_logp(&lex, "目的", "ㄅㄆ", &tuning), 0.0, 1e-12);
    }

    #[test]
    fn test_pieces_readings_dedup_order_and_phrase_readings_cap() {
        let mut lex = MockLexicon::new();
        // Word with two toned readings that collapse to the same toneless reading, plus a third
        lex.add_word(
            "東西",
            &[
                &["ㄉㄨㄥˉ", "ㄒㄧˉ"],
                &["ㄉㄨㄥˉ", "ㄒㄧ˙"],
                &["ㄉㄨㄥˋ", "ㄒㄧˋ"],
                &["ㄉㄨㄥˉ", "ㄒㄧˊ"],
            ],
        );
        lex.add_word("南北", &[&["ㄋㄢˊ", "ㄅㄟˇ"], &["ㄋㄚˊ", "ㄅㄟˇ"]]);
        lex.set_cut("東西南北", &["東西", "南北"]);

        let mut tuning = Tuning::default();
        let model = TypingModel::from_lexicon(&lex, &tuning);

        // Toneless: 東西 collapses all 4 toned readings to 1 unique toneless reading ("ㄉㄨㄥ", "ㄒㄧ")
        // 南北 has 2 unique toneless readings -> 1 * 2 = 2 combos
        let plain_combos = model.pieces_readings(&lex, "東西南北", false, &tuning);
        assert_eq!(plain_combos.len(), 2);

        // Toned: 4 * 2 = 8 combos; cap with phrase_readings = 3
        tuning.phrase_readings = 3;
        let toned_combos = model.pieces_readings(&lex, "東西南北", true, &tuning);
        assert_eq!(toned_combos.len(), 3);
    }

    #[test]
    fn test_memoization_and_version_and_limit_invalidation() {
        let mut lex = MockLexicon::new();
        lex.add_char('銀', &["ㄧㄣˊ"]);
        lex.add_char('行', &["ㄏㄤˊ", "ㄒㄧㄥˊ"]);
        lex.add_word("銀行", &[&["ㄧㄣˊ", "ㄏㄤˊ"]]);
        lex.set_use('行', "ㄏㄤˊ", 100.0);
        lex.set_use('行', "ㄒㄧㄥˊ", 900.0);

        let mut tuning = Tuning::default();
        tuning.alignment_memo_limit = 2;
        let mut model = TypingModel::from_lexicon(&lex, &tuning);

        // Initially 銀行 only has ㄧㄣˊ ㄏㄤˊ, so ㄧㄣㄒㄧㄥ falls back to char prior (< 0)
        let al1 = model.alignment(&lex, "銀行", "ㄧㄣㄒㄧㄥ", &tuning).unwrap();
        assert!(al1.prior < 0.0);
        assert_eq!(model.cached_alignments_len(), 1);

        // Mutate readings WITHOUT bumping version -> cached alignment still returned
        lex.add_word("銀行", &[&["ㄧㄣˊ", "ㄒㄧㄥˊ"]]);
        let al_cached = model.alignment(&lex, "銀行", "ㄧㄣㄒㄧㄥ", &tuning).unwrap();
        assert_close(al_cached.prior, al1.prior, 1e-12);

        // Bump readings_version -> cache cleared and new piece reading (prior 0.0) used
        lex.version = 1;
        let al_fresh = model.alignment(&lex, "銀行", "ㄧㄣㄒㄧㄥ", &tuning).unwrap();
        assert_close(al_fresh.prior, 0.0, 1e-12);
        assert_eq!(model.readings_version(), 1);
        assert_eq!(model.cached_alignments_len(), 1);

        // Fill past alignment_memo_limit = 2: 2nd and 3rd entries stay (len becomes 3 > 2),
        // then 4th call triggers clear and inserts itself (len becomes 1).
        model.alignment(&lex, "銀行", "ㄧㄣㄏㄤ", &tuning);
        assert_eq!(model.cached_alignments_len(), 2);
        model.alignment(&lex, "銀行", "ㄧㄏ", &tuning);
        assert_eq!(model.cached_alignments_len(), 3);
        model.alignment(&lex, "銀行", "ㄧㄒ", &tuning);
        assert_eq!(model.cached_alignments_len(), 1);
    }

    #[test]
    fn test_python_differential_golden_values() {
        // Exact values generated by `zhiyin/engine/typing_model.py` on the same fixture.
        let mut lex = MockLexicon::new();
        lex.add_char('這', &["ㄓㄜˋ"]);
        lex.add_char('個', &["ㄍㄜ˙"]);
        lex.add_char('的', &["ㄉㄜ˙", "ㄉㄜˉ", "ㄉㄧˋ", "ㄉㄧˊ"]);
        lex.add_char('得', &["ㄉㄜ˙", "ㄉㄜˉ", "ㄉㄜˊ", "ㄉㄟˇ"]);
        lex.add_char('哪', &["ㄋㄚˇ", "ㄋㄟˇ", "ㄋㄚ˙"]);
        lex.add_char('會', &["ㄏㄨㄟˋ", "ㄎㄨㄞˋ"]);
        lex.add_char('目', &["ㄇㄨˋ"]);
        lex.add_char('是', &["ㄕˋ"]);
        lex.add_char('你', &["ㄋㄧˇ"]);
        lex.add_char('年', &["ㄋㄧㄢˊ"]);
        lex.add_char('改', &["ㄍㄞˇ"]);
        lex.add_char('好', &["ㄏㄠˇ"]);
        lex.add_char('第', &["ㄉㄧˋ"]);
        lex.add_char('四', &["ㄙˋ"]);
        lex.add_char('三', &["ㄙㄢˉ"]);
        lex.add_char('組', &["ㄗㄨˇ"]);
        lex.add_char('銀', &["ㄧㄣˊ"]);
        lex.add_char('行', &["ㄒㄧㄥˊ", "ㄏㄤˊ"]);
        lex.add_word("這個", &[&["ㄓㄜˋ", "ㄍㄜ˙"]]);
        lex.add_word("目的", &[&["ㄇㄨˋ", "ㄉㄧˋ"]]);
        lex.add_word("銀行", &[&["ㄧㄣˊ", "ㄏㄤˊ"]]);
        lex.set_use('的', "ㄉㄧˋ", 5000.0);
        lex.set_use('的', "ㄉㄜ˙", 10.0);
        lex.set_use('會', "ㄏㄨㄟˋ", 9900.0);
        lex.set_use('會', "ㄎㄨㄞˋ", 100.0);
        lex.set_use('行', "ㄒㄧㄥˊ", 8000.0);
        lex.set_use('行', "ㄏㄤˊ", 2000.0);
        lex.set_cut("目的是", &["目的", "是"]);

        let tuning = Tuning::default();
        let mut model = TypingModel::from_lexicon(&lex, &tuning);

        let cases: &[(&str, &str, f64, f64, bool)] = &[
            ("這個", "ㄓㄜㄍㄜ", -0.735011384658644, 0.000000000000000, true),
            ("這個", "ㄓㄜㄍ", -0.778312988932252, -0.700000000000000, true),
            ("這個", "ㄓㄍㄜ", -4.690728074349738, -0.700000000000000, true),
            ("這個", "ㄓㄍ", -3.125248879089576, -1.400000000000000, true),
            ("目的是", "ㄇㄨㄉㄧㄕ", -0.735011384658644, 0.000000000000000, true),
            ("銀行", "ㄧㄣㄏㄤ", -0.735011384658644, 0.000000000000000, true),
            ("銀行", "ㄧㄣㄒㄧㄥ", -0.958903719235095, -0.223892334576451, false),
            ("目的", "ㄅㄆ", -2.627622951989595, 0.000000000000000, false),
            ("你改好", "ㄋㄧㄍㄞˇㄏㄠ", -0.745230260430171, 0.000000000000000, true),
            ("年改好", "ㄋㄧㄍㄞˇㄏㄠ", -7.016454695905479, -1.200000000000000, true),
            ("第四組", "ㄉㄧˋㄙㄗㄨ", -0.735011384658644, 0.000000000000000, true),
            ("第三組", "ㄉㄧˋㄙㄗㄨ", -5.526976098550357, -0.700000000000000, true),
            ("會", "ㄎㄨㄞˋ", -5.225207896723904, -4.511858008846439, true),
            ("會", "ㄏㄨㄟˋ", -0.724388635192287, -0.011038747314822, true),
            ("得", "ㄉㄜˊ", -0.713349887877465, 0.000000000000000, true),
            ("得", "ㄉㄟˇ", -4.625372893305610, -3.912023005428146, true),
            ("哪", "ㄋㄟˇ", -0.713349887877465, 0.000000000000000, true),
        ];

        for &(word, typed, want_logp, want_prior_logp, want_can_spell) in cases {
            assert_close(model.logp(&lex, word, typed, &tuning), want_logp, 1e-12);
            assert_close(
                model.prior_logp(&lex, word, typed, &tuning),
                want_prior_logp,
                1e-12,
            );
            assert_eq!(
                model.can_spell(&lex, word, typed, &tuning),
                want_can_spell,
                "can_spell mismatch for ({word}, {typed})"
            );
        }
    }

    #[test]
    fn test_align_empty_and_missing_inputs() {
        let tuning = Tuning::default();
        // Empty characters + empty typed -> zero Alignment
        let al = align(&[], "", &tuning).unwrap();
        assert_eq!(al.whole, 0);
        assert_eq!(al.first_only, 0);
        assert_eq!(al.part, 0);
        assert_close(al.logp, 0.0, 1e-12);
        // Empty characters + non-empty typed -> None
        assert!(align(&[], "ㄅ", &tuning).is_none());
        // Character with neither plain nor toned readings -> None
        let empty = vec![CharReadings::from_priors(None, None)];
        assert!(align(&empty, "ㄅ", &tuning).is_none());
        // Non-empty characters + empty typed -> None
        let valid = vec![CharReadings::fixed_plain("ㄅㄚ")];
        assert!(align(&valid, "", &tuning).is_none());
    }
}
