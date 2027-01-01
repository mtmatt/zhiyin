//! The words the engine knows, the readings they are typed by, and which of
//! them match typed symbols. Port of `zhiyin/engine/lexicon.py` and of
//! `lm.make_segmenter`.
//!
//! The base lexicon never changes, so it stays in one [`zylx`] image: mapped
//! from a `ZYLX0001` file, or built in memory from the text files. What comes
//! and goes, the packs' words and the learned phrases, is kept beside it.

pub mod source;
pub mod zylx;

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use crate::cp950::is_traditional;
use crate::english::EnglishSyllables;
use crate::personal::{toneless, LexiconView, PackWords, PersonalModel};
use crate::reorder::ReorderTables;
use crate::tuning::Tuning;
use crate::zhuyin::{build_valid_groups, is_cjk, is_subsequence, is_tone, normalize_syllable};

pub use source::{load_lexicon, load_occ, load_readings, LexiconData};
use zylx::{exact_sum, symbol_code, Image};
pub use zylx::{Lead, LexiconError};

/// Typed groups whose matches are remembered.
const MEMO_LIMIT: usize = 2_048;
/// The same where memory is short.
const LOW_MEMORY_MEMO_LIMIT: usize = 256;
/// Words whose readings stay lent out past a change of the counts.
const LENT_LIMIT: usize = 4096;
/// Characters of the longest word the segmentation looks for.
const SEGMENT_MAX_CHARS: usize = 8;

/// A word's reading: one syllable per character, each ending in its tone mark.
pub type Reading<'a> = Vec<&'a str>;

/// A word that matches typed groups.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WordMatch<'a> {
    pub word: &'a str,
    /// 0: every group starts its syllable; 1: some group skips a symbol.
    pub quality: u8,
    /// A log-probability (negative), so joining more pieces costs more.
    pub score: f64,
}

/// The first symbol of each syllable or group, as symbol codes; `None` if one
/// does not start with a Zhuyin letter.
fn first_symbols<S: AsRef<str>>(syllables: &[S]) -> Option<Vec<u8>> {
    syllables
        .iter()
        .map(|syllable| syllable.as_ref().chars().next().and_then(symbol_code))
        .collect()
}

/// Exact port of `lexicon.match_quality`: 0 if every group starts its
/// syllable, 1 if some group skips symbols of it (an ordered subsequence with
/// the same first symbol), `None` if one does not match.
pub fn match_quality<'a, S: AsRef<str>>(
    groups: &[S],
    reading: impl IntoIterator<Item = &'a str>,
) -> Option<u8> {
    let mut quality = 0;
    for (group, syllable) in groups.iter().zip(reading) {
        let group = group.as_ref();
        if syllable.starts_with(group) {
            continue;
        }
        if !is_subsequence(group, syllable) {
            return None;
        }
        quality = 1;
    }
    Some(quality)
}

/// Whether the group is the whole syllable, its tone given or left out.
fn spells_syllable(group: &str, syllable: &str) -> bool {
    // Every syllable ends in exactly one tone mark, and no group starts with one.
    group == syllable || syllable.strip_suffix(is_tone) == Some(group)
}

// ---------------------------------------------------------------- packs and phrases

/// A word that is not in the base lexicon, or not with these readings: a
/// pack's (or the user's own), or a learned phrase.
struct ExtraWord {
    text: String,
    /// The word's number in the image, if it is there too.
    base: Option<u32>,
    /// All its readings, as syllable numbers.
    readings: Vec<Vec<u32>>,
    /// Its corpus count (0 for a phrase).
    count: f64,
    /// What it gains typed whole, if only packs know it (`Tuning::pack_bonus`).
    bonus: Option<f64>,
    /// The lexicon words a learned phrase is made of; empty for a pack's word.
    pieces: Vec<String>,
}

/// A word as the matches name it: its number in the image, or, for one that is
/// not there, `EXTRA` plus its place in `Lexicon::extras`.
type WordId = u32;
const EXTRA: WordId = 1 << 31;

/// Where a word of `Lexicon.readings` is kept.
#[derive(Clone, Copy)]
enum Known {
    Pack(usize),
    Base(u32),
}

/// Which source table supplies a word to `WholeSyllableIndex` (matching the
/// exact iteration order of `Lexicon::words` followed by `Lexicon::phrases`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WordOrigin {
    /// A base lexicon word in `image.words_in_order()` (by image word ID).
    Base(u32),
    /// A word known only from packs/custom words (by index in `extras`).
    PackOnly(usize),
    /// A learned phrase (by index in `extras`).
    Phrase(usize),
}

/// The packs' readings and phrases' by first symbols, after the base lexicon's:
/// (place in `extras`, reading number).
type ExtraIndex = HashMap<Vec<u8>, Vec<(usize, usize)>>;

/// Every syllable of the readings, numbered: the image's, then the packs'.
struct Syllables {
    texts: Vec<Arc<str>>,
    numbers: HashMap<Arc<str>, u32>,
    in_image: usize,
}

impl Syllables {
    fn new(image: &Image) -> Self {
        let texts: Vec<Arc<str>> = image.syllables().map(Arc::from).collect();
        Self {
            numbers: (0..)
                .zip(&texts)
                .map(|(n, text)| (text.clone(), n))
                .collect(),
            in_image: texts.len(),
            texts,
        }
    }

    fn text(&self, number: u32) -> &str {
        self.texts.get(number as usize).map_or("", |text| text)
    }

    fn reading(&self, numbers: &[u32]) -> Reading<'_> {
        numbers.iter().map(|&number| self.text(number)).collect()
    }

    fn number(&self, syllable: &str) -> Option<u32> {
        self.numbers.get(syllable).copied()
    }

    fn number_or_add(&mut self, syllable: &str) -> u32 {
        if let Some(number) = self.number(syllable) {
            return number;
        }
        let number = self.texts.len() as u32;
        let text: Arc<str> = Arc::from(syllable);
        self.texts.push(text.clone());
        self.numbers.insert(text, number);
        number
    }

    fn forget_packs(&mut self) {
        for text in self.texts.drain(self.in_image..) {
            self.numbers.remove(&text);
        }
    }
}

// ---------------------------------------------------------------- memos

/// What was found for typed groups, kept by their first symbols, so that a
/// change to some words forgets only the groups that may match them.
struct GroupMemo<T> {
    by_first: HashMap<Vec<u8>, HashMap<String, Arc<[T]>>>,
    len: usize,
    limit: usize,
}

impl<T> GroupMemo<T> {
    fn new(limit: usize) -> Self {
        Self {
            by_first: HashMap::new(),
            len: 0,
            limit,
        }
    }

    fn get(&self, first: &[u8], key: &str) -> Option<Arc<[T]>> {
        self.by_first.get(first)?.get(key).cloned()
    }

    fn insert(&mut self, first: &[u8], key: &str, found: Arc<[T]>) {
        if self.len > self.limit {
            self.clear();
        }
        let same_first = self.by_first.entry(first.to_vec()).or_default();
        if same_first.insert(key.to_string(), found).is_none() {
            self.len += 1;
        }
    }

    fn forget(&mut self, first: &[u8]) {
        if let Some(forgotten) = self.by_first.remove(first) {
            self.len -= forgotten.len();
        }
    }

    fn clear(&mut self) {
        self.by_first.clear();
        self.len = 0;
    }
}

/// A match before the personal counts order it.
#[derive(Clone, Copy)]
struct RawMatch {
    word: WordId,
    quality: u8,
}

#[derive(Clone, Copy)]
struct ScoredMatch {
    word: WordId,
    quality: u8,
    score: f64,
}

struct Memos {
    /// Changed only by the packs and the phrases.
    raw: GroupMemo<RawMatch>,
    /// Changed by every commit too.
    scored: GroupMemo<ScoredMatch>,
}

impl Memos {
    /// Each of up to about `limit` typed groups.
    fn new(limit: usize) -> Self {
        Self {
            raw: GroupMemo::new(limit),
            scored: GroupMemo::new(limit),
        }
    }
}

/// The readings `LexiconView::word_readings` has lent out: that trait returns
/// slices of owned strings, which nothing here holds. So do the traits of
/// `adapters`, for the words that candidates are made of.
#[derive(Default)]
struct LentReadings(Mutex<HashMap<String, Arc<[Vec<String>]>>>);

impl LentReadings {
    fn get_or_insert(
        &self,
        word: &str,
        readings: impl FnOnce() -> Arc<[Vec<String>]>,
    ) -> &[Vec<String>] {
        let mut lent = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let kept = lent.entry(word.to_string()).or_insert_with(readings);
        let slice: *const [Vec<String>] = &**kept;
        // SAFETY: the slice is on the heap, where the Arc keeps it when the map
        // moves its entries. Through `&self` entries are only ever added;
        // `clear` and `limit` take `&mut self`, so no slice lent out outlives its
        // entry.
        unsafe { &*slice }
    }

    fn clear(&mut self) {
        self.0
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    /// Forget them all if they are more than `limit`.
    fn limit(&mut self, limit: usize) {
        let lent = self.0.get_mut().unwrap_or_else(PoisonError::into_inner);
        if lent.len() > limit {
            lent.clear();
        }
    }
}

// ---------------------------------------------------------------- the lexicon

/// The lexicon's words and the learned phrases, with their readings and corpus
/// counts; the personal counts, passed in, only order the matches. "Packs" here
/// are the domain packs and the words the user added alike.
///
/// Learned phrases and packs come and go: whoever remembers something made from
/// `readings_of` compares `readings_version`, and from `match_groups`,
/// `matches_version`. What is judged by the whole lexicon (how characters are
/// read, `is_joinable`, `syllables`, the scale of the counts) is the lexicon's
/// without packs, whichever are on.
///
/// A new one knows no learned phrase: call `index_learned_phrases` with the
/// personal counts first, and `counts_changed` whenever they change after that.
pub struct Lexicon {
    image: Arc<Image>,
    tuning: Tuning,
    log_total: f64,
    syllable_table: Syllables,
    /// Every toneless syllable a character is read as.
    syllables: HashSet<String>,
    /// Every non-empty ordered subsequence of those.
    syllable_subseqs: HashSet<String>,

    /// The packs' words and the learned phrases in the order they came; `None`
    /// where a phrase was forgotten.
    extras: Vec<Option<ExtraWord>>,
    extra_index: ExtraIndex,
    pack_words: HashMap<String, usize>,
    /// The packs' words that the image has too, by their number there.
    pack_words_in_image: HashMap<u32, usize>,
    phrases: HashMap<String, usize>,
    max_pack_chars: usize,
    /// The first symbols of the words only packs know.
    pack_initials: HashSet<Vec<u8>>,
    /// The sum of all counts, with the packs'.
    segment_total: f64,

    readings_version: u64,
    matches_version: u64,
    memos: Mutex<Memos>,
    lent_readings: LentReadings,
    /// Made when first asked for, and kept whatever packs come (as in Python).
    pub(crate) reorder_tables: OnceLock<ReorderTables>,
    /// Made when first asked for after the packs changed.
    pub(crate) english_syllables: OnceLock<EnglishSyllables>,
}

impl Lexicon {
    /// Map a `ZYLX0001` file (`tools/export_lexicon.py`).
    pub fn from_mmap(path: &Path) -> Result<Self, LexiconError> {
        Ok(Self::new(Image::open(path)?))
    }

    /// Read the text files in the folder `data`, with the tuned weights. Slower
    /// than `from_mmap`, and all in memory.
    pub fn from_text(data: &Path) -> Result<Self, LexiconError> {
        Self::from_data(&load_lexicon(data, None, None)?)
    }

    pub fn from_data(data: &LexiconData) -> Result<Self, LexiconError> {
        Ok(Self::new(Image::from_bytes(zylx::encode(data)?)?))
    }

    /// Use the constants of `tuning`, before any packs or phrases are added. The
    /// weights of the word counts are not among them: `load_lexicon` takes those.
    pub fn with_tuning(mut self, tuning: &Tuning) -> Self {
        self.tuning = tuning.clone();
        self
    }

    /// Remember the matches of fewer typed groups, if `low_memory`.
    pub fn with_low_memory(mut self, low_memory: bool) -> Self {
        let limit = if low_memory {
            LOW_MEMORY_MEMO_LIMIT
        } else {
            MEMO_LIMIT
        };
        *self.memos_mut() = Memos::new(limit);
        self
    }

    fn new(image: Image) -> Self {
        let syllable_table = Syllables::new(&image);
        let syllables: HashSet<String> = (0..)
            .zip(image.syllables())
            .filter(|&(number, _)| image.commonest(number).is_some())
            // Only a damaged file has others, whose subsequences could be very many.
            .filter(|(_, syllable)| normalize_syllable(syllable).as_deref() == Some(*syllable))
            .map(|(_, syllable)| toneless(syllable))
            .collect();
        Self {
            log_total: image.total().ln(),
            segment_total: image.total(),
            syllable_subseqs: build_valid_groups(syllables.iter().map(String::as_str)),
            syllables,
            syllable_table,
            image: Arc::new(image),
            tuning: Tuning::default(),
            extras: Vec::new(),
            extra_index: HashMap::new(),
            pack_words: HashMap::new(),
            pack_words_in_image: HashMap::new(),
            phrases: HashMap::new(),
            max_pack_chars: 0,
            pack_initials: HashSet::new(),
            readings_version: 0,
            matches_version: 0,
            memos: Mutex::new(Memos::new(MEMO_LIMIT)),
            lent_readings: LentReadings::default(),
            reorder_tables: OnceLock::new(),
            english_syllables: OnceLock::new(),
        }
    }

    fn extra(&self, place: usize) -> &ExtraWord {
        self.extras[place]
            .as_ref()
            .expect("the maps name no forgotten phrase")
    }

    fn memos(&self) -> MutexGuard<'_, Memos> {
        self.memos.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn memos_mut(&mut self) -> &mut Memos {
        self.memos.get_mut().unwrap_or_else(PoisonError::into_inner)
    }

    // ------------------------------------------------------------ words

    /// The word in Python's `Lexicon.readings`: the lexicon and the packs.
    fn known(&self, word: &str) -> Option<Known> {
        if let Some(&place) = self.pack_words.get(word) {
            return Some(Known::Pack(place));
        }
        self.image
            .find(word)
            .filter(|&number| self.image.has_readings(number))
            .map(Known::Base)
    }

    fn known_readings(&self, known: Known) -> Vec<Reading<'_>> {
        match known {
            Known::Pack(place) => self.extra_readings(place),
            Known::Base(number) => self
                .image
                .readings(number)
                .iter()
                .map(|reading| self.syllable_table.reading(reading))
                .collect(),
        }
    }

    fn extra_readings(&self, place: usize) -> Vec<Reading<'_>> {
        self.extra(place)
            .readings
            .iter()
            .map(|reading| self.syllable_table.reading(reading))
            .collect()
    }

    /// Whether it is a word of the lexicon or the packs (`word in readings`).
    pub fn contains(&self, word: &str) -> bool {
        self.known(word).is_some()
    }

    /// The word's corpus count, 0 without one (`occ.get(word, 0)`).
    pub fn occ(&self, word: &str) -> f64 {
        match self.pack_words.get(word) {
            Some(&place) => self.extra(place).count,
            None => self
                .image
                .find(word)
                .map_or(0.0, |number| self.image.count(number)),
        }
    }

    /// The words of the lexicon in the order of its files, then those only the
    /// packs have (`for word in readings`).
    pub fn words(&self) -> impl Iterator<Item = &str> {
        let only_packs = self
            .extras
            .iter()
            .flatten()
            .filter(|extra| extra.bonus.is_some())
            .map(|extra| extra.text.as_str());
        self.image
            .words_in_order()
            .map(|number| self.image.text(number))
            .chain(only_packs)
    }

    /// The characters that start a word of two or more read with this first
    /// symbol, each with the largest corpus count of those words.
    pub fn leads(&self, symbol: char) -> Vec<Lead> {
        self.image.leads(symbol)
    }

    /// The symbols that have `leads`.
    pub fn lead_symbols(&self) -> Vec<char> {
        self.image.lead_symbols()
    }

    /// An upper bound on the Zhuyin symbols any single indexed word or learned
    /// phrase can match (at most 4 symbols per character).
    pub fn max_word_symbols(&self) -> usize {
        let longest_phrase = self.phrases.keys().map(|text| text.chars().count()).max();
        4 * self
            .image
            .max_chars()
            .max(self.max_pack_chars)
            .max(longest_phrase.unwrap_or(0))
    }

    // ------------------------------------------------------------ syllables

    /// Every toneless syllable a character is read as: keys that no split
    /// reads as these alone are abbreviated.
    pub fn syllables(&self) -> &HashSet<String> {
        &self.syllables
    }

    /// Every non-empty ordered subsequence of a syllable, so that
    /// `segmentations` wastes no splits on impossible ones like ㄗㄧ or ㄐㄨ.
    pub fn syllable_subseqs(&self) -> &HashSet<String> {
        &self.syllable_subseqs
    }

    /// Every syllable, with its tone, of the lexicon's and the packs' readings.
    pub fn toned_syllables(&self) -> impl Iterator<Item = &str> {
        self.syllable_table.texts.iter().map(|text| &**text)
    }

    /// How often the lexicon's longer words read the character each way:
    /// (syllable, count).
    pub fn reading_use(&self, character: &str) -> Vec<(&str, f64)> {
        single_char(character)
            .map(|character| self.image.reading_use(character))
            .unwrap_or_default()
            .into_iter()
            .map(|(syllable, count)| (self.syllable_table.text(syllable), count))
            .collect()
    }

    /// Whether the LM may join the character in this reading. It must be at
    /// least `lm_char_share` as frequent as the commonest one read so: the LM,
    /// trained mostly on Simplified text, would otherwise pick 气 for 氣 and 后
    /// for 後. And the reading must be one it is used with.
    pub fn is_joinable(&self, character: &str, syllable: &str) -> bool {
        let (Some(_), Some(number), Some(read_as)) = (
            single_char(character),
            self.image.find(character),
            self.syllable_table.number(syllable),
        ) else {
            return false;
        };
        let commonest = self.image.commonest(read_as).unwrap_or(0.0);
        let threshold = self.tuning.lm_char_share * commonest;
        threshold > 0.0
            && self.image.count(number) >= threshold
            && self.image.readings(number).contains(&vec![read_as])
            && self.reading_in_use(character, syllable)
    }

    // ------------------------------------------------------------ readings

    /// Whether `character` is used with the reading `syllable`, judged by the
    /// lexicon's words containing it: at least `lm_reading_share` of their
    /// frequency, when it is in any. Not 兒 read ㄋㄧˊ or 會 read ㄎㄨㄞˋ, which
    /// the LM and the n-gram, blind to readings, take for 兒 and 會.
    pub fn reading_in_use(&self, character: &str, syllable: &str) -> bool {
        let uses = self.reading_use(character);
        let in_words: f64 = uses.iter().map(|(_, count)| count).sum();
        in_words == 0.0 || count_used(&uses, syllable) >= self.tuning.lm_reading_share * in_words
    }

    /// The readings of a word of the lexicon or the packs, or a learned
    /// phrase's; none for neither.
    pub fn readings_of(&self, word: &str) -> Vec<Reading<'_>> {
        match (self.known(word), self.phrases.get(word)) {
            (Some(known), _) => self.known_readings(known),
            (None, Some(&place)) => self.extra_readings(place),
            (None, None) => Vec::new(),
        }
    }

    /// The readings of a word of the lexicon or the packs; a character's
    /// commonest in words first.
    pub fn readings_by_use(&self, word: &str) -> Vec<Reading<'_>> {
        let mut readings = self
            .known(word)
            .map(|known| self.known_readings(known))
            .unwrap_or_default();
        if single_char(word).is_some() {
            let uses = self.reading_use(word);
            let used = |reading: &Reading| count_used(&uses, reading.concat().as_str());
            readings.sort_by(|a, b| used(b).total_cmp(&used(a)));
        }
        readings
    }

    /// The lexicon words `text` is made of: itself if one, a learned phrase's
    /// pieces, else its likeliest segmentation.
    pub fn cut(&self, text: &str) -> Vec<String> {
        if self.contains(text) {
            return vec![text.to_string()];
        }
        match self.phrases.get(text) {
            Some(&place) => self.extra(place).pieces.clone(),
            None => self.segment(text),
        }
    }

    /// Exact port of `lm.make_segmenter`: the likeliest split of a run of
    /// characters into lexicon words, each as frequent as its count.
    pub fn segment(&self, run: &str) -> Vec<String> {
        let unknown_cost = (0.5 / self.segment_total).ln();
        // Where each character starts, and where the last one ends.
        let starts: Vec<usize> = run
            .char_indices()
            .map(|(at, _)| at)
            .chain([run.len()])
            .collect();
        let characters = starts.len() - 1;
        let mut best = vec![f64::NEG_INFINITY; characters + 1];
        best[0] = 0.0;
        let mut last_word_start = vec![0; characters + 1];
        for end in 1..=characters {
            for start in end.saturating_sub(SEGMENT_MAX_CHARS)..end {
                let count = self.count_if_known(&run[starts[start]..starts[end]]);
                let cost = if count > 0.0 {
                    (count / self.segment_total).ln()
                } else if end - start == 1 {
                    unknown_cost
                } else {
                    continue;
                };
                if best[start] + cost > best[end] {
                    best[end] = best[start] + cost;
                    last_word_start[end] = start;
                }
            }
        }

        let mut words = Vec::new();
        let mut end = characters;
        while end > 0 {
            let start = last_word_start[end];
            words.push(run[starts[start]..starts[end]].to_string());
            end = start;
        }
        words.reverse();
        words
    }

    /// The count of a word that has readings, else 0.
    fn count_if_known(&self, word: &str) -> f64 {
        match self.known(word) {
            Some(Known::Pack(place)) => self.extra(place).count,
            Some(Known::Base(number)) => self.image.count(number),
            None => 0.0,
        }
    }

    // ------------------------------------------------------------ domain packs

    /// Know the `words` of the domain packs and the user (`with_custom_words`)
    /// too, instead of those in use before. With none, everything is as if
    /// there had never been any; with some, as if they had been there from the
    /// start (learned phrases are cut anew, as at a restart).
    ///
    /// A word the lexicon has keeps its readings, gets those of the pack it
    /// lacks, and the larger count of the two. `PackWords` has no order of its
    /// own, so words that nothing else tells apart are offered in the order of
    /// their text, as within each pack that ships.
    pub fn use_packs(&mut self, words: &PackWords, personal: &PersonalModel) {
        self.forget_packs_and_phrases();
        let mut in_order: Vec<(&String, &Vec<Vec<String>>)> = words.readings.iter().collect();
        in_order.sort_unstable_by_key(|&(word, _)| word);
        let mut added_counts = vec![self.image.total()];
        for (word, readings) in in_order {
            let pack_count = words.occ.get(word).copied().unwrap_or(0) as f64;
            added_counts.push(self.add_pack_word(word, readings, pack_count));
        }
        self.segment_total = exact_sum(added_counts);
        self.memos_mut().raw.clear();
        self.index_learned_phrases(personal);
        self.readings_version += 1;
        self.counts_changed(None);
    }

    /// Returns by how much the word raises the sum of all counts.
    fn add_pack_word(&mut self, word: &str, pack_readings: &[Vec<String>], pack_count: f64) -> f64 {
        let base = self.image.find(word);
        let mut readings = base.map_or_else(Vec::new, |number| self.image.readings(number));
        let in_lexicon = !readings.is_empty();
        // The image's index has only the words in Traditional characters.
        let first_unindexed = if is_traditional(word) {
            readings.len()
        } else {
            0
        };
        for reading in pack_readings {
            let reading: Vec<u32> = reading
                .iter()
                .map(|syllable| self.syllable_table.number_or_add(syllable))
                .collect();
            if !readings.contains(&reading) {
                readings.push(reading);
            }
        }
        let characters = word.chars().count();
        let base_count = base.map_or(0.0, |number| self.image.count(number));
        let count = base_count.max(pack_count);
        let bonus =
            (!in_lexicon).then(|| self.tuning.pack_bonus * characters.saturating_sub(1) as f64);

        let place = self.extras.len();
        let unindexed = first_unindexed..readings.len();
        self.extras.push(Some(ExtraWord {
            text: word.to_string(),
            base,
            readings,
            count,
            bonus,
            pieces: Vec::new(),
        }));
        let firsts = self.index_extra(place, unindexed);
        if bonus.is_some() {
            self.pack_initials.extend(firsts);
        }
        self.pack_words.insert(word.to_string(), place);
        if let Some(number) = base {
            self.pack_words_in_image.insert(number, place);
        }
        self.max_pack_chars = self.max_pack_chars.max(characters);
        count.max(0.0) - base_count.max(0.0)
    }

    /// Index some of the readings of an extra word; returns their first symbols.
    fn index_extra(&mut self, place: usize, readings: Range<usize>) -> HashSet<Vec<u8>> {
        let mut firsts = HashSet::new();
        for number in readings {
            let reading = self
                .syllable_table
                .reading(&self.extra(place).readings[number]);
            // Every reading is of normalized syllables, which start with a letter.
            let Some(first) = first_symbols(&reading) else {
                continue;
            };
            self.extra_index
                .entry(first.clone())
                .or_default()
                .push((place, number));
            firsts.insert(first);
        }
        firsts
    }

    fn forget_packs_and_phrases(&mut self) {
        self.extras.clear();
        self.extra_index.clear();
        self.pack_words.clear();
        self.pack_words_in_image.clear();
        self.phrases.clear();
        self.max_pack_chars = 0;
        self.pack_initials.clear();
        self.syllable_table.forget_packs();
        self.lent_readings.clear();
        self.english_syllables = OnceLock::new();
    }

    /// Whether a word of the lexicon or the packs is offered: every one in
    /// Traditional characters, and all of the packs' (which check their own).
    pub fn is_offered(&self, word: &str) -> bool {
        self.pack_words.contains_key(word) || is_traditional(word)
    }

    pub(crate) fn image(&self) -> &Arc<Image> {
        &self.image
    }

    pub(crate) fn tuning(&self) -> &Tuning {
        &self.tuning
    }

    pub(crate) fn has_pack_words(&self) -> bool {
        !self.pack_words.is_empty()
    }

    pub(crate) fn has_phrases(&self) -> bool {
        !self.phrases.is_empty()
    }

    pub(crate) fn pack_word_names(&self) -> impl Iterator<Item = &str> {
        self.pack_words.keys().map(String::as_str)
    }

    /// Which source list (`words_in_order`, pack-only extras, or phrases) holds
    /// `word`, for exact `WholeSyllableIndex` overlay parity.
    pub(crate) fn word_origin(&self, word: &str) -> Option<WordOrigin> {
        if let Some(id) = self.image.find(word).filter(|&id| self.image.has_readings(id)) {
            return Some(WordOrigin::Base(id));
        }
        if let Some(&place) = self.pack_words.get(word) {
            return Some(WordOrigin::PackOnly(place));
        }
        if let Some(&place) = self.phrases.get(word) {
            return Some(WordOrigin::Phrase(place));
        }
        None
    }

    /// Whether a word only the packs know, of as many characters, may match the
    /// groups: a cheap first look before `match_groups`.
    pub fn has_pack_word_like<S: AsRef<str>>(&self, groups: &[S]) -> bool {
        first_symbols(groups).is_some_and(|first| self.pack_initials.contains(&first))
    }

    /// Whether the packs have any word that the lexicon lacks.
    pub fn has_pack_bonus(&self) -> bool {
        !self.pack_initials.is_empty()
    }

    /// What a word that only the packs know gains typed whole.
    pub fn pack_bonus(&self, word: &str) -> Option<f64> {
        self.extra(*self.pack_words.get(word)?).bonus
    }

    /// Characters of the packs' longest word, 0 without packs.
    pub fn max_pack_chars(&self) -> usize {
        self.max_pack_chars
    }

    /// The `pack_bonus` of the pack words in `text` together, taking the
    /// longest at each place from the left. Their characters count even where
    /// they end one word and start the next (我愛羅 in 我愛羅斯): cutting `text`
    /// into words instead would deny the bonus to 身心科 in 身心科學 but not in
    /// 身心科穴. So a pack should leave out words whose characters often meet
    /// that way.
    pub fn pack_bonus_in(&self, text: &str) -> f64 {
        if !self.has_pack_bonus() {
            return 0.0;
        }
        let mut total = 0.0;
        let mut rest = text;
        while let Some(character) = rest.chars().next() {
            // Each prefix of two characters or more, the longest first.
            let prefixes: Vec<&str> = rest
                .char_indices()
                .skip(1)
                .take(self.max_pack_chars.saturating_sub(1))
                .map(|(at, last)| &rest[..at + last.len_utf8()])
                .collect();
            let longest = prefixes
                .into_iter()
                .rev()
                .find_map(|prefix| Some((prefix, self.pack_bonus(prefix)?)));
            let taken = match longest {
                Some((word, bonus)) => {
                    total += bonus;
                    word.len()
                }
                None => character.len_utf8(),
            };
            rest = &rest[taken..];
        }
        total
    }

    // ------------------------------------------------------------ learned phrases

    pub fn is_phrase(&self, text: &str) -> bool {
        self.phrases.contains_key(text)
    }

    /// The learned phrases in the order they were indexed.
    pub fn phrases(&self) -> impl Iterator<Item = &str> {
        self.extras
            .iter()
            .flatten()
            .filter(|extra| !extra.pieces.is_empty())
            .map(|extra| extra.text.as_str())
    }

    /// Index every phrase in the personal counts not indexed yet: at start, and
    /// when another machine's counts arrive. In the order of their text, as the
    /// counts have none.
    pub fn index_learned_phrases(&mut self, personal: &PersonalModel) {
        let mut learned: Vec<&String> = personal
            .uni()
            .keys()
            .filter(|word| !self.is_phrase(word) && !self.contains(word))
            .collect();
        learned.sort_unstable();
        for phrase in learned {
            self.add_phrase(phrase, None);
        }
    }

    /// Index a learned phrase made of lexicon words, so typing it finds it and
    /// its personal count ranks it (`pieces`: how it was joined, maybe from
    /// learned phrases; else the lexicon's segmentation).
    pub fn add_phrase(&mut self, text: &str, pieces: Option<&[String]>) {
        if self.contains(text)
            || self.is_phrase(text)
            || text.chars().count() < 2
            || !text.chars().all(is_cjk)
            || !is_traditional(text)
        {
            return;
        }
        let joined = match pieces {
            Some(pieces) if !pieces.is_empty() => pieces.to_vec(),
            _ => self.segment(text),
        };
        let pieces: Vec<String> = joined
            .into_iter()
            .flat_map(|piece| match self.phrases.get(&piece) {
                Some(&place) => self.extra(place).pieces.clone(),
                None => vec![piece],
            })
            .collect();
        if !pieces.iter().all(|piece| self.contains(piece)) {
            return;
        }

        let readings = self.phrase_readings(&pieces);
        let place = self.extras.len();
        let indexed = 0..readings.len();
        self.extras.push(Some(ExtraWord {
            text: text.to_string(),
            base: self.image.find(text),
            readings,
            count: 0.0,
            bonus: None,
            pieces,
        }));
        self.phrases.insert(text.to_string(), place);
        let firsts = self.index_extra(place, indexed);
        self.phrase_changed(&firsts);
    }

    /// The readings of the pieces combined, the last piece's changing fastest.
    /// Commonest first, so the cap keeps those (行 is ㄒㄧㄥˊ far more often than
    /// the lexicon's first, ㄏㄤˋ).
    fn phrase_readings(&self, pieces: &[String]) -> Vec<Vec<u32>> {
        let limit = self.tuning.phrase_readings;
        let mut combined: Vec<Vec<u32>> = vec![Vec::new()];
        for piece in pieces {
            // The first `limit` of the final product start with the first
            // `limit` of each partial one.
            let choices = self.readings_by_use(piece);
            combined = combined
                .iter()
                .flat_map(|start| choices.iter().map(move |choice| (start, choice)))
                .take(limit)
                .map(|(start, choice)| {
                    let numbers = choice.iter().filter_map(|s| self.syllable_table.number(s));
                    start.iter().copied().chain(numbers).collect()
                })
                .collect();
        }
        combined
    }

    /// Stop offering a learned phrase (its count went back to nothing).
    pub fn remove_phrase(&mut self, text: &str) {
        let Some(place) = self.phrases.remove(text) else {
            return;
        };
        let firsts: HashSet<Vec<u8>> = self
            .extra_readings(place)
            .iter()
            .filter_map(|reading| first_symbols(reading))
            .collect();
        for first in &firsts {
            if let Some(entries) = self.extra_index.get_mut(first) {
                entries.retain(|&(other, _)| other != place);
            }
        }
        self.extras[place] = None;
        self.phrase_changed(&firsts);
    }

    fn phrase_changed(&mut self, firsts: &HashSet<Vec<u8>>) {
        self.readings_version += 1;
        for first in firsts {
            self.memos_mut().raw.forget(first);
        }
        self.forget_matches(firsts);
    }

    /// Stop offering the learned phrases no count is left of.
    pub fn drop_forgotten_phrases(&mut self, personal: &PersonalModel) {
        let forgotten: Vec<String> = self
            .phrases()
            .filter(|phrase| personal.unigram(phrase) <= 0)
            .map(str::to_string)
            .collect();
        for phrase in forgotten {
            self.remove_phrase(&phrase);
        }
    }

    // ------------------------------------------------------------ versions

    /// Changes whenever `readings_of` may answer differently.
    pub fn readings_version(&self) -> u64 {
        self.readings_version
    }

    /// Changes whenever `match_groups` may answer differently.
    pub fn matches_version(&self) -> u64 {
        self.matches_version
    }

    /// Give back the memory of what is remembered for typed groups and of the mapped
    /// pages; both come back as they are used.
    pub fn trim(&mut self) {
        let memos = self.memos_mut();
        *memos = Memos::new(memos.raw.limit);
        self.lent_readings = LentReadings::default();
        self.image.trim();
    }

    /// The personal counts of `words` changed (`None`: any may have).
    pub fn counts_changed(&mut self, words: Option<&[&str]>) {
        self.lent_readings.limit(LENT_LIMIT);
        let Some(words) = words else {
            self.matches_version += 1;
            self.memos_mut().scored.clear();
            return;
        };
        let firsts: HashSet<Vec<u8>> = words
            .iter()
            .flat_map(|word| self.readings_of(word))
            .filter_map(|reading| first_symbols(&reading))
            .collect();
        self.forget_matches(&firsts);
    }

    fn forget_matches(&mut self, firsts: &HashSet<Vec<u8>>) {
        self.matches_version += 1;
        for first in firsts {
            self.memos_mut().scored.forget(first);
        }
    }

    // ------------------------------------------------------------ matching

    /// Python's `Lexicon.match`: words whose i-th syllable matches `groups[i]`,
    /// the best first.
    ///
    /// A group matches a syllable when it starts with the syllable's first
    /// symbol and the rest is an ordered subsequence of it. Sorted by quality
    /// (see [`WordMatch`]), then by frequency, corpus and personal.
    ///
    /// Answers are remembered until `counts_changed`, so `personal` must always
    /// be the same model.
    pub fn match_groups<S: AsRef<str>>(
        &self,
        personal: &PersonalModel,
        groups: &[S],
    ) -> Vec<WordMatch<'_>> {
        let Some(first) = first_symbols(groups) else {
            return Vec::new();
        };
        let has_extras = self
            .extra_index
            .get(&first)
            .is_some_and(|entries| !entries.is_empty());
        if !has_extras && !self.image.has_bucket(&first) {
            return Vec::new();
        }
        self.scored_matches(personal, groups, &first)
            .iter()
            .map(|found| WordMatch {
                word: self.word_text(found.word),
                quality: found.quality,
                score: found.score,
            })
            .collect()
    }

    fn scored_matches<S: AsRef<str>>(
        &self,
        personal: &PersonalModel,
        groups: &[S],
        first: &[u8],
    ) -> Arc<[ScoredMatch]> {
        let key = memo_key(groups);
        let mut memos = self.memos();
        if let Some(remembered) = memos.scored.get(first, &key) {
            return remembered;
        }
        let raw = memos.raw.get(first, &key).unwrap_or_else(|| {
            let found: Arc<[RawMatch]> = self.raw_matches(groups, first).into();
            memos.raw.insert(first, &key, found.clone());
            found
        });
        let mut scored: Vec<ScoredMatch> = raw
            .iter()
            .map(|&RawMatch { word, quality }| {
                let count = self.word_count(word);
                let corpus = if count == 0.0 { 0.5 } else { count };
                let own = 100.0 * personal.unigram(self.word_text(word)) as f64;
                ScoredMatch {
                    word,
                    quality,
                    score: (corpus + own).ln() - self.log_total,
                }
            })
            .collect();
        // Stable: equals stay in the order of the lexicon.
        scored.sort_by(|a, b| a.quality.cmp(&b.quality).then(b.score.total_cmp(&a.score)));
        let scored: Arc<[ScoredMatch]> = scored.into();
        memos.scored.insert(first, &key, scored.clone());
        scored
    }

    /// The words that match, in the order of the index, each once with its best
    /// quality.
    fn raw_matches<S: AsRef<str>>(&self, groups: &[S], first: &[u8]) -> Vec<RawMatch> {
        let mut found: Vec<RawMatch> = Vec::new();
        let mut places: HashMap<WordId, usize> = HashMap::new();
        let mut add = |word: WordId, quality: Option<u8>| {
            let Some(quality) = quality else {
                return;
            };
            let place = *places.entry(word).or_insert_with(|| {
                found.push(RawMatch { word, quality });
                found.len() - 1
            });
            found[place].quality = found[place].quality.min(quality);
        };
        for (word, syllables) in self.image.bucket(first) {
            let reading = syllables.map(|syllable| self.syllable_table.text(syllable));
            add(word, match_quality(groups, reading));
        }
        for &(place, reading) in self.extra_index.get(first).into_iter().flatten() {
            let extra = self.extra(place);
            let word = extra.base.unwrap_or(EXTRA | place as WordId);
            let reading = self.syllable_table.reading(&extra.readings[reading]);
            add(word, match_quality(groups, reading));
        }
        found
    }

    fn word_text(&self, word: WordId) -> &str {
        if word & EXTRA != 0 {
            &self.extra((word & !EXTRA) as usize).text
        } else {
            self.image.text(word)
        }
    }

    fn word_count(&self, word: WordId) -> f64 {
        if word & EXTRA != 0 {
            return self.extra((word & !EXTRA) as usize).count;
        }
        match self.pack_words_in_image.get(&word) {
            Some(&place) => self.extra(place).count,
            None => self.image.count(word),
        }
    }

    /// Whether the groups spell out one of the word's readings, every syllable
    /// whole (its tone may be left out).
    pub fn spells<S: AsRef<str>>(&self, groups: &[S], word: &str) -> bool {
        self.readings_of(word).iter().any(|reading| {
            reading.len() == groups.len()
                && groups
                    .iter()
                    .zip(reading)
                    .all(|(group, syllable)| spells_syllable(group.as_ref(), syllable))
        })
    }

    /// The share of the word's syllables that the groups spell out whole, tone
    /// or not, in the reading they spell the most of; 0 for a word that neither
    /// the lexicon nor the packs have.
    pub fn share_spelled<S: AsRef<str>>(&self, groups: &[S], word: &str) -> f64 {
        let Some(known) = self.known(word) else {
            return 0.0;
        };
        self.known_readings(known)
            .iter()
            .map(|reading| {
                let spelled = groups
                    .iter()
                    .zip(reading)
                    .filter(|(group, syllable)| spells_syllable(group.as_ref(), syllable))
                    .count();
                spelled as f64 / reading.len() as f64
            })
            .fold(0.0, f64::max)
    }

    /// Whether the groups match one of the readings of a word of the lexicon or
    /// the packs, tones aside.
    pub fn reads_as<S: AsRef<str>>(&self, groups: &[S], word: &str) -> bool {
        self.has_reading_like(groups, word, |_, group, syllable| {
            is_subsequence(&toneless(group), &toneless(syllable))
        })
    }

    /// Like `reads_as`, but a tone mark in a group must be the reading's own,
    /// except for neutral-tone syllables (˙, often typed in the base tone, like
    /// 這個 ㄓㄜˋㄍㄜˋ) and the tone sandhi of 一 and 不.
    pub fn reads_as_toned<S: AsRef<str>>(&self, groups: &[S], word: &str) -> bool {
        self.has_reading_like(groups, word, |character, group, syllable| {
            let bare_group = toneless(group);
            let any_tone = bare_group.len() == group.len()
                || syllable.ends_with('˙')
                || matches!(character, '一' | '不');
            is_subsequence(&bare_group, &toneless(syllable))
                && (any_tone || group.chars().last() == syllable.chars().last())
        })
    }

    /// Whether the word has a reading of as many syllables as there are groups
    /// where `matches(character, group, syllable)` holds for each.
    fn has_reading_like<S: AsRef<str>>(
        &self,
        groups: &[S],
        word: &str,
        matches: impl Fn(char, &str, &str) -> bool,
    ) -> bool {
        let Some(known) = self.known(word) else {
            return false;
        };
        self.known_readings(known).iter().any(|reading| {
            reading.len() == groups.len()
                && word
                    .chars()
                    .zip(groups)
                    .zip(reading)
                    .all(|((character, group), syllable)| {
                        matches(character, group.as_ref(), syllable)
                    })
        })
    }
}

/// The character `word` is, if it is just one.
fn single_char(word: &str) -> Option<char> {
    let mut characters = word.chars();
    characters.next().filter(|_| characters.next().is_none())
}

/// The count of `syllable` in a character's `reading_use`.
fn count_used(uses: &[(&str, f64)], syllable: &str) -> f64 {
    uses.iter()
        .find(|&&(used, _)| used == syllable)
        .map_or(0.0, |&(_, count)| count)
}

fn memo_key<S: AsRef<str>>(groups: &[S]) -> String {
    let mut key = String::new();
    for group in groups {
        key.push_str(group.as_ref());
        key.push(' ');
    }
    key
}

fn owned(readings: Vec<Reading>) -> Vec<Vec<String>> {
    readings
        .into_iter()
        .map(|reading| reading.into_iter().map(str::to_string).collect())
        .collect()
}

impl LexiconView for Lexicon {
    fn has_syllable(&self, toneless_body: &str) -> bool {
        self.syllables.contains(toneless_body)
    }

    fn word_readings(&self, word: &str) -> Option<&[Vec<String>]> {
        let known = self.known(word)?;
        let readings = || owned(self.known_readings(known)).into();
        Some(self.lent_readings.get_or_insert(word, readings))
    }

    fn readings_by_use(&self, word: &str) -> Vec<Vec<String>> {
        owned(Lexicon::readings_by_use(self, word))
    }

    fn reading_in_use(&self, character: &str, syllable: &str) -> bool {
        Lexicon::reading_in_use(self, character, syllable)
    }

    fn segment(&self, word: &str) -> Vec<String> {
        Lexicon::segment(self, word)
    }
}

#[cfg(test)]
mod tests;
