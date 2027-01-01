//! The words that toneless keys spell whole, for `LmJoiner::dag_join`.
//!
//! When the lexicon was opened from a `ZYLX` v2 image carrying a pre-baked base
//! DAG section (with matching `lm_char_share` / `lm_reading_share`), this stays
//! zero-copy in the read-only `mmap` pages (`MappedDagIndex`), keeping only a
//! small `overrides` map for spelling keys touched by personal unigram counts,
//! active domain/custom packs, or learned phrases. Otherwise (v1 `ZYLX` files or
//! custom joinability tuning) it builds the full index in memory (`OwnedDagIndex`).

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use super::MAX_PIECE;
use crate::lexicon::{zylx, Lexicon, WordOrigin};
use crate::personal::{toneless, PersonalModel};
use crate::tuning::STANDALONE_READINGS;

/// Strings one after another in one buffer. The index has over 100,000 words,
/// and an iOS keyboard has no memory for an allocation each.
#[derive(Default)]
struct Strings {
    text: String,
    ends: Vec<u32>,
}

impl Strings {
    fn push(&mut self, string: &str) {
        self.text.push_str(string);
        let end = u32::try_from(self.text.len()).expect("a lexicon is under 4 GiB");
        self.ends.push(end);
    }

    fn shrink_to_fit(&mut self) {
        self.text.shrink_to_fit();
        self.ends.shrink_to_fit();
    }

    fn len(&self) -> usize {
        self.ends.len()
    }

    fn get(&self, place: usize) -> &str {
        let start = place.checked_sub(1).map_or(0, |last| self.ends[last]);
        &self.text[start as usize..self.ends[place] as usize]
    }
}

/// Every word that joins, by the keys of its whole syllables without tones: the
/// commonest first, corpus and personal counts together.
pub(super) enum WholeSyllableIndex {
    Mapped(MappedDagIndex),
    Owned(OwnedDagIndex),
}

pub(super) struct MappedDagIndex {
    image: Arc<zylx::Image>,
    /// Compact flat table of only the spelling keys whose word list differs
    /// from the pre-baked base DAG (due to personal unigram counts, active
    /// domain/custom packs, or learned phrases). Empty (0 bytes heap) when none
    /// differ.
    overrides: OwnedDagIndex,
    longest: usize,
}

#[derive(Default)]
pub(super) struct OwnedDagIndex {
    /// Sorted, each once.
    keys: Strings,
    /// `words[first_words[i]..first_words[i + 1]]` are those of `keys[i]`.
    words: Strings,
    first_words: Vec<u32>,
    longest: usize,
}

pub(super) struct WordsIter<'a>(WordsIterInner<'a>);

enum WordsIterInner<'a> {
    Mapped {
        image: &'a zylx::Image,
        range: Range<usize>,
    },
    Owned {
        words: &'a Strings,
        range: Range<usize>,
    },
}

impl<'a> Iterator for WordsIter<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        match &mut self.0 {
            WordsIterInner::Mapped { image, range } => range.next().map(|place| image.dag_word(place)),
            WordsIterInner::Owned { words, range } => range.next().map(|place| words.get(place)),
        }
    }
}

impl WholeSyllableIndex {
    /// Of the lexicon's words and the learned phrases of up to [`MAX_PIECE`]
    /// characters, and the packs' of any length.
    pub(super) fn new(lexicon: &Lexicon, personal: &PersonalModel) -> Self {
        let image = lexicon.image();
        let tuning = lexicon.tuning();
        let can_use_mapped = image
            .dag_params()
            .is_some_and(|(max_piece, char_share, reading_share)| {
                max_piece == MAX_PIECE
                    && char_share.to_bits() == tuning.lm_char_share.to_bits()
                    && reading_share.to_bits() == tuning.lm_reading_share.to_bits()
            });
        if can_use_mapped {
            Self::Mapped(MappedDagIndex::new(lexicon, personal))
        } else {
            Self::Owned(OwnedDagIndex::new(lexicon, personal))
        }
    }

    #[cfg(test)]
    pub(super) fn new_owned(lexicon: &Lexicon, personal: &PersonalModel) -> Self {
        Self::Owned(OwnedDagIndex::new(lexicon, personal))
    }

    #[cfg(test)]
    pub(super) fn is_mapped(&self) -> bool {
        matches!(self, Self::Mapped(_))
    }

    #[cfg(test)]
    pub(super) fn override_count(&self) -> usize {
        match self {
            Self::Mapped(mapped) => mapped.overrides.keys.len(),
            Self::Owned(_) => 0,
        }
    }

    #[cfg(test)]
    pub(super) fn all_keys(&self) -> Vec<String> {
        match self {
            Self::Mapped(mapped) => {
                let mut keys: Vec<String> = (0..mapped.image.dag_keys_len())
                    .map(|i| mapped.image.dag_key(i).to_string())
                    .collect();
                for i in 0..mapped.overrides.keys.len() {
                    let key = mapped.overrides.keys.get(i);
                    if mapped.image.dag_find(key).is_none() {
                        keys.push(key.to_string());
                    }
                }
                keys.sort_unstable();
                keys
            }
            Self::Owned(owned) => (0..owned.keys.len())
                .map(|i| owned.keys.get(i).to_string())
                .collect(),
        }
    }

    pub(super) fn contains(&self, key: &str) -> bool {
        match self {
            Self::Mapped(mapped) => {
                mapped.overrides.find(key).is_some() || mapped.image.dag_find(key).is_some()
            }
            Self::Owned(owned) => owned.find(key).is_some(),
        }
    }

    /// The words whose whole syllables `key` spells.
    pub(super) fn words(&self, key: &str) -> WordsIter<'_> {
        match self {
            Self::Mapped(mapped) => {
                if let Some(place) = mapped.overrides.find(key) {
                    let range = mapped.overrides.first_words[place] as usize
                        ..mapped.overrides.first_words[place + 1] as usize;
                    return WordsIter(WordsIterInner::Owned {
                        words: &mapped.overrides.words,
                        range,
                    });
                }
                let range = mapped
                    .image
                    .dag_find(key)
                    .map_or(0..0, |place| mapped.image.dag_words_range(place));
                WordsIter(WordsIterInner::Mapped {
                    image: &mapped.image,
                    range,
                })
            }
            Self::Owned(owned) => {
                let range = owned.find(key).map_or(0..0, |place| {
                    owned.first_words[place] as usize..owned.first_words[place + 1] as usize
                });
                WordsIter(WordsIterInner::Owned {
                    words: &owned.words,
                    range,
                })
            }
        }
    }

    /// The symbols of the longest key.
    pub(super) fn longest(&self) -> usize {
        match self {
            Self::Mapped(mapped) => mapped.longest,
            Self::Owned(owned) => owned.longest,
        }
    }
}

#[derive(Clone, Copy)]
enum EntrySource {
    /// From the pre-baked base DAG, untouched (index within its base bucket).
    BaseUnchanged(usize),
    /// A base lexicon word whose score, offered state, or readings changed.
    BaseAffected(u32),
    /// A word known only from packs/custom words (index in `Lexicon::extras`).
    PackOnly(usize),
    /// A learned phrase (index in `Lexicon::extras`).
    Phrase(usize),
}

impl EntrySource {
    /// Matches `WholeSyllableIndex::new`'s source order:
    /// 0 = base `words_in_order`, 1 = pack-only `extras`, 2 = `phrases`.
    fn tier(self) -> u8 {
        match self {
            Self::BaseUnchanged(_) | Self::BaseAffected(_) => 0,
            Self::PackOnly(_) => 1,
            Self::Phrase(_) => 2,
        }
    }
}

impl MappedDagIndex {
    fn new(lexicon: &Lexicon, personal: &PersonalModel) -> Self {
        let image = lexicon.image();
        let mut longest = image.dag_longest();
        if personal.uni().is_empty() && !lexicon.has_pack_words() && !lexicon.has_phrases() {
            return Self {
                image: Arc::clone(image),
                overrides: OwnedDagIndex::default(),
                longest,
            };
        }

        let own_count = |word: &str| 100.0 * personal.unigram(word) as f64;
        let is_short = |word: &str| word.chars().nth(MAX_PIECE).is_none();

        let mut seen_affected: HashSet<&str> = HashSet::new();
        let mut affected_by_key: HashMap<String, Vec<(&str, f64, WordOrigin)>> = HashMap::new();
        let affected_words = personal
            .uni()
            .iter()
            .filter(|(_, &cnt)| cnt != 0)
            .map(|(word, _)| word.as_str())
            .chain(lexicon.pack_word_names())
            .chain(lexicon.phrases());

        for word in affected_words {
            if !seen_affected.insert(word) {
                continue;
            }
            let Some(origin) = lexicon.word_origin(word) else {
                continue;
            };
            let (count, own) = (lexicon.occ(word), own_count(word));
            let eligible = match origin {
                WordOrigin::Phrase(_) => is_short(word),
                WordOrigin::Base(_) | WordOrigin::PackOnly(_) => {
                    (is_short(word) || lexicon.pack_bonus(word).is_some())
                        && lexicon.is_offered(word)
                        && (is_single_char(word) || count > 0.0 || own > 0.0)
                }
            };
            if !eligible {
                continue;
            }
            let score = count + own;
            let single = is_single_char(word);
            let mut word_keys: Vec<String> = Vec::new();
            for reading in lexicon.readings_of(word) {
                if single && !is_joined_as(lexicon, word, reading[0]) {
                    continue;
                }
                let key = toneless(&reading.concat());
                if !word_keys.contains(&key) {
                    word_keys.push(key);
                }
            }
            for key in word_keys {
                affected_by_key
                    .entry(key)
                    .or_default()
                    .push((word, score, origin));
            }
        }

        if affected_by_key.is_empty() {
            return Self {
                image: Arc::clone(image),
                overrides: OwnedDagIndex::default(),
                longest,
            };
        }

        let mut pending: Vec<(
            String,
            Option<Range<usize>>,
            Vec<(&str, f64, EntrySource)>,
            Vec<usize>,
        )> = Vec::with_capacity(affected_by_key.len());
        let mut need_order_pos: HashMap<u32, u32> = HashMap::new();

        for (key, affected) in affected_by_key {
            let affected_set: Option<HashSet<&str>> = (affected.len() > 8)
                .then(|| affected.iter().map(|&(word, _, _)| word).collect());
            let min_aff = affected
                .iter()
                .map(|&(_, score, _)| score)
                .min_by(f64::total_cmp)
                .unwrap_or(f64::NEG_INFINITY);
            let base_range = image.dag_find(&key).map(|place| image.dag_words_range(place));
            let mut entries: Vec<(&str, f64, EntrySource)> = Vec::new();
            let mut tail_places: Vec<usize> = Vec::new();
            if let Some(range) = base_range.clone() {
                let mut in_tail = false;
                for (base_idx, place) in range.enumerate() {
                    let base_word = image.dag_word(place);
                    let is_affected = match &affected_set {
                        Some(set) => set.contains(base_word),
                        None => affected.iter().any(|&(word, _, _)| word == base_word),
                    };
                    if is_affected {
                        continue;
                    }
                    if in_tail {
                        tail_places.push(place);
                        continue;
                    }
                    // Every pack word is in `affected`, so untouched base words
                    // always have their image corpus count, sorted descending.
                    let base_occ = image
                        .find(base_word)
                        .map_or(0.0, |id| image.count(id));
                    if base_occ.total_cmp(&min_aff) == Ordering::Less {
                        // All remaining untouched base words have count <= base_occ < min_aff,
                        // so they stay after every entry in `entries` in their existing order.
                        in_tail = true;
                        tail_places.push(place);
                    } else {
                        entries.push((base_word, base_occ, EntrySource::BaseUnchanged(base_idx)));
                    }
                }
            }
            for (word, score, origin) in affected {
                let source = match origin {
                    WordOrigin::Base(id) => EntrySource::BaseAffected(id),
                    WordOrigin::PackOnly(place) => EntrySource::PackOnly(place),
                    WordOrigin::Phrase(place) => EntrySource::Phrase(place),
                };
                entries.push((word, score, source));
            }

            // Group by (score DESC, tier ASC) to detect any Tier-0 score ties
            // involving an affected/newly-added base word.
            entries.sort_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| a.2.tier().cmp(&b.2.tier()))
            });
            let mut run_start = 0;
            while run_start < entries.len() {
                let mut run_end = run_start + 1;
                while run_end < entries.len()
                    && entries[run_end].1.total_cmp(&entries[run_start].1) == Ordering::Equal
                    && entries[run_end].2.tier() == entries[run_start].2.tier()
                {
                    run_end += 1;
                }
                if run_end - run_start > 1
                    && entries[run_start].2.tier() == 0
                    && entries[run_start..run_end]
                        .iter()
                        .any(|&(_, _, src)| matches!(src, EntrySource::BaseAffected(_)))
                {
                    for &(word, _, src) in &entries[run_start..run_end] {
                        let id = match src {
                            EntrySource::BaseAffected(id) => Some(id),
                            EntrySource::BaseUnchanged(_) => image.find(word),
                            _ => None,
                        };
                        if let Some(id) = id {
                            need_order_pos.entry(id).or_insert(u32::MAX);
                        }
                    }
                }
                run_start = run_end;
            }
            pending.push((key, base_range, entries, tail_places));
        }

        // Resolve exact `words_in_order` positions only if a Tier-0 score tie
        // actually involves an affected base word (one linear u32 scan, 0 heap).
        if !need_order_pos.is_empty() {
            let mut remaining = need_order_pos.len();
            for (pos, word_id) in image.words_in_order().enumerate() {
                if let Some(slot) = need_order_pos.get_mut(&word_id) {
                    *slot = pos as u32;
                    remaining -= 1;
                    if remaining == 0 {
                        break;
                    }
                }
            }
        }

        let order_pos = |word: &str, src: EntrySource| -> u32 {
            let id = match src {
                EntrySource::BaseAffected(id) => Some(id),
                EntrySource::BaseUnchanged(_) => image.find(word),
                _ => None,
            };
            id.and_then(|id| need_order_pos.get(&id).copied())
                .unwrap_or(u32::MAX)
        };

        // Sort pending keys once so `overrides` is a compact flat sorted table
        // (3 contiguous buffers instead of thousands of small HashMap/Box allocs).
        pending.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let mut overrides = OwnedDagIndex::default();
        for (key, base_range, mut entries, tail_places) in pending {
            entries.sort_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| a.2.tier().cmp(&b.2.tier()))
                    .then_with(|| match (a.2, b.2) {
                        (EntrySource::BaseUnchanged(i), EntrySource::BaseUnchanged(j)) => i.cmp(&j),
                        (
                            EntrySource::BaseUnchanged(_) | EntrySource::BaseAffected(_),
                            EntrySource::BaseUnchanged(_) | EntrySource::BaseAffected(_),
                        ) => order_pos(a.0, a.2).cmp(&order_pos(b.0, b.2)),
                        (EntrySource::PackOnly(i), EntrySource::PackOnly(j)) => i.cmp(&j),
                        (EntrySource::Phrase(i), EntrySource::Phrase(j)) => i.cmp(&j),
                        _ => Ordering::Equal,
                    })
            });

            // Skip storing an override if the bucket matches the base DAG exactly.
            let merged_words = || {
                entries
                    .iter()
                    .map(|&(word, _, _)| word)
                    .chain(tail_places.iter().map(|&place| image.dag_word(place)))
            };
            if let Some(range) = base_range {
                if range.map(|place| image.dag_word(place)).eq(merged_words()) {
                    continue;
                }
            }
            longest = longest.max(key.chars().count());
            overrides.keys.push(&key);
            overrides.first_words.push(overrides.words.len() as u32);
            for word in merged_words() {
                overrides.words.push(word);
            }
        }
        if overrides.keys.len() > 0 {
            overrides.first_words.push(overrides.words.len() as u32);
            overrides.keys.shrink_to_fit();
            overrides.words.shrink_to_fit();
            overrides.first_words.shrink_to_fit();
        }

        Self {
            image: Arc::clone(image),
            overrides,
            longest,
        }
    }
}

impl OwnedDagIndex {
    fn new(lexicon: &Lexicon, personal: &PersonalModel) -> Self {
        let own_count = |word: &str| 100.0 * personal.unigram(word) as f64;
        let is_short = |word: &str| word.chars().nth(MAX_PIECE).is_none();
        let mut words: Vec<(f64, &str)> = Vec::new();
        for word in lexicon.words() {
            if !(is_short(word) || lexicon.pack_bonus(word).is_some()) || !lexicon.is_offered(word)
            {
                continue;
            }
            let (count, own) = (lexicon.occ(word), own_count(word));
            if !is_single_char(word) && count <= 0.0 && own <= 0.0 {
                continue;
            }
            words.push((count + own, word));
        }
        let phrases = lexicon.phrases().filter(|phrase| is_short(phrase));
        words.extend(phrases.map(|phrase| (lexicon.occ(phrase) + own_count(phrase), phrase)));
        words.sort_by(|a, b| b.0.total_cmp(&a.0));
        // Exactly as long as they are, as all below is in memory at once.
        let words: Box<[&str]> = words.into_iter().map(|(_, word)| word).collect();

        let mut spellings = Strings::default();
        // The place in `words` of the word that each spells.
        let mut spelled_words: Vec<u32> = Vec::new();
        for (rank, &word) in (0..).zip(&words[..]) {
            for reading in lexicon.readings_of(word) {
                if is_single_char(word) && !is_joined_as(lexicon, word, reading[0]) {
                    continue;
                }
                spellings.push(&toneless(&reading.concat()));
                spelled_words.push(rank);
            }
        }
        spellings.shrink_to_fit();
        // By spelling; of one spelling, the commonest word stays first.
        let mut order: Vec<u32> = (0..spelled_words.len() as u32).collect();
        order.sort_unstable_by_key(|&place| (spellings.get(place as usize), place));

        let mut index = Self {
            keys: Strings::default(),
            words: Strings::default(),
            first_words: Vec::new(),
            longest: 0,
        };
        let mut last: Option<(&str, u32)> = None;
        for place in order {
            let (key, word) = (spellings.get(place as usize), spelled_words[place as usize]);
            if last == Some((key, word)) {
                continue; // read so in another tone too
            }
            if last.is_none_or(|(last_key, _)| last_key != key) {
                index.longest = index.longest.max(key.chars().count());
                index.keys.push(key);
                index.first_words.push(index.words.len() as u32);
            }
            index.words.push(words[word as usize]);
            last = Some((key, word));
        }
        index.first_words.push(index.words.len() as u32);
        index.keys.shrink_to_fit();
        index.words.shrink_to_fit();
        index.first_words.shrink_to_fit();
        index
    }

    fn find(&self, key: &str) -> Option<usize> {
        let (mut low, mut high) = (0, self.keys.len());
        while low < high {
            let middle = low + (high - low) / 2;
            match self.keys.get(middle).cmp(key) {
                Ordering::Less => low = middle + 1,
                Ordering::Greater => high = middle,
                Ordering::Equal => return Some(middle),
            }
        }
        None
    }
}

fn is_single_char(word: &str) -> bool {
    word.chars().nth(1).is_none()
}

/// Whether the character is joined in this reading: one the LM may join it in,
/// or one it has standing alone.
fn is_joined_as(lexicon: &Lexicon, character: &str, syllable: &str) -> bool {
    let stands_alone = || {
        let alone = STANDALONE_READINGS.iter().find(|(ch, _)| *ch == character);
        alone.is_some_and(|(_, syllables)| syllables.contains(&syllable))
    };
    lexicon.is_joinable(character, syllable) || stands_alone()
}
