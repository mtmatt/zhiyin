//! The words that toneless keys spell whole, for `LmJoiner::dag_join`.

use std::cmp::Ordering;

use super::MAX_PIECE;
use crate::lexicon::Lexicon;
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
pub(super) struct WholeSyllableIndex {
    /// Sorted, each once.
    keys: Strings,
    /// `words[first_words[i]..first_words[i + 1]]` are those of `keys[i]`.
    words: Strings,
    first_words: Vec<u32>,
    longest: usize,
}

impl WholeSyllableIndex {
    /// Of the lexicon's words and the learned phrases of up to [`MAX_PIECE`]
    /// characters, and the packs' of any length.
    pub(super) fn new(lexicon: &Lexicon, personal: &PersonalModel) -> Self {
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

    pub(super) fn contains(&self, key: &str) -> bool {
        self.find(key).is_some()
    }

    /// The words whose whole syllables `key` spells.
    pub(super) fn words(&self, key: &str) -> impl Iterator<Item = &str> {
        let words = self.find(key).map_or(0..0, |place| {
            self.first_words[place] as usize..self.first_words[place + 1] as usize
        });
        words.map(|place| self.words.get(place))
    }

    /// The symbols of the longest key.
    pub(super) fn longest(&self) -> usize {
        self.longest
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
