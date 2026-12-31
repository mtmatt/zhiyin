//! A lexicon of a few words, with an n-gram and an LM to go with it.

use std::sync::Arc;

use crate::lexicon::{Lexicon, LexiconData};
use crate::lm_scores::ContextLm;
use crate::ngram::{build_parts, NgramFusion};
use crate::personal::PackWords;
use crate::tuning::Tuning;
use crate::{CharNgramParts, CharNgramTable};

#[path = "../../tests/common/fake_lm.rs"]
mod fake_lm;
#[path = "../../tests/common/mod.rs"]
mod common;

pub use common::TempFolder;
pub use fake_lm::FakeLm;

/// Words, a reading of each and its count.
const WORDS: &[(&str, &str, f64)] = &[
    ("我", "ㄨㄛˇ", 1000.0),
    ("不", "ㄅㄨˋ", 900.0),
    ("會", "ㄏㄨㄟˋ", 600.0),
    ("會", "ㄎㄨㄞˋ", 600.0),
    ("天", "ㄊㄧㄢˉ", 300.0),
    ("見", "ㄐㄧㄢˋ", 200.0),
    ("面", "ㄇㄧㄢˋ", 150.0),
    ("們", "ㄇㄣ˙", 100.0),
    ("明", "ㄇㄧㄥˊ", 100.0),
    ("添", "ㄊㄧㄢˉ", 8.0),
    ("鳴", "ㄇㄧㄥˊ", 5.0),
    ("我們", "ㄨㄛˇ ㄇㄣ˙", 800.0),
    ("不會", "ㄅㄨˋ ㄏㄨㄟˋ", 700.0),
    ("明天", "ㄇㄧㄥˊ ㄊㄧㄢˉ", 500.0),
    ("見面", "ㄐㄧㄢˋ ㄇㄧㄢˋ", 200.0),
    // Whose first LM token is the same.
    ("七", "ㄉㄚˉ", 90.0),
    ("人", "ㄉㄚˉ", 80.0),
    ("倨", "ㄉㄚˉ", 70.0),
    ("前", "ㄉㄚˉ", 60.0),
    ("去", "ㄉㄚˉ", 50.0),
    ("呲", "ㄉㄚˉ", 40.0),
    ("嚗", "ㄉㄚˉ", 30.0),
    ("坎", "ㄉㄚˉ", 20.0),
];

/// Syllables written apart by spaces.
pub fn groups(spaced: &str) -> Vec<String> {
    spaced.split(' ').map(str::to_string).collect()
}

pub fn small_lexicon() -> Lexicon {
    Lexicon::from_data(&small_data()).unwrap()
}

pub fn small_data() -> LexiconData {
    let mut data = LexiconData::default();
    for &(word, reading, count) in WORDS {
        let mut readings = data.readings.get(word).cloned().unwrap_or_default();
        readings.push(groups(reading));
        data.readings.insert(word, readings);
        data.occ.insert(word, count);
    }
    data
}

/// A pack with one word.
pub fn pack(word: &str, reading: &str) -> PackWords {
    let mut words = PackWords::default();
    words
        .readings
        .insert(word.to_string(), vec![groups(reading)]);
    words.occ.insert(word.to_string(), 10);
    words
}

/// An n-gram of the lexicon's characters, those of `likely` by far the likeliest.
pub fn fusion(lexicon: &Lexicon, tuning: &Tuning, likely: &str) -> NgramFusion {
    let mut chars: Vec<u32> = WORDS
        .iter()
        .flat_map(|(w, ..)| w.chars())
        .map(u32::from)
        .collect();
    chars.sort_unstable();
    chars.dedup();
    let count = |&code: &u32| {
        let is_likely = likely.chars().any(|ch| u32::from(ch) == code);
        if is_likely {
            10_000
        } else {
            1
        }
    };
    let char_counts: Vec<u32> = chars.iter().map(count).collect();
    let table = CharNgramTable::from_parts(&CharNgramParts {
        chars: &chars,
        char_counts: &char_counts,
        histories: &[],
        starts: &[0],
        nexts: &[],
        next_counts: &[],
        backoff: 0.4,
        unseen_count: 0.5,
    });
    let parts = build_parts(Arc::new(table.unwrap()), lexicon, tuning);
    NgramFusion::new(parts, lexicon)
}
