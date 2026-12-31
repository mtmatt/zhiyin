//! The lexicon's text files (`collision_stats.load_occ`, `load_readings`) and
//! how they are merged (`lexicon.load_lexicon`).

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::Path;

use crate::tuning::Tuning;
use crate::zhuyin::{is_cjk, normalize_syllable};

/// Multi-character words whose 那 is genuinely read in the third tone.
const NA_THIRD_EXCEPTIONS: [&str; 4] = ["那怕", "那怕是", "那能", "那堪"];

/// One syllable per character, each ending in its tone mark.
pub type OwnedReading = Vec<String>;

/// A map from words that, like a Python dict, iterates in insertion order:
/// words the engine cannot tell apart are offered in that order.
#[derive(Debug, Clone)]
pub struct WordMap<V> {
    entries: Vec<(String, V)>,
    positions: HashMap<String, usize>,
}

impl<V> Default for WordMap<V> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            positions: HashMap::new(),
        }
    }
}

impl<V> WordMap<V> {
    pub fn get(&self, word: &str) -> Option<&V> {
        self.positions.get(word).map(|&at| &self.entries[at].1)
    }

    pub fn contains(&self, word: &str) -> bool {
        self.positions.contains_key(word)
    }

    /// Set the word's value; a word already there keeps its place.
    pub fn insert(&mut self, word: &str, value: V) {
        match self.positions.get(word) {
            Some(&at) => self.entries[at].1 = value,
            None => {
                self.positions.insert(word.to_string(), self.entries.len());
                self.entries.push((word.to_string(), value));
            }
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &V)> {
        self.entries
            .iter()
            .map(|(word, value)| (word.as_str(), value))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl WordMap<Vec<OwnedReading>> {
    /// Add one more reading of the word, unless it has it.
    fn add_reading(&mut self, word: &str, reading: OwnedReading) {
        match self.positions.get(word) {
            Some(&at) => {
                let known = &mut self.entries[at].1;
                if !known.contains(&reading) {
                    known.push(reading);
                }
            }
            None => self.insert(word, vec![reading]),
        }
    }
}

/// The merged text lexicon: what `lexicon.load_lexicon` returns.
#[derive(Debug, Clone, Default)]
pub struct LexiconData {
    pub occ: WordMap<f64>,
    pub readings: WordMap<Vec<OwnedReading>>,
}

/// Exact port of `collision_stats.load_occ`: "word count" lines, others skipped.
pub fn load_occ(path: &Path) -> io::Result<WordMap<i64>> {
    let mut occ = WordMap::default();
    for line in fs::read_to_string(path)?.lines() {
        let mut columns = line.split_whitespace();
        let (Some(word), Some(count)) = (columns.next(), columns.next()) else {
            continue;
        };
        if let Ok(count) = count.parse() {
            occ.insert(word, count);
        }
    }
    Ok(occ)
}

/// Exact port of `collision_stats.load_readings`: each word's readings in file
/// order, from "word syllable syllable ..." lines and, for characters, from
/// the first two columns of `base_path`.
pub fn load_readings(
    mappings_path: &Path,
    base_path: Option<&Path>,
) -> io::Result<WordMap<Vec<OwnedReading>>> {
    let mut readings = WordMap::default();
    for line in fs::read_to_string(mappings_path)?.lines() {
        let mut columns = line.split_whitespace();
        if let Some(word) = columns.next() {
            add_line(&mut readings, word, columns);
        }
    }
    if let Some(base_path) = base_path {
        for line in fs::read_to_string(base_path)?.lines() {
            let mut columns = line.split_whitespace();
            if let Some(character) = columns.next().filter(|word| word.chars().count() == 1) {
                add_line(&mut readings, character, columns.take(1));
            }
        }
    }
    Ok(readings)
}

/// Add the reading that `syllables` spell, if they are one per CJK character.
fn add_line<'a>(
    readings: &mut WordMap<Vec<OwnedReading>>,
    word: &str,
    syllables: impl Iterator<Item = &'a str>,
) {
    let Some(reading) = syllables
        .map(normalize_syllable)
        .collect::<Option<OwnedReading>>()
    else {
        return;
    };
    if reading.len() == word.chars().count() && word.chars().all(is_cjk) {
        readings.add_reading(word, reading);
    }
}

/// Exact port of `lexicon.load_lexicon`. `data` is the folder holding
/// `mcbopomofo/` and, optionally, `corpora/ptt/` and `corpora/domain/`;
/// `None` weights are the tuned ones.
pub fn load_lexicon(
    data: &Path,
    modern_weight: Option<f64>,
    domain_weight: Option<f64>,
) -> io::Result<LexiconData> {
    let tuning = Tuning::default();
    let base = data.join("mcbopomofo");
    let mut occ = WordMap::default();
    for (word, &count) in load_occ(&base.join("phrase.occ"))?.iter() {
        occ.insert(word, count as f64);
    }
    let mut lexicon = LexiconData {
        occ,
        readings: load_readings(
            &base.join("BPMFMappings.txt"),
            Some(&base.join("BPMFBase.txt")),
        )?,
    };

    let modern = modern_weight.unwrap_or(tuning.modern_weight);
    if modern > 0.0 {
        lexicon.merge_modern(&data.join("corpora").join("ptt"), modern)?;
    }
    let modern_turned_off = modern_weight.is_some_and(|weight| weight <= 0.0);
    let domain = domain_weight.unwrap_or(if modern_turned_off {
        0.0
    } else {
        tuning.domain_weight
    });
    if domain > 0.0 {
        lexicon.merge_domain(&data.join("corpora").join("domain"), domain)?;
    }
    lexicon.normalize_na();
    Ok(lexicon)
}

impl LexiconData {
    /// Add the counts of modern writing, scaled to the same total, and its new
    /// words, when `folder` holds both files.
    fn merge_modern(&mut self, folder: &Path, weight: f64) -> io::Result<()> {
        let (words, counts) = (folder.join("lexicon.txt"), folder.join("counts.occ"));
        if !words.exists() || !counts.exists() {
            return Ok(());
        }
        self.add_new_words(&words)?;
        let modern = load_occ(&counts)?;
        let base_total: f64 = self.occ.iter().map(|(_, &count)| count.max(0.0)).sum();
        let modern_total: i64 = modern.iter().map(|(_, &count)| count).sum();
        let scale = weight * base_total / modern_total.max(1) as f64;
        for (word, &count) in modern.iter() {
            let known = self.occ.get(word).copied().unwrap_or(0.0);
            self.occ.insert(word, known + count as f64 * scale);
        }
        Ok(())
    }

    /// Add the domain terminology that neither the base nor the modern words
    /// have, when `folder` holds both files.
    fn merge_domain(&mut self, folder: &Path, weight: f64) -> io::Result<()> {
        let (words, counts) = (folder.join("lexicon.txt"), folder.join("counts.occ"));
        if !words.exists() || !counts.exists() {
            return Ok(());
        }
        self.add_new_words(&words)?;
        for (word, &count) in load_occ(&counts)?.iter() {
            if !self.occ.contains(word) {
                self.occ.insert(word, count as f64 * weight);
            }
        }
        Ok(())
    }

    fn add_new_words(&mut self, path: &Path) -> io::Result<()> {
        for (word, readings) in load_readings(path, None)?.entries {
            if !self.readings.contains(&word) {
                self.readings.insert(&word, readings);
            }
        }
        Ok(())
    }

    /// Drop the archaic third-tone readings (ㄋㄚˇ/ㄋㄟˇ) of 那 in longer words
    /// (那個, 那邊); where a word has no other (記得那時), give it the fourth
    /// tone instead. Typing the third tone then prefers 哪.
    fn normalize_na(&mut self) {
        for (word, readings) in &mut self.readings.entries {
            let characters: Vec<char> = word.chars().collect();
            if characters.len() < 2
                || !characters.contains(&'那')
                || NA_THIRD_EXCEPTIONS.contains(&word.as_str())
            {
                continue;
            }
            let reads_na_third = |reading: &OwnedReading| {
                characters
                    .iter()
                    .zip(reading)
                    .any(|(&character, syllable)| {
                        character == '那' && fourth_tone_na(syllable).is_some()
                    })
            };
            if readings.iter().any(|reading| !reads_na_third(reading)) {
                readings.retain(|reading| !reads_na_third(reading));
                continue;
            }
            let mut normalized: Vec<OwnedReading> = Vec::new();
            for reading in readings.iter() {
                let fourth: OwnedReading = characters
                    .iter()
                    .zip(reading)
                    .map(|(&character, syllable)| match fourth_tone_na(syllable) {
                        Some(fourth) if character == '那' => fourth.to_string(),
                        _ => syllable.clone(),
                    })
                    .collect();
                if !normalized.contains(&fourth) {
                    normalized.push(fourth);
                }
            }
            *readings = normalized;
        }
    }
}

/// The modern reading of 那 for its archaic third-tone ones, else `None`.
fn fourth_tone_na(syllable: &str) -> Option<&'static str> {
    match syllable {
        "ㄋㄚˇ" => Some("ㄋㄚˋ"),
        "ㄋㄟˇ" => Some("ㄋㄟˋ"),
        _ => None,
    }
}
