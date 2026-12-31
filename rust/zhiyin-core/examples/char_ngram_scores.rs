//! What `char_ngram` finds for the queries in a JSON file, as JSON on stdout:
//! the Rust side of tests/test_core_ngram_parity.py, which describes both.
//!
//! Usage: char_ngram_scores <queries.json>

use std::error::Error;
use std::sync::Arc;

use serde::Deserialize;
use serde_json::{json, Value};
use zhiyin_core::char_ngram::{
    CharNgramTable, PrefixLattice, PrefixLatticeConfig, ScoredText, SyllableLattice,
    SyllableLatticeConfig,
};

#[derive(Deserialize)]
struct Queries {
    /// The ZYNG0001 file.
    table: String,
    /// The lattices' characters, each with a syllable.
    chars: Vec<(char, String)>,
    per_syllable: usize,
    but_last_per_first: usize,
    syllable_beam: usize,
    per_whole: usize,
    per_first: usize,
    prefix_beam: usize,
    log_first: f64,
    log_whole: f64,
    counts: Vec<String>,
    /// (text, left)
    logps: Vec<(String, String)>,
    /// (left, typed), asked of both lattices
    typed: Vec<(String, String)>,
    k: usize,
}

fn as_pairs(found: Vec<ScoredText>) -> Vec<(f64, String)> {
    found
        .into_iter()
        .map(|best| (best.score, best.text))
        .collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: char_ngram_scores <queries.json>")?;
    let queries: Queries = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let ngram = Arc::new(CharNgramTable::from_mmap_file(&queries.table)?);
    let chars = || {
        queries
            .chars
            .iter()
            .map(|(ch, syllable)| (*ch, syllable.as_str()))
    };
    let mut syllables = SyllableLattice::new(
        ngram.clone(),
        chars(),
        SyllableLatticeConfig {
            per_syllable: queries.per_syllable,
            per_first: queries.but_last_per_first,
            beam: queries.syllable_beam,
        },
    );
    let mut prefixes = PrefixLattice::new(
        ngram.clone(),
        chars(),
        PrefixLatticeConfig {
            per_whole: queries.per_whole,
            per_first: queries.per_first,
            beam: queries.prefix_beam,
            log_first: queries.log_first,
            log_whole: queries.log_whole,
        },
    );

    let counts: Vec<Option<u32>> = queries
        .counts
        .iter()
        .map(|text| ngram.count(text))
        .collect();
    let logps: Vec<f64> = queries
        .logps
        .iter()
        .map(|(text, left)| ngram.logp(text, left))
        .collect();
    let lattices: Vec<Value> = queries
        .typed
        .iter()
        .map(|(left, typed)| {
            syllables.set_left(left);
            prefixes.set_left(left);
            json!({
                "syllable": as_pairs(syllables.nbest(typed, queries.k)),
                "but_last": as_pairs(syllables.nbest_but_last(typed, queries.k)),
                "prefix": as_pairs(prefixes.nbest(typed, queries.k)),
            })
        })
        .collect();
    println!(
        "{}",
        json!({ "counts": counts, "logps": logps, "lattices": lattices })
    );
    Ok(())
}
