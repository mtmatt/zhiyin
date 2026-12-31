//! The native lexicon against the Python engine's, on the real data: the file
//! `tools/export_lexicon.py` writes, and the answers `lexicon_trace.py` records.
//!
//! Needs the lexicon data (`ZHIYIN_DATA`, else `data/` of this checkout or of
//! the main one, for a worktree) and a Python that can import the engine
//! (`ZHIYIN_PYTHON`, else `.venv` of the same checkouts). Without either it says
//! so and passes.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Deserialize;
use zhiyin_core::lexicon::{load_lexicon, zylx, Lexicon};
use zhiyin_core::packs::{load_packs, PackPaths};
use zhiyin_core::personal::{PackWords, PersonalModel};

type Readings = Vec<Vec<String>>;

#[derive(Deserialize)]
struct Trace {
    whole: Whole,
    personal: HashMap<String, i64>,
    packs: Vec<String>,
    /// Word -> (count, readings).
    made_up: HashMap<String, (i64, Readings)>,
    forgotten: Vec<String>,
    stages: Vec<Stage>,
}

/// What is judged by the whole lexicon.
#[derive(Deserialize)]
struct Whole {
    words: Vec<String>,
    syllables: Vec<String>,
    syllable_subseqs: Vec<String>,
    joinable: Vec<(String, String)>,
    /// (character, syllable, whether it is in use).
    in_use: Vec<(String, String, bool)>,
    /// First symbol -> [(character, count)].
    leads: HashMap<char, Vec<(char, String)>>,
}

#[derive(Deserialize)]
struct Stage {
    matches: Vec<Matches>,
    readings: Vec<WordAnswers>,
    compared: Vec<Compared>,
    texts: Vec<TextAnswers>,
    max_word_symbols: usize,
    phrases: Vec<String>,
}

// These are JSON arrays, in the order of the fields; `f64`s are their bits in hex.

#[derive(Deserialize)]
struct Matches {
    groups: Vec<String>,
    has_pack_word_like: bool,
    /// (word, quality, score).
    matches: Vec<(String, u8, String)>,
}

#[derive(Deserialize)]
struct WordAnswers {
    word: String,
    readings: Readings,
    readings_by_use: Readings,
    occ: String,
    contained: bool,
    offered: bool,
    pack_bonus: String,
}

#[derive(Deserialize)]
struct Compared {
    groups: Vec<String>,
    word: String,
    spells: bool,
    share_spelled: String,
    reads_as: bool,
    reads_as_toned: bool,
}

#[derive(Deserialize)]
struct TextAnswers {
    text: String,
    segmented: Vec<String>,
    cut: Vec<String>,
    pack_bonus: String,
}

fn bits(number: f64) -> String {
    format!("{:016x}", number.to_bits())
}

/// This checkout and, if it is a worktree, the main one.
fn checkouts() -> Vec<PathBuf> {
    let here = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let git = Command::new("git")
        .arg("-C")
        .arg(&here)
        .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
        .output();
    let main = git
        .ok()
        .and_then(|found| String::from_utf8(found.stdout).ok())
        .and_then(|folder| Some(Path::new(folder.trim()).parent()?.to_path_buf()));
    [here].into_iter().chain(main).collect()
}

/// The path in the first checkout that has it.
fn find_in_checkouts(path: &str) -> Option<PathBuf> {
    checkouts()
        .into_iter()
        .map(|checkout| checkout.join(path))
        .find(|found| found.exists())
}

/// The folder with the lexicon's text files.
fn find_data() -> Option<PathBuf> {
    if let Some(data) = env::var_os("ZHIYIN_DATA") {
        return Some(PathBuf::from(data));
    }
    let base = find_in_checkouts("data/mcbopomofo/phrase.occ")?;
    Some(base.ancestors().nth(2)?.to_path_buf())
}

/// A folder deleted when the test ends, however it does.
struct TempFolder(PathBuf);

impl Drop for TempFolder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn the_native_lexicon_answers_like_the_python_one() {
    let Some(data) = find_data() else {
        eprintln!("skipped: the lexicon data is not installed");
        return;
    };
    let python = env::var_os("ZHIYIN_PYTHON")
        .map(PathBuf::from)
        .or_else(|| find_in_checkouts(".venv/bin/python"));
    let Some(python) = python else {
        eprintln!("skipped: there is no Python environment for the engine");
        return;
    };

    let folder = env::temp_dir().join(format!("zhiyin_lexicon_parity_{}", std::process::id()));
    fs::create_dir_all(&folder).unwrap();
    let folder = TempFolder(folder);
    let exported = folder.0.join("lexicon.zylex");
    let trace = folder.0.join("trace.json");
    let mut tracing = Command::new(python)
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/lexicon_trace.py"))
        .args([&exported, &trace])
        .env("ZHIYIN_DATA", &data)
        .spawn()
        .unwrap();
    // Meanwhile, as both take a few seconds.
    let from_text = zylx::encode(&load_lexicon(&data, None, None).unwrap()).unwrap();
    assert!(tracing.wait().unwrap().success(), "lexicon_trace.py failed");
    let trace: Trace = serde_json::from_str(&fs::read_to_string(&trace).unwrap()).unwrap();

    assert!(
        from_text == fs::read(&exported).unwrap(),
        "the exported file is not what the text files give here"
    );
    replay(Lexicon::from_mmap(&exported).unwrap(), &trace);
}

fn replay(mut lexicon: Lexicon, trace: &Trace) {
    check_whole(&lexicon, &trace.whole);

    let mut personal = PersonalModel::in_memory();
    personal.own.uni = trace.personal.clone();
    personal.re_sum();
    let [with_phrases, with_packs, packs_off] = &trace.stages[..] else {
        panic!("the trace has {} stages", trace.stages.len());
    };

    lexicon.index_learned_phrases(&personal);
    check(&lexicon, &personal, with_phrases);

    let builtin = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packs");
    let no_user_packs = Path::new("/nonexistent");
    let mut words = load_packs(&PackPaths::new(builtin, no_user_packs), &trace.packs);
    for (word, (count, readings)) in &trace.made_up {
        words.readings.insert(word.clone(), readings.clone());
        words.occ.insert(word.clone(), *count);
    }
    lexicon.use_packs(&words, &personal);
    check(&lexicon, &personal, with_packs);

    lexicon.use_packs(&PackWords::default(), &personal);
    for phrase in &trace.forgotten {
        personal.own.uni.remove(phrase);
    }
    personal.re_sum();
    lexicon.drop_forgotten_phrases(&personal);
    check(&lexicon, &personal, packs_off);
}

fn check_whole(lexicon: &Lexicon, expected: &Whole) {
    assert!(lexicon.words().eq(expected.words.iter()), "words()");

    let mut syllables: Vec<&String> = lexicon.syllables().iter().collect();
    syllables.sort();
    assert!(syllables.into_iter().eq(&expected.syllables), "syllables()");
    let mut subseqs: Vec<&String> = lexicon.syllable_subseqs().iter().collect();
    subseqs.sort();
    assert!(
        subseqs.into_iter().eq(&expected.syllable_subseqs),
        "syllable_subseqs()"
    );

    let mut joinable = Vec::new();
    for (character, syllable, in_use) in &expected.in_use {
        let found = lexicon.reading_in_use(character, syllable);
        assert_eq!(found, *in_use, "{character} read {syllable}");
        if lexicon.is_joinable(character, syllable) {
            joinable.push((character.clone(), syllable.clone()));
        }
    }
    joinable.sort();
    assert_eq!(joinable, expected.joinable);

    assert_eq!(lexicon.lead_symbols().len(), expected.leads.len());
    for (&symbol, expected) in &expected.leads {
        let leads = lexicon.leads(symbol);
        let leads: Vec<(char, String)> = leads.iter().map(|&(c, n)| (c, bits(n))).collect();
        assert_eq!(&leads, expected, "leads({symbol})");
    }
}

fn check(lexicon: &Lexicon, personal: &PersonalModel, stage: &Stage) {
    assert!(lexicon.phrases().eq(stage.phrases.iter()), "phrases()");
    assert_eq!(lexicon.max_word_symbols(), stage.max_word_symbols);

    for expected in &stage.matches {
        let groups = &expected.groups;
        let has_pack_word_like = lexicon.has_pack_word_like(groups);
        assert_eq!(
            has_pack_word_like, expected.has_pack_word_like,
            "{groups:?}"
        );
        for _remembered in [false, true] {
            let matches: Vec<(String, u8, String)> = lexicon
                .match_groups(personal, groups)
                .iter()
                .map(|found| (found.word.to_string(), found.quality, bits(found.score)))
                .collect();
            assert_eq!(matches, expected.matches, "{groups:?}");
        }
    }
    for expected in &stage.readings {
        let word = &expected.word;
        assert_eq!(lexicon.readings_of(word), expected.readings, "{word}");
        assert_eq!(
            lexicon.readings_by_use(word),
            expected.readings_by_use,
            "{word}"
        );
        assert_eq!(bits(lexicon.occ(word)), expected.occ, "{word}");
        assert_eq!(lexicon.contains(word), expected.contained, "{word}");
        assert_eq!(lexicon.is_offered(word), expected.offered, "{word}");
        let pack_bonus = lexicon.pack_bonus(word).unwrap_or(0.0);
        assert_eq!(bits(pack_bonus), expected.pack_bonus, "{word}");
    }
    for expected in &stage.compared {
        let (groups, word) = (&expected.groups, &expected.word);
        let asked = format!("{groups:?} for {word}");
        let share_spelled = bits(lexicon.share_spelled(groups, word));
        assert_eq!(lexicon.spells(groups, word), expected.spells, "{asked}");
        assert_eq!(share_spelled, expected.share_spelled, "{asked}");
        assert_eq!(lexicon.reads_as(groups, word), expected.reads_as, "{asked}");
        assert_eq!(
            lexicon.reads_as_toned(groups, word),
            expected.reads_as_toned,
            "{asked}"
        );
    }
    for expected in &stage.texts {
        let text = &expected.text;
        assert_eq!(lexicon.segment(text), expected.segmented, "{text}");
        assert_eq!(lexicon.cut(text), expected.cut, "{text}");
        assert_eq!(
            bits(lexicon.pack_bonus_in(text)),
            expected.pack_bonus,
            "{text}"
        );
    }
}
