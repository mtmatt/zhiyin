//! The native ranking against the Python engine's, on the real data and made-up
//! inputs: `ranking_trace.py` records what the Python one was given and what it
//! made of it. The LM is [`FakeLm`], the same in both, so this needs no model.
//!
//! Needs what `lexicon_parity.rs` does, and the n-gram
//! (`corpora/ptt/char3.pkl` in the data). Without them it says so and passes.

mod common;

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Mutex;
use std::thread;

use common::{bits, find_sources, Sources, TempFolder};
use serde::Deserialize;
use zhiyin_core::lexicon::{load_lexicon, zylx, Lexicon};
use zhiyin_core::lm_scores::{ContextLm, LmScores};
use zhiyin_core::ngram::{load_parts, NgramFusion, NgramLexicon};
use zhiyin_core::packs::{load_packs, PackPaths};
use zhiyin_core::personal::{with_custom_words, LexiconView, PersonalModel};
use zhiyin_core::ranking::{
    rank, warmup_polish_tables, PolishCharTables, RankConfig, RankInput, RescueJoins,
};
use zhiyin_core::reorder::ReorderTables;
use zhiyin_core::session::{CopiedWords, OnScreenWords, RecentWords, SessionLexicon};
use zhiyin_core::tuning::Tuning;
use zhiyin_core::typing_model::TypingLexicon;
use zhiyin_core::v03_ranker::{V03Lexicon, V03Ranker};
use zhiyin_lm::backend::{EvalBase, TrimLevel};

const FOREVER: f64 = 1e9;
const THREADS: usize = 4;

/// The rankings under one setting of `ranking_trace.py`.
#[derive(Deserialize)]
struct Setting {
    name: String,
    tuning: HashMap<String, serde_json::Value>,
    has_lm: bool,
    has_commit: bool,
    has_ngram: bool,
    packs: Vec<String>,
    top_k: usize,
    exact_top: Option<usize>,
    prefix_budget: Option<usize>,
    swaps: bool,
    fuzzy: bool,
    uni: HashMap<String, i64>,
    /// (previous word, word, count).
    bi: Vec<(String, String, i64)>,
    picks: HashMap<String, HashMap<String, i64>>,
    custom: HashMap<String, Vec<Vec<String>>>,
    blocked: Vec<String>,
    recent: Vec<String>,
    screen: String,
    copied: String,
    copied_words: Vec<String>,
    rankings: Vec<Expected>,
}

/// One ranking. Scores are the bits of `f64`s in hex.
#[derive(Deserialize)]
struct Expected {
    context: String,
    after: String,
    prev: Option<String>,
    symbols: String,
    /// Whether what the LM said for the ranking before is forgotten.
    is_new_context: bool,
    /// Of [`FakeLm`], after `context`.
    seed: u32,
    /// In the order found.
    costs: Vec<(String, i32)>,
    pieces: HashMap<String, Vec<String>>,
    abbreviated: bool,
    copy_scores: HashMap<String, String>,
    /// The token prefixes the search for the candidates evaluated.
    evaluated: Vec<Vec<u32>>,
    /// The joins the rescues asked for, in order.
    by_frequency: VecDeque<Join>,
    by_lm: VecDeque<LmJoin>,

    ranked: Vec<String>,
    scored: usize,
    /// `LmScores::exact` after it.
    exact: HashMap<String, String>,
}

/// (groups, texts).
type Join = (Vec<String>, Vec<(String, i32)>);

/// (groups, beam, keep, whole, texts).
type LmJoin = (Vec<String>, usize, usize, bool, Vec<(String, i32)>);

// ---------------------------------------------------------------- the LM

const VOCAB: u32 = 1024;
const COMMIT: u32 = 1;

fn fold(seed: u32, values: impl IntoIterator<Item = u32>) -> u32 {
    values
        .into_iter()
        .fold(seed, |seed, value| seed.wrapping_mul(1_000_003) ^ value)
}

/// `FakeLM` of `ranking_trace.py`.
struct FakeLm {
    seed: u32,
    last_lp: Vec<f32>,
    evaluated: HashSet<Vec<u32>>,
    commit_token_id: Option<u32>,
}

impl FakeLm {
    fn new(commit_token_id: Option<u32>) -> Self {
        Self {
            seed: 0,
            last_lp: Vec::new(),
            evaluated: HashSet::new(),
            commit_token_id,
        }
    }

    /// Be after the context that gives `seed`.
    fn set_seed(&mut self, seed: u32) {
        self.seed = seed;
        self.last_lp = (0..VOCAB).map(|token| self.logp(&[], token)).collect();
    }

    fn logp(&self, prefix: &[u32], token: u32) -> f32 {
        let seed = fold(self.seed, prefix.iter().copied());
        let hashed = (u64::from(token) * 2_654_435_761) ^ u64::from(seed);
        let hashed = hashed.wrapping_mul(2_246_822_519) & 0xFFFF_FFFF;
        let step = ((hashed >> 20) % 64) as f32;
        -(step * step) / 320.0 - 0.0625
    }

    fn evaluate(&mut self, prefix: &[u32]) {
        for end in 1..=prefix.len() {
            self.evaluated.insert(prefix[..end].to_vec());
        }
    }
}

impl ContextLm for FakeLm {
    fn commit_token_id(&self) -> Option<u32> {
        self.commit_token_id
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        let codes: Vec<u32> = text.chars().map(u32::from).collect();
        let mut ids = Vec::new();
        let mut i = 0;
        while i < codes.len() {
            let code = codes[i];
            let pair = codes.get(i + 1).map(|next| code * 31 + next);
            if let Some(pair) = pair.filter(|pair| pair.is_multiple_of(5)) {
                ids.push(2 + pair % (VOCAB - 2));
                i += 2;
                continue;
            }
            if code.is_multiple_of(11) {
                ids.push(2 + code / 3 % (VOCAB - 2));
            }
            ids.push(2 + code % (VOCAB - 2));
            i += 1;
        }
        ids
    }

    fn encode_cand(&self, phrase: &str) -> Vec<u32> {
        self.encode(phrase)
    }

    fn first_token(&mut self, phrases: &[&str]) -> Result<(Vec<f64>, Vec<usize>), String> {
        let ids = phrases.iter().map(|phrase| self.encode(phrase));
        let firsts = ids.map(|ids| (f64::from(self.last_lp[ids[0] as usize]), ids.len()));
        Ok(firsts.unzip())
    }

    fn partial_score(&mut self, phrase: &str, commit_weight: f64) -> Option<(f64, bool)> {
        let ids = self.encode(phrase);
        let mut score = f64::from(self.last_lp[ids[0] as usize]);
        let mut is_exact = true;
        for end in 1..ids.len() {
            match self.prefix_lp_at(&ids[..end], ids[end], EvalBase::Current) {
                Some(logp) => score += f64::from(logp),
                None => is_exact = false,
            }
        }
        if let (Some(commit), true) = (self.commit_token_id, commit_weight != 0.0) {
            match self.prefix_lp_at(&ids, commit, EvalBase::Current) {
                Some(logp) => score += commit_weight * f64::from(logp),
                None => is_exact = false,
            }
        }
        Some((score, is_exact))
    }

    fn score_tree(&mut self, phrases: &[&str], commit_weight: f64) -> Result<Vec<f64>, String> {
        let has_commit = commit_weight != 0.0 && self.commit_token_id.is_some();
        let mut scores = Vec::new();
        for phrase in phrases {
            let ids = self.encode(phrase);
            let end = if has_commit { ids.len() } else { ids.len() - 1 };
            self.evaluate(&ids[..end]);
            scores.extend(self.partial_score(phrase, commit_weight));
        }
        Ok(scores.into_iter().map(|(score, _)| score).collect())
    }

    fn score_cached(&mut self, phrases: &[&str]) -> Result<Vec<f64>, String> {
        let scores = phrases.iter().filter_map(|p| self.partial_score(p, 0.0));
        Ok(scores.map(|(score, _)| score).collect())
    }

    fn eval_prefixes(&mut self, prefixes: &[Vec<u32>], _: EvalBase) -> Result<usize, String> {
        prefixes.iter().for_each(|prefix| self.evaluate(prefix));
        Ok(prefixes.len())
    }

    fn last_lp(&self) -> Option<&[f32]> {
        Some(&self.last_lp)
    }

    fn prefix_lp_at(&self, prefix: &[u32], token: u32, base: EvalBase) -> Option<f32> {
        self.has_prefix(prefix, base)
            .then(|| self.logp(prefix, token))
    }

    fn has_prefix(&self, prefix: &[u32], _: EvalBase) -> bool {
        self.evaluated.contains(prefix)
    }

    fn clear_prefix_cache(&mut self) {
        self.evaluated.clear();
    }

    // It heals no tail, and ranking feeds it nothing.
    fn set_tail_healing(&mut self, _: bool) {}
    fn tail_heal_active(&mut self) -> bool {
        false
    }
    fn healed_cand(&mut self, phrase: &str) -> (bool, Vec<u32>) {
        (false, self.encode(phrase))
    }
    fn pending_space(&self) -> bool {
        false
    }
    fn space_logz(&self) -> f64 {
        0.0
    }
    fn prev_last_lp(&self) -> Option<&[f32]> {
        None
    }
    fn reset_text(&mut self, _: &str) -> Result<(), String> {
        unreachable!()
    }
    fn feed_text(&mut self, _: &str) -> Result<(), String> {
        unreachable!()
    }
    fn trim(&mut self, _: TrimLevel) {
        unreachable!()
    }
    fn precompute_tokens(&mut self, _: &[u32]) -> Result<usize, String> {
        unreachable!()
    }
}

// ---------------------------------------------------------------- the lexicon

/// The lexicon as each module reads it.
struct AnyLexicon<'a>(&'a Lexicon);

impl AnyLexicon<'_> {
    fn syllables_of(&self, ch: char) -> Vec<String> {
        let readings = self.0.readings_of(ch.encode_utf8(&mut [0; 4]));
        readings.iter().map(|reading| reading.concat()).collect()
    }

    fn single_chars(&self) -> impl Iterator<Item = char> + '_ {
        self.0.words().filter_map(|word| {
            let mut chars = word.chars();
            chars.next().filter(|_| chars.next().is_none())
        })
    }
}

impl TypingLexicon for AnyLexicon<'_> {
    fn readings_version(&self) -> u64 {
        self.0.readings_version()
    }

    fn readings_of_word(&self, word: &str) -> &[Vec<String>] {
        LexiconView::word_readings(self.0, word).unwrap_or(&[])
    }

    fn single_char_readings(&self) -> Vec<(char, Vec<String>)> {
        self.single_chars()
            .map(|ch| (ch, self.syllables_of(ch)))
            .collect()
    }

    fn reading_use_for(&self, ch: char, syllable: &str) -> f64 {
        let uses = self.0.reading_use(ch.encode_utf8(&mut [0; 4]));
        let found = uses.iter().find(|(read, _)| *read == syllable);
        found.map_or(0.0, |&(_, count)| count)
    }

    fn reading_use_total(&self, ch: char) -> f64 {
        let uses = self.0.reading_use(ch.encode_utf8(&mut [0; 4]));
        uses.iter().map(|(_, count)| count).sum()
    }

    fn cut(&self, text: &str) -> Vec<String> {
        self.0.cut(text)
    }
}

impl NgramLexicon for AnyLexicon<'_> {
    fn reading_in_use(&self, ch: char, syllable: &str) -> bool {
        self.0.reading_in_use(ch.encode_utf8(&mut [0; 4]), syllable)
    }
}

impl V03Lexicon for AnyLexicon<'_> {
    fn readings(&self, word: &str) -> Option<&[Vec<String>]> {
        LexiconView::word_readings(self.0, word)
    }

    fn is_syllable(&self, toneless_syllable: &str) -> bool {
        self.0.syllables().contains(toneless_syllable)
    }

    fn cut(&self, text: &str) -> Vec<String> {
        self.0.cut(text)
    }
}

impl SessionLexicon for AnyLexicon<'_> {
    fn occ(&self, word: &str) -> f64 {
        self.0.occ(word)
    }

    fn word_readings(&self, word: &str) -> Option<&[Vec<String>]> {
        LexiconView::word_readings(self.0, word)
    }

    fn readings_by_use(&self, word: &str) -> Vec<Vec<String>> {
        LexiconView::readings_by_use(self.0, word)
    }

    fn leads_for(&self, symbol: char) -> Vec<(char, f64)> {
        self.0.leads(symbol)
    }

    fn is_phrase(&self, word: &str) -> bool {
        self.0.is_phrase(word)
    }

    fn add_phrase(&mut self, _: &str, _: &[String]) {
        unreachable!()
    }
    fn remove_phrase(&mut self, _: &str) {
        unreachable!()
    }
    fn counts_changed(&mut self, _: &[String]) {
        unreachable!()
    }
}

fn reorder_tables(lexicon: &Lexicon) -> ReorderTables {
    let any = AnyLexicon(lexicon);
    let toned: Vec<String> = any
        .single_chars()
        .filter(|ch| zhiyin_core::cp950::is_traditional(ch.encode_utf8(&mut [0; 4])))
        .flat_map(|ch| any.syllables_of(ch))
        .collect();
    ReorderTables::new(
        toned.iter().map(String::as_str),
        lexicon.syllables().iter().map(String::as_str),
    )
}

// ---------------------------------------------------------------- the test

/// The joins the Python rescues got, for the same questions in the same order.
struct RecordedJoins {
    by_frequency: VecDeque<Join>,
    by_lm: VecDeque<LmJoin>,
}

impl RescueJoins for RecordedJoins {
    fn by_frequency(&mut self, groups: &[String]) -> Vec<(String, i32)> {
        let (asked, joined) = self.by_frequency.pop_front().expect("one join too many");
        assert_eq!(groups, asked);
        joined
    }

    fn led_by_lm(
        &mut self,
        _: &mut dyn ContextLm,
        groups: &[String],
        beam: usize,
        keep: usize,
        whole: bool,
    ) -> Vec<(String, i32)> {
        let (asked, its_beam, its_keep, its_whole, joined) =
            self.by_lm.pop_front().expect("one join by the LM too many");
        assert_eq!(
            (groups, beam, keep, whole),
            (&asked[..], its_beam, its_keep, its_whole)
        );
        joined
    }
}

/// What does not change with the setting.
struct Shared<'a> {
    lexicon: &'a Path,
    ngram: &'a Path,
    v03_models: &'a Path,
    polish_tables: PolishCharTables,
    reorder_tables: ReorderTables,
}

#[test]
fn the_native_ranking_orders_like_the_python_one() {
    let Some(Sources { data, python }) = find_sources() else {
        return;
    };
    if !data.join("corpora/ptt/char3.pkl").exists() {
        eprintln!("skipped: the character n-gram is not built");
        return;
    }
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    let folder = TempFolder::new("zhiyin_ranking_parity");
    let ngram = folder.0.join("char3.zyng");
    let trace = folder.0.join("trace.json");
    let tracing = Command::new(python)
        .arg(here.join("tests/ranking_trace.py"))
        .args([&ngram, &trace])
        .env("ZHIYIN_DATA", &data)
        .status();
    assert!(tracing.unwrap().success(), "ranking_trace.py failed");
    let settings: Vec<Setting> =
        serde_json::from_str(&fs::read_to_string(&trace).unwrap()).unwrap();

    let lexicon_file = folder.0.join("lexicon.zylex");
    let from_text = zylx::encode(&load_lexicon(&data, None, None).unwrap());
    fs::write(&lexicon_file, from_text.unwrap()).unwrap();
    let lexicon = Lexicon::from_mmap(&lexicon_file).unwrap();
    let shared = Shared {
        lexicon: &lexicon_file,
        ngram: &ngram,
        v03_models: &here.join("../../data/models/v03"),
        polish_tables: warmup_polish_tables(&lexicon),
        reorder_tables: reorder_tables(&lexicon),
    };
    // Each takes a few seconds, most of them to index the lexicon for the n-gram.
    let settings = Mutex::new(settings);
    let differences = Mutex::new(Vec::new());
    thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| loop {
                let Some(setting) = settings.lock().unwrap().pop() else {
                    break;
                };
                let found = replay(setting, &shared);
                differences.lock().unwrap().extend(found);
            });
        }
    });
    let differences = differences.into_inner().unwrap();
    assert!(
        differences.is_empty(),
        "{} rankings differ:\n{}",
        differences.len(),
        differences.join("\n")
    );
}

fn tuning_of(setting: &Setting) -> Tuning {
    let mut tuning = Tuning::default();
    for (name, value) in &setting.tuning {
        match name.as_str() {
            "V03_RANKING" => tuning.v03_ranking = value.as_bool().unwrap(),
            "COMMIT_TOP" => tuning.commit_top = value.as_u64().unwrap() as usize,
            "PRONOUN_PREFER_DEFAULT" => tuning.pronoun_prefer_default = value.as_bool().unwrap(),
            "FULL_CHAR_BONUS" => tuning.full_char_bonus = value.as_f64().unwrap(),
            "CONTEXT_ENGLISH_BOOST" => tuning.context_english_boost = value.as_bool().unwrap(),
            "SINGLE_CHAR_POLISH" => tuning.single_char_polish = value.as_bool().unwrap(),
            "HOMOPHONE_POLISH" => tuning.homophone_polish = value.as_bool().unwrap(),
            _ => panic!("no such tuning here: {name}"),
        }
    }
    tuning
}

fn personal_of(setting: &Setting) -> PersonalModel {
    let mut personal = PersonalModel::in_memory();
    personal.own.uni = setting.uni.clone();
    let bigrams = setting.bi.iter().cloned();
    personal.own.bi = bigrams.map(|(prev, word, n)| ((prev, word), n)).collect();
    personal.own.picks = setting.picks.clone();
    personal.re_sum();
    for (word, readings) in &setting.custom {
        personal.add_custom(word, readings.clone());
    }
    for word in &setting.blocked {
        personal.block(word);
    }
    personal
}

/// Rank all again, and tell what comes out otherwise.
fn replay(setting: Setting, shared: &Shared) -> Vec<String> {
    let mut differences = Vec::new();
    let tuning = tuning_of(&setting);
    let personal = personal_of(&setting);
    let mut lexicon = Lexicon::from_mmap(shared.lexicon).unwrap();
    let builtin = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packs");
    let packs = PackPaths::new(builtin, Path::new("/nonexistent"));
    let added = with_custom_words(
        &load_packs(&packs, &setting.packs),
        &personal.words().custom,
    );
    lexicon.use_packs(&added, &personal);
    lexicon.index_learned_phrases(&personal);
    let any = AnyLexicon(&lexicon);

    let mut fusion = setting.has_ngram.then(|| {
        let parts = load_parts(shared.ngram, &any, &tuning).unwrap();
        NgramFusion::new(parts, &any)
    });
    let recent = RecentWords::from_words(&setting.recent);
    let mut on_screen = OnScreenWords::with_tuning(&Tuning {
        screen_ttl: FOREVER,
        ..tuning.clone()
    });
    on_screen.set_text_with(&setting.screen, |run| lexicon.segment(run));
    let mut v03 = V03Ranker::open(shared.v03_models).unwrap();
    assert!(v03.ready());
    v03.set_screen_text(&setting.screen);
    let mut copied = CopiedWords::with_tuning(&tuning);
    copied.add_text(&any, &setting.copied, FOREVER);
    let mut copied_words: Vec<String> = copied.active().into_keys().collect();
    copied_words.sort();
    assert_eq!(copied_words, setting.copied_words);

    let mut lm = FakeLm::new(setting.has_commit.then_some(COMMIT));
    let mut scores = LmScores::new();
    let config = RankConfig {
        top_k: setting.top_k,
        exact_top: setting.exact_top,
        prefix_budget: setting.prefix_budget,
        swaps: setting.swaps,
        fuzzy: setting.fuzzy,
        ..RankConfig::from_tuning(&tuning)
    };
    for expected in setting.rankings {
        if expected.is_new_context {
            scores.forget(&mut lm);
            lm.set_seed(expected.seed);
        }
        lm.evaluated = expected.evaluated.into_iter().collect();
        if let Some(fusion) = &mut fusion {
            fusion.set_context(&expected.context);
        }
        let symbols: Vec<char> = expected.symbols.chars().collect();
        let mut joins = RecordedJoins {
            by_frequency: expected.by_frequency,
            by_lm: expected.by_lm,
        };
        let copy_score = |(word, score): (String, String)| {
            let score = u64::from_str_radix(&score, 16).unwrap();
            (word, f64::from_bits(score))
        };
        let ranked = rank(RankInput {
            symbols: &symbols,
            found_order: expected
                .costs
                .iter()
                .map(|(word, _)| word.clone())
                .collect(),
            costs: expected.costs.into_iter().collect(),
            pieces: expected.pieces,
            abbreviated: expected.abbreviated,
            copy_scores: expected.copy_scores.into_iter().map(copy_score).collect(),
            lexicon: &lexicon,
            typing_lexicon: &any,
            v03_lexicon: &any,
            personal: &personal,
            lm: setting
                .has_lm
                .then_some((&mut lm as &mut dyn ContextLm, &mut scores)),
            fusion: fusion.as_mut().filter(|_| setting.has_lm),
            v03: Some(&v03),
            recent: &recent,
            on_screen: &on_screen,
            copied: &mut copied,
            context: &expected.context,
            prev: expected.prev.as_deref(),
            after: &expected.after,
            tuning: &tuning,
            config: config.clone(),
            polish_tables: &shared.polish_tables,
            reorder_tables: &shared.reorder_tables,
            joins: &mut joins,
        });

        let asked = format!(
            "{}: {:?} after {:?}, before {:?}",
            setting.name, expected.symbols, expected.context, expected.after
        );
        let words = &ranked.words;
        if *words != expected.ranked {
            let at = (words.iter().zip(&expected.ranked))
                .position(|(found, expected)| found != expected)
                .unwrap_or(words.len().min(expected.ranked.len()));
            let around = |words: &[String]| words[at..].iter().take(4).cloned().collect::<Vec<_>>();
            differences.push(format!(
                "{asked}: {:?} at {at}, not {:?}",
                around(words),
                around(&expected.ranked)
            ));
        }
        let exact = scores
            .exact
            .iter()
            .map(|(w, &logp)| (w.clone(), bits(logp)));
        let exact: HashMap<String, String> = exact.collect();
        if ranked.timing.scored != expected.scored || exact != expected.exact {
            differences.push(format!(
                "{asked}: {} scored, {} of them exactly, not {} and {}",
                ranked.timing.scored,
                exact.len(),
                expected.scored,
                expected.exact.len()
            ));
        }
        if !joins.by_frequency.is_empty() || !joins.by_lm.is_empty() {
            let left = (joins.by_frequency, joins.by_lm);
            differences.push(format!("{asked}: joins not asked for: {left:?}"));
        }
    }
    differences
}
