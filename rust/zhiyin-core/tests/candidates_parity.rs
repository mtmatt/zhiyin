//! The native candidates and joins against the Python engine's, on the real
//! lexicon, n-gram and packs: what `candidates_trace.py` records, with the same
//! made-up LM on both sides (`common/fake_lm.rs`).
//!
//! Needs the data and the Python of `lexicon_parity.rs`, and the n-gram; without
//! them it says so and passes.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::thread;

use serde::Deserialize;
use zhiyin_core::candidates::{search_candidates, CandidateSources, LmParts};
use zhiyin_core::english::{load_english_dict, WordSet};
use zhiyin_core::joining::{join_by_frequency, Join, JoinJob, JoinSources, LmJoiner};
use zhiyin_core::lexicon::Lexicon;
use zhiyin_core::lm_scores::ContextLm;
use zhiyin_core::ngram::{load_parts, NgramFusion};
use zhiyin_core::packs::{load_packs, PackPaths};
use zhiyin_core::personal::PersonalModel;
use zhiyin_core::session::CopiedWords;
use zhiyin_core::tuning::Tuning;
use zhiyin_core::v03_ranker::V03Ranker;

mod common;
#[path = "common/fake_lm.rs"]
mod fake_lm;

use common::{PythonEngine, TempFolder};
use fake_lm::FakeLm;

#[derive(Deserialize)]
struct Trace {
    uni: HashMap<String, i64>,
    /// The terms learned, and the user's own.
    english: HashMap<String, HashMap<String, i64>>,
    terms: HashMap<String, String>,
    packs: Vec<String>,
    screen: String,
    copied: String,
    v03_ready: bool,
    /// What was asked after each context, in order.
    stages: Vec<Vec<Asked>>,
}

#[derive(Deserialize)]
struct Asked {
    context: String,
    searches: Vec<Searched>,
    joins: Vec<Joined>,
}

#[derive(Deserialize)]
struct Searched {
    symbols: String,
    raw_keys: Option<String>,
    /// In the order of Python's dict.
    costs: Vec<(String, f64)>,
    pieces: HashMap<String, Vec<String>>,
    abbreviated: bool,
    copy_scores: HashMap<String, f64>,
}

#[derive(Deserialize)]
struct Joined {
    jobs: Vec<Job>,
    joins: Vec<Vec<Join>>,
    /// The jobs' groups joined with beam 5 and keep 9.
    by_frequency: Vec<Vec<Join>>,
    typed: String,
    beam: usize,
    keep: usize,
    dag: Vec<Join>,
}

#[derive(Deserialize)]
struct Job {
    groups: Vec<String>,
    beam: usize,
    keep: usize,
    whole: bool,
}

/// The parts of the engine that the search reads.
struct Engine {
    lexicon: Lexicon,
    personal: PersonalModel,
    tuning: Tuning,
    context: String,
    english: HashMap<String, String>,
    english_dict: Arc<WordSet>,
    copied: CopiedWords,
    screen: String,
    v03: V03Ranker,
    lm: Option<(FakeLm, LmJoiner)>,
    fusion: Option<NgramFusion>,
}

impl Engine {
    fn new(trace: &Trace, exported: &Path, data: &Path) -> Self {
        let tuning = Tuning::default();
        let mut personal = PersonalModel::in_memory();
        personal.own.uni = trace.uni.clone();
        personal.own.english = trace.english.clone();
        personal.re_sum();
        let mut lexicon = Lexicon::from_mmap(&exported.join("lexicon.zylex")).unwrap();
        lexicon.index_learned_phrases(&personal);
        let v03 = V03Ranker::open(&data.join("models/v03")).unwrap();
        assert_eq!(v03.ready(), trace.v03_ready);
        Self {
            lexicon,
            personal,
            context: String::new(),
            english: trace.terms.clone(),
            english_dict: load_english_dict(None),
            copied: CopiedWords::with_tuning(&tuning),
            screen: String::new(),
            v03,
            lm: None,
            fusion: None,
            tuning,
        }
    }

    /// With the texts on the screen and copied, which come with it in the trace.
    fn attach_lm(&mut self, trace: &Trace) {
        self.lm = Some((FakeLm::new(&self.context), LmJoiner::new()));
        self.screen = trace.screen.clone();
        self.v03.set_screen_text(&trace.screen);
        let ttl = self.tuning.boost_ttl;
        self.copied.add_text(&self.lexicon, &trace.copied, ttl);
    }

    fn attach_ngram(&mut self, exported: &Path) {
        let table = exported.join("ngram.zyng");
        let parts = load_parts(&table, &self.lexicon, &self.tuning).unwrap();
        self.fusion = Some(NgramFusion::new(parts, &self.lexicon));
    }

    fn use_packs(&mut self, ids: &[String]) {
        let builtin = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packs");
        let no_user_packs = Path::new("/nonexistent");
        let words = load_packs(&PackPaths::new(builtin, no_user_packs), ids);
        self.lexicon.use_packs(&words, &self.personal);
        let (_, joiner) = self.lm.as_mut().unwrap();
        joiner.ensure_dag_index(&self.lexicon, &self.personal);
    }

    /// As after a change of the context.
    fn forget_scores(&mut self) {
        if let Some((lm, joiner)) = &mut self.lm {
            lm.reset_text(&self.context).unwrap();
            joiner.forget();
        }
        if let Some(fusion) = &mut self.fusion {
            fusion.set_context(&self.context);
        }
    }

    fn check(&mut self, stage: &[Asked]) {
        for asked in stage {
            self.context = asked.context.clone();
            self.forget_scores();
            for expected in &asked.searches {
                self.check_search(expected);
            }
            for expected in &asked.joins {
                self.check_joins(expected);
            }
        }
    }

    fn check_search(&mut self, expected: &Searched) {
        let asked = format!("{:?} after {:?}", expected.symbols, self.context);
        let symbols: Vec<char> = expected.symbols.chars().collect();
        let mut sources = CandidateSources {
            lexicon: &self.lexicon,
            personal: &self.personal,
            tuning: &self.tuning,
            context: &self.context,
            swaps: true,
            english: &self.english,
            english_dict: &self.english_dict,
            copied: &mut self.copied,
            screen_text: &self.screen,
            v03: Some(&self.v03),
            lm: self.lm.as_mut().map(|(lm, joiner)| LmParts { lm, joiner }),
            fusion: self.fusion.as_mut(),
        };
        let found = search_candidates(&mut sources, &symbols, expected.raw_keys.as_deref(), true);

        // `CandidateOutput::costs`: whole numbers, so none is -0.5.
        let has_half = expected.costs.iter().any(|(_, cost)| cost.fract() != 0.0);
        let scale = |cost: f64| if has_half && cost < 0.0 { 2.0 } else { 1.0 };
        let costs: Vec<(&String, f64)> = expected
            .costs
            .iter()
            .map(|(text, cost)| (text, cost * scale(*cost)))
            .collect();
        let found_costs: Vec<(&String, f64)> = found
            .order
            .iter()
            .map(|text| (text, f64::from(found.costs[text])))
            .collect();
        assert_eq!(found_costs, costs, "{asked}");
        assert_eq!(found.costs.len(), found.order.len(), "{asked}");
        assert_eq!(found.pieces, expected.pieces, "{asked}");
        assert_eq!(found.abbreviated, expected.abbreviated, "{asked}");
        assert_eq!(found.copy_scores, expected.copy_scores, "{asked}");
    }

    fn check_joins(&mut self, expected: &Joined) {
        let asked = format!("{:?} after {:?}", expected.typed, self.context);
        let (lexicon, personal) = (&self.lexicon, &self.personal);
        for (job, joins) in expected.jobs.iter().zip(&expected.by_frequency) {
            let found = join_by_frequency(lexicon, personal, &job.groups, 5, 9);
            assert_eq!(&found, joins, "{:?}", job.groups);
        }

        let (lm, joiner) = self.lm.as_mut().unwrap();
        let mut sources = JoinSources {
            lexicon,
            personal,
            tuning: &self.tuning,
            lm,
        };
        let jobs: Vec<JoinJob> = expected
            .jobs
            .iter()
            .map(|job| JoinJob {
                groups: job.groups.clone(),
                beam: job.beam,
                keep: job.keep,
                whole: job.whole,
            })
            .collect();
        let joins = joiner.join(&mut sources, &jobs).unwrap();
        assert_eq!(joins, expected.joins, "{asked}");

        let (beam, keep) = (expected.beam, expected.keep);
        let dag = joiner.dag_join(&mut sources, &expected.typed, beam, keep, None);
        assert_eq!(dag.unwrap(), expected.dag, "{asked}");
    }
}

#[test]
fn the_native_candidates_are_the_python_ones() {
    let Some(python) = PythonEngine::find() else {
        return;
    };
    if !python.data.join("corpora/ptt/char3.pkl").exists() {
        eprintln!("skipped: the n-gram is not installed");
        return;
    }
    let folder = TempFolder::new("candidates_parity");
    let mut tracing = python.start("candidates_trace.py", &[&folder.0]);
    assert!(
        tracing.wait().unwrap().success(),
        "candidates_trace.py failed"
    );
    let trace = fs::read_to_string(folder.0.join("trace.json")).unwrap();
    let trace: Trace = serde_json::from_str(&trace).unwrap();
    replay(&trace, &folder.0, &python.data);
}

fn replay(trace: &Trace, exported: &Path, data: &Path) {
    let [without_lm, with_lm, with_ngram, with_packs] = &trace.stages[..] else {
        panic!("the trace has {} stages", trace.stages.len());
    };
    let new_engine = || Engine::new(trace, exported, data);
    thread::scope(|scope| {
        scope.spawn(|| new_engine().check(without_lm));
        scope.spawn(|| {
            let mut engine = new_engine();
            engine.attach_lm(trace);
            engine.check(with_lm);
        });
        scope.spawn(|| {
            let mut engine = new_engine();
            engine.attach_lm(trace);
            engine.attach_ngram(exported);
            engine.check(with_ngram);
            engine.use_packs(&trace.packs);
            engine.check(with_packs);
        });
    });
}
