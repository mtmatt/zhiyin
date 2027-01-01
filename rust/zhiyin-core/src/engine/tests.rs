use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::rc::Rc;

use zhiyin_lm::backend::EvalBase;

use super::*;
use crate::char_ngram::CharNgramParts;
use crate::lexicon::zylx;
use crate::test_support::small::{small_data, FakeLm, TempFolder};

// ---------------------------------------------------------------- an LM to watch

/// What the LM does with the next pass.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) enum Mood {
    #[default]
    Works,
    Fails,
    Panics,
}

/// A [`FakeLm`] that ranks too, and can fail. Its clones share `mood` and `heard`.
#[derive(Clone, Default)]
pub(crate) struct Watch {
    pub mood: Rc<Cell<Mood>>,
    /// The contexts it was given, as `reset ...` and `feed ...`.
    pub heard: Rc<RefCell<Vec<String>>>,
}

struct WatchedLm {
    fake: FakeLm,
    context: String,
    watch: Watch,
}

impl Watch {
    pub(crate) fn lm(&self) -> Box<dyn ContextLm> {
        Box::new(WatchedLm {
            fake: FakeLm::new(""),
            context: String::new(),
            watch: self.clone(),
        })
    }
}

impl WatchedLm {
    fn work(&self) -> Result<(), String> {
        match self.watch.mood.get() {
            Mood::Works => Ok(()),
            Mood::Fails => Err("the LM failed".into()),
            Mood::Panics => panic!("the LM panicked on {}", self.context),
        }
    }
}

impl ContextLm for WatchedLm {
    fn commit_token_id(&self) -> Option<u32> {
        None
    }
    fn set_tail_healing(&mut self, _: bool) {}
    fn tail_heal_active(&mut self) -> bool {
        false
    }
    fn healed_cand(&mut self, phrase: &str) -> (bool, Vec<u32>) {
        self.fake.healed_cand(phrase)
    }
    fn encode(&self, text: &str) -> Vec<u32> {
        self.fake.encode(text)
    }
    fn encode_cand(&self, phrase: &str) -> Vec<u32> {
        self.fake.encode_cand(phrase)
    }
    fn reset_text(&mut self, text: &str) -> Result<(), String> {
        self.watch.heard.borrow_mut().push(format!("reset {text}"));
        self.work()?;
        self.context = text.to_string();
        self.fake.reset_text(text)
    }
    fn feed_text(&mut self, text: &str) -> Result<(), String> {
        self.watch.heard.borrow_mut().push(format!("feed {text}"));
        self.work()?;
        self.context.push_str(text);
        self.fake.reset_text(&self.context)
    }
    fn clear_prefix_cache(&mut self) {
        self.fake.clear_prefix_cache();
    }
    fn trim(&mut self, _: TrimLevel) {}
    fn first_token(&mut self, phrases: &[&str]) -> Result<(Vec<f64>, Vec<usize>), String> {
        self.work()?;
        let tokens = phrases.iter().map(|phrase| self.fake.encode_cand(phrase));
        let logps = self.fake.last_lp().unwrap();
        Ok(tokens
            .map(|tokens| (f64::from(logps[tokens[0] as usize]), tokens.len()))
            .unzip())
    }
    fn partial_score(&mut self, _: &str, _: f64) -> Option<(f64, bool)> {
        None
    }
    fn score_tree(&mut self, phrases: &[&str], commit_weight: f64) -> Result<Vec<f64>, String> {
        self.work()?;
        self.fake.score_tree(phrases, commit_weight)
    }
    fn score_cached(&mut self, phrases: &[&str]) -> Result<Vec<f64>, String> {
        self.fake.score_cached(phrases)
    }
    fn eval_prefixes(&mut self, prefixes: &[Vec<u32>], base: EvalBase) -> Result<usize, String> {
        self.work()?;
        self.fake.eval_prefixes(prefixes, base)
    }
    fn precompute_tokens(&mut self, tokens: &[u32]) -> Result<usize, String> {
        let prefixes: Vec<Vec<u32>> = tokens.iter().map(|&token| vec![token]).collect();
        self.eval_prefixes(&prefixes, EvalBase::Current)
    }
    fn pending_space(&self) -> bool {
        self.fake.pending_space()
    }
    fn space_logz(&self) -> f64 {
        self.fake.space_logz()
    }
    fn last_lp(&self) -> Option<&[f32]> {
        self.fake.last_lp()
    }
    fn prev_last_lp(&self) -> Option<&[f32]> {
        None
    }
    fn prefix_lp_at(&self, prefix: &[u32], token: u32, base: EvalBase) -> Option<f32> {
        self.fake.prefix_lp_at(prefix, token, base)
    }
    fn has_prefix(&self, prefix: &[u32], base: EvalBase) -> bool {
        self.fake.has_prefix(prefix, base)
    }
}

// ---------------------------------------------------------------- an engine of a few words

/// The small lexicon as a file in `folder`.
pub(crate) fn lexicon_file(folder: &TempFolder) -> PathBuf {
    let path = folder.0.join("lexicon.zylx");
    if !path.exists() {
        fs::write(&path, zylx::encode(&small_data()).unwrap()).unwrap();
    }
    path
}

fn options(folder: &TempFolder) -> EngineOptions {
    EngineOptions {
        lexicon_mmap: Some(lexicon_file(folder)),
        ..EngineOptions::default()
    }
}

fn engine(name: &str) -> (Engine, TempFolder) {
    let folder = TempFolder::new(name);
    (Engine::new(&options(&folder)).unwrap(), folder)
}

fn rank(engine: &mut Engine, symbols: &str) -> Vec<String> {
    engine
        .rank(&symbols.chars().collect::<Vec<_>>(), None)
        .words
}

fn ask(engine: &mut Engine, request: Value) -> Value {
    engine.answer(&request.to_string())
}

/// The lines of the typing log, without their times.
fn log_lines(path: &Path) -> Vec<Value> {
    let text = fs::read_to_string(path).unwrap_or_default();
    let lines = text.lines().map(|line| {
        let mut line: Value = serde_json::from_str(line).unwrap();
        let ts = line.as_object_mut().unwrap().remove("ts");
        assert!(ts.unwrap().as_i64().unwrap() > 1_700_000_000_000);
        line
    });
    lines.collect()
}

// ---------------------------------------------------------------- the start

#[test]
fn a_lexicon_is_enough_to_rank() {
    let (mut engine, _folder) = engine("engine_start");
    assert_eq!(rank(&mut engine, "ㄇㄊ")[0], "明天");
    assert!(!engine.has_lm() && !engine.is_degraded());
    assert!(rank(&mut engine, "").is_empty());
}

#[test]
fn what_is_missing_is_an_error() {
    let error = |options: &EngineOptions| Engine::new(options).err().unwrap();
    let none = error(&EngineOptions::default());
    assert!(matches!(none, EngineError::InvalidArgument(_)), "{none:?}");
    let folder = TempFolder::new("engine_missing");
    let nowhere = Some(PathBuf::from("/nonexistent/file"));
    let lexicon = error(&EngineOptions {
        lexicon_mmap: nowhere.clone(),
        ..EngineOptions::default()
    });
    assert!(matches!(lexicon, EngineError::Io(_)), "{lexicon:?}");
    let ngram = error(&EngineOptions {
        ngram_mmap: nowhere,
        ..options(&folder)
    });
    assert!(matches!(ngram, EngineError::Io(_)), "{ngram:?}");
    let overrides = error(&EngineOptions {
        overrides_json: Some(r#"{"const": {"NO_SUCH": 1}}"#.into()),
        ..options(&folder)
    });
    assert!(matches!(overrides, EngineError::InvalidArgument(_)));
}

#[test]
fn an_ngram_in_the_data_is_not_loaded_unasked() {
    let folder = TempFolder::new("engine_ngram_beside");
    fs::write(folder.0.join("char3.zyng"), "not an n-gram").unwrap();
    let options = EngineOptions {
        data_dir: Some(folder.0.clone()),
        ..options(&folder)
    };
    assert!(Engine::new(&options).unwrap().fusion.is_none());
}

#[test]
fn overrides_reach_every_option() {
    let folder = TempFolder::new("engine_overrides");
    let json = r#"{"const": {"NGRAM_NBEST": 3}, "engine": {
        "top_k": 7, "exact_top": null, "prefix_budget": 5, "swaps": false, "fuzzy": false,
        "ngram_fusion": false, "weights": [0.5, 0.2, 0.3], "packs": [], "use_lm": false}}"#;
    let mut engine = Engine::new(&EngineOptions {
        overrides_json: Some(json.into()),
        top_k: Some(9),
        ..options(&folder)
    })
    .unwrap();
    let expected = RankConfig {
        top_k: 7,
        exact_top: None,
        prefix_budget: Some(5),
        weights: (0.5, 0.2, 0.3),
        swaps: false,
        fuzzy: false,
    };
    assert_eq!(engine.config, expected);
    assert_eq!(engine.tuning.ngram_nbest, 3);
    assert!(!engine.ngram_fusion);
    engine.attach_lm(Watch::default().lm()).unwrap();
    assert!(!engine.has_lm(), "use_lm is off");
}

#[test]
fn limits_are_the_usual_none_or_a_number() {
    let folder = TempFolder::new("engine_limits");
    let engine = Engine::new(&EngineOptions {
        exact_top: Limit::Unlimited,
        prefix_budget: Limit::AtMost(3),
        ..options(&folder)
    });
    let config = engine.unwrap().config;
    assert_eq!((config.exact_top, config.prefix_budget), (None, Some(3)));
    let usual = Engine::new(&options(&folder)).unwrap().config;
    assert_eq!((usual.exact_top, usual.prefix_budget), (Some(9), Some(12)));
}

// ---------------------------------------------------------------- the user's counts

#[test]
fn counts_are_kept_where_the_settings_say() {
    let folder = TempFolder::new("engine_sync");
    let shared = folder.0.join("shared");
    fs::create_dir(&shared).unwrap();
    let config = folder.0.join("config.json");
    fs::write(&config, json!({"sync_dir": shared}).to_string()).unwrap();
    let options = EngineOptions {
        config_path: Some(config),
        ..options(&folder)
    };
    let mut engine = Engine::new(&options).unwrap();
    engine.commit("明天", None);
    engine.save().unwrap();
    let files: Vec<_> = fs::read_dir(&shared)
        .unwrap()
        .map(|f| f.unwrap().path())
        .collect();
    assert_eq!(files.len(), 1, "{files:?}");
    assert!(fs::read_to_string(&files[0]).unwrap().contains("明天"));
    assert_eq!(Engine::new(&options).unwrap().personal.unigram("明天"), 1);
}

#[test]
fn a_path_given_wins_over_the_settings() {
    let folder = TempFolder::new("engine_personal_path");
    let config = folder.0.join("config.json");
    fs::write(
        &config,
        json!({"sync_dir": folder.0.join("shared")}).to_string(),
    )
    .unwrap();
    let path = folder.0.join("mine.json");
    let options = EngineOptions {
        config_path: Some(config),
        personal_path: Some(path.clone()),
        ..options(&folder)
    };
    let mut engine = Engine::new(&options).unwrap();
    engine.commit("明天", None);
    engine.save().unwrap();
    assert!(path.exists());
    assert!(!folder.0.join("shared").exists());
}

#[test]
fn counts_that_cannot_be_read_are_not_saved_over() {
    let folder = TempFolder::new("engine_corrupt");
    let path = folder.0.join("model.json");
    fs::write(&path, "{\"unigram\": ").unwrap();
    let mut engine = Engine::new(&EngineOptions {
        personal_path: Some(path.clone()),
        ..options(&folder)
    })
    .unwrap();
    engine.commit("明天", None);
    assert!(matches!(engine.save(), Err(EngineError::Io(_))));
    assert_eq!(fs::read_to_string(&path).unwrap(), "{\"unigram\": ");
}

#[test]
fn counts_another_process_saved_reach_the_ranking() {
    let folder = TempFolder::new("engine_two_processes");
    let options = EngineOptions {
        personal_path: Some(folder.0.join("model.json")),
        ..options(&folder)
    };
    let mut first = Engine::new(&options).unwrap();
    let mut second = Engine::new(&options).unwrap();
    ask(&mut first, json!({"op": "block_word", "word": "明天"}));
    first.save().unwrap();
    second.commit("見面", None);
    assert_eq!(rank(&mut second, "ㄇㄊ")[0], "明天");
    // So that its time is later than what the second engine has seen.
    std::thread::sleep(Duration::from_millis(20));
    second.save().unwrap();
    assert!(!rank(&mut second, "ㄇㄊ").contains(&"明天".to_string()));
}

/// What is wrong with the counts may be logged; the words in them may not.
#[test]
fn an_error_in_the_counts_quotes_no_word() {
    let secret = "我的祕密";
    let timed = |entry: Value| json!({ secret: entry });
    for counts in [
        json!({"unigram": timed(json!("x"))}),
        json!({"bigram": timed(json!(1))}),
        json!({"bigram": {format!("{secret}\t{secret}"): "x"}}),
        json!({"english": timed(json!(1))}),
        json!({"english": {secret: {secret: "x"}}}),
        json!({"picks": timed(json!(1))}),
        json!({"picks": {secret: {secret: "x"}}}),
        json!({"custom_words": timed(json!(1))}),
        json!({"custom_words": timed(json!({"at": 1}))}),
        json!({"custom_words": timed(json!({"readings": []}))}),
        json!({"custom_words": timed(json!({"readings": [1], "at": 1}))}),
        json!({"blocked_words": timed(json!("x"))}),
        json!({"dropped_words": timed(json!("x"))}),
    ] {
        let folder = TempFolder::new("engine_private_errors");
        let path = folder.0.join("model.json");
        let options = EngineOptions {
            personal_path: Some(path.clone()),
            ..options(&folder)
        };
        let mut before = Engine::new(&options).unwrap();
        fs::write(&path, counts.to_string()).unwrap();
        let reason = Engine::new(&options).unwrap().personal.corrupt_reason;
        let reason = reason.unwrap_or_else(|| panic!("{counts} was read"));
        assert!(!reason.contains(secret), "{reason}");

        before.commit("明天", None);
        let error = before.save().unwrap_err().to_string();
        assert!(!error.contains(secret), "{error}");
    }
}

#[cfg(unix)]
#[test]
fn counts_merged_before_a_failed_save_reach_the_ranking() {
    use std::os::unix::fs::PermissionsExt;
    let folder = TempFolder::new("engine_failed_save");
    let counts = folder.0.join("counts");
    fs::create_dir(&counts).unwrap();
    let options = EngineOptions {
        personal_path: Some(counts.join("model.json")),
        ..options(&folder)
    };
    let mut other = Engine::new(&options).unwrap();
    let mut engine = Engine::new(&options).unwrap();
    let add = json!({"op": "add_custom_word", "word": "天明", "reading": "ㄊㄧㄢ ㄇㄧㄥˊ"});
    ask(&mut other, add);
    other.save().unwrap();
    engine.commit("明天", None);
    fs::set_permissions(&counts, fs::Permissions::from_mode(0o500)).unwrap();
    let saved = engine.save();
    fs::set_permissions(&counts, fs::Permissions::from_mode(0o700)).unwrap();
    assert!(matches!(saved, Err(EngineError::Io(_))), "{saved:?}");
    assert!(engine.lexicon.contains("天明"));
}

// ---------------------------------------------------------------- the session

#[test]
fn a_commit_is_learned_and_undone() {
    let (mut engine, _folder) = engine("engine_commit");
    rank(&mut engine, "ㄇㄧㄊ");
    engine.commit("明天", Some("ㄇㄧㄊ"));
    assert_eq!(engine.session.context, "明天");
    assert_eq!(engine.personal.unigram("明天"), 1);
    assert_eq!(engine.personal.pick_count("ㄇㄧㄊ", "明天"), 1);
    assert_eq!(engine.undo().as_deref(), Some("明天"));
    assert_eq!(engine.session.context, "");
    assert_eq!(engine.personal.unigram("明天"), 0);
    assert_eq!(engine.undo(), None);
}

#[test]
fn a_joined_candidate_is_learned_as_its_words() {
    let (mut engine, _folder) = engine("engine_pieces");
    let ranked = rank(&mut engine, "ㄇㄧㄥˊㄊㄧㄢˉㄐㄧㄢˋㄇㄧㄢˋ");
    assert_eq!(ranked[0], "明天見面");
    assert_eq!(engine.pieces_of("明天見面"), ["明天", "見面"]);
    assert_eq!(engine.pieces_of("我們"), ["我們"]);
    assert_eq!(engine.pieces_of("Rust"), ["Rust"]);
}

/// The front end calls the C functions for some keys, and sends requests with the
/// context for others: neither may do again what the other did.
#[test]
fn the_same_context_is_taken_once() {
    let (mut engine, _folder) = engine("engine_same_context");
    let watch = Watch::default();
    engine.attach_lm(watch.lm()).unwrap();
    watch.heard.borrow_mut().clear();
    let text = "用 Rust 寫";
    let times_seen = |engine: &Engine| engine.personal.english()["rust"]["Rust"];

    engine.observe_context(text, None);
    engine.set_context(text, None, None);
    for _ in 0..3 {
        let request = json!({"op": "rank", "symbols": "ㄇ", "context": text, "after": "的"});
        assert_eq!(ask(&mut engine, request)["ok"], true);
        engine.observe_context(text, None);
        engine.set_context(text, Some("的"), None);
    }
    assert_eq!(engine.session.after, "的");
    assert_eq!(times_seen(&engine), 1);
    assert_eq!(*watch.heard.borrow(), [format!("reset {text}")]);

    // Written once more, it is seen once more.
    engine.observe_context("別的", None);
    engine.set_context("別的", None, None);
    engine.observe_context(&format!("我{text}"), None);
    engine.set_context(&format!("我{text}"), None, None);
    assert_eq!(times_seen(&engine), 2);
}

#[test]
fn a_commit_makes_the_context_news_again() {
    let (mut engine, _folder) = engine("engine_after_commit");
    engine.set_context("我", None, None);
    for commit in [
        |engine: &mut Engine| engine.commit("明天", None),
        |engine: &mut Engine| engine.commit_text("，"),
        |engine: &mut Engine| engine.commit_english("Rust"),
        |engine: &mut Engine| drop(engine.undo()),
    ] {
        engine.last_sent = Some("我".into());
        commit(&mut engine);
        assert_eq!(engine.last_sent, None);
    }
}

#[test]
fn a_word_deleted_in_the_app_is_taken_back() {
    let folder = TempFolder::new("engine_taken_back");
    let log = folder.0.join("log.jsonl");
    let mut engine = Engine::new(&EngineOptions {
        log_path: Some(log.clone()),
        ..options(&folder)
    })
    .unwrap();
    engine.set_context("我們", None, None);
    engine.commit("明天", None);
    // Not shown yet, then deleted: the same text, but news.
    assert!(engine.set_context("我們", None, Some(0)).is_empty());
    assert_eq!(engine.session.context, "我們明天");
    assert_eq!(engine.set_context("我們", None, Some(2)), ["明天"]);
    assert_eq!(engine.personal.unigram("明天"), 0);
    let expected = json!({"event": "taken_back", "words": ["明天"]});
    assert_eq!(log_lines(&log), [expected]);
}

// ---------------------------------------------------------------- the LM

#[test]
fn the_lm_follows_the_context() {
    let (mut engine, _folder) = engine("engine_lm_context");
    engine.set_context("我們", None, None);
    let watch = Watch::default();
    engine.attach_lm(watch.lm()).unwrap();
    engine.commit("明天", None);
    engine.undo();
    assert_eq!(
        *watch.heard.borrow(),
        ["reset 我們", "feed 明天", "reset 我們"]
    );
}

#[test]
fn the_lm_scores_the_candidates() {
    let (mut engine, _folder) = engine("engine_lm_scores");
    engine.attach_lm(Watch::default().lm()).unwrap();
    let ranked = rank(&mut engine, "ㄇㄊ");
    let state = engine.state();
    let scores = state["last_lm_scores"].as_object().unwrap();
    assert!(scores.contains_key(&ranked[0]), "{scores:?}");
    engine.trim();
    assert_eq!(engine.state()["last_lm_scores"], json!({}));
    assert_eq!(rank(&mut engine, "ㄇㄊ"), ranked);
}

#[test]
fn a_panicking_lm_is_dropped_and_the_keys_still_answered() {
    let (mut engine, _folder) = engine("engine_panic");
    let by_frequency = rank(&mut engine, "ㄇㄊ");
    let watch = Watch::default();
    engine.attach_lm(watch.lm()).unwrap();
    engine.set_context("我們", None, None);
    watch.mood.set(Mood::Panics);
    assert_eq!(rank(&mut engine, "ㄇㄊ"), by_frequency);
    assert!(engine.is_degraded() && !engine.has_lm());
    let failure = engine.take_failure().unwrap();
    assert!(!failure.contains("我們"), "it quotes the text: {failure}");

    assert_eq!(rank(&mut engine, "ㄇㄊ"), by_frequency);
    assert_eq!(engine.take_failure(), None);
    assert!(engine.is_degraded());
    watch.mood.set(Mood::Works);
    engine.attach_lm(watch.lm()).unwrap();
    assert!(engine.has_lm() && !engine.is_degraded());
}

#[test]
fn an_lm_that_fails_to_rank_still_gives_candidates() {
    let (mut engine, _folder) = engine("engine_error");
    let watch = Watch::default();
    engine.attach_lm(watch.lm()).unwrap();
    watch.mood.set(Mood::Fails);
    assert!(rank(&mut engine, "ㄇㄊ").contains(&"明天".to_string()));
    assert!(engine.has_lm() && !engine.is_degraded(), "as in Python");
}

#[test]
fn a_commit_is_kept_when_the_lm_fails_on_it() {
    for mood in [Mood::Fails, Mood::Panics] {
        let (mut engine, _folder) = engine(&format!("engine_commit_{mood:?}"));
        let watch = Watch::default();
        engine.attach_lm(watch.lm()).unwrap();
        watch.mood.set(mood);
        engine.commit("明天", None);
        assert!(engine.is_degraded() && !engine.has_lm());
        assert_eq!(engine.session.context, "明天");
        assert_eq!(engine.personal.unigram("明天"), 1);
    }
}

#[test]
fn an_lm_that_cannot_start_is_an_error() {
    let (mut engine, _folder) = engine("engine_bad_lm");
    let watch = Watch::default();
    watch.mood.set(Mood::Fails);
    let error = engine.attach_lm(watch.lm());
    assert!(matches!(error, Err(EngineError::Model(_))), "{error:?}");
    assert!(engine.is_degraded());
    assert_eq!(rank(&mut engine, "ㄇㄊ")[0], "明天");
    // What was wrong with that one is not said of the next.
    watch.mood.set(Mood::Works);
    engine.degrade("nobody asked why".into());
    assert_eq!(engine.attach_lm(watch.lm()), Ok(()));
}

#[test]
fn an_unloaded_lm_is_no_failure() {
    let (mut engine, _folder) = engine("engine_unload");
    let by_frequency = rank(&mut engine, "ㄇㄊ");
    engine.attach_lm(Watch::default().lm()).unwrap();
    engine.trim_hard();
    assert!(engine.has_lm());
    engine.unload_lm();
    assert!(!engine.has_lm() && !engine.is_degraded());
    assert_eq!(rank(&mut engine, "ㄇㄊ"), by_frequency);
    engine.commit("明天", None);
    engine.precompute_after_context();
    engine.precompute_for_symbol('ㄇ');
    engine.precompute_for_candidates(&["明天"]);
}

/// The table is given once, but what ranks with it goes with each LM.
#[test]
fn the_ngram_ranks_with_the_next_lm_too() {
    let (mut engine, _folder) = engine("engine_ngram_again");
    let mut chars: Vec<(u32, u32)> =
        ("明天我們".chars().zip(1..)).map(|(ch, count)| (u32::from(ch), count)).collect();
    chars.sort_unstable();
    let (chars, char_counts): (Vec<u32>, Vec<u32>) = chars.into_iter().unzip();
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
    engine.attach_ngram(Arc::new(table.unwrap()));
    engine.attach_lm(Watch::default().lm()).unwrap();
    engine.set_context("我們", None, None);
    let ranked = rank(&mut engine, "ㄇㄊ");

    engine.trim_hard();
    assert_eq!(rank(&mut engine, "ㄇㄊ"), ranked);
    engine.unload_lm();
    assert!(engine.fusion.is_none() && engine.polish_tables == PolishCharTables::default());
    engine.attach_lm(Watch::default().lm()).unwrap();
    assert_eq!(engine.fusion.as_ref().unwrap().left(), "我們");
    assert_eq!(rank(&mut engine, "ㄇㄊ"), ranked);
}

/// An iOS keyboard's engine, by the size of its prefix cache.
#[test]
fn a_small_prefix_cache_ranks_as_usual() {
    let ranked = |max_prefix_cache: usize, is_low: bool| {
        let folder = TempFolder::new(&format!("engine_memory_{max_prefix_cache}"));
        let options = EngineOptions {
            max_prefix_cache,
            ..options(&folder)
        };
        let mut engine = Engine::new(&options).unwrap();
        assert_eq!(engine.low_memory, is_low);
        // `quokka` is in no bundled list; whether the system has one is its affair.
        assert!(!is_low || !engine.english_dict.contains("quokka"));
        assert!(engine.english_dict.contains("hello"));
        engine.attach_lm(Watch::default().lm()).unwrap();
        ["ㄇ", "ㄇㄊ", "ㄇㄧㄥㄊ"].map(|typed| rank(&mut engine, typed))
    };
    let usual = ranked(DEFAULT_PREFIX_CACHE, false);
    assert_eq!(ranked(65, false), usual);
    assert_eq!(ranked(64, true), usual);
    assert_eq!(ranked(1, true), usual);
}

// ---------------------------------------------------------------- copied and shown text

#[test]
fn a_boost_without_a_time_lasts_the_usual_one() {
    let (mut engine, _folder) = engine("engine_boost");
    for ttl in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        engine.copied = CopiedWords::with_tuning(&engine.tuning);
        engine.boost_text("鳴添", ttl);
        let now = crate::session::monotonic_now();
        let usual = engine.tuning.boost_ttl;
        assert!(
            !engine.copied.active_at(now + usual - 5.0).is_empty(),
            "{ttl}"
        );
        assert!(
            engine.copied.active_at(now + usual + 5.0).is_empty(),
            "{ttl}"
        );
    }
}

#[test]
fn the_screen_text_reaches_every_part() {
    let (mut engine, _folder) = engine("engine_screen");
    engine.set_screen_text("我們明天見面");
    assert_eq!(engine.on_screen.active_text(), "我們明天見面");
    assert!(engine.v03.is_none(), "there is no data folder");
}

#[test]
fn screen_text_preloads_lm_only_for_empty_box_with_enough_cjk() {
    let (mut engine, _folder) = engine("engine_screen_lm");
    let watch = Watch::default();
    engine.attach_lm(watch.lm()).unwrap();
    watch.heard.borrow_mut().clear();

    // Short / ASCII / code screens must NOT pollute the LM.
    engine.set_screen_text("short");
    engine.set_screen_text("const x = 1; // 只有四字");
    engine.set_screen_text("https://example.com/api/v1/status?ok=1 測試");
    assert!(watch.heard.borrow().is_empty());

    // Conversational Chinese screen in an empty box preloads LM KV cache once.
    let chat = "你等一下晚上要不要一起吃義大利麵？";
    engine.set_screen_text(chat);
    assert_eq!(*watch.heard.borrow(), vec![format!("reset {chat}\n")]);

    // Repeating the same screen text is a no-op (zero extra prefill).
    engine.set_screen_text(chat);
    assert_eq!(watch.heard.borrow().len(), 1);

    // Committing a word feeds incrementally on top of the preloaded screen KV cache.
    engine.commit("我", None);
    assert_eq!(watch.heard.borrow().last().unwrap(), "feed 我");

    // Once the box has its own context, new screen text must NOT reset the LM.
    watch.heard.borrow_mut().clear();
    engine.set_screen_text("另一段完全不同的對話內容超過八個中文字");
    assert!(watch.heard.borrow().is_empty());

    // Explicit non-empty box context drops screen prefix cleanly.
    engine.set_context("已有前文", None, None);
    assert_eq!(*watch.heard.borrow(), vec!["reset 已有前文"]);

    // Returning to an empty box loads the active screen text; clearing it resets to "".
    watch.heard.borrow_mut().clear();
    engine.set_context("", None, None);
    assert_eq!(
        *watch.heard.borrow(),
        vec!["reset 另一段完全不同的對話內容超過八個中文字\n"]
    );
    engine.set_screen_text("");
    assert_eq!(watch.heard.borrow().last().unwrap(), "reset ");
}

#[test]
fn focus_empty_resets_prior_context_for_screen_preload_without_unlearning() {
    let (mut engine, _folder) = engine("engine_focus_empty");
    let watch = Watch::default();
    engine.attach_lm(watch.lm()).unwrap();

    // Commit a word in a previous field; its count is learned and session.context is non-empty.
    engine.commit("今天", None);
    let count_after_commit = engine.personal.unigram("今天");
    assert!(count_after_commit > 0);
    assert_eq!(engine.session.context, "今天");

    // Switching focus into a new empty field sends `focus_empty` before `screen`:
    // context is cleared without unlearning "今天", and the subsequent screen text
    // immediately preloads the LM KV cache.
    watch.heard.borrow_mut().clear();
    assert_eq!(
        ask(&mut engine, json!({"op": "focus_empty"})),
        json!({"ok": true})
    );
    assert_eq!(engine.session.context, "");
    assert_eq!(engine.personal.unigram("今天"), count_after_commit);

    let chat = "你等一下晚上要不要一起吃義大利麵？";
    assert_eq!(
        ask(&mut engine, json!({"op": "screen", "text": chat})),
        json!({"ok": true})
    );
    assert_eq!(
        *watch.heard.borrow(),
        vec!["reset ".to_string(), format!("reset {chat}\n")]
    );
}

#[test]
fn screen_lm_tuning_defaults_and_override() {
    let (mut engine, _folder) = engine("engine_screen_tuning");
    assert_eq!(engine.tuning.screen_lm_chars, 200);
    assert_eq!(engine.tuning.screen_lm_min_cjk, 8);
    assert!((engine.tuning.screen_lm_min_cjk_ratio - 0.25).abs() < 1e-9);

    engine
        .tuning
        .apply_overrides_json(r#"{"const": {"screen_lm_chars": 0}}"#)
        .unwrap();
    assert_eq!(engine.tuning.screen_lm_chars, 0);

    let watch = Watch::default();
    engine.attach_lm(watch.lm()).unwrap();
    watch.heard.borrow_mut().clear();
    engine.set_screen_text("你等一下晚上要不要一起吃義大利麵？");
    assert!(watch.heard.borrow().is_empty());
}

#[test]
fn expired_screen_ttl_clears_preloaded_lm_prefix() {
    let (mut engine, _folder) = engine("engine_screen_ttl");
    let watch = Watch::default();
    engine.attach_lm(watch.lm()).unwrap();
    watch.heard.borrow_mut().clear();

    let chat = "你等一下晚上要不要一起吃義大利麵？";
    engine.set_screen_text(chat);
    assert_eq!(*watch.heard.borrow(), vec![format!("reset {chat}\n")]);
    engine.set_context("", None, None);

    // 1) Repeated empty `set_context` clears the expired screen prefix.
    engine.on_screen.set_text_at(chat, -1.0e9);
    watch.heard.borrow_mut().clear();
    engine.set_context("", None, None);
    assert_eq!(*watch.heard.borrow(), vec!["reset "]);
    assert!(engine.lm_screen_loaded.is_none());

    // 2) First keystroke `rank` (when the client skips redundant `set_context`) also clears it.
    engine.set_screen_text(chat);
    assert!(engine.lm_screen_loaded.is_some());
    engine.on_screen.set_text_at(chat, -1.0e9);
    watch.heard.borrow_mut().clear();
    let _ = engine.rank(&['ㄇ', 'ㄧ'], None);
    assert_eq!(
        watch.heard.borrow().first().map(String::as_str),
        Some("reset ")
    );
    assert!(engine.lm_screen_loaded.is_none());
}

// ---------------------------------------------------------------- requests

#[test]
fn bad_requests_are_refused() {
    let (mut engine, _folder) = engine("engine_bad_requests");
    let not_an_object = json!({"ok": false, "error": "a request is a JSON object"});
    assert_eq!(engine.answer("[1]"), not_an_object);
    assert_eq!(engine.answer("{\"op\": \"我的祕密")["ok"], false);
    assert!(!engine
        .answer("{\"op\": \"我的祕密")
        .to_string()
        .contains("祕密"));
    let unknown = json!({"ok": false, "error": "unknown op 'dance'"});
    assert_eq!(ask(&mut engine, json!({"op": "dance"})), unknown);
    for (request, error) in [
        (json!({"op": "commit"}), "bad word"),
        (json!({"op": "commit", "word": "a\tb"}), "bad word"),
        (json!({"op": "commit_english", "word": ""}), "bad word"),
        (json!({"op": "commit_text", "text": "\n"}), "bad text"),
    ] {
        let expected = json!({"ok": false, "error": error});
        assert_eq!(ask(&mut engine, request.clone()), expected, "{request}");
    }
    assert_eq!(engine.session.context, "");
}

#[test]
fn requests_do_what_the_daemon_does() {
    let (mut engine, _folder) = engine("engine_requests");
    let done = json!({"ok": true});
    for op in ["ping", "save", "shutdown", "abandon", "boost", "screen"] {
        assert_eq!(ask(&mut engine, json!({"op": op})), done, "{op}");
    }
    let nothing = json!({"ok": true, "candidates": [], "total": 0, "ms": 0.0});
    assert_eq!(
        ask(
            &mut engine,
            json!({"op": "rank", "symbols": "", "raw_keys": ""})
        ),
        nothing
    );
    let ranked = ask(
        &mut engine,
        json!({"op": "rank", "symbols": "ㄇㄊ", "context": "我們"}),
    );
    assert_eq!(ranked["candidates"][0], "明天");
    assert_eq!(engine.session.context, "我們");

    ask(
        &mut engine,
        json!({"op": "commit", "word": "明天", "log": {"symbols": "ㄇㄧㄊ", "rank": 1}}),
    );
    assert_eq!(
        engine.personal.pick_count("ㄇㄧㄊ", "明天"),
        0,
        "it was the first"
    );
    ask(
        &mut engine,
        json!({"op": "commit", "word": "明天", "log": {"symbols": "ㄇㄧㄊ", "rank": 2}}),
    );
    assert_eq!(engine.personal.pick_count("ㄇㄧㄊ", "明天"), 1);
    assert_eq!(
        ask(
            &mut engine,
            json!({"op": "commit_text", "text": "\u{3000}"})
        ),
        done
    );
    assert_eq!(
        ask(&mut engine, json!({"op": "commit_english", "word": "Rust"})),
        done
    );
    assert_eq!(engine.session.context, "我們明天明天\u{3000}Rust");
    let undone = json!({"ok": true, "text": "Rust"});
    assert_eq!(ask(&mut engine, json!({"op": "undo"})), undone);
}

#[test]
fn keys_without_shift_are_as_none() {
    let (mut engine, _folder) = engine("engine_raw_keys");
    let symbols: Vec<char> = "ㄇㄊ".chars().collect();
    let without = engine.rank(&symbols, None).words;
    assert_eq!(engine.rank(&symbols, Some("")).words, without);
}

#[test]
fn the_log_has_what_was_typed_and_where() {
    let folder = TempFolder::new("engine_log");
    let log = folder.0.join("log.jsonl");
    let mut engine = Engine::new(&EngineOptions {
        log_path: Some(log.clone()),
        ..options(&folder)
    })
    .unwrap();
    engine.boost_text("祕密", 60.0);
    engine.set_screen_text("祕密");
    let request = json!({"op": "commit", "word": "明天", "context": "我們", "after": "見面",
        "log": {"symbols": "ㄇㄊ", "rank": 1, "ts": 5, "context": "made up"}});
    ask(&mut engine, request);
    ask(&mut engine, json!({"op": "commit", "word": "見面"})); // without "log": not logged
    ask(
        &mut engine,
        json!({"op": "abandon", "log": {"symbols": "ㄇ"}}),
    );
    let expected = [
        json!({"word": "明天", "symbols": "ㄇㄊ", "rank": 1, "context": "我們", "prev": null,
            "after_chars": 2}),
        json!({"event": "abandon", "symbols": "ㄇ", "context": "我們明天見面", "prev": "見面"}),
    ];
    assert_eq!(log_lines(&log), expected);
}

#[test]
fn counts_are_saved_now_and_then() {
    let folder = TempFolder::new("engine_autosave");
    let path = folder.0.join("model.json");
    let mut engine = Engine::new(&EngineOptions {
        personal_path: Some(path.clone()),
        ..options(&folder)
    })
    .unwrap();
    for count in 1..=20 {
        assert!(!path.exists(), "saved after {count} commits");
        ask(&mut engine, json!({"op": "commit", "word": "明天"}));
    }
    assert!(path.exists());
}

#[test]
fn the_evaluations_can_teach_a_word() {
    let (mut engine, _folder) = engine("engine_debug");
    let learn = json!({"op": "debug_learn", "word": "明天", "prev": "我們"});
    assert_eq!(ask(&mut engine, learn)["ok"], true);
    assert_eq!(engine.personal.bigram("我們", "明天"), 1);
    ask(&mut engine, json!({"op": "debug_set_prev", "prev": "我們"}));
    assert_eq!(engine.session.prev.as_deref(), Some("我們"));
    ask(&mut engine, json!({"op": "debug_set_prev", "prev": null}));
    assert_eq!(engine.session.prev, None);
}

// ---------------------------------------------------------------- the user's words

#[test]
fn a_word_can_be_added_and_removed() {
    let (mut engine, _folder) = engine("engine_custom");
    let watch = Watch::default();
    engine.attach_lm(watch.lm()).unwrap();
    let add = json!({"op": "add_custom_word", "word": " 天明 ", "reading": "ㄊㄧㄢ ㄇㄧㄥˊ"});
    let added = ask(&mut engine, add.clone());
    let expected = json!([{"word": "天明", "readings": ["ㄊㄧㄢˉ ㄇㄧㄥˊ"]}]);
    assert_eq!(
        (&added["changed"], &added["custom"]),
        (&json!(true), &expected)
    );
    assert!(rank(&mut engine, "ㄊㄇ").contains(&"天明".to_string()));
    assert_eq!(ask(&mut engine, add)["changed"], false);

    // Without a reading, that of its characters, or the one it has.
    let guessed = ask(
        &mut engine,
        json!({"op": "add_custom_word", "word": "天們"}),
    );
    assert_eq!(guessed["custom"][0]["readings"], json!(["ㄊㄧㄢˉ ㄇㄣ˙"]));
    assert_eq!(guessed["custom"][1]["word"], "天明", "the newest first");

    engine.commit("天明", None);
    let removed = ask(
        &mut engine,
        json!({"op": "remove_custom_word", "word": "天明"}),
    );
    assert_eq!(removed["changed"], true);
    assert_eq!(removed["learned"], json!([]), "nor is it learned any more");
}

#[test]
fn a_blocked_word_is_offered_no_more() {
    let (mut engine, _folder) = engine("engine_blocked");
    let blocked = ask(&mut engine, json!({"op": "block_word", "word": "明天"}));
    assert_eq!(
        (&blocked["changed"], &blocked["blocked"]),
        (&json!(true), &json!(["明天"]))
    );
    assert!(!rank(&mut engine, "ㄇㄊ").contains(&"明天".to_string()));
    assert!(engine.state()["last_costs"].get("明天").is_none());
    ask(&mut engine, json!({"op": "unblock_word", "word": "明天"}));
    assert_eq!(rank(&mut engine, "ㄇㄊ")[0], "明天");
}

#[test]
fn learned_words_are_listed_and_forgotten() {
    let (mut engine, _folder) = engine("engine_learned");
    engine.commit("明天", None);
    engine.commit("明天", None);
    engine.commit("見面", None);
    let list = json!({"op": "list_user_words", "limit": 1});
    let listed = ask(&mut engine, list);
    assert_eq!(
        listed["learned"],
        json!([{"word": "明天", "count": 2, "picks": 0}])
    );
    assert_eq!(
        (&listed["learned_total"], &listed["changed"]),
        (&json!(2), &json!(false))
    );
    let forgotten = ask(
        &mut engine,
        json!({"op": "forget_word", "word": "明天", "query": "見"}),
    );
    assert_eq!(forgotten["changed"], true);
    assert_eq!(forgotten["learned"][0]["word"], "見面");
    assert_eq!(engine.personal.unigram("明天"), 0);
}

#[test]
fn a_word_that_cannot_be_added_says_why() {
    let (mut engine, _folder) = engine("engine_refused");
    for (word, reading, reason) in [
        ("", "", "word"),
        ("天", "", "word"),
        ("abc", "", "word"),
        ("天明", "ㄅㄆ", "reading"),
        ("天龍", "", "unknown_reading"),
    ] {
        let request = json!({"op": "add_custom_word", "word": word, "reading": reading});
        let answer = ask(&mut engine, request);
        assert_eq!(
            (&answer["ok"], &answer["reason"]),
            (&json!(false), &json!(reason)),
            "{word}"
        );
    }
    assert!(engine.personal.words().custom.is_empty());
}

// ---------------------------------------------------------------- packs

fn write_pack(folder: &TempFolder, id: &str, word: &str, reading: &str) {
    let pack = folder.0.join("packs").join(id);
    fs::create_dir_all(&pack).unwrap();
    let about = json!({"id": id, "name": id, "description": "", "version": "1", "count": 1});
    fs::write(pack.join("pack.json"), about.to_string()).unwrap();
    fs::write(pack.join("lexicon.txt"), format!("{word} {reading}\n")).unwrap();
    fs::write(pack.join("counts.occ"), format!("{word} 50\n")).unwrap();
}

#[test]
fn packs_are_turned_on_and_off() {
    for has_settings in [true, false] {
        let folder = TempFolder::new(&format!("engine_packs_{has_settings}"));
        write_pack(&folder, "names", "天明", "ㄊㄧㄢ ㄇㄧㄥˊ");
        let options = EngineOptions {
            builtin_packs_dir: Some(folder.0.join("packs")),
            config_path: has_settings.then(|| folder.0.join("config.json")),
            ..options(&folder)
        };
        let mut engine = Engine::new(&options).unwrap();
        engine.attach_lm(Watch::default().lm()).unwrap();
        let word = "天明".to_string();
        assert!(!engine.lexicon.contains(&word));

        let on = ask(
            &mut engine,
            json!({"op": "set_packs", "enabled": ["names"]}),
        );
        let expected = json!({"ok": true, "packs": [{"id": "names", "name": "names",
            "description": "", "version": "1", "count": 1, "builtin": true, "enabled": true}]});
        assert_eq!(on, expected);
        assert!(rank(&mut engine, "ㄊㄇ").contains(&word));
        assert_eq!(ask(&mut engine, json!({"op": "reload_packs"})), expected);

        for (ids, error) in [
            (json!(["nowhere"]), "no such domain pack: nowhere"),
            (json!("names"), "enabled is a list of pack ids"),
        ] {
            let refused = ask(&mut engine, json!({"op": "set_packs", "enabled": ids}));
            assert_eq!(refused, json!({"ok": false, "error": error}));
        }
        assert_eq!(ask(&mut engine, json!({"op": "list_packs"})), expected);

        let again = Engine::new(&options).unwrap();
        assert_eq!(again.lexicon.contains(&word), has_settings);
        ask(&mut engine, json!({"op": "set_packs", "enabled": []}));
        assert!(!engine.lexicon.contains(&word));
    }
}

#[test]
fn packs_can_be_chosen_for_an_evaluation() {
    let folder = TempFolder::new("engine_packs_override");
    write_pack(&folder, "names", "天明", "ㄊㄧㄢ ㄇㄧㄥˊ");
    let engine = Engine::new(&EngineOptions {
        builtin_packs_dir: Some(folder.0.join("packs")),
        overrides_json: Some(r#"{"engine": {"packs": ["names"]}}"#.into()),
        load_enabled_packs: false,
        ..options(&folder)
    });
    assert!(engine.unwrap().lexicon.contains("天明"));
}

// ---------------------------------------------------------------- the state

#[test]
fn the_state_has_what_the_evaluations_compare() {
    let (mut engine, _folder) = engine("engine_state");
    engine.set_context("我們", Some("見"), None);
    rank(&mut engine, "ㄇㄊ");
    engine.commit("明天", None);
    let state = engine.state();
    assert_eq!(state["context"], "我們明天");
    assert_eq!(
        (&state["after"], &state["prev"]),
        (&json!("見"), &json!("明天"))
    );
    assert_eq!(state["last_costs"]["明天"], 0.0);
    assert_eq!(state["counts"]["unigram"], json!({"明天": 1}));
    let keys: HashSet<&str> = state
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    for key in [
        "history_len",
        "last_pieces",
        "last_lm_scores",
        "last_abbreviated",
    ] {
        assert!(keys.contains(key), "no {key}");
    }
}
