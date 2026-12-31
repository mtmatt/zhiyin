//! The rules of the ranking, each on a lexicon of a few words and an LM told what
//! to say. That all of it orders like Python's is for `tests/ranking_parity.rs`.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering as Atomic};
use std::sync::Arc;

use zhiyin_lm::backend::{EvalBase, TrimLevel};

use super::*;
use crate::char_ngram::{CharNgramParts, CharNgramTable};
use crate::ngram::{build_parts, NgramLexicon};
use crate::personal::{with_custom_words, LexiconView, PackWords};

// ---------------------------------------------------------------- the LM

const COMMIT: u32 = 1;
const UNTOLD: f32 = -9.0;

/// An LM whose tokens are characters: `text` -> the log-probabilities told of what
/// follows it.
struct ToldLm {
    next: HashMap<String, HashMap<u32, f32>>,
    last_lp: Vec<f32>,
    evaluated: HashSet<Vec<u32>>,
    /// How many prefixes each pass evaluated.
    passes: Vec<usize>,
    /// Whether every pass fails.
    is_broken: bool,
}

impl ToldLm {
    fn new() -> Self {
        Self {
            next: HashMap::new(),
            last_lp: vec![UNTOLD; 0x1_0000],
            evaluated: HashSet::new(),
            passes: Vec::new(),
            is_broken: false,
        }
    }

    /// The characters of `text` have these log-probabilities, each after the ones
    /// before it; the last one repeats.
    fn tell(&mut self, text: &str, logps: &[f32]) {
        for (place, (start, ch)) in text.char_indices().enumerate() {
            let logp = logps[place.min(logps.len() - 1)];
            self.tell_next(&text[..start], u32::from(ch), logp);
        }
    }

    fn tell_commit(&mut self, text: &str, logp: f32) {
        self.tell_next(text, COMMIT, logp);
    }

    fn tell_next(&mut self, before: &str, token: u32, logp: f32) {
        let next = self.next.entry(before.to_string()).or_default();
        next.insert(token, logp);
        if before.is_empty() {
            self.last_lp[token as usize] = logp;
        }
    }

    fn logp(&self, prefix: &[u32], token: u32) -> f32 {
        let before: String = prefix.iter().filter_map(|&id| char::from_u32(id)).collect();
        let next = self.next.get(&before);
        *next.and_then(|next| next.get(&token)).unwrap_or(&UNTOLD)
    }

    fn check(&self) -> Result<(), String> {
        (!self.is_broken).then_some(()).ok_or("broken".to_string())
    }

    fn is_evaluated(&self, text: &str) -> bool {
        self.evaluated.contains(&self.encode(text))
    }
}

impl ContextLm for ToldLm {
    fn commit_token_id(&self) -> Option<u32> {
        Some(COMMIT)
    }
    fn encode(&self, text: &str) -> Vec<u32> {
        text.chars().map(u32::from).collect()
    }
    fn encode_cand(&self, phrase: &str) -> Vec<u32> {
        self.encode(phrase)
    }
    fn first_token(&mut self, phrases: &[&str]) -> Result<(Vec<f64>, Vec<usize>), String> {
        self.check()?;
        let ids = phrases.iter().map(|phrase| self.encode(phrase));
        Ok(ids
            .map(|ids| (f64::from(self.logp(&[], ids[0])), ids.len()))
            .unzip())
    }
    fn partial_score(&mut self, phrase: &str, commit_weight: f64) -> Option<(f64, bool)> {
        let ids = self.encode(phrase);
        let mut score = f64::from(self.logp(&[], ids[0]));
        for end in 1..ids.len() {
            if !self.evaluated.contains(&ids[..end]) {
                return Some((score, false));
            }
            score += f64::from(self.logp(&ids[..end], ids[end]));
        }
        if commit_weight != 0.0 {
            if !self.evaluated.contains(&ids) {
                return Some((score, false));
            }
            score += commit_weight * f64::from(self.logp(&ids, COMMIT));
        }
        Some((score, true))
    }
    fn score_tree(&mut self, phrases: &[&str], commit_weight: f64) -> Result<Vec<f64>, String> {
        let mut prefixes = Vec::new();
        for phrase in phrases {
            let ids = self.encode(phrase);
            let ends = ids.len() + usize::from(commit_weight != 0.0);
            prefixes.extend((1..ends).map(|end| ids[..end].to_vec()));
        }
        self.eval_prefixes(&prefixes, EvalBase::Current)?;
        let scores = phrases.iter().map(|p| self.partial_score(p, commit_weight));
        Ok(scores.flatten().map(|(score, _)| score).collect())
    }
    fn eval_prefixes(&mut self, prefixes: &[Vec<u32>], _: EvalBase) -> Result<usize, String> {
        self.check()?;
        let before = self.evaluated.len();
        for prefix in prefixes {
            self.evaluated
                .extend((1..=prefix.len()).map(|end| prefix[..end].to_vec()));
        }
        let new = self.evaluated.len() - before;
        self.passes.push(new);
        Ok(new)
    }
    fn last_lp(&self) -> Option<&[f32]> {
        Some(&self.last_lp)
    }
    fn prefix_lp_at(&self, prefix: &[u32], token: u32, _: EvalBase) -> Option<f32> {
        let is_evaluated = self.evaluated.contains(prefix);
        is_evaluated.then(|| self.logp(prefix, token))
    }
    fn has_prefix(&self, prefix: &[u32], _: EvalBase) -> bool {
        self.evaluated.contains(prefix)
    }
    fn clear_prefix_cache(&mut self) {
        self.evaluated.clear();
    }

    fn set_tail_healing(&mut self, _: bool) {}
    fn tail_heal_active(&mut self) -> bool {
        false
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
    fn healed_cand(&mut self, _: &str) -> (bool, Vec<u32>) {
        unreachable!()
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
    fn score_cached(&mut self, _: &[&str]) -> Result<Vec<f64>, String> {
        unreachable!()
    }
    fn precompute_tokens(&mut self, _: &[u32]) -> Result<usize, String> {
        unreachable!()
    }
}

// ---------------------------------------------------------------- the lexicon

/// (word, readings with spaces between the syllables, corpus count).
type Words<'a> = &'a [(&'a str, &'a [&'a str], u32)];

const WORDS: Words = &[
    ("行", &["ㄒㄧㄥˊ", "ㄏㄤˊ"], 900),
    ("形", &["ㄒㄧㄥˊ"], 500),
    ("型", &["ㄒㄧㄥˊ"], 300),
    ("刑", &["ㄒㄧㄥˊ"], 100),
    ("第", &["ㄉㄧˋ"], 800),
    ("地", &["ㄉㄧˋ"], 700),
    ("的", &["ㄉㄧˋ", "ㄉㄜ˙"], 9000),
    ("目的", &["ㄇㄨˋ ㄉㄧˋ"], 20),
    ("真的", &["ㄓㄣ ㄉㄜ˙"], 2000),
    ("李", &["ㄌㄧˇ"], 700),
    ("裡", &["ㄌㄧˇ"], 600),
    ("里", &["ㄌㄧˇ"], 400),
    ("電", &["ㄉㄧㄢˋ"], 800),
    ("單", &["ㄉㄢ"], 100),
    ("一", &["ㄧ"], 9000),
    ("藝", &["ㄧˋ"], 50),
    ("他", &["ㄊㄚ"], 900),
    ("她", &["ㄊㄚ"], 800),
    ("條", &["ㄊㄧㄠˊ"], 200),
    ("碼", &["ㄇㄚˇ"], 200),
    ("馬", &["ㄇㄚˇ"], 700),
    ("條碼", &["ㄊㄧㄠˊ ㄇㄚˇ"], 100),
    ("前", &["ㄑㄧㄢˊ"], 800),
    ("綴", &["ㄓㄨㄟˋ"], 20),
    ("可以", &["ㄎㄜˇ ㄧˇ"], 900),
    ("口音", &["ㄎㄡˇ ㄧㄣ"], 300),
    ("開業", &["ㄎㄞ ㄧㄝˋ"], 200),
    ("考驗", &["ㄎㄠˇ ㄧㄢˋ"], 100),
];

/// A folder of its own for one test, deleted with it.
struct TempFolder(PathBuf);

impl TempFolder {
    fn new() -> Self {
        static MADE: AtomicU64 = AtomicU64::new(0);
        let number = MADE.fetch_add(1, Atomic::Relaxed);
        let name = format!("zhiyin_ranking_{}_{number}", std::process::id());
        let folder = std::env::temp_dir().join(name);
        fs::create_dir_all(folder.join("mcbopomofo")).unwrap();
        Self(folder)
    }
}

impl Drop for TempFolder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn lexicon_of(words: Words) -> Lexicon {
    let (mut mappings, mut base, mut counts) = (String::new(), String::new(), String::new());
    for (word, readings, count) in words {
        counts += &format!("{word} {count}\n");
        for reading in *readings {
            if word.chars().count() == 1 {
                base += &format!("{word} {reading} keys x big5\n");
            } else {
                mappings += &format!("{word} {reading}\n");
            }
        }
    }
    let folder = TempFolder::new();
    let write = |name: &str, text: &str| {
        fs::write(folder.0.join("mcbopomofo").join(name), text).unwrap();
    };
    write("BPMFMappings.txt", &mappings);
    write("BPMFBase.txt", &base);
    write("phrase.occ", &counts);
    Lexicon::from_text(&folder.0).unwrap()
}

/// The lexicon as the typing model and the v0.3 ranker read it.
struct View<'a>(&'a Lexicon);

impl TypingLexicon for View<'_> {
    fn readings_version(&self) -> u64 {
        self.0.readings_version()
    }
    fn readings_of_word(&self, word: &str) -> &[Vec<String>] {
        self.0.word_readings(word).unwrap_or(&[])
    }
    fn single_char_readings(&self) -> Vec<(char, Vec<String>)> {
        let single = |word: &str| {
            let mut chars = word.chars();
            chars.next().filter(|_| chars.next().is_none())
        };
        let syllables = |word| {
            self.0
                .readings_of(word)
                .iter()
                .map(|r| r.concat())
                .collect()
        };
        let words = self.0.words();
        words
            .filter_map(|word| Some((single(word)?, syllables(word))))
            .collect()
    }
    fn reading_use_for(&self, ch: char, syllable: &str) -> f64 {
        let uses = self.0.reading_use(ch.encode_utf8(&mut [0; 4]));
        uses.iter()
            .filter(|(read, _)| *read == syllable)
            .map(|(_, count)| count)
            .sum()
    }
    fn reading_use_total(&self, ch: char) -> f64 {
        let uses = self.0.reading_use(ch.encode_utf8(&mut [0; 4]));
        uses.iter().map(|(_, count)| count).sum()
    }
    fn cut(&self, text: &str) -> Vec<String> {
        self.0.cut(text)
    }
}

impl NgramLexicon for View<'_> {
    fn reading_in_use(&self, ch: char, syllable: &str) -> bool {
        self.0.reading_in_use(ch.encode_utf8(&mut [0; 4]), syllable)
    }
}

impl V03Lexicon for View<'_> {
    fn readings(&self, word: &str) -> Option<&[Vec<String>]> {
        self.0.word_readings(word)
    }
    fn is_syllable(&self, toneless_syllable: &str) -> bool {
        self.0.syllables().contains(toneless_syllable)
    }
    fn cut(&self, text: &str) -> Vec<String> {
        self.0.cut(text)
    }
}

/// Of characters alone, as often as the lexicon has them.
fn fusion_of(lexicon: &Lexicon, tuning: &Tuning) -> NgramFusion {
    let view = View(lexicon);
    let (chars, char_counts): (Vec<u32>, Vec<u32>) = view
        .single_char_readings()
        .into_iter()
        .map(|(ch, _)| {
            let count = lexicon.occ(ch.encode_utf8(&mut [0; 4]));
            (u32::from(ch), count.round() as u32)
        })
        .unzip();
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
    NgramFusion::new(build_parts(Arc::new(table.unwrap()), &view, tuning), &view)
}

// ---------------------------------------------------------------- the engine

struct NoJoins;

impl RescueJoins for NoJoins {
    fn by_frequency(&mut self, _: &[String]) -> Vec<(String, i32)> {
        Vec::new()
    }
    fn led_by_lm(
        &mut self,
        _: &mut dyn ContextLm,
        _: &[String],
        _: usize,
        _: usize,
        _: bool,
    ) -> Vec<(String, i32)> {
        Vec::new()
    }
}

/// All that a ranking reads. The LM, the n-gram and the v0.3 ranker may be left out.
struct Engine {
    lexicon: Lexicon,
    personal: PersonalModel,
    lm: Option<ToldLm>,
    scores: LmScores,
    fusion: Option<NgramFusion>,
    v03: Option<V03Ranker>,
    recent: RecentWords,
    on_screen: OnScreenWords,
    copied: CopiedWords,
    context: String,
    after: String,
    tuning: Tuning,
    config: RankConfig,
    polish_tables: PolishCharTables,
    reorder_tables: ReorderTables,
}

impl Engine {
    /// With the LM alone, and no rescue.
    fn new() -> Self {
        let lexicon = lexicon_of(WORDS);
        let toned: Vec<String> = (View(&lexicon).single_char_readings().into_iter())
            .flat_map(|(_, syllables)| syllables)
            .collect();
        Self {
            personal: PersonalModel::in_memory(),
            lm: Some(ToldLm::new()),
            scores: LmScores::new(),
            fusion: None,
            v03: None,
            recent: RecentWords::new(),
            on_screen: OnScreenWords::new(),
            copied: CopiedWords::new(),
            context: String::new(),
            after: String::new(),
            tuning: Tuning::default(),
            config: RankConfig {
                swaps: false,
                fuzzy: false,
                ..RankConfig::default()
            },
            polish_tables: warmup_polish_tables(&lexicon),
            reorder_tables: ReorderTables::new(
                toned.iter().map(String::as_str),
                lexicon.syllables().iter().map(String::as_str),
            ),
            lexicon,
        }
    }

    fn with_ngram() -> Self {
        let mut engine = Self::new();
        engine.fusion = Some(fusion_of(&engine.lexicon, &engine.tuning));
        engine
    }

    fn lm(&mut self) -> &mut ToldLm {
        self.lm.as_mut().unwrap()
    }

    fn set_context(&mut self, context: &str) {
        self.context = context.to_string();
        if let Some(fusion) = &mut self.fusion {
            fusion.set_context(context);
        }
        self.forget_scores();
    }

    fn forget_scores(&mut self) {
        if let Some(lm) = &mut self.lm {
            self.scores.forget(lm);
        }
    }

    fn add_custom(&mut self, word: &str, reading: &str) {
        let reading = reading.split(' ').map(str::to_string).collect();
        self.personal.add_custom(word, vec![reading]);
        let words = with_custom_words(&PackWords::default(), &self.personal.words().custom);
        self.lexicon.use_packs(&words, &self.personal);
    }

    /// Do `act` with the input of `symbols`, whose candidates are `costs`.
    fn with_input<T>(
        &mut self,
        symbols: &str,
        costs: &[(&str, i32)],
        act: impl FnOnce(RankInput) -> T,
    ) -> T {
        let symbols: Vec<char> = symbols.chars().collect();
        let view = View(&self.lexicon);
        let scores = &mut self.scores;
        let lm = self.lm.as_mut();
        act(RankInput {
            symbols: &symbols,
            costs: costs
                .iter()
                .map(|&(w, cost)| (w.to_string(), cost))
                .collect(),
            found_order: costs.iter().map(|(w, _)| w.to_string()).collect(),
            pieces: HashMap::new(),
            abbreviated: false,
            copy_scores: HashMap::new(),
            lexicon: &self.lexicon,
            typing_lexicon: &view,
            v03_lexicon: &view,
            personal: &self.personal,
            lm: lm.map(|lm| (lm as &mut dyn ContextLm, scores)),
            fusion: self.fusion.as_mut(),
            v03: self.v03.as_ref(),
            recent: &self.recent,
            on_screen: &self.on_screen,
            copied: &mut self.copied,
            context: &self.context,
            prev: None,
            after: &self.after,
            tuning: &self.tuning,
            config: self.config.clone(),
            polish_tables: &self.polish_tables,
            reorder_tables: &self.reorder_tables,
            joins: &mut NoJoins,
        })
    }

    fn rank(&mut self, symbols: &str, costs: &[(&str, i32)]) -> Vec<String> {
        self.with_input(symbols, costs, |input| rank(input).words)
    }

    /// Rank candidates that all match as typed.
    fn rank_exact(&mut self, symbols: &str, words: &[&str]) -> Vec<String> {
        let costs: Vec<(&str, i32)> = words.iter().map(|&word| (word, 0)).collect();
        self.rank(symbols, &costs)
    }
}

/// The place of `word`.
fn place(ranked: &[String], word: &str) -> usize {
    let place = ranked.iter().position(|ranked| ranked == word);
    place.unwrap_or_else(|| panic!("no {word} in {ranked:?}"))
}

// ---------------------------------------------------------------- the order

#[test]
fn nothing_to_rank() {
    assert_eq!(Engine::new().rank("ㄎ", &[]), [""; 0]);
}

#[test]
fn without_an_lm_what_the_user_types_then_the_corpus_orders() {
    let mut engine = Engine::new();
    engine.lm = None;
    engine.personal.learn("考驗", None);
    let costs = [("可以", 1), ("開業", 0), ("口音", 0), ("考驗", 0)];
    assert_eq!(
        engine.rank("ㄎㄧ", &costs),
        ["考驗", "口音", "開業", "可以"]
    );
}

#[test]
fn equals_stay_in_the_order_found() {
    let mut engine = Engine::new();
    engine.lm = None;
    for words in [["甲乙", "丙丁", "戊己"], ["戊己", "甲乙", "丙丁"]] {
        assert_eq!(engine.rank_exact("ㄎㄧ", &words), words);
    }
}

#[test]
fn candidates_left_out_of_the_order_found_come_last() {
    let costs = ["丙", "乙", "甲"].map(|word| (word.to_string(), 0));
    let found_order = ["甲", "丁", "甲"].map(str::to_string).to_vec();
    assert_eq!(
        in_found_order(&HashMap::from(costs), found_order),
        ["甲", "丙", "乙"]
    );
}

#[test]
fn how_well_a_word_matches_comes_before_its_score() {
    let mut engine = Engine::new();
    engine.lm().tell("可以", &[-1.0]);
    engine.lm().tell("口音", &[-8.0]);
    let costs = [("可以", 1), ("口音", 0)];
    assert_eq!(engine.rank("ㄎㄧ", &costs), ["口音", "可以"]);
}

#[test]
fn a_classic_score_mixes_the_lm_with_the_users_counts() {
    let mut engine = Engine::new();
    engine.tuning.full_char_bonus = 0.0;
    engine.lm().tell("他", &[-2.0]);
    engine.personal.learn("他", None);
    engine.personal.learn("她", None);
    let score = engine.with_input("ㄊㄚ", &[("他", 0)], |input| {
        Ranking::new(input).key("他", false).score
    });
    let (lm_weight, uni_weight, _) = engine.config.weights;
    let expected = (lm_weight * (-2.0f64).exp() + uni_weight * 0.5).ln();
    assert!((score - expected).abs() < 1e-12, "{score}, not {expected}");
}

#[test]
fn the_v03_ranker_adds_nats_for_what_the_user_types() {
    let mut engine = Engine::new();
    let models = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/models/v03");
    engine.v03 = Some(V03Ranker::open(models.as_ref()).unwrap());
    engine.lm().tell("可以", &[-2.0]);
    engine.lm().tell("口音", &[-2.2]);
    assert_eq!(
        engine.rank_exact("ㄎㄧ", &["可以", "口音"]),
        ["可以", "口音"]
    );

    engine.personal.learn("口音", None);
    assert_eq!(
        engine.rank_exact("ㄎㄧ", &["可以", "口音"]),
        ["口音", "可以"]
    );
    engine.tuning.v03_ranking = false;
    let is_in_use = |input: RankInput| Ranking::new(input).v03.is_some();
    assert!(!engine.with_input("ㄎㄧ", &[("可以", 0)], is_in_use));
}

#[test]
fn a_pronoun_the_user_never_wrote_yields_to_the_default() {
    let mut engine = Engine::new();
    engine.lm().tell("她", &[-2.0]);
    engine.lm().tell("他", &[-2.1]);
    assert_eq!(engine.rank_exact("ㄊㄚ", &["她", "他"]), ["他", "她"]);
    engine.set_context("她說");
    assert_eq!(engine.rank_exact("ㄊㄚ", &["她", "他"]), ["她", "他"]);
}

// ---------------------------------------------------------------- what the LM is asked

#[test]
fn a_word_whose_bound_cannot_reach_page_one_costs_no_pass() {
    let mut engine = Engine::new();
    engine.config.exact_top = Some(1);
    engine.tuning.commit_weight = 0.0;
    engine.lm().tell("前", &[-3.0]);
    engine.lm().tell("可以", &[-1.0, -4.0]);
    engine.lm().tell("口音", &[-7.0, 0.0]);
    let ranked = engine.rank_exact("ㄎㄧ", &["口音", "可以", "前"]);
    assert_eq!(ranked, ["前", "可以", "口音"]);
    assert!(engine.lm().is_evaluated("可"));
    assert!(!engine.lm().is_evaluated("口"));
    assert_eq!(engine.scores.bounds["口音"], -7.0);
}

#[test]
fn page_one_is_as_if_every_word_were_scored() {
    // The first tokens mislead: the best bound is the worst word.
    let tell = |engine: &mut Engine| {
        engine.tuning.commit_top = 0;
        engine.tuning.commit_weight = 0.0;
        engine.lm().tell("可以", &[-1.0, -9.0]);
        engine.lm().tell("口音", &[-2.0, -5.0]);
        engine.lm().tell("開業", &[-3.0, -1.0]);
        engine.lm().tell("考驗", &[-4.0, -2.0]);
    };
    let words = ["可以", "口音", "開業", "考驗"];
    let best_first = ["開業", "考驗", "口音", "可以"];

    let mut all_exact = Engine::new();
    tell(&mut all_exact);
    all_exact.config.exact_top = None;
    assert_eq!(all_exact.rank_exact("ㄎㄧ", &words), best_first);
    assert_eq!(all_exact.lm().passes, [4]);

    let mut budgeted = Engine::new();
    tell(&mut budgeted);
    budgeted.config.exact_top = Some(2);
    budgeted.config.prefix_budget = Some(2);
    let ranked = budgeted.rank_exact("ㄎㄧ", &words);
    assert_eq!(ranked[..2], best_first[..2]);
    let passes = &budgeted.lm().passes;
    assert_eq!(passes.len(), 2, "{passes:?}");
    assert!(passes[0] <= 2, "{passes:?}");
}

#[test]
fn only_the_first_words_and_the_users_are_scored() {
    let mut engine = Engine::new();
    engine.config.top_k = 1;
    engine.personal.learn("考驗", None);
    engine.personal.learn("考驗", None);
    engine.personal.learn("開業", None);
    let costs = [
        ("可以", 0),
        ("口音", 0),
        ("開業", 0),
        ("考驗", 0),
        ("可一", 0),
    ];
    let scored = engine.with_input("ㄎㄧ", &costs, |input| Ranking::new(input).scored);
    assert_eq!(scored, ["考驗", "開業", "可一"]);
}

#[test]
fn an_lm_that_fails_leaves_the_order_to_frequency() {
    let mut engine = Engine::with_ngram();
    engine.config = RankConfig::default(); // with the rescues
    engine.lm().is_broken = true;
    for after in ["", "嗎"] {
        engine.after = after.to_string();
        let ranked = engine.rank_exact("ㄉㄢㄧˋ", &["單藝", "口音", "可以"]);
        assert_eq!(ranked, ["可以", "口音", "單藝"]);
    }
}

// ---------------------------------------------------------------- what follows the word

#[test]
fn a_word_that_ends_well_passes_one_that_does_not() {
    let mut engine = Engine::new();
    engine.lm().tell("可以", &[-1.0]);
    engine.lm().tell("口音", &[-1.2]);
    engine.lm().tell_commit("可以", -9.0);
    engine.lm().tell_commit("口音", -1.0);
    assert_eq!(
        engine.rank_exact("ㄎㄧ", &["可以", "口音"]),
        ["口音", "可以"]
    );

    engine.forget_scores();
    engine.tuning.commit_weight = 0.0;
    assert_eq!(
        engine.rank_exact("ㄎㄧ", &["可以", "口音"]),
        ["可以", "口音"]
    );
}

#[test]
fn with_commit_top_zero_every_score_has_the_commit() {
    let mut engine = Engine::new();
    engine.tuning.commit_top = 0;
    engine.lm().tell("可以", &[-1.0, -2.0]);
    engine.lm().tell_commit("可以", -4.0);
    engine.rank_exact("ㄎㄧ", &["可以"]);
    let expected = -3.0 + engine.tuning.commit_weight * -4.0;
    assert!((engine.scores.exact["可以"] - expected).abs() < 1e-12);
    assert!(engine.scores.commit.is_empty());
}

#[test]
fn english_ends_as_well_as_the_median_word() {
    let mut engine = Engine::new();
    for (word, commit) in [("可以", -1.0), ("口音", -5.0), ("開業", -3.0)] {
        engine.lm().tell_commit(word, commit);
    }
    engine.lm().tell_commit("key", -20.0);
    engine.rank_exact("ㄎㄧ", &["可以", "口音", "開業", "key"]);
    assert_eq!(engine.scores.commit["口音"], -5.0);
    assert_eq!(engine.scores.commit["key"], -3.0);

    engine.forget_scores();
    engine.tuning.context_english_boost = false;
    engine.rank_exact("ㄎㄧ", &["可以", "口音", "開業", "key"]);
    assert_eq!(engine.scores.commit["key"], -20.0);
}

#[test]
fn the_text_after_the_cursor_ranks_the_first_words_again() {
    let mut engine = Engine::new();
    engine.lm().tell("可以", &[-1.0]);
    engine.lm().tell("口音", &[-1.2]);
    engine.lm().tell("可以重", &[-1.0, -1.0, -9.0]);
    engine.lm().tell("口音重", &[-1.2, -1.2, -1.0]);
    let words = ["可以", "口音"];
    assert_eq!(engine.rank_exact("ㄎㄧ", &words), ["可以", "口音"]);

    engine.forget_scores();
    engine.after = "重".to_string();
    assert_eq!(engine.rank_exact("ㄎㄧ", &words), ["口音", "可以"]);
    assert!(
        engine.scores.commit.is_empty(),
        "nothing ends before more text"
    );

    engine.tuning.right_lm_top = 1;
    assert_eq!(engine.rank_exact("ㄎㄧ", &words), ["可以", "口音"]);
}

// ---------------------------------------------------------------- the user's words

#[test]
fn an_added_word_below_page_one_moves_to_its_end() {
    let words = |text: &str| -> Vec<String> { text.chars().map(String::from).collect() };
    let tuning = Tuning::default();
    assert_eq!((tuning.custom_page, tuning.custom_page_slots), (4, 2));
    let moved = |ranked: &str, custom: &str| {
        with_custom_on_first_page(words(ranked), &tuning, |word| custom.contains(word)).concat()
    };
    assert_eq!(moved("甲乙丙丁戊己庚", "己"), "甲乙丙己丁戊庚");
    assert_eq!(moved("甲乙丙丁戊己庚", "戊己庚"), "甲乙戊己丙丁庚");
    assert_eq!(moved("甲乙丙丁戊己庚", "乙"), "甲乙丙丁戊己庚");
    assert_eq!(moved("甲乙丙", "丙"), "甲乙丙");
}

#[test]
fn an_added_word_is_on_page_one_only_if_typed_so() {
    for (cost, expected) in [(0, 3), (1, 5)] {
        let mut engine = Engine::new();
        engine.tuning.custom_bonus = 0.0;
        engine.add_custom("口一", "ㄎㄡˇ ㄧ");
        for (word, logp) in [
            ("可以", -1.0),
            ("口音", -1.1),
            ("開業", -1.2),
            ("考驗", -1.3),
        ] {
            engine.lm().tell(word, &[logp]);
        }
        let costs = [
            ("可以", 0),
            ("口音", 0),
            ("開業", 0),
            ("考驗", 0),
            ("可一", 0),
        ];
        let ranked = engine.rank("ㄎㄧ", &[&costs[..], &[("口一", cost)]].concat());
        assert_eq!(place(&ranked, "口一"), expected, "{ranked:?}");
    }
}

#[test]
fn a_blocked_word_is_never_offered() {
    let mut engine = Engine::new();
    engine.lm().tell("可以", &[-1.0]);
    engine.personal.block("可以");
    assert_eq!(engine.rank_exact("ㄎㄧ", &["可以", "口音"]), ["口音"]);
}

// ---------------------------------------------------------------- mistyped keys

/// ㄉㄢㄧˋ, which is 電 with two keys swapped, or 單一 if one insists.
fn swapped_keys() -> Engine {
    let mut engine = Engine::new();
    engine.config.swaps = true;
    engine.lm().tell("單一", &[-9.0]);
    engine.lm().tell("電", &[-1.0]);
    engine
}

#[test]
fn a_word_with_swapped_keys_is_rescued() {
    let mut engine = swapped_keys();
    let ranked = engine.rank_exact("ㄉㄢㄧˋ", &["單藝"]);
    assert_eq!(ranked, ["電", "單藝"]);

    engine.config.swaps = false;
    assert_eq!(engine.rank_exact("ㄉㄢㄧˋ", &["單藝"]), ["單藝"]);
}

#[test]
fn a_word_with_a_mistyped_key_is_rescued() {
    // ㄋ is next to ㄊ on the keyboard.
    let mut engine = Engine::new();
    engine.config.fuzzy = true;
    engine.lm().tell("尿馬", &[-9.0]);
    engine.lm().tell("條碼", &[-1.0]);
    let ranked = engine.rank_exact("ㄋㄧㄠˊㄇㄚˇ", &["尿馬"]);
    assert_eq!(ranked, ["條碼", "尿馬"]);
    assert!(!engine.scores.exact.contains_key("條碼"));

    engine.config.fuzzy = false;
    assert_eq!(engine.rank_exact("ㄋㄧㄠˊㄇㄚˇ", &["尿馬"]), ["尿馬"]);
}

#[test]
fn the_score_of_a_rescued_word_is_not_remembered() {
    let mut engine = swapped_keys();
    engine.rank_exact("ㄉㄢㄧˋ", &["單藝"]);
    assert!(engine.scores.exact.contains_key("單藝"));
    assert!(!engine.scores.exact.contains_key("電"));
}

#[test]
fn a_blocked_word_is_not_rescued() {
    let mut engine = swapped_keys();
    engine.personal.block("電");
    assert_eq!(engine.rank_exact("ㄉㄢㄧˋ", &["單藝"]), ["單藝"]);
}

#[test]
fn an_added_name_is_not_taken_for_a_mistake() {
    let mut engine = swapped_keys();
    engine.add_custom("單藝", "ㄉㄢ ㄧˋ");
    assert_eq!(engine.rank_exact("ㄉㄢㄧˋ", &["單藝"]), ["單藝"]);
}

// ---------------------------------------------------------------- homophones

const SENTENCE_KEYS: &str = "ㄊㄧㄠˊㄇㄚˇㄑㄧㄢˊㄓㄨㄟˋㄊㄧㄠˊㄇㄚˇ";

/// The LM finds 條碼前綴條碼 likely, and 條馬 odd once 前 follows.
fn told_of_barcodes() -> Engine {
    let mut engine = Engine::with_ngram();
    engine.lm().tell("條馬前綴條碼", &[-1.0, -2.0, -9.0, -1.0]);
    engine.lm().tell("條碼前綴條碼", &[-1.0, -3.0, -1.0]);
    engine
}

#[test]
fn a_homophone_that_fits_the_whole_sentence_is_found() {
    let mut engine = told_of_barcodes();
    let ranked = engine.rank_exact(SENTENCE_KEYS, &["條馬前綴條碼"]);
    assert_eq!(ranked[0], "條碼前綴條碼");
    assert_eq!(place(&ranked, "條馬前綴條碼"), 1);

    engine.tuning.homophone_polish = false;
    engine.forget_scores();
    assert_eq!(
        engine.rank_exact(SENTENCE_KEYS, &["條馬前綴條碼"]),
        ["條馬前綴條碼"]
    );
}

#[test]
fn a_sentence_not_typed_in_full_has_no_homophones() {
    let mut engine = told_of_barcodes();
    let costs = [("條馬前綴條碼", 1)];
    assert_eq!(engine.rank(SENTENCE_KEYS, &costs), ["條馬前綴條碼"]);
    let keys = "ㄊㄇㄑㄓㄊㄇ";
    assert_eq!(engine.rank_exact(keys, &["條馬前綴條碼"]), ["條馬前綴條碼"]);
}

#[test]
fn characters_are_listed_by_syllable_the_commonest_first() {
    let tables = warmup_polish_tables(&lexicon_of(WORDS));
    assert_eq!(tables.chars("ㄒㄧㄥˊ", true), ['行', '形', '型', '刑']);
    assert_eq!(tables.chars("ㄌㄧ", false), ['李', '裡', '里']);
    assert_eq!(tables.chars("ㄌㄧ", true), ['\0'; 0]);
}

// ---------------------------------------------------------------- single characters (Plan C)

const XING: [&str; 4] = ["刑", "型", "形", "行"];

/// The LM has the order of ㄒㄧㄥˊ backwards.
fn told_of_xing() -> Engine {
    let mut engine = Engine::with_ngram();
    for (word, logp) in XING.iter().zip([-3.0, -3.8, -4.6, -5.4]) {
        engine.lm().tell(word, &[logp]);
    }
    engine
}

/// Ranked with and without `Tuning::single_char_polish`.
fn polished_and_not(engine: &mut Engine, symbols: &str, words: &[&str]) -> [Vec<String>; 2] {
    [true, false].map(|is_on| {
        engine.tuning.single_char_polish = is_on;
        engine.forget_scores();
        engine.rank_exact(symbols, words)
    })
}

#[test]
fn a_toned_character_alone_is_ordered_by_everyday_use() {
    let mut engine = told_of_xing();
    let [polished, plain] = polished_and_not(&mut engine, "ㄒㄧㄥˊ", &XING);
    assert_eq!(polished, ["行", "形", "型", "刑"]);
    assert_eq!(plain[0], "刑");
    engine.set_context("「");
    let [polished, _] = polished_and_not(&mut engine, "ㄒㄧㄥˊ", &XING);
    assert_eq!(polished[0], "行");
}

#[test]
fn the_characters_exchange_places_only_among_themselves() {
    let mut engine = told_of_xing();
    engine.tuning.commit_weight = 0.0;
    engine.lm().tell("x", &[-5.0]);
    let words = [&XING[..], &["x"]].concat();
    let [polished, plain] = polished_and_not(&mut engine, "ㄒㄧㄥˊ", &words);
    assert!((1..4).contains(&place(&plain, "x")), "{plain:?}");
    assert_eq!(place(&polished, "x"), place(&plain, "x"));
    assert_ne!(polished, plain);
}

#[test]
fn keys_without_a_tone_are_left_alone() {
    let mut engine = told_of_xing();
    for context in ["", "「"] {
        engine.set_context(context);
        let [polished, plain] = polished_and_not(&mut engine, "ㄒㄧㄥ", &XING);
        assert_eq!(polished, plain);
        assert_eq!(polished[0], "刑");
    }
}

#[test]
fn a_character_after_chinese_is_left_to_the_lm() {
    let mut engine = told_of_xing();
    engine.set_context("前");
    let [polished, plain] = polished_and_not(&mut engine, "ㄒㄧㄥˊ", &XING);
    assert_eq!(polished, plain);
    assert_eq!(polished[0], "刑");
}

#[test]
fn a_character_rarely_read_so_stays_behind() {
    // 的 is by far the commonest, but read ㄉㄜ˙.
    let mut engine = Engine::with_ngram();
    for word in ["的", "地", "第"] {
        engine.lm().tell(word, &[-3.0]);
    }
    let ranked = engine.rank_exact("ㄉㄧˋ", &["的", "地", "第"]);
    assert_eq!(ranked, ["第", "地", "的"]);
}

#[test]
fn the_spellings_of_a_character_keep_their_order() {
    // 裡 and 里 share their counts, which together are more than those of 李.
    for context in ["", "「"] {
        let mut engine = Engine::with_ngram();
        engine.set_context(context);
        for (word, logp) in [("李", -2.9), ("裡", -3.0), ("里", -3.0)] {
            engine.lm().tell(word, &[logp]);
        }
        let ranked = engine.rank_exact("ㄌㄧˇ", &["里", "李", "裡"]);
        assert_eq!(ranked[0], "裡", "{ranked:?}");
        assert!(place(&ranked, "裡") < place(&ranked, "里"), "{ranked:?}");
    }
}

#[test]
fn a_spelling_below_page_one_stays_below_the_better_one() {
    let mut engine = Engine::with_ngram();
    engine.config.exact_top = Some(2);
    for (word, logp) in [("李", -2.0), ("裡", -2.1), ("里", -2.0)] {
        engine.lm().tell(word, &[logp]);
    }
    let costs = [("里", 0), ("李", 0), ("裡", 0)];
    let (head, better, worse) = engine.with_input("ㄌㄧˇ", &costs, |input| {
        let mut ranking = Ranking::new(input);
        let ranked = ranking.order();
        assert!(!ranking.single_override.is_empty());
        let logp = |word| ranking.word_logp(word, false).unwrap();
        (ranked[..2].to_vec(), logp("裡"), logp("里"))
    });
    assert!(!head.contains(&"里".to_string()), "{head:?}");
    assert!(worse < better, "{worse} and {better}");
}

#[test]
fn a_character_on_page_one_by_the_users_picks_keeps_its_own_score() {
    let mut engine = told_of_xing();
    engine.config.exact_top = Some(3);
    engine.lm().tell("刑", &[-8.0]);
    for _ in 0..20 {
        engine.personal.learn_pick("ㄒㄧㄥˊ", "刑", 1);
    }
    let costs = XING.map(|word| (word, 0));
    engine.with_input("ㄒㄧㄥˊ", &costs, |input| {
        let mut ranking = Ranking::new(input);
        let ranked = ranking.order();
        assert!(place(&ranked, "刑") < 3, "{ranked:?}");
        assert!(!ranking.single_override.is_empty());
        assert!(!ranking.single_override.contains_key("刑"));
        // No other character of the page took its score, to fall below the page.
        let others: Vec<&String> = ranked.iter().filter(|word| *word != "刑").collect();
        for pair in others.windows(2) {
            let [above, below] = [pair[0], pair[1]].map(|word| ranking.key(word, false));
            assert!(above.compare(&below).is_ge(), "{ranked:?}");
        }
    });
}

#[test]
fn everyday_use_orders_with_commit_top_zero_too() {
    let mut engine = told_of_xing();
    engine.tuning.commit_top = 0;
    assert_eq!(
        engine.rank_exact("ㄒㄧㄥˊ", &XING),
        ["行", "形", "型", "刑"]
    );
}

#[test]
fn ranking_twice_changes_nothing() {
    let mut engine = told_of_xing();
    let first = engine.rank_exact("ㄒㄧㄥˊ", &XING);
    assert_eq!(engine.rank_exact("ㄒㄧㄥˊ", &XING), first);
}
