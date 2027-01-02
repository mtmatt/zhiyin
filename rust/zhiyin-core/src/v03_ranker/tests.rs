//! Parity with the Python ranker (`golden.json`, by `tools/export_v03_golden.py`)
//! and the behavior `tests/test_v03_ranker.py` checks, on a mock of the ranking.

use std::cell::Cell;
use std::collections::HashSet;

use serde_json::Value;

use super::*;

const REAL_MODELS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/models/v03");
const GOLDEN: &str = include_str!("golden.json");

fn real_ranker() -> V03Ranker {
    let ranker = V03Ranker::open(Path::new(REAL_MODELS)).expect("the v0.3 models parse");
    assert!(ranker.ready(), "no usable model in {REAL_MODELS}");
    ranker
}

fn chars(text: &str) -> Vec<char> {
    text.chars().collect()
}

fn words(list: &[&str]) -> Vec<String> {
    list.iter().map(|w| w.to_string()).collect()
}

fn position(ranked: &[String], word: &str) -> usize {
    ranked.iter().position(|w| w == word).expect("still ranked")
}

// ---------------------------------------------------------------- mocks

#[derive(Default)]
struct MockLexicon {
    readings: HashMap<String, Vec<Vec<String>>>,
    syllables: HashSet<String>,
}

impl MockLexicon {
    fn new(entries: &[(&str, &str)]) -> Self {
        let mut lexicon = Self::default();
        for (word, reading) in entries {
            let reading: Vec<String> = reading.split(' ').map(str::to_string).collect();
            lexicon
                .syllables
                .extend(reading.iter().map(|s| toneless(s)));
            let readings = lexicon.readings.entry(word.to_string()).or_default();
            readings.push(reading);
        }
        lexicon
    }
}

impl V03Lexicon for MockLexicon {
    fn readings(&self, word: &str) -> Option<&[Vec<String>]> {
        self.readings.get(word).map(Vec::as_slice)
    }
    fn is_syllable(&self, toneless_syllable: &str) -> bool {
        self.syllables.contains(toneless_syllable)
    }
    /// Greedy, longest word (of up to two characters) first, as in the exporter.
    fn cut(&self, text: &str) -> Vec<String> {
        let text = chars(text);
        let mut pieces = Vec::new();
        let mut at = 0;
        while at < text.len() {
            let pair: String = text[at..].iter().take(2).collect();
            let size = if self.readings.contains_key(&pair) {
                pair.chars().count()
            } else {
                1
            };
            pieces.push(text[at..at + size].iter().collect());
            at += size;
        }
        pieces
    }
}

/// The parts of `ranking.Ranking` the ranker reads, given as plain maps.
struct MockRanking<'a> {
    ranker: &'a V03Ranker,
    lexicon: &'a MockLexicon,
    tuning: &'a Tuning,
    personal: PersonalModel,
    scores: LmScores,
    commit_bonus: HashMap<String, f64>,
    prev: String,
    after: String,
    pieces: HashMap<String, Vec<String>>,
    costs: HashMap<String, i32>,
    recent: HashMap<String, f64>,
    on_screen: HashMap<String, f64>,
    picked: HashMap<String, i64>,
    fit: HashMap<String, f64>,
    keys_logps: HashMap<String, f64>,
    adjust: HashMap<String, f64>,
    ngram: Option<HashMap<String, f64>>,
    right_ngram: Option<HashMap<String, f64>>,
    commit_bonus_seen: Cell<usize>,
}

impl<'a> MockRanking<'a> {
    fn new(ranker: &'a V03Ranker, lexicon: &'a MockLexicon, tuning: &'a Tuning) -> Self {
        Self {
            ranker,
            lexicon,
            tuning,
            personal: PersonalModel::in_memory(),
            scores: LmScores::new(),
            commit_bonus: HashMap::new(),
            prev: String::new(),
            after: String::new(),
            pieces: HashMap::new(),
            costs: HashMap::new(),
            recent: HashMap::new(),
            on_screen: HashMap::new(),
            picked: HashMap::new(),
            fit: HashMap::new(),
            keys_logps: HashMap::new(),
            adjust: HashMap::new(),
            ngram: None,
            right_ngram: None,
            commit_bonus_seen: Cell::new(0),
        }
    }

    /// All candidates by `key_score`, then reranked (`Ranking.order`).
    fn order(&mut self, symbols: &str) -> Vec<String> {
        let mut ranked: Vec<String> = self.costs.keys().cloned().collect();
        ranked.sort(); // a fixed order for ties
        ranked.sort_by(|a, b| self.key_score(b).partial_cmp(&self.key_score(a)).unwrap());
        let (ranker, tuning) = (self.ranker, self.tuning);
        ranker.rerank(self, ranked, &chars(symbols), &HashMap::new(), tuning)
    }
}

fn value_of(map: &HashMap<String, f64>, word: &str) -> f64 {
    map.get(word).copied().unwrap_or(0.0)
}

impl V03RankingView for MockRanking<'_> {
    fn lexicon(&self) -> &dyn V03Lexicon {
        self.lexicon
    }
    fn personal(&self) -> &PersonalModel {
        &self.personal
    }
    fn personal_total(&self) -> i64 {
        self.personal.total()
    }
    fn scores(&self) -> Option<&LmScores> {
        Some(&self.scores)
    }
    fn prev(&self) -> Option<&str> {
        Some(&self.prev)
    }
    fn after(&self) -> &str {
        &self.after
    }
    fn pieces(&self, word: &str) -> Option<&[String]> {
        self.pieces.get(word).map(Vec::as_slice)
    }
    fn cost(&self, word: &str) -> Option<i32> {
        self.costs.get(word).copied()
    }
    fn recent_share(&self, word: &str) -> f64 {
        value_of(&self.recent, word)
    }
    fn screen_share(&self, word: &str) -> f64 {
        value_of(&self.on_screen, word)
    }
    fn pick_count(&self, word: &str) -> i64 {
        self.picked.get(word).copied().unwrap_or(0)
    }
    fn fit(&self, word: &str) -> f64 {
        self.fit.get(word).copied().unwrap_or(1.0)
    }
    fn keys_logp(&self, word: &str) -> Option<f64> {
        self.keys_logps.get(word).copied()
    }
    fn ngram_logp(&self, word: &str) -> Option<f64> {
        self.ngram.as_ref().map(|table| table[word])
    }
    fn right_ngram_logp(&self, word: &str) -> Option<f64> {
        self.right_ngram.as_ref().map(|table| table[word])
    }
    fn word_logp(&self, word: &str, bounds: bool) -> Option<f64> {
        let seen = self.commit_bonus_seen.get().max(self.commit_bonus.len());
        self.commit_bonus_seen.set(seen);
        let bound = || self.scores.bounds.get(word).filter(|_| bounds);
        let logp = self.scores.exact.get(word).or_else(bound)?;
        Some(logp + value_of(&self.adjust, word) + value_of(&self.commit_bonus, word))
    }
    fn key_score(&self, word: &str) -> Option<f64> {
        let logp = self.word_logp(word, false)?;
        let nats = self.ranker.personal_log_bonus(self, word, self.tuning);
        let picks = self.picked.get(word);
        let bonus = picks.map_or(0.0, |&n| self.tuning.pick_bonus * (n as f64).ln_1p());
        Some(logp + nats + bonus)
    }
    fn commit_bonus_mut(&mut self) -> &mut HashMap<String, f64> {
        &mut self.commit_bonus
    }
}

// ---------------------------------------------------------------- parity with Python

fn golden() -> (Value, MockLexicon) {
    let golden: Value = serde_json::from_str(GOLDEN).unwrap();
    let lexicon = MockLexicon {
        readings: serde_json::from_value(golden["readings"].clone()).unwrap(),
        syllables: serde_json::from_value(golden["syllables"].clone()).unwrap(),
    };
    (golden, lexicon)
}

fn list(value: &Value) -> &[Value] {
    value.as_array().unwrap()
}

fn text(value: &Value) -> &str {
    value.as_str().unwrap()
}

fn strings(value: &Value) -> Vec<String> {
    serde_json::from_value(value.clone()).unwrap()
}

fn float(value: &Value) -> f64 {
    text(value).parse().unwrap()
}

fn floats(value: &Value) -> HashMap<String, f64> {
    let entries = value.as_object().unwrap().iter();
    entries.map(|(key, v)| (key.clone(), float(v))).collect()
}

fn bits(value: &Value) -> Vec<u32> {
    serde_json::from_value(value.clone()).unwrap()
}

fn bits_of(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// How far from `golden.json` a value may be, in units in the last place. The
/// golden values were made on macOS, whose libm (`log1p`, `exp`) Rust calls
/// too, so there they match to the bit; glibc and the MSVC runtime round some
/// of those functions the other way in the last bit.
const LIBM_ULPS: u64 = if cfg!(target_os = "macos") { 0 } else { 4 };

fn ulps_f64(a: f64, b: f64) -> u64 {
    if a == b {
        0
    } else if a.is_sign_negative() != b.is_sign_negative() {
        u64::MAX
    } else {
        a.to_bits().abs_diff(b.to_bits())
    }
}

fn ulps_f32(a: f32, b: f32) -> u64 {
    if a == b {
        0
    } else if a.is_sign_negative() != b.is_sign_negative() {
        u64::MAX
    } else {
        u64::from(a.to_bits().abs_diff(b.to_bits()))
    }
}

#[test]
fn slip_channel_matches_python() {
    let (golden, _) = golden();
    let mut fallback = DirichletSlipChannel::open(Path::new("/nonexistent.npz")).unwrap();
    for (count, value) in fallback.counts[..9].iter_mut().zip(0..) {
        *count = value;
    }
    fallback.recompute();
    let two_rows = &fallback.log_post[..2 * CHANNEL_DIM];
    assert_eq!(bits_of(two_rows), bits(&golden["channel_log_post"]));

    let channel = real_ranker().channel;
    for slip in list(&golden["slips"]) {
        let logp = channel.channel_logp(&chars(text(&slip[0])), &chars(text(&slip[1])));
        assert_eq!(logp, float(&slip[2]), "{slip}");
    }
}

#[test]
fn style_id_matches_python() {
    let (golden, lexicon) = golden();
    for style in list(&golden["styles"]) {
        let got = infer_style_id_norm(&chars(text(&style[0])), &lexicon);
        assert_eq!(got, float(&style[1]), "{style}");
    }
}

#[test]
fn copy_spans_match_python_in_order() {
    let (golden, lexicon) = golden();
    let mut ranker = real_ranker();
    for case in list(&golden["spans"]) {
        ranker.set_screen_text(text(&case["screen"]));
        let splits = segmentations(&chars(text(&case["symbols"])), 256, None);
        let copied = strings(&case["copied"]);
        let got = ranker.copy_matches(&lexicon, &splits, &copied, text(&case["context"]));
        let want: Vec<(String, f64)> = list(&case["want"])
            .iter()
            .map(|pair| (text(&pair[0]).to_string(), float(&pair[1])))
            .collect();
        assert_eq!(got, want, "{}", case["symbols"]);
    }
}

#[test]
fn features_scores_and_order_match_python() {
    let (golden, lexicon) = golden();
    let tuning = Tuning::default();
    for (index, case) in list(&golden["rankings"]).iter().enumerate() {
        let mut ranker = real_ranker();
        ranker.set_screen_text(text(&case["screen_text"]));
        let mut ranking = MockRanking::new(&ranker, &lexicon, &tuning);
        ranking.prev = text(&case["prev"]).to_string();
        ranking.after = text(&case["after"]).to_string();
        ranking.pieces = serde_json::from_value(case["pieces"].clone()).unwrap();
        ranking.costs = serde_json::from_value(case["costs"].clone()).unwrap();
        ranking.picked = serde_json::from_value(case["picked"].clone()).unwrap();
        ranking.personal.summed.uni = serde_json::from_value(case["uni"].clone()).unwrap();
        ranking.personal.summed.bi = list(&case["bi"])
            .iter()
            .map(|b| (text(&b[0]), text(&b[1]), b[2].as_i64().unwrap()))
            .map(|(prev, word, n)| ((prev.to_string(), word.to_string()), n))
            .collect();
        ranking.recent = floats(&case["recent"]);
        ranking.on_screen = floats(&case["on_screen"]);
        ranking.fit = floats(&case["fit"]);
        ranking.keys_logps = floats(&case["keys_logps"]);
        ranking.adjust = floats(&case["adjust"]);
        ranking.scores.exact = floats(&case["exact"]);
        ranking.scores.bounds = floats(&case["bounds"]);
        ranking.scores.commit = floats(&case["commit"]);
        let right: String = ranking.after.chars().take(tuning.right_lm_chars).collect();
        ranking.scores.right = floats(&case["right_lm"])
            .into_iter()
            .map(|(word, logp)| ((word, right.clone()), logp))
            .collect();
        ranking.ngram = case["ngram"].is_object().then(|| floats(&case["ngram"]));
        ranking.right_ngram = case["right_ngram"]
            .is_object()
            .then(|| floats(&case["right_ngram"]));

        let cands = strings(&case["cands"]);
        let symbols = chars(text(&case["symbols"]));
        let copy_scores = floats(&case["copy_scores"]);
        for (word, want) in cands.iter().zip(list(&case["want_bonuses"])) {
            let bonus = ranker.personal_log_bonus(&ranking, word, &tuning);
            let want = float(want);
            assert!(
                ulps_f64(bonus, want) <= LIBM_ULPS,
                "case {index}: bonus of {word}: {bonus} != {want}"
            );
        }
        let rows = ranker.build_features(&mut ranking, &cands, &symbols, &copy_scores, &tuning);
        assert_eq!(rows.len(), cands.len());
        for ((row, want), word) in rows.iter().zip(list(&case["want_features"])).zip(&cands) {
            for ((value, want), (name, _)) in row.iter().zip(bits(want)).zip(V03_FEATURES) {
                let want = f32::from_bits(want);
                assert!(
                    ulps_f32(*value, want) <= LIBM_ULPS,
                    "case {index}: {name} of {word}: {value} != {want}"
                );
            }
        }
        let scores = ranker.score_rows(&rows, &tuning).unwrap();
        let want_scores = bits(&case["want_scores"]);
        assert_eq!(scores.len(), want_scores.len(), "case {index}");
        for (score, want) in scores.iter().zip(want_scores) {
            let want = f32::from_bits(want);
            assert!(
                ulps_f32(*score, want) <= LIBM_ULPS,
                "case {index}: score {score} != {want}"
            );
        }
        let ranked = ranker.rerank(&mut ranking, cands, &symbols, &copy_scores, &tuning);
        assert_eq!(ranked, strings(&case["want_ranked"]), "case {index}");
        assert!(
            ranking.commit_bonus.is_empty(),
            "the commit bonus was put back"
        );
    }
}

// ---------------------------------------------------------------- models

#[test]
fn feature_schema_is_monotone_where_it_should_be() {
    assert!(V03_FEATURES[..14]
        .iter()
        .all(|(_, monotone)| *monotone == 1));
    assert!(V03_FEATURES[14..]
        .iter()
        .all(|(_, monotone)| *monotone == 0));
    assert_eq!(V03_FEATURES[BASE_SCORE_COL].0, "base_score");
}

#[test]
fn real_channel_is_a_distribution_per_row() {
    let channel = real_ranker().channel;
    assert_eq!(channel.counts.iter().sum::<i32>(), 4000);
    for row in channel.log_post.chunks_exact(CHANNEL_DIM) {
        let total: f64 = row.iter().map(|&lp| f64::from(lp).exp()).sum();
        assert!((total - 1.0).abs() < 1e-5, "{total}");
    }
}

#[test]
fn corrupt_channel_is_an_error() {
    let mut bytes = fs::read(Path::new(REAL_MODELS).join(V03_CHANNEL_FILE)).unwrap();
    bytes[100] ^= 0xFF;
    assert!(DirichletSlipChannel::from_npz(&bytes).is_err());
    assert!(DirichletSlipChannel::from_npz(&bytes[..1000]).is_err());
}

#[test]
fn missing_models_leave_the_ranker_not_ready() {
    let ranker = V03Ranker::open(Path::new("/nonexistent")).unwrap();
    assert!(!ranker.ready());
    let lexicon = MockLexicon::default();
    let tuning = Tuning::default();
    let mut ranking = MockRanking::new(&ranker, &lexicon, &tuning);
    let ranked = words(&["乙", "甲"]);
    let got = ranker.rerank(
        &mut ranking,
        ranked.clone(),
        &['ㄐ'],
        &HashMap::new(),
        &tuning,
    );
    assert_eq!(got, ranked);
}

#[test]
fn model_dir_falls_back_to_the_checkout() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let models = root.join("data/models/v03");
    let nowhere = Path::new("/nonexistent/v03");
    assert_eq!(resolve_v03_model_dir(&models, nowhere, false), models);
    assert_eq!(resolve_v03_model_dir(nowhere, &root, false), models);
    assert_eq!(
        resolve_v03_model_dir(nowhere, &root.join("engine"), true),
        models
    );
    assert_eq!(
        resolve_v03_model_dir(nowhere, &root.join("engine"), false),
        nowhere
    );
}

/// Standard normal samples (Box-Muller over a 64-bit LCG).
fn normal_samples(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    let mut uniform = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    move || (-2.0 * uniform().ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos()
}

#[test]
fn deleting_personal_data_never_raises_a_score() {
    let ranker = real_ranker();
    let mut normal = normal_samples(7);
    let rows: Vec<FeatureRow> = (0..2000)
        .map(|_| {
            let mut row: FeatureRow = std::array::from_fn(|_| (-3.0 + 2.5 * normal()) as f32);
            row[9] = row[9].abs(); // a log1p of picks
            row
        })
        .collect();
    let report = ranker.verify_deletion_monotonicity(&rows, &Tuning::default());
    assert!(report.passed, "{report:?}");
}

#[test]
fn a_score_raised_by_deletion_is_reported() {
    // One split, on column 7 (personal_uni_log): the lower side scores higher.
    let model = "max_feature_idx=19\nTree=0\nnum_leaves=2\nsplit_feature=7\nthreshold=0\n\
                 decision_type=2\nleft_child=-1\nright_child=-2\nleaf_value=1 0\n";
    let ranker = V03Ranker {
        lgbm: Some(LgbmModel::from_str(model).unwrap()),
        ..real_ranker()
    };
    let rows = [[1.0; V03_NUM_FEATURES], [-1.0; V03_NUM_FEATURES]];
    let report = ranker.verify_deletion_monotonicity(&rows, &Tuning::default());
    assert!(!report.passed);
    assert_eq!(report.violations, 1);
    assert!((report.max_upward_drift - 0.08).abs() < 1e-6, "{report:?}");
}

// ---------------------------------------------------------------- behavior

/// Keys, and the words typed so with their LM scores, best first.
const INPUTS: [(&str, [(&str, &str, f64); 5]); 3] = [
    (
        "ㄕㄐ",
        [
            ("時間", "ㄕˊ ㄐㄧㄢˉ", -2.0),
            ("世界", "ㄕˋ ㄐㄧㄝˋ", -2.2),
            ("設計", "ㄕㄜˋ ㄐㄧˋ", -2.4),
            ("事件", "ㄕˋ ㄐㄧㄢˋ", -2.6),
            ("實際", "ㄕˊ ㄐㄧˋ", -2.8),
        ],
    ),
    (
        "ㄐㄉ",
        [
            ("覺得", "ㄐㄩㄝˊ ㄉㄜ˙", -2.0),
            ("決定", "ㄐㄩㄝˊ ㄉㄧㄥˋ", -2.2),
            ("進度", "ㄐㄧㄣˋ ㄉㄨˋ", -2.4),
            ("簡單", "ㄐㄧㄢˇ ㄉㄢˉ", -2.6),
            ("階段", "ㄐㄧㄝˉ ㄉㄨㄢˋ", -2.8),
        ],
    ),
    (
        "ㄓㄉ",
        [
            ("知道", "ㄓˉ ㄉㄠˋ", -2.0),
            ("值得", "ㄓˊ ㄉㄜ˙", -2.2),
            ("制度", "ㄓˋ ㄉㄨˋ", -2.4),
            ("重點", "ㄓㄨㄥˋ ㄉㄧㄢˇ", -2.6),
            ("找到", "ㄓㄠˇ ㄉㄠˋ", -2.8),
        ],
    ),
];

fn input_lexicon() -> MockLexicon {
    let entries = INPUTS.iter().flat_map(|(_, words)| words);
    MockLexicon::new(
        &entries
            .map(|&(w, reading, _)| (w, reading))
            .collect::<Vec<_>>(),
    )
}

fn ranking_of<'a>(
    ranker: &'a V03Ranker,
    lexicon: &'a MockLexicon,
    tuning: &'a Tuning,
    words: &[(&str, &str, f64)],
) -> MockRanking<'a> {
    let mut ranking = MockRanking::new(ranker, lexicon, tuning);
    for &(word, _, logp) in words {
        ranking.costs.insert(word.to_string(), 0);
        ranking.scores.exact.insert(word.to_string(), logp);
    }
    ranking
}

#[test]
fn five_commits_lift_the_fourth_word_to_the_top() {
    let (ranker, lexicon, tuning) = (real_ranker(), input_lexicon(), Tuning::default());
    for (keys, words) in &INPUTS {
        let mut ranking = ranking_of(&ranker, &lexicon, &tuning, words);
        let target = ranking.order(keys)[3].clone();
        for _ in 0..5 {
            ranking.personal.learn(&target, None);
        }
        ranking
            .recent
            .insert(target.clone(), 5.0 / tuning.recent_words as f64);
        assert_eq!(ranking.order(keys)[0], target, "{keys}");
    }
}

#[test]
fn text_on_the_screen_lifts_its_words() {
    let (lexicon, tuning) = (input_lexicon(), Tuning::default());
    let (keys, words) = &INPUTS[0];
    let mut ranker = real_ranker();
    let before = ranking_of(&ranker, &lexicon, &tuning, words).order(keys);
    let target = &before[3];

    ranker.set_screen_text(&format!("{target} {target} {target}"));
    let mut ranking = ranking_of(&ranker, &lexicon, &tuning, words);
    ranking
        .on_screen
        .insert(target.clone(), 3.0 / tuning.screen_min_words as f64);
    assert!(position(&ranking.order(keys), target) < 3);
}

#[test]
fn picks_count_at_least_as_much_as_in_v02() {
    let (ranker, lexicon, tuning) = (real_ranker(), input_lexicon(), Tuning::default());
    let (keys, words) = &INPUTS[2];
    let mut ranking = ranking_of(&ranker, &lexicon, &tuning, words);
    let probe = ranking.order(keys)[1].clone();
    for picks in 1..=2 {
        ranking.picked.insert(probe.clone(), picks);
        // v0.2's key with no personal counts: the LM's share of the mixture and the pick bonus.
        let v02_key = |word: &str| {
            let p = tuning.mixture_weights.0 * ranking.scores.exact[word].exp();
            p.ln() + tuning.pick_bonus * (ranking.pick_count(word) as f64).ln_1p()
        };
        let better = |w: &&String| v02_key(w) > v02_key(&probe);
        let v02_position = ranking.costs.keys().filter(better).count();
        assert!(position(&ranking.order(keys), &probe) <= v02_position);
    }
}

#[test]
fn copy_trie_discovers_a_span_on_the_screen() {
    let lexicon = MockLexicon::new(&[
        ("知", "ㄓˉ"),
        ("音", "ㄧㄣˉ"),
        ("測", "ㄘㄜˋ"),
        ("試", "ㄕˋ"),
    ]);
    let mut ranker = real_ranker();
    ranker.set_screen_text("正在執行知音測試流程");
    let splits = segmentations(&chars("ㄓㄧㄘㄕ"), 256, None);
    let matched = ranker.copy_matches(&lexicon, &splits, &[], "");
    assert_eq!(matched, [("知音測試".to_string(), 1.0)]);
}

#[test]
fn copy_trie_reads_eight_splits() {
    let lexicon = MockLexicon::new(&[("知", "ㄓˉ"), ("音", "ㄧㄣˉ")]);
    let other = (words(&["ㄅ", "ㄅ"]), 0);
    let wanted = (words(&["ㄓ", "ㄧ"]), 2);
    let matches = |place: usize| {
        let mut splits = vec![other.clone(); place - 1];
        splits.push(wanted.clone());
        DachenCopyTrie.match_spans(&lexicon, &splits, "知音", &[], "")
    };
    assert_eq!(matches(8), [("知音".to_string(), 0.5)]);
    assert_eq!(matches(9), []);
}

#[test]
fn a_phrase_counts_by_its_pieces() {
    let (ranker, lexicon, tuning) = (real_ranker(), input_lexicon(), Tuning::default());
    let mut ranking = MockRanking::new(&ranker, &lexicon, &tuning);
    let bonus = |ranking: &MockRanking| ranker.personal_log_bonus(ranking, "時間設計", &tuning);
    assert_eq!(bonus(&ranking), 0.0);

    let mut last = 0.0;
    let steps: [fn(&mut MockRanking); 4] = [
        |r| r.personal.learn("時間", None),
        |r| r.personal.learn("設計", Some("時間")),
        |r| r.recent.extend([("設計".to_string(), 0.01)]),
        |r| r.on_screen.extend([("時間".to_string(), 0.02)]),
    ];
    for step in steps {
        step(&mut ranking);
        let now = bonus(&ranking);
        assert!(now > last, "{now} <= {last}");
        last = now;
    }
}

#[test]
fn cold_start_bonus_is_quadratic_in_the_unigram_rate() {
    let (ranker, lexicon) = (real_ranker(), input_lexicon());
    let with = Tuning::default();
    let without = Tuning {
        v03_uni_cold_bonus: 0.0,
        ..with.clone()
    };
    let mut ranking = MockRanking::new(&ranker, &lexicon, &with);
    ranking.personal.learn("時間", None);
    ranking.personal.learn("世界", None);
    let gained = ranker.personal_log_bonus(&ranking, "時間", &with)
        - ranker.personal_log_bonus(&ranking, "時間", &without);
    assert!(
        (gained - with.v03_uni_cold_bonus * 0.25).abs() < 1e-12,
        "{gained}"
    );
}

#[test]
fn only_exactly_scored_words_of_the_best_cost_are_reordered() {
    let (ranker, lexicon, tuning) = (real_ranker(), input_lexicon(), Tuning::default());
    let (keys, inputs) = &INPUTS[0];
    let mut ranking = ranking_of(&ranker, &lexicon, &tuning, inputs);
    ranking.costs.insert("世界".to_string(), 1);
    ranking.scores.exact.remove("設計");
    ranking.scores.bounds.insert("設計".to_string(), -0.1);
    ranking.scores.exact.insert("實際".to_string(), -0.5);
    let ranked = words(&["時間", "世界", "設計", "事件", "實際"]);
    let got = ranker.rerank(&mut ranking, ranked, &chars(keys), &HashMap::new(), &tuning);
    assert_eq!(got, words(&["實際", "時間", "事件", "世界", "設計"]));
}

#[test]
fn all_commit_bonuses_are_in_place_while_scores_are_read() {
    let (ranker, lexicon, tuning) = (real_ranker(), input_lexicon(), Tuning::default());
    let (keys, inputs) = &INPUTS[0];
    let mut ranking = ranking_of(&ranker, &lexicon, &tuning, inputs);
    for (word, _, _) in inputs {
        ranking.scores.commit.insert(word.to_string(), -1.0);
    }
    ranking.commit_bonus.insert("時間".to_string(), 0.5);
    let one = words(&["時間"]);
    ranker.build_features(&mut ranking, &one, &chars(keys), &HashMap::new(), &tuning);
    assert_eq!(ranking.commit_bonus_seen.get(), inputs.len());
    assert_eq!(
        ranking.commit_bonus,
        HashMap::from([("時間".to_string(), 0.5)])
    );
}

// ---------------------------------------------------------------- helpers

#[test]
fn sums_round_as_in_numpy_and_python() {
    // Each 1.0 added to 1e16 or -1e16 is lost; from left to right the sum would be 5.
    let values = [1e16, 1.0, -1e16, 1.0, 1.0, 1.0, 1.0, 1.0];
    assert_eq!(pairwise_sum(&values), 4.0);
    assert_eq!(python_sum([1e16, 1.0, -1e16].into_iter()), 1.0);
    assert_eq!(python_sum(std::iter::empty()), 0.0);
}

#[test]
fn last_chars_counts_characters() {
    assert_eq!(last_chars("知音abc", 4), "音abc");
    assert_eq!(last_chars("知音", 9), "知音");
    assert_eq!(last_chars("", 9), "");
}
