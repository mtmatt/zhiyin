use std::path::Path;

use super::*;
use crate::test_support::small::{fusion, groups, small_lexicon, FakeLm};
use crate::zhuyin::dachen_symbol;

struct Fixture {
    lexicon: Lexicon,
    personal: PersonalModel,
    tuning: Tuning,
    context: String,
    swaps: bool,
    english: HashMap<String, String>,
    english_dict: WordSet,
    copied: CopiedWords,
    v03: Option<V03Ranker>,
    lm: Option<(FakeLm, LmJoiner)>,
    fusion: Option<NgramFusion>,
}

impl Fixture {
    fn new() -> Self {
        let own = [("mlx", "MLX"), ("md", "md")];
        Self {
            lexicon: small_lexicon(),
            personal: PersonalModel::in_memory(),
            tuning: Tuning::default(),
            context: String::new(),
            swaps: true,
            english: own.map(|(low, form)| (low.into(), form.into())).into(),
            english_dict: WordSet::new(["zebra"]),
            copied: CopiedWords::new(),
            v03: None,
            lm: None,
            fusion: None,
        }
    }

    /// With an LM that finds `text` likely.
    fn with_lm(text: &str) -> Self {
        let mut lm = FakeLm::new("");
        lm.prefer(text);
        Self {
            lm: Some((lm, LmJoiner::new())),
            ..Self::new()
        }
    }

    /// With an n-gram that finds the characters of `text` likely.
    fn with_ngram(text: &str) -> Self {
        let mut fixture = Self::new();
        fixture.fusion = Some(fusion(&fixture.lexicon, &fixture.tuning, text));
        fixture
    }

    fn search(&mut self, symbols: &[char], raw_keys: Option<&str>) -> CandidateOutput {
        let mut sources = CandidateSources {
            lexicon: &self.lexicon,
            personal: &self.personal,
            tuning: &self.tuning,
            context: &self.context,
            swaps: self.swaps,
            english: &self.english,
            english_dict: &self.english_dict,
            copied: &mut self.copied,
            screen_text: "",
            v03: self.v03.as_ref(),
            lm: self.lm.as_mut().map(|(lm, joiner)| LmParts { lm, joiner }),
            fusion: self.fusion.as_mut(),
        };
        let found = search_candidates(&mut sources, symbols, raw_keys, true);
        assert_eq!(found.order.len(), found.costs.len());
        assert!(found
            .order
            .iter()
            .all(|text| found.costs.contains_key(text)));
        found
    }

    /// What the Zhuyin symbols find.
    fn typed(&mut self, symbols: &str) -> CandidateOutput {
        let symbols: Vec<char> = symbols.chars().collect();
        self.search(&symbols, None)
    }

    /// What keys of the keyboard find.
    fn keys(&mut self, keys: &str) -> CandidateOutput {
        let symbol = |key: char| dachen_symbol(key.to_ascii_lowercase()).unwrap_or(key);
        let symbols: Vec<char> = keys.chars().map(symbol).collect();
        self.search(&symbols, Some(keys))
    }
}

impl CandidateOutput {
    fn cost(&self, text: &str) -> Option<i32> {
        self.costs.get(text).copied()
    }

    fn pieces_of(&self, text: &str) -> Vec<&str> {
        let pieces = self.pieces.get(text).into_iter().flatten();
        pieces.map(String::as_str).collect()
    }
}

#[test]
fn likely_splits_have_the_fewest_characters() {
    assert!(likely_split(&groups("ㄐㄧㄢ ㄇㄧㄢ"), 2));
    // 見面, taken apart.
    assert!(!likely_split(&groups("ㄐㄧ ㄢ ㄇㄧㄢ"), 2));
    assert!(!likely_split(&groups("ㄐ ㄧㄢ ㄇㄧㄢ"), 2));
}

#[test]
fn a_split_with_a_lone_medial_after_a_lone_initial_is_likely() {
    // 我們以前.
    assert!(likely_split(&groups("ㄨㄛ ㄇ ㄧ ㄑ"), 3));
    assert!(!likely_split(&groups("ㄨㄛ ㄇ ㄧ ㄑ"), 2));
    assert!(!likely_split(&groups("ㄨㄛ ㄇ ㄢ ㄑ"), 3));
    assert!(!likely_split(&groups("ㄧ ㄇ ㄑ"), 2));
}

#[test]
fn words_are_found_typed_whole_or_abbreviated() {
    let mut fixture = Fixture::new();
    let whole = fixture.typed("ㄇㄧㄥㄊㄧㄢ");
    assert_eq!(whole.order[0], "明天");
    assert_eq!(whole.cost("明天"), Some(0));
    assert!(whole.pieces_of("明天").is_empty());
    assert!(!whole.abbreviated);

    let abbreviated = fixture.typed("ㄇㄊ");
    assert_eq!(abbreviated.cost("明天"), Some(0));
    assert!(abbreviated.abbreviated);
    // The ㄧ of 明 skipped.
    assert_eq!(fixture.typed("ㄇㄥㄊ").cost("明天"), Some(1));
}

#[test]
fn nothing_is_found_for_nothing() {
    assert!(Fixture::with_ngram("我").typed("").order.is_empty());
}

#[test]
fn words_are_joined_by_frequency() {
    let found = Fixture::new().typed("ㄨㄛㄇㄣㄐㄧㄢㄇㄧㄢ");
    assert_eq!(found.cost("我們見面"), Some(0));
    assert_eq!(found.pieces_of("我們見面"), ["我們", "見面"]);
}

#[test]
fn a_word_joined_from_other_readings_is_a_tier_down() {
    // 不 + 會 read ㄎㄨㄞˋ.
    let found = Fixture::new().typed("ㄅㄨㄎ");
    assert_eq!(found.cost("不會"), Some(1));
    assert_eq!(found.pieces_of("不會"), ["不", "會"]);
}

#[test]
fn the_lm_joins_what_frequency_does_not() {
    // Whole syllables, and abbreviated ones.
    for typed in ["ㄇㄧㄥㄊㄧㄢㄇㄧㄥㄊㄧㄢ", "ㄇㄧㄥㄊㄇㄧㄥㄊ"] {
        assert_eq!(Fixture::new().typed(typed).cost("鳴添鳴添"), None);
        let found = Fixture::with_lm("鳴添").typed(typed);
        assert_eq!(found.cost("鳴添鳴添"), Some(0), "{typed}");
        assert_eq!(found.pieces_of("鳴添鳴添"), ["鳴", "添", "鳴", "添"]);
    }
}

#[test]
fn words_are_joined_without_the_lm_if_it_fails() {
    for typed in ["ㄇㄧㄥㄊㄧㄢㄇㄧㄥㄊㄧㄢ", "ㄇㄧㄥㄊㄇㄧㄥㄊ"] {
        let mut failing = Fixture::with_lm("鳴添");
        failing.lm.as_mut().unwrap().0.fails = true;
        assert_eq!(failing.typed(typed), Fixture::new().typed(typed));

        let mut without_kernel = Fixture::with_lm("鳴添");
        without_kernel.lm.as_mut().unwrap().0.has_kernel = false;
        assert_eq!(without_kernel.typed(typed), Fixture::new().typed(typed));
    }
}

#[test]
fn swapped_keys_are_a_tier_down() {
    let mut fixture = Fixture::new();
    let swap_cost = fixture.tuning.swap_cost;
    // For ㄨㄇ.
    assert_eq!(fixture.typed("ㄇㄨ").cost("我們"), Some(swap_cost));
    // Within a syllable, for ㄊㄧㄢ.
    assert_eq!(fixture.typed("ㄊㄢㄧ").cost("天"), Some(swap_cost));
    fixture.swaps = false;
    assert_eq!(fixture.typed("ㄇㄨ").cost("我們"), None);
}

#[test]
fn the_ngram_reads_keys_its_own_way() {
    for typed in [
        "ㄇㄧㄥㄊㄧㄢㄇㄧㄥㄊㄧㄢ", // whole
        "ㄇㄧㄥㄊㄧㄢㄇㄧㄥㄊ",     // but for the last character
        "ㄇㄧㄥㄊㄇㄊ",             // abbreviated
        "ㄇㄧㄥˊㄊㄇㄊ",            // and with a tone
    ] {
        assert_eq!(Fixture::new().typed(typed).cost("鳴添鳴添"), None);
        let found = Fixture::with_ngram("鳴添").typed(typed);
        assert_eq!(found.cost("鳴添鳴添"), Some(0), "{typed}");
        assert_eq!(found.pieces_of("鳴添鳴添"), ["鳴", "添", "鳴", "添"]);
    }
    // No reading of 鳴 has this tone.
    let found = Fixture::with_ngram("鳴添").typed("ㄇㄧㄥˇㄊㄇㄊ");
    assert_eq!(found.cost("鳴添鳴添"), None);
}

#[test]
fn the_users_english_terms_come_first() {
    let mut fixture = Fixture::new();
    fixture.personal.own.english =
        HashMap::from([("gpu".into(), HashMap::from([("GPU".into(), 2)]))]);
    fixture.personal.re_sum();
    assert_eq!(fixture.keys("mlx").cost("MLX"), Some(-1));
    assert_eq!(fixture.keys("gpu").cost("GPU"), Some(-1));
    // Two letters may well be Chinese.
    assert_eq!(fixture.keys("md").cost("md"), Some(0));
}

#[test]
fn an_english_word_is_offered_if_no_word_is_typed() {
    let mut fixture = Fixture::new();
    assert_eq!(fixture.keys("zebra").cost("zebra"), Some(0));
    assert_eq!(fixture.keys("zebrb").cost("zebrb"), None);
    fixture.tuning.english_fallback = false;
    fixture.tuning.context_english_boost = false;
    assert_eq!(fixture.keys("zebra").cost("zebra"), None);
}

#[test]
fn english_phrases_come_first() {
    assert_eq!(
        Fixture::new().keys("git status").cost("git status"),
        Some(-1)
    );
    // -1 and Python's -0.5, doubled; other costs stay.
    let found = Fixture::new().keys("i cant");
    assert_eq!(found.cost("I can't"), Some(-2));
    assert_eq!(found.cost("i cant"), Some(-1));
    assert!(found.costs.values().all(|&cost| (-2..=4).contains(&cost)));
}

#[test]
fn chinese_and_english_mix_in_a_sentence() {
    let found = Fixture::with_lm("我").keys("ji3 PyTorch");
    assert_eq!(found.order.first().map(String::as_str), Some("我 PyTorch"));
    let mut fixture = Fixture::new();
    fixture.tuning.mixed_code_switching = false;
    assert_eq!(fixture.keys("ji3 PyTorch").cost("我 PyTorch"), None);
}

#[test]
fn copied_words_are_offered() {
    let mut fixture = Fixture::new();
    let typed = "ㄇㄧㄥㄊㄐㄇㄊ";
    assert_eq!(fixture.typed(typed).cost("鳴添見鳴添"), None);
    let ttl = fixture.tuning.boost_ttl;
    fixture.copied.add_text(&fixture.lexicon, "鳴添見鳴添", ttl);
    let found = fixture.typed(typed);
    assert_eq!(found.cost("鳴添見鳴添"), Some(0));
    assert!(found.copy_scores.is_empty()); // the ranker's, which is not there
}

#[test]
fn spans_on_the_screen_are_offered_with_their_scores() {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/models/v03");
    let mut ranker = V03Ranker::open(&models).unwrap();
    assert!(ranker.ready());
    ranker.set_screen_text("鳴添見面，不會");
    let mut fixture = Fixture::new();
    assert_eq!(fixture.typed("ㄇㄊㄐㄇ").cost("鳴添見面"), None);
    fixture.v03 = Some(ranker);

    let found = fixture.typed("ㄇㄊㄐㄇ");
    assert_eq!(found.cost("鳴添見面"), Some(0));
    assert_eq!(found.pieces_of("鳴添見面"), ["鳴", "添", "見面"]);
    assert_eq!(found.copy_scores["鳴添見面"], 1.0);

    // A lexicon word is one piece.
    assert_eq!(fixture.typed("ㄐㄇ").copy_scores["見面"], 1.0);
    assert!(fixture.typed("ㄐㄇ").pieces_of("見面").is_empty());

    fixture.tuning.v03_ranking = false;
    let found = fixture.typed("ㄇㄊㄐㄇ");
    assert!(found.copy_scores.is_empty());
    assert_eq!(found.cost("鳴添見面"), None);
    fixture.tuning.v03_ranking = true;

    // The ranker takes 會 in any reading (ㄎㄨㄞˋ); the n-gram's typing model
    // knows that 不會 has another.
    let mut has_score = |keys| fixture.typed(keys).copy_scores.contains_key("不會");
    assert!(has_score("ㄅㄏ") && has_score("ㄅㄎ"));
    fixture.fusion = Some(fusion(&fixture.lexicon, &fixture.tuning, ""));
    let mut has_score = |keys| fixture.typed(keys).copy_scores.contains_key("不會");
    assert!(has_score("ㄅㄏ") && !has_score("ㄅㄎ"));
}

#[test]
fn first_symbol_beam_width_selection() {
    let mut t = Tuning::default();
    assert_eq!(t.lm_beam, 8);
    assert_eq!(t.lm_keep, 8);
    assert_eq!(t.lm_beam_abbreviated, None);
    assert_eq!(t.lm_keep_abbreviated, None);
    assert_eq!(t.lm_beam_first_symbol, Some(16));
    assert_eq!(t.lm_keep_first_symbol, Some(16));

    // Pure first-symbol abbreviations widen to 16/16 when is_wider is true.
    let first_only = groups("ㄐ ㄊ ㄊ ㄑ");
    let job = lm_join_job(&first_only, &t, true);
    assert!(!job.whole);
    assert_eq!((job.beam, job.keep), (16, 16));

    // Without is_wider, pure first-symbol stays at the base 8/8 beam.
    let narrow = lm_join_job(&first_only, &t, false);
    assert_eq!((narrow.beam, narrow.keep), (8, 8));

    // Mixed / partial-syllable inputs stay at 8/8 (avoiding latency cost on full/butlast).
    let mixed = groups("ㄐㄧㄣ ㄊㄧㄢ ㄏ");
    let mixed_job = lm_join_job(&mixed, &t, true);
    assert!(!mixed_job.whole);
    assert_eq!((mixed_job.beam, mixed_job.keep), (8, 8));

    // Past lm_max_abbreviated_groups, whole=true forces base 8/8 even for pure first-symbol.
    let long_first: Vec<String> = (0..=t.lm_max_abbreviated_groups)
        .map(|_| "ㄐ".to_string())
        .collect();
    let long_job = lm_join_job(&long_first, &t, true);
    assert!(long_job.whole);
    assert_eq!((long_job.beam, long_job.keep), (8, 8));

    // Explicit lm_beam_abbreviated / lm_keep_abbreviated takes precedence over first-symbol.
    t.lm_beam_abbreviated = Some(12);
    t.lm_keep_abbreviated = Some(10);
    assert_eq!(
        (
            lm_join_job(&first_only, &t, true).beam,
            lm_join_job(&first_only, &t, true).keep,
        ),
        (12, 10)
    );
    assert_eq!(
        (
            lm_join_job(&mixed, &t, true).beam,
            lm_join_job(&mixed, &t, true).keep,
        ),
        (12, 10)
    );

    // Turning off lm_beam_first_symbol via JSON override falls back to base 8/8.
    t.lm_beam_abbreviated = None;
    t.lm_keep_abbreviated = None;
    t.apply_overrides_json(
        r#"{"const": {"lm_beam_first_symbol": null, "lm_keep_first_symbol": null}}"#,
    )
    .unwrap();
    let disabled = lm_join_job(&first_only, &t, true);
    assert_eq!((disabled.beam, disabled.keep), (8, 8));
}

#[test]
fn first_symbol_split_guard_distinguishes_abbreviations_from_butlast() {
    let split =
        |gs: &[&str]| -> (Vec<String>, i32) { (gs.iter().map(|s| s.to_string()).collect(), 0) };

    // Pure first-symbol abbreviation (`ㄓㄕㄎ`).
    let first_only = vec![split(&["ㄓ", "ㄕ", "ㄎ"])];
    assert!(has_likely_first_symbol_split(&first_only, 3));

    // First-symbol input (`ㄅㄨㄨㄍ`, 並未完工) whose shortest split merges `ㄅㄨ`,
    // but whose `fewest + 1` initial+medial split is all single symbols.
    let merged_first = vec![
        split(&["ㄅㄨ", "ㄨ", "ㄍ"]),
        split(&["ㄅ", "ㄨ", "ㄨ", "ㄍ"]),
    ];
    assert!(has_likely_first_symbol_split(&merged_first, 3));

    // Genuine `butlast` input (`ㄨㄛㄇㄧㄥㄊ`, 我明天): shortest split has 3 groups,
    // so an all-1-char split of 6 symbols is not a likely split.
    let butlast = vec![
        split(&["ㄨㄛ", "ㄇㄧㄥ", "ㄊ"]),
        split(&["ㄨ", "ㄛ", "ㄇ", "ㄧ", "ㄥ", "ㄊ"]),
    ];
    assert!(!has_likely_first_symbol_split(&butlast, 3));
}
