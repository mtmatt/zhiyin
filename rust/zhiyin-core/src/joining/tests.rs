use super::*;
use crate::test_support::small::{fusion, groups, pack, small_lexicon, FakeLm};

struct Fixture {
    lexicon: Lexicon,
    personal: PersonalModel,
    tuning: Tuning,
    lm: FakeLm,
    joiner: LmJoiner,
}

impl Fixture {
    fn new() -> Self {
        Self {
            lexicon: small_lexicon(),
            personal: PersonalModel::in_memory(),
            tuning: Tuning::default(),
            lm: FakeLm::new(""),
            joiner: LmJoiner::new(),
        }
    }

    fn preferring(text: &str) -> Self {
        let mut fixture = Self::new();
        fixture.lm.prefer(text);
        fixture
    }

    fn by_frequency(&self, spaced: &str, keep: usize) -> Vec<Join> {
        join_by_frequency(&self.lexicon, &self.personal, &groups(spaced), 4, keep)
    }

    fn join(&mut self, jobs: &[JoinJob]) -> Result<Vec<Vec<Join>>, String> {
        let mut sources = JoinSources {
            lexicon: &self.lexicon,
            personal: &self.personal,
            tuning: &self.tuning,
            lm: &mut self.lm,
        };
        self.joiner.join(&mut sources, jobs)
    }

    fn join_one(&mut self, spaced: &str) -> Vec<Join> {
        self.join(&[job(spaced)]).unwrap().remove(0)
    }

    fn dag_join(&mut self, typed: &str, fusion: Option<&mut NgramFusion>) -> Vec<Join> {
        let mut sources = JoinSources {
            lexicon: &self.lexicon,
            personal: &self.personal,
            tuning: &self.tuning,
            lm: &mut self.lm,
        };
        self.joiner
            .dag_join(&mut sources, typed, 8, 10, fusion)
            .unwrap()
    }
}

fn job(spaced: &str) -> JoinJob {
    JoinJob {
        groups: groups(spaced),
        beam: 8,
        keep: 8,
        whole: false,
    }
}

fn join_made_of(pieces: &[&str], quality: i32) -> Join {
    let pieces = pieces.iter().map(|piece| piece.to_string());
    (pieces.clone().collect(), pieces.collect(), quality)
}

fn texts(joins: &[Join]) -> Vec<&str> {
    joins.iter().map(|(text, ..)| text.as_str()).collect()
}

// ---------------------------------------------------------------- by frequency

#[test]
fn the_commonest_words_are_joined() {
    let fixture = Fixture::new();
    let joins = fixture.by_frequency("ㄨㄛ ㄇㄣ ㄐㄧㄢ ㄇㄧㄢ", 6);
    assert_eq!(joins[0], join_made_of(&["我們", "見面"], 0));
    assert!(joins.contains(&join_made_of(&["我", "們", "見面"], 0)));
    assert_eq!(
        fixture.by_frequency("ㄨㄛ ㄇㄣ ㄐㄧㄢ ㄇㄧㄢ", 1),
        joins[..1]
    );
}

#[test]
fn a_join_has_two_words_or_more() {
    let fixture = Fixture::new();
    let joins = fixture.by_frequency("ㄇㄧㄥ ㄊㄧㄢ", 6);
    assert!(joins.iter().all(|(_, pieces, _)| pieces.len() == 2));
    assert!(fixture.by_frequency("ㄇㄧㄥ", 6).is_empty());
    assert!(fixture.by_frequency("ㄇㄧㄥ ㄆㄛ", 6).is_empty());
}

#[test]
fn a_join_matches_as_well_as_its_worst_word() {
    let fixture = Fixture::new();
    // ㄇㄥ skips the ㄧ of 明.
    let joins = fixture.by_frequency("ㄨㄛ ㄇㄥ", 6);
    assert_eq!(joins[0], join_made_of(&["我", "明"], 1));
}

#[test]
fn words_the_user_writes_are_joined_first() {
    let mut fixture = Fixture::new();
    assert_eq!(fixture.by_frequency("ㄨㄛ ㄇㄧㄥ", 6)[0].0, "我明");
    fixture.personal.own.uni.insert("鳴".to_string(), 50);
    fixture.personal.re_sum();
    fixture.lexicon.counts_changed(None);
    assert_eq!(fixture.by_frequency("ㄨㄛ ㄇㄧㄥ", 6)[0].0, "我鳴");
}

// ---------------------------------------------------------------- led by the LM

#[test]
fn the_lm_picks_the_words_joined() {
    let mut fixture = Fixture::preferring("我鳴添");
    let joins = fixture.join_one("ㄨㄛ ㄇㄧㄥ ㄊ");
    assert_eq!(joins[0], join_made_of(&["我", "鳴", "添"], 0));
    // Not what only skipping a symbol matches: frequency joins those.
    assert!(fixture.join_one("ㄨㄛ ㄇㄥ").is_empty());
}

#[test]
fn jobs_are_answered_in_their_order() {
    let mut fixture = Fixture::new();
    let mut jobs = [
        job("ㄨㄛ ㄇㄧㄥ ㄊㄧㄢ"),
        job("ㄅㄨ ㄏㄨㄟ"),
        job("ㄨㄛ ㄇㄧㄥ"),
    ];
    jobs[1].keep = 1;
    let joined = fixture.join(&jobs).unwrap();
    assert_eq!(joined.len(), 3);
    assert_eq!(joined[1], [join_made_of(&["不", "會"], 0)]);
    for (job, joins) in jobs.iter().zip(&joined) {
        let alone = Fixture::new().join(std::slice::from_ref(job)).unwrap();
        assert_eq!(&alone[0], joins, "{:?}", job.groups);
        assert!(!joins.is_empty() && joins.len() <= job.keep);
    }
    assert!(fixture.join(&[]).unwrap().is_empty());
}

#[test]
fn whole_joins_words_spelled_out_alone() {
    let mut fixture = Fixture::new();
    let mut abbreviated = job("ㄨㄛ ㄇ ㄊㄧㄢ");
    assert!(!fixture.join(&[abbreviated.clone()]).unwrap()[0].is_empty());
    abbreviated.whole = true;
    assert!(fixture.join(&[abbreviated]).unwrap()[0].is_empty());
    let mut spelled = job("ㄨㄛˇ ㄇㄧㄥ ㄊㄧㄢ");
    spelled.whole = true;
    let joined = fixture.join(&[spelled]).unwrap();
    assert!(texts(&joined[0]).contains(&"我明天"));
}

#[test]
fn few_words_share_a_first_token() {
    let mut fixture = Fixture::new();
    let mut wide = job("ㄅㄨ ㄉㄚ");
    (wide.beam, wide.keep) = (100, 100);
    let joined = fixture.join(&[wide]).unwrap();
    let mut found = texts(&joined[0]);
    found.sort_unstable();
    // The commonest of eight.
    let mut expected = ["不七", "不人", "不倨", "不前", "不去", "不呲"];
    expected.sort_unstable();
    assert_eq!(found, expected);
}

#[test]
fn the_lm_is_not_asked_again_until_the_context_changes() {
    let mut fixture = Fixture::new();
    let first = fixture.join_one("ㄨㄛ ㄇㄧㄥ ㄊㄧㄢ ㄐㄧㄢ");
    fixture.lm.clear_prefix_cache();
    fixture.lm.passes = 0;
    // Its texts are scored again, in one pass, but none is searched for.
    assert_eq!(fixture.join_one("ㄨㄛ ㄇㄧㄥ ㄊㄧㄢ ㄐㄧㄢ"), first);
    assert!(fixture.lm.passes <= 1, "{} passes", fixture.lm.passes);

    fixture.joiner.forget();
    fixture.lm.clear_prefix_cache();
    fixture.lm.passes = 0;
    assert_eq!(fixture.join_one("ㄨㄛ ㄇㄧㄥ ㄊㄧㄢ ㄐㄧㄢ"), first);
    assert!(fixture.lm.passes >= 3, "{} passes", fixture.lm.passes);
}

#[test]
fn full_memos_change_no_join() {
    let keys = ["ㄨㄛ", "ㄇㄧㄥ", "ㄊㄧㄢ", "ㄐㄧㄢ", "ㄨㄛ", "ㄇ", "ㄊㄧㄢ"];
    for limit in [0, 1, 5, 20] {
        let mut fixture = Fixture::new();
        fixture.joiner = LmJoiner::with_limits(limit, limit);
        for end in 1..=keys.len() {
            fixture.lm.clear_prefix_cache();
            let (spaced, typed) = (keys[..end].join(" "), keys[..end].concat());
            let mut fresh = Fixture::new();
            assert_eq!(fixture.join_one(&spaced), fresh.join_one(&spaced));
            let joined = fixture.dag_join(&typed, None);
            assert_eq!(joined, fresh.dag_join(&typed, None));
        }
    }
}

/// The LM is not asked about the known job's texts, which it has forgotten, so their
/// next words must not be forgotten while the new job's are added.
#[test]
fn a_full_memo_keeps_what_a_step_needs() {
    let (known, new) = (job("ㄨㄛ ㄇㄧㄥ ㄊㄧㄢ"), job("ㄅㄨ ㄉㄚ"));
    let mut fixture = Fixture::new();
    let expected = fixture.join(&[known.clone()]).unwrap().remove(0);
    let remembered = fixture.joiner.next_words.len();
    // So that it fills up at every point of the next search.
    for limit in remembered..2 * remembered {
        let mut fixture = Fixture::new();
        fixture.join(&[known.clone()]).unwrap();
        fixture.joiner.next_words_limit = limit;
        fixture.lm.clear_prefix_cache();
        let joined = fixture.join(&[new.clone(), known.clone()]).unwrap();
        assert_eq!(joined[1], expected);
    }
}

#[test]
fn a_trim_keeps_the_limits() {
    let mut joiner = LmJoiner::new().with_low_memory(true);
    joiner.trim();
    assert_eq!(joiner.limit, LOW_MEMORY_MEMO_LIMIT);
    assert_eq!(joiner.next_words_limit, NEXT_WORDS_LIMIT);
}

#[test]
fn words_of_a_new_pack_are_joined() {
    let mut fixture = Fixture::preferring("我鳴天");
    let typed = "ㄨㄛㄇㄧㄥㄊㄧㄢ";
    let is_joined = |joins: &[Join]| joins.contains(&join_made_of(&["我", "鳴天"], 0));
    assert!(!is_joined(&fixture.join_one("ㄨㄛ ㄇㄧㄥ ㄊㄧㄢ")));
    assert!(!is_joined(&fixture.dag_join(typed, None)));
    let words = pack("鳴天", "ㄇㄧㄥˊ ㄊㄧㄢˉ");
    fixture.lexicon.use_packs(&words, &fixture.personal);
    assert!(is_joined(&fixture.join_one("ㄨㄛ ㄇㄧㄥ ㄊㄧㄢ")));
    assert!(is_joined(&fixture.dag_join(typed, None)));
}

#[test]
fn an_error_of_the_lm_is_returned() {
    let mut fixture = Fixture::new();
    fixture.lm.fails = true;
    assert!(fixture.join(&[job("ㄨㄛ ㄇㄧㄥ ㄊㄧㄢ")]).is_err());
}

// ---------------------------------------------------------------- the phonetic DAG

#[test]
fn whole_syllables_are_split_in_every_way() {
    let mut fixture = Fixture::preferring("我們明天");
    let joins = fixture.dag_join("ㄨㄛㄇㄣㄇㄧㄥㄊㄧㄢ", None);
    assert_eq!(joins[0], join_made_of(&["我們", "明天"], 0));
    assert!(texts(&joins).contains(&"我們鳴添"));
    assert!(joins.iter().all(|(_, pieces, _)| pieces.len() > 1));
}

#[test]
fn keys_that_no_words_spell_whole_have_no_joins() {
    let mut fixture = Fixture::new();
    for typed in ["", "ㄇ", "ㄨㄛㄇ", "ㄨㄛˇㄇㄧㄥˊ", "ㄆㄛ", "ㄨㄛ"] {
        assert!(fixture.dag_join(typed, None).is_empty(), "{typed}");
    }
}

#[test]
fn the_ngram_has_a_say_in_the_joins() {
    let mut fixture = Fixture::new();
    fixture.tuning.ngram_weight_no_ctx = 100.0;
    let (lexicon, tuning) = (&fixture.lexicon, &fixture.tuning);
    let mut likely_ming = fusion(lexicon, tuning, "我明");
    let mut likely_crying = fusion(lexicon, tuning, "我鳴");
    let first = fixture.dag_join("ㄨㄛㄇㄧㄥ", Some(&mut likely_ming));
    assert_eq!(first[0].0, "我明");
    fixture.joiner.forget();
    let first = fixture.dag_join("ㄨㄛㄇㄧㄥ", Some(&mut likely_crying));
    assert_eq!(first[0].0, "我鳴");
}

// ---------------------------------------------------------------- mapped DAG parity

fn assert_dag_index_parity(lexicon: &Lexicon, personal: &PersonalModel, expect_mapped: bool) {
    let built = WholeSyllableIndex::new(lexicon, personal);
    let owned = WholeSyllableIndex::new_owned(lexicon, personal);
    assert_eq!(built.is_mapped(), expect_mapped);
    assert_eq!(built.longest(), owned.longest(), "longest mismatch");
    let built_keys = built.all_keys();
    let owned_keys = owned.all_keys();
    assert_eq!(built_keys, owned_keys, "key set mismatch");
    for key in &owned_keys {
        assert!(built.contains(key), "missing key {key}");
        let got: Vec<&str> = built.words(key).collect();
        let expected: Vec<&str> = owned.words(key).collect();
        assert_eq!(got, expected, "words mismatch for key {key}");
    }
}

#[test]
fn mapped_dag_matches_owned_with_personal_phrases_and_packs() {
    use crate::lexicon::zylx;
    use crate::lexicon::{load_lexicon, Lexicon};
    use crate::personal::PackWords;
    use std::fs;

    let dir = std::env::temp_dir().join(format!("zhiyin_dag_parity_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("mcbopomofo")).unwrap();
    // Includes:
    // - exact score ties (earlier/later in file order)
    // - occ == 0 multi-char words promoted by personal unigram
    // - non-Traditional word activated by a pack
    // - polyphones with shared toneless keys
    // - standalone & joinable single characters
    fs::write(
        dir.join("mcbopomofo/BPMFMappings.txt"),
        "\
擬好 ㄋㄧˇ ㄏㄠˇ
你好 ㄋㄧˇ ㄏㄠˇ
尼好 ㄋㄧˊ ㄏㄠˇ
您好 ㄋㄧㄣˊ ㄏㄠˇ
銀行 ㄧㄣˊ ㄏㄤˊ
行人 ㄒㄧㄥˊ ㄖㄣˊ
国会 ㄍㄨㄛˊ ㄏㄨㄟˋ
那個 ㄋㄚˋ ㄍㄜ˙
",
    )
    .unwrap();
    fs::write(
        dir.join("mcbopomofo/BPMFBase.txt"),
        "\
你 ㄋㄧˇ su3 x big5
好 ㄏㄠˇ cl3 x big5
好 ㄏㄠˋ cl4 x big5
行 ㄏㄤˊ c;6 x big5
行 ㄒㄧㄥˊ vu/6 x big5
人 ㄖㄣˊ bp6 x big5
的 ㄉㄜ˙ 2k7 x big5
",
    )
    .unwrap();
    fs::write(
        dir.join("mcbopomofo/phrase.occ"),
        "\
你好 100
尼好 100
您好 100
銀行 40
行人 60
国会 10
那個 30
你 50
好 70
行 20
人 90
的 100
",
    )
    .unwrap();

    let data = load_lexicon(&dir, None, None).unwrap();
    let zylx_path = dir.join("lexicon.zylx");
    fs::write(&zylx_path, zylx::encode(&data).unwrap()).unwrap();
    let mut lexicon = Lexicon::from_mmap(&zylx_path).unwrap();
    let mut personal = PersonalModel::in_memory();

    // 1. Clean base: Mapped with 0 overrides.
    assert_dag_index_parity(&lexicon, &personal, true);
    assert_eq!(WholeSyllableIndex::new(&lexicon, &personal).override_count(), 0);

    // 2. Personal counts:
    //    - 擬好 (occ=0, earlier than 你好) + uni=1 => score=100, exact tie with 你好 & 尼好!
    //    - 銀行 (occ=40) + uni=1 => score=140
    //    - 你好 (occ=100) + uni=0
    personal.own.uni.insert("擬好".to_string(), 1);
    personal.own.uni.insert("銀行".to_string(), 1);
    personal.own.uni.insert("行人好".to_string(), 3); // learned phrase (3 chars)
    personal.own.uni.insert("行人好你好".to_string(), 2); // learned phrase (5 chars > MAX_PIECE)
    personal.re_sum();
    lexicon.index_learned_phrases(&personal);
    assert_dag_index_parity(&lexicon, &personal, true);

    // Also test a learned phrase with uni == 0 (still included by WholeSyllableIndex).
    lexicon.add_phrase("好行人", None);
    assert_dag_index_parity(&lexicon, &personal, true);

    // Also test tie where later word ties earlier word: 尼好 boosted to 200, 你好 boosted to 200.
    personal.own.uni.insert("尼好".to_string(), 1);
    personal.own.uni.insert("你好".to_string(), 1);
    personal.re_sum();
    assert_dag_index_parity(&lexicon, &personal, true);

    // 3. Packs:
    //    - pack-only short word ("港墘")
    //    - pack-only long word > MAX_PIECE ("超級無敵好", raises longest!)
    //    - non-Traditional base word ("国会") activated by pack
    //    - existing base word ("你好") with new reading and higher occ
    //    - pack-only word with occ=0 (excluded unless uni > 0)
    let mut pack_words = PackWords::default();
    let add = |pw: &mut PackWords, w: &str, r: &str, occ: i64| {
        pw.readings
            .entry(w.to_string())
            .or_default()
            .push(r.split(' ').map(str::to_string).collect());
        pw.occ.insert(w.to_string(), occ);
    };
    add(&mut pack_words, "港墘", "ㄍㄤˇ ㄑㄧㄢˊ", 5);
    add(
        &mut pack_words,
        "超級無敵好",
        "ㄔㄠˉ ㄐㄧˊ ㄨˊ ㄉㄧˊ ㄏㄠˇ",
        10,
    );
    add(&mut pack_words, "国会", "ㄍㄨㄛˊ ㄏㄨㄟˋ", 3);
    add(&mut pack_words, "你好", "ㄋㄧㄣˊ ㄏㄠˇ", 500);
    add(&mut pack_words, "零次詞", "ㄌㄧㄥˊ ㄘˋ ㄘˊ", 0);
    lexicon.use_packs(&pack_words, &personal);
    assert_dag_index_parity(&lexicon, &personal, true);

    // 4. Packs turned off again + forgotten phrases dropped.
    lexicon.use_packs(&PackWords::default(), &personal);
    personal.own.uni.remove("行人好");
    personal.re_sum();
    lexicon.drop_forgotten_phrases(&personal);
    assert_dag_index_parity(&lexicon, &personal, true);

    // 5. Custom lm_char_share / lm_reading_share falls back cleanly to Owned.
    let mut custom_tuning = Tuning::default();
    custom_tuning.lm_char_share = 0.01;
    let custom_lex = Lexicon::from_mmap(&zylx_path)
        .unwrap()
        .with_tuning(&custom_tuning);
    assert_dag_index_parity(&custom_lex, &personal, false);

    // 6. ZYLX v1 backward compatibility: falls back cleanly to Owned.
    let v1_path = dir.join("lexicon_v1.zylx");
    fs::write(&v1_path, zylx::encode_v1(&data).unwrap()).unwrap();
    let v1_lex = Lexicon::from_mmap(&v1_path).unwrap();
    assert_dag_index_parity(&v1_lex, &personal, false);

    let _ = fs::remove_dir_all(&dir);
}
