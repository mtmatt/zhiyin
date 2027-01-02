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

// ---------------------------------------------------------------- BPE merge healing

/// Mock LM where BPE merges `鳴` + `天` -> single token `鳴天` (and optionally
/// `我` + `鳴天` -> `我鳴天`), so the unmerged pair `[鳴, 天]` has near-zero
/// probability `-25.0`, mimicking real BPE models on words absent from the lexicon.
struct MergingLm {
    chain_three: bool,
    pending_space: bool,
    tail_heal_prefix: Option<char>,
    last_lp: Vec<f32>,
    evaluated: HashSet<Vec<u32>>,
}

impl MergingLm {
    const TOK_WO: u32 = 1;
    const TOK_MING_RARE: u32 = 2; // 鳴
    const TOK_MING_COMMON: u32 = 3; // 明
    const TOK_TIAN: u32 = 4; // 天
    const TOK_TIAN_RARE: u32 = 5; // 添
    const TOK_MINGTIAN_RARE: u32 = 6; // merged 鳴天
    const TOK_WOMINGTIAN_RARE: u32 = 7; // 2-step merged 我鳴天
    const TOK_OTHER: u32 = 8;

    fn new(chain_three: bool, pending_space: bool) -> Self {
        let mut lm = Self {
            chain_three,
            pending_space,
            tail_heal_prefix: None,
            last_lp: vec![-12.0; 16],
            evaluated: HashSet::new(),
        };
        lm.last_lp[Self::TOK_WO as usize] = -1.0;
        lm.last_lp[Self::TOK_MING_RARE as usize] = -3.0;
        lm.last_lp[Self::TOK_MING_COMMON as usize] = -2.0;
        if chain_three {
            lm.last_lp[Self::TOK_WOMINGTIAN_RARE as usize] = -0.5;
        }
        lm
    }

    fn encode_str(&self, text: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = text
            .chars()
            .map(|c| match c {
                '我' => Self::TOK_WO,
                '鳴' => Self::TOK_MING_RARE,
                '明' => Self::TOK_MING_COMMON,
                '天' => Self::TOK_TIAN,
                '添' => Self::TOK_TIAN_RARE,
                _ => Self::TOK_OTHER,
            })
            .collect();
        // Apply BPE merges: first (鳴, 天) -> 鳴天, then optionally (我, 鳴天) -> 我鳴天.
        let mut i = 0;
        while i + 1 < ids.len() {
            if ids[i] == Self::TOK_MING_RARE && ids[i + 1] == Self::TOK_TIAN {
                ids.splice(i..=i + 1, [Self::TOK_MINGTIAN_RARE]);
            } else {
                i += 1;
            }
        }
        if self.chain_three {
            let mut i = 0;
            while i + 1 < ids.len() {
                if ids[i] == Self::TOK_WO && ids[i + 1] == Self::TOK_MINGTIAN_RARE {
                    ids.splice(i..=i + 1, [Self::TOK_WOMINGTIAN_RARE]);
                } else {
                    i += 1;
                }
            }
        }
        ids
    }

    fn lp_for(&self, prefix: &[u32], tok: u32) -> f32 {
        if prefix.is_empty() {
            return self.last_lp.get(tok as usize).copied().unwrap_or(-12.0);
        }
        match (prefix, tok) {
            // After 我: 鳴 is possible (-3.0), 明 is common (-2.0), merged 鳴天 is very likely (-0.5).
            ([Self::TOK_WO], Self::TOK_MING_RARE) => -3.0,
            ([Self::TOK_WO], Self::TOK_MING_COMMON) => -2.0,
            ([Self::TOK_WO], Self::TOK_MINGTIAN_RARE) => -0.5,
            // After 我明: 天 is -3.0 (so 我明天 total = -1 - 2 - 3 = -6.0).
            ([Self::TOK_WO, Self::TOK_MING_COMMON], Self::TOK_TIAN) => -3.0,
            // After 我鳴: unmerged 天 is virtually impossible (-25.0) because BPE always merges 鳴+天!
            ([Self::TOK_WO, Self::TOK_MING_RARE], Self::TOK_TIAN) => -25.0,
            // Unmerged 添 is moderately unlikely (-6.0), beating unmerged 天 (-25.0) if unhealed!
            ([Self::TOK_WO, Self::TOK_MING_RARE], Self::TOK_TIAN_RARE) => -6.0,
            _ => -12.0,
        }
    }
}

impl ContextLm for MergingLm {
    fn commit_token_id(&self) -> Option<u32> {
        None
    }
    fn set_tail_healing(&mut self, _enabled: bool) {}
    fn tail_heal_active(&mut self) -> bool {
        self.tail_heal_prefix.is_some()
    }
    fn healed_cand(&mut self, phrase: &str) -> (bool, Vec<u32>) {
        let healed = self
            .tail_heal_prefix
            .is_some_and(|ch| phrase.starts_with(ch));
        (healed, self.encode_cand(phrase))
    }
    fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_str(text)
    }
    fn encode_cand(&self, phrase: &str) -> Vec<u32> {
        self.encode_str(phrase)
    }
    fn reset_text(&mut self, _text: &str) -> Result<(), String> {
        self.evaluated.clear();
        Ok(())
    }
    fn feed_text(&mut self, _text: &str) -> Result<(), String> {
        Ok(())
    }
    fn clear_prefix_cache(&mut self) {
        self.evaluated.clear();
    }
    fn trim(&mut self, _level: zhiyin_lm::backend::TrimLevel) {}
    fn first_token(&mut self, _phrases: &[&str]) -> Result<(Vec<f64>, Vec<usize>), String> {
        unimplemented!()
    }
    fn partial_score(&mut self, _phrase: &str, _commit_weight: f64) -> Option<(f64, bool)> {
        unimplemented!()
    }
    fn score_tree(&mut self, phrases: &[&str], _commit_weight: f64) -> Result<Vec<f64>, String> {
        let prefixes: Vec<Vec<u32>> = phrases
            .iter()
            .map(|p| self.encode_cand(p))
            .filter(|t| t.len() > 1)
            .map(|t| t[..t.len() - 1].to_vec())
            .collect();
        self.eval_prefixes(&prefixes, EvalBase::Current)?;
        self.score_cached(phrases)
    }
    fn score_cached(&mut self, phrases: &[&str]) -> Result<Vec<f64>, String> {
        let sz = self.space_logz();
        phrases
            .iter()
            .map(|p| {
                let ids = self.encode_cand(p);
                let mut total = f64::from(self.lp_for(&[], ids[0])) - sz;
                for i in 1..ids.len() {
                    total += f64::from(self.lp_for(&ids[..i], ids[i]));
                }
                Ok(total)
            })
            .collect()
    }
    fn eval_prefixes(&mut self, prefixes: &[Vec<u32>], _base: EvalBase) -> Result<usize, String> {
        for p in prefixes {
            for d in 1..=p.len() {
                self.evaluated.insert(p[..d].to_vec());
            }
        }
        Ok(prefixes.len())
    }
    fn precompute_tokens(&mut self, _tokens: &[u32]) -> Result<usize, String> {
        Ok(0)
    }
    fn pending_space(&self) -> bool {
        self.pending_space
    }
    fn space_logz(&self) -> f64 {
        if self.pending_space {
            -2.5
        } else {
            0.0
        }
    }
    fn last_lp(&self) -> Option<&[f32]> {
        Some(&self.last_lp)
    }
    fn prev_last_lp(&self) -> Option<&[f32]> {
        None
    }
    fn prefix_lp_at(&self, prefix: &[u32], token_id: u32, _base: EvalBase) -> Option<f32> {
        self.evaluated
            .contains(prefix)
            .then(|| self.lp_for(prefix, token_id))
    }
    fn has_prefix(&self, prefix: &[u32], _base: EvalBase) -> bool {
        self.evaluated.contains(prefix)
    }
    fn merged_token(&self, left: u32, right: u32) -> Option<u32> {
        if left == Self::TOK_MING_RARE && right == Self::TOK_TIAN {
            Some(Self::TOK_MINGTIAN_RARE)
        } else if self.chain_three && left == Self::TOK_WO && right == Self::TOK_MINGTIAN_RARE {
            Some(Self::TOK_WOMINGTIAN_RARE)
        } else {
            None
        }
    }
}

#[test]
fn bpe_cross_word_merge_is_healed_in_join_and_dag() {
    let lexicon = small_lexicon();
    let personal = PersonalModel::in_memory();
    let tuning = Tuning::default();

    for (chain_three, pending_space) in [(false, false), (true, false), (true, true)] {
        let mut lm = MergingLm::new(chain_three, pending_space);
        let mut joiner = LmJoiner::new();
        let mut sources = JoinSources {
            lexicon: &lexicon,
            personal: &personal,
            tuning: &tuning,
            lm: &mut lm,
        };

        // Even with tight keep=1 (so only top 2 estimates survive to exact scoring),
        // BPE merge healing scores 我鳴 + 天 via cached ancestor 我 -> 鳴天 (-0.5),
        // rescuing 我鳴天 over 我鳴添 (-6.0) and 我明天 (-6.0).
        let tight = JoinJob {
            groups: groups("ㄨㄛˇ ㄇㄧㄥˊ ㄊㄧㄢˉ"),
            beam: 2,
            keep: 1,
            whole: false,
        };
        let joined = joiner.join(&mut sources, &[tight]).unwrap().remove(0);
        assert_eq!(
            joined[0].0, "我鳴天",
            "chain_three={chain_three}, pending_space={pending_space}"
        );

        let dag = joiner
            .dag_join(&mut sources, "ㄨㄛㄇㄧㄥㄊㄧㄢ", 2, 1, None)
            .unwrap();
        assert_eq!(
            dag[0].0, "我鳴天",
            "dag chain_three={chain_three}, pending_space={pending_space}"
        );
    }
}

#[test]
fn tail_healed_prefix_does_not_double_count_merge_delta() {
    // Context tail merged with `鳴` in `EvalBase::Prev`, so `last_lp[鳴]` in
    // `EvalBase::Current` is `-20.0` (unmerged) while `score_cached("鳴")` is
    // `-1.0`. Subtracting `last_lp[鳴]` would falsely add `+12.0` to `鳴天`.
    let mut lm = MergingLm::new(false, false);
    lm.tail_heal_prefix = Some('鳴');
    lm.last_lp[MergingLm::TOK_MING_RARE as usize] = -20.0;
    lm.last_lp[MergingLm::TOK_MINGTIAN_RARE as usize] = -8.0;
    lm.eval_prefixes(&[vec![MergingLm::TOK_MING_RARE]], EvalBase::Current)
        .unwrap();

    // Because `鳴` merged with the context tail, `merge_steps` must be empty so
    // `NextToken::logp` does NOT compute `-8.0 - (-20.0) = +12.0`.
    let next = NextToken::after(&mut lm, "鳴");
    assert!(next.merge_steps.is_empty());
    assert!(
        next.logp(&lm, MergingLm::TOK_TIAN, TokenCount::One)
            .unwrap()
            <= 0.0
    );

    // A non-context-merged prefix (`我鳴`) still gets cross-word merge healing
    // for single-token words, while multi-token words skip it.
    lm.eval_prefixes(
        &[vec![MergingLm::TOK_WO, MergingLm::TOK_MING_RARE]],
        EvalBase::Current,
    )
    .unwrap();
    let next_unmerged = NextToken::after(&mut lm, "我鳴");
    assert!(!next_unmerged.merge_steps.is_empty());
    let delta = next_unmerged
        .logp(&lm, MergingLm::TOK_TIAN, TokenCount::One)
        .unwrap();
    assert!((delta - (-0.5 - (-3.0))).abs() < 1e-6);
    assert_eq!(
        next_unmerged
            .logp(&lm, MergingLm::TOK_TIAN, TokenCount::Several)
            .unwrap(),
        -25.0
    );
}

#[test]
fn dag_join_butlast_extends_whole_prefix_with_single_and_multi_char_tails() {
    let mut data = crate::test_support::small::small_data();
    // `健` is intentionally absent as a single-character word, while `見` reads `ㄐㄧㄢˋ`:
    // so `ㄨㄛㄐㄧㄢ` covers `我見`, and `我健美` can ONLY be produced by walking backward
    // across `ㄐㄧㄢ` to form the 2-char tail `["ㄐㄧㄢ", "ㄇ"]` after `我`.
    data.readings.insert(
        "健美",
        vec![vec!["ㄐㄧㄢˋ".to_string(), "ㄇㄟˇ".to_string()]],
    );
    data.occ.insert("健美", 500.0);
    let lexicon = Lexicon::from_data(&data).unwrap();
    let personal = PersonalModel::in_memory();
    let tuning = Tuning::default();
    let mut lm = FakeLm::new("");
    lm.prefer("我見們");
    lm.prefer("我健美");
    let mut joiner = LmJoiner::new();
    let mut sources = JoinSources {
        lexicon: &lexicon,
        personal: &personal,
        tuning: &tuning,
        lm: &mut lm,
    };

    let joined = joiner
        .dag_join_butlast(&mut sources, "ㄨㄛㄐㄧㄢㄇ", 4, 4, None)
        .unwrap();
    assert!(
        joined
            .iter()
            .any(|(text, pieces, _)| text == "我見們" && pieces == &["我", "見", "們"]),
        "expected single-char tail join 我見們 in {joined:?}"
    );
    assert!(
        joined
            .iter()
            .any(|(text, pieces, _)| text == "我健美" && pieces == &["我", "健美"]),
        "expected multi-char tail join 我健美 in {joined:?}"
    );
    assert!(
        joiner
            .dag_join_butlast(&mut sources, "ㄨㄛㄐㄧㄢˋ", 4, 4, None)
            .unwrap()
            .is_empty(),
        "trailing tone mark must short-circuit"
    );
}

#[test]
fn join_by_frequency_skips_non_joinable_archaic_single_char_readings() {
    let personal = PersonalModel::in_memory();

    // 1. Empty-joinable fallback: in `small_data()`, `會` has count 600 with
    //    secondary reading `ㄎㄨㄞˋ` (not `joinable`, since its word usage is
    //    `不會` = `ㄏㄨㄟˋ`). With no joinable `ㄎㄨㄞˋ` char, fallback still
    //    offers `會面`.
    let base_lexicon = small_lexicon();
    let fallback = join_by_frequency(
        &base_lexicon,
        &personal,
        &["ㄎㄨㄞˋ".to_string(), "ㄇㄧㄢˋ".to_string()],
        1,
        4,
    );
    assert_eq!(fallback[0].0, "會面", "fallback got {fallback:?}");

    // 2. Joinable q=0 preferred over archaic q=0 (`快` beats non-joinable `會`).
    let mut data = crate::test_support::small::small_data();
    data.readings
        .insert("快", vec![vec!["ㄎㄨㄞˋ".to_string()]]);
    data.occ.insert("快", 10.0);
    data.readings.insert(
        "快點",
        vec![vec!["ㄎㄨㄞˋ".to_string(), "ㄉㄧㄢˇ".to_string()]],
    );
    data.occ.insert("快點", 10.0);
    let lexicon = Lexicon::from_data(&data).unwrap();

    let joined = join_by_frequency(
        &lexicon,
        &personal,
        &["ㄎㄨㄞˋ".to_string(), "ㄇㄧㄢˋ".to_string()],
        1,
        4,
    );
    assert_eq!(joined[0].0, "快面", "got {joined:?}");

    // 3. Preserving q=1 subsequence matches when fewer than `beam` joinable q=0
    //    chars exist: `ㄖˋ` matches `日` at q=0 and `認` (`ㄖㄣˋ`) at q=1.
    let mut q1_data = data;
    q1_data.readings.insert("日", vec![vec!["ㄖˋ".to_string()]]);
    q1_data.occ.insert("日", 20.0);
    q1_data
        .readings
        .insert("日本", vec![vec!["ㄖˋ".to_string(), "ㄅㄣˇ".to_string()]]);
    q1_data.occ.insert("日本", 20.0);
    q1_data
        .readings
        .insert("認", vec![vec!["ㄖㄣˋ".to_string()]]);
    q1_data.occ.insert("認", 50.0);
    let q1_lexicon = Lexicon::from_data(&q1_data).unwrap();
    let with_q1 = join_by_frequency(
        &q1_lexicon,
        &personal,
        &["ㄖˋ".to_string(), "ㄇㄧㄢˋ".to_string()],
        4,
        6,
    );
    assert!(
        with_q1.iter().any(|(text, _, q)| text == "日面" && *q == 0),
        "expected joinable q=0 日面 in {with_q1:?}"
    );
    assert!(
        with_q1.iter().any(|(text, _, q)| text == "認面" && *q == 1),
        "expected q=1 subsequence 認面 to fill remaining beam in {with_q1:?}"
    );
}
