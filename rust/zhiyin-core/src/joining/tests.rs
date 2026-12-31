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
