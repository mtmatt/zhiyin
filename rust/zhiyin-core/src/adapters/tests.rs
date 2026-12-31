use super::*;
use crate::test_support::small::{fusion, groups, pack, small_lexicon};

fn learned(words: &[(&str, i64)]) -> PersonalModel {
    let mut personal = PersonalModel::in_memory();
    for (word, count) in words {
        personal.own.uni.insert(word.to_string(), *count);
    }
    personal.re_sum();
    personal
}

#[test]
fn the_typing_model_reads_the_lexicon() {
    let mut lexicon = small_lexicon();
    lexicon.index_learned_phrases(&learned(&[("我會", 3)]));
    let typing: &dyn TypingLexicon = &lexicon;
    assert_eq!(typing.readings_of_word("明天"), [groups("ㄇㄧㄥˊ ㄊㄧㄢˉ")]);
    // A phrase learned, though the lexicon knows how it is read.
    assert!(lexicon.is_phrase("我會"));
    assert!(typing.readings_of_word("我會").is_empty());

    let characters = typing.single_char_readings();
    let of_hui = characters.iter().find(|(ch, _)| *ch == '會').unwrap();
    assert_eq!(of_hui.1, ["ㄏㄨㄟˋ", "ㄎㄨㄞˋ"]);
    assert_eq!(characters.len(), 18);
    let total = typing.reading_use_total('會');
    let uses = ["ㄏㄨㄟˋ", "ㄎㄨㄞˋ"].map(|syl| typing.reading_use_for('會', syl));
    assert!(total > 0.0 && uses[0] > uses[1]);
    assert_eq!(uses.iter().sum::<f64>(), total);
    assert_eq!(typing.cut("我們明天"), ["我們", "明天"]);
}

#[test]
fn the_session_and_the_ranker_read_the_lexicon() {
    let mut lexicon = small_lexicon();
    let session: &mut dyn SessionLexicon = &mut lexicon;
    assert_eq!(session.occ("明天"), 500.0);
    assert_eq!(session.word_readings("明天").unwrap().len(), 1);
    assert!(session.word_readings("明明").is_none());
    let version = Lexicon::matches_version(&small_lexicon());
    session.add_phrase("我會", &["我".to_string(), "會".to_string()]);
    assert!(session.is_phrase("我會"));
    session.remove_phrase("我會");
    assert!(!session.is_phrase("我會"));
    session.counts_changed(&["明天".to_string()]);
    assert!(lexicon.matches_version() > version);

    let ranker: &dyn V03Lexicon = &lexicon;
    assert!(ranker.is_syllable("ㄇㄧㄥ") && !ranker.is_syllable("ㄇ"));
    assert!(ranker.readings("明明").is_none());
}

#[test]
fn a_new_packs_syllables_are_seen() {
    let mut lexicon = small_lexicon();
    assert!(std::ptr::eq(
        lexicon.english_syllables(),
        lexicon.english_syllables()
    ));
    let words = pack("天破", "ㄊㄧㄢˉ ㄆㄛˋ");
    lexicon.use_packs(&words, &PersonalModel::in_memory());
    // To be made again.
    assert!(lexicon.english_syllables.get().is_none());
}

#[test]
fn personal_counts_order_the_matches() {
    let lexicon = small_lexicon();
    let personal = learned(&[("鳴", 50)]);
    let counted = CountedLexicon {
        lexicon: &lexicon,
        personal: &personal,
    };
    let mut matches = Vec::new();
    counted.visit_matches(&groups("ㄇㄧㄥ"), &mut |word, quality| {
        matches.push((word.to_string(), quality));
        ControlFlow::Break(())
    });
    assert_eq!(matches, [("鳴".to_string(), 0)]);
    let joins = counted.join_by_frequency(&groups("ㄨㄛ ㄇㄧㄥ"));
    assert_eq!(joins[0], ("我鳴".to_string(), 0));
    assert!(counted.contains("明天") && !counted.contains("天明"));
    assert_eq!(counted.char_readings('會'), ["ㄏㄨㄟˋ", "ㄎㄨㄞˋ"]);
    assert!(std::ptr::eq(
        counted.reorder_tables(),
        counted.reorder_tables()
    ));
}

#[test]
fn the_ngram_is_read_through_a_shared_reference() {
    let (lexicon, tuning) = (small_lexicon(), Tuning::default());
    let mut fusion = fusion(&lexicon, &tuning, "鳴添");
    fusion.set_context("我們");
    let view = FusionView::new(&mut fusion, &lexicon, &tuning);
    assert!(view.has_left());
    assert_eq!(view.ngram_weight(), tuning.ngram_weight);
    assert!(view.logp("鳴添") > view.logp("明天"));
    assert_eq!(view.lattice_nbest("ㄇㄧㄥㄊㄧㄢ", 1), ["鳴添"]);
    assert!(view.aligns("明天", "ㄇㄊ") && !view.aligns("明天", "ㄅㄊ"));
    assert!(view.prior_logp("會", "ㄏㄨㄟ") > view.prior_logp("會", "ㄎㄨㄞ"));
}

#[test]
fn the_users_own_terms_come_before_those_learned() {
    let mut personal = PersonalModel::in_memory();
    for term in ["GPU", "GPU", "Mlx", "Mlx"] {
        TermMemory::learn_english(&mut personal, term);
    }
    let english = HashMap::from([("mlx".to_string(), "MLX".to_string())]);
    let terms = EngineTerms {
        english: &english,
        personal: &personal,
    };
    assert_eq!(terms.form("mlx").as_deref(), Some("MLX"));
    assert_eq!(terms.form("gpu").as_deref(), Some("GPU"));
    assert_eq!(terms.form("cpu"), None);
    assert!(terms.contains("gpu") && terms.contains("mlx") && !terms.contains("cpu"));
    assert!(terms.has_prefix("gp") && terms.has_prefix("ml") && !terms.has_prefix("c"));
    assert_eq!(UserTerms::form(&personal, "mlx").as_deref(), Some("Mlx"));
}
