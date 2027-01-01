use super::*;
use crate::personal::{guess_readings, parse_reading};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

/// A folder of its own for one test, deleted with it.
struct TempFolder(PathBuf);

impl TempFolder {
    fn new() -> Self {
        static MADE: AtomicU64 = AtomicU64::new(0);
        let number = MADE.fetch_add(1, Ordering::Relaxed);
        let name = format!("zhiyin_lexicon_{}_{number}", std::process::id());
        let folder = std::env::temp_dir().join(name);
        fs::create_dir_all(&folder).unwrap();
        Self(folder)
    }

    fn write(&self, name: &str, text: &str) {
        let path = self.0.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }
}

impl Drop for TempFolder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const MAPPINGS: &str = "\
你好 ㄋㄧˇ ㄏㄠˇ
您好 ㄋㄧㄣˊ ㄏㄠˇ
銀行 ㄧㄣˊ ㄏㄤˊ
行人 ㄒㄧㄥˊ ㄖㄣˊ
国会 ㄍㄨㄛˊ ㄏㄨㄟˋ
那個 ㄋㄚˇ ㄍㄜ˙
那個 ㄋㄚˋ ㄍㄜ˙
那個 ㄋㄟˋ ㄍㄜ˙
記得那時 ㄐㄧˋ ㄉㄜˊ ㄋㄚˇ ㄕˊ
那怕 ㄋㄚˇ ㄆㄚˋ
壞行 ㄏㄨㄞˋ
A行 ㄟ ㄒㄧㄥˊ
";
const BASE: &str = "\
你 ㄋㄧˇ su3 x big5
好 ㄏㄠˇ cl3 x big5
好 ㄏㄠˋ cl4 x big5
行 ㄏㄤˊ c;6 x big5
行 ㄒㄧㄥˊ vu/6 x big5
銀 ㄧㄣˊ up6 x big5
人 ㄖㄣˊ bp6 x big5
那 ㄋㄚˇ s83 x big5
那 ㄋㄚˋ s84 x big5
会 ㄏㄨㄟˋ cjo4 x big5
";
const COUNTS: &str = "\
你好 100
您好 100
銀行 40
行人 60
国会 10
那個 30
你 50
好 70
行 20
人 90
那 10
〇 5
壞行 many
";

fn write_base(folder: &TempFolder) {
    folder.write("mcbopomofo/BPMFMappings.txt", MAPPINGS);
    folder.write("mcbopomofo/BPMFBase.txt", BASE);
    folder.write("mcbopomofo/phrase.occ", COUNTS);
}

fn data() -> LexiconData {
    let folder = TempFolder::new();
    write_base(&folder);
    load_lexicon(&folder.0, None, None).unwrap()
}

fn lexicon() -> Lexicon {
    Lexicon::from_data(&data()).unwrap()
}

fn personal(counts: &[(&str, i64)]) -> PersonalModel {
    let mut personal = PersonalModel::in_memory();
    for &(word, count) in counts {
        personal.own.uni.insert(word.to_string(), count);
    }
    personal.re_sum();
    personal
}

fn owned_reading(spaced: &str) -> Vec<String> {
    spaced.split(' ').map(str::to_string).collect()
}

fn pack(words: &[(&str, &str, i64)]) -> PackWords {
    let mut pack = PackWords::default();
    for &(word, reading, count) in words {
        let readings = pack.readings.entry(word.to_string()).or_default();
        readings.push(owned_reading(reading));
        pack.occ.insert(word.to_string(), count);
    }
    pack
}

fn matched<'a>(lexicon: &'a Lexicon, personal: &PersonalModel, groups: &[&str]) -> Vec<&'a str> {
    let matches = lexicon.match_groups(personal, groups);
    matches.iter().map(|found| found.word).collect()
}

fn spaced(readings: &[Reading]) -> Vec<String> {
    readings.iter().map(|reading| reading.join(" ")).collect()
}

// ---------------------------------------------------------------- the text files

#[test]
fn unusable_lines_are_skipped() {
    let data = data();
    assert!(data.readings.get("壞行").is_none()); // one syllable for two characters
    assert!(data.readings.get("A行").is_none());
    assert!(data.occ.get("壞行").is_none());
    assert_eq!(data.readings.get("好").unwrap().len(), 2);
}

#[test]
fn third_tone_na_is_dropped_or_made_fourth() {
    let lexicon = lexicon();
    let readings = |word| spaced(&lexicon.readings_of(word));
    assert_eq!(readings("那個"), ["ㄋㄚˋ ㄍㄜ˙", "ㄋㄟˋ ㄍㄜ˙"]);
    assert_eq!(readings("記得那時"), ["ㄐㄧˋ ㄉㄜˊ ㄋㄚˋ ㄕˊ"]);
    assert_eq!(readings("那怕"), ["ㄋㄚˇ ㄆㄚˋ"]);
    assert_eq!(readings("那"), ["ㄋㄚˇ", "ㄋㄚˋ"]);
}

#[test]
fn modern_and_domain_words_are_merged() {
    let folder = TempFolder::new();
    folder.write("mcbopomofo/BPMFMappings.txt", "你好 ㄋㄧˇ ㄏㄠˇ\n");
    folder.write("mcbopomofo/BPMFBase.txt", "好 ㄏㄠˇ cl3\n");
    folder.write("mcbopomofo/phrase.occ", "你好 100\n好 300\n");
    folder.write(
        "corpora/ptt/lexicon.txt",
        "你好 ㄋㄧˊ ㄏㄠˇ\n好人 ㄏㄠˇ ㄖㄣˊ\n",
    );
    folder.write("corpora/ptt/counts.occ", "你好 6\n好人 2\n");
    folder.write("corpora/domain/lexicon.txt", "人好 ㄖㄣˊ ㄏㄠˇ\n");
    folder.write("corpora/domain/counts.occ", "人好 7\n好人 9\n");

    let merged = load_lexicon(&folder.0, Some(1.0), Some(2.0)).unwrap();
    // Modern counts are scaled to the base's total: 400 / 8.
    let expected = [
        ("你好", 400.0),
        ("好", 300.0),
        ("好人", 100.0),
        ("人好", 14.0),
    ];
    let counts: Vec<(&str, f64)> = merged.occ.iter().map(|(w, &count)| (w, count)).collect();
    assert_eq!(counts, expected);
    assert_eq!(
        merged.readings.get("你好").unwrap(),
        &[owned_reading("ㄋㄧˇ ㄏㄠˇ")]
    );

    // Turning the modern words off turns the domain's off too, unless weighted.
    let base_only = load_lexicon(&folder.0, Some(0.0), None).unwrap();
    assert_eq!(base_only.occ.len(), 2);
    let with_domain = load_lexicon(&folder.0, Some(0.0), Some(1.0)).unwrap();
    assert!(with_domain.occ.contains("人好") && !with_domain.readings.contains("好人"));
}

// ---------------------------------------------------------------- the file

#[test]
fn a_mapped_file_answers_like_the_text_files() {
    let data = data();
    let folder = TempFolder::new();
    let path = folder.0.join("lexicon.zylex");
    fs::write(&path, zylx::encode(&data).unwrap()).unwrap();
    let lexicon = Lexicon::from_mmap(&path).unwrap();

    let words: Vec<&str> = lexicon.words().collect();
    let in_text_files: Vec<&str> = data.readings.iter().map(|(word, _)| word).collect();
    assert_eq!(words, in_text_files);
    for (word, readings) in data.readings.iter() {
        assert_eq!(&owned(lexicon.readings_of(word)), readings);
        assert_eq!(
            lexicon.occ(word),
            data.occ.get(word).copied().unwrap_or(0.0)
        );
    }
    // A count without a reading: known to `occ` only.
    assert_eq!(lexicon.occ("〇"), 5.0);
    assert!(!lexicon.contains("〇"));
    assert!(!lexicon.contains("") && !lexicon.contains("龘"));
}

#[test]
fn a_file_that_is_not_a_lexicon_is_refused() {
    let good = zylx::encode(&data()).unwrap();
    let mut wrong_magic = good.clone();
    wrong_magic[0] = b'X';
    let mut wrong_version = good.clone();
    wrong_version[8] = 9;
    let mut wrong_size = good.clone();
    wrong_size[16] ^= 0xff;
    let cut_short = good[..good.len() - 8].to_vec();
    for bytes in [
        Vec::new(),
        wrong_magic,
        wrong_version,
        wrong_size,
        cut_short,
    ] {
        let folder = TempFolder::new();
        let path = folder.0.join("bad.zylex");
        fs::write(&path, bytes).unwrap();
        assert!(matches!(
            Lexicon::from_mmap(&path),
            Err(LexiconError::Format(_))
        ));
    }
    let missing = Lexicon::from_mmap(Path::new("/nonexistent/lexicon.zylex"));
    assert!(matches!(missing, Err(LexiconError::Io(_))));
}

#[test]
fn damaged_contents_never_panic() {
    let good = zylx::encode(&data()).unwrap();
    let personal = personal(&[("你好", 1), ("好人", 2)]);
    for at in 96..good.len() {
        let mut damaged = good.clone();
        damaged[at] = 0xff;
        let mut lexicon = Lexicon::new(Image::from_bytes(damaged).unwrap());
        lexicon.index_learned_phrases(&personal);
        lexicon.match_groups(&personal, &["ㄋ", "ㄏ"]);
        lexicon.segment("你好行人那個");
        lexicon.readings_by_use("行");
        lexicon.is_joinable("行", "ㄏㄤˊ");
        lexicon.leads('ㄋ');
        lexicon.words().for_each(drop);
        let image = lexicon.image();
        let _ = image.dag_longest();
        let _ = image.dag_find("ㄋㄧㄏㄠ");
        image.dag_words("ㄋㄧㄏㄠ").for_each(drop);
    }
}

#[test]
fn v1_file_is_still_readable_without_dag() {
    let data = data();
    let v1_bytes = zylx::encode_v1(&data).unwrap();
    let folder = TempFolder::new();
    let path = folder.0.join("lexicon_v1.zylex");
    fs::write(&path, &v1_bytes).unwrap();
    let lexicon = Lexicon::from_mmap(&path).unwrap();

    assert!(!lexicon.image().has_dag());
    assert_eq!(lexicon.image().dag_params(), None);
    assert_eq!(lexicon.image().dag_longest(), 0);
    assert_eq!(lexicon.image().dag_find("ㄋㄧㄏㄠ"), None);
    assert_eq!(lexicon.image().dag_words("ㄋㄧㄏㄠ").count(), 0);
    assert_eq!(matched(&lexicon, &personal(&[]), &["ㄋ", "ㄏ"]), ["你好", "您好"]);
    assert_eq!(lexicon.occ("你好"), 100.0);
}

#[test]
fn damaged_syllables_are_not_taken_apart() {
    let mut damaged = zylx::encode(&data()).unwrap();
    // 你's, padded, in the table of syllables: 16 letters have 2^16 subsequences.
    let mut padded = "ㄋㄧˇ".as_bytes().to_vec();
    padded.resize(16, 0);
    let at = damaged
        .windows(16)
        .position(|bytes| bytes == padded)
        .unwrap();
    damaged[at..at + 16].copy_from_slice(b"abcdefghijklmnop");
    let lexicon = Lexicon::new(Image::from_bytes(damaged).unwrap());
    assert!(lexicon.syllable_subseqs().contains("ㄏㄠ"));
    assert!(!lexicon.syllable_subseqs().contains("a"));
}

#[test]
fn a_reading_must_have_a_syllable_per_character() {
    for reading in [vec![], owned_reading("ㄋㄧˇ")] {
        let mut data = data();
        data.readings.insert("你好", vec![reading]);
        assert!(matches!(zylx::encode(&data), Err(LexiconError::Format(_))));
    }
}

#[test]
fn exact_sum_is_correctly_rounded() {
    assert_eq!(exact_sum([]), 0.0);
    assert_eq!(exact_sum([1.0, 1e100, 1.0, -1e100]), 2.0);
    assert_eq!(exact_sum([0.1; 10]), 1.0);
    assert_eq!(exact_sum([1e16, 1.0, 1e-16]), 10000000000000002.0);
}

// ---------------------------------------------------------------- characters

#[test]
fn characters_are_judged_by_the_words_they_are_in() {
    let lexicon = lexicon();
    // 行人 60, 銀行 40: ㄒㄧㄥˊ is the commoner, though listed second.
    let uses = lexicon.reading_use("行");
    assert_eq!(uses, [("ㄏㄤˊ", 40.0), ("ㄒㄧㄥˊ", 60.0)]);
    assert_eq!(spaced(&lexicon.readings_by_use("行")), ["ㄒㄧㄥˊ", "ㄏㄤˊ"]);
    assert!(lexicon.reading_in_use("行", "ㄏㄤˊ"));
    assert!(!lexicon.reading_in_use("好", "ㄏㄠˋ")); // in no word
    assert!(lexicon.reading_in_use("龘", "ㄊㄚˋ")); // a character in no word
    assert!(lexicon.is_joinable("行", "ㄏㄤˊ"));
    assert!(!lexicon.is_joinable("好", "ㄏㄠˋ"));
    assert!(!lexicon.is_joinable("銀", "ㄧㄣˊ")); // no count
    assert!(!lexicon.is_joinable("行人", "ㄒㄧㄥˊ"));
    assert!(lexicon.syllables().contains("ㄒㄧㄥ"));
    assert!(!lexicon.syllables().contains("ㄍㄜ")); // in 那個, of no character here
    assert!(lexicon.syllable_subseqs().contains("ㄒㄥ"));
    assert!(!lexicon.syllable_subseqs().contains("ㄥㄒ"));
}

#[test]
fn leads_have_their_commonest_words_count() {
    let lexicon = lexicon();
    // 記得那時 and 那怕 have no count; 国会 is not Traditional.
    let leads = lexicon.leads('ㄋ');
    assert_eq!(leads, [('你', 100.0), ('您', 100.0), ('那', 30.0)]);
    assert_eq!(lexicon.leads('ㄍ'), []);
    assert_eq!(lexicon.leads('ˇ'), []);
    assert!(lexicon.lead_symbols().contains(&'ㄋ'));
}

// ---------------------------------------------------------------- segmentation and matching

#[test]
fn the_likeliest_words_are_cut() {
    let lexicon = lexicon();
    assert_eq!(lexicon.segment("你好行人"), ["你好", "行人"]);
    assert_eq!(lexicon.segment("龘銀行"), ["龘", "銀行"]);
    assert_eq!(lexicon.segment("那怕"), ["那", "怕"]); // a word without a count
    assert!(lexicon.segment("").is_empty());
    assert_eq!(lexicon.cut("那怕"), ["那怕"]);
}

#[test]
fn matches_are_sorted_by_quality_then_frequency() {
    let lexicon = lexicon();
    let nobody = personal(&[]);
    // Equals, 你好 and 您好, in the order of the file.
    assert_eq!(matched(&lexicon, &nobody, &["ㄋ", "ㄏ"]), ["你好", "您好"]);
    assert_eq!(matched(&lexicon, &nobody, &["ㄋㄧㄣ", "ㄏ"]), ["您好"]);
    assert_eq!(matched(&lexicon, &nobody, &["ㄏ"]), ["好", "行"]); // no 会
    let skipping = lexicon.match_groups(&nobody, &["ㄋˇ", "ㄏㄠ"]);
    assert_eq!((skipping[0].word, skipping[0].quality), ("你好", 1));
    for nothing in [&["ㄅ"][..], &["x"], &["ˇ"], &[""], &[]] {
        assert!(lexicon.match_groups(&nobody, nothing).is_empty());
    }

    let score = lexicon.match_groups(&nobody, &["ㄋ", "ㄏ"])[0].score;
    let total: f64 =
        100.0 + 100.0 + 40.0 + 60.0 + 10.0 + 30.0 + 50.0 + 70.0 + 20.0 + 90.0 + 10.0 + 5.0;
    assert_eq!(score, 100_f64.ln() - total.ln());
}

#[test]
fn personal_counts_order_the_matches_once_announced() {
    let mut lexicon = lexicon();
    let mut personal = personal(&[]);
    assert_eq!(
        matched(&lexicon, &personal, &["ㄋ", "ㄏ"]),
        ["你好", "您好"]
    );
    personal.learn("您好", None);
    assert_eq!(
        matched(&lexicon, &personal, &["ㄋ", "ㄏ"]),
        ["你好", "您好"]
    );
    let version = lexicon.matches_version();
    lexicon.counts_changed(Some(&["行人"])); // starts otherwise
    assert_eq!(
        matched(&lexicon, &personal, &["ㄋ", "ㄏ"]),
        ["你好", "您好"]
    );
    lexicon.counts_changed(Some(&["您好"]));
    assert_eq!(
        matched(&lexicon, &personal, &["ㄋ", "ㄏ"]),
        ["您好", "你好"]
    );
    assert_eq!(lexicon.matches_version(), version + 2);
    assert_eq!(lexicon.readings_version(), 0);
}

#[test]
fn groups_are_compared_with_readings() {
    let lexicon = lexicon();
    assert!(lexicon.spells(&["ㄋㄧˇ", "ㄏㄠ"], "你好"));
    assert!(!lexicon.spells(&["ㄋㄧˇ", "ㄏ"], "你好"));
    assert!(!lexicon.spells(&["ㄋㄧˇ"], "你好"));
    assert_eq!(lexicon.share_spelled(&["ㄋㄧˇ", "ㄏ"], "你好"), 0.5);
    assert_eq!(lexicon.share_spelled(&["ㄋ"], "龘"), 0.0);
    assert!(lexicon.reads_as(&["ㄋㄧˋ", "ㄏㄠ"], "你好"));
    assert!(!lexicon.reads_as_toned(&["ㄋㄧˋ", "ㄏㄠ"], "你好"));
    assert!(lexicon.reads_as_toned(&["ㄋㄧˇ", "ㄏㄠ"], "你好"));
    // 個 is neutral here, and may be typed in any tone.
    assert!(lexicon.reads_as_toned(&["ㄋㄚˋ", "ㄍㄜˋ"], "那個"));
    assert!(!lexicon.reads_as(&["ㄅ"], "龘"));
}

// ---------------------------------------------------------------- packs

#[test]
fn packs_leave_no_trace() {
    let mut lexicon = lexicon();
    let nobody = personal(&[]);
    let groups: [&[&str]; 3] = [&["ㄋ", "ㄏ"], &["ㄍ", "ㄏ"], &["ㄍ", "ㄑ"]];
    let state = |lexicon: &Lexicon| {
        let matches: Vec<Vec<(String, u8, f64)>> = groups
            .iter()
            .map(|groups| {
                let matches = lexicon.match_groups(&nobody, groups);
                matches
                    .iter()
                    .map(|m| (m.word.to_string(), m.quality, m.score))
                    .collect()
            })
            .collect();
        let syllables: Vec<String> = lexicon.toned_syllables().map(str::to_string).collect();
        (
            matches,
            syllables,
            lexicon.segment("港墘你好国会"),
            lexicon.max_word_symbols(),
        )
    };
    let before = state(&lexicon);

    lexicon.use_packs(
        &pack(&[
            ("港墘", "ㄍㄤˇ ㄑㄧㄢ˙", 5),
            ("国会", "ㄍㄨㄛˊ ㄏㄨㄟˋ", 3), // in the lexicon, but not offered
            ("你好", "ㄋㄧˊ ㄏㄠˇ", 500),
        ]),
        &nobody,
    );
    assert!(lexicon
        .toned_syllables()
        .any(|syllable| syllable == "ㄑㄧㄢ˙"));
    assert_eq!(matched(&lexicon, &nobody, &["ㄍ", "ㄑ"]), ["港墘"]);
    assert_eq!(matched(&lexicon, &nobody, &["ㄍ", "ㄏ"]), ["国会"]);
    assert!(lexicon.is_offered("国会") && lexicon.is_offered("港墘"));
    assert_eq!(
        spaced(&lexicon.readings_of("你好")),
        ["ㄋㄧˇ ㄏㄠˇ", "ㄋㄧˊ ㄏㄠˇ"]
    );
    assert_eq!((lexicon.occ("你好"), lexicon.occ("国会")), (500.0, 10.0));
    assert_eq!(matched(&lexicon, &nobody, &["ㄋ", "ㄏ"]), ["你好", "您好"]); // each once
    assert_eq!(lexicon.segment("港墘你好"), ["港墘", "你好"]);
    assert!(lexicon.has_pack_word_like(&["ㄍㄤ", "ㄑ"]));
    assert!(!lexicon.has_pack_word_like(&["ㄋ", "ㄏ"]));
    assert_eq!(lexicon.words().last(), Some("港墘"));

    lexicon.use_packs(&PackWords::default(), &nobody);
    assert_eq!(state(&lexicon), before);
    assert!(!lexicon.is_offered("国会") && !lexicon.contains("港墘"));
    assert!(!lexicon.has_pack_word_like(&["ㄍ", "ㄑ"]));
}

#[test]
fn pack_bonus_is_for_words_only_packs_have() {
    let mut lexicon = lexicon();
    lexicon.use_packs(
        &pack(&[
            ("我愛羅", "ㄨㄛˇ ㄞˋ ㄌㄨㄛˊ", 5),
            ("愛羅", "ㄞˋ ㄌㄨㄛˊ", 5),
            ("你好", "ㄋㄧˇ ㄏㄠˇ", 5),
        ]),
        &personal(&[]),
    );
    let per_character = Tuning::default().pack_bonus;
    assert_eq!(lexicon.pack_bonus("我愛羅"), Some(2.0 * per_character));
    assert_eq!(lexicon.pack_bonus("你好"), None);
    assert_eq!(lexicon.max_pack_chars(), 3);
    for (text, characters) in [
        ("我愛羅斯", 2.0),
        ("愛羅我愛羅", 3.0),
        ("你好我愛", 0.0),
        ("", 0.0),
    ] {
        assert_eq!(
            lexicon.pack_bonus_in(text),
            characters * per_character,
            "{text}"
        );
    }
}

#[test]
fn changing_packs_forgets_matches_before_indexing_phrases() {
    let mut lexicon = lexicon();
    let personal = personal(&[("你好行人", 2)]);
    matched(&lexicon, &personal, &["ㄋ", "ㄏ"]);
    assert_eq!(lexicon.memos_mut().raw.len, 1);
    lexicon.use_packs(&pack(&[("港墘", "ㄍㄤˇ ㄑㄧㄢ˙", 5)]), &personal);
    let memos = lexicon.memos_mut();
    assert_eq!((memos.raw.len, memos.scored.len), (0, 0));
    assert!(lexicon.is_phrase("你好行人"));
}

// ---------------------------------------------------------------- learned phrases

#[test]
fn learned_phrases_are_found_and_forgotten() {
    let mut lexicon = lexicon();
    let mut personal = personal(&[("行人好", 3), ("國會", 1), ("你好", 1), ("好x", 1)]);
    lexicon.index_learned_phrases(&personal);
    // 國 is in no list; 你好 is a word; the last is no Chinese phrase.
    assert_eq!(lexicon.phrases().collect::<Vec<_>>(), ["行人好"]);
    assert_eq!(lexicon.cut("行人好"), ["行人", "好"]);
    // 好 is read ㄏㄠˇ and ㄏㄠˋ.
    let readings = ["ㄒㄧㄥˊ ㄖㄣˊ ㄏㄠˇ", "ㄒㄧㄥˊ ㄖㄣˊ ㄏㄠˋ"];
    assert_eq!(spaced(&lexicon.readings_of("行人好")), readings);
    assert_eq!(
        matched(&lexicon, &personal, &["ㄒ", "ㄖ", "ㄏ"]),
        ["行人好"]
    );
    assert!(!lexicon.contains("行人好"));
    assert_eq!(lexicon.occ("行人好"), 0.0);
    assert_eq!(lexicon.max_word_symbols(), 16); // 記得那時

    // Joined from a phrase, it is made of that one's pieces.
    let version = lexicon.readings_version();
    lexicon.add_phrase(
        "行人好你好",
        Some(&["行人好".to_string(), "你好".to_string()]),
    );
    assert_eq!(lexicon.cut("行人好你好"), ["行人", "好", "你好"]);
    assert_eq!(lexicon.readings_version(), version + 1);
    assert_eq!(lexicon.max_word_symbols(), 20);

    personal.unlearn("行人好", None);
    lexicon.drop_forgotten_phrases(&personal);
    assert!(lexicon.is_phrase("行人好") && !lexicon.is_phrase("行人好你好"));
    for _ in 0..2 {
        personal.unlearn("行人好", None);
    }
    lexicon.drop_forgotten_phrases(&personal);
    assert!(!lexicon.is_phrase("行人好"));
    assert!(matched(&lexicon, &personal, &["ㄒ", "ㄖ", "ㄏ"]).is_empty());
    lexicon.remove_phrase("行人好"); // again: nothing to do
}

#[test]
fn a_phrase_has_a_limited_number_of_readings() {
    let mut lexicon = lexicon();
    lexicon.add_phrase("好行好行好", None);
    let readings = lexicon.readings_of("好行好行好");
    assert_eq!(readings.len(), Tuning::default().phrase_readings); // of 2^5
    assert_eq!(readings[0].concat(), "ㄏㄠˇㄒㄧㄥˊㄏㄠˇㄒㄧㄥˊㄏㄠˇ");
    assert_eq!(readings[1].concat(), "ㄏㄠˇㄒㄧㄥˊㄏㄠˇㄒㄧㄥˊㄏㄠˋ");
}

// ---------------------------------------------------------------- the user's words

#[test]
fn the_users_words_are_read_by_the_lexicon() {
    let mut lexicon = lexicon();
    let reading = parse_reading(&lexicon, "行人", "ㄒㄧㄥㄖㄣ").unwrap();
    assert_eq!(reading, owned_reading("ㄒㄧㄥˊ ㄖㄣˊ"));
    let guessed = guess_readings(&lexicon, "你好行").unwrap();
    let expected = [
        owned_reading("ㄋㄧˇ ㄏㄠˇ ㄒㄧㄥˊ"),
        owned_reading("ㄋㄧˇ ㄏㄠˇ ㄏㄤˊ"),
    ];
    assert_eq!(guessed, expected);
    assert!(guess_readings(&lexicon, "龘").is_err());

    let view: &dyn LexiconView = &lexicon;
    assert!(view.has_syllable("ㄏㄠ") && !view.has_syllable("ㄏㄠˇ"));
    assert!(view.word_readings("龘").is_none());
    let lent = view.word_readings("行").unwrap();
    assert!(view.word_readings("好").is_some()); // `lent` stays good
    assert_eq!(lent, [owned_reading("ㄏㄤˊ"), owned_reading("ㄒㄧㄥˊ")]);

    lexicon.use_packs(&pack(&[("行", "ㄏㄤˋ", 5)]), &personal(&[]));
    assert_eq!(lexicon.word_readings("行").unwrap().len(), 3);
}

#[test]
fn full_memos_change_no_match() {
    let (usual, personal) = (lexicon(), personal(&[]));
    let mut small = lexicon().with_low_memory(true);
    small.trim();
    assert_eq!(small.memos().raw.limit, LOW_MEMORY_MEMO_LIMIT);
    *small.memos_mut() = Memos::new(0);
    for _ in 0..2 {
        for groups in [&["ㄇ", "ㄊ"][..], &["ㄇ"], &["ㄇㄧㄥ", "ㄊ"], &["ㄊ"]] {
            let found = matched(&small, &personal, groups);
            assert_eq!(found, matched(&usual, &personal, groups));
            assert!(small.memos().scored.len <= 1);
        }
    }
}
