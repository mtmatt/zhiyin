//! The cases of `tests/test_packs.py` about pack folders and settings.

use super::*;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

const LEXICON: &str = "稻你好 ㄉㄠˋ ㄋㄧˇ ㄏㄠˇ\n知你 ㄓ ㄋㄧˇ\n";
const COUNTED: &str = "稻你好 30\n";
const SIMPLIFIED: &str = "国会 ㄍㄨㄛˊ ㄏㄨㄟˋ\n";

/// Built-in packs, the user's own and the settings in a folder of one test's own.
struct Home {
    folder: PathBuf,
    paths: PackPaths,
}

impl Home {
    fn new() -> Self {
        static MADE: AtomicU64 = AtomicU64::new(0);
        let number = MADE.fetch_add(1, Ordering::Relaxed);
        let name = format!("zhiyin_packs_{}_{number}", std::process::id());
        let folder = std::env::temp_dir().join(name);
        fs::create_dir_all(&folder).unwrap();
        let paths = PackPaths::new(folder.join("builtin"), &folder.join("support"));
        Self { folder, paths }
    }

    fn downloads(&self) -> PathBuf {
        self.folder.join("downloads")
    }

    fn write_settings(&self, text: &str) {
        fs::create_dir_all(self.paths.config.parent().unwrap()).unwrap();
        fs::write(&self.paths.config, text).unwrap();
    }

    fn found(&self) -> Vec<String> {
        find_packs(&self.paths)
            .into_iter()
            .map(|pack| pack.id)
            .collect()
    }

    fn enabled(&self) -> Vec<String> {
        enabled_packs(&self.paths).unwrap()
    }

    /// What is in the folder of the user's own packs, hidden or not.
    fn own(&self) -> Vec<String> {
        let Ok(entries) = fs::read_dir(&self.paths.user) else {
            return Vec::new();
        };
        entries
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect()
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.folder);
    }
}

fn write_files(folder: &Path, meta: &str, lexicon: &str, counts: &str) -> PathBuf {
    fs::create_dir_all(folder).unwrap();
    fs::write(folder.join(META), meta).unwrap();
    fs::write(folder.join(WORDS), lexicon).unwrap();
    fs::write(folder.join(COUNTS), counts).unwrap();
    folder.to_path_buf()
}

/// A sound pack in `root`/<id>, which claims to have 99 words.
fn write_pack(root: &Path, id: &str) -> PathBuf {
    write_files(&root.join(id), &meta(id), LEXICON, COUNTED)
}

fn meta(id: &str) -> String {
    format!(
        r#"{{"id": "{id}", "name": "示範", "description": "測試用", "version": "1", "count": 99}}"#
    )
}

#[test]
fn none_is_on_by_default() {
    let home = Home::new();
    assert!(home.enabled().is_empty());
    assert_eq!(
        load_packs(&home.paths, &home.enabled()),
        PackWords::default()
    );
}

#[test]
fn the_choice_is_kept_beside_the_other_settings() {
    let home = Home::new();
    write_pack(&home.paths.builtin, "one");
    write_pack(&home.paths.builtin, "two");
    home.write_settings(r#"{"log": true}"#);
    for id in ["two", "one", "two"] {
        enable_pack(&home.paths, id).unwrap();
    }
    let settings: Value =
        serde_json::from_str(&fs::read_to_string(&home.paths.config).unwrap()).unwrap();
    let expected = serde_json::json!({"log": true, "enabled_packs": ["two", "one"]});
    assert_eq!(settings, expected);

    disable_pack(&home.paths, "two").unwrap();
    assert_eq!(home.enabled(), ["one"]);
    assert!(enable_pack(&home.paths, "absent").is_err());
    let error = enable_packs(&home.paths, &["one", "zebra", "absent"]).unwrap_err();
    assert_eq!(error.to_string(), "no such domain pack: absent, zebra");
    assert_eq!(home.enabled(), ["one"]);
    enable_packs(&home.paths, &["two", "one", "two"]).unwrap();
    assert_eq!(home.enabled(), ["two", "one"]);
}

#[test]
fn a_damaged_setting_or_pack_turns_nothing_on() {
    let home = Home::new();
    home.write_settings(r#"{"enabled_packs": "acg"}"#);
    assert!(home.enabled().is_empty());
    let builtin = &home.paths.builtin;
    write_pack(builtin, "good");
    write_pack(builtin, ".hidden");
    write_files(&builtin.join("named"), &meta("other"), LEXICON, COUNTED);
    write_files(&builtin.join("list"), "[]", LEXICON, COUNTED);
    write_files(
        &builtin.join("nameless"),
        r#"{"id": "nameless", "name": " "}"#,
        LEXICON,
        COUNTED,
    );
    fs::create_dir_all(builtin.join("empty")).unwrap();
    assert_eq!(home.found(), ["good"]);
    assert_eq!(load_packs(&home.paths, &["absent"]), PackWords::default());
}

#[test]
fn the_users_pack_replaces_a_builtin_one() {
    let home = Home::new();
    write_pack(&home.paths.builtin, "one");
    write_pack(&home.paths.builtin, "two");
    write_pack(&home.paths.user, "one");
    let packs = find_packs(&home.paths);
    let found: Vec<(&str, bool)> = packs.iter().map(|p| (p.id.as_str(), p.builtin)).collect();
    assert_eq!(found, [("one", false), ("two", true)]);
}

#[test]
fn metadata_may_be_incomplete() {
    let home = Home::new();
    let meta =
        r#"{"id": "demo", "name": "示範", "description": [], "version": 2.0, "count": "many"}"#;
    let folder = write_files(&home.downloads(), meta, LEXICON, COUNTED);
    let pack = read_pack(&folder, true).unwrap();
    assert_eq!(
        (pack.description.as_str(), pack.version.as_str()),
        ("", "2.0")
    );
    assert_eq!((pack.count, pack.builtin), (0, true));
}

#[test]
fn only_traditional_words_of_two_characters_are_read() {
    let home = Home::new();
    let lexicon = "座 ㄗㄨㄛˋ\n国会 ㄍㄨㄛˊ ㄏㄨㄟˋ\n竈門 ㄗㄠˋ ㄇㄣˊ\n";
    let folder = write_files(&home.downloads(), &meta("demo"), lexicon, "");
    let words = read_words(&folder).unwrap();
    let reading = vec!["ㄗㄠˋ".to_string(), "ㄇㄣˊ".to_string()];
    assert_eq!(
        words.readings,
        HashMap::from([("竈門".to_string(), vec![reading])])
    );
    assert_eq!(words.occ, HashMap::from([("竈門".to_string(), UNCOUNTED)]));
}

#[test]
fn packs_are_loaded_together() {
    let home = Home::new();
    write_pack(&home.paths.builtin, "one");
    let lexicon = "知你 ㄓˋ ㄋㄧˇ\n知你 ㄓ ㄋㄧˇ\n";
    write_files(
        &home.paths.builtin.join("two"),
        &meta("two"),
        lexicon,
        "知你 7\n",
    );
    let words = load_packs(&home.paths, &["one", "absent", "two"]);
    let firsts: Vec<&str> = words.readings["知你"]
        .iter()
        .map(|r| r[0].as_str())
        .collect();
    assert_eq!(firsts, ["ㄓˉ", "ㄓˋ"]);
    assert_eq!((words.occ["知你"], words.occ["稻你好"]), (7, 30));
}

#[test]
fn import_and_remove() {
    let home = Home::new();
    write_pack(&home.paths.builtin, "acg");
    let source = write_pack(&home.downloads(), "mine");
    let pack = import_pack(&home.paths, &source).unwrap();
    assert_eq!(
        (pack.id.as_str(), pack.count, pack.builtin),
        ("mine", 2, false)
    );
    let found = find_packs(&home.paths);
    assert_eq!(found.last(), Some(&pack)); // its words counted, not believed
    assert!(home.enabled().is_empty());

    enable_pack(&home.paths, "mine").unwrap();
    import_pack(&home.paths, &source).unwrap(); // again, over the first
    assert_eq!(home.own(), ["mine"]);
    assert!(import_pack(&home.paths, &pack.folder).is_err()); // from where it is
    remove_pack(&home.paths, "mine").unwrap();
    assert!(home.own().is_empty() && home.enabled().is_empty());
    assert!(source.is_dir());

    let error = remove_pack(&home.paths, "acg").unwrap_err();
    assert_eq!(
        error.to_string(),
        "acg is a built-in pack: disable it instead"
    );
    for id in ["../support", "absent", ""] {
        assert!(remove_pack(&home.paths, id).is_err(), "{id}");
    }
    let downloads = home.downloads();
    let refused = [
        write_pack(&downloads, "acg"), // a built-in pack's id
        write_files(
            &downloads.join("bad"),
            &meta("../../escape"),
            LEXICON,
            COUNTED,
        ),
        write_files(
            &downloads.join("simplified"),
            &meta("simplified"),
            SIMPLIFIED,
            COUNTED,
        ),
        downloads,
    ];
    for folder in refused {
        assert!(
            import_pack(&home.paths, &folder).is_err(),
            "{}",
            folder.display()
        );
    }
    assert!(home.own().is_empty());
}

#[cfg(unix)]
#[test]
fn removing_a_linked_pack_keeps_what_it_links_to() {
    let home = Home::new();
    let source = write_pack(&home.downloads(), "mine");
    fs::create_dir_all(&home.paths.user).unwrap();
    std::os::unix::fs::symlink(&source, home.paths.user.join("mine")).unwrap();
    remove_pack(&home.paths, "mine").unwrap();
    assert!(home.own().is_empty());
    assert!(source.join(WORDS).is_file());
}

#[test]
fn pack_ids_are_safe_folder_names() {
    let longest = "a".repeat(LONGEST_ID);
    for id in ["acg", "0-1_a", &longest] {
        assert!(is_pack_id(id), "{id}");
    }
    for id in [
        "",
        "-a",
        "_a",
        "Acg",
        "a.b",
        "a/b",
        "動漫",
        &format!("{longest}a"),
    ] {
        assert!(!is_pack_id(id), "{id}");
    }
}

#[test]
fn the_shipped_packs_are_sound() {
    let builtin = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packs");
    for id in ["acg", "medical", "taiwan_local"] {
        let folder = builtin.join(id);
        let pack = read_pack(&folder, true).unwrap();
        let words = read_words(&folder).unwrap();
        let text = fs::read_to_string(folder.join(WORDS)).unwrap();
        let listed: HashSet<&str> = text.lines().filter_map(|l| l.split(' ').next()).collect();
        assert_eq!((pack.id.as_str(), pack.count), (id, listed.len() as i64));
        assert_eq!(words.readings.len(), listed.len()); // the engine refuses none
        for (word, readings) in &words.readings {
            assert!(
                readings.iter().all(|r| r.len() == word.chars().count()),
                "{word}"
            );
        }
    }
}
