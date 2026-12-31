//! Optional domain packs: words of one field (anime, medicine, places) that
//! would get in most people's way, so they are off until the user turns them
//! on. Port of `zhiyin/engine/packs.py`.
//!
//! A pack is a folder named by its id, holding
//!
//! ```text
//! pack.json     {"id", "name", "description", "version", "count"}
//! lexicon.txt   one "word syllable syllable ..." per line, as in
//!               data/corpora/domain/; a word read two ways has two lines
//! counts.occ    one "word count" per line, on the scale of McBopomofo's phrase.occ
//! ```
//!
//! among the built-in ones (they ship with the app; `tools/build_packs.py`
//! makes them) or the user's own. Which ones are on is `enabled_packs` in
//! `config.json`, a list of ids. `Lexicon::use_packs` merges them.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::Value;

use crate::cp950::is_traditional;
use crate::lexicon::{load_occ, load_readings};
use crate::personal::{Config, PackWords, PersonalError};

const META: &str = "pack.json";
const WORDS: &str = "lexicon.txt";
const COUNTS: &str = "counts.occ";
const LONGEST_ID: usize = 64;

/// Characters outside Big5 (`is_traditional`) that Taiwanese writing keeps in
/// Japanese names: 竈門禰豆子, 藍染惣右介, 鬼舞辻無慘, 狛治, 凪誠士郎, 紫咲詩音.
pub const NAME_CHARACTERS: &str = "竈惣辻狛凪瑠咲";
/// The count of a word that `counts.occ` leaves out.
pub const UNCOUNTED: i64 = 1;

/// A folder that is no usable pack, or a change to the packs refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackError(pub String);

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PackError {}

impl From<PersonalError> for PackError {
    fn from(error: PersonalError) -> Self {
        Self(format!("the settings cannot be read or written: {error}"))
    }
}

fn cannot_be_read(path: &Path, error: impl fmt::Display) -> PackError {
    PackError(format!("{} cannot be read: {error}", path.display()))
}

fn cannot_be_changed(path: &Path) -> impl Fn(io::Error) -> PackError + '_ {
    move |error| PackError(format!("{} cannot be changed: {error}", path.display()))
}

/// A pack's metadata, its folder, and whether it ships with the app.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pack {
    pub id: String,
    pub name: String,
    pub description: String,
    pub version: String,
    pub count: i64,
    pub folder: PathBuf,
    pub builtin: bool,
}

/// Where the packs and the choice of them are.
///
/// Settings that an older version left elsewhere are not looked for: call
/// `personal::adopt_old_support` before the first change, which would otherwise
/// write a new `config.json` that keeps them from being adopted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackPaths {
    /// The packs that ship with the app.
    pub builtin: PathBuf,
    /// The user's own.
    pub user: PathBuf,
    /// `config.json`.
    pub config: PathBuf,
}

impl PackPaths {
    /// The user's packs and settings are in `support` (`personal::default_support_dir`).
    pub fn new(builtin: impl Into<PathBuf>, support: &Path) -> Self {
        Self {
            builtin: builtin.into(),
            user: support.join("packs"),
            config: support.join("config.json"),
        }
    }
}

/// Whether a pack may add `word`: two or more characters (the engine judges how
/// characters are read by its own lexicon alone), Traditional but for
/// [`NAME_CHARACTERS`].
pub fn is_pack_word(word: &str) -> bool {
    let without_name_characters: String = word
        .chars()
        .filter(|&character| !NAME_CHARACTERS.contains(character))
        .collect();
    word.chars().count() > 1 && is_traditional(&without_name_characters)
}

/// Whether it matches `[a-z0-9][a-z0-9_-]{0,63}`, which is also a safe folder name.
fn is_pack_id(id: &str) -> bool {
    let is_letter_or_digit = |byte: u8| byte.is_ascii_lowercase() || byte.is_ascii_digit();
    id.len() <= LONGEST_ID
        && id.bytes().next().is_some_and(is_letter_or_digit)
        && id
            .bytes()
            .all(|byte| is_letter_or_digit(byte) || matches!(byte, b'-' | b'_'))
}

// ---------------------------------------------------------------- reading

/// The pack in `folder`; an error if its files or metadata are not a pack's.
pub fn read_pack(folder: &Path, builtin: bool) -> Result<Pack, PackError> {
    for name in [META, WORDS, COUNTS] {
        if !folder.join(name).is_file() {
            return Err(PackError(format!("{} has no {name}", folder.display())));
        }
    }
    let meta_path = folder.join(META);
    let text = fs::read_to_string(&meta_path).map_err(|e| cannot_be_read(&meta_path, e))?;
    let meta: Value = serde_json::from_str(&text).map_err(|e| cannot_be_read(&meta_path, e))?;
    if !meta.is_object() {
        return Err(PackError(format!(
            "{} is not a JSON object",
            meta_path.display()
        )));
    }
    let Some(id) = meta["id"].as_str().filter(|id| is_pack_id(id)) else {
        return Err(PackError(format!(
            "{}: the id {} is not lowercase letters, digits, - and _",
            folder.display(),
            meta["id"]
        )));
    };
    let Some(name) = meta["name"].as_str().filter(|name| !name.trim().is_empty()) else {
        return Err(PackError(format!(
            "{}: pack.json has no name",
            folder.display()
        )));
    };
    Ok(Pack {
        id: id.to_string(),
        name: name.to_string(),
        description: text_of(&meta["description"]),
        version: text_of(&meta["version"]),
        count: meta["count"].as_i64().unwrap_or(0),
        folder: folder.to_path_buf(),
        builtin,
    })
}

/// A metadata value as text (Python's `str(value or "")`, but for lists and
/// objects as JSON): "" for a missing or empty one.
fn text_of(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null | Value::Bool(false) => String::new(),
        Value::Bool(true) => "True".to_string(),
        Value::Number(number) if number.as_f64() == Some(0.0) => String::new(),
        Value::Array(items) if items.is_empty() => String::new(),
        Value::Object(fields) if fields.is_empty() => String::new(),
        other => other.to_string(),
    }
}

/// Every pack there is, the built-in ones first. The user's own replaces a
/// built-in one of the same id. Folders that are no pack are reported on stderr
/// and left out.
pub fn find_packs(paths: &PackPaths) -> Vec<Pack> {
    let mut packs: Vec<Pack> = Vec::new();
    for (root, builtin) in [(&paths.builtin, true), (&paths.user, false)] {
        for (name, folder) in subfolders(root) {
            let pack = match read_pack(&folder, builtin) {
                Ok(pack) if pack.id == name => pack,
                Ok(pack) => {
                    eprintln!(
                        "domain pack left out: {}: the folder is not named by its id, {}",
                        folder.display(),
                        pack.id
                    );
                    continue;
                }
                Err(error) => {
                    eprintln!("domain pack left out: {error}");
                    continue;
                }
            };
            match packs.iter_mut().find(|other| other.id == pack.id) {
                Some(replaced) => *replaced = pack,
                None => packs.push(pack),
            }
        }
    }
    packs
}

/// The folders in `root` that are not hidden, by name; none if `root` cannot be
/// listed.
fn subfolders(root: &Path) -> Vec<(String, PathBuf)> {
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut folders: Vec<(String, PathBuf)> = entries
        .flatten()
        .map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            (name, entry.path())
        })
        .filter(|(name, path)| !name.starts_with('.') && path.is_dir())
        .collect();
    folders.sort();
    folders
}

/// The words of the pack in `folder`, without those `is_pack_word` refuses.
pub fn read_words(folder: &Path) -> Result<PackWords, PackError> {
    let all_readings =
        load_readings(&folder.join(WORDS), None).map_err(|e| cannot_be_read(folder, e))?;
    let counts = load_occ(&folder.join(COUNTS)).map_err(|e| cannot_be_read(folder, e))?;
    let mut words = PackWords::default();
    for (word, readings) in all_readings.iter().filter(|(word, _)| is_pack_word(word)) {
        let count = counts.get(word).copied().unwrap_or(0).max(UNCOUNTED);
        words.readings.insert(word.to_string(), readings.clone());
        words.occ.insert(word.to_string(), count);
    }
    Ok(words)
}

/// The words of the packs `ids` together. One that is missing or damaged is
/// reported on stderr and left out, so that it cannot keep the input method
/// from starting.
pub fn load_packs<S: AsRef<str>>(paths: &PackPaths, ids: &[S]) -> PackWords {
    let mut together = PackWords::default();
    if ids.is_empty() {
        return together;
    }
    let packs: HashMap<String, Pack> = find_packs(paths)
        .into_iter()
        .map(|pack| (pack.id.clone(), pack))
        .collect();
    for id in ids.iter().map(AsRef::as_ref) {
        let Some(pack) = packs.get(id) else {
            eprintln!("domain pack {id:?} is on but not installed");
            continue;
        };
        let words = match read_words(&pack.folder) {
            Ok(words) => words,
            Err(error) => {
                eprintln!("domain pack left out: {error}");
                continue;
            }
        };
        for (word, readings) in words.readings {
            let known = together.readings.entry(word).or_default();
            for reading in readings {
                if !known.contains(&reading) {
                    known.push(reading);
                }
            }
        }
        for (word, count) in words.occ {
            let known = together.occ.entry(word).or_insert(0);
            *known = count.max(*known);
        }
    }
    together
}

// ---------------------------------------------------------------- which are on

/// The ids of the packs turned on in the settings, none by default.
pub fn enabled_packs(paths: &PackPaths) -> Result<Vec<String>, PackError> {
    Ok(Config::load(&paths.config)?.enabled_pack_ids())
}

fn write_enabled_packs(paths: &PackPaths, ids: Vec<String>) -> Result<(), PackError> {
    let mut seen = HashSet::new();
    let unique = ids.into_iter().filter(|id| seen.insert(id.clone()));
    let ids = Value::Array(unique.map(Value::String).collect());
    Config::write_changes(&paths.config, [("enabled_packs".to_string(), Some(ids))])?;
    Ok(())
}

/// Turn one more pack on; an error if it does not exist.
pub fn enable_pack(paths: &PackPaths, id: &str) -> Result<(), PackError> {
    if !find_packs(paths).iter().any(|pack| pack.id == id) {
        return Err(no_such_packs(id));
    }
    let mut ids = enabled_packs(paths)?;
    ids.push(id.to_string());
    write_enabled_packs(paths, ids)
}

/// Turn one pack off, whether it is still installed or not.
pub fn disable_pack(paths: &PackPaths, id: &str) -> Result<(), PackError> {
    let mut ids = enabled_packs(paths)?;
    ids.retain(|other| other != id);
    write_enabled_packs(paths, ids)
}

/// Turn on exactly the packs `ids`; an error if one does not exist.
pub fn enable_packs<S: AsRef<str>>(paths: &PackPaths, ids: &[S]) -> Result<(), PackError> {
    check_installed(paths, ids)?;
    let ids = ids.iter().map(|id| id.as_ref().to_string()).collect();
    write_enabled_packs(paths, ids)
}

/// An error that names those of the packs `ids` that do not exist, if any.
pub fn check_installed<S: AsRef<str>>(paths: &PackPaths, ids: &[S]) -> Result<(), PackError> {
    let packs = find_packs(paths);
    let mut unknown: Vec<&str> = ids
        .iter()
        .map(AsRef::as_ref)
        .filter(|id| !packs.iter().any(|pack| pack.id == *id))
        .collect();
    unknown.sort_unstable();
    unknown.dedup();
    if unknown.is_empty() {
        Ok(())
    } else {
        Err(no_such_packs(&unknown.join(", ")))
    }
}

fn no_such_packs(ids: &str) -> PackError {
    PackError(format!("no such domain pack: {ids}"))
}

// ---------------------------------------------------------------- the user's own

/// Copy the pack in the folder `source` among the user's, replacing their
/// earlier one of the same id. Its count becomes the number of words the engine
/// takes. Returns the pack; it is not turned on.
pub fn import_pack(paths: &PackPaths, source: &Path) -> Result<Pack, PackError> {
    let pack = read_pack(source, false)?;
    let target = paths.user.join(&pack.id);
    if is_same_folder(source, &target) {
        return Err(PackError(format!(
            "{} is already where it would be imported to",
            source.display()
        )));
    }
    if paths.builtin.join(&pack.id).is_dir() {
        return Err(PackError(format!(
            "{} is a built-in pack; give yours another id",
            pack.id
        )));
    }
    let count = read_words(source)?.readings.len();
    if count == 0 {
        return Err(PackError(format!(
            "{} holds no usable word (two or more Traditional characters and their readings)",
            source.display()
        )));
    }
    let imported = Pack {
        count: count as i64,
        folder: target.clone(),
        ..pack
    };

    // Written aside and moved into place, so no reader sees half a pack.
    let staging = paths.user.join(format!(".{}.new", imported.id));
    delete_folder(&staging)
        .and_then(|()| create_private_folder(&staging))
        .map_err(cannot_be_changed(&staging))?;
    for name in [WORDS, COUNTS] {
        // Only the contents: a source that is read-only must not make this so.
        let contents =
            fs::read(source.join(name)).map_err(|e| cannot_be_read(&source.join(name), e))?;
        fs::write(staging.join(name), contents).map_err(cannot_be_changed(&staging))?;
    }
    write_meta(&staging, &imported)?;
    delete_folder(&target)
        .and_then(|()| fs::rename(&staging, &target))
        .map_err(cannot_be_changed(&target))?;
    Ok(imported)
}

fn is_same_folder(one: &Path, other: &Path) -> bool {
    match (one.canonicalize(), other.canonicalize()) {
        (Ok(one), Ok(other)) => one == other,
        _ => false, // one is not there
    }
}

fn create_private_folder(folder: &Path) -> io::Result<()> {
    if let Some(parent) = folder.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(folder)
}

/// Write the pack's `pack.json` in `folder`.
pub fn write_meta(folder: &Path, pack: &Pack) -> Result<(), PackError> {
    #[derive(Serialize)]
    struct Meta<'a> {
        id: &'a str,
        name: &'a str,
        description: &'a str,
        version: &'a str,
        count: i64,
    }
    let path = folder.join(META);
    let meta = Meta {
        id: &pack.id,
        name: &pack.name,
        description: &pack.description,
        version: &pack.version,
        count: pack.count,
    };
    serde_json::to_string_pretty(&meta)
        .map_err(io::Error::from)
        .and_then(|text| fs::write(&path, text + "\n"))
        .map_err(cannot_be_changed(&path))
}

/// Turn a pack of the user's own off and delete it; a built-in one can only be
/// turned off.
pub fn remove_pack(paths: &PackPaths, id: &str) -> Result<(), PackError> {
    let folder = paths.user.join(id);
    if !is_pack_id(id) || folder.symlink_metadata().is_err() {
        if find_packs(paths).iter().any(|pack| pack.id == id) {
            return Err(PackError(format!(
                "{id} is a built-in pack: disable it instead"
            )));
        }
        return Err(no_such_packs(id));
    }
    disable_pack(paths, id)?;
    delete_folder(&folder).map_err(cannot_be_changed(&folder))
}

/// Delete a pack's folder, if there; of a link, only the link.
fn delete_folder(folder: &Path) -> io::Result<()> {
    match folder.symlink_metadata() {
        Ok(found) if found.is_symlink() => fs::remove_file(folder),
        Ok(_) => fs::remove_dir_all(folder),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod tests;
