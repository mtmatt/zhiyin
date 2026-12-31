//! What the tests against the Python engine share: where its data and Python
//! live, hex float-bit formatting, and a temporary folder cleaned up on drop.

#![allow(dead_code)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};

/// A float as the trace scripts write it: the digits of its bits.
pub fn bits(number: f64) -> String {
    format!("{:016x}", number.to_bits())
}

/// What a trace script needs.
pub struct Sources {
    /// The folder with the lexicon's text files.
    pub data: PathBuf,
    /// A Python that can import the engine.
    pub python: PathBuf,
}

/// `ZHIYIN_DATA` and `ZHIYIN_PYTHON`, else `data/` and `.venv` of this checkout or
/// of the main one, for a worktree. Without either, says so and returns None.
pub fn find_sources() -> Option<Sources> {
    let Some(data) = find_data() else {
        eprintln!("skipped: the lexicon data is not installed");
        return None;
    };
    let python = env::var_os("ZHIYIN_PYTHON")
        .map(PathBuf::from)
        .or_else(|| find_in_checkouts(".venv/bin/python"));
    let Some(python) = python else {
        eprintln!("skipped: there is no Python environment for the engine");
        return None;
    };
    Some(Sources { data, python })
}

/// This checkout and, if it is a worktree, the main one.
fn checkouts() -> Vec<PathBuf> {
    let here = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let git = Command::new("git")
        .arg("-C")
        .arg(&here)
        .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
        .output();
    let main = git
        .ok()
        .and_then(|found| String::from_utf8(found.stdout).ok())
        .and_then(|folder| Some(Path::new(folder.trim()).parent()?.to_path_buf()));
    [here].into_iter().chain(main).collect()
}

/// The path in the first checkout that has it.
fn find_in_checkouts(path: &str) -> Option<PathBuf> {
    checkouts()
        .into_iter()
        .map(|checkout| checkout.join(path))
        .find(|found| found.exists())
}

/// The folder with the lexicon's text files.
fn find_data() -> Option<PathBuf> {
    if let Some(data) = env::var_os("ZHIYIN_DATA") {
        return Some(PathBuf::from(data));
    }
    let base = find_in_checkouts("data/mcbopomofo/phrase.occ")?;
    Some(base.ancestors().nth(2)?.to_path_buf())
}

/// The Python engine, as the tests can run it.
pub struct PythonEngine {
    pub data: PathBuf,
    python: PathBuf,
}

impl PythonEngine {
    /// `None`, and why, if its data or its Python is not installed.
    pub fn find() -> Option<Self> {
        let s = find_sources()?;
        Some(Self {
            data: s.data,
            python: s.python,
        })
    }

    /// Start a script of `tests/`.
    pub fn start(&self, script: &str, arguments: &[&Path]) -> Child {
        Command::new(&self.python)
            .arg(
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests")
                    .join(script),
            )
            .args(arguments)
            .env("ZHIYIN_DATA", &self.data)
            .spawn()
            .unwrap()
    }
}

/// A folder deleted when the test ends, however it does.
pub struct TempFolder(pub PathBuf);

impl TempFolder {
    pub fn new(name: &str) -> Self {
        let folder = env::temp_dir().join(format!("zhiyin_{name}_{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        Self(folder)
    }
}

impl Drop for TempFolder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
