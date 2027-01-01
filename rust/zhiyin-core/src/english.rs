//! English inside Chinese: user terms, multi-word / CLI / technical strings,
//! and word lists. Matches `zhiyin/engine/english.py` 1-for-1, plus
//! `Session.observe_context`, which learns the terms found here.
//!
//! Python's regular expressions are hand-written matchers here; they see ASCII
//! only (the keys typed), where `\d` and `isalpha()` mean the ASCII classes.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use crate::english_wordlist::COMMON_ENGLISH_WORDS;
use crate::reorder::syllable_prefixes;
use crate::tuning::Tuning;
use crate::zhuyin::{has_tone, is_cjk, is_tone, key_of, strip_tone};

/// The system word list [`load_english_dict`] reads by default.
pub const ENGLISH_DICT_PATH: &str = "/usr/share/dict/words";

/// Common English function words: never terms, even beside Chinese text.
#[rustfmt::skip]
pub static ENGLISH_STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "for", "from", "had",
    "has", "have", "he", "her", "his", "i", "if", "in", "into", "is", "it", "its", "me", "my", "no",
    "not", "of", "on", "or", "our", "she", "so", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "to", "too", "us", "was", "we", "were", "what", "when",
    "which", "who", "will", "with", "you", "your",
];

/// Modern dev, CLI, and conversational words missing from BSD /usr/share/dict/words
/// (and cross-platform vocabulary where that file is absent, as on Windows).
#[rustfmt::skip]
pub static DEV_ENGLISH_WORDS: &[&str] = &[
    "aarch64", "am", "amd64", "apache", "api", "app", "apps", "arent", "arg", "args", "arm",
    "arm64", "asap", "auth", "auto", "aux", "base64", "bash", "benchmark", "benchmarks", "bf16",
    "bin", "bisect", "blame", "bool", "branch", "branches", "brew", "btw", "build", "builds",
    "cache", "cant", "cargo", "cd", "checkout", "cherry", "chmod", "chown", "chr", "cli", "clone",
    "cls", "cmake", "cmd", "colab", "commit", "commits", "comp", "compose", "conda", "conf",
    "config", "configs", "const", "copy", "couldnt", "cp", "cpu", "cpus", "crate", "cron", "csie",
    "csv", "cuda", "curl", "daemon", "data", "db", "debug", "def", "del", "dep", "deps", "dest",
    "dev", "dict", "didnt", "diff", "dir", "dirs", "dist", "dmg", "doc", "docker", "docs", "doesnt",
    "dont", "download", "driver", "dst", "ecpay", "email", "env", "envs", "err", "eval", "evals",
    "exe", "exec", "exit", "exp", "ext", "fault", "feat", "fetch", "file", "files", "fix", "flag",
    "flags", "fmt", "fn", "folder", "forgot", "fp", "fp16", "fp32", "framework", "frontend", "func",
    "gb", "gcc", "gdb", "gen", "gguf", "gh", "git", "github", "gitlab", "go", "gpl", "gpt", "gpt4",
    "gpt4o", "gpu", "gpus", "grep", "gui", "gz", "hadnt", "hasnt", "havent", "head", "heres", "hey",
    "hf", "hi", "home", "host", "html", "htop", "http", "http2", "http3", "https", "hub", "ibus",
    "id", "idk", "ids", "idx", "image", "images", "ime", "img", "imo", "init", "install", "int",
    "int4", "int8", "io", "ip", "ipc", "ipv4", "ipv6", "isnt", "iter", "ive", "java", "js", "json",
    "jsonl", "jwt", "kb", "key", "keys", "kill", "kubectl", "kv", "lang", "latency", "launch", "ld",
    "lets", "lib", "libs", "linux", "llama", "llama3", "llm", "llms", "lmk", "local", "localhost",
    "lock", "log", "logs", "lora", "ls", "lsof", "mac", "macos", "main", "make", "max", "mb", "mcp",
    "md", "mem", "merge", "meta", "min", "mkdir", "ml", "mlx", "mode", "model", "models", "mp3",
    "mp4", "msg", "mv", "nano", "net", "next", "nginx", "node", "nope", "npm", "npx", "ntu", "null",
    "num", "nvim", "oauth", "oauth2", "obj", "oh", "ok", "onnx", "opt", "opts", "org", "origin",
    "orm", "os", "osx", "out", "overflow", "pack", "pacman", "param", "params", "password", "path",
    "paths", "pdf", "perf", "php", "pid", "pime", "pip", "pkg", "pkgs", "pkl", "plist", "pls",
    "plz", "png", "pnpm", "poc", "port", "ports", "pr", "prev", "proc", "prod", "proj", "proto",
    "prs", "ps", "pt", "pth", "pull", "puml", "push", "pwd", "py", "pytest", "python", "python3",
    "pytorch", "quant", "quantize", "qwen", "qwen2", "qwen3", "rb", "readme", "rebase", "release",
    "releases", "remote", "repo", "repos", "req", "reqs", "res", "reset", "restore", "rev", "rg",
    "rm", "root", "rpc", "rs", "rsync", "run", "runs", "rust", "rustup", "safetensors", "scp",
    "sdk", "sec", "sed", "seed", "segmentation", "self", "server", "servers", "service", "set",
    "settings", "sh", "sha", "sha256", "shell", "shirt", "shouldnt", "show", "silicon", "sim",
    "size", "skip", "so", "sock", "socket", "spec", "specs", "sql", "src", "ssh", "stack", "stash",
    "stat", "stats", "status", "std", "str", "struct", "sub", "submodule", "sudo", "swift",
    "swiftc", "switch", "sync", "sys", "systemctl", "tag", "tags", "tail", "tar", "task", "tasks",
    "tbh", "tcp", "temp", "terraform", "test", "testing", "tests", "thats", "theres", "theyre",
    "thx", "tired", "tls", "tmp", "tmux", "tok", "token", "tokens", "toml", "top", "torch", "touch",
    "train", "tree", "ts", "tsv", "tsx", "tty", "txt", "type", "types", "ubuntu", "ui", "uint",
    "uname", "undo", "unittest", "unix", "unzip", "up", "update", "uri", "url", "urls", "usr",
    "utf", "utf8", "util", "utils", "uv", "val", "var", "vars", "venv", "ver", "version", "vim",
    "vm", "vocab", "vscode", "wait", "warn", "wasm", "wasnt", "wav", "web", "web3", "webp",
    "werent", "weve", "wget", "whats", "wheel", "wheels", "wheres", "which", "whoami", "win",
    "windows", "wip", "wont", "work", "worktree", "wouldnt", "x64", "x86", "xcode", "xcodebuild",
    "xcrun", "xml", "xray", "xz", "yaml", "yarn", "yeah", "yep", "yml", "youre", "zhiyin", "zip",
    "zsh", "zst",
];

/// 1- and 2-letter words safe inside general space-separated English phrases
/// (excludes Zhuyin-colliding 2-letter tech tags like `vm` = ㄒㄩ, `rs` = ㄐㄋ).
#[rustfmt::skip]
pub static SHORT_PHRASE_WORDS: &[&str] = &[
    "a", "am", "an", "as", "at", "be", "by", "cd", "cp", "df", "do", "du", "gh", "go", "he", "hi",
    "i", "if", "im", "in", "is", "it", "ls", "me", "mv", "my", "no", "of", "oh", "ok", "on", "or",
    "ps", "rm", "so", "to", "up", "us", "uv", "vs", "we",
];

/// Single letters that start hyphenated English words (e-mail, x-ray, t-shirt, n-gram).
#[rustfmt::skip]
static HYPHEN_SINGLE_PREFIXES: &[&str] = &[
    "c", "e", "g", "k", "m", "n", "p", "s", "t", "u", "v", "x", "z",
];

/// Short alphanumeric tech tokens (avoids matching Zhuyin keys with tone/ㄢ digits
/// like rs55, am4, vm0).
#[rustfmt::skip]
static KNOWN_SHORT_ALNUM: &[&str] = &[
    "bf16", "ec2", "fp16", "fp32", "h264", "h265", "m1", "m2", "m3", "m4", "mp3", "mp4", "s3", "v1",
    "v2", "v3", "v4", "x64", "x86",
];

/// File extensions, archive formats, and common TLDs for dotted technical strings.
#[rustfmt::skip]
pub static KNOWN_EXTENSIONS: &[&str] = &[
    "ai", "app", "bash", "bat", "bin", "bz2", "cc", "cfg", "cjs", "cmd", "co", "com", "conf", "cpp",
    "cs", "css", "csv", "cxx", "dev", "dll", "dmg", "dylib", "edu", "env", "example", "exe", "fish",
    "flac", "gguf", "gif", "go", "gov", "gz", "h", "hk", "hpp", "htm", "html", "ico", "ini", "io",
    "java", "jp", "jpeg", "jpg", "js", "json", "jsonl", "jsx", "kt", "local", "lock", "log", "md",
    "me", "mjs", "mov", "mp3", "mp4", "net", "npy", "npz", "onnx", "org", "pdf", "php", "pkg",
    "pkl", "plist", "png", "ps1", "pt", "pth", "py", "rb", "rs", "rst", "safetensors", "scss",
    "service", "sh", "so", "sock", "sql", "svg", "swift", "tar", "tgz", "toml", "ts", "tsv", "tsx",
    "tw", "txt", "uk", "us", "wasm", "wav", "webp", "whl", "xml", "xz", "yaml", "yml", "zip", "zsh",
    "zst",
];

/// CLI command binaries (excludes ordinary English verbs like make/find/cat/head/echo).
#[rustfmt::skip]
static CLI_BINARIES: &[&str] = &[
    "apt", "bash", "brew", "cargo", "cd", "chmod", "chown", "clang", "cmake", "codesign", "conda",
    "cp", "curl", "df", "dnf", "docker", "gh", "git", "grep", "htop", "journalctl", "kubectl", "ln",
    "ls", "lsof", "mkdir", "mv", "nano", "npm", "npx", "nvim", "pacman", "pip", "pkgbuild", "pkill",
    "pnpm", "productbuild", "ps", "pwd", "python", "python3", "rg", "rm", "rsync", "rustup", "scp",
    "sed", "sh", "ssh", "sudo", "swiftc", "systemctl", "tar", "terraform", "tmux", "uname", "unzip",
    "uv", "vim", "wget", "whoami", "xcodebuild", "xcrun", "yarn", "zsh",
];

/// Words after which a final `cant` reads as "can't".
#[rustfmt::skip]
static CANT_SUBJECTS: &[&str] = &[
    "he", "i", "it", "she", "that", "there", "they", "we", "who", "you",
];

/// Words before which `i` reads as "I".
#[rustfmt::skip]
static I_FOLLOWERS: &[&str] = &[
    "actually", "agree", "already", "also", "always", "am", "believe", "bet", "can", "cant",
    "could", "couldnt", "did", "didnt", "do", "doesnt", "dont", "feel", "felt", "forget", "forgot",
    "guess", "had", "hadnt", "hate", "have", "havent", "hope", "just", "knew", "know", "like",
    "liked", "love", "loved", "may", "mean", "meant", "might", "must", "need", "needed", "never",
    "often", "only", "prefer", "really", "remember", "saw", "see", "shall", "should", "shouldnt",
    "still", "suppose", "think", "thought", "tried", "try", "understand", "use", "used", "usually",
    "want", "wanted", "was", "were", "will", "wish", "wonder", "wont", "would", "wouldnt",
];

/// What `SHORT_TECH_TOKENS` adds to [`SHORT_PHRASE_WORDS`]; see [`is_short_tech_token`].
#[rustfmt::skip]
static EXTRA_TECH_TOKENS: &[&str] = &[
    "cc", "ci", "cs", "db", "ec", "eg", "go", "h", "id", "ie", "io", "ip", "js", "kt", "kv", "ln",
    "md", "ml", "os", "pi", "pr", "py", "rb", "re", "rg", "rs", "s3", "sh", "ts", "ui", "vi", "vm",
    "xz",
];

/// Contractions safe to expand even at the end of an input.
const SAFE_END_CONTRACTIONS: &[(&str, &str)] = &[
    ("dont", "don't"),
    ("doesnt", "doesn't"),
    ("didnt", "didn't"),
    ("isnt", "isn't"),
    ("arent", "aren't"),
    ("wasnt", "wasn't"),
    ("werent", "weren't"),
    ("havent", "haven't"),
    ("hasnt", "hasn't"),
    ("hadnt", "hadn't"),
    ("wouldnt", "wouldn't"),
    ("couldnt", "couldn't"),
    ("shouldnt", "shouldn't"),
    ("wont", "won't"),
];

/// Contractions expanded once followed by a space (otherwise prefixes of
/// import/image/let/canter/etc.).
const PRE_SPACE_CONTRACTIONS: &[(&str, &str)] = &[
    ("im", "I'm"),
    ("ive", "I've"),
    ("cant", "can't"),
    ("thats", "that's"),
    ("whats", "what's"),
    ("heres", "here's"),
    ("theres", "there's"),
    ("wheres", "where's"),
    ("lets", "let's"),
    ("youre", "you're"),
    ("theyre", "they're"),
    ("weve", "we've"),
];

/// Words after which a final `i` reads as "I".
const I_LEADS: &[&str] = &["and", "but", "or", "so", "think", "guess", "hope", "know"];

/// Sorted words without duplicates.
type WordList = &'static [&'static str];

/// An immutable set of words: lists built into the program, searched where they are
/// (an iOS keyboard has no memory for a copy), and any others. Prefixes are looked up
/// as fast as words.
pub struct WordSet {
    built_in: &'static [WordList],
    others: SortedWords,
}

impl WordSet {
    pub fn new<'a>(words: impl IntoIterator<Item = &'a str>) -> Self {
        Self::with_others(&[], words)
    }

    const fn built_in(lists: &'static [WordList]) -> Self {
        Self {
            built_in: lists,
            others: SortedWords::EMPTY,
        }
    }

    /// `lists`, and those of `words` that are not in them.
    fn with_others<'a>(
        lists: &'static [WordList],
        words: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        let mut set = Self::built_in(lists);
        let others = words.into_iter().filter(|word| !set.contains(word));
        set.others = SortedWords::new(others);
        set
    }

    /// Every word once, sorted.
    #[cfg(test)]
    fn sorted(&self) -> Vec<&str> {
        let others = (0..self.others.len()).map(|i| self.others.word(i));
        let built_in = self.built_in.iter().copied().flatten().copied();
        let mut words: Vec<&str> = built_in.chain(others).collect();
        words.sort_unstable();
        words.dedup();
        words
    }

    pub fn contains(&self, word: &str) -> bool {
        let mut lists = self.built_in.iter();
        lists.any(|list| list.binary_search(&word).is_ok())
            || self.others.at_or_after(word) == Some(word)
    }

    /// Whether some word starts with `prefix`.
    pub fn has_prefix(&self, prefix: &str) -> bool {
        let first_in = |list: &WordList| {
            let place = list.partition_point(|&word| word < prefix);
            list.get(place).copied()
        };
        let mut firsts = self.built_in.iter().filter_map(first_in);
        firsts.any(|word| word.starts_with(prefix))
            || (self.others.at_or_after(prefix)).is_some_and(|word| word.starts_with(prefix))
    }
}

/// Words end to end in one buffer: the 200k+ of a system word list take about 3 MB,
/// a fifth of what a `HashSet` of them would.
struct SortedWords {
    text: String,
    /// Where each word ends in `text`.
    ends: Vec<u32>,
}

impl SortedWords {
    const EMPTY: Self = Self {
        text: String::new(),
        ends: Vec::new(),
    };

    fn new<'a>(words: impl IntoIterator<Item = &'a str>) -> Self {
        let mut found = Self::EMPTY;
        for word in words {
            found.push(word);
        }
        found.sorted()
    }

    /// Words pushed in any order, each once and in order.
    fn sorted(&self) -> Self {
        let mut order: Vec<u32> = (0..self.len() as u32).collect();
        order.sort_unstable_by_key(|&i| self.word(i as usize));
        order.dedup_by_key(|i| self.word(*i as usize));
        let words = || order.iter().map(|&i| self.word(i as usize));
        let mut sorted = Self {
            text: String::with_capacity(words().map(str::len).sum()),
            ends: Vec::with_capacity(order.len()),
        };
        for word in words() {
            sorted.push(word);
        }
        sorted
    }

    fn push(&mut self, word: &str) {
        self.text.push_str(word);
        let end = u32::try_from(self.text.len()).expect("a word list is under 4 GiB");
        self.ends.push(end);
    }

    fn len(&self) -> usize {
        self.ends.len()
    }

    fn word(&self, i: usize) -> &str {
        let start = if i == 0 { 0 } else { self.ends[i - 1] };
        &self.text[start as usize..self.ends[i] as usize]
    }

    /// The first word not before `target`.
    fn at_or_after(&self, target: &str) -> Option<&str> {
        let (mut low, mut high) = (0, self.len());
        while low < high {
            let mid = low + (high - low) / 2;
            if self.word(mid) < target {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        (low < self.len()).then(|| self.word(low))
    }
}

static BASE_WORDS: &[WordList] = &[COMMON_ENGLISH_WORDS, DEV_ENGLISH_WORDS, ENGLISH_STOPWORDS];

/// Clean curated vocabulary for multi-word phrase matching (avoids archaic
/// 3-letter system word list entries like `gup`, `uru`, `cel`).
pub static PHRASE_BASE_WORDS: WordSet = WordSet::built_in(BASE_WORDS);

/// `_SORTED_PHRASE_WORDS`, for prefixes inside phrases.
static PHRASE_WORDS: WordSet = WordSet::built_in(&[
    COMMON_ENGLISH_WORDS,
    DEV_ENGLISH_WORDS,
    ENGLISH_STOPWORDS,
    SHORT_PHRASE_WORDS,
]);

/// `_SORTED_TECH_WORDS`, for prefixes inside technical strings.
pub static TECH_WORDS: WordSet = WordSet::built_in(&[
    COMMON_ENGLISH_WORDS,
    DEV_ENGLISH_WORDS,
    ENGLISH_STOPWORDS,
    SHORT_PHRASE_WORDS,
    EXTRA_TECH_TOKENS,
]);

/// `SHORT_TECH_TOKENS`: 1- and 2-letter tokens allowed inside slash/dot/hyphen
/// compounds or CLI arguments.
pub fn is_short_tech_token(token: &str) -> bool {
    SHORT_PHRASE_WORDS.contains(&token) || EXTRA_TECH_TOKENS.contains(&token)
}

// ------------------------------------------------------------ the user's terms

/// `ENGLISH_WORD.fullmatch(text)`.
pub fn is_english_word(text: &str) -> bool {
    text.starts_with(|c: char| c.is_ascii_alphabetic())
        && text.bytes().all(|b| b.is_ascii_alphanumeric())
}

/// `ENGLISH_WORD.finditer(text)`: each word with the byte it starts at.
fn english_words(text: &str) -> impl Iterator<Item = (usize, &str)> {
    let mut from = 0;
    std::iter::from_fn(move || {
        let start = from + text[from..].find(|c: char| c.is_ascii_alphabetic())?;
        let rest = &text[start..];
        let len = rest
            .find(|c: char| !c.is_ascii_alphanumeric())
            .unwrap_or(rest.len());
        from = start + len;
        Some((start, &rest[..len]))
    })
}

/// English words in `text` that read as terms inside Chinese, each with the
/// byte it starts at.
///
/// A term sits right next to a Chinese character (spaces between allowed) on
/// at least one side, like Rust in 「我用 Rust 寫」; words inside an English
/// sentence are not terms. Stopwords and tokens over `max_len`
/// (`ENGLISH_MAX_LEN`) are left out.
pub fn english_terms(text: &str, max_len: usize) -> impl Iterator<Item = (usize, &str)> {
    let is_space = |c: char| matches!(c, ' ' | '\t' | '\u{3000}');
    english_words(text).filter(move |&(start, word)| {
        let is_term = (2..=max_len).contains(&word.len())
            && !ENGLISH_STOPWORDS.contains(&word.to_ascii_lowercase().as_str());
        let before = text[..start].trim_end_matches(is_space).chars().next_back();
        let after = text[start + word.len()..]
            .trim_start_matches(is_space)
            .chars()
            .next();
        is_term && (before.is_some_and(is_cjk) || after.is_some_and(is_cjk))
    })
}

/// The user's own English terms ([`english_vocabulary`]) in the messages at
/// `path` (JSON lines with a `text` each); none if there is no such file.
pub fn load_english(path: &Path, max_len: usize) -> io::Result<HashMap<String, String>> {
    #[derive(serde::Deserialize)]
    struct Message {
        text: String,
    }

    if !path.exists() {
        return Ok(HashMap::new());
    }
    let mut texts = Vec::new();
    for line in std::fs::read_to_string(path)?.lines() {
        texts.push(serde_json::from_str::<Message>(line)?.text);
    }
    Ok(english_vocabulary(
        texts.iter().map(String::as_str),
        max_len,
    ))
}

/// {lowercase: form to insert}: the terms (see [`english_terms`]) written at
/// least twice in `texts` (rust, kernel, DMA), in the casing used most, the
/// first used of equals; not general English.
pub fn english_vocabulary<'a>(
    texts: impl IntoIterator<Item = &'a str>,
    max_len: usize,
) -> HashMap<String, String> {
    let mut forms: HashMap<String, Vec<(&str, usize)>> = HashMap::new();
    for text in texts {
        for (_, word) in english_terms(text, max_len) {
            let counts = forms.entry(word.to_ascii_lowercase()).or_default();
            match counts.iter_mut().find(|(form, _)| *form == word) {
                Some((_, count)) => *count += 1,
                None => counts.push((word, 1)),
            }
        }
    }
    forms
        .into_iter()
        .filter(|(_, counts)| counts.iter().map(|&(_, n)| n).sum::<usize>() >= 2)
        .filter_map(|(low, counts)| {
            // Reversed, as max_by_key takes the last of equals.
            let (form, _) = counts.into_iter().rev().max_by_key(|&(_, n)| n)?;
            Some((low, form.to_string()))
        })
        .collect()
}

/// A word that reads as a name inside English text: a capital or digit past
/// its first letter (PyTorch, MLX, Qwen3), not just a sentence's capital (Use).
pub fn looks_like_term(word: &str) -> bool {
    word.chars()
        .skip(1)
        .any(|c| c.is_uppercase() || c.is_ascii_digit())
}

/// What an English term's occurrence is remembered by: a hash of it and the
/// characters before it, so the synced counts file holds no text.
pub fn occurrence_key(text: &str) -> String {
    sha256(text.as_bytes())[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// `OCCURRENCE_HASH.fullmatch(key)`: whether [`occurrence_key`] made it.
pub fn is_occurrence_key(key: &str) -> bool {
    key.len() == 16 && key.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// What [`observe_context`] needs of the session and its personal model.
pub trait TermMemory {
    /// `PersonalModel.first_sighting(key)`: true once per occurrence key.
    fn first_sighting(&mut self, key: &str) -> bool;

    /// `Session._take_typed(word)`: whether the word was typed recently and not
    /// yet seen in context; consumes it.
    fn take_typed(&mut self, word: &str) -> bool;

    /// `PersonalModel.learn_english(word)`.
    fn learn_english(&mut self, word: &str);
}

/// `Session.observe_context`: learn English terms from the text before the
/// cursor, each occurrence once.
///
/// An occurrence is identified by the term and the `OCCURRENCE_PREFIX`
/// characters before it, which stay the same as the user keeps typing after
/// it. In a full window, terms too close to its start are skipped (their
/// prefix shifts as the window slides), as is a term ending at the cursor (it
/// may be half typed). The first sighting of a term just typed is that same
/// occurrence, already counted. `cut`: whether the front end cut the text at
/// its window; `None` (unknown) judges by length.
pub fn observe_context(
    text: &str,
    cut: Option<bool>,
    tuning: &Tuning,
    memory: &mut impl TermMemory,
) {
    let text = strip_invisible(text);
    let full = cut.unwrap_or_else(|| text.chars().count() >= tuning.client_context_chars);
    let prefix_chars = tuning.occurrence_prefix;
    for (start, word) in english_terms(&text, tuning.english_max_len) {
        let end = start + word.len();
        // The byte the prefix starts at; None if fewer characters come before.
        let prefix_start = match prefix_chars {
            0 => Some(start),
            n => text[..start]
                .char_indices()
                .rev()
                .nth(n - 1)
                .map(|(i, _)| i),
        };
        if (full && prefix_start.is_none()) || end == text.len() {
            continue;
        }
        let key = occurrence_key(&text[prefix_start.unwrap_or(0)..end]);
        if memory.first_sighting(&key) && !memory.take_typed(word) {
            memory.learn_english(word);
        }
    }
}

/// `text` without the BOM and zero-width characters that Electron and Chromium
/// editors insert (`session.strip_invisible`).
pub fn strip_invisible(text: &str) -> String {
    text.chars()
        .filter(|c| !matches!(c, '\u{feff}' | '\u{200b}'..='\u{200d}' | '\u{2060}'))
        .collect()
}

/// SHA-256 (FIPS 180-4) of a short message; written out here, as one hash of a
/// few characters is no reason for another crate in the input method.
fn sha256(message: &[u8]) -> [u8; 32] {
    #[rustfmt::skip]
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut padded = message.to_vec();
    padded.push(0x80);
    padded.resize((message.len() + 9).next_multiple_of(64) - 8, 0);
    padded.extend((message.len() as u64 * 8).to_be_bytes());

    for block in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (word, bytes) in w.iter_mut().zip(block.as_chunks::<4>().0) {
            *word = u32::from_be_bytes(*bytes);
        }
        for i in 16..64 {
            let (a, b) = (w[i - 15], w[i - 2]);
            let s0 = a.rotate_right(7) ^ a.rotate_right(18) ^ (a >> 3);
            let s1 = b.rotate_right(17) ^ b.rotate_right(19) ^ (b >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for (k, w) in K.iter().zip(w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choice = (e & f) ^ (!e & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(choice)
                .wrapping_add(*k)
                .wrapping_add(w);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            (h, g, f, e) = (g, f, e, d.wrapping_add(t1));
            (d, c, b, a) = (c, b, a, t1.wrapping_add(s0).wrapping_add(majority));
        }
        for (total, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *total = total.wrapping_add(value);
        }
    }
    let mut digest = [0; 32];
    for (out, word) in digest.as_chunks_mut::<4>().0.iter_mut().zip(state) {
        *out = word.to_be_bytes();
    }
    digest
}

// ------------------------------------------------------------ general English

/// Lowercase 3+ letter ASCII English words for the single-word forgotten-mode
/// fallback: the bundled word lists, and those of the system word list at
/// `path` ([`ENGLISH_DICT_PATH`] by default, which iOS has not) when present.
/// Read once per path.
pub fn load_english_dict(path: Option<&Path>) -> Arc<WordSet> {
    static CACHE: LazyLock<Mutex<HashMap<std::path::PathBuf, Arc<WordSet>>>> =
        LazyLock::new(Mutex::default);

    if cfg!(target_os = "ios") && path.is_none() {
        return bundled_english_dict();
    }
    let path = path.unwrap_or(Path::new(ENGLISH_DICT_PATH));
    let mut cache = CACHE.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(words) = cache.get(path) {
        return Arc::clone(words);
    }
    let words = Arc::new(match File::open(path) {
        Ok(file) => with_word_list(BufReader::new(file)),
        Err(_) => WordSet::built_in(BASE_WORDS),
    });
    cache.insert(path.to_path_buf(), Arc::clone(&words));
    words
}

/// [`load_english_dict`] without the system's words, which take 3 MB: for where
/// memory is short.
pub fn bundled_english_dict() -> Arc<WordSet> {
    Arc::new(WordSet::built_in(BASE_WORDS))
}

/// The bundled words, and those of `list`, one a line; up to where it cannot be read.
fn with_word_list(mut list: impl BufRead) -> WordSet {
    let bundled = WordSet::built_in(BASE_WORDS);
    let mut others = SortedWords::EMPTY;
    let mut line = Vec::new();
    while list.read_until(b'\n', &mut line).is_ok_and(|read| read > 0) {
        // Invalid UTF-8 is dropped, as by Python's errors="ignore".
        let text: String = line.utf8_chunks().map(|chunk| chunk.valid()).collect();
        for word in text.split(['\n', '\r']).map(str::trim) {
            // Skip capitalized 3-letter proper/archaic entries of BSD web2 (Uru, Ber, Cro).
            let is_long_enough = word.len() >= 4
                || (word.len() == 3 && word.bytes().all(|b| b.is_ascii_lowercase()));
            if is_long_enough && word.bytes().all(|b| b.is_ascii_alphabetic()) {
                let word = word.to_ascii_lowercase();
                if !bundled.contains(&word) {
                    others.push(&word);
                }
            }
        }
        line.clear();
    }
    WordSet {
        others: others.sorted(),
        ..bundled
    }
}

/// The letters of `[a-z]{3,}\d{1,4}[a-z]?` (gpt4o, qwen3), if `w` is one.
fn alnum_stem(w: &str) -> Option<&str> {
    let body = w
        .strip_suffix(|c: char| c.is_ascii_lowercase())
        .unwrap_or(w);
    let stem = body.trim_end_matches(|c: char| c.is_ascii_digit());
    let digits = body.len() - stem.len();
    let is_stem = stem.len() >= 3 && stem.bytes().all(|b| b.is_ascii_lowercase());
    (is_stem && (1..=4).contains(&digits)).then_some(stem)
}

/// True if lowercase `w` is a known English/dev word or regular inflection.
///
/// `is_user_term` stands for `in user_terms`; `allow_tech_short` also takes the
/// 1- and 2-letter tokens of [`is_short_tech_token`].
pub fn is_known_english_word(
    w: &str,
    words: &WordSet,
    is_user_term: impl Fn(&str) -> bool,
    allow_tech_short: bool,
) -> bool {
    if w.is_empty() {
        return false;
    }
    if is_user_term(w) {
        return true;
    }
    // The word lists are ASCII, and so is every inflection of their words.
    if !w.is_ascii() {
        return false;
    }
    let n = w.len();
    if n <= 2 {
        return SHORT_PHRASE_WORDS.contains(&w) || (allow_tech_short && is_short_tech_token(w));
    }
    if words.contains(w) || KNOWN_SHORT_ALNUM.contains(&w) {
        return true;
    }
    if let Some(stem) = alnum_stem(w) {
        return words.contains(stem) || is_user_term(stem);
    }
    if !w.bytes().all(|b| b.is_ascii_alphabetic()) {
        return false;
    }
    let known_without = |suffix: &str| w.strip_suffix(suffix).is_some_and(|s| words.contains(s));
    let known_with = |suffix: &str, ending: &str| {
        w.strip_suffix(suffix)
            .is_some_and(|s| words.contains(&format!("{s}{ending}")))
    };
    // stopping -> stop
    let known_undoubled = || {
        w.strip_suffix("ing").is_some_and(|s| {
            let b = s.as_bytes();
            b.len() >= 3 && b[b.len() - 1] == b[b.len() - 2] && words.contains(&s[..s.len() - 1])
        })
    };
    (n >= 4 && (known_without("s") || known_without("es") || known_with("ies", "y")))
        || (n >= 5
            && (known_without("ed")
                || known_with("ed", "e")
                || known_with("ied", "y")
                || known_without("ing")
                || known_with("ing", "e")
                || known_undoubled()
                || known_without("ly")
                || known_without("er")
                || known_with("er", "e")))
}

// ------------------------------------------------------------ English typed as Zhuyin

/// The user's own terms: `engine.english` and `engine.personal.english`.
pub trait UserTerms {
    /// Whether lowercase `low` is one, however few its sightings.
    fn contains(&self, low: &str) -> bool;

    /// Whether some term starts with `prefix`.
    fn has_prefix(&self, prefix: &str) -> bool;

    /// `engine.english.get(low) or engine.personal.english_form(low)`: the form
    /// to insert.
    fn form(&self, low: &str) -> Option<String>;
}

/// `{lowercase: form}`, as [`load_english`] returns.
impl UserTerms for HashMap<String, String> {
    fn contains(&self, low: &str) -> bool {
        self.contains_key(low)
    }

    fn has_prefix(&self, prefix: &str) -> bool {
        self.keys().any(|low| low.starts_with(prefix))
    }

    fn form(&self, low: &str) -> Option<String> {
        self.get(low).cloned()
    }
}

/// `_lexicon_syllable_tables`: rebuilt when packs change the readings.
pub struct EnglishSyllables {
    /// Every syllable of every reading, with its tone.
    toned: HashSet<String>,
    /// Every prefix of the toneless syllables, themselves included.
    prefixes: HashSet<String>,
}

impl EnglishSyllables {
    /// `toned`: every syllable of every reading in `lexicon.readings`.
    /// `syllables`: `lexicon.syllables`.
    pub fn new<'a>(
        toned: impl IntoIterator<Item = &'a str>,
        syllables: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        Self {
            toned: toned.into_iter().map(str::to_string).collect(),
            prefixes: syllable_prefixes(syllables),
        }
    }
}

/// What english.py reads of `Lexicon`.
pub trait EnglishLexicon {
    /// `lexicon.syllables`: every toneless syllable a character is read as.
    fn syllables(&self) -> &HashSet<String>;

    /// `_lexicon_syllable_tables(lexicon)`.
    fn english_syllables(&self) -> &EnglishSyllables;
}

/// True if `symbols` has a cost-0 Zhuyin segmentation where every non-final
/// group is a complete Mandarin syllable (carrying a valid tone when toned
/// input is used) and the final group is a valid Mandarin syllable prefix.
fn is_plausible_zhuyin(
    symbols: &[char],
    splits: &[(Vec<String>, i32)],
    lexicon: &impl EnglishLexicon,
) -> bool {
    let toned = has_tone(symbols);
    let tables = lexicon.english_syllables();
    let ends_in_tone = |g: &str| g.ends_with(is_tone);
    splits
        .iter()
        .filter(|(_, cost)| *cost == 0)
        .any(|(groups, _)| {
            let Some((last, whole)) = groups.split_last() else {
                return false;
            };
            let whole_fit = if toned {
                // Every tone-bearing group must be an actual toned syllable (ㄕㄟˉ
                // is none, because 誰 is ㄕㄟˊ).
                whole
                    .iter()
                    .all(|g| ends_in_tone(g) && tables.toned.contains(g))
                    && (!ends_in_tone(last) || tables.toned.contains(last))
            } else {
                whole.iter().all(|g| lexicon.syllables().contains(g))
            };
            whole_fit && tables.prefixes.contains(strip_tone(last))
        })
}

/// Hand-written equivalents of english.py's regular expressions. Each takes
/// ASCII text and matches it whole.
mod pattern {
    fn all_in(s: &str, extra: &[u8]) -> bool {
        s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || extra.contains(&b))
    }

    pub fn digits(s: &str) -> bool {
        !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
    }

    /// `[a-z][a-z0-9{extra}]*`
    pub fn name(s: &str, extra: &[u8]) -> bool {
        s.starts_with(|c: char| c.is_ascii_lowercase()) && all_in(s, extra)
    }

    /// `[a-z][a-z0-9{extra}]*(?:{sep}[a-z0-9{extra}]+)+`; `sep` is not in `extra`.
    pub fn compound(s: &str, sep: char, extra: &[u8]) -> bool {
        compound_start(s, sep, extra) && s.split(sep).all(|part| !part.is_empty())
    }

    /// `[a-z][a-z0-9{extra}]*(?:{sep}[a-z0-9{extra}]*)+`; `sep` is not in `extra`.
    pub fn compound_start(s: &str, sep: char, extra: &[u8]) -> bool {
        s.split_once(sep).is_some_and(|(head, rest)| {
            name(head, extra) && rest.split(sep).all(|part| all_in(part, extra))
        })
    }

    /// `\d+[0-9.]*`
    pub fn dotted_number_start(s: &str) -> bool {
        s.starts_with(|c: char| c.is_ascii_digit())
            && s.bytes().all(|b| b.is_ascii_digit() || b == b'.')
    }

    /// `\d+(?:\.\d+)*`
    pub fn dotted_number(s: &str) -> bool {
        s.split('.').all(digits)
    }

    /// `\d+(?:\.\d+)*[a-z]?`
    pub fn number_with_suffix(s: &str) -> bool {
        dotted_number(
            s.strip_suffix(|c: char| c.is_ascii_lowercase())
                .unwrap_or(s),
        )
    }

    /// `\d+[0-9.a-z]*`
    pub fn number_start(s: &str) -> bool {
        s.starts_with(|c: char| c.is_ascii_digit()) && all_in(s, b".")
    }

    /// `--?[a-z][a-z0-9-]*`
    pub fn cli_flag(s: &str) -> bool {
        s.strip_prefix('-')
            .is_some_and(|rest| name(rest.strip_prefix('-').unwrap_or(rest), b"-"))
    }

    /// `--?[a-z0-9-]*`
    pub fn cli_flag_start(s: &str) -> bool {
        s.strip_prefix('-').is_some_and(|rest| all_in(rest, b"-"))
    }

    /// `v\d+(?:\.\d+)+[a-z0-9-]*`
    pub fn version(s: &str) -> bool {
        s.strip_prefix('v')
            .and_then(|rest| rest.rsplit_once('.'))
            .is_some_and(|(head, last)| {
                dotted_number(head)
                    && last.starts_with(|c: char| c.is_ascii_digit())
                    && all_in(last, b"-")
            })
    }

    /// `v\d+\.[0-9.a-z-]*`
    pub fn version_start(s: &str) -> bool {
        version_tail(s).is_some()
    }

    /// `v\d+\.[0-9][0-9.a-z-]*`
    pub fn version_with_minor(s: &str) -> bool {
        version_tail(s).is_some_and(|tail| tail.starts_with(|c: char| c.is_ascii_digit()))
    }

    fn version_tail(s: &str) -> Option<&str> {
        let (major, tail) = s.strip_prefix('v')?.split_once('.')?;
        (digits(major) && all_in(tail, b".-")).then_some(tail)
    }

    /// `[a-z]/[a-z]`
    pub fn letter_pair(s: &str) -> bool {
        matches!(s.as_bytes(), [a, b'/', b] if a.is_ascii_lowercase() && b.is_ascii_lowercase())
    }

    /// `\.?/[a-z][a-z0-9._/-]*|[a-z][a-z0-9._-]*(?:/[a-z0-9._-]+)+`
    pub fn path(s: &str) -> bool {
        match after_root(s) {
            Some(rest) => name(rest, b"._/-"),
            None => compound(s, '/', b"._-"),
        }
    }

    /// `\.?/[a-z0-9._/-]*|[a-z][a-z0-9._-]*(?:/[a-z0-9._-]*)+`
    pub fn path_start(s: &str) -> bool {
        match after_root(s) {
            Some(rest) => all_in(rest, b"._/-"),
            None => compound_start(s, '/', b"._-"),
        }
    }

    /// What follows a leading `/` or `./`.
    pub fn after_root(s: &str) -> Option<&str> {
        s.strip_prefix('/').or_else(|| s.strip_prefix("./"))
    }
}

/// The parts of `s` before its last `sep`, and what follows it.
fn split_last_part(s: &str, sep: char) -> (Vec<&str>, &str) {
    match s.rsplit_once(sep) {
        Some((before, last)) => (before.split(sep).collect(), last),
        None => (Vec::new(), s),
    }
}

/// Where a token stands, which decides what it may be.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    /// The first of a space-separated phrase: never a number, nor a short tech
    /// token that reads as Zhuyin (vm = ㄒㄩ).
    PhraseStart,
    /// Later in a phrase: also a number or a short tech token.
    InPhrase,
    /// A part of a slash compound typed without spaces.
    InCompound,
}

/// Judges the tokens of a phrase or compound: whether one is English as it is
/// (done), or may become so with more keys (live).
struct Tokens<'a, T> {
    terms: &'a T,
}

impl<T: UserTerms> Tokens<'_, T> {
    fn is_word(&self, w: &str, tech_short: bool) -> bool {
        is_known_english_word(
            w,
            &PHRASE_BASE_WORDS,
            |t| self.terms.contains(t),
            tech_short,
        )
    }

    fn is_word_start(&self, w: &str, tech_short: bool) -> bool {
        let table = if tech_short {
            &TECH_WORDS
        } else {
            &PHRASE_WORDS
        };
        !w.is_empty()
            && (table.has_prefix(w) || self.is_word(w, tech_short) || self.terms.has_prefix(w))
    }

    fn is_word_or_extension(&self, s: &str) -> bool {
        self.is_word(s, true) || is_extension(s)
    }

    fn is_word_or_number(&self, s: &str) -> bool {
        self.is_word(s, true) || pattern::number_with_suffix(s)
    }

    fn is_done(&self, tok: &str, place: Place) -> bool {
        if tok.is_empty() {
            return false;
        }
        if self.is_word(tok, place != Place::PhraseStart) {
            return true;
        }
        if place != Place::InCompound {
            if tok == ".." {
                return true;
            }
            if let Some(rest) = tok.strip_prefix("../") {
                return rest.is_empty() || self.is_done(rest, Place::InPhrase);
            }
            if pattern::letter_pair(tok)
                || pattern::cli_flag(tok)
                || (place == Place::InPhrase && pattern::dotted_number(tok))
            {
                return true;
            }
        }
        if pattern::version(tok) {
            return true;
        }
        if pattern::path(tok) {
            let mut segs = tok
                .trim_start_matches('.')
                .split('/')
                .filter(|s| !s.is_empty())
                .peekable();
            return segs.peek().is_some() && segs.all(|s| self.is_path_segment(s));
        }
        if pattern::compound(tok, '.', b"_-") {
            let segs: Vec<&str> = tok.split('.').collect();
            return is_domain(&segs)
                || (self.is_word(segs[0], true)
                    && segs[1..]
                        .iter()
                        .all(|s| self.is_word_or_extension(s) || *s == "c"));
        }
        if pattern::compound(tok, '-', b".") {
            let segs: Vec<&str> = tok.split('-').collect();
            let head_ok = self.is_word(segs[0], true)
                || (is_single_prefix(&segs[..segs.len() - 1])
                    && segs[1].len() >= 3
                    && self.is_word(segs[1], false));
            return head_ok && segs[1..].iter().all(|s| self.is_word_or_number(s));
        }
        false
    }

    fn is_path_segment(&self, seg: &str) -> bool {
        self.is_word(seg, true)
            || pattern::version(seg)
            || (seg.contains('.')
                && seg
                    .split('.')
                    .filter(|p| !p.is_empty())
                    .all(|p| self.is_word_or_extension(p) || p == "c" || pattern::digits(p)))
            || (seg.contains('-') && self.is_done(seg, Place::InCompound))
    }

    /// `place` is where the last token typed stands, so never `PhraseStart`.
    fn is_live(&self, tok: &str, place: Place) -> bool {
        let in_phrase = place == Place::InPhrase;
        if tok.is_empty() || self.is_done(tok, place) || self.is_word_start(tok, in_phrase) {
            return true;
        }
        if in_phrase
            && (matches!(tok, "/" | "./" | "." | ".." | "../")
                || pattern::cli_flag_start(tok)
                || pattern::dotted_number_start(tok))
        {
            return true;
        }
        if pattern::version_start(tok) {
            return true;
        }
        if pattern::path_start(tok) {
            let (done, last) = split_last_part(pattern::after_root(tok).unwrap_or(tok), '/');
            return done.iter().all(|s| self.is_done(s, Place::InPhrase))
                && self.is_live(last, Place::InPhrase);
        }
        if pattern::compound_start(tok, '.', b"_-") {
            let (done, last) = split_last_part(tok, '.');
            if done.len() >= 2
                && done.iter().all(|s| is_domain_label(s))
                && (last.is_empty() || is_extension_start(last) || pattern::name(last, b"_-"))
            {
                return true;
            }
            return self.is_word(done[0], true)
                && done[1..].iter().all(|s| self.is_word_or_extension(s))
                && (last.is_empty() || is_extension_start(last) || self.is_word_start(last, true));
        }
        if pattern::compound_start(tok, '-', b".") {
            let (done, last) = split_last_part(tok, '-');
            if !self.is_word(done[0], true) {
                return is_single_prefix(&done)
                    && last.len() >= 2
                    && self.is_word_start(last, false);
            }
            return done[1..].iter().all(|s| self.is_word_or_number(s))
                && (last.is_empty()
                    || self.is_word_start(last, true)
                    || pattern::number_start(last));
        }
        false
    }
}

fn is_extension(s: &str) -> bool {
    KNOWN_EXTENSIONS.contains(&s)
}

/// `s in _EXT_PREFIXES`.
fn is_extension_start(s: &str) -> bool {
    !s.is_empty() && (s == "c" || KNOWN_EXTENSIONS.iter().any(|e| e.starts_with(s)))
}

/// `[a-z][a-z0-9_-]+`
fn is_domain_label(s: &str) -> bool {
    s.len() >= 2 && pattern::name(s, b"_-")
}

/// meow2.csie.ntu.edu.tw: three or more labels, the last a known TLD.
fn is_domain(segs: &[&str]) -> bool {
    segs.len() >= 3
        && segs.iter().all(|s| is_domain_label(s))
        && segs.last().is_some_and(|s| is_extension(s))
}

/// Whether the parts before the last are one letter, as in e-mail, x-ray, t-shirt.
fn is_single_prefix(before_last: &[&str]) -> bool {
    matches!(before_last, [letter] if HYPHEN_SINGLE_PREFIXES.contains(letter))
}

/// True when the space-separated `parts` should stay exact lowercase as a CLI command.
fn looks_like_cli_command(parts: &[&str]) -> bool {
    CLI_BINARIES.contains(&parts[0])
        || parts[1..].iter().any(|tok| {
            tok.starts_with(['-', '/'])
                || tok.starts_with("./")
                || *tok == ".."
                || (tok.contains('/') && !pattern::letter_pair(tok))
                || (tok.contains('.') && !pattern::digits(&tok.replace('.', "")))
        })
}

fn expansion(table: &[(&'static str, &'static str)], word: &str) -> Option<&'static str> {
    table
        .iter()
        .find(|(short, _)| *short == word)
        .map(|&(_, long)| long)
}

/// `[(text, cost), ...]` for an unambiguous space-separated English phrase or CLI
/// command: with the capitals and apostrophes the user left out, then as typed.
fn format_english_candidates(raw: &str, terms: &impl UserTerms) -> Vec<(String, f64)> {
    let parts: Vec<&str> = raw.split(' ').collect();
    if looks_like_cli_command(&parts) {
        return vec![(raw.to_string(), -1.0)];
    }
    let form_of = |idx: usize, tok: &str| -> String {
        let is_last = idx + 1 == parts.len();
        let prev = if idx > 0 { parts[idx - 1] } else { "" };
        let next = parts.get(idx + 1).copied().unwrap_or("");
        let is_pronoun = tok == "i"
            && ((idx == 0 && !is_last)
                || I_FOLLOWERS.contains(&next)
                || (is_last && I_LEADS.contains(&prev)));
        if is_pronoun {
            return "I".to_string();
        }
        if tok == "cant" && CANT_SUBJECTS.contains(&prev) {
            return "can't".to_string();
        }
        let pre_space = if is_last {
            None
        } else {
            expansion(PRE_SPACE_CONTRACTIONS, tok)
        };
        pre_space
            .or_else(|| expansion(SAFE_END_CONTRACTIONS, tok))
            .map(str::to_string)
            .or_else(|| terms.form(tok))
            .unwrap_or_else(|| tok.to_string())
    };
    let smart: Vec<String> = parts
        .iter()
        .enumerate()
        .map(|(idx, tok)| form_of(idx, tok))
        .collect();
    let smart = smart.join(" ");
    if smart == raw {
        vec![(smart, -1.0)]
    } else {
        vec![(smart, -1.0), (raw.to_string(), -0.5)]
    }
}

/// Detect unambiguous blind-typed multi-word English phrases, CLI commands,
/// and hyphen/slash/dot technical strings from Dachen `symbols`, split as
/// `splits` (the candidate search's, made with `valid_groups`).
///
/// `has_lexicon_word` is true when a single Chinese lexicon word or learned
/// phrase already matches `symbols` (exact or partial abbreviation, cost <= 1).
/// Returns `[(candidate, cost), ...]`, empty when `symbols` is not clearly
/// English.
pub fn match_english_string<T: UserTerms>(
    terms: &T,
    lexicon: &impl EnglishLexicon,
    tuning: &Tuning,
    symbols: &[char],
    splits: &[(Vec<String>, i32)],
    has_lexicon_word: bool,
) -> Vec<(String, f64)> {
    let Some(raw) = symbols
        .iter()
        .map(|&s| key_of(s))
        .collect::<Option<String>>()
    else {
        return Vec::new();
    };
    if raw.is_empty() || raw.contains([',', ';']) || raw.starts_with(' ') || raw.contains("  ") {
        return Vec::new();
    }
    let tokens = Tokens { terms };
    let plausible_zhuyin = || is_plausible_zhuyin(symbols, splits, lexicon);
    let as_typed = |is_english: bool| {
        if is_english {
            vec![(raw.clone(), -1.0)]
        } else {
            Vec::new()
        }
    };

    // A single word of 5+ letters (localhost) that is no plausible Zhuyin.
    if raw.bytes().all(|b| b.is_ascii_alphabetic()) {
        let is_english = tuning.english_fallback
            && raw.len() >= 5
            && !has_lexicon_word
            && tokens.is_word(&raw, false)
            && !plausible_zhuyin();
        if !is_english {
            return Vec::new();
        }
        return vec![(terms.form(&raw).unwrap_or(raw), -1.0)];
    }

    if !raw.contains([' ', '-', '/', '.']) {
        return Vec::new();
    }

    // 1) Space-separated multi-word English phrase or CLI command.
    if raw.contains(' ') {
        let is_english = !has_lexicon_word
            && is_english_phrase(&raw, &tokens)
            && !(has_tone(symbols) && plausible_zhuyin());
        return if is_english {
            format_english_candidates(&raw, terms)
        } else {
            Vec::new()
        };
    }

    // 2) Leading filesystem path (/opt/zhiyin, ./install.sh) or long CLI flag
    // (--cask): `--` is ㄦㄦ in Dachen, never valid Chinese.
    if let Some(body) = pattern::after_root(&raw) {
        return as_typed(pattern::name(body, b"._/-"));
    }
    if tuning.context_english_boost && raw.starts_with("--") {
        return as_typed(raw.len() >= 4 && pattern::name(&raw[2..], b"-"));
    }
    if has_lexicon_word {
        return Vec::new();
    }

    // 3) Version tag: v0.2.1
    if pattern::version_with_minor(&raw) {
        return as_typed(true);
    }
    let plausible = plausible_zhuyin();
    if raw.contains('.') && !raw.contains(['/', '-']) {
        as_typed(is_dotted_name(&raw, &tokens, plausible))
    } else if raw.contains('/') {
        as_typed(is_slash_compound(&raw, &tokens, plausible))
    } else {
        as_typed(!plausible && is_hyphenated(&raw, &tokens))
    }
}

/// Whether space-separated `raw` is an English phrase or CLI command, its last
/// token perhaps unfinished.
fn is_english_phrase<T: UserTerms>(raw: &str, tokens: &Tokens<T>) -> bool {
    let (completed, last) = split_last_part(raw, ' ');
    let first = completed[0];
    // Never a bare digit first (Zhuyin `5 2` = 知道, `0 f` = 安全, `28 q` = 搭配).
    if !first.starts_with(|c: char| c.is_ascii_alphabetic()) && pattern::after_root(first).is_none()
    {
        return false;
    }
    // `up ` is ㄧㄣˉ (因/音): only `up to` and `up and` start a phrase.
    if first == "up" && !matches!(completed.get(1).copied().unwrap_or(last), "to" | "and") {
        return false;
    }
    // `rm ` is ㄐㄩˉ (居): before a 3+ char word is typed, require a flag or path.
    if first == "rm" && completed.len() == 1 && !last.starts_with(['-', '/', '.']) && last.len() < 3
    {
        return false;
    }
    // The first token is a phrase word or CLI binary; later ones may be numbers.
    if !tokens.is_done(first, Place::PhraseStart)
        || !completed[1..]
            .iter()
            .all(|t| tokens.is_done(t, Place::InPhrase))
        || !tokens.is_live(last, Place::InPhrase)
    {
        return false;
    }
    // Not a lone token + space of <= 2 chars or with digits (gen0  = 升高三),
    // unless a CLI binary.
    completed.len() > 1
        || !last.is_empty()
        || CLI_BINARIES.contains(&first)
        || (first.len() > 2 && !first.bytes().any(|b| b.is_ascii_digit()))
}

/// 4) Dotted filename, module, or domain: llama.cpp, readme.md, app.py.
fn is_dotted_name<T: UserTerms>(raw: &str, tokens: &Tokens<T>, plausible_zhuyin: bool) -> bool {
    if !pattern::compound_start(raw, '.', b"_") {
        return false;
    }
    let (done, last) = split_last_part(raw, '.');
    let head = done[0];
    if head.len() < 2
        || !tokens.is_word(head, true)
        || !done[1..].iter().all(|s| tokens.is_word_or_extension(s))
    {
        return false;
    }
    if plausible_zhuyin {
        // `app.py` happens to split into single-symbol syllables, but a word of
        // 3+ letters with a complete known extension is a filename.
        head.len() >= 3 && tokens.is_word(head, false) && is_extension(last) && last.len() >= 2
    } else if done.len() >= 2 {
        last.is_empty() || is_extension_start(last) || tokens.is_word_start(last, true)
    } else {
        is_extension(last)
            || (last == "c" && head.len() >= 4)
            || (head.len() >= 3 && (last.is_empty() || is_extension_start(last)))
    }
}

/// 5) Slash compound or relative path: ci/cd, tcp/ip, ime/server.py.
fn is_slash_compound<T: UserTerms>(raw: &str, tokens: &Tokens<T>, plausible_zhuyin: bool) -> bool {
    if !pattern::compound_start(raw, '/', b"._-") {
        return false;
    }
    let (done, last) = split_last_part(raw, '/');
    if done[0].len() < 2 || !done.iter().all(|s| tokens.is_done(s, Place::InCompound)) {
        return false;
    }
    if plausible_zhuyin {
        last.len() >= 2 && tokens.is_done(last, Place::InCompound)
    } else {
        tokens.is_live(last, Place::InCompound)
    }
}

/// 6) Hyphenated English or technical word: utf-8, e-mail, gpl-3.0-or-later.
fn is_hyphenated<T: UserTerms>(raw: &str, tokens: &Tokens<T>) -> bool {
    if !pattern::compound_start(raw, '-', b".") {
        return false;
    }
    let (done, last) = split_last_part(raw, '-');
    let head = done[0];
    if !tokens.is_word(head, true) {
        return is_single_prefix(&done) && last.len() >= 3 && tokens.is_word(last, false);
    }
    if head.len() < 2 || !done[1..].iter().all(|s| tokens.is_word_or_number(s)) {
        return false;
    }
    if last.is_empty() {
        head.len() >= 3 || done.len() >= 2
    } else {
        tokens.is_word_start(last, true) || pattern::number_start(last)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{FIXTURE, SYLLABLES};
    use crate::zhuyin::{dachen_symbol, segmentations};

    fn matched(keys: &str, has_lexicon_word: bool, tuning: &Tuning) -> Vec<(String, f64)> {
        let user_terms: HashMap<String, String> =
            [("mlx", "MLX"), ("macos", "macOS"), ("rust", "Rust")]
                .map(|(low, form)| (low.to_string(), form.to_string()))
                .into();
        let symbols: Vec<char> = keys.chars().map(|k| dachen_symbol(k).unwrap()).collect();
        let splits = segmentations(&symbols, 256, Some(&SYLLABLES.subseqs));
        match_english_string(
            &user_terms,
            &*SYLLABLES,
            tuning,
            &symbols,
            &splits,
            has_lexicon_word,
        )
    }

    fn first_match(keys: &str) -> Option<String> {
        let found = matched(keys, false, &Tuning::default());
        found.into_iter().next().map(|(text, _)| text)
    }

    fn assert_kept_as_typed(all_keys: &[&str]) {
        for &keys in all_keys {
            assert_eq!(first_match(keys).as_deref(), Some(keys));
        }
    }

    #[test]
    fn matches_agree_with_python() {
        let tuning = Tuning::default();
        for (keys, without_word, with_word) in &FIXTURE.english {
            assert_eq!(&matched(keys, false, &tuning), without_word, "{keys:?}");
            assert_eq!(&matched(keys, true, &tuning), with_word, "{keys:?}");
        }
    }

    #[test]
    fn word_lists_agree_with_python() {
        for (name, words) in [
            ("phrase_base", &PHRASE_BASE_WORDS),
            ("phrase", &PHRASE_WORDS),
            ("tech", &TECH_WORDS),
        ] {
            let (count, key) = &FIXTURE.word_lists[name];
            let words = words.sorted();
            assert_eq!(words.len(), *count, "{name}");
            assert_eq!(&occurrence_key(&words.concat()), key, "{name}");
        }
    }

    // ---- tests/test_english_phrases.py

    #[test]
    fn conversational_and_smart_casing() {
        for (keys, expected) in [
            ("i mean", "I mean"),
            ("i dont know", "I don't know"),
            ("im not sure", "I'm not sure"),
            ("i cant", "I can't"),
            ("for i in", "for i in"),
            ("i have 3 dogs", "I have 3 dogs"),
            ("im 20 years old", "I'm 20 years old"),
            ("find out what im doing", "find out what I'm doing"),
            ("make sure i know", "make sure I know"),
            ("go up", "go up"),
            ("run on mlx and macos", "run on MLX and macOS"),
            ("project key", "project key"),
        ] {
            assert_eq!(first_match(keys).as_deref(), Some(expected));
        }
        let both = [("I mean".to_string(), -1.0), ("i mean".to_string(), -0.5)];
        assert_eq!(matched("i mean", false, &Tuning::default()), both);
    }

    #[test]
    fn cli_and_technical_strings_stay_as_typed() {
        assert_kept_as_typed(&[
            "git commit -m",
            "docker compose up -d",
            "pip install mlx-lm",
            "ssh meow2.csie.ntu.edu.tw",
            "lsof -i",
            "cd ..",
            "utf-8",
            "gpt-4",
            "e-mail",
            "x-ray",
            "t-shirt",
            "ci/cd",
            "tcp/ip",
            "gpl-3.0-or-later",
            "x86-64",
            "llama.cpp",
            "readme.md",
            "main.py",
            "app.py",
            "ime/server.py",
            "/opt/zhiyin",
            "./install.sh",
            "v0.2.1",
        ]);
    }

    #[test]
    fn chinese_pure_and_mixed_styles_are_not_hijacked() {
        // Whether or not the lexicon has a word for them.
        for keys in [
            "q/u.", "sm-", "2.1", "a/b", "rup wu0 ", "rup w", "j152", "5 2", "5 c", "5 c.2k",
            "up jou.", "0 fm0vu/", "28 q", "0 f", "vm f", "vm0 1", "up jw", "up wa", "rm ac",
            "15 ", "gup ", "am/4", "rs55/", "rs5j/",
        ] {
            assert_eq!(first_match(keys), None, "{keys:?}");
        }
    }

    #[test]
    fn phrases_work_without_the_system_word_list() {
        let words = load_english_dict(Some(Path::new("/nonexistent/dict/words_win_test")));
        assert!(words.sorted() == PHRASE_BASE_WORDS.sorted());
        assert_kept_as_typed(&[
            "see you tomorrow",
            "it works out of the box",
            "stack overflow",
            "segmentation fault",
            "git checkout -b main",
            "utf-8",
        ]);
        assert_eq!(first_match("im tired").as_deref(), Some("I'm tired"));
        let forgot = first_match("i forgot my password");
        assert_eq!(forgot.as_deref(), Some("I forgot my password"));
    }

    // ---- tests/test_v070_upgrades.py, pillar 2

    #[test]
    fn long_cli_flags_need_the_context_english_boost() {
        assert_kept_as_typed(&["--cask"]);
        assert_eq!(first_match("--c"), None);
        let off = Tuning {
            context_english_boost: false,
            ..Tuning::default()
        };
        assert!(matched("--cask", false, &off).is_empty());
        // candidates.py offers `arm` by these words, and the LM decides.
        assert!(PHRASE_BASE_WORDS.contains("arm"));
    }

    // ---- word lists

    #[test]
    fn built_in_lists_are_sorted() {
        for list in TECH_WORDS.built_in {
            for pair in list.windows(2) {
                assert!(pair[0] < pair[1], "{pair:?}");
            }
        }
    }

    #[test]
    fn built_in_words_are_not_copied() {
        let words = load_english_dict(Some(Path::new("/nonexistent/dict/words_not_copied")));
        for words in [&*words, &PHRASE_BASE_WORDS, &PHRASE_WORDS, &TECH_WORDS] {
            assert_eq!((words.others.text.capacity(), words.others.ends.capacity()), (0, 0));
        }
        let more = WordSet::with_others(BASE_WORDS, ["zoom", "quokka", "hello", "quokka"]);
        assert_eq!(more.others.text, "quokka");
        for (word, prefix) in [("quokka", "quok"), ("zoom", "zoo"), ("hello", "hell")] {
            assert!(more.contains(word) && more.has_prefix(prefix) && more.has_prefix(word));
        }
        assert!(!more.contains("quok") && !more.has_prefix("quokkas") && !more.has_prefix("zzz"));
    }

    #[test]
    fn system_word_list_is_cleaned() {
        let path = std::env::temp_dir().join(format!("zhiyin-words-{}", std::process::id()));
        let list = b"Uru\ngup\nZyzzyva\r\n  quokka \nab\nit's\ncaf\xe9teria\nna\xc3\xafve\n";
        std::fs::write(&path, list).unwrap();
        let words = load_english_dict(Some(&path));
        std::fs::remove_file(&path).unwrap();
        for word in ["gup", "zyzzyva", "quokka", "cafteria", "hello"] {
            assert!(words.contains(word), "{word}");
        }
        for word in ["uru", "ab", "it's", "na\u{ef}ve", "nave"] {
            assert!(!words.contains(word), "{word}");
        }
        // Read once: the file is gone, the words are not.
        assert!(Arc::ptr_eq(&words, &load_english_dict(Some(&path))));
    }

    #[test]
    fn inflections_and_numbered_names_are_known() {
        let words = WordSet::new(["box", "city", "stop", "make", "quick", "gpt"]);
        let known = |w: &str| is_known_english_word(w, &words, |t| t == "zhiyin", false);
        for w in [
            "box", "boxes", "cities", "stopping", "making", "maker", "quickly", "gpt4o", "zhiyin",
            "zhiyin2",
        ] {
            assert!(known(w), "{w}");
        }
        for w in ["", "vm", "stopped", "gpt12345", "gpt4oo", "bo\u{e9}", "xyz"] {
            assert!(!known(w), "{w}");
        }
        assert!(is_known_english_word("vm", &words, |_| false, true));
    }

    // ---- the user's terms

    #[test]
    fn terms_sit_beside_chinese() {
        let terms = |text| -> Vec<&str> { english_terms(text, 20).map(|(_, w)| w).collect() };
        let none: [&str; 0] = [];
        assert_eq!(terms("我用 Rust 寫 the kernel"), ["Rust"]);
        assert_eq!(terms("跑MLX\u{3000}在 M4 上"), ["MLX", "M4"]);
        assert_eq!(terms("I use Rust and"), none);
        // A stopword, and a token over the limit.
        assert_eq!(terms("第 the 個 abcdefghijklmnopqrstu 好"), none);
        assert_eq!(terms(""), none);
    }

    #[test]
    fn vocabulary_takes_terms_written_twice_in_their_usual_form() {
        let texts = [
            "用 rust 寫",
            "用 Rust 寫",
            "用 Rust 好",
            "的 DMA 是",
            "dma 的",
            "跑 kernel 次",
        ];
        let expected = [("rust", "Rust"), ("dma", "DMA")]
            .map(|(low, form)| (low.to_string(), form.to_string()));
        assert_eq!(english_vocabulary(texts, 20), expected.into());
    }

    #[test]
    fn messages_are_read_line_by_line() {
        let name = format!("zhiyin-messages-{}.jsonl", std::process::id());
        let path = std::env::temp_dir().join(name);
        assert!(load_english(&path, 20).unwrap().is_empty());

        let messages = "{\"text\":\"用 Rust 寫\",\"n\":1}\n{\"text\":\"\\u7528 Rust\"}\n";
        std::fs::write(&path, messages).unwrap();
        let terms = load_english(&path, 20);
        std::fs::write(&path, "{}\n").unwrap();
        let malformed = load_english(&path, 20);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(terms.unwrap()["rust"], "Rust");
        assert!(malformed.is_err());
    }

    #[test]
    fn occurrence_keys_are_truncated_sha256() {
        assert_eq!(occurrence_key(""), "e3b0c44298fc1c14");
        assert_eq!(occurrence_key("abc"), "ba7816bf8f01cfea");
        // Two blocks (FIPS 180-4).
        let long = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        assert_eq!(occurrence_key(long), "248d6a61d20638b8");
        assert!(is_occurrence_key("e3b0c44298fc1c14"));
        assert!(!is_occurrence_key("E3B0C44298FC1C14"));
        assert!(!is_occurrence_key("e3b0"));
    }

    #[test]
    fn names_have_a_capital_or_digit_past_the_first_letter() {
        assert!(["PyTorch", "MLX", "Qwen3"].into_iter().all(looks_like_term));
        assert!(!["Use", "rust", "I", ""].into_iter().any(looks_like_term));
        assert!(is_english_word("Qwen3"));
        assert!(!["3D", "utf-8", ""].into_iter().any(is_english_word));
    }

    #[derive(Default)]
    struct Memory {
        seen: HashSet<String>,
        typed: Vec<String>,
        learned: Vec<String>,
    }

    impl TermMemory for Memory {
        fn first_sighting(&mut self, key: &str) -> bool {
            self.seen.insert(key.to_string())
        }

        fn take_typed(&mut self, word: &str) -> bool {
            let found = self.typed.iter().position(|w| w == word);
            found.map(|i| self.typed.remove(i)).is_some()
        }

        fn learn_english(&mut self, word: &str) {
            self.learned.push(word.to_string());
        }
    }

    #[test]
    fn context_teaches_each_occurrence_once() {
        let tuning = Tuning::default();
        let mut memory = Memory::default();
        let mut learned = |text: &str, cut| {
            observe_context(text, cut, &tuning, &mut memory);
            std::mem::take(&mut memory.learned)
        };
        // Perhaps half typed at the cursor, then counted once.
        assert!(learned("我用 Rust", None).is_empty());
        assert_eq!(learned("我用 Ru\u{200b}st 寫", None), ["Rust"]);
        assert!(learned("我用 Rust 寫程式", None).is_empty());
        // In a cut window, a term needs its whole prefix of 16 characters.
        let (fifteen, sixteen) = ("字".repeat(15), "字".repeat(16));
        assert!(learned(&format!("{fifteen}MLX 好"), Some(true)).is_empty());
        assert_eq!(learned(&format!("{sixteen}MLX 好"), Some(true)), ["MLX"]);

        // The prefix and the term make the key.
        assert!(memory.seen.contains(&occurrence_key("我用 Rust")));
        let key = occurrence_key(&format!("{sixteen}MLX"));
        assert!(memory.seen.contains(&key));
    }

    #[test]
    fn a_term_just_typed_is_not_counted_again() {
        let mut memory = Memory {
            typed: vec!["Rust".to_string()],
            ..Memory::default()
        };
        observe_context("我用 Rust 寫", None, &Tuning::default(), &mut memory);
        assert!(memory.learned.is_empty() && memory.typed.is_empty());
    }
}
