//! Personal learning model, user lexicon rules, multi-device sync, and config
//! storage for Zhiyin v1.0.
//!
//! Direct port of:
//!   - `zhiyin/engine/personal.py` (`Counts`, `PersonalModel`, `read_others`)
//!   - `zhiyin/engine/user_words.py` (`UserWords`, `CustomWord`, `parse_reading`, `guess_readings`, `with_custom_words`)
//!   - `zhiyin/engine/config.py` (`Config`, `Storage`, `machine_id`, iCloud helpers)
//!   - `zhiyin/platforms.py` (`support_dir`, `hardware_uuid`)
//!   - `ime/sync.py` (`merge_max`)

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::env;
use std::fmt;
use std::fs::{self, OpenOptions};
#[cfg(unix)]
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
#[cfg(any(target_os = "macos", target_os = "windows"))]
use std::process::Command;
#[cfg(target_os = "macos")]
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(any(target_os = "macos", test))]
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

use serde_json::{Map, Number, Value};

use crate::tuning::Tuning;
use crate::zhuyin::{
    dachen_symbol, is_cjk, is_tone, is_zhuyin_letter, normalize_syllable, TONE1,
};

// ============================================================================
// Constants & Errors
// ============================================================================

pub const CUSTOM: &str = "custom";
pub const BLOCKED: &str = "blocked";
pub const LEARNED: &str = "learned";
pub const LONGEST_SYLLABLE: usize = 4;

const KNOWN_MODEL_KEYS: &[&str] = &[
    "unigram",
    "bigram",
    "english",
    "picks",
    "custom_words",
    "blocked_words",
    "dropped_words",
    "english_seen",
];

const KNOWN_CONFIG_KEYS: &[&str] = &["sync_dir", "log", "enabled_packs"];

/// Exact port of `english.ENGLISH_STOPWORDS`.
pub const ENGLISH_STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "for", "from", "had",
    "has", "have", "he", "her", "his", "i", "if", "in", "into", "is", "it", "its", "me", "my",
    "no", "not", "of", "on", "or", "our", "she", "so", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "to", "too", "us", "was", "we", "were", "what",
    "when", "which", "who", "will", "with", "you", "your",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserWordError {
    pub reason: String,
    pub message: String,
}

impl UserWordError {
    pub fn new(reason: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            message: message.into(),
        }
    }
}

impl fmt::Display for UserWordError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.reason, self.message)
    }
}

impl std::error::Error for UserWordError {}

#[derive(Debug)]
pub enum PersonalError {
    Io(io::Error),
    Json(serde_json::Error),
    InvalidFormat(String),
    CloudNotReady(String),
    CorruptFile { path: PathBuf, reason: String },
    CorruptFileProtected(PathBuf),
}

impl fmt::Display for PersonalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Json(e) => write!(f, "JSON error: {e}"),
            Self::InvalidFormat(msg) => write!(f, "invalid format: {msg}"),
            Self::CloudNotReady(msg) => write!(f, "{msg}"),
            Self::CorruptFile { path, reason } => {
                write!(f, "corrupt model file {}: {reason}", path.display())
            }
            Self::CorruptFileProtected(path) => write!(
                f,
                "refusing to overwrite corrupt model file {}",
                path.display()
            ),
        }
    }
}

impl std::error::Error for PersonalError {}

impl From<io::Error> for PersonalError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<serde_json::Error> for PersonalError {
    fn from(err: serde_json::Error) -> Self {
        Self::Json(err)
    }
}

// ============================================================================
// Pure-Rust SHA-256 & Python-Compatible JSON Digest
// ============================================================================

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
    0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
    0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
    0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
    0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
    0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2,
];

/// Standard FIPS 180-4 SHA-256 digest.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in padded.as_chunks::<64>().0 {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

pub fn sha256_hex(data: &[u8]) -> String {
    bytes_to_hex(&sha256(data))
}

pub fn sha256_hex_16(data: &[u8]) -> String {
    bytes_to_hex(&sha256(data)[..8])
}

/// Exact port of `user_words.drop_key(kind, word)`.
pub fn drop_key(kind: &str, word: &str) -> String {
    let text = if kind == LEARNED {
        word.to_lowercase()
    } else {
        word.to_string()
    };
    let key = format!("{kind}:{text}");
    sha256_hex_16(key.as_bytes())
}

/// Exact port of `english.occurrence_key(text)`.
pub fn occurrence_key(text: &str) -> String {
    sha256_hex_16(text.as_bytes())
}

/// Exact port of `english.OCCURRENCE_HASH.fullmatch(s)`.
pub fn is_occurrence_hash(s: &str) -> bool {
    s.len() == 16 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Exact port of `english.ENGLISH_WORD.fullmatch(s)`.
pub fn is_english_word(s: &str) -> bool {
    let mut bytes = s.bytes();
    matches!(bytes.next(), Some(b) if b.is_ascii_alphabetic())
        && bytes.all(|b| b.is_ascii_alphanumeric())
}

/// Exact membership test for `english.ENGLISH_STOPWORDS` (expects lowercased input).
pub fn is_english_stopword(low: &str) -> bool {
    ENGLISH_STOPWORDS.binary_search(&low).is_ok()
}

fn push_json_escaped_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Format a `serde_json::Value` identically to Python's
/// `json.dumps(value, ensure_ascii=False, sort_keys=True)`.
pub fn format_python_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => push_json_escaped_str(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                format_python_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            let mut keys: Vec<&str> = map.keys().map(|k| k.as_str()).collect();
            keys.sort_unstable();
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                push_json_escaped_str(k, out);
                out.push_str(": ");
                format_python_json(&map[*k], out);
            }
            out.push('}');
        }
    }
}

/// Exact port of `evals/engine_trace.py`'s `digest(value)`.
pub fn python_json_digest(value: &Value) -> String {
    let mut s = String::new();
    format_python_json(value, &mut s);
    sha256_hex_16(s.as_bytes())
}

// ============================================================================
// Platform & Config (`platforms.py` and `config.py`)
// ============================================================================

fn home_dir() -> PathBuf {
    if let Ok(h) = env::var("HOME") {
        if !h.is_empty() {
            return PathBuf::from(h);
        }
    }
    #[cfg(target_os = "windows")]
    if let Ok(h) = env::var("USERPROFILE") {
        if !h.is_empty() {
            return PathBuf::from(h);
        }
    }
    PathBuf::from(".")
}

fn expand_tilde(path: &str) -> PathBuf {
    if path == "~" {
        return home_dir();
    }
    if let Some(rest) = path.strip_prefix("~/").or_else(|| path.strip_prefix("~\\")) {
        return home_dir().join(rest);
    }
    PathBuf::from(path)
}

/// Exact port of `platforms.support_dir(name="Zhiyin", linux_name="zhiyin")`.
pub fn support_dir(name: &str, linux_name: &str) -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        let _ = linux_name;
        home_dir()
            .join("Library")
            .join("Application Support")
            .join(name)
    }
    #[cfg(target_os = "windows")]
    {
        let _ = linux_name;
        let base = env::var("LOCALAPPDATA")
            .ok()
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home_dir().join("AppData").join("Local"));
        base.join(name)
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = name;
        let base = env::var("XDG_DATA_HOME")
            .ok()
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home_dir().join(".local").join("share"));
        base.join(linux_name)
    }
}

pub fn default_support_dir() -> PathBuf {
    support_dir("Zhiyin", "zhiyin")
}

pub fn old_support_dir() -> PathBuf {
    support_dir("BestJuein", "best-juein")
}

/// Exact port of `platforms.hardware_uuid()`.
pub fn hardware_uuid() -> String {
    #[cfg(target_os = "macos")]
    {
        if let Ok(output) = Command::new("ioreg")
            .args(["-rd1", "-c", "IOPlatformExpertDevice"])
            .output()
        {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let marker = "\"IOPlatformUUID\" = \"";
            if let Some(pos) = stdout.find(marker) {
                let rest = &stdout[pos + marker.len()..];
                if let Some(end) = rest.find('"') {
                    return rest[..end].to_string();
                }
            }
        }
        String::new()
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(output) = Command::new("reg")
            .args([
                "query",
                r"HKLM\SOFTWARE\Microsoft\Cryptography",
                "/v",
                "MachineGuid",
                "/reg:64",
            ])
            .output()
        {
            let stdout = String::from_utf8_lossy(&output.stdout);
            for line in stdout.lines() {
                if line.contains("MachineGuid") {
                    if let Some(val) = line.split_whitespace().last() {
                        return val.to_string();
                    }
                }
            }
        }
        String::new()
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        for p in ["/etc/machine-id", "/var/lib/dbus/machine-id"] {
            if let Ok(text) = fs::read_to_string(p) {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    return trimmed.to_string();
                }
            }
        }
        String::new()
    }
}

fn create_dir_private(dir: &Path) -> io::Result<()> {
    if dir.as_os_str().is_empty() {
        return Ok(());
    }
    fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

/// Atomically write JSON to `path` via a sibling `.tmp` file + `sync_all` + `rename`.
/// When `private_mode` is true, enforces `0o600` on Unix regardless of umask.
pub fn atomic_write_json(
    path: &Path,
    data: &Value,
    private_mode: bool,
) -> Result<(), PersonalError> {
    let target = if fs::symlink_metadata(path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
    {
        fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
    } else {
        path.to_path_buf()
    };
    if let Some(parent) = target.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp = tmp_path_for(&target);
    let _ = fs::remove_file(&tmp);
    let payload = serde_json::to_string(data)?;

    let mut file = {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        if private_mode {
            opts.mode(0o600);
        }
        opts.open(&tmp)?
    };
    #[cfg(unix)]
    if private_mode {
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600))?;
    }
    #[cfg(not(unix))]
    let _ = private_mode;
    file.write_all(payload.as_bytes())?;
    file.flush()?;
    file.sync_all()?;
    drop(file);

    fs::rename(&tmp, &target)?;
    Ok(())
}

static TMP_NONCE: AtomicU64 = AtomicU64::new(0);

fn tmp_path_for(path: &Path) -> PathBuf {
    let parent = path.parent().unwrap_or_else(|| Path::new(""));
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model.json");
    let pid = std::process::id();
    let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
    parent.join(format!(".{name}.tmp.{pid}.{nonce}"))
}

/// Exact port of `config.adopt_old_support()`.
pub fn adopt_old_support(support: &Path, old_support: &Path) {
    if !old_support.is_dir() {
        return;
    }
    if create_dir_private(support).is_err() {
        return;
    }
    for name in ["config.json", "machine-id", "shared-counts"] {
        let old = old_support.join(name);
        let new = support.join(name);
        if old.exists() && !new.exists() {
            let _ = fs::rename(&old, &new);
        }
    }
}

/// Exact port of `config.evicted_name(name)`.
pub fn evicted_name(name: &str) -> Option<&str> {
    let rest = name.strip_prefix('.')?.strip_suffix(".icloud")?;
    if rest.is_empty() {
        None
    } else {
        Some(rest)
    }
}

/// Exact port of `personal.SHARED_FILE.fullmatch(name)`.
pub fn is_shared_file(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("model-") else {
        return false;
    };
    let Some(mid) = rest.strip_suffix(".json") else {
        return false;
    };
    !mid.is_empty() && mid.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

/// Exact port of `config.fetch_from_icloud(path, wait=True)`.
pub fn fetch_from_icloud(path: &Path, wait: bool) -> bool {
    fetch_from_icloud_with_timeout(path, wait, Duration::from_secs(10))
}

pub fn fetch_from_icloud_with_timeout(path: &Path, wait: bool, max_wait: Duration) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return true;
    };
    let folder = path.parent().unwrap_or_else(|| Path::new("."));
    let placeholder = folder.join(format!(".{name}.icloud"));
    if path.exists() || !placeholder.exists() || !cfg!(target_os = "macos") {
        return true;
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(mut child) = Command::new("brctl")
            .arg("download")
            .arg(path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            // Reap `brctl` off-thread so the long-lived IME process never leaks `<defunct>` zombies.
            let _ = thread::Builder::new()
                .name("zy-brctl-reap".to_string())
                .spawn(move || {
                    let _ = child.wait();
                });
        }
        if !wait {
            return false;
        }
        let step = Duration::from_millis(100);
        let mut waited = Duration::ZERO;
        while waited < max_wait {
            if path.exists() {
                return true;
            }
            let sleep_for = step.min(max_wait - waited);
            thread::sleep(sleep_for);
            waited += sleep_for;
        }
        path.exists()
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (wait, max_wait);
        true
    }
}

fn shared_mark_path(support: &Path) -> PathBuf {
    support.join("shared-counts")
}

pub fn saved_shared_file_in(support: &Path, path: &Path) -> bool {
    match fs::read_to_string(shared_mark_path(support)) {
        Ok(content) => content == path.to_string_lossy(),
        Err(_) => false,
    }
}

pub fn remember_shared_file_in(support: &Path, path: &Path) {
    if saved_shared_file_in(support, path) {
        return;
    }
    if create_dir_private(support).is_ok() {
        let _ = fs::write(shared_mark_path(support), path.to_string_lossy().as_bytes());
    }
}

pub fn forget_shared_file_in(support: &Path) {
    let _ = fs::remove_file(shared_mark_path(support));
}

pub fn saved_shared_file(path: &Path) -> bool {
    saved_shared_file_in(&default_support_dir(), path)
}

pub fn remember_shared_file(path: &Path) {
    remember_shared_file_in(&default_support_dir(), path)
}

pub fn forget_shared_file() {
    forget_shared_file_in(&default_support_dir())
}

fn get_hostname() -> String {
    #[cfg(unix)]
    {
        let mut buf = [0u8; 256];
        let rc = unsafe { libc::gethostname(buf.as_mut_ptr() as *mut libc::c_char, buf.len()) };
        if rc == 0 {
            let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            if let Ok(s) = std::str::from_utf8(&buf[..len]) {
                return s.to_string();
            }
        }
    }
    if let Ok(h) = env::var("HOSTNAME").or_else(|_| env::var("COMPUTERNAME")) {
        return h;
    }
    String::new()
}

fn random_hex_6() -> String {
    let mut buf = [0u8; 3];
    #[cfg(unix)]
    {
        if let Ok(mut f) = File::open("/dev/urandom") {
            use std::io::Read;
            if f.read_exact(&mut buf).is_ok() {
                return bytes_to_hex(&buf);
            }
        }
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id() as u128;
    let seed = format!("{nanos}:{pid}:{:p}", &buf);
    sha256_hex_16(seed.as_bytes())[..6].to_string()
}

/// Exact port of `config.machine_id()`, parameterized by `support` directory.
pub fn machine_id_in(support: &Path) -> Result<String, PersonalError> {
    let path = support.join("machine-id");
    let hw = hardware_uuid();
    if path.exists() {
        let content = fs::read_to_string(&path)?;
        let lines: Vec<&str> = content.split_whitespace().collect();
        if !lines.is_empty() && (lines.len() < 2 || hw.is_empty() || lines[1] == hw) {
            return Ok(lines[0].to_string());
        }
    }
    let raw_host = get_hostname();
    let first_label = raw_host.split('.').next().unwrap_or("");
    let host: String = first_label
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
        .collect();
    let host = if host.is_empty() { "mac".to_string() } else { host };
    let ident = format!("{host}-{}", random_hex_6());
    create_dir_private(support)?;
    fs::write(&path, format!("{ident}\n{hw}\n"))?;
    Ok(ident)
}

pub fn machine_id() -> Result<String, PersonalError> {
    let support = default_support_dir();
    adopt_old_support(&support, &old_support_dir());
    machine_id_in(&support)
}

/// `log` field in `config.json`: either a boolean (`true`/`false`) or a path string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LogSetting {
    Bool(bool),
    Path(String),
}

/// Exact port of `config.json` settings (`config.py`), preserving unknown preference keys.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Config {
    pub sync_dir: Option<String>,
    pub log: Option<LogSetting>,
    pub enabled_packs: Option<Vec<String>>,
    /// Any additional preference keys (e.g., `packs`, UI preferences, future keys) preserved losslessly.
    pub extra: Map<String, Value>,
}

impl Config {
    pub fn from_json_value(val: &Value) -> Self {
        let Some(obj) = val.as_object() else {
            return Self::default();
        };
        let sync_dir = obj
            .get("sync_dir")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let log = obj.get("log").and_then(|v| match v {
            Value::Bool(b) => Some(LogSetting::Bool(*b)),
            Value::String(s) => Some(LogSetting::Path(s.clone())),
            _ => None,
        });
        let enabled_packs = obj.get("enabled_packs").and_then(|v| {
            v.as_array().map(|arr| {
                let mut seen = HashSet::new();
                let mut out = Vec::new();
                for item in arr {
                    if let Some(s) = item.as_str() {
                        if seen.insert(s.to_string()) {
                            out.push(s.to_string());
                        }
                    }
                }
                out
            })
        });
        let mut extra = Map::new();
        for (k, v) in obj {
            if !KNOWN_CONFIG_KEYS.contains(&k.as_str()) {
                extra.insert(k.clone(), v.clone());
            }
        }
        Self {
            sync_dir,
            log,
            enabled_packs,
            extra,
        }
    }

    pub fn to_json_value(&self) -> Value {
        let mut map = self.extra.clone();
        if let Some(ref dir) = self.sync_dir {
            map.insert("sync_dir".to_string(), Value::String(dir.clone()));
        }
        if let Some(ref log) = self.log {
            let v = match log {
                LogSetting::Bool(b) => Value::Bool(*b),
                LogSetting::Path(p) => Value::String(p.clone()),
            };
            map.insert("log".to_string(), v);
        }
        if let Some(ref packs) = self.enabled_packs {
            map.insert(
                "enabled_packs".to_string(),
                Value::Array(packs.iter().map(|p| Value::String(p.clone())).collect()),
            );
        }
        Value::Object(map)
    }

    /// Load `config.json` strictly from `path`. Missing file returns `Ok(Config::default())`.
    pub fn load(path: &Path) -> Result<Self, PersonalError> {
        match fs::read_to_string(path) {
            Ok(text) => {
                let val: Value = serde_json::from_str(&text)?;
                Ok(Self::from_json_value(&val))
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(PersonalError::Io(e)),
        }
    }

    /// Read `config.json` inside `support` (matching `config.read_config()`).
    pub fn read_in(support: &Path) -> Result<Self, PersonalError> {
        Self::load(&support.join("config.json"))
    }

    /// Read from the default platform support directory (migrating from old support dir if needed).
    pub fn read_default() -> Result<Self, PersonalError> {
        let support = default_support_dir();
        adopt_old_support(&support, &old_support_dir());
        Self::read_in(&support)
    }

    /// Atomically save `config.json` to `path` (creating parent directory with `0o700` on Unix).
    pub fn save(&self, path: &Path) -> Result<(), PersonalError> {
        if let Some(parent) = path.parent() {
            create_dir_private(parent)?;
        }
        atomic_write_json(path, &self.to_json_value(), false)
    }

    /// Exact port of `config.write_config(**changes)`: reads existing file,
    /// applies each `(key, Option<Value>)` (`None` deletes the key), and writes atomically.
    pub fn write_changes(
        path: &Path,
        changes: impl IntoIterator<Item = (String, Option<Value>)>,
    ) -> Result<Self, PersonalError> {
        let mut raw = match fs::read_to_string(path) {
            Ok(text) => {
                let parsed: Value = serde_json::from_str(&text)?;
                parsed.as_object().cloned().unwrap_or_default()
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => Map::new(),
            Err(e) => return Err(PersonalError::Io(e)),
        };
        for (k, v) in changes {
            match v {
                Some(val) => {
                    raw.insert(k, val);
                }
                None => {
                    raw.remove(&k);
                }
            }
        }
        if let Some(parent) = path.parent() {
            create_dir_private(parent)?;
        }
        let val = Value::Object(raw);
        atomic_write_json(path, &val, false)?;
        Ok(Self::from_json_value(&val))
    }

    /// Exact port of `config.log_path()`.
    pub fn log_path(&self, default_log: &Path) -> Option<PathBuf> {
        match &self.log {
            Some(LogSetting::Path(s)) if !s.is_empty() => {
                let expanded = expand_tilde(s);
                if expanded.is_absolute() {
                    Some(expanded)
                } else {
                    env::current_dir()
                        .map(|cwd| cwd.join(&expanded))
                        .ok()
                        .or(Some(expanded))
                }
            }
            Some(LogSetting::Bool(true)) => Some(default_log.to_path_buf()),
            _ => None,
        }
    }

    /// Deduplicated list of enabled domain pack IDs (empty when absent).
    pub fn enabled_pack_ids(&self) -> Vec<String> {
        self.enabled_packs.clone().unwrap_or_default()
    }

    pub fn get_pref(&self, key: &str) -> Option<&Value> {
        self.extra.get(key)
    }

    pub fn set_pref(&mut self, key: impl Into<String>, value: Value) {
        self.extra.insert(key.into(), value);
    }

    pub fn remove_pref(&mut self, key: &str) -> Option<Value> {
        self.extra.remove(key)
    }
}

/// Exact port of `config.Storage`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Storage {
    pub path: PathBuf,
    pub shared_dir: Option<PathBuf>,
    pub machine: Option<String>,
}

/// Exact port of `config.storage()`, parameterized for hermetic use.
pub fn resolve_storage(
    support: &Path,
    default_personal: &Path,
) -> Result<Storage, PersonalError> {
    let config = Config::read_in(support)?;
    match config.sync_dir.filter(|s| !s.is_empty()) {
        None => Ok(Storage {
            path: default_personal.to_path_buf(),
            shared_dir: None,
            machine: None,
        }),
        Some(shared) => {
            let ident = machine_id_in(support)?;
            let shared_path = expand_tilde(&shared);
            Ok(Storage {
                path: shared_path.join(format!("model-{ident}.json")),
                shared_dir: Some(shared_path),
                machine: Some(ident),
            })
        }
    }
}

// ============================================================================
// UserWords & Reading Parsing (`user_words.py`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomWord {
    pub readings: Vec<Vec<String>>,
    pub at: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PackWords {
    pub readings: HashMap<String, Vec<Vec<String>>>,
    pub occ: HashMap<String, i64>,
}

/// Read-only lexicon interface required by `parse_reading` and `guess_readings`.
pub trait LexiconView {
    fn has_syllable(&self, toneless_body: &str) -> bool;
    fn word_readings(&self, word: &str) -> Option<&[Vec<String>]>;
    fn readings_by_use(&self, word: &str) -> Vec<Vec<String>>;
    fn reading_in_use(&self, ch: &str, syl: &str) -> bool;
    fn segment(&self, word: &str) -> Vec<String>;
}

/// Strip all tone marks from a Zhuyin string (`char_ngram.toneless`).
pub fn toneless(zhuyin: &str) -> String {
    zhuyin.chars().filter(|&c| !is_tone(c)).collect()
}

/// Exact port of `user_words._zhuyin_of(text)`.
pub fn zhuyin_of(text: &str) -> String {
    let trimmed = text.trim().replace('一', "ㄧ");
    let converted = if !trimmed.chars().any(is_zhuyin_letter) {
        trimmed
            .to_lowercase()
            .chars()
            .map(|c| dachen_symbol(c).unwrap_or(c))
            .collect::<String>()
    } else {
        trimmed
    };
    // Replace `_FIRST_TONE_AFTER_TONE`: `(?<=[ˊˇˋ˙ˉ])ˉ` -> `" "`
    let mut out = String::with_capacity(converted.len());
    let mut prev_was_tone = false;
    for ch in converted.chars() {
        if ch == TONE1 && prev_was_tone {
            out.push(' ');
        } else {
            out.push(ch);
        }
        prev_was_tone = is_tone(ch);
    }
    out
}

fn is_syllable(lexicon: &dyn LexiconView, part: &str) -> bool {
    let body = toneless(part);
    if !lexicon.has_syllable(&body) {
        return false;
    }
    if part == body {
        return true;
    }
    if let Some(rem) = part.strip_prefix(&body) {
        let mut chars = rem.chars();
        return matches!((chars.next(), chars.next()), (Some(c), None) if is_tone(c));
    }
    false
}

fn is_read_so(lexicon: &dyn LexiconView, ch: char, syllable: &str) -> bool {
    let mut buf = [0u8; 4];
    let ch_str = ch.encode_utf8(&mut buf);
    let Some(readings) = lexicon.word_readings(ch_str) else {
        return false;
    };
    readings.iter().any(|r| {
        r.len() == 1 && (r[0] == syllable || toneless(&r[0]) == syllable)
    })
}

type CutMemo = HashMap<(usize, usize), Option<(usize, Vec<String>)>>;

fn best_cut(lexicon: &dyn LexiconView, word: &[char], symbols: &[char]) -> Option<Vec<String>> {
    let mut memo: CutMemo = HashMap::new();

    fn cut(
        start: usize,
        index: usize,
        word: &[char],
        symbols: &[char],
        lexicon: &dyn LexiconView,
        memo: &mut CutMemo,
    ) -> Option<(usize, Vec<String>)> {
        if let Some(cached) = memo.get(&(start, index)) {
            return cached.clone();
        }
        if index == word.len() {
            let res = if start == symbols.len() {
                Some((0, Vec::new()))
            } else {
                None
            };
            memo.insert((start, index), res.clone());
            return res;
        }
        let mut best: Option<(usize, Vec<String>)> = None;
        let max_end = symbols.len().min(start + LONGEST_SYLLABLE);
        for end in (start + 1..=max_end).rev() {
            let syllable: String = symbols[start..end].iter().collect();
            if !is_syllable(lexicon, &syllable) {
                continue;
            }
            let Some((rest_fits, rest_syls)) = cut(end, index + 1, word, symbols, lexicon, memo)
            else {
                continue;
            };
            let fits = rest_fits + usize::from(is_read_so(lexicon, word[index], &syllable));
            if best.as_ref().is_none_or(|(bf, _)| fits > *bf) {
                let mut seq = Vec::with_capacity(1 + rest_syls.len());
                seq.push(syllable);
                seq.extend(rest_syls);
                best = Some((fits, seq));
            }
        }
        memo.insert((start, index), best.clone());
        best
    }

    cut(0, 0, word, symbols, lexicon, &mut memo).map(|(_, seq)| seq)
}

fn with_tone(lexicon: &dyn LexiconView, ch: char, syllable: &str) -> String {
    if syllable != toneless(syllable) {
        return syllable.to_string();
    }
    let first_tone = format!("{syllable}{TONE1}");
    let mut buf = [0u8; 4];
    let ch_str = ch.encode_utf8(&mut buf);
    let known: Vec<String> = if lexicon.word_readings(ch_str).is_some() {
        lexicon
            .readings_by_use(ch_str)
            .into_iter()
            .filter_map(|r| (r.len() == 1).then(|| r[0].clone()))
            .collect()
    } else {
        Vec::new()
    };
    let same: Vec<String> = known
        .into_iter()
        .filter(|r| toneless(r) == syllable)
        .collect();
    if same.is_empty() || same.iter().any(|r| r == &first_tone) {
        first_tone
    } else {
        same[0].clone()
    }
}

/// Exact port of `user_words.parse_reading(lexicon, word, text)`.
pub fn parse_reading(
    lexicon: &dyn LexiconView,
    word: &str,
    text: &str,
) -> Result<Vec<String>, UserWordError> {
    let word_chars: Vec<char> = word.chars().collect();
    let converted = zhuyin_of(text);
    let parts: Vec<String> = converted.split_whitespace().map(|s| s.to_string()).collect();
    let joined: Vec<char> = parts.iter().flat_map(|p| p.chars()).collect();

    let mut splits: Vec<Vec<String>> = Vec::new();
    if parts.len() == word_chars.len() && parts.iter().all(|p| is_syllable(lexicon, p)) {
        splits.push(parts);
    }
    if let Some(cut) = best_cut(lexicon, &word_chars, &joined) {
        splits.push(cut);
    }
    if splits.is_empty() {
        return Err(UserWordError::new(
            "reading",
            format!(
                "{text:?} is not the Zhuyin of the {} characters of {word}",
                word_chars.len()
            ),
        ));
    }

    // `max(splits, key=...)` in Python keeps the FIRST element on tie.
    let score_split = |split: &[String]| -> usize {
        word_chars
            .iter()
            .zip(split.iter())
            .filter(|&(&ch, syl)| is_read_so(lexicon, ch, syl))
            .count()
    };
    let mut best_idx = 0;
    let mut best_score = score_split(&splits[0]);
    for (idx, sp) in splits.iter().enumerate().skip(1) {
        let sc = score_split(sp);
        if sc > best_score {
            best_score = sc;
            best_idx = idx;
        }
    }
    let chosen = &splits[best_idx];
    Ok(word_chars
        .iter()
        .zip(chosen.iter())
        .map(|(&ch, syl)| with_tone(lexicon, ch, syl))
        .collect())
}

/// Exact port of `user_words.guess_readings(lexicon, word)`.
pub fn guess_readings(
    lexicon: &dyn LexiconView,
    word: &str,
) -> Result<Vec<Vec<String>>, UserWordError> {
    let custom_readings_limit = Tuning::default().custom_readings;
    if let Some(existing) = lexicon.word_readings(word) {
        return Ok(existing.to_vec());
    }
    let mut choices: Vec<Vec<Vec<String>>> = Vec::new();
    for piece in lexicon.segment(word) {
        if lexicon.word_readings(&piece).is_none() {
            return Err(UserWordError::new(
                "unknown_reading",
                format!("the reading of {piece} is not known; give the word's Zhuyin"),
            ));
        }
        let mut readings = lexicon.readings_by_use(&piece);
        if piece.chars().count() == 1 {
            let filtered: Vec<Vec<String>> = readings
                .iter()
                .filter(|r| !r.is_empty() && lexicon.reading_in_use(&piece, &r[0]))
                .cloned()
                .collect();
            if !filtered.is_empty() {
                readings = filtered;
            }
        }
        if readings.is_empty() {
            return Err(UserWordError::new(
                "unknown_reading",
                format!("the reading of {piece} is not known; give the word's Zhuyin"),
            ));
        }
        choices.push(readings);
    }

    // Lexicographic Cartesian product capped at `CUSTOM_READINGS` (matching `itertools.product`).
    let mut results: Vec<Vec<String>> = Vec::new();
    let mut indices = vec![0usize; choices.len()];
    loop {
        if results.len() >= custom_readings_limit {
            break;
        }
        let mut combined = Vec::new();
        for (slot, &idx) in indices.iter().enumerate() {
            combined.extend(choices[slot][idx].iter().cloned());
        }
        results.push(combined);

        let mut pos = choices.len();
        while pos > 0 {
            pos -= 1;
            indices[pos] += 1;
            if indices[pos] < choices[pos].len() {
                break;
            }
            indices[pos] = 0;
            if pos == 0 {
                return Ok(results);
            }
        }
        if choices.is_empty() {
            break;
        }
    }
    Ok(results)
}

/// Check printability matching Python's `str.isprintable()` for IME word validation.
pub fn is_printable_word(word: &str) -> bool {
    !word.is_empty()
        && word.chars().all(|c| {
            if c.is_control() {
                return false;
            }
            if c.is_whitespace() && c != ' ' {
                return false;
            }
            let cp = c as u32;
            // Reject Unicode Format (Cf) and Private Use (Co) characters, matching Python str.isprintable().
            let is_format = cp == 0x00AD
                || (0x0600..=0x0605).contains(&cp)
                || cp == 0x180E
                || (0x200B..=0x200F).contains(&cp)
                || (0x202A..=0x202E).contains(&cp)
                || (0x2060..=0x206F).contains(&cp)
                || cp == 0xFEFF
                || (0xFFF9..=0xFFFB).contains(&cp)
                || (0xE0000..=0xE007F).contains(&cp);
            let is_pua = (0xE000..=0xF8FF).contains(&cp) || (0xF0000..=0x10FFFF).contains(&cp);
            !is_format && !is_pua
        })
}

/// Validate a custom word candidate against `user_words.py` rules (`CUSTOM_MAX_CHARS`, CJK-only, printable).
pub fn validate_custom_word(word: &str) -> Result<(), UserWordError> {
    if !is_printable_word(word) {
        return Err(UserWordError::new("word", "bad word"));
    }
    let max_chars = Tuning::default().custom_max_chars;
    let char_count = word.chars().count();
    if !(2..=max_chars).contains(&char_count) || !word.chars().all(is_cjk) {
        return Err(UserWordError::new(
            "word",
            format!("a word to add is 2 to {max_chars} Chinese characters"),
        ));
    }
    Ok(())
}

/// Normalize and validate custom readings via `crate::zhuyin::normalize_syllable` and `CUSTOM_READINGS`.
pub fn normalize_custom_readings(
    word: &str,
    readings: &[Vec<String>],
) -> Result<Vec<Vec<String>>, UserWordError> {
    let char_count = word.chars().count();
    let max_readings = Tuning::default().custom_readings;
    if readings.is_empty() {
        return Err(UserWordError::new(
            "reading",
            format!("no readings given for {word}"),
        ));
    }
    let mut normalized: Vec<Vec<String>> = Vec::with_capacity(readings.len().min(max_readings));
    for reading in readings {
        if reading.len() != char_count {
            return Err(UserWordError::new(
                "reading",
                format!(
                    "reading length {} does not match {char_count} characters of {word}",
                    reading.len()
                ),
            ));
        }
        let mut syls = Vec::with_capacity(char_count);
        for syl in reading {
            match normalize_syllable(syl) {
                Some(norm) => syls.push(norm),
                None => {
                    return Err(UserWordError::new(
                        "reading",
                        format!("{syl:?} is not a valid Zhuyin syllable"),
                    ));
                }
            }
        }
        if !normalized.contains(&syls) {
            if normalized.len() >= max_readings {
                return Err(UserWordError::new(
                    "reading",
                    format!("at most {max_readings} readings are allowed per custom word"),
                ));
            }
            normalized.push(syls);
        }
    }
    Ok(normalized)
}

/// Exact port of `user_words.UserWords`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UserWords {
    pub custom: HashMap<String, CustomWord>,
    pub blocked: HashMap<String, i64>,
    pub dropped: HashMap<String, i64>,
}

impl UserWords {
    pub fn new() -> Self {
        Self::default()
    }

    /// View of custom words as `HashMap<String, Vec<Vec<String>>>`.
    pub fn custom_readings_map(&self) -> HashMap<String, Vec<Vec<String>>> {
        self.custom
            .iter()
            .map(|(w, entry)| (w.clone(), entry.readings.clone()))
            .collect()
    }

    /// View of blocked words as `HashSet<String>`.
    pub fn blocked_set(&self) -> HashSet<String> {
        self.blocked.keys().cloned().collect()
    }

    pub fn is_blocked(&self, word: &str) -> bool {
        self.blocked.contains_key(word)
    }

    pub fn from_json(data: &Map<String, Value>) -> Result<Self, PersonalError> {
        let mut words = Self::new();
        if let Some(custom_val) = data.get("custom_words") {
            let custom_obj = custom_val.as_object().ok_or_else(|| {
                PersonalError::InvalidFormat("custom_words must be a JSON object".into())
            })?;
            for (word, entry_val) in custom_obj {
                let entry_obj = entry_val.as_object().ok_or_else(|| {
                    PersonalError::InvalidFormat(format!(
                        "custom_words[{word:?}] must be a JSON object"
                    ))
                })?;
                let readings_arr = entry_obj
                    .get("readings")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| {
                        PersonalError::InvalidFormat(format!(
                            "custom_words[{word:?}] missing readings array"
                        ))
                    })?;
                let at = entry_obj
                    .get("at")
                    .and_then(|v| v.as_i64())
                    .ok_or_else(|| {
                        PersonalError::InvalidFormat(format!(
                            "custom_words[{word:?}] missing integer at"
                        ))
                    })?;
                let mut readings = Vec::with_capacity(readings_arr.len());
                for r_val in readings_arr {
                    let r_str = r_val.as_str().ok_or_else(|| {
                        PersonalError::InvalidFormat(format!(
                            "custom_words[{word:?}].readings entries must be strings"
                        ))
                    })?;
                    readings.push(r_str.split_whitespace().map(|s| s.to_string()).collect());
                }
                words.custom.insert(word.clone(), CustomWord { readings, at });
            }
        }
        if let Some(blocked_val) = data.get("blocked_words") {
            let blocked_obj = blocked_val.as_object().ok_or_else(|| {
                PersonalError::InvalidFormat("blocked_words must be a JSON object".into())
            })?;
            for (word, at_val) in blocked_obj {
                let at = at_val.as_i64().ok_or_else(|| {
                    PersonalError::InvalidFormat(format!(
                        "blocked_words[{word:?}] must be an integer"
                    ))
                })?;
                words.blocked.insert(word.clone(), at);
            }
        }
        if let Some(dropped_val) = data.get("dropped_words") {
            let dropped_obj = dropped_val.as_object().ok_or_else(|| {
                PersonalError::InvalidFormat("dropped_words must be a JSON object".into())
            })?;
            for (key, at_val) in dropped_obj {
                let at = at_val.as_i64().ok_or_else(|| {
                    PersonalError::InvalidFormat(format!(
                        "dropped_words[{key:?}] must be an integer"
                    ))
                })?;
                words.dropped.insert(key.clone(), at);
            }
        }
        Ok(words)
    }

    /// Exact port of `UserWords.to_json()`: omits empty sections so users who
    /// never add/block/drop words keep their `model.json` keys unchanged.
    pub fn to_json_map(&self) -> Map<String, Value> {
        let mut out = Map::new();
        if !self.custom.is_empty() {
            let mut custom_map = Map::new();
            for (word, entry) in &self.custom {
                let mut entry_map = Map::new();
                let readings_json: Vec<Value> = entry
                    .readings
                    .iter()
                    .map(|r| Value::String(r.join(" ")))
                    .collect();
                entry_map.insert("readings".to_string(), Value::Array(readings_json));
                entry_map.insert("at".to_string(), Value::Number(Number::from(entry.at)));
                custom_map.insert(word.clone(), Value::Object(entry_map));
            }
            out.insert("custom_words".to_string(), Value::Object(custom_map));
        }
        if !self.blocked.is_empty() {
            let mut blocked_map = Map::new();
            for (word, &at) in &self.blocked {
                blocked_map.insert(word.clone(), Value::Number(Number::from(at)));
            }
            out.insert("blocked_words".to_string(), Value::Object(blocked_map));
        }
        if !self.dropped.is_empty() {
            let mut dropped_map = Map::new();
            for (key, &at) in &self.dropped {
                dropped_map.insert(key.clone(), Value::Number(Number::from(at)));
            }
            out.insert("dropped_words".to_string(), Value::Object(dropped_map));
        }
        out
    }

    /// Exact port of `UserWords.merge(other)`.
    pub fn merge(&mut self, other: &UserWords) {
        for (word, entry) in &other.custom {
            let take = match self.custom.get(word) {
                None => true,
                Some(cur) => cur.at < entry.at,
            };
            if take {
                self.custom.insert(word.clone(), entry.clone());
            }
        }
        for (word, &at) in &other.blocked {
            let e = self.blocked.entry(word.clone()).or_insert(0);
            if at > *e {
                *e = at;
            }
        }
        for (key, &at) in &other.dropped {
            let e = self.dropped.entry(key.clone()).or_insert(0);
            if at > *e {
                *e = at;
            }
        }
        self.settle();
    }

    /// Exact port of `UserWords.settle()`.
    pub fn settle(&mut self) {
        let dropped = &self.dropped;
        self.custom.retain(|word, entry| {
            dropped.get(&drop_key(CUSTOM, word)).copied().unwrap_or(0) < entry.at
        });
        self.blocked.retain(|word, &mut at| {
            dropped.get(&drop_key(BLOCKED, word)).copied().unwrap_or(0) < at
        });
    }

    /// Exact port of `UserWords.drop(kind, word, at)`.
    pub fn drop_entry(&mut self, kind: &str, word: &str, at: i64) {
        self.dropped.insert(drop_key(kind, word), at);
        self.settle();
    }

    /// Exact port of `UserWords.next_time()`.
    pub fn next_time(&self) -> i64 {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);
        let mut best = now_ms;
        for entry in self.custom.values() {
            best = best.max(entry.at.saturating_add(1));
        }
        for &at in self.blocked.values() {
            best = best.max(at.saturating_add(1));
        }
        for &at in self.dropped.values() {
            best = best.max(at.saturating_add(1));
        }
        best
    }

    /// Validated add of a custom word (enforcing `CUSTOM_MAX_CHARS`, `CUSTOM_READINGS`,
    /// CJK check, and `zhuyin::normalize_syllable`). Unblocks the word if blocked.
    /// Returns `Ok(changed)`.
    pub fn add_word(
        &mut self,
        word: &str,
        readings: &[Vec<String>],
    ) -> Result<bool, UserWordError> {
        let word = word.trim();
        validate_custom_word(word)?;
        let normalized = normalize_custom_readings(word, readings)?;
        let changed = self.blocked.contains_key(word)
            || match self.custom.get(word) {
                None => true,
                Some(cur) => cur.readings != normalized,
            };
        if changed {
            let now = self.next_time();
            self.custom.insert(
                word.to_string(),
                CustomWord {
                    readings: normalized,
                    at: now,
                },
            );
            self.drop_entry(BLOCKED, word, now);
        }
        Ok(changed)
    }

    /// Remove a custom word, recording a `CUSTOM` drop timestamp. Returns whether it existed.
    pub fn remove_word(&mut self, word: &str) -> bool {
        let word = word.trim();
        if !self.custom.contains_key(word) {
            return false;
        }
        let now = self.next_time();
        self.drop_entry(CUSTOM, word, now);
        true
    }

    /// Block a word so it is never offered. Returns `Ok(changed)`.
    pub fn block_word(&mut self, word: &str) -> Result<bool, UserWordError> {
        let word = word.trim();
        if !is_printable_word(word) {
            return Err(UserWordError::new("word", "bad word"));
        }
        if self.blocked.contains_key(word) {
            return Ok(false);
        }
        let now = self.next_time();
        self.blocked.insert(word.to_string(), now);
        Ok(true)
    }

    /// Unblock a previously blocked word. Returns whether it was blocked.
    pub fn unblock_word(&mut self, word: &str) -> bool {
        let word = word.trim();
        if !self.blocked.contains_key(word) {
            return false;
        }
        let now = self.next_time();
        self.drop_entry(BLOCKED, word, now);
        true
    }
}

/// Exact port of `user_words.with_custom_words(pack_words, custom)`.
pub fn with_custom_words(
    pack_words: &PackWords,
    custom: &HashMap<String, CustomWord>,
) -> PackWords {
    let custom_count = Tuning::default().custom_count;
    let mut readings = pack_words.readings.clone();
    let mut occ = pack_words.occ.clone();
    for (word, entry) in custom {
        let others = readings.get(word).cloned().unwrap_or_default();
        let mut merged = entry.readings.clone();
        for r in others {
            if !merged.contains(&r) {
                merged.push(r);
            }
        }
        readings.insert(word.clone(), merged);
        let cur_occ = occ.get(word).copied().unwrap_or(0);
        occ.insert(word.clone(), cur_occ.max(custom_count));
    }
    PackWords { readings, occ }
}

// ============================================================================
// Counts (`personal.py` `Counts` and `sync.py` `merge_max`)
// ============================================================================

/// One machine's learned counts plus its `UserWords` record.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Counts {
    pub uni: HashMap<String, i64>,
    pub bi: HashMap<(String, String), i64>,
    pub english: HashMap<String, HashMap<String, i64>>,
    pub picks: HashMap<String, HashMap<String, i64>>,
    pub words: UserWords,
}

impl Counts {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_json(data: &Map<String, Value>) -> Result<Self, PersonalError> {
        let mut counts = Self::new();
        if let Some(uni_val) = data.get("unigram") {
            let uni_obj = uni_val.as_object().ok_or_else(|| {
                PersonalError::InvalidFormat("unigram must be a JSON object".into())
            })?;
            for (word, c_val) in uni_obj {
                let c = c_val.as_i64().ok_or_else(|| {
                    PersonalError::InvalidFormat(format!("unigram[{word:?}] must be an integer"))
                })?;
                counts.uni.insert(word.clone(), c);
            }
        }
        if let Some(bi_val) = data.get("bigram") {
            let bi_obj = bi_val.as_object().ok_or_else(|| {
                PersonalError::InvalidFormat("bigram must be a JSON object".into())
            })?;
            for (key, c_val) in bi_obj {
                let mut parts = key.split('\t');
                let (Some(prev), Some(word), None) = (parts.next(), parts.next(), parts.next())
                else {
                    return Err(PersonalError::InvalidFormat(format!(
                        "bigram key {key:?} must contain exactly one tab"
                    )));
                };
                let c = c_val.as_i64().ok_or_else(|| {
                    PersonalError::InvalidFormat(format!("bigram[{key:?}] must be an integer"))
                })?;
                counts.bi.insert((prev.to_string(), word.to_string()), c);
            }
        }
        if let Some(eng_val) = data.get("english") {
            let eng_obj = eng_val.as_object().ok_or_else(|| {
                PersonalError::InvalidFormat("english must be a JSON object".into())
            })?;
            for (low, forms_val) in eng_obj {
                let forms_obj = forms_val.as_object().ok_or_else(|| {
                    PersonalError::InvalidFormat(format!("english[{low:?}] must be a JSON object"))
                })?;
                let entry = counts.english.entry(low.clone()).or_default();
                for (form, c_val) in forms_obj {
                    let c = c_val.as_i64().ok_or_else(|| {
                        PersonalError::InvalidFormat(format!(
                            "english[{low:?}][{form:?}] must be an integer"
                        ))
                    })?;
                    *entry.entry(form.clone()).or_insert(0) += c;
                }
            }
        }
        if let Some(picks_val) = data.get("picks") {
            let picks_obj = picks_val.as_object().ok_or_else(|| {
                PersonalError::InvalidFormat("picks must be a JSON object".into())
            })?;
            for (symbols, words_val) in picks_obj {
                let words_obj = words_val.as_object().ok_or_else(|| {
                    PersonalError::InvalidFormat(format!(
                        "picks[{symbols:?}] must be a JSON object"
                    ))
                })?;
                let entry = counts.picks.entry(symbols.clone()).or_default();
                for (word, c_val) in words_obj {
                    let c = c_val.as_i64().ok_or_else(|| {
                        PersonalError::InvalidFormat(format!(
                            "picks[{symbols:?}][{word:?}] must be an integer"
                        ))
                    })?;
                    *entry.entry(word.clone()).or_insert(0) += c;
                }
            }
        }
        counts.words = UserWords::from_json(data)?;
        Ok(counts)
    }

    pub fn to_json_map(&self) -> Map<String, Value> {
        let mut out = Map::new();

        let mut uni_map = Map::new();
        for (w, &c) in &self.uni {
            uni_map.insert(w.clone(), Value::Number(Number::from(c)));
        }
        out.insert("unigram".to_string(), Value::Object(uni_map));

        let mut bi_map = Map::new();
        for ((p, w), &c) in &self.bi {
            bi_map.insert(format!("{p}\t{w}"), Value::Number(Number::from(c)));
        }
        out.insert("bigram".to_string(), Value::Object(bi_map));

        let mut eng_map = Map::new();
        for (low, forms) in &self.english {
            let mut f_map = Map::new();
            for (form, &c) in forms {
                f_map.insert(form.clone(), Value::Number(Number::from(c)));
            }
            eng_map.insert(low.clone(), Value::Object(f_map));
        }
        out.insert("english".to_string(), Value::Object(eng_map));

        let mut picks_map = Map::new();
        for (symbols, words) in &self.picks {
            let mut w_map = Map::new();
            for (w, &c) in words {
                w_map.insert(w.clone(), Value::Number(Number::from(c)));
            }
            picks_map.insert(symbols.clone(), Value::Object(w_map));
        }
        out.insert("picks".to_string(), Value::Object(picks_map));

        for (k, v) in self.words.to_json_map() {
            out.insert(k, v);
        }
        out
    }

    pub fn to_json_value(&self) -> Value {
        Value::Object(self.to_json_map())
    }

    /// SHA-256[:16] digest matching `evals/engine_trace.py`'s
    /// `digest(engine.personal.own.to_json())`.
    pub fn counts_digest(&self) -> String {
        python_json_digest(&self.to_json_value())
    }

    /// Exact port of `Counts.add(other)`.
    pub fn add(&mut self, other: &Counts) {
        for (w, &c) in &other.uni {
            *self.uni.entry(w.clone()).or_insert(0) += c;
        }
        for (pair, &c) in &other.bi {
            *self.bi.entry(pair.clone()).or_insert(0) += c;
        }
        for (low, forms) in &other.english {
            let dst = self.english.entry(low.clone()).or_default();
            for (form, &c) in forms {
                *dst.entry(form.clone()).or_insert(0) += c;
            }
        }
        for (symbols, words) in &other.picks {
            let dst = self.picks.entry(symbols.clone()).or_default();
            for (word, &c) in words {
                *dst.entry(word.clone()).or_insert(0) += c;
            }
        }
        self.words.merge(&other.words);
    }

    /// Exact port of `Counts.forget(keys)`.
    pub fn forget(&mut self, keys: &HashSet<String>) {
        if keys.is_empty() {
            return;
        }
        let mut gone: HashSet<String> = HashSet::new();
        for w in self.uni.keys() {
            if keys.contains(&drop_key(LEARNED, w)) {
                gone.insert(w.clone());
            }
        }
        for (p, w) in self.bi.keys() {
            if keys.contains(&drop_key(LEARNED, p)) {
                gone.insert(p.clone());
            }
            if keys.contains(&drop_key(LEARNED, w)) {
                gone.insert(w.clone());
            }
        }
        for ws in self.picks.values() {
            for w in ws.keys() {
                if keys.contains(&drop_key(LEARNED, w)) {
                    gone.insert(w.clone());
                }
            }
        }
        self.uni.retain(|w, _| !gone.contains(w));
        self.bi
            .retain(|(p, w), _| !gone.contains(p) && !gone.contains(w));
        for ws in self.picks.values_mut() {
            ws.retain(|w, _| !gone.contains(w));
        }
        self.picks.retain(|_, ws| !ws.is_empty());
        self.english
            .retain(|low, _| !keys.contains(&drop_key(LEARNED, low)));
    }

    /// Exact port of `Counts.catch_up(dropped)`.
    pub fn catch_up(&mut self, dropped: &HashMap<String, i64>) {
        let mut newer: HashMap<String, i64> = HashMap::new();
        for (key, &at) in dropped {
            if self.words.dropped.get(key).copied().unwrap_or(0) < at {
                newer.insert(key.clone(), at);
            }
        }
        if !newer.is_empty() {
            let keys: HashSet<String> = newer.keys().cloned().collect();
            self.forget(&keys);
            for (k, at) in newer {
                self.words.dropped.insert(k, at);
            }
            self.words.settle();
        }
    }
}

/// Exact port of `ime/sync.py`'s `merge_max(a, b)`.
pub fn merge_max(a: &Value, b: &Value) -> Result<Value, PersonalError> {
    let a_obj = a
        .as_object()
        .ok_or_else(|| PersonalError::InvalidFormat("merge_max input a must be object".into()))?;
    let b_obj = b
        .as_object()
        .ok_or_else(|| PersonalError::InvalidFormat("merge_max input b must be object".into()))?;

    let mut seen_order: Vec<String> = Vec::new();
    let mut seen_set: HashSet<String> = HashSet::new();
    for obj in [a_obj, b_obj] {
        if let Some(arr) = obj.get("english_seen").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    if seen_set.insert(s.to_string()) {
                        seen_order.push(s.to_string());
                    }
                }
            }
        }
    }

    let mut ours = Counts::from_json(a_obj)?;
    let mut theirs = Counts::from_json(b_obj)?;
    theirs.catch_up(&ours.words.dropped);
    ours.catch_up(&theirs.words.dropped);
    ours.words.merge(&theirs.words);

    let mut out = ours.words.to_json_map();

    let mut uni = ours.uni.clone();
    for (k, &v) in &theirs.uni {
        let e = uni.entry(k.clone()).or_insert(0);
        if v > *e {
            *e = v;
        }
    }
    out.insert(
        "unigram".to_string(),
        Value::Object(
            uni.into_iter()
                .map(|(k, v)| (k, Value::Number(Number::from(v))))
                .collect(),
        ),
    );

    let mut bi = ours.bi.clone();
    for (pair, &v) in &theirs.bi {
        let e = bi.entry(pair.clone()).or_insert(0);
        if v > *e {
            *e = v;
        }
    }
    out.insert(
        "bigram".to_string(),
        Value::Object(
            bi.into_iter()
                .map(|((p, w), v)| (format!("{p}\t{w}"), Value::Number(Number::from(v))))
                .collect(),
        ),
    );

    let mut english = ours.english.clone();
    for (low, forms) in &theirs.english {
        let mine = english.entry(low.clone()).or_default();
        for (form, &v) in forms {
            let e = mine.entry(form.clone()).or_insert(0);
            if v > *e {
                *e = v;
            }
        }
    }
    out.insert(
        "english".to_string(),
        Value::Object(
            english
                .into_iter()
                .map(|(low, forms)| {
                    (
                        low,
                        Value::Object(
                            forms
                                .into_iter()
                                .map(|(f, v)| (f, Value::Number(Number::from(v))))
                                .collect(),
                        ),
                    )
                })
                .collect(),
        ),
    );

    let mut picks = ours.picks.clone();
    for (symbols, words) in &theirs.picks {
        let mine = picks.entry(symbols.clone()).or_default();
        for (word, &v) in words {
            let e = mine.entry(word.clone()).or_insert(0);
            if v > *e {
                *e = v;
            }
        }
    }
    out.insert(
        "picks".to_string(),
        Value::Object(
            picks
                .into_iter()
                .map(|(sym, words)| {
                    (
                        sym,
                        Value::Object(
                            words
                                .into_iter()
                                .map(|(w, v)| (w, Value::Number(Number::from(v))))
                                .collect(),
                        ),
                    )
                })
                .collect(),
        ),
    );

    out.insert(
        "english_seen".to_string(),
        Value::Array(seen_order.into_iter().map(Value::String).collect()),
    );
    Ok(Value::Object(out))
}

// ============================================================================
// Peer Discovery (`personal.py` `read_others`)
// ============================================================================

fn file_mtime_nanos(path: &Path) -> io::Result<u128> {
    let meta = fs::metadata(path)?;
    let modified = meta.modified()?;
    Ok(modified
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0))
}

/// Exact port of `personal.read_others(shared_dir, mine, known, wait=False)`.
pub fn read_others(
    shared_dir: Option<&Path>,
    mine: &str,
    known: &HashMap<PathBuf, u128>,
    wait: bool,
    icloud_timeout: Duration,
) -> (HashMap<PathBuf, (u128, Counts)>, HashSet<PathBuf>) {
    let mut changed = HashMap::new();
    let mut present = HashSet::new();
    let Some(dir) = shared_dir else {
        return (changed, present);
    };
    if !dir.is_dir() {
        return (changed, present);
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return (changed, present);
    };
    let mut names: HashSet<String> = entries
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();

    let snapshot_names: Vec<String> = names.iter().cloned().collect();
    for name in snapshot_names {
        if let Some(real) = evicted_name(&name) {
            if real != mine && is_shared_file(real) {
                let path = dir.join(real);
                if fetch_from_icloud_with_timeout(&path, wait, icloud_timeout) && path.exists() {
                    names.insert(real.to_string());
                }
            }
        }
    }

    for name in names {
        if name == mine || !is_shared_file(&name) {
            continue;
        }
        let path = dir.join(&name);
        let Ok(mtime) = file_mtime_nanos(&path) else {
            continue;
        };
        present.insert(path.clone());
        if known.get(&path).copied() == Some(mtime) {
            continue;
        }
        let Ok(text) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        let Ok(counts) = Counts::from_json(&obj) else {
            continue;
        };
        changed.insert(path, (mtime, counts));
    }
    (changed, present)
}

// ============================================================================
// PersonalModel (`personal.py` `PersonalModel`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LearnedWord {
    pub word: String,
    pub count: i64,
    pub picks: i64,
}

#[derive(Debug, Clone)]
pub struct SaveSnapshot {
    pub path: PathBuf,
    pub data: Value,
    pub shared_dir: Option<PathBuf>,
    pub support_dir: PathBuf,
    pub known_mtimes: HashMap<PathBuf, u128>,
    pub pruned: bool,
    pub icloud_timeout: Duration,
}

#[derive(Debug, Clone)]
pub struct ScanResult {
    pub updates: HashMap<PathBuf, (u128, Counts)>,
    pub removed: HashSet<PathBuf>,
    pub pruned: bool,
}

fn most_common_form(forms: &HashMap<String, i64>) -> Option<&str> {
    forms
        .iter()
        .max_by(|(fa, ca), (fb, cb)| ca.cmp(cb).then_with(|| fb.cmp(fa)))
        .map(|(f, _)| f.as_str())
}

/// Exact port of `personal.PersonalModel` with lossless unknown-key preservation
/// and corrupt-file overwrite protection.
#[derive(Debug, Clone)]
pub struct PersonalModel {
    pub path: PathBuf,
    pub shared_dir: Option<PathBuf>,
    pub own: Counts,
    pub summed: Counts,
    seen_order: VecDeque<String>,
    seen_set: HashSet<String>,
    /// Unknown top-level JSON keys from `model.json`, preserved across load/save.
    pub extra_fields: Map<String, Value>,
    /// True when an existing `model.json` failed JSON parsing; refuses destructive save.
    pub dirty_corrupt: bool,
    pub corrupt_reason: Option<String>,
    /// True when in-memory counts or user words changed since the last load/save.
    pub dirty: bool,
    last_disk_mtime: Option<u128>,
    others: HashMap<PathBuf, (u128, Counts)>,
    support_dir: PathBuf,
    icloud_timeout: Duration,
}

impl PersonalModel {
    /// Create an in-memory-only `PersonalModel` (never persisted unless explicitly saved).
    pub fn in_memory() -> Self {
        Self {
            path: PathBuf::new(),
            shared_dir: None,
            own: Counts::new(),
            summed: Counts::new(),
            seen_order: VecDeque::new(),
            seen_set: HashSet::new(),
            extra_fields: Map::new(),
            dirty_corrupt: false,
            corrupt_reason: None,
            dirty: false,
            last_disk_mtime: None,
            others: HashMap::new(),
            support_dir: default_support_dir(),
            icloud_timeout: Duration::from_secs(10),
        }
    }

    /// Open `model.json` strictly (matching `PersonalModel(path, shared_dir=...)`).
    /// Returns `Err(PersonalError::CorruptFile)` on malformed JSON and NEVER touches the file.
    pub fn open(
        path: impl AsRef<Path>,
        shared_dir: Option<PathBuf>,
    ) -> Result<Self, PersonalError> {
        Self::open_with_options(
            path,
            shared_dir,
            default_support_dir(),
            Duration::from_secs(10),
        )
    }

    /// Open `model.json` with explicit support dir and iCloud wait timeout (ideal for tests).
    pub fn open_with_options(
        path: impl AsRef<Path>,
        shared_dir: Option<PathBuf>,
        support_dir: PathBuf,
        icloud_timeout: Duration,
    ) -> Result<Self, PersonalError> {
        let path = path.as_ref().to_path_buf();
        if shared_dir.is_some()
            && !fetch_from_icloud_with_timeout(&path, true, icloud_timeout)
        {
            return Err(PersonalError::CloudNotReady(format!(
                "{} is still in iCloud; keep the folder downloaded",
                path.display()
            )));
        }
        if shared_dir.is_some() && !path.exists() && saved_shared_file_in(&support_dir, &path) {
            return Err(PersonalError::CloudNotReady(format!(
                "{} is missing though counts were saved there; is iCloud Drive ready? \
                 If the file is really gone, run ime/sync.py disable, then enable.",
                path.display()
            )));
        }

        let mut model = Self {
            path: path.clone(),
            shared_dir: shared_dir.clone(),
            own: Counts::new(),
            summed: Counts::new(),
            seen_order: VecDeque::new(),
            seen_set: HashSet::new(),
            extra_fields: Map::new(),
            dirty_corrupt: false,
            corrupt_reason: None,
            dirty: false,
            last_disk_mtime: None,
            others: HashMap::new(),
            support_dir,
            icloud_timeout,
        };

        if path.exists() {
            model.last_disk_mtime = file_mtime_nanos(&path).ok();
            let text = fs::read_to_string(&path)?;
            let parsed: Value = serde_json::from_str(&text).map_err(|e| {
                PersonalError::CorruptFile {
                    path: path.clone(),
                    reason: e.to_string(),
                }
            })?;
            let Some(obj) = parsed.as_object() else {
                return Err(PersonalError::CorruptFile {
                    path,
                    reason: "root JSON value is not an object".to_string(),
                });
            };
            model.own = Counts::from_json(obj).map_err(|e| PersonalError::CorruptFile {
                path: path.clone(),
                reason: e.to_string(),
            })?;
            if let Some(arr) = obj.get("english_seen").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(raw) = item.as_str() {
                        let key = if is_occurrence_hash(raw) {
                            raw.to_string()
                        } else {
                            occurrence_key(raw)
                        };
                        if model.seen_set.insert(key.clone()) {
                            model.seen_order.push_back(key);
                        }
                    }
                }
            }
            for (k, v) in obj {
                if !KNOWN_MODEL_KEYS.contains(&k.as_str()) {
                    model.extra_fields.insert(k.clone(), v.clone());
                }
            }
        }

        let mine = model
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
        let (others, _) = read_others(
            model.shared_dir.as_deref(),
            &mine,
            &HashMap::new(),
            true,
            model.icloud_timeout,
        );
        model.others = others;
        model.re_sum();
        Ok(model)
    }

    /// Open `model.json` leniently for embedded IME runtime: if an existing file
    /// is corrupt, starts with empty in-memory counts and sets `dirty_corrupt = true`
    /// so `save()` refuses to overwrite the corrupt file on disk.
    pub fn open_lenient(
        path: impl AsRef<Path>,
        shared_dir: Option<PathBuf>,
        support_dir: PathBuf,
        icloud_timeout: Duration,
    ) -> Self {
        let p = path.as_ref().to_path_buf();
        match Self::open_with_options(&p, shared_dir.clone(), support_dir.clone(), icloud_timeout) {
            Ok(model) => model,
            Err(PersonalError::CorruptFile { reason, .. }) => Self {
                path: p,
                shared_dir,
                own: Counts::new(),
                summed: Counts::new(),
                seen_order: VecDeque::new(),
                seen_set: HashSet::new(),
                extra_fields: Map::new(),
                dirty_corrupt: true,
                corrupt_reason: Some(reason),
                dirty: false,
                last_disk_mtime: None,
                others: HashMap::new(),
                support_dir,
                icloud_timeout,
            },
            Err(e) => Self {
                path: p,
                shared_dir,
                own: Counts::new(),
                summed: Counts::new(),
                seen_order: VecDeque::new(),
                seen_set: HashSet::new(),
                extra_fields: Map::new(),
                dirty_corrupt: true,
                corrupt_reason: Some(e.to_string()),
                dirty: false,
                last_disk_mtime: None,
                others: HashMap::new(),
                support_dir,
                icloud_timeout,
            },
        }
    }

    // ------------------------------------------------------------ accessors

    pub fn uni(&self) -> &HashMap<String, i64> {
        &self.summed.uni
    }

    pub fn bi(&self) -> &HashMap<(String, String), i64> {
        &self.summed.bi
    }

    pub fn english(&self) -> &HashMap<String, HashMap<String, i64>> {
        &self.summed.english
    }

    pub fn picks(&self) -> &HashMap<String, HashMap<String, i64>> {
        &self.summed.picks
    }

    pub fn words(&self) -> &UserWords {
        &self.summed.words
    }

    pub fn unigram(&self, word: &str) -> i64 {
        self.summed.uni.get(word).copied().unwrap_or(0)
    }

    pub fn bigram(&self, prev: &str, word: &str) -> i64 {
        self.summed
            .bi
            .get(&(prev.to_string(), word.to_string()))
            .copied()
            .unwrap_or(0)
    }

    pub fn pick_count(&self, symbols: &str, word: &str) -> i64 {
        self.summed
            .picks
            .get(symbols)
            .and_then(|ws| ws.get(word))
            .copied()
            .unwrap_or(0)
    }

    pub fn picks_for(&self, symbols: &str) -> Option<&HashMap<String, i64>> {
        self.summed.picks.get(symbols)
    }

    pub fn phrase_counts(&self) -> &HashMap<String, i64> {
        &self.summed.uni
    }

    pub fn total(&self) -> i64 {
        self.summed.uni.values().sum()
    }

    pub fn seen_keys(&self) -> &VecDeque<String> {
        &self.seen_order
    }

    pub fn english_terms(&self) -> impl Iterator<Item = &str> {
        self.summed.english.keys().map(|s| s.as_str())
    }

    // ------------------------------------------------------------ summing

    pub fn re_sum(&mut self) {
        let mut combined_words = UserWords::new();
        combined_words.merge(&self.own.words);
        for (_, peer) in self.others.values() {
            combined_words.merge(&peer.words);
        }

        self.summed = Counts::new();
        self.own.catch_up(&combined_words.dropped);
        self.summed.add(&self.own);

        for (_, peer) in self.others.values_mut() {
            peer.catch_up(&combined_words.dropped);
            self.summed.add(peer);
        }
    }

    // ------------------------------------------------------------ learning

    pub fn learn(&mut self, word: &str, prev: Option<&str>) {
        self.learn_with_sign(word, prev, 1);
    }

    pub fn unlearn(&mut self, word: &str, prev: Option<&str>) {
        self.learn_with_sign(word, prev, -1);
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub fn learn_with_sign(&mut self, word: &str, prev: Option<&str>, sign: i64) {
        let prev = prev.filter(|p| !p.is_empty());
        for counts in [&mut self.own, &mut self.summed] {
            let entry = counts.uni.entry(word.to_string()).or_insert(0);
            *entry += sign;
            if *entry <= 0 {
                counts.uni.remove(word);
            }
            if let Some(p) = prev {
                let key = (p.to_string(), word.to_string());
                let b_entry = counts.bi.entry(key.clone()).or_insert(0);
                *b_entry += sign;
                if *b_entry <= 0 {
                    counts.bi.remove(&key);
                }
            }
        }
        self.dirty = true;
    }

    pub fn record_pick(&mut self, symbols: &str, word: &str) {
        self.learn_pick(symbols, word, 1);
    }

    pub fn unlearn_pick(&mut self, symbols: &str, word: &str) {
        self.learn_pick(symbols, word, -1);
    }

    pub fn learn_pick(&mut self, symbols: &str, word: &str, sign: i64) {
        for counts in [&mut self.own, &mut self.summed] {
            let remove_sym = {
                let words = counts.picks.entry(symbols.to_string()).or_default();
                let entry = words.entry(word.to_string()).or_insert(0);
                *entry += sign;
                if *entry <= 0 {
                    words.remove(word);
                }
                words.is_empty()
            };
            if remove_sym {
                counts.picks.remove(symbols);
            }
        }
        self.dirty = true;
    }

    /// Exact port of `PersonalModel.learn_english(word, sign=1)`.
    pub fn learn_english(&mut self, word: &str, sign: i64) -> bool {
        let max_len = Tuning::default().english_max_len;
        let is_term = (2..=max_len).contains(&word.len()) && is_english_word(word);
        let low = word.to_lowercase();
        if !is_term || (sign > 0 && is_english_stopword(&low)) {
            return false;
        }
        for counts in [&mut self.own, &mut self.summed] {
            let remove_low = {
                let forms = counts.english.entry(low.clone()).or_default();
                let entry = forms.entry(word.to_string()).or_insert(0);
                *entry += sign;
                if *entry <= 0 {
                    forms.remove(word);
                }
                forms.is_empty()
            };
            if remove_low {
                counts.english.remove(&low);
            }
        }
        self.dirty = true;
        true
    }

    /// Exact port of `PersonalModel.english_form(low)`.
    pub fn english_form(&self, low: &str) -> Option<&str> {
        let min_count = Tuning::default().english_min_count as i64;
        let forms = self.summed.english.get(low)?;
        let total: i64 = forms.values().sum();
        if total >= min_count {
            most_common_form(forms)
        } else {
            None
        }
    }

    /// Exact port of `PersonalModel.first_sighting(key)`.
    pub fn first_sighting(&mut self, key: &str) -> bool {
        if self.seen_set.contains(key) {
            return false;
        }
        let limit = Tuning::default().seen_limit;
        let owned = key.to_string();
        self.seen_set.insert(owned.clone());
        self.seen_order.push_back(owned);
        while self.seen_order.len() > limit {
            if let Some(oldest) = self.seen_order.pop_front() {
                self.seen_set.remove(&oldest);
            }
        }
        self.dirty = true;
        true
    }

    // ------------------------------------------------------------ user words

    pub fn add_custom(&mut self, word: &str, readings: Vec<Vec<String>>) {
        let now = self.words().next_time();
        self.own
            .words
            .custom
            .insert(word.to_string(), CustomWord { readings, at: now });
        self.own.words.drop_entry(BLOCKED, word, now);
        self.re_sum();
        self.dirty = true;
    }

    /// Validated `add_custom` enforcing `user_words.py` rules.
    pub fn add_word(
        &mut self,
        word: &str,
        readings: &[Vec<String>],
    ) -> Result<bool, UserWordError> {
        let word = word.trim();
        validate_custom_word(word)?;
        let normalized = normalize_custom_readings(word, readings)?;
        let changed = self.words().blocked.contains_key(word)
            || match self.words().custom.get(word) {
                None => true,
                Some(cur) => cur.readings != normalized,
            };
        if changed {
            self.add_custom(word, normalized);
        }
        Ok(changed)
    }

    pub fn remove_custom(&mut self, word: &str) {
        let now = self.words().next_time();
        self.own.words.drop_entry(CUSTOM, word, now);
        self.re_sum();
        self.dirty = true;
    }

    pub fn remove_word(&mut self, word: &str) -> bool {
        let word = word.trim();
        if !self.words().custom.contains_key(word) {
            return false;
        }
        self.remove_custom(word);
        true
    }

    pub fn block(&mut self, word: &str) {
        let now = self.words().next_time();
        self.own.words.blocked.insert(word.to_string(), now);
        self.re_sum();
        self.dirty = true;
    }

    pub fn block_word(&mut self, word: &str) -> Result<bool, UserWordError> {
        let word = word.trim();
        if !is_printable_word(word) {
            return Err(UserWordError::new("word", "bad word"));
        }
        if self.words().blocked.contains_key(word) {
            return Ok(false);
        }
        self.block(word);
        Ok(true)
    }

    pub fn unblock(&mut self, word: &str) {
        let now = self.words().next_time();
        self.own.words.drop_entry(BLOCKED, word, now);
        self.re_sum();
        self.dirty = true;
    }

    pub fn unblock_word(&mut self, word: &str) -> bool {
        let word = word.trim();
        if !self.words().blocked.contains_key(word) {
            return false;
        }
        self.unblock(word);
        true
    }

    /// Exact port of `PersonalModel.forget(word)`.
    pub fn forget(&mut self, word: &str) {
        let mut keys = HashSet::new();
        keys.insert(drop_key(LEARNED, word));
        self.own.forget(&keys);
        let now = self.words().next_time();
        self.own.words.drop_entry(LEARNED, word, now);
        self.re_sum();
        self.dirty = true;
    }

    pub fn has_learned(&self, word: &str) -> bool {
        self.summed.uni.contains_key(word)
            || self.summed.english.contains_key(&word.to_lowercase())
            || self.summed.picks.values().any(|ws| ws.contains_key(word))
    }

    /// Exact port of `PersonalModel.learned_words()`.
    pub fn learned_words(&self) -> Vec<LearnedWord> {
        let mut counts: BTreeMap<String, i64> = self
            .summed
            .uni
            .iter()
            .map(|(w, &c)| (w.clone(), c))
            .collect();
        for forms in self.summed.english.values() {
            if let Some(form) = most_common_form(forms) {
                let total: i64 = forms.values().sum();
                let entry = counts.entry(form.to_string()).or_insert(0);
                if total > *entry {
                    *entry = total;
                }
            }
        }
        let mut picks: HashMap<String, i64> = HashMap::new();
        for ws in self.summed.picks.values() {
            for (w, &c) in ws {
                *picks.entry(w.clone()).or_insert(0) += c;
            }
        }
        let mut all_words: HashSet<String> = counts.keys().cloned().collect();
        all_words.extend(picks.keys().cloned());
        let mut out: Vec<LearnedWord> = all_words
            .into_iter()
            .map(|word| LearnedWord {
                count: counts.get(&word).copied().unwrap_or(0),
                picks: picks.get(&word).copied().unwrap_or(0),
                word,
            })
            .collect();
        out.sort_by(|a, b| {
            b.count
                .cmp(&a.count)
                .then_with(|| b.picks.cmp(&a.picks))
                .then_with(|| a.word.cmp(&b.word))
        });
        out
    }

    // ------------------------------------------------------------ serialization & persistence

    pub fn own_to_json(&self) -> Value {
        self.own.to_json_value()
    }

    pub fn own_counts_digest(&self) -> String {
        self.own.counts_digest()
    }

    /// Build the full JSON object written to `model.json`:
    /// unknown preserved keys + `own.to_json_map()` + `english_seen`.
    pub fn to_persisted_json(&self) -> Value {
        let mut data = self.extra_fields.clone();
        for (k, v) in self.own.to_json_map() {
            data.insert(k, v);
        }
        data.insert(
            "english_seen".to_string(),
            Value::Array(
                self.seen_order
                    .iter()
                    .map(|k| Value::String(k.clone()))
                    .collect(),
            ),
        );
        Value::Object(data)
    }

    /// Exact port of `PersonalModel.snapshot_for_save()`, refusing when `dirty_corrupt`.
    pub fn snapshot_for_save(&mut self) -> Result<SaveSnapshot, PersonalError> {
        if self.dirty_corrupt {
            return Err(PersonalError::CorruptFileProtected(self.path.clone()));
        }
        let english_limit = Tuning::default().english_limit;
        let mut pruned = false;
        if self.own.english.len() > english_limit {
            let before = self.own.english.len();
            self.own
                .english
                .retain(|_, forms| forms.values().sum::<i64>() >= 2);
            pruned = self.own.english.len() < before;
        }
        let data = self.to_persisted_json();
        let known_mtimes = self
            .others
            .iter()
            .map(|(p, (m, _))| (p.clone(), *m))
            .collect();
        Ok(SaveSnapshot {
            path: self.path.clone(),
            data,
            shared_dir: self.shared_dir.clone(),
            support_dir: self.support_dir.clone(),
            known_mtimes,
            pruned,
            icloud_timeout: self.icloud_timeout,
        })
    }

    /// Exact port of `PersonalModel.write_and_scan(snapshot, wait=False)`.
    pub fn write_and_scan(
        snapshot: &SaveSnapshot,
        wait: bool,
    ) -> Result<ScanResult, PersonalError> {
        atomic_write_json(&snapshot.path, &snapshot.data, true)?;
        if snapshot.shared_dir.is_some() {
            remember_shared_file_in(&snapshot.support_dir, &snapshot.path);
        }
        let mine = snapshot
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("");
        let (updates, present) = read_others(
            snapshot.shared_dir.as_deref(),
            mine,
            &snapshot.known_mtimes,
            wait,
            snapshot.icloud_timeout,
        );
        let removed: HashSet<PathBuf> = snapshot
            .known_mtimes
            .keys()
            .filter(|p| !present.contains(*p))
            .cloned()
            .collect();
        Ok(ScanResult {
            updates,
            removed,
            pruned: snapshot.pruned,
        })
    }

    /// Exact port of `PersonalModel.apply_others(scan_result)`.
    pub fn apply_others(&mut self, scan: ScanResult) -> bool {
        let changed = scan.pruned || !scan.updates.is_empty() || !scan.removed.is_empty();
        for p in scan.removed {
            self.others.remove(&p);
        }
        for (p, entry) in scan.updates {
            self.others.insert(p, entry);
        }
        if changed {
            self.re_sum();
        }
        changed
    }

    /// Scan `shared_dir` for new, modified, or removed peer files and merge them.
    pub fn merge_peers(&mut self, wait: bool) -> bool {
        let known_mtimes: HashMap<PathBuf, u128> = self
            .others
            .iter()
            .map(|(p, (m, _))| (p.clone(), *m))
            .collect();
        let mine = self
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("");
        let (updates, present) = read_others(
            self.shared_dir.as_deref(),
            mine,
            &known_mtimes,
            wait,
            self.icloud_timeout,
        );
        let removed: HashSet<PathBuf> = known_mtimes
            .keys()
            .filter(|p| !present.contains(*p))
            .cloned()
            .collect();
        self.apply_others(ScanResult {
            updates,
            removed,
            pruned: false,
        })
    }

    /// When running without `shared_dir` (e.g. multiple apps sharing a single
    /// local `model.json` under Windows TSF), merge newer on-disk counts via
    /// `merge_max` before writing so another process's commits are never wiped.
    fn merge_disk_if_newer(&mut self) -> Result<(), PersonalError> {
        if self.path.as_os_str().is_empty() || !self.path.exists() {
            return Ok(());
        }
        let disk_mtime = match file_mtime_nanos(&self.path) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(PersonalError::Io(e)),
        };
        if let Some(last) = self.last_disk_mtime {
            if disk_mtime <= last {
                return Ok(());
            }
        }
        let text = match fs::read_to_string(&self.path) {
            Ok(t) => t,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(PersonalError::Io(e)),
        };
        let disk_val: Value =
            serde_json::from_str(&text).map_err(|e| PersonalError::CorruptFile {
                path: self.path.clone(),
                reason: e.to_string(),
            })?;
        let Some(disk_obj) = disk_val.as_object() else {
            return Err(PersonalError::CorruptFile {
                path: self.path.clone(),
                reason: "root JSON value is not an object".to_string(),
            });
        };

        let ours_val = self.to_persisted_json();
        let merged = merge_max(&disk_val, &ours_val)?;
        let merged_obj = merged.as_object().ok_or_else(|| {
            PersonalError::InvalidFormat("merge_max result is not a JSON object".into())
        })?;
        self.own = Counts::from_json(merged_obj)?;

        self.seen_order.clear();
        self.seen_set.clear();
        let limit = Tuning::default().seen_limit;
        if let Some(arr) = merged_obj.get("english_seen").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(raw) = item.as_str() {
                    let key = if is_occurrence_hash(raw) {
                        raw.to_string()
                    } else {
                        occurrence_key(raw)
                    };
                    if self.seen_set.insert(key.clone()) {
                        self.seen_order.push_back(key);
                        while self.seen_order.len() > limit {
                            if let Some(oldest) = self.seen_order.pop_front() {
                                self.seen_set.remove(&oldest);
                            }
                        }
                    }
                }
            }
        }
        for (k, v) in disk_obj {
            if !KNOWN_MODEL_KEYS.contains(&k.as_str()) {
                self.extra_fields
                    .entry(k.clone())
                    .or_insert_with(|| v.clone());
            }
        }

        self.last_disk_mtime = Some(disk_mtime);
        self.re_sum();
        Ok(())
    }

    /// Atomically save this machine's counts and merge peer updates.
    /// Returns `Err(PersonalError::CorruptFileProtected)` without touching disk
    /// if the model was loaded from a corrupt file.
    /// Returns `Ok(false)` without touching disk if no mutations occurred since
    /// the last load or save.
    pub fn save(&mut self) -> Result<bool, PersonalError> {
        if self.path.as_os_str().is_empty() {
            return Ok(false);
        }
        if self.dirty_corrupt {
            return Err(PersonalError::CorruptFileProtected(self.path.clone()));
        }
        if !self.dirty {
            return Ok(false);
        }
        if self.shared_dir.is_none() {
            self.merge_disk_if_newer()?;
        }
        let snapshot = self.snapshot_for_save()?;
        let scan = Self::write_and_scan(&snapshot, false)?;
        self.dirty = false;
        self.last_disk_mtime = file_mtime_nanos(&self.path).ok();
        Ok(self.apply_others(scan))
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let path = env::temp_dir().join(format!("zhiyin_personal_test_{label}_{pid}_{id}"));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn zhiyin_reading() -> Vec<Vec<String>> {
        vec![vec!["ㄓˉ".to_string(), "ㄧㄣˉ".to_string()]]
    }

    // ---- SHA-256 & Python digest compatibility ----

    #[test]
    fn test_sha256_and_python_digests_exact() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );

        // Exact matches against Python `user_words.drop_key`, `english.occurrence_key`,
        // and `evals/engine_trace.py` `digest(own.to_json())`.
        assert_eq!(drop_key(LEARNED, "指引"), "bd6c8b0572c461ac");
        assert_eq!(drop_key(LEARNED, "RUST"), "b551013fcd15b802");
        assert_eq!(drop_key(CUSTOM, "知音"), "b1a1fb12a3c2e972");
        assert_eq!(drop_key(BLOCKED, "烏梅"), "d1cc1ddeca84fa8a");
        assert_eq!(occurrence_key("我用 Rust"), "385f64338b33a025");

        let mut counts = Counts::new();
        counts.uni.insert("我們".to_string(), 3);
        counts.uni.insert("知音".to_string(), 1);
        counts
            .bi
            .insert(("我們".to_string(), "知音".to_string()), 1);
        counts
            .english
            .entry("rust".to_string())
            .or_default()
            .insert("Rust".to_string(), 2);
        counts
            .picks
            .entry("ㄓㄧ".to_string())
            .or_default()
            .insert("知音".to_string(), 1);
        assert_eq!(counts.counts_digest(), "74aba7d76554105a");
    }

    // ---- UserWords tests (mirroring tests/test_user_lexicon.py) ----

    #[test]
    fn test_nothing_said_leaves_counts_file_as_it_was() {
        assert!(UserWords::new().to_json_map().is_empty());
        let old: Value = serde_json::json!({
            "unigram": {"我們": 3},
            "bigram": {},
            "english": {},
            "picks": {}
        });
        let counts = Counts::from_json(old.as_object().unwrap()).unwrap();
        assert_eq!(counts.to_json_value(), old);
    }

    #[test]
    fn test_user_words_round_trip_and_no_plaintext_forgotten() {
        let mut words = UserWords::new();
        words.custom.insert(
            "知音".to_string(),
            CustomWord {
                readings: zhiyin_reading(),
                at: 5,
            },
        );
        words.blocked.insert("烏梅".to_string(), 6);
        words.drop_entry(LEARNED, "指引", 7);

        let json_val = Value::Object(words.to_json_map());
        let text = serde_json::to_string(&json_val).unwrap();
        assert!(!text.contains("指引"));

        let parsed: Value = serde_json::from_str(&text).unwrap();
        let again = UserWords::from_json(parsed.as_object().unwrap()).unwrap();
        assert_eq!(again, words);
    }

    #[test]
    fn test_newest_choice_wins_in_either_order() {
        for (added, removed, kept) in [(1, 2, false), (3, 2, true), (2, 2, false)] {
            let mut adder = UserWords::new();
            adder.custom.insert(
                "知音".to_string(),
                CustomWord {
                    readings: zhiyin_reading(),
                    at: added,
                },
            );
            let mut remover = UserWords::new();
            remover.drop_entry(CUSTOM, "知音", removed);

            for order in [[&adder, &remover], [&remover, &adder]] {
                let mut merged = UserWords::new();
                for w in order {
                    merged.merge(w);
                }
                assert_eq!(
                    merged.custom.contains_key("知音"),
                    kept,
                    "added={added}, removed={removed}"
                );
            }
        }
    }

    #[test]
    fn test_next_time_beats_future_clock() {
        let mut words = UserWords::new();
        let ahead = 1_000_000_000_000_000i64;
        words.blocked.insert("烏梅".to_string(), ahead);
        assert!(words.next_time() > ahead);
    }

    #[test]
    fn test_user_words_validation_and_normalization() {
        let mut words = UserWords::new();
        // Invalid words rejected with reason "word"
        for bad in ["", "好", "Rust好", "你\n好", &"好".repeat(21)] {
            let err = words.add_word(bad, &zhiyin_reading()).unwrap_err();
            assert_eq!(err.reason, "word", "expected word error for {bad:?}");
        }
        // Invalid readings rejected with reason "reading"
        assert_eq!(
            words.add_word("知音", &[]).unwrap_err().reason,
            "reading"
        );
        assert_eq!(
            words
                .add_word("知音", &[vec!["ㄓˉ".to_string()]])
                .unwrap_err()
                .reason,
            "reading"
        );
        assert_eq!(
            words
                .add_word("知音", &[vec!["abc".to_string(), "ㄧㄣˉ".to_string()]])
                .unwrap_err()
                .reason,
            "reading"
        );

        // Syllable normalization via crate::zhuyin (unmarked 1st tone & leading neutral tone)
        let changed = words
            .add_word("知音", &[vec!["ㄓ".to_string(), "˙ㄧㄣ".to_string()]])
            .unwrap();
        assert!(changed);
        assert_eq!(
            words.custom["知音"].readings,
            vec![vec!["ㄓˉ".to_string(), "ㄧㄣ˙".to_string()]]
        );
        // Re-adding identical reading is a no-op
        assert!(!words
            .add_word("知音", &[vec!["ㄓˉ".to_string(), "ㄧㄣ˙".to_string()]])
            .unwrap());

        // Exceeding CUSTOM_READINGS (8) is rejected
        let too_many: Vec<Vec<String>> = ["ㄅㄚ", "ㄆㄚ", "ㄇㄚ", "ㄈㄚ", "ㄉㄚ", "ㄊㄚ", "ㄋㄚ", "ㄌㄚ", "ㄍㄚ"]
            .iter()
            .map(|s| vec![s.to_string(), "ㄧㄣ".to_string()])
            .collect();
        assert_eq!(
            words.add_word("知音", &too_many).unwrap_err().reason,
            "reading"
        );

        // Block / unblock / remove
        assert!(words.block_word("知道").unwrap());
        assert!(!words.block_word("知道").unwrap());
        assert!(words.blocked_set().contains("知道"));
        assert!(words.unblock_word("知道"));
        assert!(!words.unblock_word("知道"));
        assert!(words.remove_word("知音"));
        assert!(!words.remove_word("知音"));
    }

    #[test]
    fn test_with_custom_words() {
        let mut pack = PackWords::default();
        pack.readings.insert(
            "知音".to_string(),
            vec![vec!["ㄓˉ".to_string(), "ㄧㄣˉ".to_string()]],
        );
        pack.occ.insert("知音".to_string(), 50);

        let mut custom = HashMap::new();
        custom.insert(
            "知音".to_string(),
            CustomWord {
                readings: vec![vec!["ㄓˊ".to_string(), "ㄧㄣˉ".to_string()]],
                at: 10,
            },
        );
        custom.insert(
            "青嵐軒".to_string(),
            CustomWord {
                readings: vec![vec![
                    "ㄑㄧㄥˉ".to_string(),
                    "ㄌㄢˊ".to_string(),
                    "ㄒㄩㄢˉ".to_string(),
                ]],
                at: 11,
            },
        );

        let merged = with_custom_words(&pack, &custom);
        // Custom reading placed first, existing reading kept after it
        assert_eq!(
            merged.readings["知音"],
            vec![
                vec!["ㄓˊ".to_string(), "ㄧㄣˉ".to_string()],
                vec!["ㄓˉ".to_string(), "ㄧㄣˉ".to_string()],
            ]
        );
        assert_eq!(merged.occ["知音"], Tuning::default().custom_count);
        assert_eq!(merged.occ["青嵐軒"], Tuning::default().custom_count);
    }

    // ---- Reading parser & guesser tests (mirroring TestReadings) ----

    struct MockLexicon {
        syllables: HashSet<String>,
        readings: HashMap<String, Vec<Vec<String>>>,
    }

    impl MockLexicon {
        fn new() -> Self {
            let syls = [
                "ㄓ", "ㄧㄣ", "ㄋㄧ", "ㄏㄠ", "ㄒㄧ", "ㄢ", "ㄒㄧㄢ", "ㄅㄚ", "ㄕㄨㄤ", "ㄕ", "ㄨ", "ㄤ",
                "ㄑㄧㄥ", "ㄌㄢ", "ㄒㄩㄢ", "ㄒㄧㄥ", "ㄏㄤ",
            ]
            .into_iter()
            .map(String::from)
            .collect();
            let mut readings: HashMap<String, Vec<Vec<String>>> = HashMap::new();
            let entries: &[(&str, &[&[&str]])] = &[
                ("知", &[&["ㄓˉ"]]),
                ("音", &[&["ㄧㄣˉ"]]),
                ("你", &[&["ㄋㄧˇ"]]),
                ("好", &[&["ㄏㄠˇ"], &["ㄏㄠˋ"]]),
                ("你好", &[&["ㄋㄧˇ", "ㄏㄠˇ"]]),
                ("西", &[&["ㄒㄧˉ"]]),
                ("安", &[&["ㄢˉ"]]),
                ("霜", &[&["ㄕㄨㄤˉ"]]),
                ("青", &[&["ㄑㄧㄥˉ"]]),
                ("嵐", &[&["ㄌㄢˊ"]]),
                ("軒", &[&["ㄒㄩㄢˉ"]]),
                ("行", &[&["ㄒㄧㄥˊ"], &["ㄏㄤˊ"]]),
            ];
            for &(w, rs) in entries {
                readings.insert(
                    w.to_string(),
                    rs.iter()
                        .map(|r| r.iter().map(|s| (*s).to_string()).collect())
                        .collect(),
                );
            }
            Self {
                syllables: syls,
                readings,
            }
        }
    }

    impl LexiconView for MockLexicon {
        fn has_syllable(&self, toneless_body: &str) -> bool {
            self.syllables.contains(toneless_body)
        }
        fn word_readings(&self, word: &str) -> Option<&[Vec<String>]> {
            self.readings.get(word).map(|v| v.as_slice())
        }
        fn readings_by_use(&self, word: &str) -> Vec<Vec<String>> {
            self.readings.get(word).cloned().unwrap_or_default()
        }
        fn reading_in_use(&self, _ch: &str, _syl: &str) -> bool {
            true
        }
        fn segment(&self, word: &str) -> Vec<String> {
            word.chars().map(|c| c.to_string()).collect()
        }
    }

    #[test]
    fn test_parse_and_guess_readings() {
        let lex = MockLexicon::new();
        for text in [
            "ㄓˉ ㄧㄣˉ",
            "ㄓ ㄧㄣ",
            "ㄓㄧㄣ",
            "ㄓˉㄧㄣˉ",
            "5 up ",
            "5 up",
            "5up",
            " ㄓ  一ㄣ ",
        ] {
            let parsed = parse_reading(&lex, "知音", text).unwrap().join(" ");
            assert_eq!(parsed, "ㄓˉ ㄧㄣˉ", "input={text:?}");
        }
        for text in [
            "ㄋㄧˇ ㄏㄠˇ",
            "ㄋㄧˇㄏㄠˇ",
            "ㄋㄧ ㄏㄠ",
            "su3cl3",
            "su3 cl3",
            "SU3CL3",
            "ㄋㄧˇˉㄏㄠˇ",
        ] {
            let parsed = parse_reading(&lex, "你好", text).unwrap().join(" ");
            assert_eq!(parsed, "ㄋㄧˇ ㄏㄠˇ", "input={text:?}");
        }
        assert_eq!(
            parse_reading(&lex, "西安", "ㄒㄧㄢ").unwrap().join(" "),
            "ㄒㄧˉ ㄢˉ"
        );
        assert_eq!(
            parse_reading(&lex, "知音", "ㄅㄚˊ ㄅㄚ").unwrap().join(" "),
            "ㄅㄚˊ ㄅㄚˉ"
        );
        for bad in ["ㄓ", "ㄓ ㄧㄣ ㄓ", "ㄓㄓㄓ", "知音", "ˇ ˇ"] {
            let err = parse_reading(&lex, "知音", bad).unwrap_err();
            assert_eq!(err.reason, "reading", "expected failure for {bad:?}");
        }
        // Memoized DP handles exponential-cut input cleanly & quickly
        let start = std::time::Instant::now();
        let _ = parse_reading(&lex, &"霜".repeat(20), &"ㄕㄨㄤ".repeat(12));
        assert!(start.elapsed() < Duration::from_secs(1));

        assert_eq!(
            guess_readings(&lex, "你好").unwrap()[0],
            vec!["ㄋㄧˇ", "ㄏㄠˇ"]
        );
        assert_eq!(
            guess_readings(&lex, "青嵐軒").unwrap()[0],
            vec!["ㄑㄧㄥˉ", "ㄌㄢˊ", "ㄒㄩㄢˉ"]
        );
        assert!(
            guess_readings(&lex, "行行行行行").unwrap().len() <= Tuning::default().custom_readings
        );
        assert_eq!(
            guess_readings(&lex, "稻你好").unwrap_err().reason,
            "unknown_reading"
        );
    }

    // ---- PersonalModel round-trip, unknown keys, corrupt protection, sync ----

    #[test]
    fn test_round_trip_preserves_unknown_json_keys() {
        let dir = TempDir::new("unknown_keys");
        let path = dir.path().join("model.json");
        let initial = serde_json::json!({
            "unigram": {"我們": 5, "知音": 2},
            "bigram": {"我們\t知音": 2},
            "english": {"rust": {"Rust": 3}},
            "picks": {"ㄓㄧ": {"知音": 1}},
            "custom_words": {"知音": {"readings": ["ㄓˉ ㄧㄣˉ"], "at": 100}},
            "blocked_words": {"烏梅": 200},
            "dropped_words": {"bd6c8b0572c461ac": 300},
            "english_seen": ["385f64338b33a025"],
            "future_metadata": {"version": 2, "flags": [true, "keep"]},
            "custom_top_level_str": "preserve-me"
        });
        fs::write(&path, serde_json::to_string(&initial).unwrap()).unwrap();

        let mut model = PersonalModel::open_with_options(
            &path,
            None,
            dir.path().to_path_buf(),
            Duration::from_millis(50),
        )
        .unwrap();
        assert!(!model.dirty_corrupt);
        assert_eq!(model.unigram("我們"), 5);
        assert_eq!(model.bigram("我們", "知音"), 2);
        assert_eq!(model.pick_count("ㄓㄧ", "知音"), 1);
        assert_eq!(model.english_form("rust"), Some("Rust"));
        assert!(!model.is_dirty());
        model.dirty = true;
        model.save().unwrap();
        assert!(!model.is_dirty());

        let saved: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(saved, initial);
    }

    #[test]
    fn test_real_model_json_round_trip_read_only() {
        let real_path = Path::new("/Users/matt/Programming/best-juein/data/personal/model.json");
        if !real_path.exists() {
            return;
        }
        let orig_bytes = fs::read(real_path).unwrap();
        let orig_val: Value = serde_json::from_slice(&orig_bytes).unwrap();
        let orig_obj = orig_val.as_object().unwrap();

        // Load real file without ever touching it, then save to a separate temp copy.
        let dir = TempDir::new("real_model");
        let mut model = PersonalModel::open_with_options(
            real_path,
            None,
            dir.path().to_path_buf(),
            Duration::from_millis(50),
        )
        .unwrap();
        assert!(!model.dirty_corrupt);
        let copy_path = dir.path().join("model_copy.json");
        model.path = copy_path.clone();
        model.dirty = true;
        model.save().unwrap();

        let saved_val: Value =
            serde_json::from_str(&fs::read_to_string(&copy_path).unwrap()).unwrap();
        let saved_obj = saved_val.as_object().unwrap();

        assert_eq!(saved_obj.get("unigram"), orig_obj.get("unigram"));
        assert_eq!(saved_obj.get("bigram"), orig_obj.get("bigram"));
        assert_eq!(saved_obj.get("english"), orig_obj.get("english"));
        // All persisted english_seen entries are 16-char lowercase hex hashes
        let seen_arr = saved_obj["english_seen"].as_array().unwrap();
        assert!(seen_arr
            .iter()
            .all(|v| v.as_str().is_some_and(is_occurrence_hash)));
        // Any unknown keys in the real file are preserved verbatim
        for (k, v) in orig_obj {
            if !KNOWN_MODEL_KEYS.contains(&k.as_str()) {
                assert_eq!(saved_obj.get(k), Some(v));
            }
        }
        // Reloading the saved copy and saving a second time is 100% lossless
        let mut second = PersonalModel::open_with_options(
            &copy_path,
            None,
            dir.path().to_path_buf(),
            Duration::from_millis(50),
        )
        .unwrap();
        let copy2_path = dir.path().join("model_copy2.json");
        second.path = copy2_path.clone();
        second.dirty = true;
        second.save().unwrap();
        let saved2_val: Value =
            serde_json::from_str(&fs::read_to_string(&copy2_path).unwrap()).unwrap();
        assert_eq!(saved_val, saved2_val);
        // Verify original file untouched
        assert_eq!(fs::read(real_path).unwrap(), orig_bytes);
    }

    #[test]
    fn test_corrupt_model_json_is_never_overwritten() {
        let dir = TempDir::new("corrupt");
        let path = dir.path().join("model.json");
        let corrupt_content = "{ \"unigram\": {\"我們\": 5, BROKEN JSON";
        fs::write(&path, corrupt_content).unwrap();

        // Strict open returns CorruptFile and leaves disk untouched
        let err = PersonalModel::open_with_options(
            &path,
            None,
            dir.path().to_path_buf(),
            Duration::from_millis(50),
        )
        .unwrap_err();
        assert!(matches!(err, PersonalError::CorruptFile { .. }));
        assert_eq!(fs::read_to_string(&path).unwrap(), corrupt_content);

        // Lenient open sets dirty_corrupt and refuses save()
        let mut lenient = PersonalModel::open_lenient(
            &path,
            None,
            dir.path().to_path_buf(),
            Duration::from_millis(50),
        );
        assert!(lenient.dirty_corrupt);
        lenient.learn("我們", None);
        let save_err = lenient.save().unwrap_err();
        assert!(matches!(save_err, PersonalError::CorruptFileProtected(_)));
        assert_eq!(fs::read_to_string(&path).unwrap(), corrupt_content);
        let leftover_tmps: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with(".model.json.tmp."))
            .collect();
        assert!(leftover_tmps.is_empty());
    }

    #[test]
    fn test_atomic_write_and_private_permissions() {
        let dir = TempDir::new("perms");
        let path = dir.path().join("model.json");
        let mut model = PersonalModel::open_with_options(
            &path,
            None,
            dir.path().to_path_buf(),
            Duration::from_millis(50),
        )
        .unwrap();
        model.add_custom("知音", zhiyin_reading());
        model.block("烏梅");
        model.save().unwrap();
        let leftover_tmps: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with(".model.json.tmp."))
            .collect();
        assert!(leftover_tmps.is_empty());

        #[cfg(unix)]
        {
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let reloaded = PersonalModel::open_with_options(
            &path,
            None,
            dir.path().to_path_buf(),
            Duration::from_millis(50),
        )
        .unwrap();
        assert_eq!(reloaded.words().custom["知音"].readings, zhiyin_reading());
        assert!(reloaded.words().is_blocked("烏梅"));
    }

    #[test]
    fn test_learn_unlearn_pick_and_english_symmetry() {
        let mut model = PersonalModel::in_memory();
        model.learn("我們", None);
        model.learn("知音", Some("我們"));
        model.learn("知音", Some("我們"));
        assert_eq!(model.unigram("我們"), 1);
        assert_eq!(model.unigram("知音"), 2);
        assert_eq!(model.bigram("我們", "知音"), 2);
        assert_eq!(model.total(), 3);

        model.unlearn("知音", Some("我們"));
        assert_eq!(model.unigram("知音"), 1);
        assert_eq!(model.bigram("我們", "知音"), 1);
        model.unlearn("知音", Some("我們"));
        assert_eq!(model.unigram("知音"), 0);
        assert!(!model.uni().contains_key("知音"));
        assert!(!model.bi().contains_key(&("我們".to_string(), "知音".to_string())));

        model.record_pick("ㄓㄧㄣ", "知音");
        assert_eq!(model.pick_count("ㄓㄧㄣ", "知音"), 1);
        model.unlearn_pick("ㄓㄧㄣ", "知音");
        assert_eq!(model.pick_count("ㄓㄧㄣ", "知音"), 0);
        assert!(!model.picks().contains_key("ㄓㄧㄣ"));

        // English stopwords and invalid terms ignored
        assert!(!model.learn_english("the", 1));
        assert!(!model.learn_english("a", 1));
        assert!(!model.learn_english("123", 1));
        assert!(model.learn_english("Rust", 1));
        assert_eq!(model.english_form("rust"), None); // min_count is 2
        assert!(model.learn_english("Rust", 1));
        assert_eq!(model.english_form("rust"), Some("Rust"));
        assert!(model.learn_english("Rust", -1));
        assert!(model.learn_english("Rust", -1));
        assert!(!model.english().contains_key("rust"));

        // Sightings deduplication
        assert!(model.first_sighting("k1"));
        assert!(!model.first_sighting("k1"));
        assert!(model.first_sighting("k2"));
    }

    #[test]
    fn test_forgetting_takes_out_every_trace() {
        let dir = TempDir::new("forget");
        let path = dir.path().join("model.json");
        let seed = serde_json::json!({
            "unigram": {"指引": 4, "我們": 9},
            "bigram": {"我們\t指引": 2, "指引\t我們": 1, "我們\t我們": 1},
            "english": {"rust": {"Rust": 3, "rust": 1}},
            "picks": {"ㄓㄧ": {"指引": 2}, "ㄨㄇ": {"我們": 1}}
        });
        fs::write(&path, serde_json::to_string(&seed).unwrap()).unwrap();

        let mut model = PersonalModel::open_with_options(
            &path,
            None,
            dir.path().to_path_buf(),
            Duration::from_millis(50),
        )
        .unwrap();
        assert_eq!(
            model.learned_words(),
            vec![
                LearnedWord { word: "我們".into(), count: 9, picks: 1 },
                LearnedWord { word: "指引".into(), count: 4, picks: 2 },
                LearnedWord { word: "Rust".into(), count: 4, picks: 0 },
            ]
        );
        model.forget("指引");
        model.forget("RUST");
        model.save().unwrap();

        let reloaded = PersonalModel::open_with_options(
            &path,
            None,
            dir.path().to_path_buf(),
            Duration::from_millis(50),
        )
        .unwrap();
        let words: Vec<String> = reloaded.learned_words().into_iter().map(|e| e.word).collect();
        assert_eq!(words, vec!["我們"]);
        assert_eq!(reloaded.bi().len(), 1);
        assert_eq!(reloaded.bigram("我們", "我們"), 1);

        let text = fs::read_to_string(&path).unwrap().to_lowercase();
        assert!(!text.contains("指引"));
        assert!(!text.contains("rust"));
    }

    #[test]
    fn test_multi_device_sync_forget_custom_block_and_damaged_peer() {
        let dir = TempDir::new("sync");
        let support_a = dir.path().join("sup_a");
        let support_b = dir.path().join("sup_b");
        let shared = dir.path().join("shared");
        fs::create_dir_all(&shared).unwrap();

        let path_a = shared.join("model-a.json");
        let path_b = shared.join("model-b.json");
        fs::write(&path_a, r#"{"unigram":{"指引":4}}"#).unwrap();
        fs::write(&path_b, r#"{"unigram":{"指引":4}}"#).unwrap();

        let mut one = PersonalModel::open_with_options(
            &path_a,
            Some(shared.clone()),
            support_a.clone(),
            Duration::from_millis(50),
        )
        .unwrap();
        assert_eq!(one.unigram("指引"), 8);
        one.forget("指引");
        assert_eq!(one.unigram("指引"), 0);
        one.save().unwrap();

        let mut other = PersonalModel::open_with_options(
            &path_b,
            Some(shared.clone()),
            support_b.clone(),
            Duration::from_millis(50),
        )
        .unwrap();
        assert_eq!(other.unigram("指引"), 0);
        // Written again after catching up: counts again!
        other.learn("指引", None);
        other.save().unwrap();

        let reload_a = PersonalModel::open_with_options(
            &path_a,
            Some(shared.clone()),
            support_a.clone(),
            Duration::from_millis(50),
        )
        .unwrap();
        let reload_b = PersonalModel::open_with_options(
            &path_b,
            Some(shared.clone()),
            support_b.clone(),
            Duration::from_millis(50),
        )
        .unwrap();
        assert_eq!(reload_a.unigram("指引"), 1);
        assert_eq!(reload_b.unigram("指引"), 1);

        // Sharing custom & blocked words + add overrules unseen block
        let mut blocker = reload_a;
        let mut adder = reload_b;
        blocker.block("知音");
        blocker.save().unwrap();
        thread::sleep(Duration::from_millis(3));
        adder.add_custom("知音", zhiyin_reading());
        adder.save().unwrap();
        blocker.merge_peers(false);
        assert!(blocker.words().custom.contains_key("知音"));
        assert!(!blocker.words().is_blocked("知音"));

        // Damaged peer file is skipped cleanly
        fs::write(shared.join("model-c.json"), r#"{"custom_words":{"壞詞":{"at":1}}}"#).unwrap();
        let check = PersonalModel::open_with_options(
            &path_a,
            Some(shared.clone()),
            support_a,
            Duration::from_millis(50),
        )
        .unwrap();
        assert!(!check.words().custom.contains_key("壞詞"));
    }

    #[test]
    fn test_icloud_placeholder_and_missing_saved_shared_file_safety() {
        assert_eq!(evicted_name(".model-a.json.icloud"), Some("model-a.json"));
        assert_eq!(evicted_name("model-a.json"), None);
        assert_eq!(evicted_name("..icloud"), None);
        assert!(is_shared_file("model-mac-123abc.json"));
        assert!(!is_shared_file("model-mac 2.json"));

        let dir = TempDir::new("icloud");
        let support = dir.path().join("support");
        let shared = dir.path().join("shared");
        fs::create_dir_all(&shared).unwrap();
        let path = shared.join("model-a.json");

        // Remembered shared file vanishes -> refuses to start empty
        remember_shared_file_in(&support, &path);
        assert!(saved_shared_file_in(&support, &path));
        let err = PersonalModel::open_with_options(
            &path,
            Some(shared.clone()),
            support.clone(),
            Duration::from_millis(20),
        )
        .unwrap_err();
        assert!(matches!(err, PersonalError::CloudNotReady(_)));

        // On macOS, an evicted .icloud placeholder without the real file refuses to start
        #[cfg(target_os = "macos")]
        {
            forget_shared_file_in(&support);
            fs::write(shared.join(".model-a.json.icloud"), b"placeholder").unwrap();
            let err = PersonalModel::open_with_options(
                &path,
                Some(shared),
                support,
                Duration::from_millis(20),
            )
            .unwrap_err();
            assert!(matches!(err, PersonalError::CloudNotReady(_)));
        }
    }

    #[test]
    fn test_merge_max_keeps_newest_choice() {
        let dropped_key = drop_key(LEARNED, "指引");
        let a = serde_json::json!({
            "unigram": {"我們": 2},
            "custom_words": {"知音": {"readings": ["ㄓˉ ㄧㄣˉ"], "at": 3}},
            "dropped_words": {&dropped_key: 9},
            "english_seen": ["x"]
        });
        let b = serde_json::json!({
            "unigram": {"我們": 5, "指引": 4},
            "blocked_words": {"烏梅": 4},
            "english_seen": ["y", "x"]
        });
        for merged in [merge_max(&a, &b).unwrap(), merge_max(&b, &a).unwrap()] {
            let obj = merged.as_object().unwrap();
            assert_eq!(obj["unigram"], serde_json::json!({"我們": 5}));
            assert_eq!(
                obj["custom_words"],
                serde_json::json!({"知音": {"readings": ["ㄓˉ ㄧㄣˉ"], "at": 3}})
            );
            assert_eq!(obj["blocked_words"], serde_json::json!({"烏梅": 4}));
            assert_eq!(obj["dropped_words"], serde_json::json!({&dropped_key: 9}));
            let seen: HashSet<&str> = obj["english_seen"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap())
                .collect();
            assert_eq!(seen, HashSet::from(["x", "y"]));
        }
        let empty = merge_max(
            &serde_json::json!({"unigram": {}}),
            &serde_json::json!({"unigram": {}}),
        )
        .unwrap();
        assert!(empty.as_object().unwrap().get("custom_words").is_none());
    }

    // ---- Config & platform support directory tests ----

    #[test]
    fn test_config_round_trip_changes_storage_and_adopt() {
        let dir = TempDir::new("config");
        let old_sup = dir.path().join("old_support");
        let sup = dir.path().join("support");
        fs::create_dir_all(&old_sup).unwrap();
        fs::write(
            old_sup.join("config.json"),
            r#"{"log":true,"enabled_packs":["anime","anime","med"],"theme":"dark"}"#,
        )
        .unwrap();

        adopt_old_support(&sup, &old_sup);
        let cfg_path = sup.join("config.json");
        assert!(cfg_path.exists());

        let cfg = Config::read_in(&sup).unwrap();
        assert_eq!(cfg.log, Some(LogSetting::Bool(true)));
        assert_eq!(cfg.enabled_pack_ids(), vec!["anime", "med"]);
        assert_eq!(cfg.get_pref("theme"), Some(&Value::String("dark".into())));

        let default_log = dir.path().join("ime_log.jsonl");
        assert_eq!(cfg.log_path(&default_log), Some(default_log.clone()));

        // Partial update preserves unknown preferences & removes None keys
        let sync_folder = dir.path().join("sync_folder");
        let updated = Config::write_changes(
            &cfg_path,
            [
                (
                    "sync_dir".to_string(),
                    Some(Value::String(sync_folder.to_string_lossy().into_owned())),
                ),
                ("log".to_string(), None),
            ],
        )
        .unwrap();
        assert_eq!(
            updated.sync_dir.as_deref(),
            Some(sync_folder.to_string_lossy().as_ref())
        );
        assert_eq!(updated.log_path(&default_log), None);
        assert_eq!(
            updated.get_pref("theme"),
            Some(&Value::String("dark".into()))
        );

        // Machine ID & storage resolution
        let storage = resolve_storage(&sup, &dir.path().join("model.json")).unwrap();
        assert_eq!(storage.shared_dir.as_deref(), Some(sync_folder.as_path()));
        let ident = storage.machine.unwrap();
        assert!(is_shared_file(&format!("model-{ident}.json")));
        assert_eq!(machine_id_in(&sup).unwrap(), ident);

        // Platform support_dir returns non-empty path ending in Zhiyin/zhiyin
        let default_sup = default_support_dir();
        assert!(
            default_sup.ends_with("Zhiyin") || default_sup.ends_with("zhiyin"),
            "unexpected support dir: {}",
            default_sup.display()
        );

        // Corrupt config.json is not silently wiped by write_changes
        let bad_cfg = dir.path().join("bad_config.json");
        fs::write(&bad_cfg, "{broken").unwrap();
        assert!(Config::write_changes(&bad_cfg, [("log".into(), Some(Value::Bool(true)))]).is_err());
        assert_eq!(fs::read_to_string(&bad_cfg).unwrap(), "{broken");
    }

    #[test]
    fn test_stopwords_sorted_seen_eviction_english_prune_and_peer_removal() {
        assert!(ENGLISH_STOPWORDS.windows(2).all(|w| w[0] < w[1]));

        // SEEN_LIMIT FIFO eviction
        let mut model = PersonalModel::in_memory();
        let limit = Tuning::default().seen_limit;
        for i in 0..=limit {
            assert!(model.first_sighting(&format!("k{i:06}")));
        }
        assert_eq!(model.seen_keys().len(), limit);
        // k000000 was evicted, so it counts as a first sighting again; k000001 is still present
        assert!(!model.first_sighting("k000001"));
        assert!(model.first_sighting("k000000"));

        // ENGLISH_LIMIT pruning on save drops single-sighting terms, keeps >=2
        let dir = TempDir::new("prune_and_remove");
        let shared = dir.path().join("shared");
        fs::create_dir_all(&shared).unwrap();
        let path_a = shared.join("model-a.json");
        let path_b = shared.join("model-b.json");
        fs::write(&path_b, r#"{"unigram":{"遠端":7}}"#).unwrap();

        let mut m = PersonalModel::open_with_options(
            &path_a,
            Some(shared.clone()),
            dir.path().join("sup"),
            Duration::from_millis(20),
        )
        .unwrap();
        assert_eq!(m.unigram("遠端"), 7);
        let eng_limit = Tuning::default().english_limit;
        m.learn_english("KeepMe", 1);
        m.learn_english("KeepMe", 1);
        for i in 0..eng_limit {
            assert!(m.learn_english(&format!("Term{i}"), 1));
        }
        assert!(m.own.english.len() > eng_limit);
        m.save().unwrap();
        assert_eq!(m.own.english.len(), 1);
        assert_eq!(m.english_form("keepme"), Some("KeepMe"));

        // Removing peer file drops its contribution on next merge_peers
        fs::remove_file(&path_b).unwrap();
        assert!(m.merge_peers(false));
        assert_eq!(m.unigram("遠端"), 0);
    }

    #[test]
    fn test_tmp_path_for_has_unique_monotonic_nonce() {
        let p = Path::new("/tmp/model.json");
        let a = tmp_path_for(p);
        let b = tmp_path_for(p);
        assert_ne!(a, b);
        let pid = std::process::id();
        let prefix = format!(".model.json.tmp.{pid}.");
        assert!(a.file_name().unwrap().to_str().unwrap().starts_with(&prefix));
        assert!(b.file_name().unwrap().to_str().unwrap().starts_with(&prefix));
    }

    #[test]
    fn test_clean_save_is_noop_and_multiprocess_save_merges_newer_disk() {
        let dir = TempDir::new("multiprocess_merge");
        let path = dir.path().join("model.json");

        // Fresh model with no mutations does not create or touch disk on save().
        let mut untouched = PersonalModel::open_with_options(
            &path,
            None,
            dir.path().to_path_buf(),
            Duration::from_millis(50),
        )
        .unwrap();
        assert!(!untouched.is_dirty());
        assert!(!untouched.save().unwrap());
        assert!(!path.exists());

        // Seed initial model on disk.
        let mut seed = PersonalModel::open_with_options(
            &path,
            None,
            dir.path().to_path_buf(),
            Duration::from_millis(50),
        )
        .unwrap();
        seed.learn("我們", None);
        seed.save().unwrap();

        // App A and App B both open the same model.json without shared_dir.
        let mut app_a = PersonalModel::open_with_options(
            &path,
            None,
            dir.path().to_path_buf(),
            Duration::from_millis(50),
        )
        .unwrap();
        let mut app_b = PersonalModel::open_with_options(
            &path,
            None,
            dir.path().to_path_buf(),
            Duration::from_millis(50),
        )
        .unwrap();

        // Ensure filesystem mtime advances between seed and App A save.
        thread::sleep(Duration::from_millis(15));
        app_a.learn("知音", Some("我們"));
        app_a.add_custom("青嵐軒", vec![vec!["ㄑㄧㄥˉ".into(), "ㄌㄢˊ".into(), "ㄒㄩㄢˉ".into()]]);
        app_a.save().unwrap();
        assert!(!app_a.is_dirty());

        // Focus-out save on App B with no mutations must NOT overwrite App A's writes.
        assert!(!app_b.is_dirty());
        assert!(!app_b.save().unwrap());
        let after_noop = PersonalModel::open_with_options(
            &path,
            None,
            dir.path().to_path_buf(),
            Duration::from_millis(50),
        )
        .unwrap();
        assert_eq!(after_noop.unigram("知音"), 1);

        // App B now mutates and saves: must merge App A's newer on-disk counts via merge_max.
        app_b.learn("微風", None);
        app_b.save().unwrap();
        assert!(!app_b.is_dirty());
        assert_eq!(app_b.unigram("我們"), 1);
        assert_eq!(app_b.unigram("知音"), 1);
        assert_eq!(app_b.bigram("我們", "知音"), 1);
        assert_eq!(app_b.unigram("微風"), 1);
        assert!(app_b.words().custom.contains_key("青嵐軒"));

        // Verify persisted file has BOTH App A and App B's updates.
        let final_disk = PersonalModel::open_with_options(
            &path,
            None,
            dir.path().to_path_buf(),
            Duration::from_millis(50),
        )
        .unwrap();
        assert_eq!(final_disk.unigram("我們"), 1);
        assert_eq!(final_disk.unigram("知音"), 1);
        assert_eq!(final_disk.bigram("我們", "知音"), 1);
        assert_eq!(final_disk.unigram("微風"), 1);
        assert!(final_disk.words().custom.contains_key("青嵐軒"));
    }
}
