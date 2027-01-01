//! Native zero-Python ByteLevel BPE tokenizer.
//!
//! Designed for 100% exact token-ID parity with Python `tokenizers` / `zhiyin/lm.py`
//! across Traditional Chinese, ASCII/mixed strings, whitespace, punctuation, and
//! added special tokens (`<|commit|>`, `<|endoftext|>`, `<|key|>`).
//!
//! The tables live in one flat `ZYTOK001` image (layout in
//! `tools/export_tokenizer_native.py`). An exported `.zytok` is mapped read-only, so
//! they cost no dirty memory; a HuggingFace `tokenizer.json` is converted into the
//! same image on the heap. After loading, both run the same code.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::ops::Range;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::ple::{read_u32_le, read_u64_le, ReadOnlyMmap};
use crate::split::Splitter;

#[cfg(target_endian = "big")]
compile_error!("ZYTOK001 tables are little-endian and used in place");

pub const ZYTOK_MAGIC: [u8; 8] = *b"ZYTOK001";
pub const ZYTOK_VERSION: u32 = 1;
pub const ZYTOK_HEADER_SIZE: usize = 128;
const ZYTOK_ALIGN: usize = 64;
/// Far above any real vocabulary; bounds the size arithmetic.
const ZYTOK_MAX_COUNT: usize = 1 << 24;
const FLAG_ADD_PREFIX_SPACE: u32 = 1;
const FLAG_HAS_PATTERN: u32 = 2;
const ADDED_SINGLE_WORD: u32 = 1;
const ADDED_LSTRIP: u32 = 2;
const ADDED_RSTRIP: u32 = 4;
const ADDED_SPECIAL: u32 = 8;

/// Where the header's fields are; `u64` from `BYTE_TO_ID` on, `u32` before.
mod header {
    pub const VERSION: usize = 8;
    pub const FLAGS: usize = 12;
    pub const VOCAB_SIZE: usize = 16;
    pub const N_MERGES: usize = 20;
    pub const N_ADDED: usize = 24;
    pub const EOS_ID: usize = 28;
    pub const COMMIT_ID: usize = 32;
    pub const PATTERN_LEN: usize = 36;
    pub const BYTE_TO_ID: usize = 40;
    pub const TOKEN_OFFSETS: usize = 48;
    pub const TOKEN_BYTES: usize = 56;
    pub const TOKEN_BYTES_LEN: usize = 64;
    pub const SPECIAL: usize = 72;
    pub const MERGES: usize = 80;
    pub const ADDED: usize = 88;
    pub const ADDED_LEN: usize = 96;
    pub const PATTERN: usize = 104;
    pub const SOURCE_SIZE: usize = 112;
    pub const TOTAL_SIZE: usize = 120;
}

/// An absent token id.
const NO_ID: u32 = u32::MAX;

#[derive(Debug)]
pub enum TokenizerError {
    Io(String),
    Json(String),
    Regex(String),
    Format(String),
}

impl std::fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TokenizerError::Io(s) => write!(f, "Tokenizer I/O error: {}", s),
            TokenizerError::Json(s) => write!(f, "Tokenizer JSON error: {}", s),
            TokenizerError::Regex(s) => write!(f, "Tokenizer regex error: {}", s),
            TokenizerError::Format(s) => write!(f, "Tokenizer format error: {}", s),
        }
    }
}

impl std::error::Error for TokenizerError {}

#[derive(Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    #[serde(default)]
    pre_tokenizer: Option<serde_json::Value>,
    model: HfModel,
}

#[derive(Deserialize, Debug, PartialEq)]
struct HfAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawMerge {
    Pair(String, String),
    Str(String),
}

#[derive(Deserialize)]
struct HfModel {
    #[serde(rename = "type")]
    model_type: String,
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<RawMerge>,
}

/// Build the GPT-2 ByteLevel `byte -> char` and `char -> byte` lookup tables.
fn build_byte_level_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut b2c = ['\0'; 256];
    let mut used = [false; 256];
    for b in 33u16..=126 {
        b2c[b as usize] = char::from_u32(b as u32).unwrap();
        used[b as usize] = true;
    }
    for b in 161u16..=172 {
        b2c[b as usize] = char::from_u32(b as u32).unwrap();
        used[b as usize] = true;
    }
    for b in 174u16..=255 {
        b2c[b as usize] = char::from_u32(b as u32).unwrap();
        used[b as usize] = true;
    }
    let mut next_cp = 256u32;
    for b in 0..256usize {
        if !used[b] {
            b2c[b] = char::from_u32(next_cp).unwrap();
            next_cp += 1;
        }
    }
    let mut c2b = HashMap::with_capacity(256);
    for (b, &ch) in b2c.iter().enumerate() {
        c2b.insert(ch, b as u8);
    }
    (b2c, c2b)
}

#[derive(Debug)]
struct PreTokenizerConfig {
    split_pattern: Option<String>,
    add_prefix_space: bool,
}

fn parse_pre_tokenizer(val: Option<&serde_json::Value>) -> PreTokenizerConfig {
    let mut split_pattern: Option<String> = None;
    let mut add_prefix_space = false;

    fn visit(
        v: &serde_json::Value,
        split_pattern: &mut Option<String>,
        add_prefix_space: &mut bool,
    ) {
        let Some(ty) = v.get("type").and_then(|x| x.as_str()) else {
            return;
        };
        match ty {
            "Sequence" => {
                if let Some(arr) = v.get("pretokenizers").and_then(|x| x.as_array()) {
                    for child in arr {
                        visit(child, split_pattern, add_prefix_space);
                    }
                }
            }
            "Split" => {
                if let Some(pat) = v
                    .get("pattern")
                    .and_then(|p| p.get("Regex"))
                    .and_then(|r| r.as_str())
                {
                    *split_pattern = Some(pat.to_owned());
                }
            }
            "ByteLevel" => {
                if v.get("add_prefix_space")
                    .and_then(|b| b.as_bool())
                    .unwrap_or(false)
                {
                    *add_prefix_space = true;
                }
                if v.get("use_regex")
                    .and_then(|b| b.as_bool())
                    .unwrap_or(true)
                    && split_pattern.is_none()
                {
                    // Standard GPT-2 ByteLevel regex fallback when use_regex=true without Split.
                    let gpt2_pat = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
                    *split_pattern = Some(gpt2_pat.to_owned());
                }
            }
            _ => {}
        }
    }

    if let Some(v) = val {
        visit(v, &mut split_pattern, &mut add_prefix_space);
    }

    PreTokenizerConfig {
        split_pattern,
        add_prefix_space,
    }
}

/// The rank of no merge.
const NO_RANK: u32 = u32::MAX;

/// One merge. The table is sorted by `key` for binary search.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MergeEntry {
    /// `(left_id << 32) | right_id`
    key: u64,
    rank: u32,
    merged_id: u32,
}

#[inline]
fn merge_key(left: u32, right: u32) -> u64 {
    ((left as u64) << 32) | right as u64
}

/// The bytes of a `ZYTOK001` image, at least 8-byte aligned.
enum Image {
    Mapped(ReadOnlyMmap),
    Owned(Vec<u64>),
}

impl Image {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Image::Mapped(map) => map.as_bytes(),
            // SAFETY: the vector's memory, all initialized, seen as bytes.
            Image::Owned(words) => unsafe {
                std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 8)
            },
        }
    }
}

/// Types to be read in place.
///
/// # Safety
/// They have no padding, and any bit pattern is a value of theirs.
unsafe trait Plain: Copy {}
// SAFETY: an integer.
unsafe impl Plain for u32 {}
// SAFETY: a `repr(C)` struct of integers that fill its 16 bytes.
unsafe impl Plain for MergeEntry {}

/// `range` of `bytes` as a table of `T`.
#[inline]
fn table<'a, T: Plain>(bytes: &'a [u8], range: &Range<usize>) -> &'a [T] {
    let bytes = &bytes[range.clone()];
    assert_eq!(bytes.as_ptr() as usize % std::mem::align_of::<T>(), 0);
    // SAFETY: in bounds by the slicing and aligned by the assertion above, and
    // `T: Plain` accepts any bytes.
    unsafe {
        std::slice::from_raw_parts(
            bytes.as_ptr().cast(),
            bytes.len() / std::mem::size_of::<T>(),
        )
    }
}

/// Where the tables of a valid `ZYTOK001` image are.
struct Sections {
    vocab_size: usize,
    byte_to_id: Range<usize>,
    token_offsets: Range<usize>,
    token_bytes: Range<usize>,
    special: Range<usize>,
    merges: Range<usize>,
    added: Range<usize>,
    pattern: Range<usize>,
}

fn malformed(what: &str) -> TokenizerError {
    TokenizerError::Format(format!("invalid ZYTOK001: {what}"))
}

impl Sections {
    /// Check the header and the contents of the tables, so that no later access
    /// can be out of bounds or yield an id outside the vocabulary.
    fn parse(image: &[u8]) -> Result<Self, TokenizerError> {
        if image.len() < ZYTOK_HEADER_SIZE {
            return Err(malformed("shorter than its header"));
        }
        if image[..8] != ZYTOK_MAGIC {
            return Err(malformed("bad magic"));
        }
        if read_u32_le(image, header::VERSION) != ZYTOK_VERSION {
            return Err(malformed("unsupported version"));
        }
        if read_u32_le(image, header::FLAGS) & !(FLAG_ADD_PREFIX_SPACE | FLAG_HAS_PATTERN) != 0 {
            return Err(malformed("unsupported flags"));
        }
        if read_u64_le(image, header::TOTAL_SIZE) != image.len() as u64 {
            return Err(malformed("size differs from the header's"));
        }
        let count = |at: usize| match read_u32_le(image, at) as usize {
            n if n <= ZYTOK_MAX_COUNT => Ok(n),
            _ => Err(malformed("count out of range")),
        };
        let section = |at: usize, len: usize| -> Result<Range<usize>, TokenizerError> {
            let start = usize::try_from(read_u64_le(image, at))
                .map_err(|_| malformed("offset out of range"))?;
            let end = start
                .checked_add(len)
                .filter(|&end| end <= image.len())
                .ok_or_else(|| malformed("table past the end"))?;
            if start < ZYTOK_HEADER_SIZE || start % ZYTOK_ALIGN != 0 {
                return Err(malformed("misplaced table"));
            }
            Ok(start..end)
        };
        let length = |at: usize| {
            usize::try_from(read_u64_le(image, at)).map_err(|_| malformed("length out of range"))
        };
        let vocab_size = count(header::VOCAB_SIZE)?;
        let merges_len = count(header::N_MERGES)? * std::mem::size_of::<MergeEntry>();
        let sections = Self {
            vocab_size,
            byte_to_id: section(header::BYTE_TO_ID, 256 * 4)?,
            token_offsets: section(header::TOKEN_OFFSETS, (vocab_size + 1) * 4)?,
            token_bytes: section(header::TOKEN_BYTES, length(header::TOKEN_BYTES_LEN)?)?,
            special: section(header::SPECIAL, vocab_size)?,
            merges: section(header::MERGES, merges_len)?,
            added: section(header::ADDED, length(header::ADDED_LEN)?)?,
            pattern: section(header::PATTERN, count(header::PATTERN_LEN)?)?,
        };

        let known = |id: u32| (id as usize) < vocab_size;
        let ids: &[u32] = table(image, &sections.byte_to_id);
        if !ids.iter().all(|&id| known(id)) {
            return Err(malformed("byte token outside the vocabulary"));
        }
        let offsets: &[u32] = table(image, &sections.token_offsets);
        if offsets[0] != 0
            || offsets[vocab_size] as usize != sections.token_bytes.len()
            || offsets.windows(2).any(|w| w[0] > w[1])
        {
            return Err(malformed("token offsets out of order"));
        }
        let merges: &[MergeEntry] = table(image, &sections.merges);
        if merges.windows(2).any(|w| w[0].key >= w[1].key) {
            return Err(malformed("merges out of order"));
        }
        if !merges.iter().all(|m| known(m.merged_id) && m.rank != NO_RANK) {
            return Err(malformed("merge outside the vocabulary"));
        }
        for at in [header::EOS_ID, header::COMMIT_ID] {
            let id = read_u32_le(image, at);
            if id != NO_ID && !known(id) {
                return Err(malformed("special token outside the vocabulary"));
            }
        }
        Ok(sections)
    }

    fn added_tokens(&self, image: &[u8]) -> Result<Vec<HfAddedToken>, TokenizerError> {
        let mut rest = &image[self.added.clone()];
        let mut tokens = Vec::new();
        for _ in 0..read_u32_le(image, header::N_ADDED) {
            if rest.len() < 12 {
                return Err(malformed("added tokens cut short"));
            }
            let (id, flags) = (read_u32_le(rest, 0), read_u32_le(rest, 4));
            let len = read_u32_le(rest, 8) as usize;
            let content = rest[12..]
                .get(..len)
                .and_then(|raw| std::str::from_utf8(raw).ok())
                .ok_or_else(|| malformed("added token's text"))?;
            if id as usize >= self.vocab_size {
                return Err(malformed("added token outside the vocabulary"));
            }
            tokens.push(HfAddedToken {
                id,
                content: content.to_owned(),
                single_word: flags & ADDED_SINGLE_WORD != 0,
                lstrip: flags & ADDED_LSTRIP != 0,
                rstrip: flags & ADDED_RSTRIP != 0,
                special: flags & ADDED_SPECIAL != 0,
            });
            rest = &rest[12 + len..];
        }
        Ok(tokens)
    }
}

/// What a `ZYTOK001` image is written from.
struct Tables {
    eos_token_id: Option<u32>,
    commit_token_id: Option<u32>,
    pre_tok: PreTokenizerConfig,
    byte_to_id: [u32; 256],
    token_offsets: Vec<u32>,
    token_bytes: Vec<u8>,
    special: Vec<u8>,
    merges: Vec<MergeEntry>,
    added_tokens: Vec<HfAddedToken>,
    source_size: u64,
}

impl Tables {
    /// The image, byte for byte what `tools/export_tokenizer_native.py` writes.
    fn to_image(&self) -> Vec<u64> {
        /// Append `bytes`, and put where they start into the header at `at`.
        fn section(image: &mut Vec<u8>, at: usize, bytes: impl IntoIterator<Item = u8>) {
            image.resize(image.len().next_multiple_of(ZYTOK_ALIGN), 0);
            let start = image.len() as u64;
            image[at..at + 8].copy_from_slice(&start.to_le_bytes());
            image.extend(bytes);
        }
        let mut flags = 0;
        if self.pre_tok.add_prefix_space {
            flags |= FLAG_ADD_PREFIX_SPACE;
        }
        if self.pre_tok.split_pattern.is_some() {
            flags |= FLAG_HAS_PATTERN;
        }
        let pattern = self.pre_tok.split_pattern.as_deref().unwrap_or_default();
        let mut added = Vec::new();
        for token in &self.added_tokens {
            let mut flags = 0;
            for (set, flag) in [
                (token.single_word, ADDED_SINGLE_WORD),
                (token.lstrip, ADDED_LSTRIP),
                (token.rstrip, ADDED_RSTRIP),
                (token.special, ADDED_SPECIAL),
            ] {
                if set {
                    flags |= flag;
                }
            }
            for field in [token.id, flags, token.content.len() as u32] {
                added.extend(field.to_le_bytes());
            }
            added.extend(token.content.as_bytes());
        }

        let mut image = vec![0u8; ZYTOK_HEADER_SIZE];
        image[..8].copy_from_slice(&ZYTOK_MAGIC);
        for (at, value) in [
            (header::VERSION, ZYTOK_VERSION),
            (header::FLAGS, flags),
            (header::VOCAB_SIZE, self.special.len() as u32),
            (header::N_MERGES, self.merges.len() as u32),
            (header::N_ADDED, self.added_tokens.len() as u32),
            (header::EOS_ID, self.eos_token_id.unwrap_or(NO_ID)),
            (header::COMMIT_ID, self.commit_token_id.unwrap_or(NO_ID)),
            (header::PATTERN_LEN, pattern.len() as u32),
        ] {
            image[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        for (at, value) in [
            (header::TOKEN_BYTES_LEN, self.token_bytes.len() as u64),
            (header::ADDED_LEN, added.len() as u64),
            (header::SOURCE_SIZE, self.source_size),
        ] {
            image[at..at + 8].copy_from_slice(&value.to_le_bytes());
        }

        let merges = self.merges.iter().flat_map(|m| {
            let ids = (m.merged_id as u64) << 32 | m.rank as u64;
            m.key.to_le_bytes().into_iter().chain(ids.to_le_bytes())
        });
        section(&mut image, header::MERGES, merges);
        section(&mut image, header::BYTE_TO_ID, self.byte_to_id.iter().flat_map(|v| v.to_le_bytes()));
        section(&mut image, header::TOKEN_OFFSETS, self.token_offsets.iter().flat_map(|v| v.to_le_bytes()));
        section(&mut image, header::TOKEN_BYTES, self.token_bytes.iter().copied());
        section(&mut image, header::SPECIAL, self.special.iter().copied());
        section(&mut image, header::ADDED, added);
        section(&mut image, header::PATTERN, pattern.bytes());
        image.resize(image.len().next_multiple_of(ZYTOK_ALIGN), 0);
        let total = image.len() as u64;
        image[header::TOTAL_SIZE..][..8].copy_from_slice(&total.to_le_bytes());
        to_words(&image)
    }
}

/// `bytes`, a multiple of 8 of them, in memory aligned for `table`.
fn to_words(bytes: &[u8]) -> Vec<u64> {
    bytes
        .chunks_exact(8)
        .map(|word| u64::from_ne_bytes(word.try_into().unwrap()))
        .collect()
}

/// The exports that may stand beside a tokenizer's JSON, in the order to try them:
/// `NAME.zytok` for `NAME.json`, then, if NAME is `X-tokenizer` or `X.tokenizer`,
/// `X.zytok`.
fn zytok_siblings(json: &Path) -> Vec<PathBuf> {
    let Some(stem) = json.file_stem().and_then(|stem| stem.to_str()) else {
        return Vec::new();
    };
    let model = ["-tokenizer", ".tokenizer"]
        .iter()
        .find_map(|end| stem.strip_suffix(end));
    std::iter::once(stem)
        .chain(model)
        .map(|name| json.with_file_name(format!("{name}.zytok")))
        .collect()
}

/// `eos_token` of the `tokenizer_config.json` beside `json`, if there is one.
fn configured_eos(json: &Path) -> Option<String> {
    let raw = fs::read_to_string(json.with_file_name("tokenizer_config.json")).ok()?;
    let config: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let eos = config.get("eos_token")?;
    let eos = eos.as_str().or_else(|| eos.get("content")?.as_str())?;
    Some(eos.to_owned())
}

fn io_error(error: std::io::Error) -> TokenizerError {
    TokenizerError::Io(error.to_string())
}

pub struct BpeTokenizer {
    image: Image,
    sections: Sections,
    byte_to_id: [u32; 256],
    /// Added tokens sorted longest-first for deterministic splitting.
    added_tokens: Vec<HfAddedToken>,
    splitter: Option<Splitter>,
    add_prefix_space: bool,
    eos_token_id: Option<u32>,
    commit_token_id: Option<u32>,
}

impl BpeTokenizer {
    /// Load a `ZYTOK001` file or a HuggingFace `tokenizer.json`, told apart by the magic.
    ///
    /// For a `tokenizer.json`, an export beside it (see `zytok_siblings`) is used instead
    /// if it was made from a file of this size. Otherwise the JSON is parsed. Either way
    /// `eos_token` of a `tokenizer_config.json` beside it counts.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, TokenizerError> {
        let path = path.as_ref();
        let mut file = File::open(path).map_err(io_error)?;
        let size = file.metadata().map_err(io_error)?.len();
        let mut magic = Vec::with_capacity(8);
        file.by_ref()
            .take(8)
            .read_to_end(&mut magic)
            .map_err(io_error)?;
        if magic == ZYTOK_MAGIC {
            let eos = configured_eos(path);
            let sibling_json = path.with_extension("json");
            let json_size = fs::metadata(&sibling_json).ok().map(|m| m.len());
            match Self::from_zytok_mmap(path) {
                Ok(mut tok) => {
                    if let Some(expected_size) = json_size {
                        if tok.source_size() != expected_size {
                            if let Ok(raw) = fs::read_to_string(&sibling_json) {
                                if let Ok(fresh) = Self::from_json(&raw, eos.as_deref()) {
                                    return Ok(fresh);
                                }
                            }
                        }
                    }
                    let configured = eos.as_deref().and_then(|e| tok.token_to_id(e));
                    tok.eos_token_id = configured.or(tok.eos_token_id);
                    return Ok(tok);
                }
                Err(err) => {
                    if json_size.is_some() {
                        if let Ok(raw) = fs::read_to_string(&sibling_json) {
                            return Self::from_json(&raw, eos.as_deref());
                        }
                    }
                    return Err(err);
                }
            }
        }
        let eos = configured_eos(path);
        for sibling in zytok_siblings(path) {
            // One that is absent, stale or damaged only costs the time to parse the JSON.
            if let Ok(mut tok) = Self::from_zytok_mmap(sibling) {
                if tok.source_size() == size {
                    // The config may have changed since the export.
                    let configured = eos.as_deref().and_then(|eos| tok.token_to_id(eos));
                    tok.eos_token_id = configured.or(tok.eos_token_id);
                    return Ok(tok);
                }
            }
        }
        let raw = fs::read_to_string(path).map_err(io_error)?;
        Self::from_json(&raw, eos.as_deref())
    }

    /// Map a `ZYTOK001` file written by `tools/export_tokenizer_native.py`.
    pub fn from_zytok_mmap<P: AsRef<Path>>(path: P) -> Result<Self, TokenizerError> {
        let file = File::open(path).map_err(io_error)?;
        let len = usize::try_from(file.metadata().map_err(io_error)?.len())
            .map_err(|_| malformed("too large"))?;
        if len < ZYTOK_HEADER_SIZE {
            return Err(malformed("shorter than its header"));
        }
        let map = ReadOnlyMmap::from_file(&file, len).map_err(io_error)?;
        Self::from_image(Image::Mapped(map))
    }

    pub fn from_json_str(json_str: &str) -> Result<Self, TokenizerError> {
        Self::from_json(json_str, None)
    }

    fn from_image(image: Image) -> Result<Self, TokenizerError> {
        let bytes = image.as_bytes();
        let sections = Sections::parse(bytes)?;
        let added_tokens = sections.added_tokens(bytes)?;
        let flags = read_u32_le(bytes, header::FLAGS);
        let splitter = if flags & FLAG_HAS_PATTERN != 0 {
            let pattern = std::str::from_utf8(&bytes[sections.pattern.clone()])
                .map_err(|_| malformed("pattern is not UTF-8"))?;
            Some(Splitter::new(pattern).map_err(|e| TokenizerError::Regex(e.to_string()))?)
        } else {
            None
        };
        let mut byte_to_id = [0; 256];
        byte_to_id.copy_from_slice(table(bytes, &sections.byte_to_id));
        let id_at = |at: usize| Some(read_u32_le(bytes, at)).filter(|&id| id != NO_ID);
        Ok(Self {
            byte_to_id,
            added_tokens,
            splitter,
            add_prefix_space: flags & FLAG_ADD_PREFIX_SPACE != 0,
            eos_token_id: id_at(header::EOS_ID),
            commit_token_id: id_at(header::COMMIT_ID),
            sections,
            image,
        })
    }

    /// `eos` names the end-of-text token; without it, or if there is no such token, it
    /// is `<|endoftext|>`.
    fn from_json(json_str: &str, eos: Option<&str>) -> Result<Self, TokenizerError> {
        let parsed: HfTokenizerJson =
            serde_json::from_str(json_str).map_err(|e| TokenizerError::Json(e.to_string()))?;
        if parsed.model.model_type != "BPE" {
            return Err(TokenizerError::Format(format!(
                "Expected BPE model, got {}",
                parsed.model.model_type
            )));
        }
        let vocab = &parsed.model.vocab;
        let mut added_tokens = parsed.added_tokens;

        let (b2c, c2b) = build_byte_level_tables();
        let ids = vocab.values().copied();
        let max_id = ids.chain(added_tokens.iter().map(|a| a.id)).max().unwrap_or(0) as usize;
        if max_id >= ZYTOK_MAX_COUNT {
            return Err(TokenizerError::Format(format!("token id {max_id} out of range")));
        }
        let vocab_size = max_id + 1;

        let mut byte_to_id = [NO_ID; 256];
        for (b, &ch) in b2c.iter().enumerate() {
            byte_to_id[b] = *vocab.get(&ch.to_string()).ok_or_else(|| {
                TokenizerError::Format(format!(
                    "Vocab missing byte-level base character for byte 0x{:02x}",
                    b
                ))
            })?;
        }

        let mut names = vec![""; vocab_size];
        for (name, &id) in vocab {
            names[id as usize] = name;
        }
        let mut added_by_id: Vec<Option<&HfAddedToken>> = vec![None; vocab_size];
        for a in &added_tokens {
            added_by_id[a.id as usize] = Some(a);
        }
        let mut token_offsets = vec![0];
        let mut token_bytes = Vec::new();
        let mut special = Vec::with_capacity(vocab_size);
        for (name, added) in names.iter().zip(&added_by_id) {
            if let Some(added) = added {
                token_bytes.extend_from_slice(added.content.as_bytes());
            } else {
                for ch in name.chars() {
                    match c2b.get(&ch) {
                        Some(&b) => token_bytes.push(b),
                        None => token_bytes.extend_from_slice(ch.to_string().as_bytes()),
                    }
                }
            }
            token_offsets.push(token_bytes.len() as u32);
            special.push(added.is_some_and(|a| a.special) as u8);
        }
        // Sort added tokens by length descending for leftmost-longest matching.
        added_tokens.sort_by(|a, b| b.content.len().cmp(&a.content.len()));

        let mut merges = Vec::with_capacity(parsed.model.merges.len());
        for (rank, m) in parsed.model.merges.iter().enumerate() {
            let (left, right): (&str, &str) = match m {
                RawMerge::Pair(a, b) => (a.as_str(), b.as_str()),
                RawMerge::Str(s) => {
                    let Some((a, b)) = s.split_once(' ') else {
                        return Err(TokenizerError::Format(format!("Malformed merge: {}", s)));
                    };
                    (a, b)
                }
            };
            let (Some(&left_id), Some(&right_id)) = (vocab.get(left), vocab.get(right)) else {
                continue;
            };
            if let Some(&merged_id) = vocab.get(&format!("{left}{right}")) {
                merges.push(MergeEntry {
                    key: merge_key(left_id, right_id),
                    rank: rank as u32,
                    merged_id,
                });
            }
        }
        // Of merges listed twice the last counts, as in `tokenizers`.
        merges.sort_unstable_by_key(|m| (m.key, std::cmp::Reverse(m.rank)));
        merges.dedup_by_key(|m| m.key);

        let added_id = |content: &str| {
            let added = added_tokens.iter().find(|a| a.content == content);
            added.map(|a| a.id)
        };
        let named = |content: &str| added_id(content).or_else(|| vocab.get(content).copied());
        let with_bytes = |content: &str| {
            let token = |w: &[u32]| &token_bytes[w[0] as usize..w[1] as usize];
            let mut tokens = token_offsets.windows(2).map(token);
            let id = tokens.position(|raw| raw == content.as_bytes());
            id.map(|id| id as u32)
        };
        let configured = eos.and_then(|eos| added_id(eos).or_else(|| with_bytes(eos)));
        let tables = Tables {
            eos_token_id: configured.or_else(|| named("<|endoftext|>")),
            commit_token_id: named("<|commit|>"),
            pre_tok: parse_pre_tokenizer(parsed.pre_tokenizer.as_ref()),
            byte_to_id,
            special,
            merges,
            source_size: json_str.len() as u64,
            token_offsets,
            token_bytes,
            added_tokens,
        };
        Self::from_image(Image::Owned(tables.to_image()))
    }

    /// The `ZYTOK001` image in use; written to a file, `from_zytok_mmap` reads it.
    pub fn as_zytok_bytes(&self) -> &[u8] {
        self.image.as_bytes()
    }

    /// Whether the tables are mapped from a file rather than on the heap.
    pub fn is_mapped(&self) -> bool {
        matches!(self.image, Image::Mapped(_))
    }

    /// Let the OS drop the resident pages of a mapped file (`MADV_DONTNEED`); they are
    /// read again when next used.
    pub fn trim(&self) {
        if let Image::Mapped(map) = &self.image {
            map.advise_dontneed_range(0, map.len());
        }
    }

    /// The size of the `tokenizer.json` the image was made from.
    fn source_size(&self) -> u64 {
        read_u64_le(self.image.as_bytes(), header::SOURCE_SIZE)
    }

    #[inline]
    fn token_offsets(&self) -> &[u32] {
        table(self.image.as_bytes(), &self.sections.token_offsets)
    }

    #[inline]
    fn token_bytes(&self) -> &[u8] {
        &self.image.as_bytes()[self.sections.token_bytes.clone()]
    }

    #[inline]
    fn special(&self) -> &[u8] {
        &self.image.as_bytes()[self.sections.special.clone()]
    }

    #[inline]
    fn merges(&self) -> &[MergeEntry] {
        table(self.image.as_bytes(), &self.sections.merges)
    }

    /// If `(left, right)` is a BPE merge pair, return its merged token ID.
    #[inline]
    pub fn merged_token(&self, left: u32, right: u32) -> Option<u32> {
        let merges = self.merges();
        let idx = merges
            .binary_search_by_key(&merge_key(left, right), |m| m.key)
            .ok()?;
        Some(merges[idx].merged_id)
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.sections.vocab_size
    }

    #[inline]
    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    #[inline]
    pub fn commit_token_id(&self) -> Option<u32> {
        self.commit_token_id
    }

    pub fn token_to_id(&self, content: &str) -> Option<u32> {
        if let Some(a) = self.added_tokens.iter().find(|a| a.content == content) {
            return Some(a.id);
        }
        let target = Some(content.as_bytes());
        (0..self.vocab_size() as u32).find(|&id| self.id_to_bytes(id) == target)
    }

    #[inline]
    pub fn id_to_bytes(&self, id: u32) -> Option<&[u8]> {
        let id = id as usize;
        let offsets = self.token_offsets();
        let end = *offsets.get(id + 1)?;
        Some(&self.token_bytes()[offsets[id] as usize..end as usize])
    }

    /// Whether `id` is an added token marked special.
    #[inline]
    pub fn is_special(&self, id: u32) -> bool {
        self.special().get(id as usize).is_some_and(|&flag| flag != 0)
    }

    /// Decode token IDs back to UTF-8 string (matches `tokenizers.decode(ids, skip_special_tokens=...)`).
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut raw = Vec::new();
        for &id in ids {
            if skip_special_tokens && self.is_special(id) {
                continue;
            }
            raw.extend_from_slice(self.id_to_bytes(id).unwrap_or_default());
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    /// Token IDs whose decoded piece starts with a single leading ASCII space (`b" "` and not `b"  "`).
    /// Matches `zhiyin/lm.py::_find_space_tok_ids` and `zhiyin/llama_lm.py::_find_space_tok_ids`.
    pub fn space_token_ids(&self) -> Vec<u32> {
        (0..self.vocab_size() as u32)
            .filter(|&id| {
                let raw = self.id_to_bytes(id).unwrap_or_default();
                !self.is_special(id) && raw.starts_with(b" ") && !raw.starts_with(b"  ")
            })
            .collect()
    }

    /// Encode UTF-8 text into token IDs (exact match to `tokenizers.encode(text, add_special_tokens=False).ids`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        if self.added_tokens.is_empty() {
            self.encode_normal_segment(text, &mut out);
            return out;
        }

        let mut pos = 0usize;
        while pos < text.len() {
            let rest = &text[pos..];
            // Find earliest match among added_tokens (tie-break by longest since added_tokens is sorted longest-first).
            let mut best: Option<(usize, &HfAddedToken)> = None;
            for tok in &self.added_tokens {
                if tok.content.is_empty() {
                    continue;
                }
                if let Some(rel_idx) = rest.find(&tok.content) {
                    let match_start = pos + rel_idx;
                    let match_end = match_start + tok.content.len();
                    if tok.single_word {
                        let left_word = text[..match_start]
                            .chars()
                            .next_back()
                            .map(|c| c.is_alphanumeric() || c == '_')
                            .unwrap_or(false);
                        let right_word = text[match_end..]
                            .chars()
                            .next()
                            .map(|c| c.is_alphanumeric() || c == '_')
                            .unwrap_or(false);
                        if left_word || right_word {
                            continue;
                        }
                    }
                    let replace = match best {
                        None => true,
                        Some((best_idx, best_tok)) => {
                            rel_idx < best_idx
                                || (rel_idx == best_idx && tok.content.len() > best_tok.content.len())
                        }
                    };
                    if replace {
                        best = Some((rel_idx, tok));
                    }
                }
            }

            match best {
                None => {
                    self.encode_normal_segment(rest, &mut out);
                    break;
                }
                Some((rel_idx, tok)) => {
                    let mut seg_end = pos + rel_idx;
                    let mut next_pos = seg_end + tok.content.len();
                    if tok.lstrip {
                        while seg_end > pos {
                            if let Some(ch) = text[pos..seg_end].chars().next_back() {
                                if ch.is_whitespace() {
                                    seg_end -= ch.len_utf8();
                                    continue;
                                }
                            }
                            break;
                        }
                    }
                    if tok.rstrip {
                        while next_pos < text.len() {
                            if let Some(ch) = text[next_pos..].chars().next() {
                                if ch.is_whitespace() {
                                    next_pos += ch.len_utf8();
                                    continue;
                                }
                            }
                            break;
                        }
                    }
                    if seg_end > pos {
                        self.encode_normal_segment(&text[pos..seg_end], &mut out);
                    }
                    out.push(tok.id);
                    pos = next_pos;
                }
            }
        }
        out
    }

    fn encode_normal_segment(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let owned_prefixed;
        let target: &str = if self.add_prefix_space && !text.starts_with(' ') {
            owned_prefixed = format!(" {}", text);
            &owned_prefixed
        } else {
            text
        };

        match &self.splitter {
            Some(splitter) => splitter.split(target, |word| self.bpe_encode_piece(word, out)),
            None => self.bpe_encode_piece(target, out),
        }
    }

    /// Run exact merge-rank BPE on a single pre-tokenized UTF-8 piece.
    fn bpe_encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let bytes = piece.as_bytes();
        if bytes.is_empty() {
            return;
        }
        if bytes.len() == 1 {
            out.push(self.byte_to_id[bytes[0] as usize]);
            return;
        }

        /// (rank, merged id) of two neighbours that do not merge.
        const NO_MERGE: (u32, u32) = (NO_RANK, 0);
        /// To be looked up again.
        const STALE: (u32, u32) = (NO_RANK, 1);

        let merges = self.merges();
        let look_up = |left: u32, right: u32| {
            let found = merges.binary_search_by_key(&merge_key(left, right), |m| m.key);
            found.map_or(NO_MERGE, |at| (merges[at].rank, merges[at].merged_id))
        };
        let mut word: Vec<u32> = bytes.iter().map(|&b| self.byte_to_id[b as usize]).collect();
        // `joins[i]` is the merge of `word[i]` and `word[i + 1]`, kept from round to
        // round: a search costs more than hashing, and a round changes few of them.
        let mut joins: Vec<(u32, u32)> = word.windows(2).map(|w| look_up(w[0], w[1])).collect();
        joins.push(NO_MERGE);

        loop {
            let (at, &(rank, merged_id)) = joins
                .iter()
                .enumerate()
                .min_by_key(|(_, join)| join.0)
                .expect("a word has at least one token");
            if rank == NO_RANK {
                break;
            }
            let (left, right) = (word[at], word[at + 1]);

            // Merge every such pair, from the left, closing the gaps.
            let (mut read, mut write) = (0, 0);
            while read < word.len() {
                if word[read] == left && word.get(read + 1) == Some(&right) {
                    word[write] = merged_id;
                    joins[write] = STALE;
                    if write > 0 {
                        joins[write - 1] = STALE;
                    }
                    read += 2;
                } else {
                    word[write] = word[read];
                    joins[write] = joins[read];
                    read += 1;
                }
                write += 1;
            }
            word.truncate(write);
            joins.truncate(write);
            for i in 0..write {
                if joins[i] == STALE {
                    joins[i] = word.get(i + 1).map_or(NO_MERGE, |&next| look_up(word[i], next));
                }
            }
        }

        out.extend_from_slice(&word);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// A `tokenizer.json` with the 256 byte tokens, a token and merges for each of
    /// `words` (joined from the left, byte by byte), and two added tokens.
    pub(crate) fn sample_json(words: &[&str]) -> String {
        let (b2c, _) = build_byte_level_tables();
        let mut vocab: HashMap<String, u32> = HashMap::new();
        for (id, ch) in b2c.iter().enumerate() {
            vocab.insert(ch.to_string(), id as u32);
        }
        let mut merges = Vec::new();
        for word in words {
            let chars: Vec<char> = word.bytes().map(|b| b2c[b as usize]).collect();
            for end in 2..=chars.len() {
                let whole: String = chars[..end].iter().collect();
                if !vocab.contains_key(&whole) {
                    vocab.insert(whole, vocab.len() as u32);
                    let left: String = chars[..end - 1].iter().collect();
                    merges.push(serde_json::json!([left, chars[end - 1].to_string()]));
                }
            }
        }
        let next = vocab.len() as u32;
        let added = |id: u32, content: &str, lstrip: bool| {
            serde_json::json!({"id": id, "content": content, "single_word": false,
                "lstrip": lstrip, "rstrip": false, "normalized": false, "special": true})
        };
        serde_json::json!({
            "added_tokens": [added(next, "<|commit|>", true), added(next + 1, "<|endoftext|>", false)],
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": r"\p{L}+|\s+(?!\S)|\s?\S+"}},
                {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}]},
            "model": {"type": "BPE", "vocab": vocab, "merges": merges},
        })
        .to_string()
    }

    const WORDS: [&str; 6] = ["眼睛", "眼", "眼光", "hello", "help", " the"];
    const TEXTS: [&str; 6] = [
        "",
        "眼睛眼光眼",
        "hello help the  hel",
        "今天 <|commit|>眼睛<|endoftext|>",
        "\u{1F600}\0\n\n x",
        "hhehelhellhello",
    ];

    /// A directory of its own, removed at the end.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("zytok-{}-{n}", std::process::id()));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }

        /// Replaces the file rather than its contents, which a test may have mapped.
        fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
            let path = self.0.join(name);
            let _ = fs::remove_file(&path);
            fs::write(&path, bytes).unwrap();
            path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn open_bytes(bytes: &[u8]) -> Result<BpeTokenizer, TokenizerError> {
        let dir = TempDir::new();
        BpeTokenizer::from_zytok_mmap(dir.write("t.zytok", bytes))
    }

    #[test]
    fn test_byte_level_bijection() {
        let (b2c, c2b) = build_byte_level_tables();
        assert_eq!(c2b.len(), 256);
        for b in 0..=255u8 {
            let ch = b2c[b as usize];
            assert_eq!(c2b.get(&ch), Some(&b));
        }
        assert_eq!(b2c[b' ' as usize], '\u{0120}'); // Ġ
        assert_eq!(b2c[b'\n' as usize], '\u{010A}'); // Ċ
    }

    #[test]
    fn merges_apply_by_rank() {
        let tok = BpeTokenizer::from_json_str(&sample_json(&["ab", "bc", "aa"])).unwrap();
        let id = |text: &str| tok.token_to_id(text).unwrap();
        assert_eq!(tok.encode("abc"), [id("ab"), id("c")]);
        assert_eq!(tok.encode("bcab"), [id("bc"), id("ab")]);
        assert_eq!(tok.encode("aaa"), [id("aa"), id("a")]);
        assert_eq!(tok.encode("aabaaaa"), [id("a"), id("ab"), id("aa"), id("aa")]);
    }

    #[test]
    fn a_mapped_tokenizer_equals_the_json() {
        let json = BpeTokenizer::from_json_str(&sample_json(&WORDS)).unwrap();
        let mapped = open_bytes(json.as_zytok_bytes()).unwrap();
        assert!(mapped.is_mapped() && !json.is_mapped());
        assert_eq!(mapped.vocab_size(), json.vocab_size());
        assert_eq!(mapped.added_tokens, json.added_tokens);
        assert_eq!(mapped.eos_token_id(), json.token_to_id("<|endoftext|>"));
        assert_eq!(mapped.commit_token_id(), json.token_to_id("<|commit|>"));
        assert_eq!(mapped.space_token_ids(), json.space_token_ids());
        for id in 0..json.vocab_size() as u32 + 2 {
            assert_eq!(mapped.id_to_bytes(id), json.id_to_bytes(id));
            assert_eq!(mapped.is_special(id), json.is_special(id));
        }
        assert_eq!(json.id_to_bytes(u32::MAX), None);
        for text in TEXTS {
            let ids = json.encode(text);
            assert_eq!(mapped.encode(text), ids, "{text:?}");
            mapped.trim();
            assert_eq!(mapped.encode(text), ids, "{text:?} after trim");
            assert_eq!(mapped.decode(&ids, true), json.decode(&ids, true));
        }
        assert_eq!(json.decode(&json.encode("眼睛 help"), false), "眼睛 help");
    }

    #[test]
    fn merged_token_matches_bpe_table() {
        let tok = BpeTokenizer::from_json_str(&sample_json(&["ab", "cd", "眼睛"])).unwrap();
        let mapped = open_bytes(tok.as_zytok_bytes()).unwrap();
        let id_a = tok.encode("a")[0];
        let id_b = tok.encode("b")[0];
        let id_c = tok.encode("c")[0];
        let id_ab = tok.encode("ab")[0];
        assert_eq!(tok.merged_token(id_a, id_b), Some(id_ab));
        assert_eq!(mapped.merged_token(id_a, id_b), Some(id_ab));
        assert_eq!(tok.merged_token(id_a, id_c), None);
        assert_eq!(mapped.merged_token(id_a, id_c), None);
    }

    #[test]
    fn an_export_beside_the_json_is_used_unless_stale_or_damaged() {
        let dir = TempDir::new();
        let json = sample_json(&WORDS);
        let tok = BpeTokenizer::from_json_str(&json).unwrap();
        let image = tok.as_zytok_bytes();
        let mapped = |path: &Path| BpeTokenizer::from_file(path).unwrap().is_mapped();

        let plain = dir.write("tokenizer.json", json.as_bytes());
        let named = dir.write("tone-tokenizer.json", json.as_bytes());
        assert!(!mapped(&plain) && !mapped(&named));
        assert!(mapped(&dir.write("tokenizer.zytok", image)));
        assert!(mapped(&plain) && !mapped(&named));
        dir.write("tone.zytok", image);
        assert!(mapped(&named));

        dir.write("tokenizer.zytok", &image[..image.len() - 1]);
        assert!(!mapped(&plain));
        dir.write("tokenizer.zytok", image);
        dir.write("tokenizer.json", format!("{json} ").as_bytes());
        assert!(!mapped(&plain));
    }

    #[test]
    fn eos_comes_from_the_config() {
        let dir = TempDir::new();
        let path = dir.write("tokenizer.json", sample_json(&WORDS).as_bytes());
        for (config, eos) in [
            (r#"{"eos_token": "<|commit|>"}"#, "<|commit|>"),
            (r#"{"eos_token": {"content": "help"}}"#, "help"),
            (r#"{"eos_token": "no such token"}"#, "<|endoftext|>"),
            (r#"{"eos_token": null}"#, "<|endoftext|>"),
        ] {
            dir.write("tokenizer_config.json", config.as_bytes());
            let tok = BpeTokenizer::from_file(&path).unwrap();
            assert_eq!(tok.eos_token_id(), tok.token_to_id(eos), "{config}");
            let mapped = open_bytes(tok.as_zytok_bytes()).unwrap();
            assert_eq!(mapped.eos_token_id(), tok.eos_token_id());
        }

        // Also when it changed after the export.
        let tok = BpeTokenizer::from_file(&path).unwrap();
        dir.write("tokenizer.zytok", tok.as_zytok_bytes());
        dir.write("tokenizer_config.json", br#"{"eos_token": "<|commit|>"}"#);
        let mapped = BpeTokenizer::from_file(&path).unwrap();
        assert!(mapped.is_mapped());
        assert_eq!(mapped.eos_token_id(), tok.commit_token_id());
    }

    #[test]
    fn the_python_exporter_writes_the_same_image() {
        let dir = TempDir::new();
        let json = dir.write("tokenizer.json", sample_json(&WORDS).as_bytes());
        dir.write("tokenizer_config.json", br#"{"eos_token": "help"}"#);
        let ours = BpeTokenizer::from_file(&json).unwrap();

        let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools/export_tokenizer_native.py");
        let exported = dir.0.join("exported.zytok");
        let run = std::process::Command::new("python3")
            .arg(script)
            .args([Path::new("--in"), &json, Path::new("--out"), &exported])
            .output();
        let output = match run {
            Ok(output) => output,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                eprintln!("skipped: no python3");
                return;
            }
            Err(e) => panic!("python3: {e}"),
        };
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        assert!(fs::read(&exported).unwrap() == ours.as_zytok_bytes());
    }

    #[test]
    fn damaged_tables_are_errors() {
        let tok = BpeTokenizer::from_json_str(&sample_json(&WORDS)).unwrap();
        let good = tok.as_zytok_bytes();
        let damaged = |at: usize, bytes: &[u8]| {
            let mut image = good.to_vec();
            image[at..at + bytes.len()].copy_from_slice(bytes);
            open_bytes(&image).is_err()
        };
        let start = |at: usize| read_u64_le(good, at) as usize;
        let none = u32::MAX.to_le_bytes();

        for len in [0, 7, 127, 128, good.len() / 2, good.len() - 1] {
            assert!(open_bytes(&good[..len]).is_err(), "cut to {len}");
        }
        assert!(open_bytes(&[good, &[0; 64]].concat()).is_err(), "longer");
        assert!(damaged(0, b"ZYTOK002"));
        assert!(damaged(header::VERSION, &2u32.to_le_bytes()), "version");
        assert!(damaged(header::FLAGS, &4u32.to_le_bytes()), "flags");
        assert!(damaged(header::EOS_ID, &(1u32 << 20).to_le_bytes()), "eos");
        assert!(damaged(start(header::BYTE_TO_ID), &none), "byte token");
        assert!(damaged(start(header::TOKEN_OFFSETS), &1u32.to_le_bytes()), "first offset");
        assert!(damaged(start(header::TOKEN_OFFSETS) + 4, &none), "offset order");
        assert!(damaged(start(header::MERGES) + 16, &[0; 8]), "merge order");
        assert!(damaged(start(header::MERGES) + 8, &none), "merge rank");
        assert!(damaged(start(header::MERGES) + 12, &none), "merged id");
        assert!(damaged(start(header::ADDED), &none), "added id");
        assert!(damaged(start(header::ADDED) + 8, &none), "added length");
        assert!(damaged(start(header::ADDED) + 12, &[0xff]), "added text");
        assert!(damaged(start(header::PATTERN), b"("), "pattern");
        for at in [
            header::BYTE_TO_ID,
            header::TOKEN_OFFSETS,
            header::TOKEN_BYTES,
            header::SPECIAL,
            header::MERGES,
            header::ADDED,
            header::PATTERN,
        ] {
            let offset = start(at) as u64;
            for bad in [0, offset + 1, good.len() as u64 + 64, 1 << 40, u64::MAX - 63] {
                assert!(damaged(at, &bad.to_le_bytes()), "offset at {at}: {bad}");
            }
        }
    }

    /// Whatever the header says, opening fails or what opens can be used.
    #[test]
    fn no_header_makes_it_panic() {
        let tok = BpeTokenizer::from_json_str(&sample_json(&WORDS)).unwrap();
        let good = tok.as_zytok_bytes();
        let values = [0, 1, 3, 64, 128, 192, 255, 256, 4096, 1 << 24, u32::MAX - 1, u32::MAX];
        for at in (8..ZYTOK_HEADER_SIZE).step_by(4) {
            for value in values {
                let mut image = good.to_vec();
                image[at..at + 4].copy_from_slice(&u32::to_le_bytes(value));
                if let Ok(tok) = BpeTokenizer::from_image(Image::Owned(to_words(&image))) {
                    tok.space_token_ids();
                    for text in TEXTS {
                        tok.decode(&tok.encode(text), false);
                    }
                }
            }
        }
    }
}
