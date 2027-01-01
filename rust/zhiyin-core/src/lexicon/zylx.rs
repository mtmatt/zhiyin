//! `ZYLX0001` (v1 / v2): the merged base lexicon in one read-only file, looked
//! up in place. Mapped, its pages are clean and shared, so they do not count
//! towards an iOS keyboard's memory limit, and opening it reads only the header,
//! the syllables and the counts of their commonest characters.
//!
//! Little-endian. A 96-byte header, then the sections below in this order,
//! each padded to 8 bytes; their sizes follow from the header's counts.
//! `tools/export_lexicon.py` writes the same bytes as [`encode`].
//!
//! ```text
//! header   magic[8] "ZYLX0001", then u32 each: version (1 or 2), count_width
//!          (2 or 4), words, ordered, counts, text_bytes, syllable_refs,
//!          syllables, buckets, entries, use_chars, uses, leads, max_chars;
//!          f64 total; u64 file_size;
//!          v1: 16 zero bytes
//!          v2: u32 each: dag_keys, dag_words, dag_keys_bytes, dag_words_bytes
//!
//! counts         f64 [counts]         the distinct corpus counts, ascending
//! bucket_keys    u64 [buckets]        hash of a bucket's first symbols, ascending
//! commonest      f64 [syllables]      count of the commonest character read so;
//!                                     -1: no character by itself is
//! use_counts     f64 [uses]           (with use_syllables) how often words read
//!                                     a character so
//! blocks         u32 [2 * blocks]     per 16 words: where their text and their
//!                                     syllables start
//! bucket_starts  u32 [buckets + 1]    into entries
//! entries        u32 [entries]        word << 8 | reading number
//! order          u32 [ordered]        the words with readings, in the order the
//!                                     text files give them
//! use_chars      u32 [2 * (use_chars + 1)]  character, start in uses; ascending
//! leads          u32 [2 * leads]      first symbol << 24 | character, count number
//! syllable_text  [16] [syllables]     UTF-8 padded with zeros, ascending
//! word_lengths   u8 [2 * words]       bytes of text, syllables of all readings
//! count_numbers  u16 or u32 [words]   into counts
//! syllable_refs  u16 [syllable_refs]  each word's readings end to end
//! use_syllables  u16 [uses]
//! text           UTF-8                the words end to end, ascending
//!
//! --- version 2 only (pre-baked base WholeSyllableIndex for zero-copy DAG) ---
//! dag_meta        24 bytes            f64 lm_char_share, f64 lm_reading_share,
//!                                     u32 longest, u32 max_piece
//! dag_keys_ends   u32 [dag_keys]      byte ends in dag_keys_text
//! dag_words_ends  u32 [dag_words]     byte ends in dag_words_text
//! dag_first_words u32 [dag_keys + 1]  range in dag_words for each key
//! dag_keys_text   UTF-8 [dag_keys_bytes]   sorted toneless spelling keys
//! dag_words_text  UTF-8 [dag_words_bytes]  words per key, commonest first
//! ```
//!
//! Words are numbered in the order of their text, so finding one is a binary
//! search. Words with a count but no reading are among them. Entries and leads
//! are of the words in Traditional characters only.
//!
//! The header and the sections' sizes are checked on opening. Contents are not,
//! as that would read the whole file: a damaged number is looked up as nothing
//! (an empty word, a count of 0), never out of bounds.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io;
use std::ops::{Deref, Range};
use std::path::Path;

use super::source::LexiconData;
use crate::cp950::is_traditional;
use crate::joining::MAX_PIECE;
use crate::personal::toneless;
use crate::tuning::{Tuning, STANDALONE_READINGS};
#[cfg(windows)]
use crate::win32;

pub const MAGIC: &[u8; 8] = b"ZYLX0001";
const VERSION_V1: u32 = 1;
const VERSION: u32 = 2;
const HEADER_BYTES: usize = 96;
const DAG_META_BYTES: usize = 24;
const BLOCK_WORDS: usize = 16;
const SYLLABLE_BYTES: usize = 16;
const READING_BITS: u32 = 8;
const NEVER_ALONE: f64 = -1.0;

#[derive(Debug)]
pub enum LexiconError {
    Io(io::Error),
    /// Not a `ZYLX0001` file, a damaged one, or a lexicon the format cannot hold.
    Format(String),
}

impl fmt::Display for LexiconError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "the lexicon cannot be read: {error}"),
            Self::Format(reason) => write!(f, "not a usable lexicon: {reason}"),
        }
    }
}

impl std::error::Error for LexiconError {}

impl From<io::Error> for LexiconError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

fn format_error(reason: impl Into<String>) -> LexiconError {
    LexiconError::Format(reason.into())
}

/// A Zhuyin letter as 1..=37 (ㄅ..ㄩ), `None` for anything else.
pub fn symbol_code(symbol: char) -> Option<u8> {
    ('ㄅ'..='ㄩ')
        .contains(&symbol)
        .then(|| (symbol as u32 - 'ㄅ' as u32 + 1) as u8)
}

fn symbol_of(code: u8) -> Option<char> {
    char::from_u32('ㄅ' as u32 + u32::from(code) - 1).filter(|&c| symbol_code(c) == Some(code))
}

/// FNV-1a over the symbol codes. `encode` checks that no two of a file's are
/// the same; that one missing from the file seems to be there has odds of 2^-48.
fn bucket_key(first: &[u8]) -> u64 {
    first.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &code| {
        (hash ^ u64::from(code)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

// ---------------------------------------------------------------- layout

#[derive(Clone, Copy)]
enum Section {
    Counts,
    BucketKeys,
    Commonest,
    UseCounts,
    Blocks,
    BucketStarts,
    Entries,
    Order,
    UseChars,
    Leads,
    SyllableText,
    WordLengths,
    CountNumbers,
    SyllableRefs,
    UseSyllables,
    Text,
    DagMeta,
    DagKeysEnds,
    DagWordsEnds,
    DagFirstWords,
    DagKeysText,
    DagWordsText,
}

const BASE_SECTIONS: usize = Section::Text as usize + 1;
const SECTIONS: usize = Section::DagWordsText as usize + 1;

#[derive(Debug, Clone, Default)]
struct Header {
    version: u32,
    count_width: u32,
    words: u32,
    ordered: u32,
    counts: u32,
    text_bytes: u32,
    syllable_refs: u32,
    syllables: u32,
    buckets: u32,
    entries: u32,
    use_chars: u32,
    uses: u32,
    leads: u32,
    max_chars: u32,
    total: f64,
    dag_keys: u32,
    dag_words: u32,
    dag_keys_bytes: u32,
    dag_words_bytes: u32,
}

impl Header {
    fn numbers(&self) -> [u32; 14] {
        [
            self.version,
            self.count_width,
            self.words,
            self.ordered,
            self.counts,
            self.text_bytes,
            self.syllable_refs,
            self.syllables,
            self.buckets,
            self.entries,
            self.use_chars,
            self.uses,
            self.leads,
            self.max_chars,
        ]
    }

    fn encode(&self, file_size: usize) -> Vec<u8> {
        let mut bytes = MAGIC.to_vec();
        for number in self.numbers() {
            bytes.extend(number.to_le_bytes());
        }
        bytes.extend(self.total.to_le_bytes());
        bytes.extend((file_size as u64).to_le_bytes());
        if self.version >= VERSION {
            for number in [
                self.dag_keys,
                self.dag_words,
                self.dag_keys_bytes,
                self.dag_words_bytes,
            ] {
                bytes.extend(number.to_le_bytes());
            }
        }
        bytes.resize(HEADER_BYTES, 0);
        bytes
    }

    fn decode(bytes: &[u8]) -> Result<Self, LexiconError> {
        if bytes.len() < HEADER_BYTES || !bytes.starts_with(MAGIC) {
            return Err(format_error("it does not start as a ZYLX0001 file"));
        }
        let number = |index: usize| u32::from_le_bytes(array_at(bytes, 8 + 4 * index));
        let version = number(0);
        if !matches!(version, VERSION_V1 | VERSION) {
            return Err(format_error(format!("version {version} is unknown")));
        }
        let (dag_keys, dag_words, dag_keys_bytes, dag_words_bytes) = if version >= VERSION {
            (
                u32::from_le_bytes(array_at(bytes, 80)),
                u32::from_le_bytes(array_at(bytes, 84)),
                u32::from_le_bytes(array_at(bytes, 88)),
                u32::from_le_bytes(array_at(bytes, 92)),
            )
        } else {
            (0, 0, 0, 0)
        };
        let header = Self {
            version,
            count_width: number(1),
            words: number(2),
            ordered: number(3),
            counts: number(4),
            text_bytes: number(5),
            syllable_refs: number(6),
            syllables: number(7),
            buckets: number(8),
            entries: number(9),
            use_chars: number(10),
            uses: number(11),
            leads: number(12),
            max_chars: number(13),
            total: f64::from_le_bytes(array_at(bytes, 64)),
            dag_keys,
            dag_words,
            dag_keys_bytes,
            dag_words_bytes,
        };
        if !matches!(header.count_width, 2 | 4) {
            return Err(format_error("its count numbers are neither 2 nor 4 bytes"));
        }
        if !(header.total.is_finite() && header.total > 0.0) {
            return Err(format_error("its counts add up to nothing"));
        }
        let file_size = u64::from_le_bytes(array_at(bytes, 72));
        if file_size != bytes.len() as u64 || header.section_starts()[SECTIONS] != file_size {
            return Err(format_error("it is cut short or its sizes do not add up"));
        }
        Ok(header)
    }

    /// Bytes of each section, before padding.
    fn section_sizes(&self) -> [u64; SECTIONS] {
        let [words, syllables, buckets, uses] =
            [self.words, self.syllables, self.buckets, self.uses].map(u64::from);
        let dag = if self.version >= VERSION {
            [
                DAG_META_BYTES as u64,
                4 * u64::from(self.dag_keys),
                4 * u64::from(self.dag_words),
                4 * (u64::from(self.dag_keys) + 1),
                u64::from(self.dag_keys_bytes),
                u64::from(self.dag_words_bytes),
            ]
        } else {
            [0; 6]
        };
        [
            8 * u64::from(self.counts),
            8 * buckets,
            8 * syllables,
            8 * uses,
            8 * words.div_ceil(BLOCK_WORDS as u64),
            4 * (buckets + 1),
            4 * u64::from(self.entries),
            4 * u64::from(self.ordered),
            8 * (u64::from(self.use_chars) + 1),
            8 * u64::from(self.leads),
            SYLLABLE_BYTES as u64 * syllables,
            2 * words,
            u64::from(self.count_width) * words,
            2 * u64::from(self.syllable_refs),
            2 * uses,
            u64::from(self.text_bytes),
            dag[0],
            dag[1],
            dag[2],
            dag[3],
            dag[4],
            dag[5],
        ]
    }

    /// Where each section starts and, last, where the file ends.
    fn section_starts(&self) -> [u64; SECTIONS + 1] {
        let mut starts = [HEADER_BYTES as u64; SECTIONS + 1];
        for (index, size) in self.section_sizes().into_iter().enumerate() {
            starts[index + 1] = starts[index] + size.next_multiple_of(8);
        }
        starts
    }
}

/// `N` bytes at `at`, which must be inside `bytes`.
fn array_at<const N: usize>(bytes: &[u8], at: usize) -> [u8; N] {
    let mut array = [0; N];
    array.copy_from_slice(&bytes[at..at + N]);
    array
}

// ---------------------------------------------------------------- reading

/// The file's bytes: mapped, or built from the text files in memory.
enum Bytes {
    #[cfg(any(unix, windows))]
    Mapped(Mapping),
    Owned(Vec<u8>),
}

impl Deref for Bytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            #[cfg(any(unix, windows))]
            Self::Mapped(mapping) => mapping,
            Self::Owned(bytes) => bytes,
        }
    }
}

/// A whole file mapped read-only. The file must not be cut short while it is
/// mapped; the app replaces its data files, never rewrites them.
#[cfg(any(unix, windows))]
struct Mapping {
    start: std::ptr::NonNull<u8>,
    len: usize,
}

// SAFETY: the mapping is read-only and owned by this value until it is dropped.
#[cfg(any(unix, windows))]
unsafe impl Send for Mapping {}
#[cfg(any(unix, windows))]
unsafe impl Sync for Mapping {}

#[cfg(any(unix, windows))]
impl Mapping {
    #[cfg(unix)]
    fn new(file: &File, len: usize) -> io::Result<Self> {
        use std::os::fd::AsRawFd;
        // SAFETY: a new private read-only mapping of an open file; the result is checked.
        let start = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if start == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let start = std::ptr::NonNull::new(start.cast())
            .ok_or_else(|| io::Error::other("the file was mapped at address 0"))?;
        Ok(Self { start, len })
    }

    #[cfg(windows)]
    fn new(file: &File, len: usize) -> io::Result<Self> {
        use std::os::windows::io::AsRawHandle;
        // SAFETY: the handle is of an open file; both results are checked. The view
        // keeps the mapping, whose own handle is not needed any more.
        let start = unsafe {
            let mapping = win32::CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                win32::PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            );
            if mapping.is_null() {
                return Err(io::Error::last_os_error());
            }
            let start = win32::MapViewOfFile(mapping, win32::FILE_MAP_READ, 0, 0, len);
            let error = io::Error::last_os_error(); // before the next call sets another
            win32::CloseHandle(mapping);
            std::ptr::NonNull::new(start.cast()).ok_or(error)?
        };
        Ok(Self { start, len })
    }

    /// Tell the system that the pages are not needed for now. Nothing to do on
    /// Windows, which takes clean pages back by itself.
    fn advise_dontneed(&self) {
        #[cfg(unix)]
        // SAFETY: the range is this mapping, of a file and read-only, so its pages
        // are read again when used. A failure costs memory only.
        unsafe {
            libc::madvise(self.start.as_ptr().cast(), self.len, libc::MADV_DONTNEED);
        }
    }
}

#[cfg(any(unix, windows))]
impl Deref for Mapping {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: `start` and `len` are those of a mapping that lives as long as `self`.
        unsafe { std::slice::from_raw_parts(self.start.as_ptr(), self.len) }
    }
}

#[cfg(any(unix, windows))]
impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: unmaps exactly what `new` mapped, once.
        #[cfg(unix)]
        unsafe {
            libc::munmap(self.start.as_ptr().cast(), self.len);
        }
        // SAFETY: as above.
        #[cfg(windows)]
        unsafe {
            win32::UnmapViewOfFile(self.start.as_ptr().cast());
        }
    }
}

/// An open `ZYLX0001` lexicon. Words go by their number.
pub struct Image {
    bytes: Bytes,
    header: Header,
    starts: [usize; SECTIONS + 1],
}

/// A character and the count of its commonest word, of `Image::leads`.
pub type Lead = (char, f64);

impl Image {
    /// Map the file at `path` (where files cannot be mapped, read it).
    pub fn open(path: &Path) -> Result<Self, LexiconError> {
        let file = File::open(path)?;
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| format_error("it is too large to map"))?;
        if len < HEADER_BYTES {
            return Err(format_error("it is shorter than its header"));
        }
        #[cfg(any(unix, windows))]
        let bytes = Bytes::Mapped(Mapping::new(&file, len)?);
        #[cfg(not(any(unix, windows)))]
        let bytes = Bytes::Owned(std::fs::read(path)?);
        Self::new(bytes)
    }

    /// Let go of the mapped pages, which are read again as they are used. Nothing to
    /// do for an image in memory.
    pub fn trim(&self) {
        #[cfg(any(unix, windows))]
        if let Bytes::Mapped(mapping) = &self.bytes {
            mapping.advise_dontneed();
        }
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, LexiconError> {
        Self::new(Bytes::Owned(bytes))
    }

    fn new(bytes: Bytes) -> Result<Self, LexiconError> {
        let header = Header::decode(&bytes)?;
        // `decode` has found the last of them to be the file's size, a usize.
        let starts = header.section_starts().map(|start| start as usize);
        Ok(Self {
            bytes,
            header,
            starts,
        })
    }

    /// The `index`-th `N` bytes of a section; zeros past its end.
    fn item<const N: usize>(&self, section: Section, index: usize) -> [u8; N] {
        let section = section as usize;
        let at = self.starts[section] + index * N;
        if at + N > self.starts[section + 1] {
            return [0; N];
        }
        array_at(&self.bytes, at)
    }

    fn u16_at(&self, section: Section, index: usize) -> u16 {
        u16::from_le_bytes(self.item(section, index))
    }

    fn u32_at(&self, section: Section, index: usize) -> u32 {
        u32::from_le_bytes(self.item(section, index))
    }

    fn f64_at(&self, section: Section, index: usize) -> f64 {
        f64::from_le_bytes(self.item(section, index))
    }

    fn count_numbered(&self, number: usize) -> f64 {
        self.f64_at(Section::Counts, number)
    }

    /// The sum of all counts.
    pub fn total(&self) -> f64 {
        self.header.total
    }

    /// Characters of the longest word in Traditional characters.
    pub fn max_chars(&self) -> usize {
        self.header.max_chars as usize
    }

    // -------------------------------------------------------- words

    /// Where the word's text is in the text section, and its syllables in
    /// `syllable_refs`.
    fn locate(&self, word: u32) -> (Range<usize>, Range<usize>) {
        let word = word as usize;
        let block = word / BLOCK_WORDS;
        let mut text = self.u32_at(Section::Blocks, 2 * block) as usize;
        let mut syllables = self.u32_at(Section::Blocks, 2 * block + 1) as usize;
        for before in block * BLOCK_WORDS..word {
            let [text_len, syllables_len] = self.item(Section::WordLengths, before);
            text += usize::from(text_len);
            syllables += usize::from(syllables_len);
        }
        let [text_len, syllables_len] = self.item(Section::WordLengths, word);
        (
            text..text + usize::from(text_len),
            syllables..syllables + usize::from(syllables_len),
        )
    }

    fn text_bytes(&self, range: Range<usize>) -> &[u8] {
        let start = self.starts[Section::Text as usize];
        let end = start + self.header.text_bytes as usize;
        self.bytes[start..end].get(range).unwrap_or_default()
    }

    pub fn text(&self, word: u32) -> &str {
        std::str::from_utf8(self.text_bytes(self.locate(word).0)).unwrap_or_default()
    }

    /// The word's number, if the file has it.
    pub fn find(&self, text: &str) -> Option<u32> {
        let words = self.header.words as usize;
        let first_text =
            |block: usize| self.text_bytes(self.locate((block * BLOCK_WORDS) as u32).0);
        let (mut low, mut high) = (0, words.div_ceil(BLOCK_WORDS));
        while low < high {
            let middle = (low + high) / 2;
            if first_text(middle) <= text.as_bytes() {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        // `low` is the first block that starts after `text`.
        let block = low.checked_sub(1)?;
        let mut start = self.u32_at(Section::Blocks, 2 * block) as usize;
        for word in block * BLOCK_WORDS..words.min((block + 1) * BLOCK_WORDS) {
            let [text_len, _] = self.item(Section::WordLengths, word);
            let end = start + usize::from(text_len);
            if self.text_bytes(start..end) == text.as_bytes() {
                return Some(word as u32);
            }
            start = end;
        }
        None
    }

    pub fn count(&self, word: u32) -> f64 {
        let word = word as usize;
        let number = match self.header.count_width {
            2 => usize::from(self.u16_at(Section::CountNumbers, word)),
            _ => self.u32_at(Section::CountNumbers, word) as usize,
        };
        self.count_numbered(number)
    }

    pub fn has_readings(&self, word: u32) -> bool {
        !self.locate(word).1.is_empty()
    }

    /// The word's readings, as syllable numbers.
    pub fn readings(&self, word: u32) -> Vec<Vec<u32>> {
        let (text, syllables) = self.locate(word);
        let text = std::str::from_utf8(self.text_bytes(text)).unwrap_or_default();
        let syllables: Vec<u32> = syllables
            .map(|at| u32::from(self.u16_at(Section::SyllableRefs, at)))
            .collect();
        syllables
            .chunks_exact(text.chars().count().max(1))
            .map(<[u32]>::to_vec)
            .collect()
    }

    /// The words with readings, in the order the text files give them.
    pub fn words_in_order(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.header.ordered as usize).map(|index| self.u32_at(Section::Order, index))
    }

    // -------------------------------------------------------- first symbols

    /// The entries of the words whose syllables start with `first` (symbol
    /// codes): (word, its reading's syllable numbers).
    pub fn bucket(
        &self,
        first: &[u8],
    ) -> impl Iterator<Item = (u32, impl Iterator<Item = u32> + '_)> + '_ {
        let characters = first.len();
        self.bucket_entries(first).map(move |index| {
            let entry = self.u32_at(Section::Entries, index);
            let word = entry >> READING_BITS;
            let reading = (entry & ((1 << READING_BITS) - 1)) as usize;
            let start = self.locate(word).1.start + reading * characters;
            let syllables = (start..start + characters)
                .map(move |at| u32::from(self.u16_at(Section::SyllableRefs, at)));
            (word, syllables)
        })
    }

    pub fn has_bucket(&self, first: &[u8]) -> bool {
        !self.bucket_entries(first).is_empty()
    }

    fn bucket_entries(&self, first: &[u8]) -> Range<usize> {
        let key = bucket_key(first);
        let (mut low, mut high) = (0, self.header.buckets as usize);
        while low < high {
            let middle = (low + high) / 2;
            let found = u64::from_le_bytes(self.item(Section::BucketKeys, middle));
            if found == key {
                let start = self.u32_at(Section::BucketStarts, middle) as usize;
                let end = self.u32_at(Section::BucketStarts, middle + 1) as usize;
                return start..end.min(self.header.entries as usize);
            }
            if found < key {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        0..0
    }

    /// The characters that start a longer word whose first syllable starts with
    /// `symbol`, in the order the text files first have them.
    pub fn leads(&self, symbol: char) -> Vec<Lead> {
        let Some(code) = symbol_code(symbol) else {
            return Vec::new();
        };
        (0..self.header.leads as usize)
            .map(|index| {
                (
                    self.u32_at(Section::Leads, 2 * index),
                    self.u32_at(Section::Leads, 2 * index + 1),
                )
            })
            .filter(|(packed, _)| packed >> 24 == u32::from(code))
            .filter_map(|(packed, count_number)| {
                let character = char::from_u32(packed & 0x00ff_ffff)?;
                Some((character, self.count_numbered(count_number as usize)))
            })
            .collect()
    }

    /// The symbols that `leads` has characters for.
    pub fn lead_symbols(&self) -> Vec<char> {
        let mut codes: Vec<u8> = (0..self.header.leads as usize)
            .map(|index| (self.u32_at(Section::Leads, 2 * index) >> 24) as u8)
            .collect();
        codes.dedup();
        codes.into_iter().filter_map(symbol_of).collect()
    }

    // -------------------------------------------------------- syllables

    /// Every syllable of the readings, by number.
    pub fn syllables(&self) -> impl Iterator<Item = &str> {
        let start = self.starts[Section::SyllableText as usize];
        let end = start + SYLLABLE_BYTES * self.header.syllables as usize;
        let (padded_texts, _) = self.bytes[start..end].as_chunks::<SYLLABLE_BYTES>();
        padded_texts.iter().map(|padded| {
            let text = std::str::from_utf8(padded).unwrap_or_default();
            text.trim_end_matches('\0')
        })
    }

    /// The count of the commonest character read as this syllable; `None` if
    /// no character is by itself.
    pub fn commonest(&self, syllable: u32) -> Option<f64> {
        if syllable >= self.header.syllables {
            return None;
        }
        Some(self.f64_at(Section::Commonest, syllable as usize)).filter(|&count| count >= 0.0)
    }

    /// How often longer words read the character each way: (syllable number, count).
    pub fn reading_use(&self, character: char) -> Vec<(u32, f64)> {
        let (mut low, mut high) = (0, self.header.use_chars as usize);
        while low < high {
            let middle = (low + high) / 2;
            if self.u32_at(Section::UseChars, 2 * middle) < character as u32 {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        if low == self.header.use_chars as usize
            || self.u32_at(Section::UseChars, 2 * low) != character as u32
        {
            return Vec::new();
        }
        let start = self.u32_at(Section::UseChars, 2 * low + 1) as usize;
        let end = self.u32_at(Section::UseChars, 2 * low + 3) as usize;
        (start..end.min(self.header.uses as usize))
            .map(|at| {
                (
                    u32::from(self.u16_at(Section::UseSyllables, at)),
                    self.f64_at(Section::UseCounts, at),
                )
            })
            .collect()
    }

    // -------------------------------------------------------- pre-baked DAG (v2)

    /// Whether this image carries the pre-baked base `WholeSyllableIndex` (v2).
    pub fn has_dag(&self) -> bool {
        self.header.version >= VERSION
    }

    /// `(max_piece, lm_char_share, lm_reading_share)` used to bake the DAG
    /// section, or `None` for v1 files.
    pub fn dag_params(&self) -> Option<(usize, f64, f64)> {
        if !self.has_dag() {
            return None;
        }
        let lm_char_share = self.f64_at(Section::DagMeta, 0);
        let lm_reading_share = self.f64_at(Section::DagMeta, 1);
        let max_piece = self.u32_at(Section::DagMeta, 5) as usize;
        Some((max_piece, lm_char_share, lm_reading_share))
    }

    /// Symbols of the longest key in the pre-baked DAG, 0 for v1 files.
    pub fn dag_longest(&self) -> usize {
        if !self.has_dag() {
            return 0;
        }
        // Clamp to byte length so damaged bytes can never overflow callers.
        (self.u32_at(Section::DagMeta, 4) as usize).min(self.header.dag_keys_bytes as usize)
    }

    pub fn dag_keys_len(&self) -> usize {
        self.header.dag_keys as usize
    }

    fn dag_slice(&self, text_section: Section, text_bytes: u32, ends: Section, index: usize) -> &str {
        let start = index
            .checked_sub(1)
            .map_or(0, |prev| self.u32_at(ends, prev) as usize);
        let end = self.u32_at(ends, index) as usize;
        let base = self.starts[text_section as usize];
        let limit = base + text_bytes as usize;
        self.bytes[base..limit]
            .get(start..end)
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .unwrap_or_default()
    }

    pub fn dag_key(&self, index: usize) -> &str {
        if index >= self.header.dag_keys as usize {
            return "";
        }
        self.dag_slice(
            Section::DagKeysText,
            self.header.dag_keys_bytes,
            Section::DagKeysEnds,
            index,
        )
    }

    pub fn dag_find(&self, key: &str) -> Option<usize> {
        if !self.has_dag() {
            return None;
        }
        let (mut low, mut high) = (0, self.header.dag_keys as usize);
        while low < high {
            let middle = low + (high - low) / 2;
            match self.dag_key(middle).cmp(key) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => return Some(middle),
            }
        }
        None
    }

    pub fn dag_word(&self, index: usize) -> &str {
        if index >= self.header.dag_words as usize {
            return "";
        }
        self.dag_slice(
            Section::DagWordsText,
            self.header.dag_words_bytes,
            Section::DagWordsEnds,
            index,
        )
    }

    pub fn dag_words_range(&self, key_index: usize) -> Range<usize> {
        if !self.has_dag() || key_index >= self.header.dag_keys as usize {
            return 0..0;
        }
        let total = self.header.dag_words as usize;
        let start = self.u32_at(Section::DagFirstWords, key_index) as usize;
        let end = (self.u32_at(Section::DagFirstWords, key_index + 1) as usize).min(total);
        if start <= end {
            start..end
        } else {
            0..0
        }
    }

    pub fn dag_words(&self, key: &str) -> impl Iterator<Item = &str> + '_ {
        let range = self
            .dag_find(key)
            .map_or(0..0, |place| self.dag_words_range(place));
        range.map(|place| self.dag_word(place))
    }
}

// ---------------------------------------------------------------- writing

/// The lexicon as a `ZYLX0001` v2 file, including the pre-baked base
/// `WholeSyllableIndex` for zero-copy DAG joins.
pub fn encode(lexicon: &LexiconData) -> Result<Vec<u8>, LexiconError> {
    encode_with_version(lexicon, VERSION)
}

#[cfg(test)]
pub(crate) fn encode_v1(lexicon: &LexiconData) -> Result<Vec<u8>, LexiconError> {
    encode_with_version(lexicon, VERSION_V1)
}

fn encode_with_version(lexicon: &LexiconData, version: u32) -> Result<Vec<u8>, LexiconError> {
    let numbering = Numbering::new(lexicon)?;
    let words = encode_words(lexicon, &numbering)?;
    let index = encode_index(lexicon, &numbering)?;
    let characters = encode_characters(lexicon, &numbering);
    let dag = if version >= VERSION {
        Some(encode_dag(lexicon, &numbering, &characters)?)
    } else {
        None
    };
    let order: Vec<u32> = lexicon
        .readings
        .iter()
        .map(|(word, _)| numbering.words[word])
        .collect();
    let positive_counts = lexicon.occ.iter().map(|(_, &count)| count.max(0.0));

    let (dag_keys, dag_words, dag_keys_bytes, dag_words_bytes) = match &dag {
        Some(dag) => (
            dag.keys_ends.len() as u32,
            dag.words_ends.len() as u32,
            file_number(dag.keys_text.len(), "the DAG keys' text")?,
            file_number(dag.words_text.len(), "the DAG words' text")?,
        ),
        None => (0, 0, 0, 0),
    };
    let header = Header {
        version,
        count_width: numbering.count_width(),
        words: numbering.words_ascending.len() as u32,
        ordered: order.len() as u32,
        counts: numbering.counts.len() as u32,
        text_bytes: file_number(words.text.len(), "the words' text")?,
        syllable_refs: file_number(words.syllable_refs.len(), "the syllables of all readings")?,
        syllables: numbering.syllables_ascending.len() as u32,
        buckets: index.bucket_keys.len() as u32,
        entries: file_number(index.entries.len(), "the readings")?,
        use_chars: (characters.use_chars.len() / 2 - 1) as u32,
        uses: characters.use_counts.len() as u32,
        leads: (index.leads.len() / 2) as u32,
        max_chars: index.max_chars as u32,
        total: exact_sum(positive_counts),
        dag_keys,
        dag_words,
        dag_keys_bytes,
        dag_words_bytes,
    };
    let (dag_meta, dag_keys_ends, dag_words_ends, dag_first_words, dag_keys_text, dag_words_text) =
        match dag {
            Some(dag) => (
                dag.meta,
                le_bytes(&dag.keys_ends, |n| n.to_le_bytes()),
                le_bytes(&dag.words_ends, |n| n.to_le_bytes()),
                le_bytes(&dag.first_words, |n| n.to_le_bytes()),
                dag.keys_text,
                dag.words_text,
            ),
            None => (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ),
        };
    let sections: [Vec<u8>; SECTIONS] = [
        le_bytes(&numbering.counts, |n| n.to_le_bytes()),
        le_bytes(&index.bucket_keys, |n| n.to_le_bytes()),
        le_bytes(&characters.commonest, |n| n.to_le_bytes()),
        le_bytes(&characters.use_counts, |n| n.to_le_bytes()),
        le_bytes(&words.blocks, |n| n.to_le_bytes()),
        le_bytes(&index.bucket_starts, |n| n.to_le_bytes()),
        le_bytes(&index.entries, |n| n.to_le_bytes()),
        le_bytes(&order, |n| n.to_le_bytes()),
        le_bytes(&characters.use_chars, |n| n.to_le_bytes()),
        le_bytes(&index.leads, |n| n.to_le_bytes()),
        numbering.syllable_text()?,
        words.lengths,
        words.count_numbers,
        le_bytes(&words.syllable_refs, |n| n.to_le_bytes()),
        le_bytes(&characters.use_syllables, |n| n.to_le_bytes()),
        words.text,
        dag_meta,
        dag_keys_ends,
        dag_words_ends,
        dag_first_words,
        dag_keys_text,
        dag_words_text,
    ];

    let starts = header.section_starts();
    let active_sections = if version >= VERSION {
        SECTIONS
    } else {
        BASE_SECTIONS
    };
    let file_size = starts[active_sections] as usize;
    let mut file = header.encode(file_size);
    file.reserve_exact(file_size - file.len());
    let expected_sizes = header.section_sizes();
    for ((section, size), end) in sections[..active_sections]
        .iter()
        .zip(expected_sizes)
        .zip(&starts[1..=active_sections])
    {
        debug_assert_eq!(section.len() as u64, size, "a section is out of its place");
        file.extend(section);
        file.resize(*end as usize, 0);
    }
    Ok(file)
}

fn le_bytes<T: Copy, const N: usize>(numbers: &[T], encode: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    numbers.iter().flat_map(|&number| encode(number)).collect()
}

fn file_number(number: usize, what: &str) -> Result<u32, LexiconError> {
    u32::try_from(number).map_err(|_| format_error(format!("{what} are too many for the format")))
}

/// The words, syllables and counts, each numbered in ascending order.
struct Numbering<'a> {
    words_ascending: Vec<&'a str>,
    words: HashMap<&'a str, u32>,
    syllables_ascending: Vec<&'a str>,
    syllables: HashMap<&'a str, u16>,
    counts: Vec<f64>,
}

impl<'a> Numbering<'a> {
    fn new(lexicon: &'a LexiconData) -> Result<Self, LexiconError> {
        let mut words_ascending: Vec<&str> = lexicon
            .readings
            .iter()
            .map(|(word, _)| word)
            .chain(lexicon.occ.iter().map(|(word, _)| word))
            .collect();
        words_ascending.sort_unstable();
        words_ascending.dedup();
        if words_ascending.len() > 1 << (32 - READING_BITS) {
            return Err(format_error("it has too many words for the format"));
        }

        let syllables: HashSet<&str> = lexicon
            .readings
            .iter()
            .flat_map(|(_, readings)| readings.iter().flatten().map(String::as_str))
            .collect();
        let mut syllables_ascending: Vec<&str> = syllables.into_iter().collect();
        syllables_ascending.sort_unstable();
        if syllables_ascending.len() > 1 << 16 {
            return Err(format_error("it has too many syllables for the format"));
        }

        let mut counts: Vec<f64> = words_ascending
            .iter()
            .map(|word| count_of(lexicon, word))
            .collect();
        counts.sort_unstable_by(f64::total_cmp);
        counts.dedup();

        Ok(Self {
            words: (0..)
                .zip(&words_ascending)
                .map(|(n, &word)| (word, n))
                .collect(),
            words_ascending,
            syllables: (0..=u16::MAX)
                .zip(&syllables_ascending)
                .map(|(n, &syllable)| (syllable, n))
                .collect(),
            syllables_ascending,
            counts,
        })
    }

    fn count_width(&self) -> u32 {
        if self.counts.len() <= 1 << 16 {
            2
        } else {
            4
        }
    }

    fn count_number(&self, count: f64) -> u32 {
        self.counts.partition_point(|&other| other < count) as u32
    }

    fn syllable_text(&self) -> Result<Vec<u8>, LexiconError> {
        let mut text = Vec::with_capacity(SYLLABLE_BYTES * self.syllables_ascending.len());
        for syllable in &self.syllables_ascending {
            if syllable.len() > SYLLABLE_BYTES {
                return Err(format_error(format!("the syllable {syllable} is too long")));
            }
            text.extend(syllable.as_bytes());
            text.resize(text.len().next_multiple_of(SYLLABLE_BYTES), 0);
        }
        Ok(text)
    }
}

fn count_of(lexicon: &LexiconData, word: &str) -> f64 {
    lexicon.occ.get(word).copied().unwrap_or(0.0)
}

#[derive(Default)]
struct WordSections {
    blocks: Vec<u32>,
    lengths: Vec<u8>,
    count_numbers: Vec<u8>,
    syllable_refs: Vec<u16>,
    text: Vec<u8>,
}

fn encode_words(
    lexicon: &LexiconData,
    numbering: &Numbering,
) -> Result<WordSections, LexiconError> {
    let mut sections = WordSections::default();
    for (number, word) in numbering.words_ascending.iter().enumerate() {
        if number % BLOCK_WORDS == 0 {
            sections.blocks.push(sections.text.len() as u32);
            sections.blocks.push(sections.syllable_refs.len() as u32);
        }
        let readings = lexicon.readings.get(word).map_or(&[][..], Vec::as_slice);
        let characters = word.chars().count();
        if readings.iter().any(|reading| reading.len() != characters) {
            return Err(format_error(format!(
                "a reading of {word} is not one syllable per character"
            )));
        }
        let syllables: Vec<u16> = readings
            .iter()
            .flatten()
            .map(|syllable| numbering.syllables[syllable.as_str()])
            .collect();
        for length in [word.len(), syllables.len()] {
            let length = u8::try_from(length)
                .map_err(|_| format_error(format!("{word} or its readings are too long")))?;
            sections.lengths.push(length);
        }
        let count_number = numbering
            .count_number(count_of(lexicon, word))
            .to_le_bytes();
        sections
            .count_numbers
            .extend(&count_number[..numbering.count_width() as usize]);
        sections.syllable_refs.extend(syllables);
        sections.text.extend(word.as_bytes());
    }
    Ok(sections)
}

struct IndexSections {
    bucket_keys: Vec<u64>,
    bucket_starts: Vec<u32>,
    entries: Vec<u32>,
    leads: Vec<u32>,
    max_chars: usize,
}

/// `Lexicon._index_words`: the words in Traditional characters by the first
/// symbols of their syllables, and their first characters.
fn encode_index(
    lexicon: &LexiconData,
    numbering: &Numbering,
) -> Result<IndexSections, LexiconError> {
    let mut buckets: HashMap<Vec<u8>, Vec<u32>> = HashMap::new();
    let mut leads: Vec<(u8, char, f64)> = Vec::new();
    let mut lead_positions: HashMap<(u8, char), usize> = HashMap::new();
    let mut max_chars = 1;
    for (word, readings) in lexicon.readings.iter() {
        if !is_traditional(word) {
            continue;
        }
        let characters = word.chars().count();
        max_chars = max_chars.max(characters);
        let count = count_of(lexicon, word);
        for (number, reading) in (0..).zip(readings) {
            let first = super::first_symbols(reading)
                .ok_or_else(|| format_error(format!("a reading of {word} is not Zhuyin")))?;
            if let (2.., Some(lead)) = (characters, word.chars().next()) {
                let position = *lead_positions.entry((first[0], lead)).or_insert_with(|| {
                    leads.push((first[0], lead, count));
                    leads.len() - 1
                });
                leads[position].2 = leads[position].2.max(count);
            }
            let entry = numbering.words[word] << READING_BITS | number;
            buckets.entry(first).or_default().push(entry);
        }
    }

    let mut keyed: Vec<(u64, Vec<u32>)> = buckets
        .into_iter()
        .map(|(first, entries)| (bucket_key(&first), entries))
        .collect();
    keyed.sort_unstable_by_key(|&(key, _)| key);
    if keyed.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err(format_error("two sequences of first symbols have one key"));
    }
    let mut bucket_starts = vec![0];
    let mut entries = Vec::new();
    for (_, bucket) in &keyed {
        entries.extend(bucket);
        bucket_starts.push(entries.len() as u32);
    }

    leads.sort_by_key(|&(symbol, ..)| symbol); // stable
    let leads = leads
        .into_iter()
        .flat_map(|(symbol, lead, count)| {
            [
                u32::from(symbol) << 24 | lead as u32,
                numbering.count_number(count),
            ]
        })
        .collect();
    Ok(IndexSections {
        bucket_keys: keyed.iter().map(|&(key, _)| key).collect(),
        bucket_starts,
        entries,
        leads,
        max_chars,
    })
}

struct CharacterSections {
    commonest: Vec<f64>,
    use_chars: Vec<u32>,
    use_counts: Vec<f64>,
    use_syllables: Vec<u16>,
}

/// The counts `Lexicon._judge_characters` starts from: how common the
/// characters read as each syllable are, and how words read each character.
fn encode_characters(lexicon: &LexiconData, numbering: &Numbering) -> CharacterSections {
    let mut commonest = vec![NEVER_ALONE; numbering.syllables_ascending.len()];
    // A handful of readings at most, in the order first seen.
    let mut uses: HashMap<char, Vec<(u16, f64)>> = HashMap::new();
    for (word, readings) in lexicon.readings.iter() {
        let count = count_of(lexicon, word);
        if word.chars().count() == 1 {
            for syllable in readings.iter().flatten() {
                let slot = &mut commonest[usize::from(numbering.syllables[syllable.as_str()])];
                *slot = slot.max(count).max(0.0);
            }
            continue;
        }
        if count <= 0.0 {
            continue;
        }
        for reading in readings {
            for (character, syllable) in word.chars().zip(reading) {
                let syllable = numbering.syllables[syllable.as_str()];
                let seen = uses.entry(character).or_default();
                match seen.iter_mut().find(|(known, _)| *known == syllable) {
                    Some((_, sum)) => *sum += count,
                    None => seen.push((syllable, count)),
                }
            }
        }
    }

    let mut by_character: Vec<(char, Vec<(u16, f64)>)> = uses.into_iter().collect();
    by_character.sort_unstable_by_key(|&(character, _)| character);
    let mut sections = CharacterSections {
        commonest,
        use_chars: Vec::new(),
        use_counts: Vec::new(),
        use_syllables: Vec::new(),
    };
    for (character, seen) in by_character {
        sections.use_chars.push(character as u32);
        sections.use_chars.push(sections.use_counts.len() as u32);
        for (syllable, count) in seen {
            sections.use_syllables.push(syllable);
            sections.use_counts.push(count);
        }
    }
    // Where the last character's end.
    sections.use_chars.push(0);
    sections.use_chars.push(sections.use_counts.len() as u32);
    sections
}

struct DagSections {
    meta: Vec<u8>,
    keys_ends: Vec<u32>,
    words_ends: Vec<u32>,
    first_words: Vec<u32>,
    keys_text: Vec<u8>,
    words_text: Vec<u8>,
}

/// Pre-bake the base lexicon's `WholeSyllableIndex` (no packs, no learned
/// phrases, no personal counts) with default `lm_char_share` /
/// `lm_reading_share` so `LmJoiner` maps it in O(1) with 0 dirty heap.
fn encode_dag(
    lexicon: &LexiconData,
    numbering: &Numbering,
    characters: &CharacterSections,
) -> Result<DagSections, LexiconError> {
    let default_tuning = Tuning::default();
    let lm_char_share = default_tuning.lm_char_share;
    let lm_reading_share = default_tuning.lm_reading_share;
    let use_char_count = characters.use_chars.len() / 2 - 1;

    let reading_in_use = |character: char, syllable_num: u16| -> bool {
        let (mut low, mut high) = (0, use_char_count);
        while low < high {
            let middle = (low + high) / 2;
            if characters.use_chars[2 * middle] < character as u32 {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        if low == use_char_count || characters.use_chars[2 * low] != character as u32 {
            return true;
        }
        let start = characters.use_chars[2 * low + 1] as usize;
        let end = characters.use_chars[2 * low + 3] as usize;
        let in_words: f64 = characters.use_counts[start..end].iter().copied().sum();
        if in_words == 0.0 {
            return true;
        }
        let used = (start..end)
            .find(|&at| characters.use_syllables[at] == syllable_num)
            .map_or(0.0, |at| characters.use_counts[at]);
        used >= lm_reading_share * in_words
    };

    let is_joined_as = |word: &str, character: char, syllable: &str| -> bool {
        let syllable_num = numbering.syllables[syllable];
        let commonest = characters.commonest[usize::from(syllable_num)];
        let threshold = lm_char_share * commonest.max(0.0);
        let joinable = threshold > 0.0
            && count_of(lexicon, word) >= threshold
            && reading_in_use(character, syllable_num);
        if joinable {
            return true;
        }
        STANDALONE_READINGS
            .iter()
            .find(|(ch, _)| *ch == word)
            .is_some_and(|(_, syllables)| syllables.contains(&syllable))
    };

    let mut words: Vec<(f64, &str, &[Vec<String>])> = Vec::new();
    for (word, readings) in lexicon.readings.iter() {
        if word.chars().nth(MAX_PIECE).is_some() || !is_traditional(word) {
            continue;
        }
        let count = count_of(lexicon, word);
        let is_single = word.chars().nth(1).is_none();
        if !is_single && count <= 0.0 {
            continue;
        }
        words.push((count, word, readings));
    }
    words.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut spellings_text = String::new();
    let mut spellings_ends: Vec<u32> = Vec::new();
    let mut spelled_words: Vec<u32> = Vec::new();
    for (rank, &(_, word, readings)) in (0u32..).zip(&words) {
        let mut chars = word.chars();
        let single_char = chars.next().filter(|_| chars.next().is_none());
        for reading in readings {
            if let Some(ch) = single_char {
                if !is_joined_as(word, ch, &reading[0]) {
                    continue;
                }
            }
            let joined: String = reading.iter().map(String::as_str).collect();
            spellings_text.push_str(&toneless(&joined));
            spellings_ends.push(file_number(spellings_text.len(), "the DAG spellings")?);
            spelled_words.push(rank);
        }
    }

    let spelling_at = |place: usize| -> &str {
        let start = place
            .checked_sub(1)
            .map_or(0, |last| spellings_ends[last] as usize);
        &spellings_text[start..spellings_ends[place] as usize]
    };
    let mut order: Vec<u32> = (0..spelled_words.len() as u32).collect();
    order.sort_unstable_by_key(|&place| (spelling_at(place as usize), place));

    let mut keys_text = Vec::new();
    let mut keys_ends = Vec::new();
    let mut words_text = Vec::new();
    let mut words_ends = Vec::new();
    let mut first_words = Vec::new();
    let mut longest: u32 = 0;

    let mut last: Option<(&str, u32)> = None;
    for place in order {
        let key = spelling_at(place as usize);
        let word_rank = spelled_words[place as usize];
        if last == Some((key, word_rank)) {
            continue;
        }
        if last.is_none_or(|(last_key, _)| last_key != key) {
            longest = longest.max(key.chars().count() as u32);
            keys_text.extend_from_slice(key.as_bytes());
            keys_ends.push(file_number(keys_text.len(), "the DAG keys")?);
            first_words.push(file_number(words_ends.len(), "the DAG words")?);
        }
        let word_str = words[word_rank as usize].1;
        words_text.extend_from_slice(word_str.as_bytes());
        words_ends.push(file_number(words_text.len(), "the DAG words' text")?);
        last = Some((key, word_rank));
    }
    first_words.push(file_number(words_ends.len(), "the DAG words")?);

    let mut meta = Vec::with_capacity(DAG_META_BYTES);
    meta.extend(lm_char_share.to_le_bytes());
    meta.extend(lm_reading_share.to_le_bytes());
    meta.extend(longest.to_le_bytes());
    meta.extend((MAX_PIECE as u32).to_le_bytes());

    Ok(DagSections {
        meta,
        keys_ends,
        words_ends,
        first_words,
        keys_text,
        words_text,
    })
}

/// The correctly rounded sum (Python's `math.fsum`), so that it does not
/// depend on the order: Shewchuk's exact partial sums, rounded once at the end.
/// Python's engine uses `sum`, whose last bit may differ on other data; if the
/// parity test then finds scores one bit apart, this is why.
pub fn exact_sum(numbers: impl IntoIterator<Item = f64>) -> f64 {
    // Non-overlapping, ascending in magnitude; together exactly the sum so far.
    let mut partials: Vec<f64> = Vec::new();
    for mut x in numbers {
        let mut kept = 0;
        for index in 0..partials.len() {
            let mut y = partials[index];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let high = x + y;
            let low = y - (high - x);
            if low != 0.0 {
                partials[kept] = low;
                kept += 1;
            }
            x = high;
        }
        partials.truncate(kept);
        partials.push(x);
    }

    let Some(mut high) = partials.pop() else {
        return 0.0;
    };
    let mut low = 0.0;
    while let Some(y) = partials.pop() {
        let x = high;
        high = x + y;
        low = y - (high - x);
        if low != 0.0 {
            break;
        }
    }
    // Exactly halfway: the partials left decide which way to round.
    if let Some(&next) = partials.last() {
        if (low < 0.0 && next < 0.0) || (low > 0.0 && next > 0.0) {
            let twice = low * 2.0;
            let rounded = high + twice;
            if twice == rounded - high {
                high = rounded;
            }
        }
    }
    high
}
