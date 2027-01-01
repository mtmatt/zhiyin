//! Character n-gram of Taiwanese writing (PTT) and the lattices of characters
//! that typed Zhuyin reads as: `zhiyin/char_ngram.py`, score for score.
//!
//! The table is a `ZYNG0001` file (little-endian, written by
//! `tools/export_core_data.py --ngram`), read in place through `mmap`:
//!
//! ```text
//! [0..64) header
//!    0  magic         b"ZYNG0001" (the format's version is its last four digits)
//!    8  order         u32, characters per n-gram (3)
//!   12  flags         u32, 0
//!   16  n_chars       u32
//!   20  n_histories   u32
//!   24  n_nexts       u32
//!   28  reserved      u32, 0
//!   32  backoff       f64, stupid backoff's factor per history character dropped
//!   40  unseen_count  f64, the count given a character the table has never seen
//!   48  total_chars   u64, the sum of char_counts
//!   56  total_size    u64, the file's size in bytes
//!
//! then, in this order, each starting at the next multiple of 64 bytes:
//!   chars        u32[n_chars]          single characters, ascending
//!   char_counts  u32[n_chars]          their counts
//!   histories    i64[n_histories]      keys (`history_key`), ascending
//!   starts       u32[n_histories + 1]  history i's row is starts[i]..starts[i + 1]
//!   nexts        u32[n_nexts]          characters seen after it, ascending in a row
//!   next_counts  u32[n_nexts]          their counts
//! ```
//!
//! Scores are bit-identical to Python's, which takes the same operations in the
//! same order: where a sum's grouping looks arbitrary below, it is Python's.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::ffi::c_void;
use std::fmt;
use std::fs::File;
use std::io;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
use std::path::Path;
use std::ptr;
use std::slice;
use std::sync::Arc;

#[cfg(windows)]
use crate::win32;
use crate::zhuyin::is_tone;

/// Characters per n-gram: the table holds strings up to this long.
pub const ORDER: usize = 3;
/// Characters of history that a next character's score sees.
pub const HISTORY_CHARS: usize = ORDER - 1;
/// Stupid backoff's factor for each character of history dropped.
pub const BACKOFF: f64 = 0.4;
/// Count given a character the table has never seen.
pub const UNSEEN_COUNT: f64 = 0.5;

pub const ZYNG_MAGIC: [u8; 8] = *b"ZYNG0001";
pub const ZYNG_HEADER_SIZE: usize = 64;
const SECTION_ALIGN: usize = 64;
/// Bits per character of a history's key: enough for any Unicode character.
const CHAR_BITS: u32 = 21;

/// Typed prefixes whose beams `SyllableLattice` remembers.
const LATTICE_MEMO_LIMIT: usize = 1024;
/// `PrefixLattice`'s: its beams are wider.
const PREFIX_MEMO_LIMIT: usize = 500;
/// Either's where memory is short.
const LOW_MEMORY_MEMO_LIMIT: usize = 256;

// The tables are used as they lie in the file, and u32 counts of up to 8-byte
// items cannot overflow a 64-bit offset (`Layout::new`).
const _: () = assert!(cfg!(target_endian = "little") && usize::BITS >= 64);

#[derive(Debug)]
pub enum NgramError {
    Io(io::Error),
    /// The file or the arrays are not a valid table; says what is wrong.
    Invalid(&'static str),
}

impl fmt::Display for NgramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NgramError::Io(e) => write!(f, "n-gram table I/O error: {e}"),
            NgramError::Invalid(what) => write!(f, "invalid ZYNG0001 table: {what}"),
        }
    }
}

impl std::error::Error for NgramError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            NgramError::Io(e) => Some(e),
            NgramError::Invalid(_) => None,
        }
    }
}

impl From<io::Error> for NgramError {
    fn from(e: io::Error) -> Self {
        NgramError::Io(e)
    }
}

fn ensure(valid: bool, otherwise: &'static str) -> Result<(), NgramError> {
    if valid {
        Ok(())
    } else {
        Err(NgramError::Invalid(otherwise))
    }
}

// ============================================================================
// The file format
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct Header {
    n_chars: u32,
    n_histories: u32,
    n_nexts: u32,
    backoff: f64,
    unseen_count: f64,
    total_chars: u64,
    total_size: u64,
}

impl Header {
    fn parse(bytes: &[u8]) -> Result<Self, NgramError> {
        ensure(bytes.len() >= ZYNG_HEADER_SIZE, "smaller than its header")?;
        let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        ensure(bytes[..8] == ZYNG_MAGIC, "bad magic")?;
        ensure(u32_at(8) as usize == ORDER, "unsupported order")?;
        ensure(u32_at(12) == 0, "unsupported flags")?;
        ensure(u32_at(28) == 0, "reserved field is not 0")?;
        let header = Self {
            n_chars: u32_at(16),
            n_histories: u32_at(20),
            n_nexts: u32_at(24),
            backoff: f64::from_bits(u64_at(32)),
            unseen_count: f64::from_bits(u64_at(40)),
            total_chars: u64_at(48),
            total_size: u64_at(56),
        };
        ensure(
            header.backoff > 0.0 && header.backoff <= 1.0,
            "backoff out of range",
        )?;
        ensure(
            header.unseen_count > 0.0 && header.unseen_count.is_finite(),
            "unseen_count out of range",
        )?;
        ensure(header.total_chars > 0, "no characters counted")?;
        Ok(header)
    }

    fn encode(&self) -> [u8; ZYNG_HEADER_SIZE] {
        let mut out = [0u8; ZYNG_HEADER_SIZE];
        let mut put = |at: usize, bytes: &[u8]| out[at..at + bytes.len()].copy_from_slice(bytes);
        put(0, &ZYNG_MAGIC);
        put(8, &(ORDER as u32).to_le_bytes());
        put(16, &self.n_chars.to_le_bytes());
        put(20, &self.n_histories.to_le_bytes());
        put(24, &self.n_nexts.to_le_bytes());
        put(32, &self.backoff.to_le_bytes());
        put(40, &self.unseen_count.to_le_bytes());
        put(48, &self.total_chars.to_le_bytes());
        put(56, &self.total_size.to_le_bytes());
        out
    }
}

/// An array in the file.
#[derive(Debug, Clone, Copy)]
struct Section {
    offset: usize,
    len: usize, // items
}

/// Where the arrays are, which their lengths alone decide.
#[derive(Debug, Clone, Copy)]
struct Layout {
    chars: Section,
    char_counts: Section,
    histories: Section,
    starts: Section,
    nexts: Section,
    next_counts: Section,
    total_size: usize,
}

impl Layout {
    fn new(n_chars: u32, n_histories: u32, n_nexts: u32) -> Self {
        let mut end = ZYNG_HEADER_SIZE;
        let mut section = |len: usize, item_size: usize| {
            let offset = end.next_multiple_of(SECTION_ALIGN);
            end = offset + len * item_size;
            Section { offset, len }
        };
        let (n_chars, n_histories, n_nexts) =
            (n_chars as usize, n_histories as usize, n_nexts as usize);
        let chars = section(n_chars, 4);
        let char_counts = section(n_chars, 4);
        let histories = section(n_histories, 8);
        let starts = section(n_histories + 1, 4);
        let nexts = section(n_nexts, 4);
        let next_counts = section(n_nexts, 4);
        Self {
            chars,
            char_counts,
            histories,
            starts,
            nexts,
            next_counts,
            total_size: end,
        }
    }
}

/// A read-only mapping of a whole file.
struct Mmap {
    ptr: *mut c_void,
    len: usize,
}

// SAFETY: the mapping is only ever read, and unmapped once, by Drop.
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    #[cfg(unix)]
    fn open(path: &Path) -> Result<Self, NgramError> {
        let file = File::open(path)?;
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| NgramError::Invalid("file too large for address space"))?;
        // mmap refuses a length of 0.
        ensure(len >= ZYNG_HEADER_SIZE, "smaller than its header")?;
        // SAFETY: a new mapping of an open file; the result is checked.
        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error().into());
        }
        Ok(Self {
            ptr: ptr.cast(),
            len,
        })
    }

    #[cfg(windows)]
    fn open(path: &Path) -> Result<Self, NgramError> {
        let file = File::open(path)?;
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| NgramError::Invalid("file too large for address space"))?;
        ensure(len >= ZYNG_HEADER_SIZE, "smaller than its header")?;
        // SAFETY: valid open file handle; handles and view are checked and closed/unmapped cleanly.
        unsafe {
            let mapping = win32::CreateFileMappingW(
                file.as_raw_handle(),
                ptr::null(),
                win32::PAGE_READONLY,
                0,
                0,
                ptr::null(),
            );
            if mapping.is_null() {
                return Err(io::Error::last_os_error().into());
            }
            let ptr = win32::MapViewOfFile(mapping, win32::FILE_MAP_READ, 0, 0, len);
            win32::CloseHandle(mapping);
            if ptr.is_null() {
                return Err(io::Error::last_os_error().into());
            }
            Ok(Self { ptr, len })
        }
    }

    fn advise_random(&self) {
        #[cfg(unix)]
        // SAFETY: the range is this mapping. A failure costs memory or speed,
        // not correctness, so it is ignored.
        unsafe {
            libc::madvise(self.ptr.cast(), self.len, libc::MADV_RANDOM);
        }
    }

    fn advise_dontneed(&self) {
        #[cfg(unix)]
        // SAFETY: the range is this mapping. MADV_DONTNEED on a read-only
        // file mapping allows pages to be faulted back from disk as needed.
        unsafe {
            libc::madvise(self.ptr.cast(), self.len, libc::MADV_DONTNEED);
        }
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        #[cfg(unix)]
        // SAFETY: mapped by `open`, and nothing borrows it any more.
        unsafe {
            libc::munmap(self.ptr.cast(), self.len);
        }
        #[cfg(windows)]
        // SAFETY: mapped by `open`, and nothing borrows it any more.
        unsafe {
            win32::UnmapViewOfFile(self.ptr as *const c_void);
        }
    }
}

/// The bytes of a `ZYNG0001` file, aligned to 8 bytes or more.
enum Image {
    Mapped(Mmap),
    /// Built in memory (`CharNgramTable::from_parts`), in words for their alignment.
    Owned {
        words: Vec<u64>,
        len: usize,
    },
}

impl Image {
    fn owned(bytes: &[u8]) -> Self {
        let words = bytes
            .chunks(8)
            .map(|chunk| {
                let mut word = [0u8; 8];
                word[..chunk.len()].copy_from_slice(chunk);
                u64::from_ne_bytes(word)
            })
            .collect();
        Image::Owned {
            words,
            len: bytes.len(),
        }
    }

    fn bytes(&self) -> &[u8] {
        let (ptr, len) = match self {
            Image::Mapped(map) => (map.ptr as *const u8, map.len),
            Image::Owned { words, len } => (words.as_ptr() as *const u8, *len),
        };
        // SAFETY: both hold `len` readable bytes for as long as `self` lives.
        // A mapped file must not be changed in place; the exporter replaces it
        // whole, which leaves this mapping on the old one.
        unsafe { slice::from_raw_parts(ptr, len) }
    }
}

// ============================================================================
// The table and its scores
// ============================================================================

/// What a table is made of: `char_ngram.pack`'s arrays (see the module's
/// description; `chars`, and `nexts` within a row, in any order) and the two
/// constants of its scores.
#[derive(Debug, Clone, Copy)]
pub struct CharNgramParts<'a> {
    pub chars: &'a [u32],
    pub char_counts: &'a [u32],
    pub histories: &'a [i64],
    pub starts: &'a [u32],
    pub nexts: &'a [u32],
    pub next_counts: &'a [u32],
    pub backoff: f64,
    pub unseen_count: f64,
}

impl CharNgramParts<'_> {
    /// These arrays as the bytes of a `ZYNG0001` file. Checks only what it
    /// needs to write them; `CharNgramTable::from_image` checks the rest.
    fn encode(&self) -> Result<Vec<u8>, NgramError> {
        ensure(
            self.chars.len() == self.char_counts.len(),
            "chars and char_counts differ in length",
        )?;
        ensure(
            self.nexts.len() == self.next_counts.len(),
            "nexts and next_counts differ in length",
        )?;
        ensure(
            self.starts.len() == self.histories.len() + 1,
            "starts is not one longer than histories",
        )?;
        let length =
            |n: usize| u32::try_from(n).map_err(|_| NgramError::Invalid("too many entries"));
        let (n_chars, n_histories, n_nexts) = (
            length(self.chars.len())?,
            length(self.histories.len())?,
            length(self.nexts.len())?,
        );

        let mut chars: Vec<(u32, u32)> = zip_pairs(self.chars, self.char_counts);
        chars.sort_unstable();
        let mut nexts: Vec<(u32, u32)> = zip_pairs(self.nexts, self.next_counts);
        for row in self.starts.windows(2) {
            nexts
                .get_mut(row[0] as usize..row[1] as usize)
                .ok_or(NgramError::Invalid("starts out of order or range"))?
                .sort_unstable();
        }

        let layout = Layout::new(n_chars, n_histories, n_nexts);
        let header = Header {
            n_chars,
            n_histories,
            n_nexts,
            backoff: self.backoff,
            unseen_count: self.unseen_count,
            total_chars: self.char_counts.iter().map(|&count| u64::from(count)).sum(),
            total_size: layout.total_size as u64,
        };
        let mut out = vec![0u8; layout.total_size];
        out[..ZYNG_HEADER_SIZE].copy_from_slice(&header.encode());
        write_section(
            &mut out,
            layout.chars,
            chars.iter().map(|&(code, _)| code.to_le_bytes()),
        );
        write_section(
            &mut out,
            layout.char_counts,
            chars.iter().map(|&(_, count)| count.to_le_bytes()),
        );
        write_section(
            &mut out,
            layout.histories,
            self.histories.iter().map(|key| key.to_le_bytes()),
        );
        write_section(
            &mut out,
            layout.starts,
            self.starts.iter().map(|start| start.to_le_bytes()),
        );
        write_section(
            &mut out,
            layout.nexts,
            nexts.iter().map(|&(code, _)| code.to_le_bytes()),
        );
        write_section(
            &mut out,
            layout.next_counts,
            nexts.iter().map(|&(_, count)| count.to_le_bytes()),
        );
        Ok(out)
    }
}

fn zip_pairs(codes: &[u32], counts: &[u32]) -> Vec<(u32, u32)> {
    codes.iter().copied().zip(counts.iter().copied()).collect()
}

fn write_section<const SIZE: usize>(
    out: &mut [u8],
    section: Section,
    items: impl Iterator<Item = [u8; SIZE]>,
) {
    let (slots, _) = out[section.offset..].as_chunks_mut::<SIZE>();
    for (slot, item) in slots.iter_mut().zip(items) {
        *slot = item;
    }
}

/// The key of a history of 1 or 2 characters, oldest first.
fn history_key(history: &[u32]) -> i64 {
    history
        .iter()
        .fold(0, |key, &code| (key << CHAR_BITS) | i64::from(code))
}

fn strictly_ascending<T: PartialOrd>(items: &[T]) -> bool {
    items.windows(2).all(|pair| pair[0] < pair[1])
}

/// The characters seen after one history, with their counts.
#[derive(Clone, Copy, Default)]
struct Row<'a> {
    nexts: &'a [u32],
    counts: &'a [u32],
}

impl Row<'_> {
    fn count(&self, code: u32) -> Option<u32> {
        self.nexts.binary_search(&code).ok().map(|i| self.counts[i])
    }
}

/// `CharNgram` of `zhiyin/char_ngram.py`: stupid-backoff scores (Brants et
/// al., 2007) from a table of character string counts. A character's relative
/// frequency after the longest history the table has seen it after, times
/// the backoff for each history character dropped. Not normalized, but used
/// as a log-probability.
///
/// A mapped table keeps nothing of the file on the heap.
pub struct CharNgramTable {
    image: Image,
    layout: Layout,
    unseen_count: f64,
    total_chars: f64,
    log_backoff: f64,
    unseen_logp: f64,
}

impl CharNgramTable {
    /// Map a `ZYNG0001` file. It is an error if truncated, or if its arrays
    /// are not in the order and range that the lookups assume. That is no
    /// checksum: a wrong value that keeps to both goes unnoticed.
    ///
    /// The file must not be changed or cut short while mapped (reading past
    /// its new end kills the process); replace it with a new one instead, as
    /// the exporter does.
    pub fn from_mmap_file<P: AsRef<Path>>(path: P) -> Result<Self, NgramError> {
        let table = Self::from_image(Image::Mapped(Mmap::open(path.as_ref())?))?;
        // Only now: the check reads the file from end to end.
        if let Image::Mapped(map) = &table.image {
            map.advise_random();
        }
        table.trim();
        Ok(table)
    }

    /// A table in memory, for tests and the C interface.
    pub fn from_parts(parts: &CharNgramParts) -> Result<Self, NgramError> {
        Self::from_image(Image::owned(&parts.encode()?))
    }

    fn from_image(image: Image) -> Result<Self, NgramError> {
        let header = Header::parse(image.bytes())?;
        let layout = Layout::new(header.n_chars, header.n_histories, header.n_nexts);
        ensure(
            layout.total_size as u64 == header.total_size
                && layout.total_size == image.bytes().len(),
            "size does not match its header (truncated?)",
        )?;
        let total_chars = header.total_chars as f64;
        let table = Self {
            image,
            layout,
            unseen_count: header.unseen_count,
            total_chars,
            log_backoff: header.backoff.ln(),
            unseen_logp: (header.unseen_count / total_chars).ln(),
        };
        table.check_arrays(header.total_chars)?;
        Ok(table)
    }

    /// That the arrays are what the lookups assume.
    fn check_arrays(&self, total_chars: u64) -> Result<(), NgramError> {
        ensure(
            strictly_ascending(self.chars()),
            "chars not in ascending order",
        )?;
        ensure(
            self.chars()
                .iter()
                .all(|&code| char::from_u32(code).is_some()),
            "chars contains invalid Unicode scalar value",
        )?;
        let counted: u64 = self
            .char_counts()
            .iter()
            .map(|&count| u64::from(count))
            .sum();
        ensure(
            counted == total_chars,
            "char_counts do not add up to total_chars",
        )?;
        ensure(
            strictly_ascending(self.histories()),
            "histories not in ascending order",
        )?;
        let (starts, nexts) = (self.starts(), self.nexts());
        ensure(starts[0] == 0, "starts does not begin at 0")?;
        ensure(
            starts[starts.len() - 1] as usize == nexts.len(),
            "starts does not end at n_nexts",
        )?;
        ensure(
            nexts.iter().all(|&code| char::from_u32(code).is_some()),
            "nexts contains invalid Unicode scalar value",
        )?;
        for bounds in starts.windows(2) {
            let row = nexts
                .get(bounds[0] as usize..bounds[1] as usize)
                .ok_or(NgramError::Invalid("starts out of order or range"))?;
            ensure(
                strictly_ascending(row),
                "nexts not in ascending order within a row",
            )?;
        }
        Ok(())
    }

    /// Tell the system that the mapped pages are not needed for now (memory
    /// pressure, idling). It is only advice: macOS keeps them resident until
    /// it wants the memory. Either way they are clean file pages, which do not
    /// count towards the process's footprint. Nothing to do for a table built
    /// in memory.
    pub fn trim(&self) {
        if let Image::Mapped(map) = &self.image {
            map.advise_dontneed();
        }
    }

    /// `section` as items of T: u32 or i64, whichever `Layout` gave it.
    fn array<T: Copy>(&self, section: Section) -> &[T] {
        let bytes = &self.image.bytes()[section.offset..][..section.len * size_of::<T>()];
        // SAFETY: `bytes` has just been bounds-checked; the image is aligned to
        // 8 bytes and `section.offset` to 64; any bits are a valid u32 or i64.
        unsafe { slice::from_raw_parts(bytes.as_ptr().cast(), section.len) }
    }

    fn chars(&self) -> &[u32] {
        self.array(self.layout.chars)
    }
    fn char_counts(&self) -> &[u32] {
        self.array(self.layout.char_counts)
    }
    fn histories(&self) -> &[i64] {
        self.array(self.layout.histories)
    }
    fn starts(&self) -> &[u32] {
        self.array(self.layout.starts)
    }
    fn nexts(&self) -> &[u32] {
        self.array(self.layout.nexts)
    }
    fn next_counts(&self) -> &[u32] {
        self.array(self.layout.next_counts)
    }

    fn char_count(&self, code: u32) -> Option<u32> {
        self.chars()
            .binary_search(&code)
            .ok()
            .map(|i| self.char_counts()[i])
    }

    /// The characters seen right after `history` (1 or 2 characters).
    fn row(&self, history: &[u32]) -> Row<'_> {
        let Ok(i) = self.histories().binary_search(&history_key(history)) else {
            return Row::default();
        };
        let range = self.starts()[i] as usize..self.starts()[i + 1] as usize;
        Row {
            nexts: &self.nexts()[range.clone()],
            counts: &self.next_counts()[range],
        }
    }

    fn count_codes(&self, codes: &[u32]) -> Option<u32> {
        match codes {
            [] => None,
            [code] => self.char_count(*code),
            [history @ .., last] if history.len() <= HISTORY_CHARS => {
                self.row(history).count(*last)
            }
            _ => None,
        }
    }

    /// How often the table has `text`; None if it does not.
    pub fn count(&self, text: &str) -> Option<u32> {
        let codes: Vec<u32> = text.chars().map(u32::from).collect();
        self.count_codes(&codes)
    }

    /// Scores characters right after the text `history`: for scoring many
    /// after one history, whose own counts it looks up once.
    pub fn scorer(&self, history: &str) -> Scorer<'_> {
        Scorer::new(self, &History::end_of("", history))
    }

    /// Log score of `ch` right after the text `history`.
    pub fn char_logp(&self, history: &str, ch: char) -> f64 {
        self.scorer(history).logp(ch)
    }

    /// Log score of `text` right after the text `left`.
    pub fn logp(&self, text: &str, left: &str) -> f64 {
        let mut history = History::end_of("", left);
        let mut score = 0.0;
        for ch in text.chars() {
            score += Scorer::new(self, &history).logp(ch);
            history.push(u32::from(ch));
        }
        score
    }
}

/// The last characters of a text, as many as a score sees, oldest first.
#[derive(Clone, Copy, Default)]
struct History {
    codes: [u32; HISTORY_CHARS],
    len: usize,
}

impl History {
    /// The end of `left` followed by `text`.
    fn end_of(left: &str, text: &str) -> Self {
        let mut backwards = text.chars().rev().chain(left.chars().rev());
        let last = backwards.next();
        let second_last = backwards.next();
        let mut history = Self::default();
        for ch in second_last.into_iter().chain(last) {
            history.push(u32::from(ch));
        }
        history
    }

    fn push(&mut self, code: u32) {
        if self.len == HISTORY_CHARS {
            self.codes.rotate_left(1);
            self.codes[HISTORY_CHARS - 1] = code;
        } else {
            self.codes[self.len] = code;
            self.len += 1;
        }
    }

    fn codes(&self) -> &[u32] {
        &self.codes[..self.len]
    }
}

/// One history that a score may be taken from: the whole one or an end of it.
#[derive(Clone, Copy, Default)]
struct BackoffLevel<'a> {
    after: Row<'a>,
    history_count: Option<u32>,
    /// The log backoff for the characters of the whole history it lacks.
    penalty: f64,
}

/// A character's log score, in the two parts that callers add up in
/// different orders.
struct ScoreParts {
    penalty: f64,
    frequency: f64,
}

/// See `CharNgramTable::scorer`.
pub struct Scorer<'a> {
    table: &'a CharNgramTable,
    levels: [BackoffLevel<'a>; HISTORY_CHARS],
    n_levels: usize,
    /// The log backoff for dropping the whole history.
    unigram_penalty: f64,
}

impl<'a> Scorer<'a> {
    fn new(table: &'a CharNgramTable, history: &History) -> Self {
        let mut levels = [BackoffLevel::default(); HISTORY_CHARS];
        let mut penalty = 0.0;
        for (dropped, level) in levels[..history.len].iter_mut().enumerate() {
            let kept = &history.codes()[dropped..];
            *level = BackoffLevel {
                after: table.row(kept),
                history_count: table.count_codes(kept),
                penalty,
            };
            penalty += table.log_backoff;
        }
        Self {
            table,
            levels,
            n_levels: history.len,
            unigram_penalty: penalty,
        }
    }

    fn parts(&self, code: u32) -> ScoreParts {
        for level in &self.levels[..self.n_levels] {
            if let Some(count) = level.after.count(code).filter(|&count| count > 0) {
                let history_count = level
                    .history_count
                    .filter(|&count| count > 0)
                    .unwrap_or(count);
                let frequency = (f64::from(count) / f64::from(history_count)).ln();
                return ScoreParts {
                    penalty: level.penalty,
                    frequency,
                };
            }
        }
        let frequency = match self.table.char_count(code) {
            Some(count) => {
                ((f64::from(count) + self.table.unseen_count) / self.table.total_chars).ln()
            }
            None => self.table.unseen_logp,
        };
        ScoreParts {
            penalty: self.unigram_penalty,
            frequency,
        }
    }

    fn code_logp(&self, code: u32) -> f64 {
        let parts = self.parts(code);
        parts.penalty + parts.frequency
    }

    /// Log score of `ch` right after the history.
    pub fn logp(&self, ch: char) -> f64 {
        self.code_logp(u32::from(ch))
    }
}

// ============================================================================
// The best extensions of texts by a character
// ============================================================================

/// A text (by the number its caller gave it) followed by a character. Equal
/// texts have equal numbers, so equal extensions are the same text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Extension {
    pub text_id: u32,
    pub code: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoredExtension {
    pub extension: Extension,
    pub score: f64,
}

/// A character that typed symbols may stand for, with the log-probability of
/// its being typed so.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Typing {
    code: u32,
    logp: f64,
}

/// A text and what may follow it.
struct Work<'a> {
    /// The score plus the first of `typings`' log-probabilities.
    bound: f64,
    score: f64,
    text_id: u32,
    /// The last characters of the left context followed by the text.
    history: History,
    /// Likeliest first.
    typings: &'a [Typing],
}

/// A score with the total order that a heap needs.
#[derive(Clone, Copy)]
struct HeapScore(f64);

impl Ord for HeapScore {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}
impl PartialOrd for HeapScore {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for HeapScore {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for HeapScore {}

/// The best score of each extension offered, less those that cannot be among
/// the `keep` best.
struct Extensions {
    keep: usize,
    scores: HashMap<Extension, f64>,
    /// The first scores of up to `keep` extensions, the best so far.
    firsts: BinaryHeap<Reverse<HeapScore>>,
    /// The least of `firsts` once there are `keep`. An extension's score can
    /// only rise after its first, so this never passes the keep-th best score
    /// at the end: a lower one is not kept.
    floor: f64,
}

impl Extensions {
    fn new(keep: usize) -> Self {
        Self {
            keep,
            scores: HashMap::new(),
            firsts: BinaryHeap::new(),
            floor: f64::NEG_INFINITY,
        }
    }

    fn offer(&mut self, extension: Extension, score: f64) {
        if score < self.floor {
            return;
        }
        if let Some(best) = self.scores.get_mut(&extension) {
            if score > *best {
                *best = score;
            }
            return;
        }
        self.scores.insert(extension, score);
        self.raise_floor(score);
    }

    /// Count in the first score of an extension.
    fn raise_floor(&mut self, first: f64) {
        self.firsts.push(Reverse(HeapScore(first)));
        if self.firsts.len() > self.keep {
            self.firsts.pop();
        }
        if self.firsts.len() == self.keep {
            if let Some(Reverse(HeapScore(least))) = self.firsts.peek() {
                self.floor = *least;
            }
        }
    }

    /// The `keep` best, best first; those with equal scores by
    /// `compare_texts`, the greater text first.
    fn into_best(
        self,
        compare_texts: impl Fn(Extension, Extension) -> Ordering,
    ) -> Vec<ScoredExtension> {
        let best_first = |a: &ScoredExtension, b: &ScoredExtension| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| compare_texts(b.extension, a.extension))
        };
        let mut found: Vec<ScoredExtension> = self
            .scores
            .into_iter()
            .map(|(extension, score)| ScoredExtension { extension, score })
            .collect();
        if found.len() > self.keep {
            found.select_nth_unstable_by(self.keep, best_first);
            found.truncate(self.keep);
        }
        found.sort_unstable_by(best_first);
        found
    }
}

/// `Lattice._best_extended`: the best extensions of `work`'s texts, as scoring
/// every one would find them, with less work. A bound holds for all of a
/// text's extensions (no n-gram log score is above 0); texts go from the
/// highest bound down, and each one's characters from the likeliest typing
/// down, both stopping below the floor.
fn best_extended(ngram: &CharNgramTable, mut work: Vec<Work>, keep: usize) -> Extensions {
    let mut found = Extensions::new(keep);
    if keep == 0 {
        return found;
    }
    work.sort_by(|a, b| b.bound.total_cmp(&a.bound));
    for item in &work {
        if item.bound < found.floor {
            break;
        }
        let scorer = Scorer::new(ngram, &item.history);
        for typing in item.typings {
            let typed = item.score + typing.logp;
            if typed < found.floor {
                break;
            }
            let ScoreParts { penalty, frequency } = scorer.parts(typing.code);
            let extension = Extension {
                text_id: item.text_id,
                code: typing.code,
            };
            found.offer(extension, typed + penalty + frequency);
        }
    }
    found
}

/// `zy_ngram_best_extended`'s work, as parallel arrays: an item per text, and
/// the characters that may follow it as a group, which texts can share.
#[derive(Clone, Copy)]
pub struct FlatWork<'a> {
    pub bounds: &'a [f64],
    pub scores: &'a [f64],
    pub text_ids: &'a [u32],
    /// How many characters of history each text has: the first of h0s and h1s.
    pub history_lens: &'a [u8],
    pub h0s: &'a [u32],
    pub h1s: &'a [u32],
    pub group_ids: &'a [i32],
    /// Group g is group_starts[g]..group_starts[g + 1] of the next two.
    pub group_starts: &'a [u32],
    pub flat_chars: &'a [u32],
    pub flat_costs: &'a [f64],
}

impl CharNgramTable {
    /// The `keep` best extensions of `work`, best first. Of equal scores, the
    /// one with the greater text id goes first, then the greater character:
    /// the texts themselves are not known here. None if the arrays of texts
    /// differ in length, or a group or a history length is out of range.
    pub fn best_extended_flat(&self, work: &FlatWork, keep: usize) -> Option<Vec<ScoredExtension>> {
        let typings: Vec<Typing> = work
            .flat_chars
            .iter()
            .zip(work.flat_costs)
            .map(|(&code, &logp)| Typing { code, logp })
            .collect();
        let n_texts = work.bounds.len();
        let lengths = [
            work.scores.len(),
            work.text_ids.len(),
            work.history_lens.len(),
            work.h0s.len(),
            work.h1s.len(),
            work.group_ids.len(),
        ];
        if lengths.iter().any(|&len| len != n_texts) {
            return None;
        }
        let mut items = Vec::with_capacity(n_texts);
        for i in 0..n_texts {
            let group = usize::try_from(work.group_ids[i]).ok()?;
            let start = *work.group_starts.get(group)? as usize;
            let end = *work.group_starts.get(group + 1)? as usize;
            let history = History {
                codes: [work.h0s[i], work.h1s[i]],
                len: usize::from(work.history_lens[i]),
            };
            if history.len > HISTORY_CHARS {
                return None;
            }
            items.push(Work {
                bound: work.bounds[i],
                score: work.scores[i],
                text_id: work.text_ids[i],
                history,
                typings: typings.get(start..end)?,
            });
        }
        Some(best_extended(self, items, keep).into_best(|a, b| a.cmp(&b)))
    }
}

// ============================================================================
// The lattices
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
pub struct ScoredText {
    pub score: f64,
    pub text: String,
}

/// Zhuyin without its tone marks (ㄧㄡˇ -> ㄧㄡ).
pub fn toneless(zhuyin: &str) -> String {
    zhuyin.chars().filter(|&ch| !is_tone(ch)).collect()
}

/// Numbers for texts, equal for equal texts.
#[derive(Default)]
struct TextIds<'a> {
    ids: HashMap<&'a str, u32>,
    texts: Vec<&'a str>,
}

impl<'a> TextIds<'a> {
    fn id(&mut self, text: &'a str) -> u32 {
        *self.ids.entry(text).or_insert_with(|| {
            self.texts.push(text);
            (self.texts.len() - 1) as u32
        })
    }

    /// The characters of an extension's whole text.
    fn codes(&self, extension: Extension) -> impl Iterator<Item = u32> + 'a {
        let text = self.texts[extension.text_id as usize];
        text.chars().map(u32::from).chain([extension.code])
    }

    /// The best of `found` as texts, equal scores by the whole text: Python
    /// compares (score, text), strings by code point.
    fn best_texts(&self, found: Extensions) -> Vec<ScoredText> {
        found
            .into_best(|a, b| self.codes(a).cmp(self.codes(b)))
            .into_iter()
            .map(|ScoredExtension { extension, score }| ScoredText {
                score,
                text: self.codes(extension).filter_map(char::from_u32).collect(),
            })
            .collect()
    }
}

/// A way to end a typed prefix: its last symbols as one character's, after the
/// best texts over the symbols before them.
struct Cut<'a> {
    piece: &'a str,
    before: &'a [ScoredText],
}

/// What the lattices share: a beam search over the ways to cut toneless Zhuyin
/// into pieces, one per character, for the texts it reads as.
///
/// Each typed position keeps its `beam` best texts, each one of the best texts
/// over an earlier position followed by a character the symbols in between
/// stand for. A position's beam depends only on the symbols before it, so it
/// is remembered by them (up to about `memo_limit` positions) and a keystroke
/// costs one position.
struct Lattice {
    ngram: Arc<CharNgramTable>,
    beam: usize,
    memo_limit: usize,
    left: String,
    /// Typed prefix -> its position's best texts, after `left`.
    beams: HashMap<String, Arc<[ScoredText]>>,
}

impl Lattice {
    fn new(ngram: Arc<CharNgramTable>, beam: usize, memo_limit: usize) -> Self {
        Self {
            ngram,
            beam,
            memo_limit,
            left: String::new(),
            beams: HashMap::new(),
        }
    }

    fn set_left(&mut self, left: &str) {
        self.left = left.to_owned();
        self.beams.clear();
    }

    /// Forget the beams, and give back their memory.
    fn trim(&mut self) {
        self.beams = HashMap::new();
    }

    fn history_after(&self, text: &str) -> History {
        History::end_of(&self.left, text)
    }

    /// The best k texts for `typed`, best first. `extend` gives a position's
    /// beam from its cuts, the shortest piece (of up to `max_piece` symbols)
    /// first.
    fn nbest(
        &mut self,
        typed: &str,
        k: usize,
        max_piece: usize,
        extend: impl Fn(&Lattice, &[Cut]) -> Vec<ScoredText>,
    ) -> Vec<ScoredText> {
        // Where each symbol starts, and the end: position i is before symbol i.
        let offsets: Vec<usize> = typed
            .char_indices()
            .map(|(at, _)| at)
            .chain([typed.len()])
            .collect();
        let nothing_typed = ScoredText {
            score: 0.0,
            text: String::new(),
        };
        let mut beams: Vec<Arc<[ScoredText]>> = vec![Arc::from([nothing_typed])];
        for end in 1..offsets.len() {
            let prefix = &typed[..offsets[end]];
            let beam = match self.beams.get(prefix) {
                Some(beam) => Arc::clone(beam),
                None => {
                    let cuts: Vec<Cut> = (1..=end.min(max_piece))
                        .map(|length| Cut {
                            piece: &typed[offsets[end - length]..offsets[end]],
                            before: &beams[end - length],
                        })
                        .collect();
                    let beam: Arc<[ScoredText]> = extend(self, &cuts).into();
                    if self.beams.len() > self.memo_limit {
                        self.beams.clear();
                    }
                    self.beams.insert(prefix.to_owned(), Arc::clone(&beam));
                    beam
                }
            };
            beams.push(beam);
        }
        beams[beams.len() - 1].iter().take(k).cloned().collect()
    }

    /// The `keep` best of the texts in `follows` each followed by one of the
    /// characters beside it.
    fn best_followed(&self, follows: &[(&ScoredText, &[Typing])], keep: usize) -> Vec<ScoredText> {
        let mut ids = TextIds::default();
        let work = follows
            .iter()
            .filter_map(|&(before, typings)| {
                let likeliest = typings.first()?;
                Some(Work {
                    bound: before.score + likeliest.logp,
                    score: before.score,
                    text_id: ids.id(&before.text),
                    history: self.history_after(&before.text),
                    typings,
                })
            })
            .collect();
        ids.best_texts(best_extended(&self.ngram, work, keep))
    }
}

/// The `k` of `chars` commonest in the table, each once; of equally common
/// ones, the first in `chars` first.
fn commonest(ngram: &CharNgramTable, chars: &[u32], k: usize) -> Vec<u32> {
    let mut seen = HashSet::new();
    let mut found: Vec<u32> = chars
        .iter()
        .copied()
        .filter(|&code| seen.insert(code))
        .collect();
    found.sort_by_cached_key(|&code| Reverse(ngram.char_count(code).unwrap_or(0)));
    found.truncate(k);
    found.shrink_to_fit();
    found
}

/// Characters by how they may be typed, in the order given, repeats included.
#[derive(Default)]
struct CharsByTyping {
    /// By their whole toneless syllable.
    whole: HashMap<String, Vec<u32>>,
    /// By its first symbol, for syllables of two symbols or more.
    first: HashMap<String, Vec<u32>>,
}

impl CharsByTyping {
    fn new<'a>(chars: impl IntoIterator<Item = (char, &'a str)>) -> Self {
        let mut found = Self::default();
        for (ch, syllable) in chars {
            let syllable = toneless(syllable);
            let mut symbols = syllable.chars();
            let Some(first) = symbols.next() else {
                continue; // a tone mark alone: nothing that is typed
            };
            if symbols.next().is_some() {
                found
                    .first
                    .entry(first.to_string())
                    .or_default()
                    .push(u32::from(ch));
            }
            found.whole.entry(syllable).or_default().push(u32::from(ch));
        }
        found
    }
}

fn longest<V>(by_piece: &HashMap<String, V>) -> usize {
    by_piece
        .keys()
        .map(|piece| piece.chars().count())
        .max()
        .unwrap_or(0)
}

#[derive(Debug, Clone, Copy)]
pub struct SyllableLatticeConfig {
    /// Characters that a syllable stands for, the commonest.
    pub per_syllable: usize,
    /// Characters that a last symbol typed alone stands for, the commonest.
    pub per_first: usize,
    /// Texts kept per typed position.
    pub beam: usize,
}

/// Texts that toneless Zhuyin reads as when every character is typed as its
/// whole syllable (ㄧㄡㄨ: 有無, 優物, ...), by the n-gram alone. Or, in
/// `nbest_but_last`, when the last character is typed by its first symbol
/// alone (ㄧㄡㄨ: 有完, ...).
pub struct SyllableLattice {
    lattice: Lattice,
    chars: HashMap<String, Vec<u32>>,
    max_syllable: usize,
    /// First symbol -> characters of longer syllables, at no cost.
    typings_by_first: HashMap<String, Vec<Typing>>,
}

impl SyllableLattice {
    /// `chars`: the characters it may use, each with a syllable it is read as.
    pub fn new<'a>(
        ngram: Arc<CharNgramTable>,
        chars: impl IntoIterator<Item = (char, &'a str)>,
        config: SyllableLatticeConfig,
    ) -> Self {
        let by_typing = CharsByTyping::new(chars);
        let chars: HashMap<String, Vec<u32>> = by_typing
            .whole
            .into_iter()
            .map(|(syllable, found)| (syllable, commonest(&ngram, &found, config.per_syllable)))
            .collect();
        let typings_by_first = by_typing
            .first
            .into_iter()
            .map(|(symbol, found)| {
                let codes = commonest(&ngram, &found, config.per_first);
                (
                    symbol,
                    codes
                        .into_iter()
                        .map(|code| Typing { code, logp: 0.0 })
                        .collect(),
                )
            })
            .collect();
        Self {
            lattice: Lattice::new(ngram, config.beam, LATTICE_MEMO_LIMIT),
            max_syllable: longest(&chars),
            chars,
            typings_by_first,
        }
    }

    /// Remember fewer typed prefixes, if `low_memory`.
    pub fn with_low_memory(mut self, low_memory: bool) -> Self {
        self.lattice.memo_limit = if low_memory {
            LOW_MEMORY_MEMO_LIMIT
        } else {
            LATTICE_MEMO_LIMIT
        };
        self
    }

    /// Read texts as following `left`.
    pub fn set_left(&mut self, left: &str) {
        self.lattice.set_left(left);
    }

    /// Give back the memory of what is remembered for typed keys.
    pub fn trim(&mut self) {
        self.lattice.trim();
    }

    /// The best k texts for the toneless symbols `typed`, best first; none
    /// when no text reads them.
    pub fn nbest(&mut self, typed: &str, k: usize) -> Vec<ScoredText> {
        let chars = &self.chars;
        self.lattice
            .nbest(typed, k, self.max_syllable, |lattice, cuts| {
                Self::extend(lattice, cuts, chars)
            })
    }

    /// The best k texts for `typed` with its last symbol the first of a longer
    /// syllable, and every character before typed whole.
    pub fn nbest_but_last(&mut self, typed: &str, k: usize) -> Vec<ScoredText> {
        let Some((last_at, _)) = typed.char_indices().next_back() else {
            return Vec::new();
        };
        let (whole, last) = typed.split_at(last_at);
        if whole.is_empty() || !self.typings_by_first.contains_key(last) {
            return Vec::new();
        }
        let before = self.nbest(whole, self.lattice.beam);
        let typings = self.typings_by_first[last].as_slice();
        let follows: Vec<_> = before.iter().map(|text| (text, typings)).collect();
        self.lattice.best_followed(&follows, k)
    }

    fn extend(
        lattice: &Lattice,
        cuts: &[Cut],
        chars_by_syllable: &HashMap<String, Vec<u32>>,
    ) -> Vec<ScoredText> {
        let mut ids = TextIds::default();
        let mut found = Extensions::new(lattice.beam);
        for cut in cuts {
            let Some(chars) = chars_by_syllable.get(cut.piece) else {
                continue;
            };
            for before in cut.before {
                let text_id = ids.id(&before.text);
                let scorer = Scorer::new(&lattice.ngram, &lattice.history_after(&before.text));
                for &code in chars {
                    // The character's score first, then the text's: not the
                    // order of `best_extended`, but Python's here.
                    let score = before.score + scorer.code_logp(code);
                    found.offer(Extension { text_id, code }, score);
                }
            }
        }
        ids.best_texts(found)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PrefixLatticeConfig {
    /// Characters a piece stands for as their whole syllable, the commonest.
    pub per_whole: usize,
    /// Characters a piece of one symbol stands for as their syllable's first
    /// symbol, the commonest.
    pub per_first: usize,
    /// Texts kept per typed position.
    pub beam: usize,
    /// Log-probability of typing a character by its first symbol alone.
    pub log_first: f64,
    /// Log-probability of typing a character by its whole syllable, of two
    /// symbols or more.
    pub log_whole: f64,
}

/// Texts that toneless Zhuyin reads as when each character is typed as its
/// whole syllable or its first symbol alone (ㄨㄅㄓㄉ: 我不知道, ...), by the
/// n-gram plus the log-probability of each character's typing: 0 for a
/// syllable of one symbol (ㄦ, ㄗ, ㄚ), which leaves no choice.
pub struct PrefixLattice {
    lattice: Lattice,
    /// Piece -> the characters it stands for, likeliest typing first.
    typings: HashMap<String, Vec<Typing>>,
    max_piece: usize,
}

impl PrefixLattice {
    /// `chars`: the characters it may use, each with a syllable it is read as.
    pub fn new<'a>(
        ngram: Arc<CharNgramTable>,
        chars: impl IntoIterator<Item = (char, &'a str)>,
        config: PrefixLatticeConfig,
    ) -> Self {
        let by_typing = CharsByTyping::new(chars);
        let mut typings: HashMap<String, Vec<Typing>> = HashMap::new();
        for (symbol, found) in &by_typing.first {
            let first = commonest(&ngram, found, config.per_first)
                .into_iter()
                .map(|code| Typing {
                    code,
                    logp: config.log_first,
                });
            typings.insert(symbol.clone(), first.collect());
        }
        for (syllable, found) in &by_typing.whole {
            let logp = if syllable.chars().count() == 1 {
                0.0
            } else {
                config.log_whole
            };
            let piece = typings.entry(syllable.clone()).or_default();
            for code in commonest(&ngram, found, config.per_whole) {
                match piece.iter_mut().find(|typing| typing.code == code) {
                    Some(typing) => typing.logp = typing.logp.max(logp),
                    None => piece.push(Typing { code, logp }),
                }
            }
        }
        for piece in typings.values_mut() {
            piece.sort_by(|a, b| b.logp.total_cmp(&a.logp));
        }
        Self {
            lattice: Lattice::new(ngram, config.beam, PREFIX_MEMO_LIMIT),
            max_piece: longest(&typings),
            typings,
        }
    }

    /// Remember fewer typed prefixes, if `low_memory`.
    pub fn with_low_memory(mut self, low_memory: bool) -> Self {
        self.lattice.memo_limit = if low_memory {
            LOW_MEMORY_MEMO_LIMIT
        } else {
            PREFIX_MEMO_LIMIT
        };
        self
    }

    /// Read texts as following `left`.
    pub fn set_left(&mut self, left: &str) {
        self.lattice.set_left(left);
    }

    /// Give back the memory of what is remembered for typed keys.
    pub fn trim(&mut self) {
        self.lattice.trim();
    }

    /// The best k texts for the toneless symbols `typed`, best first; none
    /// when no text reads them.
    pub fn nbest(&mut self, typed: &str, k: usize) -> Vec<ScoredText> {
        let typings = &self.typings;
        self.lattice
            .nbest(typed, k, self.max_piece, |lattice, cuts| {
                let mut follows: Vec<(&ScoredText, &[Typing])> = Vec::new();
                for cut in cuts {
                    if let Some(typings) = typings.get(cut.piece) {
                        follows.extend(cut.before.iter().map(|text| (text, typings.as_slice())));
                    }
                }
                lattice.best_followed(&follows, lattice.beam)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// tests/test_char_ngram.py's table, in `char_ngram.pack`'s form: its
    /// strings of 2 and 3 characters by history, neither the characters nor
    /// the ones after a history in order.
    struct Table {
        chars: Vec<u32>,
        char_counts: Vec<u32>,
        histories: Vec<i64>,
        starts: Vec<u32>,
        nexts: Vec<u32>,
        next_counts: Vec<u32>,
    }

    const COUNTS: &[(&str, u32)] = &[
        ("有", 50),
        ("友", 20),
        ("無", 30),
        ("完", 10),
        ("五", 40),
        ("有無", 8),
        ("有完", 6),
        ("友五", 5),
        ("沒有", 9),
        ("有完有", 2),
        ("沒有完", 4),
        ("𠮷", 1),
        ("有𠮷", 1),
    ];
    const READINGS: &[(char, &str)] = &[
        ('有', "ㄧㄡˇ"),
        ('友', "ㄧㄡˇ"),
        ('無', "ㄨˊ"),
        ('五', "ㄨˇ"),
        ('完', "ㄨㄢˊ"),
    ];

    impl Table {
        fn new(counts: &[(&str, u32)]) -> Self {
            let mut table = Table {
                chars: vec![],
                char_counts: vec![],
                histories: vec![],
                starts: vec![],
                nexts: vec![],
                next_counts: vec![],
            };
            let mut rows = std::collections::BTreeMap::<i64, Vec<(u32, u32)>>::new();
            for &(text, count) in counts {
                let codes: Vec<u32> = text.chars().map(u32::from).collect();
                match codes.split_last().unwrap() {
                    (&code, []) => {
                        table.chars.push(code);
                        table.char_counts.push(count);
                    }
                    (&next, history) => {
                        rows.entry(history_key(history))
                            .or_default()
                            .push((next, count));
                    }
                }
            }
            for (key, row) in rows {
                table.histories.push(key);
                table.starts.push(table.nexts.len() as u32);
                for (next, count) in row {
                    table.nexts.push(next);
                    table.next_counts.push(count);
                }
            }
            table.starts.push(table.nexts.len() as u32);
            table
        }

        fn parts(&self) -> CharNgramParts<'_> {
            CharNgramParts {
                chars: &self.chars,
                char_counts: &self.char_counts,
                histories: &self.histories,
                starts: &self.starts,
                nexts: &self.nexts,
                next_counts: &self.next_counts,
                backoff: BACKOFF,
                unseen_count: UNSEEN_COUNT,
            }
        }
    }

    fn ngram(counts: &[(&str, u32)]) -> Arc<CharNgramTable> {
        Arc::new(CharNgramTable::from_parts(&Table::new(counts).parts()).unwrap())
    }

    /// The bytes of COUNTS' file.
    fn image() -> Vec<u8> {
        Table::new(COUNTS).parts().encode().unwrap()
    }

    /// `bytes` in a file of its own, deleted when dropped.
    struct TempFile(std::path::PathBuf);

    impl TempFile {
        fn new(name: &str, bytes: &[u8]) -> Self {
            let path = std::env::temp_dir().join(format!("zyng-{}-{name}", std::process::id()));
            std::fs::write(&path, bytes).unwrap();
            Self(path)
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn error_of(name: &str, bytes: &[u8]) -> &'static str {
        let file = TempFile::new(name, bytes);
        match CharNgramTable::from_mmap_file(&file.0) {
            Err(NgramError::Invalid(what)) => what,
            Err(e) => panic!("{name}: {e}"),
            Ok(_) => panic!("{name}: accepted"),
        }
    }

    fn texts(found: &[ScoredText]) -> Vec<&str> {
        found.iter().map(|best| best.text.as_str()).collect()
    }

    /// Every way to write `typed` with `pieces` (piece, character, its typing's
    /// log-probability), scored as Python's `_best_extended` adds up, best first.
    fn every_text(
        ngram: &CharNgramTable,
        left: &str,
        typed: &str,
        pieces: &[(&str, char, f64)],
    ) -> Vec<ScoredText> {
        fn write(
            ngram: &CharNgramTable,
            left: &str,
            typed: &str,
            pieces: &[(&str, char, f64)],
            so_far: ScoredText,
            found: &mut HashMap<String, f64>,
        ) {
            if typed.is_empty() {
                let best = found.entry(so_far.text).or_insert(f64::NEG_INFINITY);
                *best = best.max(so_far.score);
                return;
            }
            for &(piece, ch, cost) in pieces {
                if let Some(rest) = typed.strip_prefix(piece) {
                    let scorer = ngram.scorer(&format!("{left}{}", so_far.text));
                    let ScoreParts { penalty, frequency } = scorer.parts(u32::from(ch));
                    let next = ScoredText {
                        score: so_far.score + cost + penalty + frequency,
                        text: format!("{}{ch}", so_far.text),
                    };
                    write(ngram, left, rest, pieces, next, found);
                }
            }
        }
        let mut found = HashMap::new();
        let nothing = ScoredText {
            score: 0.0,
            text: String::new(),
        };
        write(ngram, left, typed, pieces, nothing, &mut found);
        let mut found: Vec<ScoredText> = found
            .into_iter()
            .map(|(text, score)| ScoredText { score, text })
            .collect();
        found.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.text.cmp(&a.text))
        });
        found
    }

    fn assert_same_texts(found: &[ScoredText], expected: &[ScoredText]) {
        assert_eq!(texts(found), texts(expected));
        for (a, b) in found.iter().zip(expected) {
            assert!((a.score - b.score).abs() < 1e-12, "{a:?} {b:?}");
        }
    }

    #[test]
    fn counts_are_those_of_the_table() {
        let ngram = ngram(COUNTS);
        for &(text, count) in COUNTS {
            assert_eq!(ngram.count(text), Some(count), "{text}");
        }
        for missing in ["", "無有", "沒", "有完無", "沒有完有"] {
            assert_eq!(ngram.count(missing), None, "{missing}");
        }
    }

    #[test]
    fn scores_back_off_one_history_character_at_a_time() {
        let ngram = ngram(COUNTS);
        let total = 151.0f64;
        let near = |score: f64, expected: f64| assert!((score - expected).abs() < 1e-12);
        near(ngram.char_logp("沒有", '完'), (4.0f64 / 9.0).ln());
        // Only the last two characters count.
        near(ngram.char_logp("他沒有", '完'), (4.0f64 / 9.0).ln());
        near(
            ngram.char_logp("沒有", '無'),
            0.4f64.ln() + (8.0f64 / 50.0).ln(),
        );
        near(
            ngram.char_logp("沒有", '友'),
            2.0 * 0.4f64.ln() + (20.5 / total).ln(),
        );
        near(
            ngram.char_logp("有", '友'),
            0.4f64.ln() + (20.5 / total).ln(),
        );
        near(ngram.char_logp("", '友'), (20.5 / total).ln());
        near(ngram.char_logp("", '他'), (0.5 / total).ln());
        // 沒 has no count of its own: 有's after it stands in.
        near(ngram.char_logp("沒", '有'), 0.0);
        near(
            ngram.logp("有完", "沒"),
            ngram.char_logp("沒", '有') + ngram.char_logp("沒有", '完'),
        );
        assert_eq!(ngram.logp("", "沒"), 0.0);
    }

    #[test]
    fn a_mapped_file_scores_like_the_table_in_memory() {
        let file = TempFile::new("round-trip", &image());
        let mapped = CharNgramTable::from_mmap_file(&file.0).unwrap();
        let owned = ngram(COUNTS);
        assert!(matches!(mapped.image, Image::Mapped(_)));
        // Before and after its pages are given back.
        for _ in 0..2 {
            for &(text, count) in COUNTS {
                assert_eq!(mapped.count(text), Some(count));
                for left in ["", "有", "沒有"] {
                    assert_eq!(
                        mapped.logp(text, left).to_bits(),
                        owned.logp(text, left).to_bits()
                    );
                }
            }
            mapped.trim();
        }
    }

    #[test]
    fn sections_are_aligned() {
        let layout = Layout::new(3, 5, 7);
        for section in [
            layout.chars,
            layout.char_counts,
            layout.histories,
            layout.starts,
            layout.nexts,
            layout.next_counts,
        ] {
            assert_eq!(section.offset % SECTION_ALIGN, 0);
        }
        assert_eq!(layout.total_size, layout.next_counts.offset + 7 * 4);
    }

    #[test]
    fn truncated_or_padded_files_are_rejected() {
        let image = image();
        assert_eq!(error_of("empty", &[]), "smaller than its header");
        assert_eq!(
            error_of("half-header", &image[..32]),
            "smaller than its header"
        );
        for len in [ZYNG_HEADER_SIZE, image.len() / 2, image.len() - 1] {
            assert!(error_of("truncated", &image[..len]).starts_with("size does not match"));
        }
        let padded = [image.as_slice(), &[0]].concat();
        assert!(error_of("padded", &padded).starts_with("size does not match"));
        assert!(matches!(
            CharNgramTable::from_mmap_file("/nonexistent/char3.zyng"),
            Err(NgramError::Io(_))
        ));
    }

    #[test]
    fn corrupt_files_are_rejected() {
        let layout = Layout::new(6, 5, 7);
        assert_eq!(layout.total_size, image().len());
        let swap_first_two = |bytes: &mut Vec<u8>, section: Section, size: usize| {
            let (first, second) = bytes[section.offset..].split_at_mut(size);
            first.swap_with_slice(&mut second[..size]);
        };
        let set = |bytes: &mut Vec<u8>, at: usize, value: &[u8]| {
            bytes[at..at + value.len()].copy_from_slice(value);
        };
        type Damage<'a> = Box<dyn Fn(&mut Vec<u8>) + 'a>;
        let cases: Vec<(&str, Damage)> = vec![
            ("bad magic", Box::new(|b| b[7] = b'2')),
            ("unsupported order", Box::new(|b| b[8] = 4)),
            ("unsupported flags", Box::new(|b| b[12] = 1)),
            (
                "backoff out of range",
                Box::new(|b| set(b, 32, &f64::NAN.to_le_bytes())),
            ),
            (
                "unseen_count out of range",
                Box::new(|b| set(b, 40, &0f64.to_le_bytes())),
            ),
            (
                "no characters counted",
                Box::new(|b| set(b, 48, &0u64.to_le_bytes())),
            ),
            (
                "size does not match its header (truncated?)",
                Box::new(|b| set(b, 24, &u32::MAX.to_le_bytes())),
            ),
            (
                "char_counts do not add up to total_chars",
                Box::new(|b| b[layout.char_counts.offset] ^= 1),
            ),
            (
                "chars not in ascending order",
                Box::new(|b| swap_first_two(b, layout.chars, 4)),
            ),
            (
                "histories not in ascending order",
                Box::new(|b| swap_first_two(b, layout.histories, 8)),
            ),
            (
                "starts does not begin at 0",
                Box::new(|b| b[layout.starts.offset] = 1),
            ),
            (
                "starts does not end at n_nexts",
                Box::new(|b| b[layout.starts.offset + 5 * 4] = 6),
            ),
            (
                "starts out of order or range",
                Box::new(|b| set(b, layout.starts.offset + 4, &u32::MAX.to_le_bytes())),
            ),
            (
                "chars contains invalid Unicode scalar value",
                Box::new(|b| set(b, layout.chars.offset + 5 * 4, &0xD800u32.to_le_bytes())),
            ),
            (
                "chars contains invalid Unicode scalar value",
                Box::new(|b| set(b, layout.chars.offset + 5 * 4, &0x11_0000u32.to_le_bytes())),
            ),
            (
                "nexts contains invalid Unicode scalar value",
                Box::new(|b| set(b, layout.nexts.offset + 6 * 4, &0xDFFFu32.to_le_bytes())),
            ),
            (
                "nexts contains invalid Unicode scalar value",
                Box::new(|b| set(b, layout.nexts.offset + 6 * 4, &0x20_0000u32.to_le_bytes())),
            ),
        ];
        for (what, damage) in cases {
            let mut bytes = image();
            damage(&mut bytes);
            assert_eq!(error_of("corrupt", &bytes), what);
        }
    }

    #[test]
    fn arrays_that_are_no_table_are_rejected() {
        let table = Table::new(COUNTS);
        let good = table.parts();
        let bad = [
            CharNgramParts {
                char_counts: &good.char_counts[1..],
                ..good
            },
            CharNgramParts {
                next_counts: &good.next_counts[1..],
                ..good
            },
            CharNgramParts {
                starts: &good.starts[1..],
                ..good
            },
            CharNgramParts {
                starts: &[0, 9, 3, 4, 5, 7],
                ..good
            },
            CharNgramParts {
                chars: &[1, 1, 2, 3, 4, 5],
                ..good
            },
            CharNgramParts {
                chars: &[],
                char_counts: &[],
                ..good
            },
            CharNgramParts {
                backoff: 0.0,
                ..good
            },
        ];
        for parts in &bad {
            assert!(matches!(
                CharNgramTable::from_parts(parts),
                Err(NgramError::Invalid(_))
            ));
        }
    }

    const SYLLABLES: SyllableLatticeConfig = SyllableLatticeConfig {
        per_syllable: 10,
        per_first: 10,
        beam: 50,
    };

    #[test]
    fn syllable_lattice_finds_every_text() {
        let ngram = ngram(COUNTS);
        let mut lattice = SyllableLattice::new(ngram.clone(), READINGS.iter().copied(), SYLLABLES);
        let pieces = [
            ("ㄧㄡ", '有', 0.0),
            ("ㄧㄡ", '友', 0.0),
            ("ㄨ", '無', 0.0),
            ("ㄨ", '五', 0.0),
            ("ㄨㄢ", '完', 0.0),
        ];
        for left in ["", "沒", "他沒"] {
            lattice.set_left(left);
            for typed in ["ㄧㄡ", "ㄧㄡㄨ", "ㄧㄡㄨㄢ", "ㄧㄡㄨㄢㄧㄡㄨ"] {
                let expected = every_text(&ngram, left, typed, &pieces);
                assert!(!expected.is_empty());
                assert_same_texts(&lattice.nbest(typed, 50), &expected);
                assert_same_texts(&lattice.nbest(typed, 1), &expected[..1]);
            }
        }
        assert!(lattice.nbest("ㄧ", 5).is_empty());
        assert_eq!(texts(&lattice.nbest("", 5)), [""]);
    }

    #[test]
    fn syllable_lattice_but_last() {
        let ngram = ngram(COUNTS);
        let mut lattice = SyllableLattice::new(ngram.clone(), READINGS.iter().copied(), SYLLABLES);
        // ㄧㄡ whole, then ㄨ as the start of ㄨㄢ: not 無 or 五, which are ㄨ whole.
        let pieces = [("ㄧㄡ", '有', 0.0), ("ㄧㄡ", '友', 0.0), ("ㄨ", '完', 0.0)];
        for left in ["", "沒", "他沒"] {
            lattice.set_left(left);
            let expected = every_text(&ngram, left, "ㄧㄡㄨ", &pieces);
            assert_eq!(texts(&expected), ["有完", "友完"]);
            assert_same_texts(&lattice.nbest_but_last("ㄧㄡㄨ", 10), &expected);
        }
        for nothing_begun in ["", "ㄨ", "ㄧㄡㄅ"] {
            assert!(lattice.nbest_but_last(nothing_begun, 5).is_empty());
        }
    }

    #[test]
    fn prefix_lattice_finds_every_text() {
        let ngram = ngram(COUNTS);
        let (log_first, log_whole) = (0.85f64.ln(), 0.1f64.ln());
        let config = PrefixLatticeConfig {
            per_whole: 10,
            per_first: 10,
            beam: 200,
            log_first,
            log_whole,
        };
        let mut lattice = PrefixLattice::new(ngram.clone(), READINGS.iter().copied(), config);
        let pieces = [
            ("ㄧㄡ", '有', log_whole),
            ("ㄧㄡ", '友', log_whole),
            ("ㄧ", '有', log_first),
            ("ㄧ", '友', log_first),
            ("ㄨ", '無', 0.0),
            ("ㄨ", '五', 0.0),
            ("ㄨ", '完', log_first),
            ("ㄨㄢ", '完', log_whole),
        ];
        for left in ["", "沒", "他沒"] {
            lattice.set_left(left);
            for typed in ["ㄧ", "ㄨㄢ", "ㄧㄨ", "ㄧㄡㄨㄧ", "ㄧㄨㄢㄧ"] {
                let expected = every_text(&ngram, left, typed, &pieces);
                assert!(!expected.is_empty());
                assert_same_texts(&lattice.nbest(typed, 200), &expected);
                // A beam that must choose, over the same texts.
                assert_same_texts(&lattice.nbest(typed, 3), &expected[..expected.len().min(3)]);
            }
        }
        // ㄡ begins nothing and no syllable is ㄡ.
        assert!(lattice.nbest("ㄨㄡ", 5).is_empty());
    }

    #[test]
    fn a_character_keeps_its_likelier_typing() {
        // 兒 as ㄦ whole and, under another reading, as the start of ㄦㄚ.
        let ngram = ngram(&[("兒", 5)]);
        let config = PrefixLatticeConfig {
            per_whole: 5,
            per_first: 5,
            beam: 5,
            log_first: -1.0,
            log_whole: -2.0,
        };
        let lattice = PrefixLattice::new(ngram, [('兒', "ㄦㄚ"), ('兒', "ㄦˊ")], config);
        assert_eq!(
            lattice.typings["ㄦ"],
            [Typing {
                code: u32::from('兒'),
                logp: 0.0
            }]
        );
        assert_eq!(
            lattice.typings["ㄦㄚ"],
            [Typing {
                code: u32::from('兒'),
                logp: -2.0
            }]
        );
    }

    /// Characters equally common and never seen together: every text of one
    /// length has one score, and only the text decides.
    fn all_tied() -> Arc<CharNgramTable> {
        ngram(&[("一", 5), ("丁", 5), ("七", 5)])
    }
    const TIED_READINGS: &[(char, &str)] = &[('一', "ㄅㄚ"), ('丁', "ㄅㄚ"), ('七', "ㄅㄚ")];

    #[test]
    fn equal_scores_go_by_the_whole_text() {
        // By the last character alone 丁七 would come before 七丁.
        let expected = [
            "七七", "七丁", "七一", "丁七", "丁丁", "丁一", "一七", "一丁", "一一",
        ];
        // A beam of 4 cuts through ties, and must cut the same ones.
        for beam in [4, 9] {
            let config = SyllableLatticeConfig {
                per_syllable: 3,
                per_first: 3,
                beam,
            };
            let mut lattice =
                SyllableLattice::new(all_tied(), TIED_READINGS.iter().copied(), config);
            let found = lattice.nbest("ㄅㄚㄅㄚ", 9);
            assert!(found.iter().all(|best| best.score == found[0].score));
            assert_eq!(texts(&found), expected[..beam]);
            assert_eq!(texts(&lattice.nbest_but_last("ㄅㄚㄅ", 9)), expected);
            assert_eq!(texts(&lattice.nbest_but_last("ㄅㄚㄅ", 2)), expected[..2]);

            let config = PrefixLatticeConfig {
                per_whole: 3,
                per_first: 3,
                beam,
                log_first: -1.0,
                log_whole: -1.0,
            };
            let mut lattice = PrefixLattice::new(all_tied(), TIED_READINGS.iter().copied(), config);
            assert_eq!(texts(&lattice.nbest("ㄅㄅㄚ", 9)), expected[..beam]);
        }
    }

    #[test]
    fn a_text_is_compared_whole_with_one_it_begins() {
        // As ids 0 and 1, "一" and "一丁" followed by 七 and 一: "一七" is the
        // greater text, whatever the ids say.
        let mut ids = TextIds::default();
        let short = Extension {
            text_id: ids.id("一"),
            code: u32::from('七'),
        };
        let long = Extension {
            text_id: ids.id("一丁"),
            code: u32::from('一'),
        };
        let mut found = Extensions::new(2);
        found.offer(long, -1.0);
        found.offer(short, -1.0);
        assert_eq!(texts(&ids.best_texts(found)), ["一七", "一丁一"]);
    }

    #[test]
    fn commonest_first_and_ties_in_the_order_given() {
        let ngram = ngram(&[("一", 5), ("丁", 5), ("七", 9)]);
        let codes = |text: &str| text.chars().map(u32::from).collect::<Vec<u32>>();
        assert_eq!(
            commonest(&ngram, &codes("丁三一丁七"), 9),
            codes("七丁一三")
        );
        assert_eq!(commonest(&ngram, &codes("丁三一丁七"), 2), codes("七丁"));
    }

    #[test]
    fn memoized_beams_do_not_outlive_their_left_context() {
        let ngram = ngram(COUNTS);
        let new = || SyllableLattice::new(ngram.clone(), READINGS.iter().copied(), SYLLABLES);
        let mut reused = new();
        reused.nbest("ㄧㄡㄨㄢ", 5);
        reused.set_left("沒");
        let mut fresh = new();
        fresh.set_left("沒");
        assert_eq!(reused.nbest("ㄧㄡㄨㄢ", 5), fresh.nbest("ㄧㄡㄨㄢ", 5));
        // Again from memory, and with the memory full.
        assert_eq!(reused.nbest("ㄧㄡㄨㄢ", 5), fresh.nbest("ㄧㄡㄨㄢ", 5));
        reused.lattice.memo_limit = 0;
        assert_eq!(
            reused.nbest("ㄧㄡㄨㄢㄧㄡ", 5),
            fresh.nbest("ㄧㄡㄨㄢㄧㄡ", 5)
        );
        assert!(reused.lattice.beams.len() <= 1);
    }

    #[test]
    fn flat_work_is_checked_and_ties_go_by_text_id() {
        let ngram = all_tied();
        let work = FlatWork {
            bounds: &[0.0, 0.0],
            scores: &[0.0, 0.0],
            text_ids: &[0, 1],
            history_lens: &[1, 1],
            h0s: &[u32::from('一'), u32::from('七')],
            h1s: &[0, 0],
            group_ids: &[0, 0],
            group_starts: &[0, 2],
            flat_chars: &[u32::from('一'), u32::from('七')],
            flat_costs: &[0.0, 0.0],
        };
        let found = ngram.best_extended_flat(&work, 3).unwrap();
        let order: Vec<_> = found.iter().map(|best| best.extension).collect();
        let extension = |text_id, ch| Extension {
            text_id,
            code: u32::from(ch),
        };
        assert_eq!(
            order,
            [extension(1, '七'), extension(1, '一'), extension(0, '七')]
        );

        for bad in [
            FlatWork {
                group_ids: &[0, 1],
                ..work
            },
            FlatWork {
                group_ids: &[0, -1],
                ..work
            },
            FlatWork {
                group_starts: &[0, 3],
                ..work
            },
            FlatWork {
                group_starts: &[2, 0],
                ..work
            },
            FlatWork {
                history_lens: &[1, 3],
                ..work
            },
            FlatWork {
                scores: &[0.0],
                ..work
            },
        ] {
            assert!(ngram.best_extended_flat(&bad, 3).is_none());
        }
    }
}
