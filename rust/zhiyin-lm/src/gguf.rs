//! Zero-dependency `mmap` reader for `token_embd.weight` inside a GGUF v2/v3 file.
//!
//! Matches `zhiyin/llama_lm.py::_GGUFEmbeddingTable` (supports F32, F16, BF16, and Q8_0).
//! Clean read-only pages stay out of `phys_footprint`, and `trim()` calls `madvise(MADV_DONTNEED)`.

use std::fs::File;
use std::io::{self, BufReader, Read, Seek};
use std::path::Path;

use crate::ple::{f16_to_f32, ReadOnlyMmap};

const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_BF16: u32 = 30;

#[derive(Debug)]
pub enum GgufError {
    Io(String),
    Format(String),
}

impl std::fmt::Display for GgufError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GgufError::Io(s) => write!(f, "GGUF I/O error: {}", s),
            GgufError::Format(s) => write!(f, "GGUF format error: {}", s),
        }
    }
}

impl std::error::Error for GgufError {}

impl From<io::Error> for GgufError {
    fn from(e: io::Error) -> Self {
        GgufError::Io(e.to_string())
    }
}

/// `GGML_MAX_DIMS`.
const MAX_DIMS: u32 = 4;
/// Arrays inside arrays: no model has any, and a crafted file could nest them
/// until the stack ends.
const MAX_ARRAY_DEPTH: u32 = 4;
const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;

/// The least bytes of a metadata entry (key, type, value) and of a tensor's
/// (name, dimensions, type, offset).
const MIN_KV_BYTES: u64 = 8 + 4 + 1;
const MIN_TENSOR_BYTES: u64 = 8 + 4 + 4 + 8;

/// Reads a header's fields, none past the end of the file. The lengths in it are
/// not to be trusted: a damaged file must be an error, not a seek backwards, a huge
/// allocation or an endless loop.
struct HeaderReader<R> {
    input: BufReader<R>,
    pos: u64,
    len: u64,
}

impl<R: Read + Seek> HeaderReader<R> {
    /// `input` is at its start, and has `len` bytes.
    fn new(input: R, len: u64) -> Self {
        Self {
            input: BufReader::new(input),
            pos: 0,
            len,
        }
    }

    fn remaining(&self) -> u64 {
        self.len - self.pos
    }

    /// Where `count` bytes from here end.
    fn end_of(&self, count: u64) -> Result<u64, GgufError> {
        self.pos
            .checked_add(count)
            .filter(|&end| end <= self.len)
            .ok_or_else(|| GgufError::Format("GGUF header runs past the end of the file".into()))
    }

    fn fill(&mut self, bytes: &mut [u8]) -> Result<(), GgufError> {
        let end = self.end_of(bytes.len() as u64)?;
        self.input.read_exact(bytes)?;
        self.pos = end;
        Ok(())
    }

    fn skip(&mut self, count: u64) -> Result<(), GgufError> {
        let end = self.end_of(count)?;
        let offset = i64::try_from(count)
            .map_err(|_| GgufError::Format("GGUF value unreasonably large".into()))?;
        self.input.seek_relative(offset)?;
        self.pos = end;
        Ok(())
    }

    fn u32(&mut self) -> Result<u32, GgufError> {
        let mut b = [0u8; 4];
        self.fill(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        let mut b = [0u8; 8];
        self.fill(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    /// A number of items that take at least `min_bytes` each.
    fn count(&mut self, min_bytes: u64, what: &str) -> Result<u64, GgufError> {
        let count = self.u64()?;
        if count > self.remaining() / min_bytes {
            return Err(GgufError::Format(format!(
                "GGUF file is too short for its {count} {what}"
            )));
        }
        Ok(count)
    }

    fn string(&mut self) -> Result<Vec<u8>, GgufError> {
        let len = self.u64()?;
        if len > MAX_STRING_BYTES {
            return Err(GgufError::Format("GGUF string length unreasonably large".into()));
        }
        self.end_of(len)?; // before the allocation
        let mut buf = vec![0u8; len as usize];
        self.fill(&mut buf)?;
        Ok(buf)
    }

    fn skip_value(&mut self, vtype: u32) -> Result<(), GgufError> {
        self.skip_nested_value(vtype, 0)
    }

    /// `depth`: how many arrays the value is in.
    fn skip_nested_value(&mut self, vtype: u32, depth: u32) -> Result<(), GgufError> {
        if let Some(size) = scalar_size(vtype) {
            return self.skip(size);
        }
        match vtype {
            GGUF_TYPE_STRING => {
                let len = self.u64()?;
                self.skip(len)
            }
            GGUF_TYPE_ARRAY => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(GgufError::Format("GGUF arrays nested too deep".into()));
                }
                let item = self.u32()?;
                if let Some(size) = scalar_size(item) {
                    let count = self.count(size, "array items")?;
                    return self.skip(size * count); // no more than the file, as just checked
                }
                // A string has its length first; an array, its type too.
                let min_bytes = if item == GGUF_TYPE_ARRAY { 12 } else { 8 };
                for _ in 0..self.count(min_bytes, "array items")? {
                    self.skip_nested_value(item, depth + 1)?;
                }
                Ok(())
            }
            _ => Err(GgufError::Format(format!("Unknown GGUF metadata type {}", vtype))),
        }
    }
}

const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;

fn scalar_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

/// Where `token_embd.weight` is, and what it looks like.
struct EmbeddingInfo {
    dims: Vec<u64>,
    ttype: u32,
    offset: u64,
}

/// Read a file's header up to the tensors' data.
fn find_embedding<R: Read + Seek>(f: &mut HeaderReader<R>) -> Result<EmbeddingInfo, GgufError> {
    let mut magic = [0u8; 4];
    f.fill(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(GgufError::Format("Not a GGUF file".into()));
    }
    let version = f.u32()?;
    if version != 2 && version != 3 {
        return Err(GgufError::Format(format!("Unsupported GGUF version {}", version)));
    }
    let n_tensors = f.count(MIN_TENSOR_BYTES, "tensors")?;
    let n_kv = f.count(MIN_KV_BYTES, "metadata entries")?;

    let mut alignment: u64 = 32;
    for _ in 0..n_kv {
        let key = f.string()?;
        let vtype = f.u32()?;
        if key == b"general.alignment" && vtype == 4 {
            alignment = u64::from(f.u32()?);
            if alignment == 0 {
                return Err(GgufError::Format("GGUF general.alignment is 0".into()));
            }
        } else {
            f.skip_value(vtype)?;
        }
    }

    let mut found: Option<EmbeddingInfo> = None;
    for _ in 0..n_tensors {
        let name = f.string()?;
        let n_dims = f.u32()?;
        if n_dims > MAX_DIMS {
            return Err(GgufError::Format(format!("GGUF tensor of {} dimensions", n_dims)));
        }
        let info = EmbeddingInfo {
            dims: (0..n_dims).map(|_| f.u64()).collect::<Result<_, _>>()?,
            ttype: f.u32()?,
            offset: f.u64()?,
        };
        if name == b"token_embd.weight" {
            found = Some(info);
        }
    }

    let mut info = found.ok_or_else(|| GgufError::Format("missing token_embd.weight".into()))?;
    // The header's offsets count from the tensors' data, which follows it.
    info.offset = (f.pos.next_multiple_of(alignment))
        .checked_add(info.offset)
        .ok_or_else(|| GgufError::Format("tensor offset overflow".into()))?;
    Ok(info)
}

pub struct GgufEmbeddingTable {
    pub n_vocab: usize,
    pub n_embd: usize,
    ttype: u32,
    row_bytes: usize,
    data_offset: usize,
    mmap: ReadOnlyMmap,
}

impl GgufEmbeddingTable {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, GgufError> {
        let f = File::open(path)?;
        let file_len = usize::try_from(f.metadata()?.len())
            .map_err(|_| GgufError::Format("GGUF file exceeds usize".into()))?;
        let EmbeddingInfo {
            dims,
            ttype,
            offset,
        } = find_embedding(&mut HeaderReader::new(&f, file_len as u64))?;
        if dims.len() != 2 {
            return Err(GgufError::Format(format!(
                "expected 2D token_embd.weight, got {}D",
                dims.len()
            )));
        }
        let data_offset = usize::try_from(offset)
            .map_err(|_| GgufError::Format("tensor offset exceeds usize".into()))?;

        // GGUF stores dims reversed: dims[0] = n_embd, dims[1] = n_vocab
        let too_large = || GgufError::Format("embedding table size overflow".into());
        let n_embd = usize::try_from(dims[0]).map_err(|_| too_large())?;
        let n_vocab = usize::try_from(dims[1]).map_err(|_| too_large())?;
        let row_bytes = match ttype {
            GGML_TYPE_Q8_0 => {
                if n_embd % 32 != 0 {
                    return Err(GgufError::Format("Q8_0 requires n_embd % 32 == 0".into()));
                }
                (n_embd / 32) * 34
            }
            GGML_TYPE_F16 | GGML_TYPE_BF16 => n_embd.checked_mul(2).ok_or_else(too_large)?,
            GGML_TYPE_F32 => n_embd.checked_mul(4).ok_or_else(too_large)?,
            _ => {
                return Err(GgufError::Format(format!(
                    "unsupported token_embd.weight GGML type {}",
                    ttype
                )))
            }
        };

        let table_bytes = n_vocab.checked_mul(row_bytes).ok_or_else(too_large)?;
        let table_end = data_offset
            .checked_add(table_bytes)
            .ok_or_else(|| GgufError::Format("embedding table end overflow".into()))?;
        if table_end > file_len {
            return Err(GgufError::Format("embedding table extends past EOF".into()));
        }

        let mmap = ReadOnlyMmap::from_file(&f, file_len)?;
        mmap.advise_random();

        Ok(Self {
            n_vocab,
            n_embd,
            ttype,
            row_bytes,
            data_offset,
            mmap,
        })
    }

    /// Advise the OS to release clean resident pages of the embedding mapping.
    pub fn trim(&self) {
        let page_mask = self.mmap.page_size() - 1;
        let start = (self.data_offset + page_mask) & !page_mask;
        let end = (self.data_offset + self.n_vocab * self.row_bytes).min(self.mmap.len());
        if end > start {
            self.mmap.advise_dontneed_range(start, end - start);
        }
    }

    /// Dequantize embeddings `[L, n_embd]` in f32 for `token_ids` into `out`.
    pub fn lookup_into(&self, token_ids: &[u32], out: &mut [f32]) -> Result<(), GgufError> {
        let n = token_ids.len();
        if out.len() != n * self.n_embd {
            return Err(GgufError::Format("output buffer length mismatch".into()));
        }
        let bytes = self.mmap.as_bytes();

        for (i, &tid_u32) in token_ids.iter().enumerate() {
            let tid = tid_u32 as usize;
            if tid >= self.n_vocab {
                return Err(GgufError::Format(format!(
                    "token id {} out of vocab range {}",
                    tid, self.n_vocab
                )));
            }
            let row_off = self.data_offset + tid * self.row_bytes;
            let row = &bytes[row_off..row_off + self.row_bytes];
            let dst = &mut out[i * self.n_embd..(i + 1) * self.n_embd];

            match self.ttype {
                GGML_TYPE_Q8_0 => {
                    let n_blocks = self.n_embd / 32;
                    for b in 0..n_blocks {
                        let blk = &row[b * 34..(b + 1) * 34];
                        let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        let qs = &blk[2..34];
                        let d_off = b * 32;
                        for j in 0..32 {
                            dst[d_off + j] = (qs[j] as i8 as f32) * scale;
                        }
                    }
                }
                GGML_TYPE_F16 => {
                    for j in 0..self.n_embd {
                        let bits = u16::from_le_bytes([row[j * 2], row[j * 2 + 1]]);
                        dst[j] = f16_to_f32(bits);
                    }
                }
                GGML_TYPE_BF16 => {
                    for j in 0..self.n_embd {
                        let bits = u16::from_le_bytes([row[j * 2], row[j * 2 + 1]]) as u32;
                        dst[j] = f32::from_bits(bits << 16);
                    }
                }
                GGML_TYPE_F32 => {
                    for j in 0..self.n_embd {
                        dst[j] = f32::from_le_bytes([
                            row[j * 4],
                            row[j * 4 + 1],
                            row[j * 4 + 2],
                            row[j * 4 + 3],
                        ]);
                    }
                }
                _ => unreachable!(),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn string(text: &str) -> Vec<u8> {
        [&(text.len() as u64).to_le_bytes(), text.as_bytes()].concat()
    }

    /// A file with these metadata entries (key, type and value) and tensors.
    fn header(n_tensors: u64, n_kv: u64, rest: &[u8]) -> Vec<u8> {
        let numbers = [n_tensors.to_le_bytes(), n_kv.to_le_bytes()].concat();
        [b"GGUF", &3u32.to_le_bytes()[..], &numbers, rest].concat()
    }

    fn entry(vtype: u32, value: &[u8]) -> Vec<u8> {
        [&string("key"), &vtype.to_le_bytes()[..], value].concat()
    }

    /// `token_embd.weight`, 2 tokens of 3 F32 each.
    fn embedding(dims: [u64; 2]) -> Vec<u8> {
        let mut bytes = string("token_embd.weight");
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(dims.iter().flat_map(|dim| dim.to_le_bytes()));
        bytes.extend(GGML_TYPE_F32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes
    }

    fn find(file: &[u8]) -> Result<EmbeddingInfo, GgufError> {
        find_embedding(&mut HeaderReader::new(Cursor::new(file), file.len() as u64))
    }

    fn error_of(file: &[u8]) -> String {
        match find(file) {
            Ok(_) => panic!("a damaged file was read"),
            Err(error) => error.to_string(),
        }
    }

    /// Padding, so that only the number under test is too large.
    const ZEROS: [u8; 256] = [0; 256];

    #[test]
    fn values_of_every_kind_are_skipped() {
        let strings = [&8u32.to_le_bytes()[..], &2u64.to_le_bytes(), &string("a"), &string("")];
        let numbers = [&5u32.to_le_bytes()[..], &3u64.to_le_bytes(), &[7; 12]].concat();
        let nested = [&9u32.to_le_bytes()[..], &1u64.to_le_bytes(), &numbers].concat();
        let rest = [
            entry(7, &[1]),
            entry(12, &[0; 8]),
            entry(8, &string("text")),
            entry(9, &strings.concat()),
            entry(9, &numbers),
            entry(9, &nested),
            embedding([3, 2]),
        ];
        let file = header(1, 6, &rest.concat());
        let info = find(&file).unwrap();
        assert_eq!((info.dims, info.ttype), (vec![3, 2], GGML_TYPE_F32));
        assert_eq!(info.offset, (file.len() as u64).next_multiple_of(32));
    }

    #[test]
    fn lengths_past_the_end_are_errors() {
        // As a signed offset, the largest are seeks backwards: the same entry again.
        for len in [ZEROS.len() as u64 + 1, i64::MAX as u64, 1 << 63, u64::MAX - 31, u64::MAX] {
            let value = [&len.to_le_bytes()[..], &ZEROS].concat();
            let error = error_of(&header(0, 1, &entry(8, &value)));
            assert!(error.contains("past the end"), "{len}: {error}");
            let key = error_of(&header(0, 1, &value));
            assert!(key.contains("past the end") || key.contains("large"), "{len}: {key}");
        }
    }

    #[test]
    fn counts_the_file_has_no_room_for_are_errors() {
        for count in [ZEROS.len() as u64 + 1, 1 << 61, u64::MAX] {
            assert!(error_of(&header(count, 0, &ZEROS)).contains("tensors"));
            assert!(error_of(&header(0, count, &ZEROS)).contains("entries"));
            for item in [0u32, 8, 9, 12] {
                let array = [&item.to_le_bytes()[..], &count.to_le_bytes(), &ZEROS].concat();
                let error = error_of(&header(0, 1, &entry(9, &array)));
                assert!(error.contains("array items"), "{count} of {item}: {error}");
            }
        }
        let tensor = [&string("t")[..], &u32::MAX.to_le_bytes(), &ZEROS].concat();
        assert!(error_of(&header(1, 0, &tensor)).contains("dimensions"));
    }

    #[test]
    fn arrays_nest_only_so_deep() {
        let nested = |depth: usize| {
            let array = [&9u32.to_le_bytes()[..], &1u64.to_le_bytes()].concat();
            let last = [&0u32.to_le_bytes()[..], &1u64.to_le_bytes(), &[1]].concat();
            let value = [array.repeat(depth - 1), last].concat();
            header(1, 1, &[entry(9, &value), embedding([3, 2])].concat())
        };
        assert!(find(&nested(4)).is_ok());
        for depth in [5, 100_000] {
            assert!(error_of(&nested(depth)).contains("nested"), "{depth}");
        }
    }

    #[test]
    fn a_table_past_the_end_is_an_error() {
        let name = format!("zhiyin-gguf-{}.gguf", std::process::id());
        let path = std::env::temp_dir().join(name);
        let open = |dims| {
            let mut file = header(1, 0, &embedding(dims));
            file.resize(file.len().next_multiple_of(32), 0);
            file.extend((0..6).flat_map(|n| (n as f32).to_le_bytes()));
            std::fs::write(&path, file).unwrap();
            GgufEmbeddingTable::open(&path)
        };
        let table = open([3, 2]).unwrap();
        let mut row = [0.0; 3];
        table.lookup_into(&[1], &mut row).unwrap();
        assert_eq!(row, [3.0, 4.0, 5.0]);
        drop(table);
        for dims in [[3, 3], [3, u64::MAX], [u64::MAX, 2], [1 << 62, 4]] {
            assert!(open(dims).is_err(), "{dims:?}");
        }
        std::fs::remove_file(&path).unwrap();
    }
}
