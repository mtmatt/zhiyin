//! Zero-dependency `mmap` reader for `token_embd.weight` inside a GGUF v2/v3 file.
//!
//! Matches `zhiyin/llama_lm.py::_GGUFEmbeddingTable` (supports F32, F16, BF16, and Q8_0).
//! Clean read-only pages stay out of `phys_footprint`, and `trim()` calls `madvise(MADV_DONTNEED)`.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::ptr;

use crate::ple::f16_to_f32;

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

fn read_u32(f: &mut File) -> Result<u32, GgufError> {
    let mut b = [0u8; 4];
    f.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(f: &mut File) -> Result<u64, GgufError> {
    let mut b = [0u8; 8];
    f.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string(f: &mut File) -> Result<Vec<u8>, GgufError> {
    let len = read_u64(f)?;
    if len > 16 * 1024 * 1024 {
        return Err(GgufError::Format("GGUF string length unreasonably large".into()));
    }
    let mut buf = vec![0u8; len as usize];
    f.read_exact(&mut buf)?;
    Ok(buf)
}

fn scalar_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

fn skip_value(f: &mut File, vtype: u32) -> Result<(), GgufError> {
    if let Some(sz) = scalar_size(vtype) {
        f.seek(SeekFrom::Current(sz as i64))?;
        return Ok(());
    }
    match vtype {
        8 => {
            let slen = read_u64(f)?;
            f.seek(SeekFrom::Current(slen as i64))?;
            Ok(())
        }
        9 => {
            let atype = read_u32(f)?;
            let alen = read_u64(f)?;
            if let Some(sz) = scalar_size(atype) {
                let total = sz
                    .checked_mul(alen)
                    .ok_or_else(|| GgufError::Format("GGUF array size overflow".into()))?;
                f.seek(SeekFrom::Current(total as i64))?;
            } else {
                for _ in 0..alen {
                    skip_value(f, atype)?;
                }
            }
            Ok(())
        }
        _ => Err(GgufError::Format(format!("Unknown GGUF metadata type {}", vtype))),
    }
}

pub struct GgufEmbeddingTable {
    pub n_vocab: usize,
    pub n_embd: usize,
    ttype: u32,
    row_bytes: usize,
    data_offset: usize,
    mmap_ptr: *mut libc::c_void,
    mmap_len: usize,
    page_size: usize,
}

unsafe impl Send for GgufEmbeddingTable {}
unsafe impl Sync for GgufEmbeddingTable {}

impl Drop for GgufEmbeddingTable {
    fn drop(&mut self) {
        if !self.mmap_ptr.is_null() && self.mmap_len > 0 {
            unsafe {
                libc::munmap(self.mmap_ptr, self.mmap_len);
            }
            self.mmap_ptr = ptr::null_mut();
            self.mmap_len = 0;
        }
    }
}

impl GgufEmbeddingTable {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, GgufError> {
        let mut f = File::open(path)?;
        let file_len = usize::try_from(f.metadata()?.len())
            .map_err(|_| GgufError::Format("GGUF file exceeds usize".into()))?;

        let mut magic = [0u8; 4];
        f.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            return Err(GgufError::Format("Not a GGUF file".into()));
        }
        let version = read_u32(&mut f)?;
        if version != 2 && version != 3 {
            return Err(GgufError::Format(format!("Unsupported GGUF version {}", version)));
        }
        let n_tensors = read_u64(&mut f)?;
        let n_kv = read_u64(&mut f)?;

        let mut alignment: u64 = 32;
        for _ in 0..n_kv {
            let key = read_string(&mut f)?;
            let vtype = read_u32(&mut f)?;
            if key == b"general.alignment" && vtype == 4 {
                alignment = read_u32(&mut f)? as u64;
                if alignment == 0 {
                    return Err(GgufError::Format("GGUF general.alignment is 0".into()));
                }
            } else {
                skip_value(&mut f, vtype)?;
            }
        }

        let mut embd_info: Option<(Vec<u64>, u32, u64)> = None;
        for _ in 0..n_tensors {
            let name = read_string(&mut f)?;
            let n_dims = read_u32(&mut f)?;
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(read_u64(&mut f)?);
            }
            let ttype = read_u32(&mut f)?;
            let rel_off = read_u64(&mut f)?;
            if name == b"token_embd.weight" {
                embd_info = Some((dims, ttype, rel_off));
            }
        }

        let (dims, ttype, rel_off) =
            embd_info.ok_or_else(|| GgufError::Format("missing token_embd.weight".into()))?;
        if dims.len() != 2 {
            return Err(GgufError::Format(format!(
                "expected 2D token_embd.weight, got {}D",
                dims.len()
            )));
        }

        let cur = f.stream_position()?;
        let data_start = ((cur + alignment - 1) / alignment) * alignment;
        let abs_off_u64 = data_start
            .checked_add(rel_off)
            .ok_or_else(|| GgufError::Format("tensor offset overflow".into()))?;
        let data_offset = usize::try_from(abs_off_u64)
            .map_err(|_| GgufError::Format("tensor offset exceeds usize".into()))?;

        // GGUF stores dims reversed: dims[0] = n_embd, dims[1] = n_vocab
        let n_embd = dims[0] as usize;
        let n_vocab = dims[1] as usize;
        let row_bytes = match ttype {
            GGML_TYPE_Q8_0 => {
                if n_embd % 32 != 0 {
                    return Err(GgufError::Format("Q8_0 requires n_embd % 32 == 0".into()));
                }
                (n_embd / 32) * 34
            }
            GGML_TYPE_F16 | GGML_TYPE_BF16 => n_embd * 2,
            GGML_TYPE_F32 => n_embd * 4,
            _ => {
                return Err(GgufError::Format(format!(
                    "unsupported token_embd.weight GGML type {}",
                    ttype
                )))
            }
        };

        let table_bytes = n_vocab
            .checked_mul(row_bytes)
            .ok_or_else(|| GgufError::Format("embedding table size overflow".into()))?;
        let table_end = data_offset
            .checked_add(table_bytes)
            .ok_or_else(|| GgufError::Format("embedding table end overflow".into()))?;
        if table_end > file_len {
            return Err(GgufError::Format("embedding table extends past EOF".into()));
        }

        let mmap_ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                file_len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                f.as_raw_fd(),
                0,
            )
        };
        if mmap_ptr == libc::MAP_FAILED {
            return Err(GgufError::Io(io::Error::last_os_error().to_string()));
        }
        unsafe {
            libc::madvise(mmap_ptr, file_len, libc::MADV_RANDOM);
        }

        let page_size = unsafe {
            let ps = libc::sysconf(libc::_SC_PAGESIZE);
            if ps > 0 { ps as usize } else { 16384 }
        };

        Ok(Self {
            n_vocab,
            n_embd,
            ttype,
            row_bytes,
            data_offset,
            mmap_ptr,
            mmap_len: file_len,
            page_size,
        })
    }

    /// Advise the OS to release clean resident pages of the embedding mapping.
    pub fn trim(&self) {
        let base = self.mmap_ptr as usize;
        let page_mask = self.page_size - 1;
        let start = (self.data_offset + page_mask) & !page_mask;
        let end = (self.data_offset + self.n_vocab * self.row_bytes).min(self.mmap_len);
        if end > start {
            unsafe {
                libc::madvise((base + start) as *mut libc::c_void, end - start, libc::MADV_DONTNEED);
            }
        }
    }

    /// Dequantize embeddings `[L, n_embd]` in f32 for `token_ids` into `out`.
    pub fn lookup_into(&self, token_ids: &[u32], out: &mut [f32]) -> Result<(), GgufError> {
        let n = token_ids.len();
        if out.len() != n * self.n_embd {
            return Err(GgufError::Format("output buffer length mismatch".into()));
        }
        let bytes = unsafe { std::slice::from_raw_parts(self.mmap_ptr as *const u8, self.mmap_len) };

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
