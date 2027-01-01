//! Interleaved-row `mmap` Layer-0 PLE (`ZYPLE001`) reader and CPU gate evaluator.
//!
//! Design (RFC section 4.5):
//! - Read-only `mmap` with `MADV_RANDOM` so clean pages never enter `phys_footprint`.
//! - Per-row `f16` scale + `i8[head_dim]` values are interleaved in each row so each
//!   8-head lookup touches ~8 pages instead of 16.
//! - Batch lookups collect all `(head, bucket, batch_row)` requests, sort by file offset,
//!   coalesce pages, issue `madvise(MADV_WILLNEED)`, and dequantize into a reusable scratch
//!   buffer without mutating any mapped page.
//! - `trim()` issues `madvise(MADV_DONTNEED)` on the 16 KiB-aligned hash table region.
//! - Strict header/bounds validation verified by `#[cfg(kani)]` proof harnesses.

use std::ffi::c_void;
use std::fs::File;
use std::io;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
use std::path::Path;
use std::ptr;

#[cfg(windows)]
mod win32 {
    use std::ffi::c_void;

    pub type Handle = *mut c_void;
    pub const PAGE_READONLY: u32 = 0x02;
    pub const FILE_MAP_READ: u32 = 0x0004;

    extern "system" {
        pub fn CreateFileMappingW(
            hFile: Handle,
            lpFileMappingAttributes: *const c_void,
            flProtect: u32,
            dwMaximumSizeHigh: u32,
            dwMaximumSizeLow: u32,
            lpName: *const u16,
        ) -> Handle;

        pub fn MapViewOfFile(
            hFileMappingObject: Handle,
            dwDesiredAccess: u32,
            dwFileOffsetHigh: u32,
            dwFileOffsetLow: u32,
            dwNumberOfBytesToMap: usize,
        ) -> *mut c_void;

        pub fn UnmapViewOfFile(lpBaseAddress: *const c_void) -> i32;
        pub fn CloseHandle(hObject: Handle) -> i32;
    }
}

/// Cross-platform read-only file mapping (`mmap` on Unix, `MapViewOfFile` on Windows).
pub(crate) struct ReadOnlyMmap {
    ptr: *mut c_void,
    len: usize,
    page_size: usize,
}

// SAFETY: `ptr` is a read-only mapping owned exclusively by `ReadOnlyMmap` until Drop.
unsafe impl Send for ReadOnlyMmap {}
unsafe impl Sync for ReadOnlyMmap {}

impl Drop for ReadOnlyMmap {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            #[cfg(unix)]
            unsafe {
                libc::munmap(self.ptr.cast(), self.len);
            }
            #[cfg(windows)]
            unsafe {
                win32::UnmapViewOfFile(self.ptr as *const c_void);
            }
            self.ptr = ptr::null_mut();
            self.len = 0;
        }
    }
}

impl ReadOnlyMmap {
    #[cfg(unix)]
    pub(crate) fn from_file(file: &File, file_len: usize) -> io::Result<Self> {
        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                file_len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let page_size = unsafe {
            let ps = libc::sysconf(libc::_SC_PAGESIZE);
            if ps > 0 { ps as usize } else { 16384 }
        };
        Ok(Self {
            ptr: ptr.cast(),
            len: file_len,
            page_size,
        })
    }

    #[cfg(windows)]
    pub(crate) fn from_file(file: &File, file_len: usize) -> io::Result<Self> {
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
                return Err(io::Error::last_os_error());
            }
            let ptr = win32::MapViewOfFile(mapping, win32::FILE_MAP_READ, 0, 0, file_len);
            win32::CloseHandle(mapping);
            if ptr.is_null() {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                ptr,
                len: file_len,
                page_size: 4096,
            })
        }
    }

    #[inline]
    pub(crate) fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn page_size(&self) -> usize {
        self.page_size
    }

    pub(crate) fn advise_random(&self) {
        #[cfg(unix)]
        unsafe {
            libc::madvise(self.ptr.cast(), self.len, libc::MADV_RANDOM);
        }
    }

    pub(crate) fn advise_dontneed_range(&self, offset: usize, len: usize) {
        #[cfg(unix)]
        if offset < self.len && len > 0 {
            let clamped = len.min(self.len - offset);
            unsafe {
                let addr = (self.ptr as usize + offset) as *mut libc::c_void;
                libc::madvise(addr, clamped, libc::MADV_DONTNEED);
            }
        }
        #[cfg(not(unix))]
        let _ = (offset, len);
    }

    pub(crate) fn advise_willneed_range(&self, offset: usize, len: usize) {
        #[cfg(unix)]
        if offset < self.len && len > 0 {
            let clamped = len.min(self.len - offset);
            unsafe {
                let addr = (self.ptr as usize + offset) as *mut libc::c_void;
                libc::madvise(addr, clamped, libc::MADV_WILLNEED);
            }
        }
        #[cfg(not(unix))]
        let _ = (offset, len);
    }
}

pub const ZYPLE_MAGIC: [u8; 8] = *b"ZYPLE001";
pub const ZYPLE_VERSION: u32 = 1;
pub const ZYPLE_HEADER_SIZE: usize = 128;
pub const ZYPLE_MAX_HEADS: usize = 64;
pub const ZYPLE_MAX_HEAD_DIM: usize = 256;
pub const ZYPLE_MAX_HIDDEN_DIM: usize = 8192;
pub const ZYPLE_MAX_GATE_DIM: usize = 1024;
pub const ZYPLE_MAX_BUCKETS: usize = 1 << 24;

// Fixed 64-bit primes & seeds shared bit-identically with zhiyin/lm.py & zhiyin/llama_lm.py.
const PLE_P1: i64 = 0x9E37_79B1_85EB_CA87_u64 as i64;
const PLE_P2: i64 = 0xC2B2_AE3D_27D4_EB4F_u64 as i64;
const PLE_P3: i64 = 0x1656_67B1_9E37_79F9_u64 as i64;
const PLE_MASK63: i64 = 0x7FFF_FFFF_FFFF_FFFF_i64;
const PLE_SEEDS: [i64; 8] = [
    0x243F_6A88_85A3_08D3_u64 as i64,
    0x1319_8A2E_0370_7344_u64 as i64,
    0xA409_3822_299F_31D0_u64 as i64,
    0x082E_FA98_EC4E_6C89_u64 as i64,
    0x4528_21E6_38D0_1377_u64 as i64,
    0xBE54_66CF_34E9_0C6C_u64 as i64,
    0xC0AC_29B7_C97C_50DD_u64 as i64,
    0x3F84_D5B5_B547_0917_u64 as i64,
];

/// Exact IEEE-754 binary16 (`u16`) to `f32` conversion (no external crate).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f32_exp = ((e + 127) as u32) << 23;
            f32::from_bits(sign | f32_exp | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        let f32_exp = (exp + (127 - 15)) << 23;
        f32::from_bits(sign | f32_exp | (mant << 13))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PleError {
    Io(String),
    InvalidHeader(&'static str),
}

impl std::fmt::Display for PleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PleError::Io(s) => write!(f, "PLE I/O error: {}", s),
            PleError::InvalidHeader(s) => write!(f, "Invalid ZYPLE001 header: {}", s),
        }
    }
}

impl std::error::Error for PleError {}

impl From<io::Error> for PleError {
    fn from(e: io::Error) -> Self {
        PleError::Io(e.to_string())
    }
}

/// Validated `ZYPLE001` file header.
#[derive(Debug, Clone, Copy)]
pub struct PleHeader {
    pub version: u32,
    pub flags: u32,
    pub buckets: u32,
    pub h2: u32,
    pub h3: u32,
    pub head_dim: u32,
    pub hidden_dim: u32,
    pub gate_dim: u32,
    pub row_stride: u32,
    pub rms_norm_eps: f32,
    pub res_scale: f32,
    pub proj_offset: u64,
    pub tables_offset: u64,
    pub total_size: u64,
}

#[inline]
pub(crate) fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
pub(crate) fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline]
fn read_f32_le(buf: &[u8], off: usize) -> f32 {
    f32::from_bits(read_u32_le(buf, off))
}

impl PleHeader {
    /// Parse and strictly validate a 128-byte `ZYPLE001` header against `file_len`.
    /// All arithmetic uses checked operations so malformed files can never overflow or OOB.
    pub fn parse_and_validate(buf: &[u8], file_len: usize) -> Result<Self, PleError> {
        if buf.len() < ZYPLE_HEADER_SIZE || file_len < ZYPLE_HEADER_SIZE {
            return Err(PleError::InvalidHeader("file smaller than 128-byte header"));
        }
        if buf[0..8] != ZYPLE_MAGIC {
            return Err(PleError::InvalidHeader("bad magic (expected ZYPLE001)"));
        }
        let version = read_u32_le(buf, 8);
        if version != ZYPLE_VERSION {
            return Err(PleError::InvalidHeader("unsupported version"));
        }
        let flags = read_u32_le(buf, 12);
        if flags != 0 {
            return Err(PleError::InvalidHeader("unsupported flags"));
        }
        let buckets = read_u32_le(buf, 16);
        let h2 = read_u32_le(buf, 20);
        let h3 = read_u32_le(buf, 24);
        let head_dim = read_u32_le(buf, 28);
        let hidden_dim = read_u32_le(buf, 32);
        let gate_dim = read_u32_le(buf, 36);
        let row_stride = read_u32_le(buf, 40);
        let rms_norm_eps = read_f32_le(buf, 44);
        let res_scale = read_f32_le(buf, 48);
        let proj_offset = read_u64_le(buf, 56);
        let tables_offset = read_u64_le(buf, 64);
        let total_size = read_u64_le(buf, 72);

        if buckets < 2 || (buckets as usize) > ZYPLE_MAX_BUCKETS {
            return Err(PleError::InvalidHeader("buckets out of range"));
        }
        let n_heads = (h2 as usize)
            .checked_add(h3 as usize)
            .ok_or(PleError::InvalidHeader("head count overflow"))?;
        if n_heads == 0 || n_heads > ZYPLE_MAX_HEADS || n_heads > PLE_SEEDS.len() {
            return Err(PleError::InvalidHeader("head count out of range"));
        }
        if head_dim == 0 || (head_dim as usize) > ZYPLE_MAX_HEAD_DIM {
            return Err(PleError::InvalidHeader("head_dim out of range"));
        }
        if hidden_dim == 0 || (hidden_dim as usize) > ZYPLE_MAX_HIDDEN_DIM {
            return Err(PleError::InvalidHeader("hidden_dim out of range"));
        }
        if gate_dim == 0 || (gate_dim as usize) > ZYPLE_MAX_GATE_DIM {
            return Err(PleError::InvalidHeader("gate_dim out of range"));
        }
        let min_stride = (head_dim as usize)
            .checked_add(2)
            .ok_or(PleError::InvalidHeader("row_stride overflow"))?;
        if (row_stride as usize) < min_stride || (row_stride as usize) > ZYPLE_MAX_HEAD_DIM + 16 {
            return Err(PleError::InvalidHeader("row_stride out of range"));
        }
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 || !res_scale.is_finite() {
            return Err(PleError::InvalidHeader("non-finite norm eps or res_scale"));
        }

        let proj_off = usize::try_from(proj_offset)
            .map_err(|_| PleError::InvalidHeader("proj_offset exceeds usize"))?;
        let tables_off = usize::try_from(tables_offset)
            .map_err(|_| PleError::InvalidHeader("tables_offset exceeds usize"))?;
        let total_sz = usize::try_from(total_size)
            .map_err(|_| PleError::InvalidHeader("total_size exceeds usize"))?;

        if proj_off < ZYPLE_HEADER_SIZE || proj_off > tables_off {
            return Err(PleError::InvalidHeader("invalid proj_offset"));
        }
        if total_sz > file_len {
            return Err(PleError::InvalidHeader("total_size exceeds file length"));
        }

        let ple_dim = n_heads
            .checked_mul(head_dim as usize)
            .ok_or(PleError::InvalidHeader("ple_dim overflow"))?;
        let proj_bytes = Self::proj_section_size(gate_dim as usize, hidden_dim as usize, ple_dim)
            .ok_or(PleError::InvalidHeader("proj section size overflow"))?;
        let proj_end = proj_off
            .checked_add(proj_bytes)
            .ok_or(PleError::InvalidHeader("proj_end overflow"))?;
        if proj_end > tables_off {
            return Err(PleError::InvalidHeader("proj section overlaps tables"));
        }

        let total_rows = n_heads
            .checked_mul(buckets as usize)
            .ok_or(PleError::InvalidHeader("total_rows overflow"))?;
        let tables_bytes = total_rows
            .checked_mul(row_stride as usize)
            .ok_or(PleError::InvalidHeader("tables_bytes overflow"))?;
        let tables_end = tables_off
            .checked_add(tables_bytes)
            .ok_or(PleError::InvalidHeader("tables_end overflow"))?;
        if tables_end > total_sz {
            return Err(PleError::InvalidHeader("tables extend past total_size"));
        }

        Ok(Self {
            version,
            flags,
            buckets,
            h2,
            h3,
            head_dim,
            hidden_dim,
            gate_dim,
            row_stride,
            rms_norm_eps,
            res_scale,
            proj_offset,
            tables_offset,
            total_size,
        })
    }

    #[inline]
    pub fn total_heads(&self) -> usize {
        (self.h2 as usize) + (self.h3 as usize)
    }

    #[inline]
    pub fn ple_dim(&self) -> usize {
        self.total_heads() * (self.head_dim as usize)
    }

    /// Exact size in bytes of the projection + norm weights section.
    pub fn proj_section_size(gate_dim: usize, hidden_dim: usize, ple_dim: usize) -> Option<usize> {
        let w_q = gate_dim.checked_mul(hidden_dim)?.checked_mul(2)?;
        let w_k = gate_dim.checked_mul(ple_dim)?.checked_mul(2)?;
        let w_v = hidden_dim.checked_mul(ple_dim)?.checked_mul(2)?;
        let half_bytes = w_q.checked_add(w_k)?.checked_add(w_v)?;
        let aligned_half = (half_bytes.checked_add(3)?) & !3usize;
        let norms = gate_dim.checked_mul(4)?.checked_mul(2)?;
        aligned_half.checked_add(norms)
    }

    /// Checked byte offset of `(head, bucket)` inside the mapped file.
    #[inline]
    pub fn row_offset(&self, head: usize, bucket: u32) -> Option<usize> {
        if head >= self.total_heads() || bucket >= self.buckets {
            return None;
        }
        let row_idx = head.checked_mul(self.buckets as usize)?.checked_add(bucket as usize)?;
        let rel = row_idx.checked_mul(self.row_stride as usize)?;
        let off = (self.tables_offset as usize).checked_add(rel)?;
        let end = off.checked_add(self.row_stride as usize)?;
        if end <= (self.total_size as usize) {
            Some(off)
        } else {
            None
        }
    }
}

/// Bit-identical 2-gram hash bucket matching `zhiyin/llama_lm.py` (`_ple_lookup_np`).
#[inline]
pub fn hash_2gram_bucket(t0: i64, t1: i64, has_p: bool, head: usize, buckets: u32) -> u32 {
    if !has_p || buckets < 2 {
        return 0;
    }
    let seed = PLE_SEEDS[head % PLE_SEEDS.len()];
    let mut h = t1.wrapping_mul(PLE_P1) ^ t0.wrapping_mul(PLE_P2) ^ seed;
    h ^= h >> 33; // Arithmetic right shift on signed i64 (matches NumPy np.int64 >> 33)
    let mod_v = (buckets as i64) - 1;
    (((h & PLE_MASK63) % mod_v) + 1) as u32
}

/// Bit-identical 3-gram hash bucket matching `zhiyin/llama_lm.py` (`_ple_lookup_np`).
#[inline]
pub fn hash_3gram_bucket(t0: i64, t1: i64, t2: i64, has_gp: bool, head: usize, buckets: u32) -> u32 {
    if !has_gp || buckets < 2 {
        return 0;
    }
    let seed = PLE_SEEDS[head % PLE_SEEDS.len()];
    let mut h = t2.wrapping_mul(PLE_P1) ^ t1.wrapping_mul(PLE_P2) ^ t0.wrapping_mul(PLE_P3) ^ seed;
    h ^= h >> 33;
    let mod_v = (buckets as i64) - 1;
    (((h & PLE_MASK63) % mod_v) + 1) as u32
}

/// Read-only `mmap` wrapper over a `ZYPLE001` file plus pre-converted small projection matrices.
pub struct PleTable {
    header: PleHeader,
    mmap: ReadOnlyMmap,
    // Small projection matrices stored as f32 (total ~450 KB for Tone, ~1.1 MB for Motif).
    w_q: Vec<f32>, // [gate_dim, hidden_dim]
    w_k: Vec<f32>, // [gate_dim, ple_dim]
    w_v: Vec<f32>, // [hidden_dim, ple_dim]
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    gate_scale: f32,
}

impl PleTable {
    /// Open and `mmap` a `ZYPLE001` file read-only with `MADV_RANDOM`.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, PleError> {
        let file = File::open(path)?;
        let file_len = usize::try_from(file.metadata()?.len())
            .map_err(|_| PleError::InvalidHeader("file too large for address space"))?;
        if file_len < ZYPLE_HEADER_SIZE {
            return Err(PleError::InvalidHeader("file smaller than header"));
        }

        let mmap = ReadOnlyMmap::from_file(&file, file_len)?;
        // Advise random access on the whole mapping so the OS never speculatively readaheads
        // adjacent hash buckets into resident memory.
        mmap.advise_random();

        let slice = mmap.as_bytes();
        let header = PleHeader::parse_and_validate(slice, file_len)?;

        let gate_dim = header.gate_dim as usize;
        let hidden_dim = header.hidden_dim as usize;
        let ple_dim = header.ple_dim();

        // Parse projection matrices once into compact f32 buffers.
        let mut cursor = header.proj_offset as usize;
        let read_f16_vec = |cur: &mut usize, count: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                let bits = u16::from_le_bytes([slice[*cur], slice[*cur + 1]]);
                *cur += 2;
                out.push(f16_to_f32(bits));
            }
            out
        };

        let w_q = read_f16_vec(&mut cursor, gate_dim * hidden_dim);
        let w_k = read_f16_vec(&mut cursor, gate_dim * ple_dim);
        let w_v = read_f16_vec(&mut cursor, hidden_dim * ple_dim);
        let rel = cursor - (header.proj_offset as usize);
        let pad = (4 - (rel % 4)) % 4;
        cursor += pad;

        let read_f32_vec = |cur: &mut usize, count: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(read_f32_le(slice, *cur));
                *cur += 4;
            }
            out
        };
        let q_norm = read_f32_vec(&mut cursor, gate_dim);
        let k_norm = read_f32_vec(&mut cursor, gate_dim);

        let page_size = mmap.page_size();

        // Release header/projection pages from page cache now that weights are in RAM.
        let proj_page_end = (header.tables_offset as usize) & !(page_size - 1);
        if proj_page_end >= page_size {
            mmap.advise_dontneed_range(0, proj_page_end);
        }

        let gate_scale = (gate_dim as f32).powf(-0.5);

        Ok(Self {
            header,
            mmap,
            w_q,
            w_k,
            w_v,
            q_norm,
            k_norm,
            gate_scale,
        })
    }

    #[inline]
    pub fn header(&self) -> &PleHeader {
        &self.header
    }

    #[inline]
    pub fn hidden_dim(&self) -> usize {
        self.header.hidden_dim as usize
    }

    #[inline]
    pub fn ple_dim(&self) -> usize {
        self.header.ple_dim()
    }

    #[inline]
    fn mapped_bytes(&self) -> &[u8] {
        self.mmap.as_bytes()
    }

    /// Advise the OS to drop clean resident pages for the hash tables region (`MADV_DONTNEED`).
    pub fn trim(&self) {
        let tables_off = self.header.tables_offset as usize;
        let page_mask = self.mmap.page_size() - 1;
        let start_off = (tables_off + page_mask) & !page_mask;
        if start_off < self.mmap.len() {
            self.mmap
                .advise_dontneed_range(start_off, self.mmap.len() - start_off);
        }
    }

    /// Batch multi-head 2-gram + 3-gram PLE lookup (`[L, ple_dim]` f32).
    ///
    /// Collects all `(offset, batch_row, head)` accesses, sorts by file offset,
    /// coalesces pages and issues `madvise(MADV_WILLNEED)` before dequantizing into `out`.
    pub fn lookup_batch(
        &self,
        t0: &[i64],
        t1: &[i64],
        t2: &[i64],
        has_p: &[bool],
        has_gp: &[bool],
        out: &mut [f32],
    ) {
        let batch_len = t0.len();
        debug_assert_eq!(t1.len(), batch_len);
        debug_assert_eq!(t2.len(), batch_len);
        debug_assert_eq!(has_p.len(), batch_len);
        debug_assert_eq!(has_gp.len(), batch_len);

        let h2 = self.header.h2 as usize;
        let h3 = self.header.h3 as usize;
        let n_heads = h2 + h3;
        let head_dim = self.header.head_dim as usize;
        let ple_dim = n_heads * head_dim;
        let buckets = self.header.buckets;
        debug_assert_eq!(out.len(), batch_len * ple_dim);

        if batch_len == 0 {
            return;
        }

        // Collect all (file_offset, batch_idx, head_idx) triples.
        let mut reqs: Vec<(usize, usize, usize)> = Vec::with_capacity(batch_len * n_heads);
        for i in 0..batch_len {
            let a0 = t0[i];
            let a1 = t1[i];
            let a2 = t2[i];
            let hp = has_p[i];
            let hgp = has_gp[i];
            for k in 0..h2 {
                let b = hash_2gram_bucket(a0, a1, hp, k, buckets);
                if let Some(off) = self.header.row_offset(k, b) {
                    reqs.push((off, i, k));
                }
            }
            for k in 0..h3 {
                let head = h2 + k;
                let b = hash_3gram_bucket(a0, a1, a2, hgp, head, buckets);
                if let Some(off) = self.header.row_offset(head, b) {
                    reqs.push((off, i, head));
                }
            }
        }

        // Sort by file offset for sequential page fault order and clean MADV_WILLNEED coalescing.
        reqs.sort_unstable_by_key(|r| r.0);

        // Coalesce touched pages and issue MADV_WILLNEED for batches with multiple lookups.
        let page_size = self.mmap.page_size();
        let row_stride = self.header.row_stride as usize;
        let mmap_len = self.mmap.len();
        if reqs.len() > 1 {
            let mut cur_start: Option<usize> = None;
            let mut cur_end: usize = 0;
            for &(off, _, _) in &reqs {
                let p_start = off & !(page_size - 1);
                let p_end = (off + row_stride + page_size - 1) & !(page_size - 1);
                match cur_start {
                    None => {
                        cur_start = Some(p_start);
                        cur_end = p_end;
                    }
                    Some(_s) if p_start <= cur_end => {
                        if p_end > cur_end {
                            cur_end = p_end;
                        }
                    }
                    Some(s) => {
                        let clamped_end = cur_end.min(mmap_len);
                        if clamped_end > s {
                            self.mmap.advise_willneed_range(s, clamped_end - s);
                        }
                        cur_start = Some(p_start);
                        cur_end = p_end;
                    }
                }
            }
            if let Some(s) = cur_start {
                let clamped_end = cur_end.min(mmap_len);
                if clamped_end > s {
                    self.mmap.advise_willneed_range(s, clamped_end - s);
                }
            }
        }

        let bytes = self.mapped_bytes();
        for &(off, i, head) in &reqs {
            let scale_bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
            let scale = f16_to_f32(scale_bits);
            let q_slice = &bytes[off + 2..off + 2 + head_dim];
            let dst = &mut out[i * ple_dim + head * head_dim..i * ple_dim + (head + 1) * head_dim];
            for d in 0..head_dim {
                dst[d] = (q_slice[d] as i8 as f32) * scale;
            }
        }
    }

    /// Compute gated Layer-0 PLE embeddings `out[L, D] = h + res_scale * (gate * v)`
    /// matching `zhiyin/llama_lm.py::_ple_compute_embd` in f32.
    pub fn compute_embd(
        &self,
        h: &[f32],
        t0: &[i64],
        t1: &[i64],
        t2: &[i64],
        has_p: &[bool],
        has_gp: &[bool],
        out: &mut [f32],
    ) {
        let batch_len = t0.len();
        let hidden_dim = self.hidden_dim();
        let ple_dim = self.ple_dim();
        let gate_dim = self.header.gate_dim as usize;
        let eps = self.header.rms_norm_eps;
        let res_scale = self.header.res_scale;

        debug_assert_eq!(h.len(), batch_len * hidden_dim);
        debug_assert_eq!(out.len(), batch_len * hidden_dim);

        if batch_len == 0 {
            return;
        }

        let mut e_buf = vec![0.0f32; batch_len * ple_dim];
        self.lookup_batch(t0, t1, t2, has_p, has_gp, &mut e_buf);

        let mut q_buf = vec![0.0f32; gate_dim];
        let mut k_buf = vec![0.0f32; gate_dim];
        let inv_gate_dim = 1.0f32 / (gate_dim as f32);

        for i in 0..batch_len {
            let h_row = &h[i * hidden_dim..(i + 1) * hidden_dim];
            let e_row = &e_buf[i * ple_dim..(i + 1) * ple_dim];
            let out_row = &mut out[i * hidden_dim..(i + 1) * hidden_dim];

            // q = h_row @ w_q.T  (w_q is [gate_dim, hidden_dim])
            let mut q_sq_sum = 0.0f32;
            for g in 0..gate_dim {
                let w_row = &self.w_q[g * hidden_dim..(g + 1) * hidden_dim];
                let mut acc = 0.0f32;
                for d in 0..hidden_dim {
                    acc += h_row[d] * w_row[d];
                }
                q_buf[g] = acc;
                q_sq_sum += acc * acc;
            }
            let q_inv_rms = 1.0f32 / (q_sq_sum * inv_gate_dim + eps).sqrt();

            // k = e_row @ w_k.T  (w_k is [gate_dim, ple_dim])
            let mut k_sq_sum = 0.0f32;
            for g in 0..gate_dim {
                let w_row = &self.w_k[g * ple_dim..(g + 1) * ple_dim];
                let mut acc = 0.0f32;
                for p in 0..ple_dim {
                    acc += e_row[p] * w_row[p];
                }
                k_buf[g] = acc;
                k_sq_sum += acc * acc;
            }
            let k_inv_rms = 1.0f32 / (k_sq_sum * inv_gate_dim + eps).sqrt();

            let mut dot = 0.0f32;
            for g in 0..gate_dim {
                let qn = q_buf[g] * q_inv_rms * self.q_norm[g];
                let kn = k_buf[g] * k_inv_rms * self.k_norm[g];
                dot += qn * kn;
            }
            let scaled_dot = (dot * self.gate_scale).clamp(-40.0, 40.0);
            let gate = 1.0f32 / (1.0f32 + (-scaled_dot).exp());
            let factor = res_scale * gate;

            // out_row = h_row + (res_scale * gate) * (e_row @ w_v.T)
            // w_v is [hidden_dim, ple_dim]
            for d in 0..hidden_dim {
                let w_row = &self.w_v[d * ple_dim..(d + 1) * ple_dim];
                let mut v = 0.0f32;
                for p in 0..ple_dim {
                    v += e_row[p] * w_row[p];
                }
                out_row[d] = h_row[d] + factor * v;
            }
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Prove that `PleHeader::parse_and_validate` never panics on arbitrary raw bytes
    /// and `file_len`, and enforces all structural bounds whenever it returns `Ok`.
    #[kani::proof]
    fn proof_parse_header_never_panics() {
        let mut raw = [0u8; ZYPLE_HEADER_SIZE];
        raw[0..8].copy_from_slice(&ZYPLE_MAGIC);
        raw[8..12].copy_from_slice(&ZYPLE_VERSION.to_le_bytes());
        raw[12..16].copy_from_slice(&0u32.to_le_bytes());

        let buckets: u32 = kani::any();
        let h2: u32 = kani::any();
        let h3: u32 = kani::any();
        let head_dim: u32 = kani::any();
        let hidden_dim: u32 = kani::any();
        let gate_dim: u32 = kani::any();
        let row_stride: u32 = kani::any();
        let proj_offset: u64 = kani::any();
        let tables_offset: u64 = kani::any();
        let total_size: u64 = kani::any();
        let file_len: usize = kani::any();

        // Constrain symbolic dimensions to realistic bit-widths so CBMC finishes in seconds
        // while still covering out-of-range rejection and overflow edges.
        kani::assume(buckets <= 262_144 || buckets == u32::MAX);
        kani::assume(h2 <= 16 && h3 <= 16);
        kani::assume(head_dim <= 64);
        kani::assume(hidden_dim <= 1024);
        kani::assume(gate_dim <= 256);
        kani::assume(row_stride <= 80);

        raw[16..20].copy_from_slice(&buckets.to_le_bytes());
        raw[20..24].copy_from_slice(&h2.to_le_bytes());
        raw[24..28].copy_from_slice(&h3.to_le_bytes());
        raw[28..32].copy_from_slice(&head_dim.to_le_bytes());
        raw[32..36].copy_from_slice(&hidden_dim.to_le_bytes());
        raw[36..40].copy_from_slice(&gate_dim.to_le_bytes());
        raw[40..44].copy_from_slice(&row_stride.to_le_bytes());
        raw[44..48].copy_from_slice(&1e-6f32.to_le_bytes());
        raw[48..52].copy_from_slice(&0.1f32.to_le_bytes());
        raw[56..64].copy_from_slice(&proj_offset.to_le_bytes());
        raw[64..72].copy_from_slice(&tables_offset.to_le_bytes());
        raw[72..80].copy_from_slice(&total_size.to_le_bytes());

        if let Ok(hdr) = PleHeader::parse_and_validate(&raw, file_len) {
            assert!(hdr.buckets >= 2);
            assert!(hdr.total_heads() >= 1 && hdr.total_heads() <= PLE_SEEDS.len());
            assert!((hdr.row_stride as usize) >= 2 + (hdr.head_dim as usize));
            assert!(hdr.proj_offset as usize >= ZYPLE_HEADER_SIZE);
            assert!(hdr.proj_offset <= hdr.tables_offset);
            assert!(hdr.tables_offset <= hdr.total_size);
            assert!((hdr.total_size as usize) <= file_len);
        }
    }

    /// Prove that `PleHeader::row_offset(head, bucket)` never overflows and always yields
    /// an in-bounds slice `[off .. off + row_stride]` within `[tables_offset, total_size]`,
    /// for both Tone-30M (18B rows) and Motif-0.1B (26B rows) and arbitrary out-of-bounds indices.
    #[kani::proof]
    fn proof_row_offset_bounds_and_no_overflow() {
        let is_motif: bool = kani::any();
        let (head_dim, hidden_dim, row_stride, tables_offset): (u32, u32, u32, u64) = if is_motif {
            (24, 768, 26, 557_056)
        } else {
            (16, 384, 18, 245_760)
        };
        let buckets: u32 = 262_144;
        let h2: u32 = 4;
        let h3: u32 = 4;
        let total_size = tables_offset + (8u64 * (buckets as u64) * (row_stride as u64));
        let hdr = PleHeader {
            version: ZYPLE_VERSION,
            flags: 0,
            buckets,
            h2,
            h3,
            head_dim,
            hidden_dim,
            gate_dim: 128,
            row_stride,
            rms_norm_eps: 1e-6,
            res_scale: 0.11,
            proj_offset: ZYPLE_HEADER_SIZE as u64,
            tables_offset,
            total_size,
        };

        let head: usize = kani::any();
        let bucket: u32 = kani::any();
        match hdr.row_offset(head, bucket) {
            Some(off) => {
                assert!(head < 8);
                assert!(bucket < buckets);
                assert!(off >= tables_offset as usize);
                let end = off
                    .checked_add(row_stride as usize)
                    .expect("row end must not overflow");
                assert!(end <= total_size as usize);
                assert!(off + 2 + (head_dim as usize) <= end);
            }
            None => {
                assert!(head >= 8 || bucket >= buckets);
            }
        }
    }

    /// Prove that 2-gram and 3-gram hash functions never panic or divide by zero,
    /// and always return a bucket index strictly less than `buckets` across both
    /// the production 262,144-bucket table size and arbitrary small table sizes.
    #[kani::proof]
    fn proof_hash_buckets_always_in_bounds() {
        let t0: i64 = kani::any();
        let t1: i64 = kani::any();
        let t2: i64 = kani::any();
        let has_p: bool = kani::any();
        let has_gp: bool = kani::any();
        let head: usize = kani::any();
        let use_prod: bool = kani::any();
        let small_b: u32 = kani::any();
        kani::assume(head < PLE_SEEDS.len());
        kani::assume(small_b >= 2 && small_b <= 32);
        let buckets: u32 = if use_prod { 262_144 } else { small_b };

        let b2 = hash_2gram_bucket(t0, t1, has_p, head, buckets);
        let b3 = hash_3gram_bucket(t0, t1, t2, has_gp, head, buckets);
        assert!(b2 < buckets);
        assert!(b3 < buckets);
        if !has_p {
            assert_eq!(b2, 0);
        } else {
            assert!(b2 >= 1);
        }
        if !has_gp {
            assert_eq!(b3, 0);
        } else {
            assert!(b3 >= 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f16_to_f32_edge_cases() {
        assert_eq!(f16_to_f32(0x0000), 0.0f32);
        assert!(f16_to_f32(0x8000).is_sign_negative() && f16_to_f32(0x8000) == 0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0f32);
        assert_eq!(f16_to_f32(0xBC00), -1.0f32);
        assert_eq!(f16_to_f32(0x4000), 2.0f32);
        assert!((f16_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-12);
        assert!((f16_to_f32(0x03FF) - (1023.0 / 1024.0) * 2.0f32.powi(-14)).abs() < 1e-12);
        assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00).is_sign_positive());
        assert!(f16_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn test_header_rejects_bad_magic_and_truncation() {
        let bad = [0u8; ZYPLE_HEADER_SIZE];
        assert!(PleHeader::parse_and_validate(&bad, ZYPLE_HEADER_SIZE).is_err());
        assert!(PleHeader::parse_and_validate(&bad[..16], 16).is_err());
    }

    #[test]
    fn test_hash_determinism() {
        let b2 = hash_2gram_bucket(1134, 423, true, 0, 262144);
        assert!(b2 >= 1 && b2 < 262144);
        let b3 = hash_3gram_bucket(642, 423, 1134, true, 4, 262144);
        assert!(b3 >= 1 && b3 < 262144);
        assert_eq!(hash_2gram_bucket(1134, 423, false, 0, 262144), 0);
        assert_eq!(hash_3gram_bucket(642, 423, 1134, false, 4, 262144), 0);
    }
}
