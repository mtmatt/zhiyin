//! Minimal reader for NumPy `.npz` archives (ZIP of `.npy`), stored or deflated.
//!
//! Covers what `np.savez` / `np.savez_compressed` write for small arrays: no
//! ZIP64 sizes, little-endian C-order arrays. Everything else is an error, and
//! each member's CRC-32 is checked.

use std::collections::HashMap;

/// Refuse archives whose members claim more than this together (the real ones: ~40 KB).
const MAX_TOTAL_BYTES: usize = 64 << 20;

/// One array: its NumPy dtype string (e.g. `<f8`), shape, and raw C-order data.
#[derive(Debug, Clone, PartialEq)]
pub struct NpyArray {
    pub descr: String,
    pub shape: Vec<usize>,
    data: Vec<u8>,
}

impl NpyArray {
    /// The values as `f32` (`astype(np.float32)`).
    pub fn to_f32(&self) -> Result<Vec<f32>, String> {
        match self.descr.as_str() {
            "<f4" => Ok(self.values(f32::from_le_bytes)),
            "<f8" => Ok(self.values(|b| f64::from_le_bytes(b) as f32)),
            other => Err(format!("expected a float array, got dtype {other}")),
        }
    }

    /// The values as `i32` (`astype(np.int32)`).
    pub fn to_i32(&self) -> Result<Vec<i32>, String> {
        match self.descr.as_str() {
            "<i4" => Ok(self.values(i32::from_le_bytes)),
            "<i8" => Ok(self.values(|b| i64::from_le_bytes(b) as i32)),
            other => Err(format!("expected an integer array, got dtype {other}")),
        }
    }

    fn values<const N: usize, T>(&self, decode: impl Fn([u8; N]) -> T) -> Vec<T> {
        self.data
            .chunks_exact(N)
            .map(|chunk| decode(chunk.try_into().expect("chunks_exact yields N bytes")))
            .collect()
    }
}

/// Every array in the archive, by name (without the `.npy` suffix).
pub fn read_npz(bytes: &[u8]) -> Result<HashMap<String, NpyArray>, String> {
    let mut arrays = HashMap::new();
    for (name, content) in read_zip(bytes)? {
        let array = parse_npy(&content).map_err(|e| format!("{name}: {e}"))?;
        let key = name.strip_suffix(".npy").unwrap_or(&name).to_string();
        arrays.insert(key, array);
    }
    Ok(arrays)
}

// ---------------------------------------------------------------- ZIP

fn slice(bytes: &[u8], at: usize, len: usize) -> Result<&[u8], String> {
    at.checked_add(len)
        .and_then(|end| bytes.get(at..end))
        .ok_or_else(|| "truncated archive".to_string())
}

fn u16_at(bytes: &[u8], at: usize) -> Result<usize, String> {
    let b = slice(bytes, at, 2)?;
    Ok(u16::from_le_bytes([b[0], b[1]]) as usize)
}

fn u32_at(bytes: &[u8], at: usize) -> Result<u32, String> {
    let b = slice(bytes, at, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_zip(bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>, String> {
    const END_SIGNATURE: &[u8] = b"PK\x05\x06";
    const CENTRAL_SIGNATURE: &[u8] = b"PK\x01\x02";
    const LOCAL_SIGNATURE: &[u8] = b"PK\x03\x04";

    let end = bytes
        .windows(4)
        .rposition(|w| w == END_SIGNATURE)
        .ok_or("not a ZIP archive")?;
    let count = u16_at(bytes, end + 10)?;
    let mut at = u32_at(bytes, end + 16)? as usize;

    let mut members = Vec::with_capacity(count);
    let mut total = 0_usize;
    for _ in 0..count {
        if slice(bytes, at, 4)? != CENTRAL_SIGNATURE {
            return Err("bad central directory entry".to_string());
        }
        let method = u16_at(bytes, at + 10)?;
        let crc = u32_at(bytes, at + 16)?;
        let packed_len = u32_at(bytes, at + 20)? as usize;
        let len = u32_at(bytes, at + 24)? as usize;
        let name_len = u16_at(bytes, at + 28)?;
        let extra_len = u16_at(bytes, at + 30)?;
        let comment_len = u16_at(bytes, at + 32)?;
        let local = u32_at(bytes, at + 42)? as usize;
        let name = String::from_utf8_lossy(slice(bytes, at + 46, name_len)?).into_owned();
        at += 46 + name_len + extra_len + comment_len;

        total = total.saturating_add(len);
        if total > MAX_TOTAL_BYTES {
            return Err(format!("{name}: archive too large ({total} bytes so far)"));
        }
        if slice(bytes, local, 4)? != LOCAL_SIGNATURE {
            return Err(format!("{name}: bad local header"));
        }
        // The local header's own name and extra lengths differ from the directory's.
        let start = local + 30 + u16_at(bytes, local + 26)? + u16_at(bytes, local + 28)?;
        let packed = slice(bytes, start, packed_len)?;
        let content = match method {
            0 => packed.to_vec(),
            8 => inflate(packed, len).map_err(|e| format!("{name}: {e}"))?,
            other => return Err(format!("{name}: unsupported compression method {other}")),
        };
        if content.len() != len || crc32(&content) != crc {
            return Err(format!("{name}: corrupt data"));
        }
        members.push((name, content));
    }
    Ok(members)
}

fn crc32(data: &[u8]) -> u32 {
    !data.iter().fold(u32::MAX, |crc, &byte| {
        (0..8).fold(crc ^ byte as u32, |c, _| {
            (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg())
        })
    })
}

// ---------------------------------------------------------------- DEFLATE (RFC 1951)

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DISTANCE_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
/// The order in which a dynamic block lists its code-length code lengths.
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];
const MAX_CODE_BITS: usize = 15;

struct BitReader<'a> {
    data: &'a [u8],
    /// Position of the next bit; each byte is read from its lowest bit.
    bit: usize,
}

impl BitReader<'_> {
    fn bits(&mut self, count: u8) -> Result<usize, String> {
        let mut value = 0;
        for i in 0..count {
            let byte = *self
                .data
                .get(self.bit / 8)
                .ok_or("truncated deflate data")?;
            value |= ((byte >> (self.bit % 8)) as usize & 1) << i;
            self.bit += 1;
        }
        Ok(value)
    }

    fn align_to_byte(&mut self) {
        self.bit = self.bit.next_multiple_of(8);
    }
}

/// A canonical Huffman code: how many codes each length has, and the symbols
/// in code order.
struct Huffman {
    counts: [usize; MAX_CODE_BITS + 1],
    symbols: Vec<usize>,
}

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0; MAX_CODE_BITS + 1];
        for &len in lengths {
            counts[len as usize] += 1;
        }
        counts[0] = 0;
        let mut left = 1_usize;
        for &count in &counts[1..] {
            left = (left * 2)
                .checked_sub(count)
                .ok_or("over-subscribed Huffman code")?;
        }
        let mut symbols: Vec<usize> = (0..lengths.len()).filter(|&s| lengths[s] > 0).collect();
        symbols.sort_by_key(|&s| lengths[s]); // stable: by symbol within a length
        Ok(Self { counts, symbols })
    }

    fn decode(&self, reader: &mut BitReader) -> Result<usize, String> {
        let (mut code, mut first, mut index) = (0, 0, 0);
        for &count in &self.counts[1..] {
            code |= reader.bits(1)?;
            if code < first + count {
                return Ok(self.symbols[index + code - first]);
            }
            index += count;
            first = (first + count) * 2;
            code *= 2;
        }
        Err("invalid Huffman code".to_string())
    }
}

/// Decompress a raw deflate stream that holds at most `max_len` bytes.
fn inflate(data: &[u8], max_len: usize) -> Result<Vec<u8>, String> {
    let mut reader = BitReader { data, bit: 0 };
    let mut out = Vec::with_capacity(max_len);
    loop {
        let is_last = reader.bits(1)? == 1;
        match reader.bits(2)? {
            0 => {
                reader.align_to_byte();
                let len = reader.bits(16)?;
                if reader.bits(16)? != !len & 0xFFFF {
                    return Err("bad stored block length".to_string());
                }
                let block = slice(data, reader.bit / 8, len)?;
                if out.len() + len > max_len {
                    return Err("more data than declared".to_string());
                }
                out.extend_from_slice(block);
                reader.bit += len * 8;
            }
            1 => {
                let mut lengths = [8_u8; 288];
                lengths[144..256].fill(9);
                lengths[256..280].fill(7);
                let literals = Huffman::new(&lengths)?;
                let distances = Huffman::new(&[5; 30])?;
                inflate_block(&mut reader, &literals, &distances, &mut out, max_len)?;
            }
            2 => {
                let (literals, distances) = read_dynamic_codes(&mut reader)?;
                inflate_block(&mut reader, &literals, &distances, &mut out, max_len)?;
            }
            _ => return Err("invalid deflate block type".to_string()),
        }
        if is_last {
            return Ok(out);
        }
    }
}

fn read_dynamic_codes(reader: &mut BitReader) -> Result<(Huffman, Huffman), String> {
    let literal_count = reader.bits(5)? + 257;
    let distance_count = reader.bits(5)? + 1;
    let code_length_count = reader.bits(4)? + 4;
    let mut code_lengths = [0_u8; 19];
    for &symbol in &CODE_LENGTH_ORDER[..code_length_count] {
        code_lengths[symbol] = reader.bits(3)? as u8;
    }
    let code_length_code = Huffman::new(&code_lengths)?;

    let total = literal_count + distance_count;
    let mut lengths: Vec<u8> = Vec::with_capacity(total);
    while lengths.len() < total {
        let (value, repeat) = match code_length_code.decode(reader)? {
            16 => {
                let previous = *lengths.last().ok_or("repeat without a previous length")?;
                (previous, 3 + reader.bits(2)?)
            }
            17 => (0, 3 + reader.bits(3)?),
            18 => (0, 11 + reader.bits(7)?),
            literal => (literal as u8, 1),
        };
        lengths.extend(std::iter::repeat_n(value, repeat));
    }
    if lengths.len() != total {
        return Err("too many code lengths".to_string());
    }
    let (literal_lengths, distance_lengths) = lengths.split_at(literal_count);
    Ok((
        Huffman::new(literal_lengths)?,
        Huffman::new(distance_lengths)?,
    ))
}

fn inflate_block(
    reader: &mut BitReader,
    literals: &Huffman,
    distances: &Huffman,
    out: &mut Vec<u8>,
    max_len: usize,
) -> Result<(), String> {
    const END_OF_BLOCK: usize = 256;
    loop {
        let symbol = literals.decode(reader)?;
        if symbol == END_OF_BLOCK {
            return Ok(());
        }
        if symbol < END_OF_BLOCK {
            if out.len() >= max_len {
                return Err("more data than declared".to_string());
            }
            out.push(symbol as u8);
            continue;
        }
        let class = symbol - END_OF_BLOCK - 1;
        let base = *LENGTH_BASE.get(class).ok_or("invalid length code")? as usize;
        let len = base + reader.bits(LENGTH_EXTRA[class])?;
        let class = distances.decode(reader)?;
        let base = *DISTANCE_BASE.get(class).ok_or("invalid distance code")? as usize;
        let distance = base + reader.bits(DISTANCE_EXTRA[class])?;
        if distance > out.len() {
            return Err("distance reaches before the start".to_string());
        }
        if out.len() + len > max_len {
            return Err("more data than declared".to_string());
        }
        // Byte by byte: the copy may overlap what it writes.
        for _ in 0..len {
            out.push(out[out.len() - distance]);
        }
    }
}

// ---------------------------------------------------------------- NPY

fn parse_npy(bytes: &[u8]) -> Result<NpyArray, String> {
    if !bytes.starts_with(b"\x93NUMPY") {
        return Err("not a .npy file".to_string());
    }
    let (header_at, header_len) = match slice(bytes, 6, 1)?[0] {
        1 => (10, u16_at(bytes, 8)?),
        2 | 3 => (12, u32_at(bytes, 8)? as usize),
        other => return Err(format!("unsupported .npy version {other}")),
    };
    let header = std::str::from_utf8(slice(bytes, header_at, header_len)?)
        .map_err(|_| "header is not UTF-8")?;
    if !header_value(header, "fortran_order")?.starts_with("False") {
        return Err("Fortran-order arrays are not supported".to_string());
    }
    let descr = header_value(header, "descr")?
        .split('\'')
        .nth(1)
        .ok_or("unsupported dtype")?
        .to_string();
    let shape = header_value(header, "shape")?
        .strip_prefix('(')
        .and_then(|rest| rest.split(')').next())
        .ok_or("malformed shape")?
        .split(',')
        .map(str::trim)
        .filter(|dim| !dim.is_empty())
        .map(|dim| dim.parse::<usize>().map_err(|_| "malformed shape"))
        .collect::<Result<Vec<_>, _>>()?;

    let item_len = descr
        .get(2..)
        .and_then(|n| n.parse::<usize>().ok())
        .ok_or("unsupported dtype")?;
    let expected = shape
        .iter()
        .try_fold(item_len, |acc, &dim| acc.checked_mul(dim))
        .ok_or("array too large")?;
    let data = &bytes[header_at + header_len..];
    if data.len() != expected {
        return Err(format!("{} bytes of data, expected {expected}", data.len()));
    }
    Ok(NpyArray {
        descr,
        shape,
        data: data.to_vec(),
    })
}

/// What follows `'key': ` in the header, a Python dict literal.
fn header_value<'a>(header: &'a str, key: &str) -> Result<&'a str, String> {
    header
        .split_once(&format!("'{key}':"))
        .map(|(_, rest)| rest.trim_start())
        .ok_or_else(|| format!("header has no {key}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_the_standard_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn inflates_stored_and_fixed_blocks() {
        let stored = [0x01, 0x03, 0x00, 0xFC, 0xFF, b'a', b'b', b'c'];
        assert_eq!(inflate(&stored, 3).unwrap(), b"abc");
        // zlib.compress(b"aaaaaaaaaa", wbits=-15): a literal and an overlapping copy.
        let fixed = [0x4B, 0x4C, 0x84, 0x01, 0x00];
        assert_eq!(inflate(&fixed, 10).unwrap(), b"aaaaaaaaaa");
    }

    #[test]
    fn rejects_corrupt_deflate_data() {
        assert!(inflate(&[], 10).is_err());
        assert!(inflate(&[0x4B, 0x4C], 10).is_err(), "truncated");
        assert!(inflate(&[0x07], 10).is_err(), "reserved block type");
        assert!(
            inflate(&[0x4B, 0x4C, 0x84, 0x01, 0x00], 9).is_err(),
            "longer than declared"
        );
    }

    #[test]
    fn rejects_what_is_not_an_archive() {
        assert!(read_npz(b"").is_err());
        assert!(read_npz(b"PK\x05\x06").is_err());
        assert!(parse_npy(b"\x93NUMPY").is_err());
    }
}
