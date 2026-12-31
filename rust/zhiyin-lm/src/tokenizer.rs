//! Native zero-Python ByteLevel BPE tokenizer parsing HuggingFace `tokenizer.json`.
//!
//! Designed for 100% exact token-ID parity with Python `tokenizers` / `zhiyin/lm.py`
//! across Traditional Chinese, ASCII/mixed strings, whitespace, punctuation, and
//! added special tokens (`<|commit|>`, `<|endoftext|>`, `<|key|>`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use fancy_regex::Regex;
use serde::Deserialize;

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

#[derive(Deserialize, Clone)]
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
    split_regex: Option<Regex>,
    add_prefix_space: bool,
}

fn parse_pre_tokenizer(val: Option<&serde_json::Value>) -> Result<PreTokenizerConfig, TokenizerError> {
    let mut split_regex: Option<Regex> = None;
    let mut add_prefix_space = false;

    fn visit(
        v: &serde_json::Value,
        split_regex: &mut Option<Regex>,
        add_prefix_space: &mut bool,
    ) -> Result<(), TokenizerError> {
        let Some(ty) = v.get("type").and_then(|x| x.as_str()) else {
            return Ok(());
        };
        match ty {
            "Sequence" => {
                if let Some(arr) = v.get("pretokenizers").and_then(|x| x.as_array()) {
                    for child in arr {
                        visit(child, split_regex, add_prefix_space)?;
                    }
                }
            }
            "Split" => {
                if let Some(pat) = v
                    .get("pattern")
                    .and_then(|p| p.get("Regex"))
                    .and_then(|r| r.as_str())
                {
                    let re = Regex::new(pat).map_err(|e| TokenizerError::Regex(e.to_string()))?;
                    *split_regex = Some(re);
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
                    && split_regex.is_none()
                {
                    // Standard GPT-2 ByteLevel regex fallback when use_regex=true without Split.
                    let gpt2_pat = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
                    let re =
                        Regex::new(gpt2_pat).map_err(|e| TokenizerError::Regex(e.to_string()))?;
                    *split_regex = Some(re);
                }
            }
            _ => {}
        }
        Ok(())
    }

    if let Some(v) = val {
        visit(v, &mut split_regex, &mut add_prefix_space)?;
    }

    Ok(PreTokenizerConfig {
        split_regex,
        add_prefix_space,
    })
}

pub struct BpeTokenizer {
    vocab_size: usize,
    byte_to_id: [u32; 256],
    /// `(left_id, right_id) -> (merge_rank, merged_id)`
    merge_ranks: HashMap<(u32, u32), (u32, u32)>,
    /// Raw decoded bytes for every token id (for `decode`, space tokens, CJK prefix map).
    id_to_bytes: Vec<Vec<u8>>,
    /// Whether token id is a special added token.
    is_special: Vec<bool>,
    /// Added tokens sorted longest-first for deterministic splitting.
    added_tokens: Vec<HfAddedToken>,
    pre_tok: PreTokenizerConfig,
    eos_token_id: Option<u32>,
    commit_token_id: Option<u32>,
}

impl BpeTokenizer {
    /// Load a HuggingFace `tokenizer.json` directly from disk.
    /// If a sibling `tokenizer_config.json` exists, also reads `eos_token` / extra added tokens.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, TokenizerError> {
        let path_ref = path.as_ref();
        let raw = fs::read_to_string(path_ref).map_err(|e| TokenizerError::Io(e.to_string()))?;
        let mut tok = Self::from_json_str(&raw)?;

        // Check sibling tokenizer_config.json for explicit eos_token if present.
        if let Some(parent) = path_ref.parent() {
            let cfg_path = parent.join("tokenizer_config.json");
            if cfg_path.is_file() {
                if let Ok(cfg_raw) = fs::read_to_string(&cfg_path) {
                    if let Ok(cfg_val) = serde_json::from_str::<serde_json::Value>(&cfg_raw) {
                        let eos_str = cfg_val.get("eos_token").and_then(|v| {
                            v.as_str()
                                .or_else(|| v.get("content").and_then(|c| c.as_str()))
                        });
                        if let Some(eos) = eos_str {
                            if let Some(id) = tok.token_to_id(eos) {
                                tok.eos_token_id = Some(id);
                            }
                        }
                    }
                }
            }
        }
        Ok(tok)
    }

    pub fn from_json_str(json_str: &str) -> Result<Self, TokenizerError> {
        let parsed: HfTokenizerJson =
            serde_json::from_str(json_str).map_err(|e| TokenizerError::Json(e.to_string()))?;
        if parsed.model.model_type != "BPE" {
            return Err(TokenizerError::Format(format!(
                "Expected BPE model, got {}",
                parsed.model.model_type
            )));
        }

        let (b2c, c2b) = build_byte_level_tables();
        let mut max_id = parsed
            .model
            .vocab
            .values()
            .copied()
            .max()
            .unwrap_or(0);
        for a in &parsed.added_tokens {
            if a.id > max_id {
                max_id = a.id;
            }
        }
        let vocab_size = (max_id as usize) + 1;

        let mut byte_to_id = [u32::MAX; 256];
        for (b, &ch) in b2c.iter().enumerate() {
            let s = ch.to_string();
            if let Some(&tid) = parsed.model.vocab.get(&s) {
                byte_to_id[b] = tid;
            } else {
                return Err(TokenizerError::Format(format!(
                    "Vocab missing byte-level base character for byte 0x{:02x}",
                    b
                )));
            }
        }

        let mut id_to_bytes = vec![Vec::new(); vocab_size];
        let mut is_special = vec![false; vocab_size];
        for (tok_str, &tid) in &parsed.model.vocab {
            let mut raw = Vec::with_capacity(tok_str.len());
            for ch in tok_str.chars() {
                if let Some(&b) = c2b.get(&ch) {
                    raw.push(b);
                } else {
                    let mut tmp = [0u8; 4];
                    raw.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
            id_to_bytes[tid as usize] = raw;
        }

        let mut added_tokens = parsed.added_tokens;
        for a in &added_tokens {
            let tid = a.id as usize;
            id_to_bytes[tid] = a.content.as_bytes().to_vec();
            is_special[tid] = a.special;
        }
        // Sort added tokens by length descending for leftmost-longest matching.
        added_tokens.sort_by(|a, b| b.content.len().cmp(&a.content.len()));

        let mut merge_ranks = HashMap::with_capacity(parsed.model.merges.len());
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
            let Some(&id_a) = parsed.model.vocab.get(left) else {
                continue;
            };
            let Some(&id_b) = parsed.model.vocab.get(right) else {
                continue;
            };
            let mut merged = String::with_capacity(left.len() + right.len());
            merged.push_str(left);
            merged.push_str(right);
            if let Some(&id_ab) = parsed.model.vocab.get(&merged) {
                merge_ranks.insert((id_a, id_b), (rank as u32, id_ab));
            }
        }

        let pre_tok = parse_pre_tokenizer(parsed.pre_tokenizer.as_ref())?;

        let eos_token_id = added_tokens
            .iter()
            .find(|a| a.content == "<|endoftext|>")
            .map(|a| a.id)
            .or_else(|| parsed.model.vocab.get("<|endoftext|>").copied());
        let commit_token_id = added_tokens
            .iter()
            .find(|a| a.content == "<|commit|>")
            .map(|a| a.id)
            .or_else(|| parsed.model.vocab.get("<|commit|>").copied());

        Ok(Self {
            vocab_size,
            byte_to_id,
            merge_ranks,
            id_to_bytes,
            is_special,
            added_tokens,
            pre_tok,
            eos_token_id,
            commit_token_id,
        })
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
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
        let target = content.as_bytes();
        self.id_to_bytes
            .iter()
            .position(|b| b.as_slice() == target)
            .map(|i| i as u32)
    }

    #[inline]
    pub fn id_to_bytes(&self, id: u32) -> Option<&[u8]> {
        self.id_to_bytes.get(id as usize).map(|v| v.as_slice())
    }

    /// Decode token IDs back to UTF-8 string (matches `tokenizers.decode(ids, skip_special_tokens=...)`).
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut raw = Vec::new();
        for &id in ids {
            let idx = id as usize;
            if idx < self.vocab_size {
                if skip_special_tokens && self.is_special[idx] {
                    continue;
                }
                raw.extend_from_slice(&self.id_to_bytes[idx]);
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    /// Token IDs whose decoded piece starts with a single leading ASCII space (`b" "` and not `b"  "`).
    /// Matches `zhiyin/lm.py::_find_space_tok_ids` and `zhiyin/llama_lm.py::_find_space_tok_ids`.
    pub fn space_token_ids(&self) -> Vec<u32> {
        let mut ids = Vec::new();
        for (tid, raw) in self.id_to_bytes.iter().enumerate() {
            if !self.is_special[tid] && raw.starts_with(b" ") && !raw.starts_with(b"  ") {
                ids.push(tid as u32);
            }
        }
        ids
    }

    /// Build CJK prefix tables for exact `BPE_TOKEN_HEALING` (matches `zhiyin/lm.py::_ensure_cjk_prefix_map`):
    /// - `id_to_text`: maps token ID -> pure CJK (`U+4E00..=U+9FFF`) decoded string
    /// - `prefix_map`: maps every pure-CJK vocab token `p` that is a strict prefix of at least one
    ///   longer pure-CJK vocab token to the sorted deduplicated list of all CJK vocab token IDs
    ///   starting with `p` (including `p`'s own token ID).
    pub fn build_cjk_prefix_map(&self) -> (HashMap<u32, String>, HashMap<String, Vec<u32>>) {
        let mut id_to_text: HashMap<u32, String> = HashMap::new();
        let mut text_to_id: HashMap<String, u32> = HashMap::new();
        let mut by_prefix: HashMap<String, Vec<u32>> = HashMap::new();

        for tid in 0..self.vocab_size {
            if self.is_special[tid] {
                continue;
            }
            let Ok(s) = std::str::from_utf8(&self.id_to_bytes[tid]) else {
                continue;
            };
            if s.is_empty() {
                continue;
            }
            if !s.chars().all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)) {
                continue;
            }
            let owned = s.to_owned();
            let char_indices: Vec<usize> = s.char_indices().map(|(i, _)| i).collect();
            if char_indices.len() >= 2 {
                for &byte_end in &char_indices[1..] {
                    by_prefix
                        .entry(s[..byte_end].to_owned())
                        .or_default()
                        .push(tid as u32);
                }
            }
            text_to_id.insert(owned.clone(), tid as u32);
            id_to_text.insert(tid as u32, owned);
        }

        let mut prefix_map: HashMap<String, Vec<u32>> = HashMap::new();
        for (p, mut tids) in by_prefix {
            if let Some(&pid) = text_to_id.get(&p) {
                tids.push(pid);
                tids.sort_unstable();
                tids.dedup();
                prefix_map.insert(p, tids);
            }
        }
        (id_to_text, prefix_map)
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
        let target: &str = if self.pre_tok.add_prefix_space && !text.starts_with(' ') {
            owned_prefixed = format!(" {}", text);
            &owned_prefixed
        } else {
            text
        };

        if let Some(ref re) = self.pre_tok.split_regex {
            let mut last = 0usize;
            for mat_res in re.find_iter(target) {
                if let Ok(m) = mat_res {
                    if m.start() > last {
                        self.bpe_encode_piece(&target[last..m.start()], out);
                    }
                    if m.end() > m.start() {
                        self.bpe_encode_piece(&target[m.start()..m.end()], out);
                    }
                    last = m.end();
                }
            }
            if last < target.len() {
                self.bpe_encode_piece(&target[last..], out);
            }
        } else {
            self.bpe_encode_piece(target, out);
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

        let mut word: Vec<u32> = Vec::with_capacity(bytes.len());
        for &b in bytes {
            word.push(self.byte_to_id[b as usize]);
        }

        let mut next: Vec<u32> = Vec::with_capacity(word.len());
        loop {
            if word.len() < 2 {
                break;
            }
            let mut best_rank = u32::MAX;
            let mut best_pair = (0u32, 0u32);
            let mut best_merged = 0u32;

            for i in 0..word.len() - 1 {
                let pair = (word[i], word[i + 1]);
                if let Some(&(rank, merged_id)) = self.merge_ranks.get(&pair) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = pair;
                        best_merged = merged_id;
                    }
                }
            }

            if best_rank == u32::MAX {
                break;
            }

            next.clear();
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == best_pair.0 && word[i + 1] == best_pair.1 {
                    next.push(best_merged);
                    i += 2;
                } else {
                    next.push(word[i]);
                    i += 1;
                }
            }
            std::mem::swap(&mut word, &mut next);
        }

        out.extend_from_slice(&word);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
