//! Zero-dependency pure-`std` Rust CPU hot-path core for Zhiyin IME.
//!
//! Exposes a minimal C-ABI usable from Python (`ctypes`), Swift (macOS
//! InputMethodKit), C++ (Windows TSF / Linux Fcitx5) with ~150-300 KB footprint:
//!   1. `zy_lgbm_*`: LightGBM v4 text tree evaluator (A0829 monotonic ranker).
//!   2. `zy_segmentations`: Exact Dachen Zhuyin syllable segmentation (`zhuyin.py`).
//!   3. `zy_cjk_copy_spans`: Fast CJK span extraction (2..6 chars) for A0615.

use std::cmp::Ordering;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::ffi::CStr;
use std::fs;
use std::os::raw::c_char;
use std::slice;

// ============================================================================
// 1. A0829 Pure-std LightGBM v4 Text Tree Evaluator
// ============================================================================

struct Tree {
    split_feature: Vec<i32>,
    threshold: Vec<f64>,
    left_child: Vec<i32>,
    right_child: Vec<i32>,
    default_left: Vec<bool>,
    leaf_value: Vec<f64>,
}

pub struct LgbmModel {
    trees: Vec<Tree>,
    base_bias: f64,
    num_features: usize,
}

fn parse_i32_list(s: &str) -> Vec<i32> {
    s.split_whitespace()
        .filter_map(|tok| tok.parse::<i32>().ok())
        .collect()
}

fn parse_f64_list(s: &str) -> Vec<f64> {
    s.split_whitespace()
        .filter_map(|tok| tok.parse::<f64>().ok())
        .collect()
}

impl LgbmModel {
    pub fn from_file(path: &str) -> Result<Self, String> {
        let content = fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
        let mut trees = Vec::new();
        let mut base_bias = 0.0_f64;
        let mut max_feat: i32 = -1;

        let mut in_tree = false;
        let mut num_leaves: usize = 1;
        let mut sf: Vec<i32> = Vec::new();
        let mut th: Vec<f64> = Vec::new();
        let mut lc: Vec<i32> = Vec::new();
        let mut rc: Vec<i32> = Vec::new();
        let mut dt: Vec<i32> = Vec::new();
        let mut lv: Vec<f64> = Vec::new();

        let flush = |trees: &mut Vec<Tree>,
                     base_bias: &mut f64,
                     num_leaves: usize,
                     sf: &mut Vec<i32>,
                     th: &mut Vec<f64>,
                     lc: &mut Vec<i32>,
                     rc: &mut Vec<i32>,
                     dt: &mut Vec<i32>,
                     lv: &mut Vec<f64>| {
            if num_leaves <= 1 || sf.is_empty() {
                if let Some(&v) = lv.first() {
                    *base_bias += v;
                }
            } else {
                let dl = dt.iter().map(|&x| (x & 2) != 0).collect();
                trees.push(Tree {
                    split_feature: std::mem::take(sf),
                    threshold: std::mem::take(th),
                    left_child: std::mem::take(lc),
                    right_child: std::mem::take(rc),
                    default_left: dl,
                    leaf_value: std::mem::take(lv),
                });
            }
            sf.clear();
            th.clear();
            lc.clear();
            rc.clear();
            dt.clear();
            lv.clear();
        };

        for raw in content.lines() {
            let line = raw.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("max_feature_idx=") {
                if let Ok(v) = rest.parse::<i32>() {
                    max_feat = v;
                }
            } else if line.starts_with("Tree=") {
                if in_tree {
                    flush(
                        &mut trees, &mut base_bias, num_leaves, &mut sf, &mut th, &mut lc, &mut rc,
                        &mut dt, &mut lv,
                    );
                }
                in_tree = true;
                num_leaves = 1;
            } else if in_tree {
                if let Some((k, v)) = line.split_once('=') {
                    match k {
                        "num_leaves" => num_leaves = v.parse().unwrap_or(1),
                        "split_feature" => sf = parse_i32_list(v),
                        "threshold" => th = parse_f64_list(v),
                        "left_child" => lc = parse_i32_list(v),
                        "right_child" => rc = parse_i32_list(v),
                        "decision_type" => dt = parse_i32_list(v),
                        "leaf_value" => lv = parse_f64_list(v),
                        _ => {}
                    }
                }
            }
        }
        if in_tree {
            flush(
                &mut trees, &mut base_bias, num_leaves, &mut sf, &mut th, &mut lc, &mut rc,
                &mut dt, &mut lv,
            );
        }

        let num_features = if max_feat >= 0 {
            (max_feat as usize) + 1
        } else {
            0
        };
        Ok(Self {
            trees,
            base_bias,
            num_features,
        })
    }

    #[inline]
    pub fn predict_row(&self, row: &[f32]) -> f32 {
        let mut sum = self.base_bias;
        for t in &self.trees {
            let mut node: i32 = 0;
            while node >= 0 {
                let idx = node as usize;
                let feat = t.split_feature[idx] as usize;
                let val = row[feat] as f64;
                let go_left = if val.is_nan() {
                    t.default_left[idx]
                } else {
                    val <= t.threshold[idx]
                };
                node = if go_left {
                    t.left_child[idx]
                } else {
                    t.right_child[idx]
                };
            }
            let leaf_idx = (!node) as usize;
            sum += t.leaf_value[leaf_idx];
        }
        sum as f32
    }

    pub fn predict_batch(&self, x: &[f32], n_rows: usize, n_cols: usize, out: &mut [f32]) {
        for r in 0..n_rows {
            let row = &x[r * n_cols..(r + 1) * n_cols];
            out[r] = self.predict_row(row);
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn zy_lgbm_load(path_ptr: *const c_char) -> *mut LgbmModel {
    if path_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(path) = CStr::from_ptr(path_ptr).to_str() else {
        return std::ptr::null_mut();
    };
    match LgbmModel::from_file(path) {
        Ok(m) => Box::into_raw(Box::new(m)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn zy_lgbm_num_trees(model: *const LgbmModel) -> i32 {
    if model.is_null() {
        return 0;
    }
    (*model).trees.len() as i32
}

#[no_mangle]
pub unsafe extern "C" fn zy_lgbm_num_features(model: *const LgbmModel) -> i32 {
    if model.is_null() {
        return 0;
    }
    (*model).num_features as i32
}

#[no_mangle]
pub unsafe extern "C" fn zy_lgbm_predict(
    model: *const LgbmModel,
    x_ptr: *const f32,
    n_rows: i32,
    n_cols: i32,
    out_ptr: *mut f32,
) -> i32 {
    if model.is_null() || x_ptr.is_null() || out_ptr.is_null() || n_rows <= 0 || n_cols <= 0 {
        return -1;
    }
    let nr = n_rows as usize;
    let nc = n_cols as usize;
    let x = slice::from_raw_parts(x_ptr, nr * nc);
    let out = slice::from_raw_parts_mut(out_ptr, nr);
    (*model).predict_batch(x, nr, nc, out);
    0
}

#[no_mangle]
pub unsafe extern "C" fn zy_lgbm_free(model: *mut LgbmModel) {
    if !model.is_null() {
        drop(Box::from_raw(model));
    }
}

// ============================================================================
// 2. Exact Zhuyin Syllable Segmentations (bit-for-bit parity with zhuyin.py)
// ============================================================================

#[inline]
pub fn zhuyin_category(ch: char) -> u8 {
    match ch {
        'ㄅ' | 'ㄆ' | 'ㄇ' | 'ㄈ' | 'ㄉ' | 'ㄊ' | 'ㄋ' | 'ㄌ' | 'ㄍ' | 'ㄎ' | 'ㄏ'
        | 'ㄐ' | 'ㄑ' | 'ㄒ' | 'ㄓ' | 'ㄔ' | 'ㄕ' | 'ㄖ' | 'ㄗ' | 'ㄘ' | 'ㄙ' => 0,
        'ㄧ' | 'ㄨ' | 'ㄩ' => 1,
        'ˊ' | 'ˇ' | 'ˋ' | '˙' | 'ˉ' => 3,
        _ => 2,
    }
}

pub fn segmentations(symbols: &[char], limit: usize) -> Vec<(Vec<String>, i32)> {
    let mut out: Vec<(Vec<String>, i32)> = Vec::new();
    if symbols.is_empty() {
        out.push((Vec::new(), 0));
        return out;
    }
    if zhuyin_category(symbols[0]) == 3 {
        return out;
    }
    for w in symbols.windows(2) {
        if zhuyin_category(w[0]) == 3 && zhuyin_category(w[1]) == 3 {
            return out;
        }
    }
    let spelled_out = symbols.iter().any(|&c| zhuyin_category(c) == 3);

    fn walk(
        symbols: &[char],
        i: usize,
        groups: &mut Vec<String>,
        cost: i32,
        spelled_out: bool,
        limit: usize,
        out: &mut Vec<(Vec<String>, i32)>,
    ) {
        if out.len() >= limit {
            return;
        }
        if i == symbols.len() {
            out.push((groups.clone(), cost));
            return;
        }
        let sym = symbols[i];
        let cat = zhuyin_category(sym);
        let can_join = groups
            .last()
            .and_then(|g| g.chars().last())
            .map(|last| cat > zhuyin_category(last))
            .unwrap_or(false);
        if can_join {
            if let Some(last_g) = groups.last_mut() {
                last_g.push(sym);
            }
            walk(symbols, i + 1, groups, cost, spelled_out, limit, out);
            if let Some(last_g) = groups.last_mut() {
                last_g.pop();
            }
        }
        if cat != 3 {
            let mut s = String::with_capacity(4);
            s.push(sym);
            groups.push(s);
            let add_cost = if can_join && spelled_out { 1 } else { 0 };
            walk(
                symbols,
                i + 1,
                groups,
                cost + add_cost,
                spelled_out,
                limit,
                out,
            );
            groups.pop();
        }
    }

    let mut cur = Vec::with_capacity(symbols.len());
    walk(symbols, 0, &mut cur, 0, spelled_out, limit, &mut out);
    out.sort_by_key(|(g, cost)| (*cost, g.len()));
    out
}

/// Serialize segmentations into caller-provided UTF-8 buffer:
/// Each entry is `cost\tgroup0\x1fgroup1...\n`. Returns byte length written,
/// or negative required length if buffer is too small.
#[no_mangle]
pub unsafe extern "C" fn zy_segmentations(
    symbols_utf8: *const c_char,
    limit: i32,
    out_buf: *mut u8,
    out_cap: i32,
) -> i32 {
    if symbols_utf8.is_null() || out_buf.is_null() || out_cap <= 0 || limit <= 0 {
        return -1;
    }
    let Ok(s) = CStr::from_ptr(symbols_utf8).to_str() else {
        return -1;
    };
    let chars: Vec<char> = s.chars().collect();
    let segs = segmentations(&chars, limit as usize);
    let mut text = String::with_capacity(segs.len() * 24);
    for (groups, cost) in &segs {
        text.push_str(&cost.to_string());
        text.push('\t');
        for (idx, g) in groups.iter().enumerate() {
            if idx > 0 {
                text.push('\x1f');
            }
            text.push_str(g);
        }
        text.push('\n');
    }
    let bytes = text.as_bytes();
    if bytes.len() > out_cap as usize {
        return -(bytes.len() as i32);
    }
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len());
    bytes.len() as i32
}

// ============================================================================
// 3. CharNgram Trigram Lattice Beam Extension (char_ngram.py `_best_extended`)
// ============================================================================

const CHAR_BITS: u32 = 21;

#[derive(Copy, Clone, Debug)]
struct OrdF64(f64);

impl PartialEq for OrdF64 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0) == Ordering::Equal
    }
}
impl Eq for OrdF64 {}
impl PartialOrd for OrdF64 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for OrdF64 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

pub struct NgramTable {
    histories: Vec<i64>,
    starts: Vec<u32>,
    /// Sorted by `next_code` ascending within each `[starts[i]..starts[i+1]]` row.
    row_entries: Vec<(u32, u32)>,
    unigram_counts: HashMap<u32, u32>,
    unigram_logp: HashMap<u32, f64>,
    unseen_logp: f64,
    log_backoff: f64,
}

impl NgramTable {
    pub fn new(
        chars: &[u32],
        char_counts: &[u32],
        histories: &[i64],
        starts: &[u32],
        nexts: &[u32],
        next_counts: &[u32],
        backoff: f64,
        unseen_count: f64,
    ) -> Self {
        let total: f64 = char_counts.iter().map(|&c| c as f64).sum();
        let unseen_logp = (unseen_count / total).ln();
        let log_backoff = backoff.ln();

        let mut unigram_counts = HashMap::with_capacity(chars.len() * 2);
        let mut unigram_logp = HashMap::with_capacity(chars.len() * 2);
        for (&ch, &cnt) in chars.iter().zip(char_counts.iter()) {
            unigram_counts.insert(ch, cnt);
            unigram_logp.insert(ch, ((cnt as f64 + unseen_count) / total).ln());
        }

        let mut row_entries: Vec<(u32, u32)> = nexts
            .iter()
            .zip(next_counts.iter())
            .map(|(&c, &v)| (c, v))
            .collect();
        for i in 0..histories.len() {
            let s = starts[i] as usize;
            let e = starts[i + 1] as usize;
            if e > s + 1 {
                row_entries[s..e].sort_unstable_by_key(|&(c, _)| c);
            }
        }

        Self {
            histories: histories.to_vec(),
            starts: starts.to_vec(),
            row_entries,
            unigram_counts,
            unigram_logp,
            unseen_logp,
            log_backoff,
        }
    }

    #[inline]
    fn lookup_row(&self, key: i64) -> &[(u32, u32)] {
        match self.histories.binary_search(&key) {
            Ok(i) => {
                let s = self.starts[i] as usize;
                let e = self.starts[i + 1] as usize;
                &self.row_entries[s..e]
            }
            Err(_) => &[],
        }
    }

    #[inline]
    fn row_get(row: &[(u32, u32)], ch: u32) -> u32 {
        if row.len() <= 16 {
            for &(c, cnt) in row {
                if c == ch {
                    return cnt;
                }
                if c > ch {
                    return 0;
                }
            }
            0
        } else {
            match row.binary_search_by_key(&ch, |&(c, _)| c) {
                Ok(idx) => row[idx].1,
                Err(_) => 0,
            }
        }
    }

    #[inline]
    fn uni_logp(&self, ch: u32) -> f64 {
        self.unigram_logp
            .get(&ch)
            .copied()
            .unwrap_or(self.unseen_logp)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn best_extended(
        &self,
        bounds: &[f64],
        scores: &[f64],
        text_ids: &[u32],
        h_lens: &[u8],
        h0s: &[u32],
        h1s: &[u32],
        group_ids: &[i32],
        group_starts: &[u32],
        flat_chars: &[u32],
        flat_costs: &[f64],
        keep: usize,
        out_scores: &mut [f64],
        out_text_ids: &mut [u32],
        out_chars: &mut [u32],
    ) -> usize {
        let n_work = bounds.len();
        if n_work == 0 || keep == 0 {
            return 0;
        }
        let mut order: Vec<usize> = (0..n_work).collect();
        order.sort_by(|&a, &b| bounds[b].total_cmp(&bounds[a]));

        let mut best: HashMap<u64, f64> = HashMap::with_capacity(keep * 8);
        let mut firsts: BinaryHeap<Reverse<OrdF64>> = BinaryHeap::with_capacity(keep + 1);
        let mut floor = f64::NEG_INFINITY;
        let log_backoff = self.log_backoff;
        let pen2 = 2.0 * log_backoff;

        for idx in order {
            if bounds[idx] < floor {
                break;
            }
            let score = scores[idx];
            let tid = text_ids[idx] as u64;
            let gid = group_ids[idx] as usize;
            let gs = group_starts[gid] as usize;
            let ge = group_starts[gid + 1] as usize;
            let chars_slice = &flat_chars[gs..ge];
            let costs_slice = &flat_costs[gs..ge];
            let nh = h_lens[idx];

            if nh == 2 {
                let c_h0 = h0s[idx];
                let c_h1 = h1s[idx];
                let key2 = ((c_h0 as i64) << CHAR_BITS) | (c_h1 as i64);
                let row2 = self.lookup_row(key2);
                let row1 = self.lookup_row(c_h1 as i64);
                let row0 = self.lookup_row(c_h0 as i64);
                let c2 = Self::row_get(row0, c_h1);
                let c1 = self.unigram_counts.get(&c_h1).copied().unwrap_or(0);

                for (&ch, &cost) in chars_slice.iter().zip(costs_slice.iter()) {
                    let base = score + cost;
                    if base < floor {
                        break;
                    }
                    let cnt2 = Self::row_get(row2, ch);
                    let extended = if cnt2 > 0 {
                        let denom = if c2 > 0 { c2 } else { cnt2 };
                        base + (cnt2 as f64 / denom as f64).ln()
                    } else {
                        let cnt1 = Self::row_get(row1, ch);
                        if cnt1 > 0 {
                            let denom = if c1 > 0 { c1 } else { cnt1 };
                            base + log_backoff + (cnt1 as f64 / denom as f64).ln()
                        } else {
                            base + pen2 + self.uni_logp(ch)
                        }
                    };
                    if extended < floor {
                        continue;
                    }
                    let key = (tid << 32) | (ch as u64);
                    match best.get_mut(&key) {
                        None => {
                            best.insert(key, extended);
                            if firsts.len() < keep {
                                firsts.push(Reverse(OrdF64(extended)));
                                if firsts.len() == keep {
                                    floor = firsts.peek().unwrap().0 .0;
                                }
                            } else if extended > firsts.peek().unwrap().0 .0 {
                                firsts.pop();
                                firsts.push(Reverse(OrdF64(extended)));
                                floor = firsts.peek().unwrap().0 .0;
                            }
                        }
                        Some(old) => {
                            if extended > *old {
                                *old = extended;
                            }
                        }
                    }
                }
            } else if nh == 1 {
                let c_h0 = h0s[idx];
                let row1 = self.lookup_row(c_h0 as i64);
                let c1 = self.unigram_counts.get(&c_h0).copied().unwrap_or(0);

                for (&ch, &cost) in chars_slice.iter().zip(costs_slice.iter()) {
                    let base = score + cost;
                    if base < floor {
                        break;
                    }
                    let cnt1 = Self::row_get(row1, ch);
                    let extended = if cnt1 > 0 {
                        let denom = if c1 > 0 { c1 } else { cnt1 };
                        base + (cnt1 as f64 / denom as f64).ln()
                    } else {
                        base + log_backoff + self.uni_logp(ch)
                    };
                    if extended < floor {
                        continue;
                    }
                    let key = (tid << 32) | (ch as u64);
                    match best.get_mut(&key) {
                        None => {
                            best.insert(key, extended);
                            if firsts.len() < keep {
                                firsts.push(Reverse(OrdF64(extended)));
                                if firsts.len() == keep {
                                    floor = firsts.peek().unwrap().0 .0;
                                }
                            } else if extended > firsts.peek().unwrap().0 .0 {
                                firsts.pop();
                                firsts.push(Reverse(OrdF64(extended)));
                                floor = firsts.peek().unwrap().0 .0;
                            }
                        }
                        Some(old) => {
                            if extended > *old {
                                *old = extended;
                            }
                        }
                    }
                }
            } else {
                for (&ch, &cost) in chars_slice.iter().zip(costs_slice.iter()) {
                    let base = score + cost;
                    if base < floor {
                        break;
                    }
                    let extended = base + self.uni_logp(ch);
                    if extended < floor {
                        continue;
                    }
                    let key = (tid << 32) | (ch as u64);
                    match best.get_mut(&key) {
                        None => {
                            best.insert(key, extended);
                            if firsts.len() < keep {
                                firsts.push(Reverse(OrdF64(extended)));
                                if firsts.len() == keep {
                                    floor = firsts.peek().unwrap().0 .0;
                                }
                            } else if extended > firsts.peek().unwrap().0 .0 {
                                firsts.pop();
                                firsts.push(Reverse(OrdF64(extended)));
                                floor = firsts.peek().unwrap().0 .0;
                            }
                        }
                        Some(old) => {
                            if extended > *old {
                                *old = extended;
                            }
                        }
                    }
                }
            }
        }

        let mut results: Vec<(f64, u32, u32)> = best
            .into_iter()
            .map(|(k, sc)| (sc, (k >> 32) as u32, (k & 0xffff_ffff) as u32))
            .collect();
        results.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.2.cmp(&a.2)));
        let n_out = results.len().min(keep).min(out_scores.len());
        for i in 0..n_out {
            out_scores[i] = results[i].0;
            out_text_ids[i] = results[i].1;
            out_chars[i] = results[i].2;
        }
        n_out
    }
}

#[no_mangle]
pub unsafe extern "C" fn zy_ngram_create(
    chars_ptr: *const u32,
    char_counts_ptr: *const u32,
    n_chars: i32,
    histories_ptr: *const i64,
    starts_ptr: *const u32,
    n_histories: i32,
    nexts_ptr: *const u32,
    next_counts_ptr: *const u32,
    n_nexts: i32,
    backoff: f64,
    unseen_count: f64,
) -> *mut NgramTable {
    if chars_ptr.is_null()
        || char_counts_ptr.is_null()
        || histories_ptr.is_null()
        || starts_ptr.is_null()
        || nexts_ptr.is_null()
        || next_counts_ptr.is_null()
        || n_chars <= 0
        || n_histories < 0
        || n_nexts < 0
    {
        return std::ptr::null_mut();
    }
    let chars = slice::from_raw_parts(chars_ptr, n_chars as usize);
    let char_counts = slice::from_raw_parts(char_counts_ptr, n_chars as usize);
    let histories = slice::from_raw_parts(histories_ptr, n_histories as usize);
    let starts = slice::from_raw_parts(starts_ptr, (n_histories as usize) + 1);
    let nexts = slice::from_raw_parts(nexts_ptr, n_nexts as usize);
    let next_counts = slice::from_raw_parts(next_counts_ptr, n_nexts as usize);
    let table = NgramTable::new(
        chars,
        char_counts,
        histories,
        starts,
        nexts,
        next_counts,
        backoff,
        unseen_count,
    );
    Box::into_raw(Box::new(table))
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn zy_ngram_best_extended(
    table: *const NgramTable,
    n_work: i32,
    bounds_ptr: *const f64,
    scores_ptr: *const f64,
    text_ids_ptr: *const u32,
    h_lens_ptr: *const u8,
    h0s_ptr: *const u32,
    h1s_ptr: *const u32,
    group_ids_ptr: *const i32,
    n_groups: i32,
    group_starts_ptr: *const u32,
    flat_chars_ptr: *const u32,
    flat_costs_ptr: *const f64,
    n_flat: i32,
    keep: i32,
    out_scores_ptr: *mut f64,
    out_text_ids_ptr: *mut u32,
    out_chars_ptr: *mut u32,
) -> i32 {
    if table.is_null()
        || n_work <= 0
        || n_groups <= 0
        || n_flat <= 0
        || keep <= 0
        || bounds_ptr.is_null()
        || scores_ptr.is_null()
        || text_ids_ptr.is_null()
        || h_lens_ptr.is_null()
        || h0s_ptr.is_null()
        || h1s_ptr.is_null()
        || group_ids_ptr.is_null()
        || group_starts_ptr.is_null()
        || flat_chars_ptr.is_null()
        || flat_costs_ptr.is_null()
        || out_scores_ptr.is_null()
        || out_text_ids_ptr.is_null()
        || out_chars_ptr.is_null()
    {
        return 0;
    }
    let nw = n_work as usize;
    let ng = n_groups as usize;
    let nf = n_flat as usize;
    let k = keep as usize;
    (*table).best_extended(
        slice::from_raw_parts(bounds_ptr, nw),
        slice::from_raw_parts(scores_ptr, nw),
        slice::from_raw_parts(text_ids_ptr, nw),
        slice::from_raw_parts(h_lens_ptr, nw),
        slice::from_raw_parts(h0s_ptr, nw),
        slice::from_raw_parts(h1s_ptr, nw),
        slice::from_raw_parts(group_ids_ptr, nw),
        slice::from_raw_parts(group_starts_ptr, ng + 1),
        slice::from_raw_parts(flat_chars_ptr, nf),
        slice::from_raw_parts(flat_costs_ptr, nf),
        k,
        slice::from_raw_parts_mut(out_scores_ptr, k),
        slice::from_raw_parts_mut(out_text_ids_ptr, k),
        slice::from_raw_parts_mut(out_chars_ptr, k),
    ) as i32
}

#[no_mangle]
pub unsafe extern "C" fn zy_ngram_free(table: *mut NgramTable) {
    if !table.is_null() {
        drop(Box::from_raw(table));
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_segmentations_basic() {
        let chars: Vec<char> = "ㄨㄛˇㄇ".chars().collect();
        let segs = segmentations(&chars, 256);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0], (vec!["ㄨㄛˇ".to_string(), "ㄇ".to_string()], 0));
        assert_eq!(
            segs[1],
            (
                vec!["ㄨ".to_string(), "ㄛˇ".to_string(), "ㄇ".to_string()],
                1
            )
        );
    }

    #[test]
    fn test_segmentations_rejects_leading_tone() {
        let chars: Vec<char> = "ˇㄅ".chars().collect();
        assert!(segmentations(&chars, 256).is_empty());
    }
}
