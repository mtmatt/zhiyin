//! Native Rust IME engine core for Zhiyin v1.0 (C-ABI).
//!
//! Modules:
//!   - `c_api`: the C interface of the engine (`include/zhiyin_core.h`)
//!   - `engine`: the engine, made of the other modules (`zhiyin/engine/core.py`)
//!   - `tuning`: exact ranking & engine tuning constants (`zhiyin/engine/tuning.py`)
//!   - `zhuyin`: Dachen layout, syllable normalization, and `segmentations` with `valid_groups`
//!   - `char_ngram`: mmap character n-gram (`ZYNG0001`) and its lattices (`zhiyin/char_ngram.py`)
//!   - `lgbm`: strict, bounds-checked LightGBM v4 text tree evaluator
//!   - `english`: English terms, phrases, CLI and technical strings typed as Zhuyin
//!   - `reorder`: recovers Zhuyin typed out of order
//!   - `fuzzy`: rescues input one wrong or missing key away

pub mod adapters;
pub mod c_api;
pub mod candidates;
pub mod char_ngram;
pub mod cp950;
pub mod engine;
pub mod english;
pub mod english_wordlist;
pub mod fuzzy;
pub mod joining;
pub mod lexicon;
pub mod lgbm;
pub mod lm_scores;
pub mod mixed;
pub mod ngram;
pub mod packs;
pub mod personal;
pub mod ranking;
pub mod reorder;
pub mod session;
#[cfg(test)]
mod test_support;
pub mod tuning;
pub mod typing_model;
pub mod v03_ranker;
#[cfg(windows)]
mod win32;
pub mod zhuyin;

use std::ffi::CStr;
use std::os::raw::c_char;
use std::panic::AssertUnwindSafe;
use std::slice;

pub use char_ngram::{CharNgramParts, CharNgramTable, FlatWork, PrefixLattice, SyllableLattice};
pub use lgbm::LgbmModel;
pub use zhuyin::{category as zhuyin_category, segmentations as segmentations_with_valid};

#[no_mangle]
pub unsafe extern "C" fn zy_lgbm_load(path_ptr: *const c_char) -> *mut LgbmModel {
    std::panic::catch_unwind(AssertUnwindSafe(|| {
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
    }))
    .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn zy_lgbm_num_trees(model: *const LgbmModel) -> i32 {
    std::panic::catch_unwind(AssertUnwindSafe(|| {
        if model.is_null() {
            return 0;
        }
        (*model).num_trees() as i32
    }))
    .unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn zy_lgbm_num_features(model: *const LgbmModel) -> i32 {
    std::panic::catch_unwind(AssertUnwindSafe(|| {
        if model.is_null() {
            return 0;
        }
        (*model).num_features() as i32
    }))
    .unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn zy_lgbm_predict(
    model: *const LgbmModel,
    x_ptr: *const f32,
    n_rows: i32,
    n_cols: i32,
    out_ptr: *mut f32,
) -> i32 {
    std::panic::catch_unwind(AssertUnwindSafe(|| {
        if model.is_null() || x_ptr.is_null() || out_ptr.is_null() || n_rows <= 0 || n_cols <= 0 {
            return -1;
        }
        let nr = n_rows as usize;
        let nc = n_cols as usize;
        let Some(total) = nr.checked_mul(nc) else {
            return -1;
        };
        // Guard against Rust `&`/`&mut` aliasing UB if caller passes overlapping input/output buffers.
        let x_start = x_ptr as usize;
        let x_end = x_start.saturating_add(total.saturating_mul(std::mem::size_of::<f32>()));
        let out_start = out_ptr as usize;
        let out_end = out_start.saturating_add(nr.saturating_mul(std::mem::size_of::<f32>()));
        if x_start < out_end && out_start < x_end {
            return -1;
        }
        let x = slice::from_raw_parts(x_ptr, total);
        let out = slice::from_raw_parts_mut(out_ptr, nr);
        match (*model).predict_batch(x, nr, nc, out) {
            Ok(()) => 0,
            Err(_) => -2,
        }
    }))
    .unwrap_or(-3)
}

#[no_mangle]
pub unsafe extern "C" fn zy_lgbm_free(model: *mut LgbmModel) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if !model.is_null() {
            drop(Box::from_raw(model));
        }
    }));
}

pub fn segmentations(symbols: &[char], limit: usize) -> Vec<(Vec<String>, i32)> {
    zhuyin::segmentations(symbols, limit, None)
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
    std::panic::catch_unwind(AssertUnwindSafe(|| {
        if symbols_utf8.is_null() || out_buf.is_null() || out_cap <= 0 || limit <= 0 {
            return -1;
        }
        let Ok(s) = CStr::from_ptr(symbols_utf8).to_str() else {
            return -1;
        };
        let chars: Vec<char> = s.chars().collect();
        let segs = zhuyin::segmentations(&chars, limit as usize, None);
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
            return i32::try_from(bytes.len()).map(|n| -n).unwrap_or(-1);
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len());
        bytes.len() as i32
    }))
    .unwrap_or(-1)
}

/// Build a table from `char_ngram.pack`'s arrays (copied), or return null if
/// they are not a valid table.
///
/// # Safety
/// Each array holds as many items as its count says; `starts_ptr`'s,
/// `n_histories + 1`. The table is freed by `zy_ngram_free`, once.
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
) -> *mut CharNgramTable {
    std::panic::catch_unwind(AssertUnwindSafe(|| {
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
        let table = CharNgramTable::from_parts(&CharNgramParts {
            chars: slice::from_raw_parts(chars_ptr, n_chars as usize),
            char_counts: slice::from_raw_parts(char_counts_ptr, n_chars as usize),
            histories: slice::from_raw_parts(histories_ptr, n_histories as usize),
            starts: slice::from_raw_parts(starts_ptr, n_histories as usize + 1),
            nexts: slice::from_raw_parts(nexts_ptr, n_nexts as usize),
            next_counts: slice::from_raw_parts(next_counts_ptr, n_nexts as usize),
            backoff,
            unseen_count,
        });
        match table {
            Ok(table) => Box::into_raw(Box::new(table)),
            Err(_) => std::ptr::null_mut(),
        }
    }))
    .unwrap_or(std::ptr::null_mut())
}

/// The `keep` best extensions of `n_work` texts by a character, best first
/// (`char_ngram::FlatWork` describes the arrays). Returns how many were
/// written: 0 with nothing to do or a null pointer, -1 if the arrays do not
/// fit together or on a panic.
///
/// Python orders equal scores by the whole text, which this function never
/// sees: it orders them by text id, then character. That is Python's order if
/// the ids number the texts in sorted order and no text begins another.
/// `SyllableLattice` and `PrefixLattice` have the texts and no such limit.
///
/// # Safety
/// `table` is `zy_ngram_create`'s, not yet freed. The arrays hold `n_work`
/// items, or `n_groups + 1` (`group_starts_ptr`) or `n_flat` (`flat_*`), and
/// the outputs have room for `keep`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn zy_ngram_best_extended(
    table: *const CharNgramTable,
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
    std::panic::catch_unwind(AssertUnwindSafe(|| {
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
        let n_work = n_work as usize;
        let n_flat = n_flat as usize;
        let work = FlatWork {
            bounds: slice::from_raw_parts(bounds_ptr, n_work),
            scores: slice::from_raw_parts(scores_ptr, n_work),
            text_ids: slice::from_raw_parts(text_ids_ptr, n_work),
            history_lens: slice::from_raw_parts(h_lens_ptr, n_work),
            h0s: slice::from_raw_parts(h0s_ptr, n_work),
            h1s: slice::from_raw_parts(h1s_ptr, n_work),
            group_ids: slice::from_raw_parts(group_ids_ptr, n_work),
            group_starts: slice::from_raw_parts(group_starts_ptr, n_groups as usize + 1),
            flat_chars: slice::from_raw_parts(flat_chars_ptr, n_flat),
            flat_costs: slice::from_raw_parts(flat_costs_ptr, n_flat),
        };
        let Some(found) = (*table).best_extended_flat(&work, keep as usize) else {
            return -1;
        };
        // At most `keep` of them, the room each output has.
        for (i, best) in found.iter().enumerate() {
            out_scores_ptr.add(i).write(best.score);
            out_text_ids_ptr.add(i).write(best.extension.text_id);
            out_chars_ptr.add(i).write(best.extension.code);
        }
        found.len() as i32
    }))
    .unwrap_or(-1)
}

/// # Safety
/// `table` is `zy_ngram_create`'s, not yet freed, or null.
#[no_mangle]
pub unsafe extern "C" fn zy_ngram_free(table: *mut CharNgramTable) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if !table.is_null() {
            drop(Box::from_raw(table));
        }
    }));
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

    /// 一 and 七, equally common, and 一七 seen twice.
    unsafe fn ngram_from_c(char_counts: [u32; 2]) -> *mut CharNgramTable {
        let (one, seven) = (u32::from('一'), u32::from('七'));
        zy_ngram_create(
            [one, seven].as_ptr(),
            char_counts.as_ptr(),
            2,
            [i64::from(one)].as_ptr(),
            [0, 1].as_ptr(),
            1,
            [seven].as_ptr(),
            [2].as_ptr(),
            1,
            0.4,
            0.5,
        )
    }

    #[test]
    fn test_ngram_c_abi() {
        let (one, seven) = (u32::from('一'), u32::from('七'));
        let extend = |table: *const CharNgramTable, group: i32, keep: i32| {
            let mut scores = [0.0; 4];
            let mut text_ids = [0; 4];
            let mut chars = [0; 4];
            // The texts 一 and 七, each followed by 一 or 七.
            let n = unsafe {
                zy_ngram_best_extended(
                    table,
                    2,
                    [0.0, 0.0].as_ptr(),
                    [0.0, 0.0].as_ptr(),
                    [0, 1].as_ptr(),
                    [1, 1].as_ptr(),
                    [one, seven].as_ptr(),
                    [0, 0].as_ptr(),
                    [0, group].as_ptr(),
                    1,
                    [0, 2].as_ptr(),
                    [one, seven].as_ptr(),
                    [0.0, 0.0].as_ptr(),
                    2,
                    keep,
                    scores.as_mut_ptr(),
                    text_ids.as_mut_ptr(),
                    chars.as_mut_ptr(),
                )
            };
            (n, scores, text_ids, chars)
        };
        unsafe {
            let table = ngram_from_c([4, 4]);
            assert!(!table.is_null());
            let (n, scores, text_ids, chars) = extend(table, 0, 3);
            assert_eq!(n, 3);
            let unseen_after = 0.4f64.ln() + (4.5f64 / 8.0).ln();
            assert_eq!(
                scores,
                [(2.0f64 / 4.0).ln(), unseen_after, unseen_after, 0.0]
            );
            assert_eq!((text_ids, chars), ([0, 1, 1, 0], [seven, seven, one, 0]));

            assert_eq!(extend(table, 1, 3).0, -1, "there is no group 1");
            assert_eq!(extend(table, 0, 0).0, 0);
            assert_eq!(extend(std::ptr::null(), 0, 3).0, 0);
            zy_ngram_free(table);
            zy_ngram_free(std::ptr::null_mut());
            assert!(ngram_from_c([0, 0]).is_null(), "no characters counted");
        }
    }
}
