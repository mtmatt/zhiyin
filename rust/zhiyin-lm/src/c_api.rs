//! Panic-safe C-ABI surface for `zhiyin-lm` (used by Python parity tests and native frontends).

use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_double, c_float, c_int};
use std::panic::catch_unwind;
use std::path::PathBuf;
use std::ptr;

use crate::backend::{
    BackendConfig, BackendMode, EvalBase, LlamaBackend, LmBackend, TreeNode, TrimLevel,
};
use crate::context_lm::NativeContextLM;
use crate::gguf::GgufEmbeddingTable;
use crate::ple::PleTable;
use crate::tokenizer::BpeTokenizer;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: &str) {
    let clean = msg.replace('\0', " ");
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = CString::new(clean).unwrap_or_else(|_| CString::new("error").unwrap());
    });
}

#[no_mangle]
pub extern "C" fn zy_lm_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

unsafe fn cstr_to_str<'a>(p: *const c_char) -> Result<&'a str, String> {
    if p.is_null() {
        return Err("null string pointer".into());
    }
    CStr::from_ptr(p)
        .to_str()
        .map_err(|e| format!("invalid UTF-8: {}", e))
}

// ---------------------------------------------------------------------------
// Tokenizer C-ABI
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn zy_tok_open(path: *const c_char) -> *mut BpeTokenizer {
    match catch_unwind(|| -> Result<BpeTokenizer, String> {
        let p = cstr_to_str(path)?;
        BpeTokenizer::from_file(p).map_err(|e| e.to_string())
    }) {
        Ok(Ok(tok)) => Box::into_raw(Box::new(tok)),
        Ok(Err(e)) => {
            set_last_error(&e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic in zy_tok_open");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn zy_tok_free(tok: *mut BpeTokenizer) {
    if !tok.is_null() {
        let _ = catch_unwind(|| drop(Box::from_raw(tok)));
    }
}

/// Encode UTF-8 text into `out_ids[0..out_cap]`. Returns total token count (or -1 on error).
/// If return value > `out_cap`, caller should allocate a buffer of that size and call again.
#[no_mangle]
pub unsafe extern "C" fn zy_tok_encode(
    tok: *const BpeTokenizer,
    text: *const c_char,
    out_ids: *mut u32,
    out_cap: usize,
) -> c_int {
    match catch_unwind(|| -> Result<c_int, String> {
        if tok.is_null() {
            return Err("null tokenizer".into());
        }
        let s = cstr_to_str(text)?;
        let ids = (&*tok).encode(s);
        let n = ids.len();
        if !out_ids.is_null() && out_cap > 0 {
            let copy_n = n.min(out_cap);
            ptr::copy_nonoverlapping(ids.as_ptr(), out_ids, copy_n);
        }
        Ok(n as c_int)
    }) {
        Ok(Ok(n)) => n,
        Ok(Err(e)) => {
            set_last_error(&e);
            -1
        }
        Err(_) => {
            set_last_error("panic in zy_tok_encode");
            -1
        }
    }
}

// ---------------------------------------------------------------------------
// PLE + GGUF Embedding C-ABI (for direct PLE numerical parity testing)
// ---------------------------------------------------------------------------

pub struct PleEvaluator {
    ple: PleTable,
    embd: GgufEmbeddingTable,
}

#[no_mangle]
pub unsafe extern "C" fn zy_ple_open(
    zyple_path: *const c_char,
    gguf_path: *const c_char,
) -> *mut PleEvaluator {
    match catch_unwind(|| -> Result<PleEvaluator, String> {
        let zp = cstr_to_str(zyple_path)?;
        let gp = cstr_to_str(gguf_path)?;
        let ple = PleTable::open(zp).map_err(|e| e.to_string())?;
        let embd = GgufEmbeddingTable::open(gp).map_err(|e| e.to_string())?;
        if ple.hidden_dim() != embd.n_embd {
            return Err(format!(
                "dim mismatch: ple={} gguf={}",
                ple.hidden_dim(),
                embd.n_embd
            ));
        }
        Ok(PleEvaluator { ple, embd })
    }) {
        Ok(Ok(ev)) => Box::into_raw(Box::new(ev)),
        Ok(Err(e)) => {
            set_last_error(&e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic in zy_ple_open");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn zy_ple_free(ev: *mut PleEvaluator) {
    if !ev.is_null() {
        let _ = catch_unwind(|| drop(Box::from_raw(ev)));
    }
}

#[no_mangle]
pub unsafe extern "C" fn zy_ple_hidden_dim(ev: *const PleEvaluator) -> c_int {
    if ev.is_null() {
        return -1;
    }
    (&*ev).ple.hidden_dim() as c_int
}

#[no_mangle]
pub unsafe extern "C" fn zy_ple_compute_embd(
    ev: *const PleEvaluator,
    len: usize,
    t0: *const u32,
    t1: *const i64,
    t2: *const i64,
    has_p: *const u8,
    has_gp: *const u8,
    out_embd: *mut c_float,
) -> c_int {
    match catch_unwind(|| -> Result<c_int, String> {
        if ev.is_null() || out_embd.is_null() {
            return Err("null pointer".into());
        }
        let ev = &*ev;
        let t0_s = std::slice::from_raw_parts(t0, len);
        let t1_s = std::slice::from_raw_parts(t1, len);
        let t2_s = std::slice::from_raw_parts(t2, len);
        let hp_s: Vec<bool> = std::slice::from_raw_parts(has_p, len)
            .iter()
            .map(|&b| b != 0)
            .collect();
        let hgp_s: Vec<bool> = std::slice::from_raw_parts(has_gp, len)
            .iter()
            .map(|&b| b != 0)
            .collect();
        let dim = ev.ple.hidden_dim();
        let mut h = vec![0.0f32; len * dim];
        ev.embd.lookup_into(t0_s, &mut h).map_err(|e| e.to_string())?;
        let t0_i64: Vec<i64> = t0_s.iter().map(|&x| x as i64).collect();
        let out_s = std::slice::from_raw_parts_mut(out_embd, len * dim);
        ev.ple.compute_embd(&h, &t0_i64, t1_s, t2_s, &hp_s, &hgp_s, out_s);
        Ok(0)
    }) {
        Ok(Ok(rc)) => rc,
        Ok(Err(e)) => {
            set_last_error(&e);
            -1
        }
        Err(_) => {
            set_last_error("panic in zy_ple_compute_embd");
            -1
        }
    }
}

// ---------------------------------------------------------------------------
// Full NativeContextLM C-ABI
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn zy_lm_open(
    model_path: *const c_char,
    ple_path: *const c_char,
    tokenizer_path: *const c_char,
    llama_lib_path: *const c_char,
    use_metal: c_int,
    n_ctx: c_int,
    n_threads: c_int,
) -> *mut NativeContextLM {
    match catch_unwind(|| -> Result<NativeContextLM, String> {
        let mp = cstr_to_str(model_path)?;
        let tp = cstr_to_str(tokenizer_path)?;
        let mode = if use_metal != 0 {
            BackendMode::Metal
        } else {
            BackendMode::Cpu
        };
        let mut cfg = BackendConfig::new(mp, mode);
        if !ple_path.is_null() {
            let pp = cstr_to_str(ple_path)?;
            if !pp.is_empty() {
                cfg.ple_path = Some(PathBuf::from(pp));
            }
        }
        if !llama_lib_path.is_null() {
            let lp = cstr_to_str(llama_lib_path)?;
            if !lp.is_empty() {
                cfg.llama_lib_path = Some(PathBuf::from(lp));
            }
        }
        if n_ctx > 0 {
            cfg.n_ctx = n_ctx as usize;
        }
        if n_threads > 0 {
            cfg.n_threads = n_threads as usize;
        }

        let tok = BpeTokenizer::from_file(tp).map_err(|e| e.to_string())?;
        let backend = LlamaBackend::open(cfg)?;
        Ok(NativeContextLM::new(tok, backend))
    }) {
        Ok(Ok(lm)) => Box::into_raw(Box::new(lm)),
        Ok(Err(e)) => {
            set_last_error(&e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic in zy_lm_open");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn zy_lm_free(lm: *mut NativeContextLM) {
    if !lm.is_null() {
        let _ = catch_unwind(|| drop(Box::from_raw(lm)));
    }
}

#[no_mangle]
pub unsafe extern "C" fn zy_lm_set_tail_healing(lm: *mut NativeContextLM, enabled: c_int) {
    if !lm.is_null() {
        (&mut *lm).tail_healing = enabled != 0;
    }
}

#[no_mangle]
pub unsafe extern "C" fn zy_lm_vocab_size(lm: *const NativeContextLM) -> c_int {
    if lm.is_null() {
        return -1;
    }
    (&*lm).backend.vocab_size() as c_int
}

#[no_mangle]
pub unsafe extern "C" fn zy_lm_reset_text(lm: *mut NativeContextLM, text: *const c_char) -> c_int {
    match catch_unwind(|| -> Result<(), String> {
        if lm.is_null() {
            return Err("null lm".into());
        }
        let s = cstr_to_str(text)?;
        (&mut *lm).reset_text(s)
    }) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            set_last_error(&e);
            -1
        }
        Err(_) => {
            set_last_error("panic in zy_lm_reset_text");
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn zy_lm_feed_text(lm: *mut NativeContextLM, text: *const c_char) -> c_int {
    match catch_unwind(|| -> Result<(), String> {
        if lm.is_null() {
            return Err("null lm".into());
        }
        let s = cstr_to_str(text)?;
        (&mut *lm).feed_text(s)
    }) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            set_last_error(&e);
            -1
        }
        Err(_) => {
            set_last_error("panic in zy_lm_feed_text");
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn zy_lm_last_lp(
    lm: *const NativeContextLM,
    out_lp: *mut c_float,
    cap: usize,
) -> c_int {
    match catch_unwind(|| -> Result<c_int, String> {
        if lm.is_null() || out_lp.is_null() {
            return Err("null pointer".into());
        }
        let lp = (&*lm)
            .backend
            .last_lp()
            .ok_or_else(|| "context not initialized".to_string())?;
        if cap < lp.len() {
            return Err(format!("buffer too small: {} < {}", cap, lp.len()));
        }
        ptr::copy_nonoverlapping(lp.as_ptr(), out_lp, lp.len());
        Ok(lp.len() as c_int)
    }) {
        Ok(Ok(n)) => n,
        Ok(Err(e)) => {
            set_last_error(&e);
            -1
        }
        Err(_) => {
            set_last_error("panic in zy_lm_last_lp");
            -1
        }
    }
}

/// Evaluate a raw token tree (`tokens[0..n_nodes]`, `parents[0..n_nodes]` with -1 for root)
/// at `base` (0 = Current, 1 = Prev). Writes `n_nodes * vocab_size` f32 log-probs to `out_lps`.
#[no_mangle]
pub unsafe extern "C" fn zy_lm_eval_tree(
    lm: *mut NativeContextLM,
    n_nodes: usize,
    tokens: *const u32,
    parents: *const i32,
    base: c_int,
    out_lps: *mut c_float,
) -> c_int {
    match catch_unwind(|| -> Result<c_int, String> {
        if lm.is_null() || out_lps.is_null() {
            return Err("null pointer".into());
        }
        let lm = &mut *lm;
        let toks = std::slice::from_raw_parts(tokens, n_nodes);
        let pars = std::slice::from_raw_parts(parents, n_nodes);
        let mut nodes = Vec::with_capacity(n_nodes);
        for i in 0..n_nodes {
            let parent = if pars[i] < 0 {
                None
            } else {
                Some(pars[i] as usize)
            };
            nodes.push(TreeNode {
                token: toks[i],
                parent,
            });
        }
        let eb = if base == 1 {
            EvalBase::Prev
        } else {
            EvalBase::Current
        };
        let lps = lm.backend.eval_tree(&nodes, eb)?;
        let vocab = lm.backend.vocab_size();
        for (i, row) in lps.iter().enumerate() {
            ptr::copy_nonoverlapping(row.as_ptr(), out_lps.add(i * vocab), vocab);
        }
        Ok(0)
    }) {
        Ok(Ok(rc)) => rc,
        Ok(Err(e)) => {
            set_last_error(&e);
            -1
        }
        Err(_) => {
            set_last_error("panic in zy_lm_eval_tree");
            -1
        }
    }
}

/// Score an array of C-string phrases with optional `commit_weight`, writing `n_phrases` f64 scores.
#[no_mangle]
pub unsafe extern "C" fn zy_lm_score_tree(
    lm: *mut NativeContextLM,
    n_phrases: usize,
    phrases: *const *const c_char,
    commit_weight: c_double,
    out_scores: *mut c_double,
) -> c_int {
    match catch_unwind(|| -> Result<c_int, String> {
        if lm.is_null() || out_scores.is_null() {
            return Err("null pointer".into());
        }
        let lm = &mut *lm;
        let raw_ptrs = std::slice::from_raw_parts(phrases, n_phrases);
        let mut strs = Vec::with_capacity(n_phrases);
        for &p in raw_ptrs {
            strs.push(cstr_to_str(p)?);
        }
        let scores = lm.score_tree(&strs, commit_weight)?;
        ptr::copy_nonoverlapping(scores.as_ptr(), out_scores, scores.len());
        Ok(0)
    }) {
        Ok(Ok(rc)) => rc,
        Ok(Err(e)) => {
            set_last_error(&e);
            -1
        }
        Err(_) => {
            set_last_error("panic in zy_lm_score_tree");
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn zy_lm_tail_heal_active(lm: *mut NativeContextLM) -> c_int {
    if lm.is_null() {
        return 0;
    }
    match catch_unwind(|| (&mut *lm).tail_heal_active()) {
        Ok(true) => 1,
        _ => 0,
    }
}

#[no_mangle]
pub unsafe extern "C" fn zy_lm_trim(lm: *mut NativeContextLM, aggressive: c_int) {
    if !lm.is_null() {
        let _ = catch_unwind(|| {
            let level = if aggressive != 0 {
                TrimLevel::Aggressive
            } else {
                TrimLevel::Light
            };
            (&mut *lm).trim(level);
        });
    }
}
