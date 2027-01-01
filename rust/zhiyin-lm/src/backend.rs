//! Native `llama.cpp` LM backend implementing the RFC section 7.2 interface:
//! - `reset(tokens)`
//! - `append(tokens)`
//! - `eval_tree(nodes, base)` supporting BOTH `EvalBase::Current` and `EvalBase::Prev`
//!   (for exact `BPE_TOKEN_HEALING`) with Layer-0 PLE `llama_batch.embd` injection.
//! - `trim(level)` (clears internal buffers and issues `madvise(MADV_DONTNEED)` on PLE & GGUF mmaps).

use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Mutex, PoisonError};

use crate::gguf::GgufEmbeddingTable;
use crate::llama_sys::{
    noop_log_callback, register_metal, LlamaApi, LlamaBatch, GGML_BACKEND_DEVICE_TYPE_CPU,
    LLAMA_LOAD_MODE_MMAP,
};
use crate::ple::PleTable;

/// Default maximum sequences (sequence 0 for context + sequences 1..=64 for up to 64 tree nodes).
pub const DEFAULT_MAX_SEQ: usize = 65;
pub const DEFAULT_N_CTX: usize = 2048;
pub const DEFAULT_N_BATCH: usize = 65;
/// Those of [`BackendConfig::use_low_memory`]: trees of up to 16 nodes, as many as a
/// key needs (`docs/m1_macos_backend_bench.md`).
pub const LOW_MEMORY_MAX_SEQ: usize = 17;
pub const LOW_MEMORY_N_CTX: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendMode {
    /// Pure CPU with mmap read-only weights (`n_gpu_layers=0`, `use_extra_bufts=false`,
    /// `offload_kqv=false`). Keeps `phys_footprint` minimal.
    Cpu,
    /// Apple Metal GPU offload (`n_gpu_layers=99`, `offload_kqv=true`).
    Metal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalBase {
    /// Evaluate tree after the full current context (`pos`).
    Current,
    /// Evaluate tree after `context[:-1]` (`pos - 1`), for exact `BPE_TOKEN_HEALING`.
    Prev,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrimLevel {
    /// Clear transient caches only.
    Light,
    /// Clear caches and call `madvise(MADV_DONTNEED)` on PLE & GGUF embedding mmaps.
    Aggressive,
}

/// One node in a topologically ordered token tree (`parent < node_index`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeNode {
    pub token: u32,
    pub parent: Option<usize>,
}

/// Configuration for opening a `LlamaBackend`.
#[derive(Debug, Clone)]
pub struct BackendConfig {
    pub model_path: PathBuf,
    pub ple_path: Option<PathBuf>,
    pub llama_lib_path: Option<PathBuf>,
    pub mode: BackendMode,
    pub n_ctx: usize,
    pub n_batch: usize,
    pub max_seq: usize,
    pub n_threads: usize,
}

impl BackendConfig {
    pub fn new<P: AsRef<Path>>(model_path: P, mode: BackendMode) -> Self {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            model_path: model_path.as_ref().to_path_buf(),
            ple_path: None,
            llama_lib_path: None,
            mode,
            n_ctx: DEFAULT_N_CTX,
            n_batch: DEFAULT_N_BATCH,
            max_seq: DEFAULT_MAX_SEQ,
            n_threads: (cpus / 2).max(1).min(4),
        }
    }

    /// A small context and small batches, for an iOS keyboard: they decide the size of
    /// the KV cache, the logits and the compute buffers.
    pub fn use_low_memory(&mut self) {
        self.n_ctx = LOW_MEMORY_N_CTX;
        self.max_seq = LOW_MEMORY_MAX_SEQ;
        self.n_batch = LOW_MEMORY_MAX_SEQ;
    }
}

/// Core LM backend contract (RFC section 7.2).
pub trait LmBackend {
    fn vocab_size(&self) -> usize;
    fn pos(&self) -> usize;
    fn last_lp(&self) -> Option<&[f32]>;
    fn prev_last_lp(&self) -> Option<&[f32]>;
    fn last_token_id(&self) -> Option<u32>;
    fn reset(&mut self, tokens: &[u32]) -> Result<(), String>;
    fn append(&mut self, tokens: &[u32]) -> Result<(), String>;
    fn eval_tree(&mut self, nodes: &[TreeNode], base: EvalBase) -> Result<Vec<Vec<f32>>, String>;
    fn trim(&mut self, level: TrimLevel);
}

fn log_softmax_into_f32(logits: &[f32], out: &mut Vec<f32>) {
    let mut max_v = f32::NEG_INFINITY;
    for &x in logits {
        if x > max_v {
            max_v = x;
        }
    }
    let mut sum_exp = 0.0f64;
    for &x in logits {
        sum_exp += ((x - max_v) as f64).exp();
    }
    let logz = (max_v as f64 + sum_exp.ln()) as f32;
    out.clear();
    out.reserve(logits.len().saturating_sub(out.capacity()));
    for &x in logits {
        out.push(x - logz);
    }
}

fn log_softmax_f32(logits: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(logits.len());
    log_softmax_into_f32(logits, &mut out);
    out
}

fn log_softmax_into_f16(logits: &[f32], out: &mut Vec<u16>) {
    let mut max_v = f32::NEG_INFINITY;
    for &x in logits {
        if x > max_v {
            max_v = x;
        }
    }
    let mut sum_exp = 0.0f64;
    for &x in logits {
        sum_exp += ((x - max_v) as f64).exp();
    }
    let logz = (max_v as f64 + sum_exp.ln()) as f32;
    out.clear();
    out.reserve(logits.len().saturating_sub(out.capacity()));
    for &x in logits {
        out.push(crate::context_lm::f32_to_f16(x - logz));
    }
}

pub struct LlamaBackend {
    api: LlamaApi,
    model: *mut libc::c_void,
    ctx: *mut libc::c_void,
    mem: *mut libc::c_void,
    batch: LlamaBatch,
    n_vocab: usize,
    n_embd: usize,
    n_ctx: usize,
    n_batch: usize,
    max_seq: usize,
    eos_token_id: Option<u32>,
    mode: BackendMode,

    // Optional Layer-0 PLE (interleaved ZYPLE001 mmap + GGUF token_embd mmap).
    ple: Option<PleTable>,
    embd_table: Option<GgufEmbeddingTable>,

    // Context KV state.
    pos: usize,
    ctx_tail: Vec<u32>,
    prev_ctx_tail: Vec<u32>,
    last_tok_id: Option<u32>,
    last_lp: Option<Vec<f32>>,
    prev_last_lp: Option<Vec<f32>>,

    // Reusable scratch buffer for PLE embedding computation.
    h_scratch: Vec<f32>,
}

unsafe impl Send for LlamaBackend {}

impl Drop for LlamaBackend {
    fn drop(&mut self) {
        unsafe {
            (self.api.llama_batch_free)(self.batch);
            if !self.ctx.is_null() {
                (self.api.llama_free)(self.ctx);
                self.ctx = ptr::null_mut();
            }
            if !self.model.is_null() {
                (self.api.llama_model_free)(self.model);
                self.model = ptr::null_mut();
            }
        }
    }
}

impl LlamaBackend {
    pub fn open(cfg: BackendConfig) -> Result<Self, String> {
        // NOTE: Never call `std::env::set_var` here (multi-threaded POSIX `environ`
        // data race in a single-process IME, and would poison subsequent Metal loads).
        // `mparams` and `cparams` keep a CPU model off the GPU, but do not keep ggml
        // from starting Metal: its registry does so when first used, whatever they say.
        // So our static archives leave Metal out of it until `register_metal`.

        let api = LlamaApi::load(cfg.llama_lib_path.as_deref())?;

        // One at a time: loading reads ggml's registry, which `register_metal` changes.
        static OPENING: Mutex<()> = Mutex::new(());
        let _opening = OPENING.lock().unwrap_or_else(PoisonError::into_inner);

        unsafe {
            if std::env::var("ZHIYIN_LLAMA_VERBOSE").ok().as_deref() != Some("1") {
                (api.llama_log_set)(Some(noop_log_callback), ptr::null_mut());
            }
            (api.llama_backend_init)();
        }

        let model_cstr = CString::new(cfg.model_path.to_string_lossy().as_bytes())
            .map_err(|_| "model path contains NUL byte".to_string())?;

        let mut mparams = unsafe { (api.llama_model_default_params)() };
        mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
        // NULL instead of a list would mean every GPU. An empty list, as when ggml does
        // not tell its CPU device, means the CPU too; naming it does not rely on that.
        let mut cpu_devs: [*mut libc::c_void; 2] = [ptr::null_mut(); 2];
        match cfg.mode {
            BackendMode::Cpu => {
                mparams.n_gpu_layers = 0;
                mparams.use_extra_bufts = false;
                if let Some(dev_by_type) = api.ggml_backend_dev_by_type {
                    cpu_devs[0] = unsafe { dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) };
                }
                mparams.devices = cpu_devs.as_mut_ptr();
            }
            BackendMode::Metal => {
                register_metal();
                mparams.n_gpu_layers = 99;
                mparams.use_extra_bufts = true;
            }
        }

        let model = unsafe { (api.llama_model_load_from_file)(model_cstr.as_ptr(), mparams) };
        if model.is_null() {
            return Err(format!(
                "llama_model_load_from_file failed for {}",
                cfg.model_path.display()
            ));
        }

        let mut cparams = unsafe { (api.llama_context_default_params)() };
        let eff_batch = cfg.n_batch.max(cfg.max_seq);
        cparams.n_ctx = cfg.n_ctx as u32;
        cparams.n_batch = eff_batch as u32;
        cparams.n_ubatch = eff_batch as u32;
        cparams.n_seq_max = cfg.max_seq as u32;
        cparams.n_outputs_max = eff_batch as u32;
        cparams.n_outputs_max_per_seq = 2;
        cparams.kv_unified = true;
        cparams.n_threads = cfg.n_threads as i32;
        cparams.n_threads_batch = cfg.n_threads as i32;
        match cfg.mode {
            BackendMode::Cpu => {
                cparams.offload_kqv = false;
                cparams.op_offload = false;
            }
            BackendMode::Metal => {
                cparams.offload_kqv = true;
                cparams.op_offload = true;
            }
        }

        let ctx = unsafe { (api.llama_init_from_model)(model, cparams) };
        if ctx.is_null() {
            unsafe {
                (api.llama_model_free)(model);
            }
            return Err("llama_init_from_model failed".to_string());
        }

        let mem = unsafe { (api.llama_get_memory)(ctx) };
        let vocab = unsafe { (api.llama_model_get_vocab)(model) };
        let n_vocab = unsafe { (api.llama_vocab_n_tokens)(vocab) as usize };
        let n_embd = unsafe { (api.llama_model_n_embd)(model) as usize };
        let eos_raw = unsafe { (api.llama_vocab_eos)(vocab) };
        let eos_token_id = if eos_raw >= 0 { Some(eos_raw as u32) } else { None };

        // Optional Layer-0 PLE (`ZYPLE001` file).
        let (ple, embd_table) = if let Some(ref ple_path) = cfg.ple_path {
            let ple_tbl = PleTable::open(ple_path).map_err(|e| {
                unsafe {
                    (api.llama_free)(ctx);
                    (api.llama_model_free)(model);
                }
                e.to_string()
            })?;
            let embd_tbl = GgufEmbeddingTable::open(&cfg.model_path).map_err(|e| {
                unsafe {
                    (api.llama_free)(ctx);
                    (api.llama_model_free)(model);
                }
                e.to_string()
            })?;
            if embd_tbl.n_embd != n_embd || ple_tbl.hidden_dim() != n_embd {
                unsafe {
                    (api.llama_free)(ctx);
                    (api.llama_model_free)(model);
                }
                return Err(format!(
                    "PLE/GGUF embedding dim mismatch: llama={}, gguf={}, ple={}",
                    n_embd,
                    embd_tbl.n_embd,
                    ple_tbl.hidden_dim()
                ));
            }
            (Some(ple_tbl), Some(embd_tbl))
        } else {
            (None, None)
        };

        let batch_embd = if ple.is_some() { n_embd as i32 } else { 0 };
        let batch = unsafe { (api.llama_batch_init)(eff_batch as i32, batch_embd, cfg.max_seq as i32) };

        Ok(Self {
            api,
            model,
            ctx,
            mem,
            batch,
            n_vocab,
            n_embd,
            n_ctx: cfg.n_ctx,
            n_batch: eff_batch,
            max_seq: cfg.max_seq,
            eos_token_id,
            mode: cfg.mode,
            ple,
            embd_table,
            pos: 0,
            ctx_tail: Vec::with_capacity(2),
            prev_ctx_tail: Vec::with_capacity(2),
            last_tok_id: None,
            last_lp: None,
            prev_last_lp: None,
            h_scratch: Vec::new(),
        })
    }

    #[inline]
    pub fn has_ple(&self) -> bool {
        self.ple.is_some()
    }

    #[inline]
    pub fn mode(&self) -> BackendMode {
        self.mode
    }

    /// Tokens a context may have, leaving room for a tree after it. A single text of
    /// more tokens than that (`eval_chain`) is an error after so long a context.
    #[inline]
    pub fn context_limit(&self) -> usize {
        self.n_ctx.saturating_sub(self.tree_limit())
    }

    /// Nodes of the largest tree evaluated in one pass.
    #[inline]
    pub fn tree_limit(&self) -> usize {
        self.max_seq.saturating_sub(1).min(self.n_batch)
    }

    #[inline]
    pub fn n_embd(&self) -> usize {
        self.n_embd
    }

    #[inline]
    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    #[inline]
    pub fn ple_table(&self) -> Option<&PleTable> {
        self.ple.as_ref()
    }

    #[inline]
    pub fn embd_table(&self) -> Option<&GgufEmbeddingTable> {
        self.embd_table.as_ref()
    }

    /// Compute PLE embeddings for `(t0, t1, t2, has_p, has_gp)` into `dst` (`[L * n_embd]`).
    pub fn compute_ple_embd(
        &mut self,
        t0_u32: &[u32],
        t1: &[i64],
        t2: &[i64],
        has_p: &[bool],
        has_gp: &[bool],
        dst: &mut [f32],
    ) -> Result<(), String> {
        let Some(ref ple) = self.ple else {
            return Err("PLE is not loaded".into());
        };
        let Some(ref embd_tbl) = self.embd_table else {
            return Err("GGUF embedding table is not loaded".into());
        };
        let n = t0_u32.len();
        let needed = n * self.n_embd;
        if self.h_scratch.len() < needed {
            self.h_scratch.resize(needed, 0.0);
        }
        embd_tbl
            .lookup_into(t0_u32, &mut self.h_scratch[..needed])
            .map_err(|e| e.to_string())?;
        let t0_i64: Vec<i64> = t0_u32.iter().map(|&x| x as i64).collect();
        ple.compute_embd(
            &self.h_scratch[..needed],
            &t0_i64,
            t1,
            t2,
            has_p,
            has_gp,
            dst,
        );
        Ok(())
    }

    #[inline]
    unsafe fn batch_set_row(&mut self, row: usize, token: u32, pos: usize, seqs: &[i32], logits: bool) {
        if self.ple.is_none() {
            *self.batch.token.add(row) = token as i32;
        }
        *self.batch.pos.add(row) = pos as i32;
        *self.batch.n_seq_id.add(row) = seqs.len() as i32;
        let dst_seq = *self.batch.seq_id.add(row);
        for (j, &s) in seqs.iter().enumerate() {
            *dst_seq.add(j) = s;
        }
        *self.batch.logits.add(row) = if logits { 1 } else { 0 };
    }

    fn decode_batch(&mut self, n_tokens: usize) -> Result<(), String> {
        self.batch.n_tokens = n_tokens as i32;
        let rc = unsafe { (self.api.llama_decode)(self.ctx, self.batch) };
        if rc != 0 {
            return Err(format!("llama_decode failed with rc={}", rc));
        }
        Ok(())
    }

    fn read_logprobs(&self, row: usize) -> Result<Vec<f32>, String> {
        let ptr = unsafe { (self.api.llama_get_logits_ith)(self.ctx, row as i32) };
        if ptr.is_null() {
            return Err(format!("llama_get_logits_ith({}) returned NULL", row));
        }
        let logits = unsafe { std::slice::from_raw_parts(ptr, self.n_vocab) };
        Ok(log_softmax_f32(logits))
    }

    fn read_logprobs_into_f16(&self, row: usize, dst: &mut Vec<u16>) -> Result<(), String> {
        let ptr = unsafe { (self.api.llama_get_logits_ith)(self.ctx, row as i32) };
        if ptr.is_null() {
            return Err(format!("llama_get_logits_ith({}) returned NULL", row));
        }
        let logits = unsafe { std::slice::from_raw_parts(ptr, self.n_vocab) };
        log_softmax_into_f16(logits, dst);
        Ok(())
    }

    fn feed_tokens_internal(&mut self, tokens: &[u32]) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        if self.pos + tokens.len() > self.context_limit() {
            return Err(format!(
                "context length {} + {} exceeds {} (n_ctx {})",
                self.pos,
                tokens.len(),
                self.context_limit(),
                self.n_ctx
            ));
        }

        let prev_lp_before = self.last_lp.clone();
        let prev_tail_before = self.ctx_tail.clone();
        let n = tokens.len();

        // Precompute PLE embeddings for all fed tokens if PLE is active.
        let all_embd = if self.ple.is_some() {
            let mut full: Vec<u32> = Vec::with_capacity(self.ctx_tail.len() + n);
            full.extend_from_slice(&self.ctx_tail);
            full.extend_from_slice(tokens);
            let off_tail = self.ctx_tail.len();

            let mut t1 = vec![0i64; n];
            let mut t2 = vec![0i64; n];
            let mut has_p = vec![false; n];
            let mut has_gp = vec![false; n];
            for i in 0..n {
                let idx = off_tail + i;
                if idx >= 1 {
                    t1[i] = full[idx - 1] as i64;
                    has_p[i] = true;
                }
                if idx >= 2 {
                    t2[i] = full[idx - 2] as i64;
                    has_gp[i] = true;
                }
            }
            let mut embd = vec![0.0f32; n * self.n_embd];
            self.compute_ple_embd(tokens, &t1, &t2, &has_p, &has_gp, &mut embd)?;
            Some(embd)
        } else {
            None
        };

        let mut captured_prev_lp: Option<Vec<f32>> = None;
        let mut captured_last_lp: Option<Vec<f32>> = None;

        let mut start = 0usize;
        while start < n {
            let end = (start + self.n_batch).min(n);
            let chunk_len = end - start;
            if let Some(ref embd) = all_embd {
                let src = &embd[start * self.n_embd..end * self.n_embd];
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(self.batch.embd, chunk_len * self.n_embd)
                };
                dst.copy_from_slice(src);
            }

            let mut prev_row: Option<usize> = None;
            let mut last_row: Option<usize> = None;
            for i in 0..chunk_len {
                let global_idx = start + i;
                let want_prev = n >= 2 && global_idx == n - 2;
                let want_last = global_idx == n - 1;
                if want_prev {
                    prev_row = Some(i);
                }
                if want_last {
                    last_row = Some(i);
                }
                unsafe {
                    self.batch_set_row(
                        i,
                        tokens[global_idx],
                        self.pos + i,
                        &[0],
                        want_prev || want_last,
                    );
                }
            }

            self.decode_batch(chunk_len)?;
            self.pos += chunk_len;

            if let Some(r) = prev_row {
                captured_prev_lp = Some(self.read_logprobs(r)?);
            }
            if let Some(r) = last_row {
                captured_last_lp = Some(self.read_logprobs(r)?);
            }
            start = end;
        }

        // Update ctx_tail & prev_ctx_tail (exact match to zhiyin/lm.py::_feed_ids).
        let mut new_tail = prev_tail_before.clone();
        new_tail.extend_from_slice(tokens);
        if new_tail.len() > 2 {
            new_tail = new_tail[new_tail.len() - 2..].to_vec();
        }
        self.ctx_tail = new_tail;

        if n >= 2 {
            let mut pt = prev_tail_before;
            pt.extend_from_slice(&tokens[..n - 1]);
            if pt.len() > 2 {
                pt = pt[pt.len() - 2..].to_vec();
            }
            self.prev_ctx_tail = pt;
            self.prev_last_lp = captured_prev_lp;
        } else {
            self.prev_ctx_tail = prev_tail_before;
            self.prev_last_lp = prev_lp_before;
        }

        self.last_tok_id = Some(tokens[n - 1]);
        self.last_lp = captured_last_lp;
        Ok(())
    }

    /// Evaluate a single batch of `nodes` (`nodes.len() <= min(max_seq - 1, n_batch)`).
    fn eval_tree_single_batch(
        &mut self,
        nodes: &[TreeNode],
        base: EvalBase,
    ) -> Result<Vec<Vec<f32>>, String> {
        let m = nodes.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        let base_pos = match base {
            EvalBase::Current => self.pos,
            EvalBase::Prev => {
                if self.pos < 2 {
                    return Err("EvalBase::Prev requires context length >= 2".into());
                }
                self.pos - 1
            }
        };
        if base_pos + m > self.n_ctx {
            return Err(format!(
                "tree eval overflows n_ctx ({} + {} > {})",
                base_pos, m, self.n_ctx
            ));
        }

        // Compute depth and ancestor-propagation sequence lists.
        let mut depths = vec![0usize; m];
        let mut seqs: Vec<Vec<i32>> = (0..m).map(|i| vec![(i + 1) as i32]).collect();
        for i in 0..m {
            if let Some(p) = nodes[i].parent {
                if p >= i {
                    return Err(format!(
                        "tree nodes must be topologically sorted (node {} has parent {})",
                        i, p
                    ));
                }
                depths[i] = depths[p] + 1;
                let mut anc = Some(p);
                while let Some(a) = anc {
                    seqs[a].push((i + 1) as i32);
                    anc = nodes[a].parent;
                }
            }
        }

        // Compute Layer-0 PLE embeddings if active.
        if self.ple.is_some() {
            let tail: &[u32] = match base {
                EvalBase::Current => &self.ctx_tail,
                EvalBase::Prev => &self.prev_ctx_tail,
            };
            let n_tail = tail.len();
            let mut t0 = vec![0u32; m];
            let mut t1 = vec![0i64; m];
            let mut t2 = vec![0i64; m];
            let mut has_p = vec![false; m];
            let mut has_gp = vec![false; m];

            for i in 0..m {
                t0[i] = nodes[i].token;
                match nodes[i].parent {
                    None => {
                        if n_tail >= 1 {
                            t1[i] = tail[n_tail - 1] as i64;
                            has_p[i] = true;
                        }
                        if n_tail >= 2 {
                            t2[i] = tail[n_tail - 2] as i64;
                            has_gp[i] = true;
                        }
                    }
                    Some(p1) => {
                        t1[i] = nodes[p1].token as i64;
                        has_p[i] = true;
                        match nodes[p1].parent {
                            None => {
                                if n_tail >= 1 {
                                    t2[i] = tail[n_tail - 1] as i64;
                                    has_gp[i] = true;
                                }
                            }
                            Some(p2) => {
                                t2[i] = nodes[p2].token as i64;
                                has_gp[i] = true;
                            }
                        }
                    }
                }
            }

            let mut embd = vec![0.0f32; m * self.n_embd];
            self.compute_ple_embd(&t0, &t1, &t2, &has_p, &has_gp, &mut embd)?;
            let dst = unsafe { std::slice::from_raw_parts_mut(self.batch.embd, m * self.n_embd) };
            dst.copy_from_slice(&embd);
        }

        // Copy context KV prefix from sequence 0 into sequences 1..=m.
        // For EvalBase::Prev, copy only positions [0, pos - 1) so the final context token is excluded.
        let (cp_p0, cp_p1) = match base {
            EvalBase::Current => (-1i32, -1i32),
            EvalBase::Prev => (0i32, base_pos as i32),
        };
        for i in 0..m {
            unsafe {
                (self.api.llama_memory_seq_cp)(self.mem, 0, (i + 1) as i32, cp_p0, cp_p1);
            }
        }

        for i in 0..m {
            unsafe {
                self.batch_set_row(i, nodes[i].token, base_pos + depths[i], &seqs[i], true);
            }
        }

        let res = (|| -> Result<Vec<Vec<f32>>, String> {
            self.decode_batch(m)?;
            let mut out = Vec::with_capacity(m);
            for i in 0..m {
                out.push(self.read_logprobs(i)?);
            }
            Ok(out)
        })();

        // Always remove temporary sequences 1..=m regardless of decode success.
        for i in 0..m {
            unsafe {
                (self.api.llama_memory_seq_rm)(self.mem, (i + 1) as i32, -1, -1);
            }
        }

        res
    }

    /// Zero-churn f16 variant of `eval_tree_single_batch`: writes directly into
    /// recycled `Vec<u16>` slabs from `pool` (zero 128 KiB `Vec<f32>` allocations)
    /// and skips logits for already-computed ancestors (`!want_logits[i]`).
    fn eval_tree_single_batch_f16(
        &mut self,
        nodes: &[TreeNode],
        base: EvalBase,
        want_logits: &[bool],
        pool: &mut Vec<Vec<u16>>,
    ) -> Result<Vec<Option<Vec<u16>>>, String> {
        let m = nodes.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        let base_pos = match base {
            EvalBase::Current => self.pos,
            EvalBase::Prev => {
                if self.pos < 2 {
                    return Err("EvalBase::Prev requires context length >= 2".into());
                }
                self.pos - 1
            }
        };
        if base_pos + m > self.n_ctx {
            return Err(format!(
                "tree eval overflows n_ctx ({} + {} > {})",
                base_pos, m, self.n_ctx
            ));
        }

        let mut depths = vec![0usize; m];
        let mut seqs: Vec<Vec<i32>> = (0..m).map(|i| vec![(i + 1) as i32]).collect();
        for i in 0..m {
            if let Some(p) = nodes[i].parent {
                if p >= i {
                    return Err(format!(
                        "tree nodes must be topologically sorted (node {} has parent {})",
                        i, p
                    ));
                }
                depths[i] = depths[p] + 1;
                let mut anc = Some(p);
                while let Some(a) = anc {
                    seqs[a].push((i + 1) as i32);
                    anc = nodes[a].parent;
                }
            }
        }

        if self.ple.is_some() {
            let tail: &[u32] = match base {
                EvalBase::Current => &self.ctx_tail,
                EvalBase::Prev => &self.prev_ctx_tail,
            };
            let n_tail = tail.len();
            let mut t0 = vec![0u32; m];
            let mut t1 = vec![0i64; m];
            let mut t2 = vec![0i64; m];
            let mut has_p = vec![false; m];
            let mut has_gp = vec![false; m];

            for i in 0..m {
                t0[i] = nodes[i].token;
                match nodes[i].parent {
                    None => {
                        if n_tail >= 1 {
                            t1[i] = tail[n_tail - 1] as i64;
                            has_p[i] = true;
                        }
                        if n_tail >= 2 {
                            t2[i] = tail[n_tail - 2] as i64;
                            has_gp[i] = true;
                        }
                    }
                    Some(p1) => {
                        t1[i] = nodes[p1].token as i64;
                        has_p[i] = true;
                        match nodes[p1].parent {
                            None => {
                                if n_tail >= 1 {
                                    t2[i] = tail[n_tail - 1] as i64;
                                    has_gp[i] = true;
                                }
                            }
                            Some(p2) => {
                                t2[i] = nodes[p2].token as i64;
                                has_gp[i] = true;
                            }
                        }
                    }
                }
            }

            let mut embd = vec![0.0f32; m * self.n_embd];
            self.compute_ple_embd(&t0, &t1, &t2, &has_p, &has_gp, &mut embd)?;
            let dst = unsafe { std::slice::from_raw_parts_mut(self.batch.embd, m * self.n_embd) };
            dst.copy_from_slice(&embd);
        }

        let (cp_p0, cp_p1) = match base {
            EvalBase::Current => (-1i32, -1i32),
            EvalBase::Prev => (0i32, base_pos as i32),
        };
        for i in 0..m {
            unsafe {
                (self.api.llama_memory_seq_cp)(self.mem, 0, (i + 1) as i32, cp_p0, cp_p1);
            }
        }
        for i in 0..m {
            unsafe {
                self.batch_set_row(
                    i,
                    nodes[i].token,
                    base_pos + depths[i],
                    &seqs[i],
                    want_logits[i],
                );
            }
        }

        let res = (|| -> Result<Vec<Option<Vec<u16>>>, String> {
            self.decode_batch(m)?;
            let mut out = Vec::with_capacity(m);
            for i in 0..m {
                if want_logits[i] {
                    let mut buf = pool
                        .pop()
                        .unwrap_or_else(|| Vec::with_capacity(self.n_vocab));
                    if let Err(err) = self.read_logprobs_into_f16(i, &mut buf) {
                        pool.push(buf);
                        for v in out.into_iter().flatten() {
                            pool.push(v);
                        }
                        return Err(err);
                    }
                    out.push(Some(buf));
                } else {
                    out.push(None);
                }
            }
            Ok(out)
        })();

        for i in 0..m {
            unsafe {
                (self.api.llama_memory_seq_rm)(self.mem, (i + 1) as i32, -1, -1);
            }
        }

        res
    }

    fn eval_chain_f16(
        &mut self,
        chain: &[u32],
        base: EvalBase,
        want_logits: &[bool],
        pool: &mut Vec<Vec<u16>>,
    ) -> Result<Vec<Option<Vec<u16>>>, String> {
        let base_pos = match base {
            EvalBase::Current => self.pos,
            EvalBase::Prev => {
                if self.pos < 2 {
                    return Err("EvalBase::Prev requires context length >= 2".into());
                }
                self.pos - 1
            }
        };
        let n = chain.len();
        if base_pos + n > self.n_ctx {
            return Err("chain overflows n_ctx".into());
        }

        let all_embd = if self.ple.is_some() {
            let tail: &[u32] = match base {
                EvalBase::Current => &self.ctx_tail,
                EvalBase::Prev => &self.prev_ctx_tail,
            };
            let mut full = Vec::with_capacity(tail.len() + n);
            full.extend_from_slice(tail);
            full.extend_from_slice(chain);
            let off_tail = tail.len();
            let mut t1 = vec![0i64; n];
            let mut t2 = vec![0i64; n];
            let mut has_p = vec![false; n];
            let mut has_gp = vec![false; n];
            for i in 0..n {
                let idx = off_tail + i;
                if idx >= 1 {
                    t1[i] = full[idx - 1] as i64;
                    has_p[i] = true;
                }
                if idx >= 2 {
                    t2[i] = full[idx - 2] as i64;
                    has_gp[i] = true;
                }
            }
            let mut embd = vec![0.0f32; n * self.n_embd];
            self.compute_ple_embd(chain, &t1, &t2, &has_p, &has_gp, &mut embd)?;
            Some(embd)
        } else {
            None
        };

        let (cp_p0, cp_p1) = match base {
            EvalBase::Current => (-1i32, -1i32),
            EvalBase::Prev => (0i32, base_pos as i32),
        };
        unsafe {
            (self.api.llama_memory_seq_cp)(self.mem, 0, 1, cp_p0, cp_p1);
        }

        let res = (|| -> Result<Vec<Option<Vec<u16>>>, String> {
            let mut out = Vec::with_capacity(n);
            let mut start = 0usize;
            while start < n {
                let end = (start + self.n_batch).min(n);
                let chunk_len = end - start;
                if let Some(ref embd) = all_embd {
                    let src = &embd[start * self.n_embd..end * self.n_embd];
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(self.batch.embd, chunk_len * self.n_embd)
                    };
                    dst.copy_from_slice(src);
                }
                for i in 0..chunk_len {
                    unsafe {
                        self.batch_set_row(
                            i,
                            chain[start + i],
                            base_pos + start + i,
                            &[1],
                            want_logits[start + i],
                        );
                    }
                }
                if let Err(err) = self.decode_batch(chunk_len) {
                    for v in out.into_iter().flatten() {
                        pool.push(v);
                    }
                    return Err(err);
                }
                for i in 0..chunk_len {
                    if want_logits[start + i] {
                        let mut buf = pool
                            .pop()
                            .unwrap_or_else(|| Vec::with_capacity(self.n_vocab));
                        if let Err(err) = self.read_logprobs_into_f16(i, &mut buf) {
                            pool.push(buf);
                            for v in out.into_iter().flatten() {
                                pool.push(v);
                            }
                            return Err(err);
                        }
                        out.push(Some(buf));
                    } else {
                        out.push(None);
                    }
                }
                start = end;
            }
            Ok(out)
        })();

        unsafe {
            (self.api.llama_memory_seq_rm)(self.mem, 1, -1, -1);
        }
        res
    }

    /// Evaluate a topologically ordered token tree directly into recycled f16 buffers from `pool`.
    pub fn eval_tree_f16(
        &mut self,
        nodes: &[TreeNode],
        base: EvalBase,
        pool: &mut Vec<Vec<u16>>,
    ) -> Result<Vec<Vec<u16>>, String> {
        if nodes.is_empty() {
            return Ok(Vec::new());
        }
        // Validate topological order (`parent < i`) and precompute depths up front so
        // cyclic or out-of-bounds parents always return `Err` instead of looping or panicking.
        let mut depths = vec![0usize; nodes.len()];
        for (i, node) in nodes.iter().enumerate() {
            if let Some(p) = node.parent {
                if p >= i {
                    return Err(format!(
                        "tree nodes must be topologically sorted (node {} has parent {})",
                        i, p
                    ));
                }
                depths[i] = depths[p] + 1;
            }
        }
        let limit = self.tree_limit();
        if nodes.len() <= limit {
            let want = vec![true; nodes.len()];
            let res = self.eval_tree_single_batch_f16(nodes, base, &want, pool)?;
            return Ok(res.into_iter().map(|r| r.unwrap()).collect());
        }

        let mut results: Vec<Option<Vec<u16>>> = vec![None; nodes.len()];
        let mut pending: Vec<usize> = (0..nodes.len()).collect();

        let run = (|| -> Result<(), String> {
            while !pending.is_empty() {
                // If any pending node exceeds `limit` in depth, evaluate the DEEPEST pending
                // chain in a single `eval_chain_f16` pass (O(D) instead of O(D^2)).
                let deepest = *pending.iter().max_by_key(|&&i| depths[i]).unwrap();
                if depths[deepest] + 1 > limit {
                    let mut chain_indices = Vec::with_capacity(depths[deepest] + 1);
                    let mut cur = Some(deepest);
                    while let Some(idx) = cur {
                        chain_indices.push(idx);
                        cur = nodes[idx].parent;
                    }
                    chain_indices.reverse();
                    let chain_toks: Vec<u32> =
                        chain_indices.iter().map(|&i| nodes[i].token).collect();
                    let want: Vec<bool> =
                        chain_indices.iter().map(|&i| results[i].is_none()).collect();
                    let lps = self.eval_chain_f16(&chain_toks, base, &want, pool)?;
                    for (orig_idx, lp_opt) in chain_indices.into_iter().zip(lps.into_iter()) {
                        if let Some(lp) = lp_opt {
                            results[orig_idx] = Some(lp);
                        }
                    }
                    pending.retain(|&idx| results[idx].is_none());
                    continue;
                }

                let mut included = vec![false; nodes.len()];
                let mut batch_orig: Vec<usize> = Vec::with_capacity(limit);

                for &target in &pending {
                    let mut needed = Vec::new();
                    let mut cur = Some(target);
                    while let Some(idx) = cur {
                        if !included[idx] {
                            needed.push(idx);
                        }
                        cur = nodes[idx].parent;
                    }
                    if batch_orig.len() + needed.len() > limit {
                        if batch_orig.is_empty() {
                            break;
                        }
                        continue;
                    }
                    needed.reverse();
                    for idx in needed {
                        included[idx] = true;
                        batch_orig.push(idx);
                    }
                }

                batch_orig.sort_unstable();
                let mut orig_to_local = vec![usize::MAX; nodes.len()];
                let mut sub_nodes = Vec::with_capacity(batch_orig.len());
                let mut want = Vec::with_capacity(batch_orig.len());
                for (local_i, &orig_i) in batch_orig.iter().enumerate() {
                    orig_to_local[orig_i] = local_i;
                    let local_parent = nodes[orig_i].parent.map(|p| orig_to_local[p]);
                    sub_nodes.push(TreeNode {
                        token: nodes[orig_i].token,
                        parent: local_parent,
                    });
                    want.push(results[orig_i].is_none());
                }

                let lps = self.eval_tree_single_batch_f16(&sub_nodes, base, &want, pool)?;
                for (orig_i, lp_opt) in batch_orig.into_iter().zip(lps.into_iter()) {
                    if let Some(lp) = lp_opt {
                        results[orig_i] = Some(lp);
                    }
                }
                pending.retain(|&idx| results[idx].is_none());
            }
            Ok(())
        })();

        if let Err(err) = run {
            for v in results.into_iter().flatten() {
                pool.push(v);
            }
            return Err(err);
        }

        Ok(results.into_iter().map(|r| r.unwrap()).collect())
    }

    /// Evaluate a single long chain `tokens` (> batch limit) in sequence 1.
    fn eval_chain(&mut self, chain: &[u32], base: EvalBase) -> Result<Vec<Vec<f32>>, String> {
        let base_pos = match base {
            EvalBase::Current => self.pos,
            EvalBase::Prev => {
                if self.pos < 2 {
                    return Err("EvalBase::Prev requires context length >= 2".into());
                }
                self.pos - 1
            }
        };
        let n = chain.len();
        if base_pos + n > self.n_ctx {
            return Err("chain overflows n_ctx".into());
        }

        let all_embd = if self.ple.is_some() {
            let tail: &[u32] = match base {
                EvalBase::Current => &self.ctx_tail,
                EvalBase::Prev => &self.prev_ctx_tail,
            };
            let mut full = Vec::with_capacity(tail.len() + n);
            full.extend_from_slice(tail);
            full.extend_from_slice(chain);
            let off_tail = tail.len();
            let mut t1 = vec![0i64; n];
            let mut t2 = vec![0i64; n];
            let mut has_p = vec![false; n];
            let mut has_gp = vec![false; n];
            for i in 0..n {
                let idx = off_tail + i;
                if idx >= 1 {
                    t1[i] = full[idx - 1] as i64;
                    has_p[i] = true;
                }
                if idx >= 2 {
                    t2[i] = full[idx - 2] as i64;
                    has_gp[i] = true;
                }
            }
            let mut embd = vec![0.0f32; n * self.n_embd];
            self.compute_ple_embd(chain, &t1, &t2, &has_p, &has_gp, &mut embd)?;
            Some(embd)
        } else {
            None
        };

        let (cp_p0, cp_p1) = match base {
            EvalBase::Current => (-1i32, -1i32),
            EvalBase::Prev => (0i32, base_pos as i32),
        };
        unsafe {
            (self.api.llama_memory_seq_cp)(self.mem, 0, 1, cp_p0, cp_p1);
        }

        let res = (|| -> Result<Vec<Vec<f32>>, String> {
            let mut out = Vec::with_capacity(n);
            let mut start = 0usize;
            while start < n {
                let end = (start + self.n_batch).min(n);
                let chunk_len = end - start;
                if let Some(ref embd) = all_embd {
                    let src = &embd[start * self.n_embd..end * self.n_embd];
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(self.batch.embd, chunk_len * self.n_embd)
                    };
                    dst.copy_from_slice(src);
                }
                for i in 0..chunk_len {
                    unsafe {
                        self.batch_set_row(i, chain[start + i], base_pos + start + i, &[1], true);
                    }
                }
                self.decode_batch(chunk_len)?;
                for i in 0..chunk_len {
                    out.push(self.read_logprobs(i)?);
                }
                start = end;
            }
            Ok(out)
        })();

        unsafe {
            (self.api.llama_memory_seq_rm)(self.mem, 1, -1, -1);
        }
        res
    }
}

impl LmBackend for LlamaBackend {
    #[inline]
    fn vocab_size(&self) -> usize {
        self.n_vocab
    }

    #[inline]
    fn pos(&self) -> usize {
        self.pos
    }

    #[inline]
    fn last_lp(&self) -> Option<&[f32]> {
        self.last_lp.as_deref()
    }

    #[inline]
    fn prev_last_lp(&self) -> Option<&[f32]> {
        self.prev_last_lp.as_deref()
    }

    #[inline]
    fn last_token_id(&self) -> Option<u32> {
        self.last_tok_id
    }

    fn reset(&mut self, tokens: &[u32]) -> Result<(), String> {
        unsafe {
            (self.api.llama_memory_clear)(self.mem, true);
        }
        self.pos = 0;
        self.ctx_tail.clear();
        self.prev_ctx_tail.clear();
        self.last_tok_id = None;
        self.last_lp = None;
        self.prev_last_lp = None;
        self.feed_tokens_internal(tokens)
    }

    fn append(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.feed_tokens_internal(tokens)
    }

    fn eval_tree(&mut self, nodes: &[TreeNode], base: EvalBase) -> Result<Vec<Vec<f32>>, String> {
        if nodes.is_empty() {
            return Ok(Vec::new());
        }
        let mut depths = vec![0usize; nodes.len()];
        for (i, node) in nodes.iter().enumerate() {
            if let Some(p) = node.parent {
                if p >= i {
                    return Err(format!(
                        "tree nodes must be topologically sorted (node {} has parent {})",
                        i, p
                    ));
                }
                depths[i] = depths[p] + 1;
            }
        }
        let limit = self.tree_limit();
        if nodes.len() <= limit {
            return self.eval_tree_single_batch(nodes, base);
        }

        // Partition larger trees into chunks of size <= limit, bringing along required ancestors.
        let mut results: Vec<Option<Vec<f32>>> = vec![None; nodes.len()];
        let mut pending: Vec<usize> = (0..nodes.len()).collect();

        while !pending.is_empty() {
            let deepest = *pending.iter().max_by_key(|&&i| depths[i]).unwrap();
            if depths[deepest] + 1 > limit {
                let mut chain_indices = Vec::with_capacity(depths[deepest] + 1);
                let mut cur = Some(deepest);
                while let Some(idx) = cur {
                    chain_indices.push(idx);
                    cur = nodes[idx].parent;
                }
                chain_indices.reverse();
                let chain_toks: Vec<u32> = chain_indices.iter().map(|&i| nodes[i].token).collect();
                let lps = self.eval_chain(&chain_toks, base)?;
                for (orig_idx, lp) in chain_indices.into_iter().zip(lps.into_iter()) {
                    if results[orig_idx].is_none() {
                        results[orig_idx] = Some(lp);
                    }
                }
                pending.retain(|&idx| results[idx].is_none());
                continue;
            }

            // Collect nodes + their ancestors into a sub-batch up to `limit`.
            let mut included = vec![false; nodes.len()];
            let mut batch_orig: Vec<usize> = Vec::with_capacity(limit);

            for &target in &pending {
                let mut needed = Vec::new();
                let mut cur = Some(target);
                while let Some(idx) = cur {
                    if !included[idx] {
                        needed.push(idx);
                    }
                    cur = nodes[idx].parent;
                }
                if batch_orig.len() + needed.len() > limit {
                    if batch_orig.is_empty() {
                        // Should not happen because chain check handled > limit above.
                        break;
                    }
                    continue;
                }
                needed.reverse();
                for idx in needed {
                    included[idx] = true;
                    batch_orig.push(idx);
                }
            }

            batch_orig.sort_unstable();
            let mut orig_to_local = vec![usize::MAX; nodes.len()];
            let mut sub_nodes = Vec::with_capacity(batch_orig.len());
            for (local_i, &orig_i) in batch_orig.iter().enumerate() {
                orig_to_local[orig_i] = local_i;
                let local_parent = nodes[orig_i].parent.map(|p| orig_to_local[p]);
                sub_nodes.push(TreeNode {
                    token: nodes[orig_i].token,
                    parent: local_parent,
                });
            }

            let lps = self.eval_tree_single_batch(&sub_nodes, base)?;
            for (orig_i, lp) in batch_orig.into_iter().zip(lps.into_iter()) {
                if results[orig_i].is_none() {
                    results[orig_i] = Some(lp);
                }
            }
            pending.retain(|&idx| results[idx].is_none());
        }

        Ok(results.into_iter().map(|r| r.unwrap()).collect())
    }

    fn trim(&mut self, level: TrimLevel) {
        if level == TrimLevel::Aggressive {
            self.h_scratch = Vec::new();
            if let Some(ref ple) = self.ple {
                ple.trim();
            }
            if let Some(ref embd) = self.embd_table {
                embd.trim();
            }
        }
    }
}
