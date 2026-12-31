//! C-ABI bindings for `libllama` (pinned to llama-cpp-python 0.3.38 / llama.cpp b-series ABI).
//!
//! Supports two linkage modes:
//! 1. Default dynamic loading (`dlopen`/`dlsym`) locating `libllama.dylib` / `libllama.so`
//!    via `ZHIYIN_LLAMA_LIB`, relative `.venv` / sibling paths, or system search paths.
//! 2. Static linking (`--features static-llama` with `ZHIYIN_LLAMA_STATIC_DIR`) for M3 builds.

#[cfg(all(not(feature = "static-llama"), unix))]
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_float, c_int, c_uint, c_void};
use std::path::Path;
#[cfg(not(feature = "static-llama"))]
use std::path::PathBuf;
#[cfg(not(feature = "static-llama"))]
use std::ptr;

pub type LlamaToken = i32;
pub type LlamaPos = i32;
pub type LlamaSeqId = i32;

pub const LLAMA_LOAD_MODE_AUTO: c_int = -1;
pub const LLAMA_LOAD_MODE_MMAP: c_int = 1;

/// `enum ggml_backend_dev_type` in `ggml-backend.h`.
pub const GGML_BACKEND_DEVICE_TYPE_CPU: c_int = 0;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LlamaModelParams {
    pub devices: *mut *mut c_void,
    pub tensor_buft_overrides: *const c_void,
    pub n_gpu_layers: c_int,
    pub split_mode: c_int,
    pub load_mode: c_int,
    pub lazy_mode: c_int,
    pub main_gpu: c_int,
    pub tensor_split: *const c_float,
    pub progress_callback: Option<unsafe extern "C" fn(c_float, *mut c_void) -> bool>,
    pub progress_callback_user_data: *mut c_void,
    pub kv_overrides: *const c_void,
    pub vocab_only: bool,
    pub check_tensors: bool,
    pub use_extra_bufts: bool,
    pub no_host: bool,
    pub no_alloc: bool,
    pub load_mtp: bool,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LlamaContextParams {
    pub n_ctx: c_uint,
    pub n_batch: c_uint,
    pub n_ubatch: c_uint,
    pub n_seq_max: c_uint,
    pub n_rs_seq: c_uint,
    pub n_outputs_max: c_uint,
    pub n_outputs_max_per_seq: c_uint,
    pub n_threads: c_int,
    pub n_threads_batch: c_int,
    pub ctx_type: c_int,
    pub rope_scaling_type: c_int,
    pub pooling_type: c_int,
    pub attention_type: c_int,
    pub flash_attn_type: c_int,
    pub rope_freq_base: c_float,
    pub rope_freq_scale: c_float,
    pub yarn_ext_factor: c_float,
    pub yarn_attn_factor: c_float,
    pub yarn_beta_fast: c_float,
    pub yarn_beta_slow: c_float,
    pub yarn_orig_ctx: c_uint,
    pub cb_eval: *mut c_void,
    pub cb_eval_user_data: *mut c_void,
    pub type_k: c_int,
    pub type_v: c_int,
    pub moe_cache_size: usize,
    pub moe_cache_cpu_share: c_float,
    pub abort_callback: *mut c_void,
    pub abort_callback_data: *mut c_void,
    pub embeddings: bool,
    pub offload_kqv: bool,
    pub no_perf: bool,
    pub op_offload: bool,
    pub swa_full: bool,
    pub kv_unified: bool,
    pub samplers: *const c_void,
    pub n_samplers: usize,
    pub ctx_other: *mut c_void,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LlamaBatch {
    pub n_tokens: c_int,
    pub token: *mut LlamaToken,
    pub embd: *mut c_float,
    pub pos: *mut LlamaPos,
    pub n_seq_id: *mut c_int,
    pub seq_id: *mut *mut LlamaSeqId,
    pub logits: *mut i8,
}

pub type GgmlLogCallback = unsafe extern "C" fn(level: c_int, text: *const c_char, user_data: *mut c_void);

pub unsafe extern "C" fn noop_log_callback(_level: c_int, _text: *const c_char, _user_data: *mut c_void) {}

#[cfg(feature = "static-llama")]
extern "C" {
    fn llama_backend_init();
    fn llama_backend_free();
    fn llama_log_set(log_callback: Option<GgmlLogCallback>, user_data: *mut c_void);
    fn llama_model_default_params() -> LlamaModelParams;
    fn llama_model_load_from_file(path_model: *const c_char, params: LlamaModelParams) -> *mut c_void;
    fn llama_model_free(model: *mut c_void);
    fn llama_context_default_params() -> LlamaContextParams;
    fn llama_init_from_model(model: *mut c_void, params: LlamaContextParams) -> *mut c_void;
    fn llama_free(ctx: *mut c_void);
    fn llama_get_memory(ctx: *const c_void) -> *mut c_void;
    fn llama_memory_clear(mem: *mut c_void, data: bool);
    fn llama_memory_seq_cp(mem: *mut c_void, seq_id_src: LlamaSeqId, seq_id_dst: LlamaSeqId, p0: LlamaPos, p1: LlamaPos);
    fn llama_memory_seq_rm(mem: *mut c_void, seq_id: LlamaSeqId, p0: LlamaPos, p1: LlamaPos) -> bool;
    fn llama_model_get_vocab(model: *const c_void) -> *const c_void;
    fn llama_vocab_n_tokens(vocab: *const c_void) -> c_int;
    fn llama_vocab_eos(vocab: *const c_void) -> LlamaToken;
    fn llama_model_n_embd(model: *const c_void) -> c_int;
    fn llama_batch_init(n_tokens: c_int, embd: c_int, n_seq_max: c_int) -> LlamaBatch;
    fn llama_batch_free(batch: LlamaBatch);
    fn llama_decode(ctx: *mut c_void, batch: LlamaBatch) -> c_int;
    fn llama_get_logits_ith(ctx: *mut c_void, i: c_int) -> *mut c_float;
    fn ggml_backend_dev_by_type(type_: c_int) -> *mut c_void;
}

#[cfg(static_metal)]
extern "C" {
    fn ggml_backend_metal_reg() -> *mut c_void;
    fn ggml_backend_register(reg: *mut c_void);
}

/// Have ggml know the GPU, before the first model on it is loaded.
///
/// Our archives (`tools/build_llama_static.sh`) leave Metal out of ggml's registry,
/// which would otherwise start it, and compile its shaders, for a model on the CPU
/// too. Any other `libllama` has registered what it has by itself.
///
/// No other thread may be using the registry meanwhile, as by loading a model.
pub fn register_metal() {
    #[cfg(static_metal)]
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        // SAFETY: ggml's own functions; registering a backend again does nothing.
        ONCE.call_once(|| unsafe { ggml_backend_register(ggml_backend_metal_reg()) });
    }
}

/// Resolved function table for `libllama` (either static or dynamically loaded).
pub struct LlamaApi {
    #[cfg(not(feature = "static-llama"))]
    _handle: *mut c_void,
    pub llama_backend_init: unsafe extern "C" fn(),
    pub llama_backend_free: unsafe extern "C" fn(),
    pub llama_log_set: unsafe extern "C" fn(Option<GgmlLogCallback>, *mut c_void),
    pub llama_model_default_params: unsafe extern "C" fn() -> LlamaModelParams,
    pub llama_model_load_from_file: unsafe extern "C" fn(*const c_char, LlamaModelParams) -> *mut c_void,
    pub llama_model_free: unsafe extern "C" fn(*mut c_void),
    pub llama_context_default_params: unsafe extern "C" fn() -> LlamaContextParams,
    pub llama_init_from_model: unsafe extern "C" fn(*mut c_void, LlamaContextParams) -> *mut c_void,
    pub llama_free: unsafe extern "C" fn(*mut c_void),
    pub llama_get_memory: unsafe extern "C" fn(*const c_void) -> *mut c_void,
    pub llama_memory_clear: unsafe extern "C" fn(*mut c_void, bool),
    pub llama_memory_seq_cp: unsafe extern "C" fn(*mut c_void, LlamaSeqId, LlamaSeqId, LlamaPos, LlamaPos),
    pub llama_memory_seq_rm: unsafe extern "C" fn(*mut c_void, LlamaSeqId, LlamaPos, LlamaPos) -> bool,
    pub llama_model_get_vocab: unsafe extern "C" fn(*const c_void) -> *const c_void,
    pub llama_vocab_n_tokens: unsafe extern "C" fn(*const c_void) -> c_int,
    pub llama_vocab_eos: unsafe extern "C" fn(*const c_void) -> LlamaToken,
    pub llama_model_n_embd: unsafe extern "C" fn(*const c_void) -> c_int,
    pub llama_batch_init: unsafe extern "C" fn(c_int, c_int, c_int) -> LlamaBatch,
    pub llama_batch_free: unsafe extern "C" fn(LlamaBatch),
    pub llama_decode: unsafe extern "C" fn(*mut c_void, LlamaBatch) -> c_int,
    pub llama_get_logits_ith: unsafe extern "C" fn(*mut c_void, c_int) -> *mut c_float,
    /// `None` where only `libggml` exports it and the handle of `libllama` does not
    /// reach it (Windows).
    pub ggml_backend_dev_by_type: Option<unsafe extern "C" fn(c_int) -> *mut c_void>,
}

unsafe impl Send for LlamaApi {}
unsafe impl Sync for LlamaApi {}

#[cfg(feature = "static-llama")]
impl LlamaApi {
    pub fn load(_explicit_path: Option<&Path>) -> Result<Self, String> {
        Ok(Self {
            llama_backend_init,
            llama_backend_free,
            llama_log_set,
            llama_model_default_params,
            llama_model_load_from_file,
            llama_model_free,
            llama_context_default_params,
            llama_init_from_model,
            llama_free,
            llama_get_memory,
            llama_memory_clear,
            llama_memory_seq_cp,
            llama_memory_seq_rm,
            llama_model_get_vocab,
            llama_vocab_n_tokens,
            llama_vocab_eos,
            llama_model_n_embd,
            llama_batch_init,
            llama_batch_free,
            llama_decode,
            llama_get_logits_ith,
            ggml_backend_dev_by_type: Some(ggml_backend_dev_by_type),
        })
    }
}

#[cfg(all(not(feature = "static-llama"), windows))]
mod win32 {
    use std::ffi::c_void;
    use std::os::raw::c_char;

    pub type HModule = *mut c_void;

    extern "system" {
        pub fn LoadLibraryW(lpLibFileName: *const u16) -> HModule;
        pub fn GetProcAddress(hModule: HModule, lpProcName: *const c_char) -> *mut c_void;
    }
}

#[cfg(not(feature = "static-llama"))]
impl LlamaApi {
    #[cfg(unix)]
    fn dlopen_path(path: &Path) -> Result<*mut c_void, String> {
        let cstr = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| "library path contains interior NUL".to_string())?;
        let h = unsafe { libc::dlopen(cstr.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if !h.is_null() {
            return Ok(h.cast());
        }
        let err_ptr = unsafe { libc::dlerror() };
        if !err_ptr.is_null() {
            Err(unsafe { CStr::from_ptr(err_ptr).to_string_lossy().into_owned() })
        } else {
            Err("dlopen returned null".to_string())
        }
    }

    #[cfg(windows)]
    fn dlopen_path(path: &Path) -> Result<*mut c_void, String> {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let h = unsafe { win32::LoadLibraryW(wide.as_ptr()) };
        if !h.is_null() {
            Ok(h)
        } else {
            Err(std::io::Error::last_os_error().to_string())
        }
    }

    #[cfg(unix)]
    unsafe fn dlsym_raw(handle: *mut c_void, name: &[u8]) -> *mut c_void {
        libc::dlsym(handle.cast(), name.as_ptr() as *const c_char).cast()
    }

    #[cfg(windows)]
    unsafe fn dlsym_raw(handle: *mut c_void, name: &[u8]) -> *mut c_void {
        win32::GetProcAddress(handle, name.as_ptr() as *const c_char)
    }

    pub fn load(explicit_path: Option<&Path>) -> Result<Self, String> {
        let candidates = Self::discover_candidates(explicit_path);
        let mut last_err = String::from("no candidate libllama path found");
        let mut handle = ptr::null_mut();

        for cand in &candidates {
            match Self::dlopen_path(cand) {
                Ok(h) => {
                    handle = h;
                    break;
                }
                Err(err) => {
                    last_err = err;
                }
            }
        }

        if handle.is_null() {
            return Err(format!(
                "Failed to load libllama (tried {} paths; set ZHIYIN_LLAMA_LIB). Last error: {}",
                candidates.len(),
                last_err
            ));
        }

        unsafe fn sym<T>(handle: *mut c_void, name: &[u8]) -> Result<T, String> {
            let ptr = LlamaApi::dlsym_raw(handle, name);
            if ptr.is_null() {
                let s = std::str::from_utf8(&name[..name.len() - 1]).unwrap_or("?");
                return Err(format!("Missing symbol `{}` in libllama", s));
            }
            Ok(std::mem::transmute_copy::<*mut c_void, T>(&ptr))
        }

        unsafe {
            Ok(Self {
                _handle: handle,
                llama_backend_init: sym(handle, b"llama_backend_init\0")?,
                llama_backend_free: sym(handle, b"llama_backend_free\0")?,
                llama_log_set: sym(handle, b"llama_log_set\0")?,
                llama_model_default_params: sym(handle, b"llama_model_default_params\0")?,
                llama_model_load_from_file: sym(handle, b"llama_model_load_from_file\0")?,
                llama_model_free: sym(handle, b"llama_model_free\0")?,
                llama_context_default_params: sym(handle, b"llama_context_default_params\0")?,
                llama_init_from_model: sym(handle, b"llama_init_from_model\0")?,
                llama_free: sym(handle, b"llama_free\0")?,
                llama_get_memory: sym(handle, b"llama_get_memory\0")?,
                llama_memory_clear: sym(handle, b"llama_memory_clear\0")?,
                llama_memory_seq_cp: sym(handle, b"llama_memory_seq_cp\0")?,
                llama_memory_seq_rm: sym(handle, b"llama_memory_seq_rm\0")?,
                llama_model_get_vocab: sym(handle, b"llama_model_get_vocab\0")?,
                llama_vocab_n_tokens: sym(handle, b"llama_vocab_n_tokens\0")?,
                llama_vocab_eos: sym(handle, b"llama_vocab_eos\0")?,
                llama_model_n_embd: sym(handle, b"llama_model_n_embd\0")?,
                llama_batch_init: sym(handle, b"llama_batch_init\0")?,
                llama_batch_free: sym(handle, b"llama_batch_free\0")?,
                llama_decode: sym(handle, b"llama_decode\0")?,
                llama_get_logits_ith: sym(handle, b"llama_get_logits_ith\0")?,
                ggml_backend_dev_by_type: sym(handle, b"ggml_backend_dev_by_type\0").ok(),
            })
        }
    }

    fn discover_candidates(explicit_path: Option<&Path>) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let lib_name = if cfg!(target_os = "macos") {
            "libllama.dylib"
        } else if cfg!(target_os = "windows") {
            "llama.dll"
        } else {
            "libllama.so"
        };

        if let Some(p) = explicit_path {
            out.push(p.to_path_buf());
        }
        if let Ok(env_p) = std::env::var("ZHIYIN_LLAMA_LIB") {
            if !env_p.is_empty() {
                out.push(PathBuf::from(env_p));
            }
        }
        // Check VIRTUAL_ENV if active.
        if let Ok(venv) = std::env::var("VIRTUAL_ENV") {
            for py in ["python3.12", "python3.11", "python3.13", "python3.10"] {
                let p = PathBuf::from(&venv)
                    .join("lib")
                    .join(py)
                    .join("site-packages/llama_cpp/lib")
                    .join(lib_name);
                if p.is_file() && !out.contains(&p) {
                    out.push(p);
                }
            }
            let win_p = PathBuf::from(&venv)
                .join("Lib/site-packages/llama_cpp/lib")
                .join(lib_name);
            if win_p.is_file() && !out.contains(&win_p) {
                out.push(win_p);
            }
        }
        // Check executable directory and relative `.venv` walking up from cwd / executable directory.
        let mut roots = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            if let Some(p) = exe.parent() {
                let sibling = p.join(lib_name);
                if sibling.is_file() && !out.contains(&sibling) {
                    out.push(sibling);
                }
                roots.push(p.to_path_buf());
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            roots.push(cwd);
        }
        for root in roots {
            for anc in root.ancestors().take(6) {
                let venv = anc.join(".venv/lib");
                if let Ok(entries) = std::fs::read_dir(&venv) {
                    for entry in entries.flatten() {
                        let cand = entry
                            .path()
                            .join("site-packages/llama_cpp/lib")
                            .join(lib_name);
                        if cand.is_file() && !out.contains(&cand) {
                            out.push(cand);
                        }
                    }
                }
                let win_cand = anc
                    .join(".venv/Lib/site-packages/llama_cpp/lib")
                    .join(lib_name);
                if win_cand.is_file() && !out.contains(&win_cand) {
                    out.push(win_cand);
                }
            }
        }
        // Dynamic linker search name (DYLD_LIBRARY_PATH / LD_LIBRARY_PATH / @rpath / DLL dir).
        // Never probe unpinned system package managers (/opt/homebrew, /usr/local) whose
        // llama.cpp ABI may diverge from our pinned struct layouts; set ZHIYIN_LLAMA_LIB
        // explicitly if a custom system build is desired.
        out.push(PathBuf::from(lib_name));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn test_llama_struct_abi_sizes() {
        assert_eq!(size_of::<LlamaModelParams>(), 80);
        assert_eq!(size_of::<LlamaContextParams>(), 176);
        assert_eq!(size_of::<LlamaBatch>(), 56);
    }

    #[cfg(not(feature = "static-llama"))]
    #[test]
    fn test_discover_candidates_excludes_unpinned_system_prefixes() {
        let cands = LlamaApi::discover_candidates(None);
        for cand in &cands {
            let s = cand.to_string_lossy();
            assert!(
                !s.starts_with("/opt/homebrew/") && !s.starts_with("/usr/local/"),
                "unexpected unpinned fallback path: {s}"
            );
        }
    }
}
