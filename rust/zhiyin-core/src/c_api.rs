//! The C interface, `include/zhiyin_core.h`: see there for what each function
//! does and who owns what.
//!
//! No panic leaves it. One in an engine's call drops the LM, which is what it
//! most likely comes from ([`Engine::degrade`]); that call returns
//! `ZY_ERR_DEGRADED`, and the next ones work without the LM.

use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;

use serde_json::{json, Value};
use zhiyin_lm::context_lm::NativeContextLM;

use crate::char_ngram::CharNgramTable;
use crate::engine::panics::{catch, Panicked};
use crate::engine::{
    is_valid_text, is_valid_word, load_lm, Engine, EngineError, EngineOptions, Limit, LmDevice,
    LmOptions, DEFAULT_PREFIX_CACHE,
};
use crate::ranking::Ranked;

pub const ZY_API_VERSION: u32 = 1;

/// The enum `ZyStatus`.
pub type ZyStatus = i32;
pub const ZY_OK: ZyStatus = 0;
pub const ZY_ERR_INVALID_ARG: ZyStatus = -1;
pub const ZY_ERR_IO: ZyStatus = -2;
pub const ZY_ERR_MODEL: ZyStatus = -3;
pub const ZY_ERR_PANIC: ZyStatus = -4;
pub const ZY_ERR_DEGRADED: ZyStatus = -5;
pub const ZY_ERR_INTERNAL: ZyStatus = -6;

pub const ZY_BACKEND_CPU: i32 = 0;
pub const ZY_BACKEND_METAL: i32 = 1;
pub const ZY_BACKEND_AUTO: i32 = 2;

pub const ZY_TRIM_LIGHT: i32 = 0;
pub const ZY_TRIM_AGGRESSIVE: i32 = 1;
pub const ZY_TRIM_UNLOAD_LM: i32 = 2;

pub const ZY_PRECOMPUTE_AFTER_CONTEXT: i32 = 0;
pub const ZY_PRECOMPUTE_FOR_SYMBOL: i32 = 1;
pub const ZY_PRECOMPUTE_FOR_CANDIDATES: i32 = 2;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZyEngineConfig {
    pub api_version: u32,
    pub data_dir: *const c_char,
    pub lexicon_mmap: *const c_char,
    pub ngram_mmap: *const c_char,
    pub personal_path: *const c_char,
    pub config_path: *const c_char,
    pub builtin_packs_dir: *const c_char,
    pub user_packs_dir: *const c_char,
    pub messages_path: *const c_char,
    pub log_path: *const c_char,
    pub v03_dir: *const c_char,
    pub overrides_json: *const c_char,
    pub top_k: i32,
    pub exact_top: i32,
    pub prefix_budget: i32,
    pub max_prefix_cache: i32,
    pub enable_swaps: bool,
    pub enable_fuzzy: bool,
    pub enable_ngram_fusion: bool,
    pub load_enabled_packs: bool,
}

#[repr(C)]
pub struct ZyRankResult {
    pub candidates: *const *const c_char,
    pub count: usize,
    pub total_ms: f64,
    pub lm_ms: f64,
    pub scored: i32,
    pub degraded: bool,
}

/// A ranking and the texts it points to.
struct RankStorage {
    /// The candidates, each with a NUL after it.
    _texts: Vec<u8>,
    _places: Vec<*const c_char>,
    result: ZyRankResult,
}

impl RankStorage {
    fn new(ranked: &Ranked, degraded: bool) -> Self {
        let mut texts: Vec<u8> = Vec::new();
        let mut starts: Vec<usize> = Vec::with_capacity(ranked.words.len());
        for word in &ranked.words {
            starts.push(texts.len());
            // None has a NUL: the keys come as C strings.
            texts.extend(word.bytes().filter(|&byte| byte != 0));
            texts.push(0);
        }
        // Only now, as `texts` stays where it is.
        let places: Vec<*const c_char> = starts
            .into_iter()
            .map(|start| texts[start..].as_ptr().cast())
            .collect();
        let result = ZyRankResult {
            candidates: places.as_ptr(),
            count: places.len(),
            total_ms: ranked.timing.total_ms,
            lm_ms: ranked.timing.lm_ms,
            scored: i32::try_from(ranked.timing.scored).unwrap_or(i32::MAX),
            degraded,
        };
        Self {
            _texts: texts,
            _places: places,
            result,
        }
    }
}

/// The engine, and what its functions last gave the caller to read.
pub struct ZyEngine {
    engine: Engine,
    max_prefix_cache: usize,
    ranking: RankStorage,
    answer: CString,
    state: CString,
    undone: CString,
    error: CString,
}

/// An LM not attached yet.
pub struct ZyLm {
    lm: NativeContextLM,
    /// Whether the caller chose the size of its cache; else the engine does.
    has_cache_size: bool,
}

/// A character n-gram not attached yet.
pub struct ZyNgram {
    table: Arc<CharNgramTable>,
}

// ---------------------------------------------------------------- texts

/// `text` for C, which reads it up to a NUL.
fn to_c(text: impl Into<Vec<u8>>) -> CString {
    let mut bytes = text.into();
    bytes.retain(|&byte| byte != 0);
    CString::new(bytes).unwrap_or_default()
}

/// The text at `text`, or `None` for NULL.
///
/// # Safety
/// `text` is NULL or a C string that outlives `'a`.
unsafe fn optional_text<'a>(
    text: *const c_char,
    name: &str,
) -> Result<Option<&'a str>, EngineError> {
    if text.is_null() {
        return Ok(None);
    }
    match CStr::from_ptr(text).to_str() {
        Ok(text) => Ok(Some(text)),
        Err(_) => Err(invalid(format!("{name} is not UTF-8"))),
    }
}

/// # Safety
/// As [`optional_text`].
unsafe fn required_text<'a>(text: *const c_char, name: &str) -> Result<&'a str, EngineError> {
    optional_text(text, name)?.ok_or_else(|| invalid(format!("{name} is NULL")))
}

/// A path; NULL and "" are none.
///
/// # Safety
/// As [`optional_text`].
unsafe fn optional_path(text: *const c_char, name: &str) -> Result<Option<PathBuf>, EngineError> {
    let path = optional_text(text, name)?.filter(|path| !path.is_empty());
    Ok(path.map(PathBuf::from))
}

/// # Safety
/// As [`optional_text`].
unsafe fn required_path(text: *const c_char, name: &str) -> Result<PathBuf, EngineError> {
    optional_path(text, name)?.ok_or_else(|| invalid(format!("{name} is not given")))
}

fn invalid(message: impl Into<String>) -> EngineError {
    EngineError::InvalidArgument(message.into())
}

/// A bool that may be unknown: less than 0.
fn optional_bool(value: i32) -> Option<bool> {
    (value >= 0).then_some(value != 0)
}

// ---------------------------------------------------------------- errors and panics

thread_local! {
    /// The error of the last function on this thread that had no engine.
    static ERROR: RefCell<CString> = RefCell::default();
}

fn status_of(error: &EngineError) -> ZyStatus {
    match error {
        EngineError::InvalidArgument(_) => ZY_ERR_INVALID_ARG,
        EngineError::Io(_) => ZY_ERR_IO,
        EngineError::Model(_) => ZY_ERR_MODEL,
    }
}

/// Run what needs no engine.
fn without_engine(call: impl FnOnce() -> Result<(), EngineError>) -> ZyStatus {
    let (status, message) = match catch(call) {
        Ok(Ok(())) => (ZY_OK, String::new()),
        Ok(Err(error)) => (status_of(&error), error.to_string()),
        Err(Panicked(place)) => (ZY_ERR_PANIC, place),
    };
    ERROR.with(|error| *error.borrow_mut() = to_c(message));
    status
}

/// Run `call` on the engine; an error, or a panic, is for `zy_engine_last_error`.
///
/// # Safety
/// `eng` is NULL or from `zy_engine_create`, and in no other use.
unsafe fn with_engine(
    eng: *mut ZyEngine,
    call: impl FnOnce(&mut ZyEngine) -> Result<(), EngineError>,
) -> ZyStatus {
    let Some(eng) = eng.as_mut() else {
        return without_engine(|| Err(invalid("the engine is NULL")));
    };
    let result = catch(|| call(eng));
    if let Err(Panicked(place)) = &result {
        eng.engine.degrade(place.clone());
        eng.ranking.result.degraded = true; // the caller may still be reading it
    }
    let (status, message) = match (eng.engine.take_failure(), result) {
        (Some(reason), _) => (ZY_ERR_DEGRADED, reason),
        (None, Ok(Err(error))) => (status_of(&error), error.to_string()),
        (None, _) => (ZY_OK, String::new()),
    };
    eng.error = to_c(message);
    status
}

/// Free what `Box::into_raw` gave out.
///
/// # Safety
/// `object` is NULL or from `Box::into_raw`, and not used again.
unsafe fn free<T>(object: *mut T) {
    if !object.is_null() {
        let _ = catch(|| drop(Box::from_raw(object)));
    }
}

/// Take back what `Box::into_raw` gave out.
///
/// # Safety
/// As [`free`].
unsafe fn owned<T>(object: *mut T, name: &str) -> Result<Box<T>, EngineError> {
    if object.is_null() {
        return Err(invalid(format!("{name} is NULL")));
    }
    Ok(Box::from_raw(object))
}

fn set_out<T>(out: *mut T, value: T, name: &str) -> Result<(), EngineError> {
    if out.is_null() {
        return Err(invalid(format!("{name} is NULL")));
    }
    // SAFETY: the interface asks for a valid place, if any.
    unsafe { out.write(value) };
    Ok(())
}

// ---------------------------------------------------------------- version and diagnostics

#[no_mangle]
pub extern "C" fn zy_api_version() -> u32 {
    catch(|| ZY_API_VERSION).unwrap_or(0)
}

const DEFAULT_CONFIG: ZyEngineConfig = ZyEngineConfig {
    api_version: ZY_API_VERSION,
    data_dir: ptr::null(),
    lexicon_mmap: ptr::null(),
    ngram_mmap: ptr::null(),
    personal_path: ptr::null(),
    config_path: ptr::null(),
    builtin_packs_dir: ptr::null(),
    user_packs_dir: ptr::null(),
    messages_path: ptr::null(),
    log_path: ptr::null(),
    v03_dir: ptr::null(),
    overrides_json: ptr::null(),
    top_k: 0,
    exact_top: -1,
    prefix_budget: -1,
    max_prefix_cache: 0,
    enable_swaps: true,
    enable_fuzzy: true,
    enable_ngram_fusion: true,
    load_enabled_packs: true,
};

#[no_mangle]
pub extern "C" fn zy_engine_default_config() -> ZyEngineConfig {
    catch(|| DEFAULT_CONFIG).unwrap_or(DEFAULT_CONFIG)
}

/// # Safety
/// `eng` is NULL or from `zy_engine_create`.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_last_error(eng: *const ZyEngine) -> *const c_char {
    let error = catch(|| match eng.as_ref() {
        Some(eng) => eng.error.as_ptr(),
        None => ERROR.with(|error| error.borrow().as_ptr()),
    });
    error.unwrap_or(c"".as_ptr())
}

// ---------------------------------------------------------------- lifecycle

/// 0 stands for no limit, less for the usual one.
fn limit(value: i32) -> Limit {
    match usize::try_from(value) {
        Err(_) => Limit::Usual,
        Ok(0) => Limit::Unlimited,
        Ok(count) => Limit::AtMost(count),
    }
}

/// `None` leaves the choice to us.
fn positive(value: i32) -> Option<usize> {
    usize::try_from(value).ok().filter(|&count| count > 0)
}

/// Copies all that the config points to.
///
/// # Safety
/// Its pointers are NULL or C strings.
unsafe fn options_of(config: &ZyEngineConfig) -> Result<EngineOptions, EngineError> {
    if config.api_version != ZY_API_VERSION {
        return Err(invalid(format!(
            "the caller speaks version {} of the interface, not {ZY_API_VERSION}",
            config.api_version
        )));
    }
    Ok(EngineOptions {
        data_dir: optional_path(config.data_dir, "data_dir")?,
        lexicon_mmap: optional_path(config.lexicon_mmap, "lexicon_mmap")?,
        ngram_mmap: optional_path(config.ngram_mmap, "ngram_mmap")?,
        personal_path: optional_path(config.personal_path, "personal_path")?,
        config_path: optional_path(config.config_path, "config_path")?,
        builtin_packs_dir: optional_path(config.builtin_packs_dir, "builtin_packs_dir")?,
        user_packs_dir: optional_path(config.user_packs_dir, "user_packs_dir")?,
        messages_path: optional_path(config.messages_path, "messages_path")?,
        log_path: optional_path(config.log_path, "log_path")?,
        v03_dir: optional_path(config.v03_dir, "v03_dir")?,
        overrides_json: optional_text(config.overrides_json, "overrides_json")?.map(str::to_string),
        top_k: positive(config.top_k),
        exact_top: limit(config.exact_top),
        prefix_budget: limit(config.prefix_budget),
        max_prefix_cache: positive(config.max_prefix_cache).unwrap_or(DEFAULT_PREFIX_CACHE),
        swaps: config.enable_swaps,
        fuzzy: config.enable_fuzzy,
        ngram_fusion: config.enable_ngram_fusion,
        load_enabled_packs: config.load_enabled_packs,
    })
}

impl ZyEngine {
    fn new(options: &EngineOptions) -> Result<Self, EngineError> {
        Ok(Self {
            engine: Engine::new(options)?,
            max_prefix_cache: options.max_prefix_cache,
            ranking: RankStorage::new(&Ranked::default(), false),
            answer: CString::default(),
            state: CString::default(),
            undone: CString::default(),
            error: CString::default(),
        })
    }
}

/// # Safety
/// `cfg` points to a config whose strings are C strings; `out_eng` to a place.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_create(
    cfg: *const ZyEngineConfig,
    out_eng: *mut *mut ZyEngine,
) -> ZyStatus {
    without_engine(|| {
        set_out(out_eng, ptr::null_mut(), "out_eng")?;
        let config = cfg.as_ref().ok_or_else(|| invalid("cfg is NULL"))?;
        let eng = ZyEngine::new(&options_of(config)?)?;
        set_out(out_eng, Box::into_raw(Box::new(eng)), "out_eng")
    })
}

/// # Safety
/// `eng` is NULL or from `zy_engine_create`, and not used again.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_destroy(eng: *mut ZyEngine) {
    free(eng);
}

// ---------------------------------------------------------------- the LM and the n-gram

/// The options of an LM, but for the size of its cache.
///
/// # Safety
/// The pointers are NULL or C strings.
unsafe fn lm_options(
    gguf_path: *const c_char,
    ple_path: *const c_char,
    tokenizer_path: *const c_char,
    backend_mode: i32,
    n_threads: i32,
    max_prefix_cache: usize,
) -> Result<LmOptions, EngineError> {
    Ok(LmOptions {
        gguf: required_path(gguf_path, "gguf_path")?,
        ple: optional_path(ple_path, "ple_path")?,
        tokenizer: required_path(tokenizer_path, "tokenizer_path")?,
        device: match backend_mode {
            ZY_BACKEND_CPU => LmDevice::Cpu,
            ZY_BACKEND_METAL => LmDevice::Metal,
            ZY_BACKEND_AUTO => LmDevice::Auto,
            _ => return Err(invalid(format!("no backend mode {backend_mode}"))),
        },
        threads: positive(n_threads),
        max_prefix_cache,
    })
}

/// # Safety
/// The paths are NULL or C strings; `out_lm` points to a place.
#[no_mangle]
pub unsafe extern "C" fn zy_lm_create(
    gguf_path: *const c_char,
    ple_path: *const c_char,
    tokenizer_path: *const c_char,
    backend_mode: i32,
    n_threads: i32,
    max_prefix_cache: i32,
    out_lm: *mut *mut ZyLm,
) -> ZyStatus {
    without_engine(|| {
        set_out(out_lm, ptr::null_mut(), "out_lm")?;
        let cache = positive(max_prefix_cache);
        let options = lm_options(
            gguf_path,
            ple_path,
            tokenizer_path,
            backend_mode,
            n_threads,
            cache.unwrap_or(DEFAULT_PREFIX_CACHE),
        )?;
        let lm = ZyLm {
            lm: load_lm(&options)?,
            has_cache_size: cache.is_some(),
        };
        set_out(out_lm, Box::into_raw(Box::new(lm)), "out_lm")
    })
}

/// # Safety
/// `lm` is NULL or from `zy_lm_create`, and not used again.
#[no_mangle]
pub unsafe extern "C" fn zy_lm_destroy(lm: *mut ZyLm) {
    free(lm);
}

/// # Safety
/// `eng` is NULL or an engine in no other use; `lm` as for `zy_lm_destroy`.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_set_lm(eng: *mut ZyEngine, lm: *mut ZyLm) -> ZyStatus {
    if eng.is_null() {
        free(lm);
    }
    with_engine(eng, |eng| {
        let ZyLm {
            mut lm,
            has_cache_size,
        } = *owned(lm, "lm")?;
        if !has_cache_size {
            lm.max_prefix_cache = eng.max_prefix_cache;
        }
        eng.engine.attach_lm(Box::new(lm))
    })
}

fn open_ngram(path: &Path) -> Result<Arc<CharNgramTable>, EngineError> {
    let table = CharNgramTable::from_mmap_file(path);
    let table = table.map_err(|e| EngineError::Io(format!("n-gram {}: {e}", path.display())))?;
    Ok(Arc::new(table))
}

/// # Safety
/// `zyng_path` is NULL or a C string; `out_ngram` points to a place.
#[no_mangle]
pub unsafe extern "C" fn zy_ngram_open(
    zyng_path: *const c_char,
    out_ngram: *mut *mut ZyNgram,
) -> ZyStatus {
    without_engine(|| {
        set_out(out_ngram, ptr::null_mut(), "out_ngram")?;
        let table = open_ngram(&required_path(zyng_path, "zyng_path")?)?;
        let ngram = Box::new(ZyNgram { table });
        set_out(out_ngram, Box::into_raw(ngram), "out_ngram")
    })
}

/// # Safety
/// `ngram` is NULL or from `zy_ngram_open`, and not used again.
#[no_mangle]
pub unsafe extern "C" fn zy_ngram_destroy(ngram: *mut ZyNgram) {
    free(ngram);
}

/// # Safety
/// `eng` is NULL or an engine in no other use; `ngram` as for `zy_ngram_destroy`.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_set_ngram(eng: *mut ZyEngine, ngram: *mut ZyNgram) -> ZyStatus {
    if eng.is_null() {
        free(ngram);
    }
    with_engine(eng, |eng| {
        eng.engine.attach_ngram(owned(ngram, "ngram")?.table);
        Ok(())
    })
}

/// # Safety
/// `eng` is NULL or an engine in no other use; the paths are NULL or C strings.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_attach_lm(
    eng: *mut ZyEngine,
    gguf_path: *const c_char,
    ple_path: *const c_char,
    tokenizer_path: *const c_char,
    backend_mode: i32,
    n_threads: i32,
    max_prefix_cache: i32,
) -> ZyStatus {
    with_engine(eng, |eng| {
        let options = lm_options(
            gguf_path,
            ple_path,
            tokenizer_path,
            backend_mode,
            n_threads,
            positive(max_prefix_cache).unwrap_or(eng.max_prefix_cache),
        )?;
        eng.engine.attach_lm(Box::new(load_lm(&options)?))
    })
}

/// # Safety
/// `eng` is NULL or an engine in no other use; `zyng_path` is NULL or a C string.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_attach_ngram(
    eng: *mut ZyEngine,
    zyng_path: *const c_char,
) -> ZyStatus {
    with_engine(eng, |eng| {
        let table = open_ngram(&required_path(zyng_path, "zyng_path")?)?;
        eng.engine.attach_ngram(table);
        Ok(())
    })
}

/// # Safety
/// `eng` is NULL or from `zy_engine_create`.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_has_lm(eng: *const ZyEngine) -> bool {
    catch(|| eng.as_ref().is_some_and(|eng| eng.engine.has_lm())).unwrap_or(false)
}

/// # Safety
/// `eng` is NULL or from `zy_engine_create`.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_is_degraded(eng: *const ZyEngine) -> bool {
    catch(|| eng.as_ref().is_some_and(|eng| eng.engine.is_degraded())).unwrap_or(false)
}

// ---------------------------------------------------------------- ranking

/// # Safety
/// `eng` is NULL or an engine in no other use; the texts are NULL or C strings;
/// `out_result` points to a place.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_rank(
    eng: *mut ZyEngine,
    symbols_utf8: *const c_char,
    raw_keys_utf8: *const c_char,
    out_result: *mut *const ZyRankResult,
) -> ZyStatus {
    let status = with_engine(eng, |eng| {
        eng.ranking = RankStorage::new(&Ranked::default(), eng.engine.is_degraded());
        set_out(out_result, &eng.ranking.result, "out_result")?;
        let symbols: Vec<char> = required_text(symbols_utf8, "symbols_utf8")?
            .chars()
            .collect();
        let raw_keys = optional_text(raw_keys_utf8, "raw_keys_utf8")?;
        let ranked = eng.engine.rank(&symbols, raw_keys);
        eng.ranking = RankStorage::new(&ranked, eng.engine.is_degraded());
        Ok(())
    });
    if eng.is_null() && !out_result.is_null() {
        out_result.write(ptr::null());
    }
    status
}

/// # Safety
/// `eng` is NULL or an engine in no other use; the text is NULL or a C string.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_boost_text(
    eng: *mut ZyEngine,
    text_utf8: *const c_char,
    ttl_seconds: f64,
) -> ZyStatus {
    with_engine(eng, |eng| {
        let text = required_text(text_utf8, "text_utf8")?;
        eng.engine.boost_text(text, ttl_seconds);
        Ok(())
    })
}

/// # Safety
/// As `zy_engine_boost_text`.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_set_screen_text(
    eng: *mut ZyEngine,
    text_utf8: *const c_char,
) -> ZyStatus {
    with_engine(eng, |eng| {
        let text = required_text(text_utf8, "text_utf8")?;
        eng.engine.set_screen_text(text);
        Ok(())
    })
}

/// # Safety
/// As `zy_engine_boost_text`.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_precompute(
    eng: *mut ZyEngine,
    kind: i32,
    payload_utf8: *const c_char,
) -> ZyStatus {
    with_engine(eng, |eng| {
        let payload = || required_text(payload_utf8, "payload_utf8");
        match kind {
            ZY_PRECOMPUTE_AFTER_CONTEXT => eng.engine.precompute_after_context(),
            ZY_PRECOMPUTE_FOR_SYMBOL => {
                let mut symbols = payload()?.chars();
                let (Some(symbol), None) = (symbols.next(), symbols.next()) else {
                    return Err(invalid("payload_utf8 is not one symbol"));
                };
                eng.engine.precompute_for_symbol(symbol);
            }
            ZY_PRECOMPUTE_FOR_CANDIDATES => {
                let candidates = payload()?.split('\n').filter(|word| !word.is_empty());
                let candidates: Vec<&str> = candidates.collect();
                eng.engine.precompute_for_candidates(&candidates);
            }
            _ => return Err(invalid(format!("nothing to precompute is {kind}"))),
        }
        Ok(())
    })
}

/// # Safety
/// `eng` is NULL or an engine in no other use.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_trim(eng: *mut ZyEngine, level: i32) -> ZyStatus {
    with_engine(eng, |eng| {
        match level {
            ZY_TRIM_LIGHT => eng.engine.trim(),
            ZY_TRIM_AGGRESSIVE => eng.engine.trim_hard(),
            ZY_TRIM_UNLOAD_LM => eng.engine.unload_lm(),
            _ => return Err(invalid(format!("no trim level {level}"))),
        }
        Ok(())
    })
}

// ---------------------------------------------------------------- the session

/// # Safety
/// `eng` is NULL or an engine in no other use; the texts are NULL or C strings.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_set_context(
    eng: *mut ZyEngine,
    before_utf8: *const c_char,
    after_utf8: *const c_char,
    deleted: i32,
    // Of use only to `zy_engine_observe_context`.
    _cut: i32,
) -> ZyStatus {
    with_engine(eng, |eng| {
        let before = required_text(before_utf8, "before_utf8")?;
        let after = optional_text(after_utf8, "after_utf8")?;
        let deleted = (deleted >= 0).then_some(i64::from(deleted));
        eng.engine.follow_context(before, after, deleted);
        Ok(())
    })
}

/// # Safety
/// As `zy_engine_set_context`.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_observe_context(
    eng: *mut ZyEngine,
    before_utf8: *const c_char,
    cut: i32,
) -> ZyStatus {
    with_engine(eng, |eng| {
        let before = required_text(before_utf8, "before_utf8")?;
        eng.engine.observe_context(before, optional_bool(cut));
        Ok(())
    })
}

/// # Safety
/// As `zy_engine_set_context`.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_commit(
    eng: *mut ZyEngine,
    word_utf8: *const c_char,
    symbols_utf8: *const c_char,
) -> ZyStatus {
    with_engine(eng, |eng| {
        let word = required_text(word_utf8, "word_utf8")?;
        let symbols = optional_text(symbols_utf8, "symbols_utf8")?;
        if !is_valid_word(word) {
            return Err(invalid("bad word"));
        }
        let symbols = symbols.filter(|symbols| !symbols.is_empty());
        eng.engine.commit(word, symbols);
        Ok(())
    })
}

/// # Safety
/// As `zy_engine_set_context`.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_commit_english(
    eng: *mut ZyEngine,
    text_utf8: *const c_char,
) -> ZyStatus {
    with_engine(eng, |eng| {
        let text = required_text(text_utf8, "text_utf8")?;
        if !is_valid_word(text) {
            return Err(invalid("bad word"));
        }
        eng.engine.commit_english(text);
        Ok(())
    })
}

/// # Safety
/// As `zy_engine_set_context`.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_commit_text(
    eng: *mut ZyEngine,
    text_utf8: *const c_char,
) -> ZyStatus {
    with_engine(eng, |eng| {
        let text = required_text(text_utf8, "text_utf8")?;
        if !is_valid_text(text) {
            return Err(invalid("bad text"));
        }
        eng.engine.commit_text(text);
        Ok(())
    })
}

/// # Safety
/// `eng` is NULL or an engine in no other use; `out_text_utf8` points to a place.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_undo(
    eng: *mut ZyEngine,
    out_text_utf8: *mut *const c_char,
) -> ZyStatus {
    if !out_text_utf8.is_null() {
        out_text_utf8.write(ptr::null());
    }
    with_engine(eng, |eng| {
        set_out(out_text_utf8, ptr::null(), "out_text_utf8")?;
        if let Some(text) = eng.engine.undo() {
            eng.undone = to_c(text);
            set_out(out_text_utf8, eng.undone.as_ptr(), "out_text_utf8")?;
        }
        Ok(())
    })
}

/// # Safety
/// `eng` is NULL or an engine in no other use.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_save(eng: *mut ZyEngine) -> ZyStatus {
    with_engine(eng, |eng| eng.engine.save())
}

// ---------------------------------------------------------------- JSON

/// # Safety
/// `eng` is NULL or an engine in no other use; the request is NULL or a C string;
/// `out_json_utf8` points to a place.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_request_json(
    eng: *mut ZyEngine,
    req_json_utf8: *const c_char,
    out_json_utf8: *mut *const c_char,
) -> ZyStatus {
    if !out_json_utf8.is_null() {
        out_json_utf8.write(ptr::null());
    }
    let answer = |eng: &mut ZyEngine, answer: Value| {
        eng.answer = to_c(answer.to_string());
        set_out(out_json_utf8, eng.answer.as_ptr(), "out_json_utf8")
    };
    with_engine(eng, |eng| {
        // For a panic: the caller may read this whatever comes back.
        answer(eng, json!({"ok": false, "error": "the engine failed"}))?;
        let request = required_text(req_json_utf8, "req_json_utf8")?;
        let answered = eng.engine.answer(request);
        answer(eng, answered)
    })
}

/// # Safety
/// `eng` is NULL or an engine in no other use; `out_json_utf8` points to a place.
#[no_mangle]
pub unsafe extern "C" fn zy_engine_state_json(
    eng: *mut ZyEngine,
    out_json_utf8: *mut *const c_char,
) -> ZyStatus {
    if !out_json_utf8.is_null() {
        out_json_utf8.write(ptr::null());
    }
    with_engine(eng, |eng| {
        eng.state = to_c(eng.engine.state().to_string());
        set_out(out_json_utf8, eng.state.as_ptr(), "out_json_utf8")
    })
}

#[cfg(test)]
mod tests;
