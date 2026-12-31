//! Loads the language model. Slow, so callable from any thread: the engine that
//! gets the model ([`Engine::attach_lm`](super::Engine::attach_lm)) is not needed.

use std::path::{Path, PathBuf};

use zhiyin_lm::backend::{BackendConfig, BackendMode, LlamaBackend, LmBackend};
use zhiyin_lm::context_lm::NativeContextLM;
use zhiyin_lm::tokenizer::BpeTokenizer;

use super::EngineError;

/// A prefix cache of up to so many is an iOS keyboard's, which has no memory for the
/// usual context and batches either.
const LOW_MEMORY_PREFIX_CACHE: usize = 64;

/// Where the model runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LmDevice {
    Cpu,
    Metal,
    /// The GPU on a Mac, if it can, else the CPU.
    Auto,
}

#[derive(Debug, Clone)]
pub struct LmOptions {
    pub gguf: PathBuf,
    /// The table of a model with per-layer embeddings.
    pub ple: Option<PathBuf>,
    pub tokenizer: PathBuf,
    pub device: LmDevice,
    /// `None` leaves it to the backend.
    pub threads: Option<usize>,
    pub max_prefix_cache: usize,
}

/// Load the model, and run it once: the first run compiles its shaders.
pub fn load_lm(options: &LmOptions) -> Result<NativeContextLM, EngineError> {
    let paths = [
        Some(&options.gguf),
        options.ple.as_ref(),
        Some(&options.tokenizer),
    ];
    for path in paths.into_iter().flatten() {
        check_file(path)?;
    }
    let tokenizer = BpeTokenizer::from_file(&options.tokenizer)
        .map_err(|error| EngineError::Model(format!("tokenizer: {error}")))?;
    let backend = open_backend(options)?;
    if tokenizer.vocab_size() > backend.vocab_size() {
        return Err(EngineError::Model(format!(
            "the tokenizer has {} tokens, the model only {}: they do not belong together",
            tokenizer.vocab_size(),
            backend.vocab_size()
        )));
    }
    let mut lm = NativeContextLM::new(tokenizer, backend);
    lm.max_prefix_cache = options.max_prefix_cache;
    warm_up(&mut lm).map_err(|error| EngineError::Model(format!("first run: {error}")))?;
    Ok(lm)
}

fn check_file(path: &Path) -> Result<(), EngineError> {
    if path.is_file() {
        Ok(())
    } else {
        Err(EngineError::Io(format!("no file {}", path.display())))
    }
}

fn backend_config(options: &LmOptions, mode: BackendMode) -> BackendConfig {
    let mut config = BackendConfig::new(&options.gguf, mode);
    config.ple_path = options.ple.clone();
    if let Some(threads) = options.threads {
        config.n_threads = threads;
    }
    if (1..=LOW_MEMORY_PREFIX_CACHE).contains(&options.max_prefix_cache) {
        config.use_low_memory();
    } else {
        // Desktop IME caps context at MAX_CONTEXT_CHARS (400 chars <= ~300 BPE tokens)
        // and evaluates at most PRECOMPUTE_PREFIXES (32) nodes per batch; sizing KV/graph
        // scratch to (512, 33) instead of (2048, 65) saves ~35-50 MiB phys_footprint.
        config.n_ctx = 512;
        config.max_seq = 33;
        config.n_batch = 33;
    }
    config
}

fn open_backend(options: &LmOptions) -> Result<LlamaBackend, EngineError> {
    let open =
        |mode| LlamaBackend::open(backend_config(options, mode)).map_err(EngineError::Model);
    match options.device {
        LmDevice::Cpu => open(BackendMode::Cpu),
        LmDevice::Metal => open(BackendMode::Metal),
        LmDevice::Auto if cfg!(target_os = "macos") => {
            open(BackendMode::Metal).or_else(|_| open(BackendMode::Cpu))
        }
        LmDevice::Auto => open(BackendMode::Cpu),
    }
}

/// One tree pass as large as they get (`warmup_tree`).
fn warm_up(lm: &mut NativeContextLM) -> Result<(), String> {
    lm.reset_text("")?;
    let Some(logps) = lm.last_lp() else {
        return Ok(());
    };
    let mut tokens: Vec<u32> = (0..logps.len() as u32).collect();
    tokens.sort_by(|&a, &b| logps[b as usize].total_cmp(&logps[a as usize]));
    tokens.truncate(lm.backend.tree_limit().min(lm.max_prefix_cache));
    lm.precompute_tokens(&tokens)?;
    lm.clear_prefix_cache();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_prefix_cache_asks_for_little_memory() {
        let sizes = |max_prefix_cache| {
            let options = LmOptions {
                gguf: PathBuf::new(),
                ple: None,
                tokenizer: PathBuf::new(),
                device: LmDevice::Cpu,
                threads: None,
                max_prefix_cache,
            };
            let config = backend_config(&options, BackendMode::Cpu);
            (config.n_ctx, config.max_seq, config.n_batch)
        };
        for small in [1, 64] {
            assert_eq!(sizes(small), (256, 17, 17));
        }
        for usual in [0, 65, 128, 512] {
            assert_eq!(sizes(usual), (512, 33, 33));
        }
    }
}
