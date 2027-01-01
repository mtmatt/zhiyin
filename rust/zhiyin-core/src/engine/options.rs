//! What an [`Engine`](super::Engine) is made from.

use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::Value;

use super::EngineError;
use crate::ranking::RankConfig;
use crate::tuning::Tuning;

/// LM distributions kept for the prefixes of candidates, unless said otherwise.
pub const DEFAULT_PREFIX_CACHE: usize = 512;
/// A prefix cache of up to so many is an iOS keyboard's, which has no memory for the
/// usual context, batches and memos either.
const LOW_MEMORY_PREFIX_CACHE: usize = 64;

/// Whether a prefix cache of this size asks for everything else to be small too.
pub(super) fn is_low_memory(max_prefix_cache: usize) -> bool {
    (1..=LOW_MEMORY_PREFIX_CACHE).contains(&max_prefix_cache)
}

/// A limit as the interface has it: the usual one, none, or this many.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Limit {
    #[default]
    Usual,
    Unlimited,
    AtMost(usize),
}

impl Limit {
    fn or_usual(self, usual: Option<usize>) -> Option<usize> {
        match self {
            Self::Usual => usual,
            Self::Unlimited => None,
            Self::AtMost(count) => Some(count),
        }
    }
}

/// `ZyEngineConfig`, with its paths and texts owned. `None` is its NULL.
#[derive(Debug, Clone)]
pub struct EngineOptions {
    /// The folder with the text lexicon and `models/v03`.
    pub data_dir: Option<PathBuf>,
    /// The lexicon as `ZYLX0001`; else it is read from `data_dir`.
    pub lexicon_mmap: Option<PathBuf>,
    /// The character n-gram. `None` loads none, wherever one may lie: it would
    /// hold up the first key.
    pub ngram_mmap: Option<PathBuf>,
    /// The user's counts; else where `config_path` says, else none are kept.
    pub personal_path: Option<PathBuf>,
    /// The user's `config.json`.
    pub config_path: Option<PathBuf>,
    pub builtin_packs_dir: Option<PathBuf>,
    pub user_packs_dir: Option<PathBuf>,
    /// `messages.jsonl`, for the user's English terms.
    pub messages_path: Option<PathBuf>,
    /// The typing log; no logging without it.
    pub log_path: Option<PathBuf>,
    pub v03_dir: Option<PathBuf>,
    /// As `evals/typing_eval.py --override`.
    pub overrides_json: Option<String>,
    pub top_k: Option<usize>,
    pub exact_top: Limit,
    pub prefix_budget: Limit,
    /// 1 to 64: the engine remembers less, and leaves out the system's English words.
    pub max_prefix_cache: usize,
    pub swaps: bool,
    pub fuzzy: bool,
    pub ngram_fusion: bool,
    /// Whether to start with the packs turned on in `config_path`.
    pub load_enabled_packs: bool,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            data_dir: None,
            lexicon_mmap: None,
            ngram_mmap: None,
            personal_path: None,
            config_path: None,
            builtin_packs_dir: None,
            user_packs_dir: None,
            messages_path: None,
            log_path: None,
            v03_dir: None,
            overrides_json: None,
            top_k: None,
            exact_top: Limit::Usual,
            prefix_budget: Limit::Usual,
            max_prefix_cache: DEFAULT_PREFIX_CACHE,
            swaps: true,
            fuzzy: true,
            ngram_fusion: true,
            load_enabled_packs: true,
        }
    }
}

/// What of the overrides' `engine` section is the engine's own; `Tuning` has
/// checked the types, and takes the rest.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct EngineOverrides {
    top_k: Option<usize>,
    swaps: Option<bool>,
    fuzzy: Option<bool>,
    ngram_fusion: Option<bool>,
    use_lm: Option<bool>,
    packs: Option<Vec<String>>,
}

/// The options with the overrides applied to them.
#[derive(Debug, Clone)]
pub(super) struct Settings {
    pub tuning: Tuning,
    pub config: RankConfig,
    pub use_lm: bool,
    pub ngram_fusion: bool,
    pub packs: PackChoice,
}

/// The packs to start with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum PackChoice {
    Enabled,
    These(Vec<String>),
}

impl Settings {
    pub(super) fn new(options: &EngineOptions) -> Result<Self, EngineError> {
        let mut tuning = Tuning::default();
        tuning.exact_top = options.exact_top.or_usual(tuning.exact_top);
        tuning.prefix_budget = options.prefix_budget.or_usual(tuning.prefix_budget);
        let mut overrides = EngineOverrides::default();
        if let Some(json) = options.overrides_json.as_deref().filter(|j| !j.is_empty()) {
            tuning
                .apply_overrides_json(json)
                .map_err(EngineError::InvalidArgument)?;
            overrides = engine_overrides(json)?;
        }
        let usual = RankConfig::from_tuning(&tuning);
        let config = RankConfig {
            top_k: overrides.top_k.or(options.top_k).unwrap_or(usual.top_k),
            swaps: overrides.swaps.unwrap_or(options.swaps),
            fuzzy: overrides.fuzzy.unwrap_or(options.fuzzy),
            ..usual
        };
        let packs = match overrides.packs {
            Some(ids) => PackChoice::These(ids),
            None if options.load_enabled_packs => PackChoice::Enabled,
            None => PackChoice::These(Vec::new()),
        };
        Ok(Self {
            tuning,
            config,
            use_lm: overrides.use_lm.unwrap_or(true),
            ngram_fusion: overrides.ngram_fusion.unwrap_or(options.ngram_fusion),
            packs,
        })
    }
}

fn engine_overrides(json: &str) -> Result<EngineOverrides, EngineError> {
    let invalid = |error| EngineError::InvalidArgument(format!("overrides: {error}"));
    let overrides: Value = serde_json::from_str(json).map_err(invalid)?;
    match overrides.get("engine") {
        // `Tuning` takes any case.
        Some(Value::Object(section)) => {
            let section = section.iter();
            let section = section.map(|(key, value)| (key.to_ascii_lowercase(), value.clone()));
            serde_json::from_value(Value::Object(section.collect())).map_err(invalid)
        }
        _ => Ok(EngineOverrides::default()),
    }
}

/// `path`'s folder, where the user's settings and counts are.
pub(super) fn folder_of(path: &Path) -> PathBuf {
    path.parent().map(Path::to_path_buf).unwrap_or_default()
}
