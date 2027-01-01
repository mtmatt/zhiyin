//! The engine: owns one of each part and passes changes between them. Port of
//! `zhiyin/engine/core.py`, with the requests of `ime/server.py` ([`Engine::answer`]).
//!
//! The front ends reach it through [`c_api`](crate::c_api). It is not safe to use
//! from two threads at once; the LM and the n-gram's file, slow to load, may be
//! loaded on another ([`load_lm`], `CharNgramTable::from_mmap_file`) and attached.
//!
//! An LM that panics, or cannot read the context, is dropped: the engine says so
//! ([`Engine::is_degraded`]) and ranks by frequency alone, until it gets another.
//! One that only returns an error while ranking is kept, as in Python: that
//! ranking goes without the scores it did not give.

use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use zhiyin_lm::backend::TrimLevel;

use crate::adapters::CountedLexicon;
use crate::candidates::{search_candidates, CandidateOutput, CandidateSources, LmParts};
use crate::char_ngram::CharNgramTable;
use crate::english::{bundled_english_dict, load_english, load_english_dict, WordSet};
use crate::joining::{join_by_frequency, JoinJob, JoinSources, LmJoiner, JOIN_BEAM, JOIN_KEEP};
use crate::lexicon::zylx::LexiconError;
use crate::lexicon::{load_lexicon, Lexicon};
use crate::lm_scores::{ContextLm, LmScores};
use crate::ngram::{build_parts, NgramFusion};
use crate::packs::{self, PackError, PackPaths};
use crate::personal::{
    self, adopt_old_support, resolve_storage, with_custom_words, CustomWord, PackWords,
    PersonalModel,
};
use crate::ranking::{
    self, warmup_polish_tables, PolishCharTables, RankConfig, RankInput, Ranked, RescueJoins,
};
use crate::reorder::ReorderLexicon;
use crate::session::{CopiedWords, OnScreenWords, Precomputer, Session};
use crate::tuning::Tuning;
use crate::v03_ranker::V03Ranker;
use crate::zhuyin::{is_cjk, strip_trailing_space_delimiter};

mod lm;
mod memory;
mod options;
pub mod panics;
mod requests;
mod typing_log;
mod user_words;

pub use lm::{load_lm, LmDevice, LmOptions};
pub use options::{EngineOptions, Limit, DEFAULT_PREFIX_CACHE};
pub use requests::{is_valid_text, is_valid_word};

use options::{folder_of, is_low_memory, PackChoice, Settings};
use panics::catch;
use typing_log::TypingLog;

/// How long to wait for the user's counts to come down from iCloud at the start.
const ICLOUD_WAIT: Duration = Duration::from_secs(10);
/// Tokens evaluated ahead right after the context changed, and candidates.
const PRECOMPUTED: usize = 16;

// ---------------------------------------------------------------- errors

/// Why the engine did not do something. No message quotes what the user typed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineError {
    InvalidArgument(String),
    /// A file could not be read or written.
    Io(String),
    /// The language model did not load, or failed.
    Model(String),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(what) | Self::Io(what) | Self::Model(what) => f.write_str(what),
        }
    }
}

impl std::error::Error for EngineError {}

// ---------------------------------------------------------------- the parts

/// The LM and what is remembered of it.
struct LmState {
    lm: Box<dyn ContextLm>,
    scores: LmScores,
    joiner: LmJoiner,
    precomputer: Precomputer,
}

/// The domain packs, and which of them are on.
struct Packs {
    paths: PackPaths,
    /// Those on, when there is no settings file to say.
    in_memory: Option<Vec<String>>,
}

impl Packs {
    fn new(options: &EngineOptions) -> Self {
        let paths = PackPaths {
            builtin: options.builtin_packs_dir.clone().unwrap_or_default(),
            user: options.user_packs_dir.clone().unwrap_or_default(),
            config: options.config_path.clone().unwrap_or_default(),
        };
        let in_memory = options.config_path.is_none().then(Vec::new);
        Self { paths, in_memory }
    }

    fn enabled(&self) -> Result<Vec<String>, PackError> {
        match &self.in_memory {
            Some(ids) => Ok(ids.clone()),
            None => packs::enabled_packs(&self.paths),
        }
    }

    fn enable(&mut self, ids: Vec<String>) -> Result<(), PackError> {
        match &mut self.in_memory {
            Some(enabled) => {
                packs::check_installed(&self.paths, &ids)?;
                *enabled = ids;
                Ok(())
            }
            None => packs::enable_packs(&self.paths, &ids),
        }
    }
}

/// What the latest ranking was made from.
#[derive(Default)]
struct LastSearch {
    /// Python's, in no order.
    costs: HashMap<String, f64>,
    pieces: HashMap<String, Vec<String>>,
    abbreviated: bool,
    copy_scores: HashMap<String, f64>,
}

pub struct Engine {
    tuning: Tuning,
    config: RankConfig,
    use_lm: bool,
    ngram_fusion: bool,
    /// Whether every part remembers less ([`is_low_memory`]).
    low_memory: bool,

    lexicon: Lexicon,
    personal: PersonalModel,
    session: Session,
    copied: CopiedWords,
    on_screen: OnScreenWords,
    v03: Option<V03Ranker>,
    /// The terms in the user's messages, `{lowercase: form}`.
    english: HashMap<String, String>,
    english_dict: Arc<WordSet>,

    packs: Packs,
    pack_words: PackWords,
    /// The user's own words that the lexicon has now.
    custom_used: HashMap<String, CustomWord>,

    lm: Option<LmState>,
    /// The n-gram's file, mapped: `fusion` is made from it again for the next LM.
    ngram: Option<Arc<CharNgramTable>>,
    /// In use only with an LM, whose scores it adjusts.
    fusion: Option<NgramFusion>,
    /// Made with the first LM: nothing else reads them.
    polish_tables: PolishCharTables,

    last: LastSearch,
    /// The text before the cursor that the front end sent last, if nothing was
    /// committed since: the same text again is no news.
    last_sent: Option<String>,
    /// The screen-text prefix currently loaded into the LM KV cache (for empty-box
    /// replies), or `None` when the LM holds only the input box's own context.
    lm_screen_loaded: Option<String>,
    log: Option<TypingLog>,
    /// Commits since the counts were last saved.
    unsaved_commits: usize,
    is_degraded: bool,
    /// Why the LM was dropped, until [`Engine::take_failure`].
    failure: Option<String>,
}

// ---------------------------------------------------------------- the start

/// The words' weights in `tuning` count only for the text files: those of a
/// `lexicon_mmap` were set when it was made.
fn load_the_lexicon(options: &EngineOptions, tuning: &Tuning) -> Result<Lexicon, EngineError> {
    let explain = |path: &Path, error: LexiconError| {
        EngineError::Io(format!("lexicon {}: {error}", path.display()))
    };
    let lexicon = match (&options.lexicon_mmap, &options.data_dir) {
        (Some(path), _) => Lexicon::from_mmap(path).map_err(|error| explain(path, error))?,
        (None, Some(data)) => {
            load_lexicon(data, Some(tuning.modern_weight), Some(tuning.domain_weight))
                .map_err(LexiconError::from)
                .and_then(|words| Lexicon::from_data(&words))
                .map_err(|error| explain(data, error))?
        }
        (None, None) => {
            let missing = "neither lexicon_mmap nor data_dir is given";
            return Err(EngineError::InvalidArgument(missing.into()));
        }
    };
    let low_memory = is_low_memory(options.max_prefix_cache);
    Ok(lexicon.with_tuning(tuning).with_low_memory(low_memory))
}

/// The user's counts. A file that cannot be read is left alone, and never saved
/// over; the user can type meanwhile.
fn load_personal(options: &EngineOptions) -> PersonalModel {
    let support = options.config_path.as_deref().map(folder_of);
    let (path, shared_dir) = match (&options.personal_path, &support) {
        (Some(path), _) => (path.clone(), None),
        (None, None) => return PersonalModel::in_memory(),
        (None, Some(support)) => {
            if *support == personal::default_support_dir() {
                adopt_old_support(support, &personal::old_support_dir());
            }
            match resolve_storage(support, &support.join("model.json")) {
                Ok(storage) => (storage.path, storage.shared_dir),
                Err(error) => {
                    // Where the counts are is not known: elsewhere, they would
                    // be split in two.
                    eprintln!("the counts are not kept: {error}");
                    return PersonalModel::in_memory();
                }
            }
        }
    };
    let support = support.unwrap_or_else(|| folder_of(&path));
    let personal = PersonalModel::open_lenient(path, shared_dir, support, ICLOUD_WAIT);
    if let Some(reason) = &personal.corrupt_reason {
        eprintln!("the counts were not read, and will not be saved: {reason}");
    }
    personal
}

fn load_v03(options: &EngineOptions) -> Option<V03Ranker> {
    let beside_data = || Some(options.data_dir.as_ref()?.join("models").join("v03"));
    let folder = options.v03_dir.clone().or_else(beside_data)?;
    V03Ranker::open(&folder)
        .inspect_err(|error| eprintln!("the v0.3 ranker is left out: {error}"))
        .ok()
}

/// The English terms in the user's messages, if there are any.
fn load_message_terms(options: &EngineOptions, tuning: &Tuning) -> HashMap<String, String> {
    let Some(path) = &options.messages_path else {
        return HashMap::new();
    };
    load_english(path, tuning.english_max_len).unwrap_or_else(|_| {
        // Not the error itself: it may quote a message.
        eprintln!("the messages could not be read: {}", path.display());
        HashMap::new()
    })
}

/// Tail of the screen text formatted as an LM prefix for empty-box replies, or
/// `None` if screen LM context is disabled or the tail looks like non-Chinese UI
/// chrome / code / logs (safeguard against irrelevant screen text hurting ranking).
fn lm_screen_prefix(screen: &str, tuning: &Tuning) -> Option<String> {
    if tuning.screen_lm_chars == 0 {
        return None;
    }
    let tail = last_chars(screen.trim(), tuning.screen_lm_chars).trim();
    if tail.is_empty() {
        return None;
    }
    let mut cjk = 0usize;
    let mut non_ws = 0usize;
    for ch in tail.chars() {
        if !ch.is_whitespace() {
            non_ws += 1;
            if is_cjk(ch) {
                cjk += 1;
            }
        }
    }
    if cjk < tuning.screen_lm_min_cjk {
        return None;
    }
    if (cjk as f64) / (non_ws.max(1) as f64) < tuning.screen_lm_min_cjk_ratio {
        return None;
    }
    Some(format!("{tail}\n"))
}

impl Engine {
    /// An engine without an LM ([`attach_lm`](Self::attach_lm)).
    pub fn new(options: &EngineOptions) -> Result<Self, EngineError> {
        let settings = Settings::new(options)?;
        let tuning = settings.tuning;
        // First: the settings, read for the packs below, may be brought over from
        // the old folder with the counts.
        let personal = load_personal(options);
        let mut packs = Packs::new(options);
        let pack_ids = match settings.packs {
            PackChoice::These(ids) => {
                if let Some(enabled) = &mut packs.in_memory {
                    enabled.clone_from(&ids);
                }
                ids
            }
            PackChoice::Enabled => packs.enabled().unwrap_or_else(|error| {
                eprintln!("no domain packs: {error}");
                Vec::new()
            }),
        };
        let low_memory = is_low_memory(options.max_prefix_cache);
        let mut engine = Self {
            lexicon: load_the_lexicon(options, &tuning)?,
            personal,
            session: Session::with_tuning(tuning.clone()),
            copied: CopiedWords::with_tuning(&tuning),
            on_screen: OnScreenWords::with_tuning(&tuning),
            v03: load_v03(options),
            english: load_message_terms(options, &tuning),
            english_dict: if low_memory {
                bundled_english_dict()
            } else {
                load_english_dict(None)
            },
            pack_words: packs::load_packs(&packs.paths, &pack_ids),
            packs,
            custom_used: HashMap::new(),
            lm: None,
            ngram: None,
            fusion: None,
            polish_tables: PolishCharTables::default(),
            last: LastSearch::default(),
            last_sent: None,
            lm_screen_loaded: None,
            log: options.log_path.clone().map(TypingLog::new),
            unsaved_commits: 0,
            is_degraded: false,
            failure: None,
            use_lm: settings.use_lm,
            ngram_fusion: settings.ngram_fusion,
            low_memory,
            config: settings.config,
            tuning,
        };
        if !pack_ids.is_empty() || !engine.personal.words().custom.is_empty() {
            engine.give_lexicon_added_words();
        } else {
            engine.lexicon.index_learned_phrases(&engine.personal);
        }
        if let Some(path) = &options.ngram_mmap {
            let table = CharNgramTable::from_mmap_file(path)
                .map_err(|error| EngineError::Io(format!("n-gram {}: {error}", path.display())))?;
            engine.attach_ngram(Arc::new(table));
        }
        Ok(engine)
    }

    // ------------------------------------------------------------ parts loaded later

    /// Rank with `lm` from now on, in place of the one there was.
    pub fn attach_lm(&mut self, lm: Box<dyn ContextLm>) -> Result<(), EngineError> {
        if !self.use_lm {
            return Ok(());
        }
        if self.polish_tables == PolishCharTables::default() {
            self.polish_tables = warmup_polish_tables(&self.lexicon);
        }
        if self.fusion.is_none() {
            self.make_fusion();
        }
        self.lm = Some(LmState {
            lm,
            scores: LmScores::new(),
            joiner: LmJoiner::new().with_low_memory(self.low_memory),
            precomputer: Precomputer::with_tuning(&self.tuning),
        });
        self.is_degraded = false;
        self.failure = None; // of the LM before
        let context = self.session.context.clone();
        self.context_changed(None, &context);
        self.ensure_dag_index();
        match self.failure.take() {
            Some(reason) => Err(EngineError::Model(reason)),
            None => Ok(()),
        }
    }

    pub fn has_lm(&self) -> bool {
        self.lm.is_some()
    }

    /// Rank with this n-gram too, while there is an LM.
    pub fn attach_ngram(&mut self, table: Arc<CharNgramTable>) {
        if !self.ngram_fusion {
            return;
        }
        self.ngram = Some(table);
        self.make_fusion();
    }

    /// What ranks with the n-gram, if there is one.
    fn make_fusion(&mut self) {
        self.fusion = self.ngram.clone().map(|table| {
            let parts = build_parts(table, &self.lexicon, &self.tuning);
            let mut fusion =
                NgramFusion::new(parts, &self.lexicon).with_low_memory(self.low_memory);
            fusion.set_context(&self.session.context);
            fusion
        });
    }

    // ------------------------------------------------------------ failures

    /// Whether the LM failed, so that the engine ranks without it.
    pub fn is_degraded(&self) -> bool {
        self.is_degraded
    }

    /// Go on without the LM, which failed for `reason`.
    pub fn degrade(&mut self, reason: String) {
        let lm = self.lm.take();
        if catch(|| drop(lm)).is_err() {
            eprintln!("the failed language model was not freed");
        }
        self.is_degraded = true;
        self.lm_screen_loaded = None;
        self.failure = Some(reason);
    }

    /// Why the LM was dropped, if it was since this was last asked.
    pub fn take_failure(&mut self) -> Option<String> {
        self.failure.take()
    }

    // ------------------------------------------------------------ packs and the user's words

    /// The packs' words from now on, instead of those in use.
    fn use_pack_words(&mut self, words: PackWords) {
        self.pack_words = words;
        self.replace_added_words();
    }

    /// Use the packs turned on in the settings, read from disk again.
    pub fn reload_packs(&mut self) -> Result<(), PackError> {
        let ids = self.packs.enabled()?;
        let words = packs::load_packs(&self.packs.paths, &ids);
        self.use_pack_words(words);
        Ok(())
    }

    /// Turn on exactly the packs `ids`, and use them.
    pub fn set_packs(&mut self, ids: Vec<String>) -> Result<(), PackError> {
        self.packs.enable(ids)?;
        self.reload_packs()
    }

    /// Have the lexicon know the packs' words and the user's own.
    fn give_lexicon_added_words(&mut self) {
        let custom = &self.personal.words().custom;
        let words = with_custom_words(&self.pack_words, custom);
        self.custom_used.clone_from(custom);
        self.lexicon.use_packs(&words, &self.personal);
    }

    /// The packs' or the user's words changed: tell the lexicon, and what was
    /// made from it.
    fn replace_added_words(&mut self) {
        self.give_lexicon_added_words();
        self.on_screen.recount_with(|run| self.lexicon.segment(run));
        self.ensure_dag_index();
        // What was scored for the words before would still decide which others
        // get scored: nothing of a pack turned off may linger.
        self.forget_scores();
    }

    /// The personal counts changed other than by a commit: another machine's were
    /// merged into them, or the user added, blocked or had forgotten a word.
    pub fn counts_changed(&mut self) {
        if self.personal.words().custom != self.custom_used {
            self.replace_added_words();
        }
        self.lexicon.drop_forgotten_phrases(&self.personal);
        self.lexicon.index_learned_phrases(&self.personal);
        self.lexicon.counts_changed(None);
        self.ensure_dag_index();
    }

    /// Index the words by their syllables now, if they changed, not on the next key.
    fn ensure_dag_index(&mut self) {
        if let Some(state) = self.lm.as_mut().filter(|_| self.tuning.dag_whole_syllable) {
            state.joiner.ensure_dag_index(&self.lexicon, &self.personal);
        }
    }

    // ------------------------------------------------------------ ranking

    /// The candidates for the typed `symbols`, best first.
    ///
    /// `raw_keys`: the keys as typed, Shift included, if the front end tells.
    ///
    /// If the LM panics, it is dropped and they are ranked without it; see
    /// [`take_failure`](Self::take_failure).
    pub fn rank(&mut self, symbols: &[char], raw_keys: Option<&str>) -> Ranked {
        match catch(|| self.rank_once(symbols, raw_keys)) {
            Ok(ranked) => return ranked,
            Err(panicked) => self.degrade(format!("ranking {}", panicked.0)),
        }
        // Without the LM it should not happen again; if it does, no candidates
        // are better than no input method.
        catch(|| self.rank_once(symbols, raw_keys)).unwrap_or_default()
    }

    fn rank_once(&mut self, symbols: &[char], raw_keys: Option<&str>) -> Ranked {
        let start = Instant::now();
        self.clear_expired_screen_lm();
        let raw_keys = raw_keys.filter(|keys| !keys.is_empty());
        let (symbols, raw_keys) = strip_trailing_space_delimiter(symbols, raw_keys);
        let found = self.search(&symbols, raw_keys.as_deref());
        self.last = LastSearch {
            costs: (found.costs.iter())
                .map(|(word, &cost)| (word.clone(), found.python_cost(cost)))
                .collect(),
            pieces: found.pieces.clone(),
            abbreviated: found.abbreviated,
            copy_scores: found.copy_scores.clone(),
        };

        let fusion = self.fusion.as_mut().filter(|_| self.lm.is_some());
        let mut joins = EngineJoins {
            lexicon: &self.lexicon,
            personal: &self.personal,
            tuning: &self.tuning,
            joiner: None,
        };
        let mut lm: Option<(&mut dyn ContextLm, &mut LmScores)> = None;
        if let Some(state) = &mut self.lm {
            joins.joiner = Some(&mut state.joiner);
            lm = Some((&mut *state.lm, &mut state.scores));
        }
        let counted = CountedLexicon {
            lexicon: &self.lexicon,
            personal: &self.personal,
        };
        let mut ranked = ranking::rank(RankInput {
            symbols: &symbols,
            costs: found.costs,
            found_order: found.order,
            pieces: found.pieces,
            abbreviated: found.abbreviated,
            copy_scores: found.copy_scores,
            lexicon: &self.lexicon,
            typing_lexicon: &self.lexicon,
            v03_lexicon: &self.lexicon,
            personal: &self.personal,
            lm,
            fusion,
            v03: self.v03.as_ref(),
            recent: &self.session.recent,
            on_screen: &self.on_screen,
            copied: &mut self.copied,
            context: &self.session.context,
            prev: self.session.prev.as_deref(),
            after: &self.session.after,
            tuning: &self.tuning,
            config: self.config.clone(),
            polish_tables: &self.polish_tables,
            reorder_tables: counted.reorder_tables(),
            joins: &mut joins,
        });
        ranked.timing.total_ms = 1000.0 * start.elapsed().as_secs_f64();
        ranked
    }

    /// Every candidate, without the words the user blocked.
    fn search(&mut self, symbols: &[char], raw_keys: Option<&str>) -> CandidateOutput {
        let lm = self.lm.as_mut();
        let fusion = self.fusion.as_mut().filter(|_| lm.is_some());
        let mut sources = CandidateSources {
            lexicon: &self.lexicon,
            personal: &self.personal,
            tuning: &self.tuning,
            context: &self.session.context,
            swaps: self.config.swaps,
            english: &self.english,
            english_dict: &self.english_dict,
            copied: &mut self.copied,
            screen_text: self.on_screen.active_text(),
            v03: self.v03.as_ref(),
            lm: lm.map(|state| LmParts {
                lm: &mut *state.lm,
                joiner: &mut state.joiner,
            }),
            fusion,
        };
        let mut found = search_candidates(&mut sources, symbols, raw_keys, true);
        let words = self.personal.words();
        if !words.blocked.is_empty() {
            found.costs.retain(|word, _| !words.is_blocked(word));
            found.order.retain(|word| !words.is_blocked(word));
        }
        found
    }

    /// Offer the names and rare words of `text`, just copied, first for `ttl`
    /// seconds; the usual time if that is none.
    pub fn boost_text(&mut self, text: &str, ttl: f64) {
        let ttl = if ttl.is_finite() && ttl > 0.0 {
            ttl
        } else {
            self.tuning.boost_ttl
        };
        self.copied.add_text(&self.lexicon, text, ttl);
    }

    /// The text above the text field now being typed in ("": none, or unknown),
    /// whose words rank higher for a while. When the input box is empty and the
    /// screen text passes the CJK relevance safeguard, preload its tail into the
    /// LM KV cache so replies in empty chat boxes have full conversational context.
    pub fn set_screen_text(&mut self, text: &str) {
        let lexicon = &self.lexicon;
        self.on_screen
            .set_text_with(text, |run| lexicon.segment(run));
        if let Some(v03) = &mut self.v03 {
            v03.set_screen_text(text);
        }
        if self.session.context.trim().is_empty() {
            let next = lm_screen_prefix(self.on_screen.active_text(), &self.tuning);
            if next != self.lm_screen_loaded {
                let context = self.session.context.clone();
                self.context_changed(None, &context);
            }
        }
    }

    /// Drop a previously preloaded screen-text LM prefix once `on_screen`'s TTL
    /// has expired while the input box is still empty.
    fn clear_expired_screen_lm(&mut self) {
        if self.lm_screen_loaded.is_some()
            && self.session.context.trim().is_empty()
            && self.on_screen.active_text().is_empty()
        {
            let context = self.session.context.clone();
            self.context_changed(None, &context);
        }
    }

    /// Reset context when focus enters an empty text field (without unlearning
    /// words committed in the previous field), so a following `set_screen_text`
    /// sees an empty box and prefills the LM KV cache before the first keystroke.
    pub fn reset_empty_context(&mut self) {
        self.last_sent = Some(String::new());
        self.change_session(|session, _, _, on_change| {
            session.reset_empty_context(on_change);
        });
        self.clear_expired_screen_lm();
    }

    // ------------------------------------------------------------ work done ahead

    /// Evaluate the likeliest next tokens, before the first key.
    pub fn precompute_after_context(&mut self) {
        if let Some(state) = &mut self.lm {
            state.precomputer.after_context(&mut *state.lm, PRECOMPUTED);
        }
    }

    /// After the first key: the likeliest characters that it starts.
    pub fn precompute_for_symbol(&mut self, symbol: char) {
        if let Some(state) = &mut self.lm {
            state.precomputer.for_symbol(
                &self.lexicon,
                &self.personal,
                &mut *state.lm,
                symbol,
                self.tuning.precompute_prefixes,
            );
        }
    }

    /// After a short word's key: the first of its candidates in full, as the next
    /// key may extend one.
    pub fn precompute_for_candidates(&mut self, candidates: &[&str]) {
        if let Some(state) = &mut self.lm {
            (state.precomputer).for_candidates(&mut *state.lm, candidates, PRECOMPUTED);
        }
    }

    // ------------------------------------------------------------ memory

    /// Forget what was computed for the context.
    pub fn trim(&mut self) {
        self.forget_scores();
        if let Some(state) = &mut self.lm {
            state.lm.trim(TrimLevel::Light);
        }
        if let Some(fusion) = &mut self.fusion {
            fusion.trim(false);
        }
    }

    /// Also give back the memory of it, and of everything else that is made or read
    /// again as it is used: the caches, and the files of the lexicon and the models.
    pub fn trim_hard(&mut self) {
        self.forget_scores();
        self.lexicon.counts_changed(None);
        self.lexicon.trim();
        if let Some(fusion) = &mut self.fusion {
            fusion.trim(true);
        }
        if let Some(state) = &mut self.lm {
            state.joiner.trim();
            state.scores.shrink();
            state.precomputer = Precomputer::with_tuning(&self.tuning);
            state.lm.trim(TrimLevel::Aggressive);
        }
        memory::return_freed_pages();
    }

    /// Free the LM and what is of use only with one, and rank without it until another
    /// is attached. No failure: the engine is not degraded. The n-gram's file stays
    /// mapped for the next LM.
    pub fn unload_lm(&mut self) {
        self.lm = None;
        self.lm_screen_loaded = None;
        self.fusion = None;
        self.polish_tables = PolishCharTables::default();
        self.trim_hard();
    }

    // ------------------------------------------------------------ what changes a ranking

    /// The session's context became `context`: `added` at its end, or another one.
    /// An LM that cannot follow, or panics, is dropped here, so that what changed
    /// the context still ends as it should.
    fn context_changed(&mut self, added: Option<&str>, context: &str) {
        let failure = match catch(|| self.tell_context(added, context)) {
            Ok(Ok(())) => return,
            Ok(Err(error)) => format!("reading the context: {error}"),
            Err(panicked) => format!("reading the context {}", panicked.0),
        };
        self.degrade(failure);
    }

    /// The part of [`context_changed`](Self::context_changed) that may fail.
    fn tell_context(&mut self, added: Option<&str>, context: &str) -> Result<(), String> {
        self.forget_scores();
        let recent = last_chars(context, self.tuning.client_context_chars);
        let screen_prefix = if added.is_none() && recent.trim().is_empty() {
            lm_screen_prefix(self.on_screen.active_text(), &self.tuning)
        } else {
            None
        };
        let Some(state) = &mut self.lm else {
            self.lm_screen_loaded = None;
            return Ok(());
        };
        match added {
            None => {
                if let Some(prefix) = screen_prefix {
                    state.lm.reset_text(&prefix)?;
                    self.lm_screen_loaded = Some(prefix);
                } else {
                    state.lm.reset_text(recent)?;
                    self.lm_screen_loaded = None;
                }
                Ok(())
            }
            // What it had may leave no room for more.
            Some(added) => match state.lm.feed_text(added) {
                Ok(()) => Ok(()),
                Err(_) => {
                    self.lm_screen_loaded = None;
                    state.lm.reset_text(recent)
                }
            },
        }
    }

    /// Forget everything remembered for the context.
    fn forget_scores(&mut self) {
        // The LM last: it may panic.
        if let Some(fusion) = &mut self.fusion {
            fusion.set_context(&self.session.context);
        }
        if let Some(state) = &mut self.lm {
            state.joiner.forget();
            state.scores.forget(&mut *state.lm);
        }
    }

    // ------------------------------------------------------------ the session

    /// Change the session, then tell the other parts. Only then, so that nothing
    /// is half done if the LM fails.
    fn change_session<T>(
        &mut self,
        change: impl FnOnce(&mut Session, &mut Lexicon, &mut PersonalModel, &mut OnChange) -> T,
    ) -> T {
        let mut changes: Vec<(Option<String>, String)> = Vec::new();
        let result = change(
            &mut self.session,
            &mut self.lexicon,
            &mut self.personal,
            &mut |added, context| changes.push((added.map(str::to_string), context.to_string())),
        );
        for (added, context) in changes {
            self.context_changed(added.as_deref(), &context);
        }
        self.ensure_dag_index(); // a phrase may be new, or gone
        result
    }

    /// Commit a candidate: it becomes context, and its words are learned. With
    /// `symbols`, the Zhuyin it was typed as, that choice is recorded too, so it
    /// ranks first for them next time: pass them only for a word that was not
    /// ranked first.
    pub fn commit(&mut self, word: &str, symbols: Option<&str>) {
        self.last_sent = None;
        self.unsaved_commits += 1;
        let pieces = self.pieces_of(word);
        self.change_session(|session, lexicon, personal, on_change| {
            session.commit(lexicon, personal, word, &pieces, symbols, on_change);
        });
    }

    /// The lexicon words a committed candidate is learned as.
    fn pieces_of(&self, word: &str) -> Vec<String> {
        let is_known = self.lexicon.contains(word);
        match self.last.pieces.get(word) {
            Some(pieces) if !is_known => pieces.clone(), // joined in the latest ranking
            _ if is_known || self.lexicon.is_phrase(word) => self.lexicon.cut(word),
            _ => vec![word.to_string()], // an English term, or a word no ranking joined
        }
    }

    /// English typed in the input method.
    pub fn commit_english(&mut self, text: &str) {
        self.last_sent = None;
        self.change_session(|session, _, personal, on_change| {
            session.commit_english(personal, text, on_change);
        });
    }

    /// Text that teaches nothing, such as punctuation.
    pub fn commit_text(&mut self, text: &str) {
        self.last_sent = None;
        self.change_session(|session, _, _, on_change| session.commit_text(text, on_change));
    }

    /// Take back the last commit, and what was learned from it. Returns its text.
    pub fn undo(&mut self) -> Option<String> {
        self.last_sent = None;
        self.change_session(|session, lexicon, personal, on_change| {
            session.undo(lexicon, personal, on_change)
        })
    }

    /// Learn the English terms in the text before the cursor. `cut`: whether it is
    /// only the end of what the app has there. Not again for the text that
    /// [`set_context`](Self::set_context) had last.
    pub fn observe_context(&mut self, before: &str, cut: Option<bool>) {
        if self.last_sent.as_deref() != Some(before) {
            self.session
                .observe_context(&mut self.personal, before, cut);
        }
    }

    /// The text around the cursor in the app. `deleted`: how many deleting keys
    /// reached it since the last commit, if known. Returns the words taken back,
    /// as they were deleted there.
    pub fn set_context(
        &mut self,
        before: &str,
        after: Option<&str>,
        deleted: Option<i64>,
    ) -> Vec<String> {
        let has_deleted = deleted.is_some_and(|count| count > 0);
        if self.last_sent.as_deref() == Some(before) && !has_deleted {
            self.session.set_after(after);
            self.clear_expired_screen_lm();
            return Vec::new();
        }
        self.last_sent = Some(before.to_string());
        let taken_back = self.change_session(|session, lexicon, personal, on_change| {
            session.set_context(lexicon, personal, before, after, deleted, on_change)
        });
        if !taken_back.is_empty() {
            self.write_log(json!({"event": "taken_back", "words": taken_back}));
        }
        taken_back
    }

    /// [`set_context`](Self::set_context) for a front end that sends the text with each
    /// key: the text sent last is no news, whatever was deleted before it.
    pub fn follow_context(
        &mut self,
        before: &str,
        after: Option<&str>,
        deleted: Option<i64>,
    ) -> Vec<String> {
        let deleted = deleted.filter(|_| self.last_sent.as_deref() != Some(before));
        self.set_context(before, after, deleted)
    }

    /// Append `entry` and the time to the typing log, if there is one.
    fn write_log(&mut self, entry: Value) {
        let (Some(log), Value::Object(mut entry)) = (&mut self.log, entry) else {
            return;
        };
        entry.insert("ts".to_string(), typing_log::now_ms().into());
        log.write(&entry);
    }

    // ------------------------------------------------------------ the counts

    /// Save the user's counts, and merge what other machines saved.
    pub fn save(&mut self) -> Result<(), EngineError> {
        self.unsaved_commits = 0;
        let has_merged = if self.personal.is_dirty() {
            self.personal.save()
        } else {
            Ok(self.personal.shared_dir.is_some() && self.personal.merge_peers(false))
        };
        // Counts may have been merged before an error, too.
        if !matches!(has_merged, Ok(false)) {
            self.counts_changed();
        }
        match has_merged {
            Ok(_) => Ok(()),
            Err(error) => Err(EngineError::Io(error.to_string())),
        }
    }

    /// What `evals/rust_engine.py` compares with the Python engine.
    pub fn state(&self) -> Value {
        let lm_scores = self.lm.as_ref().map(|state| &state.scores.exact);
        json!({
            "context": self.session.context,
            "prev": self.session.prev,
            "after": self.session.after,
            "history_len": self.session.history.len(),
            "counts": self.personal.own_to_json(),
            "last_costs": self.last.costs,
            "last_pieces": self.last.pieces,
            "last_abbreviated": self.last.abbreviated,
            "last_copy_scores": self.last.copy_scores,
            "last_lm_scores": lm_scores.unwrap_or(&HashMap::new()),
            "has_lm": self.has_lm(),
            "degraded": self.is_degraded,
        })
    }
}

/// `Session` calls it with the text added to the context, or `None` if it is
/// another one, and the context.
type OnChange<'a> = dyn FnMut(Option<&str>, &str) + 'a;

/// The last `count` characters.
fn last_chars(text: &str, count: usize) -> &str {
    let start = text.char_indices().rev().take(count).last();
    start.map_or("", |(start, _)| &text[start..])
}

// ---------------------------------------------------------------- joins for the rescues

struct EngineJoins<'a> {
    lexicon: &'a Lexicon,
    personal: &'a PersonalModel,
    tuning: &'a Tuning,
    joiner: Option<&'a mut LmJoiner>,
}

impl RescueJoins for EngineJoins<'_> {
    fn by_frequency(&mut self, groups: &[String]) -> Vec<(String, i32)> {
        let joins = join_by_frequency(self.lexicon, self.personal, groups, JOIN_BEAM, JOIN_KEEP);
        joins
            .into_iter()
            .map(|(text, _, quality)| (text, quality))
            .collect()
    }

    fn led_by_lm(
        &mut self,
        lm: &mut dyn ContextLm,
        groups: &[String],
        beam: usize,
        keep: usize,
        whole: bool,
    ) -> Vec<(String, i32)> {
        let Some(joiner) = &mut self.joiner else {
            return Vec::new();
        };
        let mut sources = JoinSources {
            lexicon: self.lexicon,
            personal: self.personal,
            tuning: self.tuning,
            lm,
        };
        let job = JoinJob {
            groups: groups.to_vec(),
            beam,
            keep,
            whole,
        };
        let joins = joiner.join(&mut sources, &[job]).unwrap_or_default();
        let joins = joins.into_iter().flatten();
        joins.map(|(text, _, quality)| (text, quality)).collect()
    }
}

#[cfg(test)]
pub(crate) mod tests;
