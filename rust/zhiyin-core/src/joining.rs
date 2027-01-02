//! Joins several lexicon words into one candidate, for text that is no single
//! word: by frequency alone, or led by the LM. Port of
//! `zhiyin/engine/joining.py`.
//!
//! Python's sorts are stable and its dicts keep their order, and both decide
//! between equal scores; so do the `Vec`s here.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use zhiyin_lm::backend::EvalBase;

use crate::lexicon::{Lexicon, WordMatch};
use crate::lm_scores::ContextLm;
use crate::ngram::NgramFusion;
use crate::personal::PersonalModel;
use crate::tuning::Tuning;
use crate::zhuyin::is_tone;

mod index;

use index::WholeSyllableIndex;

/// Characters a joined word has at most.
pub const MAX_PIECE: usize = 4;
/// Texts and groups whose next words [`LmJoiner`] remembers, even where memory is
/// short: a sentence of a dozen syllables needs 1,500 (0.7 MB, until the context
/// changes), and with fewer most keys have the LM evaluate its texts again.
pub const NEXT_WORDS_LIMIT: usize = 2_048;
/// What each other memo of an [`LmJoiner`] holds, about.
const MEMO_LIMIT: usize = 2_048;
/// The same where memory is short.
const LOW_MEMORY_MEMO_LIMIT: usize = 256;
/// The usual `beam` and `keep` of [`join_by_frequency`].
pub const JOIN_BEAM: usize = 4;
pub const JOIN_KEEP: usize = 6;
/// Words of several tokens that go on for one first token, whose estimate they
/// share: a rare character's first byte token is shared by dozens.
const SHARING_LIMIT: usize = 6;

/// A joined text, the lexicon words it joins, and its quality: as in
/// `Lexicon::match_groups`, the worst piece's.
pub type Join = (String, Vec<String>, i32);

/// The highest score first; equals stay in order (all sorts here are stable).
fn descending(a: f64, b: f64) -> Ordering {
    // Adding 0.0 makes -0.0 equal to it, as in Python. A NaN has a place too: a
    // sort may panic without a total order.
    (b + 0.0).total_cmp(&(a + 0.0))
}

// ---------------------------------------------------------------- by frequency

/// Whether `word` is allowed as a single-character piece for `group`: multi-char
/// words always pass; a single character passes only if at least one of its
/// readings starting with `group` is in `lexicon.joinable`.
fn is_joinable_piece(lexicon: &Lexicon, word: &str, group: &str) -> bool {
    word.chars().count() != 1
        || lexicon
            .readings_of(word)
            .iter()
            .filter_map(|reading| reading.first())
            .any(|syl| syl.starts_with(group) && lexicon.is_joinable(word, syl))
}

/// Select up to `beam` matches for `span` in `join_by_frequency`. For single-group
/// spans, skip archaic non-joinable `quality == 0` single-character readings
/// (e.g. `比` read `ㄅㄧˋ`) when any joinable `quality == 0` reading exists, while
/// always preserving `quality > 0` matches in the remaining beam slots.
fn select_frequency_matches<'a>(
    lexicon: &Lexicon,
    span: &[String],
    matches: &[WordMatch<'a>],
    beam: usize,
) -> Vec<WordMatch<'a>> {
    if span.len() != 1 {
        return matches.iter().take(beam).copied().collect();
    }
    let q1_start = matches.partition_point(|m| m.quality == 0);
    let (q0, q1) = matches.split_at(q1_start);
    let g0 = &span[0];
    let mut selected: Vec<WordMatch<'a>> = q0
        .iter()
        .filter(|found| is_joinable_piece(lexicon, found.word, g0))
        .take(beam)
        .copied()
        .collect();
    if selected.is_empty() {
        return matches.iter().take(beam).copied().collect();
    }
    if selected.len() < beam {
        selected.extend(q1.iter().take(beam - selected.len()).copied());
    }
    selected
}

/// The best `keep` joins of two or more words covering all groups.
pub fn join_by_frequency(
    lexicon: &Lexicon,
    personal: &PersonalModel,
    groups: &[String],
    beam: usize,
    keep: usize,
) -> Vec<Join> {
    struct Path<'a> {
        score: f64,
        pieces: Vec<&'a str>,
        quality: u8,
    }
    fn sort(paths: &mut [Path]) {
        paths.sort_by(|a, b| {
            let by_quality = a.quality.cmp(&b.quality);
            by_quality.then_with(|| descending(a.score, b.score))
        });
    }

    let n = groups.len();
    // paths[i] covers groups[..i].
    let mut paths: Vec<Vec<Path>> = (0..=n).map(|_| Vec::new()).collect();
    paths[0].push(Path {
        score: 0.0,
        pieces: Vec::new(),
        quality: 0,
    });
    for start in 0..n {
        let mut so_far = std::mem::take(&mut paths[start]);
        sort(&mut so_far);
        so_far.truncate(beam);
        if so_far.is_empty() {
            continue;
        }
        for end in start + 1..=n.min(start + MAX_PIECE) {
            let span = &groups[start..end];
            let matches = lexicon.match_groups(personal, span);
            for found in select_frequency_matches(lexicon, span, &matches, beam) {
                paths[end].extend(so_far.iter().map(|path| Path {
                    score: path.score + found.score,
                    pieces: [path.pieces.as_slice(), &[found.word]].concat(),
                    quality: path.quality.max(found.quality),
                }));
            }
        }
    }
    let mut done = std::mem::take(&mut paths[n]);
    done.retain(|path| path.pieces.len() > 1);
    sort(&mut done);
    done.into_iter()
        .take(keep)
        .map(|path| {
            let pieces = path.pieces.iter().map(|piece| piece.to_string());
            (
                path.pieces.concat(),
                pieces.collect(),
                i32::from(path.quality),
            )
        })
        .collect()
}

// ---------------------------------------------------------------- led by the LM

/// What [`LmJoiner`] reads of the engine.
pub struct JoinSources<'a> {
    pub lexicon: &'a Lexicon,
    pub personal: &'a PersonalModel,
    pub tuning: &'a Tuning,
    /// It must have a tree kernel.
    pub lm: &'a mut dyn ContextLm,
}

/// One split of the keys for [`LmJoiner`] to join words for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoinJob {
    pub groups: Vec<String>,
    /// How many partial texts go on per position.
    pub beam: usize,
    /// How many joins it offers.
    pub keep: usize,
    /// Whether only words whose every character is spelled out join (a whole
    /// syllable, tone optional).
    pub whole: bool,
}

/// A partial text with its exact score.
struct State {
    score: f64,
    text: String,
    pieces: Vec<Arc<str>>,
}

/// A partial text and one more word, with its estimated score. The text is only
/// put together for the best.
struct Estimate {
    score: f64,
    before: Arc<State>,
    word: Arc<str>,
}

impl Estimate {
    fn state(&self) -> State {
        State {
            score: self.score,
            text: format!("{}{}", self.before.text, self.word),
            pieces: with_piece(&self.before.pieces, &self.word),
        }
    }
}

/// A [`JoinJob`] under way.
struct Search<'j> {
    job: &'j JoinJob,
    /// `ends[i]`: the partial texts covering `groups[..i]`.
    ends: Vec<Vec<Estimate>>,
}

/// What the partial texts at a position depend on, with the context: `whole`,
/// `beam` and the groups before it.
type StateKey = (bool, usize, String);
/// `whole`, the text before, and the groups typed.
type NextWordsKey = (bool, String, String);
/// The words that may follow a text, each with its estimated log-probability.
type NextWords = Arc<[(f64, Arc<str>)]>;
/// Whether a candidate word encodes to one LM token or several.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TokenCount {
    One,
    Several,
}

/// A lexicon word matching a span of phonetic groups, with its first token.
struct SpanWord {
    token: u32,
    token_count: TokenCount,
    text: Arc<str>,
}

/// Words matching a span of phonetic groups.
type SpanWords = Arc<[SpanWord]>;

/// A word's first LM token.
#[derive(Clone, Copy)]
struct FirstToken {
    token: u32,
    /// What words of several tokens share their estimate by; `None` for a word
    /// of one token.
    shared: Option<(u32, Option<u32>)>,
}

impl FirstToken {
    fn token_count(self) -> TokenCount {
        if self.shared.is_none() {
            TokenCount::One
        } else {
            TokenCount::Several
        }
    }
}

/// The first tokens of the words seen, without a pending space and with one.
#[derive(Default)]
struct FirstTokens([HashMap<Arc<str>, FirstToken>; 2]);

impl FirstTokens {
    /// The word and its first token; `None` if it has none. `spaced`: the word
    /// follows a space the LM has not been fed yet. `limit`: how many to remember.
    fn get(
        &mut self,
        lm: &dyn ContextLm,
        word: &str,
        spaced: bool,
        limit: usize,
    ) -> Option<(Arc<str>, FirstToken)> {
        let known = &mut self.0[usize::from(spaced)];
        if let Some((word, first)) = known.get_key_value(word) {
            return Some((word.clone(), *first));
        }
        let ids = if spaced {
            lm.encode_cand(word)
        } else {
            lm.encode(word)
        };
        let first = FirstToken {
            token: *ids.first()?,
            // After a pending space the first token may be that space alone.
            shared: (ids.len() > 1).then(|| (ids[0], spaced.then(|| ids[1]))),
        };
        let word: Arc<str> = Arc::from(word);
        if known.len() > limit {
            known.clear();
        }
        known.insert(word.clone(), first);
        Some((word, first))
    }
}

/// Counts the words that share their first token.
#[derive(Default)]
struct Sharing(HashMap<(u32, Option<u32>), usize>);

impl Sharing {
    /// Whether one more word with this first token may go on.
    fn admits(&mut self, first: FirstToken) -> bool {
        let Some(shared) = first.shared else {
            return true;
        };
        let words = self.0.entry(shared).or_insert(0);
        *words += 1;
        *words <= SHARING_LIMIT
    }
}

/// One cached tail step of a partial text's BPE prefix, used to heal cross-word
/// BPE merges (e.g. `不` + `決` -> single BPE token `不決`) without extra LM passes.
struct MergeStep {
    /// Length of `prefix` before `token` (`0` means root `lm.last_lp()`).
    prev_len: usize,
    /// Token at `prefix[prev_len]`.
    token: u32,
    /// Sum of `log P(prefix[j] | prefix[..j])` for `j in prev_len..prefix.len()`.
    suffix_logp: f64,
}

/// The LM's next-token distribution after a text: one it has evaluated, or the
/// context itself for an empty one.
struct NextToken {
    prefix: Option<Vec<u32>>,
    space_logz: f64,
    spaced: bool,
    /// Tail tokens of `prefix` from last backwards while their ancestor log-probs
    /// are cached in `EvalBase::Current`.
    merge_steps: Vec<MergeStep>,
}

impl NextToken {
    fn logp_at(lm: &dyn ContextLm, prefix: &[u32], token: u32) -> Option<f64> {
        let lp = if prefix.is_empty() {
            lm.last_lp()?.get(token as usize).copied()?
        } else {
            lm.prefix_lp_at(prefix, token, EvalBase::Current)?
        };
        Some(f64::from(lp))
    }

    fn after(lm: &mut dyn ContextLm, text: &str) -> Self {
        if text.is_empty() {
            return Self {
                prefix: None,
                space_logz: lm.space_logz(),
                spaced: lm.pending_space(),
                merge_steps: Vec::new(),
            };
        }
        let prefix = lm.encode_cand(text);
        let mut merge_steps = Vec::new();
        // When `text` merged with the context tail, `score_cached` scored it in
        // `EvalBase::Prev` rather than `EvalBase::Current`; subtracting `Current`
        // log-probs (e.g. near-zero `last_lp()[prefix[0]]`) would double-count
        // the heal and inflate the estimate.
        let merged_with_context = lm.tail_heal_active() && lm.healed_cand(text).0;
        if !merged_with_context {
            let mut suffix_logp = 0.0;
            for prev_len in (0..prefix.len()).rev() {
                let tok = prefix[prev_len];
                let Some(step_lp) = Self::logp_at(lm, &prefix[..prev_len], tok) else {
                    break;
                };
                suffix_logp += step_lp;
                merge_steps.push(MergeStep {
                    prev_len,
                    token: tok,
                    suffix_logp,
                });
            }
        }
        Self {
            prefix: Some(prefix),
            space_logz: 0.0,
            spaced: false,
            merge_steps,
        }
    }

    fn logp(&self, lm: &dyn ContextLm, token: u32, token_count: TokenCount) -> Result<f64, String> {
        // When `before`'s last token merges with a single-token `word` into one
        // BPE token (e.g. `不` + `決` -> `不決`), `P(token | ..., last)` is near
        // zero because the LM only saw the merged token in training. Replace with
        // the exact cached ancestor transition `log P(merged | prev) - log P(suffix | prev)`.
        // Restrict to single-token words so multi-token words (e.g. `決心` = [決, 心])
        // do not inherit a false merged bonus across their internal word boundary.
        if token_count == TokenCount::One {
            if let (Some(prefix), Some(first)) = (&self.prefix, self.merge_steps.first()) {
                if let Some(mut merged) = lm.merged_token(first.token, token) {
                    let mut chosen = first;
                    for step in &self.merge_steps[1..] {
                        if let Some(deeper) = lm.merged_token(step.token, merged) {
                            merged = deeper;
                            chosen = step;
                        } else {
                            break;
                        }
                    }
                    if let Some(merged_lp) = Self::logp_at(lm, &prefix[..chosen.prev_len], merged) {
                        return Ok(merged_lp - chosen.suffix_logp);
                    }
                }
            }
        }
        let logp = match &self.prefix {
            Some(prefix) => lm.prefix_lp_at(prefix, token, EvalBase::Current),
            None => lm
                .last_lp()
                .and_then(|logps| logps.get(token as usize))
                .copied(),
        };
        let logp = logp.ok_or_else(|| {
            let after = self.prefix.as_deref().unwrap_or_default();
            format!("no log-probability of token {token} after {after:?}")
        })?;
        Ok(f64::from(logp) - self.space_logz)
    }
}

/// A partial text of the phonetic DAG.
struct DagState {
    lm_logp: f64,
    /// The sum of its characters' reading priors.
    reading_prior: f64,
    text: String,
    pieces: Vec<Arc<str>>,
}

/// Those that go on from a position, the best first.
type DagStates = Arc<[Arc<DagState>]>;

/// A [`DagState`] and one more word, with their estimated score.
struct DagEstimate {
    score: f64,
    reading_prior: f64,
    text: String,
    before: Arc<DagState>,
    word: Arc<str>,
}

/// A word that spells a span of the DAG whole.
struct DagWord {
    token: u32,
    token_count: TokenCount,
    text: Arc<str>,
    chars: usize,
    reading_prior: f64,
}

/// [`join_by_frequency`] led by the LM instead: a beam search over the groups in
/// which each step may extend a partial text with any lexicon word matching the
/// next groups, ranked by the LM's next-token distribution after that text, so
/// a rarer character the context calls for (逼 in 你最牛逼, ㄋㄧㄗㄨㄟㄋㄧㄡㄅㄧ)
/// is not cut by frequency.
///
/// A partial text's exact score plus the next word's first-token
/// log-probability estimates the longer text's (single-token cross-word BPE
/// merges such as `不` + `決` -> `不決` are healed from cached ancestor
/// log-probabilities; multi-token words remain estimates); the best `2 * beam`
/// estimates at each position get exact scores and the best `beam` of those go on.
///
/// The partial texts at position i depend only on the groups before it and the
/// beam, and a word's estimate after a text only on the text and the word's
/// groups; the next key changes only the last group or adds one, so both are
/// kept until the context changes ([`forget`](Self::forget)) and a key costs a
/// pass or two, not two per character. The searches of one key run in step, so
/// that each position shares one pass over the LM.
///
/// Always give it the same lexicon, personal model and LM. An error is the LM's.
pub struct LmJoiner {
    /// About how many entries `next_words` holds.
    next_words_limit: usize,
    /// The same for each other memo.
    limit: usize,
    /// The partial texts that go on, exactly scored.
    states: HashMap<StateKey, Arc<[Arc<State>]>>,
    /// The words that may follow a text, each with its estimated log-probability.
    next_words: HashMap<NextWordsKey, NextWords>,
    /// By `whole`, whether a space is pending, and the groups typed.
    span_tokens: HashMap<(bool, bool, String), SpanWords>,
    first_tokens: FirstTokens,
    matches_version: Option<u64>,

    /// By beam, whether an n-gram is fused, and the keys so far.
    dag_states: HashMap<(usize, bool, String), DagStates>,
    /// By whether a space is pending, whether an n-gram is fused, and the keys.
    dag_span_words: HashMap<(bool, bool, String), Arc<[DagWord]>>,
    dag_index: Option<(u64, WholeSyllableIndex)>,
}

impl Default for LmJoiner {
    fn default() -> Self {
        Self::new()
    }
}

impl LmJoiner {
    pub fn new() -> Self {
        Self::with_limits(NEXT_WORDS_LIMIT, MEMO_LIMIT)
    }

    /// Remember less, if `low_memory`.
    pub fn with_low_memory(self, low_memory: bool) -> Self {
        let limit = if low_memory {
            LOW_MEMORY_MEMO_LIMIT
        } else {
            MEMO_LIMIT
        };
        Self { limit, ..self }
    }

    fn with_limits(next_words_limit: usize, limit: usize) -> Self {
        Self {
            next_words_limit,
            limit,
            states: HashMap::new(),
            next_words: HashMap::new(),
            span_tokens: HashMap::new(),
            first_tokens: FirstTokens::default(),
            matches_version: None,
            dag_states: HashMap::new(),
            dag_span_words: HashMap::new(),
            dag_index: None,
        }
    }

    /// The context changed.
    pub fn forget(&mut self) {
        self.states.clear();
        self.dag_states.clear();
        self.next_words.clear();
    }

    /// Forget all but the index of the words, which takes a while to make, and give
    /// back the memory.
    pub fn trim(&mut self) {
        let dag_index = self.dag_index.take();
        *self = Self {
            dag_index,
            ..Self::with_limits(self.next_words_limit, self.limit)
        };
    }

    /// Forget what was made from the lexicon's matches, if they may have changed
    /// since the last call.
    fn forget_if_matches_changed(&mut self, lexicon: &Lexicon) {
        let version = Some(lexicon.matches_version());
        if self.matches_version != version {
            self.forget();
            self.span_tokens.clear();
            self.matches_version = version;
        }
    }

    /// For each job, its best joins of two or more words typed in order, all of
    /// quality 0 ([`join_by_frequency`] offers the rest).
    pub fn join(
        &mut self,
        sources: &mut JoinSources,
        jobs: &[JoinJob],
    ) -> Result<Vec<Vec<Join>>, String> {
        // As the ranking does, which Python has not done yet at the first key.
        let healing = sources.tuning.bpe_token_healing;
        sources.lm.set_tail_healing(healing);
        self.forget_if_matches_changed(sources.lexicon);
        let mut searches: Vec<Search> = jobs
            .iter()
            .map(|job| Search {
                job,
                ends: (0..=job.groups.len()).map(|_| Vec::new()).collect(),
            })
            .collect();
        let longest = jobs.iter().map(|job| job.groups.len()).max().unwrap_or(0);
        for position in 0..longest {
            self.make_room();
            let mut active: Vec<&mut Search> = searches
                .iter_mut()
                .filter(|search| position < search.job.groups.len())
                .filter(|search| position == 0 || !search.ends[position].is_empty())
                .collect();
            if position > 0 {
                self.score_states(sources, &active, position)?;
            }
            self.extend(sources, &mut active, position)?;
        }
        best_joins(sources, &searches)
    }

    /// Forget the partial texts or their next words, if they are too many. Only
    /// between positions: `extend` reads the states just scored, and has the LM
    /// evaluate only the texts whose next words are not known when it starts.
    fn make_room(&mut self) {
        if self.states.len() > self.limit {
            self.states.clear();
        }
        if self.next_words.len() > self.next_words_limit {
            self.next_words.clear();
        }
    }

    /// Exact scores for the best estimates at the position.
    fn score_states(
        &mut self,
        sources: &mut JoinSources,
        searches: &[&mut Search],
        position: usize,
    ) -> Result<(), String> {
        let mut pending: Vec<(StateKey, &JoinJob, Vec<State>)> = Vec::new();
        for search in searches {
            let job = search.job;
            let key = state_key(job, position);
            if self.states.contains_key(&key) || pending.iter().any(|(other, ..)| *other == key) {
                continue;
            }
            let best = best_texts(search.ends[position].iter(), 2 * job.beam);
            pending.push((key, job, best));
        }
        let texts = pending.iter().flat_map(|(_, _, best)| best);
        evaluate(sources.lm, texts.map(|state| state.text.as_str()))?;
        for (key, job, mut best) in pending {
            let texts: Vec<&str> = best.iter().map(|state| state.text.as_str()).collect();
            let scores = sources.lm.score_cached(&texts)?;
            for (state, score) in best.iter_mut().zip(scores) {
                let groups = &job.groups[..position];
                state.score = score + pack_bonus(sources.lexicon, groups, &state.pieces);
            }
            best.sort_by(|a, b| descending(a.score, b.score));
            best.truncate(job.beam);
            self.states
                .insert(key, best.into_iter().map(Arc::new).collect());
        }
        Ok(())
    }

    /// Append every word that may follow at the position.
    fn extend(
        &mut self,
        sources: &mut JoinSources,
        searches: &mut [&mut Search],
        position: usize,
    ) -> Result<(), String> {
        let mut steps = Vec::new();
        let mut unseen: Vec<Arc<State>> = Vec::new();
        for search in searches.iter_mut() {
            let job = search.job;
            let states = if position > 0 {
                self.states[&state_key(job, position)].clone()
            } else {
                Arc::from([Arc::new(State {
                    score: 0.0,
                    text: String::new(),
                    pieces: Vec::new(),
                })])
            };
            let spans: Vec<(&[String], String)> = spans(sources.lexicon, &job.groups, position)
                .into_iter()
                .map(|span| (span, span.join(" ")))
                .collect();
            let is_unseen = |state: &&Arc<State>| {
                !state.text.is_empty()
                    && spans.iter().any(|(_, typed)| {
                        let key = (job.whole, state.text.clone(), typed.clone());
                        !self.next_words.contains_key(&key)
                    })
            };
            unseen.extend(states.iter().filter(is_unseen).cloned());
            steps.push((search, states, spans));
        }
        evaluate(sources.lm, unseen.iter().map(|state| state.text.as_str()))?;
        for (search, states, spans) in steps {
            let whole = search.job.whole;
            for before in states.iter() {
                for (span, typed) in &spans {
                    let words = self.words_after(sources, &before.text, span, typed, whole)?;
                    let end = &mut search.ends[position + span.len()];
                    for (logp, word) in words.iter() {
                        let bonus = pack_bonus(sources.lexicon, span, std::slice::from_ref(word));
                        end.push(Estimate {
                            score: before.score + logp + bonus,
                            before: before.clone(),
                            word: word.clone(),
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// The words that may extend `text` over the groups `span` (`typed`, when
    /// joined), each with its estimated log-probability from the LM's next-token
    /// distribution after the text.
    fn words_after(
        &mut self,
        sources: &mut JoinSources,
        text: &str,
        span: &[String],
        typed: &str,
        whole: bool,
    ) -> Result<NextWords, String> {
        let key = (whole, text.to_string(), typed.to_string());
        if let Some(words) = self.next_words.get(&key) {
            return Ok(words.clone());
        }
        let next = NextToken::after(sources.lm, text);
        let tokens = self.span_tokens(sources, span, typed, whole, next.spaced);
        let words = tokens
            .iter()
            .map(|word| {
                Ok((
                    next.logp(sources.lm, word.token, word.token_count)?,
                    word.text.clone(),
                ))
            })
            .collect::<Result<Arc<[_]>, String>>()?;
        self.next_words.insert(key, words.clone());
        Ok(words)
    }

    /// The words that may be joined for the groups `span`.
    fn span_tokens(
        &mut self,
        sources: &mut JoinSources,
        span: &[String],
        typed: &str,
        whole: bool,
        spaced: bool,
    ) -> SpanWords {
        let key = (whole, spaced, typed.to_string());
        if let Some(tokens) = self.span_tokens.get(&key) {
            return tokens.clone();
        }
        let lexicon = sources.lexicon;
        let mut tokens = Vec::new();
        let mut sharing = Sharing::default();
        // Those of quality 0 come first, each quality by frequency.
        let matches = lexicon.match_groups(sources.personal, span);
        for found in matches.iter().take_while(|found| found.quality == 0) {
            let word = found.word;
            let chars = word.chars().count();
            if chars > MAX_PIECE && lexicon.pack_bonus(word).is_none() {
                continue; // `spans` goes past MAX_PIECE for the packs' words alone
            }
            if !is_joinable_piece(lexicon, word, &span[0]) {
                continue;
            }
            if whole && !lexicon.spells(span, word) {
                continue;
            }
            let Some((word, first)) = self.first_tokens.get(sources.lm, word, spaced, self.limit)
            else {
                continue;
            };
            if sharing.admits(first) {
                tokens.push(SpanWord {
                    token: first.token,
                    token_count: first.token_count(),
                    text: word,
                });
            }
        }
        if self.span_tokens.len() > self.limit {
            self.span_tokens.clear();
        }
        let tokens: SpanWords = tokens.into();
        self.span_tokens.insert(key, tokens.clone());
        tokens
    }

    // ------------------------------------------------------------ the phonetic DAG

    /// Make the index that [`dag_join`](Self::dag_join) reads, unless it is made.
    /// It takes a while, so do so when the engine starts and when packs change
    /// or a phrase is learned, not on the next key.
    pub fn ensure_dag_index(&mut self, lexicon: &Lexicon, personal: &PersonalModel) {
        let version = lexicon.readings_version();
        if matches!(&self.dag_index, Some((made_for, _)) if *made_for == version) {
            return;
        }
        self.dag_index = None; // two would take too much memory on iOS
        self.dag_span_words.clear();
        let index = WholeSyllableIndex::new(lexicon, personal);
        self.dag_index = Some((version, index));
    }

    /// The words that spell `span` whole.
    fn dag_words(
        &mut self,
        sources: &JoinSources,
        span: &str,
        spaced: bool,
        fusion: Option<&NgramFusion>,
    ) -> Arc<[DagWord]> {
        let key = (spaced, fusion.is_some(), span.to_string());
        if let Some(words) = self.dag_span_words.get(&key) {
            return words.clone();
        }
        let index = self.dag_index.as_ref().map(|(_, index)| index);
        let priors = fusion.map(|fusion| fusion.typing.prior());
        let mut words = Vec::new();
        let mut sharing = Sharing::default();
        for word in index.into_iter().flat_map(|index| index.words(span)) {
            let Some((text, first)) = self.first_tokens.get(sources.lm, word, spaced, self.limit)
            else {
                continue;
            };
            if !sharing.admits(first) {
                continue;
            }
            let chars = word.chars().count();
            let reading_prior = match (priors, word.chars().next()) {
                (Some(priors), Some(character)) if chars == 1 => priors
                    .get(character, span)
                    .unwrap_or(sources.tuning.reading_prior_floor),
                _ => 0.0,
            };
            words.push(DagWord {
                token: first.token,
                token_count: first.token_count(),
                text,
                chars,
                reading_prior,
            });
        }
        if self.dag_span_words.len() > self.limit {
            self.dag_span_words.clear();
        }
        let words: Arc<[DagWord]> = words.into();
        self.dag_span_words.insert(key, words.clone());
        words
    }

    /// Run the whole-syllable phonetic DAG DP over `typed`, returning the
    /// covering spans and per-position beam states (reusing `self.dag_states`).
    fn dag_prefix_states<'t>(
        &mut self,
        sources: &mut JoinSources,
        weights: &DagWeights,
        typed: &'t str,
        beam: usize,
        end_mode: DagEnd,
        mut fusion: Option<&mut NgramFusion>,
    ) -> Result<Option<(Spans<'t>, Vec<DagStates>)>, String> {
        let Some(spans) = self
            .dag_index
            .as_ref()
            .and_then(|(_, index)| Spans::covering(typed, index))
        else {
            return Ok(None);
        };

        let fused = fusion.is_some();
        let end = spans.end();
        let mut states: Vec<DagStates> = vec![Arc::from([]); end + 1];
        states[0] = Arc::from([Arc::new(DagState {
            lm_logp: 0.0,
            reading_prior: 0.0,
            text: String::new(),
            pieces: Vec::new(),
        })]);
        for position in 1..=end {
            let steps: Vec<(&str, DagStates)> = spans.starts_by_end[position]
                .iter()
                .map(|&start| (spans.typed(start, position), states[start].clone()))
                .collect();
            if steps.is_empty() {
                continue;
            }
            let key = (beam, fused, spans.typed(0, position).to_string());
            if let Some(known) = self.dag_states.get(&key) {
                states[position] = known.clone();
                continue;
            }
            let estimates = self.dag_estimates(sources, weights, &steps, fusion.as_deref())?;
            if estimates.is_empty() {
                continue;
            }
            let kept = match end_mode {
                DagEnd::FinalWhole { keep } if position == end => {
                    weights.keep_whole(sources.lm, estimates, beam, keep, fusion.as_deref_mut())?
                }
                _ => weights.keep_partial(sources.lm, estimates, beam, fusion.as_deref_mut())?,
            };
            if self.dag_states.len() > self.limit {
                self.dag_states.clear();
            }
            self.dag_states.insert(key, kept.clone());
            states[position] = kept;
        }
        Ok(Some((spans, states)))
    }

    /// The best joins of the toneless `typed` read as whole syllables: one beam
    /// search over the keys that explores every way to split them at once, with
    /// one pass over the LM per position. None if no words spell the keys, or
    /// if they have tones.
    ///
    /// With `fusion`, the n-gram and the priors of the readings rank too.
    pub fn dag_join(
        &mut self,
        sources: &mut JoinSources,
        typed: &str,
        beam: usize,
        keep: usize,
        mut fusion: Option<&mut NgramFusion>,
    ) -> Result<Vec<Join>, String> {
        let tuning = sources.tuning;
        sources.lm.set_tail_healing(tuning.bpe_token_healing);
        self.forget_if_matches_changed(sources.lexicon);
        self.ensure_dag_index(sources.lexicon, sources.personal);
        let weights = DagWeights::new(sources, fusion.as_deref());
        let Some((spans, states)) = self.dag_prefix_states(
            sources,
            &weights,
            typed,
            beam,
            DagEnd::FinalWhole { keep },
            fusion.as_deref_mut(),
        )?
        else {
            return Ok(Vec::new());
        };
        let end = spans.end();
        Ok(states[end]
            .iter()
            .filter(|state| state.pieces.len() > 1)
            .take(keep)
            .map(|state| join_of(&state.text, &state.pieces))
            .collect())
    }

    /// Phonetic DAG for `butlast` inputs (whole syllables followed by one final
    /// first-symbol key, e.g. `ㄐㄧㄣㄕㄉㄧㄢㄧㄥㄅ` or `ㄉㄢㄧㄍㄨㄤㄕ`):
    /// reuses cached `dag_states` over the whole-syllable prefix and runs one
    /// final LM pass extending with both single-character and multi-character
    /// words ending in that symbol.
    pub fn dag_join_butlast(
        &mut self,
        sources: &mut JoinSources,
        typed: &str,
        beam: usize,
        keep: usize,
        mut fusion: Option<&mut NgramFusion>,
    ) -> Result<Vec<Join>, String> {
        let Some((last_idx, last_ch)) = typed.char_indices().next_back() else {
            return Ok(Vec::new());
        };
        let prefix = &typed[..last_idx];
        let last_sym = &typed[last_idx..];
        if prefix.is_empty() || is_tone(last_ch) {
            return Ok(Vec::new());
        }
        let tuning = sources.tuning;
        sources.lm.set_tail_healing(tuning.bpe_token_healing);
        self.forget_if_matches_changed(sources.lexicon);
        self.ensure_dag_index(sources.lexicon, sources.personal);
        let weights = DagWeights::new(sources, fusion.as_deref());
        let Some((spans, states)) = self.dag_prefix_states(
            sources,
            &weights,
            prefix,
            beam,
            DagEnd::PartialPrefix,
            fusion.as_deref_mut(),
        )?
        else {
            return Ok(Vec::new());
        };

        let mut tails: Vec<(usize, Vec<String>)> = Vec::new();
        let mut acc: Vec<String> = Vec::new();
        collect_butlast_tails(
            &spans,
            &states,
            sources.lexicon.syllables(),
            spans.end(),
            last_sym,
            &mut acc,
            &mut tails,
        );
        if tails.is_empty() {
            return Ok(Vec::new());
        }

        // Evaluate all distinct prefix states once before scoring extensions.
        evaluate(
            sources.lm,
            tails
                .iter()
                .flat_map(|(start, _)| states[*start].iter().take(beam))
                .map(|state| state.text.as_str()),
        )?;

        let mut estimates: Vec<DagEstimate> = Vec::new();
        let mut places: HashMap<String, usize> = HashMap::new();
        for (start, tail_groups) in &tails {
            let typed_key = tail_groups.join(" ");
            for before in states[*start].iter().take(beam) {
                let bonus_so_far = weights.pack_bonuses(&before.pieces);
                let next = NextToken::after(sources.lm, &before.text);
                let words = self.span_tokens(sources, tail_groups, &typed_key, false, next.spaced);
                let chars_before = before.text.chars().count();
                for word in words.iter() {
                    let logp = next.logp(sources.lm, word.token, word.token_count)?;
                    let word_chars = word.text.chars().count();
                    let score = before.lm_logp
                        + logp
                        + weights.reading_prior * before.reading_prior
                        + weights.char_bonus * (chars_before + word_chars) as f64
                        + bonus_so_far
                        + weights.pack_bonus(&word.text);
                    let text = format!("{}{}", before.text, word.text);
                    let place = places.get(&text).copied();
                    if place.is_some_and(|place| score <= estimates[place].score) {
                        continue;
                    }
                    let estimate = DagEstimate {
                        score,
                        reading_prior: before.reading_prior,
                        text,
                        before: before.clone(),
                        word: word.text.clone(),
                    };
                    match place {
                        Some(place) => estimates[place] = estimate,
                        None => {
                            places.insert(estimate.text.clone(), estimates.len());
                            estimates.push(estimate);
                        }
                    }
                }
            }
        }
        if estimates.is_empty() {
            return Ok(Vec::new());
        }
        let finals =
            weights.keep_whole(sources.lm, estimates, beam, keep, fusion.as_deref_mut())?;
        Ok(finals
            .iter()
            .filter(|state| state.pieces.len() > 1)
            .take(keep)
            .map(|state| join_of(&state.text, &state.pieces))
            .collect())
    }

    /// Every text that reaches a position, once, with the best of its estimated
    /// scores, in the order first found (which breaks ties). `steps`: the keys of
    /// each last word, and the partial texts before it.
    fn dag_estimates(
        &mut self,
        sources: &mut JoinSources,
        weights: &DagWeights,
        steps: &[(&str, DagStates)],
        fusion: Option<&NgramFusion>,
    ) -> Result<Vec<DagEstimate>, String> {
        // Those evaluated already too, so that the LM's cache keeps them.
        let before = steps.iter().flat_map(|(_, states)| states.iter());
        let texts = before.map(|state| state.text.as_str());
        evaluate(sources.lm, texts.filter(|text| !text.is_empty()))?;

        let mut estimates: Vec<DagEstimate> = Vec::new();
        let mut places: HashMap<String, usize> = HashMap::new();
        for (span, states) in steps {
            for before in states.iter() {
                let bonus_so_far = weights.pack_bonuses(&before.pieces);
                let next = NextToken::after(sources.lm, &before.text);
                let words = self.dag_words(sources, span, next.spaced, fusion);
                let chars_before = before.text.chars().count();
                for word in words.iter() {
                    let logp = next.logp(sources.lm, word.token, word.token_count)?;
                    let reading_prior = before.reading_prior + word.reading_prior;
                    let score = before.lm_logp
                        + logp
                        + weights.reading_prior * reading_prior
                        + weights.char_bonus * (chars_before + word.chars) as f64
                        + bonus_so_far
                        + weights.pack_bonus(&word.text);
                    let text = format!("{}{}", before.text, word.text);
                    let place = places.get(&text).copied();
                    if place.is_some_and(|place| score <= estimates[place].score) {
                        continue;
                    }
                    let estimate = DagEstimate {
                        score,
                        reading_prior,
                        text,
                        before: before.clone(),
                        word: word.text.clone(),
                    };
                    match place {
                        Some(place) => estimates[place] = estimate,
                        None => {
                            places.insert(estimate.text.clone(), estimates.len());
                            estimates.push(estimate);
                        }
                    }
                }
            }
        }
        Ok(estimates)
    }
}

/// What ranks the texts of the phonetic DAG besides the LM.
struct DagWeights<'a> {
    lexicon: &'a Lexicon,
    reading_prior: f64,
    ngram: f64,
    char_bonus: f64,
}

impl<'a> DagWeights<'a> {
    /// Without an n-gram, neither it nor the readings' priors count.
    fn new(sources: &JoinSources<'a>, fusion: Option<&NgramFusion>) -> Self {
        let tuning = sources.tuning;
        Self {
            lexicon: sources.lexicon,
            reading_prior: fusion.map_or(0.0, |_| tuning.dag_reading_prior_weight),
            ngram: fusion.map_or(0.0, |fusion| fusion.ngram_weight(tuning)),
            char_bonus: tuning.dag_char_bonus,
        }
    }

    /// In full: every syllable of the DAG is typed whole.
    fn pack_bonus(&self, word: &str) -> f64 {
        self.lexicon.pack_bonus(word).unwrap_or(0.0)
    }

    fn pack_bonuses(&self, pieces: &[Arc<str>]) -> f64 {
        if !self.lexicon.has_pack_bonus() {
            return 0.0;
        }
        pieces.iter().map(|piece| self.pack_bonus(piece)).sum()
    }

    /// The best `beam` texts that go on, of the likeliest estimates.
    fn keep_partial(
        &self,
        lm: &mut dyn ContextLm,
        mut estimates: Vec<DagEstimate>,
        beam: usize,
        fusion: Option<&mut NgramFusion>,
    ) -> Result<DagStates, String> {
        keep_likeliest(&mut estimates, 2 * beam);
        let texts: Vec<&str> = estimates.iter().map(|e| e.text.as_str()).collect();
        // With the distributions after them, which the next position needs: one
        // pass for both.
        evaluate(lm, texts.iter().copied())?;
        let lm_logps = lm.score_cached(&texts)?;
        Ok(self.best(estimates, lm_logps, beam, fusion))
    }

    /// The best `keep` texts of all the keys, of the likeliest estimates.
    fn keep_whole(
        &self,
        lm: &mut dyn ContextLm,
        mut estimates: Vec<DagEstimate>,
        beam: usize,
        keep: usize,
        fusion: Option<&mut NgramFusion>,
    ) -> Result<DagStates, String> {
        keep_likeliest(&mut estimates, 2 * beam.max(keep));
        let texts: Vec<&str> = estimates.iter().map(|e| e.text.as_str()).collect();
        let lm_logps = lm.score_tree(&texts, 0.0)?;
        Ok(self.best(estimates, lm_logps, keep, fusion))
    }

    /// The best `limit` texts by their exact scores.
    fn best(
        &self,
        estimates: Vec<DagEstimate>,
        lm_logps: Vec<f64>,
        limit: usize,
        mut fusion: Option<&mut NgramFusion>,
    ) -> DagStates {
        let mut ranked: Vec<(f64, Arc<DagState>)> = Vec::with_capacity(estimates.len());
        for (estimate, lm_logp) in estimates.into_iter().zip(lm_logps) {
            let ngram_logp = match fusion.as_deref_mut() {
                Some(fusion) if self.ngram > 0.0 => fusion.logp(&estimate.text),
                _ => 0.0,
            };
            let pieces = with_piece(&estimate.before.pieces, &estimate.word);
            let score = lm_logp
                + self.reading_prior * estimate.reading_prior
                + self.ngram * ngram_logp
                + self.char_bonus * estimate.text.chars().count() as f64
                + self.pack_bonuses(&pieces);
            let state = DagState {
                lm_logp,
                reading_prior: estimate.reading_prior,
                text: estimate.text,
                pieces,
            };
            ranked.push((score, Arc::new(state)));
        }
        ranked.sort_by(|a, b| descending(a.0, b.0));
        ranked.truncate(limit);
        ranked.into_iter().map(|(_, state)| state).collect()
    }
}

fn keep_likeliest(estimates: &mut Vec<DagEstimate>, limit: usize) {
    estimates.sort_by(|a, b| descending(a.score, b.score));
    estimates.truncate(limit);
}

// ---------------------------------------------------------------- helpers

fn state_key(job: &JoinJob, position: usize) -> StateKey {
    (job.whole, job.beam, job.groups[..position].join(" "))
}

fn with_piece(pieces: &[Arc<str>], word: &Arc<str>) -> Vec<Arc<str>> {
    pieces.iter().chain([word]).cloned().collect()
}

fn join_of(text: &str, pieces: &[Arc<str>]) -> Join {
    let pieces = pieces.iter().map(|piece| piece.to_string()).collect();
    (text.to_string(), pieces, 0)
}

/// The `limit` best estimates of distinct texts, best first.
fn best_texts<'e>(estimates: impl Iterator<Item = &'e Estimate>, limit: usize) -> Vec<State> {
    let mut sorted: Vec<&Estimate> = estimates.collect();
    sorted.sort_by(|a, b| descending(a.score, b.score));
    let mut seen = HashSet::new();
    sorted
        .into_iter()
        .map(Estimate::state)
        .filter(|state| seen.insert(state.text.clone()))
        .take(limit)
        .collect()
}

/// Have the LM's next-token distribution after each text at hand.
fn evaluate<'t>(
    lm: &mut dyn ContextLm,
    texts: impl Iterator<Item = &'t str>,
) -> Result<(), String> {
    let mut seen = HashSet::new();
    let prefixes: Vec<Vec<u32>> = texts
        .map(|text| lm.encode_cand(text))
        .filter(|prefix| seen.insert(prefix.clone()))
        .collect();
    if !prefixes.is_empty() {
        lm.eval_prefixes(&prefixes, EvalBase::Current)?;
    }
    Ok(())
}

/// The runs of `groups` from `start` on that one word may be typed as: up to
/// [`MAX_PIECE`] groups, or longer where a domain pack has a word so typed.
fn spans<'g>(lexicon: &Lexicon, groups: &'g [String], start: usize) -> Vec<&'g [String]> {
    let end = groups.len().min(start + MAX_PIECE);
    let longest = groups.len().min(start + lexicon.max_pack_chars());
    let short = (start + 1..=end).map(|end| &groups[start..end]);
    let long = (end + 1..=longest).map(|end| &groups[start..end]);
    short
        .chain(long.filter(|span| lexicon.has_pack_word_like(span)))
        .collect()
}

/// What a join of `pieces`, typed as `groups`, gains for the domain packs' words
/// among them: `Lexicon::pack_bonus`, by the share of each word's groups that
/// are whole syllables (see PACK_BONUS in `zhiyin/engine/tuning.py`).
fn pack_bonus(lexicon: &Lexicon, groups: &[String], pieces: &[Arc<str>]) -> f64 {
    if !lexicon.has_pack_bonus() {
        return 0.0;
    }
    let mut total = 0.0;
    let mut rest = groups;
    for word in pieces {
        let (typed, after) = rest.split_at(word.chars().count().min(rest.len()));
        if let Some(bonus) = lexicon.pack_bonus(word) {
            total += bonus * lexicon.share_spelled(typed, word);
        }
        rest = after;
    }
    total
}

fn best_joins(sources: &mut JoinSources, searches: &[Search]) -> Result<Vec<Vec<Join>>, String> {
    let finals: Vec<Vec<State>> = searches
        .iter()
        .map(|search| {
            let complete = search.ends.last().into_iter().flatten();
            // The lexicon's matches have the single words.
            let joined = complete.filter(|estimate| !estimate.before.pieces.is_empty());
            best_texts(joined, 2 * search.job.keep)
        })
        .collect();
    let mut seen = HashSet::new();
    let texts: Vec<&str> = finals
        .iter()
        .flatten()
        .map(|state| state.text.as_str())
        .filter(|text| seen.insert(*text))
        .collect();
    if texts.is_empty() {
        return Ok(vec![Vec::new(); searches.len()]);
    }
    let logps = sources.lm.score_tree(&texts, 0.0)?;
    let logps: HashMap<&str, f64> = texts.into_iter().zip(logps).collect();
    Ok(searches
        .iter()
        .zip(&finals)
        .map(|(search, best)| {
            let score = |state: &State| {
                let bonus = pack_bonus(sources.lexicon, &search.job.groups, &state.pieces);
                logps
                    .get(state.text.as_str())
                    .map_or(f64::NEG_INFINITY, |logp| logp + bonus)
            };
            let mut ranked: Vec<(f64, &State)> =
                best.iter().map(|state| (score(state), state)).collect();
            ranked.sort_by(|a, b| descending(a.0, b.0));
            ranked
                .into_iter()
                .take(search.job.keep)
                .map(|(_, state)| join_of(&state.text, &state.pieces))
                .collect()
        })
        .collect())
}

/// The spans of the keys that words spell, on some way from the first key to
/// the last.
struct Spans<'t> {
    typed: &'t str,
    /// Where each key starts in `typed`, and where the last one ends.
    offsets: Vec<usize>,
    /// For each position between keys, where the spans that end there start;
    /// none for one on no complete way.
    starts_by_end: Vec<Vec<usize>>,
}

impl<'t> Spans<'t> {
    /// `None` if no words cover the keys.
    fn covering(typed: &'t str, index: &WholeSyllableIndex) -> Option<Self> {
        let mut offsets: Vec<usize> = typed.char_indices().map(|(at, _)| at).collect();
        offsets.push(typed.len());
        let end = offsets.len() - 1;
        if end == 0 {
            return None;
        }
        // Forward: the positions that words reach from the first key.
        let mut reached = vec![false; end + 1];
        reached[0] = true;
        let mut starts_by_end = vec![Vec::new(); end + 1];
        for start in 0..end {
            if !reached[start] {
                continue;
            }
            for stop in start + 1..=end.min(start.saturating_add(index.longest())) {
                if index.contains(&typed[offsets[start]..offsets[stop]]) {
                    reached[stop] = true;
                    starts_by_end[stop].push(start);
                }
            }
        }
        if !reached[end] {
            return None;
        }
        // Backward: those from which words reach the last key.
        let mut leads_on = vec![false; end + 1];
        leads_on[end] = true;
        for stop in (1..=end).rev() {
            if leads_on[stop] {
                for &start in &starts_by_end[stop] {
                    leads_on[start] = true;
                }
            } else {
                starts_by_end[stop].clear();
            }
        }
        Some(Self {
            typed,
            offsets,
            starts_by_end,
        })
    }

    fn end(&self) -> usize {
        self.offsets.len() - 1
    }

    /// The keys between two positions.
    fn typed(&self, start: usize, end: usize) -> &'t str {
        &self.typed[self.offsets[start]..self.offsets[end]]
    }
}

/// How `dag_prefix_states` scores the final position of its input.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DagEnd {
    /// Complete whole-syllable query: keep `keep` final joins at `end`.
    FinalWhole { keep: usize },
    /// Whole-syllable prefix of a `butlast` query: keep `beam` partial states at `end`.
    PartialPrefix,
}

/// Walk backwards up to `MAX_PIECE - 1` whole syllables from `pos` in `spans`,
/// collecting every `(start_pos, [tail_syls..., last_sym])` with `start_pos > 0`
/// where `states[start_pos]` is non-empty (single lexicon words starting at `0`
/// are already found by `add_words`).
fn collect_butlast_tails(
    spans: &Spans<'_>,
    states: &[DagStates],
    syllables: &HashSet<String>,
    pos: usize,
    last_sym: &str,
    acc: &mut Vec<String>,
    out: &mut Vec<(usize, Vec<String>)>,
) {
    if pos > 0 && !states[pos].is_empty() {
        let mut groups: Vec<String> = acc.iter().rev().cloned().collect();
        groups.push(last_sym.to_string());
        out.push((pos, groups));
    }
    if acc.len() >= MAX_PIECE - 1 {
        return;
    }
    // A Zhuyin syllable has 1..=3 non-tone symbols (initial, medial, final).
    for len in 1..=3 {
        let Some(prev) = pos.checked_sub(len) else {
            break;
        };
        let syl = spans.typed(prev, pos);
        if syllables.contains(syl) {
            acc.push(syl.to_string());
            collect_butlast_tails(spans, states, syllables, prev, last_sym, acc, out);
            acc.pop();
        }
    }
}

#[cfg(test)]
mod tests;
