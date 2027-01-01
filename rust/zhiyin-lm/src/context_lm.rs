//! High-level `NativeContextLM` combining `BpeTokenizer`, `LlamaBackend`,
//! prefix caching, trailing-space healing, and exact `BPE_TOKEN_HEALING`
//! matching `zhiyin/lm.py` and `zhiyin/llama_lm.py`.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::backend::{EvalBase, LlamaBackend, LmBackend, TreeNode, TrimLevel};
use crate::ple::f16_to_f32;
use crate::tokenizer::BpeTokenizer;

const DEFAULT_MAX_PREFIX_CACHE: usize = 512;

/// IEEE 754 binary32 -> binary16 (round-to-nearest-even), matching NumPy `astype(np.float16)`.
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 0xff {
        if frac == 0 {
            return sign | 0x7c00; // +/-Inf
        }
        return sign | 0x7e00 | ((frac >> 13) as u16).max(1); // NaN
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 0x1f {
        return sign | 0x7c00; // overflow -> Inf
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign; // underflow -> +/-0
        }
        let mant = (frac | 0x0080_0000) >> (14 - new_exp);
        let rem = (frac | 0x0080_0000) & ((1u32 << (14 - new_exp)) - 1);
        let half = 1u32 << (13 - new_exp);
        let round = if rem > half || (rem == half && (mant & 1) != 0) {
            1
        } else {
            0
        };
        return sign | ((mant + round) as u16);
    }
    let mant = frac >> 13;
    let rem = frac & 0x1fff;
    let round = if rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0) {
        1
    } else {
        0
    };
    let combined = ((new_exp as u32) << 10) + mant + round;
    if combined >= 0x7c00 {
        sign | 0x7c00
    } else {
        sign | (combined as u16)
    }
}

#[inline]
fn checked_lp(arr: &[f32], id: u32) -> Result<f64, String> {
    arr.get(id as usize)
        .copied()
        .map(|v| v as f64)
        .ok_or_else(|| format!("token id {} out of range (vocab={})", id, arr.len()))
}

#[inline]
fn checked_lp_f16(arr: &[u16], id: u32) -> Result<f64, String> {
    arr.get(id as usize)
        .copied()
        .map(|b| f16_to_f32(b) as f64)
        .ok_or_else(|| format!("token id {} out of range (vocab={})", id, arr.len()))
}

/// True when a trailing space after `ch` should be healed (ASCII/Latin/digits/punctuation),
/// not after another space or a CJK character. Matches `zhiyin/lm.py::_healable_prev`.
#[inline]
pub fn healable_prev(ch: char) -> bool {
    ch != ' '
        && !('\u{3400}'..='\u{9FFF}').contains(&ch)
        && !('\u{F900}'..='\u{FAFF}').contains(&ch)
}

fn logsumexp_subset(lp: &[f32], ids: &[u32]) -> Option<f64> {
    let mut max_v = f64::NEG_INFINITY;
    let mut any = false;
    for &id in ids {
        let idx = id as usize;
        if idx < lp.len() {
            let v = lp[idx] as f64;
            if v > max_v {
                max_v = v;
            }
            any = true;
        }
    }
    if !any {
        return None;
    }
    let mut sum = 0.0f64;
    for &id in ids {
        let idx = id as usize;
        if idx < lp.len() {
            sum += ((lp[idx] as f64) - max_v).exp();
        }
    }
    Some(max_v + sum.ln())
}

/// The end of a context's tokens if they are more than `room`: rare characters and
/// emoji take several each. Then a quarter of the room stays free, for the text
/// that follows.
fn end_that_fits(tokens: &[u32], room: usize) -> &[u32] {
    if tokens.len() <= room {
        return tokens;
    }
    &tokens[tokens.len() - (room - room / 4)..]
}

/// The distributions after token prefixes. The oldest go first, as from
/// Python's dict: which are evaluated again, and in which batch, moves the
/// scores' last bits, so a random order would rank differently from run to run.
#[derive(Default)]
struct PrefixCache {
    lps: HashMap<Vec<u32>, Vec<u16>>,
    /// The keys of `lps`, oldest first.
    order: VecDeque<Vec<u32>>,
}

impl PrefixCache {
    fn len(&self) -> usize {
        self.lps.len()
    }

    fn clear_into(&mut self, pool: &mut Vec<Vec<u16>>, cap: usize) {
        for (_, v) in self.lps.drain() {
            if pool.len() < cap {
                pool.push(v);
            }
        }
        self.order.clear();
    }

    fn get(&self, prefix: &[u32]) -> Option<&Vec<u16>> {
        self.lps.get(prefix)
    }

    fn contains_key(&self, prefix: &[u32]) -> bool {
        self.lps.contains_key(prefix)
    }

    /// One already there keeps its age.
    fn insert(&mut self, prefix: Vec<u32>, lp: Vec<u16>, pool: &mut Vec<Vec<u16>>, cap: usize) {
        if let Some(old) = self.lps.insert(prefix.clone(), lp) {
            if pool.len() < cap {
                pool.push(old);
            }
        } else {
            self.order.push_back(prefix);
        }
    }

    /// Drop the `count` oldest but those in `keep`, or as many as there are.
    /// Returns how many, recycling dropped f16 slabs into `pool`.
    fn evict(
        &mut self,
        count: usize,
        keep: &HashSet<Vec<u32>>,
        pool: &mut Vec<Vec<u16>>,
        cap: usize,
    ) -> usize {
        let before = self.lps.len();
        let lps = &mut self.lps;
        self.order.retain(|prefix| {
            let stays = before - lps.len() == count || keep.contains(prefix);
            if !stays {
                if let Some(v) = lps.remove(prefix) {
                    if pool.len() < cap {
                        pool.push(v);
                    }
                }
            }
            stays
        });
        before - self.lps.len()
    }
}

/// The token's text if it is ordinary and only CJK (`U+4E00..=U+9FFF`).
fn cjk_text(tokenizer: &BpeTokenizer, id: u32) -> Option<&str> {
    if tokenizer.is_special(id) {
        return None;
    }
    let text = std::str::from_utf8(tokenizer.id_to_bytes(id)?).ok()?;
    let cjk = |c| ('\u{4E00}'..='\u{9FFF}').contains(&c);
    (!text.is_empty() && text.chars().all(cjk)).then_some(text)
}

/// The tokens that exact `BPE_TOKEN_HEALING` sums over (matches
/// `zhiyin/lm.py::_ensure_cjk_prefix_map`).
///
/// Only the ids of the CJK tokens, sorted by their bytes: those that start with a
/// given text are then one run. The bytes stay in the tokenizer.
pub struct CjkPrefixIndex {
    by_text: Vec<u32>,
}

impl CjkPrefixIndex {
    pub fn build(tokenizer: &BpeTokenizer) -> Self {
        let mut by_text: Vec<u32> = (0..tokenizer.vocab_size() as u32)
            .filter(|&id| cjk_text(tokenizer, id).is_some())
            .collect();
        by_text.sort_unstable_by_key(|&id| (tokenizer.id_to_bytes(id), id));
        by_text.shrink_to_fit();
        Self { by_text }
    }

    /// The ids of the CJK tokens that start with `text`, its own included, in
    /// ascending order. `None` unless `text` is a token and a longer one starts with it.
    /// `tokenizer` must be the one the index was built from.
    pub fn ids_with_prefix(&self, tokenizer: &BpeTokenizer, text: &str) -> Option<Vec<u32>> {
        let prefix = text.as_bytes();
        let bytes = |id: u32| tokenizer.id_to_bytes(id).unwrap_or_default();
        let run = &self.by_text[self.by_text.partition_point(|&id| bytes(id) < prefix)..];
        let run = &run[..run.partition_point(|&id| bytes(id).starts_with(prefix))];
        // The text itself sorts first. Of several tokens with it, the last counts,
        // as in Python's dict.
        let own = run.partition_point(|&id| bytes(id) == prefix);
        if own == 0 || own == run.len() {
            return None;
        }
        let mut ids = run[own - 1..].to_vec();
        ids.sort_unstable();
        Some(ids)
    }
}

pub struct NativeContextLM {
    pub tokenizer: BpeTokenizer,
    pub backend: LlamaBackend,
    pub tail_healing: bool,
    pub max_prefix_cache: usize,

    // Prefix log-prob caches stored as IEEE binary16 (token prefix -> f16 log-prob vector
    // over vocab), matching Python's float16 cache and RFC §5.2's 4 MiB iOS budget (64 * 32K * 2B).
    prefix_lp: PrefixCache,
    prev_prefix_lp: PrefixCache,
    /// Recycled f16 log-prob slabs (capped at `max_prefix_cache`) to eliminate
    /// libmalloc `Malloc Large` churn across keystrokes and context resets.
    lp_pool: Vec<Vec<u16>>,

    // Trailing-space healing state.
    pending_space: bool,
    can_pend_space: bool,
    space_logz: f64,
    space_tok_ids: Vec<u32>,

    // Exact BPE cross-commit token healing state (matches zhiyin/lm.py).
    cjk_index: Option<CjkPrefixIndex>,
    last_tok_text: String,
    tail_logz: f64,
    tail_unmerged_shift: f64,
    tail_state_epoch: u64,
    tail_ready_epoch: u64,
    heal_cache: HashMap<String, (bool, Vec<u32>)>,
}

impl NativeContextLM {
    pub fn new(tokenizer: BpeTokenizer, backend: LlamaBackend) -> Self {
        let space_tok_ids = tokenizer.space_token_ids();
        Self {
            tokenizer,
            backend,
            tail_healing: true,
            max_prefix_cache: DEFAULT_MAX_PREFIX_CACHE,
            prefix_lp: PrefixCache::default(),
            prev_prefix_lp: PrefixCache::default(),
            lp_pool: Vec::new(),
            pending_space: false,
            can_pend_space: false,
            space_logz: 0.0,
            space_tok_ids,
            cjk_index: None,
            last_tok_text: String::new(),
            tail_logz: 0.0,
            tail_unmerged_shift: 0.0,
            tail_state_epoch: 1,
            tail_ready_epoch: 0,
            heal_cache: HashMap::new(),
        }
    }

    #[inline]
    pub fn commit_token_id(&self) -> Option<u32> {
        self.tokenizer.commit_token_id()
    }

    #[inline]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }

    /// Tokenize candidate `phrase`, prepending the pending trailing space if active.
    pub fn encode_cand(&self, phrase: &str) -> Vec<u32> {
        if self.pending_space {
            let mut s = String::with_capacity(1 + phrase.len());
            s.push(' ');
            s.push_str(phrase);
            self.tokenizer.encode(&s)
        } else {
            self.tokenizer.encode(phrase)
        }
    }

    pub fn clear_prefix_cache(&mut self) {
        let cap = self.max_prefix_cache;
        self.prefix_lp.clear_into(&mut self.lp_pool, cap);
        self.prev_prefix_lp.clear_into(&mut self.lp_pool, cap);
    }

    /// `Aggressive` also gives back the memory of the caches, and the tables for
    /// healing, which are made again after the next change of the context.
    pub fn trim(&mut self, level: TrimLevel) {
        match level {
            TrimLevel::Light => {
                self.clear_prefix_cache();
                self.heal_cache.clear();
            }
            TrimLevel::Aggressive => {
                self.prefix_lp = PrefixCache::default();
                self.prev_prefix_lp = PrefixCache::default();
                self.lp_pool = Vec::new();
                self.heal_cache = HashMap::new();
                self.cjk_index = None;
                self.tail_ready_epoch = 0;
                self.tokenizer.trim();
            }
        }
        self.backend.trim(level);
    }

    fn update_space_logz(&mut self) {
        if !self.pending_space || self.space_tok_ids.is_empty() {
            self.space_logz = 0.0;
            return;
        }
        let Some(lp0) = self.backend.last_lp() else {
            self.space_logz = 0.0;
            return;
        };
        self.space_logz = logsumexp_subset(lp0, &self.space_tok_ids).unwrap_or(0.0);
    }

    /// Reset context from UTF-8 text (exact trailing-space healing & EOS sink prepending).
    pub fn reset_text(&mut self, text: &str) -> Result<(), String> {
        self.clear_prefix_cache();
        self.heal_cache.clear();
        self.last_tok_text.clear();
        self.tail_logz = 0.0;
        self.tail_unmerged_shift = 0.0;
        self.tail_state_epoch = self.tail_state_epoch.wrapping_add(1);

        let can_heal = !self.space_tok_ids.is_empty();
        let chars: Vec<char> = text.chars().collect();
        let body: &str = if can_heal
            && chars.len() >= 2
            && chars[chars.len() - 1] == ' '
            && healable_prev(chars[chars.len() - 2])
        {
            self.pending_space = true;
            self.can_pend_space = true;
            &text[..text.len() - 1]
        } else {
            self.pending_space = false;
            self.can_pend_space = chars.last().map(|&c| healable_prev(c)).unwrap_or(false);
            if text.is_empty() { "\n" } else { text }
        };

        let mut ids = Vec::new();
        if let Some(eos) = self
            .tokenizer
            .eos_token_id()
            .or_else(|| self.backend.eos_token_id())
        {
            ids.push(eos);
        }
        let body = self.tokenizer.encode(body);
        let room = self.backend.context_limit().saturating_sub(ids.len());
        ids.extend_from_slice(end_that_fits(&body, room));
        self.backend.reset(&ids)?;
        self.update_space_logz();
        Ok(())
    }

    /// Incrementally append UTF-8 text to the context (exact match to `zhiyin/lm.py::feed`).
    pub fn feed_text(&mut self, text: &str) -> Result<(), String> {
        if text.is_empty() {
            return Ok(());
        }
        let can_heal = !self.space_tok_ids.is_empty();
        let owned: String;
        let effective: &str = if self.pending_space {
            owned = format!(" {}", text);
            self.pending_space = false;
            &owned
        } else if can_heal && text == " " && self.can_pend_space {
            self.pending_space = true;
            let cap = self.max_prefix_cache;
            self.prefix_lp.clear_into(&mut self.lp_pool, cap);
            self.tail_state_epoch = self.tail_state_epoch.wrapping_add(1);
            self.update_space_logz();
            return Ok(());
        } else {
            text
        };

        let chars: Vec<char> = effective.chars().collect();
        let body: &str = if can_heal
            && chars.len() >= 2
            && chars[chars.len() - 1] == ' '
            && healable_prev(chars[chars.len() - 2])
        {
            self.pending_space = true;
            self.can_pend_space = true;
            &effective[..effective.len() - 1]
        } else {
            self.pending_space = false;
            self.can_pend_space = chars.last().map(|&c| healable_prev(c)).unwrap_or(false);
            effective
        };

        let ids = self.tokenizer.encode(body);
        self.clear_prefix_cache();
        self.heal_cache.clear();
        self.tail_state_epoch = self.tail_state_epoch.wrapping_add(1);
        if !ids.is_empty() {
            self.backend.append(&ids)?;
        }
        self.update_space_logz();
        Ok(())
    }

    /// True when exact Bayes BPE cross-commit token healing is active for the current context tail.
    /// Matches `zhiyin/lm.py::tail_heal_active` bit-for-bit.
    pub fn tail_heal_active(&mut self) -> bool {
        if !self.tail_healing
            || self.pending_space
            || self.backend.last_token_id().is_none()
            || self.backend.prev_last_lp().is_none()
            || self.backend.pos() < 2
        {
            return false;
        }
        if self.tail_ready_epoch != self.tail_state_epoch {
            self.tail_ready_epoch = self.tail_state_epoch;
            self.heal_cache.clear();
            let cap = self.max_prefix_cache;
            self.prev_prefix_lp.clear_into(&mut self.lp_pool, cap);

            let last_id = self.backend.last_token_id().unwrap();
            let index = self
                .cjk_index
                .get_or_insert_with(|| CjkPrefixIndex::build(&self.tokenizer));
            let text_opt = cjk_text(&self.tokenizer, last_id);
            let ids_opt = text_opt.and_then(|t| index.ids_with_prefix(&self.tokenizer, t));

            match (text_opt, ids_opt) {
                (Some(text), Some(ids)) => {
                    let lp_prev = self.backend.prev_last_lp().unwrap();
                    if let Some(&last_lp_val) = lp_prev.get(last_id as usize) {
                        let logz = logsumexp_subset(lp_prev, &ids).unwrap_or(0.0);
                        self.last_tok_text = text.to_owned();
                        self.tail_logz = logz;
                        self.tail_unmerged_shift = (last_lp_val as f64) - logz;
                    } else {
                        self.last_tok_text.clear();
                        self.tail_logz = 0.0;
                        self.tail_unmerged_shift = 0.0;
                    }
                }
                _ => {
                    self.last_tok_text.clear();
                    self.tail_logz = 0.0;
                    self.tail_unmerged_shift = 0.0;
                }
            }
        }
        !self.last_tok_text.is_empty()
    }

    /// `(is_merged, token_ids)` for `phrase` when `tail_heal_active()` is true.
    /// Matches `zhiyin/lm.py::_healed_cand`.
    pub fn healed_cand(&mut self, phrase: &str) -> (bool, Vec<u32>) {
        if let Some(entry) = self.heal_cache.get(phrase) {
            return entry.clone();
        }
        let last_id = self.backend.last_token_id().unwrap_or(u32::MAX);
        let entry = if phrase.is_empty() {
            (false, Vec::new())
        } else {
            let mut combined = String::with_capacity(self.last_tok_text.len() + phrase.len());
            combined.push_str(&self.last_tok_text);
            combined.push_str(phrase);
            let merged = self.tokenizer.encode(&combined);
            if !merged.is_empty() && merged[0] != last_id {
                (true, merged)
            } else {
                (false, self.encode_cand(phrase))
            }
        };
        self.heal_cache.insert(phrase.to_owned(), entry.clone());
        entry
    }

    /// Evaluate missing prefix trie nodes in `EvalBase::Current` or `EvalBase::Prev`
    /// and store their next-token log-prob distributions in the bounded prefix cache.
    pub fn eval_prefixes(&mut self, prefixes: &[Vec<u32>], base: EvalBase) -> Result<usize, String> {
        let missing: Vec<&Vec<u32>> = {
            let cache = match base {
                EvalBase::Current => &self.prefix_lp,
                EvalBase::Prev => &self.prev_prefix_lp,
            };
            prefixes
                .iter()
                .filter(|p| (1..=p.len()).any(|d| !cache.contains_key(&p[..d])))
                .collect()
        };
        if missing.is_empty() {
            return Ok(0);
        }

        // Build topologically ordered trie of all prefixes and their ancestors.
        let mut trie_prefixes: Vec<Vec<u32>> = Vec::new();
        let mut node_id: HashMap<Vec<u32>, usize> = HashMap::new();
        let mut tree_nodes: Vec<TreeNode> = Vec::new();
        for p in &missing {
            for d in 1..=p.len() {
                let anc = p[..d].to_vec();
                if !node_id.contains_key(&anc) {
                    let parent = if d == 1 {
                        None
                    } else {
                        node_id.get(&p[..d - 1]).copied()
                    };
                    let idx = tree_nodes.len();
                    node_id.insert(anc.clone(), idx);
                    trie_prefixes.push(anc);
                    tree_nodes.push(TreeNode {
                        token: p[d - 1],
                        parent,
                    });
                }
            }
        }

        let evaluated = tree_nodes.len();

        // Bounded cache eviction protecting every requested prefix & ancestor.
        // Evict BEFORE calling `eval_tree_f16` so evicted slabs immediately go into `lp_pool`
        // and get reused in-place with zero new 64 KiB / 128 KiB heap allocations!
        let mut protect: HashSet<Vec<u32>> = HashSet::new();
        for p in prefixes {
            for d in 1..=p.len() {
                protect.insert(p[..d].to_vec());
            }
        }
        for p in &trie_prefixes {
            protect.insert(p.clone());
        }

        // Enforce a COMBINED cap (`prefix_lp.len() + prev_prefix_lp.len() <= max_prefix_cache`)
        // so both caches together stay within RFC §5.2's 4 MiB iOS dirty footprint budget.
        let cap = self.max_prefix_cache;
        let total_after = self.prefix_lp.len() + self.prev_prefix_lp.len() + evaluated;
        let mut overflow = total_after.saturating_sub(cap);
        if overflow > 0 {
            let (primary, secondary) = match base {
                EvalBase::Current => (&mut self.prefix_lp, &mut self.prev_prefix_lp),
                EvalBase::Prev => (&mut self.prev_prefix_lp, &mut self.prefix_lp),
            };
            // Evict from the inactive cache first (it holds no protected entries for this call).
            overflow -= secondary.evict(overflow, &HashSet::new(), &mut self.lp_pool, cap);
            primary.evict(overflow, &protect, &mut self.lp_pool, cap);
        }

        let lps = self
            .backend
            .eval_tree_f16(&tree_nodes, base, &mut self.lp_pool)?;

        let cache = match base {
            EvalBase::Current => &mut self.prefix_lp,
            EvalBase::Prev => &mut self.prev_prefix_lp,
        };
        for (p, lp) in trie_prefixes.into_iter().zip(lps.into_iter()) {
            cache.insert(p, lp, &mut self.lp_pool, cap);
        }
        Ok(evaluated)
    }

    /// `(log P(first token | context), token count)` for each phrase (exact Bayes healing).
    pub fn first_token(&mut self, phrases: &[&str]) -> Result<(Vec<f64>, Vec<usize>), String> {
        if self.backend.last_lp().is_none() {
            return Err("context not initialized".to_string());
        }
        let heal = self.tail_heal_active();
        let mut firsts = Vec::with_capacity(phrases.len());
        let mut lens = Vec::with_capacity(phrases.len());
        if heal {
            if self.backend.prev_last_lp().is_none() {
                return Err("missing prev_last_lp".to_string());
            }
            let mut encoded: Vec<(bool, Vec<u32>)> = Vec::with_capacity(phrases.len());
            for &p in phrases {
                encoded.push(self.healed_cand(p));
            }
            let lp0 = self.backend.last_lp().unwrap();
            let lp_prev = self.backend.prev_last_lp().unwrap();
            let space_logz = self.space_logz;
            let t_logz = self.tail_logz;
            let t_shift = self.tail_unmerged_shift;
            for (merged, s) in encoded {
                if s.is_empty() {
                    firsts.push(0.0);
                    lens.push(0);
                    continue;
                }
                let sc = if merged {
                    checked_lp(lp_prev, s[0])? - t_logz
                } else {
                    checked_lp(lp0, s[0])? - space_logz + t_shift
                };
                firsts.push(sc);
                lens.push(s.len());
            }
        } else {
            let lp0 = self.backend.last_lp().unwrap();
            let space_logz = self.space_logz;
            for &p in phrases {
                let s = self.encode_cand(p);
                if s.is_empty() {
                    firsts.push(0.0);
                    lens.push(0);
                    continue;
                }
                firsts.push(checked_lp(lp0, s[0])? - space_logz);
                lens.push(s.len());
            }
        }
        Ok((firsts, lens))
    }

    /// Score all `phrases` using tree attention + exact `BPE_TOKEN_HEALING` + optional `<|commit|>`.
    pub fn score_tree(&mut self, phrases: &[&str], commit_weight: f64) -> Result<Vec<f64>, String> {
        if phrases.is_empty() {
            return Ok(Vec::new());
        }
        let cid = if commit_weight != 0.0 {
            self.commit_token_id()
        } else {
            None
        };
        let cw = if cid.is_some() { commit_weight } else { 0.0 };
        let extra = if cid.is_some() { 1usize } else { 0usize };
        let heal = self.tail_heal_active();

        let mut encoded: Vec<(bool, Vec<u32>)> = Vec::with_capacity(phrases.len());
        let mut needed_cur: Vec<Vec<u32>> = Vec::new();
        let mut seen_cur: HashSet<Vec<u32>> = HashSet::new();
        let mut needed_prev: Vec<Vec<u32>> = Vec::new();
        let mut seen_prev: HashSet<Vec<u32>> = HashSet::new();

        for &phrase in phrases {
            let (merged, s) = if heal {
                self.healed_cand(phrase)
            } else {
                (false, self.encode_cand(phrase))
            };
            let end_d = s.len() + extra;
            for d in 1..end_d {
                let p = s[..d].to_vec();
                if merged {
                    if seen_prev.insert(p.clone()) {
                        needed_prev.push(p);
                    }
                } else if seen_cur.insert(p.clone()) {
                    needed_cur.push(p);
                }
            }
            encoded.push((merged, s));
        }

        if !needed_cur.is_empty() {
            self.eval_prefixes(&needed_cur, EvalBase::Current)?;
        }
        if !needed_prev.is_empty() {
            self.eval_prefixes(&needed_prev, EvalBase::Prev)?;
        }

        let lp0 = self
            .backend
            .last_lp()
            .ok_or_else(|| "context not initialized".to_string())?;
        let lp_prev = self.backend.prev_last_lp();

        let mut scores = Vec::with_capacity(phrases.len());
        for (merged, s) in &encoded {
            if s.is_empty() {
                scores.push(0.0);
                continue;
            }
            let (mut sc, pfx) = if heal && *merged {
                let lp_p = lp_prev.ok_or_else(|| "missing prev_last_lp".to_string())?;
                (checked_lp(lp_p, s[0])? - self.tail_logz, &self.prev_prefix_lp)
            } else if heal {
                (
                    checked_lp(lp0, s[0])? - self.space_logz + self.tail_unmerged_shift,
                    &self.prefix_lp,
                )
            } else {
                (checked_lp(lp0, s[0])? - self.space_logz, &self.prefix_lp)
            };

            for d in 1..s.len() {
                let dist = pfx
                    .get(&s[..d])
                    .ok_or_else(|| format!("missing prefix {:?} in cache", &s[..d]))?;
                sc += checked_lp_f16(dist, s[d])?;
            }
            if let Some(commit_id) = cid {
                let dist = pfx
                    .get(s.as_slice())
                    .ok_or_else(|| format!("missing full prefix {:?} for commit", s))?;
                sc += cw * checked_lp_f16(dist, commit_id)?;
            }
            scores.push(sc);
        }

        Ok(scores)
    }

    /// Expose tail healing debug metadata for parity testing.
    pub fn tail_heal_info(&mut self) -> (bool, String, f64, f64) {
        let active = self.tail_heal_active();
        (
            active,
            self.last_tok_text.clone(),
            self.tail_logz,
            self.tail_unmerged_shift,
        )
    }

    #[inline]
    pub fn pending_space(&self) -> bool {
        self.pending_space
    }

    #[inline]
    pub fn space_logz(&self) -> f64 {
        self.space_logz
    }

    #[inline]
    pub fn last_lp(&self) -> Option<&[f32]> {
        self.backend.last_lp()
    }

    #[inline]
    pub fn prev_last_lp(&self) -> Option<&[f32]> {
        self.backend.prev_last_lp()
    }

    #[inline]
    pub fn prefix_lp_at(&self, prefix: &[u32], token_id: u32, base: EvalBase) -> Option<f32> {
        let cache = match base {
            EvalBase::Current => &self.prefix_lp,
            EvalBase::Prev => &self.prev_prefix_lp,
        };
        cache
            .get(prefix)
            .and_then(|v| v.get(token_id as usize))
            .map(|&bits| f16_to_f32(bits))
    }

    #[inline]
    pub fn has_prefix(&self, prefix: &[u32], base: EvalBase) -> bool {
        let cache = match base {
            EvalBase::Current => &self.prefix_lp,
            EvalBase::Prev => &self.prev_prefix_lp,
        };
        cache.contains_key(prefix)
    }

    /// Partial score from already-cached prefixes, matching `zhiyin/lm.py::partial_score`.
    /// Returns `Some((logp, is_exact))` or `None` if no context is initialized / empty phrase.
    pub fn partial_score(&mut self, phrase: &str, commit_weight: f64) -> Option<(f64, bool)> {
        self.backend.last_lp()?;
        let cid = if commit_weight != 0.0 {
            self.commit_token_id()
        } else {
            None
        };
        let cw = if cid.is_some() { commit_weight } else { 0.0 };
        let heal = self.tail_heal_active();
        let (merged, s) = if heal {
            self.healed_cand(phrase)
        } else {
            (false, self.encode_cand(phrase))
        };
        if s.is_empty() {
            return None;
        }
        let lp0 = self.backend.last_lp()?;
        let (mut sc, pfx) = if heal && merged {
            let lp_p = self.backend.prev_last_lp()?;
            (
                (*lp_p.get(s[0] as usize)? as f64) - self.tail_logz,
                &self.prev_prefix_lp,
            )
        } else if heal {
            (
                (*lp0.get(s[0] as usize)? as f64) - self.space_logz + self.tail_unmerged_shift,
                &self.prefix_lp,
            )
        } else {
            (
                (*lp0.get(s[0] as usize)? as f64) - self.space_logz,
                &self.prefix_lp,
            )
        };
        for d in 1..s.len() {
            match pfx.get(&s[..d]) {
                Some(dist) => sc += f16_to_f32(*dist.get(s[d] as usize)?) as f64,
                None => return Some((sc, false)),
            }
        }
        if let Some(commit_id) = cid {
            match pfx.get(s.as_slice()) {
                Some(dist) => sc += cw * (f16_to_f32(*dist.get(commit_id as usize)?) as f64),
                None => return Some((sc, false)),
            }
        }
        Some((sc, true))
    }

    /// Score `phrases` using only already-cached prefixes (matching `zhiyin/lm.py::score_cached`).
    pub fn score_cached(&mut self, phrases: &[&str]) -> Result<Vec<f64>, String> {
        let _ = self
            .backend
            .last_lp()
            .ok_or_else(|| "context not initialized".to_string())?;
        let mut out = Vec::with_capacity(phrases.len());
        for &phrase in phrases {
            let s = self.encode_cand(phrase);
            if s.is_empty() {
                out.push(0.0);
                continue;
            }
            let lp0 = self
                .backend
                .last_lp()
                .ok_or_else(|| "context not initialized".to_string())?;
            let mut sc = checked_lp(lp0, s[0])? - self.space_logz;
            for d in 1..s.len() {
                let dist = self
                    .prefix_lp
                    .get(&s[..d])
                    .ok_or_else(|| format!("score_cached: missing prefix {:?}", &s[..d]))?;
                sc += checked_lp_f16(dist, s[d])?;
            }
            out.push(sc);
        }
        Ok(out)
    }

    /// Speculatively precompute 1-token prefixes not yet in cache.
    pub fn precompute_tokens(&mut self, tokens: &[u32]) -> Result<usize, String> {
        let prefixes: Vec<Vec<u32>> = tokens
            .iter()
            .map(|&t| vec![t])
            .filter(|p| !self.prefix_lp.contains_key(p))
            .collect();
        if prefixes.is_empty() {
            return Ok(0);
        }
        self.eval_prefixes(&prefixes, EvalBase::Current)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::tests::sample_json;

    #[test]
    fn the_prefix_index_finds_what_the_maps_of_python_do() {
        let words = ["眼睛", "眼光", "眼睛人", "人", "人a", "睛眼人", "中文", "中"];
        let tokenizer = BpeTokenizer::from_json_str(&sample_json(&words)).unwrap();
        let index = CjkPrefixIndex::build(&tokenizer);

        let texts: Vec<(u32, &str)> = (0..tokenizer.vocab_size() as u32)
            .filter_map(|id| cjk_text(&tokenizer, id).map(|text| (id, text)))
            .collect();
        for &(_, text) in &texts {
            let starting: Vec<u32> = texts
                .iter()
                .filter(|(_, other)| other.starts_with(text))
                .map(|&(id, _)| id)
                .collect();
            let expected = (starting.len() > 1).then_some(starting);
            assert_eq!(index.ids_with_prefix(&tokenizer, text), expected, "{text}");
        }
        let id = |text: &str| tokenizer.token_to_id(text).unwrap();
        let mut eye = vec![id("眼"), id("眼睛"), id("眼光"), id("眼睛人")];
        eye.sort_unstable();
        assert_eq!(index.ids_with_prefix(&tokenizer, "眼"), Some(eye));
        assert_eq!(index.ids_with_prefix(&tokenizer, "人"), None, "人a is not CJK");
        assert_eq!(index.ids_with_prefix(&tokenizer, "文"), None, "not a token");
    }

    #[test]
    fn a_context_too_long_keeps_its_end() {
        let tokens: Vec<u32> = (0..300).collect();
        assert_eq!(end_that_fits(&tokens, 300), tokens);
        assert_eq!(end_that_fits(&tokens, 240), &tokens[120..]);
        assert_eq!(end_that_fits(&tokens, 1), [299]);
        assert!(end_that_fits(&tokens, 0).is_empty());
    }

    #[test]
    fn the_oldest_prefixes_go_first() {
        let mut cache = PrefixCache::default();
        let mut pool = Vec::new();
        for token in 0..5 {
            cache.insert(vec![token], vec![token as u16], &mut pool, 8);
        }
        cache.insert(vec![0], vec![0], &mut pool, 8); // as old as before; old slab recycled
        assert_eq!(pool.len(), 1);
        let keep = HashSet::from([vec![1]]);
        assert_eq!(cache.evict(2, &keep, &mut pool, 8), 2);
        assert_eq!(pool.len(), 3);
        let has = |token| cache.contains_key(&[token]);
        assert_eq!([0, 1, 2, 3, 4].map(has), [false, true, false, true, true]);
        assert_eq!(cache.evict(9, &keep, &mut pool, 8), 2);
        assert_eq!((cache.len(), cache.order.len()), (1, 1));
        assert_eq!(cache.evict(1, &keep, &mut pool, 8), 0);
    }
}
