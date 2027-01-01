//! Exact port of `zhiyin/engine/lm_scores.py`, parameterized over `ContextLm` trait
//! so both `zhiyin_lm::context_lm::NativeContextLM` and deterministic unit-test mocks work.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use zhiyin_lm::backend::{EvalBase, TrimLevel};
use zhiyin_lm::context_lm::NativeContextLM;

use crate::tuning::Tuning;

/// Key identifying a cached token prefix (either after current context or after prev context for token healing).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PrefixKey {
    Cur(Vec<u32>),
    Prev(Vec<u32>),
}

/// Abstract context-conditioned language model interface implemented by `NativeContextLM`.
pub trait ContextLm {
    fn has_tree_kernel(&self) -> bool {
        true
    }
    fn commit_token_id(&self) -> Option<u32>;
    fn set_tail_healing(&mut self, enabled: bool);
    fn tail_heal_active(&mut self) -> bool;
    fn healed_cand(&mut self, phrase: &str) -> (bool, Vec<u32>);
    fn encode(&self, text: &str) -> Vec<u32>;
    fn encode_cand(&self, phrase: &str) -> Vec<u32>;
    fn reset_text(&mut self, text: &str) -> Result<(), String>;
    fn feed_text(&mut self, text: &str) -> Result<(), String>;
    fn clear_prefix_cache(&mut self);
    fn trim(&mut self, level: TrimLevel);
    fn first_token(&mut self, phrases: &[&str]) -> Result<(Vec<f64>, Vec<usize>), String>;
    fn partial_score(&mut self, phrase: &str, commit_weight: f64) -> Option<(f64, bool)>;
    fn score_tree(&mut self, phrases: &[&str], commit_weight: f64) -> Result<Vec<f64>, String>;
    fn score_cached(&mut self, phrases: &[&str]) -> Result<Vec<f64>, String>;
    fn eval_prefixes(&mut self, prefixes: &[Vec<u32>], base: EvalBase) -> Result<usize, String>;
    fn precompute_tokens(&mut self, tokens: &[u32]) -> Result<usize, String>;
    fn pending_space(&self) -> bool;
    fn space_logz(&self) -> f64;
    fn last_lp(&self) -> Option<&[f32]>;
    fn prev_last_lp(&self) -> Option<&[f32]>;
    fn prefix_lp_at(&self, prefix: &[u32], token_id: u32, base: EvalBase) -> Option<f32>;
    fn has_prefix(&self, prefix: &[u32], base: EvalBase) -> bool;
    /// If `(left, right)` merges into a single BPE token, return that token's ID.
    fn merged_token(&self, _left: u32, _right: u32) -> Option<u32> {
        None
    }
}

impl ContextLm for NativeContextLM {
    fn commit_token_id(&self) -> Option<u32> {
        NativeContextLM::commit_token_id(self)
    }
    fn set_tail_healing(&mut self, enabled: bool) {
        self.tail_healing = enabled;
    }
    fn tail_heal_active(&mut self) -> bool {
        NativeContextLM::tail_heal_active(self)
    }
    fn healed_cand(&mut self, phrase: &str) -> (bool, Vec<u32>) {
        NativeContextLM::healed_cand(self, phrase)
    }
    fn encode(&self, text: &str) -> Vec<u32> {
        NativeContextLM::encode(self, text)
    }
    fn encode_cand(&self, phrase: &str) -> Vec<u32> {
        NativeContextLM::encode_cand(self, phrase)
    }
    fn reset_text(&mut self, text: &str) -> Result<(), String> {
        NativeContextLM::reset_text(self, text)
    }
    fn feed_text(&mut self, text: &str) -> Result<(), String> {
        NativeContextLM::feed_text(self, text)
    }
    fn clear_prefix_cache(&mut self) {
        NativeContextLM::clear_prefix_cache(self)
    }
    fn trim(&mut self, level: TrimLevel) {
        NativeContextLM::trim(self, level)
    }
    fn first_token(&mut self, phrases: &[&str]) -> Result<(Vec<f64>, Vec<usize>), String> {
        NativeContextLM::first_token(self, phrases)
    }
    fn partial_score(&mut self, phrase: &str, commit_weight: f64) -> Option<(f64, bool)> {
        NativeContextLM::partial_score(self, phrase, commit_weight)
    }
    fn score_tree(&mut self, phrases: &[&str], commit_weight: f64) -> Result<Vec<f64>, String> {
        NativeContextLM::score_tree(self, phrases, commit_weight)
    }
    fn score_cached(&mut self, phrases: &[&str]) -> Result<Vec<f64>, String> {
        NativeContextLM::score_cached(self, phrases)
    }
    fn eval_prefixes(&mut self, prefixes: &[Vec<u32>], base: EvalBase) -> Result<usize, String> {
        NativeContextLM::eval_prefixes(self, prefixes, base)
    }
    fn precompute_tokens(&mut self, tokens: &[u32]) -> Result<usize, String> {
        NativeContextLM::precompute_tokens(self, tokens)
    }
    fn pending_space(&self) -> bool {
        NativeContextLM::pending_space(self)
    }
    fn space_logz(&self) -> f64 {
        NativeContextLM::space_logz(self)
    }
    fn last_lp(&self) -> Option<&[f32]> {
        NativeContextLM::last_lp(self)
    }
    fn prev_last_lp(&self) -> Option<&[f32]> {
        NativeContextLM::prev_last_lp(self)
    }
    fn prefix_lp_at(&self, prefix: &[u32], token_id: u32, base: EvalBase) -> Option<f32> {
        NativeContextLM::prefix_lp_at(self, prefix, token_id, base)
    }
    fn has_prefix(&self, prefix: &[u32], base: EvalBase) -> bool {
        NativeContextLM::has_prefix(self, prefix, base)
    }
    fn merged_token(&self, left: u32, right: u32) -> Option<u32> {
        self.tokenizer.merged_token(left, right)
    }
}

/// Exact port of `zhiyin/engine/lm_scores.py::LmScores`.
pub struct LmScores {
    pub exact: HashMap<String, f64>,
    pub bounds: HashMap<String, f64>,
    pub right: HashMap<(String, String), f64>,
    pub commit: HashMap<String, f64>,
    pub seconds: f64,
}

impl Default for LmScores {
    fn default() -> Self {
        Self::new()
    }
}

impl LmScores {
    pub fn new() -> Self {
        Self {
            exact: HashMap::new(),
            bounds: HashMap::new(),
            right: HashMap::new(),
            commit: HashMap::new(),
            seconds: 0.0,
        }
    }

    pub fn forget(&mut self, lm: &mut dyn ContextLm) {
        self.exact.clear();
        self.bounds.clear();
        self.right.clear();
        self.commit.clear();
        lm.clear_prefix_cache();
    }

    /// Give back the memory that is not in use.
    pub fn shrink(&mut self) {
        self.exact.shrink_to_fit();
        self.bounds.shrink_to_fit();
        self.right.shrink_to_fit();
        self.commit.shrink_to_fit();
    }

    #[inline]
    fn commit_weight(lm: &dyn ContextLm, tuning: &Tuning) -> f64 {
        if tuning.commit_top > 0 {
            return 0.0;
        }
        if tuning.commit_weight != 0.0 && lm.commit_token_id().is_some() {
            tuning.commit_weight
        } else {
            0.0
        }
    }

    pub fn look_up(&mut self, lm: &mut dyn ContextLm, words: &[String], tuning: &Tuning) {
        lm.set_tail_healing(tuning.bpe_token_healing);
        let t = Instant::now();
        let cw = Self::commit_weight(lm, tuning);
        let new_words: Vec<&str> = words
            .iter()
            .filter(|w| !self.exact.contains_key(*w) && !self.bounds.contains_key(*w))
            .map(|s| s.as_str())
            .collect();
        if !new_words.is_empty() {
            if let Ok((firsts, lens)) = lm.first_token(&new_words) {
                for ((&w, logp), tokens) in new_words.iter().zip(firsts).zip(lens) {
                    if tokens == 1 && cw == 0.0 {
                        self.exact.insert(w.to_string(), logp);
                    } else {
                        self.bounds.insert(w.to_string(), logp);
                    }
                }
            }
        }
        self.seconds += t.elapsed().as_secs_f64();
        self.tighten(lm, words, tuning);
    }

    pub fn tighten(&mut self, lm: &mut dyn ContextLm, words: &[String], tuning: &Tuning) {
        let t = Instant::now();
        let cw = Self::commit_weight(lm, tuning);
        for w in words {
            let Some(&bound) = self.bounds.get(w) else {
                continue;
            };
            let Some((logp, is_exact)) = lm.partial_score(w, cw) else {
                continue;
            };
            if is_exact {
                self.exact.insert(w.clone(), logp);
                self.bounds.remove(w);
            } else if logp < bound {
                self.bounds.insert(w.clone(), logp);
            }
        }
        self.seconds += t.elapsed().as_secs_f64();
    }

    pub fn score(&mut self, lm: &mut dyn ContextLm, words: &[String], tuning: &Tuning) {
        let map = self.of(lm, words, tuning);
        for (w, logp) in map {
            self.exact.insert(w.clone(), logp);
            self.bounds.remove(&w);
        }
    }

    pub fn of(
        &mut self,
        lm: &mut dyn ContextLm,
        words: &[String],
        tuning: &Tuning,
    ) -> HashMap<String, f64> {
        lm.set_tail_healing(tuning.bpe_token_healing);
        let t = Instant::now();
        let cw = Self::commit_weight(lm, tuning);
        let mut out = HashMap::with_capacity(words.len());
        if !words.is_empty() {
            let refs: Vec<&str> = words.iter().map(|s| s.as_str()).collect();
            if let Ok(vals) = lm.score_tree(&refs, cw) {
                for (w, v) in words.iter().zip(vals) {
                    out.insert(w.clone(), v);
                }
            }
        }
        self.seconds += t.elapsed().as_secs_f64();
        out
    }

    pub fn first_logp(&self, lm: &mut dyn ContextLm, word: &str, tuning: &Tuning) -> f64 {
        lm.set_tail_healing(tuning.bpe_token_healing);
        if lm.tail_heal_active() {
            if let Ok((vals, _)) = lm.first_token(&[word]) {
                if let Some(&v) = vals.first() {
                    return v;
                }
            }
        }
        let ids = lm.encode_cand(word);
        if ids.is_empty() {
            return 0.0;
        }
        let lp = lm
            .last_lp()
            .and_then(|arr| arr.get(ids[0] as usize))
            .copied()
            .unwrap_or(0.0) as f64;
        lp - lm.space_logz()
    }

    pub fn prefixes(&self, lm: &mut dyn ContextLm, word: &str, tuning: &Tuning) -> HashSet<PrefixKey> {
        lm.set_tail_healing(tuning.bpe_token_healing);
        let cw = Self::commit_weight(lm, tuning);
        let extra = if cw != 0.0 { 1usize } else { 0usize };
        let mut out = HashSet::new();
        if lm.tail_heal_active() {
            let (merged, ids) = lm.healed_cand(word);
            let end = ids.len() + extra;
            for d in 1..end {
                let key = if merged {
                    PrefixKey::Prev(ids[..d].to_vec())
                } else {
                    PrefixKey::Cur(ids[..d].to_vec())
                };
                out.insert(key);
            }
        } else {
            let ids = lm.encode_cand(word);
            let end = ids.len() + extra;
            for d in 1..end {
                out.insert(PrefixKey::Cur(ids[..d].to_vec()));
            }
        }
        out
    }

    #[inline]
    pub fn evaluated(&self, lm: &dyn ContextLm, prefix: &PrefixKey) -> bool {
        match prefix {
            PrefixKey::Cur(p) => lm.has_prefix(p, EvalBase::Current),
            PrefixKey::Prev(p) => lm.has_prefix(p, EvalBase::Prev),
        }
    }

    pub fn fit(
        &self,
        lm: &mut dyn ContextLm,
        words: &[String],
        budget: usize,
        tuning: &Tuning,
    ) -> bool {
        let mut new_set: HashSet<PrefixKey> = HashSet::new();
        for w in words {
            for p in self.prefixes(lm, w, tuning) {
                if !self.evaluated(lm, &p) {
                    new_set.insert(p);
                    if new_set.len() > budget {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub fn right_logps(
        &mut self,
        lm: &mut dyn ContextLm,
        words: &[String],
        right: &str,
        tuning: &Tuning,
    ) -> Vec<f64> {
        lm.set_tail_healing(tuning.bpe_token_healing);
        let t = Instant::now();
        let mut seen = HashSet::new();
        let mut new_words: Vec<String> = Vec::new();
        for w in words {
            if seen.insert(w.as_str())
                && !self.right.contains_key(&(w.clone(), right.to_string()))
            {
                new_words.push(w.clone());
            }
        }
        if !new_words.is_empty() && lm.has_tree_kernel() {
            let tail = lm.encode(right);
            let tail_len = tail.len();
            let heal = lm.tail_heal_active();
            let mut cur_ids: Vec<(String, Vec<u32>)> = Vec::new();
            let mut prev_ids: Vec<(String, Vec<u32>)> = Vec::new();
            for w in &new_words {
                let (merged, mut base) = if heal {
                    lm.healed_cand(w)
                } else {
                    (false, lm.encode_cand(w))
                };
                base.extend_from_slice(&tail);
                if merged {
                    prev_ids.push((w.clone(), base));
                } else {
                    cur_ids.push((w.clone(), base));
                }
            }
            if !cur_ids.is_empty() {
                let mut prefs = Vec::new();
                let mut pseen = HashSet::new();
                for (_, s) in &cur_ids {
                    let start = s.len().saturating_sub(tail_len);
                    for d in start..s.len() {
                        if d > 0 {
                            let p = s[..d].to_vec();
                            if pseen.insert(p.clone()) {
                                prefs.push(p);
                            }
                        }
                    }
                }
                if lm.eval_prefixes(&prefs, EvalBase::Current).is_ok() {
                    for (w, s) in &cur_ids {
                        let start = s.len().saturating_sub(tail_len);
                        let mut sum = 0.0;
                        let mut ok = true;
                        for d in start..s.len() {
                            let step_lp = if d == 0 {
                                lm.last_lp()
                                    .and_then(|a| a.get(s[0] as usize))
                                    .map(|&v| (v as f64) - lm.space_logz())
                            } else {
                                lm.prefix_lp_at(&s[..d], s[d], EvalBase::Current)
                                    .map(|v| v as f64)
                            };
                            match step_lp {
                                Some(v) => sum += v,
                                None => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            self.right.insert((w.clone(), right.to_string()), sum);
                        }
                    }
                }
            }
            if !prev_ids.is_empty() {
                let mut prefs = Vec::new();
                let mut pseen = HashSet::new();
                for (_, s) in &prev_ids {
                    let start = s.len().saturating_sub(tail_len);
                    for d in start..s.len() {
                        if d > 0 {
                            let p = s[..d].to_vec();
                            if pseen.insert(p.clone()) {
                                prefs.push(p);
                            }
                        }
                    }
                }
                if lm.eval_prefixes(&prefs, EvalBase::Prev).is_ok() {
                    for (w, s) in &prev_ids {
                        let start = s.len().saturating_sub(tail_len);
                        let mut sum = 0.0;
                        let mut ok = true;
                        for d in start..s.len() {
                            let step_lp = if d == 0 {
                                lm.prev_last_lp()
                                    .and_then(|a| a.get(s[0] as usize))
                                    .map(|&v| v as f64)
                            } else {
                                lm.prefix_lp_at(&s[..d], s[d], EvalBase::Prev)
                                    .map(|v| v as f64)
                            };
                            match step_lp {
                                Some(v) => sum += v,
                                None => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            self.right.insert((w.clone(), right.to_string()), sum);
                        }
                    }
                }
            }
        } else if !new_words.is_empty() {
            let joined: Vec<String> = new_words.iter().map(|w| format!("{w}{right}")).collect();
            let j_refs: Vec<&str> = joined.iter().map(|s| s.as_str()).collect();
            let w_refs: Vec<&str> = new_words.iter().map(|s| s.as_str()).collect();
            if let (Ok(both), Ok(alone)) = (lm.score_tree(&j_refs, 0.0), lm.score_tree(&w_refs, 0.0))
            {
                for ((w, b), a) in new_words.iter().zip(both).zip(alone) {
                    self.right.insert((w.clone(), right.to_string()), b - a);
                }
            }
        }
        self.seconds += t.elapsed().as_secs_f64();
        words
            .iter()
            .map(|w| self.right.get(&(w.clone(), right.to_string())).copied().unwrap_or(0.0))
            .collect()
    }

    pub fn commit_logps(
        &mut self,
        lm: &mut dyn ContextLm,
        words: &[String],
        tuning: &Tuning,
    ) -> Vec<f64> {
        let Some(cid) = lm.commit_token_id() else {
            return vec![0.0; words.len()];
        };
        lm.set_tail_healing(tuning.bpe_token_healing);
        let t = Instant::now();
        let mut seen = HashSet::new();
        let mut new_words: Vec<String> = Vec::new();
        for w in words {
            if seen.insert(w.as_str()) && !self.commit.contains_key(w) {
                new_words.push(w.clone());
            }
        }
        if !new_words.is_empty() && lm.has_tree_kernel() {
            let heal = lm.tail_heal_active();
            let mut cur_ids: Vec<(String, Vec<u32>)> = Vec::new();
            let mut prev_ids: Vec<(String, Vec<u32>)> = Vec::new();
            for w in &new_words {
                let (merged, s) = if heal {
                    lm.healed_cand(w)
                } else {
                    (false, lm.encode_cand(w))
                };
                if merged {
                    prev_ids.push((w.clone(), s));
                } else {
                    cur_ids.push((w.clone(), s));
                }
            }
            if !cur_ids.is_empty() {
                let mut seqs = Vec::new();
                let mut sseen = HashSet::new();
                for (_, s) in &cur_ids {
                    if !s.is_empty() && sseen.insert(s.clone()) {
                        seqs.push(s.clone());
                    }
                }
                let eval_ok = if !seqs.is_empty() {
                    lm.eval_prefixes(&seqs, EvalBase::Current).is_ok()
                } else {
                    true
                };
                if eval_ok {
                    for (w, seq) in &cur_ids {
                        let v = if seq.is_empty() {
                            lm.last_lp().and_then(|a| a.get(cid as usize)).copied()
                        } else {
                            lm.prefix_lp_at(seq, cid, EvalBase::Current)
                        };
                        if let Some(val) = v {
                            self.commit.insert(w.clone(), val as f64);
                        }
                    }
                }
            }
            if !prev_ids.is_empty() {
                let mut seqs = Vec::new();
                let mut sseen = HashSet::new();
                for (_, s) in &prev_ids {
                    if !s.is_empty() && sseen.insert(s.clone()) {
                        seqs.push(s.clone());
                    }
                }
                let eval_ok = if !seqs.is_empty() {
                    lm.eval_prefixes(&seqs, EvalBase::Prev).is_ok()
                } else {
                    true
                };
                if eval_ok {
                    for (w, seq) in &prev_ids {
                        let v = if seq.is_empty() {
                            lm.prev_last_lp()
                                .and_then(|a| a.get(cid as usize))
                                .copied()
                        } else {
                            lm.prefix_lp_at(seq, cid, EvalBase::Prev)
                        };
                        if let Some(val) = v {
                            self.commit.insert(w.clone(), val as f64);
                        }
                    }
                }
            }
        } else if !new_words.is_empty() {
            let refs: Vec<&str> = new_words.iter().map(|s| s.as_str()).collect();
            if let (Ok(total), Ok(raw)) = (lm.score_tree(&refs, 1.0), lm.score_tree(&refs, 0.0)) {
                for ((w, tot), r) in new_words.iter().zip(total).zip(raw) {
                    self.commit.insert(w.clone(), tot - r);
                }
            }
        }
        self.seconds += t.elapsed().as_secs_f64();
        words
            .iter()
            .map(|w| self.commit.get(w).copied().unwrap_or(0.0))
            .collect()
    }
}
