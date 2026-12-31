//! A made-up LM whose every log-probability follows from the tokens before it:
//! `candidates_trace.py` has the same one in Python. The parent module imports
//! `ContextLm`, as the crate's own tests and the ones in `tests/` name it
//! differently.

use std::collections::HashSet;

use zhiyin_lm::backend::{EvalBase, TrimLevel};

use super::ContextLm;

const VOCABULARY: u32 = 1024;

pub struct FakeLm {
    context: u32,
    pending_space: bool,
    last_lp: Vec<f32>,
    /// The texts' prefixes evaluated since the last reset.
    evaluated: HashSet<Vec<u32>>,
    /// Certain after any text, for tests that want a certain text to win.
    preferred: HashSet<u32>,
    /// How often `eval_prefixes` had something to do.
    pub passes: usize,
    pub has_kernel: bool,
    pub fails: bool,
}

impl FakeLm {
    pub fn new(context: &str) -> Self {
        let mut lm = Self {
            context: 0,
            pending_space: false,
            last_lp: Vec::new(),
            evaluated: HashSet::new(),
            preferred: HashSet::new(),
            passes: 0,
            has_kernel: true,
            fails: false,
        };
        lm.reset_text(context).unwrap();
        lm
    }

    /// Make each character of `text` certain wherever it comes, and all others
    /// very unlikely.
    #[allow(dead_code)] // by the crate's own tests only
    pub fn prefer(&mut self, text: &str) {
        self.preferred = tokens(text).into_iter().collect();
        self.last_lp = self.distribution(&[]);
    }

    fn logp(&self, prefix: &[u32], token: u32) -> f32 {
        let hash = prefix.iter().fold(self.context, |hash, &t| mix(hash, t));
        if self.preferred.contains(&token) {
            return 0.0;
        }
        let penalty = if self.preferred.is_empty() { 0.0 } else { 16.0 };
        let mut x = hash ^ token.wrapping_mul(2_654_435_761);
        x ^= x >> 15;
        x = x.wrapping_mul(2_246_822_519);
        x ^= x >> 13;
        // Few enough bits for the f16 that Python's cache holds.
        -((x % 1024) as f32 / 64.0) - penalty
    }

    fn distribution(&self, prefix: &[u32]) -> Vec<f32> {
        (0..VOCABULARY).map(|t| self.logp(prefix, t)).collect()
    }

    fn score(&self, text: &str) -> Result<f64, String> {
        let tokens = self.encode_cand(text);
        let mut score = f64::from(self.last_lp[tokens[0] as usize]) - self.space_logz();
        for at in 1..tokens.len() {
            let logp = self.prefix_lp_at(&tokens[..at], tokens[at], EvalBase::Current);
            score += f64::from(logp.ok_or(format!("{text} is not evaluated"))?);
        }
        Ok(score)
    }

    fn work(&self) -> Result<(), String> {
        if self.fails {
            return Err("the LM failed".to_string());
        }
        Ok(())
    }
}

fn mix(hash: u32, token: u32) -> u32 {
    let hash = hash.wrapping_mul(31).wrapping_add(token + 1);
    hash.wrapping_mul(16_777_619)
}

/// Two tokens for one character in three, the first shared by many.
fn tokens(text: &str) -> Vec<u32> {
    text.chars()
        .map(u32::from)
        .flat_map(|code| match code % 3 {
            0 => vec![code % 61, 64 + code % 191],
            _ => vec![256 + code % 768],
        })
        .collect()
}

impl ContextLm for FakeLm {
    fn has_tree_kernel(&self) -> bool {
        self.has_kernel
    }
    fn commit_token_id(&self) -> Option<u32> {
        None
    }
    fn set_tail_healing(&mut self, _enabled: bool) {}
    fn tail_heal_active(&mut self) -> bool {
        false
    }
    fn healed_cand(&mut self, phrase: &str) -> (bool, Vec<u32>) {
        (false, self.encode_cand(phrase))
    }
    fn encode(&self, text: &str) -> Vec<u32> {
        tokens(text)
    }
    fn encode_cand(&self, phrase: &str) -> Vec<u32> {
        let space = if self.pending_space { " " } else { "" };
        tokens(&format!("{space}{phrase}"))
    }
    fn reset_text(&mut self, text: &str) -> Result<(), String> {
        let body = text.strip_suffix(' ').filter(|body| !body.is_empty());
        self.pending_space = body.is_some();
        self.context = tokens(body.unwrap_or(text)).into_iter().fold(7, mix);
        self.last_lp = self.distribution(&[]);
        self.evaluated.clear();
        Ok(())
    }
    fn feed_text(&mut self, _text: &str) -> Result<(), String> {
        unimplemented!("the tests reset the context")
    }
    fn clear_prefix_cache(&mut self) {
        self.evaluated.clear();
    }
    fn trim(&mut self, _level: TrimLevel) {}
    fn first_token(&mut self, _phrases: &[&str]) -> Result<(Vec<f64>, Vec<usize>), String> {
        unimplemented!("only the ranking asks")
    }
    fn partial_score(&mut self, _phrase: &str, _commit_weight: f64) -> Option<(f64, bool)> {
        unimplemented!("only the ranking asks")
    }
    fn score_tree(&mut self, phrases: &[&str], commit_weight: f64) -> Result<Vec<f64>, String> {
        assert_eq!(commit_weight, 0.0);
        let prefixes: Vec<Vec<u32>> = phrases
            .iter()
            .map(|phrase| self.encode_cand(phrase))
            .filter(|tokens| tokens.len() > 1)
            .map(|tokens| tokens[..tokens.len() - 1].to_vec())
            .collect();
        self.eval_prefixes(&prefixes, EvalBase::Current)?;
        self.score_cached(phrases)
    }
    fn score_cached(&mut self, phrases: &[&str]) -> Result<Vec<f64>, String> {
        self.work()?;
        phrases.iter().map(|phrase| self.score(phrase)).collect()
    }
    fn eval_prefixes(&mut self, prefixes: &[Vec<u32>], _base: EvalBase) -> Result<usize, String> {
        self.work()?;
        let before = self.evaluated.len();
        for prefix in prefixes {
            self.evaluated
                .extend((1..=prefix.len()).map(|end| prefix[..end].to_vec()));
        }
        let new = self.evaluated.len() - before;
        self.passes += usize::from(new > 0);
        Ok(new)
    }
    fn precompute_tokens(&mut self, _tokens: &[u32]) -> Result<usize, String> {
        Ok(0)
    }
    fn pending_space(&self) -> bool {
        self.pending_space
    }
    fn space_logz(&self) -> f64 {
        if self.pending_space {
            f64::from(self.last_lp[tokens(" ")[0] as usize])
        } else {
            0.0
        }
    }
    fn last_lp(&self) -> Option<&[f32]> {
        Some(&self.last_lp)
    }
    fn prev_last_lp(&self) -> Option<&[f32]> {
        None
    }
    fn prefix_lp_at(&self, prefix: &[u32], token_id: u32, _base: EvalBase) -> Option<f32> {
        let is_evaluated = self.evaluated.contains(prefix);
        is_evaluated.then(|| self.logp(prefix, token_id))
    }
    fn has_prefix(&self, prefix: &[u32], _base: EvalBase) -> bool {
        self.evaluated.contains(prefix)
    }
}
