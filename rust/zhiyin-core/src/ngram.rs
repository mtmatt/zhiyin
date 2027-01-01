//! Exact 1-to-1 port of `zhiyin/engine/ngram.py` (`NgramParts`, `NgramFusion`, `logsumexp`).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use crate::char_ngram::{
    CharNgramTable, PrefixLattice, PrefixLatticeConfig, SyllableLattice, SyllableLatticeConfig,
};
use crate::cp950::is_traditional;
use crate::lm_scores::LmScores;
use crate::mixed::{cjk_runs, is_mixed_cjk_latin};
use crate::tuning::{
    build_variant_canonical, variant_canonical, Tuning, STANDALONE_READINGS,
};
use crate::typing_model::{reading_prior_of, ReadingPrior, TypingLexicon, TypingModel};
use crate::zhuyin::{has_tone, is_cjk};

/// Minimal view over `Lexicon` needed to build `NgramParts`.
pub trait NgramLexicon: TypingLexicon {
    fn reading_in_use(&self, ch: char, syl: &str) -> bool;
}

/// What `NgramFusion` needs: the character n-gram, its `SyllableLattice` and
/// optional `PrefixLattice`, and the `reading_prior` without and with tones.
pub struct NgramParts {
    pub ngram: Arc<CharNgramTable>,
    pub lattice: SyllableLattice,
    pub prefix_lattice: Option<PrefixLattice>,
    pub prior: ReadingPrior,
    pub toned_prior: ReadingPrior,
}

/// Build `NgramParts` from an already-loaded `CharNgramTable` and lexicon.
pub fn build_parts(
    ngram: Arc<CharNgramTable>,
    lexicon: &dyn NgramLexicon,
    tuning: &Tuning,
) -> NgramParts {
    let readings = lexicon.single_char_readings();
    let mut chars: Vec<(char, &str)> = Vec::new();
    for (ch, syls) in &readings {
        let ch = *ch;
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        if !is_traditional(s) {
            continue;
        }
        for syl in syls {
            if lexicon.reading_in_use(ch, syl) {
                chars.push((ch, syl));
            }
        }
    }
    if tuning.lattice_standalone_readings {
        for &(ch_str, syls) in STANDALONE_READINGS {
            if let Some(ch) = ch_str.chars().next() {
                for &syl in syls {
                    chars.push((ch, syl));
                }
            }
        }
    }

    let lattice = SyllableLattice::new(
        Arc::clone(&ngram),
        chars.iter().copied(),
        SyllableLatticeConfig {
            per_syllable: tuning.ngram_per_syllable,
            per_first: tuning.but_last_per_first,
            beam: tuning.ngram_beam,
        },
    );

    let prefix_lattice = if tuning.prefix_lattice {
        Some(PrefixLattice::new(
            Arc::clone(&ngram),
            chars.iter().copied(),
            PrefixLatticeConfig {
                per_whole: tuning.prefix_per_whole,
                per_first: tuning.prefix_per_first,
                beam: tuning.prefix_beam,
                log_first: (1.0 - tuning.char_whole - tuning.char_part).ln(),
                log_whole: tuning.char_whole.ln(),
            },
        ))
    } else {
        None
    };

    let prior = reading_prior_of(lexicon, &readings, false, tuning);
    let toned_prior = reading_prior_of(lexicon, &readings, true, tuning);

    NgramParts {
        ngram,
        lattice,
        prefix_lattice,
        prior,
        toned_prior,
    }
}

/// Load `NgramParts` from a `ZYNG0001` mmap file on disk.
pub fn load_parts(
    zyng_path: &Path,
    lexicon: &dyn NgramLexicon,
    tuning: &Tuning,
) -> Result<NgramParts, String> {
    let table = CharNgramTable::from_mmap_file(zyng_path)
        .map_err(|e| format!("load ngram {}: {e}", zyng_path.display()))?;
    Ok(build_parts(Arc::new(table), lexicon, tuning))
}

/// `log Σ exp(x)` over `xs`, without overflow; -∞ of none.
pub fn logsumexp(xs: &[f64]) -> f64 {
    let m = xs
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, |a, b| if b > a { b } else { a });
    if !m.is_finite() {
        return m; // ∞ - ∞ below would be NaN
    }
    let sum: f64 = xs.iter().map(|&x| (x - m).exp()).sum();
    m + sum.ln()
}

/// Exact port of `zhiyin/engine/ngram.py::NgramFusion`.
pub struct NgramFusion {
    pub ngram: Arc<CharNgramTable>,
    pub lattice: SyllableLattice,
    pub prefix_lattice: Option<PrefixLattice>,
    pub typing: TypingModel,
    left: String,
    has_context: bool,
    logps: HashMap<String, f64>,
    right_logps: HashMap<(String, String), f64>,
    score_memo_limit: usize,
    variant_table: HashMap<char, char>,
}

impl NgramFusion {
    const DESKTOP_SCORE_MEMO_LIMIT: usize = 2_048;
    const LOW_MEMORY_SCORE_MEMO_LIMIT: usize = 256;

    pub fn new(parts: NgramParts, lexicon: &dyn TypingLexicon) -> Self {
        let typing = TypingModel::new(lexicon, parts.prior, parts.toned_prior);
        Self {
            ngram: parts.ngram,
            lattice: parts.lattice,
            prefix_lattice: parts.prefix_lattice,
            typing,
            left: String::new(),
            has_context: false,
            logps: HashMap::new(),
            right_logps: HashMap::new(),
            score_memo_limit: Self::DESKTOP_SCORE_MEMO_LIMIT,
            variant_table: build_variant_canonical(),
        }
    }

    /// Remember less for the typed keys, if `low_memory`.
    pub fn with_low_memory(mut self, low_memory: bool) -> Self {
        self.score_memo_limit = if low_memory {
            Self::LOW_MEMORY_SCORE_MEMO_LIMIT
        } else {
            Self::DESKTOP_SCORE_MEMO_LIMIT
        };
        self.typing = self.typing.with_low_memory(low_memory);
        self.lattice = self.lattice.with_low_memory(low_memory);
        self.prefix_lattice = self
            .prefix_lattice
            .map(|lattice| lattice.with_low_memory(low_memory));
        self
    }

    #[inline]
    pub fn left(&self) -> &str {
        &self.left
    }

    #[inline]
    pub fn has_context(&self) -> bool {
        self.has_context
    }

    /// Forget the scores. `aggressive`: also what is remembered for typed keys, and
    /// give back the memory of it all and of the table's file.
    pub fn trim(&mut self, aggressive: bool) {
        if aggressive {
            self.logps = HashMap::new();
            self.right_logps = HashMap::new();
            self.lattice.trim();
            if let Some(lattice) = self.prefix_lattice.as_mut() {
                lattice.trim();
            }
            self.typing.trim();
            self.ngram.trim();
        } else {
            self.logps.clear();
            self.right_logps.clear();
        }
    }

    /// Condition the n-gram on the end of `context`, forgetting its scores
    /// and the lattices' beams after the old one.
    pub fn set_context(&mut self, context: &str) {
        let history = 2usize; // CharNgramTable is order 3 (history = order - 1)
        let chars: Vec<char> = context.chars().collect();
        let start = chars.len().saturating_sub(history);
        let mut rev_left: Vec<char> = Vec::with_capacity(history);
        for &ch in chars[start..].iter().rev() {
            if !is_cjk(ch) {
                break;
            }
            rev_left.push(ch);
        }
        rev_left.reverse();
        self.left = rev_left.into_iter().collect();
        self.has_context = !context.trim().is_empty();
        self.logps.clear();
        self.right_logps.clear();
        self.lattice.set_left(&self.left);
        if let Some(pl) = self.prefix_lattice.as_mut() {
            pl.set_left(&self.left);
        }
    }

    /// First `RIGHT_NGRAM_CHARS` characters of `after`, or `""` when disabled.
    pub fn right_text(after: &str, tuning: &Tuning) -> String {
        if tuning.right_ngram_weight == 0.0 || tuning.right_ngram_chars == 0 {
            return String::new();
        }
        after.chars().take(tuning.right_ngram_chars).collect()
    }

    /// Log-probability of `text` after `_left`.
    pub fn logp(&mut self, text: &str) -> f64 {
        if let Some(&v) = self.logps.get(text) {
            return v;
        }
        let v = self.ngram.logp(text, &self.left);
        if self.logps.len() >= self.score_memo_limit {
            self.logps.clear();
        }
        self.logps.insert(text.to_string(), v);
        v
    }

    /// Log-probability of `right` right after `_left + word`.
    pub fn right_logp(&mut self, word: &str, right: &str) -> f64 {
        let key = (word.to_string(), right.to_string());
        if let Some(&v) = self.right_logps.get(&key) {
            return v;
        }
        let mut left_word = String::with_capacity(self.left.len() + word.len());
        left_word.push_str(&self.left);
        left_word.push_str(word);
        let v = self.ngram.logp(right, &left_word);
        if self.right_logps.len() >= self.score_memo_limit {
            self.right_logps.clear();
        }
        self.right_logps.insert(key, v);
        v
    }

    /// Log-probability of a variant spelling in its place.
    pub fn spelling_logp(&mut self, word: &str, right: &str) -> f64 {
        let lp = self.logp(word);
        if right.is_empty() {
            lp
        } else {
            lp + self.right_logp(word, right)
        }
    }

    /// `{word: log P(the keys typed | word)}` for Chinese candidates at cost 0.
    pub fn keys_logps(
        &mut self,
        lexicon: &dyn TypingLexicon,
        words: &[String],
        costs: &HashMap<String, i32>,
        symbols: &[char],
        tuning: &Tuning,
    ) -> HashMap<String, f64> {
        let toned = has_tone(symbols);
        let typed: String = symbols.iter().collect();
        let mut out = HashMap::new();
        for w in words {
            if costs.get(w).copied() != Some(0) {
                continue;
            }
            let Some(first_ch) = w.chars().next() else {
                continue;
            };
            if !is_cjk(first_ch) || is_mixed_cjk_latin(w) {
                continue;
            }
            let lp = if toned {
                self.typing.prior_logp(lexicon, w, &typed, tuning)
            } else {
                self.typing.logp(lexicon, w, &typed, tuning)
            };
            out.insert(w.clone(), lp);
        }
        out
    }

    #[inline]
    pub fn ngram_weight(&self, tuning: &Tuning) -> f64 {
        if self.has_context {
            tuning.ngram_weight
        } else {
            tuning.ngram_weight_no_ctx
        }
    }

    /// Exact port of `NgramFusion.adjustments(words, keys_logps, right, scores)`.
    pub fn adjustments(
        &mut self,
        words: &[String],
        keys_logps: &HashMap<String, f64>,
        right: &str,
        scores: &LmScores,
        tuning: &Tuning,
    ) -> HashMap<String, f64> {
        let mut adjust: Vec<(String, f64)> = Vec::new();
        let mut adjust_map: HashMap<String, f64> = HashMap::new();
        let ng_w = self.ngram_weight(tuning);

        for w in words {
            if adjust_map.contains_key(w) {
                continue;
            }
            if is_mixed_cjk_latin(w) {
                let runs = cjk_runs(w);
                let first_cjk = w.chars().next().map(is_cjk).unwrap_or(false);
                let mut ng_sum = 0.0;
                for (ri, run) in runs.iter().enumerate() {
                    if ri == 0 && first_cjk {
                        ng_sum += self.logp(run);
                    } else {
                        ng_sum += self.ngram.logp(run, "");
                    }
                }
                let mut nats = ng_w * ng_sum;
                if !right.is_empty() && w.chars().last().map(is_cjk).unwrap_or(false) {
                    if let Some(&last_run) = runs.last() {
                        nats += tuning.right_ngram_weight * self.right_logp(last_run, right);
                    }
                }
                adjust.push((w.clone(), nats));
                adjust_map.insert(w.clone(), nats);
                continue;
            }
            if !w.chars().next().map(is_cjk).unwrap_or(false) {
                continue;
            }
            let mut nats = ng_w * self.logp(w);
            if !right.is_empty() {
                nats += tuning.right_ngram_weight * self.right_logp(w, right);
            }
            nats += keys_logps.get(w).copied().unwrap_or(0.0);
            adjust.push((w.clone(), nats));
            adjust_map.insert(w.clone(), nats);
        }

        if adjust.is_empty() {
            return adjust_map;
        }

        let mut known_lps: Vec<f64> = Vec::new();
        let mut known_adj: Vec<f64> = Vec::new();
        for (w, nats) in &adjust {
            if let Some(&lp) = scores.exact.get(w) {
                known_lps.push(lp);
                known_adj.push(lp + nats);
            }
        }
        if known_lps.is_empty() {
            for (w, nats) in &adjust {
                if let Some(&lp) = scores.bounds.get(w) {
                    known_lps.push(lp);
                    known_adj.push(lp + nats);
                }
            }
        }
        if known_lps.is_empty() {
            return adjust_map;
        }
        let shift = logsumexp(&known_lps) - logsumexp(&known_adj);
        if !shift.is_finite() {
            return adjust_map; // all known are impossible: there is no scale to keep
        }
        for (_, v) in adjust_map.iter_mut() {
            *v += shift;
        }
        adjust_map
    }

    /// `{word: (variant spellings among words, best spelling_logp)}` for words with variants.
    pub fn variant_groups(
        &mut self,
        words: &[String],
        right: &str,
    ) -> HashMap<String, (Vec<String>, f64)> {
        let mut by_canonical: HashMap<String, Vec<String>> = HashMap::new();
        for w in words {
            let canon = variant_canonical(w, &self.variant_table);
            by_canonical.entry(canon).or_default().push(w.clone());
        }
        let mut groups = HashMap::new();
        for spellings in by_canonical.into_values() {
            if spellings.len() > 1 {
                let mut best = f64::NEG_INFINITY;
                for w in &spellings {
                    let sp = self.spelling_logp(w, right);
                    if sp > best {
                        best = sp;
                    }
                }
                for w in &spellings {
                    groups.insert(w.clone(), (spellings.clone(), best));
                }
            }
        }
        groups
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::char_ngram::CharNgramParts;

    struct DummyLex;
    impl TypingLexicon for DummyLex {
        fn readings_version(&self) -> u64 {
            1
        }
        fn readings_of_word(&self, _word: &str) -> &[Vec<String>] {
            &[]
        }
        fn single_char_readings(&self) -> Vec<(char, Vec<String>)> {
            vec![
                ('裡', vec!["ㄌㄧˇ".to_string()]),
                ('里', vec!["ㄌㄧˇ".to_string()]),
                ('面', vec!["ㄇㄧㄢˋ".to_string()]),
            ]
        }
        fn reading_use_for(&self, _ch: char, _syl: &str) -> f64 {
            10.0
        }
        fn reading_use_total(&self, _ch: char) -> f64 {
            10.0
        }
        fn cut(&self, text: &str) -> Vec<String> {
            text.chars().map(|c| c.to_string()).collect()
        }
    }
    impl NgramLexicon for DummyLex {
        fn reading_in_use(&self, _ch: char, _syl: &str) -> bool {
            true
        }
    }

    #[test]
    fn test_logsumexp_and_variant_groups_and_context() {
        let lse = logsumexp(&[-1000.0, -1000.0]);
        assert!((lse - (-1000.0 + 2.0f64.ln())).abs() < 1e-12);
        let (inf, never) = (f64::INFINITY, f64::NEG_INFINITY);
        assert_eq!(logsumexp(&[]), never);
        assert_eq!(logsumexp(&[never, never]), never);
        assert_eq!(logsumexp(&[never, -2.0]), -2.0);
        assert_eq!(logsumexp(&[inf, -2.0]), inf);

        let chars = ['裡' as u32, '里' as u32, '面' as u32];
        let mut sorted: Vec<(u32, u32)> = vec![
            (chars[0], 500),
            (chars[1], 100),
            (chars[2], 300),
        ];
        sorted.sort_by_key(|x| x.0);
        let c_arr: Vec<u32> = sorted.iter().map(|x| x.0).collect();
        let cnt_arr: Vec<u32> = sorted.iter().map(|x| x.1).collect();
        let table = Arc::new(
            CharNgramTable::from_parts(&CharNgramParts {
                chars: &c_arr,
                char_counts: &cnt_arr,
                histories: &[],
                starts: &[0],
                nexts: &[],
                next_counts: &[],
                backoff: 0.4,
                unseen_count: 0.5,
            })
            .unwrap(),
        );
        let lex = DummyLex;
        let tuning = Tuning::default();
        let parts = build_parts(table, &lex, &tuning);
        let mut fusion = NgramFusion::new(parts, &lex);

        fusion.set_context("abc，裡面");
        assert_eq!(fusion.left(), "裡面");
        assert!(fusion.has_context());
        assert_eq!(fusion.ngram_weight(&tuning), tuning.ngram_weight);

        fusion.set_context("   ");
        assert_eq!(fusion.left(), "");
        assert!(!fusion.has_context());
        assert_eq!(fusion.ngram_weight(&tuning), tuning.ngram_weight_no_ctx);

        let words = vec!["裡面".to_string(), "里面".to_string(), "面".to_string()];
        let vgroups = fusion.variant_groups(&words, "");
        assert!(vgroups.contains_key("裡面"));
        assert!(vgroups.contains_key("里面"));
        assert!(!vgroups.contains_key("面"));
        assert_eq!(vgroups["裡面"].0.len(), 2);
    }
}
