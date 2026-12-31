//! The homophone polish: whole sentences whose beam dropped the right character,
//! one place at a time (`Ranking._homophone_polish`).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use zhiyin_lm::backend::EvalBase;

use super::{compare, is_basic_cjk, sorted_by_key, value_of, Lm, Ranking};
use crate::char_ngram::CharNgramTable;
use crate::cp950::is_traditional;
use crate::lexicon::Lexicon;
use crate::lm_scores::ContextLm;
use crate::personal::toneless;
use crate::v03_ranker::python_sum;
use crate::zhuyin::has_tone;

/// The places whose character the LM or the n-gram find surprising that are tried.
const PLACES: usize = 3;
/// Homophones tried at the worst place, and at the others.
const AT_WORST_PLACE: usize = 3;
const AT_OTHER_PLACES: usize = 2;
/// The commonest homophones of a character that are compared.
const HOMOPHONES: usize = 64;
/// Texts tried at most, and of them those with a pair of characters in the context.
const TEXTS: usize = 8;
const TEXTS_FROM_CONTEXT: usize = 4;

/// The Traditional characters in use of each syllable, the commonest first.
type CharsBySyllable = HashMap<String, Vec<char>>;

/// The homophones the polish picks from, by syllables with their tones and
/// without. Like the tables Python caches on the lexicon, they are not renewed
/// when the packs change.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PolishCharTables {
    toned: CharsBySyllable,
    toneless: CharsBySyllable,
}

impl PolishCharTables {
    /// The characters read as `syllable`, which has a tone mark if `toned`.
    pub fn chars(&self, syllable: &str, toned: bool) -> &[char] {
        let table = if toned { &self.toned } else { &self.toneless };
        table.get(syllable).map_or(&[], Vec::as_slice)
    }
}

/// Build both tables, off the keystroke path (at the start).
pub fn warmup_polish_tables(lexicon: &Lexicon) -> PolishCharTables {
    #[derive(Default)]
    struct Found(HashMap<String, Vec<(char, f64)>>);
    impl Found {
        fn add(&mut self, syllable: String, ch: char, count: f64) {
            let chars = self.0.entry(syllable).or_default();
            // A character's readings come one after the other.
            if chars.last().is_none_or(|&(last, _)| last != ch) {
                chars.push((ch, count));
            }
        }

        fn commonest_first(self) -> CharsBySyllable {
            let by_count = |mut chars: Vec<(char, f64)>| {
                chars.sort_by(|a, b| compare(b.1, a.1));
                chars.into_iter().map(|(ch, _)| ch).collect()
            };
            let syllables = self.0.into_iter();
            syllables.map(|(s, chars)| (s, by_count(chars))).collect()
        }
    }

    let (mut toned, mut plain) = (Found::default(), Found::default());
    for word in lexicon.words() {
        let mut chars = word.chars();
        let (Some(ch), None) = (chars.next(), chars.next()) else {
            continue;
        };
        if !is_traditional(word) {
            continue;
        }
        let count = lexicon.occ(word);
        for syllable in lexicon.readings_of(word).into_iter().flatten() {
            if lexicon.reading_in_use(word, syllable) {
                toned.add(syllable.to_string(), ch, count);
                plain.add(toneless(syllable), ch, count);
            }
        }
    }
    PolishCharTables {
        toned: toned.commonest_first(),
        toneless: plain.commonest_first(),
    }
}

/// The sentence to polish, and its characters' homophones.
struct Sentence<'t> {
    chars: Vec<char>,
    homophones: Vec<&'t [char]>,
}

impl Sentence<'_> {
    /// The sentence with `other` at `place`.
    fn with(&self, place: usize, other: char) -> String {
        let mut chars = self.chars.clone();
        chars[place] = other;
        chars.into_iter().collect()
    }

    fn before(&self, place: usize) -> String {
        self.chars[..place].iter().collect()
    }

    /// The characters at `place` other than its own.
    fn others(&self, place: usize) -> impl Iterator<Item = char> + '_ {
        let own = self.chars[place];
        self.homophones[place]
            .iter()
            .copied()
            .filter(move |&ch| ch != own)
    }
}

/// The new texts, in the order found, none of them a candidate.
struct NewTexts<'r> {
    texts: Vec<String>,
    seen: HashSet<&'r str>,
}

impl NewTexts<'_> {
    fn add(&mut self, text: String) -> bool {
        let is_new = !self.seen.contains(text.as_str()) && !self.texts.contains(&text);
        if is_new {
            self.texts.push(text);
        }
        is_new
    }
}

impl<'a> Ranking<'a> {
    /// `ranked` with the sentences that differ from its first in one homophone and
    /// that the LM, seeing the whole, finds likelier: a beam that reads from the
    /// left drops a character that only what follows calls for. One pass of the
    /// LM, and none for a fluent sentence or a short one.
    pub(super) fn homophone_polish(&mut self, ranked: Vec<String>) -> Vec<String> {
        let first = &ranked[0];
        let Some(sentence) = self.sentence_to_polish(first) else {
            return ranked;
        };
        let places = self.surprising_places(&sentence, first);
        let mut new = NewTexts {
            texts: Vec::new(),
            seen: ranked.iter().map(String::as_str).collect(),
        };
        self.add_texts_like_context(&sentence, &mut new);
        self.add_likeliest_texts(&sentence, &places, &mut new);
        let new = new.texts;
        if new.is_empty() || !self.score_new_texts(first, &new) {
            return ranked;
        }
        self.rank_with_new_texts(ranked, new)
    }

    /// `text` if it is a long enough one in Chinese, typed as is in whole
    /// syllables, and the LM can score many texts in a pass.
    fn sentence_to_polish(&self, text: &str) -> Option<Sentence<'a>> {
        let lm = self.lm.as_ref()?;
        let chars: Vec<char> = text.chars().collect();
        let is_sentence = chars.len() >= self.tuning.homophone_polish_min_chars
            && self.costs[text] == 0
            && !self.abbreviated
            && chars.iter().copied().all(is_basic_cjk);
        if !is_sentence || !lm.model.has_tree_kernel() {
            return None;
        }
        let toned = has_tone(self.symbols);
        let tables = self.polish_tables;
        let syllables = self.syllables_typed(&chars, toned)?;
        Some(Sentence {
            homophones: syllables.iter().map(|s| tables.chars(s, toned)).collect(),
            chars,
        })
    }

    /// The whole syllables the keys spell `chars` with, one per character.
    fn syllables_typed(&self, chars: &[char], toned: bool) -> Option<Vec<String>> {
        // The ways to spell the characters so far, each by where it ends in the
        // keys; of those that end at the same place, the first.
        let mut spelled: Vec<(usize, Vec<String>)> = vec![(0, Vec::new())];
        for ch in chars {
            let mut syllables: Vec<String> = Vec::new();
            for reading in self.lexicon.readings_of(ch.encode_utf8(&mut [0; 4])) {
                let syllable = *reading.first()?;
                let shown = if toned {
                    syllable.to_string()
                } else {
                    toneless(syllable)
                };
                if !syllables.contains(&shown) {
                    syllables.push(shown);
                }
            }
            let mut longer: Vec<(usize, Vec<String>)> = Vec::new();
            for (start, path) in &spelled {
                for syllable in &syllables {
                    let end = start + syllable.len();
                    if self.typed[*start..].starts_with(syllable.as_str())
                        && !longer.iter().any(|(known, _)| *known == end)
                    {
                        let mut path = path.clone();
                        path.push(syllable.clone());
                        longer.push((end, path));
                    }
                }
            }
            spelled = longer;
        }
        let whole = |(end, _): &(usize, Vec<String>)| *end == self.typed.len();
        spelled.into_iter().find(whole).map(|(_, path)| path)
    }

    fn ngram(&self) -> Option<Arc<CharNgramTable>> {
        let fusion = self.fusion.as_ref()?;
        Some(Arc::clone(&fusion.borrow().ngram))
    }

    /// The Chinese right before the cursor, as far as the n-gram sees.
    fn ngram_left(&self) -> String {
        let fusion = self.fusion.as_ref();
        fusion.map_or_else(String::new, |fusion| fusion.borrow().left().to_string())
    }

    /// The places whose characters the LM or the n-gram find surprising, the worst
    /// first. A wrong character often looks plausible after what precedes it and
    /// makes the next one surprising, so it is blamed for both.
    fn surprising_places(&mut self, sentence: &Sentence, text: &str) -> Vec<usize> {
        const LM_SURPRISE: f64 = -3.8;
        const LM_SURPRISE_AFTER: f64 = -4.2;
        const NGRAM_SURPRISE: f64 = -6.2;
        let Some(lm) = &mut self.lm else {
            return Vec::new();
        };
        let Some(by_lm) = char_logps(lm.model, sentence, text) else {
            return Vec::new();
        };
        let (ngram, left) = (self.ngram(), self.ngram_left());
        let by_ngram: Vec<f64> = (0..sentence.chars.len())
            .map(|place| {
                let history = left.clone() + &sentence.before(place);
                let ch = sentence.chars[place];
                ngram
                    .as_ref()
                    .map_or(0.0, |ngram| ngram.char_logp(&history, ch))
            })
            .collect();

        let mut blamed: Vec<(f64, usize)> = Vec::new();
        for place in 0..sentence.chars.len() {
            let lm_after = by_lm.get(place + 1).copied();
            let ngram_after = by_ngram.get(place + 1).copied();
            let is_surprising = by_lm[place] < LM_SURPRISE
                || lm_after.is_some_and(|logp| logp < LM_SURPRISE_AFTER)
                || (ngram.is_some() && by_ngram[place] < NGRAM_SURPRISE);
            if is_surprising {
                let lm_blame = by_lm[place] + lm_after.map_or(0.0, |logp| 1.25 * logp);
                let ngram_blame = by_ngram[place] + ngram_after.map_or(0.0, |logp| 1.5 * logp);
                blamed.push((lm_blame + 0.5 * ngram_blame, place));
            }
        }
        blamed.sort_by(|a, b| compare(a.0, b.0));
        blamed.truncate(PLACES);
        blamed.into_iter().map(|(_, place)| place).collect()
    }

    /// The last character of the context.
    fn char_before_cursor(&self) -> Option<char> {
        self.context.chars().next_back()
    }

    /// Texts with a homophone that forms, with a neighbor, a pair of characters the
    /// context has: a term or a name repeated (條碼前綴).
    fn add_texts_like_context(&self, sentence: &Sentence, new: &mut NewTexts) {
        let pairs = char_pairs(self.context);
        let mut added = 0;
        for place in 0..sentence.chars.len() {
            for other in sentence.others(place) {
                if added >= TEXTS_FROM_CONTEXT {
                    return;
                }
                let (before, after) = self.pairs_at(sentence, place, other, &pairs);
                if (before || after) && new.add(sentence.with(place, other)) {
                    added += 1;
                }
            }
        }
    }

    /// Whether the context has the pairs `other` would form at `place` with the
    /// character before it and with the one after it.
    fn pairs_at(
        &self,
        sentence: &Sentence,
        place: usize,
        other: char,
        pairs: &HashSet<(char, char)>,
    ) -> (bool, bool) {
        let before = match place.checked_sub(1) {
            Some(before) => Some(sentence.chars[before]),
            None => self.char_before_cursor(),
        };
        let after = sentence.chars.get(place + 1);
        (
            before.is_some_and(|before| pairs.contains(&(before, other))),
            after.is_some_and(|&after| pairs.contains(&(other, after))),
        )
    }

    /// Texts with the homophones that the LM and the n-gram find likeliest at the
    /// surprising `places`.
    fn add_likeliest_texts(&self, sentence: &Sentence, places: &[usize], new: &mut NewTexts) {
        const PAIR_IN_CONTEXT: f64 = 12.0;
        let Some(lm) = &self.lm else {
            return;
        };
        let model = &*lm.model;
        let pairs = char_pairs(self.context);
        let (ngram, left) = (self.ngram(), self.ngram_left());
        for (rank, &place) in places.iter().enumerate() {
            let before = sentence.before(place);
            let prefix = model.encode_cand(&before);
            let next_logp = |other: char| -> Option<f64> {
                let other = other.to_string();
                let logp = if before.is_empty() {
                    let token = *model.encode_cand(&other).first()?;
                    *model.last_lp()?.get(token as usize)?
                } else {
                    let token = *model.encode(&other).first()?;
                    model.prefix_lp_at(&prefix, token, EvalBase::Current)?
                };
                Some(f64::from(logp))
            };
            let after = sentence.chars.get(place + 1).copied();
            let second_after = sentence.chars.get(place + 2).copied();
            let history = left.clone() + &before;
            let score = |other: char| {
                let mut score = 0.0;
                let (pair_before, pair_after) = self.pairs_at(sentence, place, other, &pairs);
                if pair_before {
                    score += PAIR_IN_CONTEXT;
                }
                if pair_after {
                    score += PAIR_IN_CONTEXT;
                }
                if let Some(logp) = next_logp(other) {
                    score += 0.6 * logp;
                }
                if let Some(ngram) = &ngram {
                    score += ngram.char_logp(&history, other);
                    if let Some(after) = after {
                        let history = format!("{history}{other}");
                        score += 2.2 * ngram.char_logp(&history, after);
                        if let Some(second) = second_after {
                            let history = format!("{other}{after}");
                            score += 1.5 * ngram.char_logp(&history, second);
                        }
                    }
                }
                score
            };
            let others = sentence.others(place).take(HOMOPHONES);
            let mut scored: Vec<(f64, char)> = others.map(|ch| (score(ch), ch)).collect();
            scored.sort_by(|a, b| compare(b.0, a.0));
            let limit = if rank == 0 {
                AT_WORST_PLACE
            } else {
                AT_OTHER_PLACES
            };
            for (_, other) in scored.into_iter().take(limit) {
                new.add(sentence.with(place, other));
                if new.texts.len() >= TEXTS {
                    return;
                }
            }
        }
    }

    /// Score the `new` texts, and adjust the scores as those of `first`, the
    /// candidate they were made from. Returns whether the LM did.
    fn score_new_texts(&mut self, first: &str, new: &[String]) -> bool {
        let Some(lm) = &mut self.lm else {
            return false;
        };
        let scores = lm.scores.of(lm.model, new, self.tuning);
        if !new.iter().all(|text| scores.contains_key(text)) {
            return false;
        }
        for (text, logp) in scores {
            self.costs.insert(text.clone(), 0);
            self.scored_set.insert(text.clone());
            lm.scores.exact.insert(text, logp);
        }

        if let Some(fusion) = &mut self.fusion {
            let fusion = fusion.get_mut();
            let weight = fusion.ngram_weight(self.tuning);
            let new_keys_logps = fusion.keys_logps(
                self.typing_lexicon,
                new,
                &self.costs,
                self.symbols,
                self.tuning,
            );
            self.keys_logps.extend(new_keys_logps);
            for text in new {
                let nats = weight * fusion.logp(text) + value_of(&self.keys_logps, text);
                self.adjust.insert(text.clone(), nats);
            }
            let first_nats = weight * fusion.logp(first) + value_of(&self.keys_logps, first);

            // What else adjusts `first` adjusts them all, so that they compare. (Its
            // bonus for added words is its own: a homophone may break the word.)
            let first_nats = first_nats + self.added_word_bonus(first);
            let mut shift = value_of(&self.adjust, first) - first_nats;
            if self.rewards_full_chars() {
                shift -= self.full_char_bonus(first);
            }
            let best = self.best_keys_logp();
            for text in new {
                let fit = (value_of(&self.keys_logps, text) - best).exp();
                self.fit.insert(text.clone(), fit);
                let nats = shift + self.added_word_bonus(text);
                self.add_nats(text, nats);
            }
        }
        if self.rewards_full_chars() {
            for text in new {
                self.add_nats(text, self.full_char_bonus(text));
            }
        }
        self.prefer_default_pronouns(new);
        true
    }

    /// The first of `ranked` and the `new` texts by their keys, then the rest. A
    /// new text comes before the first only if it is clearly better.
    fn rank_with_new_texts(&mut self, ranked: Vec<String>, new: Vec<String>) -> Vec<String> {
        /// Below the first by this much, a new text may be offered after it.
        const CLEARLY_BELOW: f64 = 0.05;
        /// Above this, a new text may still win by its commit score.
        const WITHIN_REACH: f64 = 1.5;
        const RERANKED: usize = 12;

        let first = &ranked[0];
        if self.tuning.commit_weight > 0.0 {
            let first_score = self.key(first, false).score;
            let within_reach = |text: &&String| {
                let score = self.key(text, false).score;
                score >= first_score - WITHIN_REACH
            };
            let contenders: Vec<String> = new.iter().filter(within_reach).cloned().collect();
            let uses_commit = |lm: &&mut Lm| !lm.scores.commit.is_empty();
            if let Some(lm) = self.lm.as_mut().filter(uses_commit) {
                if !contenders.is_empty() {
                    lm.commit_logps(&contenders);
                }
                self.set_commit_bonuses();
            }
        }
        let first_score = self.key(first, false).score;
        let is_clear = |text: &String| {
            let score = self.key(text, false).score;
            score - first_score >= self.tuning.homophone_polish_margin
                || score <= first_score - CLEARLY_BELOW
        };
        let new: Vec<String> = new.into_iter().filter(is_clear).collect();

        let mut head = ranked;
        // The tuning's, as in Python, not the engine's own (`RankConfig`).
        let reranked = self.tuning.exact_top.unwrap_or(0).max(RERANKED);
        let rest = head.split_off(reranked.min(head.len()));
        head.extend(new);
        let mut polished = sorted_by_key(head, |text| self.key(text, false));
        self.commit_bonus.clear();
        polished.extend(rest);
        polished
    }
}

/// The LM's log-probability of each character of `text`, which is `sentence`: of
/// its token, shared by the characters of a token of several. `None` if the LM
/// fails.
fn char_logps(model: &mut dyn ContextLm, sentence: &Sentence, text: &str) -> Option<Vec<f64>> {
    let tokens = model.encode_cand(text);
    let new_prefixes: Vec<Vec<u32>> = (1..tokens.len())
        .map(|len| tokens[..len].to_vec())
        .filter(|prefix| !model.has_prefix(prefix, EvalBase::Current))
        .collect();
    if !new_prefixes.is_empty() {
        model.eval_prefixes(&new_prefixes, EvalBase::Current).ok()?;
    }
    let mut token_logps = Vec::with_capacity(tokens.len());
    for (at, &token) in tokens.iter().enumerate() {
        token_logps.push(if at == 0 {
            f64::from(*model.last_lp()?.get(token as usize)?) - model.space_logz()
        } else {
            let logp = model.prefix_lp_at(&tokens[..at], token, EvalBase::Current);
            logp.map_or(0.0, f64::from)
        });
    }

    let chars = sentence.chars.len();
    let mut logps = vec![0.0; chars];
    if tokens.is_empty() {
        return Some(logps);
    }
    // How many tokens the text has up to each character.
    let token_ends: Vec<usize> = std::iter::once(0)
        .chain((1..=chars).map(|len| model.encode_cand(&sentence.before(len)).len()))
        .collect();
    let mut start = 0;
    while start < chars {
        let first_token = token_ends[start];
        let mut end = start + 1;
        while end < chars && token_ends[end] == first_token {
            end += 1;
        }
        let last_token = tokens.len().min(token_ends[end].max(first_token + 1));
        let covering = token_logps.get(first_token..last_token).unwrap_or(&[]);
        let logp = python_sum(covering.iter().copied()) / (end - start) as f64;
        logps[start..end].fill(logp);
        start = end;
    }
    Some(logps)
}

/// Every two characters next to each other in `text`.
fn char_pairs(text: &str) -> HashSet<(char, char)> {
    text.chars().zip(text.chars().skip(1)).collect()
}
