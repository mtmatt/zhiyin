//! The user's own words: added, blocked, and learned. Port of `answer` in
//! `zhiyin/engine/user_words.py`.

use std::cmp::Reverse;

use serde_json::{json, Map, Value};

use super::Engine;
use crate::personal::{
    guess_readings, is_printable_word, parse_reading, validate_custom_word, UserWordError,
};

/// The requests [`Engine::answer_user_words`] answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum UserWordOp {
    List,
    Add,
    Remove,
    Block,
    Unblock,
    Forget,
}

impl UserWordOp {
    pub(super) fn named(op: &str) -> Option<Self> {
        Some(match op {
            "list_user_words" => Self::List,
            "add_custom_word" => Self::Add,
            "remove_custom_word" => Self::Remove,
            "block_word" => Self::Block,
            "unblock_word" => Self::Unblock,
            "forget_word" => Self::Forget,
            _ => return None,
        })
    }
}

/// The text under `key`, trimmed; "" if there is none.
fn text<'r>(request: &'r Map<String, Value>, key: &str) -> &'r str {
    request
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
}

impl Engine {
    /// The user's words as they are after the request, or why it was refused.
    pub(super) fn answer_user_words(
        &mut self,
        op: UserWordOp,
        request: &Map<String, Value>,
    ) -> Value {
        let mut changed = false;
        if op != UserWordOp::List {
            let (word, reading) = (text(request, "word"), text(request, "reading"));
            changed = match self.change_user_words(op, word, reading) {
                Ok(changed) => changed,
                Err(UserWordError { reason, message }) => {
                    return json!({"ok": false, "error": message, "reason": reason});
                }
            };
        }
        let query = text(request, "query").to_lowercase();
        let is_asked = |word: &str| word.to_lowercase().contains(&query);
        let words = self.personal.words();

        let mut custom: Vec<_> = words.custom.iter().filter(|(w, _)| is_asked(w)).collect();
        custom.sort_by_key(|&(word, entry)| (Reverse(entry.at), word));
        let custom: Vec<Value> = custom
            .into_iter()
            .map(|(word, entry)| {
                let readings: Vec<String> = entry.readings.iter().map(|r| r.join(" ")).collect();
                json!({"word": word, "readings": readings})
            })
            .collect();
        let mut blocked: Vec<_> = words.blocked.iter().filter(|(w, _)| is_asked(w)).collect();
        blocked.sort_by_key(|&(word, &at)| (Reverse(at), word));
        let blocked: Vec<&String> = blocked.into_iter().map(|(word, _)| word).collect();

        let mut learned = self.personal.learned_words();
        learned.retain(|entry| is_asked(&entry.word));
        let learned_total = learned.len();
        if let Some(limit) = request.get("limit").and_then(Value::as_u64) {
            learned.truncate(usize::try_from(limit).unwrap_or(usize::MAX));
        }
        let learned: Vec<Value> = learned
            .into_iter()
            .map(|entry| json!({"word": entry.word, "count": entry.count, "picks": entry.picks}))
            .collect();
        json!({
            "ok": true,
            "changed": changed,
            "custom": custom,
            "blocked": blocked,
            "learned": learned,
            "learned_total": learned_total,
        })
    }

    /// Returns whether it changed anything.
    fn change_user_words(
        &mut self,
        op: UserWordOp,
        word: &str,
        reading: &str,
    ) -> Result<bool, UserWordError> {
        if !is_printable_word(word) {
            return Err(UserWordError::new("word", "bad word"));
        }
        let words = self.personal.words();
        let is_changed = match op {
            UserWordOp::List => false,
            UserWordOp::Add => {
                validate_custom_word(word)?;
                let added = words.custom.get(word).map(|entry| &entry.readings);
                let readings = if !reading.is_empty() {
                    vec![parse_reading(&self.lexicon, word, reading)?]
                } else if let Some(readings) = added {
                    readings.clone()
                } else {
                    guess_readings(&self.lexicon, word)?
                };
                let is_new = words.is_blocked(word) || added != Some(&readings);
                if is_new {
                    self.personal.add_custom(word, readings);
                }
                is_new
            }
            UserWordOp::Remove => {
                let was_added = words.custom.contains_key(word);
                if was_added {
                    self.personal.remove_custom(word);
                    // Now, so that the lexicon has it below only if it is not just the user's.
                    self.counts_changed();
                    if !self.lexicon.contains(word) {
                        // Or it would still be offered, as a phrase learned from its use.
                        self.personal.forget(word);
                    }
                }
                was_added
            }
            UserWordOp::Block => {
                let is_new = !words.is_blocked(word);
                if is_new {
                    self.personal.block(word);
                }
                is_new
            }
            UserWordOp::Unblock => {
                let was_blocked = words.is_blocked(word);
                if was_blocked {
                    self.personal.unblock(word);
                }
                was_blocked
            }
            UserWordOp::Forget => {
                let was_learned = self.personal.has_learned(word);
                if was_learned {
                    self.personal.forget(word);
                    self.session.recent.forget(word);
                }
                was_learned
            }
        };
        if is_changed {
            self.counts_changed();
        }
        Ok(is_changed)
    }
}
