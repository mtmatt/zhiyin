//! The requests of `ime/server.py`, and their answers: see its documentation.
//! Two more, `debug_learn` and `debug_set_prev`, are for `evals/rust_engine.py`.

use std::collections::HashSet;

use serde_json::{json, Map, Value};

use super::user_words::UserWordOp;
use super::{last_chars, Engine};
use crate::packs::{find_packs, PackError};
use crate::personal::is_printable_word;

/// Every character of the most crowded syllable must be reachable.
const MAX_CANDIDATES: usize = 400;
/// Commits after which the counts are saved.
const SAVE_EVERY: usize = 20;
/// Characters before the cursor that the log has of a commit.
const LOG_CONTEXT_CHARS: usize = 50;
/// The punctuation menu offers it, though Python calls it not printable.
const FULL_WIDTH_SPACE: &str = "\u{3000}";

type Request = Map<String, Value>;

fn done() -> Value {
    json!({"ok": true})
}

fn refused(error: impl Into<String>) -> Value {
    json!({"ok": false, "error": error.into()})
}

/// Whether the text can be learned or committed: without control characters.
pub fn is_valid_word(word: &str) -> bool {
    is_printable_word(word)
}

pub fn is_valid_text(text: &str) -> bool {
    text == FULL_WIDTH_SPACE || is_valid_word(text)
}

fn text<'r>(request: &'r Request, key: &str) -> Option<&'r str> {
    request.get(key).and_then(Value::as_str)
}

impl Engine {
    /// The answer to one request, as JSON.
    pub fn answer(&mut self, request: &str) -> Value {
        match serde_json::from_str(request) {
            Ok(Value::Object(request)) => self.answer_request(&request),
            Ok(_) => refused("a request is a JSON object"),
            // Where, not what: the error may not quote the request.
            Err(error) => refused(format!(
                "a request is a JSON object: line {}, column {}",
                error.line(),
                error.column()
            )),
        }
    }

    fn answer_request(&mut self, request: &Request) -> Value {
        let op = text(request, "op").unwrap_or("");
        if let Some(op) = UserWordOp::named(op) {
            let answer = self.answer_user_words(op, request);
            if answer["changed"] == true {
                self.save_now();
            }
            return answer;
        }
        match op {
            "ping" | "shutdown" => done(),
            "save" => match self.save() {
                Ok(()) => done(),
                Err(error) => refused(error.to_string()),
            },
            "list_packs" | "set_packs" | "reload_packs" => {
                let answer = self.answer_packs(op, request);
                answer.unwrap_or_else(|error| refused(error.0))
            }
            "abandon" => {
                self.log_abandoned(request);
                done()
            }
            "boost" => {
                if let Some(text) = text(request, "text").filter(|text| !text.is_empty()) {
                    self.boost_text(text, self.tuning.boost_ttl);
                }
                done()
            }
            "screen" => {
                if let Some(text) = text(request, "text") {
                    self.set_screen_text(text);
                }
                done()
            }
            "undo" => {
                self.take_context(request);
                json!({"ok": true, "text": self.undo()})
            }
            "rank" => {
                self.take_context(request);
                self.answer_rank(request)
            }
            "commit" => {
                self.take_context(request);
                self.answer_commit(request)
            }
            "commit_text" => {
                self.take_context(request);
                match text(request, "text").filter(|text| is_valid_text(text)) {
                    Some(text) => self.commit_text(text),
                    None => return refused("bad text"),
                }
                done()
            }
            "commit_english" => {
                self.take_context(request);
                match text(request, "word").filter(|word| is_valid_word(word)) {
                    Some(word) => self.commit_english(word),
                    None => return refused("bad word"),
                }
                done()
            }
            "debug_learn" => {
                let Some(word) = text(request, "word").filter(|word| is_valid_word(word)) else {
                    return refused("bad word");
                };
                self.personal.learn(word, text(request, "prev"));
                self.counts_changed();
                done()
            }
            "debug_set_prev" => {
                self.session.prev = text(request, "prev").map(str::to_string);
                done()
            }
            _ => refused(format!("unknown op '{op}'")),
        }
    }

    /// The text around the cursor, if the request tells.
    fn take_context(&mut self, request: &Request) {
        let Some(before) = text(request, "context") else {
            return; // the app would not say: ours stays
        };
        let cut = request.get("cut").and_then(Value::as_bool);
        let deleted = request.get("deleted").and_then(Value::as_i64);
        // As the text sent last, it is no news, whatever was deleted before it.
        let deleted = deleted.filter(|_| self.last_sent.as_deref() != Some(before));
        self.observe_context(before, cut);
        self.set_context(before, text(request, "after"), deleted);
    }

    fn answer_rank(&mut self, request: &Request) -> Value {
        let symbols = match request.get("symbols") {
            None => String::new(),
            Some(Value::String(symbols)) => symbols.clone(),
            Some(_) => return refused("symbols is a text"),
        };
        let symbols: Vec<char> = symbols.chars().collect();
        let raw_keys = text(request, "raw_keys").filter(|keys| !keys.is_empty());
        if symbols.is_empty() && raw_keys.is_none() {
            return json!({"ok": true, "candidates": [], "total": 0, "ms": 0.0});
        }
        let ranked = self.rank(&symbols, raw_keys);
        let shown = ranked.words.len().min(MAX_CANDIDATES);
        json!({
            "ok": true,
            "candidates": ranked.words[..shown],
            "total": ranked.words.len(),
            "ms": (10.0 * ranked.timing.total_ms).round() / 10.0,
        })
    }

    fn answer_commit(&mut self, request: &Request) -> Value {
        let Some(word) = text(request, "word").filter(|word| is_valid_word(word)) else {
            return refused("bad word");
        };
        let log = request.get("log").and_then(Value::as_object);
        // What it was ranked after; of the text after it, only how much there was.
        let mut entry = Map::new();
        if let Some(log) = log.filter(|_| self.log.is_some()) {
            entry.insert("word".to_string(), word.into());
            entry.extend(log.clone());
            self.add_place(&mut entry);
            let after_chars = self.session.after.chars().count();
            entry.insert("after_chars".to_string(), after_chars.into());
        }
        // A word chosen below the first is remembered for its Zhuyin.
        let rank = log.and_then(|log| log.get("rank")?.as_i64());
        let symbols = log
            .filter(|_| rank.is_some_and(|rank| rank > 1))
            .and_then(|log| text(log, "symbols"));
        self.commit(word, symbols);
        if !entry.is_empty() {
            self.write_log(Value::Object(entry));
        }
        if self.unsaved_commits >= SAVE_EVERY {
            self.save_now();
        }
        done()
    }

    fn log_abandoned(&mut self, request: &Request) {
        let log = request.get("log").and_then(Value::as_object);
        if let Some(log) = log.filter(|_| self.log.is_some()) {
            let mut entry = Map::from_iter([("event".to_string(), "abandon".into())]);
            entry.extend(log.clone());
            self.add_place(&mut entry);
            self.write_log(Value::Object(entry));
        }
    }

    /// Add the text and the word before the cursor to a line of the log.
    fn add_place(&self, entry: &mut Map<String, Value>) {
        let context = last_chars(&self.session.context, LOG_CONTEXT_CHARS);
        entry.insert("context".to_string(), context.into());
        entry.insert("prev".to_string(), self.session.prev.clone().into());
    }

    /// Save, but only report an error: the request itself was done.
    fn save_now(&mut self) {
        if let Err(error) = self.save() {
            eprintln!("the counts were not saved: {error}");
        }
    }

    fn answer_packs(&mut self, op: &str, request: &Request) -> Result<Value, PackError> {
        match op {
            "set_packs" => {
                let ids = request.get("enabled").cloned().unwrap_or_default();
                let ids = serde_json::from_value(ids);
                self.set_packs(
                    ids.map_err(|_| PackError("enabled is a list of pack ids".into()))?,
                )?;
            }
            "reload_packs" => self.reload_packs()?,
            _ => {}
        }
        let enabled: HashSet<String> = self.packs.enabled()?.into_iter().collect();
        let packs: Vec<Value> = find_packs(&self.packs.paths)
            .into_iter()
            .map(|pack| {
                json!({
                    "enabled": enabled.contains(&pack.id),
                    "id": pack.id,
                    "name": pack.name,
                    "description": pack.description,
                    "version": pack.version,
                    "count": pack.count,
                    "builtin": pack.builtin,
                })
            })
            .collect();
        Ok(json!({"ok": true, "packs": packs}))
    }
}
