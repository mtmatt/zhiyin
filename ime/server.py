#!/usr/bin/env python3
"""Ranking daemon for the 知音 input method.

Serves engine.Engine over a Unix socket that only this user can reach
(~/Library/Application Support/Zhiyin/engine.sock, directory mode 0700).
One JSON object per line in each direction:

  {"op": "rank", "symbols": "ㄨㄇ", "context": "text before cursor" | null}
      -> {"ok": true, "candidates": [...], "total": N, "ms": 12.3}
  {"op": "commit", "word": "我們", "context": ... | null, "log": {...}}
      -> {"ok": true}            learns the word (and, if log.rank is over 1,
                                 that it was chosen for log.symbols); appends
                                 "log" to ime_log.jsonl (when the log is on),
                                 with the last LOG_CONTEXT_CHARS of the text it
                                 was ranked after and the previous word
  {"op": "commit_text", "text": "，", "context": ... | null}  -> {"ok": true}   context only
  {"op": "commit_english", "word": "Rust", "context": ...} -> {"ok": true}
      an English word typed outside the candidates; learned as a term
      once seen twice (also from English found in "context")
  {"op": "boost", "text": ...} -> {"ok": true}    text the user copied. No
      front end sends this now: it is kept for a boost the user asks for,
      as reading the clipboard unasked can contact another device
  {"op": "screen", "text": ...} -> {"ok": true}   text above the field a
      message is started in ("": none); both rank its words higher for a
      while, are kept in memory only and never logged
  {"op": "abandon", "log": {...}} -> {"ok": true}
      a word given up before commit: appends "log" to ime_log.jsonl (when
      the log is on) with "event": "abandon" and the context; nothing is
      learned
  A request's "context" may come with "cut" (the front end cut it at its
  window), "after" (the text after the cursor) and "deleted" (deleting keys
  sent to the app since the last commit). One that shows the last commits
  deleted (with "deleted" over 0, "after" not starting with them), new input
  starting within CORRECTION_SECONDS of the commit, takes them back
  (engine.Engine.set_context) and logs {"event": "taken_back", "words": [...]}.
  Every request with a context also hands the engine its "after", which
  the candidates are ranked to run into (engine.Engine.set_after); one with
  a null context leaves it as it was (our own commits go in before the
  cursor, and what follows it stays). A commit's log line records how many
  Chinese characters of it the ranking had, as "after_chars" (0: none),
  never the text.
  {"op": "list_packs"} -> {"ok": true, "packs": [{"id": "acg", "name": ...,
      "description": ..., "version": ..., "count": 210, "builtin": true,
      "enabled": false}, ...]}   the optional domain packs (engine/packs.py)
  {"op": "set_packs", "enabled": ["acg", ...]} -> as list_packs
      turns on exactly these, from the next ranking on, and saves the choice
      in the settings file; an unknown id changes nothing and is an error
  {"op": "reload_packs"} -> as list_packs    reads the choice and the packs
      from disk again (ime/settings.py packs changed them)
  {"op": "list_user_words", "query": "..." | absent, "limit": N | absent}
      -> {"ok": true, "changed": false,
          "custom": [{"word": "知音", "readings": ["ㄓˉ ㄧㄣˉ"]}, ...],
          "blocked": ["...", ...],
          "learned": [{"word": ..., "count": 12, "picks": 1}, ...], "learned_total": N}
      the words the user added, those never offered, and those learned from
      use, the most used first (engine/user_words.py): only the ones with
      "query" in them, and at most "limit" of the learned ones
  {"op": "add_custom_word", "word": "知音", "reading": "ㄓˉ ㄧㄣˉ" | absent}
  {"op": "remove_custom_word" | "block_word" | "unblock_word" | "forget_word",
   "word": ...} -> as list_user_words, by the same "query" and "limit"
      changes them from the next ranking on, and saves in the background.
      "changed" is false if it was so already; one refused changes nothing
      and is an error with a "reason" (engine.user_words.UserWordError)
  {"op": "ping"} -> {"ok": true}
  {"op": "save"} -> {"ok": true}

A null context means the app would not say what precedes the cursor; the
engine then keeps its own record of what was committed. The input method
starts this daemon itself when it cannot connect.

The typing log (ime_log.jsonl) is off unless turned on: "log" in the
settings file (engine.log_path; ime/settings.py log on|off) or --log here;
--no-log keeps it off whatever the settings say.

Usage: .venv/bin/python ime/server.py [--socket PATH] [--personal PATH] [--no-lm]
       [--log [PATH] | --no-log] [--redirect-output]
"""

import argparse
import json
import os
import secrets
import shutil
import signal
import socketserver
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "zhiyin"))
import engine as eg  # noqa: E402
import platforms  # noqa: E402

SOCKET = platforms.SOCKET
SERVER_LOG = os.path.join(eg.SUPPORT, "server.log")  # this daemon's own messages (--redirect-output)
# Every character of the most crowded syllable (ㄧˋ: 132, rare ones past
# the 130th) must be reachable once its Zhuyin is typed in full.
MAX_CANDIDATES = 400
SAVE_EVERY = 20
# Release MLX reusable Metal allocator buffers (~64 MiB) after this much idle time.
IDLE_CACHE_RELEASE_SECONDS = 180.0
# Characters before the cursor logged with each commit and abandoned word, so
# the typing report can rank them again as they were typed (ime/log_report.py
# --replay). Enough for the LM's view of the sentence, not whole messages.
LOG_CONTEXT_CHARS = 50


def log_month(path, tries=10):
    """The month ("2026-12") of the first of a log file's first lines that
    parses (read as bytes: a line cut short must not stop it), or None."""
    try:
        with open(path, "rb") as f:
            for _ in range(tries):
                line = f.readline()
                if not line:
                    return None
                try:
                    return time.strftime("%Y-%m", time.localtime(json.loads(line)["ts"] / 1000))
                except (ValueError, KeyError, TypeError, OverflowError):
                    continue
    except OSError:
        return None
    return None


def rotate_log(path, month):
    """If the log at `path` holds another month than `month`, move it to
    <name>-<its month>.jsonl beside it (appending, if that exists), so each
    file holds one month and the current one stays small."""
    held = log_month(path)
    if held is None or held == month:
        return
    stem, ext = os.path.splitext(path)
    archive = f"{stem}-{held}{ext}"
    if not os.path.exists(archive):
        os.replace(path, archive)
        return
    with open(path, "rb") as src, open(archive, "rb+") as dst:
        dst.seek(0, os.SEEK_END)
        if dst.tell():
            dst.seek(-1, os.SEEK_END)
            if dst.read(1) != b"\n":
                dst.write(b"\n")  # or its last line and our first would run together
        shutil.copyfileobj(src, dst)
    os.remove(path)


def valid_word(word):
    """A word that can be learned: text without control characters (a tab
    would break the counts file's bigram keys)."""
    return isinstance(word, str) and word != "" and all(c.isprintable() for c in word)


class Service:
    def __init__(self, engine, log_path, precompute=True, idle_cache_seconds=IDLE_CACHE_RELEASE_SECONDS):
        self.engine = engine
        self.log_path = log_path
        self.precompute_enabled = precompute
        self.idle_cache_seconds = idle_cache_seconds
        self.lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._save_lock = threading.Lock()
        self._log_lock = threading.Lock()  # one writer of ime_log.jsonl at a time
        self._packs_lock = threading.Lock()  # one change of the domain packs at a time
        self._log_month = None  # the month of the last line written (rotation checked for it)
        self.unsaved = 0
        self._last_ctx = None
        self._ctx_gen = 0
        self._pending = 0
        self._stopping = False
        self._last_activity = time.monotonic()
        self._cache_dirty = False

        # Background save worker (keeps disk / iCloud I/O off the keystroke path).
        self._save_event = threading.Event()
        self._pending_snapshot = None
        self._save_thread = threading.Thread(target=self._save_loop, daemon=True)
        self._save_thread.start()

        # Background idle precompute worker (pre-scores likely prefixes
        # between commits and keystrokes).
        self._precompute_event = threading.Event()
        self._precompute_task = None  # (ctx_gen, kind, payload)
        self._precompute_thread = None
        if self.precompute_enabled:
            self._precompute_thread = threading.Thread(
                target=self._precompute_loop, daemon=True
            )
            self._precompute_thread.start()

        # Background idle cache-release worker (frees Metal allocator buffers
        # after typing pauses without unloading weights or compiled kernels).
        self._idle_event = threading.Event()
        self._idle_thread = None
        if self.idle_cache_seconds and self.idle_cache_seconds > 0:
            self._idle_thread = threading.Thread(
                target=self._idle_cache_loop, daemon=True
            )
            self._idle_thread.start()

    def begin_request(self):
        with self._state_lock:
            self._pending += 1
            self._last_activity = time.monotonic()

    def end_request(self):
        with self._state_lock:
            self._pending = max(0, self._pending - 1)
            self._last_activity = time.monotonic()

    def mark_lm_activity(self):
        """Record LM activity so idle Metal buffers are released after a pause."""
        if self._idle_thread is None:
            return
        wake = False
        with self._state_lock:
            self._last_activity = time.monotonic()
            if not self._cache_dirty:
                self._cache_dirty = True
                wake = True
        if wake:
            self._idle_event.set()

    def _save_loop(self):
        while True:
            self._save_event.wait()
            self._save_event.clear()
            while True:
                with self._state_lock:
                    snapshot = self._pending_snapshot
                    self._pending_snapshot = None
                if snapshot is None:
                    break
                with self._save_lock:
                    try:
                        result = eg.PersonalModel.write_and_scan(snapshot, wait=False)
                    except Exception as exc:  # the save thread must outlive any one save
                        print(f"async save failed: {exc!r}", flush=True)
                        continue
                    with self.lock:
                        if self.engine.personal.apply_others(result):
                            self.engine.counts_changed()

    def flush_save(self):
        """Synchronously save counts after waiting for any background write."""
        with self._save_lock:
            with self._state_lock:
                self._pending_snapshot = None
            with self.lock:
                snapshot = self.engine.personal.snapshot_for_save()
                self.unsaved = 0
            result = eg.PersonalModel.write_and_scan(snapshot, wait=False)
            with self.lock:
                if self.engine.personal.apply_others(result):
                    self.engine.counts_changed()

    def stop_background(self):
        with self._state_lock:
            self._stopping = True
            self._precompute_task = None
        self._precompute_event.set()
        self._idle_event.set()

    def _idle_cache_loop(self):
        while True:
            with self._state_lock:
                if self._stopping:
                    return
                dirty = self._cache_dirty
                remaining = (
                    self.idle_cache_seconds - (time.monotonic() - self._last_activity)
                    if dirty
                    else None
                )
            if not dirty:
                self._idle_event.wait()
                self._idle_event.clear()
                continue
            if remaining > 0:
                self._idle_event.wait(timeout=remaining)
                self._idle_event.clear()
                continue
            with self._state_lock:
                if self._stopping:
                    return
                busy = self._pending > 0
            if busy or not self.lock.acquire(blocking=False):
                self._idle_event.wait(timeout=min(0.5, self.idle_cache_seconds))
                self._idle_event.clear()
                continue
            try:
                with self._state_lock:
                    if self._stopping:
                        return
                    activity_at = self._last_activity
                    if (
                        not self._cache_dirty
                        or self._pending > 0
                        or (time.monotonic() - activity_at) < self.idle_cache_seconds
                    ):
                        continue
                lm = getattr(self.engine, "lm", None)
                release = getattr(lm, "release_idle_cache", None) if lm is not None else None
                if release is not None:
                    release()
                with self._state_lock:
                    if self._last_activity == activity_at:
                        self._cache_dirty = False
            except Exception as exc:  # idle cleanup must never crash the daemon
                print(f"idle cache release failed: {exc!r}", flush=True)
                with self._state_lock:
                    self._cache_dirty = False
            finally:
                self.lock.release()

    def _precompute_loop(self):
        while True:
            self._precompute_event.wait()
            self._precompute_event.clear()
            with self._state_lock:
                if self._stopping:
                    return
                task = self._precompute_task
                self._precompute_task = None
                if task is None or self._pending > 0:
                    continue
                gen, kind, payload = task
                if gen != self._ctx_gen:
                    continue
            if not self.lock.acquire(blocking=False):
                continue
            try:
                with self._state_lock:
                    if self._stopping or self._pending > 0 or gen != self._ctx_gen:
                        continue
                if kind == "context":
                    self.engine.precompute_after_context()
                elif kind == "symbol":
                    self.engine.precompute_for_symbol(payload)
                elif kind == "candidates":
                    self.engine.precompute_for_candidates(payload)
                if getattr(self.engine, "lm", None) is not None:
                    self.mark_lm_activity()
            except Exception as exc:  # precompute must never crash the daemon
                print(f"precompute failed: {exc}", flush=True)
            finally:
                self.lock.release()

    def maybe_precompute(self, req, reply=None):
        """Schedule idle prefix precomputation right after replying."""
        if not self.precompute_enabled or self.engine.lm is None:
            return
        # Aggressive multi-stage idle precompute runs on the fast MLX GPU tree
        # kernel; CPU llama.cpp keeps only key-1 precomputation so background
        # passes never contend with the next keystroke.
        fast_gpu = getattr(self.engine.lm, "_tree_fn", None) is not None
        op = req.get("op")
        task = None
        if op in ("commit", "commit_text", "commit_english") and fast_gpu:
            task = ("context", None)
        elif op == "rank":
            symbols = req.get("symbols", "")
            if len(symbols) == 1:
                task = ("symbol", symbols)
            elif fast_gpu and 2 <= len(symbols) <= 6 and isinstance(reply, dict) and reply.get("candidates"):
                task = ("candidates", reply["candidates"][:8])
        if task is None:
            return
        with self._state_lock:
            if self._stopping or self._pending > 0:
                return
            self._precompute_task = (self._ctx_gen, task[0], task[1])
        self._precompute_event.set()

    def write_log(self, entry):
        """Appends one JSON line to ime_log.jsonl: nothing without a log,
        and an I/O error is only reported (logging must not stop learning).
        The first line of a new month moves the last month's lines aside
        (see rotate_log)."""
        if not self.log_path:
            return
        with self._log_lock:
            # The line's own time decides its month, so it lands in that file.
            month = time.strftime("%Y-%m", time.localtime(entry["ts"] / 1000))
            if self._log_month != month:
                self._log_month = month  # once, even if it fails: never retried line after line
                try:
                    rotate_log(self.log_path, month)
                except Exception as exc:  # a failed rotation must not stop logging
                    print(f"log rotation failed: {exc!r}", flush=True)
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except OSError as exc:
                print(f"log write failed: {exc}", flush=True)

    def handle_packs(self, req):
        """list_packs, set_packs and reload_packs."""
        if req["op"] != "list_packs":
            with self._packs_lock:
                if req["op"] == "set_packs":
                    ids = req.get("enabled")
                    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
                        return {"ok": False, "error": "enabled is a list of pack ids"}
                    try:
                        eg.enable_packs(ids)
                    except eg.PackError as exc:
                        return {"ok": False, "error": str(exc)}
                words = eg.load_packs(eg.enabled_packs())  # off the engine's lock: it reads files
                with self.lock:
                    self.engine.use_pack_words(words)
        enabled = set(eg.enabled_packs())
        return {"ok": True, "packs": [
            {
                "id": pack.id, "name": pack.name, "description": pack.description, "version": pack.version,
                "count": pack.count, "builtin": pack.builtin, "enabled": pack.id in enabled,
            }
            for pack in eg.find_packs().values()
        ]}

    def handle_user_words(self, req):
        """list_user_words and the changes to them (engine.USER_WORD_OPS)."""
        with self.lock:
            reply = eg.answer_user_words(self.engine, req)
            if reply.get("changed"):
                with self._state_lock:
                    self._ctx_gen += 1  # what was to be precomputed was for the words before
                self.save_soon()
        return reply

    def save_soon(self):
        """Have the background worker save the counts (call with the lock held)."""
        snapshot = self.engine.personal.snapshot_for_save()
        self.unsaved = 0
        with self._state_lock:
            self._pending_snapshot = snapshot
        self._save_event.set()

    def handle(self, req):
        if not isinstance(req, dict):
            return {"ok": False, "error": "a request is a JSON object"}
        op = req.get("op")
        if op == "save":
            self.flush_save()
            return {"ok": True}
        if op == "shutdown":  # the handler stops the server after replying
            return {"ok": True}
        if op in ("list_packs", "set_packs", "reload_packs"):
            return self.handle_packs(req)
        if op in eg.USER_WORD_OPS:
            return self.handle_user_words(req)
        if op == "abandon":
            if isinstance(req.get("log"), dict):
                with self.lock:
                    context = self.engine.context[-LOG_CONTEXT_CHARS:]
                    prev = self.engine.prev
                self.write_log({
                    "event": "abandon", **req["log"],
                    "ts": int(time.time() * 1000), "context": context, "prev": prev,
                })
            return {"ok": True}
        with self.lock:
            if op == "ping":
                return {"ok": True}
            if op == "boost":
                # Privacy invariant: never log clipboard text; memory-only TTL in engine.
                text = req.get("text")
                if isinstance(text, str) and text:
                    self.engine.boost_text(text)
                return {"ok": True}
            if op == "screen":
                # As above: never logged, memory only (engine/on_screen.py).
                text = req.get("text")
                if isinstance(text, str):
                    self.engine.set_screen_text(text)
                return {"ok": True}
            ctx = req.get("context")
            after = req.get("after") if isinstance(req.get("after"), str) else None
            if ctx is not None:
                # On every request: the cursor may have moved to where the
                # same text precedes it.
                self.engine.set_after(after)
            if ctx is not None and ctx != self._last_ctx:
                prev_ctx = self.engine.context
                cut = req.get("cut") if isinstance(req.get("cut"), bool) else None
                self.engine.observe_context(ctx, cut=cut)
                deleted = req.get("deleted") if isinstance(req.get("deleted"), int) else None
                taken_back = self.engine.set_context(ctx, after=after, deleted=deleted)
                self._last_ctx = ctx
                if taken_back:  # deleted in the app right before new input
                    self.write_log({"ts": int(time.time() * 1000), "event": "taken_back", "words": taken_back})
                if self.engine.context != prev_ctx:
                    with self._state_lock:
                        self._ctx_gen += 1
            if op == "rank":
                symbols = list(req.get("symbols", ""))
                raw_keys = req.get("raw_keys")
                if not isinstance(raw_keys, str):
                    raw_keys = None
                ranked, timing = (
                    self.engine.rank(symbols, raw_keys=raw_keys)
                    if (symbols or raw_keys)
                    else ([], {"total": 0.0})
                )
                if getattr(self.engine, "lm", None) is not None:
                    self.mark_lm_activity()
                return {
                    "ok": True,
                    "candidates": ranked[:MAX_CANDIDATES],
                    "total": len(ranked),
                    "ms": round(timing["total"], 1),
                }
            if op == "commit":
                if not valid_word(req.get("word")):
                    return {"ok": False, "error": "bad word"}
                # What it was ranked after: the text, and the word for the bigram.
                context, prev = self.engine.context[-LOG_CONTEXT_CHARS:], self.engine.prev
                after_chars = len(self.engine.after)  # how much it ran into; the text stays out of the log
                # A word chosen below the first is remembered for its Zhuyin.
                log = req.get("log") if isinstance(req.get("log"), dict) else {}
                symbols = log.get("symbols") if isinstance(log.get("symbols"), str) else None
                rank = log.get("rank")
                chosen_below = isinstance(rank, int) and rank > 1
                self.engine.commit(req["word"], symbols=symbols if chosen_below else None)
                if getattr(self.engine, "lm", None) is not None:
                    self.mark_lm_activity()
                self._last_ctx = None
                with self._state_lock:
                    self._ctx_gen += 1
                self.unsaved += 1
                if isinstance(req.get("log"), dict):
                    self.write_log({
                        "word": req["word"], **req["log"],
                        # Ours after the front end's fields: the line's month comes from ts.
                        "ts": int(time.time() * 1000), "context": context, "prev": prev,
                        "after_chars": after_chars,
                    })
                if self.unsaved >= SAVE_EVERY:
                    self.save_soon()
                return {"ok": True}
            if op == "commit_text":
                # The punctuation menu offers a full-width space, which is not printable in Python.
                text = req.get("text")
                if text != "\u3000" and not valid_word(text):
                    return {"ok": False, "error": "bad text"}
                self.engine.commit_text(text)
                if getattr(self.engine, "lm", None) is not None:
                    self.mark_lm_activity()
                self._last_ctx = None
                with self._state_lock:
                    self._ctx_gen += 1
                return {"ok": True}
            if op == "commit_english":
                if not valid_word(req.get("word")):
                    return {"ok": False, "error": "bad word"}
                self.engine.commit_english(req["word"])
                if getattr(self.engine, "lm", None) is not None:
                    self.mark_lm_activity()
                self._last_ctx = None
                with self._state_lock:
                    self._ctx_gen += 1
                return {"ok": True}
        return {"ok": False, "error": f"unknown op {op!r}"}


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        service = self.server.service
        if self.server.token and not self.authenticated():
            return
        for line in self.rfile:
            req = None
            service.begin_request()
            try:
                req = json.loads(line)
                reply = service.handle(req)
            except Exception as exc:  # one bad request must not kill the daemon
                reply = {"ok": False, "error": repr(exc)}
            finally:
                service.end_request()
            self.wfile.write((json.dumps(reply, ensure_ascii=False) + "\n").encode())
            self.wfile.flush()
            if isinstance(req, dict):
                service.maybe_precompute(req, reply)
                if req.get("op") == "shutdown":
                    self.server.stop()

    def authenticated(self):
        """A TCP connection's first line must carry the endpoint's token."""
        self.request.settimeout(2)
        try:
            req = json.loads(self.rfile.readline(4096))
            ok = (
                isinstance(req, dict) and req.get("op") == "auth"
                and secrets.compare_digest(str(req.get("token", "")).encode(), self.server.token.encode())
            )
        except (OSError, ValueError):
            ok = False
        self.request.settimeout(None)
        self.wfile.write((json.dumps({"ok": ok}) + "\n").encode())
        self.wfile.flush()
        return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--socket", default=SOCKET)
    ap.add_argument("--no-lm", action="store_true")
    ap.add_argument(
        "--log", nargs="?", const=eg.DEFAULT_LOG, metavar="PATH",
        help=f"record commits in the typing log (default: as configured, off unless turned on; "
             f"with no PATH, {eg.DEFAULT_LOG})",
    )
    ap.add_argument("--no-log", action="store_true", help="do not record commits, whatever the settings say")
    ap.add_argument(
        "--redirect-output", action="store_true",
        help=f"append this daemon's output to {SERVER_LOG} (for the app's login agent, "
             "whose launchd plist cannot name a path in the home folder)",
    )
    ap.add_argument("--bf16", action="store_true", help="keep LM weights in full precision (no 4-bit)")
    ap.add_argument("--exact", action="store_true", help="disable prefix budget (score all page-1 candidates)")
    ap.add_argument("--no-precompute", action="store_true", help="disable idle key-1 prefix precomputation")
    ap.add_argument(
        "--personal", help="personal counts JSON (default: as configured, see ime/sync.py)"
    )
    args = ap.parse_args()
    started = time.monotonic()
    if sys.stdout is None:  # pythonw (Windows, started at sign-in): no console to log to
        os.makedirs(eg.SUPPORT, mode=0o700, exist_ok=True)
        sys.stdout = sys.stderr = open(SERVER_LOG, "a", encoding="utf-8")

    def log(message):
        print(f"[{time.strftime('%H:%M:%S')} +{time.monotonic() - started:4.1f}s] {message}", flush=True)

    # Everything this daemon writes (personal counts, log, socket) holds what
    # the user typed: readable by this user only.
    os.umask(0o077)
    if args.redirect_output:
        os.makedirs(eg.SUPPORT, mode=0o700, exist_ok=True)
        out = os.open(SERVER_LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        os.dup2(out, sys.stdout.fileno())
        os.dup2(out, sys.stderr.fileno())
        os.close(out)
    log_path = None if args.no_log else (args.log and os.path.abspath(os.path.expanduser(args.log))) or eg.log_path()
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)  # 0700 under the umask
    # A daemon from before the rename to 知音 still running would keep its own
    # socket and save over the same personal counts as this one.
    old_lock = os.path.join(eg.OLD_SUPPORT, "engine.sock.lock")
    if os.path.exists(old_lock):
        with open(old_lock, "a+") as held:
            if not platforms.try_lock(held):
                log(f"a daemon from before the rename is running ({old_lock}); exiting")
                return
    for path in (args.personal or eg.storage().path, log_path):
        if path and os.path.exists(path):
            os.chmod(path, 0o600)

    folder = os.path.dirname(args.socket)
    os.makedirs(folder, mode=0o700, exist_ok=True)
    if not platforms.WINDOWS:
        os.chmod(folder, 0o700)

    # One daemon at a time: a second would steal the socket and overwrite the
    # first one's personal counts. The lock is held until this process exits.
    lock = open(args.socket + ".lock", "a+")  # not "w": that would wipe a running daemon's pid
    if not platforms.try_lock(lock):
        log("another daemon is running; exiting")
        return
    lock.seek(0)
    lock.truncate()
    lock.write(str(os.getpid()))  # ime/sync.py stops exactly this process
    lock.flush()
    if platforms.endpoint_in_use(args.socket):
        log("socket already served; exiting")
        return
    platforms.clear_endpoint(args.socket)

    log("loading personal counts…")
    personal = eg.load_personal(path=args.personal)
    log(f"personal counts: {personal.path}; typing log: {log_path or 'off'}; loading the lexicon…")
    # Serve as soon as the lexicon is in: frequency ranking first, the LM's
    # once it has loaded (in the background, a second or two later), then
    # with the n-gram fusion (see engine/tuning.py's NGRAM_WEIGHT) under a second after that.
    engine = eg.Engine(
        personal,
        use_lm=False,
        prefix_budget=None if args.exact else eg.tuning.PREFIX_BUDGET,
        packs=eg.enabled_packs(),
    )
    service = Service(
        engine,
        log_path,
        precompute=not args.no_precompute and not args.no_lm,
    )

    server = platforms.listen(Handler, args.socket)
    server.service = service

    def shutdown(*_):
        service._stopping = True
        threading.Thread(target=server.shutdown, daemon=True).start()

    server.stop = shutdown

    def load_and_attach_lm():
        try:
            lm = eg.load_lm(quantize_bits=None if args.bf16 else eg.tuning.QUANTIZE_BITS)
            lm.reset("")
            lm.warmup_tree()
            eg.ranking.warmup_polish_tables(engine.lexicon)
        except Exception as exc:  # keep serving with frequency ranking
            log(f"the LM did not load ({exc!r}); ranking by frequency only")
            return
        with service.lock:
            engine.attach_lm(lm)
            with service._state_lock:
                service._ctx_gen += 1
        service.mark_lm_activity()
        log("LM loaded: full ranking")
        load_and_attach_ngram()

    def load_and_attach_ngram():
        """The n-gram fusion's table and lattice, after the LM (it only
        adjusts the LM's scores; until then, the LM ranks as without it)."""
        try:
            parts = engine.load_ngram()  # off the lock: it reads only the lexicon
        except Exception as exc:  # keep serving with the LM alone
            log(f"the n-gram did not load ({exc!r}); ranking without it")
            return
        if parts is None:
            log(f"no n-gram table at {eg.NGRAM}; ranking without it")
            return
        with service.lock:
            engine.attach_ngram(parts)
        log("n-gram loaded: fusion on")

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    log(f"listening on {args.socket}")
    if not args.no_lm:
        threading.Thread(target=load_and_attach_lm, daemon=True).start()
    try:
        server.serve_forever()
    finally:
        service.stop_background()
        service.flush_save()
        server.server_close()
        platforms.clear_endpoint(args.socket)
        platforms.unlock(lock)
        log("stopped; personal counts saved")


if __name__ == "__main__":
    main()
