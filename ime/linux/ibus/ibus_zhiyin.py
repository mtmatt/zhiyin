#!/usr/bin/env python3
"""知音 for IBus: the input method's front end, as ime/macos/InputController.swift
is on macOS. It turns keys into Zhuyin, asks the ranking daemon
(ime/server.py) for candidates, shows them, and commits the pick; the keys
and their meaning are the Mac version's (see ime/README.md, Keys):

  Dachen keys           add a symbol (a word starts on its first symbol)
  Enter                 commit the highlighted candidate
  Shift+1..4            commit the Nth of the page
  Tab/↓, Shift-Tab/↑    move the highlight;  →/←, PageDown/PageUp: turn the page
  Esc                   give the word up;  Backspace: delete a symbol;
  Shift+Backspace       delete every symbol
  < > ? : " ! [ ] { } \\ Chinese punctuation (after committing the word)
  Shift+letter          start an English word; Tab cycles its case
  Caps Lock             keys straight to the app

and the two settings (in the IBus property menu, off by default): English
until Enter, and Shift alone switching Zhuyin/English.

Run by ibus-daemon through zhiyin.xml (see install.sh); `--ibus` means it
was started by IBus.
"""

import json
import os
import socket
import sys
import time

import gi

gi.require_version("IBus", "1.0")
from gi.repository import GLib, GObject, IBus  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(REPO, "zhiyin"))
import platforms  # noqa: E402

DACHEN = {
    "1": "ㄅ", "q": "ㄆ", "a": "ㄇ", "z": "ㄈ",
    "2": "ㄉ", "w": "ㄊ", "s": "ㄋ", "x": "ㄌ",
    "3": "ˇ", "e": "ㄍ", "d": "ㄎ", "c": "ㄏ",
    "4": "ˋ", "r": "ㄐ", "f": "ㄑ", "v": "ㄒ",
    "5": "ㄓ", "t": "ㄔ", "g": "ㄕ", "b": "ㄖ",
    "6": "ˊ", "y": "ㄗ", "h": "ㄘ", "n": "ㄙ",
    "7": "˙", "u": "ㄧ", "j": "ㄨ", "m": "ㄩ",
    "8": "ㄚ", "i": "ㄛ", "k": "ㄜ", ",": "ㄝ",
    "9": "ㄞ", "o": "ㄟ", "l": "ㄠ", ".": "ㄡ",
    "0": "ㄢ", "p": "ㄣ", ";": "ㄤ", "/": "ㄥ",
    "-": "ㄦ", " ": "ˉ",
}
TONES = {"ˇ", "ˋ", "ˊ", "˙", "ˉ"}
PUNCTUATION = {
    "<": "，", ">": "。", "?": "？", ":": "：", "\"": "、", "!": "！",
    "[": "「", "]": "」", "{": "『", "}": "』", "\\": "、",
}
PAGE_SIZE = 4  # more is more to read
SHIFT_DIGITS = "!@#$"[:PAGE_SIZE]
MAX_SYMBOLS = 120  # up to ~38 toned characters in one composition
CONTEXT_CHARS = 200  # text before the cursor sent; CLIENT_CONTEXT_CHARS in zhiyin/engine/tuning.py
SETTINGS = os.path.join(platforms.SUPPORT, "settings.json")
RANK_TIMEOUT = 0.8  # seconds a key waits for its ranking (a CPU-only LM may take half that)
DELETING = (IBus.KEY_BackSpace, IBus.KEY_Delete, IBus.KEY_KP_Delete)


def load_settings():
    try:
        with open(SETTINGS, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(data):
    os.makedirs(platforms.SUPPORT, mode=0o700, exist_ok=True)
    tmp = SETTINGS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, SETTINGS)


class Daemon:
    """The connection to the ranking daemon: one JSON line each way, started
    if it is not running (at most once a minute)."""

    def __init__(self):
        self.conn = None
        self.file = None
        self.last_start = 0.0

    def request(self, req, timeout=RANK_TIMEOUT):
        # Twice when the open connection turns out dead (the daemon restarted
        # since): the second try connects afresh.
        for _ in (1, 2):
            fresh = self.conn is None
            try:
                if fresh:
                    self.conn = platforms.connect(timeout=1)
                    self.file = self.conn.makefile("rwb")
                self.conn.settimeout(timeout)
                self.file.write((json.dumps(req, ensure_ascii=False) + "\n").encode())
                self.file.flush()
                line = self.file.readline()
                if not line:
                    raise ConnectionError("the daemon closed the connection")
                return json.loads(line)
            except socket.timeout:  # slow, not gone: this key goes without
                self.close()
                return None
            except (OSError, ValueError):
                self.close()
                if fresh:  # no daemon to reach
                    self.start()
                    return None
        return None

    def send(self, req):
        """A request whose reply nobody waits on (commit, log)."""
        self.request(req, timeout=2)

    def start(self):
        if time.monotonic() - self.last_start < 60:
            return False
        self.last_start = time.monotonic()
        platforms.start_daemon(REPO)  # a no-op if it is running
        return False  # it takes a second or two: this key goes without

    def close(self):
        try:
            if self.conn:
                self.conn.close()
        except OSError:
            pass
        self.conn = self.file = None


DAEMON = Daemon()


class ZhiyinEngine(IBus.Engine):
    __gtype_name__ = "ZhiyinEngine"

    bypass = False  # English switched on by Shift alone; shared by every engine

    def __init__(self):
        super().__init__()
        self.settings = load_settings()
        self.table = IBus.LookupTable.new(PAGE_SIZE, 0, True, True)
        self.table.set_orientation(IBus.Orientation.VERTICAL)
        for i in range(PAGE_SIZE):
            self.table.set_label(i, IBus.Text.new_from_string(f"⇧{i + 1}"))
        self.symbols = []
        self.keys = []
        self.candidates = []
        self.total = 0
        self.last_ms = 0.0
        self.has_ranking = False
        self.english = None  # an English word started with Shift, as typed
        self.english_case = 0
        self.peak = ""  # the longest Zhuyin typed for this word
        self.peak_shown = []  # the first page ranked for it
        self.context = None  # text before the cursor as the word began
        self.context_after = None
        self.context_cut = None
        self.context_deleted = 0
        self.deleted_since_insert = 0
        self.shift_alone = False
        self.shift_down_at = 0.0
        self.props = None

    # ------------------------------------------------------------ IBus

    def do_enable(self):
        self.get_surrounding_text()  # asks the client to start sending it
        DAEMON.request({"op": "ping"}, timeout=0.2)

    def do_focus_in(self):
        self.register_properties(self.make_properties())

    def do_focus_out(self):
        self.finish_all()

    def do_reset(self):
        self.finish_all()

    def do_disable(self):
        self.finish_all()

    def do_property_activate(self, name, state):
        key = {"english_until_enter": "english_until_enter", "shift_toggles": "shift_toggles"}.get(name)
        if key:
            self.settings[key] = state == IBus.PropState.CHECKED
            save_settings(self.settings)
            if key == "shift_toggles" and not self.settings[key]:
                ZhiyinEngine.bypass = False

    def make_properties(self):
        props = IBus.PropList()
        for name, label in (("english_until_enter", "英文直到按 Enter 才結束"),
                            ("shift_toggles", "單按 Shift 切換中英")):
            prop = IBus.Property(
                key=name, prop_type=IBus.PropType.TOGGLE,
                label=IBus.Text.new_from_string(label), visible=True,
                state=IBus.PropState.CHECKED if self.settings.get(name) else IBus.PropState.UNCHECKED,
            )
            props.append(prop)
        self.props = props
        return props

    def do_process_key_event(self, keyval, keycode, state):
        released = bool(state & IBus.ModifierType.RELEASE_MASK)
        is_shift = keyval in (IBus.KEY_Shift_L, IBus.KEY_Shift_R)
        if is_shift or released:
            return self.shift_event(is_shift, released, state)
        self.shift_alone = False
        shift = bool(state & IBus.ModifierType.SHIFT_MASK)
        ch = chr(IBus.keyval_to_unicode(keyval)) if IBus.keyval_to_unicode(keyval) else ""

        if state & (IBus.ModifierType.CONTROL_MASK | IBus.ModifierType.MOD1_MASK | IBus.ModifierType.SUPER_MASK):
            self.finish_all()
            return self.pass_to_app(keyval)
        if state & IBus.ModifierType.LOCK_MASK or ZhiyinEngine.bypass:
            self.finish_all()
            return self.pass_to_app(keyval)

        app_behind = False
        if self.english is not None:
            word = self.english
            if keyval == IBus.KEY_BackSpace:
                shorter = "" if shift else word[:-1]
                if shorter:
                    self.mark_english(shorter)
                else:
                    self.cancel()
                return True
            if keyval in (IBus.KEY_Return, IBus.KEY_KP_Enter, IBus.KEY_Escape):
                self.finish_english()
                return True
            if keyval in (IBus.KEY_Tab, IBus.KEY_ISO_Left_Tab):
                count = len(english_forms(word))
                self.english_case = (self.english_case + (count - 1 if shift else 1)) % count
                self.mark_english(word)
                return True
            if (ch.isascii() and ch.isalnum() and len(ch) == 1) or (
                self.settings.get("english_until_enter") and len(ch) == 1 and " " <= ch <= "~"
            ):
                self.mark_english(word + ch)
                return True
            self.finish_english()
            app_behind = True

        if shift and len(ch) == 1 and ch.isascii() and ch.isalpha():
            if self.composing:
                self.commit(None, strict=False)
                self.forget_context()
            else:
                self.read_context()
            self.english_case = 0
            self.mark_english(ch)
            return True

        if self.composing:
            if keyval in (IBus.KEY_Return, IBus.KEY_KP_Enter):
                self.keys.append("⏎")
                self.commit(None, strict=True)
                return True
            if keyval == IBus.KEY_BackSpace and shift:
                self.keys.append("⇧⌫")
                self.abandon("clear")
                return True
            if keyval == IBus.KEY_BackSpace:
                self.symbols.pop()
                self.keys.append("⌫")
                if self.composing:
                    self.refresh()
                else:
                    self.abandon("backspace")
                return True
            if keyval == IBus.KEY_Escape:
                self.keys.append("⎋")
                self.abandon("esc")
                return True
            moves = {
                IBus.KEY_Tab: ("⇥", 1), IBus.KEY_ISO_Left_Tab: ("⇤", -1),
                IBus.KEY_Down: ("↓", 1), IBus.KEY_Up: ("↑", -1),
            }
            if keyval in moves:
                mark, step = moves[keyval]
                self.keys.append(mark)
                self.move(step)
                return True
            pages = {
                IBus.KEY_Right: 1, IBus.KEY_Page_Down: 1, IBus.KEY_Left: -1, IBus.KEY_Page_Up: -1,
            }
            if keyval in pages:
                self.keys.append("→" if pages[keyval] > 0 else "←")
                self.turn_page(pages[keyval])
                return True
            if ch in SHIFT_DIGITS and ch:
                self.keys.append(ch)
                self.commit(SHIFT_DIGITS.index(ch), strict=True)
                return True

        if IBus.KEY_KP_Space <= keyval <= IBus.KEY_KP_9:  # the keypad types numbers
            if self.composing:
                self.commit(None, strict=False)
            return self.pass_to_app(keyval)

        if ch in PUNCTUATION:
            if self.composing:
                self.commit(None, strict=False)
            self.insert(PUNCTUATION[ch])
            DAEMON.send({"op": "commit_text", "text": PUNCTUATION[ch]})
            return True

        symbol = DACHEN.get(ch) if not shift else None
        if symbol:
            if not self.composing:
                if symbol in TONES:
                    return False  # a lone space or 3/4/6/7
                if app_behind:
                    self.forget_context()
                else:
                    self.read_context()
                self.keys = []
            if len(self.symbols) >= MAX_SYMBOLS:
                return True
            self.symbols.append(symbol)
            self.keys.append(ch)
            if len(self.typed) > len(self.peak):
                self.peak, self.peak_shown = self.typed, []
            self.refresh()
            return True

        if self.composing:
            self.commit(None, strict=False)
        return self.pass_to_app(keyval)

    def pass_to_app(self, keyval):
        """Lets the app have the key; a deleting key is counted (see
        engine.Engine.set_context: only after one is a commit taken back)."""
        if keyval in DELETING:
            self.deleted_since_insert += 1
        return False

    def shift_event(self, is_shift, released, state):
        """One Shift pressed and released within a second, nothing between,
        switches Zhuyin/English (when that setting is on)."""
        others = IBus.ModifierType.CONTROL_MASK | IBus.ModifierType.MOD1_MASK | IBus.ModifierType.SUPER_MASK
        if is_shift and not released:
            already = bool(state & IBus.ModifierType.SHIFT_MASK)  # the other Shift is down
            self.shift_alone = not already and not (state & others)
            self.shift_down_at = time.monotonic()
        elif is_shift and released:
            if (self.shift_alone and self.settings.get("shift_toggles")
                    and time.monotonic() - self.shift_down_at < 1):
                self.finish_all()
                ZhiyinEngine.bypass = not ZhiyinEngine.bypass
                self.flash_mode()
            self.shift_alone = False
        return False

    def flash_mode(self):
        text = "英" if ZhiyinEngine.bypass else "中"
        self.update_auxiliary_text(IBus.Text.new_from_string(text), True)
        GLib.timeout_add(700, self._end_flash, text)

    def _end_flash(self, text):
        if not self.composing and self.english is None:
            self.hide_auxiliary_text()
        return False

    # ------------------------------------------------------------ English

    def mark_english(self, word):
        self.english = word
        shown = english_forms(word)[self.english_case % len(english_forms(word))]
        self.hide_lookup_table()
        self.hide_auxiliary_text()
        self.show_preedit(shown)

    def finish_english(self):
        if self.english is None:
            return
        word = english_forms(self.english)[self.english_case % len(english_forms(self.english))]
        self.english = None
        self.english_case = 0
        self.insert(word)
        DAEMON.send({"op": "commit_english", "word": word, **self.context_fields()})

    def finish_all(self):
        if self.composing:
            self.commit(None, strict=False)
        self.finish_english()

    # ------------------------------------------------------------ composing

    @property
    def composing(self):
        return bool(self.symbols)

    @property
    def typed(self):
        return "".join(self.symbols)

    def show_preedit(self, text):
        t = IBus.Text.new_from_string(text)
        attrs = IBus.AttrList()
        attrs.append(IBus.attr_underline_new(IBus.AttrUnderline.SINGLE, 0, len(text)))
        t.set_attributes(attrs)
        self.update_preedit_text(t, len(text), bool(text))

    def rank(self):
        reply = DAEMON.request({"op": "rank", "symbols": self.typed, **self.context_fields()})
        self.has_ranking = bool(reply and reply.get("ok"))
        self.candidates = reply.get("candidates", []) if self.has_ranking else []
        self.total = reply.get("total", len(self.candidates)) if self.has_ranking else 0
        self.last_ms = reply.get("ms", 0) if self.has_ranking else 0
        if self.typed == self.peak:
            self.peak_shown = self.candidates[:PAGE_SIZE]
        self.table.clear()
        for word in self.candidates:
            self.table.append_candidate(IBus.Text.new_from_string(word))
        self.table.set_cursor_pos(0)

    def refresh(self):
        self.show_preedit(self.typed)
        self.rank()
        self.show_table()

    def show_table(self):
        if not self.composing:
            self.hide_lookup_table()
            self.hide_auxiliary_text()
            return
        if self.candidates:
            self.update_lookup_table(self.table, True)
            pages = (len(self.candidates) - 1) // PAGE_SIZE + 1
            page = self.table.get_cursor_pos() // PAGE_SIZE + 1
            self.update_auxiliary_text(IBus.Text.new_from_string(f"{page}/{pages}"), True)
        else:
            self.hide_lookup_table()
            status = "沒有符合的詞" if self.has_ranking else "排序服務啟動中…（Enter 送出注音）"
            self.update_auxiliary_text(IBus.Text.new_from_string(status), True)

    def move(self, step):
        if not self.candidates:
            return
        pos = (self.table.get_cursor_pos() + step) % len(self.candidates)
        self.table.set_cursor_pos(pos)
        self.show_table()

    def turn_page(self, step):
        if not self.candidates:
            return
        pages = (len(self.candidates) - 1) // PAGE_SIZE + 1
        page = (self.table.get_cursor_pos() // PAGE_SIZE + step) % pages
        self.table.set_cursor_pos(page * PAGE_SIZE)
        self.show_table()

    def commit(self, on_page, strict):
        """Commits the highlighted candidate (on_page None) or the Nth of its
        page; without a ranking, the Zhuyin itself. A deliberate pick that
        names no candidate (strict) keeps composing."""
        text = self.typed
        if not self.has_ranking:
            self.rank()
        pos = self.table.get_cursor_pos()
        index = pos if on_page is None else (pos // PAGE_SIZE) * PAGE_SIZE + on_page
        if not self.has_ranking or index >= len(self.candidates):
            if self.has_ranking and strict:
                self.show_table()
                return
            self.insert(text)
            DAEMON.send({"op": "commit_text", "text": text})
            self.clear()
            return
        word = self.candidates[index]
        self.insert(word)
        log = {"mode": "ibus", "keys": self.keys, "symbols": text, "rank": index + 1,
               "candidates": self.total, "ms": self.last_ms}
        DAEMON.send({"op": "commit", "word": word, "log": log, **self.context_fields()})
        self.clear()

    def abandon(self, how):
        log = {"mode": "ibus", "how": how, "keys": self.keys, "symbols": self.peak, "shown": self.peak_shown}
        DAEMON.send({"op": "abandon", "log": log})
        self.cancel()

    def cancel(self):
        self.show_preedit("")
        self.clear()

    def insert(self, text):
        self.update_preedit_text(IBus.Text.new_from_string(""), 0, False)
        self.commit_text(IBus.Text.new_from_string(text))
        self.deleted_since_insert = 0

    def clear(self):
        self.english = None
        self.english_case = 0
        self.symbols, self.keys = [], []
        self.candidates, self.has_ranking = [], False
        self.peak, self.peak_shown = "", []
        self.table.clear()
        self.hide_preedit_text()
        self.hide_lookup_table()
        self.hide_auxiliary_text()

    # ------------------------------------------------------------ context

    def read_context(self):
        """What surrounds the cursor as a word starts (see context_fields)."""
        self.context = self.context_after = self.context_cut = None
        self.context_deleted = self.deleted_since_insert
        if not (self.client_capabilities & IBus.Capabilite.SURROUNDING_TEXT):
            return
        text, cursor, anchor = self.get_surrounding_text()
        whole = text.get_text() if text else ""
        start = min(cursor, anchor)
        before = whole[:start]
        self.context = before[-CONTEXT_CHARS:]
        self.context_cut = len(before) > CONTEXT_CHARS  # IBus sends a window: True is "maybe"
        self.context_after = whole[max(cursor, anchor):][:10]

    def forget_context(self):
        """For a word started right after we inserted text, which the app may
        not show yet: the engine keeps its own record instead."""
        self.context = self.context_after = self.context_cut = None
        self.context_deleted = 0

    def context_fields(self):
        return {"context": self.context, "after": self.context_after,
                "cut": self.context_cut, "deleted": self.context_deleted}


def english_forms(word):
    """As typed, lowercase, uppercase: those that differ."""
    forms = []
    for form in (word, word.lower(), word.upper()):
        if form not in forms:
            forms.append(form)
    return forms


def main():
    IBus.init()
    bus = IBus.Bus()
    if not bus.is_connected():
        sys.exit("not connected to ibus-daemon")
    factory = IBus.Factory.new(bus.get_connection())
    factory.add_engine("zhiyin", GObject.type_from_name("ZhiyinEngine"))
    if "--ibus" in sys.argv:
        bus.request_name("org.freedesktop.IBus.Zhiyin", 0)
    else:  # run by hand, for testing: register the component ourselves
        component = IBus.Component(
            name="org.freedesktop.IBus.Zhiyin", description="知音",
            version="0.3.2", license="MIT", author="zhiyin",
            homepage="https://github.com/mtmatt/zhiyin", textdomain="zhiyin",
        )
        component.add_engine(IBus.EngineDesc(
            name="zhiyin", longname="知音", description="知音",
            language="zh_TW", license="MIT", author="zhiyin", layout="us",
            icon=os.path.join(os.path.dirname(os.path.abspath(__file__)), "zhiyin.png"),
        ))
        bus.register_component(component)
    GLib.MainLoop().run()


if __name__ == "__main__":
    main()
