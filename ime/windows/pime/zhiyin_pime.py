"""知音 (Zhiyin) front end for Windows via PIME (Python Input Method Editor).

PIME hosts the Windows TSF (Text Services Framework) C++/COM shell and loads
this Python module as a TextService. This front end translates Dachen Zhuyin
keystrokes into JSON requests over localhost TCP (with the per-session token in
platforms.endpoint_file()) to the ranking daemon (ime/server.py), matching the
macOS and Linux IBus keybindings:

  Dachen keys           add a Zhuyin symbol
  Enter                 commit the highlighted candidate
  Shift+1..4            commit the Nth candidate on the current page
  Tab/Down, Shift-Tab/Up  move the highlight; Right/Left/PgDn/PgUp: turn page
  Esc                   cancel composition; Backspace: delete last symbol
  Shift+Backspace       clear all symbols
  < > ? : " ! [ ] { } \\ Chinese punctuation (commits current word first)
  Shift (tap alone)     toggle Chinese / English mode (when enabled)

Install via: powershell -ExecutionPolicy Bypass -File ime\\windows\\pime\\install.ps1 install
"""

import json
import os
import sys
import time

# Locate the repository root (either directly from this file in the checkout,
# or via repo_path.txt written by install.ps1 inside PIME's input_methods/zhiyin).
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_MARKER = os.path.join(_HERE, "repo_path.txt")
if os.path.exists(_REPO_MARKER):
    with open(_REPO_MARKER, encoding="utf-8-sig") as _f:
        REPO = _f.read().strip()
else:
    REPO = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))

_ZHIYIN_DIR = os.path.join(REPO, "zhiyin")
if _ZHIYIN_DIR not in sys.path:
    sys.path.insert(0, _ZHIYIN_DIR)
import platforms  # noqa: E402

try:
    from textService import TextService
    from keycodes import (
        VK_BACK, VK_DOWN, VK_ESCAPE, VK_LEFT, VK_NEXT, VK_PRIOR,
        VK_RETURN, VK_RIGHT, VK_SHIFT, VK_TAB, VK_UP, VK_CAPITAL,
    )
except ImportError:  # Allows importing and unit-testing outside PIME / on non-Windows
    class TextService:  # type: ignore[no-redef]
        def __init__(self, client):
            self.client = client
            self._composition = ""
            self._commit = ""
            self._candidates = []
            self._show_candidates = False
            self._candidate_cursor = 0

        def setCompositionString(self, s): self._composition = s
        def setCompositionCursor(self, pos): pass
        def setCommitString(self, s): self._commit = s
        def setCandidateList(self, items): self._candidates = list(items)
        def setShowCandidates(self, show): self._show_candidates = bool(show)
        def setCandidateCursor(self, idx): self._candidate_cursor = idx
        def setSelKeys(self, keys): pass
        def customizeUI(self, **kwargs): pass
        def addButton(self, button_id, **kwargs): pass
        def removeButton(self, button_id): pass
        def changeButton(self, button_id, **kwargs): pass

    VK_BACK, VK_TAB, VK_RETURN, VK_SHIFT = 0x08, 0x09, 0x0D, 0x10
    VK_CAPITAL, VK_ESCAPE = 0x14, 0x1B
    VK_PRIOR, VK_NEXT = 0x21, 0x22
    VK_LEFT, VK_UP, VK_RIGHT, VK_DOWN = 0x25, 0x26, 0x27, 0x28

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
PAGE_SIZE = 4
SHIFT_DIGITS = "!@#$"[:PAGE_SIZE]
MAX_SYMBOLS = 120
CONNECT_TIMEOUT = 0.2  # fail fast on a stale Windows loopback port
RANK_TIMEOUT = 0.8
SETTINGS_PATH = os.path.join(platforms.SUPPORT, "settings.json")
ID_MODE_ICON = 4
_MODE_ICONS_DIR = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "cinbase", "icons")


def load_settings():
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


class DaemonClient:
    """Persistent JSON-lines connection to ime/server.py (TCP+auth on Windows)."""

    def __init__(self, socket_path=None):
        self.socket_path = socket_path or platforms.SOCKET
        self.conn = None
        self.file = None
        self.last_start = 0.0

    def close(self):
        for obj in (self.file, self.conn):
            if obj is not None:
                try:
                    obj.close()
                except OSError:
                    pass
        self.file = self.conn = None

    def _ensure_connected(self, timeout):
        if self.conn is not None:
            return True
        conn = None
        try:
            conn = platforms.connect(timeout=min(timeout, CONNECT_TIMEOUT), path=self.socket_path)
            f = conn.makefile("rwb")
            if platforms.WINDOWS:
                auth_reply = json.loads(f.readline() or "{}")
                if not auth_reply.get("ok"):
                    f.close()
                    conn.close()
                    return False
            self.conn, self.file = conn, f
            return True
        except (OSError, ValueError):
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
            now = time.monotonic()
            if now - self.last_start > 60:
                self.last_start = now
                try:
                    platforms.start_daemon(REPO)
                except OSError:
                    pass
            return False

    def request(self, req, timeout=RANK_TIMEOUT):
        for _ in (1, 2):
            if not self._ensure_connected(timeout):
                return None
            try:
                self.conn.settimeout(timeout)
                self.file.write((json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8"))
                self.file.flush()
                line = self.file.readline()
                if not line:
                    self.close()
                    continue
                return json.loads(line)
            except (OSError, ValueError):
                self.close()
        return None


class ZhiyinTextService(TextService):
    """PIME TextService for 知音 (Zhiyin)."""

    def __init__(self, client, daemon=None):
        super().__init__(client)
        self.daemon = daemon or DaemonClient()
        self.symbols = []
        self.keys = []
        self.candidates = []
        self.selected = 0
        self.bypass = False  # True = direct English passthrough
        self.shift_toggles = bool(load_settings().get("shift_toggles", False))
        self.shift_alone = False
        self.shift_down_at = 0.0
        self._shift_toggle_pending = False

    def _mode_icon_path(self):
        name = "eng_half_capsoff.ico" if self.bypass else "chi_half_capsoff.ico"
        path = os.path.join(_MODE_ICONS_DIR, name)
        return path if os.path.isfile(path) else ""

    def _update_mode_icon(self):
        icon = self._mode_icon_path()
        if icon and self.client and getattr(self.client, "isWindows8Above", False):
            self.changeButton("windows-mode-icon", icon=icon)

    def _toggle_bypass(self):
        if self.symbols:
            self._commit_selected()
        self.bypass = not self.bypass
        self._update_mode_icon()

    def onActivate(self):
        if hasattr(super(), "onActivate"):
            super().onActivate()
        self.shift_toggles = bool(load_settings().get("shift_toggles", False))
        self.setSelKeys("1234")
        self.customizeUI(candPerRow=1)
        icon = self._mode_icon_path()
        if icon and self.client and getattr(self.client, "isWindows8Above", False):
            self.addButton(
                "windows-mode-icon",
                icon=icon,
                tooltip="中英文切換",
                commandId=ID_MODE_ICON,
            )
        self.daemon.request({"op": "ping"}, timeout=0.2)

    def onDeactivate(self):
        if self.symbols:
            self._commit_selected()
        self._clear()
        if self.client and getattr(self.client, "isWindows8Above", False) and self._mode_icon_path():
            self.removeButton("windows-mode-icon")
        if hasattr(super(), "onDeactivate"):
            super().onDeactivate()

    def onCommand(self, commandId, commandType):
        if commandId == ID_MODE_ICON:
            self._toggle_bypass()

    def _clear(self):
        self.symbols.clear()
        self.keys.clear()
        self.candidates.clear()
        self.selected = 0
        self.setCompositionString("")
        self.setCandidateList([])
        self.setShowCandidates(False)

    def _update_ui(self):
        if not self.symbols:
            self._clear()
            return
        self.setCompositionString("".join(self.symbols))
        self.setCompositionCursor(len(self.symbols))
        if self.candidates:
            start = (self.selected // PAGE_SIZE) * PAGE_SIZE
            page = self.candidates[start : start + PAGE_SIZE]
            self.setCandidateList(page)
            self.setCandidateCursor(self.selected - start)
            self.setShowCandidates(True)
        else:
            self.setCandidateList([])
            self.setShowCandidates(False)

    def _rank(self):
        if not self.symbols:
            self.candidates = []
            self.selected = 0
            self._update_ui()
            return
        reply = self.daemon.request({
            "op": "rank",
            "symbols": "".join(self.symbols),
            "context": None,  # TSF surrounding text is not exposed by PIME
        })
        if reply and reply.get("ok"):
            self.candidates = reply.get("candidates") or []
            self.selected = 0
        self._update_ui()

    def _commit_index(self, idx, suffix=""):
        if not self.candidates or not (0 <= idx < len(self.candidates)):
            if suffix:
                self.setCommitString(suffix)
            self._clear()
            return
        word = self.candidates[idx]
        self.setCommitString(word + suffix)
        self.daemon.request({
            "op": "commit",
            "word": word,
            "context": None,
            "log": {
                "symbols": "".join(self.symbols),
                "keys": list(self.keys) + ["⏎"],
                "rank": idx + 1,
                "candidates": len(self.candidates),
                "mode": "pime",
            },
        }, timeout=0.2)
        self._clear()

    def _commit_selected(self, suffix=""):
        self._commit_index(self.selected, suffix=suffix)

    def _abandon(self, how="esc"):
        if self.symbols:
            self.daemon.request({
                "op": "abandon",
                "log": {
                    "symbols": "".join(self.symbols),
                    "keys": list(self.keys),
                    "shown": self.candidates[:PAGE_SIZE],
                    "how": how,
                    "mode": "pime",
                },
            }, timeout=0.1)
        self._clear()

    def filterKeyDown(self, keyEvent):
        vk = keyEvent.keyCode
        # Ignore Ctrl/Alt shortcuts
        if keyEvent.isKeyDown(0x11) or keyEvent.isKeyDown(0x12):  # VK_CONTROL / VK_MENU
            return False
        if vk == VK_SHIFT:
            if self.shift_toggles:
                self.shift_alone = True
                self.shift_down_at = time.monotonic()
            return False
        self.shift_alone = False
        if keyEvent.isKeyToggled(VK_CAPITAL) or self.bypass:
            return False
        ch = chr(keyEvent.charCode) if keyEvent.charCode else ""
        if self.symbols:
            return True
        if ch in DACHEN and DACHEN[ch] in TONES:
            return False  # lone space or 3/4/6/7 passes straight to the app
        return ch in DACHEN or ch in PUNCTUATION

    def filterKeyUp(self, keyEvent):
        if keyEvent.keyCode == VK_SHIFT and self.shift_alone:
            self.shift_alone = False
            if self.shift_toggles and time.monotonic() - self.shift_down_at < 0.35:
                self._shift_toggle_pending = True
                return True
        return False

    def onKeyUp(self, keyEvent):
        if self._shift_toggle_pending and keyEvent.keyCode == VK_SHIFT:
            self._shift_toggle_pending = False
            self._toggle_bypass()
            return True
        return False

    def onKeyDown(self, keyEvent):
        vk = keyEvent.keyCode
        shift = keyEvent.isKeyDown(VK_SHIFT)
        ch = chr(keyEvent.charCode) if keyEvent.charCode else ""

        if self.symbols:
            if vk == VK_RETURN:
                self._commit_selected()
                return True
            if vk == VK_ESCAPE:
                self._abandon("esc")
                return True
            if vk == VK_BACK:
                if shift:
                    self._abandon("shift_backspace")
                else:
                    self.symbols.pop()
                    self.keys.append("⌫")
                    if not self.symbols:
                        self._abandon("backspace")
                    else:
                        self._rank()
                return True
            if vk in (VK_DOWN, VK_TAB) and not shift:
                if self.candidates:
                    self.selected = (self.selected + 1) % len(self.candidates)
                    self._update_ui()
                return True
            if vk == VK_UP or (vk == VK_TAB and shift):
                if self.candidates:
                    self.selected = (self.selected - 1) % len(self.candidates)
                    self._update_ui()
                return True
            if vk in (VK_RIGHT, VK_NEXT):
                if self.candidates:
                    nxt = ((self.selected // PAGE_SIZE) + 1) * PAGE_SIZE
                    self.selected = nxt if nxt < len(self.candidates) else 0
                    self._update_ui()
                return True
            if vk in (VK_LEFT, VK_PRIOR):
                if self.candidates:
                    prv = ((self.selected // PAGE_SIZE) - 1) * PAGE_SIZE
                    self.selected = prv if prv >= 0 else ((len(self.candidates) - 1) // PAGE_SIZE) * PAGE_SIZE
                    self._update_ui()
                return True
            if ch and ch in SHIFT_DIGITS:
                pick = (self.selected // PAGE_SIZE) * PAGE_SIZE + SHIFT_DIGITS.index(ch)
                if pick < len(self.candidates):
                    self._commit_index(pick)
                return True

        if ch in PUNCTUATION:
            mark = PUNCTUATION[ch]
            if self.symbols:
                self._commit_selected(suffix=mark)
            else:
                self.setCommitString(mark)
            self.daemon.request({"op": "commit_text", "text": mark}, timeout=0.1)
            return True

        if ch in DACHEN:
            if not self.symbols and DACHEN[ch] in TONES:
                return False
            if len(self.symbols) < MAX_SYMBOLS:
                self.symbols.append(DACHEN[ch])
                self.keys.append(ch)
                self._rank()
            return True

        if self.symbols:
            self._commit_selected()
        return False
