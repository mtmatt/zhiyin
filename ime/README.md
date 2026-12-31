# 知音 (macOS input method)

Two parts:

- `server.py` — the ranking daemon (Python, MLX). Wraps `engine.Engine`
  behind a Unix socket at `~/Library/Application Support/Zhiyin/engine.sock`
  (folder mode 0700, so only this user can connect). Logs to `server.log` in
  that folder. Personal counts: `data/personal/model.json`, or with sync on
  this machine's file in the shared folder (see below). With the typing log
  turned on (off by default: see [Typing log](#typing-log)), each commit is
  logged to `data/personal/ime_log.jsonl` (keys, rank, latency, the word; the
  first line of a month moves the file holding the previous one to
  `ime_log-YYYY-MM.jsonl`), and
  so is each word given up before commit (Esc, or every symbol deleted: the
  Zhuyin typed and the first page it showed), which is never learned. Both
  record the last 50 characters of the text they were ranked after. When
  the last one or two committed words are deleted in the app (with Delete
  or Backspace) and new input starts within 30 seconds, the daemon takes
  back what they taught (logged as `taken_back`); deleting a longer stretch,
  or later, keeps it, and so does moving the cursor back over them.
- `macos/` — the input method itself (Swift, InputMethodKit). It starts the
  daemon when it cannot connect, so there is nothing else to launch.

This page is about running from this checkout. The installer package for
other people, and how the installed app differs (its own Python, its files in
`~/Library/Application Support/Zhiyin/`), is in
[release/README.md](../release/README.md); see also
[Installed app vs. checkout](#installed-app-vs-checkout) below.

The installed package and a development setup cannot run on one account at
once: the package's login agent starts its own daemon at every login, the two
daemons race for the same lock and socket in
`~/Library/Application Support/Zhiyin/`, and the winner serves both input
methods with its own code and counts file. If `/Library/Input Methods/Zhiyin.app`
exists, remove it with its `Contents/Resources/uninstall.sh` before installing
from this checkout; `ime/agent.sh install` refuses until then, and
`ime/macos/build.sh` warns.

Do not run `tools/proto.py` while the input method is in use: both write the
personal counts.

## Build

```bash
ime/macos/build.sh
```

The app lands in `build/macos/Zhiyin.app`, ad-hoc signed. The daemon
command (this checkout's `.venv` Python and `ime/server.py`) is written into
its Info.plist at build time, so rebuild after moving the checkout.

## Install

```bash
cp -R build/macos/Zhiyin.app ~/Library/Input\ Methods/
```

Then System Settings → Keyboard → Text Input → Input Sources → Edit → `+` →
Chinese, Traditional → 知音. If it does not appear, log out and back in.

After a rebuild, replace the copy and restart the input method:

```bash
pkill -x Zhiyin; rm -rf ~/Library/Input\ Methods/Zhiyin.app && cp -R build/macos/Zhiyin.app ~/Library/Input\ Methods/
```

### Upgrading from 首碼注音

The input method used to be called 首碼注音 (`Shouma.app`, launchd agent
`org.bestjuein.engine`, folder `~/Library/Application Support/BestJuein`).
To move over, quit the old one and remove it, then install as above:

```bash
pkill -x Shouma; pkill -f ime/server.py; rm -rf ~/Library/Input\ Methods/Shouma.app
```

`ime/agent.sh install` removes the old launchd agent. The daemon moves the
sync setting and this machine's id from the old folder on its first start, so
synced counts keep their file. It refuses to start while a daemon from before
the rename still runs. In Input Sources, remove 首碼注音 and add 知音.

## Start the daemon at login (optional)

```bash
ime/agent.sh install
```

installs a launchd agent (`~/Library/LaunchAgents/org.zhiyin.engine.plist`)
that starts the ranking daemon at login and again if it crashes, so it is
ready before the first keystroke; `ime/agent.sh uninstall` removes it. Without
it the input method starts the daemon on first use. Either way the daemon
answers about a second after starting, ranking by frequency until the LM has
loaded (one to two seconds more), then with the PTT character n-gram too
(about a third of a second after that; only if `tools/fetch_data.sh` built
it in `data/corpora/ptt/`); `server.log` records each step's time.

## Keys

| Key                      | Composing                                                                                                                                                         | Not composing                                                                                               |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Dachen Zhuyin keys       | add a symbol                                                                                                                                                      | start a word                                                                                                |
| Enter                    | commit the highlighted candidate                                                                                                                                  | passes through                                                                                              |
| Shift+1..4 (`!@#$`)      | commit the Nth of the page                                                                                                                                        | passes through                                                                                              |
| Tab / ↓, Shift-Tab / ↑   | move the highlight                                                                                                                                                | passes through                                                                                              |
| → / ←, PageDown / PageUp | turn the page                                                                                                                                                     | passes through                                                                                              |
| Esc                      | cancel                                                                                                                                                            | passes through                                                                                              |
| Option+← / Option+→      | move the cursor inside the Zhuyin by a symbol, to add or delete there                                                                                             | passes through                                                                                              |
| Backspace                | delete the symbol before the cursor                                                                                                                               | passes through                                                                                              |
| Shift+Backspace          | delete every symbol                                                                                                                                               | passes through                                                                                              |
| `<` `>` `?` `:` `"` `!`  | commit, then ，。？：、 (`!` is Shift+1)                                                                                                                          | ，。？：、！                                                                                                |
| `[` `]` `{` `}`          | commit, then 「」『』                                                                                                                                             | 「」『』                                                                                                    |
| `\`                      | commit, then 、                                                                                                                                                   | 、                                                                                                          |
| Shift+letter             | commit, then start an English word                                                                                                                                | start an English word (Rust, DMA, Qwen3); letters and digits stay English until space, punctuation or Enter |
| Tab in an English word   | as typed → lowercase → uppercase (Shift-Tab: back); Enter, space or punctuation commits that form. Tab no longer reaches the app here: Enter first                |                                                                                                             |
| Caps Lock                | with macOS "Use the Caps Lock key to switch to and from ABC" on, a tap switches between 知音 and ABC (committing first); while Caps Lock is on, keys pass through |                                                                                                             |

The keys that move the highlight, turn the page, move the cursor, cancel and
delete every symbol are the defaults on macOS, where they can be changed: see
[Composition display and shortcuts](#composition-display-and-shortcuts-on-macos).

## Composition display and shortcuts on macOS

**偏好與快捷鍵…** in the input menu opens a window with both.

The composition can show:

- **the Zhuyin** (default),
- **the keys pressed**, such as `su3cl3`, or
- **the candidate**: the highlighted one, such as 你好. While there is none
  yet it shows the Zhuyin, and keys not ranked yet follow the candidate as
  Zhuyin. Moving the cursor brings the Zhuyin back, to show where the cursor
  is, until something is typed at its end or another candidate is highlighted.

The window lists every shortcut. Click one and press the new keys; Esc can be
recorded too, and clicking again stops. A shortcut that another action has
moves to the new one, and the window says which action lost it. Keys that type,
commit or delete, and combinations with Command, are refused. A key without a
shortcut commits the word and goes to the app, except that Shift with an arrow
still acts as the arrow alone and Shift+Backspace as Backspace. One button swaps
←/→ with Option+←/→, so that the plain arrows move the cursor and the ones with
Option turn the page; another restores the defaults. The shortcuts apply while
composing Zhuyin. The keys of the punctuation list and of English words stay as
they are.

## Punctuation candidates on macOS

By default, the keys above insert punctuation immediately. Turn on
**標點符號選字** in the input menu to show a vertical list. The current choice
is highlighted using the system selection color.
Turning it off accepts any highlighted mark and restores direct input.
Shift+9 and Shift+0 then pass through to the app as ordinary parentheses.

The built-in lists give each mark its Traditional Chinese name.
Shift+comma shows **，** highlighted above **、**, a full-width space, **《**,
**〈** and **＜**. Shift+period has **⋯⋯** among others.
Shift+9 and Shift+0 open the lists for **（** and **）**.

`"`, `\`, `<`, `>`, `:` and `?` offer their half-width mark too, and `"` the
curly quotes. After Chinese the full-width mark is first (**、** for `"` and
`\`). After English, a number or code (`git commit -m `, `vector`, `10`) the
half-width one is, with the full-width one second. What counts is the text on
the line since the last Chinese character: two or more letters, digits or
symbols, not all of them symbols. A single letter counts as Chinese, as in
選項 A：.

Click a row or press its number to insert it directly; rows after the ninth
have none. Turn off **用數字鍵選標點**
in the input menu to let the top number row start the next Zhuyin word instead.
Tab and the arrow keys move the highlight. Shift+Tab goes backwards.
Keypad digits and Shift+arrow keys accept the current mark and pass through
to the app. Enter confirms the selected mark once, and a second Enter goes
to the document. Esc, Backspace or forward Delete (Fn+Delete) cancels the
pending mark. Typing more Zhuyin or another mark accepts the current one
and continues. While selecting a Zhuyin word, Shift+1 still chooses the first
word. Once a punctuation menu is open, Shift+1 types **！** so **？！** works.

## Settings

In the input menu (the menu bar's input source icon), off unless noted:

- **英文直到按 Enter 才結束** — an English word started with Shift goes on
  through spaces and punctuation until Enter, so a whole English phrase can
  be typed (Tab still cycles its case). Of a phrase, only words that look
  like names (PyTorch, MLX, Qwen3) are learned as terms.
- **單按 Shift 切換中英** — pressing and releasing Shift alone switches
  between Zhuyin and English (keys go straight to the app, as under Caps
  Lock); 中 or 英 shows by the cursor for a moment.
- **標點符號選字** — show punctuation candidates before inserting a mark.
  This setting applies across apps and persists after restarting the input method.
- **用數字鍵選標點** (on by default) — choose a numbered punctuation row
  directly. This option appears only while **標點符號選字** is on and remembers
  your choice when you turn the list off. Zhuyin candidate keys stay the same.
- **候選視窗風格（…）…** — opens the live-preview theme picker and customizer
  window for the candidate and punctuation panel (`系統預設`, `極簡側標`,
  `知音青黛`, `溫潤宣紙`, `抹茶森林`, `深夜極簡`, `夜幕紫韻`, or `自訂風格`
  with custom colors, opacity, corner radius, system glass, pill vs. accent bar,
  and JSON file import/export), saving custom themes to and hot-reloading from
  `~/Library/Application Support/Zhiyin/theme.json`.
- **偏好與快捷鍵…** — opens a window for what the
  [composition shows and the shortcuts](#composition-display-and-shortcuts-on-macos).
- **自訂詞庫…** — opens a window for [your own words](#your-own-words): add
  and block words, and search and delete learned ones.
- **領域詞包…** — opens a window that lists the optional
  [domain packs](#domain-packs); checking one turns it on at once.
- **參考畫面上的字** — as a message is started in an empty text field, the
  text above the field in the same window (in a chat, the last messages) is
  read through Accessibility, and its words rank higher: answers repeat them.
  Turning it on asks for the Accessibility permission; the item says so while
  that is missing. Password fields and the password managers that
  `ScreenReader.neverRead` lists are never read; **不要讀「…」** excludes the app
  being typed in, and the line below shows how many characters were read last.
  Its words are kept in memory only (`ime/macos/ScreenReader.swift`,
  `zhiyin/engine/on_screen.py`). macOS ties the permission to the signature: an
  ad-hoc signed build (`ime/macos/build.sh`) needs it again after every build.
  Remove 知音 from the list in System Settings first, then turn the item off
  and on.

## Domain packs

Names of one field, which would get in most people's way, are kept out of the
lexicon and in packs, all off by default. With none on, the ranking is exactly
as without them. The packs that ship, in `packs/`:

| Pack           | Words                                                     |
| -------------- | --------------------------------------------------------- |
| `acg`          | Anime, game and VTuber names as Taiwan writes them        |
| `medical`      | Drug names sold in Taiwan, departments, diseases, tests   |
| `taiwan_local` | Metro, light rail and high speed rail stations, landmarks |

Turn them on and off in the input menu on macOS (**領域詞包…**), or on any
system with

```bash
.venv/bin/python ime/settings.py packs list
.venv/bin/python ime/settings.py packs enable acg      # or disable
.venv/bin/python ime/settings.py packs import ~/my-pack
.venv/bin/python ime/settings.py packs remove my-pack  # imported ones only
```

A running daemon uses the change from the next key on, without a restart. The
choice is `enabled_packs` in `config.json`, and imported packs are in `packs/`
beside it. A pack is a folder of `pack.json`, `lexicon.txt` and `counts.occ`
(the format is in `zhiyin/engine/packs.py`); `tools/build_packs.py` makes one
from a plain list of words, adding their Zhuyin, and refuses simplified
characters and words whose reading it cannot tell. The lists of the packs that
ship are in `tools/pack_sources/`; `tools/build_packs.py --check` tells whether
`packs/` is up to date with them.

A pack's word gains `PACK_BONUS` (`zhiyin/engine/tuning.py`) where its
syllables are typed whole, as the LM hardly knows such names; typed by its
initials alone, it stays behind the common words.

## Your own words

Add a word the lexicon lacks, stop one from being offered, or delete what was
learned of one: in the input menu on macOS (**自訂詞庫…**), or on any system with

```bash
.venv/bin/python ime/settings.py words list             # or list TEXT
.venv/bin/python ime/settings.py words add 知音 "ㄓ ㄧㄣ"  # Zhuyin optional
.venv/bin/python ime/settings.py words remove 知音
.venv/bin/python ime/settings.py words block 烏梅       # or unblock
.venv/bin/python ime/settings.py words forget 指引
```

A running daemon uses the change from the next key on. A word to add is 2 to 20
Chinese characters. Its Zhuyin can be written with or without spaces and tones,
or as the keys of the Dachen layout (`5 up `); without any, it gets the usual
readings of its characters. It can then be typed by its first symbols and
without tones like any other word, and gains `CUSTOM_BONUS`
(`zhiyin/engine/tuning.py`). Up to two added words that still fall below the
first four candidates are moved to third and fourth place.

Adding a blocked word unblocks it, and adding a word again with other Zhuyin
replaces it. Removing one the lexicon lacks also forgets what was learned of
it. Forgetting a word takes out its count, its
word pairs and its picks; it is learned again if you go on writing it.

The words are in the personal counts file, readable by you only, and are
[shared between machines](#sharing-counts-between-machines) with the counts: the
newest change to a word wins, and a word forgotten on one machine is forgotten
on all. Words removed, unblocked or forgotten are remembered there as hashes.

## English terms

English terms are candidates when the Dachen keys typed spell one (`rust`
→ rust). The list is the user's own terms, never a general dictionary: words
written at least twice in `data/personal/messages.jsonl`, plus words learned
while typing — each English word typed after Shift, each one picked from the
candidates, and each one found in the text before the cursor (every
occurrence counted once). In messages and in the text before the cursor only
words next to Chinese text count; common words (the, this, and, …) never
count, however they were typed. A
learned term becomes a candidate on its second sighting; one of 3+ letters is
then ranked first.

## Sharing counts between machines

With the input method on two Macs, put the personal counts in a folder both
sync (iCloud Drive, for example):

```bash
.venv/bin/python ime/sync.py enable ~/Library/Mobile\ Documents/com~apple~CloudDocs/Zhiyin
```

Each machine then writes only its own `model-<machine>.json` there and adds
up all the others', so nothing is overwritten; another machine's learning
shows within about 20 commits. `ime/sync.py status` lists the machines' files,
`ime/sync.py disable` brings this machine's counts back to
`data/personal/model.json`. The folder holds what you typed: choose one only
you can read. In iCloud Drive, set the folder to Keep Downloaded. If this
machine's file is missing after it was saved there (iCloud Drive signed out
or still downloading) or cannot be read, the daemon stops instead of starting
empty; if that file is really gone, `ime/sync.py disable` then `enable`
starts over. The file holds no text you typed beyond words and their counts,
and the words you added or blocked:
English terms' occurrences are kept as hashes.
If both Macs already learned from the same `data/personal/messages.jsonl`,
enable sync on one with its counts and start the other from an empty
`model.json` (move it away first), or those messages count twice.

## Typing log

The daemon can record each word committed or given up (see above) in a
typing log, for the typing report below. It holds what you typed, so it is
off unless turned on:

```bash
.venv/bin/python ime/settings.py log on      # data/personal/ime_log.jsonl
.venv/bin/python ime/settings.py log ~/somewhere/ime_log.jsonl
.venv/bin/python ime/settings.py log off
.venv/bin/python ime/settings.py status
```

The setting is `"log"` in `~/Library/Application Support/Zhiyin/config.json`
(`true`, or a path), beside the sync folder, which it leaves as it is.
Changing it stops the daemon, which the input method starts again with the
new setting on the next keystroke. `ime/server.py --log [PATH]` logs for one
run whatever the setting, `--no-log` does not. `engine.log_path()` resolves
the setting, for the daemon and `ime/log_report.py` alike.

## Typing report

```bash
.venv/bin/python ime/log_report.py [--days N] [--now] [--replay]
```

summarises the typing log (`data/personal/ime_log.jsonl`, or where
`ime/settings.py log` put it; `--log PATH` another) for the last N whole days (yesterday
by default; `--now` ends the window at this moment) next to the N days
before: first-candidate hits, how much of each word was typed (first symbol
per character, mixed, spelled out), keys per character, how words were
picked, Backspace use, latency, the worst-ranked words, and the words given up
before commit, each with the word committed next and each way of typing's
abandon rate. `--replay` ranks the logged words again, after the text they
were typed after, with the engine as it is now: what a ranking change would
have done to real typing. It quotes what you typed, so keep its output out of
the repository (`results/` is ignored). To compare ranking settings on fixed
cases instead (held-out PTT posts, Wikipedia, your own messages), see
`evals/typing_eval.py` in the top README.

## Learning from your own writing

```bash
.venv/bin/python ime/import_text.py [--dry-run] ~/path/to/blog/content
```

adds Markdown or text files you wrote to the personal counts, as if typed
(front matter, code, shortcodes, tags and URLs left out). Each paragraph is
recorded by hash, so running it again after editing a post counts only the
changed paragraphs, and with sync on, another machine never counts it again.
It stops the ranking daemon while saving.

## Installed app vs. checkout

The engine runs either from this checkout or from the installed app
(`release/build_app.sh` copies `zhiyin/` and `ime/` into
`Zhiyin.app/Contents/Resources/engine/`), and `zhiyin/engine/paths.py` decides where
its files are:

|                                            | Checkout                                | Installed app (`engine.BUNDLED`)                     |
| ------------------------------------------ | --------------------------------------- | ---------------------------------------------------- |
| Read-only data (`engine.DATA`)             | `data/`                                 | `Contents/Resources/data/`                           |
| Personal counts (`engine.PERSONAL`)        | `data/personal/model.json`              | `~/Library/Application Support/Zhiyin/model.json`    |
| Typing log, when on (`engine.DEFAULT_LOG`) | `data/personal/ime_log.jsonl`           | `~/Library/Application Support/Zhiyin/ime_log.jsonl` |
| Settings, socket, `server.log`             | `~/Library/Application Support/Zhiyin/` | the same                                             |

A run is bundled when `ZHIYIN_BUNDLED=1` is set (the app and its login agent
set it) or when the file `BUNDLED`, which `build_app.sh` writes, is beside
the `zhiyin/` folder (`Resources/engine/BUNDLED`).
`ZHIYIN_DATA=DIR` points the read-only data at another folder in either kind
of run, without moving the personal files. With sync on, both use the same
file in the shared folder.

The installed app loads the LM already quantized, from
`data/models/zhiyin-1-motif-0.1b-mlx-8bit/` (`engine.MLX_MODEL`), with no network.
From a checkout, `engine.load_lm` uses that folder too when it exists, and
otherwise the Hugging Face cache, quantizing at load as before. It is made by

```bash
.venv/bin/python tools/quantize_mlx.py [--device cpu|gpu] [--verify]
```

which quantizes exactly as the daemon does (the same function,
`lm.load_mlx_model`) and checks that the saved model loads into
identical weights. It runs on the CPU by default, beside the input method;
CPU and GPU quantization could round a few weights differently, so
`--verify --device gpu` compares the folder with the GPU's quantization the
daemon used before.

## Uninstall

This removes a development install; the installed app has
`Contents/Resources/uninstall.sh` (see [release/README.md](../release/README.md)).
Remove it from Input Sources, then:

```bash
ime/agent.sh uninstall
```

if you installed the launchd agent (or it starts the daemon again at login), and

```bash
pkill -x Zhiyin; pkill -f ime/server.py; rm -rf ~/Library/Input\ Methods/Zhiyin.app
```
