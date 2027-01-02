# 知音 (macOS input method)

`macos/` is the input method (Swift, InputMethodKit). Since 1.0 the engine
runs inside it: `macos/build.sh` links `libzhiyin_core` (`rust/zhiyin-core`,
with the LM of `rust/zhiyin-lm` and a static llama.cpp), so there is no
daemon, socket or login agent. The first keys are ranked by frequency while the
LM loads in the background. The personal counts, `config.json`, imported packs
and, when turned on, the typing log are in `~/Library/Application Support/Zhiyin/`
([Where the files are](#where-the-files-are)).

The Python scripts beside it (`settings.py`, `sync.py`, `log_report.py`,
`import_text.py`) use the Python engine in `zhiyin/engine/`, which looks for
those files elsewhere: see [The Python scripts](#the-python-scripts).

This page is about running from this checkout. The installer package for
other people is in [release/README.md](../release/README.md).

The installed package and a development build cannot be used on one account
at once: both are `Zhiyin.app` with the same bundle identifier, so macOS may
start either one. If `/Library/Input Methods/Zhiyin.app` exists, remove it with
its `Contents/Resources/uninstall.sh` before installing from this checkout;
`ime/macos/build.sh` warns.

## Build

Needs rustup (a Rust toolchain), CMake and Xcode's Command Line Tools; Ninja is
optional.

```bash
tools/build_llama_static.sh macos-metal   # once: llama.cpp at the pinned commit, in build/llama-static/macos-metal/
ime/macos/build.sh
```

The app lands in `build/macos/Zhiyin.app`, ad-hoc signed. The checkout's
`data/` and `packs/` are written into its Info.plist at build time, so rebuild
after moving the checkout. `data/` is made by `tools/fetch_data.sh` and the
`tools/export_*.py` exports, or unpacked from the prebuilt
`zhiyin-data-bundle.tar.gz` of the `data-v6` release. `build.sh` warns about
missing files, and

```bash
build/macos/Zhiyin.app/Contents/MacOS/Zhiyin --status
```

lists what the app found.

## Install

```bash
cp -R build/macos/Zhiyin.app ~/Library/Input\ Methods/
```

Then System Settings → Keyboard → Text Input → Input Sources → Edit → `+` →
Chinese, Traditional → 知音. If it does not appear, log out and back in.

After a rebuild, replace the copy and quit the running one; macOS starts the
new one on the next key, without adding it again in Input Sources:

```bash
pkill -x Zhiyin; rm -rf ~/Library/Input\ Methods/Zhiyin.app && cp -R build/macos/Zhiyin.app ~/Library/Input\ Methods/
```

### Upgrading from 首碼注音

The input method used to be called 首碼注音 (`Shouma.app`, launchd agent
`org.bestjuein.engine`, folder `~/Library/Application Support/BestJuein`).
To move over, quit the old one and remove it, with its launchd agent, then
install as above:

```bash
pkill -x Shouma; rm -rf ~/Library/Input\ Methods/Shouma.app
launchctl bootout gui/$(id -u)/org.bestjuein.engine; rm -f ~/Library/LaunchAgents/org.bestjuein.engine.plist
```

On its first start the input method moves the sync setting and this machine's
id from the old folder, so synced counts keep their file. In Input Sources,
remove 首碼注音 and add 知音.

### Upgrading from a 0.x checkout

The ranking daemon and its launchd agent are gone. If `ime/agent.sh install`
was run, remove the agent:

```bash
launchctl bootout gui/$(id -u)/org.zhiyin.engine; rm -f ~/Library/LaunchAgents/org.zhiyin.engine.plist
```

Without sync, a checkout kept the personal counts and `messages.jsonl` in
`data/personal/`; the input method now reads them from
`~/Library/Application Support/Zhiyin/`. Copy them there while the old daemon
is stopped, if they are not there already.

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
| Shift+letter             | add the letter, as typed, to the composition (PyTorch in a Chinese phrase)                                                                                        | start an English word (Rust, DMA, Qwen3); letters and digits stay English until space, punctuation or Enter |
| Tab in an English word   | as typed → lowercase → uppercase (Shift-Tab: back); Enter, space or punctuation commits that form. Tab no longer reaches the app here: Enter first                |                                                                                                             |
| Caps Lock                | with macOS "Use the Caps Lock key to switch to and from ABC" on, a tap switches between 知音 and ABC (committing first); while Caps Lock is on, keys pass through |                                                                                                             |

The keys that move the highlight, turn the page, move the cursor, cancel and
delete every symbol are the defaults on macOS, where they can be changed: see
[Composition display and shortcuts](#composition-display-and-shortcuts-on-macos).

## Composition display and shortcuts on macOS

**知音設定…** in the input menu (tab **偏好與快捷鍵**) opens a window with both.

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

Below the shortcuts, **固定的按鍵** lists the keys that cannot be changed, a row
each: Enter, Shift+1..4, Backspace, Shift+letter (and Tab cycling the case of an
English word), the punctuation keys with the mark each types, and Caps Lock.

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
- **知音設定…** — opens a unified four-tab settings window pinned at the top of
  the input menu:
  - **偏好與快捷鍵** — what the
    [composition shows and the shortcuts](#composition-display-and-shortcuts-on-macos).
  - **自訂詞庫** — [your own words](#your-own-words): add and block words, and
    search and delete learned ones.
  - **領域詞包** — optional [domain packs](#domain-packs); checking one turns it
    on at once.
  - **候選風格** — live-preview theme picker and customizer (`系統預設`,
    `極簡側標`, `知音青黛`, `溫潤宣紙`, `抹茶森林`, `深夜極簡`, `夜幕紫韻`, or
    `自訂風格` with custom colors, opacity, corner radius, system glass, pill
    vs. accent bar, and JSON file import/export), saving custom themes to and
    hot-reloading from `~/Library/Application Support/Zhiyin/theme.json`.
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

Turn them on and off in **知音設定…** → **領域詞包** on macOS, or on any
system with

```bash
export ZHIYIN_BUNDLED=1   # see The Python scripts
.venv/bin/python ime/settings.py packs list
.venv/bin/python ime/settings.py packs enable acg      # or disable
.venv/bin/python ime/settings.py packs import ~/my-pack
.venv/bin/python ime/settings.py packs remove my-pack  # imported ones only
```

The input method reads the change when it starts. The choice is
`enabled_packs` in `config.json`, and imported packs are in `packs/` beside it. A pack is a folder of `pack.json`, `lexicon.txt` and `counts.occ`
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
learned of one: in **知音設定…** → **自訂詞庫** on macOS, or on any system with

```bash
export ZHIYIN_BUNDLED=1   # see The Python scripts
.venv/bin/python ime/settings.py words list             # or list TEXT
.venv/bin/python ime/settings.py words add 知音 "ㄓ ㄧㄣ"  # Zhuyin optional
.venv/bin/python ime/settings.py words remove 知音
.venv/bin/python ime/settings.py words block 烏梅       # or unblock
.venv/bin/python ime/settings.py words forget 指引
```

The input method reads the change when it starts. A word to add is 2 to 20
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
written at least twice in `messages.jsonl` beside the personal counts, plus words learned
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
ZHIYIN_BUNDLED=1 .venv/bin/python ime/sync.py enable ~/Library/Mobile\ Documents/com~apple~CloudDocs/Zhiyin
```

Each machine then writes only its own `model-<machine>.json` there and adds
up all the others', so nothing is overwritten; another machine's learning
shows within about 20 commits. `ime/sync.py status` lists the machines' files,
`ime/sync.py disable` brings this machine's counts back to
`~/Library/Application Support/Zhiyin/model.json`. The folder holds what you
typed: choose one only you can read. In iCloud Drive, set the folder to Keep
Downloaded. If this machine's file there cannot be read (iCloud Drive signed
out or still downloading, for example), the input method types without your
counts and does not save over the file; if that file is really gone,
`ime/sync.py disable` then `enable` starts over. The file holds no text you
typed beyond words and their counts, and the words you added or blocked:
English terms' occurrences are kept as hashes.
If both Macs already learned from the same `messages.jsonl`,
enable sync on one with its counts and start the other from an empty
`model.json` (move it away first), or those messages count twice.

## Typing log

The input method can record each word committed or given up before commit
(Esc, or every symbol deleted), with the keys, its rank and the last 50
characters of the text before it, in a typing log for the typing report below.
Words given up are never learned. The first line of a month moves the file
holding the previous one to `ime_log-YYYY-MM.jsonl`. It holds what you typed,
so it is off unless turned on:

```bash
export ZHIYIN_BUNDLED=1   # see The Python scripts
.venv/bin/python ime/settings.py log on      # ime_log.jsonl beside the counts
.venv/bin/python ime/settings.py log ~/somewhere/ime_log.jsonl
.venv/bin/python ime/settings.py log off
.venv/bin/python ime/settings.py status
```

The setting is `"log"` in `~/Library/Application Support/Zhiyin/config.json`
(`true`, or a path), beside the sync folder, which it leaves as it is. The
input method reads it when it starts: quit it (`pkill -x Zhiyin`) and it logs
with the new setting from the next key on.

Whether or not the log is on, when the last one or two committed words are
deleted in the app (with Delete or Backspace) and new input starts within 30
seconds, the input method takes back what they taught (logged as `taken_back`);
deleting a longer stretch, or later, keeps it, and so does moving the cursor
back over them.

## Typing report

```bash
ZHIYIN_BUNDLED=1 .venv/bin/python ime/log_report.py [--days N] [--now] [--replay]
```

summarises the typing log (`ime_log.jsonl` beside the counts, or where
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
ZHIYIN_BUNDLED=1 .venv/bin/python ime/import_text.py [--dry-run] ~/path/to/blog/content
```

adds Markdown or text files you wrote to the personal counts, as if typed
(front matter, code, shortcodes, tags and URLs left out). Each paragraph is
recorded by hash, so running it again after editing a post counts only the
changed paragraphs, and with sync on, another machine never counts it again.
Quit the input method first ([The Python scripts](#the-python-scripts)).

## Where the files are

`ime/macos/EngineClient.swift` finds them:

|                                                           | Development build                             | Installed app               |
| --------------------------------------------------------- | --------------------------------------------- | --------------------------- |
| Read-only data (lexicon, n-gram, LM)                      | the checkout's `data/` (`ZhiyinDataDir`)      | `Contents/Resources/data/`  |
| Packs that ship                                           | the checkout's `packs/` (`ZhiyinPacksDir`)    | `Contents/Resources/packs/` |
| Personal counts, `messages.jsonl`, typing log when on     | `~/Library/Application Support/Zhiyin/`       | the same                    |
| `config.json`, imported packs (`packs/`)                  | `~/Library/Application Support/Zhiyin/`       | the same                    |

`ZhiyinDataDir` and `ZhiyinPacksDir` are in the app's Info.plist. With sync on,
the counts are this machine's file in the shared folder. For a copy started by
hand, `ZHIYIN_DATA`, `ZHIYIN_PERSONAL_DIR`, `ZHIYIN_NO_LM` and the other
`ZHIYIN_*` variables in `EngineClient.swift` override these.

## The Python scripts

`ime/settings.py`, `ime/sync.py`, `ime/log_report.py`, `ime/import_text.py` and
`tools/proto.py` find the user's files with `zhiyin/engine/paths.py`. From a
checkout that keeps the personal counts, `messages.jsonl` and the typing log in
`data/personal/`, where the input method does not look. `ZHIYIN_BUNDLED=1`
makes them use `~/Library/Application Support/Zhiyin/` as the input method
does, as in the commands above; `config.json` is there either way.

Quit the input method before running one that changes the counts or the
settings (`pkill -x Zhiyin`; macOS starts it again on the next key). It reads
them when it starts, and when it saves it keeps the larger of its own counts
and the file's, so what a script took out can come back.

## Uninstall

This removes a development build; the installed app has
`Contents/Resources/uninstall.sh` (see [release/README.md](../release/README.md)).
Remove it from Input Sources, then:

```bash
pkill -x Zhiyin; rm -rf ~/Library/Input\ Methods/Zhiyin.app
```

The counts and settings stay in `~/Library/Application Support/Zhiyin/`.
