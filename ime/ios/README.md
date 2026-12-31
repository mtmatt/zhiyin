# 知音 (iOS keyboard)

A custom keyboard with the engine (`rust/zhiyin-core`) in its own process, and
a small app that carries it. No Python, no network and no Full Access. The
design and its memory budget are in
[docs/native_v1_rfc.md](../../docs/native_v1_rfc.md), section 5.

Status: all 29 `zy_*` / `zy_engine_*` C-ABI functions declared in
`zhiyin_core.h` are implemented in `rust/zhiyin-core`, and
`tools/build_ios_xcframework.sh` passes in strict mode (all symbols present, no
Metal/Accelerate references). Memory, latency and page reads on an iPhone have
not yet been measured on physical hardware.

## Build

Needs Xcode with the iOS platform, Rust from [rustup](https://rustup.rs),
CMake and [XcodeGen](https://github.com/yonaskolb/XcodeGen)
(`brew install cmake xcodegen`). From the root of the checkout:

```bash
tools/build_ios_xcframework.sh   # build/ios/ZhiyinCore.xcframework
tools/stage_ios_data.sh          # build/ios/ZhiyinData
DEVELOPMENT_TEAM=XXXXXXXXXX xcodegen generate --spec ime/ios/project.yml
open ime/ios/Zhiyin.xcodeproj
```

`DEVELOPMENT_TEAM` is your Apple team ID; leave it empty for the simulator.
Generate the project again after adding or removing a file, and the first time
the data is staged.

- `build_ios_xcframework.sh` adds the Rust targets if they are missing, and
  fails if the library refers to Metal or Accelerate, or lacks a function of
  `zhiyin_core.h`. `--allow-missing-symbols` packages an incomplete engine.
- `stage_ios_data.sh` lists the files it needs and where it looks for them.
  With `--allow-missing` it goes without some, and so does the keyboard: no
  model means ranking by frequency and n-gram.

The app has no icon yet, which TestFlight requires.

## Install

Run the `Zhiyin` scheme on a device, then Settings → 知音 → Keyboards → 知音.
In any app, hold the globe key and choose 知音. Password fields, phone number
fields and apps that forbid custom keyboards always use the system's.

## Files

| File                                | What it does                                                      |
| ----------------------------------- | ----------------------------------------------------------------- |
| `Shared/ZhiyinCoreEngine.swift`     | The engine: its serial queue, startup, ranking, saving and memory |
| `Shared/MemoryPressurePolicy.swift` | What to give up when memory runs short, and when to load it again |
| `Shared/ZhiyinData.swift`           | Where the bundled data is                                         |
| `KeyboardExtension/`                | The keyboard: controller, keys, candidate bar (UIKit)             |
| `HostApp/`                          | Setup steps, a field to try it in, what is bundled, licenses      |
| `../macos/Punctuation.swift`        | The punctuation choices, shared with the macOS input method       |
| `project.yml`                       | The Xcode project, for XcodeGen                                   |

## How it behaves

- **Keys.** The 41 keys of the Dachen layout; Space is the first tone while a
  word is being typed. Return commits the first candidate, a tap any other.
  Other keys commit the first candidate, then do what they do.
- **Slow answers.** The main thread never waits for the engine. A key that
  commits before the last symbol is ranked waits for the ranking, and so do the
  keys after it. After two seconds the Zhuyin is inserted as typed.
- **Startup.** The lexicon comes first and is enough to type; the n-gram and
  the model are attached behind it, between keys.
- **Memory.** CPU only, two threads, 64 cached prefixes. The first memory
  warning clears the caches and lets go of mapped pages (`ZY_TRIM_AGGRESSIVE`),
  as does leaving the screen. A second within a minute, or a critical one,
  unloads the model (`ZY_TRIM_UNLOAD_LM`). It comes back the next time the
  keyboard appears, two minutes later at the earliest, and not at all after a
  second time.
- **Learned words** are in the extension's own container,
  `Library/Application Support/Zhiyin/model.json`. Without Full Access the app
  cannot read them, and they are not synced.
- **Domain packs** are bundled and listed in the app, but none is turned on:
  there is no setting for them yet.
- **No key clicks.** iOS plays them only for keyboards with Full Access.

## Checks

```bash
python3 -m unittest tests.test_ios_keyboard   # from the root of the checkout
ime/ios/typecheck.sh                          # the Swift alone, both SDKs
```

The first runs the engine wrapper, the key layouts and the composing buffer on
macOS against `tests/ios/zhiyin_core_stub.c`, a stand-in that records its calls.
Nothing automatic covers the view controller. To try the
keyboard in the simulator without building the Rust engine, you can also compile
that stand-in for `arm64-apple-ios16.0-simulator` and put it in
`build/ios/ZhiyinCore.xcframework`.
