# Releasing 知音 (v1.0 Native, Zero Python)

Zhiyin v1.0 ships as a single-process native input method on every platform —
**macOS**, **Linux** (IBus + Fcitx5), **Windows** (native TSF COM DLL), and
**iOS** (keyboard extension + host app) — with **zero Python, zero Unix/TCP
socket, and zero background ranking daemon**. Each platform links the Rust
core (`rust/zhiyin-core`) and pinned static `llama.cpp` directly and maps
read-only native binary data from disk (`ZYLX0001` lexicon, `ZYNG0001` char
n-gram, Q8_0 GGUF + `ZYPLE001` layer-0 PLE sidecar + `tokenizer.json`, `v03`
ranker models, and built-in domain packs). Input and ranking run entirely
offline; on macOS, only the manual or opt-in daily update check contacts
GitHub.

## Exporting native runtime assets

Before packaging any platform, fetch the public corpus/lexicon data and export
the native binary formats (Python is used **only** for offline data/model
export and training, never at runtime or in release bundles):

```bash
tools/fetch_data.sh
.venv/bin/python tools/export_lexicon.py --out data/lexicon.zylx
.venv/bin/python tools/export_core_data.py --ngram \
    --in data/corpora/ptt/char3.pkl --out data/corpora/ptt/char3.zyng
.venv/bin/python tools/export_zhiyin2_gguf.py \
    --mlx-dir data/models/zhiyin-2.1-motif-0.1b-mlx-8bit \
    --out data/models/zhiyin-2.1-motif-0.1b-q8_0.gguf
.venv/bin/python tools/export_ple_native.py \
    --in data/models/zhiyin-2.1-motif-0.1b-q8_0.ple_layer0.npz \
    --out data/models/zhiyin-2.1-motif-0.1b-q8_0.ple_layer0.zyple
```

For iOS (and optional desktop low-memory mode), export Zhiyin 2.1 Tone 30M
(`tone-30m-q8_0.gguf`, `tone-30m.zyple` / `zhiyin-2.1-tone-30m-q8_0.ple_layer0.zyple`,
and `tokenizer.json`) the same way. When publishing a new model to Hugging Face
via `tools/publish_zhiyin2_hf.py`, update the release tag in
`release/MODEL_LICENSE.txt` and `release/THIRD_PARTY_NOTICES.md`.

---

## macOS release (`.pkg`)

A macOS release is a signed, notarized installer package,
`build/dist/Zhiyin-<version>.pkg`, for Apple silicon Macs on macOS 14 or later.
It installs `Zhiyin.app` to `/Library/Input Methods/` as a single-process
native Swift + Rust + static `llama.cpp` (Metal + CPU) input method. macOS
releases are built on the maintainer's Mac, not in CI.

### One-time setup

1. **Signing identities.** "Developer ID Application" and "Developer ID
   Installer" certificates in the login keychain (`security find-identity -v`
   lists them). `APP_IDENTITY` and `INSTALLER_IDENTITY` override the names
   the scripts use.
2. **Notary credentials**, kept in the keychain under the profile
   `zhiyin-notary`:

   ```bash
   xcrun notarytool store-credentials zhiyin-notary \
       --apple-id <your Apple ID e-mail> --team-id B42C376LP8
   ```

   Use an app-specific password (appleid.apple.com → Sign-In and Security →
   App-Specific Passwords). Never put credentials in the repository.

3. **Rust & pinned static `llama.cpp`.** Install Rust (`rustup`) and build the
   static `llama.cpp` archives once:

   ```bash
   tools/build_llama_static.sh macos-metal
   ```

4. **Native runtime data** under `data/`: `lexicon.zylx` (`ZYLX0001`),
   `corpora/ptt/char3.zyng` (`ZYNG0001`), `mcbopomofo/LICENSE.txt`,
   `models/zhiyin-2.1-motif-0.1b-q8_0.gguf`,
   `models/zhiyin-2.1-motif-0.1b-q8_0.ple_layer0.zyple` (`ZYPLE001`),
   `models/tokenizer.json`, and `models/v03/`.

### Building a macOS release

```bash
echo 1.0.0 > release/VERSION     # or pass the version to release.sh
release/release.sh
```

`release/release.sh` runs the four steps below (each can also run alone) and
prints the `gh release create` command without publishing:

| Script         | What it does |
| -------------- | ------------ |
| `build_app.sh` | Builds `libzhiyin_core.a` (`--features zhiyin-lm/static-llama`), links the Swift binary (`arm64`, `-O`, Metal + Foundation + MetalKit + `-lc++`) against `libzhiyin_core.a` + static `llama.cpp`, and assembles `build/dist/Zhiyin.app` with zero Python and zero engine LaunchAgent. Fails if any Python/daemon file or `data/personal/` file leaks inside, if any binary header (`ZYLX0001`, `ZYNG0001`, `GGUF`, `ZYPLE001`) or `MIN_MACOS` check fails, or if `Zhiyin --status` fails. |
| `sign.sh`      | Signs any nested Mach-O files deepest first, then `Zhiyin.app` (Developer ID Application, hardened runtime, secure timestamp) and verifies with `codesign --verify --deep --strict`. |
| `pkg.sh`       | `pkgbuild` (not relocatable, to `/Library/Input Methods`, with `scripts/preinstall` and `scripts/postinstall`), then `productbuild` with `arm64` and `MIN_MACOS`, signed with Developer ID Installer. |
| `notarize.sh`  | `notarytool submit --wait` with the `zhiyin-notary` profile, `stapler staple`, and `spctl -a -t install`. |

Before publishing, install the package on a user account that never ran a
development build, type a few words, and verify native startup and assets:

```bash
"/Library/Input Methods/Zhiyin.app/Contents/MacOS/Zhiyin" --status
log show --predicate 'process == "Zhiyin"' --last 5m
```

### What the macOS package does on install

- `preinstall` stops the input method (waiting briefly so native `Zhiyin`
  saves personal counts on `SIGTERM`), unloads and removes the obsolete 0.7.x
  LaunchAgent `/Library/LaunchAgents/org.zhiyin.engine.app.plist`, and stops
  any legacy 0.7.x Python daemons while preserving
  `~/Library/Application Support/Zhiyin/{model.json,config.json,packs}`.
  Everything it does is logged to `/var/log/install.log`.
- The installer overwrites the app in place (`BundleOverwriteAction` is empty
  in `pkg.sh`) so macOS does not drop 知音 from the user's input sources during
  an update.
- `postinstall` ensures the obsolete 0.7.x LaunchAgent and stale `engine.sock`
  files are removed, refreshes Launch Services, and loads the one-shot job
  `org.zhiyin.register` (`Contents/Resources/org.zhiyin.register.plist`), which
  runs `Zhiyin --register-later` to clear HIToolbox caches, register 知音 with
  TIS, and restart the input-menu agents.
- On macOS 26 enabling a third-party input source opens System Settings so the
  user can confirm adding 知音 (or add it under Input Sources → `+` →
  Traditional Chinese without logging out).
- After an update, an already-open app may need 知音 re-selected (or the app
  restarted) to reconnect to the new input method process.

### macOS runtime layout & development builds

| Path in `Zhiyin.app/Contents/`        | What |
| ------------------------------------- | ---- |
| `MacOS/Zhiyin`                        | Single-process native input method (Swift + `libzhiyin_core.a` + static `llama.cpp`). CLI modes: `--register`, `--register-later`, `--unregister`, `--status` (`ime/macos/Setup.swift`). |
| `Resources/packs/`                    | Built-in domain packs (`acg/`, `medical/`, `taiwan_local/`). |
| `Resources/data/`                     | `lexicon.zylx`, `corpora/ptt/char3.zyng`, `models/<model>.gguf`, `models/<model>.ple_layer0.zyple`, `models/tokenizer.json`, and `models/v03/`. |
| `Resources/org.zhiyin.register.plist` | One-shot post-install TIS registration helper. |

User data lives in `~/Library/Application Support/Zhiyin/`: `model.json`
(learned counts), `config.json` (settings, including optional `sync_dir` and
`log`), `packs/` (user domain packs), and `ime_log.jsonl` when logging is
enabled.

To avoid Launch Services bundle-ID collisions between an installed package in
`/Library/Input Methods/Zhiyin.app` and a local dev build in
`~/Library/Input Methods/Zhiyin.app`, uninstall the package first before
building and installing a development copy with `ime/macos/build.sh`. Quit the
running `Zhiyin` process (`pkill -TERM -x Zhiyin`, which saves counts before
exiting) before copying or editing `model.json` by hand.

### Uninstalling on macOS

```bash
"/Library/Input Methods/Zhiyin.app/Contents/Resources/uninstall.sh" [--purge]
```

(also `release/uninstall.sh`). It unregisters 知音, stops the native input
method cleanly so counts save, removes any legacy 0.7.x LaunchAgent, resets
the Accessibility permission of 參考畫面上的字, deletes `Zhiyin.app`, and
forgets the receipt. `~/Library/Application Support/Zhiyin` is kept unless
`--purge` is passed (which also removes `config.json`'s custom `log` file and
its monthly rotations, while leaving any `sync_dir` folder untouched).

---

## Linux native bundle (`.tar.gz`, IBus + Fcitx5)

Linux builds (`x86_64` or `aarch64`) ship `libzhiyin_core.so` (Rust core +
statically linked `llama.cpp`), the native C IBus engine
(`libexec/ibus-engine-zhiyin`), the native C++ Fcitx5 addon
(`lib/fcitx5/zhiyin.so`), and the standalone C smoke test
(`bin/zhiyin-smoke-test`) — **zero Python and zero background daemon**.

### Building on Linux

Install build tools, Rust (`rustup`), and the native IME dev headers
(`libibus-1.0-dev` for IBus, `libfcitx5core-dev libfcitx5utils-dev
fcitx5-modules-dev` for Fcitx5), then build static `llama.cpp` and the archive:

```bash
tools/build_llama_static.sh linux-x64   # or linux-arm64
release/build_linux.sh --static-llama-dir "$PWD/build/llama-static/linux-x64"
```

`release/build_linux.sh [VERSION] [--static-llama-dir DIR] [--skip-ibus] [--skip-fcitx5]`
validates binary headers (`ZYLX0001`, `ZYNG0001`, `GGUF`, `ZYPLE001`), rejects
any leaked Python or personal files, runs `zhiyin-smoke-test` in an empty
environment (`env -i`), and outputs
`build/dist/zhiyin-<VERSION>-linux-<ARCH>.tar.gz` and its `.sha256`.

### Installing, verifying, and uninstalling on Linux

```bash
tar -xzf zhiyin-<VERSION>-linux-x86_64.tar.gz
cd zhiyin-<VERSION>-linux-x86_64
./install.sh
```

`install.sh` cleans up any legacy 0.7.x `zhiyin-engine.service`, installs
native binaries and data to `/opt/zhiyin`, registers
`/usr/share/ibus/component/zhiyin.xml` and/or the Fcitx5 addon, and restarts
IBus / Fcitx5. User counts and settings live in `~/.local/share/zhiyin`.

To verify an installed bundle:

```bash
/opt/zhiyin/bin/zhiyin-smoke-test --data-dir /opt/zhiyin/data \
    --v03-dir /opt/zhiyin/data/models/v03 \
    --packs-dir /opt/zhiyin/share/zhiyin/packs
```

To uninstall: `/opt/zhiyin/uninstall.sh [--purge]`.

---

## Windows native TSF bundle (`.zip`)

Windows (`x64`) ships a native C++ Windows Text Services Framework (TSF) COM
DLL (`bin\zhiyin_tsf.dll`) linked against `bin\zhiyin_core.dll` (Rust core +
static MSVC `llama.cpp`) — **zero Python, zero PIME, and zero background
daemon**.

### Building on Windows

With Rust (`x86_64-pc-windows-msvc`), CMake, and Visual Studio Build Tools
(MSVC x64) installed:

1. Build the pinned static `llama.cpp` libraries (`llama.lib`, `ggml.lib`,
   `ggml-base.lib`, `ggml-cpu.lib`) into `build\llama-static\windows-x64`
   using the commit pinned in `tools/build_llama_static.sh` (see the
   `build-windows` job in `.github/workflows/release-linux-windows.yml`).
2. Package the standalone zip:

   ```powershell
   pwsh -File release\build_windows.ps1 -StaticLlamaDir "$PWD\build\llama-static\windows-x64"
   ```

This produces `build\dist\Zhiyin-<VERSION>-windows-x64.zip` and its `.sha256`,
verifying native asset magic headers and rejecting any Python or personal
files.

### Installing and uninstalling on Windows

Extract the zip and double-click `install.bat` (or run `install.ps1` from
PowerShell; it elevates via UAC automatically). The installer removes any
legacy 0.7.x `ZhiyinEngine` autorun entry or `server.py`, installs files to
`C:\Program Files\Zhiyin` (safely handling locked DLL replacement across
upgrades), and registers `bin\zhiyin_tsf.dll` with `regsvr32`. User data stays
in `%LOCALAPPDATA%\Zhiyin`.

To uninstall: run `C:\Program Files\Zhiyin\uninstall.bat` (or
`uninstall.ps1 -Purge` to also remove `%LOCALAPPDATA%\Zhiyin`).

---

## Building Linux & Windows releases on GitHub Actions

1. Pack the public v1.0 native runtime data once from a machine that has the
   exported native assets under `data/` (`lexicon.zylx`,
   `corpora/ptt/char3.zyng`, `models/zhiyin-2.1-motif-0.1b-q8_0.gguf`,
   `models/zhiyin-2.1-motif-0.1b-q8_0.ple_layer0.zyple`, `models/tokenizer.json`,
   `models/v03/`, `mcbopomofo/LICENSE.txt`):

   ```bash
   release/pack_data.sh
   ```

   Upload `build/dist/zhiyin-data-bundle.tar.gz` (for example as a GitHub
   Release asset) and record its URL and SHA-256.
2. Trigger **Build Linux & Windows Release Bundles**
   (`.github/workflows/release-linux-windows.yml`) via `workflow_dispatch`,
   passing `data_bundle_url`, `data_bundle_sha256`, and optionally
   `release_tag` (e.g. `v1.0.0`). Both jobs compile pinned static `llama.cpp` +
   Rust `zhiyin-core` + native frontends (zero Python) and upload the archives
   and `.sha256` checksums.

---

## iOS keyboard extension & host app

The iOS keyboard (`ime/ios/`) embeds `rust/zhiyin-core` + CPU-only static
`llama.cpp` inside the keyboard extension process (`ZhiyinCore.xcframework`)
with zero Python, no Metal/Accelerate, and `RequestsOpenAccess = false` (no
Full Access).

### Building and verifying on macOS with Xcode

Install Xcode (with iOS SDKs), Rust (`rustup`), CMake, and XcodeGen
(`brew install cmake xcodegen`):

```bash
tools/build_ios_xcframework.sh   # build/ios/ZhiyinCore.xcframework (ios-arm64 + ios-arm64-simulator)
tools/stage_ios_data.sh          # build/ios/ZhiyinData (auto-discovers build/native_models/ or data/)
DEVELOPMENT_TEAM=XXXXXXXXXX xcodegen generate --spec ime/ios/project.yml
open ime/ios/Zhiyin.xcodeproj
```

- `tools/build_ios_xcframework.sh` verifies every slice exports all `zy_*`
  symbols from `rust/zhiyin-core/include/zhiyin_core.h` and references no
  Metal, BLAS, or Accelerate symbols.
- `tools/stage_ios_data.sh` automatically discovers
  `build/native_models/{lexicon.zylx,char3.zyng,tone-30m-q8_0.gguf,tone-30m.zyple,tone-30m-tokenizer.json}`
  when present, falls back to `data/`, and honors `ZHIYIN_LEXICON`,
  `ZHIYIN_NGRAM`, `ZHIYIN_GGUF`, `ZHIYIN_PLE`, and `ZHIYIN_TOKENIZER` overrides.
- Verify Swift typechecking across both iOS SDKs and the off-queue engine
  wrapper tests before archiving:

```bash
ime/ios/typecheck.sh
python3 -m unittest tests/test_ios_keyboard.py -v
```

See `ime/ios/README.md` for device installation and TestFlight details.
