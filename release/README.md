# Releasing 知音

A release is a signed, notarized installer package,
`build/dist/Zhiyin-<version>.pkg`, for Apple silicon Macs on macOS 14 or later. It
installs `Zhiyin.app` to `/Library/Input Methods/` as a single-process native
input method with **zero Python, zero Unix socket, and zero background
LaunchAgent daemon**: the Swift frontend links `libzhiyin_core.a` + static
`llama.cpp` directly and ships the `ZYLX0001` mmap lexicon, `ZYNG0001` mmap
n-gram table, Q8_0 GGUF + `ZYPLE001` PLE sidecar + `tokenizer.json`, `v03`
models, and built-in domain packs. Input and ranking run entirely offline; only
the manual or opt-in daily update check contacts GitHub.
Releases are built on the maintainer's Mac, not in CI.

## One-time setup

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

   It asks for an app-specific password (appleid.apple.com → Sign-In and
   Security → App-Specific Passwords). Never put credentials in the
   repository.

3. **Rust & static `llama.cpp`.** Install Rust (`rustup`) and build the pinned
   static `llama.cpp` archives once:

   ```bash
   tools/build_llama_static.sh macos-metal
   ```

4. **Native runtime data**: `tools/fetch_data.sh` (lexicons, McBopomofo's
   license, the PTT tables), plus the exported native binary assets under
   `data/`: `lexicon.zylx` (`ZYLX0001`), `corpora/ptt/char3.zyng` (`ZYNG0001`),
   `models/zhiyin-2.1-motif-0.1b-q8_0.gguf`,
   `models/zhiyin-2.1-motif-0.1b-q8_0.ple_layer0.zyple` (`ZYPLE001`),
   `models/tokenizer.json`, and `models/v03/`.

## Publishing a new model

Only when the LM itself changes. Zhiyin 1 Motif 0.1B is the average of two
fine-tuning checkpoints of `colab/reranker_01b.py`:

```bash
.venv/bin/python tools/merge_checkpoints.py STEP3000_HF STEP74000_HF build/motif-bf16 --alpha 0.5
.venv/bin/python tools/quantize_mlx.py --model build/motif-bf16 --device gpu --force
```

then llama.cpp's `convert_hf_to_gguf.py build/motif-bf16 --outtype f16
--outfile data/models/zhiyin-1-motif-0.1b-f16.gguf` and `tools/quantize_gguf.py`,
which writes `data/models/zhiyin-1-motif-0.1b-q8_0.gguf` from it. The
converter does not know the pruned vocabulary's hash: force its
pre-tokenizer to `qwen2` (the vocabulary keeps Qwen's pre-tokenizer
unchanged), as `export_gguf_variants` in `colab/reranker_01b.py` does.
`tools/publish_hf.py --bf16-dir build/motif-bf16` uploads the three to
`mtmattqq/Zhiyin-1-Motif-0.1B` and tags the revision with the release
(`--source-ref`). When a new model ships, change that release tag in all
the places that name it as the Corresponding Source:
`release/MODEL_LICENSE.txt`, `release/THIRD_PARTY_NOTICES.md`, and
`tools/publish_hf.py`'s `--source-ref` and `--version-note` defaults.

## Building a release

```bash
echo 0.2.0 > release/VERSION     # or pass the version to release.sh
release/release.sh
```

runs the four steps below, each of which can also run alone, and prints the
`gh release create` command to publish the package; it does not publish.

| Script         | What it does                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `build_app.sh` | Builds `libzhiyin_core.a` (`--features zhiyin-lm/static-llama`), links the Swift binary (`arm64`, `-O`, Metal + Foundation + MetalKit + `-lc++`) against `libzhiyin_core.a` + static `llama.cpp`, and assembles `build/dist/Zhiyin.app` with zero Python and zero LaunchAgent daemon: `Info.plist`, `org.zhiyin.register.plist`, `packs/`, `data/` (`ZYLX0001`, `ZYNG0001`, GGUF, `ZYPLE001`, `tokenizer.json`, `v03`), licenses, and `uninstall.sh`. Fails if any Python/daemon file or `data/personal/` file leaks inside, if any binary header or `MIN_MACOS` check fails, or if `Zhiyin --status` fails. |
| `sign.sh`      | Signs any nested Mach-O files deepest first, then `Zhiyin.app`: Developer ID Application, hardened runtime, secure timestamp. Verifies with `codesign --verify --deep --strict`. |
| `pkg.sh`       | `pkgbuild` (not relocatable, to `/Library/Input Methods`, with `scripts/preinstall` and `scripts/postinstall`), then `productbuild` with arm64 and the minimum macOS required, signed with Developer ID Installer.                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `notarize.sh`  | `notarytool submit --wait` with the `zhiyin-notary` profile (printing Apple's log if rejected), `stapler staple`, `spctl -a -t install`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |

Before publishing, install the package on a user account that never ran a
development build, type a few words, and check
`~/Library/Application Support/Zhiyin/server.log` shows the LM and the
n-gram loaded.

## What the package does on install

- `preinstall` stops the input method (waiting briefly so native `Zhiyin`
  saves personal counts on `SIGTERM`), unloads and removes the obsolete 0.7.x
  LaunchAgent `/Library/LaunchAgents/org.zhiyin.engine.app.plist`, and stops
  any legacy 0.7.x Python daemons (`server.py` / `zhiyind`) and dev launchd
  agents while preserving `~/Library/Application Support/Zhiyin/{model.json,config.json,packs}`.
  Everything it does is logged to `/var/log/install.log`.
- The installer writes the new app into the old one (`BundleOverwriteAction`
  is empty in `pkg.sh`) and deletes the files the new version lacks. With
  `upgrade`, which 0.1.11 and earlier used, it moved the old app away first;
  macOS scanned the input methods in that gap (under a second) and removed
  知音 from the user's input sources at every update.
- `postinstall` ensures the obsolete 0.7.x LaunchAgent and stale `engine.sock`
  files are gone (no engine LaunchAgent is installed in v1.0), refreshes
  Launch Services, and loads a one-shot job in the user's session,
  `org.zhiyin.register` (`Contents/Resources/org.zhiyin.register.plist`). Its
  `Zhiyin --register-later` waits for `installd` to finish, clears HIToolbox's
  `AppleIntlFileCacheModificationDatePasteboard` cache and per-user
  `IntlDataCache*`, registers 知音 with TIS, restarts the input-menu agents,
  enables 知音 unless the user already has it, and starts the input method
  after the helper process exits.
- On macOS 26 enabling a third-party input source opens System Settings so
  the user can confirm adding 知音 (or add it under Input Sources -> `+` ->
  Traditional Chinese, which immediately lists 知音 without a logout).
- After an update, an app that was already open may still talk to the stopped
  input method and take no input until 知音 is selected again in it (or the
  app is restarted); the last page says that too.

On a Mac that also runs this repository: the installed app keeps its counts
in `~/Library/Application Support/Zhiyin/model.json`, not in the checkout's
`data/personal/model.json`. With sync on (`ime/sync.py`) both use the same
shared file. Otherwise, after installing, add the checkout's counts to the
app's with its own Python:

```bash
Z="/Library/Input Methods/Zhiyin.app/Contents/Resources"
"$Z/python/bin/python3" -I -B "$Z/engine/ime/settings.py" import-counts ~/path/to/checkout/data/personal/model.json
```

Do not copy the file into place by hand: the login agent has already started
the app's daemon by the end of the install, and it would write its own counts
over the copy when it next saves. `import-counts` stops the daemon first (it
saves), merges the two by the larger value of each count, and holds the
daemon's lock meanwhile.

The package and a development setup cannot run side by side: both front ends
share one daemon lock and socket, and the login agent `org.zhiyin.engine.app`
starts the app's daemon at every login, so whichever daemon starts first
serves both, with its own code and its own counts file. To go back to
development, run the app's `Contents/Resources/uninstall.sh` (it removes the
login agent and the app), then `ime/macos/build.sh`, the copy into
`~/Library/Input Methods/` and `ime/agent.sh install` (which refuses while
the app is installed). The next package install retires the development
setup again.

## Runtime layout

| Path in `Zhiyin.app/Contents/`        | What                                                                                                                                                                                                                  |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MacOS/Zhiyin`                        | Single-process native input method (Swift + `libzhiyin_core.a` + static `llama.cpp`). CLI modes: `--register`, `--register-later`, `--unregister`, `--status` (`ime/macos/Setup.swift`).                             |
| `Resources/packs/`                    | Optional built-in domain packs (`acg/`, `medical/`, `taiwan_local/`).                                                                                                                                                 |
| `Resources/data/`                     | `lexicon.zylx` (`ZYLX0001`), `corpora/ptt/char3.zyng` (`ZYNG0001`), `models/<model>.gguf`, `models/<model>.ple_layer0.zyple` (`ZYPLE001`), `models/tokenizer.json`, and `models/v03/`.                                |
| `Resources/org.zhiyin.register.plist` | The one-shot job postinstall loads to add 知音 to the input sources.                                                                                                                                                   |

The user's own files stay in `~/Library/Application Support/Zhiyin/`:
`model.json` (learned counts), `config.json` (settings), `packs/` (user domain
packs), and `ime_log.jsonl` only if the typing log is turned on. To inspect the
native bundle configuration, run:

```bash
"/Library/Input Methods/Zhiyin.app/Contents/MacOS/Zhiyin" --status
```

## Uninstalling

```bash
"/Library/Input Methods/Zhiyin.app/Contents/Resources/uninstall.sh" [--purge]
```

(also `release/uninstall.sh`). It also takes back the Accessibility permission
of 參考畫面上的字. It keeps `~/Library/Application Support/Zhiyin` unless
`--purge`, which also deletes the input menu's settings and a typing log kept
at a path of its own (`settings.py log PATH`) with its monthly files. A sync
folder is never touched: with sync on, the learned counts stay there.

## Linux & Windows standalone bundles

Linux (`x86_64`, IBus) and Windows (`x64`, PIME / TSF) use the same bundled
layout as macOS (`python/`, `engine/` with `BUNDLED`, `data/` with the Q8_0
GGUF model instead of MLX), built with `python-build-standalone` 3.12 and
pre-compiled `llama-cpp-python` CPU wheels so end users need no compiler or
Python setup:

- **Linux (`release/build_linux.sh`)**: produces
  `build/dist/zhiyin-<VERSION>-linux-x86_64.tar.gz` containing one-command
  `install.sh` (installs to `/opt/zhiyin`, registers `/usr/share/ibus/component/zhiyin.xml`,
  and enables `zhiyin-engine.service`) and `uninstall.sh [--purge]`.
- **Windows (`release/build_windows.ps1`)**: produces
  `build/dist/Zhiyin-<VERSION>-windows-x64.zip` containing double-clickable
  `install.bat` / `install.ps1` (installs to `C:\Program Files\Zhiyin`,
  registers 知音 in PIME, and adds the `ZhiyinEngine` login entry) and
  `uninstall.bat` / `uninstall.ps1 [-Purge]`.

### Building Linux & Windows releases on GitHub Actions

1. Pack the public runtime data once from a machine that has `data/` and
   `data/models/zhiyin-1-motif-0.1b-q8_0.gguf`:
   ```bash
   release/pack_data.sh
   ```
   Upload `build/dist/zhiyin-data-bundle.tar.gz` (for example to a dedicated
   GitHub Release asset) and note its URL and SHA-256.
2. Run the **Build Linux & Windows Release Bundles** workflow
   (`.github/workflows/release-linux-windows.yml`) via GitHub Actions
   `workflow_dispatch`, passing `data_bundle_url`, `data_bundle_sha256`, and
   optionally `release_tag` (e.g. `v0.1.11`) to attach both archives directly to
   the release.
