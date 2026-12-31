# Releasing 知音

A release is a signed, notarized installer package,
`build/dist/Zhiyin-<version>.pkg`, for Apple silicon Macs on macOS 14 or later. It
installs `Zhiyin.app` to `/Library/Input Methods/` with everything it runs:
its own Python, the packages in `requirements-runtime.txt`, the lexicons, the
PTT n-gram table and the LM already quantized. Input and ranking run entirely
offline; only the manual or opt-in daily update check contacts GitHub.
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

3. **Python.** In `build_app.sh`, set `PYTHON_URL` to a
   [python-build-standalone](https://github.com/astral-sh/python-build-standalone/releases)
   build of CPython 3.12, `cpython-3.12.*-aarch64-apple-darwin-install_only_stripped.tar.gz`,
   and `PYTHON_SHA256` to its hash from that release's `SHA256SUMS`. The build
   stops until both are set, and checks the download against the hash.
4. **uv** (`brew install uv`), which installs the pinned wheels.
5. **Data**: `tools/fetch_data.sh` (lexicons, McBopomofo's license, the
   PTT tables), then the quantized LM:

   ```bash
   .venv/bin/python tools/quantize_mlx.py --device gpu
   ```

   It writes `data/models/zhiyin-1-motif-0.1b-mlx-8bit/` from the bf16
   weights of `mtmattqq/Zhiyin-1-Motif-0.1B` and checks the saved weights are
   exactly those the daemon makes when it quantizes at load time. On the GPU
   it gives the 8-bit weights the evaluation ran, which the Hugging Face
   repository also keeps in `mlx-8bit/`; on the CPU (the default, for when
   the GPU is busy) a few weights round differently.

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
| `build_app.sh` | Builds the Swift binary (arm64, `-O`) and assembles `build/dist/Zhiyin.app`: Info.plist without `ZhiyinServerCommand` and with the version, Python with the pinned wheels (pruned, bytecode precompiled; the download and the wheels cached in `build/cache/`), the engine, the data, the licenses, `uninstall.sh`. Fails if a wheel or binary needs a newer macOS than `MIN_MACOS` (default 14.0; mlx has no macOS 13 wheels), if anything installed is not pinned, or if any file of `data/personal/` ended up inside. Ends with a smoke test of the bundled engine and of `ime/server.py`, `sync.py` and `settings.py` starting (CPU only). |
| `sign.sh`      | Signs every Mach-O file inside the app, deepest first, then the app: Developer ID Application, hardened runtime, secure timestamp; the Python executables (`python3.12`, and its copy `zhiyind` as `org.zhiyin.inputmethod.zhiyind`) with `python.entitlements` (see the comments there). Verifies with `codesign --verify --deep --strict`.                                                                                                                                                                                                                                                                                                   |
| `pkg.sh`       | `pkgbuild` (not relocatable, to `/Library/Input Methods`, with `scripts/preinstall` and `scripts/postinstall`), then `productbuild` with arm64 and the minimum macOS required, signed with Developer ID Installer.                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `notarize.sh`  | `notarytool submit --wait` with the `zhiyin-notary` profile (printing Apple's log if rejected), `stapler staple`, `spctl -a -t install`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |

Before publishing, install the package on a user account that never ran a
development build, type a few words, and check
`~/Library/Application Support/Zhiyin/server.log` shows the LM and the
n-gram loaded.

## What the package does on install

- `preinstall` stops the input method and the app's ranking daemon. For the
  user at the console it also retires a development setup from this
  repository: the launchd agents `org.zhiyin.engine` and
  `org.bestjuein.engine` (stopped, plists removed), development daemons, and
  the copies `~/Library/Input Methods/Zhiyin.app` and `Shouma.app`.
  Everything it does is logged to `/var/log/install.log`.
- The installer writes the new app into the old one (`BundleOverwriteAction`
  is empty in `pkg.sh`) and deletes the files the new version lacks. With
  `upgrade`, which 0.1.11 and earlier used, it moved the old app away first;
  macOS scanned the input methods in that gap (under a second) and removed
  知音 from the user's input sources at every update.
- `postinstall` installs the login agent
  `/Library/LaunchAgents/org.zhiyin.engine.app.plist` (from the app's
  Resources), which starts the ranking daemon at every user's login, and
  loads it for the console user. macOS shows a notification that 知音 added
  a background item. (The app registering its own agent with SMAppService
  answered "not found" for an app in `/Library/Input Methods`.) It clears
  the user's `com.apple.IntlDataCache*` files, refreshes `TextInputMenuAgent`
  and `TextInputSwitcher`, and loads a one-shot job in the user's session,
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

| Path in `Zhiyin.app/Contents/`          | What                                                                                                                                                                                                                                                                                  |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MacOS/Zhiyin`                          | The input method. `--register-later`, `--unregister`, `--run-daemon` run the installer's, the uninstaller's and the login agent's jobs instead, and `--register` the installer's at once, by hand (`ime/macos/Setup.swift`).                                                          |
| `Resources/python/`                     | CPython 3.12 and the runtime packages. The daemon runs as `bin/zhiyind -I -B engine/ime/server.py` (`zhiyind` is a copy of `python3.12`, so Activity Monitor shows the daemon by name), with `ZHIYIN_BUNDLED=1`, `ZHIYIN_DATA=Resources/data` and `HF_HUB_OFFLINE=1`.                 |
| `Resources/engine/`                     | The checkout's layout: `zhiyin/engine/`, `zhiyin/lm.py`, `zhiyin/char_ngram.py`, `zhiyin/collision_stats.py`, `zhiyin/platforms.py`, `ime/server.py`, `ime/sync.py`, `ime/settings.py`, the domain packs in `packs/`, and the `BUNDLED` mark beside `zhiyin/` (see `engine.BUNDLED`). |
| `Resources/data/`                       | McBopomofo, the PTT lexicon, counts and n-gram table, `models/zhiyin-1-motif-0.1b-mlx-8bit/`.                                                                                                                                                                                         |
| `Resources/org.zhiyin.engine.app.plist` | The login agent, which postinstall copies to `/Library/LaunchAgents/`.                                                                                                                                                                                                                |
| `Resources/org.zhiyin.register.plist`   | The one-shot job postinstall loads to add 知音 to the input sources.                                                                                                                                                                                                                  |

The user's own files stay in `~/Library/Application Support/Zhiyin/`:
`model.json` (learned counts), `config.json` (settings), `server.log`, the
socket, and `ime_log.jsonl` only if the typing log is turned on. The bundled
tools run like this:

```bash
Z="/Library/Input Methods/Zhiyin.app/Contents/Resources"
"$Z/python/bin/python3" -I -B "$Z/engine/ime/settings.py" status
"$Z/python/bin/python3" -I -B "$Z/engine/ime/sync.py" enable ~/Library/Mobile\ Documents/com~apple~CloudDocs/Zhiyin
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
