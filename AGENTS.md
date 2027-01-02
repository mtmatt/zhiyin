# AGENTS.md

Instructions for AI coding agents working in **知音 (Zhiyin)** — a Traditional Chinese (Taiwan) Zhuyin (Daqian) input method ranked by an on-device language model (`Zhiyin-2.1-Motif-0.1B` Metal / `Zhiyin-2.1-Tone-30M` CPU).

> Start unfamiliar tasks by reading [`docs/agents/onboard.md`](docs/agents/onboard.md).

## Architecture (v1.0 Native)

- **Shipped runtime is 100% native, single-process, zero-Python**:
  - `rust/zhiyin-core/` — core IME engine (lexicon, Zhuyin segmentation, `LmJoiner`, n-gram fusion, ranking, personal learning, domain packs, C ABI).
  - `rust/zhiyin-lm/` — native GGUF (`llama.cpp` static), `ZYPLE001` Layer-0 PLE, `ZYTOK001` ByteLevel BPE tokenizer, tree attention, token healing.
  - `ime/macos/` — Swift `InputMethodKit` app statically linked with `libzhiyin_core.a` + static `llama.cpp` (no daemon, no Unix socket, no LaunchAgent).
  - `ime/linux/native/` — native C IBus engine (`ibus-engine-zhiyin`) and C++20 Fcitx5 addon (`zhiyin.so`) dynamically linked against `libzhiyin_core.so`.
  - `ime/windows/native/` — native C++17 TSF COM DLL (`zhiyin_tsf.dll`, dynamically linked against `zhiyin_core.dll`).
- **Python stays dev/eval/tooling only**:
  - `zhiyin/engine/`, `zhiyin/lm.py`, `zhiyin/llama_lm.py` — Python reference engine used by `evals/`, `tools/`, and Rust-vs-Python parity tests.
  - `ime/{settings,sync,log_report,import_text}.py` — CLI maintenance scripts (pass `ZHIYIN_BUNDLED=1` to target `~/Library/Application Support/Zhiyin/`).

## Repository Map

| Path                | Role                                                                                                                                           |
| ------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `rust/zhiyin-core/` | Native engine, C ABI (`include/zhiyin_core.h`, `src/c_api.rs`), parity tests (`tests/`)                                                        |
| `rust/zhiyin-lm/`   | Native `llama.cpp` FFI, `ZYPLE001` PLE, `ZYTOK001` tokenizer, `NativeContextLM`                                                                |
| `ime/macos/`        | macOS Swift IME (`InputController.swift`, `EngineClient.swift`, `CandidatePanel.swift`, `ScreenReader.swift`)                                  |
| `ime/linux/native/` | Native C IBus + C++20 Fcitx5 frontends + `smoke_test.c`                                                                                        |
| `zhiyin/`           | Python reference engine (`zhiyin/engine/`), `char_ngram.py`, `collision_stats.py`, `lm.py`, `llama_lm.py`                                      |
| `tools/`            | Data fetchers, binary exporters (`export_*.py`), `build_llama_static.sh`, `supplement_words.txt`, `build_supplement_lexicon.py`                |
| `evals/`            | `ux_metrics.py`, `typing_eval.py`, `sentence_eval.py`, `rust_engine.py`                                                                        |
| `tests/`            | Python & Swift test suites (`unittest discover -s tests`)                                                                                      |
| `release/`          | macOS (`build_app.sh`, `sign.sh`, `pkg.sh`, `notarize.sh`), Linux (`build_linux.sh`), Windows (`build_windows.ps1`), `pack_data.sh`, `VERSION` |
| `packs/`            | Built-in optional domain packs (`acg`, `medical`, `taiwan_local`)                                                                              |
| `docs/`             | `development.md`, `evaluation.md`, `native_v1_rfc.md`, `agents/onboard.md`                                                                     |

## Non-Negotiable Rules

1. **Zero Python in shipped bundles**: Never add `.py` files, daemons, sockets, or LaunchAgents to macOS/Linux/Windows release bundles.
2. **Privacy (`data/personal/`)**: Never commit, log, or bundle anything from `data/personal/` (`model*.json`, `messages.jsonl`, `ime_log*.jsonl`). Never echo user-typed text in error messages or logs.
3. **Zero-copy `mmap` & memory discipline**: Runtime assets (`lexicon.zylx`, `char3.zyng`, `*.zyple`, `tokenizer.zytok`) are read-only `mmap`. Avoid eager JSON parsing, per-keystroke large heap churn, or unbounded caches; respect `low_memory` (`max_prefix_cache <= 64`) limits.
4. **C ABI contract**: `ZyEngine` is owned by a single serial worker thread; slow `zy_lm_create` / `zy_ngram_open` run off-queue and hand off ownership via `zy_engine_set_*`. Any `zhiyin_core.h` / `c_api.rs` change must stay in sync with `evals/rust_engine.py`, `ime/macos/`, `ime/linux/native/`, and `ime/windows/native/`.
5. **Rust/Python parity**: When changing shared tuning constants or candidate-generation rules in `rust/zhiyin-core/src/{tuning,candidates}.rs`, mirror them in `zhiyin/engine/{tuning,candidates}.py` unless intentionally Rust-only, and keep `candidates_parity`, `lexicon_parity`, and `ranking_parity` green.
6. **macOS bash 3.2 compatibility**: Shell scripts in `tools/`, `ime/macos/`, and `release/` must work on `/bin/bash` 3.2.57 with `set -euo pipefail`. Guard any potentially empty array with `${arr[@]+"${arr[@]}"}`.
7. **Benchmark ranking/search changes empirically**: Before keeping ranking, beam, or lexicon changes, evaluate on `evals/ux_metrics.py --set pub480 --styles tones,full,butlast,first --rust` (and check both Motif-0.1B and Tone-30M when relevant).

## Common Commands

```bash
# Fast Rust unit tests (~2s)
cargo test --manifest-path rust/Cargo.toml --lib

# Full Rust suite (unit + C ABI + Python parity tests)
cargo test --manifest-path rust/Cargo.toml

# Release cdylib for Python evals/rust_engine.py
cargo build --release --manifest-path rust/Cargo.toml -p zhiyin-core

# Python & Swift test suites
.venv/bin/python -m unittest discover -v -s tests

# Rebuild native macOS dev app & check discovered assets
ime/macos/build.sh
build/macos/Zhiyin.app/Contents/MacOS/Zhiyin --status

# Install or reload the dev build (macOS relaunches it on next use; no need to re-add it in System Settings)
pkill -x Zhiyin; rm -rf ~/Library/Input\ Methods/Zhiyin.app && cp -R build/macos/Zhiyin.app ~/Library/Input\ Methods/

# Accuracy & UX benchmark (Rust engine)
.venv/bin/python evals/ux_metrics.py --set pub480 --styles tones,full,butlast,first --rust \
  --rust-gguf build/native_models/motif-0.1b-q8_0.gguf \
  --rust-ple build/native_models/motif-0.1b.zyple \
  --rust-tokenizer build/native_models/motif-0.1b.zytok \
  --rust-lexicon build/native_models/lexicon.zylx \
  --rust-ngram build/native_models/char3.zyng

# Inspect live macOS IME memory footprint (Activity Monitor equivalent)
footprint -p $(pgrep -x Zhiyin)
```

## Working Notes

- **A parity test that skips still passes.** `candidates_parity` and `ranking_parity` need a Python environment (`.venv`, or `ZHIYIN_PYTHON`), `data/` (or `ZHIYIN_DATA`) and the Python-side `data/corpora/ptt/char3.pkl`. Without them they print `skipped: …` and pass. The `data-v6` bundle has no `char3.pkl`, so they skip even with it unpacked. Run them with `-- --nocapture` to see whether they ran.
- **Swift tests** are `tests/<Name>Test.swift`. Each is compiled with `swiftc` by its `tests/test_*.py` runner, together with that runner's `sources` list of `ime/macos/` files. A new Swift source file goes into every runner's `sources`, the `swiftc` line of `ime/macos/build.sh`, and that of `release/build_app.sh`.
- **Tests that need `llama_cpp`** (`zhiyin/llama_lm.py`) skip on macOS, where `requirements.txt` does not install it.
- **macOS menu**: InputMethodKit does not dispatch submenu items, so every window opens from the one top-level `知音設定…` item (`CandidatePanel.swift`).
- **macOS paths**: `EngineClient.swift` resolves every path. A `ZHIYIN_*` environment variable (`ZHIYIN_DATA`, `ZHIYIN_PERSONAL_DIR`, `ZHIYIN_NO_LM`, …) comes first, then the Info.plist keys that `ime/macos/build.sh` fills with the checkout's `data/` and `packs/`.
- **Refactors** must not change a single ranking: `evals/engine_trace.py record` before and after the change, then `compare` the two (`--rust` for the native engine).
- **llama.cpp pin**: `rust/zhiyin-lm/src/llama_sys.rs` binds the C ABI of llama.cpp `f5e6915` (the one llama-cpp-python 0.3.38 vendors) by hand. Moving `LLAMA_COMMIT` in `tools/build_llama_static.sh` means checking every binding.

## Conventions

- Commit subjects are one imperative English line, with no Conventional Commits prefix.
- `README.md` and `docs/` are in Traditional Chinese (Taiwan). `AGENTS.md`, `docs/agents/`, `ime/README.md` and `release/README.md` are in English. Issue and PR discussion is in Traditional Chinese.
