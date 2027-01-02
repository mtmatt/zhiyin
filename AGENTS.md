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
