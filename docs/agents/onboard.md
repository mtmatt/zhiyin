# Agent Onboarding Guide — 知音 (Zhiyin)

This document gives coding agents the architectural context, file layout, invariants, testing workflow, and gotchas needed to work safely and productively in `zhiyin`.

---

## 1. System Architecture

Since **v1.0.0**, 知音 is a **single-process native input method** with zero Python runtime and zero background daemon.

```text
Keystroke (macOS Swift IMK / Linux C IBus / Linux C++20 Fcitx5 / Windows C++17 TSF)
   │
   ▼  C ABI (rust/zhiyin-core/include/zhiyin_core.h) — single serial worker thread
Engine (rust/zhiyin-core/src/engine.rs)
   ├── CandidateSearch (candidates.rs)
   │     ├── Lexicon (lexicon.rs, ZYLX0001 v2 mmap + personal/pack overlays)
   │     ├── LmJoiner (joining.rs):
   │     │     ├── dag_join()  — toneless whole-syllable phonetic DAG (baked WholeSyllableIndex)
   │     │     └── join()      — toned / abbreviated / mixed beam search (beam 8/8; pure first-symbol 16/16)
   │     │     (both share NextToken with cross-word BPE merge healing for single-token words)
   │     ├── CharNgram lattices (char_ngram.rs, ZYNG0001 mmap)
   │     └── Swaps / fuzzy / English / mixed code-switching / screen & copied word boosts
   ├── Ranking (ranking.rs, ranking/{homophones,rescue}.rs)
   │     ├── NativeContextLM (rust/zhiyin-lm/src/context_lm.rs)
   │     │     ├── LlamaBackend (llama.cpp static, Metal on macOS Motif / CPU on Tone & Linux)
   │     │     ├── Layer-0 PLE (ple.rs, ZYPLE001 mmap INT8 hash table)
   │     │     ├── BpeTokenizer (tokenizer.rs, ZYTOK001 mmap + sorted merges table)
   │     │     └── Tree-attention eval_tree_f16 + lp_pool f16 slab recycling + BPE_TOKEN_HEALING
   │     ├── NgramFusion (ngram.rs) + TypingModel (typing_model.rs, flat ReadingPrior)
   │     ├── PersonalModel (personal.rs) + V03Ranker (v03_ranker.rs, LightGBM monotone reranker)
   │     └── homophone_polish + single_char_polish
   └── Session & Learning (session.rs, personal.rs, engine/typing_log.rs, engine/user_words.rs)
```

### Startup & Threading Model (RFC §7.3–7.4)

1. `zy_engine_create` opens only the read-only mmap lexicon (`< 20 ms`, `~2.5–4.5 MiB` dirty) so typing works immediately by frequency.
2. Slow resources are opened **off the serial engine thread** via `zy_ngram_open` and `zy_lm_create`, then handed to the engine on the serial thread via `zy_engine_set_ngram` and `zy_engine_set_lm`.
3. Every call taking a non-NULL `ZyEngine *` (including `zy_engine_last_error(eng)`) must run on the single thread owning `ZyEngine`; only `zy_api_version`, `zy_engine_default_config`, `zy_engine_last_error(NULL)`, `zy_lm_create`/`zy_lm_destroy`, and `zy_ngram_open`/`zy_ngram_destroy` may run off-queue. (`ZyRankResult` is engine-owned and remains valid until the next `zy_engine_*` call.)
4. All C ABI entry points wrap execution in `catch_unwind`; a panicking LM degrades the engine gracefully to frequency-only ranking rather than crashing the host app or input method.

### Screen Context Into LM (A2 Safeguard)

- Opt-in on macOS via the input menu (**參考畫面上的字** / `ScreenReader.swift`, Accessibility permission required).
- `InputController.swift` triggers `ScreenReader.messageStarts` and sends `focus_empty` on `activateServer` (when ScreenReader is enabled and focus enters a blank field, clearing previous-field context without unlearning commits so the async read preloads immediately) and triggers `ScreenReader.messageStarts` on first keystroke in a blank field.
- In `rust/zhiyin-core/src/engine.rs`, `lm_screen_prefix` preloads the last `screen_lm_chars` (default `200`) chars into the LM KV cache **only when**:
  1. The input box context is empty (`context.trim().is_empty()`), AND
  2. The screen tail contains at least `screen_lm_min_cjk` (`8`) CJK characters AND `>= screen_lm_min_cjk_ratio` (`0.25`) CJK density (preventing code, logs, URLs, or UI chrome from polluting Chinese ranking).
- Subsequent commits in that box call `feed_text` incrementally (zero re-prefill); switching to a non-empty box drops the screen prefix cleanly.

---

## 2. Binary Formats & Runtime Data

`build/` and most of `data/` are local/untracked (git-excluded; small v0.3 ranker files under `data/models/v03/` are tracked). Runtime assets live in `data/` (for dev/eval) and short-named exports live in `build/native_models/`:

| Format        | Magic           | File               | Producer                           | Notes                                                                             |
| ------------- | --------------- | ------------------ | ---------------------------------- | --------------------------------------------------------------------------------- |
| Lexicon       | `ZYLX0001` (v2) | `lexicon.zylx`     | `tools/export_lexicon.py`          | Base lexicon + baked `WholeSyllableIndex`; backward-compatible with v1            |
| Char 3-gram   | `ZYNG0001`      | `char3.zyng`       | `tools/export_core_data.py`        | PTT character 3-gram table for lattice + fusion                                   |
| Layer-0 PLE   | `ZYPLE001`      | `*.zyple`          | `tools/export_ple_native.py`       | Interleaved INT8 hash-table embeddings (`n_heads=8`, 262,144 rows)                |
| Tokenizer     | `ZYTOK001`      | `*.zytok`          | `tools/export_tokenizer_native.py` | Flat mmap ByteLevel BPE table; sorted `merges` supports O(log N) `merged_token()` |
| GGUF Backbone | `GGUF`          | `*-q8_0.gguf`      | `tools/export_zhiyin2_gguf.py`     | `Zhiyin-2.1-Motif-0.1B` (106 MiB) or `Zhiyin-2.1-Tone-30M` (32 MiB)               |
| v0.3 Ranker   | —               | `data/models/v03/` | `tools/train_v03_local_mlx.py`     | `a0829_monotone_lgbm.txt` + `a0572_dirichlet_channel.npz`                         |

### Getting Runtime Data Quickly

- **Fast path (native dev/test without running hours of corpus prep)**: download `zhiyin-data-bundle.tar.gz` from the latest `data-v*` pre-release (currently `data-v6`) and unpack it into the repo root (`tar -xzf zhiyin-data-bundle.tar.gz -C .`).
- **Full path (corpus prep, evals, lexicon rebuild)**: run `tools/fetch_data.sh`, then export binary assets (see `release/README.md#exporting-native-runtime-assets`).
- **Supplement lexicon**: curated modern Taiwan / idiom / AI / dev / quant entries live in `tools/supplement_words.txt`. Run:
  ```bash
  .venv/bin/python tools/build_supplement_lexicon.py --mine --max-mined 1500 --export build/native_models/lexicon.zylx
  ```
  to merge into `data/corpora/domain/{lexicon.txt,counts.occ}` and rebuild `lexicon.zylx` v2.

### Static `llama.cpp`

`tools/build_llama_static.sh` fetches a pinned `llama.cpp` commit, patches in `-DZHIYIN_MINIMAL_VOCAB=1` (skips unused C++ vocab strings/merges, saving ~6–7 MiB dirty heap) and on-demand Metal backend registration (Tone CPU never loads Metal), and outputs static archives to `build/llama-static/<target>/`:

- `tools/build_llama_static.sh macos-metal` — macOS arm64 static libs (Metal + CPU)
- `tools/build_llama_static.sh linux-x64` — Linux x86_64 PIC static libs (CPU-only)

---

## 3. Memory & Latency Targets

Measured on Apple Silicon (30-sentence real typing, 1,236 keys):

| Mode                               |  Idle `phys_footprint` |  Typing peak |      Cold start to LM |
| ---------------------------------- | ---------------------: | -----------: | --------------------: |
| Motif-0.1B (Metal, default)        |               ~120 MiB | ~163–171 MiB | ~0.46 s (warm shader) |
| Tone-30M (CPU, default)            |                ~95 MiB |      ~95 MiB |                ~0.2 s |
| Tone-30M (CPU, `low_memory: true`) | ~57 MiB (40 MiB dirty) |      ~57 MiB |                ~0.2 s |

`low_memory` (`"low_memory": true` in `~/Library/Application Support/Zhiyin/config.json` or `ZHIYIN_LOW_MEMORY=1`) sets `max_prefix_cache = 64`, shrinks KV/batch to `(n_ctx=256, max_seq=17)`, skips `/usr/share/dict/words`, and tightens internal memo caps (`256`–`512`) with zero Chinese accuracy loss.

---

## 4. Where to Make Common Changes

| Task                                         | Primary files                                                                                                                                              |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Tuning constants / overrides                 | `rust/zhiyin-core/src/tuning.rs` (+ mirror in `zhiyin/engine/tuning.py`)                                                                                   |
| Candidate generation / beam width            | `rust/zhiyin-core/src/candidates.rs` (+ `zhiyin/engine/candidates.py`)                                                                                     |
| LM beam search / DAG / BPE merge healing     | `rust/zhiyin-core/src/joining.rs`, `rust/zhiyin-core/src/joining/index.rs`                                                                                 |
| Ranking / homophone polish / rescues         | `rust/zhiyin-core/src/ranking.rs`, `rust/zhiyin-core/src/ranking/{homophones,rescue}.rs`                                                                   |
| LM KV cache / tree eval / token healing      | `rust/zhiyin-lm/src/context_lm.rs`, `rust/zhiyin-lm/src/backend.rs`                                                                                        |
| Tokenizer / `ZYTOK001` / `merged_token`      | `rust/zhiyin-lm/src/tokenizer.rs`, `rust/zhiyin-lm/src/split.rs`                                                                                           |
| Engine lifecycle / screen LM context / C ABI | `rust/zhiyin-core/src/engine.rs`, `rust/zhiyin-core/src/c_api.rs`, `rust/zhiyin-core/include/zhiyin_core.h`                                                |
| macOS UI / shortcuts / settings / panel      | `ime/macos/{InputController,CandidatePanel,Setup,EngineClient,ScreenReader}.swift` (preferences UI in `CandidatePanel.swift`, onboarding in `Setup.swift`) |
| Linux native IBus & Fcitx5                   | `ime/linux/native/{ibus_zhiyin.c,fcitx5_zhiyin.cpp,zhiyin_dachen.h,smoke_test.c}`                                                                          |
| Supplement vocabulary                        | `tools/supplement_words.txt`, `tools/build_supplement_lexicon.py`                                                                                          |

---

## 5. Testing & Evaluation Matrix

1. **Fast Rust unit tests** (`~1–2 s`):
   ```bash
   cargo test --manifest-path rust/Cargo.toml --lib
   ```
2. **Full Rust suite including C ABI & Python parity** (`~60 s`, requires `data/` for parity tests):
   ```bash
   cargo test --manifest-path rust/Cargo.toml
   ```
   - `c_abi` compiles `zhiyin_core.h` with `cc` and checks struct layout, constants, and exported symbols.
   - `candidates_parity`, `lexicon_parity`, and `ranking_parity` diff Rust against `zhiyin/engine/`.
3. **Python & Swift tests**:
   ```bash
   .venv/bin/python -m unittest discover -v -s tests
   ```
   - Includes `test_rust_engine.py` (ctypes vs C header check), `test_engine_client.py` (Swift typecheck & C ABI lifecycle), `test_input_preferences.py`, `test_candidate_panel.py`, `test_screen_text.py`, `test_native_lm_parity.py` (2,190-sentence tokenizer parity + PLE + tree attention).
4. **Accuracy / UX evaluation** (always rebuild release `zhiyin-core` first!):
   ```bash
   cargo build --release --manifest-path rust/Cargo.toml -p zhiyin-core
   .venv/bin/python evals/ux_metrics.py --set pub480 --styles tones,full,butlast,first --rust \
     --rust-gguf build/native_models/motif-0.1b-q8_0.gguf \
     --rust-ple build/native_models/motif-0.1b.zyple \
     --rust-tokenizer build/native_models/motif-0.1b.zytok \
     --rust-lexicon build/native_models/lexicon.zylx \
     --rust-ngram build/native_models/char3.zyng
   ```
   For Tone-30M CPU, swap the `--rust-gguf`/`--rust-ple`/`--rust-tokenizer` paths to `tone-30m*` and pass `--rust-backend cpu`.

---

## 6. Release & Packaging Workflow

### macOS (Motif-0.1B & Tone-30M signed + notarized `.pkg`)

1. Set version in `release/VERSION` (or pass `VERSION` explicitly as `$1`).
2. Build, sign (`Developer ID Application`), package (`Developer ID Installer`), and notarize (`notarytool` profile `zhiyin-notary`):
   ```bash
   # Tone-30M (CPU)
   GGUF_MODEL_NAME=zhiyin-2.1-tone-30m-q8_0.gguf release/build_app.sh 1.0.0
   release/sign.sh
   release/pkg.sh build/dist/Zhiyin.app build/dist/Zhiyin-1.0.0-tone.pkg
   release/notarize.sh build/dist/Zhiyin-1.0.0-tone.pkg

   # Motif-0.1B (Metal)
   release/build_app.sh 1.0.0
   release/sign.sh
   release/pkg.sh build/dist/Zhiyin.app build/dist/Zhiyin-1.0.0-motif.pkg
   release/notarize.sh build/dist/Zhiyin-1.0.0-motif.pkg
   ```
3. Generate `.sha256` files, push tag `v<VERSION>`, publish GitHub Release, and update `mtmatt/homebrew-tap` (`Casks/zhiyin.rb`, `Casks/zhiyin-tone.rb`).

### Linux x86_64 (Native IBus + Fcitx5 via GitHub Actions)

1. Pack the v1.0 runtime data bundle via `release/pack_data.sh` and upload to a `data-v<N>` pre-release.
2. Dispatch `.github/workflows/release-linux-windows.yml` with `version`, `data_bundle_url`, `data_bundle_sha256`, `release_tag`, and `build_windows=false` (or `true` for Windows). The workflow builds `libzhiyin_core.so`, `ibus-engine-zhiyin`, `fcitx5/zhiyin.so`, runs isolated `env -i` `zhiyin-smoke-test`, and uploads `zhiyin-<VERSION>-linux-x86_64.tar.gz` + `.sha256` directly to the release.

---

## 7. Known Pitfalls & Gotchas

- **Cross-word BPE merge healing (`joining.rs`)**:
  - Guard `merge_steps` with `!(lm.tail_heal_active() && lm.healed_cand(text).0)` — when the prefix merged with the context tail, `score_cached` used `EvalBase::Prev`, so subtracting `EvalBase::Current` log-probs would double-count and falsely spike scores.
  - Restrict merge healing to **single-token** next words (`first.shared.is_none()`); applying it to multi-token words (e.g. `決心 = [決, 心]` after `不`) falsely inflates them in pure first-symbol (`first`) mode.
- **macOS `/bin/bash` 3.2 + `set -u`**: Empty arrays expand as unbound variables; always write `${arr[@]+"${arr[@]}"}`.
- **Ubuntu `libibus-1.0-dev` headers**: Do not use `G_DECLARE_FINAL_TYPE(..., IBusEngine)` in `ibus_zhiyin.c` because Ubuntu's IBus headers omit `G_DEFINE_AUTOPTR_CLEANUP_FUNC(IBusEngine, ...)`. Use classic GObject type macros + `G_DEFINE_TYPE`.
- **Python CLI scripts vs native app paths**: `ime/{settings,sync,log_report,import_text}.py` default to `data/personal/` in a checkout. Always set `ZHIYIN_BUNDLED=1` to operate on `~/Library/Application Support/Zhiyin/`, and quit `Zhiyin` (`pkill -x Zhiyin`) before mutating `model.json` so in-memory max-merge saves don't resurrect deleted counts.
- **Two `Zhiyin.app` copies**: Never install both `/Library/Input Methods/Zhiyin.app` (pkg) and `~/Library/Input Methods/Zhiyin.app` (dev build) simultaneously; both share bundle ID `org.zhiyin.inputmethod.Zhiyin`.
- **Disk usage in Rust debug builds**: `rust/Cargo.toml` sets `debug = "line-tables-only"` and `[profile.dev.package."*"] debug = false` to keep `rust/target/debug` ~680 MiB instead of >3 GiB.
