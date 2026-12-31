# Zhiyin v1.0 M1 macOS Backend Benchmark (CPU vs Metal with Real Layer-0 PLE)

Date: 2026-12-31
RFC Reference: `docs/native_v1_rfc.md` sections 4, 7.2, and 8 (M1)
Binary: `rust/zhiyin-lm/target/release/zhiyin-lm-bench` (zero Python, native Rust + `libllama` C-ABI)

## 1. Environment and Methodology

- Hardware: Apple M4 Pro, 24 GiB unified memory, macOS 26.3.1 (arm64).
- Models: `Zhiyin-2.1-Tone-30M` (Q8_0 GGUF, 31.57 MiB + `ZYPLE001` 36.23 MiB) and `Zhiyin-2.1-Motif-0.1B` (Q8_0 GGUF, 105.83 MiB + `ZYPLE001` 52.53 MiB), with real interleaved-row Layer-0 PLE (`llama_batch.embd`) enabled on every evaluation.
- Context: 128-token Traditional Chinese prompt (EOS sink + 127 tokens), `n_ctx = 256`, `n_threads = 4`.
- Isolation: Each `(model, backend)` pair ran in a fresh OS process to isolate `task_info(TASK_VM_INFO)` (`phys_footprint`, `resident_size`) and `proc_pid_rusage(RUSAGE_INFO_V4)` lifetime peak (`ri_lifetime_max_phys_footprint`).
- CPU-only isolation: `BackendMode::Cpu` sets `GGML_METAL_DEVICES=none`, `n_gpu_layers=0`, `use_extra_bufts=false`, `load_mode=LLAMA_LOAD_MODE_MMAP`, `offload_kqv=false`, `op_offload=false`, and an empty device list so `ggml-metal` is never initialized and trunk/PLE weights stay clean read-only `mmap`.
- Latency protocol (RFC Appendix): realistic multi-branch candidate tries of 1, 8, 16, and 64 nodes; 3 rounds x 20 runs (dropping first 4 warmup runs) with 150 ms typing interval (reporting median-of-rounds p50 and p95), plus 60-run burst p50 (3 ms interval) and 16-node `EvalBase::Prev` (`BPE_TOKEN_HEALING`) p50.

## 2. Memory Footprint (`phys_footprint`, Peak, and RSS)

All values in MiB (`max_seq = 65` so 64-node trees run in one batch; empty process start = `1.13 MiB`):

| Model & Mode | Idle Loaded (`phys_fp`) | After 128-tok Ctx | 1 Node (`phys_fp`) | 8 Nodes (`phys_fp`) | 16 Nodes (`phys_fp`) | 64 Nodes (`phys_fp`) | Lifetime Peak (`phys_fp`) | 16-Node RSS (incl. clean mmap) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tone-30M Q8_0 CPU + PLE | 31.88 | 40.83 | 40.92 | 41.30 | 43.19 | 110.45* | 112.75* | 101.33 |
| Tone-30M Q8_0 Metal + PLE | 141.30 | 149.61 | 150.58 | 151.88 | 153.89 | 169.53 | 169.56 | 145.58 |
| Motif-0.1B Q8_0 CPU + PLE | 37.30 | 54.70 | 54.78 | 54.91 | 56.08 | 172.92* | 173.05* | 154.70 |
| Motif-0.1B Q8_0 Metal + PLE | 141.74 | 151.89 | 152.92 | 153.44 | 154.74 | 172.49 | 172.67 | 251.17 |

*Note on 64-node CPU footprint spike: The `libllama.dylib` used for M1 dynamic verification is built with `libggml-blas` (Apple Accelerate) enabled. At `n_tokens >= 32`, `ggml-blas` allocates a persistent dirty scratch buffer (+67 MiB on Tone-30M, +117 MiB on Motif-0.1B). Confirming this, running with `--max-seq 17` (16-node IME keystroke budget, staying below the BLAS threshold) reduces CPU footprint to:

| Model (CPU + PLE, `max_seq = 17`) | Idle Loaded (`phys_fp`) | After 128-tok Ctx | 16 Nodes (`phys_fp`) | Lifetime Peak (`phys_fp`) | 16-Node RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tone-30M Q8_0 CPU + PLE | 26.66 | 28.39 | 35.48 | 35.75 | 72.69 |
| Motif-0.1B Q8_0 CPU + PLE | 33.17 | 35.75 | 40.31 | 40.61 | 151.28 |

Clean `mmap` verification: On `Motif-0.1B` CPU (`max_seq = 17`), total mapped weight files are 158.4 MiB (105.8 MiB GGUF + 52.5 MiB `ZYPLE001`) and RSS reaches 151.3 MiB, while `phys_footprint` stays at `40.31 MiB` (and drops further once M3 removes llama.cpp's duplicate ~11 MiB internal vocab table and compiles without `ggml-blas`). On macOS, `madvise(MADV_DONTNEED)` marks clean PLE pages evictable under memory pressure without immediately zeroing RSS when RAM is plentiful, matching RFC section 4.5.

## 3. Tree-Attention Latency (with Real Layer-0 PLE)

Typing-paced (150 ms interval, 3 rounds x 20 runs) p50 / p95 and burst (3 ms interval) p50 in milliseconds (`max_seq = 65`):

| Model & Mode | Cold Load (ms) | 128-tok Ctx (ms) | 1 Node p50 / p95 | 8 Nodes p50 / p95 | 16 Nodes p50 / p95 | 64 Nodes p50 / p95 | Burst 16 / 64 p50 | `Prev` 16-Node p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tone-30M CPU + PLE | 91.6 | 76.2 | 0.83 / 1.18 | 3.07 / 3.24 | 6.94 / 15.03 | 20.64 / 26.96 | 4.35 / 19.83 | 4.34 |
| Tone-30M Metal + PLE | 10,162* / ~150 | 153.5 | 3.61 / 3.68 | 4.39 / 4.50 | 6.50 / 6.86 | 16.87 / 17.27 | 6.09 / 12.35 | 6.17 |
| Motif-0.1B CPU + PLE | 148.1 | 147.6 | 2.23 / 3.08 | 10.83 / 14.14 | 18.34 / 19.33 | 36.69 / 41.59 | 11.93 / 48.84 | 10.31 |
| Motif-0.1B Metal + PLE | 168.8 | 103.7 | 5.54 / 5.62 | 7.41 / 7.48 | 11.20 / 11.28 | 23.63 / 24.86 | 7.22 / 16.90 | 6.94 |

*Metal cold load takes ~10.2 s once when macOS compiles the embedded ggml Metal shader cache for the first time, then drops to ~169 ms on warm launches (as seen in the subsequent Motif-0.1B Metal run).

## 4. Parity Verification Summary

Verified via `tests/test_native_lm_parity.py` and `cargo kani`:

- Native Rust BPE Tokenizer (`rust/zhiyin-lm/src/tokenizer.rs`): **2,190 / 2,190 (100.00%)** exact token-ID match vs Python `tokenizers` across Traditional Chinese, ASCII/mixed, whitespace, punctuation, emoji, and `<|commit|>`.
- Interleaved `ZYPLE001` Layer-0 PLE (`rust/zhiyin-lm/src/ple.rs`): `max_abs_diff = 2.98e-08` on both Tone-30M and Motif-0.1B vs `zhiyin/llama_lm.py` (limit: `< 1e-4`).
- Kani Formal Verification (`ple.rs`): 3 / 3 proof harnesses PASS (`proof_parse_header_never_panics`, `proof_row_offset_bounds_and_no_overflow`, `proof_hash_buckets_always_in_bounds`) with 0 failures.
- Tree-Attention + `BPE_TOKEN_HEALING` (`EvalBase::Prev`) vs `zhiyin/llama_lm.py`:
  - Tone-30M: **29 / 29 (100%)** top-10 exact match, `max_top10_lp_diff = 0.00350` (`< 0.01`), `max_tree_score_diff = 0.00233`, `prev_base_diff = 0.00155`.
  - Motif-0.1B: **29 / 29 (100%)** top-10 exact match, `max_top10_lp_diff = 0.00364` (`< 0.01`), `max_tree_score_diff = 0.00303`, `prev_base_diff = 0.00167`.

## 5. macOS Default Backend Recommendation

1. **Default for Apple Silicon macOS (`Motif-0.1B`): `llama.cpp Metal` (`BackendMode::Metal`).**
   - Meets RFC M3 GPU memory targets with wide headroom: `141.7 MiB` idle (`< 200 MiB` target) and `172.7 MiB` lifetime peak at 64 nodes (`< 280 MiB` target), down **4.5x** from the 0.7.1 Python + MLX peak (`774 MiB`).
   - Consistently faster and far lower variance (p95 close to p50) across realistic IME tree sizes: at 8–16 nodes (`PREFIX_BUDGET = 12`), Motif Metal delivers `7.4–11.2 ms` p50 (`7.5–11.3 ms` p95) vs CPU `10.8–18.3 ms` p50 (`14.1–19.3 ms` p95); at 64-node full-sentence evaluation, Metal finishes in `23.6 ms` p50 / `24.9 ms` p95 (`16.9 ms` burst) vs CPU `36.7 ms` / `41.6 ms`.
   - First-launch Metal shader compilation (~10 s) runs off the typing thread while instant `mmap` lexicon ranking serves the first keystroke within `< 100 ms` (RFC section 7.4).
2. **Default for `Tone-30M` Low-Memory / Battery Mode (and mandatory for iOS): `llama.cpp CPU` (`BackendMode::Cpu`).**
   - On Tone-30M, CPU beats Metal at 1–8 nodes (`0.83 / 3.07 ms` vs `3.61 / 4.39 ms`), ties at 16 nodes (`6.94 ms` vs `6.50 ms`), loads in `91.6 ms` with zero shader compilation, and saves >100 MiB `phys_footprint`.
   - Action item for M3 static build (`--features static-llama`): build CPU-only artifacts with `-DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF` to eliminate the 64-node Accelerate BLAS scratch spike completely, and skip llama.cpp's internal vocab construction when using `zhiyin-lm`'s native BPE tokenizer to reclaim ~11 MiB toward the iOS 40 MiB ceiling.
