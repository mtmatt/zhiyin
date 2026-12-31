#!/bin/bash
# Build and run the M2 C-ABI fuzzer + AddressSanitizer/UBSan harness
# (`tests/fuzz_c_api.c`) against `libzhiyin_core.dylib` (or `.so` on Linux).
#
# Per RFC Section 7.3 & M2 acceptance criteria:
#   - Compiles tests/fuzz_c_api.c with:
#       clang -std=c11 -fsanitize=address,undefined -fno-omit-frame-pointer \
#             -Wall -Wextra -Werror
#   - Supports quick CI runs (default --seconds 10) and full 1-hour M2 soaks
#     (--seconds 3600).
#   - Supports optional --rust-asan (nightly Rust `-Zsanitizer=address`) so both
#     sides of the C/Rust FFI boundary run under AddressSanitizer.
#
# Usage:
#   tools/run_c_api_fuzz.sh [options]
#
# Options:
#   --seconds N         Fuzz duration in seconds (default: 10; 3600 for 1h M2 soak)
#   --seed S            64-bit PRNG seed forwarded to fuzz_c_api
#   --data-dir PATH     Read-only data dir (default: <repo>/data if present)
#   --lexicon PATH      Optional ZYLX0001 mmap lexicon (auto-detects build/native_models/lexicon.zylx)
#   --no-lexicon        Do not auto-attach lexicon.zylx
#   --ngram PATH        Optional ZYNG0001 mmap n-gram (auto-detects build/native_models/char3.zyng)
#   --no-ngram          Do not auto-attach char3.zyng
#   --gguf PATH         Optional GGUF model path
#   --ple PATH          Optional ZYPLE layer-0 table path
#   --tokenizer PATH    Optional tokenizer.json path
#   --backend-mode M    LM backend: cpu | metal | auto (default: cpu)
#   --rust-asan         Build zhiyin-core with nightly Rust -Zsanitizer=address
#   --debug             Build Rust zhiyin-core in debug profile (default: release)
#   --static-llama      Build zhiyin-core with --features static-llama
#   --skip-cargo        Do not rebuild libzhiyin_core; use existing artifact
#   --lib-dir PATH      Directory containing libzhiyin_core.{dylib,so}
#   --allow-degraded    Forward --allow-degraded to fuzz_c_api
#   -h, --help          Show this help
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
INCLUDE_DIR="$ROOT/rust/zhiyin-core/include"
FUZZ_SRC="$ROOT/tests/fuzz_c_api.c"
OUT_DIR="$ROOT/build/fuzz"
FUZZ_BIN="$OUT_DIR/fuzz_c_api"

SECONDS_ARG="10"
SEED_ARG=""
DATA_DIR=""
DATA_DIR_SET=0
LEXICON_PATH=""
LEXICON_DISABLED=0
NGRAM_PATH=""
NGRAM_DISABLED=0
GGUF_PATH=""
PLE_PATH=""
TOKENIZER_PATH=""
BACKEND_MODE=""
RUST_ASAN=0
CARGO_PROFILE="release"
STATIC_LLAMA=0
SKIP_CARGO=0
LIB_DIR=""
ALLOW_DEGRADED=0

die() { echo "[c-api-fuzz] error: $*" >&2; exit 1; }
log() { echo "[c-api-fuzz] $*"; }

usage() {
  awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "$0"
  exit 0
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --seconds)
      [ "$#" -ge 2 ] || die "--seconds requires an argument"
      SECONDS_ARG="$2"; shift 2 ;;
    --seed)
      [ "$#" -ge 2 ] || die "--seed requires an argument"
      SEED_ARG="$2"; shift 2 ;;
    --data-dir)
      [ "$#" -ge 2 ] || die "--data-dir requires an argument"
      DATA_DIR="$2"; DATA_DIR_SET=1; shift 2 ;;
    --lexicon)
      [ "$#" -ge 2 ] || die "--lexicon requires an argument"
      LEXICON_PATH="$2"; LEXICON_DISABLED=0; shift 2 ;;
    --no-lexicon)
      LEXICON_PATH=""; LEXICON_DISABLED=1; shift ;;
    --ngram)
      [ "$#" -ge 2 ] || die "--ngram requires an argument"
      NGRAM_PATH="$2"; NGRAM_DISABLED=0; shift 2 ;;
    --no-ngram)
      NGRAM_PATH=""; NGRAM_DISABLED=1; shift ;;
    --gguf)
      [ "$#" -ge 2 ] || die "--gguf requires an argument"
      GGUF_PATH="$2"; shift 2 ;;
    --ple)
      [ "$#" -ge 2 ] || die "--ple requires an argument"
      PLE_PATH="$2"; shift 2 ;;
    --tokenizer)
      [ "$#" -ge 2 ] || die "--tokenizer requires an argument"
      TOKENIZER_PATH="$2"; shift 2 ;;
    --backend-mode)
      [ "$#" -ge 2 ] || die "--backend-mode requires an argument"
      BACKEND_MODE="$2"; shift 2 ;;
    --rust-asan)
      RUST_ASAN=1; shift ;;
    --debug)
      CARGO_PROFILE="debug"; shift ;;
    --release)
      CARGO_PROFILE="release"; shift ;;
    --static-llama)
      STATIC_LLAMA=1; shift ;;
    --skip-cargo)
      SKIP_CARGO=1; shift ;;
    --lib-dir)
      [ "$#" -ge 2 ] || die "--lib-dir requires an argument"
      LIB_DIR="$2"; shift 2 ;;
    --allow-degraded)
      ALLOW_DEGRADED=1; shift ;;
    -h|--help)
      usage ;;
    *)
      die "unknown option: $1 (try --help)" ;;
  esac
done

OS="$(uname -s)"
if [ -n "${CC:-}" ]; then
  CLANG_BIN="$CC"
elif [ "$OS" = "Darwin" ] && [ -x /usr/bin/clang ]; then
  # Prefer Apple Clang on macOS to avoid Homebrew LLVM ASan dyld init deadlocks.
  CLANG_BIN="/usr/bin/clang"
else
  CLANG_BIN="clang"
fi
command -v "$CLANG_BIN" >/dev/null 2>&1 || die "$CLANG_BIN not found"
[ -f "$FUZZ_SRC" ] || die "missing fuzzer source: $FUZZ_SRC"
[ -f "$INCLUDE_DIR/zhiyin_core.h" ] || die "missing header: $INCLUDE_DIR/zhiyin_core.h"

case "$OS" in
  Darwin) DYLIB_NAME="libzhiyin_core.dylib" ;;
  Linux)  DYLIB_NAME="libzhiyin_core.so" ;;
  *)      die "unsupported OS: $OS" ;;
esac

# Auto-detect data / lexicon / ngram if not explicitly provided.
if [ "$DATA_DIR_SET" -eq 0 ]; then
  if [ -d "$ROOT/data" ]; then
    DATA_DIR="$ROOT/data"
  fi
fi
if [ "$LEXICON_DISABLED" -eq 0 ] && [ -z "$LEXICON_PATH" ]; then
  if [ -f "$ROOT/build/native_models/lexicon.zylx" ]; then
    LEXICON_PATH="$ROOT/build/native_models/lexicon.zylx"
  fi
fi
if [ "$NGRAM_DISABLED" -eq 0 ] && [ -z "$NGRAM_PATH" ]; then
  if [ -f "$ROOT/build/native_models/char3.zyng" ]; then
    NGRAM_PATH="$ROOT/build/native_models/char3.zyng"
  fi
fi

# Build Rust libzhiyin_core unless --skip-cargo was specified.
if [ "$SKIP_CARGO" -eq 0 ]; then
  command -v cargo >/dev/null 2>&1 || die "cargo not found in PATH"
  CARGO_ARGS=(build -p zhiyin-core --lib)
  if [ "$CARGO_PROFILE" = "release" ]; then
    CARGO_ARGS+=(--release)
  fi
  if [ "$STATIC_LLAMA" -eq 1 ]; then
    CARGO_ARGS+=(--features static-llama)
    if [ -z "${ZHIYIN_LLAMA_STATIC_DIR:-}" ]; then
      if [ "$OS" = "Darwin" ]; then
        if [ -d "$ROOT/build/llama-static/macos-cpu" ]; then
          export ZHIYIN_LLAMA_STATIC_DIR="$ROOT/build/llama-static/macos-cpu"
          export ZHIYIN_LLAMA_METAL="${ZHIYIN_LLAMA_METAL:-0}"
        elif [ -d "$ROOT/build/llama-static/macos-metal" ]; then
          export ZHIYIN_LLAMA_STATIC_DIR="$ROOT/build/llama-static/macos-metal"
          export ZHIYIN_LLAMA_METAL="${ZHIYIN_LLAMA_METAL:-1}"
        else
          die "--static-llama requested but no build/llama-static/macos-{cpu,metal} found; run tools/build_llama_static.sh first"
        fi
      fi
    fi
  fi

  if [ "$RUST_ASAN" -eq 1 ]; then
    command -v rustup >/dev/null 2>&1 || die "--rust-asan requires rustup with a nightly toolchain"
    rustup run nightly rustc --version >/dev/null 2>&1 \
      || die "--rust-asan requires Rust nightly (install via: rustup toolchain install nightly)"
    HOST_TRIPLE="$(rustup run nightly rustc -vV | awk '/^host:/ { print $2 }')"
    [ -n "$HOST_TRIPLE" ] || die "failed to detect Rust host triple"
    ASAN_TARGET_DIR="$ROOT/rust/target-asan"
    log "Building zhiyin-core ($CARGO_PROFILE) with nightly Rust AddressSanitizer ($HOST_TRIPLE)"
    (
      cd "$ROOT/rust"
      RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-Zsanitizer=address -C force-frame-pointers=yes" \
        cargo +nightly "${CARGO_ARGS[@]}" \
          --target "$HOST_TRIPLE" \
          --target-dir "$ASAN_TARGET_DIR"
    )
    if [ -z "$LIB_DIR" ]; then
      LIB_DIR="$ASAN_TARGET_DIR/$HOST_TRIPLE/$CARGO_PROFILE"
    fi
  else
    log "Building zhiyin-core ($CARGO_PROFILE)"
    (
      cd "$ROOT/rust"
      cargo "${CARGO_ARGS[@]}"
    )
    if [ -z "$LIB_DIR" ]; then
      LIB_DIR="$ROOT/rust/target/$CARGO_PROFILE"
    fi
  fi
else
  if [ -z "$LIB_DIR" ]; then
    LIB_DIR="$ROOT/rust/target/$CARGO_PROFILE"
  fi
fi

[ -f "$LIB_DIR/$DYLIB_NAME" ] || die "expected $LIB_DIR/$DYLIB_NAME not found"

mkdir -p "$OUT_DIR"
log "Compiling $FUZZ_SRC with ASan + UBSan -> $FUZZ_BIN"
"$CLANG_BIN" -std=c11 \
  -O1 -g \
  -fsanitize=address,undefined \
  -fno-omit-frame-pointer \
  -Wall -Wextra -Werror \
  -I"$INCLUDE_DIR" \
  "$FUZZ_SRC" \
  -L"$LIB_DIR" -lzhiyin_core \
  -Wl,-rpath,"$LIB_DIR" \
  -lm \
  -o "$FUZZ_BIN"

FUZZ_ARGS=(--seconds "$SECONDS_ARG")
[ -n "$SEED_ARG" ] && FUZZ_ARGS+=(--seed "$SEED_ARG")
[ -n "$DATA_DIR" ] && FUZZ_ARGS+=(--data-dir "$DATA_DIR")
[ -n "$LEXICON_PATH" ] && FUZZ_ARGS+=(--lexicon "$LEXICON_PATH")
[ -n "$NGRAM_PATH" ] && FUZZ_ARGS+=(--ngram "$NGRAM_PATH")
[ -n "$GGUF_PATH" ] && FUZZ_ARGS+=(--gguf "$GGUF_PATH")
[ -n "$PLE_PATH" ] && FUZZ_ARGS+=(--ple "$PLE_PATH")
[ -n "$TOKENIZER_PATH" ] && FUZZ_ARGS+=(--tokenizer "$TOKENIZER_PATH")
[ -n "$BACKEND_MODE" ] && FUZZ_ARGS+=(--backend-mode "$BACKEND_MODE")
[ "$ALLOW_DEGRADED" -eq 1 ] && FUZZ_ARGS+=(--allow-degraded)

export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_stack_use_after_return=1:strict_string_checks=1:check_initialization_order=1:abort_on_error=1}"
export UBSAN_OPTIONS="${UBSAN_OPTIONS:-print_stacktrace=1:halt_on_error=1}"

log "Running $FUZZ_BIN ${FUZZ_ARGS[*]}"
if [ "$OS" = "Darwin" ]; then
  DYLD_LIBRARY_PATH="$LIB_DIR${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" \
    "$FUZZ_BIN" "${FUZZ_ARGS[@]}"
else
  LD_LIBRARY_PATH="$LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$FUZZ_BIN" "${FUZZ_ARGS[@]}"
fi
