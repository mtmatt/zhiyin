#!/bin/bash
# Build build/ios/ZhiyinCore.xcframework: the Rust engine (rust/zhiyin-core) and
# the pinned llama.cpp in one static library per slice, for the iOS keyboard
# (ime/ios/).
#
# Slices:
#   ios-arm64            device     aarch64-apple-ios
#   ios-arm64-simulator  simulator  aarch64-apple-ios-sim
#
# CPU only: no Metal, BLAS or Accelerate, whose fixed cost does not fit in a
# keyboard extension's memory (docs/native_v1_rfc.md, sections 4.2 and 5.2). The
# script fails if a slice refers to any of them.
#
# It also fails if a slice lacks a function that zhiyin_core.h declares, since
# the keyboard would not link. --allow-missing-symbols only warns: for checking
# the packaging before the engine is complete.
#
# Usage:
#   tools/build_ios_xcframework.sh [--allow-missing-symbols]
#
# Environment:
#   IOS_DEPLOYMENT_TARGET    default 16.0
#   JOBS                     parallel jobs for llama.cpp and for each cargo build
#   ZHIYIN_LLAMA_STATIC_ROOT directory with <slice>/lib*.a (default build/llama-static)
#   ZHIYIN_XCFRAMEWORK_OUT   output XCFramework path (default build/ios/ZhiyinCore.xcframework)
#   ZHIYIN_REBUILD_LLAMA     set to 1 to force rebuilding llama.cpp even if cached
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
INCLUDE_DIR="$ROOT/rust/zhiyin-core/include"
LLAMA_DIR="${ZHIYIN_LLAMA_STATIC_ROOT:-$ROOT/build/llama-static}"
WORK_DIR="$ROOT/build/cache/ios-xcframework"
OUT="${ZHIYIN_XCFRAMEWORK_OUT:-$ROOT/build/ios/ZhiyinCore.xcframework}"
export IOS_DEPLOYMENT_TARGET="${IOS_DEPLOYMENT_TARGET:-16.0}"

# "<llama.cpp target>:<Rust target>"
SLICES=(ios-arm64:aarch64-apple-ios ios-sim-arm64:aarch64-apple-ios-sim)

die() { echo "error: $*" >&2; exit 1; }
log() { echo "[ios-xcframework] $*"; }

ALLOW_MISSING=0
for arg in "$@"; do
  case "$arg" in
    --allow-missing-symbols) ALLOW_MISSING=1 ;;
    -h | --help) awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
    *) die "unknown argument '$arg' (try --help)" ;;
  esac
done

for cmd in cargo cmake git nm xcrun xcodebuild; do
  command -v "$cmd" >/dev/null 2>&1 || die "required tool '$cmd' not found in PATH"
done
for sdk in iphoneos iphonesimulator; do
  xcrun --sdk "$sdk" --show-sdk-path >/dev/null 2>&1 \
    || die "no $sdk SDK: install Xcode with the iOS platform, then select it with xcode-select"
done

ensure_rust_targets() {
  local slice rust_target sysroot missing=()
  sysroot="$(rustc --print sysroot)"
  for slice in "${SLICES[@]}"; do
    rust_target="${slice#*:}"
    [ -d "$sysroot/lib/rustlib/$rust_target/lib" ] || missing+=("$rust_target")
  done
  [ "${#missing[@]}" -gt 0 ] || return 0
  command -v rustup >/dev/null 2>&1 \
    || die "this Rust has no ${missing[*]}. Install rustup (https://rustup.rs), then run: rustup target add ${missing[*]}"
  log "Installing Rust targets: ${missing[*]}"
  rustup target add "${missing[@]}" || die "could not install them. Run: rustup target add ${missing[*]}"
}

# The names an archive defines, or with "undefined" refers to, one per line.
symbols() {
  local archive="$1" which="${2:-defined}" flags=-gjU
  [ "$which" = defined ] || flags=-gju
  # Members without symbols make nm complain on stderr; that is not an error.
  nm "$flags" "$archive" 2>/dev/null | sort -u || die "nm cannot read $archive"
}

build_core() {
  local llama_target="$1" rust_target="$2"
  (
    cd "$ROOT/rust"
    # Only the staticlib: a cdylib is of no use on iOS.
    IPHONEOS_DEPLOYMENT_TARGET="$IOS_DEPLOYMENT_TARGET" \
      ZHIYIN_LLAMA_STATIC_DIR="$LLAMA_DIR/$llama_target" \
      ZHIYIN_LLAMA_METAL=0 \
      cargo rustc --release --locked -p zhiyin-core --lib --crate-type staticlib \
        --features static-llama --target "$rust_target" \
        --target-dir "$WORK_DIR/cargo-$llama_target" ${JOBS:+-j "$JOBS"}
  )
}

# One archive with the engine and llama.cpp, at $WORK_DIR/<llama target>/libZhiyinCore.a.
combine() {
  local llama_target="$1" rust_target="$2"
  local core="$WORK_DIR/cargo-$llama_target/$rust_target/release/libzhiyin_core.a"
  local dir="$WORK_DIR/$llama_target"
  local inputs=("$core")
  [ -f "$core" ] || die "cargo did not produce $core"
  rm -rf "$dir"
  mkdir -p "$dir"

  # rustc already copies the archives of `rustc-link-lib=static` into a
  # staticlib; adding them again would double every llama.cpp object.
  symbols "$core" > "$dir/core-symbols.txt"
  if ! grep -qx "_llama_decode" "$dir/core-symbols.txt"; then
    inputs+=("$LLAMA_DIR/$llama_target"/lib*.a)
  fi
  xcrun libtool -static -no_warning_for_no_symbols -o "$dir/libZhiyinCore.a" "${inputs[@]}"
}

check() {
  local llama_target="$1"
  local dir="$WORK_DIR/$llama_target" name missing=()
  symbols "$dir/libZhiyinCore.a" > "$dir/symbols.txt"
  symbols "$dir/libZhiyinCore.a" undefined > "$dir/undefined.txt"

  if grep -E '^_(MTL|OBJC_CLASS_\$_MTL|cblas_|vDSP_|BNNS)' "$dir/undefined.txt" >&2; then
    die "$llama_target refers to Metal or Accelerate (above)"
  fi
  for name in _llama_decode _ggml_backend_cpu_init; do
    grep -qx "$name" "$dir/symbols.txt" || die "$llama_target lacks llama.cpp ($name)"
  done

  while IFS= read -r name; do
    grep -qx "_$name" "$dir/symbols.txt" || missing+=("$name")
  done < <(grep -oE '\bzy_[a-z_]+\(' "$INCLUDE_DIR/zhiyin_core.h" | tr -d '(' | sort -u)
  [ "${#missing[@]}" -gt 0 ] || return 0
  echo "$llama_target: zhiyin_core.h declares ${#missing[@]} functions that zhiyin-core does not define:" >&2
  printf '  %s\n' "${missing[@]}" >&2
  return 1
}

has_cached_llama() {
  local slice llama_target lib
  for slice in "${SLICES[@]}"; do
    llama_target="${slice%%:*}"
    for lib in libllama.a libggml.a libggml-base.a libggml-cpu.a; do
      [ -f "$LLAMA_DIR/$llama_target/$lib" ] || return 1
    done
    # Refuse cached slices that accidentally contain Metal or BLAS archives.
    [ ! -f "$LLAMA_DIR/$llama_target/libggml-metal.a" ] || return 1
    [ ! -f "$LLAMA_DIR/$llama_target/libggml-blas.a" ] || return 1
  done
  return 0
}

ensure_rust_targets
if [ "${ZHIYIN_REBUILD_LLAMA:-0}" != "1" ] && has_cached_llama; then
  log "Reusing cached CPU-only llama.cpp archives from $LLAMA_DIR"
else
  if [ "$LLAMA_DIR" != "$ROOT/build/llama-static" ]; then
    die "ZHIYIN_LLAMA_STATIC_ROOT=$LLAMA_DIR does not contain complete CPU-only ios-arm64 and ios-sim-arm64 archives"
  fi
  log "Building llama.cpp (CPU only)"
  "$ROOT/tools/build_llama_static.sh" ios-arm64 ios-sim-arm64
fi

log "Building zhiyin-core for both slices"
mkdir -p "$WORK_DIR"
pids=()
for slice in "${SLICES[@]}"; do
  build_core "${slice%%:*}" "${slice#*:}" > "$WORK_DIR/cargo-${slice%%:*}.log" 2>&1 &
  pids+=($!)
done
failed=0
for i in "${!SLICES[@]}"; do
  if ! wait "${pids[$i]}"; then
    failed=1
    cat "$WORK_DIR/cargo-${SLICES[$i]%%:*}.log" >&2
  fi
done
[ "$failed" = 0 ] || die "cargo failed (above)"

HEADERS="$WORK_DIR/include"
rm -rf "$HEADERS"
mkdir -p "$HEADERS"
cp "$INCLUDE_DIR/zhiyin_core.h" "$INCLUDE_DIR/module.modulemap" "$HEADERS/"

create_args=()
incomplete=0
for slice in "${SLICES[@]}"; do
  llama_target="${slice%%:*}"
  combine "$llama_target" "${slice#*:}"
  check "$llama_target" || incomplete=1
  create_args+=(-library "$WORK_DIR/$llama_target/libZhiyinCore.a" -headers "$HEADERS")
done
if [ "$incomplete" = 1 ]; then
  [ "$ALLOW_MISSING" = 1 ] || die "the keyboard would not link; --allow-missing-symbols packages it anyway"
  echo "warning: incomplete engine: the keyboard will not link against this framework" >&2
fi

rm -rf "$OUT"
mkdir -p "$(dirname "$OUT")"
xcodebuild -create-xcframework "${create_args[@]}" -output "$OUT"
log "Installed $OUT"
du -sh "$OUT"/*/libZhiyinCore.a
