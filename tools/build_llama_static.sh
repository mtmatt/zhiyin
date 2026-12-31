#!/bin/bash
# Build pinned static llama.cpp / ggml archives for Zhiyin v1.0 (`--features static-llama`).
#
# Pinned to the exact ggml-org/llama.cpp commit vendored by llama-cpp-python v0.3.38,
# matching the C-ABI structs in rust/zhiyin-lm/src/llama_sys.rs:
#   - llama_model_params   (80 bytes, LLAMA_LOAD_MODE_MMAP)
#   - llama_context_params (176 bytes)
#   - llama_batch          (56 bytes)
#
# Supported targets:
#   macos-metal   macOS arm64 static libs with embedded Metal shaders, NO BLAS/Accelerate
#   macos-cpu     macOS arm64 static libs CPU-only, NO Metal/BLAS/Accelerate
#   ios-arm64     iOS device (iphoneos) arm64 static libs CPU-only, NO Metal/BLAS/Accelerate
#   ios-sim-arm64 iOS simulator (iphonesimulator) arm64 static libs CPU-only
#   linux-x64     Linux x86_64 PIC static libs CPU-only, NO Metal/BLAS
#   linux-arm64   Linux aarch64 PIC static libs CPU-only, NO Metal/BLAS
#   all           Build all host-platform targets (Apple targets on macOS, host arch on Linux)
#
# Outputs:
#   build/llama-static/<target>/
#     libllama.a, libggml.a, libggml-base.a, libggml-cpu.a
#     (+ libggml-metal.a for macos-metal)
#
# Source cache:
#   build/cache/llama.cpp
#
# Usage:
#   tools/build_llama_static.sh macos-metal
#   tools/build_llama_static.sh macos-cpu
#   tools/build_llama_static.sh ios-arm64
#   tools/build_llama_static.sh all
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# Exact commit vendored by llama-cpp-python v0.3.38 (ABI-matched to rust/zhiyin-lm/src/llama_sys.rs).
LLAMA_REPO="${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp.git}"
LLAMA_COMMIT="${LLAMA_COMMIT:-f5e6915c28f10330885fcb9243a93ae98d3115ab}"

SRC_DIR="$ROOT/build/cache/llama.cpp"
BUILD_ROOT="$ROOT/build/cache/llama-build"
OUT_ROOT="$ROOT/build/llama-static"

# Default to macOS 11.0 (matching Rust's aarch64-apple-darwin default) so cargo
# builds/tests link without deployment-target mismatch warnings; macOS 14+ apps
# link 11.0 objects cleanly as well.
MACOS_DEPLOYMENT_TARGET="${MACOS_DEPLOYMENT_TARGET:-11.0}"
IOS_DEPLOYMENT_TARGET="${IOS_DEPLOYMENT_TARGET:-16.0}"

JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)}"

usage() {
  cat >&2 <<'EOF'
Usage: tools/build_llama_static.sh <target> [target ...]

Targets:
  macos-metal    macOS arm64 static libs (CPU + embedded Metal, no BLAS/Accelerate)
  macos-cpu      macOS arm64 static libs (CPU-only, no Metal/BLAS/Accelerate)
  ios-arm64      iOS arm64 device static libs (CPU-only, no Metal/BLAS/Accelerate)
  ios-sim-arm64  iOS arm64 simulator static libs (CPU-only, no Metal/BLAS/Accelerate)
  linux-x64      Linux x86_64 PIC static libs (CPU-only, no Metal/BLAS)
  linux-arm64    Linux aarch64 PIC static libs (CPU-only, no Metal/BLAS)
  all            Build all host-platform targets (Apple on macOS, host arch on Linux)
EOF
  exit 2
}

if [ "$#" -lt 1 ]; then
  usage
fi

for cmd in git cmake; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "error: required tool '$cmd' not found in PATH" >&2
    exit 1
  fi
done

CMAKE_GENERATOR_ARGS=()
if command -v ninja >/dev/null 2>&1; then
  CMAKE_GENERATOR_ARGS=(-G Ninja)
fi

ensure_source() {
  mkdir -p "$(dirname "$SRC_DIR")"
  if [ ! -d "$SRC_DIR/.git" ]; then
    echo "[llama-static] Cloning llama.cpp @ ${LLAMA_COMMIT} into $SRC_DIR"
    mkdir -p "$SRC_DIR"
    git -C "$SRC_DIR" init -q
    git -C "$SRC_DIR" remote add origin "$LLAMA_REPO"
    git -C "$SRC_DIR" fetch --depth 1 origin "$LLAMA_COMMIT"
    git -C "$SRC_DIR" checkout --detach -q "$LLAMA_COMMIT"
  else
    local current_head
    current_head="$(git -C "$SRC_DIR" rev-parse HEAD 2>/dev/null || true)"
    if [ "$current_head" != "$LLAMA_COMMIT" ]; then
      echo "[llama-static] Updating cached llama.cpp to ${LLAMA_COMMIT}"
      git -C "$SRC_DIR" remote set-url origin "$LLAMA_REPO"
      git -C "$SRC_DIR" fetch --depth 1 origin "$LLAMA_COMMIT"
      git -C "$SRC_DIR" checkout --detach -q "$LLAMA_COMMIT"
    else
      echo "[llama-static] Using cached llama.cpp @ ${LLAMA_COMMIT}"
    fi
  fi
}

find_archive() {
  local build_dir="$1"
  local name="$2"
  local found
  found="$(find "$build_dir" -type f -name "$name" | head -n 1)"
  if [ -z "$found" ] || [ ! -f "$found" ]; then
    echo "error: expected archive $name not found in $build_dir" >&2
    exit 1
  fi
  printf '%s\n' "$found"
}

build_target() {
  local target="$1"
  local bdir="$BUILD_ROOT/$target"
  local odir="$OUT_ROOT/$target"

  local -a cmake_args=(
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    -DBUILD_SHARED_LIBS=OFF
    -DGGML_BLAS=OFF
    -DGGML_ACCELERATE=OFF
    -DGGML_OPENMP=OFF
    -DGGML_NATIVE=OFF
    -DGGML_BUILD_TESTS=OFF
    -DGGML_BUILD_EXAMPLES=OFF
    -DLLAMA_BUILD_TESTS=OFF
    -DLLAMA_BUILD_EXAMPLES=OFF
    -DLLAMA_BUILD_SERVER=OFF
    -DLLAMA_BUILD_TOOLS=OFF
    -DLLAMA_BUILD_COMMON=OFF
    -DLLAMA_BUILD_APP=OFF
    -DLLAMA_CURL=OFF
    -DLLAMA_OPENSSL=OFF
  )

  local -a build_targets=(llama ggml ggml-base ggml-cpu)
  local -a expected_libs=(libllama.a libggml.a libggml-base.a libggml-cpu.a)
  local -a build_info=()

  case "$target" in
    macos-metal)
      cmake_args+=(
        -DCMAKE_OSX_ARCHITECTURES=arm64
        -DCMAKE_OSX_DEPLOYMENT_TARGET="$MACOS_DEPLOYMENT_TARGET"
        -DGGML_METAL=ON
        -DGGML_METAL_EMBED_LIBRARY=ON
        # ggml's registry would start Metal in every process that loads a model,
        # even on the CPU: ~70 MiB, and ~12 s of shaders until macOS has them
        # cached. Without this define it leaves Metal out, and zhiyin-lm
        # registers it when it is asked for.
        -DCMAKE_CXX_FLAGS=-UGGML_USE_METAL
      )
      build_info+=("metal_registration=on-demand")
      build_targets+=(ggml-metal)
      expected_libs+=(libggml-metal.a)
      ;;
    macos-cpu)
      cmake_args+=(
        -DCMAKE_OSX_ARCHITECTURES=arm64
        -DCMAKE_OSX_DEPLOYMENT_TARGET="$MACOS_DEPLOYMENT_TARGET"
        -DGGML_METAL=OFF
      )
      ;;
    ios-arm64)
      cmake_args+=(
        -DCMAKE_SYSTEM_NAME=iOS
        -DCMAKE_OSX_ARCHITECTURES=arm64
        -DCMAKE_OSX_SYSROOT=iphoneos
        -DCMAKE_OSX_DEPLOYMENT_TARGET="$IOS_DEPLOYMENT_TARGET"
        -DGGML_METAL=OFF
      )
      ;;
    ios-sim-arm64)
      cmake_args+=(
        -DCMAKE_SYSTEM_NAME=iOS
        -DCMAKE_OSX_ARCHITECTURES=arm64
        -DCMAKE_OSX_SYSROOT=iphonesimulator
        -DCMAKE_OSX_DEPLOYMENT_TARGET="$IOS_DEPLOYMENT_TARGET"
        -DGGML_METAL=OFF
      )
      ;;
    linux-x64)
      cmake_args+=(
        -DCMAKE_SYSTEM_NAME=Linux
        -DCMAKE_SYSTEM_PROCESSOR=x86_64
        -DGGML_METAL=OFF
      )
      ;;
    linux-arm64)
      cmake_args+=(
        -DCMAKE_SYSTEM_NAME=Linux
        -DCMAKE_SYSTEM_PROCESSOR=aarch64
        -DGGML_METAL=OFF
      )
      ;;
    *)
      echo "error: unknown target '$target'" >&2
      usage
      ;;
  esac

  local wanted_gen="Unix Makefiles"
  if [ "${#CMAKE_GENERATOR_ARGS[@]}" -gt 0 ]; then
    wanted_gen="Ninja"
  fi
  local stamp_file="$bdir/.zhiyin-cmake-stamp"
  local want_stamp="${target}|${wanted_gen}"
  if [ -f "$bdir/CMakeCache.txt" ]; then
    local cached_gen cached_stamp
    cached_gen="$(sed -n 's/^CMAKE_GENERATOR:INTERNAL=//p' "$bdir/CMakeCache.txt" | head -n 1 || true)"
    cached_stamp="$(cat "$stamp_file" 2>/dev/null || true)"
    if [ "$cached_gen" != "$wanted_gen" ] || [ "$cached_stamp" != "$want_stamp" ]; then
      echo "[llama-static] Removing stale CMake cache in $bdir (generator/target changed)"
      rm -rf "$bdir/CMakeCache.txt" "$bdir/CMakeFiles"
    fi
  fi

  echo "[llama-static] Configuring target=$target in $bdir"
  mkdir -p "$bdir"
  printf '%s\n' "$want_stamp" > "$stamp_file"
  cmake -S "$SRC_DIR" -B "$bdir" "${CMAKE_GENERATOR_ARGS[@]}" "${cmake_args[@]}"

  echo "[llama-static] Building target=$target (${build_targets[*]}, -j $JOBS)"
  cmake --build "$bdir" --config Release --target "${build_targets[@]}" -j "$JOBS"

  rm -rf "$odir"
  mkdir -p "$odir"
  for lib in "${expected_libs[@]}"; do
    local src_lib
    src_lib="$(find_archive "$bdir" "$lib")"
    cp -f "$src_lib" "$odir/$lib"
  done

  {
    echo "target=$target"
    echo "commit=$LLAMA_COMMIT"
    echo "repo=$LLAMA_REPO"
    echo "libs=${expected_libs[*]}"
    # (bash 3.2 calls an empty array unbound.)
    [ "${#build_info[@]}" -eq 0 ] || printf '%s\n' "${build_info[@]}"
  } > "$odir/BUILD_INFO.txt"

  echo "[llama-static] Installed static archives into $odir:"
  ls -lh "$odir"/*.a
}

ensure_source

TARGETS=()
for arg in "$@"; do
  if [ "$arg" = "all" ]; then
    case "$(uname -s)" in
      Darwin)
        TARGETS+=(macos-metal macos-cpu ios-arm64 ios-sim-arm64)
        ;;
      Linux)
        case "$(uname -m)" in
          aarch64|arm64) TARGETS+=(linux-arm64) ;;
          *) TARGETS+=(linux-x64) ;;
        esac
        ;;
      *)
        echo "error: 'all' is only supported on macOS and Linux; specify a target explicitly" >&2
        exit 1
        ;;
    esac
  else
    TARGETS+=("$arg")
  fi
done

for t in "${TARGETS[@]}"; do
  build_target "$t"
done
