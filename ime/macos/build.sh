#!/bin/bash
# Builds build/macos/Zhiyin.app (知音), ad-hoc signed, with the in-process
# native Rust `zhiyin-core` engine + static `llama.cpp` (zero Python, zero
# Unix socket, zero LaunchAgent daemon).
#
# Environment overrides:
#   MIN_MACOS              Deployment target (default: 14.0)
#   ZHIYIN_LINK_MODE       "static" (default) or "dynamic" (libzhiyin_core.dylib)
#   ZHIYIN_CORE_LIB        Explicit path to libzhiyin_core.a or libzhiyin_core.dylib
#   ZHIYIN_LLAMA_STATIC_DIR Path to static llama.cpp archives (default:
#                          build/llama-static/macos-metal, fallback macos-cpu)
#   ZHIYIN_DATA_SRC        Data folder the app reads (default: data/), for a git
#                          worktree without its own
#   SKIP_CARGO_BUILD=1     Skip running `cargo build` when ZHIYIN_CORE_LIB is built
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
APP="$ROOT/build/macos/Zhiyin.app"
MIN_MACOS="${MIN_MACOS:-14.0}"
LINK_MODE="${ZHIYIN_LINK_MODE:-static}"
VERSION="$(tr -d '[:space:]' < "$ROOT/release/VERSION")"
RUST_MANIFEST="$ROOT/rust/Cargo.toml"
INCLUDE_DIR="$ROOT/rust/zhiyin-core/include"

die() { echo "build.sh: $*" >&2; exit 1; }

DATA_SRC="$ROOT/data"
if [ -n "${ZHIYIN_DATA_SRC:-}" ]; then
  # Absolute: the app reads it from Info.plist, in another working directory.
  DATA_SRC="$(cd "$ZHIYIN_DATA_SRC" && pwd)" || die "no data folder $ZHIYIN_DATA_SRC"
fi

if [ -n "${ZHIYIN_CORE_LIB:-}" ]; then
  case "$ZHIYIN_CORE_LIB" in
    *.dylib) LINK_MODE="dynamic" ;;
    *) LINK_MODE="static" ;;
  esac
fi

NEED_LLAMA_STATIC=0
if [ "$LINK_MODE" = "static" ] || { [ -z "${ZHIYIN_CORE_LIB:-}" ] && [ "${SKIP_CARGO_BUILD:-0}" != "1" ]; }; then
  NEED_LLAMA_STATIC=1
fi

LLAMA_DIR=""
if [ "$NEED_LLAMA_STATIC" = "1" ]; then
  # Locate static llama.cpp archives (built via tools/build_llama_static.sh).
  if [ -n "${ZHIYIN_LLAMA_STATIC_DIR:-}" ]; then
    LLAMA_DIR="$ZHIYIN_LLAMA_STATIC_DIR"
  elif [ -d "$ROOT/build/llama-static/macos-metal" ]; then
    LLAMA_DIR="$ROOT/build/llama-static/macos-metal"
  elif [ -d "$ROOT/build/llama-static/macos-cpu" ]; then
    LLAMA_DIR="$ROOT/build/llama-static/macos-cpu"
  else
    die "static llama.cpp archives not found; run: tools/build_llama_static.sh macos-metal"
  fi

  for archive in libllama.a libggml.a libggml-cpu.a libggml-base.a; do
    [ -f "$LLAMA_DIR/$archive" ] || die "missing $LLAMA_DIR/$archive (run tools/build_llama_static.sh macos-metal)"
  done
fi

# Build libzhiyin_core unless caller supplied a prebuilt archive/dylib.
if [ -z "${ZHIYIN_CORE_LIB:-}" ]; then
  if [ "${SKIP_CARGO_BUILD:-0}" != "1" ]; then
    echo "building rust/zhiyin-core (release, static-llama)..."
    MACOSX_DEPLOYMENT_TARGET="$MIN_MACOS" \
    ZHIYIN_LLAMA_STATIC_DIR="$LLAMA_DIR" \
      cargo build --release --manifest-path "$RUST_MANIFEST" \
        -p zhiyin-core --features zhiyin-lm/static-llama
  fi
  if [ "$LINK_MODE" = "dynamic" ]; then
    CORE_LIB="$ROOT/rust/target/release/libzhiyin_core.dylib"
  else
    CORE_LIB="$ROOT/rust/target/release/libzhiyin_core.a"
  fi
else
  CORE_LIB="$ZHIYIN_CORE_LIB"
fi

[ -f "$CORE_LIB" ] || die "native engine library not found at $CORE_LIB"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

LINK_ARGS=()
if [ "$LINK_MODE" = "dynamic" ]; then
  mkdir -p "$APP/Contents/Frameworks"
  cp "$CORE_LIB" "$APP/Contents/Frameworks/libzhiyin_core.dylib"
  install_name_tool -id "@rpath/libzhiyin_core.dylib" "$APP/Contents/Frameworks/libzhiyin_core.dylib"
  LINK_ARGS+=(
    -L "$APP/Contents/Frameworks" -lzhiyin_core
    -Xlinker -rpath -Xlinker @executable_path/../Frameworks
  )
else
  LINK_ARGS+=("$CORE_LIB")
  # Static llama.cpp + Metal / C++ runtime link flags (static mode only;
  # dynamic mode links against libzhiyin_core.dylib which already embeds llama.cpp).
  LINK_ARGS+=(-L "$LLAMA_DIR" -lllama -lggml -lggml-cpu)
  if [ -f "$LLAMA_DIR/libggml-metal.a" ]; then
    LINK_ARGS+=(-lggml-metal)
  fi
  if [ -f "$LLAMA_DIR/libggml-blas.a" ]; then
    LINK_ARGS+=(-lggml-blas -framework Accelerate)
  fi
  LINK_ARGS+=(-lggml-base -lc++ -Xlinker -dead_strip)
fi

# The same sources and frameworks as release/build_app.sh.
swiftc -O -swift-version 5 -target "arm64-apple-macos$MIN_MACOS" \
  -import-objc-header "$HERE/ZhiyinCoreBridge.h" \
  -I "$INCLUDE_DIR" \
  -framework Cocoa -framework InputMethodKit -framework Carbon \
  -framework Metal -framework Foundation -framework MetalKit \
  "$HERE/main.swift" "$HERE/InputController.swift" "$HERE/Punctuation.swift" \
  "$HERE/CandidatePanel.swift" "$HERE/EngineClient.swift" "$HERE/Setup.swift" \
  "$HERE/UpdateChecker.swift" "$HERE/ScreenReader.swift" "$HERE/ScreenText.swift" \
  "${LINK_ARGS[@]}" \
  -o "$APP/Contents/MacOS/Zhiyin"

PLIST="$APP/Contents/Info.plist"
cp "$HERE/Info.plist" "$PLIST"
plutil -replace ZhiyinDataDir -string "$DATA_SRC" "$PLIST"
plutil -replace ZhiyinPacksDir -string "$ROOT/packs" "$PLIST"
plutil -replace CFBundleShortVersionString -string "$VERSION" "$PLIST"
plutil -replace LSMinimumSystemVersion -string "$MIN_MACOS" "$PLIST"
# A new build number each build: macOS caches an input method's icon per
# version, and would otherwise keep showing the old one.
plutil -replace CFBundleVersion -string "$(date +%Y%m%d%H%M%S)" "$PLIST"
plutil -lint "$PLIST" >/dev/null

swift "$HERE/make_icon.swift" "$APP/Contents/Resources/icon.tiff"
swift "$HERE/make_app_icon.swift" "$APP/Contents/Resources/AppIcon.icns"
for loc in zh-Hant zh_TW en; do
  mkdir -p "$APP/Contents/Resources/$loc.lproj"
  cat > "$APP/Contents/Resources/$loc.lproj/InfoPlist.strings" <<'STRINGS'
CFBundleName = "知音";
CFBundleDisplayName = "知音";
"org.zhiyin.inputmethod.Zhiyin" = "知音";
STRINGS
done
codesign --force --sign - "$APP"
for asset in lexicon.zylx corpora/ptt/char3.zyng 'models/zhiyin-*.gguf'; do
  compgen -G "$DATA_SRC/$asset" >/dev/null \
    || echo "warning: no $DATA_SRC/$asset: 知音 will start slower or rank worse (see release/README.md)" >&2
done
echo "built $APP (native in-process, link_mode=$LINK_MODE)"
if [ -d "/Library/Input Methods/Zhiyin.app" ]; then
  echo "warning: an installed 知音 package is in /Library/Input Methods/; remove it" \
       "(its Contents/Resources/uninstall.sh) to avoid Launch Services bundle collisions" >&2
fi
