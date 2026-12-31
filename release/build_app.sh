#!/bin/bash
# Assembles the v1.0 native release build of 知音, build/dist/Zhiyin.app
# (unsigned: release/sign.sh signs it), for Apple silicon and macOS MIN_MACOS+:
#
#   Contents/MacOS/Zhiyin              Single-process native input method
#                                      (Swift -O arm64 statically linked with
#                                      libzhiyin_core.a + static llama.cpp /
#                                      ggml Metal + CPU; ZERO Python, ZERO
#                                      Unix socket, ZERO LaunchAgent daemon)
#   Contents/Info.plist                ime/macos/Info.plist without dev
#                                      ZhiyinDataDir / ZhiyinPacksDir overrides
#   Contents/Resources/org.zhiyin.register.plist
#                                      One-shot post-install TIS registration
#   Contents/Resources/packs/          Optional built-in domain packs
#   Contents/Resources/data/           Read-only native runtime assets:
#                                        - lexicon.zylx          (ZYLX0001 mmap)
#                                        - corpora/ptt/char3.zyng (ZYNG0001 mmap)
#                                        - models/<model>.gguf   (Q8_0 GGUF)
#                                        - models/<model>.ple_layer0.zyple (ZYPLE001 mmap)
#                                        - models/tokenizer.json
#                                        - models/v03/{a0829_monotone_lgbm.txt,a0572_dirichlet_channel.npz}
#   Contents/Resources/                LICENSE, THIRD_PARTY_NOTICES.md,
#                                      uninstall.sh, icon.tiff, AppIcon.icns
#
# Never data/personal/: the build fails if anything of it is found inside.
#
# Usage: release/build_app.sh [VERSION]   (default: release/VERSION)
# Needs: Xcode swiftc, cargo (Rust), static llama.cpp archives
#        (tools/build_llama_static.sh macos-metal), and exported native assets.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
VERSION="${1:-$(tr -d '[:space:]' < "$HERE/VERSION")}"
MIN_MACOS="${MIN_MACOS:-14.0}"
DIST="$ROOT/build/dist"
APP="$DIST/Zhiyin.app"
RES="$APP/Contents/Resources"
RUST_MANIFEST="$ROOT/rust/Cargo.toml"
INCLUDE_DIR="$ROOT/rust/zhiyin-core/include"

# Default native LM assets (Apple Silicon macOS defaults to Motif-0.1B Metal;
# set GGUF_MODEL_NAME=zhiyin-2.1-tone-30m-q8_0.gguf or INCLUDE_TONE_MODEL=1
# to bundle Tone-30M as well).
GGUF_MODEL_NAME="${GGUF_MODEL_NAME:-zhiyin-2.1-motif-0.1b-q8_0.gguf}"
INCLUDE_TONE_MODEL="${INCLUDE_TONE_MODEL:-0}"
TONE_GGUF_NAME="${TONE_GGUF_NAME:-zhiyin-2.1-tone-30m-q8_0.gguf}"

die() { echo "build_app.sh: $*" >&2; exit 1; }

check_magic() {
  local file="$1"
  local expected="$2"
  local actual
  actual="$(LC_ALL=C head -c "${#expected}" "$file" 2>/dev/null || true)"
  [ "$actual" = "$expected" ] || die "$file does not have expected $expected header"
}

find_first_file() {
  local p
  for p in "$@"; do
    if [ -n "$p" ] && [ -f "$p" ]; then
      printf '%s\n' "$p"
      return 0
    fi
  done
  return 1
}

[[ "$VERSION" =~ ^[0-9]+(\.[0-9]+){1,2}$ ]] || die "version '$VERSION' is not like 1.2 or 1.2.3"
[ "$(uname -m)" = arm64 ] || die "build on an Apple silicon Mac"
command -v swiftc >/dev/null || die "swiftc is needed (Xcode Command Line Tools)"

# --- Locate static llama.cpp & build libzhiyin_core.a ----------------------
if [ -n "${ZHIYIN_LLAMA_STATIC_DIR:-}" ]; then
  LLAMA_DIR="$ZHIYIN_LLAMA_STATIC_DIR"
elif [ -d "$ROOT/build/llama-static/macos-metal" ]; then
  LLAMA_DIR="$ROOT/build/llama-static/macos-metal"
else
  die "static llama.cpp archives not found at build/llama-static/macos-metal: run tools/build_llama_static.sh macos-metal"
fi
for archive in libllama.a libggml.a libggml-cpu.a libggml-base.a; do
  [ -f "$LLAMA_DIR/$archive" ] || die "missing $LLAMA_DIR/$archive: run tools/build_llama_static.sh macos-metal"
done

if [ -n "${ZHIYIN_CORE_LIB:-}" ]; then
  CORE_LIB="$ZHIYIN_CORE_LIB"
else
  command -v cargo >/dev/null || die "cargo is needed to build rust/zhiyin-core"
  echo "== building rust/zhiyin-core (release, static-llama, arm64)..."
  MACOSX_DEPLOYMENT_TARGET="$MIN_MACOS" \
  ZHIYIN_LLAMA_STATIC_DIR="$LLAMA_DIR" \
    cargo build --release --manifest-path "$RUST_MANIFEST" \
      --target aarch64-apple-darwin -p zhiyin-core --features zhiyin-lm/static-llama
  CORE_LIB="$ROOT/rust/target/aarch64-apple-darwin/release/libzhiyin_core.a"
fi
[ -f "$CORE_LIB" ] || die "libzhiyin_core.a not found at $CORE_LIB"

# --- Locate native binary data assets --------------------------------------
LEXICON_MMAP="$(find_first_file \
  "${ZHIYIN_LEXICON_MMAP:-}" \
  "$ROOT/data/lexicon.zylx" \
  "$ROOT/data/mcbopomofo/lexicon.zylx" \
  "$ROOT/data/lexicon.bin")" \
  || die "ZYLX0001 mmap lexicon not found (expected data/lexicon.zylx)"
check_magic "$LEXICON_MMAP" "ZYLX0001"

NGRAM_MMAP="$(find_first_file \
  "${ZHIYIN_NGRAM_MMAP:-}" \
  "$ROOT/data/corpora/ptt/char3.zyng" \
  "$ROOT/data/ngram.zyng" \
  "$ROOT/data/corpora/ptt/ngram.zyng")" \
  || die "ZYNG0001 mmap n-gram not found (expected data/corpora/ptt/char3.zyng)"
check_magic "$NGRAM_MMAP" "ZYNG0001"

GGUF_SRC="${ZHIYIN_GGUF:-$ROOT/data/models/$GGUF_MODEL_NAME}"
[ -f "$GGUF_SRC" ] || die "GGUF model not found at $GGUF_SRC"
check_magic "$GGUF_SRC" "GGUF"
GGUF_BASE="$(basename "$GGUF_SRC")"
GGUF_STEM="${GGUF_BASE%.gguf}"
GGUF_NOQUANT="$(printf '%s' "$GGUF_STEM" | sed -E 's/-(q8_0|q4_0|q4_k_m|f16|bf16)$//')"

PLE_SRC="$(find_first_file \
  "${ZHIYIN_PLE:-}" \
  "$ROOT/data/models/$GGUF_STEM.ple_layer0.zyple" \
  "$ROOT/data/models/$GGUF_STEM.zyple" \
  "$ROOT/data/models/$GGUF_NOQUANT.ple_layer0.zyple" \
  "$ROOT/data/models/$GGUF_NOQUANT.zyple" \
  "$ROOT/data/models/ple_layer0.zyple")" \
  || die "ZYPLE001 PLE sidecar not found for $GGUF_BASE"
check_magic "$PLE_SRC" "ZYPLE001"

TOKENIZER_SRC="$(find_first_file \
  "${ZHIYIN_TOKENIZER:-}" \
  "$ROOT/data/models/$GGUF_STEM.tokenizer.json" \
  "$ROOT/data/models/$GGUF_NOQUANT.tokenizer.json" \
  "$ROOT/data/models/tokenizer.json" \
  "$ROOT/data/models/zhiyin-2.1-motif-0.1b-mlx-8bit/tokenizer.json" \
  "$ROOT/data/models/zhiyin-2.1-tone-30m-mlx-8bit/tokenizer.json")" \
  || die "tokenizer.json not found for $GGUF_BASE"

V03_FILES=(
  models/v03/a0829_monotone_lgbm.txt
  models/v03/a0572_dirichlet_channel.npz
)
for f in "${V03_FILES[@]}"; do
  [ -f "$ROOT/data/$f" ] || die "data/$f is missing"
done
[ -f "$ROOT/data/mcbopomofo/LICENSE.txt" ] \
  || die "data/mcbopomofo/LICENSE.txt is missing (the lexicon's MIT license must ship with it): run tools/fetch_data.sh"

echo "== 知音 $VERSION (v1.0 native, zero Python) for macOS $MIN_MACOS+ (arm64) -> $APP"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$RES"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# --- The single-process native input method --------------------------------
MAC="$ROOT/ime/macos"
LLAMA_LINK_FLAGS=(-L "$LLAMA_DIR" -lllama -lggml -lggml-cpu)
if [ -f "$LLAMA_DIR/libggml-metal.a" ]; then
  LLAMA_LINK_FLAGS+=(-lggml-metal)
fi
if [ -f "$LLAMA_DIR/libggml-blas.a" ]; then
  LLAMA_LINK_FLAGS+=(-lggml-blas -framework Accelerate)
fi
LLAMA_LINK_FLAGS+=(-lggml-base -lc++)

swiftc -O -swift-version 5 -target "arm64-apple-macos$MIN_MACOS" \
  -import-objc-header "$MAC/ZhiyinCoreBridge.h" \
  -I "$INCLUDE_DIR" \
  -framework Cocoa -framework InputMethodKit -framework Carbon \
  -framework Metal -framework Foundation -framework MetalKit \
  "$MAC/main.swift" "$MAC/InputController.swift" "$MAC/Punctuation.swift" \
  "$MAC/CandidatePanel.swift" "$MAC/EngineClient.swift" "$MAC/Setup.swift" \
  "$MAC/UpdateChecker.swift" "$MAC/ScreenReader.swift" "$MAC/ScreenText.swift" \
  "$CORE_LIB" \
  "${LLAMA_LINK_FLAGS[@]}" \
  -o "$APP/Contents/MacOS/Zhiyin"

PLIST="$APP/Contents/Info.plist"
cp "$MAC/Info.plist" "$PLIST"
for key in ZhiyinDataDir ZhiyinPacksDir ZhiyinServerCommand; do
  plutil -remove "$key" "$PLIST" 2>/dev/null || true
done
plutil -replace CFBundleShortVersionString -string "$VERSION" "$PLIST"
plutil -replace CFBundleVersion -string "$VERSION" "$PLIST"
plutil -replace LSMinimumSystemVersion -string "$MIN_MACOS" "$PLIST"
plutil -lint "$PLIST" >/dev/null

swift "$MAC/make_icon.swift" "$RES/icon.tiff"
swift "$MAC/make_app_icon.swift" "$RES/AppIcon.icns"
for loc in zh-Hant zh_TW en; do
  mkdir -p "$RES/$loc.lproj"
  cat > "$RES/$loc.lproj/InfoPlist.strings" <<'STRINGS'
CFBundleName = "知音";
CFBundleDisplayName = "知音";
"org.zhiyin.inputmethod.Zhiyin" = "知音";
STRINGS
done

# One-shot post-install TIS registration helper ONLY (no engine LaunchAgent).
cp "$HERE/LaunchAgents/org.zhiyin.register.plist" "$RES/"
plutil -lint "$RES/org.zhiyin.register.plist" >/dev/null

# --- Optional built-in domain packs ----------------------------------------
for pack in "$ROOT"/packs/*/; do
  [ -f "$pack/pack.json" ] || continue
  dest="$RES/packs/$(basename "$pack")"
  mkdir -p "$dest"
  install -m 0644 "$pack/pack.json" "$pack/lexicon.txt" "$pack/counts.occ" "$dest/"
done

# --- Native binary runtime data (mmap lexicon, mmap n-gram, GGUF, PLE, v03) -
mkdir -p "$RES/data/corpora/ptt" "$RES/data/models/v03" "$RES/data/mcbopomofo"
install -m 0644 "$LEXICON_MMAP" "$RES/data/lexicon.zylx"
install -m 0644 "$NGRAM_MMAP" "$RES/data/corpora/ptt/char3.zyng"
for f in "${V03_FILES[@]}"; do
  install -m 0644 "$ROOT/data/$f" "$RES/data/$f"
done

install -m 0644 "$GGUF_SRC" "$RES/data/models/$GGUF_BASE"
install -m 0644 "$PLE_SRC" "$RES/data/models/$GGUF_STEM.ple_layer0.zyple"
install -m 0644 "$TOKENIZER_SRC" "$RES/data/models/tokenizer.json"

if [ "$INCLUDE_TONE_MODEL" = "1" ] && [ -f "$ROOT/data/models/$TONE_GGUF_NAME" ]; then
  TONE_STEM="${TONE_GGUF_NAME%.gguf}"
  TONE_NOQUANT="$(printf '%s' "$TONE_STEM" | sed -E 's/-(q8_0|q4_0|q4_k_m|f16|bf16)$//')"
  TONE_PLE="$(find_first_file \
    "$ROOT/data/models/$TONE_STEM.ple_layer0.zyple" \
    "$ROOT/data/models/$TONE_STEM.zyple" \
    "$ROOT/data/models/$TONE_NOQUANT.ple_layer0.zyple" \
    "$ROOT/data/models/$TONE_NOQUANT.zyple")" \
    || die "INCLUDE_TONE_MODEL=1 set, but ZYPLE001 sidecar missing for $TONE_GGUF_NAME"
  check_magic "$ROOT/data/models/$TONE_GGUF_NAME" "GGUF"
  check_magic "$TONE_PLE" "ZYPLE001"
  install -m 0644 "$ROOT/data/models/$TONE_GGUF_NAME" "$RES/data/models/$TONE_GGUF_NAME"
  install -m 0644 "$TONE_PLE" "$RES/data/models/$TONE_STEM.ple_layer0.zyple"
fi

# Model and lexicon licenses.
install -m 0644 "$HERE/MODEL_LICENSE.txt" "$RES/data/models/LICENSE"
install -m 0644 "$ROOT/data/mcbopomofo/LICENSE.txt" "$RES/data/mcbopomofo/LICENSE.txt"

# --- Licenses and uninstaller ----------------------------------------------
cp "$ROOT/LICENSE" "$RES/LICENSE"
cp "$HERE/THIRD_PARTY_NOTICES.md" "$RES/THIRD_PARTY_NOTICES.md"
cp "$HERE/uninstall.sh" "$RES/uninstall.sh"
chmod 755 "$RES/uninstall.sh"

# --- Release integrity checks ----------------------------------------------
# 1. Zero Python & zero engine LaunchAgent daemon inside the bundle.
python_leaks="$(find "$APP" \( -name '*.py' -o -name '*.pyc' -o -name 'zhiyind' -o -name 'python3*' -o -name 'org.zhiyin.engine.app.plist' \))"
[ -z "$python_leaks" ] || die "unexpected Python or legacy daemon files found inside $APP:
$python_leaks"

# 2. Verify bundled native binary headers.
check_magic "$RES/data/lexicon.zylx" "ZYLX0001"
check_magic "$RES/data/corpora/ptt/char3.zyng" "ZYNG0001"
check_magic "$RES/data/models/$GGUF_BASE" "GGUF"
check_magic "$RES/data/models/$GGUF_STEM.ple_layer0.zyple" "ZYPLE001"

# 3. Nothing personal: no file of data/personal/, by name or content hash.
if [ -d "$ROOT/data/personal" ]; then
  find -H "$ROOT/data/personal" -type f -size +64c -exec shasum -a 256 {} + | awk '{print $1}' | sort -u > "$WORK/personal.sha"
  find "$APP" -type f -exec shasum -a 256 {} + | awk '{print $1}' | sort -u > "$WORK/app.sha"
  [ -z "$(comm -12 "$WORK/personal.sha" "$WORK/app.sha")" ] || die "a file of data/personal/ is inside the app"
fi
personal_files="$(find "$APP" \( -name 'model*.json' -path '*/Resources/data/*' \) \
  -o -name 'ime_log*.jsonl' -o -name 'messages.jsonl')"
[ -z "$personal_files" ] || die "personal files (counts, typing log, messages) found inside the app:
$personal_files"

# 4. Every Mach-O file must be arm64 and run on MIN_MACOS.
while IFS= read -r -d '' f; do
  file -b "$f" | grep -q Mach-O || continue
  minos="$(otool -l "$f" 2>/dev/null | awk '/LC_BUILD_VERSION/{b=1} b&&/minos/{print $2; exit}')"
  if [ -n "$minos" ] && [ "$(printf '%s\n%s\n' "$minos" "$MIN_MACOS" | sort -V | tail -1)" != "$MIN_MACOS" ]; then
    die "$f needs macOS $minos, past MIN_MACOS=$MIN_MACOS"
  fi
  lipo -archs "$f" 2>/dev/null | grep -qw arm64 || die "$f has no arm64 code"
done < <(find "$APP" -type f -print0)

# 5. Native smoke test in an empty home directory (no Python, no network).
SMOKE_HOME="$WORK/home"
mkdir -p "$SMOKE_HOME"
env -i HOME="$SMOKE_HOME" "$APP/Contents/MacOS/Zhiyin" --status \
  || die "native smoke test (Zhiyin --status) failed"

xattr -cr "$APP"
du -sh "$APP"
echo "built $APP (v1.0 native, unsigned; next: release/sign.sh)"
