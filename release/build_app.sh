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
#                                        - models/tokenizer.zytok          (ZYTOK001 mmap)
#                                        - models/v03/{a0829_monotone_lgbm.txt,a0572_dirichlet_channel.npz}
#   Contents/Resources/                LICENSE, THIRD_PARTY_NOTICES.md,
#                                      uninstall.sh, icon.tiff, AppIcon.icns
#
# Never data/personal/: the build fails if anything of it is found inside.
#
# Usage: release/build_app.sh [VERSION]   (default: release/VERSION)
# Needs: Xcode swiftc, cargo (Rust), static llama.cpp archives
#        (tools/build_llama_static.sh macos-metal), and exported native assets
#        in data/ (release/README.md) or, as tools/stage_ios_data.sh lists
#        them, in build/native_models/.
#
# Environment (for a git worktree, whose data/ and build/ are not the main
# checkout's):
#   ZHIYIN_DATA_SRC          the data folder (default: data/)
#   ZHIYIN_NATIVE_MODELS     short-named exports (default: build/native_models/)
#   ZHIYIN_LLAMA_STATIC_DIR  static llama.cpp (default: build/llama-static/macos-metal)
#   ZHIYIN_CORE_LIB          a libzhiyin_core.a already built
#   ZHIYIN_DIST_DIR          where Zhiyin.app goes (default: build/dist/)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
VERSION="${1:-$(tr -d '[:space:]' < "$HERE/VERSION")}"
MIN_MACOS="${MIN_MACOS:-14.0}"
DIST="${ZHIYIN_DIST_DIR:-$ROOT/build/dist}"
DATA_SRC="${ZHIYIN_DATA_SRC:-$ROOT/data}"
NATIVE="${ZHIYIN_NATIVE_MODELS:-$ROOT/build/native_models}"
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

# The name a model file has in the app. build/native_models/ leaves out the
# "zhiyin-2.1-" that EngineClient.swift looks for.
bundled_name() {
  case "$1" in
    motif-* | tone-*) printf 'zhiyin-2.1-%s\n' "$1" ;;
    *) printf '%s\n' "$1" ;;
  esac
}

# A model file by its bundled name, from data/models/ or build/native_models/.
find_model() {
  find_first_file "$DATA_SRC/models/$1" "$NATIVE/${1#zhiyin-2.1-}"
}

strip_quant() {
  printf '%s\n' "$1" | sed -E 's/-(q8_0|q4_0|q4_k_m|f16|bf16)$//'
}

# The PLE sidecar named after a GGUF file, in the same folder.
find_ple() {
  local stem="${1%.gguf}"
  local base_stem
  base_stem="$(strip_quant "$stem")"
  find_first_file "$stem.ple_layer0.zyple" "$stem.zyple" \
    "$base_stem.ple_layer0.zyple" "$base_stem.zyple"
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
  "$DATA_SRC/lexicon.zylx" \
  "$DATA_SRC/mcbopomofo/lexicon.zylx" \
  "$DATA_SRC/lexicon.bin" \
  "$NATIVE/lexicon.zylx")" \
  || die "ZYLX0001 mmap lexicon not found (expected $DATA_SRC/lexicon.zylx or $NATIVE/lexicon.zylx)"
check_magic "$LEXICON_MMAP" "ZYLX0001"

NGRAM_MMAP="$(find_first_file \
  "${ZHIYIN_NGRAM_MMAP:-}" \
  "$DATA_SRC/corpora/ptt/char3.zyng" \
  "$DATA_SRC/ngram.zyng" \
  "$DATA_SRC/corpora/ptt/ngram.zyng" \
  "$NATIVE/char3.zyng")" \
  || die "ZYNG0001 mmap n-gram not found (expected $DATA_SRC/corpora/ptt/char3.zyng or $NATIVE/char3.zyng)"
check_magic "$NGRAM_MMAP" "ZYNG0001"

if [ -n "${ZHIYIN_GGUF:-}" ]; then
  GGUF_SRC="$ZHIYIN_GGUF"
  [ -f "$GGUF_SRC" ] || die "GGUF model not found at $GGUF_SRC"
else
  GGUF_SRC="$(find_model "$GGUF_MODEL_NAME")" \
    || die "GGUF model $GGUF_MODEL_NAME not found in $DATA_SRC/models or $NATIVE"
fi
check_magic "$GGUF_SRC" "GGUF"
GGUF_BASE="$(bundled_name "$(basename "$GGUF_SRC")")"
GGUF_STEM="${GGUF_BASE%.gguf}"

# The runtime cannot tell another model's PLE table from the right one, so only
# files beside the GGUF count, unless ZHIYIN_PLE names one.
PLE_SRC="${ZHIYIN_PLE:-}"
[ -n "$PLE_SRC" ] \
  || PLE_SRC="$(find_ple "$GGUF_SRC" || find_first_file "$(dirname "$GGUF_SRC")/ple_layer0.zyple")" \
  || die "no ZYPLE001 PLE sidecar beside $GGUF_SRC (or set ZHIYIN_PLE)"
check_magic "$PLE_SRC" "ZYPLE001"

GGUF_SRC_STEM="${GGUF_SRC%.gguf}"
GGUF_SRC_NOQUANT="$(strip_quant "$GGUF_SRC_STEM")"
GGUF_NOQUANT="$(strip_quant "$GGUF_STEM")"
NATIVE_STEM="${GGUF_NOQUANT#zhiyin-2.1-}"
TOKENIZER_SRC="$(find_first_file \
  "${ZHIYIN_TOKENIZER:-}" \
  "$GGUF_SRC_STEM.tokenizer.json" \
  "$GGUF_SRC_NOQUANT.tokenizer.json" \
  "$GGUF_SRC_NOQUANT-tokenizer.json" \
  "$DATA_SRC/models/tokenizer.json" \
  "$DATA_SRC/models/zhiyin-2.1-motif-0.1b-mlx-8bit/tokenizer.json" \
  "$DATA_SRC/models/zhiyin-2.1-tone-30m-mlx-8bit/tokenizer.json")" \
  || die "tokenizer.json not found for $GGUF_BASE"

TOK_SRC_STEM="${TOKENIZER_SRC%.json}"
TOK_SRC_BASE="$(printf '%s' "$TOK_SRC_STEM" | sed -E 's/[-.]tokenizer$//')"
if [ -n "${ZHIYIN_TOKENIZER_ZYTOK:-}" ]; then
  [ -f "$ZHIYIN_TOKENIZER_ZYTOK" ] || die "ZYTOK001 tokenizer not found at $ZHIYIN_TOKENIZER_ZYTOK"
  TOKENIZER_ZYTOK_SRC="$ZHIYIN_TOKENIZER_ZYTOK"
elif [ -n "${ZHIYIN_TOKENIZER:-}" ]; then
  TOKENIZER_ZYTOK_SRC="$(find_first_file \
    "$TOK_SRC_STEM.zytok" \
    "$TOK_SRC_BASE.zytok" || true)"
else
  TOKENIZER_ZYTOK_SRC="$(find_first_file \
    "$TOK_SRC_STEM.zytok" \
    "$TOK_SRC_BASE.zytok" \
    "$GGUF_SRC_STEM.zytok" \
    "$GGUF_SRC_STEM.tokenizer.zytok" \
    "$GGUF_SRC_NOQUANT.zytok" \
    "$GGUF_SRC_NOQUANT.tokenizer.zytok" \
    "$GGUF_SRC_NOQUANT-tokenizer.zytok" \
    "$DATA_SRC/models/$GGUF_STEM.zytok" \
    "$DATA_SRC/models/$GGUF_NOQUANT.zytok" \
    "$DATA_SRC/models/tokenizer.zytok" \
    "$NATIVE/$NATIVE_STEM.zytok" \
    "$NATIVE/$NATIVE_STEM-tokenizer.zytok" \
    "$NATIVE/tokenizer.zytok" || true)"
fi
if [ -n "$TOKENIZER_ZYTOK_SRC" ]; then
  check_magic "$TOKENIZER_ZYTOK_SRC" "ZYTOK001"
fi

V03_FILES=(
  models/v03/a0829_monotone_lgbm.txt
  models/v03/a0572_dirichlet_channel.npz
)
for f in "${V03_FILES[@]}"; do
  [ -f "$DATA_SRC/$f" ] || die "$DATA_SRC/$f is missing"
done
[ -f "$DATA_SRC/mcbopomofo/LICENSE.txt" ] \
  || die "$DATA_SRC/mcbopomofo/LICENSE.txt is missing (the lexicon's MIT license must ship with it): run tools/fetch_data.sh"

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
# -dead_strip leaves out what nothing calls, such as the sockets of Rust's std.
LLAMA_LINK_FLAGS+=(-lggml-base -lc++ -Xlinker -dead_strip)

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
  install -m 0644 "$DATA_SRC/$f" "$RES/data/$f"
done

install -m 0644 "$GGUF_SRC" "$RES/data/models/$GGUF_BASE"
install -m 0644 "$PLE_SRC" "$RES/data/models/$GGUF_STEM.ple_layer0.zyple"
install -m 0644 "$TOKENIZER_SRC" "$RES/data/models/tokenizer.json"
if [ -n "$TOKENIZER_ZYTOK_SRC" ]; then
  install -m 0644 "$TOKENIZER_ZYTOK_SRC" "$RES/data/models/tokenizer.zytok"
elif command -v "${PYTHON:-python3}" >/dev/null 2>&1 && [ -f "$ROOT/tools/export_tokenizer_native.py" ]; then
  "${PYTHON:-python3}" "$ROOT/tools/export_tokenizer_native.py" \
    --in "$TOKENIZER_SRC" --out "$RES/data/models/tokenizer.zytok"
  chmod 0644 "$RES/data/models/tokenizer.zytok"
fi

TONE_GGUF_BASE="$(bundled_name "$TONE_GGUF_NAME")"
if [ "$INCLUDE_TONE_MODEL" = "1" ] && [ "$GGUF_BASE" != "$TONE_GGUF_BASE" ]; then
  TONE_GGUF="$(find_model "$TONE_GGUF_BASE")" \
    || die "INCLUDE_TONE_MODEL=1 set, but $TONE_GGUF_BASE not found in $DATA_SRC/models or $NATIVE"
  TONE_PLE="$(find_ple "$TONE_GGUF")" \
    || die "INCLUDE_TONE_MODEL=1 set, but no ZYPLE001 sidecar beside $TONE_GGUF"
  check_magic "$TONE_GGUF" "GGUF"
  check_magic "$TONE_PLE" "ZYPLE001"
  install -m 0644 "$TONE_GGUF" "$RES/data/models/$TONE_GGUF_BASE"
  install -m 0644 "$TONE_PLE" "$RES/data/models/${TONE_GGUF_BASE%.gguf}.ple_layer0.zyple"
fi

# Model and lexicon licenses.
install -m 0644 "$HERE/MODEL_LICENSE.txt" "$RES/data/models/LICENSE"
install -m 0644 "$DATA_SRC/mcbopomofo/LICENSE.txt" "$RES/data/mcbopomofo/LICENSE.txt"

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
if [ -f "$RES/data/models/tokenizer.zytok" ]; then
  check_magic "$RES/data/models/tokenizer.zytok" "ZYTOK001"
fi

# 3. Nothing personal: no file of data/personal/, by name or content hash.
: > "$WORK/personal.sha"
for personal in "$ROOT/data/personal" "$DATA_SRC/personal"; do
  [ -d "$personal" ] || continue
  find -H "$personal" -type f -size +64c -exec shasum -a 256 {} + | awk '{print $1}' >> "$WORK/personal.sha"
done
if [ -s "$WORK/personal.sha" ]; then
  sort -u -o "$WORK/personal.sha" "$WORK/personal.sha"
  find "$APP" -type f -exec shasum -a 256 {} + | awk '{print $1}' | sort -u > "$WORK/app.sha"
  [ -z "$(comm -12 "$WORK/personal.sha" "$WORK/app.sha")" ] || die "a file of data/personal/ is inside the app"
else
  echo "build_app.sh: warning: no data/personal/ here to compare the app with by content" >&2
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
# NSHomeDirectory() ignores HOME; CFFIXED_USER_HOME is what moves it.
env -i HOME="$SMOKE_HOME" CFFIXED_USER_HOME="$SMOKE_HOME" "$APP/Contents/MacOS/Zhiyin" --status \
  || die "native smoke test (Zhiyin --status) failed"

xattr -cr "$APP"
du -sh "$APP"
echo "built $APP (v1.0 native, unsigned; next: release/sign.sh)"
