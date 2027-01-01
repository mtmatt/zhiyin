#!/bin/bash
# Assembles the standalone zero-Python Linux native release archive of 知音 (Zhiyin):
#   build/dist/zhiyin-<VERSION>-linux-<ARCH>.tar.gz
#   build/dist/zhiyin-<VERSION>-linux-<ARCH>.tar.gz.sha256
#
# Layout inside zhiyin-<VERSION>-linux-<ARCH>/:
#   lib/libzhiyin_core.so               Native Rust engine C-ABI library (zero Python)
#   libexec/ibus-engine-zhiyin          Native C IBus engine (calls zy_engine_* directly)
#   lib/fcitx5/zhiyin.so                Native C++ Fcitx5 addon (when Fcitx5Core is present)
#   share/fcitx5/addon/zhiyin.conf      Fcitx5 addon descriptor
#   share/fcitx5/inputmethod/zhiyin.conf Fcitx5 input method descriptor
#   bin/zhiyin-smoke-test               Native C-ABI smoke test binary
#   share/zhiyin/zhiyin.png             Icon
#   share/zhiyin/BUNDLED                Marks a bundled run (user data -> ~/.local/share/zhiyin)
#   share/zhiyin/packs/                 Optional domain packs (acg, medical, taiwan_local)
#   data/                               Native mmap data (ZYLX0001 / ZYNG0001 when present,
#                                       lexicon fallback files), GGUF, ZYPLE001, ZYTOK001, v03 ranker
#   install.sh / uninstall.sh           One-command installer & uninstaller (installs to /opt/zhiyin)
#   LICENSE, THIRD_PARTY_NOTICES.md
#
# Zero Python is bundled or required at runtime.
#
# Usage: release/build_linux.sh [VERSION] [--static-llama-dir DIR] [--skip-fcitx5] [--skip-ibus]
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
VERSION=""
STATIC_LLAMA_DIR="${ZHIYIN_LLAMA_STATIC_DIR:-}"
SKIP_IBUS=0
SKIP_FCITX5=0

while [ $# -gt 0 ]; do
  case "$1" in
    --static-llama-dir)
      STATIC_LLAMA_DIR="${2:?missing value for --static-llama-dir}"
      shift 2
      ;;
    --skip-ibus)
      SKIP_IBUS=1
      shift
      ;;
    --skip-fcitx5)
      SKIP_FCITX5=1
      shift
      ;;
    -*)
      echo "usage: $0 [VERSION] [--static-llama-dir DIR] [--skip-ibus] [--skip-fcitx5]" >&2
      exit 2
      ;;
    *)
      VERSION="$1"
      shift
      ;;
  esac
done

VERSION="${VERSION:-$(tr -d '[:space:]' < "$HERE/VERSION")}"
ARCH="$(uname -m)"
DIST="$ROOT/build/dist"
STAGE_NAME="zhiyin-${VERSION}-linux-${ARCH}"
STAGE="$DIST/$STAGE_NAME"
ARCHIVE="$DIST/${STAGE_NAME}.tar.gz"

GGUF_NAME="${GGUF_NAME:-zhiyin-2.1-motif-0.1b-q8_0.gguf}"
ZYPLE_NAME="${ZYPLE_NAME:-${GGUF_NAME%.gguf}.ple_layer0.zyple}"

die() { echo "build_linux.sh: $*" >&2; exit 1; }

check_magic() {
  local file="$1"
  local expected="$2"
  local actual
  actual="$(LC_ALL=C head -c "${#expected}" "$file" 2>/dev/null || true)"
  [ "$actual" = "$expected" ] || die "$file: bad magic header (expected '$expected', got '$actual')"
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
[ "$(uname -s)" = Linux ] || die "build on Linux (x86_64 or aarch64)"
command -v cargo >/dev/null 2>&1 || die "cargo (Rust toolchain) is required to build zhiyin-core"
command -v cc >/dev/null 2>&1 || die "a C compiler (cc) is required to build native Linux frontends"

# --- Validate runtime data & magic headers ---------------------------------
GGUF_SRC="${ZHIYIN_GGUF:-$ROOT/data/models/$GGUF_NAME}"
[ -f "$GGUF_SRC" ] \
  || die "$GGUF_SRC is missing: export it with tools/export_zhiyin2_gguf.py"
check_magic "$GGUF_SRC" "GGUF"

GGUF_BASE="$(basename "$GGUF_SRC")"
GGUF_STEM="${GGUF_BASE%.gguf}"
GGUF_NOQUANT="$(printf '%s' "$GGUF_STEM" | sed -E 's/-(q8_0|q4_0|q4_k_m|f16|bf16)$//')"
NATIVE="${ZHIYIN_NATIVE_MODELS:-$ROOT/build/native_models}"
NATIVE_STEM="${GGUF_NOQUANT#zhiyin-2.1-}"

PLE_SRC="$(find_first_file \
  "${ZHIYIN_PLE:-}" \
  "$ROOT/data/models/$ZYPLE_NAME" \
  "$ROOT/data/models/$GGUF_STEM.ple_layer0.zyple" \
  "$ROOT/data/models/$GGUF_STEM.zyple" \
  "$ROOT/data/models/$GGUF_NOQUANT.ple_layer0.zyple" \
  "$ROOT/data/models/$GGUF_NOQUANT.zyple" \
  "$ROOT/data/models/ple_layer0.zyple")" \
  || die "ZYPLE001 PLE sidecar for $GGUF_BASE is missing: export it with tools/export_ple_native.py"
check_magic "$PLE_SRC" "ZYPLE001"

TOKENIZER_SRC="$(find_first_file \
  "${ZHIYIN_TOKENIZER:-}" \
  "$ROOT/data/models/$GGUF_STEM.tokenizer.json" \
  "$ROOT/data/models/$GGUF_NOQUANT.tokenizer.json" \
  "$ROOT/data/models/tokenizer.json" \
  "$ROOT/data/models/zhiyin-2.1-motif-0.1b-mlx-8bit/tokenizer.json" \
  "$ROOT/data/models/zhiyin-2.1-tone-30m-mlx-8bit/tokenizer.json")" \
  || die "tokenizer.json is required for $GGUF_BASE (set ZHIYIN_TOKENIZER or place data/models/tokenizer.json)"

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
    "$ROOT/data/models/$GGUF_STEM.zytok" \
    "$ROOT/data/models/$GGUF_STEM.tokenizer.zytok" \
    "$ROOT/data/models/$GGUF_NOQUANT.zytok" \
    "$ROOT/data/models/$GGUF_NOQUANT.tokenizer.zytok" \
    "$ROOT/data/models/$GGUF_NOQUANT-tokenizer.zytok" \
    "$ROOT/data/models/tokenizer.zytok" \
    "$NATIVE/$NATIVE_STEM.zytok" \
    "$NATIVE/$NATIVE_STEM-tokenizer.zytok" \
    "$NATIVE/tokenizer.zytok" || true)"
fi
if [ -n "$TOKENIZER_ZYTOK_SRC" ]; then
  check_magic "$TOKENIZER_ZYTOK_SRC" "ZYTOK001"
fi

[ -d "$ROOT/data/models/v03" ] \
  || die "data/models/v03 is missing"
[ -f "$ROOT/data/models/v03/a0829_monotone_lgbm.txt" ] \
  || die "data/models/v03/a0829_monotone_lgbm.txt is missing"

HAS_ZYLX=0
LEXICON_MMAP=""
if LEXICON_MMAP="$(find_first_file "${ZHIYIN_LEXICON_MMAP:-}" "$ROOT/data/lexicon.zylx")"; then
  check_magic "$LEXICON_MMAP" "ZYLX0001"
  HAS_ZYLX=1
fi
TEXT_LEXICON_FILES=(
  mcbopomofo/BPMFBase.txt
  mcbopomofo/BPMFMappings.txt
  mcbopomofo/phrase.occ
  corpora/ptt/lexicon.txt
  corpora/ptt/counts.occ
  corpora/domain/lexicon.txt
  corpora/domain/counts.occ
)
if [ "$HAS_ZYLX" -eq 0 ]; then
  for f in "${TEXT_LEXICON_FILES[@]}"; do
    [ -f "$ROOT/data/$f" ] || die "data/lexicon.zylx not found and fallback data/$f is missing"
  done
fi

NGRAM_MMAP=""
if NGRAM_MMAP="$(find_first_file \
  "${ZHIYIN_NGRAM_MMAP:-}" \
  "$ROOT/data/corpora/ptt/char3.zyng" \
  "$ROOT/data/ngram.zyng")"; then
  check_magic "$NGRAM_MMAP" "ZYNG0001"
fi

echo "== 知音 $VERSION (Native v1.0, zero Python) for Linux $ARCH -> $ARCHIVE"
rm -rf "$STAGE" "$ARCHIVE" "$ARCHIVE.sha256"
mkdir -p "$STAGE/lib" "$STAGE/libexec" "$STAGE/bin" "$STAGE/share/zhiyin/packs" "$STAGE/data/models/v03"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# --- Build Rust zhiyin-core (libzhiyin_core.so) ----------------------------
echo "== Building rust/zhiyin-core (release)"
CARGO_ARGS=(build --manifest-path "$ROOT/rust/Cargo.toml" --release -p zhiyin-core)
if [ -n "$STATIC_LLAMA_DIR" ]; then
  export ZHIYIN_LLAMA_STATIC_DIR="$STATIC_LLAMA_DIR"
  CARGO_ARGS+=(--features zhiyin-lm/static-llama)
fi
cargo "${CARGO_ARGS[@]}"

CORE_SO="$ROOT/rust/target/release/libzhiyin_core.so"
[ -f "$CORE_SO" ] || die "expected $CORE_SO after cargo build"
install -m 0755 "$CORE_SO" "$STAGE/lib/libzhiyin_core.so"

# --- Build Native Linux Frontends (IBus C + Fcitx5 C++ + smoke_test) -------
NATIVE_DIR="$ROOT/ime/linux/native"
ZY_INC="$ROOT/rust/zhiyin-core/include"
ZY_LIB="$ROOT/rust/target/release"

echo "== Building standalone C smoke test"
cc -std=c11 -O2 -Wall -Wextra -Wpedantic -D_GNU_SOURCE -D_POSIX_C_SOURCE=200809L \
  -I"$ZY_INC" "$NATIVE_DIR/smoke_test.c" \
  -L"$ZY_LIB" -Wl,-rpath,'$ORIGIN/../lib' -lzhiyin_core -lpthread -ldl \
  -o "$STAGE/bin/zhiyin-smoke-test"

BUILT_IBUS=0
if [ "$SKIP_IBUS" -eq 0 ]; then
  if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists ibus-1.0; then
    echo "== Building native C IBus engine (ibus-engine-zhiyin)"
    make -C "$NATIVE_DIR" ibus-engine-zhiyin \
      ZY_INCDIR="$ZY_INC" ZY_LIBDIR="$ZY_LIB" \
      PREFIX=/opt/zhiyin VERSION="$VERSION"
    install -m 0755 "$NATIVE_DIR/ibus-engine-zhiyin" "$STAGE/libexec/ibus-engine-zhiyin"
    BUILT_IBUS=1
  else
    echo "warning: ibus-1.0 dev headers not found (libibus-1.0-dev); skipping IBus build" >&2
  fi
fi

BUILT_FCITX5=0
if [ "$SKIP_FCITX5" -eq 0 ]; then
  if command -v cmake >/dev/null 2>&1 && command -v c++ >/dev/null 2>&1; then
    FCITX_BUILD="$WORK/fcitx5-build"
    if cmake -S "$NATIVE_DIR" -B "$FCITX_BUILD" \
         -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_INSTALL_PREFIX="$STAGE" \
         -DCMAKE_INSTALL_LIBDIR=lib \
         -DZHIYIN_RUNTIME_LIBDIR=/opt/zhiyin/lib \
         -DZHIYIN_CORE_INCLUDE_DIR="$ZY_INC" \
         -DZHIYIN_CORE_LIB_DIR="$ZY_LIB" \
         -DBUILD_FCITX5_ADDON=ON \
         -DBUILD_IBUS_ENGINE=OFF \
         -DBUILD_SMOKE_TEST=OFF >"$WORK/fcitx5-configure.log" 2>&1; then
      echo "== Building native C++ Fcitx5 addon (zhiyin.so)"
      cmake --build "$FCITX_BUILD" --parallel
      cmake --install "$FCITX_BUILD"
      BUILT_FCITX5=1
    else
      echo "warning: cannot configure the Fcitx5 addon (needs libfcitx5core-dev, fcitx5-modules-dev); skipping Fcitx5 build:" >&2
      tail -n 25 "$WORK/fcitx5-configure.log" >&2
    fi
  fi
fi

[ "$BUILT_IBUS" -eq 1 ] || [ "$BUILT_FCITX5" -eq 1 ] \
  || die "neither IBus nor Fcitx5 frontend could be built (install libibus-1.0-dev and/or libfcitx5core-dev)"

# --- Bundle Assets, Domain Packs, Native mmap Data, GGUF, ZYPLE001, v03 ----
install -m 0644 "$NATIVE_DIR/zhiyin.png" "$STAGE/share/zhiyin/zhiyin.png"
install -m 0644 "$NATIVE_DIR/zhiyin.xml.in" "$STAGE/share/zhiyin/zhiyin.xml.in"
echo "Zhiyin $VERSION" > "$STAGE/share/zhiyin/BUNDLED"

for pack in "$ROOT"/packs/*/; do
  dest="$STAGE/share/zhiyin/packs/$(basename "$pack")"
  mkdir -p "$dest"
  install -m 0644 "$pack/pack.json" "$pack/lexicon.txt" "$pack/counts.occ" "$dest/"
done

# Native mmap lexicon (ZYLX0001) & char n-gram (ZYNG0001)
if [ "$HAS_ZYLX" -eq 1 ]; then
  install -m 0644 "$LEXICON_MMAP" "$STAGE/data/lexicon.zylx"
  check_magic "$STAGE/data/lexicon.zylx" "ZYLX0001"
else
  for f in "${TEXT_LEXICON_FILES[@]}"; do
    mkdir -p "$(dirname "$STAGE/data/$f")"
    install -m 0644 "$ROOT/data/$f" "$STAGE/data/$f"
  done
fi

if [ -n "$NGRAM_MMAP" ]; then
  mkdir -p "$STAGE/data/corpora/ptt"
  install -m 0644 "$NGRAM_MMAP" "$STAGE/data/corpora/ptt/char3.zyng"
  check_magic "$STAGE/data/corpora/ptt/char3.zyng" "ZYNG0001"
fi

# GGUF backbone, interleaved ZYPLE001 sidecar, required tokenizer.json + companion ZYTOK001, v03 ranker
install -m 0644 "$GGUF_SRC" "$STAGE/data/models/$GGUF_BASE"
install -m 0644 "$PLE_SRC" "$STAGE/data/models/$GGUF_STEM.ple_layer0.zyple"
install -m 0644 "$TOKENIZER_SRC" "$STAGE/data/models/tokenizer.json"
if [ -n "$TOKENIZER_ZYTOK_SRC" ]; then
  install -m 0644 "$TOKENIZER_ZYTOK_SRC" "$STAGE/data/models/tokenizer.zytok"
elif command -v "${PYTHON:-python3}" >/dev/null 2>&1 && [ -f "$ROOT/tools/export_tokenizer_native.py" ]; then
  "${PYTHON:-python3}" "$ROOT/tools/export_tokenizer_native.py" \
    --in "$TOKENIZER_SRC" --out "$STAGE/data/models/tokenizer.zytok"
  chmod 0644 "$STAGE/data/models/tokenizer.zytok"
fi
check_magic "$STAGE/data/models/$GGUF_BASE" "GGUF"
check_magic "$STAGE/data/models/$GGUF_STEM.ple_layer0.zyple" "ZYPLE001"
if [ -f "$STAGE/data/models/tokenizer.zytok" ]; then
  check_magic "$STAGE/data/models/tokenizer.zytok" "ZYTOK001"
fi
for v03f in "$ROOT"/data/models/v03/*; do
  [ -f "$v03f" ] && install -m 0644 "$v03f" "$STAGE/data/models/v03/$(basename "$v03f")"
done

# Licenses
cp "$HERE/MODEL_LICENSE.txt" "$STAGE/data/models/LICENSE"
cp "$ROOT/LICENSE" "$STAGE/LICENSE"
cp "$HERE/THIRD_PARTY_NOTICES.md" "$STAGE/THIRD_PARTY_NOTICES.md"
if [ -f "$ROOT/data/mcbopomofo/LICENSE.txt" ]; then
  mkdir -p "$STAGE/data/mcbopomofo"
  cp "$ROOT/data/mcbopomofo/LICENSE.txt" "$STAGE/data/mcbopomofo/LICENSE.txt"
fi

# --- One-click native installer & uninstaller (zero Python, zero daemon) ---
cat > "$STAGE/install.sh" <<'INSTALL_EOF'
#!/bin/sh
# Install 知音 (Zhiyin v1.0) native zero-Python bundle for Linux (IBus / Fcitx5).
# Installs files into /opt/zhiyin and registers IBus and/or Fcitx5 components.
# No Python and no background ranking daemon are installed.
set -eu

SRC=$(cd "$(dirname "$0")" && pwd)
DEST="${ZHIYIN_PREFIX:-/opt/zhiyin}"
IBUS_XML="/usr/share/ibus/component/zhiyin.xml"
LEGACY_UNIT="zhiyin-engine.service"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"

if [ "$(id -u)" -eq 0 ]; then
  echo "請不要直接用 sudo 執行 install.sh；腳本會在需要權限的步驟自動呼叫 sudo。" >&2
  exit 1
fi

# Clean up any legacy 0.7.x Python ranking daemon if upgrading.
if command -v systemctl >/dev/null 2>&1; then
  systemctl --user disable --now "$LEGACY_UNIT" 2>/dev/null || true
  rm -f "$UNIT_DIR/$LEGACY_UNIT"
  systemctl --user daemon-reload 2>/dev/null || true
fi

echo "== 安裝原生檔案至 $DEST"
sudo mkdir -p "$DEST"
sudo rm -rf "$DEST/python" "$DEST/engine" "$DEST/lib" "$DEST/libexec" "$DEST/bin" "$DEST/share" "$DEST/data"
sudo cp -a "$SRC/lib" "$SRC/libexec" "$SRC/bin" "$SRC/share" "$SRC/data" \
  "$SRC/LICENSE" "$SRC/THIRD_PARTY_NOTICES.md" "$SRC/uninstall.sh" "$DEST/"
sudo chmod 755 "$DEST/uninstall.sh" "$DEST/bin/zhiyin-smoke-test"

VERSION="$(awk '{print $2}' "$DEST/share/zhiyin/BUNDLED" 2>/dev/null || echo 1.0.0)"

if [ -x "$DEST/libexec/ibus-engine-zhiyin" ]; then
  echo "== 註冊原生 IBus 輸入法 ($IBUS_XML)"
  TMP=$(mktemp)
  sed \
    -e "s|@LIBEXECDIR@|$DEST/libexec|g" \
    -e "s|@DATADIR@|$DEST/share/zhiyin|g" \
    -e "s|@VERSION@|$VERSION|g" \
    "$DEST/share/zhiyin/zhiyin.xml.in" > "$TMP"
  sudo install -d "$(dirname "$IBUS_XML")"
  sudo install -m 0644 "$TMP" "$IBUS_XML"
  rm -f "$TMP"
  if command -v ibus >/dev/null 2>&1; then
    ibus restart 2>/dev/null || true
  fi
fi

if [ -f "$DEST/lib/fcitx5/zhiyin.so" ]; then
  FCITX_LIB=""
  for cand in /usr/lib/x86_64-linux-gnu/fcitx5 /usr/lib/aarch64-linux-gnu/fcitx5 /usr/lib64/fcitx5 /usr/lib/fcitx5; do
    if [ -d "$cand" ]; then
      FCITX_LIB="$cand"
      break
    fi
  done
  if [ -n "$FCITX_LIB" ]; then
    echo "== 註冊原生 Fcitx5 模組 ($FCITX_LIB)"
    sudo install -m 0755 "$DEST/lib/fcitx5/zhiyin.so" "$FCITX_LIB/zhiyin.so"
    sudo install -d /usr/share/fcitx5/addon /usr/share/fcitx5/inputmethod /usr/share/icons/hicolor/128x128/apps
    sudo install -m 0644 "$DEST/share/fcitx5/addon/zhiyin.conf" /usr/share/fcitx5/addon/zhiyin.conf
    sudo install -m 0644 "$DEST/share/fcitx5/inputmethod/zhiyin.conf" /usr/share/fcitx5/inputmethod/zhiyin.conf
    sudo install -m 0644 "$DEST/share/zhiyin/zhiyin.png" /usr/share/icons/hicolor/128x128/apps/zhiyin.png
    if command -v fcitx5-remote >/dev/null 2>&1; then
      fcitx5-remote -r 2>/dev/null || true
    fi
  fi
fi

echo ""
echo "安裝完成！（純原生零 Python 版本，無需背景服務）"
echo "請在 IBus 或 Fcitx5 輸入法設定加入「中文 (台灣) → 知音」。"
echo "如需移除：執行 $DEST/uninstall.sh（加 --purge 一併刪除個人詞頻資料）。"
INSTALL_EOF

cat > "$STAGE/uninstall.sh" <<'UNINSTALL_EOF'
#!/bin/sh
# Uninstall 知音 (Zhiyin v1.0) native bundle for Linux.
# Usage: /opt/zhiyin/uninstall.sh [--purge]
set -eu

DEST="${ZHIYIN_PREFIX:-/opt/zhiyin}"
IBUS_XML="/usr/share/ibus/component/zhiyin.xml"
DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/zhiyin"
PURGE=0
[ "${1:-}" = "--purge" ] && PURGE=1

sudo rm -f "$IBUS_XML"
for cand in /usr/lib/x86_64-linux-gnu/fcitx5 /usr/lib/aarch64-linux-gnu/fcitx5 /usr/lib64/fcitx5 /usr/lib/fcitx5; do
  sudo rm -f "$cand/zhiyin.so"
done
sudo rm -f /usr/share/fcitx5/addon/zhiyin.conf \
           /usr/share/fcitx5/inputmethod/zhiyin.conf \
           /usr/share/icons/hicolor/128x128/apps/zhiyin.png
sudo rm -rf "$DEST"

if command -v ibus >/dev/null 2>&1; then
  ibus restart 2>/dev/null || true
fi
if command -v fcitx5-remote >/dev/null 2>&1; then
  fcitx5-remote -r 2>/dev/null || true
fi

if [ "$PURGE" -eq 1 ]; then
  rm -rf "$DATA_DIR"
  echo "已移除知音與個人詞頻資料 ($DATA_DIR)。"
else
  echo "已移除知音（個人詞頻保留於 $DATA_DIR；加 --purge 可一併刪除）。"
fi
UNINSTALL_EOF
chmod 755 "$STAGE/install.sh" "$STAGE/uninstall.sh"

# --- Privacy, Zero-Python & Native Smoke Checks ----------------------------
if [ -d "$ROOT/data/personal" ]; then
  find -H "$ROOT/data/personal" -type f -size +64c -exec sha256sum {} + | awk '{print $1}' | sort -u > "$WORK/personal.sha"
  find "$STAGE" -type f -exec sha256sum {} + | awk '{print $1}' | sort -u > "$WORK/stage.sha"
  [ -z "$(comm -12 "$WORK/personal.sha" "$WORK/stage.sha")" ] || die "a file of data/personal/ is inside the bundle"
fi

personal_files="$(find "$STAGE/data" -name 'model*.json' -o -name 'ime_log*.jsonl' -o -name 'messages.jsonl')"
[ -z "$personal_files" ] || die "personal files found inside the bundle:
$personal_files"

python_files="$(find "$STAGE" -name '*.py' -o -name '*.pyc' -o -name '*.pyo' -o -name 'python3*')"
[ -z "$python_files" ] || die "Python runtime files must NOT be bundled in v1.0:
$python_files"

SMOKE_HOME="$WORK/home"
mkdir -p "$SMOKE_HOME"
(
  cd "$SMOKE_HOME"
  env -i HOME="$SMOKE_HOME" PATH="/usr/bin:/bin" \
    ZHIYIN_PREFIX="$STAGE" ZHIYIN_DATA_DIR="$STAGE/data" \
    "$STAGE/bin/zhiyin-smoke-test" \
      --data-dir "$STAGE/data" \
      --gguf "$STAGE/data/models/$GGUF_BASE" \
      --ple "$STAGE/data/models/$GGUF_STEM.ple_layer0.zyple" \
      --tokenizer "$STAGE/data/models/tokenizer.json" \
      --v03-dir "$STAGE/data/models/v03" \
      --packs-dir "$STAGE/share/zhiyin/packs"
) || die "native C smoke test failed on staged bundle"

# --- Archive ---------------------------------------------------------------
tar -C "$DIST" -czf "$ARCHIVE" "$STAGE_NAME"
(cd "$DIST" && sha256sum "$(basename "$ARCHIVE")" > "$(basename "$ARCHIVE").sha256")
du -sh "$STAGE" "$ARCHIVE"
echo "built $ARCHIVE (zero Python)"
