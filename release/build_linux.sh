#!/bin/bash
# Assembles the standalone Linux x86_64 release archive of 知音 (Zhiyin):
#   build/dist/zhiyin-<VERSION>-linux-x86_64.tar.gz
#   build/dist/zhiyin-<VERSION>-linux-x86_64.tar.gz.sha256
#
# Layout inside zhiyin-<VERSION>-linux-x86_64/:
#   python/                    CPython 3.12 (python-build-standalone) + llama-cpp-python
#   engine/zhiyin/             engine/, lm.py, llama_lm.py, collision_stats.py,
#                              char_ngram.py, platforms.py
#   engine/ime/                server.py, sync.py, settings.py, linux/ibus/ibus_zhiyin.py,
#                              linux/ibus/zhiyin.png
#   engine/packs/              the optional domain packs
#   engine/BUNDLED             marks a bundled run (user data -> ~/.local/share/zhiyin)
#   data/                      McBopomofo lexicon, PTT n-gram table, Qwen3-0.6B GGUF
#   install.sh / uninstall.sh  one-command installer & uninstaller (installs to /opt/zhiyin)
#   LICENSE, THIRD_PARTY_NOTICES.md
#
# Usage: release/build_linux.sh [VERSION] [--wheel-dir DIR]
# Needs: Linux x86_64, cmake + C/C++ compiler (to build llama-cpp-python if not
# cached in --wheel-dir), data/ from tools/fetch_data.sh, and
# data/models/zhiyin-1-motif-0.1b-q8_0.gguf.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
VERSION=""
WHEEL_DIR=""

while [ $# -gt 0 ]; do
  case "$1" in
    --wheel-dir)
      WHEEL_DIR="${2:?missing value for --wheel-dir}"
      shift 2
      ;;
    -*)
      echo "usage: $0 [VERSION] [--wheel-dir DIR]" >&2
      exit 2
      ;;
    *)
      VERSION="$1"
      shift
      ;;
  esac
done

VERSION="${VERSION:-$(tr -d '[:space:]' < "$HERE/VERSION")}"
DIST="$ROOT/build/dist"
CACHE="$ROOT/build/cache"
STAGE_NAME="zhiyin-${VERSION}-linux-x86_64"
STAGE="$DIST/$STAGE_NAME"
ARCHIVE="$DIST/${STAGE_NAME}.tar.gz"

# CPython 3.12.16 from python-build-standalone (matches release/build_app.sh).
PYTHON_URL="https://github.com/astral-sh/python-build-standalone/releases/download/20261208/cpython-3.12.16%2B20261208-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
PYTHON_SHA256="540c6895268822c90e4e285ce22badfce6846c3b36cf8aef62be97cd081a6b0b"
GGUF_NAME="${GGUF_NAME:-zhiyin-2.1-motif-0.1b-q8_0.gguf}"
PLE_NAME="${GGUF_NAME%.gguf}.ple_layer0.npz"

die() { echo "build_linux.sh: $*" >&2; exit 1; }

[[ "$VERSION" =~ ^[0-9]+(\.[0-9]+){1,2}$ ]] || die "version '$VERSION' is not like 1.2 or 1.2.3"
[ "$(uname -s)" = Linux ] || die "build on Linux x86_64 (use OrbStack or GitHub Actions ubuntu-latest)"
[ "$(uname -m)" = x86_64 ] || die "expected x86_64 Linux, got $(uname -m)"

DATA_FILES=(
  mcbopomofo/BPMFBase.txt
  mcbopomofo/BPMFMappings.txt
  mcbopomofo/phrase.occ
  corpora/ptt/lexicon.txt
  corpora/ptt/counts.occ
  corpora/ptt/char3.pkl
  corpora/domain/lexicon.txt
  corpora/domain/counts.occ
  models/v03/a0829_monotone_lgbm.txt
  models/v03/a0572_dirichlet_channel.npz
)
for f in "${DATA_FILES[@]}"; do
  [ -f "$ROOT/data/$f" ] || die "data/$f is missing: run tools/fetch_data.sh"
done
[ -f "$ROOT/data/mcbopomofo/LICENSE.txt" ] \
  || die "data/mcbopomofo/LICENSE.txt is missing: run tools/fetch_data.sh"
[ -f "$ROOT/data/models/$GGUF_NAME" ] \
  || die "data/models/$GGUF_NAME is missing: build it with tools/quantize_gguf.py"

echo "== 知音 $VERSION for Linux x86_64 -> $ARCHIVE"
rm -rf "$STAGE" "$ARCHIVE" "$ARCHIVE.sha256"
mkdir -p "$STAGE" "$CACHE"

# --- Python ----------------------------------------------------------------
TARBALL="$CACHE/$(basename "$PYTHON_URL")"
if [ ! -f "$TARBALL" ]; then
  echo "downloading $PYTHON_URL"
  curl -fL --progress-bar -o "$TARBALL.part" "$PYTHON_URL"
  mv "$TARBALL.part" "$TARBALL"
fi
echo "$PYTHON_SHA256  $TARBALL" | sha256sum -c - >/dev/null \
  || die "$TARBALL does not match PYTHON_SHA256 (delete it to download again)"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
tar -xzf "$TARBALL" -C "$WORK"
[ -x "$WORK/python/bin/python3" ] || die "the tarball holds no python/bin/python3"
mv "$WORK/python" "$STAGE/python"
PY="$STAGE/python/bin/python3"
PYVER="$("$PY" -I -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
[ "$PYVER" = 3.12 ] || die "the bundled Python is $PYVER, not 3.12"
STDLIB="$STAGE/python/lib/python$PYVER"
SITE="$STDLIB/site-packages"

if [ -n "$WHEEL_DIR" ] && [ -d "$WHEEL_DIR" ]; then
  "$PY" -I -m pip install --no-cache-dir --find-links "$WHEEL_DIR" -r "$HERE/requirements-llama.txt"
else
  "$PY" -I -m pip install --no-cache-dir -r "$HERE/requirements-llama.txt"
fi
"$PY" -I -m pip check || die "runtime dependency check failed"

# Prune unneeded stdlib/build files to shrink the archive.
rm -rf "$STDLIB"/{test,idlelib,tkinter,turtledemo,ensurepip,lib2to3,pydoc_data} \
       "$STDLIB"/lib-dynload/_tkinter*.so "$SITE"/pip "$SITE"/pip-*.dist-info \
       "$STAGE"/python/include "$STAGE"/python/share "$STAGE"/python/lib/pkgconfig \
       "$STAGE"/python/lib/tcl* "$STAGE"/python/lib/tk* "$STAGE"/python/lib/itcl* "$STAGE"/python/lib/thread*
find "$STAGE/python/lib" -maxdepth 1 -name '*.a' -delete
find "$STAGE/python/bin" -mindepth 1 ! -name python3 ! -name "python$PYVER" -delete
# The daemon runs as a copy of the interpreter named zhiyind, so ps and
# system monitors name it instead of showing another python3.
cp "$STAGE/python/bin/python$PYVER" "$STAGE/python/bin/zhiyind"
find "$STDLIB" -type d \( -name tests -o -name test \) -prune -exec rm -rf {} +
find "$STAGE/python" -name __pycache__ -type d -prune -exec rm -rf {} +
find "$STAGE/python" -name '*.py[co]' -delete

# --- Engine ----------------------------------------------------------------
ENGINE="$STAGE/engine"
mkdir -p "$ENGINE/zhiyin" "$ENGINE/ime/linux/ibus"
for f in lm.py llama_lm.py collision_stats.py char_ngram.py platforms.py; do
  cp "$ROOT/zhiyin/$f" "$ENGINE/zhiyin/"
done
mkdir "$ENGINE/zhiyin/engine"
cp "$ROOT"/zhiyin/engine/*.py "$ENGINE/zhiyin/engine/"
for f in server.py sync.py settings.py; do
  cp "$ROOT/ime/$f" "$ENGINE/ime/"
done
cp "$ROOT/ime/linux/ibus/ibus_zhiyin.py" "$ROOT/ime/linux/ibus/zhiyin.png" "$ENGINE/ime/linux/ibus/"
chmod 755 "$ENGINE/ime/linux/ibus/ibus_zhiyin.py"
for pack in "$ROOT"/packs/*/; do
  dest="$ENGINE/packs/$(basename "$pack")"
  mkdir -p "$dest"
  install -m 0644 "$pack/pack.json" "$pack/lexicon.txt" "$pack/counts.occ" "$dest/"
done
echo "Zhiyin $VERSION" > "$ENGINE/BUNDLED"

"$PY" -I -m compileall -q --invalidation-mode unchecked-hash "$ENGINE" || die "the engine does not compile"
"$PY" -I -m compileall -q -j 0 --invalidation-mode unchecked-hash "$STDLIB" \
  || echo "warning: compileall reported errors; those files compile on import"

# --- Data & Licenses -------------------------------------------------------
for f in "${DATA_FILES[@]}"; do
  mkdir -p "$(dirname "$STAGE/data/$f")"
  install -m 0644 "$ROOT/data/$f" "$STAGE/data/$f"
done
mkdir -p "$STAGE/data/models"
install -m 0644 "$ROOT/data/models/$GGUF_NAME" "$STAGE/data/models/$GGUF_NAME"
if [ -f "$ROOT/data/models/$PLE_NAME" ]; then
  install -m 0644 "$ROOT/data/models/$PLE_NAME" "$STAGE/data/models/$PLE_NAME"
fi
# The model's license, always from the repository (not a copy in data/).
cp "$HERE/MODEL_LICENSE.txt" "$STAGE/data/models/LICENSE"
cp "$ROOT/LICENSE" "$STAGE/LICENSE"
cp "$HERE/THIRD_PARTY_NOTICES.md" "$STAGE/THIRD_PARTY_NOTICES.md"
cp "$ROOT/data/mcbopomofo/LICENSE.txt" "$STAGE/data/mcbopomofo/LICENSE.txt"

# --- One-click installer & uninstaller -------------------------------------
cat > "$STAGE/install.sh" <<'INSTALL_EOF'
#!/bin/sh
# Install 知音 (Zhiyin) standalone bundle for Linux (IBus).
# Installs files into /opt/zhiyin, registers the IBus component, and enables
# the systemd user service for the ranking daemon.
set -eu

SRC=$(cd "$(dirname "$0")" && pwd)
DEST="${ZHIYIN_PREFIX:-/opt/zhiyin}"
XML="/usr/share/ibus/component/zhiyin.xml"
UNIT="zhiyin-engine.service"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"

if [ "$(id -u)" -eq 0 ]; then
  echo "請不要直接用 sudo 執行 install.sh；腳本會在需要權限的步驟自動呼叫 sudo。" >&2
  exit 1
fi

python3 -c 'import gi; gi.require_version("IBus", "1.0")' 2>/dev/null || {
  echo "找不到 IBus 的 Python 套件 (gi / IBus 1.0)。" >&2
  echo "請先安裝系統套件，例如 Ubuntu/Debian：" >&2
  echo "  sudo apt install ibus python3-gi gir1.2-ibus-1.0" >&2
  exit 1
}

echo "== 停止舊版知音排序引擎（如有）"
systemctl --user stop "$UNIT" 2>/dev/null || true

echo "== 安裝檔案至 $DEST"
sudo mkdir -p "$DEST"
sudo rm -rf "$DEST/python" "$DEST/engine" "$DEST/data"
sudo cp -a "$SRC/python" "$SRC/engine" "$SRC/data" "$SRC/LICENSE" "$SRC/THIRD_PARTY_NOTICES.md" "$SRC/uninstall.sh" "$DEST/"
sudo chmod 755 "$DEST/uninstall.sh" "$DEST/engine/ime/linux/ibus/ibus_zhiyin.py"

echo "== 註冊 IBus 輸入法 ($XML)"
VERSION="$(awk '{print $2}' "$DEST/engine/BUNDLED" 2>/dev/null || echo 0.3.2)"
TMP=$(mktemp)
cat > "$TMP" <<XML_EOF
<?xml version="1.0" encoding="utf-8"?>
<component>
    <name>org.freedesktop.IBus.Zhiyin</name>
    <description>知音</description>
    <exec>/usr/bin/env python3 $DEST/engine/ime/linux/ibus/ibus_zhiyin.py --ibus</exec>
    <version>$VERSION</version>
    <author>zhiyin</author>
    <license>MIT</license>
    <homepage>https://github.com/mtmatt/zhiyin</homepage>
    <textdomain>zhiyin</textdomain>
    <engines>
        <engine>
            <name>zhiyin</name>
            <language>zh_TW</language>
            <license>MIT</license>
            <author>zhiyin</author>
            <layout>us</layout>
            <longname>知音</longname>
            <description>知音：每個字只打第一個注音，依前後文排序</description>
            <rank>0</rank>
            <symbol>知</symbol>
            <icon>$DEST/engine/ime/linux/ibus/zhiyin.png</icon>
        </engine>
    </engines>
</component>
XML_EOF
sudo install -m 0644 "$TMP" "$XML"
rm -f "$TMP"

if command -v systemctl >/dev/null 2>&1; then
  echo "== 安裝並啟動背景排序引擎 ($UNIT)"
  mkdir -p "$UNIT_DIR"
  cat > "$UNIT_DIR/$UNIT" <<UNIT_EOF
[Unit]
Description=知音 (Zhiyin) ranking daemon

[Service]
ExecStart="$DEST/python/bin/zhiyind" -I -B "$DEST/engine/ime/server.py" --redirect-output
Restart=on-failure
UMask=0077

[Install]
WantedBy=default.target
UNIT_EOF
  systemctl --user daemon-reload
  systemctl --user enable --now "$UNIT"
fi

if command -v ibus >/dev/null 2>&1; then
  ibus restart 2>/dev/null || true
fi

echo ""
echo "安裝完成！請在桌面「設定 → 鍵盤 → 輸入來源」加入「中文 (台灣) → 知音」。"
echo "如需移除：執行 $DEST/uninstall.sh（加 --purge 一併刪除個人詞頻資料）。"
INSTALL_EOF

cat > "$STAGE/uninstall.sh" <<'UNINSTALL_EOF'
#!/bin/sh
# Uninstall 知音 (Zhiyin) standalone bundle for Linux.
# Usage: /opt/zhiyin/uninstall.sh [--purge]
set -eu

DEST="${ZHIYIN_PREFIX:-/opt/zhiyin}"
XML="/usr/share/ibus/component/zhiyin.xml"
UNIT="zhiyin-engine.service"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/zhiyin"
PURGE=0
[ "${1:-}" = "--purge" ] && PURGE=1

if command -v systemctl >/dev/null 2>&1; then
  systemctl --user disable --now "$UNIT" 2>/dev/null || true
  rm -f "$UNIT_DIR/$UNIT"
  systemctl --user daemon-reload 2>/dev/null || true
fi

sudo rm -f "$XML"
sudo rm -rf "$DEST"

if command -v ibus >/dev/null 2>&1; then
  ibus restart 2>/dev/null || true
fi

if [ "$PURGE" -eq 1 ]; then
  rm -rf "$DATA_DIR"
  echo "已移除知音與個人詞頻資料 ($DATA_DIR)。"
else
  echo "已移除知音（個人詞頻保留於 $DATA_DIR；加 --purge 可一併刪除）。"
fi
UNINSTALL_EOF
chmod 755 "$STAGE/install.sh" "$STAGE/uninstall.sh"

# --- Privacy & Smoke Checks ------------------------------------------------
# find -H follows data/personal itself when it is a symlink; without -H, find
# would hash nothing and the check would always pass.
if [ -d "$ROOT/data/personal" ]; then
  find -H "$ROOT/data/personal" -type f -size +64c -exec sha256sum {} + | awk '{print $1}' | sort -u > "$WORK/personal.sha"
  find "$STAGE" -type f -exec sha256sum {} + | awk '{print $1}' | sort -u > "$WORK/stage.sha"
  [ -z "$(comm -12 "$WORK/personal.sha" "$WORK/stage.sha")" ] || die "a file of data/personal/ is inside the bundle"
fi
# Collected rather than tested with "if find ... | grep -q .": grep -q exits
# at the first match, find then dies of SIGPIPE if it is still writing, and
# under pipefail that makes the test false, so a large leak would pass. A
# failing find stops the build (set -e).
personal_files="$(find "$STAGE/data" -name 'model*.json' -o -name 'ime_log*.jsonl' -o -name 'messages.jsonl')"
[ -z "$personal_files" ] || die "personal files found inside the bundle:
$personal_files"

SMOKE_HOME="$WORK/home"
mkdir -p "$SMOKE_HOME"
env -i HOME="$SMOKE_HOME" PATH="/usr/bin:/bin" "$PY" -I -B -c "
import os, sys
sys.path.insert(0, '$ENGINE/zhiyin')
import engine, llama_lm, llama_cpp
assert engine.BUNDLED and os.path.samefile(engine.DATA, '$STAGE/data'), engine.DATA
assert engine.PERSONAL.startswith('$SMOKE_HOME/'), engine.PERSONAL
assert set(engine.find_packs()) == {'acg', 'medical', 'taiwan_local'} and not engine.enabled_packs(), engine.find_packs()
assert os.path.isfile(engine.GGUF_MODEL) and os.path.isfile(engine.NGRAM)
from engine.v03_ranker import PureNumpyLGBM
assert os.path.isfile(os.path.join(engine.V03_MODELS, 'a0829_monotone_lgbm.txt'))
assert os.path.isfile(os.path.join(engine.V03_MODELS, 'a0572_dirichlet_channel.npz'))
assert PureNumpyLGBM(os.path.join(engine.V03_MODELS, 'a0829_monotone_lgbm.txt')).num_features == 20
assert hasattr(llama_cpp.llama_context_default_params(), 'kv_unified')
print('smoke test OK:', engine.DATA, '| llama-cpp-python', llama_cpp.__version__)
"
for f in server.py sync.py settings.py; do
  env -i HOME="$SMOKE_HOME" PATH="/usr/bin:/bin" "$PY" -I -B "$ENGINE/ime/$f" --help >/dev/null \
    || die "bundled ime/$f failed --help"
done

# --- Archive ---------------------------------------------------------------
tar -C "$DIST" -czf "$ARCHIVE" "$STAGE_NAME"
(cd "$DIST" && sha256sum "$(basename "$ARCHIVE")" > "$(basename "$ARCHIVE").sha256")
du -sh "$STAGE" "$ARCHIVE"
echo "built $ARCHIVE"
