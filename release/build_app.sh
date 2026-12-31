#!/bin/bash
# Assembles the release build of 知音, build/dist/Zhiyin.app (unsigned: sign.sh
# signs it), for Apple silicon and macOS MIN_MACOS or later:
#
#   Contents/MacOS/Zhiyin              the input method (Swift, -O, arm64)
#   Contents/Info.plist                ime/macos/Info.plist without
#                                      ZhiyinServerCommand, so the app runs
#                                      the Python it carries (DaemonCommand
#                                      in ime/macos/EngineClient.swift)
#   Contents/Resources/python/         CPython from python-build-standalone,
#                                      with release/requirements-runtime.txt;
#                                      bin/zhiyind, a copy of its python3,
#                                      runs the daemon
#   Contents/Resources/org.zhiyin.engine.app.plist
#                                      the login agent, which postinstall
#                                      puts in /Library/LaunchAgents
#   Contents/Resources/engine/         zhiyin/engine/ and the modules it
#                                      imports, ime/server.py, sync.py,
#                                      settings.py, packs/ (the optional
#                                      domain packs), and the BUNDLED mark
#   Contents/Resources/data/           the lexicons, the PTT n-gram table,
#                                      the LM already quantized (MLX), and
#                                      the v0.3 ranking models
#   Contents/Resources/                LICENSE, THIRD_PARTY_NOTICES.md,
#                                      uninstall.sh, icon.tiff (menu bar),
#                                      AppIcon.icns (Finder, installer)
#
# Never data/personal/: the build fails if anything of it is found inside.
#
# Usage: release/build_app.sh [VERSION]   (default: release/VERSION)
# Needs: Xcode's swiftc, uv, network for the first download of Python and
# of the wheels (both cached in build/cache/), and the quantized model
# (tools/quantize_mlx.py).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
VERSION="${1:-$(tr -d '[:space:]' < "$HERE/VERSION")}"
MIN_MACOS="${MIN_MACOS:-14.0}"  # mlx publishes wheels for macOS 14 and later
DIST="$ROOT/build/dist"
APP="$DIST/Zhiyin.app"
CACHE="$ROOT/build/cache"
RES="$APP/Contents/Resources"

# CPython for the app: a python-build-standalone "install_only_stripped"
# build of 3.12 for aarch64-apple-darwin (the developer venv runs 3.12).
# Pick a release at https://github.com/astral-sh/python-build-standalone/releases,
# put its URL and the SHA-256 from that release's SHA256SUMS here. The
# tarball is checked against it before anything of it is used.
PYTHON_URL="https://github.com/astral-sh/python-build-standalone/releases/download/20261208/cpython-3.12.16%2B20261208-aarch64-apple-darwin-install_only_stripped.tar.gz"  # e.g. .../releases/download/<tag>/cpython-3.12.<n>+<tag>-aarch64-apple-darwin-install_only_stripped.tar.gz
PYTHON_SHA256="141b69743c3d14686cce46e5264152f8f906ae31d41b2d8e2987542606ce24c9"

# The LM folder tools/export_zhiyin2_mlx.py writes (engine.MLX_MODEL).
MLX_MODEL_NAME="${MLX_MODEL_NAME:-zhiyin-2.1-motif-0.1b-mlx-8bit}"

die() { echo "build_app.sh: $*" >&2; exit 1; }

[[ "$VERSION" =~ ^[0-9]+(\.[0-9]+){1,2}$ ]] || die "version '$VERSION' is not like 1.2 or 1.2.3"
if [ "$PYTHON_URL" = FILL_ME ] || [ "$PYTHON_SHA256" = FILL_ME ]; then
  die "set PYTHON_URL and PYTHON_SHA256 at the top of release/build_app.sh (see the comment there)"
fi
command -v uv >/dev/null || die "uv is needed (https://docs.astral.sh/uv/)"
[ "$(uname -m)" = arm64 ] || die "build on an Apple silicon Mac"

# The data the engine reads at run time (engine.LEXICON, engine.MODERN,
# engine.NGRAM, engine.MLX_MODEL); not new_words.tsv, ngrams.pkl or the
# posts, which only tools/modern_corpus.py and the evaluations read.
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
  || die "data/mcbopomofo/LICENSE.txt is missing (the lexicon's MIT license must ship with it): run tools/fetch_data.sh"
[ -f "$ROOT/data/models/$MLX_MODEL_NAME/config.json" ] \
  || die "data/models/$MLX_MODEL_NAME is missing: run .venv/bin/python tools/quantize_mlx.py"

echo "== 知音 $VERSION for macOS $MIN_MACOS+ (arm64) -> $APP"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$RES" "$CACHE"

# --- The input method ------------------------------------------------------
MAC="$ROOT/ime/macos"
# The same sources and frameworks as ime/macos/build.sh.
swiftc -O -swift-version 5 -target "arm64-apple-macos$MIN_MACOS" \
  -framework Cocoa -framework InputMethodKit -framework Carbon \
  "$MAC/main.swift" "$MAC/InputController.swift" "$MAC/Punctuation.swift" \
  "$MAC/CandidatePanel.swift" "$MAC/EngineClient.swift" "$MAC/Setup.swift" \
  "$MAC/UpdateChecker.swift" "$MAC/ScreenReader.swift" "$MAC/ScreenText.swift" \
  -o "$APP/Contents/MacOS/Zhiyin"

PLIST="$APP/Contents/Info.plist"
cp "$MAC/Info.plist" "$PLIST"
plutil -remove ZhiyinServerCommand "$PLIST"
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
cp "$HERE/LaunchAgents/org.zhiyin.engine.app.plist" "$HERE/LaunchAgents/org.zhiyin.register.plist" "$RES/"
plutil -lint "$RES/org.zhiyin.engine.app.plist" "$RES/org.zhiyin.register.plist" >/dev/null

# --- Python ----------------------------------------------------------------
TARBALL="$CACHE/$(basename "$PYTHON_URL")"
if [ ! -f "$TARBALL" ]; then
  echo "downloading $PYTHON_URL"
  curl -fL --progress-bar -o "$TARBALL.part" "$PYTHON_URL"
  mv "$TARBALL.part" "$TARBALL"
fi
echo "$PYTHON_SHA256  $TARBALL" | shasum -a 256 -c - >/dev/null \
  || die "$TARBALL does not match PYTHON_SHA256 (delete it to download again)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
tar -xzf "$TARBALL" -C "$WORK"
[ -x "$WORK/python/bin/python3" ] || die "the tarball holds no python/bin/python3"
mv "$WORK/python" "$RES/python"
PY="$RES/python/bin/python3"
PYVER="$("$PY" -I -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
[ "$PYVER" = 3.12 ] || die "the bundled Python is $PYVER, not 3.12"
STDLIB="$RES/python/lib/python$PYVER"
SITE="$STDLIB/site-packages"

# Wheels only (nothing compiled here), for arm64 macOS MIN_MACOS: uv picks
# wheels by the target platform, not by this Mac's newer macOS. Exactly the
# pinned list (--no-deps), then a check that nothing it needs is missing.
export UV_CACHE_DIR="$CACHE/uv"
export MACOSX_DEPLOYMENT_TARGET="$MIN_MACOS"
uv pip install --python "$PY" --break-system-packages --no-deps \
  --only-binary :all: --python-platform aarch64-apple-darwin \
  -r "$HERE/requirements-runtime.txt"
uv pip check --python "$PY" || die "a runtime dependency is missing from release/requirements-runtime.txt"
# Everything installed must be pinned there (pip itself comes with Python
# and is removed below).
normalize() { tr 'A-Z_.' 'a-z--'; }
# A freeze line is "name==version" or, for pip, "name @ file:///...".
installed="$(uv pip freeze --python "$PY" | sed -E 's/ *(==|@).*//' | normalize | grep -vx pip | sort)"
pinned="$(grep -E '^[A-Za-z]' "$HERE/requirements-runtime.txt" | sed 's/==.*//' | normalize | sort)"
[ "$installed" = "$pinned" ] || die "installed packages differ from the pinned list:
$(diff <(echo "$pinned") <(echo "$installed") || true)"

# The wheels' own minimum macOS (their platform tag) must not be past ours.
newest="$(cat "$SITE"/*.dist-info/WHEEL | sed -n 's/^Tag: .*macosx_\([0-9]*\)_\([0-9]*\)_.*/\1.\2/p' | sort -V | tail -1)"
if [ -n "$newest" ] && [ "$(printf '%s\n%s\n' "$newest" "$MIN_MACOS" | sort -V | tail -1)" != "$MIN_MACOS" ]; then
  die "a wheel needs macOS $newest, past MIN_MACOS=$MIN_MACOS: pin older versions, or build with MIN_MACOS=$newest"
fi

# Prune what the daemon never runs: tests, the GUI and packaging tools,
# headers and static libraries, and every cached bytecode file.
rm -rf "$STDLIB"/{test,idlelib,tkinter,turtledemo,ensurepip,lib2to3,pydoc_data} \
       "$STDLIB"/lib-dynload/_tkinter*.so "$SITE"/pip "$SITE"/pip-*.dist-info \
       "$RES"/python/include "$RES"/python/share "$RES"/python/lib/pkgconfig \
       "$RES"/python/lib/tcl* "$RES"/python/lib/tk* "$RES"/python/lib/itcl* "$RES"/python/lib/thread*
find "$RES/python/lib" -maxdepth 1 -name '*.a' -delete
find "$RES/python/bin" -mindepth 1 ! -name python3 ! -name "python$PYVER" -delete
# The daemon runs as a copy of the interpreter named zhiyind, so Activity
# Monitor and ps name it instead of showing another python3.
cp "$RES/python/bin/python$PYVER" "$RES/python/bin/zhiyind"
find "$STDLIB" -type d \( -name tests -o -name test \) -prune -exec rm -rf {} +
find "$RES/python" \( -name __pycache__ -type d -prune -exec rm -rf {} + \) -o \( -name '*.py[co]' -delete \)

# --- The engine --------------------------------------------------------------
# The checkout's layout, so each script finds the others as it does there:
# engine/zhiyin/ holds zhiyin/engine/ and what it imports at load
# (char_ngram, collision_stats, lm; llama_lm only for the llama.cpp backend,
# which the app does not use), and engine/ime/ the daemon and the user's
# tools, which put ../zhiyin on sys.path. The app runs engine/ime/server.py
# (DaemonCommand in ime/macos/EngineClient.swift; the installer and the
# uninstaller stop it by that path).
ENGINE="$RES/engine"
mkdir -p "$ENGINE/zhiyin" "$ENGINE/ime"
for f in lm.py collision_stats.py char_ngram.py platforms.py; do
  cp "$ROOT/zhiyin/$f" "$ENGINE/zhiyin/"
done
mkdir "$ENGINE/zhiyin/engine"
cp "$ROOT"/zhiyin/engine/*.py "$ENGINE/zhiyin/engine/"
for f in server.py sync.py settings.py; do
  cp "$ROOT/ime/$f" "$ENGINE/ime/"
done
# The optional domain packs (BUILTIN_PACKS of zhiyin/engine/paths.py).
for pack in "$ROOT"/packs/*/; do
  dest="$ENGINE/packs/$(basename "$pack")"
  mkdir -p "$dest"
  install -m 0644 "$pack/pack.json" "$pack/lexicon.txt" "$pack/counts.occ" "$dest/"
done
# BUNDLED_MARK of zhiyin/engine/paths.py, beside zhiyin/: the user's files in
# Application Support even when these scripts are run by hand, without the
# app's environment.
echo "Zhiyin $VERSION" > "$ENGINE/BUNDLED"

# Bytecode, compiled now: the bundle is read-only (the app runs python -B),
# and compiling transformers on every daemon start would cost seconds.
# unchecked-hash: valid whatever the files' times become when installed.
# Ours must compile; a file of the stdlib or the packages that does not is
# only reported (a few are never imported: templates, leftovers).
"$PY" -I -m compileall -q --invalidation-mode unchecked-hash "$ENGINE" || die "the engine does not compile"
"$PY" -I -m compileall -q -j 0 --invalidation-mode unchecked-hash "$STDLIB" \
  || echo "warning: compileall reported errors; those files compile on import, unsaved"

# --- Data ----------------------------------------------------------------------
for f in "${DATA_FILES[@]}"; do
  mkdir -p "$(dirname "$RES/data/$f")"
  install -m 0644 "$ROOT/data/$f" "$RES/data/$f"
done
# The n-gram table packed, instead of the pickle: a tenth of the memory, and
# the app unpickles nothing.
"$PY" -I -B -c "
import os, sys
sys.path.insert(0, '$ENGINE/zhiyin')
import char_ngram
char_ngram.save_packed('$RES/data/corpora/ptt/char3.pkl')
os.remove('$RES/data/corpora/ptt/char3.pkl')
" || die "the n-gram table could not be packed"
mkdir -p "$RES/data/models/$MLX_MODEL_NAME"
for f in config.json model.safetensors model.safetensors.index.json ple_layer0.npz tokenizer.json tokenizer_config.json; do
  if [ -f "$ROOT/data/models/$MLX_MODEL_NAME/$f" ]; then
    install -m 0644 "$ROOT/data/models/$MLX_MODEL_NAME/$f" "$RES/data/models/$MLX_MODEL_NAME/$f"
  fi
done
if [ -d "$ROOT/data/models/$MLX_MODEL_NAME/ple_mmap" ]; then
  mkdir -p "$RES/data/models/$MLX_MODEL_NAME/ple_mmap"
  for f in "$ROOT/data/models/$MLX_MODEL_NAME/ple_mmap"/*; do
    [ -f "$f" ] && install -m 0644 "$f" "$RES/data/models/$MLX_MODEL_NAME/ple_mmap/$(basename "$f")"
  done
fi
# The model's license, always from the repository: a copy beside the weights may be older.
install -m 0644 "$HERE/MODEL_LICENSE.txt" "$RES/data/models/$MLX_MODEL_NAME/LICENSE"

# --- Licenses and the uninstaller -------------------------------------------------
cp "$ROOT/LICENSE" "$RES/LICENSE"
cp "$HERE/THIRD_PARTY_NOTICES.md" "$RES/THIRD_PARTY_NOTICES.md"
cp "$ROOT/data/mcbopomofo/LICENSE.txt" "$RES/data/mcbopomofo/LICENSE.txt"
cp "$HERE/uninstall.sh" "$RES/uninstall.sh"
chmod 755 "$RES/uninstall.sh"

# --- Checks ------------------------------------------------------------------------
# Nothing personal: no file of data/personal/, by name or by content hash.
# Only files over 64 bytes are hashed: an empty or tiny file (a fresh log, a
# lock) has the same content as many a package's empty __init__.py; the
# name check below covers those. find -H follows data/personal itself when
# it is a symlink, as in a release worktree whose data/personal links to the
# main checkout's; without -H, find would hash nothing and the check would
# always pass.
if [ -d "$ROOT/data/personal" ]; then
  find -H "$ROOT/data/personal" -type f -size +64c -exec shasum -a 256 {} + | awk '{print $1}' | sort -u > "$WORK/personal.sha"
  find "$APP" -type f -exec shasum -a 256 {} + | awk '{print $1}' | sort -u > "$WORK/app.sha"
  [ -z "$(comm -12 "$WORK/personal.sha" "$WORK/app.sha")" ] || die "a file of data/personal/ is inside the app"
fi
# Collected rather than tested with "if find ... | grep -q .": grep -q exits
# at the first match, find then dies of SIGPIPE if it is still writing, and
# under pipefail that makes the test false, so a large leak would pass. A
# failing find stops the build (set -e).
personal_files="$(find "$APP" \( -name 'model*.json' -path '*/Resources/data/*' ! -path "*/$MLX_MODEL_NAME/*" \) \
  -o -name 'ime_log*.jsonl' -o -name 'messages.jsonl')"
[ -z "$personal_files" ] || die "personal files (counts, typing log, messages) found inside the app:
$personal_files"

# Every Mach-O file must run on MIN_MACOS (its LC_BUILD_VERSION minos).
while IFS= read -r -d '' f; do
  file -b "$f" | grep -q Mach-O || continue
  minos="$(otool -l "$f" 2>/dev/null | awk '/LC_BUILD_VERSION/{b=1} b&&/minos/{print $2; exit}')"
  if [ -n "$minos" ] && [ "$(printf '%s\n%s\n' "$minos" "$MIN_MACOS" | sort -V | tail -1)" != "$MIN_MACOS" ]; then
    die "$f needs macOS $minos, past MIN_MACOS=$MIN_MACOS"
  fi
  lipo -archs "$f" 2>/dev/null | grep -qw arm64 || die "$f has no arm64 code"
done < <(find "$APP" -type f -print0)

# Smoke test, on the CPU, in an empty home folder: the engine and the model
# libraries import from the bundle alone (no model is loaded); the BUNDLED
# mark alone, without ZHIYIN_BUNDLED and ZHIYIN_DATA, makes a bundled run
# reading Resources/data; and the scripts in engine/ime/ find engine/zhiyin/.
SMOKE_HOME="$WORK/home"
mkdir -p "$SMOKE_HOME"
env -i HOME="$SMOKE_HOME" ZHIYIN_BUNDLED=1 ZHIYIN_DATA="$RES/data" HF_HUB_OFFLINE=1 \
  "$PY" -I -B -c "
import os, sys
sys.path.insert(0, '$ENGINE/zhiyin')
import char_ngram, engine, mlx.core, mlx_lm, transformers  # noqa
assert engine.BUNDLED and engine.DATA == '$RES/data', engine.DATA
assert engine.PERSONAL.startswith('$SMOKE_HOME/'), engine.PERSONAL
assert engine.log_path() is None
assert set(engine.find_packs()) == {'acg', 'medical', 'taiwan_local'} and not engine.enabled_packs(), engine.find_packs()
assert os.path.isfile(os.path.join(engine.MLX_MODEL, 'config.json')) and char_ngram.table_file(engine.NGRAM)
assert (
    os.path.isfile(os.path.join(engine.MLX_MODEL, 'ple_layer0.npz'))
    or os.path.isfile(os.path.join(engine.MLX_MODEL, 'ple_mmap', 'ple_meta.json'))
), 'missing Zhiyin-2/2.1 PLE sidecar'
from engine.v03_ranker import PureNumpyLGBM
assert os.path.isfile(os.path.join(engine.V03_MODELS, 'a0829_monotone_lgbm.txt'))
assert os.path.isfile(os.path.join(engine.V03_MODELS, 'a0572_dirichlet_channel.npz'))
assert PureNumpyLGBM(os.path.join(engine.V03_MODELS, 'a0829_monotone_lgbm.txt')).num_features == 20
print('smoke test: engine', engine.DATA, '| mlx', mlx.core.__version__)
"
env -i HOME="$SMOKE_HOME" "$PY" -I -B -c "
import os, sys
sys.path.insert(0, '$ENGINE/zhiyin')
import engine
assert engine.BUNDLED and os.path.samefile(engine.DATA, '$RES/data'), engine.DATA
print('smoke test: the BUNDLED mark alone makes a bundled run')
"
# Each with the interpreter that runs it: the daemon with zhiyind.
env -i HOME="$SMOKE_HOME" "$RES/python/bin/zhiyind" -I -B "$ENGINE/ime/server.py" --help >/dev/null \
  || die "the bundled ime/server.py does not start with zhiyind"
for f in sync.py settings.py; do
  env -i HOME="$SMOKE_HOME" "$PY" -I -B "$ENGINE/ime/$f" --help >/dev/null \
    || die "the bundled ime/$f does not start"
done
xattr -cr "$APP"
du -sh "$APP"
echo "built $APP (unsigned; next: release/sign.sh)"
