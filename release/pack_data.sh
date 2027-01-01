#!/bin/bash
# Packs the public, platform-independent v1.0 native runtime data for Linux &
# Windows release builds (release/build_linux.sh, release/build_windows.ps1, and
# .github/workflows/release-linux-windows.yml):
#
#   data/lexicon.zylx                                  (ZYLX0001 mmap lexicon)
#   data/mcbopomofo/LICENSE.txt                        (MIT lexicon license)
#   data/corpora/ptt/char3.zyng                        (ZYNG0001 mmap n-gram)
#   data/models/<model>.gguf                           (GGUF Q8_0 backbone)
#   data/models/<model>.ple_layer0.zyple               (ZYPLE001 PLE sidecar)
#   data/models/tokenizer.json                         (HF tokenizer)
#   data/models/tokenizer.zytok                        (ZYTOK001 mmap tokenizer)
#   data/models/v03/{a0829_monotone_lgbm.txt,a0572_dirichlet_channel.npz}
#   release/MODEL_LICENSE.txt -> data/models/LICENSE
#
# Never includes data/personal/ or legacy Python .pkl/.npz PLE artifacts.
#
# Usage: release/pack_data.sh [OUTPUT_TAR_GZ]
# Default output: build/dist/zhiyin-data-bundle.tar.gz
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
OUT="${1:-$ROOT/build/dist/zhiyin-data-bundle.tar.gz}"
GGUF_NAME="${GGUF_NAME:-zhiyin-2.1-motif-0.1b-q8_0.gguf}"
NATIVE="${ZHIYIN_NATIVE_MODELS:-$ROOT/build/native_models}"

die() { echo "pack_data.sh: $*" >&2; exit 1; }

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

LEXICON_SRC="$(find_first_file \
  "${ZHIYIN_LEXICON_MMAP:-}" \
  "$ROOT/data/lexicon.zylx")" \
  || die "data/lexicon.zylx (ZYLX0001) is missing"
check_magic "$LEXICON_SRC" "ZYLX0001"

NGRAM_SRC="$(find_first_file \
  "${ZHIYIN_NGRAM_MMAP:-}" \
  "$ROOT/data/corpora/ptt/char3.zyng" \
  "$ROOT/data/ngram.zyng")" \
  || die "data/corpora/ptt/char3.zyng (ZYNG0001) is missing"
check_magic "$NGRAM_SRC" "ZYNG0001"

GGUF_SRC="${ZHIYIN_GGUF:-$ROOT/data/models/$GGUF_NAME}"
[ -f "$GGUF_SRC" ] || die "$GGUF_SRC is missing"
check_magic "$GGUF_SRC" "GGUF"
GGUF_BASE="$(basename "$GGUF_SRC")"
GGUF_STEM="${GGUF_BASE%.gguf}"
GGUF_NOQUANT="$(printf '%s' "$GGUF_STEM" | sed -E 's/-(q8_0|q4_0|q4_k_m|f16|bf16)$//')"
NATIVE_STEM="${GGUF_NOQUANT#zhiyin-2.1-}"

PLE_SRC="$(find_first_file \
  "${ZHIYIN_PLE:-}" \
  "$ROOT/data/models/$GGUF_STEM.ple_layer0.zyple" \
  "$ROOT/data/models/$GGUF_STEM.zyple" \
  "$ROOT/data/models/$GGUF_NOQUANT.ple_layer0.zyple" \
  "$ROOT/data/models/$GGUF_NOQUANT.zyple" \
  "$ROOT/data/models/ple_layer0.zyple")" \
  || die "ZYPLE001 PLE sidecar for $GGUF_BASE is missing"
check_magic "$PLE_SRC" "ZYPLE001"

TOKENIZER_SRC="$(find_first_file \
  "${ZHIYIN_TOKENIZER:-}" \
  "$ROOT/data/models/$GGUF_STEM.tokenizer.json" \
  "$ROOT/data/models/$GGUF_NOQUANT.tokenizer.json" \
  "$ROOT/data/models/tokenizer.json" \
  "$ROOT/data/models/zhiyin-2.1-motif-0.1b-mlx-8bit/tokenizer.json" \
  "$ROOT/data/models/zhiyin-2.1-tone-30m-mlx-8bit/tokenizer.json")" \
  || die "tokenizer.json is missing for $GGUF_BASE"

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

STATIC_FILES=(
  data/mcbopomofo/LICENSE.txt
  data/models/v03/a0829_monotone_lgbm.txt
  data/models/v03/a0572_dirichlet_channel.npz
)
for f in "${STATIC_FILES[@]}"; do
  [ -f "$ROOT/$f" ] || die "$f is missing"
done

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

mkdir -p "$WORK/data/corpora/ptt" "$WORK/data/models/v03" "$WORK/data/mcbopomofo"
install -m 0644 "$LEXICON_SRC" "$WORK/data/lexicon.zylx"
install -m 0644 "$NGRAM_SRC" "$WORK/data/corpora/ptt/char3.zyng"
install -m 0644 "$GGUF_SRC" "$WORK/data/models/$GGUF_BASE"
install -m 0644 "$PLE_SRC" "$WORK/data/models/$GGUF_STEM.ple_layer0.zyple"
install -m 0644 "$TOKENIZER_SRC" "$WORK/data/models/tokenizer.json"
if [ -n "$TOKENIZER_ZYTOK_SRC" ]; then
  install -m 0644 "$TOKENIZER_ZYTOK_SRC" "$WORK/data/models/tokenizer.zytok"
elif command -v "${PYTHON:-python3}" >/dev/null 2>&1 && [ -f "$ROOT/tools/export_tokenizer_native.py" ]; then
  "${PYTHON:-python3}" "$ROOT/tools/export_tokenizer_native.py" \
    --in "$TOKENIZER_SRC" --out "$WORK/data/models/tokenizer.zytok"
  chmod 0644 "$WORK/data/models/tokenizer.zytok"
fi
if [ -f "$WORK/data/models/tokenizer.zytok" ]; then
  check_magic "$WORK/data/models/tokenizer.zytok" "ZYTOK001"
fi

for f in "${STATIC_FILES[@]}"; do
  mkdir -p "$(dirname "$WORK/$f")"
  install -m 0644 "$ROOT/$f" "$WORK/$f"
done
install -m 0644 "$HERE/MODEL_LICENSE.txt" "$WORK/data/models/LICENSE"

mkdir -p "$(dirname "$OUT")"
tar -C "$WORK" -czf "$OUT" data
shasum -a 256 "$OUT" > "$OUT.sha256" 2>/dev/null || sha256sum "$OUT" > "$OUT.sha256"
du -sh "$OUT"
cat "$OUT.sha256"
