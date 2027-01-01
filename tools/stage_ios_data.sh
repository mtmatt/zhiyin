#!/bin/bash
# Gather the read-only data that the iOS keyboard bundles, in the layout that
# ime/ios/Shared/ZhiyinData.swift reads:
#
#   build/ios/ZhiyinData/
#     lexicon.zylx                                    ZYLX0001, the merged lexicon
#     char3.zyng                                      ZYNG0001, the character n-gram
#     models/zhiyin-2.1-tone-30m-q8_0.gguf            language model
#     models/zhiyin-2.1-tone-30m-q8_0.ple_layer0.zyple  ZYPLE001, its layer-0 table
#     models/zhiyin-2.1-tone-30m.zytok                ZYTOK001, its mmap tokenizer
#     models/v03/                                     ranking parameters
#     packs/                                          domain packs
#
# Fails when a file is missing; with --allow-missing it leaves it out, and the
# keyboard ranks without it.
#
# Usage:
#   tools/stage_ios_data.sh [--allow-missing] [output-dir]
#
# Environment (paths, for files kept elsewhere):
#   ZHIYIN_NATIVE_MODELS_DIR (default build/native_models)
#   ZHIYIN_LEXICON, ZHIYIN_NGRAM, ZHIYIN_GGUF, ZHIYIN_PLE, ZHIYIN_TOKENIZER
#
# When an env var is unset, discovery checks ZHIYIN_NATIVE_MODELS_DIR first
# ({lexicon.zylx,char3.zyng,tone-30m-q8_0.gguf,tone-30m.zyple,tone-30m.zytok}),
# then falls back to the standard paths under data/. If no pre-exported .zytok
# exists (or ZHIYIN_TOKENIZER points to a .json), it is exported on the fly via
# tools/export_tokenizer_native.py.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/build/ios/ZhiyinData"
NATIVE="${ZHIYIN_NATIVE_MODELS_DIR:-$ROOT/build/native_models}"
MODEL="zhiyin-2.1-tone-30m"

ALLOW_MISSING=0
OUT_SET=0
for arg in "$@"; do
  case "$arg" in
    --allow-missing) ALLOW_MISSING=1 ;;
    -h | --help) awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
    -*) echo "error: unknown argument '$arg' (try --help)" >&2; exit 1 ;;
    *)
      if [ "$OUT_SET" = 1 ]; then
        echo "error: unexpected extra argument '$arg' (try --help)" >&2
        exit 1
      fi
      OUT="$arg"
      OUT_SET=1
      ;;
  esac
done

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
missing=0

# Usage: resolve <env-override> <candidate> [<candidate> ...]
# Honors a non-empty env override verbatim; otherwise returns the first existing
# candidate (or the first candidate if none exist so `add` reports it missing).
resolve() {
  local override="$1"
  shift
  if [ -n "$override" ]; then
    printf '%s\n' "$override"
    return 0
  fi
  local p
  for p in "$@"; do
    if [ -f "$p" ]; then
      printf '%s\n' "$p"
      return 0
    fi
  done
  printf '%s\n' "$1"
}

has_magic() {
  local file="$1"
  local expected="$2"
  local actual
  actual="$(LC_ALL=C head -c "${#expected}" "$file" 2>/dev/null || true)"
  [ "$actual" = "$expected" ]
}

check_magic() {
  local file="$1"
  local expected="$2"
  if ! has_magic "$file" "$expected"; then
    echo "error: $file does not have expected $expected header" >&2
    exit 1
  fi
}

# Usage: add <source> <path in ZhiyinData>
add() {
  if [ ! -f "$1" ]; then
    echo "missing: $1" >&2
    missing=1
    return
  fi
  mkdir -p "$(dirname "$STAGE/$2")"
  install -m 0644 "$1" "$STAGE/$2"
}

# Stage the ZYTOK001 mmap tokenizer (preferring a pre-exported .zytok, or
# exporting on the fly from tokenizer.json via tools/export_tokenizer_native.py).
stage_tokenizer() {
  local dest="$STAGE/models/$MODEL.zytok"
  local src=""
  if [ -n "${ZHIYIN_TOKENIZER:-}" ]; then
    if [ ! -f "$ZHIYIN_TOKENIZER" ]; then
      echo "missing: $ZHIYIN_TOKENIZER" >&2
      missing=1
      return
    fi
    if has_magic "$ZHIYIN_TOKENIZER" "ZYTOK001"; then
      mkdir -p "$(dirname "$dest")"
      install -m 0644 "$ZHIYIN_TOKENIZER" "$dest"
      check_magic "$dest" "ZYTOK001"
      return
    elif [[ "$ZHIYIN_TOKENIZER" == *.json ]]; then
      src="$ZHIYIN_TOKENIZER"
    else
      echo "error: $ZHIYIN_TOKENIZER does not have expected ZYTOK001 header" >&2
      exit 1
    fi
  else
    local cand
    for cand in \
      "$NATIVE/tone-30m.zytok" \
      "$NATIVE/tone-30m-tokenizer.zytok" \
      "$ROOT/data/models/$MODEL.zytok" \
      "$ROOT/data/models/$MODEL-tokenizer.zytok" \
      "$ROOT/data/models/$MODEL-mlx-8bit/tokenizer.zytok"; do
      if [ -f "$cand" ]; then
        check_magic "$cand" "ZYTOK001"
        mkdir -p "$(dirname "$dest")"
        install -m 0644 "$cand" "$dest"
        check_magic "$dest" "ZYTOK001"
        return
      fi
    done
    for cand in \
      "$NATIVE/tone-30m-tokenizer.json" \
      "$ROOT/data/models/$MODEL-tokenizer.json" \
      "$ROOT/data/models/$MODEL-mlx-8bit/tokenizer.json"; do
      if [ -f "$cand" ]; then
        src="$cand"
        break
      fi
    done
  fi

  if [ -z "$src" ]; then
    echo "missing: $NATIVE/tone-30m.zytok" >&2
    missing=1
    return
  fi

  local py="${PYTHON:-python3}"
  if ! command -v "$py" >/dev/null 2>&1; then
    echo "error: $py is required to export $src to ZYTOK001" >&2
    exit 1
  fi
  mkdir -p "$(dirname "$dest")"
  "$py" "$ROOT/tools/export_tokenizer_native.py" --in "$src" --out "$dest"
  chmod 0644 "$dest"
  check_magic "$dest" "ZYTOK001"
}

add "$(resolve "${ZHIYIN_LEXICON:-}" \
  "$NATIVE/lexicon.zylx" \
  "$ROOT/data/lexicon.zylx" \
  "$ROOT/data/corpora/lexicon.zylx")" lexicon.zylx
add "$(resolve "${ZHIYIN_NGRAM:-}" \
  "$NATIVE/char3.zyng" \
  "$ROOT/data/corpora/ptt/char3.zyng")" char3.zyng
add "$(resolve "${ZHIYIN_GGUF:-}" \
  "$NATIVE/tone-30m-q8_0.gguf" \
  "$ROOT/data/models/$MODEL-q8_0.gguf")" "models/$MODEL-q8_0.gguf"
add "$(resolve "${ZHIYIN_PLE:-}" \
  "$NATIVE/tone-30m.zyple" \
  "$NATIVE/tone-30m-q8_0.ple_layer0.zyple" \
  "$ROOT/data/models/$MODEL-q8_0.ple_layer0.zyple")" "models/$MODEL-q8_0.ple_layer0.zyple"
stage_tokenizer
for name in a0829_monotone_lgbm.txt a0572_dirichlet_channel.npz; do
  add "$ROOT/data/models/v03/$name" "models/v03/$name"
done
for pack in "$ROOT"/packs/*/; do
  for file in "$pack"*; do
    add "$file" "packs/$(basename "$pack")/$(basename "$file")"
  done
done

if [ "$missing" = 1 ] && [ "$ALLOW_MISSING" = 0 ]; then
  echo "error: files are missing (above); --allow-missing goes without them" >&2
  exit 1
fi
rm -rf "$OUT"
mkdir -p "$(dirname "$OUT")"
cp -R "$STAGE" "$OUT"
chmod 755 "$OUT"
du -sh "$OUT"
