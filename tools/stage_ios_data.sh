#!/bin/bash
# Gather the read-only data that the iOS keyboard bundles, in the layout that
# ime/ios/Shared/ZhiyinData.swift reads:
#
#   build/ios/ZhiyinData/
#     lexicon.zylx                                    ZYLX0001, the merged lexicon
#     char3.zyng                                      ZYNG0001, the character n-gram
#     models/zhiyin-2.1-tone-30m-q8_0.gguf            language model
#     models/zhiyin-2.1-tone-30m-q8_0.ple_layer0.zyple  ZYPLE001, its layer-0 table
#     models/zhiyin-2.1-tone-30m-tokenizer.json
#     models/v03/                                     ranking parameters
#     packs/                                          domain packs
#
# Fails when a file is missing; with --allow-missing it leaves it out, and the
# keyboard ranks without it.
#
# Usage:
#   tools/stage_ios_data.sh [--allow-missing]
#
# Environment (paths, for files kept elsewhere):
#   ZHIYIN_LEXICON, ZHIYIN_NGRAM, ZHIYIN_GGUF, ZHIYIN_PLE, ZHIYIN_TOKENIZER
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/build/ios/ZhiyinData"
MODEL="zhiyin-2.1-tone-30m"

ALLOW_MISSING=0
case "${1:-}" in
  "") ;;
  --allow-missing) ALLOW_MISSING=1 ;;
  -h | --help) awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
  *) echo "error: unknown argument '$1' (try --help)" >&2; exit 1 ;;
esac

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
missing=0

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

add "${ZHIYIN_LEXICON:-$ROOT/data/corpora/lexicon.zylx}" lexicon.zylx
add "${ZHIYIN_NGRAM:-$ROOT/data/corpora/ptt/char3.zyng}" char3.zyng
add "${ZHIYIN_GGUF:-$ROOT/data/models/$MODEL-q8_0.gguf}" "models/$MODEL-q8_0.gguf"
add "${ZHIYIN_PLE:-$ROOT/data/models/$MODEL-q8_0.ple_layer0.zyple}" "models/$MODEL-q8_0.ple_layer0.zyple"
add "${ZHIYIN_TOKENIZER:-$ROOT/data/models/$MODEL-mlx-8bit/tokenizer.json}" "models/$MODEL-tokenizer.json"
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
