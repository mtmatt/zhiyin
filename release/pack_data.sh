#!/bin/bash
# Packs the public, platform-independent runtime data for Linux & Windows
# release builds (release/build_linux.sh, release/build_windows.ps1, and
# .github/workflows/release-linux-windows.yml):
#
#   data/mcbopomofo/{BPMFBase.txt,BPMFMappings.txt,phrase.occ,LICENSE.txt}
#   data/corpora/ptt/{lexicon.txt,counts.occ,char3.pkl}
#   data/models/zhiyin-1-motif-0.1b-q8_0.gguf
#   data/models/v03/{a0829_monotone_lgbm.txt,a0572_dirichlet_channel.npz}
#   release/MODEL_LICENSE.txt -> data/models/LICENSE
#
# Never includes data/personal/.
#
# Usage: release/pack_data.sh [OUTPUT_TAR_GZ]
# Default output: build/dist/zhiyin-data-bundle.tar.gz
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
OUT="${1:-$ROOT/build/dist/zhiyin-data-bundle.tar.gz}"

die() { echo "pack_data.sh: $*" >&2; exit 1; }

FILES=(
  data/mcbopomofo/BPMFBase.txt
  data/mcbopomofo/BPMFMappings.txt
  data/mcbopomofo/phrase.occ
  data/mcbopomofo/LICENSE.txt
  data/corpora/ptt/lexicon.txt
  data/corpora/ptt/counts.occ
  data/corpora/ptt/char3.pkl
  data/corpora/domain/lexicon.txt
  data/corpora/domain/counts.occ
  data/models/zhiyin-2.1-motif-0.1b-q8_0.gguf
  data/models/zhiyin-2.1-motif-0.1b-q8_0.ple_layer0.npz
  data/models/v03/a0829_monotone_lgbm.txt
  data/models/v03/a0572_dirichlet_channel.npz
)

for f in "${FILES[@]}"; do
  [ -f "$ROOT/$f" ] || die "$f is missing"
done

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

for f in "${FILES[@]}"; do
  mkdir -p "$(dirname "$WORK/$f")"
  install -m 0644 "$ROOT/$f" "$WORK/$f"
done
cp "$HERE/MODEL_LICENSE.txt" "$WORK/data/models/LICENSE"

mkdir -p "$(dirname "$OUT")"
tar -C "$WORK" -czf "$OUT" data
shasum -a 256 "$OUT" > "$OUT.sha256" 2>/dev/null || sha256sum "$OUT" > "$OUT.sha256"
du -sh "$OUT"
cat "$OUT.sha256"
