#!/bin/bash
# Downloads the third-party data the scripts read into data/ (not in the repo):
#   data/mcbopomofo/   McBopomofo lexicon: readings and phrase frequencies (MIT)
#   data/ud_gsd/       UD_Chinese-GSD dev/test, Traditional Chinese, word-segmented (CC BY-SA 4.0)
#   data/corpora/ptt/  PTT posts (yuhuanstudio/PTT-pretrain-zhtw, ~0.85 GB), for academic and
#                      personal use only, not commercial; the posts' copyright stays with their
#                      PTT authors (see its README.md). modern_corpus.py then builds the modern
#                      lexicon and the character n-gram table from them, one step at a time; a
#                      step is skipped when its outputs are newer than its inputs.
# The LM (Qwen/Qwen3-0.6B-Base, Apache-2.0) is fetched by mlx-lm on first use.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MC=https://raw.githubusercontent.com/openvanilla/McBopomofo/master/Source/Data
UD=https://raw.githubusercontent.com/UniversalDependencies/UD_Chinese-GSD/master
# A fixed revision: the held-out posts and all that is built from the rest depend on the file.
PTT=https://huggingface.co/datasets/yuhuanstudio/PTT-pretrain-zhtw/resolve/3b42347ee67a350a2109e3416c896c4700eeaa9d

# Downloads $1 to $2, replacing $2 only when the download differs: a file
# that did not change keeps its time, so what was built from it stays built.
fetch() {
  curl -fsSL -o "$2.new" "$1" || { rm -f "$2.new"; return 1; }
  if cmp -s "$2.new" "$2"; then rm "$2.new"; else mv "$2.new" "$2"; fi
}

# step NAME OUTPUT... -- INPUT...: runs modern_corpus.py NAME unless every
# output exists and is newer than every input. Each step writes its outputs
# aside and moves them into place at the end, so an interrupted one reruns.
step() {
  local name=$1 out src stale=
  local -a outputs=()
  shift
  while [ "$1" != -- ]; do
    outputs+=("$1")
    shift
  done
  shift
  for out in "${outputs[@]}"; do
    for src in "$@"; do
      [ "$out" -nt "$src" ] || stale=1
    done
  done
  if [ -n "$stale" ]; then
    echo "modern_corpus.py $name"
    "$ROOT/.venv/bin/python" "$ROOT/tools/modern_corpus.py" "$name"
  else
    echo "modern_corpus.py $name: up to date"
  fi
}

mkdir -p "$ROOT/data/mcbopomofo" "$ROOT/data/ud_gsd" "$ROOT/data/corpora/ptt"
for f in BPMFMappings.txt BPMFBase.txt phrase.occ; do
  fetch "$MC/$f" "$ROOT/data/mcbopomofo/$f"
done
# Its MIT license, shipped with the lexicon in a release (release/build_app.sh).
fetch https://raw.githubusercontent.com/openvanilla/McBopomofo/master/LICENSE.txt "$ROOT/data/mcbopomofo/LICENSE.txt" \
  || { rm -f "$ROOT/data/mcbopomofo/LICENSE.txt.new"; echo "McBopomofo's LICENSE.txt was not found; a release needs it" >&2; }
for f in zh_gsd-ud-dev.conllu zh_gsd-ud-test.conllu LICENSE.txt; do
  fetch "$UD/$f" "$ROOT/data/ud_gsd/$f"
done
fetch "$PTT/README.md" "$ROOT/data/corpora/ptt/README.md"
if [ ! -f "$ROOT/data/corpora/ptt/ppt_pretrain.json" ]; then # large: fetched once, whole or not at all
  curl -fSL --progress-bar -o "$ROOT/data/corpora/ptt/ppt_pretrain.json.part" "$PTT/ppt_pretrain.json"
  mv "$ROOT/data/corpora/ptt/ppt_pretrain.json.part" "$ROOT/data/corpora/ptt/ppt_pretrain.json"
fi

P="$ROOT/data/corpora/ptt"
M="$ROOT/data/mcbopomofo"
CODE="$ROOT/tools/modern_corpus.py" # an input of every step: a change to it may change any output
TABLE=$(cd "$ROOT/zhiyin" && ../.venv/bin/python -c 'import char_ngram; print(char_ngram.TABLE_NAME)')
step prepare "$P/train.txt" "$P/test.jsonl" -- "$P/ppt_pretrain.json" "$CODE"
step ngrams "$P/ngrams.pkl" -- "$P/train.txt" "$CODE"
step discover "$P/new_words.tsv" -- "$P/ngrams.pkl" "$M/BPMFMappings.txt" "$M/BPMFBase.txt" "$CODE"
step build "$P/lexicon.txt" "$P/counts.occ" -- "$P/new_words.tsv" "$P/ngrams.pkl" "$P/train.txt" \
  "$M/BPMFMappings.txt" "$M/BPMFBase.txt" "$M/phrase.occ" "$CODE"
step chartable "$P/$TABLE" -- "$P/ngrams.pkl" "$CODE"
echo "data ready in $ROOT/data"
