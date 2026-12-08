#!/bin/bash
# Pack the code and the data typing_eval needs for the ptt and gsd sets into
# one tarball for Google Colab (colab/right_context_eval.ipynb unpacks it).
#
# Usage: colab/bundle.sh [OUT.tar.gz] [--with-gguf q4_k_m|f16] [--with-personal]
#   OUT.tar.gz       where to write it (default: bestjuein-colab.tar.gz here)
#   --with-gguf Q    add data/models/qwen3-0.6b-base-Q.gguf, the very file the
#                    Mac's llama.cpp runs use (q4_k_m 397 MB, f16 1.2 GB).
#                    Without it the notebook builds the Q4_K_M file on Colab
#                    from Qwen/Qwen3-0.6B-Base, as ime/quantize_gguf.py says.
#   --with-personal  add data/personal/messages.jsonl for the personal set.
#                    That is the user's own text, uploaded to Google: it asks
#                    for "yes" first and is never on by default.
#
# The code is the working tree as it is (tracked files and new ones git does
# not ignore, uncommitted changes included); BUNDLE.json records the commit,
# the changed files and each data file's size and SHA-256.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="$REPO/.venv/bin/python"
OUT=""
GGUF=""
PERSONAL=0
while [ $# -gt 0 ]; do
  case "$1" in
    --with-gguf) [ $# -ge 2 ] || { echo "--with-gguf: q4_k_m or f16" >&2; exit 2; }; GGUF="$2"; shift 2 ;;
    --with-personal) PERSONAL=1; shift ;;
    -h|--help) sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) OUT="$1"; shift ;;
  esac
done
OUT="${OUT:-bestjuein-colab.tar.gz}"
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac
case "$GGUF" in ""|q4_k_m|f16) ;; *) echo "--with-gguf: q4_k_m or f16, not '$GGUF'" >&2; exit 2 ;; esac

if [ "$PERSONAL" = 1 ]; then
  cat >&2 <<'EOF'

  ************************************************************************
  WARNING: --with-personal puts data/personal/messages.jsonl, YOUR OWN
  MESSAGES, into the bundle. Uploading it to Colab copies your private text
  to Google's servers (and to Google Drive, if you put it there). The ptt
  and gsd sets need none of it.
  ************************************************************************
EOF
  read -r -p "  Type yes to bundle your messages anyway: " answer < /dev/tty
  [ "$answer" = yes ] || { echo "  not bundled" >&2; exit 1; }
fi

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
ROOT="$STAGE/bestjuein"
mkdir -p "$ROOT"

echo "== code ($REPO)"
# Untracked files that git does not ignore go in too: name them, so nothing
# private slips in unseen.
untracked=$(cd "$REPO" && git ls-files --others --exclude-standard)
if [ -n "$untracked" ]; then
  echo "untracked files included (not in git):"
  printf '%s\n' "$untracked" | sed 's/^/  /'
fi
# Files git tracks or would track, as they are now; a tracked file deleted
# in the working tree is skipped.
(cd "$REPO" && git ls-files -z --cached --others --exclude-standard) |
  while IFS= read -r -d '' f; do [ -f "$REPO/$f" ] && printf '%s\0' "$f"; done |
  (cd "$REPO" && COPYFILE_DISABLE=1 tar --null -T - -cf -) | tar -xf - -C "$ROOT"

echo "== data"
D="$REPO/data"
mkdir -p "$ROOT/data/mcbopomofo" "$ROOT/data/ud_gsd" "$ROOT/data/corpora/ptt"
cp "$D/mcbopomofo/"{BPMFBase.txt,BPMFMappings.txt,phrase.occ} "$ROOT/data/mcbopomofo/"
cp "$D/ud_gsd/"{LICENSE.txt,zh_gsd-ud-dev.conllu,zh_gsd-ud-test.conllu} "$ROOT/data/ud_gsd/"
cp "$D/corpora/ptt/"{README.md,lexicon.txt,counts.occ,char3.pkl} "$ROOT/data/corpora/ptt/"
"$PY" "$REPO/colab/slim_ptt.py" "$D/corpora/ptt" "$ROOT/data/corpora/ptt"
if [ -n "$GGUF" ]; then
  mkdir -p "$ROOT/data/models"
  cp "$D/models/qwen3-0.6b-base-$GGUF.gguf" "$ROOT/data/models/"
fi
if [ "$PERSONAL" = 1 ]; then
  mkdir -p "$ROOT/data/personal"
  cp "$D/personal/messages.jsonl" "$ROOT/data/personal/"
fi

echo "== BUNDLE.json"
"$PY" - "$REPO" "$ROOT" "$PERSONAL" <<'EOF'
import hashlib, json, os, subprocess, sys, time

repo, root, personal = sys.argv[1], sys.argv[2], sys.argv[3] == "1"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=True).stdout


data = {}
for d, _, files in os.walk(os.path.join(root, "data")):
    for name in sorted(files):
        path = os.path.join(d, name)
        data[os.path.relpath(path, root)] = {"bytes": os.path.getsize(path), "sha256": sha256(path)}
# The Mac's own GGUF files, so the notebook can tell whether the one it
# builds is the same.
local_gguf = {}
for name in ("qwen3-0.6b-base-f16.gguf", "qwen3-0.6b-base-q4_k_m.gguf"):
    path = os.path.join(repo, "data", "models", name)
    if os.path.exists(path):
        local_gguf[name] = sha256(path)
manifest = {
    "created": time.strftime("%Y-%m-%d %H:%M:%S %z"),
    "commit": git("rev-parse", "HEAD").strip(),
    "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
    "changed": [line[3:] for line in git("status", "--porcelain").splitlines()],
    "personal": personal,
    "data": data,
    "mac_gguf_sha256": local_gguf,
}
with open(os.path.join(root, "BUNDLE.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=1)
print(f"   commit {manifest['commit'][:7]} on {manifest['branch']}, "
      f"{len(manifest['changed'])} files changed or new since")
print("== sizes")
for path, info in sorted(data.items()):
    print(f"   {info['bytes'] / 2**20:8.1f} MB  {path}")
code = [os.path.join(d, name) for d, dirs, files in os.walk(root) for name in files
        if os.path.relpath(d, root).split(os.sep)[0] != "data"]
print(f"   {sum(map(os.path.getsize, code)) / 2**20:8.1f} MB  code ({len(code)} files)")
EOF

mkdir -p "$(dirname "$OUT")"
COPYFILE_DISABLE=1 tar -czf "$OUT" -C "$STAGE" bestjuein
echo "== wrote $OUT ($(du -h "$OUT" | cut -f1 | tr -d ' '))"
if [ "$PERSONAL" = 1 ]; then
  echo "   It holds your messages (data/personal/messages.jsonl): keep it off shared drives." >&2
fi
