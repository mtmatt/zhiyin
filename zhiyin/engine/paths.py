"""Where the engine's files are: the read-only data, the user's own files."""

import os

import char_ngram
import platforms

# The folder holding zhiyin/ and ime/: the checkout, or the app's
# Contents/Resources/engine.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Two ways to run: from this checkout (a "repo run", the developer's setup),
# or from the installed app (a "bundled run": release/build_app.sh copies
# zhiyin/ and ime/'s Python files to Zhiyin.app/Contents/Resources/engine and
# the data they read to Contents/Resources/data, both read-only and signed).
# A bundled run is one with ZHIYIN_BUNDLED=1 in the environment (the app and
# its login agent set it) or with the BUNDLED_MARK file that build_app.sh
# writes in ROOT, beside zhiyin/ (so the bundled ime/sync.py works when run
# by hand). It keeps the user's own files in SUPPORT instead of
# data/personal/.
BUNDLED_MARK = os.path.join(ROOT, "BUNDLED")
BUNDLED = os.environ.get("ZHIYIN_BUNDLED") == "1" or os.path.exists(BUNDLED_MARK)
# Where the read-only data lives (lexicons, the n-gram table, the LM):
# ZHIYIN_DATA if set, else the checkout's data/; in the app, data/ beside
# ROOT (Resources/data beside Resources/engine). A checkout never looks
# above ROOT: a sibling data/ there is someone else's.
DATA = os.environ.get("ZHIYIN_DATA") or (
    os.path.join(os.path.dirname(ROOT), "data")
    if BUNDLED and not os.path.isdir(os.path.join(ROOT, "data"))
    else os.path.join(ROOT, "data")
)
LEXICON = os.path.join(DATA, "mcbopomofo")
# Words and counts from modern writing (tools/modern_corpus.py build), merged
# with McBopomofo's when present (tuning.MODERN_WEIGHT), and the character
# n-gram of the same text (its chartable).
MODERN = os.path.join(DATA, "corpora", "ptt")
DOMAIN = os.path.join(DATA, "corpora", "domain")
NGRAM = os.path.join(MODERN, char_ngram.TABLE_NAME)
GGUF_MODEL = os.path.join(DATA, "models", "zhiyin-2.1-motif-0.1b-q8_0.gguf")
if not os.path.isfile(GGUF_MODEL):
    _legacy_gguf = os.path.join(DATA, "models", "zhiyin-2-motif-0.1b-q8_0.gguf")
    if os.path.isfile(_legacy_gguf):
        GGUF_MODEL = _legacy_gguf
LM_ID = "mtmattqq/Zhiyin-2-Motif-0.1B"
# The same LM saved already quantized to tuning.QUANTIZE_BITS for MLX (with
# companion zero-copy INT8 Layer-0 PLE mmap or .npz sidecar); the release ships
# it, so the installed app never reaches the network.
MLX_MODEL = os.path.join(DATA, "models", "zhiyin-2.1-motif-0.1b-mlx-8bit")
if not os.path.isfile(os.path.join(MLX_MODEL, "config.json")):
    for _cand in (
        "zhiyin-2.1-tone-30m-mlx-8bit",
        "zhiyin-2-motif-0.1b-mlx-8bit",
        "zhiyin-2-tone-30m-mlx-8bit",
    ):
        _cand_path = os.path.join(DATA, "models", _cand)
        if os.path.isfile(os.path.join(_cand_path, "config.json")):
            MLX_MODEL = _cand_path
            break
V03_MODELS = os.path.join(DATA, "models", "v03")
SUPPORT = platforms.SUPPORT
# Where SUPPORT was before the input method was renamed 知音 (config.adopt_old_support).
OLD_SUPPORT = platforms.OLD_SUPPORT
CONFIG = os.path.join(SUPPORT, "config.json")  # {"sync_dir": "...", "log": ...}; see config.read_config
# The user's own files, unless sync moves the counts (config.storage()): the
# checkout's data/personal/ for a repo run (never under ZHIYIN_DATA, which
# may point at a copy of the public data only), SUPPORT for a bundled run.
PERSONAL_DIR = SUPPORT if BUNDLED else os.path.join(ROOT, "data", "personal")
PERSONAL = os.path.join(PERSONAL_DIR, "model.json")
MESSAGES = os.path.join(PERSONAL_DIR, "messages.jsonl")
# The typing log (ime/server.py, ime/log_report.py), written only when turned
# on: see config.log_path().
DEFAULT_LOG = os.path.join(PERSONAL_DIR, "ime_log.jsonl")
# Optional domain packs (packs.py): those that ship with the code, and the user's own.
BUILTIN_PACKS = os.path.join(ROOT, "packs")
USER_PACKS = os.path.join(SUPPORT, "packs")
