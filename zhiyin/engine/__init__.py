"""The candidate engine for abbreviated Zhuyin input.

The user types (Dachen keyboard) each character as its first Zhuyin symbol
followed by any of its remaining symbols in order: the first symbol only, the
whole syllable, or anything between, character by character.

    engine = Engine(load_personal())
    ranked, timing = engine.rank(["ㄋ", "ㄏ"])
    engine.commit(ranked[0])

Each key: candidates.py finds what the symbols may mean, ranking.py orders it.

To change ...                                  read
  a weight, a limit, a beam                    tuning.py (every constant, with its measurements)
  what is offered                              candidates.py, and its sources:
    words, their readings, learned phrases       lexicon.py
    optional domain packs                        packs.py
    words the user added or blocked              user_words.py
    several words joined                         joining.py
    copied words, English terms                  copied.py, english.py
  the order                                    ranking.py, and what it adds up:
    the LM's scores, what a pass costs           lm_scores.py
    the n-gram, variant spellings, lattices      ngram.py
    how the keys were typed, rare readings       typing_model.py
    mistyped keys                                fuzzy.py
  the text before and after the cursor, undo   session.py
  the words committed last, and on the screen  recent.py, on_screen.py
  learned counts, sharing between machines     personal.py, config.py
  work done between keys                       precompute.py
  where files are, which LM runtime            paths.py, backend.py
  the keyboard, splitting into syllables       zhuyin.py

core.py has the Engine that wires them. The parts hold their own state;
candidates.py and ranking.py have none beyond one key.

evals/engine_trace.py records every ranking over a script of typing: compare
before and after a change that should not alter any. evals/typing_eval.py
measures accuracy.
"""

from . import tuning
from .backend import gguf_model, lm_backend, load_lm
from .config import (
    evicted_name, fetch_from_icloud, forget_shared_file, log_path, machine_id, read_config,
    remember_shared_file, storage, write_config,
)
from .core import Engine
from .english import ENGLISH_WORD, english_terms, english_vocabulary, load_english
from .lexicon import is_traditional, load_lexicon
from .packs import (
    PackError, disable_pack, enable_pack, enable_packs, enabled_packs, find_packs, import_pack, load_packs,
    remove_pack,
)
from .paths import (
    BUILTIN_PACKS, BUNDLED, CONFIG, DATA, DEFAULT_LOG, GGUF_MODEL, LEXICON, LM_ID, MESSAGES, MLX_MODEL, MODERN, NGRAM,
    OLD_SUPPORT, PERSONAL, ROOT, SUPPORT, USER_PACKS, V03_MODELS,
)
from .personal import SHARED_FILE, Counts, PersonalModel, load_personal
from .typing_model import align
from .user_words import OPS as USER_WORD_OPS
from .user_words import answer as answer_user_words
from .zhuyin import DACHEN, KEY_OF, TONE_SYMBOLS, category, segmentations

__all__ = [
    "BUILTIN_PACKS", "BUNDLED", "CONFIG", "Counts", "DACHEN", "DATA", "DEFAULT_LOG", "ENGLISH_WORD", "Engine",
    "GGUF_MODEL", "KEY_OF", "LEXICON", "LM_ID", "MESSAGES", "MLX_MODEL", "MODERN", "NGRAM", "OLD_SUPPORT",
    "PERSONAL", "PackError", "PersonalModel", "ROOT", "SHARED_FILE", "SUPPORT", "TONE_SYMBOLS", "USER_PACKS",
    "USER_WORD_OPS", "V03_MODELS", "align", "answer_user_words", "category", "disable_pack", "enable_pack",
    "enable_packs", "enabled_packs", "english_terms", "english_vocabulary", "evicted_name", "fetch_from_icloud",
    "find_packs", "forget_shared_file", "gguf_model", "import_pack", "is_traditional", "lm_backend", "load_english",
    "load_lexicon", "load_lm", "load_packs", "load_personal", "log_path", "machine_id", "read_config",
    "remember_shared_file", "remove_pack", "segmentations", "storage", "tuning", "write_config",
]
