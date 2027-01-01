/*
 * Zhiyin v1.0 Native Engine C-ABI (zero Python, single-process).
 *
 * Threading contract (RFC Section 7.3):
 *   A `ZyEngine` handle must be created, used, and destroyed from a single
 *   serial queue/thread. Returned pointers (`ZyRankResult*`, `const char*`)
 *   are owned by the `ZyEngine` instance and remain valid until the next
 *   mutating call on that engine or `zy_engine_destroy`.
 *
 * Safety contract:
 *   Every exported symbol catches Rust panics across the FFI boundary. If a
 *   panic occurs inside ranking or LM evaluation, the engine transitions into
 *   degraded lexicon-only mode (`ZY_ERR_DEGRADED` / `zy_engine_is_degraded`)
 *   so the host input method never crashes.
 */

#ifndef ZHIYIN_CORE_H
#define ZHIYIN_CORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ZY_API_VERSION 1

typedef struct ZyEngine ZyEngine;
typedef struct ZyLm ZyLm;
typedef struct ZyNgram ZyNgram;

typedef enum ZyStatus {
    ZY_OK = 0,
    ZY_ERR_INVALID_ARG = -1,
    ZY_ERR_IO = -2,
    ZY_ERR_MODEL = -3,
    ZY_ERR_PANIC = -4,
    ZY_ERR_DEGRADED = -5,
    ZY_ERR_INTERNAL = -6
} ZyStatus;

typedef enum ZyBackendMode {
    ZY_BACKEND_CPU = 0,
    ZY_BACKEND_METAL = 1,
    ZY_BACKEND_AUTO = 2
} ZyBackendMode;

typedef enum ZyTrimLevel {
    ZY_TRIM_LIGHT = 0,        /* Clear prefix & alignment caches */
    ZY_TRIM_AGGRESSIVE = 1,   /* Also give back the caches' memory, and madvise(MADV_DONTNEED) on mmap lexicon/weights/PLE/ngram */
    ZY_TRIM_UNLOAD_LM = 2     /* Drop LM and what only it uses (iOS critical memory warning -> lexicon only); an attached n-gram is used again with the next LM */
} ZyTrimLevel;

typedef enum ZyPrecomputeKind {
    ZY_PRECOMPUTE_AFTER_CONTEXT = 0,
    ZY_PRECOMPUTE_FOR_SYMBOL = 1,
    ZY_PRECOMPUTE_FOR_CANDIDATES = 2 /* payload_utf8: '\n'-separated candidate strings */
} ZyPrecomputeKind;

/* All string pointers in `ZyEngineConfig` are borrowed for the duration of
 * `zy_engine_create` only (deep-copied before returning). */
typedef struct ZyEngineConfig {
    uint32_t api_version;         /* Must be ZY_API_VERSION */
    const char *data_dir;         /* Read-only data dir (mcbopomofo, corpora, models/v03) */
    const char *lexicon_mmap;     /* Optional ZYLX0001 mmap lexicon file (NULL -> load text files from data_dir) */
    const char *ngram_mmap;       /* Optional ZYNG0001 mmap char n-gram file (NULL -> Phase 1 lexicon-only; attach later via zy_engine_attach_ngram / zy_engine_set_ngram) */
    const char *personal_path;    /* Path to user's model.json (NULL -> resolve via config_path sync_dir or in-memory if config_path is also NULL) */
    const char *config_path;      /* Path to user's config.json (NULL -> defaults) */
    const char *builtin_packs_dir;/* Optional built-in packs directory (NULL -> none) */
    const char *user_packs_dir;   /* Optional user packs directory (NULL -> none) */
    const char *messages_path;    /* Optional messages.jsonl for user English terms (NULL -> none) */
    const char *log_path;         /* Optional ime_log.jsonl path (NULL -> logging off) */
    const char *v03_dir;          /* Optional v03 ranker models dir (NULL -> auto under data_dir/models/v03) */
    const char *overrides_json;   /* Optional JSON object of tuning/engine overrides (NULL -> defaults) */
    int32_t top_k;                /* <= 0 -> default (50) */
    int32_t exact_top;            /* < 0 -> default (9); 0 -> None (score all) */
    int32_t prefix_budget;        /* < 0 -> default (12); 0 -> None (unlimited) */
    int32_t max_prefix_cache;     /* <= 0 -> default (512 on desktop, pass 64 on iOS: 1..64 also gives an LM a smaller context and batches, and the engine smaller memos and no system English words) */
    bool enable_swaps;            /* Default true */
    bool enable_fuzzy;            /* Default true */
    bool enable_ngram_fusion;     /* Default true */
    bool load_enabled_packs;      /* Default true: load packs enabled in config_path */
} ZyEngineConfig;

typedef struct ZyRankResult {
    const char *const *candidates;/* Engine-owned array of NUL-terminated UTF-8 strings */
    size_t count;                 /* Number of candidates */
    double total_ms;              /* Total rank time in milliseconds */
    double lm_ms;                 /* LM time in milliseconds */
    int32_t scored;               /* Number of candidates scored by LM */
    bool degraded;                /* True if engine is in fallback lexicon-only mode */
} ZyRankResult;

/* Version & diagnostics.
 * `zy_engine_last_error` NEVER returns NULL: it returns "" if no error is recorded,
 * and reads a thread-local error buffer when `eng == NULL` (e.g. after `zy_engine_create` fails). */
uint32_t zy_api_version(void);
ZyEngineConfig zy_engine_default_config(void);
const char *zy_engine_last_error(const ZyEngine *eng);

/* Lifecycle.
 * Once degraded, subsequent normal calls return ZY_OK with `zy_engine_is_degraded(eng) == true`
 * and `ZyRankResult.degraded == true`; `ZY_ERR_DEGRADED` is returned on the call that caught a panic
 * (while still populating a valid lexicon-fallback `*out_result` on `zy_engine_rank`). */
ZyStatus zy_engine_create(const ZyEngineConfig *cfg, ZyEngine **out_eng);
void zy_engine_destroy(ZyEngine *eng);

/* Off-queue loading of LM and n-gram (RFC Section 7.4: safe to run on a dedicated
 * background loader thread — including ~10 s cold Metal shader compilation — while
 * the serial engine queue serves lexicon-only keystrokes in <100 ms, then hand off
 * ownership to `zy_engine_set_lm` / `zy_engine_set_ngram` on the serial queue. The
 * hand-off itself is not free: it indexes the engine's lexicon for the new part, which
 * takes about 0.2 s for the LM and 0.05 s for the n-gram on an Apple Silicon Mac). */
ZyStatus zy_lm_create(
    const char *gguf_path,
    const char *ple_path,
    const char *tokenizer_path,
    int32_t backend_mode,
    int32_t n_threads,
    int32_t max_prefix_cache,
    ZyLm **out_lm
);
void zy_lm_destroy(ZyLm *lm);
ZyStatus zy_engine_set_lm(ZyEngine *eng, ZyLm *lm); /* Takes ownership of `lm` even on error */

ZyStatus zy_ngram_open(const char *zyng_path, ZyNgram **out_ngram);
void zy_ngram_destroy(ZyNgram *ngram);
ZyStatus zy_engine_set_ngram(ZyEngine *eng, ZyNgram *ngram); /* Takes ownership of `ngram` even on error */

/* Convenience synchronous load + attach (for tests/CLI/evals). */
ZyStatus zy_engine_attach_lm(
    ZyEngine *eng,
    const char *gguf_path,
    const char *ple_path,
    const char *tokenizer_path,
    int32_t backend_mode,
    int32_t n_threads,
    int32_t max_prefix_cache
);
ZyStatus zy_engine_attach_ngram(ZyEngine *eng, const char *zyng_path);

bool zy_engine_has_lm(const ZyEngine *eng);
bool zy_engine_is_degraded(const ZyEngine *eng);

/* Core fast-path IME operations */
ZyStatus zy_engine_rank(
    ZyEngine *eng,
    const char *symbols_utf8,
    const char *raw_keys_utf8, /* Nullable: reconstructed from Dachen symbols if NULL */
    const ZyRankResult **out_result
);

ZyStatus zy_engine_set_context(
    ZyEngine *eng,
    const char *before_utf8,
    const char *after_utf8,    /* Nullable */
    int32_t deleted,           /* < 0 -> unknown; ignored if the text is the one given last, with no commit since */
    int32_t cut                /* < 0 -> unknown, 0 -> false, 1 -> true */
);

/* Learns the English terms in the text before the cursor. Call it before
 * `zy_engine_set_context` for the same text: after it, that text is no news. */
ZyStatus zy_engine_observe_context(
    ZyEngine *eng,
    const char *before_utf8,
    int32_t cut                /* < 0 -> unknown, 0 -> false, 1 -> true */
);

/* Commits a chosen candidate word.
 * `symbols_utf8` MUST be NULL when committing the #1 candidate (`index == 0`)
 * and non-NULL ONLY for explicit non-top-1 picks (`index > 0`), so personal
 * reading overrides are recorded only when the user overrides top-1. */
ZyStatus zy_engine_commit(
    ZyEngine *eng,
    const char *word_utf8,
    const char *symbols_utf8   /* Nullable: NULL for index == 0, non-NULL only for index > 0 */
);
ZyStatus zy_engine_commit_english(ZyEngine *eng, const char *text_utf8);
ZyStatus zy_engine_commit_text(ZyEngine *eng, const char *text_utf8);
ZyStatus zy_engine_undo(ZyEngine *eng, const char **out_text_utf8);

ZyStatus zy_engine_boost_text(ZyEngine *eng, const char *text_utf8, double ttl_seconds); /* <= 0.0 -> default (tuning.boost_ttl) */
ZyStatus zy_engine_set_screen_text(ZyEngine *eng, const char *text_utf8);
ZyStatus zy_engine_save(ZyEngine *eng);
ZyStatus zy_engine_trim(ZyEngine *eng, int32_t level);
ZyStatus zy_engine_precompute(ZyEngine *eng, int32_t kind, const char *payload_utf8 /* Nullable */);

/* Full protocol JSON dispatch (1-to-1 with ime/server.py ops: rank, commit,
 * commit_text, commit_english, boost, screen, abandon, list_packs, set_packs,
 * reload_packs, list_user_words, add_custom_word, remove_custom_word,
 * block_word, unblock_word, forget_word, ping, save, undo).
 * `out_json_utf8` is owned by `eng` and valid until the next call. */
ZyStatus zy_engine_request_json(
    ZyEngine *eng,
    const char *req_json_utf8,
    const char **out_json_utf8
);

/* Debug / eval snapshot JSON (context, prev, after, history_len, counts,
 * last_costs, last_pieces, last_lm_scores) for evals/engine_trace.py. */
ZyStatus zy_engine_state_json(ZyEngine *eng, const char **out_json_utf8);

#ifdef __cplusplus
}
#endif

#endif /* ZHIYIN_CORE_H */
