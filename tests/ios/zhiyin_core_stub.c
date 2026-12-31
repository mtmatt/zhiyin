/* A stand-in for rust/zhiyin-core that records the calls it gets, to test the
 * iOS engine wrapper (tests/ZhiyinCoreEngineTest.swift) and to try the keyboard
 * in the simulator without the real engine.
 *
 * Its candidates for "ㄋㄏ" are "一ㄋㄏ", "二ㄋㄏ"...; none for symbols with ㄦ.
 * Compile with -DSTUB_RANK_DELAY_US=1500000 for an engine slower than fingers. */
#include "zhiyin_core.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef STUB_RANK_DELAY_US
#define STUB_RANK_DELAY_US 0
#endif

enum { CANDIDATES = 30, TEXT = 512 };

struct ZyEngine {
    bool has_lm;
    char texts[CANDIDATES][TEXT];
    const char *candidates[CANDIDATES];
    ZyRankResult result;
};

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static char calls[1 << 16];
static atomic_int inside;
static atomic_int overlaps;
static atomic_int rank_delay_us = STUB_RANK_DELAY_US;

/* For the tests. The caller frees the string. */
char *stub_take_calls(void) {
    pthread_mutex_lock(&lock);
    char *copy = strdup(calls);
    calls[0] = 0;
    pthread_mutex_unlock(&lock);
    return copy;
}
int stub_overlaps(void) { return overlaps; }
void stub_set_rank_delay(int microseconds) { rank_delay_us = microseconds; }

static void enter(const char *name, const char *detail) {
    if (atomic_fetch_add(&inside, 1) > 0) atomic_fetch_add(&overlaps, 1);
    pthread_mutex_lock(&lock);
    size_t used = strlen(calls);
    snprintf(calls + used, sizeof calls - used, "%s(%s)\n", name, detail ? detail : "NULL");
    pthread_mutex_unlock(&lock);
}
static ZyStatus leave(ZyStatus status) {
    atomic_fetch_sub(&inside, 1);
    return status;
}

uint32_t zy_api_version(void) { return ZY_API_VERSION; }
const char *zy_engine_last_error(const ZyEngine *eng) { return eng ? "" : "stub error"; }

ZyEngineConfig zy_engine_default_config(void) {
    ZyEngineConfig config = {.api_version = ZY_API_VERSION, .top_k = -1, .exact_top = -1, .prefix_budget = -1,
                             .max_prefix_cache = -1, .enable_swaps = true, .enable_fuzzy = true,
                             .enable_ngram_fusion = true, .load_enabled_packs = true};
    return config;
}

ZyStatus zy_engine_create(const ZyEngineConfig *cfg, ZyEngine **out_eng) {
    char detail[64];
    snprintf(detail, sizeof detail, "cache=%d personal=%d", cfg->max_prefix_cache, cfg->personal_path != NULL);
    enter("create", detail);
    *out_eng = calloc(1, sizeof(ZyEngine));
    return leave(ZY_OK);
}
void zy_engine_destroy(ZyEngine *eng) { free(eng); }

ZyStatus zy_engine_attach_lm(ZyEngine *eng, const char *gguf_path, const char *ple_path, const char *tokenizer_path,
                             int32_t backend_mode, int32_t n_threads, int32_t max_prefix_cache) {
    char detail[64];
    snprintf(detail, sizeof detail, "backend=%d threads=%d cache=%d", backend_mode, n_threads, max_prefix_cache);
    enter("attach_lm", detail);
    eng->has_lm = gguf_path && ple_path && tokenizer_path;
    return leave(ZY_OK);
}
ZyStatus zy_engine_attach_ngram(ZyEngine *eng, const char *zyng_path) {
    enter("attach_ngram", strrchr(zyng_path, '/') + 1);
    return leave(ZY_OK);
}
bool zy_engine_has_lm(const ZyEngine *eng) { return eng->has_lm; }
bool zy_engine_is_degraded(const ZyEngine *eng) { return false; }

ZyStatus zy_engine_rank(ZyEngine *eng, const char *symbols, const char *raw_keys, const ZyRankResult **out_result) {
    static const char *const numbers[] = {"一", "二", "三", "四", "五", "六", "七", "八", "九", "十"};
    enter("rank", symbols);
    if (rank_delay_us) usleep(rank_delay_us);
    size_t count = strstr(symbols, "ㄦ") ? 0 : CANDIDATES;
    for (size_t i = 0; i < count; i++) {
        snprintf(eng->texts[i], TEXT, "%s%s%s", i < 10 ? "" : numbers[i / 10 - 1], numbers[i % 10], symbols);
        eng->candidates[i] = eng->texts[i];
    }
    eng->result = (ZyRankResult){.candidates = eng->candidates, .count = count, .total_ms = 1};
    *out_result = &eng->result;
    return leave(ZY_OK);
}

ZyStatus zy_engine_set_context(ZyEngine *eng, const char *before, const char *after, int32_t deleted, int32_t cut) {
    char detail[TEXT];
    snprintf(detail, sizeof detail, "%s|%s deleted=%d cut=%d", before, after ? after : "NULL", deleted, cut);
    enter("set_context", detail);
    return leave(ZY_OK);
}
ZyStatus zy_engine_observe_context(ZyEngine *eng, const char *before, int32_t cut) {
    enter("observe_context", before);
    return leave(ZY_OK);
}
ZyStatus zy_engine_commit(ZyEngine *eng, const char *word, const char *symbols) {
    enter("commit", word);
    return leave(ZY_OK);
}
ZyStatus zy_engine_commit_text(ZyEngine *eng, const char *text) {
    enter("commit_text", text);
    return leave(ZY_OK);
}
ZyStatus zy_engine_undo(ZyEngine *eng, const char **out_text) {
    enter("undo", "");
    return leave(ZY_OK);
}
ZyStatus zy_engine_save(ZyEngine *eng) {
    enter("save", "");
    return leave(ZY_OK);
}
ZyStatus zy_engine_trim(ZyEngine *eng, int32_t level) {
    char detail[16];
    snprintf(detail, sizeof detail, "%d", level);
    enter("trim", detail);
    if (level == ZY_TRIM_UNLOAD_LM) eng->has_lm = false;
    return leave(ZY_OK);
}
ZyStatus zy_engine_precompute(ZyEngine *eng, int32_t kind, const char *payload) {
    enter("precompute", payload);
    return leave(ZY_OK);
}
