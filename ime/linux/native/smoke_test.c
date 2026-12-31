/*
 * Standalone C smoke-test harness for Zhiyin v1.0 native C-ABI (`zhiyin_core.h`)
 * and Linux Dachen/UTF-8 helpers (`zhiyin_dachen.h`).
 *
 * Compiles cleanly with `cc` / `clang` on macOS and Linux:
 *
 *   1. Syntax/compile check against `zhiyin_core.h`:
 *        clang -std=c11 -Wall -Wextra -Werror -fsyntax-only \
 *              -I rust/zhiyin-core/include ime/linux/native/smoke_test.c
 *
 *   2. Self-contained unit & mock C-ABI execution (zero external libs needed):
 *        cc -std=c11 -Wall -Wextra -Werror -DZY_SMOKE_MOCK \
 *           -I rust/zhiyin-core/include ime/linux/native/smoke_test.c -o smoke_test
 *        ./smoke_test
 *
 *   3. Linked against real `libzhiyin_core.so` / `libzhiyin_core.dylib`:
 *        cc -std=c11 -Wall -Wextra -Werror \
 *           -I rust/zhiyin-core/include ime/linux/native/smoke_test.c \
 *           -L rust/target/release -lzhiyin_core -o smoke_test
 *        ./smoke_test --data-dir ./data [--gguf path/to/model.gguf] [--ple path/to/model.zyple]
 */

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "zhiyin_core.h"
#include "zhiyin_dachen.h"

#ifdef ZY_SMOKE_MOCK
/* ============================================================================
 * Minimal in-process mock of `zhiyin_core.h` for offline self-testing on any
 * host (macOS/Linux) before `libzhiyin_core` is linked.
 * ============================================================================ */

struct ZyLm {
    int dummy;
};

struct ZyNgram {
    int dummy;
};

struct ZyEngine {
    bool has_lm;
    bool degraded;
    char last_word[128];
    char last_context[512];
    const char *cands[4];
    ZyRankResult result;
};

uint32_t zy_api_version(void) { return ZY_API_VERSION; }

ZyEngineConfig zy_engine_default_config(void) {
    ZyEngineConfig c;
    memset(&c, 0, sizeof(c));
    c.api_version = ZY_API_VERSION;
    c.top_k = 50;
    c.exact_top = 9;
    c.prefix_budget = 12;
    c.max_prefix_cache = 512;
    c.enable_swaps = true;
    c.enable_fuzzy = true;
    c.enable_ngram_fusion = true;
    c.load_enabled_packs = true;
    return c;
}

const char *zy_engine_last_error(const ZyEngine *eng) {
    (void)eng;
    return "";
}

ZyStatus zy_engine_create(const ZyEngineConfig *cfg, ZyEngine **out_eng) {
    if (!cfg || !out_eng || cfg->api_version != ZY_API_VERSION) return ZY_ERR_INVALID_ARG;
    ZyEngine *e = (ZyEngine *)calloc(1, sizeof(ZyEngine));
    if (!e) return ZY_ERR_INTERNAL;
    e->cands[0] = "\xE4\xBD\xA0\xE5\xA5\xBD"; /* 你好 */
    e->cands[1] = "\xE6\x93\xAC\xE5\xA5\xBD"; /* 擬好 */
    e->result.candidates = e->cands;
    e->result.count = 2;
    e->result.total_ms = 0.42;
    e->result.lm_ms = 0.0;
    e->result.scored = 2;
    e->result.degraded = false;
    *out_eng = e;
    return ZY_OK;
}

void zy_engine_destroy(ZyEngine *eng) { free(eng); }

ZyStatus zy_lm_create(
    const char *gguf_path, const char *ple_path, const char *tokenizer_path,
    int32_t backend_mode, int32_t n_threads, int32_t max_prefix_cache,
    ZyLm **out_lm
) {
    (void)ple_path; (void)tokenizer_path; (void)backend_mode;
    (void)n_threads; (void)max_prefix_cache;
    if (!gguf_path || !out_lm) return ZY_ERR_INVALID_ARG;
    ZyLm *lm = (ZyLm *)calloc(1, sizeof(ZyLm));
    if (!lm) return ZY_ERR_INTERNAL;
    *out_lm = lm;
    return ZY_OK;
}

void zy_lm_destroy(ZyLm *lm) { free(lm); }

ZyStatus zy_engine_set_lm(ZyEngine *eng, ZyLm *lm) {
    free(lm);
    if (!eng) return ZY_ERR_INVALID_ARG;
    eng->has_lm = true;
    return ZY_OK;
}

ZyStatus zy_ngram_open(const char *zyng_path, ZyNgram **out_ngram) {
    if (!zyng_path || !out_ngram) return ZY_ERR_INVALID_ARG;
    ZyNgram *ng = (ZyNgram *)calloc(1, sizeof(ZyNgram));
    if (!ng) return ZY_ERR_INTERNAL;
    *out_ngram = ng;
    return ZY_OK;
}

void zy_ngram_destroy(ZyNgram *ngram) { free(ngram); }

ZyStatus zy_engine_set_ngram(ZyEngine *eng, ZyNgram *ngram) {
    free(ngram);
    if (!eng) return ZY_ERR_INVALID_ARG;
    return ZY_OK;
}

ZyStatus zy_engine_observe_context(ZyEngine *eng, const char *before_utf8, int32_t cut) {
    (void)cut;
    if (!eng || !before_utf8) return ZY_ERR_INVALID_ARG;
    return ZY_OK;
}

ZyStatus zy_engine_attach_lm(
    ZyEngine *eng, const char *gguf_path, const char *ple_path,
    const char *tokenizer_path, int32_t backend_mode, int32_t n_threads,
    int32_t max_prefix_cache
) {
    (void)ple_path; (void)tokenizer_path; (void)backend_mode;
    (void)n_threads; (void)max_prefix_cache;
    if (!eng || !gguf_path) return ZY_ERR_INVALID_ARG;
    eng->has_lm = true;
    return ZY_OK;
}

ZyStatus zy_engine_attach_ngram(ZyEngine *eng, const char *zyng_path) {
    if (!eng || !zyng_path) return ZY_ERR_INVALID_ARG;
    return ZY_OK;
}

bool zy_engine_has_lm(const ZyEngine *eng) { return eng && eng->has_lm; }
bool zy_engine_is_degraded(const ZyEngine *eng) { return eng && eng->degraded; }

ZyStatus zy_engine_rank(
    ZyEngine *eng, const char *symbols_utf8, const char *raw_keys_utf8,
    const ZyRankResult **out_result
) {
    (void)raw_keys_utf8;
    if (!eng || !symbols_utf8 || !out_result) return ZY_ERR_INVALID_ARG;
    *out_result = &eng->result;
    return ZY_OK;
}

ZyStatus zy_engine_set_context(
    ZyEngine *eng, const char *before_utf8, const char *after_utf8,
    int32_t deleted, int32_t cut
) {
    (void)after_utf8; (void)deleted; (void)cut;
    if (!eng || !before_utf8) return ZY_ERR_INVALID_ARG;
    snprintf(eng->last_context, sizeof(eng->last_context), "%s", before_utf8);
    return ZY_OK;
}

ZyStatus zy_engine_commit(ZyEngine *eng, const char *word_utf8, const char *symbols_utf8) {
    (void)symbols_utf8;
    if (!eng || !word_utf8) return ZY_ERR_INVALID_ARG;
    snprintf(eng->last_word, sizeof(eng->last_word), "%s", word_utf8);
    return ZY_OK;
}

ZyStatus zy_engine_commit_text(ZyEngine *eng, const char *text_utf8) {
    if (!eng || !text_utf8) return ZY_ERR_INVALID_ARG;
    return ZY_OK;
}

ZyStatus zy_engine_commit_english(ZyEngine *eng, const char *text_utf8) {
    if (!eng || !text_utf8) return ZY_ERR_INVALID_ARG;
    return ZY_OK;
}

ZyStatus zy_engine_undo(ZyEngine *eng, const char **out_text_utf8) {
    if (!eng || !out_text_utf8) return ZY_ERR_INVALID_ARG;
    *out_text_utf8 = eng->last_word;
    return ZY_OK;
}

ZyStatus zy_engine_precompute(ZyEngine *eng, int32_t kind, const char *payload_utf8) {
    (void)kind; (void)payload_utf8;
    return eng ? ZY_OK : ZY_ERR_INVALID_ARG;
}

ZyStatus zy_engine_trim(ZyEngine *eng, int32_t level) {
    (void)level;
    return eng ? ZY_OK : ZY_ERR_INVALID_ARG;
}

ZyStatus zy_engine_save(ZyEngine *eng) {
    return eng ? ZY_OK : ZY_ERR_INVALID_ARG;
}
#endif /* ZY_SMOKE_MOCK */

static int test_dachen_and_utf8_helpers(void) {
    /* Verify Dachen mapping for "su3cl3" -> "ㄋㄧˇㄏㄠˇ" (你好) */
    const char *raw = "su3cl3";
    char buf[64] = {0};
    for (size_t i = 0; raw[i]; ++i) {
        const char *sym = zy_dachen_symbol(raw[i]);
        assert(sym != NULL);
        strcat(buf, sym);
    }
    const char *expected = "\xE3\x84\x8B\xE3\x84\xA7\xCB\x87\xE3\x84\x8F\xE3\x84\xA0\xCB\x87";
    assert(strcmp(buf, expected) == 0);
    assert(zy_utf8_char_count(buf) == 6);

    /* Verify tone keys */
    assert(zy_is_tone_key(' '));
    assert(zy_is_tone_key('3'));
    assert(zy_is_tone_key('4'));
    assert(zy_is_tone_key('6'));
    assert(zy_is_tone_key('7'));
    assert(!zy_is_tone_key('s'));
    assert(!zy_is_tone_key('1'));

    /* Verify punctuation and shift-digits */
    assert(strcmp(zy_punctuation_for_char('<'), "\xEF\xBC\x8C") == 0);
    assert(strcmp(zy_punctuation_for_char('>'), "\xE3\x80\x82") == 0);
    assert(strcmp(zy_punctuation_for_char('['), "\xE3\x80\x8C") == 0);
    assert(zy_punctuation_for_char('a') == NULL);
    assert(zy_shift_digit_index('!') == 0);
    assert(zy_shift_digit_index('@') == 1);
    assert(zy_shift_digit_index('#') == 2);
    assert(zy_shift_digit_index('$') == 3);
    assert(zy_shift_digit_index('%') == -1);

    /* Verify UTF-8 tail/head slicing across multi-byte CJK characters */
    const char *sample = "\xE4\xBB\x8A\xE5\xA4\xA9\xE5\xA4\xA9\xE6\xB0\xA3\xE7\x9C\x9F\xE5\xA5\xBD"; /* 今天天氣真好 */
    char tail[32];
    bool truncated = false;
    zy_utf8_tail_slice(sample, strlen(sample), 3, tail, sizeof(tail), &truncated);
    assert(truncated == true);
    assert(strcmp(tail, "\xE6\xB0\xA3\xE7\x9C\x9F\xE5\xA5\xBD") == 0); /* 氣真好 */

    char head[32];
    zy_utf8_head_slice(sample, 2, head, sizeof(head));
    assert(strcmp(head, "\xE4\xBB\x8A\xE5\xA4\xA9") == 0); /* 今天 */

    /* Verify strict JSON boolean field parser */
    bool val = false;
    assert(zy_json_parse_bool_field("{\"english_until_enter\": false, \"shift_toggles\": true}", "english_until_enter", &val) && !val);
    assert(zy_json_parse_bool_field("{\"english_until_enter\": false, \"shift_toggles\": true}", "shift_toggles", &val) && val);
    assert(!zy_json_parse_bool_field("{\"note\": \"\\\"shift_toggles\\\": true\", \"shift_toggles_x\": true}", "shift_toggles", &val));

    printf("[OK] Dachen keymap, punctuation, UTF-8 slicing, and JSON settings helpers\n");
    return 0;
}

int main(int argc, char **argv) {
    const char *data_dir = NULL;
    const char *lexicon_mmap = NULL;
    const char *ngram_mmap = NULL;
    const char *gguf_path = NULL;
    const char *ple_path = NULL;
    const char *tokenizer_path = NULL;
    const char *v03_dir = NULL;
    const char *packs_dir = NULL;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc) {
            data_dir = argv[++i];
        } else if (strcmp(argv[i], "--lexicon") == 0 && i + 1 < argc) {
            lexicon_mmap = argv[++i];
        } else if (strcmp(argv[i], "--ngram") == 0 && i + 1 < argc) {
            ngram_mmap = argv[++i];
        } else if (strcmp(argv[i], "--gguf") == 0 && i + 1 < argc) {
            gguf_path = argv[++i];
        } else if (strcmp(argv[i], "--ple") == 0 && i + 1 < argc) {
            ple_path = argv[++i];
        } else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) {
            tokenizer_path = argv[++i];
        } else if (strcmp(argv[i], "--v03-dir") == 0 && i + 1 < argc) {
            v03_dir = argv[++i];
        } else if (strcmp(argv[i], "--packs-dir") == 0 && i + 1 < argc) {
            packs_dir = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("Usage: %s [--data-dir DIR] [--lexicon FILE] [--ngram FILE]\n"
                   "          [--gguf FILE] [--ple FILE] [--tokenizer FILE]\n"
                   "          [--v03-dir DIR] [--packs-dir DIR]\n", argv[0]);
            return 0;
        }
    }

    if (test_dachen_and_utf8_helpers() != 0) {
        return 1;
    }

    uint32_t ver = zy_api_version();
    if (ver != ZY_API_VERSION) {
        fprintf(stderr, "FAIL: zy_api_version() = %u, expected %u\n", ver, (unsigned)ZY_API_VERSION);
        return 1;
    }
    printf("[OK] zy_api_version() == %u\n", ver);

    ZyLinuxPaths paths;
    zy_linux_resolve_paths(&paths, data_dir);

    ZyEngineConfig cfg = zy_engine_default_config();
    cfg.data_dir = data_dir ? data_dir : (paths.data_dir[0] ? paths.data_dir : NULL);
    cfg.lexicon_mmap = lexicon_mmap ? lexicon_mmap : (paths.lexicon_mmap[0] ? paths.lexicon_mmap : NULL);
    cfg.ngram_mmap = NULL;
    cfg.v03_dir = v03_dir ? v03_dir : (paths.v03_dir[0] ? paths.v03_dir : NULL);
    cfg.builtin_packs_dir = packs_dir ? packs_dir : (paths.builtin_packs_dir[0] ? paths.builtin_packs_dir : NULL);
    cfg.personal_path = NULL; /* keep smoke test in-memory, never write user model.json */
    cfg.config_path = NULL;

    ZyEngine *eng = NULL;
    ZyStatus st = zy_engine_create(&cfg, &eng);
    if (st != ZY_OK || !eng) {
        fprintf(stderr, "FAIL: zy_engine_create() returned %d\n", (int)st);
        return 1;
    }
    printf("[OK] zy_engine_create() succeeded (degraded=%d)\n", zy_engine_is_degraded(eng) ? 1 : 0);

    const char *use_ngram = ngram_mmap ? ngram_mmap : (paths.ngram_mmap[0] ? paths.ngram_mmap : NULL);
    if (use_ngram) {
        ZyNgram *ng = NULL;
        st = zy_ngram_open(use_ngram, &ng);
        if (st != ZY_OK || !ng) {
            fprintf(stderr, "FAIL: zy_ngram_open(%s) -> %d (%s)\n",
                    use_ngram, (int)st, zy_engine_last_error(NULL));
            zy_engine_destroy(eng);
            return 1;
        }
        st = zy_engine_set_ngram(eng, ng);
        if (st != ZY_OK) {
            fprintf(stderr, "FAIL: zy_engine_set_ngram(%s) -> %d (%s)\n",
                    use_ngram, (int)st, zy_engine_last_error(eng));
            zy_engine_destroy(eng);
            return 1;
        }
        printf("[OK] zy_ngram_open + zy_engine_set_ngram(%s)\n", use_ngram);
    }

    const char *use_gguf = gguf_path ? gguf_path : (paths.gguf_path[0] ? paths.gguf_path : NULL);
    const char *use_ple = ple_path ? ple_path : (paths.ple_path[0] ? paths.ple_path : NULL);
    const char *use_tok = tokenizer_path ? tokenizer_path : (paths.tokenizer_path[0] ? paths.tokenizer_path : NULL);
    if (use_gguf) {
        ZyLm *lm = NULL;
        st = zy_lm_create(use_gguf, use_ple, use_tok, ZY_BACKEND_CPU, 2, 128, &lm);
        if (st != ZY_OK || !lm) {
            fprintf(stderr, "FAIL: zy_lm_create(%s) -> %d (%s)\n",
                    use_gguf, (int)st, zy_engine_last_error(NULL));
            zy_engine_destroy(eng);
            return 1;
        }
        st = zy_engine_set_lm(eng, lm);
        if (st != ZY_OK) {
            fprintf(stderr, "FAIL: zy_engine_set_lm(%s) -> %d (%s)\n",
                    use_gguf, (int)st, zy_engine_last_error(eng));
            zy_engine_destroy(eng);
            return 1;
        }
        printf("[OK] zy_lm_create + zy_engine_set_lm(%s, has_lm=%d)\n",
               use_gguf, zy_engine_has_lm(eng) ? 1 : 0);
    }

    /* Observe + set context, rank "ㄋㄧˇㄏㄠˇ" (su3cl3), commit top candidate, undo, trim */
    st = zy_engine_observe_context(eng, "\xE4\xBB\x8A\xE5\xA4\xA9", 0); /* 今天 */
    if (st != ZY_OK) {
        fprintf(stderr, "FAIL: zy_engine_observe_context() -> %d\n", (int)st);
        zy_engine_destroy(eng);
        return 1;
    }
    st = zy_engine_set_context(eng, "\xE4\xBB\x8A\xE5\xA4\xA9", NULL, 0, 0); /* 今天 */
    if (st != ZY_OK) {
        fprintf(stderr, "FAIL: zy_engine_set_context() -> %d\n", (int)st);
        zy_engine_destroy(eng);
        return 1;
    }

    const char *syms = "\xE3\x84\x8B\xE3\x84\xA7\xCB\x87\xE3\x84\x8F\xE3\x84\xA0\xCB\x87";
    const ZyRankResult *res = NULL;
    st = zy_engine_rank(eng, syms, "su3cl3", &res);
    if ((st != ZY_OK && st != ZY_ERR_DEGRADED) || !res || !res->candidates ||
        res->count == 0 || !res->candidates[0]) {
        fprintf(stderr, "FAIL: zy_engine_rank() -> %d (count=%zu)\n",
                (int)st, res ? res->count : 0);
        zy_engine_destroy(eng);
        return 1;
    }
    /* Copy candidates into local buffers BEFORE calling mutating zy_engine_commit (C3). */
    char top1[256];
    snprintf(top1, sizeof(top1), "%s", res->candidates[0]);
    char top2[256] = {0};
    bool has_top2 = (res->count > 1 && res->candidates[1] != NULL);
    if (has_top2) {
        snprintf(top2, sizeof(top2), "%s", res->candidates[1]);
    }
    printf("[OK] zy_engine_rank(su3cl3) -> %zu candidates (top1=%s, %.2f ms, lm=%.2f ms, degraded=%d)\n",
           res->count, top1, res->total_ms, res->lm_ms, res->degraded ? 1 : 0);

    /* Top-1 commit (index == 0): MUST pass NULL for symbols_utf8. */
    st = zy_engine_commit(eng, top1, NULL);
    if (st != ZY_OK) {
        fprintf(stderr, "FAIL: zy_engine_commit(top1, NULL) -> %d\n", (int)st);
        zy_engine_destroy(eng);
        return 1;
    }

    st = zy_engine_precompute(eng, ZY_PRECOMPUTE_FOR_SYMBOL, "\xE3\x84\x8B");
    assert(st == ZY_OK);

    const char *undone = NULL;
    st = zy_engine_undo(eng, &undone);
    if (st != ZY_OK) {
        fprintf(stderr, "FAIL: zy_engine_undo() -> %d\n", (int)st);
        zy_engine_destroy(eng);
        return 1;
    }
    printf("[OK] zy_engine_commit(top1, NULL) + zy_engine_undo (undone=%s)\n", undone ? undone : "");

    /* Non-top-1 explicit pick (index > 0): pass non-NULL symbols_utf8. */
    if (has_top2) {
        st = zy_engine_commit(eng, top2, syms);
        if (st != ZY_OK) {
            fprintf(stderr, "FAIL: zy_engine_commit(top2, syms) -> %d\n", (int)st);
            zy_engine_destroy(eng);
            return 1;
        }
        undone = NULL;
        st = zy_engine_undo(eng, &undone);
        if (st != ZY_OK) {
            fprintf(stderr, "FAIL: zy_engine_undo(top2) -> %d\n", (int)st);
            zy_engine_destroy(eng);
            return 1;
        }
        printf("[OK] zy_engine_commit(top2, syms) + zy_engine_undo (undone=%s)\n", undone ? undone : "");
    }

    st = zy_engine_commit_english(eng, "Zhiyin");
    assert(st == ZY_OK);
    st = zy_engine_commit_text(eng, "\xE3\x80\x82");
    assert(st == ZY_OK);
    st = zy_engine_trim(eng, ZY_TRIM_AGGRESSIVE);
    assert(st == ZY_OK);
    st = zy_engine_save(eng);
    assert(st == ZY_OK);

    zy_engine_destroy(eng);
    printf("[OK] Native Zhiyin C-ABI smoke test PASSED\n");
    return 0;
}
