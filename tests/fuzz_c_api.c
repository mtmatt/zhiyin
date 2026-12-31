/*
 * Zhiyin v1.0 C-ABI Stress & Fuzz Harness (RFC M2 acceptance criteria).
 *
 * Exercises all 29 functions declared in rust/zhiyin-core/include/zhiyin_core.h
 * under AddressSanitizer + UndefinedBehaviorSanitizer:
 *   1. Deterministic edge-case suite: NULL pointers, bad api_version, invalid
 *      UTF-8 sequences, 64 KiB strings, embedded NULs, invalid enum values,
 *      NaN/Inf/negative TTLs, malformed JSON, protocol ops, and create/destroy
 *      cycles.
 *   2. Seeded randomized stress loop for `--seconds N` (default 10s for CI,
 *      3600s for the 1-hour M2 soak) covering rapid sequences of rank, context,
 *      commit, undo, boost, screen text, save, trim, precompute, request_json,
 *      state_json, LM/n-gram lifecycle, and periodic engine recreation.
 *
 * Ownership rule: engine-owned pointers (`ZyRankResult*`, `const char*`) are
 * verified immediately and NEVER passed back into mutating engine calls; any
 * candidate reused as input is deep-copied into caller-owned memory first.
 */

#define _POSIX_C_SOURCE 200809L

#include "zhiyin_core.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* CLI Options & Metrics                                                     */
/* ------------------------------------------------------------------------- */

typedef struct FuzzOpts {
    uint64_t seconds;
    uint64_t seed;
    const char *data_dir;
    const char *lexicon_path;
    const char *ngram_path;
    const char *gguf_path;
    const char *ple_path;
    const char *tokenizer_path;
    int32_t backend_mode;
    bool allow_degraded;
} FuzzOpts;

enum ApiId {
    API_API_VERSION = 0,
    API_DEFAULT_CONFIG,
    API_LAST_ERROR,
    API_CREATE,
    API_DESTROY,
    API_LM_CREATE,
    API_LM_DESTROY,
    API_SET_LM,
    API_NGRAM_OPEN,
    API_NGRAM_DESTROY,
    API_SET_NGRAM,
    API_ATTACH_LM,
    API_ATTACH_NGRAM,
    API_HAS_LM,
    API_IS_DEGRADED,
    API_RANK,
    API_SET_CONTEXT,
    API_OBSERVE_CONTEXT,
    API_COMMIT,
    API_COMMIT_ENGLISH,
    API_COMMIT_TEXT,
    API_UNDO,
    API_BOOST_TEXT,
    API_SET_SCREEN_TEXT,
    API_SAVE,
    API_TRIM,
    API_PRECOMPUTE,
    API_REQUEST_JSON,
    API_STATE_JSON,
    API_COUNT
};

static const char *const kApiNames[API_COUNT] = {
    "zy_api_version",
    "zy_engine_default_config",
    "zy_engine_last_error",
    "zy_engine_create",
    "zy_engine_destroy",
    "zy_lm_create",
    "zy_lm_destroy",
    "zy_engine_set_lm",
    "zy_ngram_open",
    "zy_ngram_destroy",
    "zy_engine_set_ngram",
    "zy_engine_attach_lm",
    "zy_engine_attach_ngram",
    "zy_engine_has_lm",
    "zy_engine_is_degraded",
    "zy_engine_rank",
    "zy_engine_set_context",
    "zy_engine_observe_context",
    "zy_engine_commit",
    "zy_engine_commit_english",
    "zy_engine_commit_text",
    "zy_engine_undo",
    "zy_engine_boost_text",
    "zy_engine_set_screen_text",
    "zy_engine_save",
    "zy_engine_trim",
    "zy_engine_precompute",
    "zy_engine_request_json",
    "zy_engine_state_json"
};

typedef struct FuzzStats {
    uint64_t api_calls[API_COUNT];
    uint64_t status_ok;
    uint64_t status_invalid_arg;
    uint64_t status_io;
    uint64_t status_model;
    uint64_t status_panic;
    uint64_t status_degraded;
    uint64_t status_internal;
    uint64_t status_unknown;
    uint64_t fuzz_iters;
    uint64_t recreate_cycles;
    uint64_t candidates_inspected;
    uint64_t invariant_failures;
} FuzzStats;

static FuzzStats g_stats;

static void record_failure(const char *msg, int line) {
    g_stats.invariant_failures++;
    fprintf(stderr, "[fuzz_c_api] INVARIANT FAILURE (line %d): %s\n", line, msg);
}

#define CHECK(cond, msg)                     \
    do {                                     \
        if (!(cond)) {                       \
            record_failure((msg), __LINE__); \
        }                                    \
    } while (0)

static void record_status(ZyStatus st) {
    switch (st) {
        case ZY_OK:
            g_stats.status_ok++;
            break;
        case ZY_ERR_INVALID_ARG:
            g_stats.status_invalid_arg++;
            break;
        case ZY_ERR_IO:
            g_stats.status_io++;
            break;
        case ZY_ERR_MODEL:
            g_stats.status_model++;
            break;
        case ZY_ERR_PANIC:
            g_stats.status_panic++;
            break;
        case ZY_ERR_DEGRADED:
            g_stats.status_degraded++;
            break;
        case ZY_ERR_INTERNAL:
            g_stats.status_internal++;
            break;
        default:
            g_stats.status_unknown++;
            record_failure("returned status outside ZyStatus enum", __LINE__);
            break;
    }
}

/* ------------------------------------------------------------------------- */
/* Deterministic PRNG (xoshiro256** seeded via splitmix64)                   */
/* ------------------------------------------------------------------------- */

typedef struct Rng {
    uint64_t s[4];
} Rng;

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rng_seed(Rng *rng, uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; i++) {
        rng->s[i] = splitmix64(&x);
    }
}

static uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static uint64_t rng_u64(Rng *rng) {
    const uint64_t result = rotl64(rng->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = rng->s[1] << 17;
    rng->s[2] ^= rng->s[0];
    rng->s[3] ^= rng->s[1];
    rng->s[1] ^= rng->s[2];
    rng->s[0] ^= rng->s[3];
    rng->s[2] ^= t;
    rng->s[3] = rotl64(rng->s[3], 45);
    return result;
}

static uint32_t rng_bound(Rng *rng, uint32_t bound) {
    if (bound <= 1U) {
        return 0U;
    }
    return (uint32_t)(rng_u64(rng) % (uint64_t)bound);
}

static bool rng_chance(Rng *rng, uint32_t num, uint32_t den) {
    return rng_bound(rng, den) < num;
}

/* ------------------------------------------------------------------------- */
/* Time & Memory Helpers                                                     */
/* ------------------------------------------------------------------------- */

static double now_monotonic_sec(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0.0;
    }
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *xmalloc(size_t n) {
    void *p = malloc(n > 0 ? n : 1);
    if (!p) {
        fprintf(stderr, "[fuzz_c_api] fatal: out of memory (%zu bytes)\n", n);
        abort();
    }
    return p;
}

static char *xstrdup_n(const char *s, size_t max_len) {
    if (!s) {
        return NULL;
    }
    size_t len = strlen(s);
    if (len > max_len) {
        len = max_len;
    }
    char *copy = (char *)xmalloc(len + 1);
    memcpy(copy, s, len);
    copy[len] = '\0';
    return copy;
}

/* Touch every byte of an engine-owned C string so ASan checks bounds/validity. */
static volatile size_t g_sink = 0;

static void touch_cstr(const char *s) {
    if (!s) {
        return;
    }
    size_t n = strlen(s);
    size_t acc = n;
    if (n > 0) {
        acc += (unsigned char)s[0] + (unsigned char)s[n - 1];
    }
    g_sink ^= acc;
}

static void verify_last_error(const ZyEngine *eng) {
    g_stats.api_calls[API_LAST_ERROR]++;
    const char *err = zy_engine_last_error(eng);
    CHECK(err != NULL, "zy_engine_last_error must never return NULL");
    touch_cstr(err);
}

/* ------------------------------------------------------------------------- */
/* Corpus & Adversarial Input Tables                                         */
/* ------------------------------------------------------------------------- */

static const char *const kZhuyinSyms[] = {
    "ㄅ", "ㄆ", "ㄇ", "ㄈ", "ㄉ", "ㄊ", "ㄋ", "ㄌ", "ㄍ", "ㄎ", "ㄏ",
    "ㄐ", "ㄑ", "ㄒ", "ㄓ", "ㄔ", "ㄕ", "ㄖ", "ㄗ", "ㄘ", "ㄙ",
    "ㄧ", "ㄨ", "ㄩ",
    "ㄚ", "ㄛ", "ㄜ", "ㄝ", "ㄞ", "ㄟ", "ㄠ", "ㄡ", "ㄢ", "ㄣ", "ㄤ", "ㄥ", "ㄦ",
    "ˊ", "ˇ", "ˋ", "˙"
};
static const size_t kNumZhuyinSyms = sizeof(kZhuyinSyms) / sizeof(kZhuyinSyms[0]);

static const char *const kDachenKeys = "1qaz2wsxedcrfv5tgbyhnujm8ik,9ol.0p;/-6347 ";

static const char *const kValidZhuyinSamples[] = {
    "",
    "ㄋㄏ",
    "ㄋㄧˇㄏㄠˇ",
    "ㄨㄛˇㄇㄣ˙",
    "ㄓㄧㄣ",
    "ㄐㄧㄣㄊㄧㄢㄊㄧㄢㄑㄧˋㄏㄣˇㄏㄠˇ",
    "ˇㄅ",
    "ˊˇˋ˙",
    "ㄊㄞˊㄨㄢ",
    "ㄉㄧㄢˋㄋㄠˇ",
    "ㄅㄆㄇㄈㄉㄊㄋㄌ",
    "hello ㄋㄏ",
    "api ㄘㄜˋㄕˋ",
    "   ",
    "！？。，、",
    "🎉ㄋㄏ🚀"
};
static const size_t kNumValidZhuyin = sizeof(kValidZhuyinSamples) / sizeof(kValidZhuyinSamples[0]);

static const char *const kTextSamples[] = {
    "",
    "你好",
    "今天天氣真好，我們去吃飯吧。",
    "知音輸入法 v1.0 Rust 原生核心",
    "Hello, world!",
    "API JSON UTF-8 CMake macOS iOS",
    "a",
    " ",
    "\n\t\r",
    "台積電 TSMC 2330",
    "🎉🔥🚀🇹🇼",
    "測試\x01\x02\x1f控制字元"
};
static const size_t kNumTextSamples = sizeof(kTextSamples) / sizeof(kTextSamples[0]);

static const char *const kInvalidUtf8Samples[] = {
    "\x80",
    "\xbf",
    "\xfe",
    "\xff",
    "\xc0\xaf",
    "\xc1\xbf",
    "\xc0\x80",
    "\xc2",
    "\xe3\x84",
    "\xf0\x9f\x98",
    "\xed\xa0\x80",
    "\xed\xbf\xbf",
    "\xf4\x90\x80\x80",
    "ㄋㄏ\xff\xfe",
    "\x80ㄋㄧˇ\xfeㄏㄠˇ\xc3",
    "{\"op\":\"rank\",\"symbols\":\"\xff\xfe\"}"
};
static const size_t kNumInvalidUtf8 = sizeof(kInvalidUtf8Samples) / sizeof(kInvalidUtf8Samples[0]);

/* Buffers containing embedded NUL bytes followed by valid or invalid data. */
static const char kEmbNulValidPrefix[] = "ㄋㄧˇ\0ㄏㄠˇ\xff\xfe\x80";
static const char kEmbNulLeading[] = "\0ㄋㄏ\xff\xfeTRAILING_BYTES";
static const char kEmbNulJson[] = "{\"op\":\"ping\"}\0{\"op\":\"rank\",\"symbols\":\"\xff\"}";
static const char kEmbNulText[] = "你好\0世界\xed\xa0\x80";

static const char *const kEmbeddedNulSamples[] = {
    kEmbNulValidPrefix,
    kEmbNulLeading,
    kEmbNulJson,
    kEmbNulText
};
static const size_t kNumEmbeddedNul = sizeof(kEmbeddedNulSamples) / sizeof(kEmbeddedNulSamples[0]);

static const int32_t kEdgeEnums[] = {
    INT32_MIN, -1000, -2, -1, 0, 1, 2, 3, 4, 99, 1024, INT32_MAX
};
static const size_t kNumEdgeEnums = sizeof(kEdgeEnums) / sizeof(kEdgeEnums[0]);

static const char *const kMalformedJsonSamples[] = {
    "",
    " ",
    "{",
    "}",
    "[]",
    "null",
    "true",
    "12345",
    "\"ping\"",
    "{}",
    "{\"op\":null}",
    "{\"op\":123}",
    "{\"op\":\"\"}",
    "{\"op\":\"unknown_op_xyz\"}",
    "{\"op\":\"rank\"}",
    "{\"op\":\"rank\",\"symbols\":123,\"raw_keys\":[]}",
    "{\"op\":\"commit\",\"word\":null,\"symbols\":true}",
    "{\"op\":\"boost\",\"text\":\"你好\",\"ttl\":\"not-a-number\"}",
    "{\"op\":\"boost\",\"text\":\"你好\",\"ttl\":-999999999999999999999}",
    "{\"op\":\"set_packs\",\"enabled\":\"not-an-array\"}",
    "{\"op\":\"add_custom_word\",\"word\":\"\",\"reading\":\"\"}",
    "{\"op\":\"rank\",\"symbols\":\"ㄋㄏ\", trailing}",
    "{\"a\":1,\"b\":[1,2,3,",
    "{\"op\":\"ping\"}{\"op\":\"ping\"}"
};
static const size_t kNumMalformedJson = sizeof(kMalformedJsonSamples) / sizeof(kMalformedJsonSamples[0]);

static const char *const kValidProtocolJson[] = {
    "{\"op\":\"ping\"}",
    "{\"op\":\"rank\",\"symbols\":\"ㄋㄏ\",\"raw_keys\":\"su\"}",
    "{\"op\":\"rank\",\"symbols\":\"ㄨㄛˇㄇㄣ˙\"}",
    "{\"op\":\"commit\",\"word\":\"你好\",\"symbols\":\"ㄋㄏ\"}",
    "{\"op\":\"commit_text\",\"text\":\"今天天氣不錯\"}",
    "{\"op\":\"commit_english\",\"text\":\"TypeScript\"}",
    "{\"op\":\"boost\",\"text\":\"知音輸入法\",\"ttl\":30.0}",
    "{\"op\":\"screen\",\"text\":\"目前畫面上的文字範例\"}",
    "{\"op\":\"abandon\"}",
    "{\"op\":\"list_packs\"}",
    "{\"op\":\"set_packs\",\"enabled\":[]}",
    "{\"op\":\"reload_packs\"}",
    "{\"op\":\"list_user_words\"}",
    "{\"op\":\"add_custom_word\",\"word\":\"知音測試\",\"reading\":\"ㄓㄧㄣㄘㄜˋㄕˋ\"}",
    "{\"op\":\"remove_custom_word\",\"word\":\"知音測試\",\"reading\":\"ㄓㄧㄣㄘㄜˋㄕˋ\"}",
    "{\"op\":\"block_word\",\"word\":\"測試封鎖\",\"reading\":\"ㄘㄜˋㄕˋ\"}",
    "{\"op\":\"unblock_word\",\"word\":\"測試封鎖\",\"reading\":\"ㄘㄜˋㄕˋ\"}",
    "{\"op\":\"forget_word\",\"word\":\"你好\"}",
    "{\"op\":\"save\"}",
    "{\"op\":\"undo\"}"
};
static const size_t kNumValidProtocolJson = sizeof(kValidProtocolJson) / sizeof(kValidProtocolJson[0]);

/* ------------------------------------------------------------------------- */
/* Huge (64 KiB) Buffers                                                     */
/* ------------------------------------------------------------------------- */

enum { HUGE_LEN = 65536 };

typedef struct HugeBuffers {
    char *ascii;        /* 64 KiB ASCII text */
    char *zhuyin;       /* 64 KiB valid UTF-8 Zhuyin */
    char *cjk;          /* 64 KiB valid UTF-8 CJK */
    char *invalid_utf8; /* 64 KiB invalid UTF-8 bytes */
    char *deep_json;    /* 64 KiB deeply nested JSON */
    char *emb_nul;      /* 64 KiB buffer with embedded NUL near start + invalid tail */
} HugeBuffers;

static HugeBuffers make_huge_buffers(void) {
    HugeBuffers h;
    h.ascii = (char *)xmalloc(HUGE_LEN + 1);
    for (size_t i = 0; i < HUGE_LEN; i++) {
        h.ascii[i] = (char)('a' + (i % 26));
    }
    h.ascii[HUGE_LEN] = '\0';

    /* Fill with valid 3-byte Zhuyin symbols (ㄅ = 0xE3 0x84 0x85). */
    h.zhuyin = (char *)xmalloc(HUGE_LEN + 1);
    size_t pos = 0;
    size_t sym_idx = 0;
    while (pos + 4 <= HUGE_LEN) {
        const char *sym = kZhuyinSyms[sym_idx++ % kNumZhuyinSyms];
        size_t slen = strlen(sym);
        memcpy(h.zhuyin + pos, sym, slen);
        pos += slen;
    }
    h.zhuyin[pos] = '\0';

    /* Fill with valid 3-byte CJK ("你" / "好"). */
    h.cjk = (char *)xmalloc(HUGE_LEN + 1);
    pos = 0;
    for (size_t i = 0; pos + 3 <= HUGE_LEN; i++) {
        const char *ch = (i & 1U) ? "好" : "你";
        memcpy(h.cjk + pos, ch, 3);
        pos += 3;
    }
    h.cjk[pos] = '\0';

    /* Fill with invalid UTF-8 bytes (no interior NUL). */
    h.invalid_utf8 = (char *)xmalloc(HUGE_LEN + 1);
    for (size_t i = 0; i < HUGE_LEN; i++) {
        h.invalid_utf8[i] = (char)(0x80U | (i & 0x7FU));
    }
    h.invalid_utf8[HUGE_LEN] = '\0';

    /* Deeply nested JSON arrays: [[[[...]]]] */
    h.deep_json = (char *)xmalloc(HUGE_LEN + 1);
    size_t half = HUGE_LEN / 2;
    memset(h.deep_json, '[', half);
    memset(h.deep_json + half, ']', half);
    h.deep_json[HUGE_LEN] = '\0';

    /* Embedded NUL after 16 bytes, followed by 64 KiB of 0xFF. */
    h.emb_nul = (char *)xmalloc(HUGE_LEN + 1);
    memset(h.emb_nul, (int)(unsigned char)0xFF, HUGE_LEN);
    memcpy(h.emb_nul, "ㄋㄧˇㄏㄠˇ", strlen("ㄋㄧˇㄏㄠˇ") + 1);
    h.emb_nul[HUGE_LEN] = '\0';

    return h;
}

static void free_huge_buffers(HugeBuffers *h) {
    free(h->ascii);
    free(h->zhuyin);
    free(h->cjk);
    free(h->invalid_utf8);
    free(h->deep_json);
    free(h->emb_nul);
    memset(h, 0, sizeof(*h));
}

/* ------------------------------------------------------------------------- */
/* Random String Generators (caller-owned buffers)                           */
/* ------------------------------------------------------------------------- */

static const char *pick_edge_str(Rng *rng, const HugeBuffers *huge, char *scratch, size_t cap,
                                 bool zhuyin_bias) {
    uint32_t kind = rng_bound(rng, 100);
    if (kind < 5) {
        return NULL;
    }
    if (kind < 10) {
        return "";
    }
    if (kind < 18) {
        return kInvalidUtf8Samples[rng_bound(rng, (uint32_t)kNumInvalidUtf8)];
    }
    if (kind < 24) {
        return kEmbeddedNulSamples[rng_bound(rng, (uint32_t)kNumEmbeddedNul)];
    }
    if (kind == 24) {
        switch (rng_bound(rng, 6)) {
            case 0: return huge->ascii;
            case 1: return huge->zhuyin;
            case 2: return huge->cjk;
            case 3: return huge->invalid_utf8;
            case 4: return huge->deep_json;
            default: return huge->emb_nul;
        }
    }
    if (kind < 45) {
        if (zhuyin_bias) {
            return kValidZhuyinSamples[rng_bound(rng, (uint32_t)kNumValidZhuyin)];
        }
        return kTextSamples[rng_bound(rng, (uint32_t)kNumTextSamples)];
    }

    /* Generate a random Zhuyin, mixed, or raw-byte string in scratch. */
    if (cap < 8) {
        return "";
    }
    size_t pos = 0;
    if (zhuyin_bias && rng_chance(rng, 7, 10)) {
        size_t n_syms = 1 + rng_bound(rng, 18);
        for (size_t i = 0; i < n_syms; i++) {
            const char *sym = kZhuyinSyms[rng_bound(rng, (uint32_t)kNumZhuyinSyms)];
            size_t slen = strlen(sym);
            if (pos + slen + 1 >= cap) {
                break;
            }
            memcpy(scratch + pos, sym, slen);
            pos += slen;
        }
        /* Occasionally sprinkle ASCII or invalid UTF-8 tail. */
        if (rng_chance(rng, 1, 8) && pos + 2 < cap) {
            scratch[pos++] = (char)(0x80U + rng_bound(rng, 128));
        } else if (rng_chance(rng, 1, 5) && pos + 4 < cap) {
            scratch[pos++] = ' ';
            scratch[pos++] = (char)('a' + rng_bound(rng, 26));
        }
        scratch[pos] = '\0';
        return scratch;
    }

    size_t len = 1 + rng_bound(rng, (uint32_t)(cap > 128 ? 128 : cap - 1));
    uint32_t mode = rng_bound(rng, 4);
    if (mode == 0) {
        size_t dlen = strlen(kDachenKeys);
        for (size_t i = 0; i < len && pos + 1 < cap; i++) {
            scratch[pos++] = kDachenKeys[rng_bound(rng, (uint32_t)dlen)];
        }
    } else if (mode == 1) {
        /* Printable ASCII */
        for (size_t i = 0; i < len && pos + 1 < cap; i++) {
            scratch[pos++] = (char)(0x20U + rng_bound(rng, 95));
        }
    } else if (mode == 2) {
        /* Random non-NUL bytes (often invalid UTF-8) */
        for (size_t i = 0; i < len && pos + 1 < cap; i++) {
            scratch[pos++] = (char)(1U + rng_bound(rng, 255));
        }
    } else {
        /* Mixed CJK/Zhuyin/ASCII */
        for (size_t i = 0; i < 12; i++) {
            const char *chunk = rng_chance(rng, 1, 2)
                ? kTextSamples[rng_bound(rng, (uint32_t)kNumTextSamples)]
                : kZhuyinSyms[rng_bound(rng, (uint32_t)kNumZhuyinSyms)];
            size_t clen = strlen(chunk);
            if (pos + clen + 1 >= cap) {
                break;
            }
            memcpy(scratch + pos, chunk, clen);
            pos += clen;
        }
    }
    scratch[pos] = '\0';
    return scratch;
}

static double pick_edge_ttl(Rng *rng) {
    switch (rng_bound(rng, 14)) {
        case 0: return 0.0;
        case 1: return -0.0;
        case 2: return -1.0;
        case 3: return -1e300;
        case 4: return (double)NAN;
        case 5: return -(double)NAN;
        case 6: return (double)INFINITY;
        case 7: return -(double)INFINITY;
        case 8: return 1e-9;
        case 9: return 0.5;
        case 10: return 30.0;
        case 11: return 3600.0;
        case 12: return 1e300;
        default: return (double)(rng_bound(rng, 600)) * 0.1;
    }
}

/* ------------------------------------------------------------------------- */
/* Engine Config & Lifecycle Wrappers                                        */
/* ------------------------------------------------------------------------- */

static ZyEngineConfig make_base_config(const FuzzOpts *opts, const char *personal_path,
                                       const char *log_path) {
    g_stats.api_calls[API_DEFAULT_CONFIG]++;
    ZyEngineConfig cfg = zy_engine_default_config();
    CHECK(cfg.api_version == ZY_API_VERSION, "default_config api_version mismatch");
    cfg.data_dir = opts->data_dir;
    cfg.lexicon_mmap = opts->lexicon_path;
    cfg.ngram_mmap = opts->ngram_path;
    cfg.personal_path = personal_path;
    cfg.config_path = NULL;
    cfg.log_path = log_path;
    cfg.load_enabled_packs = false;
    return cfg;
}

static bool has_lm_paths(const FuzzOpts *opts) {
    return opts->gguf_path != NULL && opts->ple_path != NULL && opts->tokenizer_path != NULL;
}

static ZyEngine *create_live_engine(const FuzzOpts *opts, Rng *rng, bool randomize_knobs,
                                    const char *personal_path, const char *log_path) {
    ZyEngineConfig cfg = make_base_config(opts, personal_path, log_path);
    if (randomize_knobs && rng != NULL) {
        static const int32_t kTopKs[] = {-1, 0, 1, 5, 12, 50, 100};
        static const int32_t kExactTops[] = {-1, 0, 1, 9, 20};
        static const int32_t kBudgets[] = {-1, 0, 1, 4, 12};
        static const int32_t kCaches[] = {-1, 0, 1, 16, 64, 128};
        cfg.top_k = kTopKs[rng_bound(rng, (uint32_t)(sizeof(kTopKs) / sizeof(kTopKs[0])))];
        cfg.exact_top = kExactTops[rng_bound(rng, (uint32_t)(sizeof(kExactTops) / sizeof(kExactTops[0])))];
        cfg.prefix_budget = kBudgets[rng_bound(rng, (uint32_t)(sizeof(kBudgets) / sizeof(kBudgets[0])))];
        cfg.max_prefix_cache = kCaches[rng_bound(rng, (uint32_t)(sizeof(kCaches) / sizeof(kCaches[0])))];
        cfg.enable_swaps = rng_chance(rng, 4, 5);
        cfg.enable_fuzzy = rng_chance(rng, 4, 5);
        cfg.enable_ngram_fusion = rng_chance(rng, 4, 5);
        cfg.load_enabled_packs = false;
        if (rng_chance(rng, 1, 4)) {
            cfg.overrides_json = "{}";
        }
    }

    ZyEngine *eng = NULL;
    g_stats.api_calls[API_CREATE]++;
    ZyStatus st = zy_engine_create(&cfg, &eng);
    record_status(st);
    verify_last_error(eng);
    if (st != ZY_OK || eng == NULL) {
        fprintf(stderr, "[fuzz_c_api] zy_engine_create failed (status=%d, err=%s)\n",
                (int)st, zy_engine_last_error(NULL));
        if (eng != NULL) {
            g_stats.api_calls[API_DESTROY]++;
            zy_engine_destroy(eng);
        }
        return NULL;
    }

    if (has_lm_paths(opts)) {
        g_stats.api_calls[API_ATTACH_LM]++;
        ZyStatus lm_st = zy_engine_attach_lm(
            eng, opts->gguf_path, opts->ple_path, opts->tokenizer_path,
            opts->backend_mode, 2, 64);
        record_status(lm_st);
        verify_last_error(eng);
    }

    g_stats.api_calls[API_HAS_LM]++;
    (void)zy_engine_has_lm(eng);
    g_stats.api_calls[API_IS_DEGRADED]++;
    (void)zy_engine_is_degraded(eng);
    return eng;
}

static void inspect_rank_result(ZyStatus st, const ZyRankResult *res, char **saved_cand) {
    if (st != ZY_OK && st != ZY_ERR_DEGRADED) {
        return;
    }
    CHECK(res != NULL, "zy_engine_rank returned OK/DEGRADED with NULL out_result");
    if (!res) {
        return;
    }
    CHECK(res->count == 0 || res->candidates != NULL,
          "ZyRankResult has count > 0 with NULL candidates");
    CHECK(res->scored >= 0, "ZyRankResult.scored must be >= 0");
    CHECK(!isnan(res->total_ms) && res->total_ms >= 0.0, "ZyRankResult.total_ms invalid");
    CHECK(!isnan(res->lm_ms) && res->lm_ms >= 0.0, "ZyRankResult.lm_ms invalid");

    for (size_t i = 0; i < res->count; i++) {
        CHECK(res->candidates[i] != NULL, "ZyRankResult candidate entry is NULL");
        touch_cstr(res->candidates[i]);
        g_stats.candidates_inspected++;
    }

    /* Deep-copy candidate[0] into caller-owned heap buffer if requested. */
    if (saved_cand != NULL && res->count > 0 && res->candidates[0] != NULL) {
        free(*saved_cand);
        *saved_cand = xstrdup_n(res->candidates[0], 256);
    }
}

/* ------------------------------------------------------------------------- */
/* Phase 1: Deterministic Edge-Case Suite (all 29 C-ABI functions)           */
/* ------------------------------------------------------------------------- */

static void run_deterministic_null_and_bad_args(const FuzzOpts *opts, const HugeBuffers *huge) {
    /* 1. Version & default config */
    g_stats.api_calls[API_API_VERSION]++;
    uint32_t ver = zy_api_version();
    CHECK(ver == ZY_API_VERSION, "zy_api_version() != ZY_API_VERSION");

    verify_last_error(NULL);

    /* 2. zy_engine_create bad arguments */
    {
        ZyEngine *e = NULL;
        g_stats.api_calls[API_CREATE]++;
        ZyStatus st = zy_engine_create(NULL, NULL);
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "create(NULL, NULL) should return ZY_ERR_INVALID_ARG");

        g_stats.api_calls[API_CREATE]++;
        st = zy_engine_create(NULL, &e);
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG && e == NULL, "create(NULL, &e) should fail");

        ZyEngineConfig cfg = make_base_config(opts, NULL, NULL);
        g_stats.api_calls[API_CREATE]++;
        st = zy_engine_create(&cfg, NULL);
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "create(&cfg, NULL) should return ZY_ERR_INVALID_ARG");

        /* Bad api_version values */
        const uint32_t bad_versions[] = {0U, 2U, 999U, UINT32_MAX};
        for (size_t i = 0; i < sizeof(bad_versions) / sizeof(bad_versions[0]); i++) {
            ZyEngineConfig bad_cfg = make_base_config(opts, NULL, NULL);
            bad_cfg.api_version = bad_versions[i];
            e = NULL;
            g_stats.api_calls[API_CREATE]++;
            st = zy_engine_create(&bad_cfg, &e);
            record_status(st);
            verify_last_error(NULL);
            CHECK(st == ZY_ERR_INVALID_ARG, "bad api_version should return ZY_ERR_INVALID_ARG");
            if (e != NULL) {
                g_stats.api_calls[API_DESTROY]++;
                zy_engine_destroy(e);
            }
        }

        /* Bad overrides_json & invalid UTF-8 paths */
        const char *const bad_overrides[] = {
            "", "{", "[]", "null", "123", "\"str\"", "\xff\xfe", huge->deep_json, huge->invalid_utf8
        };
        for (size_t i = 0; i < sizeof(bad_overrides) / sizeof(bad_overrides[0]); i++) {
            ZyEngineConfig bad_cfg = make_base_config(opts, NULL, NULL);
            bad_cfg.overrides_json = bad_overrides[i];
            e = NULL;
            g_stats.api_calls[API_CREATE]++;
            st = zy_engine_create(&bad_cfg, &e);
            record_status(st);
            verify_last_error(e);
            if (e != NULL) {
                g_stats.api_calls[API_DESTROY]++;
                zy_engine_destroy(e);
            }
        }

        /* Invalid UTF-8 & nonexistent paths in config */
        {
            ZyEngineConfig bad_cfg = make_base_config(opts, "\xff\xfe/bad", "\x80/bad.log");
            bad_cfg.data_dir = "\xff\xfe/no_such_dir";
            bad_cfg.lexicon_mmap = "\xff/no_such.zylx";
            bad_cfg.ngram_mmap = "\xfe/no_such.zyng";
            bad_cfg.config_path = "\x80/no_such.json";
            bad_cfg.builtin_packs_dir = "\xff/packs";
            bad_cfg.user_packs_dir = "\xfe/upacks";
            bad_cfg.messages_path = "\x80/messages.jsonl";
            bad_cfg.v03_dir = "\xff/v03";
            e = NULL;
            g_stats.api_calls[API_CREATE]++;
            st = zy_engine_create(&bad_cfg, &e);
            record_status(st);
            verify_last_error(e);
            if (e != NULL) {
                g_stats.api_calls[API_DESTROY]++;
                zy_engine_destroy(e);
            }
        }
    }

    /* 3. NULL engine handle passed to every engine function */
    g_stats.api_calls[API_DESTROY]++;
    zy_engine_destroy(NULL);

    g_stats.api_calls[API_LM_DESTROY]++;
    zy_lm_destroy(NULL);

    g_stats.api_calls[API_NGRAM_DESTROY]++;
    zy_ngram_destroy(NULL);

    g_stats.api_calls[API_HAS_LM]++;
    CHECK(!zy_engine_has_lm(NULL), "zy_engine_has_lm(NULL) must be false");

    g_stats.api_calls[API_IS_DEGRADED]++;
    (void)zy_engine_is_degraded(NULL);

    {
        ZyStatus st;
        const ZyRankResult *res = NULL;
        const char *str_out = NULL;

        g_stats.api_calls[API_SET_LM]++;
        st = zy_engine_set_lm(NULL, NULL);
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "set_lm(NULL, NULL) should be INVALID_ARG");

        g_stats.api_calls[API_SET_NGRAM]++;
        st = zy_engine_set_ngram(NULL, NULL);
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "set_ngram(NULL, NULL) should be INVALID_ARG");

        g_stats.api_calls[API_ATTACH_LM]++;
        st = zy_engine_attach_lm(NULL, NULL, NULL, NULL, 0, 1, 64);
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "attach_lm(NULL, ...) should be INVALID_ARG");

        g_stats.api_calls[API_ATTACH_NGRAM]++;
        st = zy_engine_attach_ngram(NULL, NULL);
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "attach_ngram(NULL, NULL) should be INVALID_ARG");

        g_stats.api_calls[API_RANK]++;
        st = zy_engine_rank(NULL, "ㄋㄏ", NULL, &res);
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "rank(NULL, ...) should be INVALID_ARG");

        g_stats.api_calls[API_SET_CONTEXT]++;
        st = zy_engine_set_context(NULL, "前文", NULL, -1, -1);
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "set_context(NULL, ...) should be INVALID_ARG");

        g_stats.api_calls[API_OBSERVE_CONTEXT]++;
        st = zy_engine_observe_context(NULL, "前文", -1);
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "observe_context(NULL, ...) should be INVALID_ARG");

        g_stats.api_calls[API_COMMIT]++;
        st = zy_engine_commit(NULL, "你好", "ㄋㄏ");
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "commit(NULL, ...) should be INVALID_ARG");

        g_stats.api_calls[API_COMMIT_ENGLISH]++;
        st = zy_engine_commit_english(NULL, "hello");
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "commit_english(NULL, ...) should be INVALID_ARG");

        g_stats.api_calls[API_COMMIT_TEXT]++;
        st = zy_engine_commit_text(NULL, "你好");
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "commit_text(NULL, ...) should be INVALID_ARG");

        g_stats.api_calls[API_UNDO]++;
        st = zy_engine_undo(NULL, &str_out);
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "undo(NULL, ...) should be INVALID_ARG");

        g_stats.api_calls[API_BOOST_TEXT]++;
        st = zy_engine_boost_text(NULL, "你好", 10.0);
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "boost_text(NULL, ...) should be INVALID_ARG");

        g_stats.api_calls[API_SET_SCREEN_TEXT]++;
        st = zy_engine_set_screen_text(NULL, "畫面");
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "set_screen_text(NULL, ...) should be INVALID_ARG");

        g_stats.api_calls[API_SAVE]++;
        st = zy_engine_save(NULL);
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "save(NULL) should be INVALID_ARG");

        g_stats.api_calls[API_TRIM]++;
        st = zy_engine_trim(NULL, ZY_TRIM_LIGHT);
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "trim(NULL, ...) should be INVALID_ARG");

        g_stats.api_calls[API_PRECOMPUTE]++;
        st = zy_engine_precompute(NULL, ZY_PRECOMPUTE_AFTER_CONTEXT, NULL);
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "precompute(NULL, ...) should be INVALID_ARG");

        g_stats.api_calls[API_REQUEST_JSON]++;
        st = zy_engine_request_json(NULL, "{\"op\":\"ping\"}", &str_out);
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "request_json(NULL, ...) should be INVALID_ARG");

        g_stats.api_calls[API_STATE_JSON]++;
        st = zy_engine_state_json(NULL, &str_out);
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "state_json(NULL, ...) should be INVALID_ARG");
    }

    /* 4. Standalone zy_lm_create and zy_ngram_open edge cases */
    {
        ZyLm *lm = NULL;
        ZyStatus st;
        g_stats.api_calls[API_LM_CREATE]++;
        st = zy_lm_create(NULL, NULL, NULL, ZY_BACKEND_CPU, 2, 64, NULL);
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "lm_create with NULL out_lm should be INVALID_ARG");

        for (size_t i = 0; i < kNumEdgeEnums; i++) {
            lm = NULL;
            g_stats.api_calls[API_LM_CREATE]++;
            st = zy_lm_create("/nonexistent/model.gguf", "/nonexistent/ple.zyple",
                              "/nonexistent/tok.json", kEdgeEnums[i],
                              kEdgeEnums[i], kEdgeEnums[i], &lm);
            record_status(st);
            verify_last_error(NULL);
            if (lm != NULL) {
                g_stats.api_calls[API_LM_DESTROY]++;
                zy_lm_destroy(lm);
            }
        }

        /* Invalid UTF-8 and huge paths to zy_lm_create */
        lm = NULL;
        g_stats.api_calls[API_LM_CREATE]++;
        st = zy_lm_create("\xff\xfe", "\x80", huge->ascii, ZY_BACKEND_CPU, 1, 16, &lm);
        record_status(st);
        if (lm != NULL) {
            g_stats.api_calls[API_LM_DESTROY]++;
            zy_lm_destroy(lm);
        }

        /* Standalone zy_ngram_open edge cases */
        ZyNgram *ng = NULL;
        g_stats.api_calls[API_NGRAM_OPEN]++;
        st = zy_ngram_open(NULL, NULL);
        record_status(st);
        CHECK(st == ZY_ERR_INVALID_ARG, "ngram_open(NULL, NULL) should be INVALID_ARG");

        const char *const bad_ng_paths[] = {
            NULL, "", "/nonexistent/char3.zyng", "\xff\xfe", huge->ascii, kEmbNulLeading
        };
        for (size_t i = 0; i < sizeof(bad_ng_paths) / sizeof(bad_ng_paths[0]); i++) {
            ng = NULL;
            g_stats.api_calls[API_NGRAM_OPEN]++;
            st = zy_ngram_open(bad_ng_paths[i], &ng);
            record_status(st);
            verify_last_error(NULL);
            if (ng != NULL) {
                g_stats.api_calls[API_NGRAM_DESTROY]++;
                zy_ngram_destroy(ng);
            }
        }

        /* If a real ngram path was provided, exercise open -> destroy AND open -> set_ngram(NULL, ng). */
        if (opts->ngram_path != NULL) {
            ng = NULL;
            g_stats.api_calls[API_NGRAM_OPEN]++;
            st = zy_ngram_open(opts->ngram_path, &ng);
            record_status(st);
            if (st == ZY_OK && ng != NULL) {
                g_stats.api_calls[API_NGRAM_DESTROY]++;
                zy_ngram_destroy(ng);
            }

            /* Verify set_ngram takes ownership even when eng == NULL. */
            ng = NULL;
            g_stats.api_calls[API_NGRAM_OPEN]++;
            st = zy_ngram_open(opts->ngram_path, &ng);
            record_status(st);
            if (st == ZY_OK && ng != NULL) {
                g_stats.api_calls[API_SET_NGRAM]++;
                st = zy_engine_set_ngram(NULL, ng);
                record_status(st);
                CHECK(st == ZY_ERR_INVALID_ARG, "set_ngram(NULL, valid_ng) should be INVALID_ARG");
                /* Ownership transferred even on error: do NOT destroy ng! */
            }
        }

        /* If real LM paths were provided, exercise zy_lm_create -> zy_lm_destroy. */
        if (has_lm_paths(opts)) {
            lm = NULL;
            g_stats.api_calls[API_LM_CREATE]++;
            st = zy_lm_create(opts->gguf_path, opts->ple_path, opts->tokenizer_path,
                              opts->backend_mode, 2, 64, &lm);
            record_status(st);
            if (st == ZY_OK && lm != NULL) {
                g_stats.api_calls[API_LM_DESTROY]++;
                zy_lm_destroy(lm);
            }
        }
    }
}

static void run_deterministic_live_engine(ZyEngine *eng, const FuzzOpts *opts,
                                        const HugeBuffers *huge) {
    ZyStatus st;
    const ZyRankResult *res = NULL;
    const char *out_str = NULL;

    /* NULL argument checks on a valid engine */
    g_stats.api_calls[API_RANK]++;
    st = zy_engine_rank(eng, NULL, NULL, &res);
    record_status(st);
    g_stats.api_calls[API_RANK]++;
    st = zy_engine_rank(eng, "ㄋㄏ", NULL, NULL);
    record_status(st);
    CHECK(st == ZY_ERR_INVALID_ARG, "rank(..., NULL out_result) should be INVALID_ARG");

    g_stats.api_calls[API_SET_CONTEXT]++;
    record_status(zy_engine_set_context(eng, NULL, NULL, -1, -1));
    g_stats.api_calls[API_OBSERVE_CONTEXT]++;
    record_status(zy_engine_observe_context(eng, NULL, -1));
    g_stats.api_calls[API_COMMIT]++;
    record_status(zy_engine_commit(eng, NULL, NULL));
    g_stats.api_calls[API_COMMIT_ENGLISH]++;
    record_status(zy_engine_commit_english(eng, NULL));
    g_stats.api_calls[API_COMMIT_TEXT]++;
    record_status(zy_engine_commit_text(eng, NULL));
    g_stats.api_calls[API_UNDO]++;
    record_status(zy_engine_undo(eng, NULL));
    g_stats.api_calls[API_BOOST_TEXT]++;
    record_status(zy_engine_boost_text(eng, NULL, 10.0));
    g_stats.api_calls[API_SET_SCREEN_TEXT]++;
    record_status(zy_engine_set_screen_text(eng, NULL));
    g_stats.api_calls[API_REQUEST_JSON]++;
    record_status(zy_engine_request_json(eng, NULL, &out_str));
    g_stats.api_calls[API_REQUEST_JSON]++;
    record_status(zy_engine_request_json(eng, "{\"op\":\"ping\"}", NULL));
    g_stats.api_calls[API_STATE_JSON]++;
    st = zy_engine_state_json(eng, NULL);
    record_status(st);
    CHECK(st == ZY_ERR_INVALID_ARG, "state_json(eng, NULL) should be INVALID_ARG");

    /* Invalid enum values for backend_mode, trim_level, precompute_kind */
    for (size_t i = 0; i < kNumEdgeEnums; i++) {
        int32_t v = kEdgeEnums[i];
        g_stats.api_calls[API_ATTACH_LM]++;
        record_status(zy_engine_attach_lm(eng, "/nonexistent/m.gguf", "/nonexistent/p.zyple",
                                          "/nonexistent/t.json", v, v, v));
        g_stats.api_calls[API_TRIM]++;
        record_status(zy_engine_trim(eng, v));
        g_stats.api_calls[API_PRECOMPUTE]++;
        record_status(zy_engine_precompute(eng, v, NULL));
        g_stats.api_calls[API_PRECOMPUTE]++;
        record_status(zy_engine_precompute(eng, v, "你好\n世界\n知音"));
    }

    /* set_lm(eng, NULL) and set_ngram(eng, NULL) */
    g_stats.api_calls[API_SET_LM]++;
    record_status(zy_engine_set_lm(eng, NULL));
    g_stats.api_calls[API_SET_NGRAM]++;
    record_status(zy_engine_set_ngram(eng, NULL));

    /* attach_ngram bad paths + real path if supplied */
    g_stats.api_calls[API_ATTACH_NGRAM]++;
    record_status(zy_engine_attach_ngram(eng, NULL));
    g_stats.api_calls[API_ATTACH_NGRAM]++;
    record_status(zy_engine_attach_ngram(eng, "\xff\xfe/bad.zyng"));
    if (opts->ngram_path != NULL) {
        ZyNgram *ng = NULL;
        g_stats.api_calls[API_NGRAM_OPEN]++;
        st = zy_ngram_open(opts->ngram_path, &ng);
        record_status(st);
        if (st == ZY_OK && ng != NULL) {
            g_stats.api_calls[API_SET_NGRAM]++;
            record_status(zy_engine_set_ngram(eng, ng));
        }
        g_stats.api_calls[API_ATTACH_NGRAM]++;
        record_status(zy_engine_attach_ngram(eng, opts->ngram_path));
    }

    /* Re-attach LM via zy_lm_create + zy_engine_set_lm if supplied */
    if (has_lm_paths(opts)) {
        ZyLm *lm = NULL;
        g_stats.api_calls[API_LM_CREATE]++;
        st = zy_lm_create(opts->gguf_path, opts->ple_path, opts->tokenizer_path,
                          opts->backend_mode, 2, 64, &lm);
        record_status(st);
        if (st == ZY_OK && lm != NULL) {
            g_stats.api_calls[API_SET_LM]++;
            record_status(zy_engine_set_lm(eng, lm));
        }
    }

    /* Invalid UTF-8 sequences across all string-taking APIs */
    for (size_t i = 0; i < kNumInvalidUtf8; i++) {
        const char *bad = kInvalidUtf8Samples[i];
        res = NULL;
        g_stats.api_calls[API_RANK]++;
        st = zy_engine_rank(eng, bad, bad, &res);
        record_status(st);
        inspect_rank_result(st, res, NULL);

        g_stats.api_calls[API_SET_CONTEXT]++;
        record_status(zy_engine_set_context(eng, bad, bad, -1, -1));
        g_stats.api_calls[API_OBSERVE_CONTEXT]++;
        record_status(zy_engine_observe_context(eng, bad, -1));
        g_stats.api_calls[API_COMMIT]++;
        record_status(zy_engine_commit(eng, bad, bad));
        g_stats.api_calls[API_COMMIT_ENGLISH]++;
        record_status(zy_engine_commit_english(eng, bad));
        g_stats.api_calls[API_COMMIT_TEXT]++;
        record_status(zy_engine_commit_text(eng, bad));
        g_stats.api_calls[API_BOOST_TEXT]++;
        record_status(zy_engine_boost_text(eng, bad, 10.0));
        g_stats.api_calls[API_SET_SCREEN_TEXT]++;
        record_status(zy_engine_set_screen_text(eng, bad));
        g_stats.api_calls[API_PRECOMPUTE]++;
        record_status(zy_engine_precompute(eng, ZY_PRECOMPUTE_FOR_CANDIDATES, bad));

        out_str = NULL;
        g_stats.api_calls[API_REQUEST_JSON]++;
        st = zy_engine_request_json(eng, bad, &out_str);
        record_status(st);
        touch_cstr(out_str);
    }

    /* Embedded NUL buffers */
    for (size_t i = 0; i < kNumEmbeddedNul; i++) {
        const char *emb = kEmbeddedNulSamples[i];
        res = NULL;
        g_stats.api_calls[API_RANK]++;
        st = zy_engine_rank(eng, emb, emb, &res);
        record_status(st);
        inspect_rank_result(st, res, NULL);

        g_stats.api_calls[API_SET_CONTEXT]++;
        record_status(zy_engine_set_context(eng, emb, emb, 0, 0));
        g_stats.api_calls[API_OBSERVE_CONTEXT]++;
        record_status(zy_engine_observe_context(eng, emb, 1));
        g_stats.api_calls[API_COMMIT]++;
        record_status(zy_engine_commit(eng, emb, emb));
        g_stats.api_calls[API_COMMIT_ENGLISH]++;
        record_status(zy_engine_commit_english(eng, emb));
        g_stats.api_calls[API_COMMIT_TEXT]++;
        record_status(zy_engine_commit_text(eng, emb));
        g_stats.api_calls[API_BOOST_TEXT]++;
        record_status(zy_engine_boost_text(eng, emb, 5.0));
        g_stats.api_calls[API_SET_SCREEN_TEXT]++;
        record_status(zy_engine_set_screen_text(eng, emb));
        g_stats.api_calls[API_PRECOMPUTE]++;
        record_status(zy_engine_precompute(eng, ZY_PRECOMPUTE_FOR_SYMBOL, emb));

        out_str = NULL;
        g_stats.api_calls[API_REQUEST_JSON]++;
        st = zy_engine_request_json(eng, emb, &out_str);
        record_status(st);
        touch_cstr(out_str);
    }

    /* 64 KiB huge strings across APIs */
    const char *const huge_list[] = {
        huge->ascii, huge->zhuyin, huge->cjk, huge->invalid_utf8, huge->deep_json, huge->emb_nul
    };
    for (size_t i = 0; i < sizeof(huge_list) / sizeof(huge_list[0]); i++) {
        const char *big = huge_list[i];
        res = NULL;
        g_stats.api_calls[API_RANK]++;
        st = zy_engine_rank(eng, big, NULL, &res);
        record_status(st);
        inspect_rank_result(st, res, NULL);

        g_stats.api_calls[API_SET_CONTEXT]++;
        record_status(zy_engine_set_context(eng, big, big, 5, 1));
        g_stats.api_calls[API_OBSERVE_CONTEXT]++;
        record_status(zy_engine_observe_context(eng, big, 0));
        g_stats.api_calls[API_COMMIT]++;
        record_status(zy_engine_commit(eng, big, NULL));
        g_stats.api_calls[API_COMMIT_ENGLISH]++;
        record_status(zy_engine_commit_english(eng, big));
        g_stats.api_calls[API_COMMIT_TEXT]++;
        record_status(zy_engine_commit_text(eng, big));
        g_stats.api_calls[API_BOOST_TEXT]++;
        record_status(zy_engine_boost_text(eng, big, 1.0));
        g_stats.api_calls[API_SET_SCREEN_TEXT]++;
        record_status(zy_engine_set_screen_text(eng, big));
        g_stats.api_calls[API_PRECOMPUTE]++;
        record_status(zy_engine_precompute(eng, ZY_PRECOMPUTE_FOR_CANDIDATES, big));

        out_str = NULL;
        g_stats.api_calls[API_REQUEST_JSON]++;
        st = zy_engine_request_json(eng, big, &out_str);
        record_status(st);
        touch_cstr(out_str);
    }

    /* Special floating-point TTLs on boost_text */
    const double edge_ttls[] = {
        0.0, -0.0, -1.0, -1e300, (double)NAN, -(double)NAN,
        (double)INFINITY, -(double)INFINITY, 1e-9, 1.0, 30.0, 1e300
    };
    for (size_t i = 0; i < sizeof(edge_ttls) / sizeof(edge_ttls[0]); i++) {
        g_stats.api_calls[API_BOOST_TEXT]++;
        record_status(zy_engine_boost_text(eng, "知音測試詞彙", edge_ttls[i]));
    }

    /* Malformed JSON & all valid protocol ops */
    for (size_t i = 0; i < kNumMalformedJson; i++) {
        out_str = NULL;
        g_stats.api_calls[API_REQUEST_JSON]++;
        st = zy_engine_request_json(eng, kMalformedJsonSamples[i], &out_str);
        record_status(st);
        touch_cstr(out_str);
    }
    for (size_t i = 0; i < kNumValidProtocolJson; i++) {
        out_str = NULL;
        g_stats.api_calls[API_REQUEST_JSON]++;
        st = zy_engine_request_json(eng, kValidProtocolJson[i], &out_str);
        record_status(st);
        if (st == ZY_OK) {
            CHECK(out_str != NULL, "request_json returned ZY_OK with NULL out_json");
        }
        touch_cstr(out_str);
    }

    /* Valid rank -> copy candidate -> commit -> undo -> state_json -> save */
    char *copied_cand = NULL;
    for (size_t i = 0; i < kNumValidZhuyin; i++) {
        res = NULL;
        g_stats.api_calls[API_RANK]++;
        st = zy_engine_rank(eng, kValidZhuyinSamples[i], NULL, &res);
        record_status(st);
        inspect_rank_result(st, res, &copied_cand);
        if (copied_cand != NULL) {
            /* Safe: copied_cand is caller-owned, NOT engine-owned! */
            g_stats.api_calls[API_COMMIT]++;
            record_status(zy_engine_commit(eng, copied_cand, kValidZhuyinSamples[i]));
        }
    }
    free(copied_cand);

    for (int i = 0; i < 4; i++) {
        out_str = NULL;
        g_stats.api_calls[API_UNDO]++;
        st = zy_engine_undo(eng, &out_str);
        record_status(st);
        touch_cstr(out_str);
    }

    out_str = NULL;
    g_stats.api_calls[API_STATE_JSON]++;
    st = zy_engine_state_json(eng, &out_str);
    record_status(st);
    if (st == ZY_OK) {
        CHECK(out_str != NULL, "state_json returned ZY_OK with NULL out_json");
    }
    touch_cstr(out_str);

    g_stats.api_calls[API_SAVE]++;
    record_status(zy_engine_save(eng));
    verify_last_error(eng);
}

static void run_deterministic_lifecycle_cycles(const FuzzOpts *opts, Rng *rng) {
    /* Create an isolated temp directory for personal_path/log_path disk I/O tests. */
    char tmp_dir[128];
    bool created_dir = false;
    for (unsigned attempt = 0; attempt < 16; attempt++) {
        snprintf(tmp_dir, sizeof(tmp_dir), "/tmp/zhiyin_fuzz_%lu_%u",
                 (unsigned long)getpid(), attempt);
        if (mkdir(tmp_dir, 0700) == 0) {
            created_dir = true;
            break;
        }
    }
    char personal_buf[256];
    char log_buf[256];
    const char *personal_path = NULL;
    const char *log_path = NULL;
    if (created_dir) {
        snprintf(personal_buf, sizeof(personal_buf), "%s/model.json", tmp_dir);
        snprintf(log_buf, sizeof(log_buf), "%s/ime_log.jsonl", tmp_dir);
        personal_path = personal_buf;
        log_path = log_buf;
    }

    for (int cycle = 0; cycle < 5; cycle++) {
        bool use_disk = (cycle % 2 == 0) && (personal_path != NULL);
        ZyEngine *eng = create_live_engine(
            opts, rng, cycle > 0,
            use_disk ? personal_path : NULL,
            use_disk ? log_path : NULL);
        if (!eng) {
            record_failure("failed to create engine in deterministic lifecycle cycle", __LINE__);
            break;
        }
        g_stats.recreate_cycles++;

        const ZyRankResult *res = NULL;
        g_stats.api_calls[API_RANK]++;
        ZyStatus st = zy_engine_rank(eng, "ㄋㄧˇㄏㄠˇ", "su3cl3", &res);
        record_status(st);
        char *cand = NULL;
        inspect_rank_result(st, res, &cand);

        g_stats.api_calls[API_COMMIT]++;
        record_status(zy_engine_commit(eng, cand ? cand : "你好", "ㄋㄧˇㄏㄠˇ"));
        free(cand);

        g_stats.api_calls[API_SAVE]++;
        record_status(zy_engine_save(eng));

        g_stats.api_calls[API_TRIM]++;
        record_status(zy_engine_trim(eng, cycle % 3));

        g_stats.api_calls[API_DESTROY]++;
        zy_engine_destroy(eng);
    }

    if (created_dir) {
        unlink(personal_buf);
        unlink(log_buf);
        rmdir(tmp_dir);
    }
}

/* ------------------------------------------------------------------------- */
/* Phase 2: Randomized Stress / Fuzz Loop                                    */
/* ------------------------------------------------------------------------- */

static void run_random_fuzz_loop(const FuzzOpts *opts, Rng *rng, const HugeBuffers *huge) {
    if (opts->seconds == 0) {
        return;
    }

    ZyEngine *eng = create_live_engine(opts, rng, false, NULL, NULL);
    if (!eng) {
        record_failure("failed to create engine for randomized fuzz loop", __LINE__);
        return;
    }

    char scratch1[512];
    char scratch2[512];
    char *last_cand = NULL;

    double start = now_monotonic_sec();
    double deadline = start + (double)opts->seconds;
    double next_report = start + 10.0;

    while (now_monotonic_sec() < deadline) {
        g_stats.fuzz_iters++;
        uint32_t op = rng_bound(rng, 1000);

        if (op < 260) {
            /* zy_engine_rank */
            const char *syms = pick_edge_str(rng, huge, scratch1, sizeof(scratch1), true);
            const char *keys = rng_chance(rng, 1, 2)
                ? NULL
                : pick_edge_str(rng, huge, scratch2, sizeof(scratch2), false);
            const ZyRankResult *res = NULL;
            g_stats.api_calls[API_RANK]++;
            ZyStatus st = zy_engine_rank(eng, syms, keys, &res);
            record_status(st);
            inspect_rank_result(st, res, &last_cand);
        } else if (op < 350) {
            /* zy_engine_set_context */
            const char *before = pick_edge_str(rng, huge, scratch1, sizeof(scratch1), false);
            const char *after = rng_chance(rng, 1, 2)
                ? NULL
                : pick_edge_str(rng, huge, scratch2, sizeof(scratch2), false);
            int32_t deleted = rng_chance(rng, 1, 4)
                ? kEdgeEnums[rng_bound(rng, (uint32_t)kNumEdgeEnums)]
                : (int32_t)rng_bound(rng, 6) - 1;
            int32_t cut = rng_chance(rng, 1, 4)
                ? kEdgeEnums[rng_bound(rng, (uint32_t)kNumEdgeEnums)]
                : (int32_t)rng_bound(rng, 3) - 1;
            g_stats.api_calls[API_SET_CONTEXT]++;
            record_status(zy_engine_set_context(eng, before, after, deleted, cut));
        } else if (op < 420) {
            /* zy_engine_observe_context */
            const char *before = pick_edge_str(rng, huge, scratch1, sizeof(scratch1), false);
            int32_t cut = rng_chance(rng, 1, 4)
                ? kEdgeEnums[rng_bound(rng, (uint32_t)kNumEdgeEnums)]
                : (int32_t)rng_bound(rng, 3) - 1;
            g_stats.api_calls[API_OBSERVE_CONTEXT]++;
            record_status(zy_engine_observe_context(eng, before, cut));
        } else if (op < 510) {
            /* zy_engine_commit (using deep-copied last_cand or generated string) */
            const char *word = (last_cand != NULL && rng_chance(rng, 1, 2))
                ? last_cand
                : pick_edge_str(rng, huge, scratch1, sizeof(scratch1), false);
            const char *syms = rng_chance(rng, 1, 3)
                ? NULL
                : pick_edge_str(rng, huge, scratch2, sizeof(scratch2), true);
            g_stats.api_calls[API_COMMIT]++;
            record_status(zy_engine_commit(eng, word, syms));
        } else if (op < 570) {
            /* zy_engine_commit_english */
            const char *txt = pick_edge_str(rng, huge, scratch1, sizeof(scratch1), false);
            g_stats.api_calls[API_COMMIT_ENGLISH]++;
            record_status(zy_engine_commit_english(eng, txt));
        } else if (op < 640) {
            /* zy_engine_commit_text */
            const char *txt = pick_edge_str(rng, huge, scratch1, sizeof(scratch1), false);
            g_stats.api_calls[API_COMMIT_TEXT]++;
            record_status(zy_engine_commit_text(eng, txt));
        } else if (op < 700) {
            /* zy_engine_undo */
            const char *undone = NULL;
            g_stats.api_calls[API_UNDO]++;
            ZyStatus st = zy_engine_undo(eng, rng_chance(rng, 1, 20) ? NULL : &undone);
            record_status(st);
            touch_cstr(undone);
        } else if (op < 760) {
            /* zy_engine_boost_text */
            const char *txt = (last_cand != NULL && rng_chance(rng, 1, 4))
                ? last_cand
                : pick_edge_str(rng, huge, scratch1, sizeof(scratch1), false);
            double ttl = pick_edge_ttl(rng);
            g_stats.api_calls[API_BOOST_TEXT]++;
            record_status(zy_engine_boost_text(eng, txt, ttl));
        } else if (op < 810) {
            /* zy_engine_set_screen_text */
            const char *txt = pick_edge_str(rng, huge, scratch1, sizeof(scratch1), false);
            g_stats.api_calls[API_SET_SCREEN_TEXT]++;
            record_status(zy_engine_set_screen_text(eng, txt));
        } else if (op < 855) {
            /* zy_engine_precompute */
            int32_t kind = rng_chance(rng, 1, 4)
                ? kEdgeEnums[rng_bound(rng, (uint32_t)kNumEdgeEnums)]
                : (int32_t)rng_bound(rng, 3);
            const char *payload = rng_chance(rng, 1, 3)
                ? NULL
                : pick_edge_str(rng, huge, scratch1, sizeof(scratch1), kind == ZY_PRECOMPUTE_FOR_SYMBOL);
            g_stats.api_calls[API_PRECOMPUTE]++;
            record_status(zy_engine_precompute(eng, kind, payload));
        } else if (op < 890) {
            /* zy_engine_trim */
            int32_t level = rng_chance(rng, 1, 4)
                ? kEdgeEnums[rng_bound(rng, (uint32_t)kNumEdgeEnums)]
                : (int32_t)rng_bound(rng, 3);
            g_stats.api_calls[API_TRIM]++;
            record_status(zy_engine_trim(eng, level));
        } else if (op < 945) {
            /* zy_engine_request_json */
            const char *req = NULL;
            uint32_t jkind = rng_bound(rng, 3);
            if (jkind == 0) {
                req = kValidProtocolJson[rng_bound(rng, (uint32_t)kNumValidProtocolJson)];
            } else if (jkind == 1) {
                req = kMalformedJsonSamples[rng_bound(rng, (uint32_t)kNumMalformedJson)];
            } else {
                req = pick_edge_str(rng, huge, scratch1, sizeof(scratch1), false);
            }
            const char *resp = NULL;
            g_stats.api_calls[API_REQUEST_JSON]++;
            ZyStatus st = zy_engine_request_json(eng, req, &resp);
            record_status(st);
            if (st == ZY_OK) {
                CHECK(resp != NULL, "request_json returned ZY_OK with NULL out_json");
            }
            touch_cstr(resp);
        } else if (op < 975) {
            /* zy_engine_state_json */
            const char *state = NULL;
            g_stats.api_calls[API_STATE_JSON]++;
            ZyStatus st = zy_engine_state_json(eng, &state);
            record_status(st);
            if (st == ZY_OK) {
                CHECK(state != NULL, "state_json returned ZY_OK with NULL out_json");
            }
            touch_cstr(state);
        } else if (op < 988) {
            /* zy_engine_save + status queries */
            g_stats.api_calls[API_SAVE]++;
            record_status(zy_engine_save(eng));
            g_stats.api_calls[API_HAS_LM]++;
            (void)zy_engine_has_lm(eng);
            g_stats.api_calls[API_IS_DEGRADED]++;
            (void)zy_engine_is_degraded(eng);
            verify_last_error(eng);
        } else if (op < 995) {
            /* N-gram / LM attach or detach */
            if (opts->ngram_path != NULL && rng_chance(rng, 1, 2)) {
                ZyNgram *ng = NULL;
                g_stats.api_calls[API_NGRAM_OPEN]++;
                ZyStatus st = zy_ngram_open(opts->ngram_path, &ng);
                record_status(st);
                if (st == ZY_OK && ng != NULL) {
                    g_stats.api_calls[API_SET_NGRAM]++;
                    record_status(zy_engine_set_ngram(eng, ng));
                }
            } else {
                g_stats.api_calls[API_SET_NGRAM]++;
                record_status(zy_engine_set_ngram(eng, NULL));
            }
        } else {
            /* Full engine destroy + recreate cycle */
            g_stats.api_calls[API_DESTROY]++;
            zy_engine_destroy(eng);
            eng = create_live_engine(opts, rng, true, NULL, NULL);
            if (!eng) {
                record_failure("failed to recreate engine during fuzz loop", __LINE__);
                break;
            }
            g_stats.recreate_cycles++;
        }

        double now = now_monotonic_sec();
        if (now >= next_report) {
            double elapsed = now - start;
            printf("[fuzz_c_api] elapsed=%.1fs iters=%" PRIu64 " (%.0f/s) cycles=%" PRIu64
                   " panics=%" PRIu64 " degraded=%" PRIu64 " failures=%" PRIu64 "\n",
                   elapsed, g_stats.fuzz_iters,
                   elapsed > 0.0 ? (double)g_stats.fuzz_iters / elapsed : 0.0,
                   g_stats.recreate_cycles, g_stats.status_panic,
                   g_stats.status_degraded, g_stats.invariant_failures);
            fflush(stdout);
            next_report = now + 10.0;
        }
    }

    free(last_cand);
    if (eng != NULL) {
        g_stats.api_calls[API_DESTROY]++;
        zy_engine_destroy(eng);
    }
}

/* ------------------------------------------------------------------------- */
/* CLI Parsing & Main                                                        */
/* ------------------------------------------------------------------------- */

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [options]\n"
            "  --seconds N        Randomized fuzz duration in seconds (default: 10; 3600 for M2 soak)\n"
            "  --seed S           64-bit PRNG seed (default: 0x5a686979696e3130)\n"
            "  --data-dir PATH    Read-only data dir (default: data)\n"
            "  --lexicon PATH     Optional ZYLX0001 mmap lexicon file\n"
            "  --ngram PATH       Optional ZYNG0001 mmap char n-gram file\n"
            "  --gguf PATH        Optional GGUF model path (requires --ple and --tokenizer)\n"
            "  --ple PATH         Optional ZYPLE layer-0 table path\n"
            "  --tokenizer PATH   Optional tokenizer.json path\n"
            "  --backend-mode M   LM backend: cpu | metal | auto (default: cpu)\n"
            "  --allow-degraded   Do not treat ZY_ERR_DEGRADED as a test failure\n"
            "  -h, --help         Show this help\n",
            prog);
}

static bool parse_u64(const char *s, uint64_t *out) {
    if (!s || *s == '\0') {
        return false;
    }
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 0);
    if (errno != 0 || end == s || *end != '\0') {
        return false;
    }
    *out = (uint64_t)v;
    return true;
}

int main(int argc, char **argv) {
    FuzzOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.seconds = 10;
    opts.seed = 0x5a686979696e3130ULL;
    opts.data_dir = "data";
    opts.backend_mode = ZY_BACKEND_CPU;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--seconds") == 0 && i + 1 < argc) {
            if (!parse_u64(argv[++i], &opts.seconds)) {
                fprintf(stderr, "invalid --seconds value\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            if (!parse_u64(argv[++i], &opts.seed)) {
                fprintf(stderr, "invalid --seed value\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            opts.data_dir = (*v != '\0') ? v : NULL;
        } else if (strcmp(argv[i], "--lexicon") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            opts.lexicon_path = (*v != '\0') ? v : NULL;
        } else if (strcmp(argv[i], "--ngram") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            opts.ngram_path = (*v != '\0') ? v : NULL;
        } else if (strcmp(argv[i], "--gguf") == 0 && i + 1 < argc) {
            opts.gguf_path = argv[++i];
        } else if (strcmp(argv[i], "--ple") == 0 && i + 1 < argc) {
            opts.ple_path = argv[++i];
        } else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) {
            opts.tokenizer_path = argv[++i];
        } else if (strcmp(argv[i], "--backend-mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "cpu") == 0) {
                opts.backend_mode = ZY_BACKEND_CPU;
            } else if (strcmp(m, "metal") == 0) {
                opts.backend_mode = ZY_BACKEND_METAL;
            } else if (strcmp(m, "auto") == 0) {
                opts.backend_mode = ZY_BACKEND_AUTO;
            } else {
                fprintf(stderr, "invalid --backend-mode '%s'\n", m);
                return 2;
            }
        } else if (strcmp(argv[i], "--allow-degraded") == 0) {
            opts.allow_degraded = true;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "unknown or incomplete option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    printf("[fuzz_c_api] starting: seconds=%" PRIu64 " seed=0x%016" PRIx64
           " data_dir=%s lexicon=%s ngram=%s lm=%s\n",
           opts.seconds, opts.seed,
           opts.data_dir ? opts.data_dir : "(null)",
           opts.lexicon_path ? opts.lexicon_path : "(null)",
           opts.ngram_path ? opts.ngram_path : "(null)",
           has_lm_paths(&opts) ? opts.gguf_path : "(none)");
    fflush(stdout);

    double t0 = now_monotonic_sec();
    Rng rng;
    rng_seed(&rng, opts.seed);
    HugeBuffers huge = make_huge_buffers();

    /* Phase 1a: NULL / bad args / invalid version / standalone LM & n-gram */
    run_deterministic_null_and_bad_args(&opts, &huge);

    /* Phase 1b: Deterministic edge cases on a live engine */
    ZyEngine *det_eng = create_live_engine(&opts, &rng, false, NULL, NULL);
    if (det_eng != NULL) {
        run_deterministic_live_engine(det_eng, &opts, &huge);
        g_stats.api_calls[API_DESTROY]++;
        zy_engine_destroy(det_eng);
    } else {
        record_failure("failed to create engine for deterministic live suite", __LINE__);
    }

    /* Phase 1c: Repeated create/destroy cycles (in-memory & isolated temp disk) */
    run_deterministic_lifecycle_cycles(&opts, &rng);

    /* Phase 2: Seeded randomized stress loop */
    run_random_fuzz_loop(&opts, &rng, &huge);

    free_huge_buffers(&huge);
    double total_sec = now_monotonic_sec() - t0;

    /* Verify all 29 C-ABI functions were invoked at least once. */
    int missing_apis = 0;
    for (int i = 0; i < API_COUNT; i++) {
        if (g_stats.api_calls[i] == 0) {
            fprintf(stderr, "[fuzz_c_api] WARNING: API function %s was never called!\n",
                    kApiNames[i]);
            missing_apis++;
        }
    }
    CHECK(missing_apis == 0, "not all 29 C-ABI functions were exercised");

    printf("[fuzz_c_api] done in %.2fs | fuzz_iters=%" PRIu64 " | recreate_cycles=%" PRIu64
           " | candidates_inspected=%" PRIu64 "\n",
           total_sec, g_stats.fuzz_iters, g_stats.recreate_cycles,
           g_stats.candidates_inspected);
    printf("[fuzz_c_api] statuses: ok=%" PRIu64 " invalid_arg=%" PRIu64 " io=%" PRIu64
           " model=%" PRIu64 " panic=%" PRIu64 " degraded=%" PRIu64
           " internal=%" PRIu64 " unknown=%" PRIu64 "\n",
           g_stats.status_ok, g_stats.status_invalid_arg, g_stats.status_io,
           g_stats.status_model, g_stats.status_panic, g_stats.status_degraded,
           g_stats.status_internal, g_stats.status_unknown);
    printf("[fuzz_c_api] api_coverage: %d/%d functions called | invariant_failures=%" PRIu64 "\n",
           API_COUNT - missing_apis, API_COUNT, g_stats.invariant_failures);

    if (g_stats.invariant_failures > 0 || g_stats.status_panic > 0 ||
        (!opts.allow_degraded && g_stats.status_degraded > 0)) {
        fprintf(stderr, "[fuzz_c_api] FAILED (failures=%" PRIu64 " panics=%" PRIu64
                        " degraded=%" PRIu64 ")\n",
                g_stats.invariant_failures, g_stats.status_panic, g_stats.status_degraded);
        return 1;
    }

    printf("[fuzz_c_api] PASS\n");
    return 0;
}
