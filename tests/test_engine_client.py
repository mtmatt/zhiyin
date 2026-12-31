"""Regression tests for native macOS EngineClient (in-process C-ABI, zero sockets)."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


_C_STUB = r"""
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "zhiyin_core.h"

struct ZyLm {
    int32_t backend_mode;
};

struct ZyNgram {
    int loaded;
};

struct ZyEngine {
    bool has_lm;
    bool has_ngram;
    bool degraded;
    ZyRankResult rank_result;
    const char *cands[2];
};

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_creates = 0;
static int g_create_attempts = 0;
static int g_fail_once_done = 0;
static int g_destroys = 0;
static int g_sync_ngram_attaches = 0;
static int g_sync_lm_attaches = 0;
static int g_ngram_opens = 0;
static int g_ngram_sets = 0;
static int g_ngram_destroys = 0;
static int g_lm_creates = 0;
static int g_lm_sets = 0;
static int g_lm_destroys = 0;
static int g_lm_backend = -1;
static int g_null_personal_creates = 0;
static int g_explicit_personal_creates = 0;
static int g_ranks = 0;
static int g_context_sets = 0;
static int32_t g_last_deleted = -999;
static double g_last_boost_ttl = -999.0;
static int g_json_requests = 0;
static int g_trims = 0;
static int g_saves = 0;
static char g_state_buf[1024];

uint32_t zy_api_version(void) { return ZY_API_VERSION; }

ZyEngineConfig zy_engine_default_config(void) {
    ZyEngineConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.api_version = ZY_API_VERSION;
    cfg.top_k = 50;
    cfg.exact_top = 9;
    cfg.prefix_budget = 12;
    cfg.max_prefix_cache = 512;
    cfg.enable_swaps = true;
    cfg.enable_fuzzy = true;
    cfg.enable_ngram_fusion = true;
    cfg.load_enabled_packs = true;
    return cfg;
}

const char *zy_engine_last_error(const ZyEngine *eng) {
    (void)eng;
    return "";
}

ZyStatus zy_engine_create(const ZyEngineConfig *cfg, ZyEngine **out_eng) {
    if (!cfg || !out_eng || cfg->api_version != ZY_API_VERSION) return ZY_ERR_INVALID_ARG;
    /* Phase 1 fast startup must not eagerly block on ngram_mmap. */
    if (cfg->ngram_mmap != NULL) return ZY_ERR_INVALID_ARG;

    pthread_mutex_lock(&g_mu);
    g_create_attempts += 1;
    if (cfg->data_dir && strstr(cfg->data_dir, "fail-once") != NULL && !g_fail_once_done) {
        g_fail_once_done = 1;
        pthread_mutex_unlock(&g_mu);
        return ZY_ERR_IO;
    }
    if (cfg->personal_path == NULL && cfg->config_path != NULL) {
        g_null_personal_creates += 1;
    } else if (cfg->personal_path != NULL) {
        g_explicit_personal_creates += 1;
    }
    pthread_mutex_unlock(&g_mu);

    ZyEngine *eng = (ZyEngine *)calloc(1, sizeof(ZyEngine));
    if (!eng) return ZY_ERR_INTERNAL;
    eng->cands[0] = "你好";
    eng->cands[1] = "擬好";
    eng->rank_result.candidates = eng->cands;
    eng->rank_result.count = 2;
    eng->rank_result.total_ms = 1.25;
    eng->rank_result.lm_ms = 0.4;
    eng->rank_result.scored = 2;
    eng->rank_result.degraded = false;

    pthread_mutex_lock(&g_mu);
    g_creates += 1;
    pthread_mutex_unlock(&g_mu);
    *out_eng = eng;
    return ZY_OK;
}

void zy_engine_destroy(ZyEngine *eng) {
    if (!eng) return;
    pthread_mutex_lock(&g_mu);
    g_destroys += 1;
    pthread_mutex_unlock(&g_mu);
    free(eng);
}

ZyStatus zy_ngram_open(const char *zyng_path, ZyNgram **out_ngram) {
    if (!zyng_path || !out_ngram) return ZY_ERR_INVALID_ARG;
    ZyNgram *ng = (ZyNgram *)calloc(1, sizeof(ZyNgram));
    if (!ng) return ZY_ERR_INTERNAL;
    ng->loaded = 1;
    pthread_mutex_lock(&g_mu);
    g_ngram_opens += 1;
    pthread_mutex_unlock(&g_mu);
    *out_ngram = ng;
    return ZY_OK;
}

void zy_ngram_destroy(ZyNgram *ngram) {
    if (!ngram) return;
    pthread_mutex_lock(&g_mu);
    g_ngram_destroys += 1;
    pthread_mutex_unlock(&g_mu);
    free(ngram);
}

ZyStatus zy_engine_set_ngram(ZyEngine *eng, ZyNgram *ngram) {
    if (!ngram) return ZY_ERR_INVALID_ARG;
    if (!eng) {
        free(ngram);
        return ZY_ERR_INVALID_ARG;
    }
    eng->has_ngram = true;
    free(ngram);
    pthread_mutex_lock(&g_mu);
    g_ngram_sets += 1;
    pthread_mutex_unlock(&g_mu);
    return ZY_OK;
}

ZyStatus zy_lm_create(
    const char *gguf_path,
    const char *ple_path,
    const char *tokenizer_path,
    int32_t backend_mode,
    int32_t n_threads,
    int32_t max_prefix_cache,
    ZyLm **out_lm
) {
    (void)ple_path;
    (void)tokenizer_path;
    (void)n_threads;
    (void)max_prefix_cache;
    if (!gguf_path || !out_lm) return ZY_ERR_INVALID_ARG;
    if (strstr(gguf_path, "slow-lm") != NULL) {
        usleep(180000);
    }
    ZyLm *lm = (ZyLm *)calloc(1, sizeof(ZyLm));
    if (!lm) return ZY_ERR_INTERNAL;
    lm->backend_mode = backend_mode;
    pthread_mutex_lock(&g_mu);
    g_lm_creates += 1;
    pthread_mutex_unlock(&g_mu);
    *out_lm = lm;
    return ZY_OK;
}

void zy_lm_destroy(ZyLm *lm) {
    if (!lm) return;
    pthread_mutex_lock(&g_mu);
    g_lm_destroys += 1;
    pthread_mutex_unlock(&g_mu);
    free(lm);
}

ZyStatus zy_engine_set_lm(ZyEngine *eng, ZyLm *lm) {
    if (!lm) return ZY_ERR_INVALID_ARG;
    if (!eng) {
        free(lm);
        return ZY_ERR_INVALID_ARG;
    }
    eng->has_lm = true;
    int32_t backend = lm->backend_mode;
    free(lm);
    pthread_mutex_lock(&g_mu);
    g_lm_sets += 1;
    g_lm_backend = backend;
    pthread_mutex_unlock(&g_mu);
    return ZY_OK;
}

ZyStatus zy_engine_attach_ngram(ZyEngine *eng, const char *zyng_path) {
    if (!eng || !zyng_path) return ZY_ERR_INVALID_ARG;
    eng->has_ngram = true;
    pthread_mutex_lock(&g_mu);
    g_sync_ngram_attaches += 1;
    pthread_mutex_unlock(&g_mu);
    return ZY_OK;
}

ZyStatus zy_engine_attach_lm(
    ZyEngine *eng,
    const char *gguf_path,
    const char *ple_path,
    const char *tokenizer_path,
    int32_t backend_mode,
    int32_t n_threads,
    int32_t max_prefix_cache
) {
    (void)ple_path;
    (void)tokenizer_path;
    (void)n_threads;
    (void)max_prefix_cache;
    if (!eng || !gguf_path) return ZY_ERR_INVALID_ARG;
    eng->has_lm = true;
    pthread_mutex_lock(&g_mu);
    g_sync_lm_attaches += 1;
    g_lm_backend = backend_mode;
    pthread_mutex_unlock(&g_mu);
    return ZY_OK;
}

bool zy_engine_has_lm(const ZyEngine *eng) { return eng ? eng->has_lm : false; }
bool zy_engine_is_degraded(const ZyEngine *eng) { return eng ? eng->degraded : false; }

ZyStatus zy_engine_rank(
    ZyEngine *eng,
    const char *symbols_utf8,
    const char *raw_keys_utf8,
    const ZyRankResult **out_result
) {
    (void)symbols_utf8;
    (void)raw_keys_utf8;
    if (!eng || !out_result) return ZY_ERR_INVALID_ARG;
    pthread_mutex_lock(&g_mu);
    g_ranks += 1;
    pthread_mutex_unlock(&g_mu);
    *out_result = &eng->rank_result;
    return ZY_OK;
}

ZyStatus zy_engine_set_context(
    ZyEngine *eng,
    const char *before_utf8,
    const char *after_utf8,
    int32_t deleted,
    int32_t cut
) {
    (void)before_utf8;
    (void)after_utf8;
    (void)cut;
    if (!eng) return ZY_ERR_INVALID_ARG;
    pthread_mutex_lock(&g_mu);
    g_context_sets += 1;
    g_last_deleted = deleted;
    pthread_mutex_unlock(&g_mu);
    return ZY_OK;
}

ZyStatus zy_engine_observe_context(ZyEngine *eng, const char *before_utf8, int32_t cut) {
    (void)before_utf8;
    (void)cut;
    return eng ? ZY_OK : ZY_ERR_INVALID_ARG;
}

ZyStatus zy_engine_commit(ZyEngine *eng, const char *word_utf8, const char *symbols_utf8) {
    (void)word_utf8;
    (void)symbols_utf8;
    return eng ? ZY_OK : ZY_ERR_INVALID_ARG;
}

ZyStatus zy_engine_commit_english(ZyEngine *eng, const char *text_utf8) {
    (void)text_utf8;
    return eng ? ZY_OK : ZY_ERR_INVALID_ARG;
}

ZyStatus zy_engine_commit_text(ZyEngine *eng, const char *text_utf8) {
    (void)text_utf8;
    return eng ? ZY_OK : ZY_ERR_INVALID_ARG;
}

ZyStatus zy_engine_undo(ZyEngine *eng, const char **out_text_utf8) {
    if (!eng || !out_text_utf8) return ZY_ERR_INVALID_ARG;
    *out_text_utf8 = "";
    return ZY_OK;
}

ZyStatus zy_engine_boost_text(ZyEngine *eng, const char *text_utf8, double ttl_seconds) {
    (void)text_utf8;
    if (!eng) return ZY_ERR_INVALID_ARG;
    pthread_mutex_lock(&g_mu);
    g_last_boost_ttl = ttl_seconds;
    pthread_mutex_unlock(&g_mu);
    return ZY_OK;
}

ZyStatus zy_engine_set_screen_text(ZyEngine *eng, const char *text_utf8) {
    (void)text_utf8;
    return eng ? ZY_OK : ZY_ERR_INVALID_ARG;
}

ZyStatus zy_engine_save(ZyEngine *eng) {
    if (!eng) return ZY_ERR_INVALID_ARG;
    pthread_mutex_lock(&g_mu);
    g_saves += 1;
    pthread_mutex_unlock(&g_mu);
    return ZY_OK;
}

ZyStatus zy_engine_trim(ZyEngine *eng, int32_t level) {
    (void)level;
    if (!eng) return ZY_ERR_INVALID_ARG;
    pthread_mutex_lock(&g_mu);
    g_trims += 1;
    pthread_mutex_unlock(&g_mu);
    return ZY_OK;
}

ZyStatus zy_engine_precompute(ZyEngine *eng, int32_t kind, const char *payload_utf8) {
    (void)kind;
    (void)payload_utf8;
    return eng ? ZY_OK : ZY_ERR_INVALID_ARG;
}

ZyStatus zy_engine_request_json(
    ZyEngine *eng,
    const char *req_json_utf8,
    const char **out_json_utf8
) {
    (void)req_json_utf8;
    if (!eng || !out_json_utf8) return ZY_ERR_INVALID_ARG;
    pthread_mutex_lock(&g_mu);
    g_json_requests += 1;
    pthread_mutex_unlock(&g_mu);
    *out_json_utf8 = "{\"ok\":true}";
    return ZY_OK;
}

ZyStatus zy_engine_state_json(ZyEngine *eng, const char **out_json_utf8) {
    (void)eng;
    if (!out_json_utf8) return ZY_ERR_INVALID_ARG;
    pthread_mutex_lock(&g_mu);
    snprintf(
        g_state_buf,
        sizeof(g_state_buf),
        "{\"creates\":%d,\"create_attempts\":%d,\"destroys\":%d,"
        "\"sync_ngram_attaches\":%d,\"sync_lm_attaches\":%d,"
        "\"ngram_opens\":%d,\"ngram_sets\":%d,\"ngram_destroys\":%d,"
        "\"lm_creates\":%d,\"lm_sets\":%d,\"lm_destroys\":%d,"
        "\"lm_backend\":%d,\"null_personal_creates\":%d,\"explicit_personal_creates\":%d,"
        "\"ranks\":%d,\"context_sets\":%d,\"last_deleted\":%d,\"last_boost_ttl\":%.3f,"
        "\"json_requests\":%d,\"trims\":%d,\"saves\":%d}",
        g_creates, g_create_attempts, g_destroys,
        g_sync_ngram_attaches, g_sync_lm_attaches,
        g_ngram_opens, g_ngram_sets, g_ngram_destroys,
        g_lm_creates, g_lm_sets, g_lm_destroys,
        g_lm_backend, g_null_personal_creates, g_explicit_personal_creates,
        g_ranks, g_context_sets, g_last_deleted, g_last_boost_ttl,
        g_json_requests, g_trims, g_saves
    );
    pthread_mutex_unlock(&g_mu);
    *out_json_utf8 = g_state_buf;
    return ZY_OK;
}
"""


@unittest.skipUnless(
    sys.platform == "darwin" and shutil.which("swiftc") and shutil.which("clang"),
    "needs macOS, swiftc, and clang",
)
class TestEngineClient(unittest.TestCase):
    def test_in_process_cabi_isolation_handoff_timeout_and_lifecycle(self):
        tests = Path(__file__).resolve().parent
        root = tests.parent
        mac = root / "ime" / "macos"
        include_dir = root / "rust" / "zhiyin-core" / "include"

        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            stub_c = tmp / "zhiyin_stub.c"
            stub_o = tmp / "zhiyin_stub.o"
            main_swift = tmp / "main.swift"
            program = tmp / "check-engine-client"

            stub_c.write_text(_C_STUB, encoding="utf-8")
            shutil.copyfile(tests / "EngineClientTest.swift", main_swift)

            subprocess.run(
                [
                    "clang", "-c", "-O2", "-mmacosx-version-min=14.0",
                    "-I", str(include_dir), str(stub_c), "-o", str(stub_o),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "swiftc",
                    "-swift-version", "5",
                    "-target", "arm64-apple-macos14.0",
                    "-import-objc-header", str(mac / "ZhiyinCoreBridge.h"),
                    "-I", str(include_dir),
                    str(mac / "EngineClient.swift"),
                    str(main_swift),
                    str(stub_o),
                    "-o", str(program),
                ],
                check=True,
            )
            result = subprocess.run(
                [str(program)],
                capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "OK")

    def test_macos_swift_sources_typecheck_and_status_link(self):
        tests = Path(__file__).resolve().parent
        root = tests.parent
        mac = root / "ime" / "macos"
        include_dir = root / "rust" / "zhiyin-core" / "include"

        sources = [
            mac / "main.swift",
            mac / "InputController.swift",
            mac / "Punctuation.swift",
            mac / "CandidatePanel.swift",
            mac / "EngineClient.swift",
            mac / "Setup.swift",
            mac / "UpdateChecker.swift",
            mac / "ScreenReader.swift",
            mac / "ScreenText.swift",
        ]
        result = subprocess.run(
            [
                "swiftc",
                "-typecheck",
                "-swift-version", "5",
                "-target", "arm64-apple-macos14.0",
                "-import-objc-header", str(mac / "ZhiyinCoreBridge.h"),
                "-I", str(include_dir),
                *[str(s) for s in sources],
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            stub_c = tmp / "zhiyin_stub.c"
            stub_o = tmp / "zhiyin_stub.o"
            binary = tmp / "Zhiyin"
            stub_c.write_text(_C_STUB, encoding="utf-8")
            subprocess.run(
                [
                    "clang", "-c", "-O2", "-mmacosx-version-min=14.0",
                    "-I", str(include_dir), str(stub_c), "-o", str(stub_o),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "swiftc",
                    "-swift-version", "5",
                    "-target", "arm64-apple-macos14.0",
                    "-import-objc-header", str(mac / "ZhiyinCoreBridge.h"),
                    "-I", str(include_dir),
                    "-framework", "Cocoa",
                    "-framework", "InputMethodKit",
                    "-framework", "Carbon",
                    *[str(s) for s in sources],
                    str(stub_o),
                    "-o", str(binary),
                ],
                check=True,
            )
            status_res = subprocess.run(
                [str(binary), "--status"],
                capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(status_res.returncode, 0, status_res.stderr)
            self.assertIn("native single-process, zero Python", status_res.stdout)
            self.assertIn("c-abi:        v1 (expected v1)", status_res.stdout)


if __name__ == "__main__":
    unittest.main()
