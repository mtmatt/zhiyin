/*
 * 知音 (Zhiyin v1.0) Native C IBus Engine — zero Python, zero Unix socket.
 *
 * Calls `zy_engine_*` directly via `zhiyin_core.h` (linked against
 * `libzhiyin_core.so`). A single dedicated serial worker thread owns the
 * `ZyEngine *` handle in accordance with RFC Section 7.3:
 *   - Engine creation runs immediately with lexicon/mmap (<100 ms first key),
 *     with cooldown retry if initial creation fails.
 *   - N-gram (`zy_ngram_open`) and GGUF/ZYPLE001 LM (`zy_lm_create`) load on a
 *     separate background loader thread and hand ownership to `zy_engine_set_*`
 *     on the serial worker thread (RFC Section 7.4).
 *   - Keystroke ranking uses atomic generation cancellation and waits up to
 *     ZY_RANK_TIMEOUT_MS so the IBus main loop never blocks.
 *   - Focus-out persists personal counts only when dirty; idle timeout triggers
 *     `zy_engine_trim(eng, ZY_TRIM_LIGHT)`.
 */

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <ctype.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <glib.h>
#include <ibus.h>

#include "zhiyin_core.h"
#include "zhiyin_dachen.h"

#define ZY_MAX_CANDIDATES 64
#define ZY_MAX_SYM_BYTES (ZY_MAX_SYMBOLS * 4 + 1)
#define ZY_MAX_ENGLISH 128
#define ZY_CREATE_RETRY_COOLDOWN_MS 5000
#define ZY_IDLE_TRIM_SECS 180
#define ZY_AUTOSAVE_COMMITS 20

/* ============================================================================
 * Serial Engine Worker (RFC Section 7.3 single-thread ownership)
 * ============================================================================ */

typedef enum ZyTaskKind {
    ZY_TASK_SET_NGRAM = 0,
    ZY_TASK_SET_LM,
    ZY_TASK_SET_CONTEXT,
    ZY_TASK_RANK,
    ZY_TASK_COMMIT,
    ZY_TASK_COMMIT_ENGLISH,
    ZY_TASK_COMMIT_TEXT,
    ZY_TASK_UNDO,
    ZY_TASK_SAVE_IF_DIRTY,
    ZY_TASK_SHUTDOWN
} ZyTaskKind;

typedef struct ZyRankSnapshot {
    char *candidates[ZY_MAX_CANDIDATES];
    size_t count;
    double total_ms;
    double lm_ms;
    bool degraded;
    bool has_lm;
    ZyStatus status;
} ZyRankSnapshot;

typedef struct ZyTask {
    ZyTaskKind kind;
    /* String / object payloads (owned by task until transferred) */
    char *s1;
    char *s2;
    int32_t i1;
    int32_t i2;
    uint64_t generation;
    ZyNgram *ngram;
    ZyLm *lm;

    /* Synchronous reply support */
    bool want_reply;
    bool done;
    bool cancelled;
    ZyStatus status;
    ZyRankSnapshot *rank_out;
    char *undo_out;

    pthread_mutex_t reply_mu;
    pthread_cond_t reply_cv;
    struct ZyTask *next;
} ZyTask;

typedef struct ZySerialWorker {
    pthread_t thread;
    pthread_t loader_thread;
    bool started;
    bool loader_started;
    ZyLinuxPaths paths;
    int32_t n_threads;

    pthread_mutex_t mu;
    pthread_cond_t cv;
    ZyTask *head;
    ZyTask *tail;
    bool stopping;

    /* Atomic status & cancellation counters */
    _Atomic bool stopping_atomic;
    _Atomic uint64_t rank_gen;
    _Atomic int ready;
    _Atomic int has_lm;
    _Atomic int degraded;
} ZySerialWorker;

static ZySerialWorker g_worker;

static void zy_rank_snapshot_free(ZyRankSnapshot *snap) {
    if (!snap) return;
    for (size_t i = 0; i < snap->count; ++i) {
        free(snap->candidates[i]);
    }
    free(snap);
}

static void zy_task_destroy(ZyTask *t) {
    if (!t) return;
    free(t->s1);
    free(t->s2);
    free(t->undo_out);
    if (t->ngram) {
        zy_ngram_destroy(t->ngram);
        t->ngram = NULL;
    }
    if (t->lm) {
        zy_lm_destroy(t->lm);
        t->lm = NULL;
    }
    zy_rank_snapshot_free(t->rank_out);
    if (t->want_reply) {
        pthread_cond_destroy(&t->reply_cv);
        pthread_mutex_destroy(&t->reply_mu);
    }
    free(t);
}

static char *zy_strdup_or_null(const char *s) {
    if (!s) return NULL;
    size_t len = strlen(s);
    char *copy = (char *)malloc(len + 1);
    if (copy) memcpy(copy, s, len + 1);
    return copy;
}

static ZyTask *zy_task_new(ZyTaskKind kind, bool want_reply) {
    ZyTask *t = (ZyTask *)calloc(1, sizeof(ZyTask));
    if (!t) return NULL;
    t->kind = kind;
    t->want_reply = want_reply;
    t->status = ZY_ERR_INTERNAL;
    if (want_reply) {
        pthread_mutex_init(&t->reply_mu, NULL);
        pthread_condattr_t attr;
        pthread_condattr_init(&attr);
#if defined(CLOCK_MONOTONIC) && !defined(__APPLE__)
        pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
#endif
        pthread_cond_init(&t->reply_cv, &attr);
        pthread_condattr_destroy(&attr);
    }
    return t;
}

static void zy_task_complete(ZyTask *t, ZyStatus st) {
    if (t->want_reply) {
        bool free_here = false;
        pthread_mutex_lock(&t->reply_mu);
        t->status = st;
        t->done = true;
        free_here = t->cancelled;
        pthread_cond_signal(&t->reply_cv);
        pthread_mutex_unlock(&t->reply_mu);
        if (free_here) {
            zy_task_destroy(t);
        }
    } else {
        zy_task_destroy(t);
    }
}

static void zy_worker_enqueue(ZySerialWorker *w, ZyTask *t) {
    pthread_mutex_lock(&w->mu);
    if (w->stopping && t->kind != ZY_TASK_SHUTDOWN) {
        pthread_mutex_unlock(&w->mu);
        zy_task_complete(t, ZY_ERR_INTERNAL);
        return;
    }
    if (w->tail) {
        w->tail->next = t;
        w->tail = t;
    } else {
        w->head = w->tail = t;
    }
    pthread_cond_signal(&w->cv);
    pthread_mutex_unlock(&w->mu);
}

static bool zy_worker_wait_task(ZyTask *t, int timeout_ms) {
    struct timespec ts;
#if defined(CLOCK_MONOTONIC) && !defined(__APPLE__)
    clock_gettime(CLOCK_MONOTONIC, &ts);
#else
    clock_gettime(CLOCK_REALTIME, &ts);
#endif
    ts.tv_sec += timeout_ms / 1000;
    ts.tv_nsec += (long)(timeout_ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) {
        ts.tv_sec += 1;
        ts.tv_nsec -= 1000000000L;
    }

    pthread_mutex_lock(&t->reply_mu);
    while (!t->done) {
        int rc = pthread_cond_timedwait(&t->reply_cv, &t->reply_mu, &ts);
        if (t->done) {
            break;
        }
        if (rc == ETIMEDOUT) {
            t->cancelled = true;
            pthread_mutex_unlock(&t->reply_mu);
            return false;
        }
    }
    pthread_mutex_unlock(&t->reply_mu);
    return true;
}

static void *zy_loader_main(void *arg) {
    ZySerialWorker *w = (ZySerialWorker *)arg;

    if (!atomic_load(&w->stopping_atomic) && w->paths.ngram_mmap[0]) {
        ZyNgram *ng = NULL;
        ZyStatus ng_st = zy_ngram_open(w->paths.ngram_mmap, &ng);
        if (ng_st == ZY_OK && ng) {
            if (atomic_load(&w->stopping_atomic)) {
                zy_ngram_destroy(ng);
            } else {
                ZyTask *t = zy_task_new(ZY_TASK_SET_NGRAM, false);
                if (t) {
                    t->ngram = ng;
                    zy_worker_enqueue(w, t);
                } else {
                    zy_ngram_destroy(ng);
                }
            }
        } else {
            g_warning("zhiyin: zy_ngram_open failed (%d): %s",
                      (int)ng_st, zy_engine_last_error(NULL));
        }
    }

    if (!atomic_load(&w->stopping_atomic) && w->paths.gguf_path[0]) {
        ZyLm *lm = NULL;
        ZyStatus lm_st = zy_lm_create(
            w->paths.gguf_path,
            w->paths.ple_path[0] ? w->paths.ple_path : NULL,
            w->paths.tokenizer_path[0] ? w->paths.tokenizer_path : NULL,
            ZY_BACKEND_CPU,
            w->n_threads,
            512,
            &lm
        );
        if (lm_st == ZY_OK && lm) {
            if (atomic_load(&w->stopping_atomic)) {
                zy_lm_destroy(lm);
            } else {
                ZyTask *t = zy_task_new(ZY_TASK_SET_LM, false);
                if (t) {
                    t->lm = lm;
                    zy_worker_enqueue(w, t);
                } else {
                    zy_lm_destroy(lm);
                }
            }
        } else {
            g_warning("zhiyin: zy_lm_create failed (%d): %s",
                      (int)lm_st, zy_engine_last_error(NULL));
        }
    }

    return NULL;
}

static void zy_worker_maybe_start_loader(ZySerialWorker *w) {
    pthread_mutex_lock(&w->mu);
    if (!w->stopping && !w->loader_started) {
        if (pthread_create(&w->loader_thread, NULL, zy_loader_main, w) == 0) {
            w->loader_started = true;
        }
    }
    pthread_mutex_unlock(&w->mu);
}

static gint64 zy_worker_now_ms(void) {
    return g_get_monotonic_time() / 1000;
}

static ZyEngine *zy_worker_ensure_engine(
    ZySerialWorker *w,
    ZyEngine **eng_slot,
    gint64 *last_attempt_ms
) {
    if (*eng_slot) return *eng_slot;
    if (atomic_load(&w->stopping_atomic)) return NULL;

    gint64 now = zy_worker_now_ms();
    if (*last_attempt_ms > 0 && (now - *last_attempt_ms) < ZY_CREATE_RETRY_COOLDOWN_MS) {
        return NULL;
    }
    *last_attempt_ms = now;

    if (zy_api_version() != ZY_API_VERSION) {
        g_warning("zhiyin: C-ABI version mismatch (lib=%u, header=%u)",
                  zy_api_version(), (unsigned)ZY_API_VERSION);
        return NULL;
    }

    ZyEngineConfig cfg = zy_engine_default_config();
    cfg.data_dir = w->paths.data_dir[0] ? w->paths.data_dir : NULL;
    cfg.lexicon_mmap = w->paths.lexicon_mmap[0] ? w->paths.lexicon_mmap : NULL;
    cfg.ngram_mmap = NULL; /* loaded off-queue via zy_ngram_open */
    cfg.personal_path = w->paths.personal_path[0] ? w->paths.personal_path : NULL;
    cfg.config_path = w->paths.config_path[0] ? w->paths.config_path : NULL;
    cfg.builtin_packs_dir = w->paths.builtin_packs_dir[0] ? w->paths.builtin_packs_dir : NULL;
    cfg.user_packs_dir = w->paths.user_packs_dir[0] ? w->paths.user_packs_dir : NULL;
    cfg.v03_dir = w->paths.v03_dir[0] ? w->paths.v03_dir : NULL;
    cfg.top_k = 50;
    cfg.max_prefix_cache = 512;
    cfg.enable_swaps = true;
    cfg.enable_fuzzy = true;
    cfg.enable_ngram_fusion = true;
    cfg.load_enabled_packs = true;

    ZyEngine *created = NULL;
    ZyStatus st = zy_engine_create(&cfg, &created);
    if ((st != ZY_OK && st != ZY_ERR_DEGRADED) || !created) {
        g_warning("zhiyin: zy_engine_create failed (status=%d): %s",
                  (int)st, zy_engine_last_error(NULL));
        return NULL;
    }

    *eng_slot = created;
    atomic_store(&w->ready, 1);
    atomic_store(&w->has_lm, zy_engine_has_lm(created) ? 1 : 0);
    atomic_store(&w->degraded, zy_engine_is_degraded(created) ? 1 : 0);
    zy_worker_maybe_start_loader(w);
    return created;
}

static void *zy_worker_main(void *arg) {
    ZySerialWorker *w = (ZySerialWorker *)arg;
    ZyEngine *eng = NULL;
    gint64 last_create_attempt_ms = 0;
    bool dirty = false;
    int unsaved_commits = 0;
    bool idle_trimmed = true;

    /* Context deduplication on serial worker (matches macOS EngineClient) */
    bool has_last_ctx = false;
    char last_before[ZY_CONTEXT_CHARS * 4 + 1] = {0};
    char last_after[ZY_CONTEXT_AFTER_CHARS * 4 + 1] = {0};

    (void)zy_worker_ensure_engine(w, &eng, &last_create_attempt_ms);

    for (;;) {
        ZyTask *t = NULL;
        bool do_idle_trim = false;

        pthread_mutex_lock(&w->mu);
        while (!w->head) {
            if (eng && !idle_trimmed && !w->stopping) {
                struct timespec ts;
#if defined(CLOCK_MONOTONIC) && !defined(__APPLE__)
                clock_gettime(CLOCK_MONOTONIC, &ts);
#else
                clock_gettime(CLOCK_REALTIME, &ts);
#endif
                ts.tv_sec += ZY_IDLE_TRIM_SECS;
                int rc = pthread_cond_timedwait(&w->cv, &w->mu, &ts);
                if (!w->head && rc == ETIMEDOUT) {
                    do_idle_trim = true;
                    break;
                }
            } else {
                pthread_cond_wait(&w->cv, &w->mu);
            }
        }
        if (w->head) {
            t = w->head;
            w->head = t->next;
            if (!w->head) w->tail = NULL;
        }
        pthread_mutex_unlock(&w->mu);

        if (do_idle_trim && !t) {
            if (eng) {
                (void)zy_engine_trim(eng, ZY_TRIM_LIGHT);
                if (dirty && zy_engine_save(eng) == ZY_OK) {
                    dirty = false;
                    unsaved_commits = 0;
                }
                idle_trimmed = true;
            }
            continue;
        }

        if (!t) continue;

        if (t->kind == ZY_TASK_SHUTDOWN) {
            /* Drain any remaining queued tasks so no sync waiters or handles leak. */
            pthread_mutex_lock(&w->mu);
            ZyTask *rem = w->head;
            w->head = w->tail = NULL;
            pthread_mutex_unlock(&w->mu);
            while (rem) {
                ZyTask *next = rem->next;
                rem->next = NULL;
                zy_task_complete(rem, ZY_ERR_INTERNAL);
                rem = next;
            }

            if (eng) {
                if (dirty) {
                    (void)zy_engine_save(eng);
                    dirty = false;
                    unsaved_commits = 0;
                }
                zy_engine_destroy(eng);
                eng = NULL;
            }
            zy_task_complete(t, ZY_OK);
            break;
        }

        /* Retry engine creation after cooldown if previous attempt failed (H7). */
        if (!eng && t->kind != ZY_TASK_SAVE_IF_DIRTY) {
            (void)zy_worker_ensure_engine(w, &eng, &last_create_attempt_ms);
        }

        ZyStatus st = eng ? ZY_OK : ZY_ERR_INTERNAL;
        char precompute_sym[16] = {0};
        uint64_t precompute_gen = 0;

        if (eng) {
            switch (t->kind) {
                case ZY_TASK_SET_NGRAM:
                    if (t->ngram) {
                        ZyNgram *ng = t->ngram;
                        t->ngram = NULL; /* zy_engine_set_ngram takes ownership even on error */
                        st = zy_engine_set_ngram(eng, ng);
                        if (st != ZY_OK) {
                            g_warning("zhiyin: zy_engine_set_ngram failed (%d): %s",
                                      (int)st, zy_engine_last_error(eng));
                        }
                    }
                    break;

                case ZY_TASK_SET_LM:
                    if (t->lm) {
                        ZyLm *lm = t->lm;
                        t->lm = NULL; /* zy_engine_set_lm takes ownership even on error */
                        st = zy_engine_set_lm(eng, lm);
                        if (st != ZY_OK) {
                            g_warning("zhiyin: zy_engine_set_lm failed (%d): %s",
                                      (int)st, zy_engine_last_error(eng));
                        }
                        atomic_store(&w->has_lm, zy_engine_has_lm(eng) ? 1 : 0);
                        atomic_store(&w->degraded, zy_engine_is_degraded(eng) ? 1 : 0);
                        idle_trimmed = false;
                    }
                    break;

                case ZY_TASK_SET_CONTEXT: {
                    const char *before = t->s1 ? t->s1 : "";
                    const char *after = t->s2 ? t->s2 : "";
                    int32_t deleted = t->i1;
                    int32_t cut = t->i2;
                    if (!has_last_ctx || strcmp(before, last_before) != 0) {
                        (void)zy_engine_observe_context(eng, before, cut);
                        st = zy_engine_set_context(eng, before, after[0] ? after : NULL, deleted, cut);
                        snprintf(last_before, sizeof(last_before), "%s", before);
                        snprintf(last_after, sizeof(last_after), "%s", after);
                        has_last_ctx = true;
                        dirty = true;
                        idle_trimmed = false;
                    } else if (strcmp(after, last_after) != 0 || deleted > 0) {
                        st = zy_engine_set_context(eng, before, after[0] ? after : NULL, deleted, cut);
                        snprintf(last_after, sizeof(last_after), "%s", after);
                        idle_trimmed = false;
                    } else {
                        st = ZY_OK;
                    }
                    break;
                }

                case ZY_TASK_RANK: {
                    /* Atomic generation cancellation: skip superseded ranks immediately. */
                    if (t->generation != atomic_load(&w->rank_gen)) {
                        st = ZY_ERR_INTERNAL;
                        break;
                    }
                    const char *syms = t->s1 ? t->s1 : "";
                    const char *raw_keys = (t->s2 && t->s2[0]) ? t->s2 : NULL;
                    const ZyRankResult *res = NULL;
                    st = zy_engine_rank(eng, syms, raw_keys, &res);
                    ZyRankSnapshot *snap = (ZyRankSnapshot *)calloc(1, sizeof(ZyRankSnapshot));
                    if (snap) {
                        snap->status = st;
                        if (res && res->candidates && (st == ZY_OK || st == ZY_ERR_DEGRADED)) {
                            size_t n = res->count < ZY_MAX_CANDIDATES ? res->count : ZY_MAX_CANDIDATES;
                            for (size_t i = 0; i < n; ++i) {
                                if (!res->candidates[i]) continue;
                                char *dup = zy_strdup_or_null(res->candidates[i]);
                                if (dup) {
                                    snap->candidates[snap->count++] = dup;
                                }
                            }
                            snap->total_ms = res->total_ms;
                            snap->lm_ms = res->lm_ms;
                            snap->degraded = res->degraded;
                        } else {
                            snap->degraded = zy_engine_is_degraded(eng);
                        }
                        snap->has_lm = zy_engine_has_lm(eng);
                        atomic_store(&w->has_lm, snap->has_lm ? 1 : 0);
                        atomic_store(&w->degraded, snap->degraded ? 1 : 0);
                        t->rank_out = snap;
                    }
                    idle_trimmed = false;
                    /* Restrict CPU precompute to key-1 (ZY_PRECOMPUTE_FOR_SYMBOL) only,
                     * deferred until after waking the UI waiter. */
                    if ((st == ZY_OK || st == ZY_ERR_DEGRADED) &&
                        zy_engine_has_lm(eng) &&
                        zy_utf8_char_count(syms) == 1 &&
                        strlen(syms) < sizeof(precompute_sym)) {
                        snprintf(precompute_sym, sizeof(precompute_sym), "%s", syms);
                        precompute_gen = t->generation;
                    }
                    break;
                }

                case ZY_TASK_COMMIT:
                    st = zy_engine_commit(eng, t->s1 ? t->s1 : "", t->s2);
                    has_last_ctx = false;
                    dirty = true;
                    idle_trimmed = false;
                    if (st == ZY_OK) {
                        unsaved_commits++;
                        if (unsaved_commits >= ZY_AUTOSAVE_COMMITS) {
                            if (zy_engine_save(eng) == ZY_OK) {
                                dirty = false;
                                unsaved_commits = 0;
                            }
                        }
                    }
                    break;

                case ZY_TASK_COMMIT_ENGLISH:
                    st = zy_engine_commit_english(eng, t->s1 ? t->s1 : "");
                    has_last_ctx = false;
                    dirty = true;
                    idle_trimmed = false;
                    if (st == ZY_OK) {
                        unsaved_commits++;
                        if (unsaved_commits >= ZY_AUTOSAVE_COMMITS) {
                            if (zy_engine_save(eng) == ZY_OK) {
                                dirty = false;
                                unsaved_commits = 0;
                            }
                        }
                    }
                    break;

                case ZY_TASK_COMMIT_TEXT:
                    st = zy_engine_commit_text(eng, t->s1 ? t->s1 : "");
                    has_last_ctx = false;
                    dirty = true;
                    idle_trimmed = false;
                    if (st == ZY_OK) {
                        unsaved_commits++;
                        if (unsaved_commits >= ZY_AUTOSAVE_COMMITS) {
                            if (zy_engine_save(eng) == ZY_OK) {
                                dirty = false;
                                unsaved_commits = 0;
                            }
                        }
                    }
                    break;

                case ZY_TASK_UNDO: {
                    const char *undone = NULL;
                    st = zy_engine_undo(eng, &undone);
                    if (st == ZY_OK && undone && undone[0]) {
                        t->undo_out = zy_strdup_or_null(undone);
                    }
                    has_last_ctx = false;
                    dirty = true;
                    idle_trimmed = false;
                    break;
                }

                case ZY_TASK_SAVE_IF_DIRTY:
                    if (dirty) {
                        st = zy_engine_save(eng);
                        if (st == ZY_OK) {
                            dirty = false;
                            unsaved_commits = 0;
                        }
                    } else {
                        st = ZY_OK;
                    }
                    break;

                case ZY_TASK_SHUTDOWN:
                    break;
            }
        }

        zy_task_complete(t, st);

        /* Run key-1 CPU precompute only after the sync rank reply has been delivered
         * and only if no newer keystroke superseded it. */
        if (eng && precompute_sym[0] != '\0' &&
            !atomic_load(&w->stopping_atomic) &&
            atomic_load(&w->rank_gen) == precompute_gen) {
            (void)zy_engine_precompute(eng, ZY_PRECOMPUTE_FOR_SYMBOL, precompute_sym);
        }
    }

    return NULL;
}

static void zy_worker_start(const char *override_data_dir) {
    memset(&g_worker, 0, sizeof(g_worker));
    zy_linux_resolve_paths(&g_worker.paths, override_data_dir);
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) ncpu = 2;
    g_worker.n_threads = (int32_t)(ncpu > 4 ? 4 : ncpu);

    atomic_init(&g_worker.stopping_atomic, false);
    atomic_init(&g_worker.rank_gen, 0);
    atomic_init(&g_worker.ready, 0);
    atomic_init(&g_worker.has_lm, 0);
    atomic_init(&g_worker.degraded, 0);

    pthread_mutex_init(&g_worker.mu, NULL);
    pthread_condattr_t attr;
    pthread_condattr_init(&attr);
#if defined(CLOCK_MONOTONIC) && !defined(__APPLE__)
    pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
#endif
    pthread_cond_init(&g_worker.cv, &attr);
    pthread_condattr_destroy(&attr);

    if (pthread_create(&g_worker.thread, NULL, zy_worker_main, &g_worker) == 0) {
        g_worker.started = true;
    }
}

static void zy_worker_stop(void) {
    if (!g_worker.started) return;
    atomic_store(&g_worker.stopping_atomic, true);
    pthread_mutex_lock(&g_worker.mu);
    g_worker.stopping = true;
    pthread_mutex_unlock(&g_worker.mu);

    ZyTask *stop = zy_task_new(ZY_TASK_SHUTDOWN, true);
    if (stop) {
        zy_worker_enqueue(&g_worker, stop);
        if (zy_worker_wait_task(stop, 3000)) {
            zy_task_destroy(stop);
        }
    }
    pthread_join(g_worker.thread, NULL);
    if (g_worker.loader_started) {
        pthread_join(g_worker.loader_thread, NULL);
        g_worker.loader_started = false;
    }
    pthread_cond_destroy(&g_worker.cv);
    pthread_mutex_destroy(&g_worker.mu);
    g_worker.started = false;
}

static void zy_worker_cancel_pending_ranks(void) {
    (void)atomic_fetch_add(&g_worker.rank_gen, 1);
}

static void zy_worker_post_set_context(
    const char *before,
    const char *after,
    int32_t deleted,
    int32_t cut
) {
    ZyTask *t = zy_task_new(ZY_TASK_SET_CONTEXT, false);
    if (!t) return;
    t->s1 = zy_strdup_or_null(before ? before : "");
    t->s2 = zy_strdup_or_null(after);
    t->i1 = deleted;
    t->i2 = cut;
    zy_worker_enqueue(&g_worker, t);
}

static ZyRankSnapshot *zy_worker_rank_sync(const char *symbols, const char *raw_keys, int timeout_ms) {
    ZyTask *t = zy_task_new(ZY_TASK_RANK, true);
    if (!t) return NULL;
    t->generation = atomic_fetch_add(&g_worker.rank_gen, 1) + 1;
    t->s1 = zy_strdup_or_null(symbols);
    t->s2 = zy_strdup_or_null(raw_keys);
    zy_worker_enqueue(&g_worker, t);

    if (!zy_worker_wait_task(t, timeout_ms)) {
        /* Timed out: worker will free `t` once finished (t->cancelled = true). */
        return NULL;
    }
    ZyRankSnapshot *snap = t->rank_out;
    t->rank_out = NULL;
    zy_task_destroy(t);
    return snap;
}

static void zy_worker_post_commit(const char *word, const char *symbols) {
    zy_worker_cancel_pending_ranks();
    ZyTask *t = zy_task_new(ZY_TASK_COMMIT, false);
    if (!t) return;
    t->s1 = zy_strdup_or_null(word);
    t->s2 = zy_strdup_or_null(symbols);
    zy_worker_enqueue(&g_worker, t);
}

static void zy_worker_post_commit_english(const char *word) {
    zy_worker_cancel_pending_ranks();
    ZyTask *t = zy_task_new(ZY_TASK_COMMIT_ENGLISH, false);
    if (!t) return;
    t->s1 = zy_strdup_or_null(word);
    zy_worker_enqueue(&g_worker, t);
}

static void zy_worker_post_commit_text(const char *text) {
    zy_worker_cancel_pending_ranks();
    ZyTask *t = zy_task_new(ZY_TASK_COMMIT_TEXT, false);
    if (!t) return;
    t->s1 = zy_strdup_or_null(text);
    zy_worker_enqueue(&g_worker, t);
}

static char *zy_worker_undo_sync(int timeout_ms) {
    zy_worker_cancel_pending_ranks();
    ZyTask *t = zy_task_new(ZY_TASK_UNDO, true);
    if (!t) return NULL;
    zy_worker_enqueue(&g_worker, t);
    if (!zy_worker_wait_task(t, timeout_ms)) {
        return NULL;
    }
    char *undone = t->undo_out;
    t->undo_out = NULL;
    zy_task_destroy(t);
    return undone;
}

static void zy_worker_post_save_if_dirty(void) {
    ZyTask *t = zy_task_new(ZY_TASK_SAVE_IF_DIRTY, false);
    if (!t) return;
    zy_worker_enqueue(&g_worker, t);
}

/* ============================================================================
 * Settings persistence (shared across all IBus engine instances)
 * ============================================================================ */

typedef struct ZySettings {
    bool english_until_enter;
    bool shift_toggles;
} ZySettings;

static ZySettings g_settings = { false, false };

static void zy_settings_load(ZySettings *s) {
    s->english_until_enter = false;
    s->shift_toggles = false;
    FILE *fp = fopen(g_worker.paths.settings_path, "rb");
    if (!fp) return;
    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
    fclose(fp);
    buf[n] = '\0';
    bool val = false;
    if (zy_json_parse_bool_field(buf, "english_until_enter", &val)) {
        s->english_until_enter = val;
    }
    if (zy_json_parse_bool_field(buf, "shift_toggles", &val)) {
        s->shift_toggles = val;
    }
}

static void zy_settings_save(const ZySettings *s) {
    zy_mkdir_p(g_worker.paths.user_dir, 0700);
    char tmp[ZY_PATH_MAX + 16];
    snprintf(tmp, sizeof(tmp), "%s.tmp", g_worker.paths.settings_path);
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return;
    fprintf(fp, "{\"english_until_enter\": %s, \"shift_toggles\": %s}\n",
            s->english_until_enter ? "true" : "false",
            s->shift_toggles ? "true" : "false");
    if (fclose(fp) == 0) {
        (void)rename(tmp, g_worker.paths.settings_path);
    } else {
        (void)unlink(tmp);
    }
}

/* ============================================================================
 * English case cycling (as typed -> lowercase -> uppercase)
 * ============================================================================ */

static size_t zy_english_forms(const char *word, char out[3][ZY_MAX_ENGLISH]) {
    char lower[ZY_MAX_ENGLISH];
    char upper[ZY_MAX_ENGLISH];
    size_t len = strlen(word);
    if (len >= ZY_MAX_ENGLISH) len = ZY_MAX_ENGLISH - 1;
    for (size_t i = 0; i < len; ++i) {
        lower[i] = (char)tolower((unsigned char)word[i]);
        upper[i] = (char)toupper((unsigned char)word[i]);
    }
    lower[len] = '\0';
    upper[len] = '\0';

    size_t count = 0;
    const char *cands[3] = { word, lower, upper };
    for (int i = 0; i < 3; ++i) {
        bool dup = false;
        for (size_t j = 0; j < count; ++j) {
            if (strcmp(out[j], cands[i]) == 0) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            snprintf(out[count], ZY_MAX_ENGLISH, "%s", cands[i]);
            count++;
        }
    }
    return count;
}

static gint64 zy_monotonic_ms(void) {
    return g_get_monotonic_time() / 1000;
}

/* ============================================================================
 * IBus Engine GObject Subclass
 * ============================================================================ */

/* Classic GObject macros rather than G_DECLARE_FINAL_TYPE because Ubuntu's
 * libibus-1.0-dev omits G_DEFINE_AUTOPTR_CLEANUP_FUNC(IBusEngine, ...). */
#define ZHIYIN_TYPE_IBUS_ENGINE (zhiyin_ibus_engine_get_type())
#define ZHIYIN_IBUS_ENGINE(obj) \
    (G_TYPE_CHECK_INSTANCE_CAST((obj), ZHIYIN_TYPE_IBUS_ENGINE, ZhiyinIBusEngine))

typedef struct _ZhiyinIBusEngine ZhiyinIBusEngine;
typedef struct _ZhiyinIBusEngineClass {
    IBusEngineClass parent_class;
} ZhiyinIBusEngineClass;

GType zhiyin_ibus_engine_get_type(void);

struct _ZhiyinIBusEngine {
    IBusEngine parent;

    IBusLookupTable *table;
    IBusPropList *props;

    /* Composition state */
    char raw_keys[ZY_MAX_SYMBOLS + 1];
    size_t sym_count;
    char symbols_utf8[ZY_MAX_SYM_BYTES];

    /* English word mode */
    bool in_english;
    char english_word[ZY_MAX_ENGLISH];
    size_t english_case;

    /* Candidates */
    char *candidates[ZY_MAX_CANDIDATES];
    size_t cand_count;
    bool has_ranking;
    bool degraded;

    /* Surrounding context tracking */
    int32_t deleted_since_insert;
    bool shift_alone;
    gint64 shift_down_ms;
    guint flash_timer_id;
};

G_DEFINE_TYPE(ZhiyinIBusEngine, zhiyin_ibus_engine, IBUS_TYPE_ENGINE)

static bool g_bypass_english = false;

static void zhiyin_free_candidates(ZhiyinIBusEngine *self) {
    for (size_t i = 0; i < self->cand_count; ++i) {
        free(self->candidates[i]);
        self->candidates[i] = NULL;
    }
    self->cand_count = 0;
    self->has_ranking = false;
}

static void zhiyin_rebuild_symbols_utf8(ZhiyinIBusEngine *self) {
    self->symbols_utf8[0] = '\0';
    size_t pos = 0;
    for (size_t i = 0; i < self->sym_count; ++i) {
        char k = self->raw_keys[i];
        const char *sym = zy_dachen_symbol(k);
        if (sym) {
            size_t slen = strlen(sym);
            if (pos + slen < sizeof(self->symbols_utf8)) {
                memcpy(self->symbols_utf8 + pos, sym, slen);
                pos += slen;
            }
        } else if (k != '\0' && pos + 1 < sizeof(self->symbols_utf8)) {
            /* Mixed composition literal (Shift+letter, '_', ':') */
            self->symbols_utf8[pos++] = k;
        }
    }
    self->symbols_utf8[pos] = '\0';
}

static void zhiyin_show_preedit(ZhiyinIBusEngine *self, const char *text) {
    if (!text || !text[0]) {
        IBusText *empty = ibus_text_new_from_string("");
        ibus_engine_update_preedit_text(IBUS_ENGINE(self), empty, 0, FALSE);
        ibus_engine_hide_preedit_text(IBUS_ENGINE(self));
        return;
    }
    guint nchars = (guint)zy_utf8_char_count(text);
    IBusText *t = ibus_text_new_from_string(text);
    ibus_text_append_attribute(t, IBUS_ATTR_TYPE_UNDERLINE, IBUS_ATTR_UNDERLINE_SINGLE, 0, nchars);
    ibus_engine_update_preedit_text(IBUS_ENGINE(self), t, nchars, TRUE);
}

static void zhiyin_clear(ZhiyinIBusEngine *self) {
    zy_worker_cancel_pending_ranks();
    self->in_english = false;
    self->english_word[0] = '\0';
    self->english_case = 0;
    self->sym_count = 0;
    self->raw_keys[0] = '\0';
    self->symbols_utf8[0] = '\0';
    zhiyin_free_candidates(self);
    ibus_lookup_table_clear(self->table);
    ibus_engine_hide_preedit_text(IBUS_ENGINE(self));
    ibus_engine_hide_lookup_table(IBUS_ENGINE(self));
    ibus_engine_hide_auxiliary_text(IBUS_ENGINE(self));
}

static void zhiyin_insert_text(ZhiyinIBusEngine *self, const char *text) {
    IBusText *empty = ibus_text_new_from_string("");
    ibus_engine_update_preedit_text(IBUS_ENGINE(self), empty, 0, FALSE);
    IBusText *out = ibus_text_new_from_string(text);
    ibus_engine_commit_text(IBUS_ENGINE(self), out);
    self->deleted_since_insert = 0;
}

static void zhiyin_read_context(ZhiyinIBusEngine *self) {
    int32_t deleted = self->deleted_since_insert;
    IBusEngine *eng = IBUS_ENGINE(self);
    if (!(eng->client_capabilities & IBUS_CAP_SURROUNDING_TEXT)) {
        /* Surrounding text unavailable: do NOT wipe engine context (H1). */
        return;
    }
    IBusText *text = NULL;
    guint cursor = 0;
    guint anchor = 0;
    ibus_engine_get_surrounding_text(eng, &text, &cursor, &anchor);
    if (!text) {
        return;
    }
    const char *whole = ibus_text_get_text(text);
    if (!whole) {
        return;
    }
    guint start_c = cursor < anchor ? cursor : anchor;
    guint end_c = cursor > anchor ? cursor : anchor;

    size_t start_b = zy_utf8_offset_for_chars(whole, start_c);
    size_t end_b = zy_utf8_offset_for_chars(whole, end_c);

    char before[ZY_CONTEXT_CHARS * 4 + 1];
    char after[ZY_CONTEXT_AFTER_CHARS * 4 + 1];
    bool truncated = false;
    zy_utf8_tail_slice(whole, start_b, ZY_CONTEXT_CHARS, before, sizeof(before), &truncated);
    zy_utf8_head_slice(whole + end_b, ZY_CONTEXT_AFTER_CHARS, after, sizeof(after));

    self->deleted_since_insert = 0;
    zy_worker_post_set_context(before, after[0] ? after : NULL, deleted, truncated ? 1 : 0);
}

static void zhiyin_show_table(ZhiyinIBusEngine *self) {
    if (self->sym_count == 0) {
        ibus_engine_hide_lookup_table(IBUS_ENGINE(self));
        ibus_engine_hide_auxiliary_text(IBUS_ENGINE(self));
        return;
    }
    if (self->cand_count > 0) {
        ibus_engine_update_lookup_table(IBUS_ENGINE(self), self->table, TRUE);
        guint pos = ibus_lookup_table_get_cursor_pos(self->table);
        guint pages = (guint)((self->cand_count - 1) / ZY_PAGE_SIZE + 1);
        guint page = pos / ZY_PAGE_SIZE + 1;
        char aux[64];
        if (self->degraded) {
            snprintf(aux, sizeof(aux), "%u/%u (詞庫)", page, pages);
        } else {
            snprintf(aux, sizeof(aux), "%u/%u", page, pages);
        }
        ibus_engine_update_auxiliary_text(IBUS_ENGINE(self), ibus_text_new_from_string(aux), TRUE);
    } else {
        ibus_engine_hide_lookup_table(IBUS_ENGINE(self));
        const char *status = self->has_ranking
            ? "沒有符合的詞"
            : "知音引擎載入中…（Enter 送出注音）";
        ibus_engine_update_auxiliary_text(IBUS_ENGINE(self), ibus_text_new_from_string(status), TRUE);
    }
}

static void zhiyin_rank_and_refresh(ZhiyinIBusEngine *self) {
    zhiyin_rebuild_symbols_utf8(self);
    zhiyin_show_preedit(self, self->symbols_utf8);

    ZyRankSnapshot *snap = zy_worker_rank_sync(self->symbols_utf8, self->raw_keys, ZY_RANK_TIMEOUT_MS);
    if (snap) {
        zhiyin_free_candidates(self);
        self->has_ranking = (snap->status == ZY_OK || snap->status == ZY_ERR_DEGRADED);
        self->degraded = snap->degraded;
        for (size_t i = 0; i < snap->count && self->cand_count < ZY_MAX_CANDIDATES; ++i) {
            if (!snap->candidates[i]) continue;
            self->candidates[self->cand_count++] = snap->candidates[i];
            snap->candidates[i] = NULL;
        }
        zy_rank_snapshot_free(snap);

        ibus_lookup_table_clear(self->table);
        for (size_t i = 0; i < self->cand_count; ++i) {
            ibus_lookup_table_append_candidate(self->table, ibus_text_new_from_string(self->candidates[i]));
        }
        ibus_lookup_table_set_cursor_pos(self->table, 0);
    }
    /* On timeout (snap == NULL), preserve previous candidates per RFC 7.3. */
    zhiyin_show_table(self);
}

static void zhiyin_move_cursor(ZhiyinIBusEngine *self, int step) {
    if (self->cand_count == 0) return;
    int pos = (int)ibus_lookup_table_get_cursor_pos(self->table);
    int n = (int)self->cand_count;
    pos = (pos + step) % n;
    if (pos < 0) pos += n;
    ibus_lookup_table_set_cursor_pos(self->table, (guint)pos);
    zhiyin_show_table(self);
}

static void zhiyin_turn_page(ZhiyinIBusEngine *self, int step) {
    if (self->cand_count == 0) return;
    int pages = (int)((self->cand_count - 1) / ZY_PAGE_SIZE + 1);
    int cur_page = (int)(ibus_lookup_table_get_cursor_pos(self->table) / ZY_PAGE_SIZE);
    int next_page = (cur_page + step) % pages;
    if (next_page < 0) next_page += pages;
    ibus_lookup_table_set_cursor_pos(self->table, (guint)(next_page * ZY_PAGE_SIZE));
    zhiyin_show_table(self);
}

static void zhiyin_commit_candidate(ZhiyinIBusEngine *self, int on_page, bool strict) {
    if (self->sym_count == 0) return;
    if (!self->has_ranking) {
        zhiyin_rank_and_refresh(self);
    }
    guint pos = ibus_lookup_table_get_cursor_pos(self->table);
    size_t global_idx = (on_page < 0)
        ? (size_t)pos
        : (size_t)((pos / ZY_PAGE_SIZE) * ZY_PAGE_SIZE + (guint)on_page);

    if (!self->has_ranking || global_idx >= self->cand_count) {
        if (self->has_ranking && strict) {
            zhiyin_show_table(self);
            return;
        }
        zhiyin_insert_text(self, self->symbols_utf8);
        zy_worker_post_commit_text(self->symbols_utf8);
        zhiyin_clear(self);
        return;
    }

    char *word = zy_strdup_or_null(self->candidates[global_idx]);
    char *syms = zy_strdup_or_null(self->symbols_utf8);
    zhiyin_insert_text(self, word);
    zy_worker_post_commit(word, global_idx > 0 ? syms : NULL);
    free(word);
    free(syms);
    zhiyin_clear(self);
}

static void zhiyin_mark_english(ZhiyinIBusEngine *self, const char *word) {
    self->in_english = true;
    snprintf(self->english_word, sizeof(self->english_word), "%s", word);
    char forms[3][ZY_MAX_ENGLISH];
    size_t n = zy_english_forms(self->english_word, forms);
    const char *shown = forms[self->english_case % n];
    ibus_engine_hide_lookup_table(IBUS_ENGINE(self));
    ibus_engine_hide_auxiliary_text(IBUS_ENGINE(self));
    zhiyin_show_preedit(self, shown);
}

static void zhiyin_finish_english(ZhiyinIBusEngine *self) {
    if (!self->in_english) return;
    char forms[3][ZY_MAX_ENGLISH];
    size_t n = zy_english_forms(self->english_word, forms);
    char word[ZY_MAX_ENGLISH];
    snprintf(word, sizeof(word), "%s", forms[self->english_case % n]);
    self->in_english = false;
    self->english_word[0] = '\0';
    self->english_case = 0;
    zhiyin_insert_text(self, word);
    zy_worker_post_commit_english(word);
}

static void zhiyin_finish_all(ZhiyinIBusEngine *self) {
    if (self->sym_count > 0) {
        zhiyin_commit_candidate(self, -1, false);
    }
    zhiyin_finish_english(self);
}

static gboolean zhiyin_end_flash_cb(gpointer data) {
    ZhiyinIBusEngine *self = ZHIYIN_IBUS_ENGINE(data);
    self->flash_timer_id = 0;
    if (self->sym_count == 0 && !self->in_english) {
        ibus_engine_hide_auxiliary_text(IBUS_ENGINE(self));
    }
    return G_SOURCE_REMOVE;
}

static void zhiyin_flash_mode(ZhiyinIBusEngine *self) {
    const char *label = g_bypass_english ? "英" : "中";
    ibus_engine_update_auxiliary_text(IBUS_ENGINE(self), ibus_text_new_from_string(label), TRUE);
    if (self->flash_timer_id != 0) {
        g_source_remove(self->flash_timer_id);
    }
    self->flash_timer_id = g_timeout_add(700, zhiyin_end_flash_cb, self);
}

static void zhiyin_register_properties(ZhiyinIBusEngine *self) {
    if (self->props) {
        g_clear_object(&self->props);
    }
    self->props = ibus_prop_list_new();
    g_object_ref_sink(self->props);

    IBusProperty *p1 = ibus_property_new(
        "english_until_enter",
        PROP_TYPE_TOGGLE,
        ibus_text_new_from_string("英文直到按 Enter 才結束"),
        NULL,
        ibus_text_new_from_string("英文直到按 Enter 才結束"),
        TRUE, TRUE,
        g_settings.english_until_enter ? PROP_STATE_CHECKED : PROP_STATE_UNCHECKED,
        NULL
    );
    IBusProperty *p2 = ibus_property_new(
        "shift_toggles",
        PROP_TYPE_TOGGLE,
        ibus_text_new_from_string("單按 Shift 切換中英"),
        NULL,
        ibus_text_new_from_string("單按 Shift 切換中英"),
        TRUE, TRUE,
        g_settings.shift_toggles ? PROP_STATE_CHECKED : PROP_STATE_UNCHECKED,
        NULL
    );
    ibus_prop_list_append(self->props, p1);
    ibus_prop_list_append(self->props, p2);
    ibus_engine_register_properties(IBUS_ENGINE(self), self->props);
}

/* ============================================================================
 * IBusEngine virtual method overrides
 * ============================================================================ */

static void zhiyin_ibus_enable(IBusEngine *engine) {
    IBusText *text = NULL;
    guint cursor = 0, anchor = 0;
    ibus_engine_get_surrounding_text(engine, &text, &cursor, &anchor);
}

static void zhiyin_ibus_focus_in(IBusEngine *engine) {
    ZhiyinIBusEngine *self = ZHIYIN_IBUS_ENGINE(engine);
    zhiyin_register_properties(self);
}

static void zhiyin_ibus_focus_out(IBusEngine *engine) {
    ZhiyinIBusEngine *self = ZHIYIN_IBUS_ENGINE(engine);
    zhiyin_finish_all(self);
    zy_worker_post_save_if_dirty();
}

static void zhiyin_ibus_reset(IBusEngine *engine) {
    ZhiyinIBusEngine *self = ZHIYIN_IBUS_ENGINE(engine);
    zhiyin_finish_all(self);
}

static void zhiyin_ibus_disable(IBusEngine *engine) {
    ZhiyinIBusEngine *self = ZHIYIN_IBUS_ENGINE(engine);
    zhiyin_finish_all(self);
    zy_worker_post_save_if_dirty();
}

static void zhiyin_ibus_property_activate(IBusEngine *engine, const gchar *name, guint state) {
    ZhiyinIBusEngine *self = ZHIYIN_IBUS_ENGINE(engine);
    bool checked = (state == PROP_STATE_CHECKED);
    if (strcmp(name, "english_until_enter") == 0) {
        g_settings.english_until_enter = checked;
        zy_settings_save(&g_settings);
        zhiyin_register_properties(self);
    } else if (strcmp(name, "shift_toggles") == 0) {
        g_settings.shift_toggles = checked;
        zy_settings_save(&g_settings);
        if (!checked) g_bypass_english = false;
        zhiyin_register_properties(self);
    }
}

static gboolean zhiyin_pass_to_app(ZhiyinIBusEngine *self, guint keyval) {
    if (keyval == IBUS_KEY_BackSpace || keyval == IBUS_KEY_Delete || keyval == IBUS_KEY_KP_Delete) {
        self->deleted_since_insert += 1;
    }
    return FALSE;
}

static gboolean zhiyin_ibus_process_key_event(
    IBusEngine *engine,
    guint keyval,
    guint keycode,
    guint state
) {
    (void)keycode;
    ZhiyinIBusEngine *self = ZHIYIN_IBUS_ENGINE(engine);

    bool released = (state & IBUS_RELEASE_MASK) != 0;
    bool is_shift = (keyval == IBUS_KEY_Shift_L || keyval == IBUS_KEY_Shift_R);
    guint non_shift_mods = IBUS_CONTROL_MASK | IBUS_MOD1_MASK | IBUS_SUPER_MASK;

    if (is_shift || released) {
        if (is_shift && !released) {
            bool already = (state & IBUS_SHIFT_MASK) != 0;
            self->shift_alone = !already && ((state & non_shift_mods) == 0);
            self->shift_down_ms = zy_monotonic_ms();
        } else if (is_shift && released) {
            if (self->shift_alone && g_settings.shift_toggles &&
                (zy_monotonic_ms() - self->shift_down_ms) < 1000) {
                zhiyin_finish_all(self);
                g_bypass_english = !g_bypass_english;
                zhiyin_flash_mode(self);
            }
            self->shift_alone = false;
        }
        return FALSE;
    }

    self->shift_alone = false;
    bool shift = (state & IBUS_SHIFT_MASK) != 0;
    bool alt = (state & IBUS_MOD1_MASK) != 0;
    bool ctrl = (state & IBUS_CONTROL_MASK) != 0;
    bool super = (state & IBUS_SUPER_MASK) != 0;

    /* Alt+Backspace when not composing: undo last committed word in engine */
    if (alt && !ctrl && !super && keyval == IBUS_KEY_BackSpace &&
        self->sym_count == 0 && !self->in_english) {
        char *undone = zy_worker_undo_sync(ZY_RANK_TIMEOUT_MS);
        if (undone && undone[0]) {
            char msg[128];
            snprintf(msg, sizeof(msg), "已復原：%s", undone);
            ibus_engine_update_auxiliary_text(engine, ibus_text_new_from_string(msg), TRUE);
            if (self->flash_timer_id != 0) g_source_remove(self->flash_timer_id);
            self->flash_timer_id = g_timeout_add(900, zhiyin_end_flash_cb, self);
            free(undone);
            return TRUE;
        }
        free(undone);
        return FALSE;
    }

    if (ctrl || alt || super) {
        zhiyin_finish_all(self);
        return zhiyin_pass_to_app(self, keyval);
    }

    if ((state & IBUS_LOCK_MASK) || g_bypass_english) {
        zhiyin_finish_all(self);
        return zhiyin_pass_to_app(self, keyval);
    }

    gunichar uch = ibus_keyval_to_unicode(keyval);
    char ch = (uch >= 0x20 && uch <= 0x7E) ? (char)uch : '\0';
    bool app_behind = false;

    /* English word mode */
    if (self->in_english) {
        if (keyval == IBUS_KEY_BackSpace) {
            size_t len = strlen(self->english_word);
            if (shift || len <= 1) {
                zhiyin_clear(self);
            } else {
                self->english_word[len - 1] = '\0';
                zhiyin_mark_english(self, self->english_word);
            }
            return TRUE;
        }
        if (keyval == IBUS_KEY_Return || keyval == IBUS_KEY_KP_Enter || keyval == IBUS_KEY_Escape) {
            zhiyin_finish_english(self);
            return TRUE;
        }
        if (keyval == IBUS_KEY_Tab || keyval == IBUS_KEY_ISO_Left_Tab) {
            char forms[3][ZY_MAX_ENGLISH];
            size_t count = zy_english_forms(self->english_word, forms);
            self->english_case = (self->english_case + (shift ? count - 1 : 1)) % count;
            zhiyin_mark_english(self, self->english_word);
            return TRUE;
        }
        bool accept_eng = (ch && isalnum((unsigned char)ch)) ||
                          (g_settings.english_until_enter && ch >= ' ' && ch <= '~');
        if (accept_eng) {
            size_t len = strlen(self->english_word);
            if (len + 1 < sizeof(self->english_word)) {
                self->english_word[len] = ch;
                self->english_word[len + 1] = '\0';
                zhiyin_mark_english(self, self->english_word);
            }
            return TRUE;
        }
        zhiyin_finish_english(self);
        app_behind = true;
    }

    /* Shift + ASCII letter:
     * - Inside active Zhuyin composition, append exact Shift-cased letter to
     *   the unified buffer for mixed code-switching (matches macOS).
     * - Outside composition, start standalone Shift-English word mode. */
    if (shift && ch && isalpha((unsigned char)ch)) {
        if (self->sym_count > 0) {
            if (self->sym_count < ZY_MAX_SYMBOLS) {
                self->raw_keys[self->sym_count++] = ch;
                self->raw_keys[self->sym_count] = '\0';
                zhiyin_rank_and_refresh(self);
            }
            return TRUE;
        }
        if (!app_behind) {
            zhiyin_read_context(self);
        }
        self->english_case = 0;
        char init[2] = { ch, '\0' };
        zhiyin_mark_english(self, init);
        return TRUE;
    }

    /* Technical symbols ('_', and ':' after a space in raw_keys) stay inside
     * the unified composition buffer for mixed code-switching (matches macOS). */
    if (self->sym_count > 0 && ch &&
        (ch == '_' || (ch == ':' && strchr(self->raw_keys, ' ') != NULL))) {
        if (self->sym_count < ZY_MAX_SYMBOLS) {
            self->raw_keys[self->sym_count++] = ch;
            self->raw_keys[self->sym_count] = '\0';
            zhiyin_rank_and_refresh(self);
        }
        return TRUE;
    }

    /* Active Zhuyin composition keybindings */
    if (self->sym_count > 0) {
        if (keyval == IBUS_KEY_Return || keyval == IBUS_KEY_KP_Enter) {
            zhiyin_commit_candidate(self, -1, true);
            return TRUE;
        }
        if (keyval == IBUS_KEY_BackSpace) {
            if (shift) {
                zhiyin_clear(self);
            } else {
                self->sym_count--;
                self->raw_keys[self->sym_count] = '\0';
                if (self->sym_count > 0) {
                    zhiyin_rank_and_refresh(self);
                } else {
                    zhiyin_clear(self);
                }
            }
            return TRUE;
        }
        if (keyval == IBUS_KEY_Escape) {
            zhiyin_clear(self);
            return TRUE;
        }
        if (keyval == IBUS_KEY_Tab || keyval == IBUS_KEY_Down) {
            zhiyin_move_cursor(self, shift ? -1 : 1);
            return TRUE;
        }
        if (keyval == IBUS_KEY_ISO_Left_Tab || keyval == IBUS_KEY_Up) {
            zhiyin_move_cursor(self, -1);
            return TRUE;
        }
        if (keyval == IBUS_KEY_Right || keyval == IBUS_KEY_Page_Down) {
            zhiyin_turn_page(self, 1);
            return TRUE;
        }
        if (keyval == IBUS_KEY_Left || keyval == IBUS_KEY_Page_Up) {
            zhiyin_turn_page(self, -1);
            return TRUE;
        }
        int sidx = ch ? zy_shift_digit_index(ch) : -1;
        if (sidx >= 0) {
            zhiyin_commit_candidate(self, sidx, true);
            return TRUE;
        }
    }

    /* Numeric keypad passes straight through */
    if (keyval >= IBUS_KEY_KP_Space && keyval <= IBUS_KEY_KP_9) {
        if (self->sym_count > 0) {
            zhiyin_commit_candidate(self, -1, false);
        }
        return zhiyin_pass_to_app(self, keyval);
    }

    /* Chinese punctuation */
    const char *punct = ch ? zy_punctuation_for_char(ch) : NULL;
    if (punct) {
        if (self->sym_count > 0) {
            zhiyin_commit_candidate(self, -1, false);
        }
        zhiyin_insert_text(self, punct);
        zy_worker_post_commit_text(punct);
        return TRUE;
    }

    /* Dachen Zhuyin symbol */
    const char *sym = (!shift && ch) ? zy_dachen_symbol(ch) : NULL;
    if (sym) {
        if (self->sym_count == 0) {
            if (zy_is_tone_key(ch)) {
                return FALSE; /* lone space or 3/4/6/7 passes through */
            }
            if (!app_behind) {
                zhiyin_read_context(self);
            }
        }
        if (self->sym_count >= ZY_MAX_SYMBOLS) {
            return TRUE;
        }
        self->raw_keys[self->sym_count++] = ch;
        self->raw_keys[self->sym_count] = '\0';
        zhiyin_rank_and_refresh(self);
        return TRUE;
    }

    if (self->sym_count > 0) {
        zhiyin_commit_candidate(self, -1, false);
    }
    return zhiyin_pass_to_app(self, keyval);
}

static void zhiyin_ibus_engine_finalize(GObject *obj) {
    ZhiyinIBusEngine *self = ZHIYIN_IBUS_ENGINE(obj);
    if (self->flash_timer_id != 0) {
        g_source_remove(self->flash_timer_id);
        self->flash_timer_id = 0;
    }
    zhiyin_free_candidates(self);
    g_clear_object(&self->table);
    g_clear_object(&self->props);
    G_OBJECT_CLASS(zhiyin_ibus_engine_parent_class)->finalize(obj);
}

static void zhiyin_ibus_engine_class_init(ZhiyinIBusEngineClass *klass) {
    GObjectClass *obj_class = G_OBJECT_CLASS(klass);
    obj_class->finalize = zhiyin_ibus_engine_finalize;

    IBusEngineClass *eng_class = IBUS_ENGINE_CLASS(klass);
    eng_class->enable = zhiyin_ibus_enable;
    eng_class->disable = zhiyin_ibus_disable;
    eng_class->focus_in = zhiyin_ibus_focus_in;
    eng_class->focus_out = zhiyin_ibus_focus_out;
    eng_class->reset = zhiyin_ibus_reset;
    eng_class->property_activate = zhiyin_ibus_property_activate;
    eng_class->process_key_event = zhiyin_ibus_process_key_event;
}

static void zhiyin_ibus_engine_init(ZhiyinIBusEngine *self) {
    self->table = ibus_lookup_table_new(ZY_PAGE_SIZE, 0, TRUE, TRUE);
    g_object_ref_sink(self->table);
    ibus_lookup_table_set_orientation(self->table, IBUS_ORIENTATION_VERTICAL);
    for (guint i = 0; i < ZY_PAGE_SIZE; ++i) {
        char label[16];
        snprintf(label, sizeof(label), "\xE2\x87\xA7%u", i + 1); /* ⇧1..⇧4 */
        ibus_lookup_table_set_label(self->table, i, ibus_text_new_from_string(label));
    }
}

/* ============================================================================
 * Main Entry Point
 * ============================================================================ */

static void on_ibus_disconnected(IBusBus *bus, gpointer user_data) {
    (void)bus;
    (void)user_data;
    ibus_quit();
}

int main(int argc, char **argv) {
    bool by_ibus = false;
    const char *data_dir = NULL;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--ibus") == 0) {
            by_ibus = true;
        } else if (strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc) {
            data_dir = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("Usage: %s [--ibus] [--data-dir DIR]\n", argv[0]);
            return 0;
        }
    }

    ibus_init();
    zy_worker_start(data_dir);
    zy_settings_load(&g_settings);

    IBusBus *bus = ibus_bus_new();
    if (!ibus_bus_is_connected(bus)) {
        fprintf(stderr, "zhiyin: not connected to ibus-daemon\n");
        zy_worker_stop();
        g_object_unref(bus);
        return 1;
    }

    g_signal_connect(bus, "disconnected", G_CALLBACK(on_ibus_disconnected), NULL);

    IBusFactory *factory = ibus_factory_new(ibus_bus_get_connection(bus));
    ibus_factory_add_engine(factory, "zhiyin", ZHIYIN_TYPE_IBUS_ENGINE);

    if (by_ibus) {
        ibus_bus_request_name(bus, "org.freedesktop.IBus.Zhiyin", 0);
    } else {
        IBusComponent *comp = ibus_component_new(
            "org.freedesktop.IBus.Zhiyin",
            "知音 (Zhiyin Native)",
            "1.0.0",
            "MIT",
            "zhiyin",
            "https://github.com/mtmatt/zhiyin",
            "",
            "zhiyin"
        );
        ibus_component_add_engine(
            comp,
            ibus_engine_desc_new(
                "zhiyin",
                "知音",
                "知音：每個字只打第一個注音，依前後文排序（原生引擎）",
                "zh_TW",
                "MIT",
                "zhiyin",
                "/opt/zhiyin/share/zhiyin/zhiyin.png",
                "us"
            )
        );
        ibus_bus_register_component(bus, comp);
        g_object_unref(comp);
    }

    ibus_main();

    g_object_unref(factory);
    g_object_unref(bus);
    zy_worker_stop();
    return 0;
}
