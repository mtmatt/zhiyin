/*
 * Shared Dachen Zhuyin keymap, punctuation, UTF-8 helpers, and runtime path
 * discovery for Zhiyin v1.0 native Linux frontends (IBus, Fcitx5, smoke_test).
 *
 * Pure C11 / C++17 compatible, zero Python, zero external dependencies.
 */

#ifndef ZHIYIN_LINUX_DACHEN_H
#define ZHIYIN_LINUX_DACHEN_H

#include <ctype.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if (defined(__linux__) && defined(_GNU_SOURCE)) || \
    (defined(__APPLE__) && (!defined(_POSIX_C_SOURCE) || defined(_DARWIN_C_SOURCE)))
#include <dlfcn.h>
#define ZY_HAVE_DLADDR 1
#else
#define ZY_HAVE_DLADDR 0
#endif

#ifdef __cplusplus
#define ZY_INLINE inline
extern "C" {
#else
#define ZY_INLINE static inline
#endif

#define ZY_PAGE_SIZE 4
#define ZY_MAX_SYMBOLS 120
#define ZY_CONTEXT_CHARS 200
#define ZY_CONTEXT_AFTER_CHARS 10
#define ZY_RANK_TIMEOUT_MS 800
#define ZY_PATH_MAX 4096

/* Returns UTF-8 Zhuyin symbol for a Dachen ASCII key, or NULL if unmapped. */
ZY_INLINE const char *zy_dachen_symbol(char ch) {
    switch (ch) {
        case '1': return "\xE3\x84\x85"; /* ㄅ */
        case 'q': return "\xE3\x84\x86"; /* ㄆ */
        case 'a': return "\xE3\x84\x87"; /* ㄇ */
        case 'z': return "\xE3\x84\x88"; /* ㄈ */
        case '2': return "\xE3\x84\x89"; /* ㄉ */
        case 'w': return "\xE3\x84\x8A"; /* ㄊ */
        case 's': return "\xE3\x84\x8B"; /* ㄋ */
        case 'x': return "\xE3\x84\x8C"; /* ㄌ */
        case '3': return "\xCB\x87";     /* ˇ */
        case 'e': return "\xE3\x84\x8D"; /* ㄍ */
        case 'd': return "\xE3\x84\x8E"; /* ㄎ */
        case 'c': return "\xE3\x84\x8F"; /* ㄏ */
        case '4': return "\xCB\x8B";     /* ˋ */
        case 'r': return "\xE3\x84\x90"; /* ㄐ */
        case 'f': return "\xE3\x84\x91"; /* ㄑ */
        case 'v': return "\xE3\x84\x92"; /* ㄒ */
        case '5': return "\xE3\x84\x93"; /* ㄓ */
        case 't': return "\xE3\x84\x94"; /* ㄔ */
        case 'g': return "\xE3\x84\x95"; /* ㄕ */
        case 'b': return "\xE3\x84\x96"; /* ㄖ */
        case '6': return "\xCB\x8A";     /* ˊ */
        case 'y': return "\xE3\x84\x97"; /* ㄗ */
        case 'h': return "\xE3\x84\x98"; /* ㄘ */
        case 'n': return "\xE3\x84\x99"; /* ㄙ */
        case '7': return "\xCB\x99";     /* ˙ */
        case 'u': return "\xE3\x84\xA7"; /* ㄧ */
        case 'j': return "\xE3\x84\xA8"; /* ㄨ */
        case 'm': return "\xE3\x84\xA9"; /* ㄩ */
        case '8': return "\xE3\x84\x9A"; /* ㄚ */
        case 'i': return "\xE3\x84\x9B"; /* ㄛ */
        case 'k': return "\xE3\x84\x9C"; /* ㄜ */
        case ',': return "\xE3\x84\x9D"; /* ㄝ */
        case '9': return "\xE3\x84\x9E"; /* ㄞ */
        case 'o': return "\xE3\x84\x9F"; /* ㄟ */
        case 'l': return "\xE3\x84\xA0"; /* ㄠ */
        case '.': return "\xE3\x84\xA1"; /* ㄡ */
        case '0': return "\xE3\x84\xA2"; /* ㄢ */
        case 'p': return "\xE3\x84\xA3"; /* ㄣ */
        case ';': return "\xE3\x84\xA4"; /* ㄤ */
        case '/': return "\xE3\x84\xA5"; /* ㄥ */
        case '-': return "\xE3\x84\xA6"; /* ㄦ */
        case ' ': return "\xCB\x89";     /* ˉ */
        default:  return NULL;
    }
}

/* True if the ASCII key produces a Zhuyin tone mark (space, 3, 4, 6, 7). */
ZY_INLINE bool zy_is_tone_key(char ch) {
    return ch == ' ' || ch == '3' || ch == '4' || ch == '6' || ch == '7';
}

/* Chinese punctuation table matching macOS and IBus/PIME keybindings. */
ZY_INLINE const char *zy_punctuation_for_char(char ch) {
    switch (ch) {
        case '<':  return "\xEF\xBC\x8C"; /* ， */
        case '>':  return "\xE3\x80\x82"; /* 。 */
        case '?':  return "\xEF\xBC\x9F"; /* ？ */
        case ':':  return "\xEF\xBC\x9A"; /* ： */
        case '"':  return "\xE3\x80\x81"; /* 、 */
        case '!':  return "\xEF\xBC\x81"; /* ！ */
        case '[':  return "\xE3\x80\x8C"; /* 「 */
        case ']':  return "\xE3\x80\x8D"; /* 」 */
        case '{':  return "\xE3\x80\x8E"; /* 『 */
        case '}':  return "\xE3\x80\x8F"; /* 』 */
        case '\\': return "\xE3\x80\x81"; /* 、 */
        default:   return NULL;
    }
}

/* Shift+1..4 selection index (0..3), or -1 if not a shift-digit key. */
ZY_INLINE int zy_shift_digit_index(char ch) {
    switch (ch) {
        case '!': return 0;
        case '@': return 1;
        case '#': return 2;
        case '$': return 3;
        default:  return -1;
    }
}

/* Count UTF-8 code points in a NUL-terminated string. */
ZY_INLINE size_t zy_utf8_char_count(const char *s) {
    size_t count = 0;
    if (!s) return 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        if ((*p & 0xC0u) != 0x80u) {
            ++count;
        }
    }
    return count;
}

/* Byte offset of the n-th UTF-8 code point in `s` (clamped to strlen(s)). */
ZY_INLINE size_t zy_utf8_offset_for_chars(const char *s, size_t n_chars) {
    if (!s) return 0;
    const unsigned char *p = (const unsigned char *)s;
    size_t seen = 0;
    while (*p) {
        if ((*p & 0xC0u) != 0x80u) {
            if (seen == n_chars) {
                return (size_t)(p - (const unsigned char *)s);
            }
            ++seen;
        }
        ++p;
    }
    return (size_t)(p - (const unsigned char *)s);
}

/* Copy at most the last `max_chars` UTF-8 code points of `src[0..src_len)`
 * into `dst[0..dst_cap)`. Sets `*was_truncated` if `src` had more chars. */
ZY_INLINE void zy_utf8_tail_slice(
    const char *src,
    size_t src_len,
    size_t max_chars,
    char *dst,
    size_t dst_cap,
    bool *was_truncated
) {
    if (was_truncated) *was_truncated = false;
    if (!dst || dst_cap == 0) return;
    dst[0] = '\0';
    if (!src || src_len == 0 || max_chars == 0) return;

    size_t total_chars = 0;
    for (size_t i = 0; i < src_len; ++i) {
        if (((unsigned char)src[i] & 0xC0u) != 0x80u) {
            ++total_chars;
        }
    }

    size_t skip = 0;
    if (total_chars > max_chars) {
        skip = total_chars - max_chars;
        if (was_truncated) *was_truncated = true;
    }

    size_t start_byte = 0;
    size_t seen = 0;
    while (start_byte < src_len) {
        if (((unsigned char)src[start_byte] & 0xC0u) != 0x80u) {
            if (seen == skip) break;
            ++seen;
        }
        ++start_byte;
    }

    size_t copy_len = src_len - start_byte;
    if (copy_len >= dst_cap) {
        copy_len = dst_cap - 1;
        /* Back up to a valid UTF-8 code point boundary */
        while (copy_len > 0 && (((unsigned char)src[start_byte + copy_len] & 0xC0u) == 0x80u)) {
            --copy_len;
        }
    }
    memcpy(dst, src + start_byte, copy_len);
    dst[copy_len] = '\0';
}

/* Copy at most the first `max_chars` UTF-8 code points of `src` into `dst`. */
ZY_INLINE void zy_utf8_head_slice(
    const char *src,
    size_t max_chars,
    char *dst,
    size_t dst_cap
) {
    if (!dst || dst_cap == 0) return;
    dst[0] = '\0';
    if (!src || max_chars == 0) return;

    size_t end_byte = zy_utf8_offset_for_chars(src, max_chars);
    if (end_byte >= dst_cap) {
        end_byte = dst_cap - 1;
        while (end_byte > 0 && (((unsigned char)src[end_byte] & 0xC0u) == 0x80u)) {
            --end_byte;
        }
    }
    memcpy(dst, src, end_byte);
    dst[end_byte] = '\0';
}

ZY_INLINE bool zy_file_exists(const char *path) {
    struct stat st;
    return path && path[0] != '\0' && stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

ZY_INLINE bool zy_dir_exists(const char *path) {
    struct stat st;
    return path && path[0] != '\0' && stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

/* Recursively create directories (equivalent to `mkdir -p`). */
ZY_INLINE void zy_mkdir_p(const char *dir, mode_t mode) {
    if (!dir || !dir[0]) return;
    char tmp[ZY_PATH_MAX];
    size_t len = strlen(dir);
    if (len >= sizeof(tmp)) return;
    memcpy(tmp, dir, len + 1);
    while (len > 1 && tmp[len - 1] == '/') {
        tmp[--len] = '\0';
    }
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/') {
            *p = '\0';
            (void)mkdir(tmp, mode);
            *p = '/';
        }
    }
    (void)mkdir(tmp, mode);
}

/* Strictly parse a boolean field `"key": true|false` from a JSON object.
 * Skips quoted string values (handling backslash escapes) and never matches
 * substring keys or values inside unrelated strings. Returns true if found. */
ZY_INLINE bool zy_json_parse_bool_field(const char *json, const char *key, bool *out_val) {
    if (!json || !key || !out_val) return false;
    size_t key_len = strlen(key);
    const char *p = json;
    while (*p) {
        if (*p != '"') {
            ++p;
            continue;
        }
        const char *str_start = ++p;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) {
                p += 2;
            } else {
                ++p;
            }
        }
        if (*p != '"') break;
        size_t str_len = (size_t)(p - str_start);
        ++p; /* skip closing quote */

        const char *q = p;
        while (*q && isspace((unsigned char)*q)) ++q;
        if (*q != ':') {
            /* Not an object key; keep scanning from after the string. */
            continue;
        }
        ++q; /* skip ':' */
        while (*q && isspace((unsigned char)*q)) ++q;

        if (str_len == key_len && memcmp(str_start, key, key_len) == 0) {
            if (strncmp(q, "true", 4) == 0 &&
                (q[4] == '\0' || q[4] == ',' || q[4] == '}' || isspace((unsigned char)q[4]))) {
                *out_val = true;
                return true;
            }
            if (strncmp(q, "false", 5) == 0 &&
                (q[5] == '\0' || q[5] == ',' || q[5] == '}' || isspace((unsigned char)q[5]))) {
                *out_val = false;
                return true;
            }
            return false;
        }
        p = q;
    }
    return false;
}

/* Probe up to 4 parent directories from a module/executable path for a prefix
 * containing `data/` or `share/zhiyin/packs/`. */
ZY_INLINE bool zy_linux_probe_prefix_from_path(const char *module_path, char *out, size_t cap) {
    if (!module_path || !module_path[0] || !out || cap == 0) return false;
    char dir[ZY_PATH_MAX];
    snprintf(dir, sizeof(dir), "%s", module_path);

    for (int depth = 0; depth < 4; ++depth) {
        char *slash = strrchr(dir, '/');
        if (!slash) break;
        if (slash == dir) {
            dir[1] = '\0';
        } else {
            *slash = '\0';
        }
        char probe[ZY_PATH_MAX];
        snprintf(probe, sizeof(probe), "%s/data", dir);
        if (zy_dir_exists(probe)) {
            snprintf(out, cap, "%s", dir);
            return true;
        }
        snprintf(probe, sizeof(probe), "%s/share/zhiyin/packs", dir);
        if (zy_dir_exists(probe)) {
            snprintf(out, cap, "%s", dir);
            return true;
        }
        if (dir[0] == '/' && dir[1] == '\0') break;
    }
    return false;
}

/* Detect runtime prefix relative to the loaded shared object (`dladdr`) or
 * executable (`/proc/self/exe`) before falling back to `/opt/zhiyin`. */
ZY_INLINE void zy_linux_detect_prefix(char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';

    const char *env_prefix = getenv("ZHIYIN_PREFIX");
    if (env_prefix && env_prefix[0]) {
        snprintf(out, cap, "%s", env_prefix);
        return;
    }

#if ZY_HAVE_DLADDR
    {
        static const int zy_dachen_dladdr_anchor = 0;
        Dl_info info;
        if (dladdr((const void *)&zy_dachen_dladdr_anchor, &info) != 0 &&
            info.dli_fname && info.dli_fname[0]) {
            if (zy_linux_probe_prefix_from_path(info.dli_fname, out, cap)) {
                return;
            }
        }
    }
#endif

#if defined(__linux__)
    {
        char exe_buf[ZY_PATH_MAX];
        ssize_t n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
        if (n > 0) {
            exe_buf[n] = '\0';
            if (zy_linux_probe_prefix_from_path(exe_buf, out, cap)) {
                return;
            }
        }
    }
#endif

    snprintf(out, cap, "%s", "/opt/zhiyin");
}

typedef struct ZyLinuxPaths {
    char data_dir[ZY_PATH_MAX];
    char lexicon_mmap[ZY_PATH_MAX];
    char ngram_mmap[ZY_PATH_MAX];
    char v03_dir[ZY_PATH_MAX];
    char gguf_path[ZY_PATH_MAX];
    char ple_path[ZY_PATH_MAX];
    char tokenizer_path[ZY_PATH_MAX];
    char builtin_packs_dir[ZY_PATH_MAX];
    char user_dir[ZY_PATH_MAX];
    char personal_path[ZY_PATH_MAX];
    char config_path[ZY_PATH_MAX];
    char user_packs_dir[ZY_PATH_MAX];
    char settings_path[ZY_PATH_MAX];
} ZyLinuxPaths;

/* Resolve standard native Linux runtime paths (installed /opt/zhiyin, relative
 * to executable/shared-object via dladdr or /proc/self/exe, or checkout). */
ZY_INLINE void zy_linux_resolve_paths(ZyLinuxPaths *out, const char *override_data_dir) {
    memset(out, 0, sizeof(*out));

    char prefix[ZY_PATH_MAX];
    zy_linux_detect_prefix(prefix, sizeof(prefix));

    const char *data_env = override_data_dir && override_data_dir[0]
        ? override_data_dir
        : getenv("ZHIYIN_DATA_DIR");

    if (data_env && data_env[0]) {
        snprintf(out->data_dir, sizeof(out->data_dir), "%s", data_env);
    } else {
        char candidate[ZY_PATH_MAX];
        snprintf(candidate, sizeof(candidate), "%s/data", prefix);
        if (zy_dir_exists(candidate)) {
            snprintf(out->data_dir, sizeof(out->data_dir), "%s", candidate);
        } else if (zy_dir_exists("/opt/zhiyin/data")) {
            snprintf(out->data_dir, sizeof(out->data_dir), "%s", "/opt/zhiyin/data");
        } else if (zy_dir_exists("/usr/share/zhiyin/data")) {
            snprintf(out->data_dir, sizeof(out->data_dir), "%s", "/usr/share/zhiyin/data");
        } else {
            snprintf(out->data_dir, sizeof(out->data_dir), "%s", "./data");
        }
    }

    /* Optional native mmap lexicon (ZYLX0001) */
    char probe[ZY_PATH_MAX];
    snprintf(probe, sizeof(probe), "%s/lexicon.zylx", out->data_dir);
    if (zy_file_exists(probe)) {
        snprintf(out->lexicon_mmap, sizeof(out->lexicon_mmap), "%s", probe);
    }

    /* Optional native mmap char n-gram (ZYNG0001) */
    snprintf(probe, sizeof(probe), "%s/corpora/ptt/char3.zyng", out->data_dir);
    if (zy_file_exists(probe)) {
        snprintf(out->ngram_mmap, sizeof(out->ngram_mmap), "%s", probe);
    } else {
        snprintf(probe, sizeof(probe), "%s/ngram.zyng", out->data_dir);
        if (zy_file_exists(probe)) {
            snprintf(out->ngram_mmap, sizeof(out->ngram_mmap), "%s", probe);
        }
    }

    /* v03 ranker models directory */
    snprintf(probe, sizeof(probe), "%s/models/v03", out->data_dir);
    if (zy_dir_exists(probe)) {
        snprintf(out->v03_dir, sizeof(out->v03_dir), "%s", probe);
    }

    /* GGUF LM + interleaved ZYPLE001 sidecar + tokenizer.json */
    const char *gguf_env = getenv("ZHIYIN_GGUF_PATH");
    if (gguf_env && zy_file_exists(gguf_env)) {
        snprintf(out->gguf_path, sizeof(out->gguf_path), "%s", gguf_env);
    } else {
        static const char *const kDefaultModels[] = {
            "zhiyin-2.1-motif-0.1b-q8_0.gguf",
            "zhiyin-2.1-tone-30m-q8_0.gguf",
            NULL
        };
        for (int i = 0; kDefaultModels[i]; ++i) {
            snprintf(probe, sizeof(probe), "%s/models/%s", out->data_dir, kDefaultModels[i]);
            if (zy_file_exists(probe)) {
                snprintf(out->gguf_path, sizeof(out->gguf_path), "%s", probe);
                break;
            }
        }
    }

    const char *ple_env = getenv("ZHIYIN_PLE_PATH");
    if (ple_env && zy_file_exists(ple_env)) {
        snprintf(out->ple_path, sizeof(out->ple_path), "%s", ple_env);
    } else if (out->gguf_path[0] != '\0') {
        /* Derive <stem>.ple_layer0.zyple from <stem>.gguf */
        size_t glen = strlen(out->gguf_path);
        if (glen > 5 && strcmp(out->gguf_path + glen - 5, ".gguf") == 0) {
            snprintf(probe, sizeof(probe), "%.*s.ple_layer0.zyple",
                     (int)(glen - 5), out->gguf_path);
            if (zy_file_exists(probe)) {
                snprintf(out->ple_path, sizeof(out->ple_path), "%s", probe);
            }
        }
    }

    const char *tok_env = getenv("ZHIYIN_TOKENIZER");
    if (tok_env && zy_file_exists(tok_env)) {
        snprintf(out->tokenizer_path, sizeof(out->tokenizer_path), "%s", tok_env);
    } else {
        bool found_tok = false;
        if (out->gguf_path[0] != '\0') {
            size_t glen = strlen(out->gguf_path);
            if (glen > 5 && strcmp(out->gguf_path + glen - 5, ".gguf") == 0) {
                snprintf(probe, sizeof(probe), "%.*s.tokenizer.json",
                         (int)(glen - 5), out->gguf_path);
                if (zy_file_exists(probe)) {
                    snprintf(out->tokenizer_path, sizeof(out->tokenizer_path), "%s", probe);
                    found_tok = true;
                }
            }
        }
        if (!found_tok) {
            snprintf(probe, sizeof(probe), "%s/models/tokenizer.json", out->data_dir);
            if (zy_file_exists(probe)) {
                snprintf(out->tokenizer_path, sizeof(out->tokenizer_path), "%s", probe);
                found_tok = true;
            }
        }
        if (!found_tok) {
            snprintf(probe, sizeof(probe), "%s/models/tokenizer.zytok", out->data_dir);
            if (zy_file_exists(probe)) {
                snprintf(out->tokenizer_path, sizeof(out->tokenizer_path), "%s", probe);
            }
        }
    }

    /* Built-in domain packs */
    const char *packs_env = getenv("ZHIYIN_PACKS_DIR");
    if (packs_env && zy_dir_exists(packs_env)) {
        snprintf(out->builtin_packs_dir, sizeof(out->builtin_packs_dir), "%s", packs_env);
    } else {
        snprintf(probe, sizeof(probe), "%s/share/zhiyin/packs", prefix);
        if (zy_dir_exists(probe)) {
            snprintf(out->builtin_packs_dir, sizeof(out->builtin_packs_dir), "%s", probe);
        } else {
            snprintf(probe, sizeof(probe), "%s/packs", prefix);
            if (zy_dir_exists(probe)) {
                snprintf(out->builtin_packs_dir, sizeof(out->builtin_packs_dir), "%s", probe);
            } else if (zy_dir_exists("/opt/zhiyin/share/zhiyin/packs")) {
                snprintf(out->builtin_packs_dir, sizeof(out->builtin_packs_dir), "%s", "/opt/zhiyin/share/zhiyin/packs");
            } else if (zy_dir_exists("/usr/share/zhiyin/packs")) {
                snprintf(out->builtin_packs_dir, sizeof(out->builtin_packs_dir), "%s", "/usr/share/zhiyin/packs");
            } else if (zy_dir_exists("./packs")) {
                snprintf(out->builtin_packs_dir, sizeof(out->builtin_packs_dir), "%s", "./packs");
            }
        }
    }

    /* User data under $XDG_DATA_HOME/zhiyin (default ~/.local/share/zhiyin) */
    const char *xdg = getenv("XDG_DATA_HOME");
    const char *home = getenv("HOME");
    if (xdg && xdg[0]) {
        snprintf(out->user_dir, sizeof(out->user_dir), "%s/zhiyin", xdg);
    } else if (home && home[0]) {
        snprintf(out->user_dir, sizeof(out->user_dir), "%s/.local/share/zhiyin", home);
    } else {
        snprintf(out->user_dir, sizeof(out->user_dir), "%s", "/tmp/zhiyin");
    }

    zy_mkdir_p(out->user_dir, 0700);
    /* Leave personal_path empty by default so zy_engine_create(cfg.personal_path = NULL)
     * honors config.json's sync_dir (and defaults to model.json next to config_path). */
    const char *personal_env = getenv("ZHIYIN_PERSONAL_PATH");
    if (personal_env && personal_env[0]) {
        snprintf(out->personal_path, sizeof(out->personal_path), "%s", personal_env);
    }
    snprintf(out->config_path, sizeof(out->config_path), "%s/config.json", out->user_dir);
    snprintf(out->user_packs_dir, sizeof(out->user_packs_dir), "%s/packs", out->user_dir);
    snprintf(out->settings_path, sizeof(out->settings_path), "%s/settings.json", out->user_dir);
}

#ifdef __cplusplus
}
#endif

#endif /* ZHIYIN_LINUX_DACHEN_H */
