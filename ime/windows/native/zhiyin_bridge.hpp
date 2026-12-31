/*
 * 知音 (Zhiyin v1.0) Native C++17 Bridge over `zhiyin_core.h` for Windows TSF.
 *
 * Portable C++17 header (zero Win32 headers, zero Python, zero TCP/pipe daemon).
 * Enforces RFC Section 7.3 single-thread engine ownership via a dedicated serial
 * worker thread, with instant lexicon startup and background LM/n-gram attachment
 * (RFC Section 7.4) plus bounded rank timeouts so the TSF UI thread never blocks.
 */

#ifndef ZHIYIN_WINDOWS_BRIDGE_HPP
#define ZHIYIN_WINDOWS_BRIDGE_HPP

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "zhiyin_core.h"

namespace zhiyin {

inline constexpr size_t kPageSize = 4;
inline constexpr size_t kMaxSymbols = 120;
inline constexpr size_t kContextChars = 200;
inline constexpr size_t kContextAfterChars = 10;
inline constexpr int kRankTimeoutMs = 800;

/* ============================================================================
 * Dachen Zhuyin keymap, punctuation, English forms, and UTF-8/UTF-16 helpers
 * ============================================================================ */

inline const char *dachen_symbol(char ch) noexcept {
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
        default:  return nullptr;
    }
}

inline bool is_tone_key(char ch) noexcept {
    return ch == ' ' || ch == '3' || ch == '4' || ch == '6' || ch == '7';
}

inline const char *punctuation_for_char(char ch) noexcept {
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
        default:   return nullptr;
    }
}

inline int shift_digit_index(char ch) noexcept {
    switch (ch) {
        case '!': return 0;
        case '@': return 1;
        case '#': return 2;
        case '$': return 3;
        default:  return -1;
    }
}

inline std::vector<std::string> english_forms(const std::string &word) {
    std::string lower = word;
    std::string upper = word;
    for (char &c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    for (char &c : upper) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    std::vector<std::string> forms;
    for (const std::string &f : {word, lower, upper}) {
        if (std::find(forms.begin(), forms.end(), f) == forms.end()) {
            forms.push_back(f);
        }
    }
    return forms;
}

/* Portable UTF-8 code point counter. */
inline size_t utf8_char_count(const std::string &utf8) noexcept {
    size_t count = 0;
    for (unsigned char c : utf8) {
        if ((c & 0xC0u) != 0x80u) {
            ++count;
        }
    }
    return count;
}

/* Strictly parse a boolean field `"key": true|false` from a JSON object.
 * Skips string literals (handling escapes) and rejects substring matches. */
inline bool parse_json_bool_field(const std::string &json, const char *key, bool &out_val) noexcept {
    if (!key) return false;
    const size_t key_len = std::char_traits<char>::length(key);
    const size_t n = json.size();
    size_t i = 0;
    while (i < n) {
        if (json[i] != '"') {
            ++i;
            continue;
        }
        const size_t str_start = ++i;
        while (i < n && json[i] != '"') {
            if (json[i] == '\\' && i + 1 < n) {
                i += 2;
            } else {
                ++i;
            }
        }
        if (i >= n || json[i] != '"') break;
        const size_t str_len = i - str_start;
        ++i;

        size_t q = i;
        while (q < n && std::isspace(static_cast<unsigned char>(json[q]))) ++q;
        if (q >= n || json[q] != ':') {
            continue;
        }
        ++q;
        while (q < n && std::isspace(static_cast<unsigned char>(json[q]))) ++q;

        if (str_len == key_len && json.compare(str_start, str_len, key, key_len) == 0) {
            auto is_delim = [&](size_t pos) {
                return pos >= n || json[pos] == ',' || json[pos] == '}' ||
                       std::isspace(static_cast<unsigned char>(json[pos]));
            };
            if (q + 4 <= n && json.compare(q, 4, "true") == 0 && is_delim(q + 4)) {
                out_val = true;
                return true;
            }
            if (q + 5 <= n && json.compare(q, 5, "false") == 0 && is_delim(q + 5)) {
                out_val = false;
                return true;
            }
            return false;
        }
        i = q;
    }
    return false;
}

/* Portable UTF-8 -> UTF-16 converter: strictly validates continuation bytes,
 * overlong encodings, UTF-16 surrogate range, and Unicode max (U+10FFFF),
 * replacing any invalid byte/sequence with U+FFFD. */
inline std::u16string utf8_to_utf16(const std::string &utf8) {
    std::u16string out;
    out.reserve(utf8.size());
    size_t i = 0;
    const size_t n = utf8.size();
    while (i < n) {
        uint32_t cp = 0xFFFDu;
        const unsigned char c0 = static_cast<unsigned char>(utf8[i]);
        if (c0 < 0x80u) {
            cp = c0;
            i += 1;
        } else if ((c0 & 0xE0u) == 0xC0u) {
            if (i + 1 < n) {
                const unsigned char c1 = static_cast<unsigned char>(utf8[i + 1]);
                if ((c1 & 0xC0u) == 0x80u) {
                    const uint32_t v = ((c0 & 0x1Fu) << 6) | (c1 & 0x3Fu);
                    if (v >= 0x80u) {
                        cp = v;
                        i += 2;
                    } else {
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            } else {
                i += 1;
            }
        } else if ((c0 & 0xF0u) == 0xE0u) {
            if (i + 2 < n) {
                const unsigned char c1 = static_cast<unsigned char>(utf8[i + 1]);
                const unsigned char c2 = static_cast<unsigned char>(utf8[i + 2]);
                if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u) {
                    const uint32_t v = ((c0 & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu);
                    if (v >= 0x800u && !(v >= 0xD800u && v <= 0xDFFFu)) {
                        cp = v;
                        i += 3;
                    } else {
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            } else {
                i += 1;
            }
        } else if ((c0 & 0xF8u) == 0xF0u) {
            if (i + 3 < n) {
                const unsigned char c1 = static_cast<unsigned char>(utf8[i + 1]);
                const unsigned char c2 = static_cast<unsigned char>(utf8[i + 2]);
                const unsigned char c3 = static_cast<unsigned char>(utf8[i + 3]);
                if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u && (c3 & 0xC0u) == 0x80u) {
                    const uint32_t v = ((c0 & 0x07u) << 18) |
                                       ((c1 & 0x3Fu) << 12) |
                                       ((c2 & 0x3Fu) << 6) |
                                       (c3 & 0x3Fu);
                    if (v >= 0x10000u && v <= 0x10FFFFu) {
                        cp = v;
                        i += 4;
                    } else {
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }

        if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char16_t>(cp));
        } else {
            cp -= 0x10000u;
            out.push_back(static_cast<char16_t>(0xD800u + (cp >> 10)));
            out.push_back(static_cast<char16_t>(0xDC00u + (cp & 0x3FFu)));
        }
    }
    return out;
}

/* Portable UTF-16 -> UTF-8 converter: handles surrogate pairs and replaces
 * unpaired high/low surrogates with U+FFFD so output is always valid UTF-8. */
inline std::string utf16_to_utf8(const char16_t *data, size_t len) {
    std::string out;
    if (!data || len == 0) return out;
    out.reserve(len * 2);
    for (size_t i = 0; i < len; ++i) {
        uint32_t cp = data[i];
        if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (i + 1 < len && data[i + 1] >= 0xDC00u && data[i + 1] <= 0xDFFFu) {
                cp = 0x10000u + (((cp - 0xD800u) << 10) | (static_cast<uint32_t>(data[i + 1]) - 0xDC00u));
                ++i;
            } else {
                cp = 0xFFFDu; /* unpaired high surrogate */
            }
        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            cp = 0xFFFDu; /* unpaired low surrogate */
        }

        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }
    return out;
}

/* ============================================================================
 * Serial Engine Bridge (`ZyEngine *` owned strictly by one worker thread)
 * ============================================================================ */

struct BridgeConfig {
    std::string data_dir;
    std::string lexicon_mmap;
    std::string ngram_mmap;
    std::string v03_dir;
    std::string gguf_path;
    std::string ple_path;
    std::string tokenizer_path;
    std::string builtin_packs_dir;
    std::string user_packs_dir;
    std::string personal_path;
    std::string config_path;
    int32_t top_k = 50;
    int32_t max_prefix_cache = 512;
    int32_t n_threads = 0; /* 0 -> auto (clamped to 4) */
};

struct RankSnapshot {
    std::vector<std::string> candidates;
    double total_ms = 0.0;
    double lm_ms = 0.0;
    int32_t scored = 0;
    bool degraded = false;
    bool has_lm = false;
    ZyStatus status = ZY_ERR_INTERNAL;
};

struct OwnedNgram {
    ZyNgram *ptr = nullptr;
    explicit OwnedNgram(ZyNgram *p) noexcept : ptr(p) {}
    ~OwnedNgram() {
        if (ptr) zy_ngram_destroy(ptr);
    }
    OwnedNgram(const OwnedNgram &) = delete;
    OwnedNgram &operator=(const OwnedNgram &) = delete;
    ZyNgram *release() noexcept {
        ZyNgram *p = ptr;
        ptr = nullptr;
        return p;
    }
};

struct OwnedLm {
    ZyLm *ptr = nullptr;
    explicit OwnedLm(ZyLm *p) noexcept : ptr(p) {}
    ~OwnedLm() {
        if (ptr) zy_lm_destroy(ptr);
    }
    OwnedLm(const OwnedLm &) = delete;
    OwnedLm &operator=(const OwnedLm &) = delete;
    ZyLm *release() noexcept {
        ZyLm *p = ptr;
        ptr = nullptr;
        return p;
    }
};

class ZhiyinEngineBridge {
public:
    static constexpr auto kCreateRetryCooldown = std::chrono::seconds(5);
    static constexpr auto kIdleTrimInterval = std::chrono::seconds(180);
    static constexpr int kAutoSaveCommits = 20;

    ZhiyinEngineBridge() = default;

    ~ZhiyinEngineBridge() {
        shutdown();
    }

    ZhiyinEngineBridge(const ZhiyinEngineBridge &) = delete;
    ZhiyinEngineBridge &operator=(const ZhiyinEngineBridge &) = delete;

    bool init(BridgeConfig cfg) {
        shutdown();
        if (zy_api_version() != ZY_API_VERSION) {
            return false;
        }
        cfg_ = std::move(cfg);
        if (cfg_.n_threads <= 0) {
            unsigned hw = std::thread::hardware_concurrency();
            if (hw == 0) hw = 2;
            cfg_.n_threads = static_cast<int32_t>(std::min<unsigned>(hw, 4));
        }

        stopping_ = false;
        loader_started_ = false;
        stopping_atomic_.store(false, std::memory_order_release);
        rank_gen_.store(0, std::memory_order_relaxed);
        has_create_attempt_ = false;
        dirty_ = false;
        unsaved_commits_ = 0;
        idle_trimmed_ = true;
        has_last_ctx_ = false;
        last_before_.clear();
        last_after_.clear();

        worker_ = std::thread([this]() { runLoop(); });
        return true;
    }

    void shutdown() {
        stopping_atomic_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lock(mu_);
            stopping_ = true;
        }
        cv_.notify_one();
        if (worker_.joinable()) {
            worker_.join();
        }
        if (loader_.joinable()) {
            loader_.join();
        }
        loader_started_ = false;
        ready_.store(false, std::memory_order_relaxed);
        has_lm_.store(false, std::memory_order_relaxed);
    }

    bool isReady() const noexcept { return ready_.load(std::memory_order_relaxed); }
    bool hasLm() const noexcept { return has_lm_.load(std::memory_order_relaxed); }
    bool isDegraded() const noexcept { return degraded_.load(std::memory_order_relaxed); }

    void cancelPendingRanks() noexcept {
        rank_gen_.fetch_add(1, std::memory_order_acq_rel);
    }

    void setContext(std::string before, std::string after, int32_t deleted, int32_t cut) {
        post([this, b = std::move(before), a = std::move(after), deleted, cut](ZyEngine *eng) {
            if (!eng) return;
            if (!has_last_ctx_ || b != last_before_) {
                (void)zy_engine_observe_context(eng, b.c_str(), cut);
                (void)zy_engine_set_context(eng, b.c_str(), a.empty() ? nullptr : a.c_str(), deleted, cut);
                last_before_ = b;
                last_after_ = a;
                has_last_ctx_ = true;
                dirty_ = true;
                idle_trimmed_ = false;
            } else if (a != last_after_ || deleted > 0) {
                (void)zy_engine_set_context(eng, b.c_str(), a.empty() ? nullptr : a.c_str(), deleted, cut);
                last_after_ = a;
                idle_trimmed_ = false;
            }
        });
    }

    void observeContext(std::string before, int32_t cut) {
        post([this, b = std::move(before), cut](ZyEngine *eng) {
            if (!eng) return;
            (void)zy_engine_observe_context(eng, b.c_str(), cut);
            dirty_ = true;
            idle_trimmed_ = false;
        });
    }

    std::optional<RankSnapshot> rank(
        const std::string &symbols_utf8,
        const std::string &raw_keys_utf8,
        int timeout_ms = kRankTimeoutMs
    ) {
        struct Reply {
            std::mutex mu;
            std::condition_variable cv;
            bool done = false;
            bool superseded = false;
            RankSnapshot snap;
        };
        auto reply = std::make_shared<Reply>();
        const uint64_t gen = rank_gen_.fetch_add(1, std::memory_order_acq_rel) + 1;

        post([this, reply, symbols_utf8, raw_keys_utf8, gen](ZyEngine *eng) {
            if (gen != rank_gen_.load(std::memory_order_acquire)) {
                {
                    std::lock_guard<std::mutex> lock(reply->mu);
                    reply->superseded = true;
                    reply->done = true;
                }
                reply->cv.notify_one();
                return;
            }

            RankSnapshot snap;
            bool should_precompute_key1 = false;
            if (eng) {
                const ZyRankResult *res = nullptr;
                snap.status = zy_engine_rank(
                    eng,
                    symbols_utf8.c_str(),
                    raw_keys_utf8.empty() ? nullptr : raw_keys_utf8.c_str(),
                    &res
                );
                if (res && res->candidates && (snap.status == ZY_OK || snap.status == ZY_ERR_DEGRADED)) {
                    snap.candidates.reserve(res->count);
                    for (size_t i = 0; i < res->count; ++i) {
                        if (res->candidates[i]) {
                            snap.candidates.emplace_back(res->candidates[i]);
                        }
                    }
                    snap.total_ms = res->total_ms;
                    snap.lm_ms = res->lm_ms;
                    snap.scored = res->scored;
                    snap.degraded = res->degraded;
                } else {
                    snap.degraded = zy_engine_is_degraded(eng);
                }
                snap.has_lm = zy_engine_has_lm(eng);
                has_lm_.store(snap.has_lm, std::memory_order_relaxed);
                degraded_.store(snap.degraded, std::memory_order_relaxed);
                idle_trimmed_ = false;
                should_precompute_key1 =
                    (snap.status == ZY_OK || snap.status == ZY_ERR_DEGRADED) &&
                    snap.has_lm &&
                    utf8_char_count(symbols_utf8) == 1;
            }
            {
                std::lock_guard<std::mutex> lock(reply->mu);
                reply->snap = std::move(snap);
                reply->done = true;
            }
            reply->cv.notify_one();

            /* Restrict CPU precompute to key-1 (ZY_PRECOMPUTE_FOR_SYMBOL) only,
             * after notifying the UI waiter and only if still current. */
            if (eng && should_precompute_key1 &&
                !stopping_atomic_.load(std::memory_order_acquire) &&
                rank_gen_.load(std::memory_order_acquire) == gen) {
                (void)zy_engine_precompute(eng, ZY_PRECOMPUTE_FOR_SYMBOL, symbols_utf8.c_str());
            }
        });

        std::unique_lock<std::mutex> lock(reply->mu);
        if (!reply->cv.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                                [&]() { return reply->done; })) {
            return std::nullopt;
        }
        if (reply->superseded) {
            return std::nullopt;
        }
        return std::move(reply->snap);
    }

    void commit(std::string word_utf8, std::string symbols_utf8) {
        cancelPendingRanks();
        post([this, w = std::move(word_utf8), s = std::move(symbols_utf8)](ZyEngine *eng) {
            if (!eng) return;
            ZyStatus st = zy_engine_commit(eng, w.c_str(), s.empty() ? nullptr : s.c_str());
            recordCommit(eng, st);
        });
    }

    void commitEnglish(std::string text_utf8) {
        cancelPendingRanks();
        post([this, t = std::move(text_utf8)](ZyEngine *eng) {
            if (!eng) return;
            ZyStatus st = zy_engine_commit_english(eng, t.c_str());
            recordCommit(eng, st);
        });
    }

    void commitText(std::string text_utf8) {
        cancelPendingRanks();
        post([this, t = std::move(text_utf8)](ZyEngine *eng) {
            if (!eng) return;
            ZyStatus st = zy_engine_commit_text(eng, t.c_str());
            recordCommit(eng, st);
        });
    }

    std::optional<std::string> undo(int timeout_ms = kRankTimeoutMs) {
        cancelPendingRanks();
        struct Reply {
            std::mutex mu;
            std::condition_variable cv;
            bool done = false;
            std::optional<std::string> text;
        };
        auto reply = std::make_shared<Reply>();

        post([this, reply](ZyEngine *eng) {
            std::optional<std::string> out;
            if (eng) {
                const char *undone = nullptr;
                if (zy_engine_undo(eng, &undone) == ZY_OK && undone && undone[0]) {
                    out = std::string(undone);
                }
                has_last_ctx_ = false;
                dirty_ = true;
                idle_trimmed_ = false;
            }
            {
                std::lock_guard<std::mutex> lock(reply->mu);
                reply->text = std::move(out);
                reply->done = true;
            }
            reply->cv.notify_one();
        });

        std::unique_lock<std::mutex> lock(reply->mu);
        if (!reply->cv.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                                [&]() { return reply->done; })) {
            return std::nullopt;
        }
        return std::move(reply->text);
    }

    void saveIfDirty() {
        post([this](ZyEngine *eng) {
            if (!eng || !dirty_) return;
            if (zy_engine_save(eng) == ZY_OK) {
                dirty_ = false;
                unsaved_commits_ = 0;
            }
        });
    }

    void trim(ZyTrimLevel level = ZY_TRIM_LIGHT) {
        post([this, level](ZyEngine *eng) {
            if (!eng) return;
            (void)zy_engine_trim(eng, static_cast<int32_t>(level));
            if (level == ZY_TRIM_LIGHT || level == ZY_TRIM_AGGRESSIVE) {
                idle_trimmed_ = true;
            }
        });
    }

private:
    using TaskFn = std::function<void(ZyEngine *)>;

    void recordCommit(ZyEngine *eng, ZyStatus st) {
        has_last_ctx_ = false;
        dirty_ = true;
        idle_trimmed_ = false;
        if (st == ZY_OK) {
            ++unsaved_commits_;
            if (unsaved_commits_ >= kAutoSaveCommits) {
                if (zy_engine_save(eng) == ZY_OK) {
                    dirty_ = false;
                    unsaved_commits_ = 0;
                }
            }
        }
    }

    void post(TaskFn fn) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (stopping_) return;
            queue_.push_back(std::move(fn));
        }
        cv_.notify_one();
    }

    void maybeStartLoader() {
        std::lock_guard<std::mutex> lock(mu_);
        if (stopping_ || loader_started_) return;
        loader_started_ = true;
        loader_ = std::thread([this]() { runLoader(); });
    }

    void runLoader() {
        if (!stopping_atomic_.load(std::memory_order_acquire) && !cfg_.ngram_mmap.empty()) {
            ZyNgram *raw_ng = nullptr;
            if (zy_ngram_open(cfg_.ngram_mmap.c_str(), &raw_ng) == ZY_OK && raw_ng) {
                auto owned = std::make_shared<OwnedNgram>(raw_ng);
                if (!stopping_atomic_.load(std::memory_order_acquire)) {
                    post([owned](ZyEngine *eng) {
                        if (!eng) return; /* ~OwnedNgram destroys raw_ng */
                        (void)zy_engine_set_ngram(eng, owned->release());
                    });
                }
            }
        }

        if (!stopping_atomic_.load(std::memory_order_acquire) && !cfg_.gguf_path.empty()) {
            ZyLm *raw_lm = nullptr;
            if (zy_lm_create(
                    cfg_.gguf_path.c_str(),
                    cfg_.ple_path.empty() ? nullptr : cfg_.ple_path.c_str(),
                    cfg_.tokenizer_path.empty() ? nullptr : cfg_.tokenizer_path.c_str(),
                    ZY_BACKEND_CPU,
                    cfg_.n_threads,
                    cfg_.max_prefix_cache,
                    &raw_lm) == ZY_OK && raw_lm) {
                auto owned = std::make_shared<OwnedLm>(raw_lm);
                if (!stopping_atomic_.load(std::memory_order_acquire)) {
                    post([this, owned](ZyEngine *eng) {
                        if (!eng) return; /* ~OwnedLm destroys raw_lm */
                        (void)zy_engine_set_lm(eng, owned->release());
                        has_lm_.store(zy_engine_has_lm(eng), std::memory_order_relaxed);
                        degraded_.store(zy_engine_is_degraded(eng), std::memory_order_relaxed);
                        idle_trimmed_ = false;
                    });
                }
            }
        }
    }

    ZyEngine *ensureEngine(ZyEngine *&eng) {
        if (eng) return eng;
        if (stopping_atomic_.load(std::memory_order_acquire)) return nullptr;

        auto now = std::chrono::steady_clock::now();
        if (has_create_attempt_ && (now - last_create_attempt_) < kCreateRetryCooldown) {
            return nullptr;
        }
        has_create_attempt_ = true;
        last_create_attempt_ = now;

        if (zy_api_version() != ZY_API_VERSION) {
            return nullptr;
        }

        ZyEngineConfig cfg = zy_engine_default_config();
        cfg.data_dir = cfg_.data_dir.empty() ? nullptr : cfg_.data_dir.c_str();
        cfg.lexicon_mmap = cfg_.lexicon_mmap.empty() ? nullptr : cfg_.lexicon_mmap.c_str();
        cfg.ngram_mmap = nullptr; /* loaded off-queue via zy_ngram_open */
        cfg.personal_path = cfg_.personal_path.empty() ? nullptr : cfg_.personal_path.c_str();
        cfg.config_path = cfg_.config_path.empty() ? nullptr : cfg_.config_path.c_str();
        cfg.builtin_packs_dir = cfg_.builtin_packs_dir.empty() ? nullptr : cfg_.builtin_packs_dir.c_str();
        cfg.user_packs_dir = cfg_.user_packs_dir.empty() ? nullptr : cfg_.user_packs_dir.c_str();
        cfg.v03_dir = cfg_.v03_dir.empty() ? nullptr : cfg_.v03_dir.c_str();
        cfg.top_k = cfg_.top_k;
        cfg.max_prefix_cache = cfg_.max_prefix_cache;
        cfg.enable_swaps = true;
        cfg.enable_fuzzy = true;
        cfg.enable_ngram_fusion = true;
        cfg.load_enabled_packs = true;

        ZyEngine *created = nullptr;
        ZyStatus st = zy_engine_create(&cfg, &created);
        if ((st == ZY_OK || st == ZY_ERR_DEGRADED) && created != nullptr) {
            eng = created;
            ready_.store(true, std::memory_order_relaxed);
            has_lm_.store(zy_engine_has_lm(eng), std::memory_order_relaxed);
            degraded_.store(zy_engine_is_degraded(eng), std::memory_order_relaxed);
            maybeStartLoader();
            return eng;
        }
        return nullptr;
    }

    void runLoop() {
        ZyEngine *eng = nullptr;
        (void)ensureEngine(eng);

        for (;;) {
            TaskFn fn;
            bool do_idle_trim = false;
            {
                std::unique_lock<std::mutex> lock(mu_);
                if (queue_.empty() && !stopping_) {
                    if (eng && !idle_trimmed_) {
                        if (!cv_.wait_for(lock, kIdleTrimInterval,
                                          [&]() { return !queue_.empty() || stopping_; })) {
                            do_idle_trim = true;
                        }
                    } else {
                        cv_.wait(lock, [&]() { return !queue_.empty() || stopping_; });
                    }
                }
                if (stopping_) {
                    std::deque<TaskFn> remaining;
                    remaining.swap(queue_);
                    lock.unlock();
                    for (auto &rem : remaining) {
                        rem(nullptr);
                    }
                    if (eng) {
                        if (dirty_) {
                            (void)zy_engine_save(eng);
                            dirty_ = false;
                            unsaved_commits_ = 0;
                        }
                        if (!idle_trimmed_) {
                            (void)zy_engine_trim(eng, ZY_TRIM_LIGHT);
                            idle_trimmed_ = true;
                        }
                        zy_engine_destroy(eng);
                        eng = nullptr;
                    }
                    break;
                }
                if (!queue_.empty()) {
                    fn = std::move(queue_.front());
                    queue_.pop_front();
                }
            }

            if (do_idle_trim && !fn) {
                if (eng) {
                    (void)zy_engine_trim(eng, ZY_TRIM_LIGHT);
                    if (dirty_ && zy_engine_save(eng) == ZY_OK) {
                        dirty_ = false;
                        unsaved_commits_ = 0;
                    }
                    idle_trimmed_ = true;
                }
                continue;
            }

            if (fn) {
                if (!eng) {
                    (void)ensureEngine(eng);
                }
                fn(eng);
            }
        }
    }

    BridgeConfig cfg_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<TaskFn> queue_;
    bool stopping_ = false;
    bool loader_started_ = false;
    std::thread worker_;
    std::thread loader_;
    std::atomic<bool> stopping_atomic_{false};
    std::atomic<uint64_t> rank_gen_{0};
    std::atomic<bool> ready_{false};
    std::atomic<bool> has_lm_{false};
    std::atomic<bool> degraded_{false};

    /* Worker-thread-only state */
    bool has_create_attempt_ = false;
    std::chrono::steady_clock::time_point last_create_attempt_{};
    bool dirty_ = false;
    int unsaved_commits_ = 0;
    bool idle_trimmed_ = true;
    bool has_last_ctx_ = false;
    std::string last_before_;
    std::string last_after_;
};

/* ============================================================================
 * Composition & Candidate Paging State Machine (shared by TSF & unit tests)
 * ============================================================================ */

struct CandidatePageView {
    std::vector<std::string> items;
    size_t selected_on_page = 0;
    size_t page_number = 1;
    size_t total_pages = 1;
    bool degraded = false;
    bool has_ranking = false;
};

class CompositionState {
public:
    bool isComposing() const noexcept { return !raw_keys_.empty() || in_english_; }
    bool isZhuyinComposing() const noexcept { return !raw_keys_.empty(); }
    bool isEnglishComposing() const noexcept { return in_english_; }
    bool hasRanking() const noexcept { return has_ranking_; }
    bool hasSpaceInRawKeys() const noexcept { return raw_keys_.find(' ') != std::string::npos; }

    const std::string &rawKeys() const noexcept { return raw_keys_; }
    const std::string &symbolsUtf8() const noexcept { return symbols_utf8_; }
    const std::vector<std::string> &candidates() const noexcept { return candidates_; }
    size_t cursor() const noexcept { return cursor_; }

    std::string compositionDisplayUtf8() const {
        if (in_english_) {
            auto forms = english_forms(english_word_);
            return forms[english_case_ % forms.size()];
        }
        return symbols_utf8_;
    }

    void clear() {
        raw_keys_.clear();
        symbols_utf8_.clear();
        candidates_.clear();
        cursor_ = 0;
        has_ranking_ = false;
        in_english_ = false;
        english_word_.clear();
        english_case_ = 0;
    }

    bool appendDachenKey(char ch) {
        const char *sym = dachen_symbol(ch);
        if (!sym) return false;
        if (raw_keys_.empty() && is_tone_key(ch)) return false;
        if (raw_keys_.size() >= kMaxSymbols) return true;
        raw_keys_.push_back(ch);
        symbols_utf8_.append(sym);
        return true;
    }

    /* Mixed code-switching literal (Shift+letter, '_', ':' after space) inside
     * an active Zhuyin composition (matches macOS InputController). */
    bool appendMixedChar(char ch) {
        if (raw_keys_.empty() || ch == '\0') return false;
        if (raw_keys_.size() >= kMaxSymbols) return true;
        raw_keys_.push_back(ch);
        symbols_utf8_.push_back(ch);
        return true;
    }

    bool popDachenKey() {
        if (raw_keys_.empty()) return false;
        raw_keys_.pop_back();
        symbols_utf8_.clear();
        for (char k : raw_keys_) {
            if (const char *sym = dachen_symbol(k)) {
                symbols_utf8_.append(sym);
            } else if (k != '\0') {
                symbols_utf8_.push_back(k);
            }
        }
        return !raw_keys_.empty();
    }

    void startEnglish(char ch) {
        clear();
        in_english_ = true;
        english_word_.assign(1, ch);
        english_case_ = 0;
    }

    bool appendEnglish(char ch) {
        if (!in_english_) return false;
        if (english_word_.size() < 120) {
            english_word_.push_back(ch);
        }
        return true;
    }

    bool popEnglish() {
        if (!in_english_) return false;
        if (english_word_.size() <= 1) {
            clear();
            return false;
        }
        english_word_.pop_back();
        return true;
    }

    void cycleEnglishCase(bool backward) {
        if (!in_english_) return;
        auto forms = english_forms(english_word_);
        english_case_ = (english_case_ + (backward ? forms.size() - 1 : 1)) % forms.size();
    }

    void applyRankSnapshot(const RankSnapshot &snap) {
        has_ranking_ = (snap.status == ZY_OK || snap.status == ZY_ERR_DEGRADED);
        degraded_ = snap.degraded;
        candidates_ = snap.candidates;
        cursor_ = 0;
    }

    void moveCursor(int step) {
        if (candidates_.empty()) return;
        int n = static_cast<int>(candidates_.size());
        int next = (static_cast<int>(cursor_) + step) % n;
        if (next < 0) next += n;
        cursor_ = static_cast<size_t>(next);
    }

    void turnPage(int step) {
        if (candidates_.empty()) return;
        int pages = static_cast<int>((candidates_.size() - 1) / kPageSize + 1);
        int cur_page = static_cast<int>(cursor_ / kPageSize);
        int next_page = (cur_page + step) % pages;
        if (next_page < 0) next_page += pages;
        cursor_ = static_cast<size_t>(next_page * kPageSize);
    }

    struct CandidatePick {
        std::string word;
        size_t global_index = 0;
    };

    std::optional<CandidatePick> candidateAtPageIndex(int on_page) const {
        if (candidates_.empty()) return std::nullopt;
        size_t global_idx = (on_page < 0)
            ? cursor_
            : (cursor_ / kPageSize) * kPageSize + static_cast<size_t>(on_page);
        if (global_idx >= candidates_.size()) return std::nullopt;
        return CandidatePick{candidates_[global_idx], global_idx};
    }

    CandidatePageView currentPage() const {
        CandidatePageView view;
        view.degraded = degraded_;
        view.has_ranking = has_ranking_;
        if (candidates_.empty()) {
            return view;
        }
        size_t start = (cursor_ / kPageSize) * kPageSize;
        size_t end = std::min(start + kPageSize, candidates_.size());
        view.items.assign(candidates_.begin() + static_cast<ptrdiff_t>(start),
                          candidates_.begin() + static_cast<ptrdiff_t>(end));
        view.selected_on_page = cursor_ - start;
        view.page_number = (cursor_ / kPageSize) + 1;
        view.total_pages = (candidates_.size() - 1) / kPageSize + 1;
        return view;
    }

private:
    std::string raw_keys_;
    std::string symbols_utf8_;
    std::vector<std::string> candidates_;
    size_t cursor_ = 0;
    bool has_ranking_ = false;
    bool degraded_ = false;
    bool in_english_ = false;
    std::string english_word_;
    size_t english_case_ = 0;
};

} /* namespace zhiyin */

#endif /* ZHIYIN_WINDOWS_BRIDGE_HPP */
