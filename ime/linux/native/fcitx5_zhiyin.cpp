/*
 * 知音 (Zhiyin v1.0) Native C++17 Fcitx5 Addon — zero Python, zero Unix socket.
 *
 * Calls `zy_engine_*` directly via `zhiyin_core.h` (linked against
 * `libzhiyin_core.so`). A single dedicated serial worker thread owns the
 * `ZyEngine *` handle in accordance with RFC Section 7.3 & 7.4:
 *   - Instant startup with mmap lexicon (<100 ms first key).
 *   - Background n-gram + GGUF/ZYPLE001 LM attachment on the same thread.
 *   - Bounded wait (ZY_RANK_TIMEOUT_MS) on keystroke rank so Fcitx5 never stalls.
 *   - `zy_engine_trim(eng, ZY_TRIM_AGGRESSIVE)` + `zy_engine_save(eng)` on
 *     focus-out / deactivate.
 */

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

#include <fcitx/addonfactory.h>
#include <fcitx/addonmanager.h>
#include <fcitx/candidatelist.h>
#include <fcitx/inputcontext.h>
#include <fcitx/inputcontextproperty.h>
#include <fcitx/inputmethodengine.h>
#include <fcitx/inputpanel.h>
#include <fcitx/instance.h>
#include <fcitx/text.h>
#include <fcitx-utils/capabilityflags.h>
#include <fcitx-utils/key.h>
#include <fcitx-utils/keysym.h>
#include <fcitx-utils/log.h>

#include "zhiyin_core.h"
#include "zhiyin_dachen.h"

namespace zhiyin_fcitx5 {

namespace {

struct RankSnapshot {
    std::vector<std::string> candidates;
    double total_ms = 0.0;
    double lm_ms = 0.0;
    bool degraded = false;
    bool has_lm = false;
    ZyStatus status = ZY_ERR_INTERNAL;
};

std::vector<std::string> englishForms(const std::string &word) {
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

/* ============================================================================
 * Serial Engine Worker (RFC Section 7.3 single-thread ownership)
 * ============================================================================ */

class SerialEngine {
public:
    SerialEngine() {
        zy_linux_resolve_paths(&paths_, nullptr);
        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0) hw = 2;
        n_threads_ = static_cast<int32_t>(std::min<unsigned>(hw, 4));
        worker_ = std::thread([this]() { runLoop(); });

        /* Queue deferred background attachment of n-gram and GGUF/ZYPLE001 LM. */
        post([this](ZyEngine *eng) {
            if (!eng) return;
            if (paths_.ngram_mmap[0]) {
                ZyStatus st = zy_engine_attach_ngram(eng, paths_.ngram_mmap);
                if (st != ZY_OK) {
                    FCITX_WARN() << "zhiyin: attach_ngram failed (" << static_cast<int>(st)
                                 << "): " << zy_engine_last_error(eng);
                }
            }
            if (paths_.gguf_path[0]) {
                ZyStatus st = zy_engine_attach_lm(
                    eng,
                    paths_.gguf_path,
                    paths_.ple_path[0] ? paths_.ple_path : nullptr,
                    paths_.tokenizer_path[0] ? paths_.tokenizer_path : nullptr,
                    ZY_BACKEND_CPU,
                    n_threads_,
                    512
                );
                if (st != ZY_OK) {
                    FCITX_WARN() << "zhiyin: attach_lm failed (" << static_cast<int>(st)
                                 << "): " << zy_engine_last_error(eng);
                }
            }
            has_lm_.store(zy_engine_has_lm(eng));
            degraded_.store(zy_engine_is_degraded(eng));
        });
    }

    ~SerialEngine() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stopping_ = true;
            queue_.push_back([](ZyEngine *eng) {
                if (eng) {
                    zy_engine_save(eng);
                    zy_engine_destroy(eng);
                }
            });
        }
        cv_.notify_one();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    SerialEngine(const SerialEngine &) = delete;
    SerialEngine &operator=(const SerialEngine &) = delete;

    void setContext(std::string before, std::string after, int32_t deleted, int32_t cut) {
        post([b = std::move(before), a = std::move(after), deleted, cut](ZyEngine *eng) {
            if (!eng) return;
            zy_engine_set_context(eng, b.c_str(), a.empty() ? nullptr : a.c_str(), deleted, cut);
        });
    }

    std::optional<RankSnapshot> rank(const std::string &symbols, const std::string &raw_keys, int timeout_ms) {
        struct State {
            std::mutex mu;
            std::condition_variable cv;
            bool done = false;
            RankSnapshot snap;
        };
        auto st = std::make_shared<State>();

        post([this, st, symbols, raw_keys](ZyEngine *eng) {
            RankSnapshot out;
            if (eng) {
                const ZyRankResult *res = nullptr;
                out.status = zy_engine_rank(eng, symbols.c_str(), raw_keys.c_str(), &res);
                if (res && (out.status == ZY_OK || out.status == ZY_ERR_DEGRADED)) {
                    out.candidates.reserve(res->count);
                    for (size_t i = 0; i < res->count; ++i) {
                        if (res->candidates[i]) {
                            out.candidates.emplace_back(res->candidates[i]);
                        }
                    }
                    out.total_ms = res->total_ms;
                    out.lm_ms = res->lm_ms;
                    out.degraded = res->degraded;
                } else {
                    out.degraded = zy_engine_is_degraded(eng);
                }
                out.has_lm = zy_engine_has_lm(eng);
                has_lm_.store(out.has_lm);
                degraded_.store(out.degraded);
            }
            {
                std::lock_guard<std::mutex> lock(st->mu);
                st->snap = std::move(out);
                st->done = true;
            }
            st->cv.notify_one();
        });

        std::unique_lock<std::mutex> lock(st->mu);
        if (!st->cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&]() { return st->done; })) {
            return std::nullopt;
        }
        return std::move(st->snap);
    }

    void commit(std::string word, std::string symbols) {
        post([w = std::move(word), s = std::move(symbols)](ZyEngine *eng) {
            if (!eng) return;
            zy_engine_commit(eng, w.c_str(), s.empty() ? nullptr : s.c_str());
            zy_engine_precompute(eng, ZY_PRECOMPUTE_AFTER_CONTEXT, nullptr);
        });
    }

    void commitEnglish(std::string word) {
        post([w = std::move(word)](ZyEngine *eng) {
            if (!eng) return;
            zy_engine_commit_english(eng, w.c_str());
            zy_engine_precompute(eng, ZY_PRECOMPUTE_AFTER_CONTEXT, nullptr);
        });
    }

    void commitText(std::string text) {
        post([t = std::move(text)](ZyEngine *eng) {
            if (!eng) return;
            zy_engine_commit_text(eng, t.c_str());
        });
    }

    std::optional<std::string> undo(int timeout_ms) {
        struct State {
            std::mutex mu;
            std::condition_variable cv;
            bool done = false;
            std::optional<std::string> undone;
        };
        auto st = std::make_shared<State>();

        post([st](ZyEngine *eng) {
            std::optional<std::string> res;
            if (eng) {
                const char *text = nullptr;
                if (zy_engine_undo(eng, &text) == ZY_OK && text && text[0]) {
                    res = std::string(text);
                }
            }
            {
                std::lock_guard<std::mutex> lock(st->mu);
                st->undone = std::move(res);
                st->done = true;
            }
            st->cv.notify_one();
        });

        std::unique_lock<std::mutex> lock(st->mu);
        if (!st->cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&]() { return st->done; })) {
            return std::nullopt;
        }
        return std::move(st->undone);
    }

    void precomputeAfterContext() {
        post([](ZyEngine *eng) {
            if (!eng) return;
            zy_engine_precompute(eng, ZY_PRECOMPUTE_AFTER_CONTEXT, nullptr);
        });
    }

    void trimAndSave(ZyTrimLevel level) {
        post([level](ZyEngine *eng) {
            if (!eng) return;
            zy_engine_trim(eng, static_cast<int32_t>(level));
            zy_engine_save(eng);
        });
    }

private:
    using TaskFn = std::function<void(ZyEngine *)>;

    void post(TaskFn fn) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (stopping_) return;
            queue_.push_back(std::move(fn));
        }
        cv_.notify_one();
    }

    void runLoop() {
        ZyEngine *eng = nullptr;
        if (zy_api_version() != ZY_API_VERSION) {
            FCITX_ERROR() << "zhiyin: C-ABI version mismatch (lib=" << zy_api_version()
                          << ", header=" << ZY_API_VERSION << ")";
        } else {
            ZyEngineConfig cfg = zy_engine_default_config();
            cfg.data_dir = paths_.data_dir[0] ? paths_.data_dir : nullptr;
            cfg.lexicon_mmap = paths_.lexicon_mmap[0] ? paths_.lexicon_mmap : nullptr;
            cfg.ngram_mmap = nullptr;
            cfg.personal_path = paths_.personal_path[0] ? paths_.personal_path : nullptr;
            cfg.config_path = paths_.config_path[0] ? paths_.config_path : nullptr;
            cfg.builtin_packs_dir = paths_.builtin_packs_dir[0] ? paths_.builtin_packs_dir : nullptr;
            cfg.user_packs_dir = paths_.user_packs_dir[0] ? paths_.user_packs_dir : nullptr;
            cfg.v03_dir = paths_.v03_dir[0] ? paths_.v03_dir : nullptr;
            cfg.top_k = 50;
            cfg.max_prefix_cache = 512;
            cfg.enable_swaps = true;
            cfg.enable_fuzzy = true;
            cfg.enable_ngram_fusion = true;
            cfg.load_enabled_packs = true;

            ZyStatus st = zy_engine_create(&cfg, &eng);
            if (st != ZY_OK || !eng) {
                FCITX_ERROR() << "zhiyin: zy_engine_create failed (" << static_cast<int>(st) << ")";
                eng = nullptr;
            } else {
                has_lm_.store(zy_engine_has_lm(eng));
                degraded_.store(zy_engine_is_degraded(eng));
            }
        }

        for (;;) {
            TaskFn task;
            bool exit_after = false;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [&]() { return !queue_.empty(); });
                task = std::move(queue_.front());
                queue_.pop_front();
                if (stopping_ && queue_.empty()) {
                    exit_after = true;
                }
            }
            task(eng);
            if (exit_after) {
                eng = nullptr;
                break;
            }
        }
    }

    ZyLinuxPaths paths_{};
    int32_t n_threads_ = 2;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<TaskFn> queue_;
    bool stopping_ = false;
    std::thread worker_;
    std::atomic<bool> has_lm_{false};
    std::atomic<bool> degraded_{false};
};

} /* anonymous namespace */

class ZhiyinEngine;

class ZhiyinCandidateWord final : public fcitx::CandidateWord {
public:
    ZhiyinCandidateWord(ZhiyinEngine *engine, std::string word, size_t index)
        : fcitx::CandidateWord(fcitx::Text(word)),
          engine_(engine),
          index_(index) {}

    void select(fcitx::InputContext *ic) const override;

private:
    ZhiyinEngine *engine_;
    size_t index_;
};

class ZhiyinState final : public fcitx::InputContextProperty {
public:
    std::string raw_keys;
    std::string symbols_utf8;
    std::vector<std::string> candidates;
    size_t cursor = 0;
    bool has_ranking = false;
    bool degraded = false;

    bool in_english = false;
    std::string english_word;
    size_t english_case = 0;

    int32_t deleted_since_insert = 0;
    std::string status_banner;

    void clearComposition() {
        raw_keys.clear();
        symbols_utf8.clear();
        candidates.clear();
        cursor = 0;
        has_ranking = false;
        in_english = false;
        english_word.clear();
        english_case = 0;
    }

    void rebuildSymbols() {
        symbols_utf8.clear();
        for (char k : raw_keys) {
            if (const char *sym = zy_dachen_symbol(k)) {
                symbols_utf8.append(sym);
            }
        }
    }
};

class ZhiyinEngine final : public fcitx::InputMethodEngineV2 {
public:
    explicit ZhiyinEngine(fcitx::Instance *instance)
        : instance_(instance),
          factory_([](fcitx::InputContext &) { return new ZhiyinState(); }) {
        instance_->inputContextManager().registerProperty("zhiyinState", &factory_);
    }

    void activate(const fcitx::InputMethodEntry &, fcitx::InputContextEvent &event) override {
        auto *ic = event.inputContext();
        readSurroundingContext(ic);
        engine_.precomputeAfterContext();
    }

    void deactivate(const fcitx::InputMethodEntry &, fcitx::InputContextEvent &event) override {
        auto *ic = event.inputContext();
        finishAll(ic);
        engine_.trimAndSave(ZY_TRIM_AGGRESSIVE);
    }

    void reset(const fcitx::InputMethodEntry &, fcitx::InputContextEvent &event) override {
        finishAll(event.inputContext());
    }

    void commitIndex(fcitx::InputContext *ic, size_t idx, bool strict) {
        auto *st = ic->propertyFor(&factory_);
        if (st->raw_keys.empty()) return;

        if (!st->has_ranking) {
            rankAndUpdateUI(ic);
        }

        if (!st->has_ranking || idx >= st->candidates.size()) {
            if (st->has_ranking && strict) {
                updateUI(ic);
                return;
            }
            std::string fallback = st->symbols_utf8;
            clearAndUpdateUI(ic);
            ic->commitString(fallback);
            st->deleted_since_insert = 0;
            engine_.commitText(std::move(fallback));
            return;
        }

        std::string word = st->candidates[idx];
        std::string syms = st->symbols_utf8;
        clearAndUpdateUI(ic);
        ic->commitString(word);
        st->deleted_since_insert = 0;
        engine_.commit(std::move(word), std::move(syms));
    }

    void keyEvent(const fcitx::InputMethodEntry &, fcitx::KeyEvent &event) override {
        auto *ic = event.inputContext();
        auto *st = ic->propertyFor(&factory_);

        if (event.isRelease()) {
            return;
        }

        const fcitx::Key &key = event.key();
        const auto states = key.states();
        const auto sym = key.sym();

        const bool shift = states.test(fcitx::KeyState::Shift);
        const bool ctrl = states.test(fcitx::KeyState::Ctrl);
        const bool alt = states.test(fcitx::KeyState::Alt);
        const bool super = states.test(fcitx::KeyState::Super);
        const bool caps = states.test(fcitx::KeyState::CapsLock);

        /* Alt+Backspace when not composing: undo last committed word */
        if (alt && !ctrl && !super && sym == FcitxKey_BackSpace &&
            st->raw_keys.empty() && !st->in_english) {
            auto undone = engine_.undo(ZY_RANK_TIMEOUT_MS);
            if (undone && !undone->empty()) {
                st->status_banner = "已復原：" + *undone;
                updateUI(ic);
                event.filterAndAccept();
            }
            return;
        }

        if (ctrl || alt || super || caps) {
            finishAll(ic);
            if (sym == FcitxKey_BackSpace || sym == FcitxKey_Delete || sym == FcitxKey_KP_Delete) {
                st->deleted_since_insert += 1;
            }
            return;
        }

        uint32_t uch = fcitx::Key::keySymToUnicode(sym);
        char ch = (uch >= 0x20 && uch <= 0x7E) ? static_cast<char>(uch) : '\0';
        bool app_behind = false;

        /* Clear transient banner on next keypress */
        st->status_banner.clear();

        /* English word mode */
        if (st->in_english) {
            if (sym == FcitxKey_BackSpace) {
                if (shift || st->english_word.size() <= 1) {
                    clearAndUpdateUI(ic);
                } else {
                    st->english_word.pop_back();
                    updateUI(ic);
                }
                event.filterAndAccept();
                return;
            }
            if (sym == FcitxKey_Return || sym == FcitxKey_KP_Enter || sym == FcitxKey_Escape) {
                finishEnglish(ic);
                event.filterAndAccept();
                return;
            }
            if (sym == FcitxKey_Tab || sym == FcitxKey_ISO_Left_Tab) {
                auto forms = englishForms(st->english_word);
                st->english_case = (st->english_case + (shift ? forms.size() - 1 : 1)) % forms.size();
                updateUI(ic);
                event.filterAndAccept();
                return;
            }
            if (ch && std::isalnum(static_cast<unsigned char>(ch))) {
                if (st->english_word.size() < 120) {
                    st->english_word.push_back(ch);
                }
                updateUI(ic);
                event.filterAndAccept();
                return;
            }
            finishEnglish(ic);
            app_behind = true;
        }

        /* Shift + ASCII letter starts an English word */
        if (shift && ch && std::isalpha(static_cast<unsigned char>(ch))) {
            if (!st->raw_keys.empty()) {
                commitIndex(ic, st->cursor, false);
            } else {
                readSurroundingContext(ic);
            }
            st->in_english = true;
            st->english_word.assign(1, ch);
            st->english_case = 0;
            updateUI(ic);
            event.filterAndAccept();
            return;
        }

        /* Active Zhuyin composition keybindings */
        if (!st->raw_keys.empty()) {
            if (sym == FcitxKey_Return || sym == FcitxKey_KP_Enter) {
                commitIndex(ic, st->cursor, true);
                event.filterAndAccept();
                return;
            }
            if (sym == FcitxKey_BackSpace) {
                if (shift) {
                    clearAndUpdateUI(ic);
                } else {
                    st->raw_keys.pop_back();
                    if (st->raw_keys.empty()) {
                        clearAndUpdateUI(ic);
                    } else {
                        rankAndUpdateUI(ic);
                    }
                }
                event.filterAndAccept();
                return;
            }
            if (sym == FcitxKey_Escape) {
                clearAndUpdateUI(ic);
                event.filterAndAccept();
                return;
            }
            if (sym == FcitxKey_Tab || sym == FcitxKey_Down) {
                moveCursor(ic, shift ? -1 : 1);
                event.filterAndAccept();
                return;
            }
            if (sym == FcitxKey_ISO_Left_Tab || sym == FcitxKey_Up) {
                moveCursor(ic, -1);
                event.filterAndAccept();
                return;
            }
            if (sym == FcitxKey_Right || sym == FcitxKey_Page_Down) {
                turnPage(ic, 1);
                event.filterAndAccept();
                return;
            }
            if (sym == FcitxKey_Left || sym == FcitxKey_Page_Up) {
                turnPage(ic, -1);
                event.filterAndAccept();
                return;
            }
            int sidx = ch ? zy_shift_digit_index(ch) : -1;
            if (sidx >= 0) {
                size_t pick = (st->cursor / ZY_PAGE_SIZE) * ZY_PAGE_SIZE + static_cast<size_t>(sidx);
                commitIndex(ic, pick, true);
                event.filterAndAccept();
                return;
            }
        }

        /* Keypad passes straight through */
        if (sym >= FcitxKey_KP_Space && sym <= FcitxKey_KP_9) {
            if (!st->raw_keys.empty()) {
                commitIndex(ic, st->cursor, false);
            }
            return;
        }

        /* Chinese punctuation */
        if (const char *punct = ch ? zy_punctuation_for_char(ch) : nullptr) {
            if (!st->raw_keys.empty()) {
                commitIndex(ic, st->cursor, false);
            }
            ic->commitString(punct);
            st->deleted_since_insert = 0;
            engine_.commitText(punct);
            event.filterAndAccept();
            return;
        }

        /* Dachen Zhuyin symbol */
        if (!shift && ch && zy_dachen_symbol(ch) != nullptr) {
            if (st->raw_keys.empty()) {
                if (zy_is_tone_key(ch)) {
                    return; /* lone space or 3/4/6/7 passes through */
                }
                if (!app_behind) {
                    readSurroundingContext(ic);
                }
            }
            if (st->raw_keys.size() < ZY_MAX_SYMBOLS) {
                st->raw_keys.push_back(ch);
                rankAndUpdateUI(ic);
            }
            event.filterAndAccept();
            return;
        }

        if (!st->raw_keys.empty()) {
            commitIndex(ic, st->cursor, false);
        }
        if (sym == FcitxKey_BackSpace || sym == FcitxKey_Delete || sym == FcitxKey_KP_Delete) {
            st->deleted_since_insert += 1;
        }
    }

private:
    void readSurroundingContext(fcitx::InputContext *ic) {
        auto *st = ic->propertyFor(&factory_);
        int32_t deleted = st->deleted_since_insert;
        if (!ic->capabilityFlags().test(fcitx::CapabilityFlag::SurroundingText) ||
            !ic->surroundingText().isValid()) {
            engine_.setContext("", "", deleted, -1);
            return;
        }

        const auto &surr = ic->surroundingText();
        const std::string &whole = surr.text();
        uint32_t start_c = std::min(surr.cursor(), surr.anchor());
        uint32_t end_c = std::max(surr.cursor(), surr.anchor());

        size_t start_b = zy_utf8_offset_for_chars(whole.c_str(), start_c);
        size_t end_b = zy_utf8_offset_for_chars(whole.c_str(), end_c);

        char before_buf[ZY_CONTEXT_CHARS * 4 + 1];
        char after_buf[ZY_CONTEXT_AFTER_CHARS * 4 + 1];
        bool truncated = false;
        zy_utf8_tail_slice(whole.c_str(), start_b, ZY_CONTEXT_CHARS,
                           before_buf, sizeof(before_buf), &truncated);
        zy_utf8_head_slice(whole.c_str() + end_b, ZY_CONTEXT_AFTER_CHARS,
                           after_buf, sizeof(after_buf));

        engine_.setContext(before_buf, after_buf, deleted, truncated ? 1 : 0);
    }

    void rankAndUpdateUI(fcitx::InputContext *ic) {
        auto *st = ic->propertyFor(&factory_);
        st->rebuildSymbols();

        auto snap = engine_.rank(st->symbols_utf8, st->raw_keys, ZY_RANK_TIMEOUT_MS);
        if (snap) {
            st->has_ranking = (snap->status == ZY_OK || snap->status == ZY_ERR_DEGRADED);
            st->degraded = snap->degraded;
            st->candidates = std::move(snap->candidates);
            st->cursor = 0;
        }
        updateUI(ic);
    }

    void moveCursor(fcitx::InputContext *ic, int step) {
        auto *st = ic->propertyFor(&factory_);
        if (st->candidates.empty()) return;
        int n = static_cast<int>(st->candidates.size());
        int next = (static_cast<int>(st->cursor) + step) % n;
        if (next < 0) next += n;
        st->cursor = static_cast<size_t>(next);
        updateUI(ic);
    }

    void turnPage(fcitx::InputContext *ic, int step) {
        auto *st = ic->propertyFor(&factory_);
        if (st->candidates.empty()) return;
        int pages = static_cast<int>((st->candidates.size() - 1) / ZY_PAGE_SIZE + 1);
        int cur_page = static_cast<int>(st->cursor / ZY_PAGE_SIZE);
        int next_page = (cur_page + step) % pages;
        if (next_page < 0) next_page += pages;
        st->cursor = static_cast<size_t>(next_page * ZY_PAGE_SIZE);
        updateUI(ic);
    }

    void finishEnglish(fcitx::InputContext *ic) {
        auto *st = ic->propertyFor(&factory_);
        if (!st->in_english) return;
        auto forms = englishForms(st->english_word);
        std::string word = forms[st->english_case % forms.size()];
        clearAndUpdateUI(ic);
        ic->commitString(word);
        st->deleted_since_insert = 0;
        engine_.commitEnglish(std::move(word));
    }

    void finishAll(fcitx::InputContext *ic) {
        auto *st = ic->propertyFor(&factory_);
        if (!st->raw_keys.empty()) {
            commitIndex(ic, st->cursor, false);
        }
        finishEnglish(ic);
    }

    void clearAndUpdateUI(fcitx::InputContext *ic) {
        auto *st = ic->propertyFor(&factory_);
        st->clearComposition();
        updateUI(ic);
    }

    void updateUI(fcitx::InputContext *ic) {
        auto *st = ic->propertyFor(&factory_);
        auto &panel = ic->inputPanel();
        panel.reset();

        if (st->in_english) {
            auto forms = englishForms(st->english_word);
            const std::string &shown = forms[st->english_case % forms.size()];
            fcitx::Text preedit(shown, fcitx::TextFormatFlag::Underline);
            preedit.setCursor(static_cast<int>(shown.size()));
            if (ic->capabilityFlags().test(fcitx::CapabilityFlag::Preedit)) {
                panel.setClientPreedit(preedit);
            } else {
                panel.setPreedit(preedit);
            }
            ic->updatePreedit();
            ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
            return;
        }

        if (!st->raw_keys.empty()) {
            fcitx::Text preedit(st->symbols_utf8, fcitx::TextFormatFlag::Underline);
            preedit.setCursor(static_cast<int>(st->symbols_utf8.size()));
            if (ic->capabilityFlags().test(fcitx::CapabilityFlag::Preedit)) {
                panel.setClientPreedit(preedit);
            } else {
                panel.setPreedit(preedit);
            }

            if (!st->candidates.empty()) {
                auto list = std::make_unique<fcitx::CommonCandidateList>();
                list->setPageSize(ZY_PAGE_SIZE);
                list->setLayoutHint(fcitx::CandidateLayoutHint::Vertical);
                fcitx::KeyList sel_keys = {
                    fcitx::Key(FcitxKey_exclam),
                    fcitx::Key(FcitxKey_at),
                    fcitx::Key(FcitxKey_numbersign),
                    fcitx::Key(FcitxKey_dollar),
                };
                list->setSelectionKey(sel_keys);
                std::vector<std::string> labels;
                labels.reserve(ZY_PAGE_SIZE);
                for (int i = 0; i < ZY_PAGE_SIZE; ++i) {
                    labels.push_back("\xE2\x87\xA7" + std::to_string(i + 1) + " ");
                }
                list->setLabels(labels);

                size_t page_start = (st->cursor / ZY_PAGE_SIZE) * ZY_PAGE_SIZE;
                size_t page_end = std::min(page_start + ZY_PAGE_SIZE, st->candidates.size());
                for (size_t i = page_start; i < page_end; ++i) {
                    list->append<ZhiyinCandidateWord>(this, st->candidates[i], i);
                }
                list->setGlobalCursorIndex(static_cast<int>(st->cursor - page_start));
                panel.setCandidateList(std::move(list));

                size_t pages = (st->candidates.size() - 1) / ZY_PAGE_SIZE + 1;
                size_t page = st->cursor / ZY_PAGE_SIZE + 1;
                std::string aux = std::to_string(page) + "/" + std::to_string(pages);
                if (st->degraded) {
                    aux += " (詞庫)";
                }
                panel.setAuxUp(fcitx::Text(aux));
            } else {
                panel.setAuxUp(fcitx::Text(
                    st->has_ranking ? "沒有符合的詞" : "知音引擎載入中…（Enter 送出注音）"
                ));
            }
        } else if (!st->status_banner.empty()) {
            panel.setAuxUp(fcitx::Text(st->status_banner));
        }

        ic->updatePreedit();
        ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
    }

    fcitx::Instance *instance_;
    fcitx::FactoryFor<ZhiyinState> factory_;
    SerialEngine engine_;
};

void ZhiyinCandidateWord::select(fcitx::InputContext *ic) const {
    engine_->commitIndex(ic, index_, true);
}

class ZhiyinFactory final : public fcitx::AddonFactory {
public:
    fcitx::AddonInstance *create(fcitx::AddonManager *manager) override {
        return new ZhiyinEngine(manager->instance());
    }
};

} /* namespace zhiyin_fcitx5 */

FCITX_ADDON_FACTORY(zhiyin_fcitx5::ZhiyinFactory);
