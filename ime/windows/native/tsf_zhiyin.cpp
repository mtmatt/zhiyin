/*
 * 知音 (Zhiyin v1.0) Native Windows TSF (Text Services Framework) COM DLL.
 *
 * Zero Python, zero PIME, zero TCP/named-pipe daemon.
 * Calls `zy_engine_*` directly via `zhiyin_bridge.hpp` -> `zhiyin_core.h`
 * (linked against `zhiyin_core.dll`).
 *
 * Implements:
 *   - COM in-process server (`DllGetClassObject`, `DllCanUnloadNow`,
 *     `DllRegisterServer`, `DllUnregisterServer`)
 *   - `ITfTextInputProcessorEx` + `ITfThreadMgrEventSink` + `ITfKeyEventSink`
 *     + `ITfCompositionSink`
 *   - Native Win32 DPI-aware floating candidate list window (`⇧1`..`⇧4`,
 *     page counter, highlight bar, positioned at TSF caret `GetTextExt`)
 *   - Dachen keymap, candidate paging, surrounding text (`ITfContext` ->
 *     `zy_engine_set_context`), commit/English/punctuation/undo (`zy_engine_undo`),
 *     and `zy_engine_trim(ZY_TRIM_LIGHT)` on deactivate/focus-out (plus idle trim).
 */

#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#define WIN32_LEAN_AND_MEAN

#include <windows.h>
#include <msctf.h>
#include <olectl.h>
#include <shlobj.h>
#include <shlwapi.h>

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "zhiyin_bridge.hpp"

namespace {

/* ============================================================================
 * Stable COM CLSID & TSF Profile GUID for 知音 (Zhiyin Native TSF)
 * ============================================================================ */

// {4A2D9C6E-1F83-4B27-9D5E-8C3A7F1E2B40}
static const CLSID CLSID_ZhiyinTextService = {
    0x4a2d9c6e, 0x1f83, 0x4b27, {0x9d, 0x5e, 0x8c, 0x3a, 0x7f, 0x1e, 0x2b, 0x40}
};

// {7F8E2C4A-9B31-4D6E-A123-5C8B9E0D4A21} (matches legacy Zhiyin profile GUID)
static const GUID GUID_ZhiyinProfile = {
    0x7f8e2c4a, 0x9b31, 0x4d6e, {0xa1, 0x23, 0x5c, 0x8b, 0x9e, 0x0d, 0x4a, 0x21}
};

static const LANGID kZhiyinLangId = MAKELANGID(LANG_CHINESE, SUBLANG_CHINESE_TRADITIONAL);
static const wchar_t kServiceDesc[] = L"\x77E5\x97F3 (Zhiyin)"; /* 知音 (Zhiyin) */
static const wchar_t kCandWndClass[] = L"ZhiyinTSFCandidateWindow";

HINSTANCE g_hInst = nullptr;
std::atomic<LONG> g_dllRefCount{0};

std::wstring utf8ToWide(const std::string &utf8) {
    if (utf8.empty()) return {};
    std::u16string u16 = zhiyin::utf8_to_utf16(utf8);
    return std::wstring(reinterpret_cast<const wchar_t *>(u16.data()), u16.size());
}

std::string wideToUtf8(const wchar_t *wstr, int len = -1) {
    if (!wstr || len == 0) return {};
    size_t ulen = (len < 0) ? wcslen(wstr) : static_cast<size_t>(len);
    return zhiyin::utf16_to_utf8(reinterpret_cast<const char16_t *>(wstr), ulen);
}

struct WinSettings {
    bool english_until_enter = false;
    bool shift_toggles = false;
};

WinSettings loadWindowsSettings() {
    WinSettings s;
    wchar_t localAppData[MAX_PATH] = {};
    if (FAILED(SHGetFolderPathW(nullptr, CSIDL_LOCAL_APPDATA, nullptr, 0, localAppData))) {
        return s;
    }
    std::wstring path = std::wstring(localAppData) + L"\\Zhiyin\\settings.json";
    HANDLE hFile = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        return s;
    }
    char buf[4096] = {};
    DWORD readBytes = 0;
    BOOL ok = ReadFile(hFile, buf, static_cast<DWORD>(sizeof(buf) - 1), &readBytes, nullptr);
    CloseHandle(hFile);
    if (!ok || readBytes == 0) return s;

    std::string content(buf, readBytes);
    bool val = false;
    if (zhiyin::parse_json_bool_field(content, "english_until_enter", val)) {
        s.english_until_enter = val;
    }
    if (zhiyin::parse_json_bool_field(content, "shift_toggles", val)) {
        s.shift_toggles = val;
    }
    return s;
}

bool fileExistsW(const std::wstring &p) {
    DWORD attr = GetFileAttributesW(p.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

bool dirExistsW(const std::wstring &p) {
    DWORD attr = GetFileAttributesW(p.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY);
}

std::wstring getModuleDir() {
    wchar_t buf[MAX_PATH] = {};
    DWORD len = GetModuleFileNameW(g_hInst, buf, MAX_PATH);
    if (len == 0 || len >= MAX_PATH) return L".";
    PathRemoveFileSpecW(buf);
    return buf;
}

/* Resolve installed layout: <InstallDir>\bin\zhiyin_tsf.dll, <InstallDir>\data, <InstallDir>\packs */
zhiyin::BridgeConfig resolveWindowsConfig() {
    zhiyin::BridgeConfig cfg;
    std::wstring modDir = getModuleDir();
    std::wstring rootDir = modDir;
    if (!dirExistsW(rootDir + L"\\data")) {
        wchar_t parent[MAX_PATH] = {};
        wcsncpy_s(parent, rootDir.c_str(), _TRUNCATE);
        PathRemoveFileSpecW(parent);
        if (dirExistsW(std::wstring(parent) + L"\\data")) {
            rootDir = parent;
        }
    }

    std::wstring dataDir = rootDir + L"\\data";
    cfg.data_dir = wideToUtf8(dataDir.c_str());

    if (fileExistsW(dataDir + L"\\lexicon.zylx")) {
        cfg.lexicon_mmap = wideToUtf8((dataDir + L"\\lexicon.zylx").c_str());
    }
    if (fileExistsW(dataDir + L"\\corpora\\ptt\\char3.zyng")) {
        cfg.ngram_mmap = wideToUtf8((dataDir + L"\\corpora\\ptt\\char3.zyng").c_str());
    } else if (fileExistsW(dataDir + L"\\ngram.zyng")) {
        cfg.ngram_mmap = wideToUtf8((dataDir + L"\\ngram.zyng").c_str());
    }
    if (dirExistsW(dataDir + L"\\models\\v03")) {
        cfg.v03_dir = wideToUtf8((dataDir + L"\\models\\v03").c_str());
    }

    static const wchar_t *const kModels[] = {
        L"zhiyin-2.1-motif-0.1b-q8_0.gguf",
        L"zhiyin-2.1-tone-30m-q8_0.gguf",
        nullptr
    };
    for (int i = 0; kModels[i]; ++i) {
        std::wstring gguf = dataDir + L"\\models\\" + kModels[i];
        if (fileExistsW(gguf)) {
            cfg.gguf_path = wideToUtf8(gguf.c_str());
            if (gguf.size() > 5) {
                std::wstring stem = gguf.substr(0, gguf.size() - 5);
                std::wstring ple = stem + L".ple_layer0.zyple";
                if (fileExistsW(ple)) {
                    cfg.ple_path = wideToUtf8(ple.c_str());
                }
                std::wstring tokStem = stem + L".tokenizer.json";
                if (fileExistsW(tokStem)) {
                    cfg.tokenizer_path = wideToUtf8(tokStem.c_str());
                }
            }
            break;
        }
    }

    if (cfg.tokenizer_path.empty() && fileExistsW(dataDir + L"\\models\\tokenizer.json")) {
        cfg.tokenizer_path = wideToUtf8((dataDir + L"\\models\\tokenizer.json").c_str());
    }
    if (cfg.tokenizer_path.empty() && fileExistsW(dataDir + L"\\models\\tokenizer.zytok")) {
        cfg.tokenizer_path = wideToUtf8((dataDir + L"\\models\\tokenizer.zytok").c_str());
    }
    if (dirExistsW(rootDir + L"\\packs")) {
        cfg.builtin_packs_dir = wideToUtf8((rootDir + L"\\packs").c_str());
    }

    wchar_t localAppData[MAX_PATH] = {};
    if (SUCCEEDED(SHGetFolderPathW(nullptr, CSIDL_LOCAL_APPDATA, nullptr, 0, localAppData))) {
        std::wstring userDir = std::wstring(localAppData) + L"\\Zhiyin";
        CreateDirectoryW(userDir.c_str(), nullptr);
        /* Leave cfg.personal_path empty by default so zy_engine_create honors
         * config.json's sync_dir (H2). */
        cfg.config_path = wideToUtf8((userDir + L"\\config.json").c_str());
        cfg.user_packs_dir = wideToUtf8((userDir + L"\\packs").c_str());
    }
    return cfg;
}

/* ============================================================================
 * Floating Native Win32 Candidate List UI Window
 * ============================================================================ */

class CandidateWindow {
public:
    CandidateWindow() = default;
    ~CandidateWindow() { destroy(); }

    void create() {
        if (hwnd_) return;
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.style = CS_HREDRAW | CS_VREDRAW | CS_DROPSHADOW;
        wc.lpfnWndProc = wndProc;
        wc.hInstance = g_hInst;
        wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
        wc.lpszClassName = kCandWndClass;
        RegisterClassExW(&wc);

        hwnd_ = CreateWindowExW(
            WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
            kCandWndClass,
            L"",
            WS_POPUP | WS_BORDER,
            0, 0, 180, 120,
            nullptr, nullptr, g_hInst, this
        );
        font_ = CreateFontW(
            -18, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
            DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
            CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS,
            L"Microsoft JhengHei UI"
        );
    }

    void destroy() {
        if (hwnd_) {
            DestroyWindow(hwnd_);
            hwnd_ = nullptr;
        }
        if (font_) {
            DeleteObject(font_);
            font_ = nullptr;
        }
    }

    void show(const zhiyin::CandidatePageView &page, const RECT &caretRect) {
        if (!hwnd_) create();
        if (!hwnd_) return;
        page_ = page;

        int rowH = 28;
        int headerH = 22;
        int pad = 8;
        int rows = static_cast<int>(page_.items.empty() ? 1 : page_.items.size());
        int w = 220;
        int h = pad * 2 + headerH + rows * rowH;

        int x = caretRect.left;
        int y = caretRect.bottom + 4;

        HMONITOR mon = MonitorFromRect(&caretRect, MONITOR_DEFAULTTONEAREST);
        MONITORINFO mi{};
        mi.cbSize = sizeof(mi);
        if (GetMonitorInfoW(mon, &mi)) {
            if (x + w > mi.rcWork.right) x = mi.rcWork.right - w;
            if (x < mi.rcWork.left) x = mi.rcWork.left;
            if (y + h > mi.rcWork.bottom) y = caretRect.top - h - 4;
            if (y < mi.rcWork.top) y = mi.rcWork.top;
        }

        SetWindowPos(hwnd_, HWND_TOPMOST, x, y, w, h, SWP_NOACTIVATE | SWP_SHOWWINDOW);
        InvalidateRect(hwnd_, nullptr, TRUE);
    }

    void hide() {
        if (hwnd_) {
            ShowWindow(hwnd_, SW_HIDE);
        }
    }

private:
    static LRESULT CALLBACK wndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        CandidateWindow *self = nullptr;
        if (msg == WM_NCCREATE) {
            auto *cs = reinterpret_cast<CREATESTRUCTW *>(lp);
            self = static_cast<CandidateWindow *>(cs->lpCreateParams);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        } else {
            self = reinterpret_cast<CandidateWindow *>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        }
        if (msg == WM_PAINT && self) {
            self->onPaint();
            return 0;
        }
        if (msg == WM_MOUSEACTIVATE) {
            return MA_NOACTIVATE;
        }
        return DefWindowProcW(hwnd, msg, wp, lp);
    }

    void onPaint() {
        PAINTSTRUCT ps;
        HDC hdc = BeginPaint(hwnd_, &ps);
        RECT rc;
        GetClientRect(hwnd_, &rc);

        HBRUSH bg = CreateSolidBrush(RGB(252, 252, 252));
        FillRect(hdc, &rc, bg);
        DeleteObject(bg);

        HFONT oldFont = font_ ? static_cast<HFONT>(SelectObject(hdc, font_)) : nullptr;
        SetBkMode(hdc, TRANSPARENT);

        int pad = 8;
        int headerH = 22;
        int rowH = 28;

        /* Header: page indicator or status */
        std::wstring header;
        if (!page_.items.empty()) {
            header = std::to_wstring(page_.page_number) + L"/" + std::to_wstring(page_.total_pages);
            if (page_.degraded) header += L" (\x8A5E\x5EAB)"; /* (詞庫) */
        } else {
            header = page_.has_ranking
                ? L"\x6C92\x6709\x7B26\x5408\x7684\x8A5E"       /* 沒有符合的詞 */
                : L"\x77E5\x97F3\x8F09\x5165\x4E2D\x2026";      /* 知音載入中… */
        }
        RECT hrc = {pad, pad, rc.right - pad, pad + headerH};
        SetTextColor(hdc, RGB(110, 110, 110));
        DrawTextW(hdc, header.c_str(), -1, &hrc, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        /* Candidate rows */
        for (size_t i = 0; i < page_.items.size(); ++i) {
            RECT rrc = {
                pad,
                pad + headerH + static_cast<int>(i) * rowH,
                rc.right - pad,
                pad + headerH + static_cast<int>(i + 1) * rowH
            };
            bool sel = (i == page_.selected_on_page);
            if (sel) {
                HBRUSH hi = CreateSolidBrush(RGB(0, 120, 215));
                FillRect(hdc, &rrc, hi);
                DeleteObject(hi);
                SetTextColor(hdc, RGB(255, 255, 255));
            } else {
                SetTextColor(hdc, RGB(24, 24, 24));
            }
            std::wstring label = L"\x21E7" + std::to_wstring(i + 1) + L"  " + utf8ToWide(page_.items[i]);
            RECT trc = rrc;
            trc.left += 6;
            DrawTextW(hdc, label.c_str(), -1, &trc, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        }

        if (oldFont) SelectObject(hdc, oldFont);
        EndPaint(hwnd_, &ps);
    }

    HWND hwnd_ = nullptr;
    HFONT font_ = nullptr;
    zhiyin::CandidatePageView page_;
};

/* ============================================================================
 * TSF Text Service COM Object
 * ============================================================================ */

class ZhiyinTextService;

/* Edit session: update or start composition string & locate caret rect. */
class UpdateCompositionSession final : public ITfEditSession {
public:
    UpdateCompositionSession(
        ZhiyinTextService *svc,
        ITfContext *ctx,
        std::wstring compText,
        bool commitMode
    ) : svc_(svc), ctx_(ctx), text_(std::move(compText)), commit_(commitMode) {
        if (ctx_) ctx_->AddRef();
    }

    ~UpdateCompositionSession() {
        if (ctx_) ctx_->Release();
    }

    STDMETHODIMP QueryInterface(REFIID riid, void **ppvObj) override {
        if (!ppvObj) return E_INVALIDARG;
        *ppvObj = nullptr;
        if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_ITfEditSession)) {
            *ppvObj = static_cast<ITfEditSession *>(this);
            AddRef();
            return S_OK;
        }
        return E_NOINTERFACE;
    }
    STDMETHODIMP_(ULONG) AddRef() override { return static_cast<ULONG>(++ref_); }
    STDMETHODIMP_(ULONG) Release() override {
        ULONG r = static_cast<ULONG>(--ref_);
        if (r == 0) delete this;
        return r;
    }

    STDMETHODIMP DoEditSession(TfEditCookie ec) override;

private:
    std::atomic<LONG> ref_{1};
    ZhiyinTextService *svc_;
    ITfContext *ctx_;
    std::wstring text_;
    bool commit_;
};

/* Edit session: read surrounding text before/after cursor into engine context. */
class ReadContextSession final : public ITfEditSession {
public:
    ReadContextSession(ZhiyinTextService *svc, ITfContext *ctx, int32_t deleted)
        : svc_(svc), ctx_(ctx), deleted_(deleted) {
        if (ctx_) ctx_->AddRef();
    }
    ~ReadContextSession() {
        if (ctx_) ctx_->Release();
    }

    STDMETHODIMP QueryInterface(REFIID riid, void **ppvObj) override {
        if (!ppvObj) return E_INVALIDARG;
        *ppvObj = nullptr;
        if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_ITfEditSession)) {
            *ppvObj = static_cast<ITfEditSession *>(this);
            AddRef();
            return S_OK;
        }
        return E_NOINTERFACE;
    }
    STDMETHODIMP_(ULONG) AddRef() override { return static_cast<ULONG>(++ref_); }
    STDMETHODIMP_(ULONG) Release() override {
        ULONG r = static_cast<ULONG>(--ref_);
        if (r == 0) delete this;
        return r;
    }

    STDMETHODIMP DoEditSession(TfEditCookie ec) override;

private:
    std::atomic<LONG> ref_{1};
    ZhiyinTextService *svc_;
    ITfContext *ctx_;
    int32_t deleted_;
};

/* Edit session: unconditionally end any active composition on its owning context. */
class EndCompositionSession final : public ITfEditSession {
public:
    EndCompositionSession(ZhiyinTextService *svc, ITfContext *ctx)
        : svc_(svc), ctx_(ctx) {
        if (ctx_) ctx_->AddRef();
    }
    ~EndCompositionSession() {
        if (ctx_) ctx_->Release();
    }

    STDMETHODIMP QueryInterface(REFIID riid, void **ppvObj) override {
        if (!ppvObj) return E_INVALIDARG;
        *ppvObj = nullptr;
        if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_ITfEditSession)) {
            *ppvObj = static_cast<ITfEditSession *>(this);
            AddRef();
            return S_OK;
        }
        return E_NOINTERFACE;
    }
    STDMETHODIMP_(ULONG) AddRef() override { return static_cast<ULONG>(++ref_); }
    STDMETHODIMP_(ULONG) Release() override {
        ULONG r = static_cast<ULONG>(--ref_);
        if (r == 0) delete this;
        return r;
    }

    STDMETHODIMP DoEditSession(TfEditCookie ec) override;

private:
    std::atomic<LONG> ref_{1};
    ZhiyinTextService *svc_;
    ITfContext *ctx_;
};

class ZhiyinTextService final
    : public ITfTextInputProcessorEx,
      public ITfThreadMgrEventSink,
      public ITfKeyEventSink,
      public ITfCompositionSink {
public:
    ZhiyinTextService() { ++g_dllRefCount; }
    ~ZhiyinTextService() {
        releaseCompositionHandles();
        candWnd_.destroy();
        bridge_.shutdown();
        --g_dllRefCount;
    }

    /* IUnknown */
    STDMETHODIMP QueryInterface(REFIID riid, void **ppvObj) override {
        if (!ppvObj) return E_INVALIDARG;
        *ppvObj = nullptr;
        if (IsEqualIID(riid, IID_IUnknown) ||
            IsEqualIID(riid, IID_ITfTextInputProcessor) ||
            IsEqualIID(riid, IID_ITfTextInputProcessorEx)) {
            *ppvObj = static_cast<ITfTextInputProcessorEx *>(this);
        } else if (IsEqualIID(riid, IID_ITfThreadMgrEventSink)) {
            *ppvObj = static_cast<ITfThreadMgrEventSink *>(this);
        } else if (IsEqualIID(riid, IID_ITfKeyEventSink)) {
            *ppvObj = static_cast<ITfKeyEventSink *>(this);
        } else if (IsEqualIID(riid, IID_ITfCompositionSink)) {
            *ppvObj = static_cast<ITfCompositionSink *>(this);
        } else {
            return E_NOINTERFACE;
        }
        AddRef();
        return S_OK;
    }

    STDMETHODIMP_(ULONG) AddRef() override { return static_cast<ULONG>(++ref_); }
    STDMETHODIMP_(ULONG) Release() override {
        ULONG r = static_cast<ULONG>(--ref_);
        if (r == 0) delete this;
        return r;
    }

    /* ITfTextInputProcessor / ITfTextInputProcessorEx */
    STDMETHODIMP Activate(ITfThreadMgr *ptim, TfClientId tid) override {
        return ActivateEx(ptim, tid, 0);
    }

    STDMETHODIMP ActivateEx(ITfThreadMgr *ptim, TfClientId tid, DWORD) override {
        threadMgr_ = ptim;
        if (threadMgr_) threadMgr_->AddRef();
        clientId_ = tid;

        settings_ = loadWindowsSettings();
        if (!settings_.shift_toggles) {
            bypassEnglish_ = false;
        }
        bridge_.init(resolveWindowsConfig());
        candWnd_.create();

        ITfSource *src = nullptr;
        if (threadMgr_ && SUCCEEDED(threadMgr_->QueryInterface(IID_ITfSource, reinterpret_cast<void **>(&src)))) {
            src->AdviseSink(IID_ITfThreadMgrEventSink, static_cast<ITfThreadMgrEventSink *>(this), &threadMgrCookie_);
            src->Release();
        }
        ITfKeystrokeMgr *km = nullptr;
        if (threadMgr_ && SUCCEEDED(threadMgr_->QueryInterface(IID_ITfKeystrokeMgr, reinterpret_cast<void **>(&km)))) {
            km->AdviseKeyEventSink(clientId_, static_cast<ITfKeyEventSink *>(this), TRUE);
            km->Release();
        }
        return S_OK;
    }

    STDMETHODIMP Deactivate() override {
        /* Commit/end any active composition on its owning ITfContext before
         * tearing down sinks and shutting down worker threads outside Loader Lock (H4). */
        endActiveComposition(nullptr);

        if (threadMgr_) {
            ITfKeystrokeMgr *km = nullptr;
            if (SUCCEEDED(threadMgr_->QueryInterface(IID_ITfKeystrokeMgr, reinterpret_cast<void **>(&km)))) {
                km->UnadviseKeyEventSink(clientId_);
                km->Release();
            }
            ITfSource *src = nullptr;
            if (SUCCEEDED(threadMgr_->QueryInterface(IID_ITfSource, reinterpret_cast<void **>(&src)))) {
                if (threadMgrCookie_ != TF_INVALID_COOKIE) {
                    src->UnadviseSink(threadMgrCookie_);
                    threadMgrCookie_ = TF_INVALID_COOKIE;
                }
                src->Release();
            }
            threadMgr_->Release();
            threadMgr_ = nullptr;
        }

        releaseCompositionHandles();
        comp_.clear();
        candWnd_.destroy();
        bridge_.trim(ZY_TRIM_LIGHT);
        bridge_.shutdown();
        return S_OK;
    }

    /* ITfThreadMgrEventSink */
    STDMETHODIMP OnInitDocumentMgr(ITfDocumentMgr *) override { return S_OK; }
    STDMETHODIMP OnUninitDocumentMgr(ITfDocumentMgr *) override { return S_OK; }
    STDMETHODIMP OnPushContext(ITfContext *) override { return S_OK; }
    STDMETHODIMP OnPopContext(ITfContext *) override { return S_OK; }
    STDMETHODIMP OnSetFocus(ITfDocumentMgr *pdimFocus, ITfDocumentMgr *pdimPrevFocus) override {
        if (!pdimFocus || pdimFocus != pdimPrevFocus) {
            endActiveComposition(nullptr);
            candWnd_.hide();
            bridge_.saveIfDirty();
            bridge_.trim(ZY_TRIM_LIGHT);
        }
        if (pdimFocus) {
            settings_ = loadWindowsSettings();
            if (!settings_.shift_toggles) {
                bypassEnglish_ = false;
            }
        }
        return S_OK;
    }

    /* ITfCompositionSink */
    STDMETHODIMP OnCompositionTerminated(TfEditCookie, ITfComposition *) override {
        releaseCompositionHandles();
        bridge_.cancelPendingRanks();
        comp_.clear();
        candWnd_.hide();
        return S_OK;
    }

    /* ITfKeyEventSink */
    STDMETHODIMP OnSetFocus(BOOL fForeground) override {
        if (!fForeground) {
            endActiveComposition(nullptr);
            candWnd_.hide();
            bridge_.saveIfDirty();
            bridge_.trim(ZY_TRIM_LIGHT);
        }
        return S_OK;
    }

    STDMETHODIMP OnTestKeyDown(ITfContext *, WPARAM wParam, LPARAM, BOOL *pfEaten) override {
        *pfEaten = shouldEatKeyDown(wParam) ? TRUE : FALSE;
        return S_OK;
    }

    STDMETHODIMP OnTestKeyUp(ITfContext *, WPARAM wParam, LPARAM, BOOL *pfEaten) override {
        if (settings_.shift_toggles && wParam == VK_SHIFT && shiftAlone_) {
            auto elapsed = std::chrono::steady_clock::now() - shiftDownAt_;
            if (std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() < 350) {
                *pfEaten = TRUE;
                return S_OK;
            }
        }
        *pfEaten = FALSE;
        return S_OK;
    }

    STDMETHODIMP OnKeyUp(ITfContext *pic, WPARAM wParam, LPARAM, BOOL *pfEaten) override {
        *pfEaten = FALSE;
        if (settings_.shift_toggles && wParam == VK_SHIFT && shiftAlone_) {
            shiftAlone_ = false;
            auto elapsed = std::chrono::steady_clock::now() - shiftDownAt_;
            if (std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() < 350) {
                if (comp_.isComposing()) {
                    commitSelected(pic, "", -1, false);
                }
                bypassEnglish_ = !bypassEnglish_;
                *pfEaten = TRUE;
            }
        }
        return S_OK;
    }

    STDMETHODIMP OnKeyDown(ITfContext *pic, WPARAM wParam, LPARAM, BOOL *pfEaten) override {
        *pfEaten = handleKeyDown(pic, wParam) ? TRUE : FALSE;
        return S_OK;
    }

    STDMETHODIMP OnPreservedKey(ITfContext *, REFGUID, BOOL *pfEaten) override {
        *pfEaten = FALSE;
        return S_OK;
    }

    /* Helpers invoked by edit sessions */
    ITfComposition *&compositionRef() { return composition_; }
    ITfContext *compositionContext() const { return compositionCtx_; }
    void setCompositionContext(ITfContext *ctx) {
        if (compositionCtx_ == ctx) return;
        if (compositionCtx_) compositionCtx_->Release();
        compositionCtx_ = ctx;
        if (compositionCtx_) compositionCtx_->AddRef();
    }
    void releaseCompositionHandles() {
        if (composition_) {
            composition_->Release();
            composition_ = nullptr;
        }
        if (compositionCtx_) {
            compositionCtx_->Release();
            compositionCtx_ = nullptr;
        }
    }
    zhiyin::ZhiyinEngineBridge &bridge() { return bridge_; }
    void updateCaretRect(const RECT &rc) { lastCaretRect_ = rc; }

    void refreshCandidateWindow() {
        if (comp_.isZhuyinComposing()) {
            candWnd_.show(comp_.currentPage(), lastCaretRect_);
        } else {
            candWnd_.hide();
        }
    }

private:
    /* Side-effect-free ASCII translation (never calls ToUnicode, so kernel
     * dead-key state is never mutated during OnTestKeyDown). */
    static char translateAsciiCharPure(WPARAM vk, bool shift) noexcept {
        if (vk >= 'A' && vk <= 'Z') {
            return shift ? static_cast<char>(vk) : static_cast<char>(vk - 'A' + 'a');
        }
        if (vk >= '0' && vk <= '9') {
            static const char kShiftedDigits[] = ")!@#$%^&*(";
            return shift ? kShiftedDigits[vk - '0'] : static_cast<char>(vk);
        }
        switch (vk) {
            case VK_SPACE:      return ' ';
            case VK_OEM_1:      return shift ? ':' : ';';
            case VK_OEM_PLUS:   return shift ? '+' : '=';
            case VK_OEM_COMMA:  return shift ? '<' : ',';
            case VK_OEM_MINUS:  return shift ? '_' : '-';
            case VK_OEM_PERIOD: return shift ? '>' : '.';
            case VK_OEM_2:      return shift ? '?' : '/';
            case VK_OEM_3:      return shift ? '~' : '`';
            case VK_OEM_4:      return shift ? '{' : '[';
            case VK_OEM_5:      return shift ? '|' : '\\';
            case VK_OEM_6:      return shift ? '}' : ']';
            case VK_OEM_7:      return shift ? '"' : '\'';
            default:            break;
        }
        UINT mapped = MapVirtualKeyW(static_cast<UINT>(vk), MAPVK_VK_TO_CHAR);
        if ((mapped & 0x80000000u) == 0) {
            wchar_t ch = static_cast<wchar_t>(mapped & 0xFFFFu);
            if (ch >= 0x20 && ch <= 0x7E) {
                if (!shift && ch >= 'A' && ch <= 'Z') {
                    return static_cast<char>(ch - 'A' + 'a');
                }
                return static_cast<char>(ch);
            }
        }
        return '\0';
    }

    /* Strictly const and side-effect-free (M2): never mutates state or calls ToUnicode. */
    bool shouldEatKeyDown(WPARAM vk) const {
        bool ctrl = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
        bool alt = (GetKeyState(VK_MENU) & 0x8000) != 0;
        bool shift = (GetKeyState(VK_SHIFT) & 0x8000) != 0;

        if (alt && !ctrl && vk == VK_BACK && !comp_.isComposing()) {
            return true; /* Alt+Backspace: engine undo */
        }
        if (ctrl || alt) return false;
        if (vk == VK_SHIFT) {
            /* Only inspect VK_SHIFT in OnKeyDown when shift_toggles is explicitly enabled. */
            return settings_.shift_toggles;
        }
        if ((GetKeyState(VK_CAPITAL) & 0x0001) != 0 || bypassEnglish_) {
            return false;
        }
        if (comp_.isComposing()) {
            return true;
        }
        char ch = translateAsciiCharPure(vk, shift);
        if (shift && ch && std::isalpha(static_cast<unsigned char>(ch))) {
            return true; /* Shift+letter starts English word */
        }
        if (ch && zhiyin::punctuation_for_char(ch) != nullptr) {
            return true;
        }
        if (!shift && ch && zhiyin::dachen_symbol(ch) != nullptr) {
            return !zhiyin::is_tone_key(ch);
        }
        return false;
    }

    void requestCompositionEdit(ITfContext *pic, const std::string &utf8, bool commit) {
        ITfContext *target = pic ? pic : compositionCtx_;
        if (!target) return;
        HRESULT hrSession = S_OK;
        auto *session = new UpdateCompositionSession(this, target, utf8ToWide(utf8), commit);
        target->RequestEditSession(clientId_, session, TF_ES_SYNC | TF_ES_READWRITE, &hrSession);
        session->Release();
    }

    void endActiveComposition(ITfContext *pic) {
        ITfContext *target = pic ? pic : compositionCtx_;
        if (comp_.isComposing() && target) {
            commitSelected(target, "", -1, false);
        }
        if (composition_ && compositionCtx_) {
            HRESULT hrSession = S_OK;
            auto *session = new EndCompositionSession(this, compositionCtx_);
            HRESULT hr = compositionCtx_->RequestEditSession(
                clientId_, session, TF_ES_SYNC | TF_ES_READWRITE, &hrSession);
            session->Release();
            if (FAILED(hr) || FAILED(hrSession)) {
                releaseCompositionHandles();
            }
        } else if (composition_ || compositionCtx_) {
            releaseCompositionHandles();
        }
        if (comp_.isComposing()) {
            bridge_.cancelPendingRanks();
            comp_.clear();
        }
        candWnd_.hide();
    }

    void requestReadContext(ITfContext *pic) {
        if (!pic) return;
        HRESULT hrSession = S_OK;
        /* Pass -1 (unknown deleted count) since non-eaten app backspaces are not
         * intercepted in OnTestKeyDown. */
        auto *session = new ReadContextSession(this, pic, -1);
        pic->RequestEditSession(clientId_, session, TF_ES_SYNC | TF_ES_READ, &hrSession);
        session->Release();
    }

    void rankAndDisplay(ITfContext *pic) {
        requestCompositionEdit(pic, comp_.compositionDisplayUtf8(), false);
        auto snap = bridge_.rank(comp_.symbolsUtf8(), comp_.rawKeys(), zhiyin::kRankTimeoutMs);
        if (snap) {
            comp_.applyRankSnapshot(*snap);
        }
        refreshCandidateWindow();
    }

    void commitSelected(ITfContext *pic, const std::string &suffix, int onPage = -1, bool strict = false) {
        if (comp_.isEnglishComposing()) {
            std::string word = comp_.compositionDisplayUtf8();
            comp_.clear();
            candWnd_.hide();
            requestCompositionEdit(pic, word + suffix, true);
            bridge_.commitEnglish(std::move(word));
            return;
        }
        if (!comp_.isZhuyinComposing()) {
            if (!suffix.empty()) {
                requestCompositionEdit(pic, suffix, true);
            }
            return;
        }
        if (!comp_.hasRanking()) {
            rankAndDisplay(pic);
        }
        auto picked = comp_.candidateAtPageIndex(onPage);
        std::string syms = comp_.symbolsUtf8();
        if (picked) {
            size_t global_idx = picked->global_index;
            std::string word = std::move(picked->word);
            comp_.clear();
            candWnd_.hide();
            requestCompositionEdit(pic, word + suffix, true);
            bridge_.commit(std::move(word), global_idx > 0 ? std::move(syms) : std::string());
        } else if (comp_.hasRanking() && strict) {
            /* Keep composition open on out-of-range Shift+1..4 or empty strict commit. */
            refreshCandidateWindow();
        } else {
            comp_.clear();
            candWnd_.hide();
            requestCompositionEdit(pic, syms + suffix, true);
            bridge_.commitText(std::move(syms));
        }
    }

    bool handleKeyDown(ITfContext *pic, WPARAM vk) {
        bool ctrl = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
        bool alt = (GetKeyState(VK_MENU) & 0x8000) != 0;
        bool shift = (GetKeyState(VK_SHIFT) & 0x8000) != 0;

        if (vk == VK_SHIFT) {
            if (settings_.shift_toggles && !ctrl && !alt) {
                if (!shiftAlone_) {
                    shiftAlone_ = true;
                    shiftDownAt_ = std::chrono::steady_clock::now();
                }
            }
            return false; /* Let app still see Shift keydown. */
        }
        shiftAlone_ = false;

        if (alt && !ctrl && vk == VK_BACK && !comp_.isComposing()) {
            auto undone = bridge_.undo(zhiyin::kRankTimeoutMs);
            return undone.has_value();
        }
        if (ctrl || alt) return false;
        if ((GetKeyState(VK_CAPITAL) & 0x0001) != 0 || bypassEnglish_) {
            return false;
        }

        char ch = translateAsciiCharPure(vk, shift);
        bool appBehind = false;

        /* English mode */
        if (comp_.isEnglishComposing()) {
            if (vk == VK_BACK) {
                if (shift || !comp_.popEnglish()) {
                    bridge_.cancelPendingRanks();
                    comp_.clear();
                    requestCompositionEdit(pic, "", true);
                } else {
                    requestCompositionEdit(pic, comp_.compositionDisplayUtf8(), false);
                }
                return true;
            }
            if (vk == VK_RETURN || vk == VK_ESCAPE) {
                commitSelected(pic, "", -1, false);
                return true;
            }
            if (vk == VK_TAB) {
                comp_.cycleEnglishCase(shift);
                requestCompositionEdit(pic, comp_.compositionDisplayUtf8(), false);
                return true;
            }
            bool acceptEng = (ch && std::isalnum(static_cast<unsigned char>(ch))) ||
                             (settings_.english_until_enter && ch >= ' ' && ch <= '~');
            if (acceptEng) {
                comp_.appendEnglish(ch);
                requestCompositionEdit(pic, comp_.compositionDisplayUtf8(), false);
                return true;
            }
            /* Commit Shift-English and fall through so punctuation / Zhuyin / next key
             * is processed immediately (matches macOS / IBus / Fcitx5). */
            commitSelected(pic, "", -1, false);
            appBehind = true;
        }

        /* Shift + letter:
         * - Inside active Zhuyin composition, append exact Shift-cased letter to
         *   the unified buffer for mixed code-switching (matches macOS).
         * - Outside composition, start standalone Shift-English word mode. */
        if (shift && ch && std::isalpha(static_cast<unsigned char>(ch))) {
            if (comp_.isZhuyinComposing()) {
                if (comp_.appendMixedChar(ch)) {
                    rankAndDisplay(pic);
                }
                return true;
            }
            if (!appBehind) {
                requestReadContext(pic);
            }
            comp_.startEnglish(ch);
            candWnd_.hide();
            requestCompositionEdit(pic, comp_.compositionDisplayUtf8(), false);
            return true;
        }

        /* Technical symbols ('_', and ':' after a space in raw_keys) stay inside
         * the unified composition buffer for mixed code-switching (matches macOS). */
        if (comp_.isZhuyinComposing() && ch &&
            (ch == '_' || (ch == ':' && comp_.hasSpaceInRawKeys()))) {
            if (comp_.appendMixedChar(ch)) {
                rankAndDisplay(pic);
            }
            return true;
        }

        /* Active Zhuyin composition */
        if (comp_.isZhuyinComposing()) {
            if (vk == VK_RETURN) {
                commitSelected(pic, "", -1, true);
                return true;
            }
            if (vk == VK_ESCAPE) {
                bridge_.cancelPendingRanks();
                comp_.clear();
                candWnd_.hide();
                requestCompositionEdit(pic, "", true);
                return true;
            }
            if (vk == VK_BACK) {
                if (shift || !comp_.popDachenKey()) {
                    bridge_.cancelPendingRanks();
                    comp_.clear();
                    candWnd_.hide();
                    requestCompositionEdit(pic, "", true);
                } else {
                    rankAndDisplay(pic);
                }
                return true;
            }
            if (vk == VK_DOWN || (vk == VK_TAB && !shift)) {
                comp_.moveCursor(1);
                refreshCandidateWindow();
                return true;
            }
            if (vk == VK_UP || (vk == VK_TAB && shift)) {
                comp_.moveCursor(-1);
                refreshCandidateWindow();
                return true;
            }
            if (vk == VK_RIGHT || vk == VK_NEXT) {
                comp_.turnPage(1);
                refreshCandidateWindow();
                return true;
            }
            if (vk == VK_LEFT || vk == VK_PRIOR) {
                comp_.turnPage(-1);
                refreshCandidateWindow();
                return true;
            }
            int sidx = ch ? zhiyin::shift_digit_index(ch) : -1;
            if (sidx >= 0) {
                commitSelected(pic, "", sidx, true);
                return true;
            }
        }

        /* Chinese punctuation */
        if (const char *punct = ch ? zhiyin::punctuation_for_char(ch) : nullptr) {
            if (comp_.isZhuyinComposing()) {
                commitSelected(pic, punct, -1, false);
            } else {
                requestCompositionEdit(pic, punct, true);
            }
            bridge_.commitText(punct);
            return true;
        }

        /* Dachen Zhuyin symbol */
        if (!shift && ch && zhiyin::dachen_symbol(ch) != nullptr) {
            if (!comp_.isZhuyinComposing()) {
                if (zhiyin::is_tone_key(ch)) return false;
                if (!appBehind) {
                    requestReadContext(pic);
                }
            }
            if (comp_.appendDachenKey(ch)) {
                rankAndDisplay(pic);
            }
            return true;
        }

        if (comp_.isZhuyinComposing()) {
            commitSelected(pic, "", -1, false);
        }
        return false;
    }

    std::atomic<LONG> ref_{1};
    ITfThreadMgr *threadMgr_ = nullptr;
    TfClientId clientId_ = TF_CLIENTID_NULL;
    DWORD threadMgrCookie_ = TF_INVALID_COOKIE;
    ITfComposition *composition_ = nullptr;
    ITfContext *compositionCtx_ = nullptr;

    zhiyin::ZhiyinEngineBridge bridge_;
    zhiyin::CompositionState comp_;
    CandidateWindow candWnd_;
    RECT lastCaretRect_{100, 100, 102, 124};

    WinSettings settings_{};
    bool bypassEnglish_ = false;
    bool shiftAlone_ = false;
    std::chrono::steady_clock::time_point shiftDownAt_{};
};

STDMETHODIMP EndCompositionSession::DoEditSession(TfEditCookie ec) {
    if (!ctx_) return E_FAIL;
    ITfComposition *&comp = svc_->compositionRef();
    if (comp) {
        comp->EndComposition(ec);
    }
    svc_->releaseCompositionHandles();
    return S_OK;
}

STDMETHODIMP UpdateCompositionSession::DoEditSession(TfEditCookie ec) {
    if (!ctx_) return E_FAIL;

    ITfComposition *&comp = svc_->compositionRef();
    if (comp && svc_->compositionContext() && svc_->compositionContext() != ctx_) {
        /* Composition belongs to a different context: drop stale handle before starting fresh. */
        svc_->releaseCompositionHandles();
    }

    ITfRange *range = nullptr;

    if (comp) {
        comp->GetRange(&range);
    } else {
        ITfInsertAtSelection *insertAtSel = nullptr;
        if (SUCCEEDED(ctx_->QueryInterface(IID_ITfInsertAtSelection,
                                           reinterpret_cast<void **>(&insertAtSel)))) {
            insertAtSel->InsertTextAtSelection(ec, TF_IAS_QUERYONLY, nullptr, 0, &range);
            insertAtSel->Release();
        }
        if (range && !commit_) {
            ITfContextComposition *ctxComp = nullptr;
            if (SUCCEEDED(ctx_->QueryInterface(IID_ITfContextComposition,
                                               reinterpret_cast<void **>(&ctxComp)))) {
                if (SUCCEEDED(ctxComp->StartComposition(ec, range, svc_, &comp)) && comp) {
                    svc_->setCompositionContext(ctx_);
                }
                ctxComp->Release();
            }
        }
    }

    if (range) {
        range->SetText(ec, 0, text_.c_str(), static_cast<LONG>(text_.size()));

        /* Move caret to end of updated range */
        ITfRange *caret = nullptr;
        if (SUCCEEDED(range->Clone(&caret))) {
            caret->Collapse(ec, TF_ANCHOR_END);
            TF_SELECTION sel{};
            sel.range = caret;
            sel.style.ase = TF_AE_NONE;
            sel.style.fInterimChar = FALSE;
            ctx_->SetSelection(ec, 1, &sel);

            /* Query screen rect for candidate window placement */
            ITfContextView *view = nullptr;
            if (SUCCEEDED(ctx_->GetActiveView(&view))) {
                RECT rc{};
                BOOL clipped = FALSE;
                if (SUCCEEDED(view->GetTextExt(ec, caret, &rc, &clipped))) {
                    svc_->updateCaretRect(rc);
                }
                view->Release();
            }
            caret->Release();
        }
        range->Release();
    }

    if (commit_ && comp) {
        comp->EndComposition(ec);
        svc_->releaseCompositionHandles();
    }
    return S_OK;
}

STDMETHODIMP ReadContextSession::DoEditSession(TfEditCookie ec) {
    if (!ctx_) return E_FAIL;

    TF_SELECTION sel{};
    ULONG fetched = 0;
    if (FAILED(ctx_->GetSelection(ec, TF_DEFAULT_SELECTION, 1, &sel, &fetched)) || fetched == 0 || !sel.range) {
        /* Surrounding text unavailable: return WITHOUT wiping engine context (H1). */
        return S_OK;
    }

    std::string beforeUtf8;
    std::string afterUtf8;
    bool truncated = false;
    bool gotBefore = false;

    ITfRange *beforeRange = nullptr;
    if (SUCCEEDED(sel.range->Clone(&beforeRange))) {
        beforeRange->Collapse(ec, TF_ANCHOR_START);
        LONG shifted = 0;
        beforeRange->ShiftStart(ec, -static_cast<LONG>(zhiyin::kContextChars + 2), &shifted, nullptr);
        wchar_t buf[zhiyin::kContextChars + 4] = {};
        ULONG cch = 0;
        if (SUCCEEDED(beforeRange->GetText(ec, 0, buf, static_cast<ULONG>(zhiyin::kContextChars + 2), &cch))) {
            gotBefore = true;
            ULONG start = 0;
            if (cch > zhiyin::kContextChars) {
                truncated = true;
                start = cch - static_cast<ULONG>(zhiyin::kContextChars);
                /* Avoid slicing inside a UTF-16 surrogate pair (M6). */
                if (start < cch && buf[start] >= 0xDC00 && buf[start] <= 0xDFFF) {
                    ++start;
                }
            }
            beforeUtf8 = zhiyin::utf16_to_utf8(
                reinterpret_cast<const char16_t *>(buf + start),
                static_cast<size_t>(cch - start)
            );
        }
        beforeRange->Release();
    }

    ITfRange *afterRange = nullptr;
    if (SUCCEEDED(sel.range->Clone(&afterRange))) {
        afterRange->Collapse(ec, TF_ANCHOR_END);
        LONG shifted = 0;
        afterRange->ShiftEnd(ec, static_cast<LONG>(zhiyin::kContextAfterChars + 1), &shifted, nullptr);
        wchar_t buf[zhiyin::kContextAfterChars + 4] = {};
        ULONG cch = 0;
        if (SUCCEEDED(afterRange->GetText(ec, 0, buf, static_cast<ULONG>(zhiyin::kContextAfterChars + 1), &cch))) {
            ULONG end = cch > zhiyin::kContextAfterChars
                ? static_cast<ULONG>(zhiyin::kContextAfterChars)
                : cch;
            /* Avoid ending on an unpaired high surrogate when truncated (M6). */
            if (end > 0 && end < cch && buf[end - 1] >= 0xD800 && buf[end - 1] <= 0xDBFF) {
                --end;
            }
            afterUtf8 = zhiyin::utf16_to_utf8(
                reinterpret_cast<const char16_t *>(buf),
                static_cast<size_t>(end)
            );
        }
        afterRange->Release();
    }

    sel.range->Release();
    if (!gotBefore) {
        return S_OK;
    }
    svc_->bridge().setContext(std::move(beforeUtf8), std::move(afterUtf8), deleted_, truncated ? 1 : 0);
    return S_OK;
}

/* ============================================================================
 * COM Class Factory & TSF Registration Helpers
 * ============================================================================ */

class ZhiyinClassFactory final : public IClassFactory {
public:
    STDMETHODIMP QueryInterface(REFIID riid, void **ppvObj) override {
        if (!ppvObj) return E_INVALIDARG;
        *ppvObj = nullptr;
        if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_IClassFactory)) {
            *ppvObj = static_cast<IClassFactory *>(this);
            AddRef();
            return S_OK;
        }
        return E_NOINTERFACE;
    }
    STDMETHODIMP_(ULONG) AddRef() override {
        ++g_dllRefCount;
        return 2;
    }
    STDMETHODIMP_(ULONG) Release() override {
        --g_dllRefCount;
        return 1;
    }
    STDMETHODIMP CreateInstance(IUnknown *pUnkOuter, REFIID riid, void **ppvObj) override {
        if (pUnkOuter) return CLASS_E_NOAGGREGATION;
        auto *svc = new (std::nothrow) ZhiyinTextService();
        if (!svc) return E_OUTOFMEMORY;
        HRESULT hr = svc->QueryInterface(riid, ppvObj);
        svc->Release();
        return hr;
    }
    STDMETHODIMP LockServer(BOOL fLock) override {
        if (fLock) ++g_dllRefCount;
        else --g_dllRefCount;
        return S_OK;
    }
};

ZhiyinClassFactory g_classFactory;

static const GUID kSupportCategories[] = {
    GUID_TFCAT_TIP_KEYBOARD,
    GUID_TFCAT_TIPCAP_SECUREMODE,
    GUID_TFCAT_TIPCAP_UIELEMENTENABLED,
    GUID_TFCAT_TIPCAP_INPUTMODECOMPARTMENT,
    GUID_TFCAT_TIPCAP_COMLESS,
    GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT,
    GUID_TFCAT_TIPCAP_SYSTRAYSUPPORT,
};

HRESULT registerComServer() {
    wchar_t clsidStr[64] = {};
    if (StringFromGUID2(CLSID_ZhiyinTextService, clsidStr, 64) == 0) return E_FAIL;

    wchar_t dllPath[MAX_PATH] = {};
    if (GetModuleFileNameW(g_hInst, dllPath, MAX_PATH) == 0) return E_FAIL;

    std::wstring keyPath = std::wstring(L"CLSID\\") + clsidStr;
    HKEY hKey = nullptr;
    if (RegCreateKeyExW(HKEY_CLASSES_ROOT, keyPath.c_str(), 0, nullptr,
                        REG_OPTION_NON_VOLATILE, KEY_WRITE, nullptr, &hKey, nullptr) != ERROR_SUCCESS) {
        return E_FAIL;
    }
    RegSetValueExW(hKey, nullptr, 0, REG_SZ,
                   reinterpret_cast<const BYTE *>(kServiceDesc),
                   static_cast<DWORD>((wcslen(kServiceDesc) + 1) * sizeof(wchar_t)));

    HKEY hInproc = nullptr;
    if (RegCreateKeyExW(hKey, L"InprocServer32", 0, nullptr,
                        REG_OPTION_NON_VOLATILE, KEY_WRITE, nullptr, &hInproc, nullptr) == ERROR_SUCCESS) {
        RegSetValueExW(hInproc, nullptr, 0, REG_SZ,
                       reinterpret_cast<const BYTE *>(dllPath),
                       static_cast<DWORD>((wcslen(dllPath) + 1) * sizeof(wchar_t)));
        const wchar_t model[] = L"Apartment";
        RegSetValueExW(hInproc, L"ThreadingModel", 0, REG_SZ,
                       reinterpret_cast<const BYTE *>(model), sizeof(model));
        RegCloseKey(hInproc);
    }
    RegCloseKey(hKey);
    return S_OK;
}

HRESULT unregisterComServer() {
    wchar_t clsidStr[64] = {};
    if (StringFromGUID2(CLSID_ZhiyinTextService, clsidStr, 64) == 0) return E_FAIL;
    std::wstring keyPath = std::wstring(L"CLSID\\") + clsidStr;
    RegDeleteTreeW(HKEY_CLASSES_ROOT, keyPath.c_str());
    return S_OK;
}

HRESULT registerTsfProfile() {
    ITfInputProcessorProfileMgr *mgr = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_TF_InputProcessorProfiles, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_ITfInputProcessorProfileMgr, reinterpret_cast<void **>(&mgr));
    if (FAILED(hr)) return hr;

    std::wstring iconPath = getModuleDir() + L"\\zhiyin.ico";
    if (!fileExistsW(iconPath)) iconPath.clear();

    hr = mgr->RegisterProfile(
        CLSID_ZhiyinTextService,
        kZhiyinLangId,
        GUID_ZhiyinProfile,
        kServiceDesc,
        static_cast<ULONG>(wcslen(kServiceDesc)),
        iconPath.empty() ? nullptr : iconPath.c_str(),
        static_cast<ULONG>(iconPath.size()),
        0,
        nullptr,
        0,
        TRUE,
        0
    );
    mgr->Release();
    if (FAILED(hr)) return hr;

    ITfCategoryMgr *catMgr = nullptr;
    hr = CoCreateInstance(CLSID_TF_CategoryMgr, nullptr, CLSCTX_INPROC_SERVER,
                          IID_ITfCategoryMgr, reinterpret_cast<void **>(&catMgr));
    if (SUCCEEDED(hr)) {
        for (const GUID &cat : kSupportCategories) {
            catMgr->RegisterCategory(CLSID_ZhiyinTextService, cat, CLSID_ZhiyinTextService);
        }
        catMgr->Release();
    }
    return hr;
}

HRESULT unregisterTsfProfile() {
    ITfCategoryMgr *catMgr = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_TF_CategoryMgr, nullptr, CLSCTX_INPROC_SERVER,
                                   IID_ITfCategoryMgr, reinterpret_cast<void **>(&catMgr)))) {
        for (const GUID &cat : kSupportCategories) {
            catMgr->UnregisterCategory(CLSID_ZhiyinTextService, cat, CLSID_ZhiyinTextService);
        }
        catMgr->Release();
    }

    ITfInputProcessorProfileMgr *mgr = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_TF_InputProcessorProfiles, nullptr, CLSCTX_INPROC_SERVER,
                                   IID_ITfInputProcessorProfileMgr, reinterpret_cast<void **>(&mgr)))) {
        mgr->UnregisterProfile(CLSID_ZhiyinTextService, kZhiyinLangId, GUID_ZhiyinProfile, 0);
        mgr->Release();
    }
    return S_OK;
}

} /* anonymous namespace */

BOOL WINAPI DllMain(HINSTANCE hInstance, DWORD dwReason, LPVOID) {
    if (dwReason == DLL_PROCESS_ATTACH) {
        g_hInst = hInstance;
        DisableThreadLibraryCalls(hInstance);
    }
    return TRUE;
}

STDAPI DllCanUnloadNow(void) {
    return g_dllRefCount.load() <= 0 ? S_OK : S_FALSE;
}

STDAPI DllGetClassObject(REFCLSID rclsid, REFIID riid, LPVOID *ppv) {
    if (!ppv) return E_INVALIDARG;
    *ppv = nullptr;
    if (!IsEqualCLSID(rclsid, CLSID_ZhiyinTextService)) {
        return CLASS_E_CLASSNOTAVAILABLE;
    }
    return g_classFactory.QueryInterface(riid, ppv);
}

STDAPI DllRegisterServer(void) {
    HRESULT hrCo = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    HRESULT hr = registerComServer();
    if (SUCCEEDED(hr)) {
        hr = registerTsfProfile();
    }
    if (SUCCEEDED(hrCo)) CoUninitialize();
    return hr;
}

STDAPI DllUnregisterServer(void) {
    HRESULT hrCo = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    unregisterTsfProfile();
    unregisterComServer();
    if (SUCCEEDED(hrCo)) CoUninitialize();
    return S_OK;
}
