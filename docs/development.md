# 開發者說明

從原始碼執行、改引擎或評測時看這裡。一般使用者只要看 [README](../README.md)。發佈安裝包的流程見 [release/README.md](../release/README.md)，macOS 前端的按鍵、設定和安裝方式見 [ime/README.md](../ime/README.md)，評測的跑法和結果見 [evaluation.md](evaluation.md)。

## 結構

v1.0 的正式輸入法採用**原生單行程 Rust 架構**：核心引擎（`rust/zhiyin-core`）與語言模型（`rust/zhiyin-lm`，以 llama.cpp 執行 GGUF + PLE）透過 `rust/zhiyin-core/include/zhiyin_core.h` 的 C-ABI 直接連結進各平台原生前端，執行期完全不需要 Python、MLX 或背景 socket 服務。Python 端（`zhiyin/`、`evals/`、`tools/`、`colab/`）保留作為參考實作、評測與訓練工具，並可透過 `evals/rust_engine.py`（`--rust`）直接驅動同一個 Rust 引擎做對照評測。

| 檔案                                                           | 作用                                                                                                       |
| -------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `rust/zhiyin-core/`                                            | v1.0 原生引擎（Rust）：詞庫、mmap 字 n-gram、候選產生、個人學習、領域詞包與 29 個 `zy_*` C-ABI 匯出函式   |
| `rust/zhiyin-core/include/zhiyin_core.h`                       | 跨平台 C-ABI 標頭檔（單一序列執行緒擁有 `ZyEngine`，離線背景執行緒載入 LM / n-gram 後交接所有權）          |
| `rust/zhiyin-lm/`                                              | v1.0 原生語言模型引擎（Rust + llama.cpp）：GGUF + `ZYPLE001` Layer-0 PLE 與前綴快取（macOS Metal / CPU）   |
| `ime/macos/`                                                   | macOS InputMethodKit 前端（Swift），直接連結 `libzhiyin_core`（單行程、無 Python）；安裝見 [ime/README.md](../ime/README.md) |
| `ime/linux/native/`                                            | Linux 原生 IBus（C）與 Fcitx5（C++17）前端，直接連結 `libzhiyin_core.so` |
| `ime/windows/native/`                                          | Windows 原生 TSF COM DLL（C++17），直接連結 `zhiyin_core.dll` |
| `zhiyin/engine/`                                               | Python 參考引擎（候選產生、排序、學習），供評測與對照驗證；要改什麼見它的 `__init__.py`                     |
| `zhiyin/lm.py`                                                 | Python 語言模型（MLX）依前文為候選打分；依詞頻斷詞（供評測與開發）                                         |
| `zhiyin/char_ngram.py`                                         | PTT 字 n-gram 和兩種 lattice：和語言模型一起排序，補不打聲調時的候選                                       |
| `zhiyin/collision_stats.py`                                    | 讀詞庫；只打首注音時的碰撞統計                                                                             |
| `zhiyin/llama_lm.py`                                           | 沒有 MLX 時改用 llama.cpp 的 Python 語言模型（供評測與轉換驗證）                                           |
| `zhiyin/progress.py`                                           | 長時間工作的進度檔（`results/progress/*.json`）                                                            |
| `ime/settings.py`、`ime/sync.py`                               | 設定（打字紀錄開關）、在多台 Mac 之間同步個人詞頻                                                          |
| `release/`                                                     | 建置、簽署、公證各平台原生安裝包（見 [release/README.md](../release/README.md)）                            |
| `evals/typing_eval.py`                                         | 逐鍵打字評測：不同設定在同一批題目上的命中率與延遲                                                         |
| `evals/personal_loo.py`                                        | 用自己的個人詞頻或訊息（`--messages`，含完整前文和畫面上的字）做留一評測：抽掉一次使用紀錄，再照原樣打一次 |
| `evals/context_eval.py`、`personal_eval.py`、`english_eval.py` | 前文、個人詞頻、英文術語的評測                                                                             |
| `evals/engine_trace.py`                                        | 記錄一段固定打字的每次排序，確認重構沒有改變任何結果                                                       |
| `evals/ux_metrics.py`                                          | 使用者體感評測：每打 100 字要修正幾次、省下多少按鍵                                                        |
| `evals/rust_engine.py`                                         | 透過 ctypes 呼叫 `libzhiyin_core`，讓 `typing_eval`、`engine_trace`、`ux_metrics` 評測原生 Rust 引擎（`--rust`） |
| `evals/speed_eval.py`                                          | 排序延遲、第一頁是否與全部精算一致、按反兩鍵的容錯                                                         |
| `tools/fetch_data.sh`                                          | 下載詞庫、評測語料和 PTT 文章，建現代詞庫和字 n-gram 表                                                    |
| `tools/modern_corpus.py`                                       | 從 PTT 文章建現代詞庫（新詞與詞頻）和字 n-gram 表                                                          |
| `tools/merge_checkpoints.py`                                   | 把兩個訓練檢查點的權重平均成一個模型（0.2.1 的模型就是這樣來的）                                           |
| `tools/quantize_mlx.py`、`tools/quantize_gguf.py`              | 把語言模型存成量化好的 MLX 資料夾、GGUF 檔                                                                 |
| `tools/publish_hf.py`                                          | 把模型連同模型卡和授權上傳到 Hugging Face，並打上版本標籤                                                  |
| `tools/demo/`                                                  | 產生 README 的示範影片（見下面的[示範影片](#示範影片)）                                                    |
| `tools/proto.py`                                               | 終端機原型，可比較不同選字鍵                                                                               |
| `tools/extract_personal.py`                                    | 從本機 Claude 對話紀錄抽出自己打的中文訊息，作為個人語料                                                   |
| `colab/`                                                       | 在 Colab 的 GPU 上訓練模型和跑評測（見 [colab/README.md](../colab/README.md)）                             |

`zhiyin/` 本身不是 Python 套件（裡面的 `engine/` 才是）：每個腳本自己把 `zhiyin/` 加進 `sys.path`，所以都從 repo 根目錄直接執行，例如 `.venv/bin/python evals/typing_eval.py`。建置的產物都在 `build/`（`build/macos/`、`build/dist/`、`build/cache/`），評測輸出和進度檔在 `results/`。

## 開發環境

原生建置需要 Rust 工具鏈（`rustup`）與 CMake（Ninja 可有可無）；macOS 前端還需要 Xcode 的 Command Line Tools。跑 Python 評測與語料工具需要 Python 3。

```bash
# 1. 建置原生 Rust 引擎與測試
(cd rust && cargo test --workspace)

# 2. 準備詞庫、語料與 Python 評測環境
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
tools/fetch_data.sh

# 3. 建置 macOS 原生輸入法（直接內嵌 libzhiyin_core，單行程無 Python）
tools/build_llama_static.sh macos-metal   # 只需一次：釘選版本的 llama.cpp → build/llama-static/macos-metal/
ime/macos/build.sh
build/macos/Zhiyin.app/Contents/MacOS/Zhiyin --status   # 列出找到的資料檔
```

原生輸入法讀的是 `tools/fetch_data.sh` 之後再匯出的二進位格式（`data/lexicon.zylx`、`data/corpora/ptt/char3.zyng`、`data/models/` 裡的 GGUF、`.zyple` 和 `tokenizer.zytok`），匯出指令見 [release/README.md](../release/README.md#exporting-native-runtime-assets)。只想建置輸入法、不跑 Python 評測的話，可以改用 `data-v6` release 的 `zhiyin-data-bundle.tar.gz`，解開到 `data/` 即可，不必跑要好幾個小時的 `tools/fetch_data.sh`。

接著照 [ime/README.md](../ime/README.md) 安裝輸入法（Linux 原生 IBus / Fcitx5 見 `ime/linux/native/`，Windows 原生 TSF 見 `ime/windows/native/`）。個人語料（Python 評測讀 `data/personal/`）是選用的：沒有時就只用前文和公開詞頻排序，送出的詞會邊用邊學。執行原生輸入法時，個人詞頻預設存在各平台使用者資料目錄（macOS 為 `~/Library/Application Support/Zhiyin/model.json`，Linux 為 `~/.local/share/zhiyin/model.json`，Windows 為 `%LOCALAPPDATA%\Zhiyin\model.json`），打字紀錄預設關閉。macOS 上安裝包（`/Library/Input Methods/`）與開發版不可同時安裝：兩者是同一個 bundle identifier。

## 排序

0.6 × 語言模型 P(詞 | 前文) + P(按鍵 | 詞) ×（0.15 × 個人詞頻 + 0.25 × 個人「上一個詞 → 這個詞」+ 0.05 × 這個詞在最近送出的 400 個詞裡的比例）。最近送出的詞不分 app、只留在記憶體，新訊息的輸入框是空的、沒有前文時也用得上。打開「參考畫面上的字」時，括號裡再加上 0.05 × 這個詞在輸入框上方文字裡的比例。有 PTT 字 n-gram 表時，中文候選的語言模型分數會先依字 n-gram、所打讀音的常用程度，以及不打聲調時的按鍵方式調整（見 `zhiyin/engine/tuning.py` 的 `NGRAM_WEIGHT`）。

按鍵剛好拼出英文時，英文候選有兩種來源：自己寫過、夾在中文裡的英文術語（個人語料，以及邊用邊學：Shift 開頭打的英文、選過的英文候選、游標前文字裡出現的英文；the、this 這類常用字不算），和整串的英文句子、指令與技術字串（例如 `i dont know` → `I don't know`、`git commit -m`）。整串英文不會寫進個人詞頻。

## 現代詞庫（PTT）

McBopomofo 的詞庫會併入從 PTT 文章找出的新詞和現代用法的詞頻；同樣的文章也建成字 n-gram 表，和語言模型一起為候選排序。`tools/fetch_data.sh` 下載文章後依序執行 `tools/modern_corpus.py` 的 `prepare`、`ngrams`、`discover`、`build`、`chartable`，結果放在 `data/corpora/ptt/`。重跑這個腳本時，某一步的輸出若都比它的輸入（文章、McBopomofo 詞庫、前面步驟的輸出，以及 `tools/modern_corpus.py` 本身）新，就略過那一步，所以只重建受影響的部分；改過 `tools/modern_corpus.py` 會五步全部重跑，只想重跑一步就直接執行 `.venv/bin/python tools/modern_corpus.py <步驟>`。`ngrams` 每個行程約需 3.5 GB 記憶體：`ngrams` 和 `build` 同時跑的行程數預設由本機記憶體決定（用一半，16 GB 的 Mac 同時跑兩個），也可以用 `--processes` 指定，結果不受影響。固定 5% 的文章留作評測，不用來建表；但轉貼、看板範本、板務公告和引文會把同一段文字帶進兩邊，所以評測盡量不考這種文字（見 [evaluation.md](evaluation.md#打字評測)）。設 `ZHIYIN_MODERN_WEIGHT=0` 就不併入 PTT 的詞與詞頻。文章和建出的表都只在本機，不在 repo 裡。

## 示範影片

README 的 `docs/demo.gif` 和 `docs/demo.mp4` 由 `tools/demo/` 產生。視窗是照 macOS 前端的候選視窗重繪的示意畫面，候選字、頁數和排序時間則是引擎實際排出的結果：

1. `.venv/bin/python tools/demo/trace.py`：照 `SCENES` 逐鍵打字，每打一鍵就排序一次，把第一頁的四個候選、總頁數（和輸入法的 `maxCandidates` 一樣最多 400 個候選，所以最多 100 頁）、排序時間，以及 `release/VERSION` 的版本號寫進 `tools/demo/trace.json`。場景有三種寫法：`style` 從目標的讀音推出按鍵（只打首注音、不打聲調等），`zhuyin` 照實際按的順序寫注音（示範打反時用，`meant` 是正確的順序），`raw_keys` 直接寫按鍵，大寫字母代表按著 Shift（中英混打和指令）。引擎不載入個人詞頻、自己的訊息和從訊息學到的英文術語，所以看到的是剛安裝時的排序；途中若有程式要開個人資料的檔案，就停下。影片按 Enter 送出第一個候選，所以打完時目標若不是第一個候選就停下。排序時間依機器而定，現在的檔案是在 Apple Silicon Mac 上用 MLX 跑的。
2. `uv run --no-project --with playwright python tools/demo/record.py`：用已安裝的 Google Chrome（無頭模式、臨時的設定檔）打開 `tools/demo/demo.html`，依它自己的時間軸一格一格截圖（1920×1080、30 fps），再用 ffmpeg 編成 MP4 和 GIF（960 寬、15 fps）。需要 ffmpeg；Playwright 不是專案的依賴，由 `uv` 臨時裝。

要即時預覽，在 `tools/demo/` 裡執行 `python3 -m http.server`，再用瀏覽器打開 `http://localhost:8000/demo.html`（它會讀同一個資料夾的 `trace.json`；直接打開檔案時，瀏覽器不讓網頁讀本機檔案）。改了 `SCENES` 或改版後，重跑兩步；只改字幕樣式或時間軸，重跑第二步就好。

### 宣傳影片

深色的宣傳影片也由 `tools/demo/` 產生，輸出在 `build/promo/`，打字的部分同樣是引擎實際排出的結果：

1. `.venv/bin/python tools/demo/trace.py --promo`：改打 `PROMO_SCENES`，寫進 `tools/demo/promo_trace.json`。
2. `uv run --no-project --with playwright python tools/demo/promo_record.py`：照分鏡稿 `tools/demo/promo_script.json` 畫 `tools/demo/promo.html`，輸出沒有聲音的 `zhiyin-<版本>-promo-silent.mp4`。分鏡稿寫了每個分鏡的起訖時間、畫面標題，以及旁白的句子、停頓和念法。
3. 旁白錄好（或用語音合成產生）後，一個分鏡一個檔，檔名是分鏡的 `id`（`opening.wav`、`first.mp3`……），放進同一個資料夾，加上 `--audio-dir <資料夾>` 重跑，輸出 `zhiyin-<版本>-promo.mp4`。每段旁白前後的空白會切掉，音量調成一致；旁白比分鏡長時，那個分鏡會等它念完，後面的跟著往後移。再加 `--key-sounds` 會配上很輕的按鍵聲，沒有旁白時也可以單獨用。

即時預覽的方法和上面一樣，改開 `promo.html`（沒有聲音）。候選視窗的七套配色照抄 `ime/macos/CandidatePanel.swift` 的 `PanelTheme`，那邊改了，`promo.html` 的 `THEMES` 也要改。
