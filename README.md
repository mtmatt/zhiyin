# 知音 (Zhiyin)

一個 macOS 注音輸入法：每個字可以只打第一個注音，例如 `ㄨㄅㄓㄉ` → 我不知道，再由小型語言模型依前文和個人用詞排序。

- 每個字可以只打首個注音、打完整，或混著打。例如 `ㄌㄧㄠˇㄐ`、`ㄌㄐ`、`ㄌㄧㄠˇㄐㄧㄝˇ` 都會得到「了解」。
- 首選不對時，補最後一個字的注音，或用 Shift＋1..4、Tab／方向鍵選字（每頁四個）。
- 詞庫沒有的詞（例如「這個字」）會自動用多個詞組合。不打聲調時，還會用 PTT 字 n-gram 讀出按鍵最通順的幾種字串（每個字打完整音節，或只打首注音），補上詞庫和組詞找不到的說法。
- 相鄰兩個鍵按反了（例如把 ㄐㄧ 打成 ㄧㄐ、把 ㄇㄣ˙ 打成 ㄇ˙ㄣ）也找得到，排在完全符合的候選之後。
- 鍵盤是大千配置的字母鍵。按鍵剛好拼出你常用的英文術語（例如 `rust`、`kernel`）時，那個英文字也會出現在候選裡。術語清單只來自你自己寫過、夾在中文裡的英文：個人語料，以及邊用邊學（Shift 開頭打的英文、選過的英文候選、游標前文字裡出現的英文）；the、this 這類常用字不算。
- Shift＋字母會開始一個英文字（例如 `Rust`、`DMA`），直到空白、標點或 Enter 為止。
- 排序：0.7 × 語言模型 P(詞 | 前文) + 0.1 × 個人詞頻 + 0.2 × 個人「上一個詞 → 這個詞」；有 PTT 字 n-gram 表時，中文候選的語言模型分數會先依字 n-gram、所打讀音的常用程度，以及不打聲調時的按鍵方式調整（見 `engine.NGRAM_WEIGHT`）。全部在本機執行（MLX、Qwen3-0.6B-Base）。

## 安裝

需要 Apple Silicon（M 系列晶片）的 Mac，macOS 14 以上。

1. 從 [GitHub Releases](https://github.com/mtmatt/zhiyin/releases) 下載最新的 `Zhiyin-<版本>.pkg`，按兩下安裝（安裝包已由 Apple 公證）。
2. 安裝完成後，輸入法選單裡就有「知音」。若沒有，到「系統設定」→「鍵盤」→「輸入方式」→「編輯」→「＋」→「中文（繁體）」加入「知音」（安裝程式會自動刷新鍵盤設定快取，通常不需要登出；若仍找不到或換過安裝位置，再登出並重新登入）。
3. 第一次打字時，語言模型要幾秒鐘載入，這段時間先只依詞頻排序。之後每次登入會在背景先載入（系統會通知「知音」加入了背景項目，可在「系統設定」→「一般」→「登入項目」關閉，關掉後只是第一次打字時要等一下）。

隱私：

- 輸入與排序全部在本機執行，平常不連網路：語言模型（Qwen3-0.6B-Base，4 位元量化）、詞庫和 PTT 字 n-gram 都在安裝包裡。只有當你手動點擊輸入法選單的「檢查更新」，或自行開啟「每日自動檢查更新」（預設關閉）時，才會連線至 GitHub 查詢最新版本號。
- 邊用邊學的詞頻只存在本機的 `~/Library/Application Support/Zhiyin/model.json`；只有自己用 `sync.py` 指定同步資料夾時才會放到那裡。
- 打字紀錄（每個送出的詞、按鍵和前文 50 字）預設關閉。它是給開發者用原始碼裡的 `ime/log_report.py` 分析自己打字用的，安裝包裡沒有讀它的工具，一般使用者不需要打開。要打開或關閉：

  ```bash
  Z="/Library/Input Methods/Zhiyin.app/Contents/Resources"
  "$Z/python/bin/python3" -I -B "$Z/engine/ime/settings.py" log on    # 或 log off、status
  ```

移除：

```bash
"/Library/Input Methods/Zhiyin.app/Contents/Resources/uninstall.sh"
```

學到的詞和設定會留在 `~/Library/Application Support/Zhiyin`，下次安裝可以接著用；加上 `--purge` 會一起刪除，打字紀錄若用 `settings.py log 路徑` 放在別處，也會一起刪除。開了同步（`sync.py`）時，學到的詞在同步資料夾裡，移除時不會動它，要自己刪。最後到「輸入方式」把「知音」移掉（若還在）。

以下是開發者的說明。發佈安裝包的流程見 [release/README.md](release/README.md)。

## 結構

| 檔案                                                           | 作用                                                                    |
| -------------------------------------------------------------- | ----------------------------------------------------------------------- |
| `zhiyin/engine.py`                                             | 候選產生、排序、學習（輸入法和原型共用）                                |
| `zhiyin/lm.py`                                                 | 語言模型（MLX）依前文為候選打分；依詞頻斷詞                             |
| `zhiyin/char_ngram.py`                                         | PTT 字 n-gram 和兩種 lattice：和語言模型一起排序，補不打聲調時的候選    |
| `zhiyin/collision_stats.py`                                    | 讀詞庫；只打首注音時的碰撞統計                                          |
| `zhiyin/llama_lm.py`                                           | 沒有 MLX 時改用 llama.cpp 的語言模型                                    |
| `zhiyin/progress.py`                                           | 長時間工作的進度檔（`results/progress/*.json`）                         |
| `ime/server.py`                                                | 排序服務：透過只有本人可存取的 Unix socket 提供 `zhiyin/engine.py`      |
| `ime/settings.py`、`ime/sync.py`                               | 設定（打字紀錄開關）、在多台 Mac 之間同步個人詞頻                       |
| `ime/macos/`                                                   | InputMethodKit 前端（Swift）；安裝方式見 [ime/README.md](ime/README.md) |
| `release/`                                                     | 建置、簽署、公證安裝包（見 [release/README.md](release/README.md)）     |
| `evals/typing_eval.py`                                         | 逐鍵打字評測：不同設定在同一批題目上的命中率與延遲                      |
| `evals/context_eval.py`、`personal_eval.py`、`english_eval.py` | 前文、個人詞頻、英文術語的評測                                          |
| `evals/speed_eval.py`                                          | 排序延遲、第一頁是否與全部精算一致、按反兩鍵的容錯                      |
| `tools/fetch_data.sh`                                          | 下載詞庫、評測語料和 PTT 文章，建現代詞庫和字 n-gram 表                 |
| `tools/modern_corpus.py`                                       | 從 PTT 文章建現代詞庫（新詞與詞頻）和字 n-gram 表                       |
| `tools/quantize_mlx.py`、`tools/quantize_gguf.py`              | 把語言模型存成量化好的 MLX 資料夾、GGUF 檔                              |
| `tools/proto.py`                                               | 終端機原型，可比較不同選字鍵                                            |
| `tools/extract_personal.py`                                    | 從本機 Claude 對話紀錄抽出自己打的中文訊息，作為個人語料                |
| `colab/`                                                       | 在 Colab 的 GPU 上跑評測（見 [colab/README.md](colab/README.md)）       |

`zhiyin/` 不是 Python 套件：每個腳本自己把 `zhiyin/` 加進 `sys.path`，所以都從 repo 根目錄直接執行，例如 `.venv/bin/python evals/typing_eval.py`。建置的產物都在 `build/`（`build/macos/`、`build/dist/`、`build/cache/`），評測輸出和進度檔在 `results/`。

## 開發環境

需要 Apple Silicon Mac 和 Xcode。

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
tools/fetch_data.sh
ime/macos/build.sh
```

接著照 [ime/README.md](ime/README.md) 安裝輸入法。安裝包和開發版不能同時用（兩邊的排序服務會搶同一個 socket）：已經裝了安裝包的話，先執行它的 `uninstall.sh` 移除。個人語料（`data/personal/`）是選用的：沒有時就只用前文和公開詞頻排序，送出的詞會邊用邊學。從原始碼執行時，個人詞頻在 `data/personal/model.json`；打字紀錄同樣預設關閉，`.venv/bin/python ime/settings.py log on` 打開後寫到 `data/personal/ime_log.jsonl`。

## 現代詞庫（PTT）

McBopomofo 的詞庫會併入從 PTT 文章找出的新詞和現代用法的詞頻；同樣的文章也建成字 n-gram 表，和語言模型一起為候選排序。`tools/fetch_data.sh` 下載文章後依序執行 `tools/modern_corpus.py` 的 `prepare`、`ngrams`、`discover`、`build`、`chartable`，結果放在 `data/corpora/ptt/`。重跑這個腳本時，某一步的輸出若都比它的輸入（文章、McBopomofo 詞庫、前面步驟的輸出，以及 `tools/modern_corpus.py` 本身）新，就略過那一步，所以只重建受影響的部分；改過 `tools/modern_corpus.py` 會五步全部重跑，只想重跑一步就直接執行 `.venv/bin/python tools/modern_corpus.py <步驟>`。`ngrams` 每個行程約需 3.5 GB 記憶體：`ngrams` 和 `build` 同時跑的行程數預設由本機記憶體決定（用一半，16 GB 的 Mac 同時跑兩個），也可以用 `--processes` 指定，結果不受影響。固定 5% 的文章留作評測，不用來建表；但轉貼、看板範本、板務公告和引文會把同一段文字帶進兩邊，所以評測盡量不考這種文字（見下節）。設 `ZHIYIN_MODERN_WEIGHT=0` 就不併入 PTT 的詞與詞頻。文章和建出的表都只在本機，不在 repo 裡。

## 打字評測

```bash
.venv/bin/python evals/typing_eval.py --sets ptt,gsd,personal --styles full,first,lastfull,mixedT,butlast,tones \
    --configs base,lexicon,whole,new --cases 200 --seed 0
```

從三組題目各抽固定的一批：留作評測的 PTT 文章（2016 年後）、UD Chinese GSD，以及自己的訊息（較舊的一半學成只在記憶體裡的個人詞頻和英文術語，題目取自較新的一半）。PTT 的題目是作者自己打的子句：標題、PTT 自動加上或從畫面複製的文字（引述、轉錄、文章代碼、看板列表）、欄位名稱（冒號前或括號裡的子句，例如「交易方式：」「【物品內容】」）、日文（附近有假名）不考；訓練文章裡也有的不考：連同前後子句一起出現過的，以及和同一個相鄰子句（前面或後面）一起出現 3 次以上的（看板範本的欄位和常見的填法、名單、板務和抽獎紀錄）。這些都只當前文。GSD 的題目必須在 GSD 自己的斷詞邊界開始和結束，不考從詞中間切開的片段。每題接在同一篇文章、同一句或同一則訊息裡它前面的文字後面（GSD 和訊息的題目若在句首或訊息開頭，前文就是空的），用六種打法逐鍵輸入、每鍵都排序，和輸入法一樣：不打聲調全打（`full`）、只打首注音（`first`）、首注音但最後一字全打（`lastfull`）、第一字全打其餘首注音（`mixedT`）、全打但最後一字只打首注音（`butlast`，作者打兩字以上的詞最常這樣打）、全打並打聲調（`tones`，一聲按空白鍵；詞庫給一個詞只差聲調的幾種讀音時，有輕聲就打輕聲，也就是教育部的標準讀音，例如「我們」打ㄨㄛˇ ㄇㄣ˙，否則取詞庫裡較常用的聲調）。每個設定各在自己的行程裡跑（`base`：只用 McBopomofo 詞庫；`lexicon`：併入 PTT 詞庫；`whole`：再加上字 n-gram 的第一版，不打聲調時只補每字打完整音節的候選；`new`：全部預設，再加上每字打完整音節或首注音的候選、單字讀音（例如「誰」讀ㄕㄨㄟˊ），以及最後一字只打首注音的按鍵方式；按鍵有縮寫（不是每個字都打完整音節）時較寬的語言模型組詞搜尋（`engine.LM_BEAM_ABBREVIATED`）因為每鍵慢太多，預設關閉，可用 `--override` 打開）；設定要的 PTT 詞庫、n-gram 或 lattice 若沒有載入（檔案不在），評測會停下並說明缺什麼，不會默默用較少的設定跑。報告首選命中、第一頁命中、找不到的比例、每鍵延遲的中位數與 p95，以及比第一個設定多對、多錯幾題和符號檢定的 p 值。調參時可以用 `--override` 改每個設定的 `zhiyin/engine.py` 常數和 `Engine` 參數（例如 `--override '{"const": {"NGRAM_NBEST": 20}, "engine": {"top_k": 80}}'`），不影響題目，結果檔會記下改了什麼；`zhiyin/engine.py` 只在載入時讀、事後改也沒用的常數會被拒絕。`--worker 設定 --out 檔案.json` 只跑一個設定並存下結果，`--compare 甲.json 乙.json …` 則比較這些檔案在同一批題目上的結果，以第一個為準。題目和讀音只由 McBopomofo 詞庫決定，不隨設定改變：單獨一個字照 `engine.STANDALONE_READINGS` 列的第一個讀音讀（例如「了」讀ㄌㄜ˙），詞裡的字則從這個詞在詞庫裡的讀音中選；一個詞有不只聲調不同的讀音時（例如「不了」），打的讀音是猜的，報告會列出有幾題含這種詞。自己的訊息只印數字，不印內容。

語言模型預設在 Mac 上用 MLX，沒有 MLX 時（Linux、Windows）用 llama.cpp（`llama-cpp-python`，讀 `data/models/qwen3-0.6b-base-q4_k_m.gguf`，由 `tools/quantize_gguf.py` 從 f16 的 GGUF 量化而來）；`--backend mlx|llama` 和 `--gguf 檔案` 可以指定（即環境變數 `ZHIYIN_LM_BACKEND`、`ZHIYIN_GGUF`）。用 llama.cpp 時整個評測不會載入 MLX，所以也能在有 NVIDIA GPU 的 Linux 上跑（`llama-cpp-python` 要用 CUDA 編譯：`CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python==0.3.38`）。結果檔會記下用的模型；兩種後端或不同量化本身就會讓排序不同，所以 `--compare` 不比較模型不同的結果，除非加上 `--mixed-lm`。

`--edit` 把每題當成在句子中間插入：題目在原文後面接著的文字（前 10 個字，和前端送的一樣）放在游標後，引擎只用開頭連續的中文字（最多 `engine.RIGHT_CONTEXT_CHARS` 個），後面不接中文的題目不抽。PTT 的子句後面都是標點，所以這時改抽較長子句裡的詞段（同 GSD 的抽法），也就是和不加 `--edit` 時不同的題目；不加 `--edit` 時題目和以前一樣。字 n-gram 會依候選詞接上游標後文字的機率調整分數（`RIGHT_NGRAM_WEIGHT`、`RIGHT_NGRAM_CHARS`），語言模型則可以把前幾名依「候選詞後面接這段文字」的機率重排（`RIGHT_LM_TOP`，預設 8，0 關閉；`RIGHT_LM_WEIGHT` 預設 1、`RIGHT_LM_CHARS`），都可以用 `--override` 調整。n-gram 的權重在 `--edit --seed 1`（每組 100 題，打法 `full`、`first`、`butlast`）試過 0.3、0.6、1.0，取 0.6、看後面 2 個字；留作評測的 `--seed 0`（每組 150 題）上，和權重 0 相比首選命中多對 48 題、多錯 18 題（符號檢定 p = 0.0003），只打首注音時三組各高 2.6 到 4.0 個百分點，每鍵延遲幾乎不變（n-gram 查詢約 0.2 ms）。LM 重排在 Colab A100 上用 llama.cpp 調整（見 `colab/README.md`）：`--seed 1` 上權重 1 比 0.5 和 2 好，前 8 名略好於前 4 和前 16 名；留作評測的 `--seed 0`（每組 300 題）上，和關閉相比首選命中多對 101 題、多錯 32 題（p = 1.6e-9），只打首注音時高 5 到 7 個百分點，每鍵延遲中位數在 A100 上多約 25–30 ms。

## 評測結果（作者本人的資料）

只打首注音時，以「平均每個詞要多按幾鍵」來比較：

| 排序方式                     | 首選命中 | 平均額外按鍵 |
| ---------------------------- | -------- | ------------ |
| 只看公開詞頻                 | 47.1%    | 1.14         |
| ＋前文（語言模型）           | 68.0%    | 0.63         |
| ＋前文＋個人詞頻（機率混合） | 71.9%    | 0.53         |

評測文字是作者自己的 4,235 個詞（較舊的一半訊息用來學個人詞頻，較新的一半用來評測）。在繁中維基（UD Chinese GSD）上，加入前文後，二字詞的首選命中從 26% 提高到 74%。

## 資料與授權

- 詞庫：[McBopomofo](https://github.com/openvanilla/McBopomofo)（MIT）
- 評測語料：[UD Chinese GSD](https://github.com/UniversalDependencies/UD_Chinese-GSD)（CC BY-SA 4.0）
- 現代詞庫與評測語料：[PTT-pretrain-zhtw](https://huggingface.co/datasets/yuhuanstudio/PTT-pretrain-zhtw)（僅供學術研究與個人學習，不得商用；文章著作權屬 PTT 原作者）
- 語言模型：[Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base)（Apache-2.0）

這些資料都不在 repo 裡，由 `tools/fetch_data.sh` 和 mlx-lm 下載；安裝包裡附上的部分和各套件的授權見 [release/THIRD_PARTY_NOTICES.md](release/THIRD_PARTY_NOTICES.md)。個人資料（`data/personal/`）與評測輸出（`results/`）由 `.gitignore` 排除。
