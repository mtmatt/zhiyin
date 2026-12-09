# Colab 評測：游標後文字的第二層（LM 重排）

第二層（`RIGHT_LM_TOP`、`RIGHT_LM_WEIGHT`）要用 LM 對前幾名候選重新打分，評測很吃 GPU。Mac 上跑會讓輸入法變慢，所以改在 Google Colab 的 A100 上跑。Colab 是 NVIDIA GPU 加 Linux，不能用 MLX，因此一律用 llama.cpp 後端（`evals/typing_eval.py --backend llama`）。

這個資料夾的檔案：

| 檔案                       | 用途                                                                                            |
| -------------------------- | ----------------------------------------------------------------------------------------------- |
| `bundle.sh`                | 在 Mac 上把程式碼和評測要用的資料打包成 tar.gz                                                  |
| `slim_ptt.py`              | `bundle.sh` 會呼叫它，把 PTT 的 590 MB `train.txt` 縮成約 60 MB，並驗證抽出的例子和原檔一模一樣 |
| `right_context_eval.ipynb` | 在 Colab 上執行的筆記本                                                                         |
| `run_grid.py`              | 筆記本用它平行跑多組設定、整理結果；在 Mac 上也能用來看結果                                     |

## 1. 在 Mac 上做 bundle

```sh
cd ~/Programming/zhiyin  # 你的 repo 資料夾
colab/bundle.sh ~/Desktop/zhiyin-colab.tar.gz
```

大約 1 分鐘（大部分花在 `slim_ptt.py` 的驗證），產生約 24 MB 的檔案，內容是：

- 工作目錄裡的程式碼，包含還沒 commit 的修改。`BUNDLE.json` 記錄 commit、改過的檔案，以及每個資料檔的大小和 SHA-256。
- ptt 和 gsd 兩個資料集需要的資料：
  - McBopomofo 詞庫（7 MB）；
  - PTT 詞庫 `lexicon.txt`、`counts.occ`；
  - n-gram 表 `char3.pkl`（15 MB）；
  - PTT 測試文章 `test.jsonl`，只留 2016 年以後的；
  - 縮減過的 `train.txt`，用來排除訓練資料裡也出現過的句子；
  - UD GSD。
- **不含**模型，也**不含**你的個人資料。

**第一層的設定**：bundle 用的是打包當下 `zhiyin/engine.py` 裡的預設值。第一層調好之後再打包，或在筆記本裡用 `LAYER1` 指定。

### 選項

- `--with-gguf q4_k_m`：把 Mac 上的 `data/models/qwen3-0.6b-base-q4_k_m.gguf` 一起打包，bundle 變成約 400 MB。Colab 就直接用這個檔，和 Mac 上 llama.cpp 跑的是同一個模型，也不必在 Colab 上下載和轉檔。如果第 4 步轉檔失敗，就改用這個選項。
- `--with-gguf f16`：改放 f16 檔（1.2 GB）。通常不需要。
- `--with-personal`：見下面的「隱私」。

## 2. 開 Colab，選 A100

1. 打開 <https://colab.research.google.com>，選「檔案 → 上傳筆記本」，選 `colab/right_context_eval.ipynb`。
2. 選「執行階段 → 變更執行階段類型」，硬體加速器選 **A100 GPU**。A100 需要 Colab Pro、Pro+，或另外購買的運算單元。有「高 RAM」選項的話就打開。
3. 右上角按「連線」。

## 3. 上傳 bundle

兩種方式擇一：

- **直接上傳**：在左側「檔案」窗格上傳 `zhiyin-colab.tar.gz`，檔案會放在 `/content/`。斷線後檔案和結果都會消失。
- **Google 雲端硬碟**（建議，尤其是 400 MB 的 `--with-gguf` 版本）：
  1. 先把檔案放到 `我的雲端硬碟/zhiyin/`。
  2. 在筆記本第 2 步把 `USE_DRIVE = True`。
  3. 結果會寫到 `我的雲端硬碟/zhiyin/results/`，斷線也不會遺失。

## 4. 執行

選「執行階段 → 全部執行」，或從上到下一格一格執行：

1. **確認 GPU**：應該看到 A100。
2. **解開 bundle**：會印出 commit、資料檔，以及這份 bundle 有沒有個人資料。上傳了同名的新 bundle 時，這格會發現檔案不同，重新解開（保留 `data/models` 裡已經做好的模型）。
3. **安裝 llama-cpp-python 0.3.38（CUDA）**：先試預編好的 CUDA wheel，大約 1 分鐘。不行的話從原始碼編譯，大約 15–30 分鐘。**不要**自己執行 `pip install -r requirements.txt`：在 Linux 上它會裝成只用 CPU 的版本。
4. **準備模型**：
   - bundle 裡有 GGUF 就直接用。
   - 沒有的話，從 Hugging Face 下載 `Qwen/Qwen3-0.6B-Base`。版本固定為 Mac 上用的 `da87bfb`，約 1.2 GB。接著用 llama-cpp-python 0.3.38 原始碼附的 `convert_hf_to_gguf.py` 轉成 f16，再用 `tools/quantize_gguf.py` 量化成 Q4_K_M。這和 Mac 上做模型的方法相同。
   - 最後印出這個檔和 Mac 的檔是不是同一個（比對 SHA-256）。
5. **確認用到 CUDA**：log 裡要有 `offloaded 29/29 layers to GPU`。接著用 3 個例子小試跑一次，印出每鍵延遲。
6. **seed 1 網格**：`RIGHT_LM_TOP` ∈ {0, 4, 8, 16} × `RIGHT_LM_WEIGHT` ∈ {0.5, 1, 2}，共 10 組。`top0` 是第二層關閉的基準。
   - 範圍：ptt、gsd 各 150 例，打法 full、first、butlast，用 `--edit` 模式，記錄每鍵延遲。
   - 同時跑的組數預設是「CPU 核心數 − 2」：A100 執行階段有 12 核，所以是 10 組，一輪跑完。
   - 每組佔 GPU 記憶體約 1.5–2.5 GB。40 GB 或 80 GB 的 A100 都綽綽有餘，瓶頸在 CPU。
   - 斷線後重新執行這格，已完成的組會跳過。每組結果記錄了程式碼的雜湊、設定、例數和 seed；換過 bundle、`LAYER1` 或例數後，舊結果不會被跳過，而是重跑。
7. **seed 1 結果**：每組和 `top0` 比較，列出：
   - top-1 與 top-4 命中率；
   - 修好和弄壞的例數，以及符號檢定的 p 值；
   - 每鍵延遲的 p50 和 p95。

   最後加總，印出淨修好最多的一組（`BEST_NAME`）。

8. **seed 0 保留測試**：看完 seed 1 的結果、決定設定後，把 `RUN_HELDOUT = True`，再執行這一格。
   - 它跑基準和你選的設定，各 300 例。
   - 「全部執行」時這格預設不跑。
   - seed 0 只用來做最後的確認，**不要**看了 seed 0 的結果再回頭改設定。
9. **單獨量延遲**（可選）：一次只跑一組，各 30 例。第 6 步是 10 組同時跑、互搶資源，延遲會偏高。
   - 和第 8 步一樣，「全部執行」時預設不跑：選好設定後把 `RUN_LATENCY = True`，再執行這一格。
10. **打包下載**：產生 `zhiyin-results.zip` 並下載。裡面有：
    - 每組的 JSON 和 log；
    - `ENV.json`，記錄 GPU、llama-cpp-python 版本、模型雜湊與 `BUNDLE.json`。

## 5. 帶回 Mac 比較

```sh
cd ~/Programming/zhiyin  # 你的 repo 資料夾
mkdir -p results/colab && unzip ~/Downloads/zhiyin-results.zip -d results/colab
```

`results/` 已經被 git 忽略。接著：

```sh
# 精簡的總表，和筆記本第 7 步相同
.venv/bin/python colab/run_grid.py --summary results/colab/seed1
.venv/bin/python colab/run_grid.py --summary results/colab/seed0

# typing_eval 的完整報表，附出錯的例子；第一個檔是基準
.venv/bin/python evals/typing_eval.py --compare results/colab/seed1/top0.json \
    results/colab/seed1/top4_w1.json results/colab/seed1/top8_w1.json results/colab/seed1/top16_w1.json
.venv/bin/python evals/typing_eval.py --compare results/colab/seed0/top0.json results/colab/seed0/<選定的組>.json
```

`--compare` 只讀 JSON，不用 GPU，不會影響正在用的輸入法。

## 6. 要回傳給 Claude 的東西

- 解開後的資料夾路徑，例如 `results/colab/`。Claude 可以自己讀裡面的 JSON。
- 或者貼上以下文字：
  - 第 7 步的總表；
  - 有跑的話，第 8 步和第 9 步的總表；
  - `ENV.json` 裡的 `gpu`、`llama_cpp_python` 和 `same_gguf_as_mac`。
- 有任何格子出錯的話，附上錯誤訊息，以及 `results/*/logs/` 裡對應的 log 最後幾行。

結果 JSON 裡的 ptt 和 gsd 例子都是公開文字。personal 集（只有用 `--with-personal` 時才有）只記錄名次，不記錄文字。

## 7. 時間與費用（估計）

以下是估計，還沒在 Colab 上實測。

| 步驟                     | 時間                                     |
| ------------------------ | ---------------------------------------- |
| 安裝 llama-cpp-python    | wheel 約 1 分鐘；從原始碼編譯 15–30 分鐘 |
| 準備模型（下載加轉檔）   | 約 3–5 分鐘；用 `--with-gguf` 則免       |
| seed 1 網格（10 組平行） | 約 30–60 分鐘                            |
| seed 0（2 組各 300 例）  | 約 40–80 分鐘                            |
| 單獨量延遲               | 約 5–10 分鐘                             |

**網格時間的根據**：在 Mac 上用 llama.cpp 開第二層，每例三種打法合計約 3–4 秒，所以一組（300 例）約 18 分鐘。Colab 的 CPU 單核比較慢，又有 10 組同時搶資源，所以估計一組要 20–40 分鐘。

**費用**：合計約 1.5–2.5 小時的 A100。A100 大約每小時 12 個運算單元，Colab Pro 的 100 單元約 10 美元，所以總共約 20–30 單元，也就是 2–3 美元左右。實際費率請看 Colab 的「資源」面板。跑完後選「執行階段 → 中斷連線並刪除執行階段」，才不會繼續計費。

## 8. 隱私

`data/personal/` 是你自己的文字：訊息、輸入紀錄和個人詞頻。

- **預設的 bundle 完全不含**這些。
- `colab/bundle.sh --with-personal` 只會加入 `data/personal/messages.jsonl`，這是 personal 集需要的檔案。執行時它會印出警告，並要你輸入 `yes` 才繼續。
- 用了這個選項，你的訊息就會上傳到 Google 的伺服器；放雲端硬碟的話，也會留在雲端硬碟上。
- 第二層的決定用 ptt 和 gsd 就夠了。personal 集留在 Mac 上，等設定選定之後，再在不打字的時候用 MLX 跑小規模確認即可。

## 9. llama.cpp 和 MLX 的數字不能直接比

- Mac 的輸入法用的是 MLX 的 4-bit 量化模型，Colab 用的是 llama.cpp 的 Q4_K_M。兩者的量化方式和運算都不同，光是換後端，名次就會有些差異。
- 因此**只拿同一後端的結果互相比**：每個第二層設定都和同一次 Colab 上的 `RIGHT_LM_TOP=0`（`top0`）比，看修好與弄壞的例數。這個差距才是第二層本身的效果。
- `evals/typing_eval.py --compare` 遇到 LM 不同的檔案會拒絕比較，除非加上 `--mixed-lm`。但 LM 標籤只寫檔名，Colab 和 Mac 的 llama 結果標籤會一樣。只有 `ENV.json` 的 `same_gguf_as_mac` 是 `true` 時，才能把 Colab 的結果和 Mac 上 llama.cpp 跑的結果放在一起比。
- 延遲也一樣：A100 加 CUDA 和 Mac 加 Metal 的毫秒數不同，只看第二層比 `top0` 多花多少。

## 疑難排解

- **wheel 和原始碼編譯都失敗**：把錯誤訊息貼回來。`--with-gguf` 只省掉轉檔，沒有 CUDA 版的 llama-cpp-python 就跑不了。
- **第 4 步轉檔失敗**（Colab 內建的 torch 或 transformers 版本不合）：改用 `--with-gguf q4_k_m` 重新打包。
- **記憶體不足或很慢**：在第 6 步把 `PARALLEL` 調小，例如 6，再重新執行。已完成的組不會重跑。
- **CPU 互搶**：每組的 llama.cpp 預設開「核心數 ÷ 2」個執行緒（`zhiyin/llama_lm.py`），10 組同時跑會遠超過 12 核。模型全在 GPU 上時這些執行緒大多閒著，但如果第 6 步每組的進度比第 5 步小試跑的速度慢上好幾倍，就中斷這格，把 `PARALLEL` 改成 4–6 再執行。
- **斷線**：重新從第 1 步執行。用雲端硬碟的話，已完成的組會保留並跳過；直接上傳的話要重傳 bundle。
