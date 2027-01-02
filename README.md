# 知音 (Zhiyin)

<p align="center">
  <img src="docs/demo.gif" width="800" alt="知音打字示範：只打首注音 ㄨㄅㄓㄉ 得到「我不知道」，接著依前文排序、整句輸入、中英混打、注音順序打反自動救回、不打聲調的法律用語，以及直接打 git 指令">
</p>

注音輸入法：每個字可以只打第一個注音，例如 `ㄨㄅㄓㄉ` → 我不知道，再由在本機執行的小型語言模型依前文和你的用詞排序。支援 macOS、Linux（IBus）和 Windows（PIME），鍵盤是大千配置。

示範影片的視窗是重繪的示意畫面，候選字和排序時間是引擎實際跑出來的（[高畫質 MP4](docs/demo.mp4)，產生方式見 [docs/development.md](docs/development.md#示範影片)）。

## 下載安裝

到 [GitHub Releases](https://github.com/mtmatt/zhiyin/releases/latest) 下載最新版。

### macOS（Apple Silicon，macOS 14 以上）

1. 下載 `Zhiyin-<版本>-motif.pkg`（標準版）或 `Zhiyin-<版本>-tone.pkg`（輕量版），按兩下安裝（安裝包皆已由 Apple 公證）。也可以用 [Homebrew](https://brew.sh) 安裝：

   ```sh
   brew install --cask mtmatt/tap/zhiyin       # 標準版（Zhiyin-2.1-Motif-0.1B）
   # 或輕量版（Zhiyin-2.1-Tone-30M，較省磁碟與記憶體）：
   brew install --cask mtmatt/tap/zhiyin-tone
   ```

   第一次安裝時 Homebrew 會問要不要信任 `mtmatt/tap/zhiyin`，按 y；安裝時要輸入管理者密碼。之後用 `brew upgrade --cask zhiyin` 更新。詳見 [mtmatt/homebrew-tap](https://github.com/mtmatt/homebrew-tap)。

2. 安裝完成後大約十幾秒內，輸入法選單裡就會有「知音」（macOS 26 以上會先打開「系統設定」請你確認）。若沒有，到「系統設定」→「鍵盤」→「輸入方式」→「編輯」→「＋」→「中文（繁體）」加入「知音」（安裝程式會自動刷新鍵盤設定快取，通常不需要登出；若仍找不到或換過安裝位置，再登出並重新登入）。
3. **1.0.0 起為單一原生行程（Rust + `llama.cpp`，零 Python、零背景常駐服務）**：第一次打字時會立即以詞頻提供候選字，同時在背景載入本機語言模型（Tone-30M 約 0.2 秒、Motif-0.1B 熱啟動約 0.5 秒；記憶體佔用 Motif 約 120–170 MB、Tone 約 57–95 MB），不需要登入項目或背景 daemon。

### Linux（x86_64，IBus / Fcitx5 — 零 Python 原生版）

1. 確認系統已安裝 IBus 或 Fcitx5（例如 Ubuntu／Debian：`sudo apt install ibus` 或 `sudo apt install fcitx5`），不需安裝 Python 或背景服務。
2. 下載 `zhiyin-<版本>-linux-x86_64.tar.gz`，解開後執行 `./install.sh`：將原生 `libzhiyin_core.so`、IBus 引擎與 Fcitx5 模組裝到 `/opt/zhiyin` 並自動註冊（舊版 0.8.0 的 `zhiyin-engine.service` 會自動停用清理）。
3. 在桌面的輸入法設定（IBus 或 Fcitx5）加入「中文（台灣）」→「知音」。

### Windows（x64，PIME — 支援至 v0.7.1）

> `v0.7.1` 為目前支援 Windows 的最後一個版本（0.8.0 起暫時專注於 macOS 與 Linux）。Windows 使用者請直接下載 [v0.7.1](https://github.com/mtmatt/zhiyin/releases/tag/v0.7.1) 的 `Zhiyin-0.7.1-windows-x64.zip`。

1. 先裝 [PIME](https://github.com/EasyIME/PIME/releases) 輸入法框架。
2. 下載 `Zhiyin-0.7.1-windows-x64.zip`，整個解開後按兩下 `install.bat`：裝到 `C:\Program Files\Zhiyin`、向 PIME 註冊，並設定登入時自動啟動。
3. 重新啟動 PIME（或重新登入 Windows），在 Windows 的語言設定加入「知音 (Zhiyin)」。

## 功能

- **只打首注音也行**：每個字可以只打第一個注音、打完整，或混著打。`ㄌㄧㄠˇㄐ`、`ㄌㄐ`、`ㄌㄧㄠˇㄐㄧㄝˇ` 都會得到「了解」。首選不對時，補最後一個字的注音，或用 Shift＋1..4、Tab／方向鍵選字（每頁四個）。
- **依前文排序**：標準版內建 **Zhiyin-2.1-Motif-0.1B**（1 億有效參數、8 位元量化搭配 Layer-0 PLE mmap，`159.6 MiB`），另提供輕量版 **Zhiyin-2.1-Tone-30M**（`69.0 MiB`）。模型在本機依游標前的文字與跨送出邊界 Token Healing 為候選打分，再加上你自己的詞頻和最近送出的詞，邊用邊學。
- **詞庫外的說法與專業用語**：詞庫內建科技／半導體、醫療、財金與法律等跨領域台灣常用術語（例如「先進封裝」「健保給付」「本票裁定」，一樣不用打聲調）；詞庫沒有的說法會自動用多個詞組合，不打聲調時還會以 PTT 字 n-gram 補上詞庫與組詞找不到的口語寫法。
- **按反了也找得到**：同一個字的注音順序打反（例如把 `ㄉㄧㄢˋㄋㄠˇ` 打成 `ㄉㄢㄧˋㄋㄠˇ`、`ㄉˋㄧㄢㄋㄠˇ`，把 `ㄨㄛˇ` 打成 `ㄛㄨˇ`、`ㄨˇㄛ`，把 `ㄗㄣˇㄇㄜ˙` 打成 `ㄗˇㄣㄇㄜ˙`）、聲調按到下一個字聲母之後（例如 `ㄋㄧㄏˇㄠˇ`），或高驚訝度語境下的跨音節打反與相鄰鍵誤觸（例如 `ㄩㄑㄝㄕㄇㄣ` →「缺什麼」），會由語言模型自動救回首選；若原按鍵本身就是首注音常用詞（例如 `ㄧㄐ` 的「以及／已經」），則保留原本預測並把調換後的候選排在後面。
- **候選視窗風格與自訂主題（macOS）**：點擊輸入法選單最上方的「知音設定…」並切換至「候選風格」分頁開啟即時預覽風格視窗，可一鍵切換 7 套內建風格（系統預設、極簡側標、知音青黛、溫潤宣紙、抹茶森林、深夜極簡、夜幕紫韻），或自訂顏色、背景透明度、圓角、毛玻璃與選取樣式，並支援匯入／匯出 JSON（設定檔位於 `~/Library/Application Support/Zhiyin/theme.json`，手動編輯也會即時生效）。
- **中英混打，不用切換**：在同一段注音組字裡，只要在英文前後空一格即可直接混打中英文，按 `Shift` 輸入的大寫字母會原樣保留（例如 `我在 M4 上跑 PyTorch`、`我把程式碼推到 GitHub 了`）。純英文句子、指令與技術字串也會自動排入候選（例如 `i dont know` → `I don't know`、`git commit -m`、`--cask`、`utf-8`、`llama.cpp`），你自己夾在中文裡寫過的英文術語也會邊用邊學。在非組字狀態下按 Shift＋字母則直接開始獨立英文字，直到空白、標點或 Enter 為止。
- **標點符號選字（macOS）**：預設關閉，按標點鍵直接輸入；在輸入法選單打開「標點符號選字」後，按標點鍵（含 Shift＋9、Shift＋0 的 `（`、`）`）會列出內建的繁體中文標點與名稱（例如 Shift＋逗號有 `，`、`、`、全形空格、`《`、`〈`、`＜`，Shift＋句號有 `。`、`⋯⋯` 等）。`"`、`\`、`<`、`>`、`:`、`?` 也列出按鍵本身的半形符號：前文是中文時全形在第一個，前文是英文、數字或程式碼（例如 `git commit -m `）時半形在第一個。按 Enter 先確認標點，再按一次才送給 app，在聊天視窗打完標點多按一次 Enter 不會把訊息送出。可用 Tab／方向鍵、滑鼠或上排數字鍵選取（「用數字鍵選標點」預設開啟，關掉後上排數字鍵直接開始下一個注音詞）；繼續打字會先收下目前標點，Esc、Backspace 或 Fn＋Delete 則取消（見 [ime/README.md](ime/README.md#punctuation-candidates-on-macos)）。
- **自訂詞庫**：可以自己加詞（注音可不填）、封鎖不想看到的候選詞，以及查看並刪除學壞的詞，立即生效。加入的詞一樣可以只打首注音、不打聲調。macOS 在「知音設定…」→「自訂詞庫」分頁，其他系統用 `settings.py words`（見 [ime/README.md](ime/README.md#your-own-words)）。
- **組字顯示與快捷鍵（macOS）**：在「知音設定…」→「偏好與快捷鍵」分頁可選組字區顯示注音（預設）、實際按下的鍵，或目前的候選詞（並可勾選「按 ↑／↓ 才顯示選字視窗」，平常打字畫面更乾淨）；移動游標、翻頁、選字、清空和取消的快捷鍵都能重新錄製，也能一鍵交換 `←`／`→` 與 `Option`＋`←`／`→`，隨時可恢復預設；下方「固定的按鍵」列出不能改的按鍵（Enter、Shift＋1..4、Backspace、Shift＋字母、標點鍵、Caps Lock）和各自的作用（見 [ime/README.md](ime/README.md#composition-display-and-shortcuts-on-macos)）。
- **領域詞包**：動漫／遊戲／VTuber、醫藥、台灣在地地名三包專有名詞，預設全部關閉。macOS 在「知音設定…」→「領域詞包」分頁勾選，其他系統用 `settings.py packs enable`，立即生效（見 [ime/README.md](ime/README.md#domain-packs)）。

完整的按鍵和設定見 [ime/README.md](ime/README.md#keys)，排序的公式見 [docs/development.md](docs/development.md#排序)。

## 隱私

- 輸入與排序全部在本機執行，平常不連網路：語言模型、詞庫和 PTT 字 n-gram 都在安裝包裡。只有 macOS 上手動點擊輸入法選單的「檢查更新」，或自行開啟「每日自動檢查更新」（預設關閉）時，才會連線至 GitHub 查詢最新版本號。
- 邊用邊學的詞頻，以及自己加入、封鎖的詞，只存在本機：macOS 是 `~/Library/Application Support/Zhiyin/model.json`，Linux 是 `~/.local/share/zhiyin`，Windows 是 `%LOCALAPPDATA%\Zhiyin`。只有自己用 `sync.py` 指定同步資料夾時才會放到那裡。
- 「參考畫面上的字」（只有 macOS）預設關閉，在輸入法選單裡打開，需要「輔助使用」權限。打開後，在空的輸入框開始打字或聚焦時，會讀目前視窗裡輸入框上方的文字（最多 1400 字，例如對方剛傳來的訊息），讓裡面的詞排前面一點；若上方是中文對話內容，也會在空輸入框時預載尾端進本機語言模型前文，大幅提升回覆首句的準確度（純程式碼或非中文介面會自動略過）。所有內容僅留在記憶體、下次讀取時換掉，10 分鐘後不再使用；不寫檔、不進打字紀錄、不上網。密碼欄位不讀，常見的密碼管理 app 也不讀（系統的密碼和鑰匙圈、1Password、Bitwarden、KeePassXC、Dashlane、LastPass、Enpass），其他 app 可以在選單裡選「不要讀」；選單也看得到上次讀了幾個字。Chrome 和 Electron 做的 app（Discord、VS Code 等）被讀過後，會一直維護給輔助功能用的畫面資料，多用一些記憶體，直到那個 app 重開。
- 打字紀錄（每個送出的詞、按鍵和前文 50 字）預設關閉。可在 `~/Library/Application Support/Zhiyin/config.json` 設定 `"log": true` 開啟以搭配原始碼裡的 `ime/log_report.py` 分析，一般使用者不需要打開。查看目前引擎與載入狀態：

  ```bash
  "/Library/Input Methods/Zhiyin.app/Contents/MacOS/Zhiyin" --status
  ```

## 移除

| 系統              | 執行                                                                  | 一併刪除學到的詞           |
| ----------------- | --------------------------------------------------------------------- | -------------------------- |
| macOS             | `"/Library/Input Methods/Zhiyin.app/Contents/Resources/uninstall.sh"` | 加上 `--purge`             |
| macOS（Homebrew） | `brew uninstall --cask zhiyin`                                        | 加上 `--zap`（移到垃圾桶） |
| Linux             | `/opt/zhiyin/uninstall.sh`                                            | 加上 `--purge`             |
| Windows           | `"C:\Program Files\Zhiyin\uninstall.bat"`                             | 加上 `-Purge`              |

不加參數時，學到的詞和設定會留下來，下次安裝可以接著用。開了同步（`sync.py`）時，學到的詞在同步資料夾裡，移除時不會動它，要自己刪。macOS 上，打字紀錄若用 `settings.py log 路徑` 放在別處，`--purge` 也會一起刪除（Homebrew 的 `--zap` 不會）。最後到系統的輸入法設定把「知音」移掉（若還在）。用 Homebrew 移除時不同：`brew uninstall` 不會把「知音」從輸入方式拿掉，在 macOS 27.2.1 上實測，移除後「系統設定」裡看不到它，但 macOS 還記得，重裝後會直接回到輸入方式裡，不會再問。也想把「知音」從輸入方式拿掉的話，移除前先到「系統設定」→「鍵盤」→「輸入方式」→「編輯」，選取「知音」按「－」。

## 評測摘要

在 360 句完全未參與訓練與調參的盲測集上（維基百科、PTT、台灣新聞與對話各 90 句，Apple M4 Pro 實機 MLX 引擎），比較 0.1 版（`Qwen3-0.6B-Base`）、0.2.1 版（`Zhiyin 1 Motif 0.1B`）與現行 0.7 版（`Zhiyin-2.1-Motif-0.1B`）的整句輸入首選正確率與延遲：

| 指標                                    | Qwen3-0.6B-Base (0.1) | Zhiyin 1 Motif 0.1B (0.2.1) |    Zhiyin-2.1-Motif-0.1B (0.7) |
| --------------------------------------- | --------------------: | --------------------------: | -----------------------------: |
| 打聲調，沒有前文                        |                 76.7% |                       80.8% |                      **87.8%** |
| 打聲調，有前文                          |                 83.3% |                       86.1% |                      **91.4%** |
| 不打聲調，沒有前文                      |                 50.0% |                       57.5% |                      **72.5%** |
| 不打聲調，有前文                        |                 63.9% |                       68.9% |                      **83.3%** |
| 整句送出延遲 p50／p95（打聲調、無前文） |           244／613 ms |                  94／226 ms |                 **72／159 ms** |
| 模型檔案大小（MLX 8-bit）               |                     — |                           — | **159.6 MiB**（Tone 69.0 MiB） |
| MLX GPU 峰值記憶體                      |                     — |                           — |                    **326 MiB** |

在另一組 480 句跨領域公開評測集（`pub480`，涵蓋生活對話、科技、新聞與專文）上，0.7 版（`Zhiyin-2.1-Motif-0.1B`）的整句首選正確率為：打聲調有前文 **93.8%**（無前文 86.0%，送出延遲 p50／p95 為 **22.3／39.0 ms**）、不打聲調有前文 **88.8%**（無前文 71.3%）；逐鍵打字排序中位數約 **10–22 ms**。詳細方法與早期基準見 [docs/evaluation.md](docs/evaluation.md)。

## 開發

從原始碼執行、專案結構、現代詞庫和示範影片怎麼產生，見 [docs/development.md](docs/development.md)。macOS 前端的建置與安裝見 [ime/README.md](ime/README.md)，發佈安裝包的流程見 [release/README.md](release/README.md)，在 Colab 上訓練模型見 [colab/README.md](colab/README.md)。

## 資料與授權

- 詞庫：[McBopomofo](https://github.com/openvanilla/McBopomofo)（MIT）
- 評測語料：[UD Chinese GSD](https://github.com/UniversalDependencies/UD_Chinese-GSD)（CC BY-SA 4.0）
- 現代詞庫與評測語料：[PTT-pretrain-zhtw](https://huggingface.co/datasets/yuhuanstudio/PTT-pretrain-zhtw)（僅供學術研究與個人學習，不得商用；文章著作權屬 PTT 原作者）
- 語言模型：**Zhiyin-2.1-Motif-0.1B** 與 **Zhiyin-2.1-Tone-30M**（於繁體中文公開語料預訓練與蒸餾調校，隨安裝包附帶；知音輸入法程式碼本身以 MIT 授權開源）

這些資料都不在 repo 裡，由 `tools/fetch_data.sh` 和 mlx-lm 下載；安裝包裡附上的部分和各套件的授權見 [release/THIRD_PARTY_NOTICES.md](release/THIRD_PARTY_NOTICES.md)。個人資料（`data/personal/`）與評測輸出（`results/`）由 `.gitignore` 排除。
