# 組員上傳與整合規定

**公開版是獨立快照。小組開發請留在原有協作庫。若要提議公開版變更，請從最新的 `main` 開分支，只提交自己的模組資料夾，再開 Pull Request（PR）。** 若要改主程式或其他人的介面，另開整合 PR，先讓受影響的組員確認。這份文件是小組協作約定，文末有本機檢查方法。

## 1. 先選好工作範圍

| 路徑 | 維護範圍 |
| --- | --- |
| `modules/<模組名>/` | 每個新增功能獨佔一個目錄。程式、依賴、設定範例、測試和使用說明放在一起。 |
| [empaava_g/](empaava_g/) | 已定稿的 G 動作修正。保留套件名稱、路徑及校準數值。經由公開 API 或 CLI 呼叫。 |
| [examples/](examples/) 與未來的 `integration/` | 共用接點與主流程。跨模組串接放在獨立整合 PR。 |
| 根目錄的 README、依賴清單、[tests/](tests/)、[tools/](tools/)、`.github/` | 共用檔案。修改時另開 PR，說明影響範圍。根目錄的 Python 依賴目前供 G 使用。 |

模組名使用小寫英文、數字與底線，第一個字元用英文字母。例如做影像增強可用 `modules/enhancement/`，做延遲量測可用 `modules/latency/`。這兩個名稱是示例，開工前請確認沒有和組員重複。同一模組多人協作時，各開分支並約好各自改哪些檔案。

不要把自己的整份 EmpaAva 副本、其他 Git 專案的 `.git` 目錄或實驗目錄直接複製進來。若功能需要更動上游，附上對應的上游版本及最小變更，讓整合者可重現。

## 2. 第一次上傳

以下以 `enhancement` 為例。請換成自己的模組名，在本專案根目錄執行。尚未複製專案的人先執行 `git clone https://github.com/evilgreen/empaava-g-code.git`，再進入 `empaava-g-code`。

```bash
git status --short
git switch main
git pull --ff-only origin main
git switch -c feat/enhancement-first-import
```

若已有未提交的工作，先在原分支保留再切換。建立 `modules/enhancement/`，將[模組說明範本](modules/_template/README.md)複製成該目錄的 `README.md`，並填入自己的實際指令和資料格式。保留範本原檔。建議結構如下。

```text
modules/enhancement/
├── README.md
├── requirements.txt       # 或該模組自己的 pyproject.toml
├── run.py                 # 獨立入口，可換成其他語言或套件
├── config.example.json    # 如有需要，只放可分享的範例值
└── tests/
```

在自己的環境測過後，只加入這個目錄。切勿用 `git add .` 一次加入整個工作區。

```bash
git add -- modules/enhancement/
git diff --cached --stat
git diff --cached --check
git fetch origin
python tools/check_module.py enhancement
git commit -m "Add independent enhancement module"
python tools/check_module.py enhancement
git push -u origin HEAD
```

在 GitHub 以 `main` 為目標開 PR，填寫自動帶出的[檢查表](.github/pull_request_template.md)。後續更新在同一分支提交即可。每個 PR 聚焦一個功能，合併前請另一位組員閱讀介面和測試結果。不要直接推送 `main`、強制推送共用分支，或重寫已發布的標籤。

## 3. 讓模組可以一起執行

- **環境獨立。** 每個模組管理自己的 Python、CUDA 和依賴版本。以參數、環境變數或設定檔指定模型位置，不寫死個人磁碟路徑、GPU 編號、帳號或主機位址。若有套件衝突，用不同環境的命令列傳檔，參考 [G 的整合程式](examples/empaava_hook.py)。
- **輸入唯讀。** 每次執行由主程式分配唯一的 `run_id`。新模組預設將結果放在 `runs/<run_id>/<模組名>/`，或接受主程式明確指定的新路徑。禁止覆蓋上游檔案或清空共用資料夾。各組員只清理自己產生的檔案。
- **入口明確。** README 至少提供一條可複製的執行指令、一組最小測試和預期輸出。CLI 成功回傳 0，失敗回傳非 0，讓主流程能辨別結果。匯入模組時不要自動下載權重、啟動服務或修改全域設定。
- **介面變更先說明。** 如果要改欄位名稱、單位、解析度、取樣率或 fps，先列出前後差異、受影響的模組及相容做法。現有介面保持可用，等上下游一起驗收後再移除舊路徑。

### 目前的 G 接點

| 階段 | 交接內容 |
| --- | --- |
| TTS → DEEPTalk | 角色固定音色、實際念出的英文逐字稿。16 kHz 單聲道原音先用 `empaava_g.audio` 轉為共用的 24 kHz 單聲道 PCM16 WAV。 |
| FLAME 合併 → G | 相同 WAV 產生的 25 fps 原始 B0 NPZ，`expr` 為 float32 的 (T, 100)，`jaw_pose` 為 float32 的 (T, 3)。 |
| G → 渲染 | 只執行一次 G。保留 B0，將新 NPZ 傳給 `--motion_path`。同一份 WAV 傳給 `--audio_path`。 |
| 渲染 → 後處理 | 保留原始影片，另存新版。若做影像增強，預設維持幀數、播放速度、音軌和時間對齊，明列輸出尺寸。 |

詳細接法與音色設定見[操作說明第 3 至 5 步](操作說明.md)。其他功能只需遵守自己接觸的介面。

## 4. 上傳與合併前檢查

**程式與素材分開。** 不提交密碼、API 金鑰、`.env`、SSH 資料、實驗室私人文件、個人資料、原始音檔、權重、點雲、訓練資料、整包結果或虛擬環境。模型需求寫出取得方式、版本、檔名和預期位置。公開版不接收展示片、角色影像、聲音或姿勢輸入檔。

**本機檢查。** [check_module.py](tools/check_module.py) 只需 Python 3 與 Git，會分別檢查分支已提交和準備提交的路徑，找出跨模組修改、常見敏感檔名、模型與媒體檔。執行前先 `git fetch origin`。它不檢查未加入 Git 的檔案或程式內容，也不會替你修改任何檔案。仍需用 `git diff --cached` 人工核對內容。共用整合 PR 請用 `git diff --name-status origin/main...HEAD` 列出影響範圍，請相關組員確認。

**處理衝突。** 在自己的分支執行 `git fetch origin` 與 `git merge origin/main`。與受影響的組員逐檔確認，不要用整份目錄覆蓋其他人的工作。解決後重跑自己的測試。若改到共用接點，請依[操作說明第 2 步](操作說明.md)跑 G 測試，並用同一組輸入驗證串接前後的輸出。若需回退已合併的變更，以還原提交處理，保留共用歷史。
