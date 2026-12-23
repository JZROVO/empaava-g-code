# EmpaAva G

**定稿版本為 Exp_55 的 G，套件版本為 1.0.0。** 這個 Python 模組接在 EmpaAva 的 FLAME 合併與渲染之間，讓嘴形隨實際發音與語氣調整。角色、音色與渲染器都由主程式沿用。

[組員上傳與整合規定](CONTRIBUTING.md) · [完整操作說明](操作說明.md) · [系統整合範例](examples/empaava_hook.py) · [重現紀錄](驗證.md)

## 公開範圍

此版本提供 G 的程式、彙整統計、整合介面與合成測試。角色圖像、試看片、語音、個別姿勢與原始實驗輸入均留在私人環境。下載後可直接執行下方的四項合成測試。處理真實動作時，請依[操作說明第 3 步](操作說明.md)在本機指定已獲授權的姿勢檔，或從自己的參考動作建立一份。自選姿勢會影響結果。

[資料來源與使用範圍](SOURCES.md) · [下載程式碼 ZIP](https://github.com/evilgreen/empaava-g-code/archive/refs/heads/main.zip)

## 模組位置

目前的 G 套件保留在 `empaava_g/`。新功能各自放在 `modules/<模組名>/`，使用獨立分支與環境。首次提交可直接複製[模組說明範本](modules/_template/README.md)，並依照[協作規定](CONTRIBUTING.md)檢查變更範圍。

```text
角色固定音色 → 共用 WAV ────────┬─────────────────┐
                              ↓                 │
                  DEEPTalk → FLAME 合併 → B0     │
                                         ↓      ↓
實際念出的英文逐字稿 ───────────────→ G 動作修正
                                         ↓
                             新 NPZ → 原有渲染器
```

## 從這裡開始

在 Python 3.12 的獨立環境中，於專案根目錄執行以下指令。測試會自行建立短訊號和假動作陣列，不需要下載角色或取得歷次實驗資料。

```bash
python -m pip install .
python -m unittest discover -s tests -v
```

依操作說明設定 `EMPAAVA_G_POSES` 後，若已有同一段語音的 24 kHz 單聲道 PCM16 WAV、逐字稿與原始 25 fps FLAME 動作，可直接執行以下指令。請將路徑換成自己的輸入。

```bash
python -m empaava_g --wav speech_24k.wav --text-file spoken.txt --motion flame_motion_B0.npz --output flame_motion_G.npz
```

## G 如何調整嘴形

1. **找出發音時間。** 每句用新的 PocketSphinx 解碼器對齊實際逐字稿和語音，再從音量、基頻、時長與高頻能量找出重音、收齒和停頓。
2. **建立連續動作。** 依音素保留雙唇閉合、唇齒接觸、圓唇和母音之間的差異。用真人同音素的統計軌跡引導張口與寬度，對閉唇與停頓加保護，再平滑相鄰幀。
3. **恢復該張開的母音。** 計算先前限制過大開口時壓掉多少幅度，再按母音種類、持續時間與語氣決定補回多少。像 *back* 的 /b/ 保留閉唇，/æ/ 則有更多上下張開的空間。規則依音素和聲學特徵運作，沒有逐句查表。

入口在 [api.py](empaava_g/api.py)，逐句定位在 [_timing.py](empaava_g/_timing.py)，執行順序在 [_pipeline.py](empaava_g/_pipeline.py)，最終母音調整在 [_accent.py](empaava_g/_accent.py)。[assets](empaava_g/assets) 只有執行用的彙整數值與設定，個別目標姿勢在執行時從本機載入。

## 適用範圍

已驗證英文單句、四個角色與固定音色的配對。G 只輸出修正後的 FLAME 動作，保留頭部旋轉、角色形狀與其他欄位。完整成片仍需原 EmpaAva 系統、對應的模型與授權素材。此專案未附回覆規劃、TTS、DEEPTalk、角色模型、渲染器、個別真人影片或原始語音檔。
