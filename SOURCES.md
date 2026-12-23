# 資料來源與使用範圍

本專案提供英文語音對齊、嘴形與下巴修正的程式，以及執行用的統計量。使用者自行準備取得授權的輸入。請勿提交包含人物影像、語音或個別姿勢的資料。

## 統計量

- 同音素的時間曲線使用 [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) 的中性語句。取 24 位說話者的測量結果，按每人自身活動範圍正規化。依音素在 11 個時間點取樣，先在每人內取平均，再跨人取中位數。公開檔案只含集合層級的曲線，未收錄個人影片、音訊或逐人軌跡。
- Contains information from [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D), made available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Individual database contents are covered by the [Database Contents License 1.0](https://opendatacommons.org/licenses/dbcl/1-0/). The aggregated phoneme table is provided in machine-readable form under ODbL 1.0 as the `median_*` arrays and `phase` in [statistics.npz](empaava_g/assets/statistics.npz).
- 其餘數值為研究過程估計的控制方向、投影係數、平滑權重和規則設定。執行用的七個姿勢欄位與原始校準檔均不隨本庫散布。

## 上游系統

整合範例依據 [EmpaAva System](https://github.com/1114531938/EmpaAva_System) 的介面。請參閱上游的[第三方授權與素材條款](https://github.com/1114531938/EmpaAva_System/blob/main/THIRD_PARTY_LICENSES.md)及[使用規範](https://github.com/1114531938/EmpaAva_System/blob/main/RESPONSIBLE_USE.md)。本庫不附模型權重、FLAME 模型檔、角色素材、渲染成果或聲音。相關資源的權利與取得條件仍由各上游規範決定。

- [FLAME](https://flame.is.tue.mpg.de/) — Li et al., *Learning a model of facial shape and expression from 4D scans*, ACM Transactions on Graphics, 2017.
- [DEEPTalk](https://github.com/1114531938/EmpaAva_System/tree/main/integrations/deeptalk) 提供上游語音動作生成。公開測試以合成陣列取代上游輸入。
- [PocketSphinx](https://github.com/cmusphinx/pocketsphinx) 用於英文逐字稿與語音時間對齊。依賴版本見 [requirements.txt](requirements.txt)。
