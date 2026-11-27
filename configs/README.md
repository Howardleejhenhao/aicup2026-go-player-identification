# configs：唯一的設定來源

| 檔案 | 內容 |
|---|---|
| `paths.json` | `AICUP_GO_ROOT` 底下的資料夾結構（和比賽時的工作目錄相同，存檔可直接放進去） |
| `task1_models.csv` | 66 個 HSL3 模型的設定（lr、L、seed、家族、`head_mix2` 清單與位置、硬體、訓練時數；取自各 checkpoint 的 `args`） |
| `task1_head_column.json` | HSL3 欄位的模型清單 MUV／LZV／MUT／LZT，**順序會影響浮點平均，不要改**；參考集成 hd_a19 與一致度門檻 |
| `task1_fusion.json` | 最終組裝的鎖定值：`w_abs`、`temp_scale`、題組大小溫度 `tau`、軟互斥參數、期望 sha256（數值逐字複製自比賽的 lock 檔） |
| `weights_source.json` | 下載來源：本隊 HF model repo id（**唯一一處**，`StrengthPredict/aicup2026-go-models`，私有）、本隊 dataset、KataGo 官方來源與 sha256 |
| `weights_manifest.csv` | 重現與推論需要的每個檔案（本競賽的 163 列）：名稱、任務、家族、用途、`AICUP_GO_ROOT` 內路徑、HF repo 內路徑、大小、sha256、可否公開、在備份中的位置 |
| `sha256/` | 各階段輸入／輸出的 sha256（`task1_*`），路徑相對於 `AICUP_GO_ROOT`，可直接 `sha256sum -c` |
