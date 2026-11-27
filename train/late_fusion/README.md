# late_fusion：HSL3 欄位融合進 v13 chain（`retrain.sh` S12）

- `run_lock.sh TAG`：`late_fuse_hsl3.py` 的 `lock_s31`（只在 s31 選 w 與溫度）→ `accept_s32`（只看一次）→ `export`（v13 的 QA-ebBP 匯出；最終檔的 pool-1 列來自這裡）→ `softex_check.py`（軟互斥在 s31／s32 的分數，只寫 log）。取代原本的 `lockmx.sh`、`run_lock_ai.sh`、`run_s32_ai.sh`。
- `softex_export.py`：比賽時最後一步的原程式（經由v13 chain 載入）；`scripts/reproduce.sh --team-chain` 用它交叉檢查，結果和 `inference/task1/assemble_submission.py` 逐位元組相同。
- `fit_size_temperatures.py`（原 `excl_val.py`）：在 hd19 融合上擬合題組大小溫度 `tau`（11/22）；最終版沿用當時的 `routeA/hd19/excl_lock.json`。

**沒有重構的原因**：這幾支程式幾乎每一步都呼叫v13 chain 的評估函式（`bootstrap()` 載入的模組、S_qq 快取、QA-ebBP 設定），數值都在 v13 程式裡；一次 s31 鎖定要約 20 分鐘。為了不冒改變結果的風險，內部保留原樣，只把資料路徑改成 `aicup_go.paths`（每個檔案只動 1–3 行，`diff` 見 `code_map/refactor_mapping.md`）。最後的算式另有獨立、可讀的版本 `inference/task1/assemble_submission.py`。
