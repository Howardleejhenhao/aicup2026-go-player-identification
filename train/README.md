# train：每個可訓練方法一個資料夾

| 資料夾 | 方法 | 程式狀態 |
|---|---|---|
| `hsl3_identifier/` | HSL3 逐手 Transformer 棋手辨識模型（AdamW／Muon／LZ 家族）：`train.py`、`embed.py`、`task1_models.py` | 已重構 |
| `candidate_head/` | 每個題庫的候選人 cosine 分類頭（`fit_model_heads.py`）與兩家族合成欄位（`build_column.py`） | 已重構 |
| `late_fusion/` | 把 HSL3 欄位融合進v13 chain：s31 鎖定 w／溫度、s32 一次驗證、匯出（`run_lock.sh`、`late_fuse_hsl3.py`）；`tau` 擬合（`fit_size_temperatures.py`） | 和 v13 chain 緊密耦合，內部保留原樣 |
| `team_v13/` | v12／v13 chain 原始碼（`worktrees/`）＋建立其目錄結構的 `make_root.py`、`check_artifacts.py` | 原樣保留 |

- 執行：`source scripts/env.sh` 之後 `$PY -m train.<資料夾>.<程式> ...`；完整順序見 `scripts/retrain.sh`。
- 每支程式的輸入／輸出寫在檔頭 docstring；所有相對路徑都相對於 `AICUP_GO_ROOT`。
