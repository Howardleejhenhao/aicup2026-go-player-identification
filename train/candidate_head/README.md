# candidate_head：候選人分類頭與 HSL3 欄位

- `heads.py`：題庫內的 cosine 分類頭（類別向量從候選人棋譜嵌入的和開始，Adam lr 0.02、150 步、scale 20），輸出「題目 × 候選人」的列 z 分數。有兩個版本：有驗證模型用「加 400 位背景棋手、torch 運算」；全玩家模型用「只有候選人、numpy 運算」。兩者浮點順序不同，最終欄位兩種都用到，所以都保留。
- `fit_model_heads.py`（原 `head_extra.py`）：39 個有驗證模型 → `runs/HSL3/scores/hdm/NAME.npz`。
- `build_column.py`（原 `head_mix2.py`，只保留最終用的 `twofam` 模式）：`lz12x`（只用有驗證模型）與 `lz12`（再加 27 個全玩家模型；val 欄位 = lz12x 的逐位元組複製）。模型清單與順序在 `configs/task1_head_column.json`。
- 驗證：`build_column` 重建的 `hd_lz12x_{val,test}.npz` 和比賽存檔逐位元組相同；`hd_lz12_test.npz` 最大差 1.9e-6（torch CPU 擬合；和原程式重跑相同），最後的上傳檔仍逐位元組相同（`scripts/reproduce.sh --from-heads`）。
