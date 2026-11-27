# tests

| 檔案 | 內容 | 需要 |
|---|---|---|
| `reproduce/test_reproduce.py` | `scripts/reproduce.sh`：從存檔逐位元組重現上傳檔（sha256 `b7c3dc6d…`）；`EQ_FULL=1` 另跑 `--from-heads --team-chain` | `EQ_T1_ROOT` |
| `equivalence/test_prepare.py` | 資料前處理：原 `src/*.py`、`hsl3_extra.py`、`hsl3_build_nh.py` vs `aicup_go.prepare.*`，逐位元組比對，完整資料的輸出再和比賽存檔的 sha256 比對 | `EQ_TESTS_CSV_DIR`、`EQ_PROC_DIR`、`EQ_TINY_TRAIN` |
| `equivalence/test_hsl3_identifier.py` | HSL3 訓練（Muon、Muon＋LZ 兩種家族組合）與嵌入（含 2 個比賽 checkpoint）：原程式（CPU）vs 新程式 `--device cpu`，checkpoint 每個 tensor、每 epoch 的 loss 行、輸出嵌入都完全相同 | `AICUP_EQ_DATA`（`make_micro_roots.py` 的輸出）、`EQ_CKPT_DIR` |
| `equivalence/test_candidate_head.py` | 候選頭與 HSL3 欄位：原 `head_extra.py`／`head_mix2.py` vs 新程式 | `EQ_T1_SMOKE_ROOT`、`EQ_T1_ROOT` |
| `equivalence/test_late_fusion.py` | 融合鎖定、s32 一次驗證、匯出：原程式 vs `train/late_fusion/run_lock.sh` | `EQ_T1_FUSE_ROOT` |
| `equivalence/run_patched.py` | 在 CPU 上執行原本寫死 CUDA 的比賽程式：只替換裝置相關的呼叫（`dev = "cuda"`、`torch.autocast("cuda"`、記憶體上限、`pin_memory`），其餘原封不動 | |
| `smoke/make_subset.py`、`smoke/overlay.py` | `scripts/smoke_test.sh` 用的小型子集與 symlink overlay | |

共同環境變數：`AICUP_REF_T1`（參考程式庫：比賽時的棋手辨識程式）、`AICUP_EQ_WORK`（輸出位置）、`EQ_THREADS`（預設 6）。
執行：`python -m pytest -s -p no:cacheprovider tests/equivalence`（每個測試都在 symlink overlay 裡寫輸出，輸入根目錄不會被寫入）。
結果另外寫進 `$AICUP_EQ_WORK/results.jsonl`。
