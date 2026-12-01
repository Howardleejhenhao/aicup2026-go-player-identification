# team_v13：v12／v13 辨識 chain（原樣保留）

- `worktrees/`：比賽時實際載入的 45 個檔案（清單取自 `import_trace.json`）。內容沒有改，只改了兩行 docstring 去除個人資訊（`worktrees/exp-val-clean600/player_id/val_clean600/benchmark.py` 第 5 行、`worktrees/v7-submit/player_id/humansl/hsl_submit_v7.py` 第 20 行）。原檔 sha256：`SHA256SUMS_original.txt`。
- `make_root.py`：在 `$AICUP_GO_ROOT/runs/T1FUSE/root` 建立v13 程式預期的目錄結構（目錄是真的、檔案是 symlink），v13 成果檔放在 `runs/T1FUSE/art/`；`--local-fill` 用我們自己的等價檔補上缺的 `.cache_data`。
- `check_artifacts.py`：列出 Route A 還缺哪些檔案。
- 這兩支是我們的程式，只把預設路徑改成 `aicup_go.paths`。
- 除了上面兩行 docstring 外沒有修改。隊內資料集、第三方 teacher 權重與由資料產生的檔案不在 repo 內。
- `upstream/` 與 [`UPSTREAM.md`](UPSTREAM.md)：最終上傳檔用到的 v13 成果檔（以及 LZ35 家族的 `test_base35_joint1610.npz`）的產生程式，只收最終路徑上的階段；逐檔對照「成果檔 → 最終流程誰讀 → 產生程式 → 指令 → 輸入 → 硬體／時間」。本 repo 沒有重跑這些階段；程式只改了路徑與個人資訊（改動紀錄在 `UPSTREAM.md` §8，原檔 sha256 在 `upstream/SHA256SUMS_original.txt`）。
