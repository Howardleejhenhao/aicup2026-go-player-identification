# aicup_go：資料前處理與共用函式

| 模組 | 內容 |
|---|---|
| `paths.py` | 程式在 repo、資料在 `AICUP_GO_ROOT`（預設 `<repo>/workdir`）；資料夾結構只寫在 `configs/paths.json`。`ensure_parent()` 拒絕透過 symlink 覆寫檔案 |
| `official.py` | 段位標籤、官方計分（`id_points` 等） |
| `games.py` | SGF 執色（`sgf_color`，讓子局黑白對調）、讓子位置、game fold 雜湊、`data/proc` 的讀取函式 |
| `sgf.py` | SGF 文字 → `color*512+point` 的 uint16 著手陣列 |
| `board.py` | numba 棋盤重播（提子、氣） |
| `shapes.py` | 每手的 3×3／半徑 2／5×5 棋形碼與戰術碼（所有 HSL3 模型的輸入） |
| `scoring.py` | `unit`、`zrow`（候選頭用）、`zrow_f32`（融合用；兩者浮點順序不同，各自保留） |
| `prepare/` | 資料前處理 CLI：`train_arrays`（官方訓練 CSV）、`test_bundle`（測試題；讀入兩個競賽的測試檔，格式與比賽時相同）、`val_split`（800 位驗證棋手，種子 20261116）、`shape_codes`、`move_caches`（不含 HumanSL 的單方著手快取） |

執行方式：`PYTHONPATH=<repo> python -m aicup_go.prepare.<模組>`（`scripts/env.sh` 會設定 `PYTHONPATH`）。
命令列上的相對路徑一律相對於 `AICUP_GO_ROOT`。
