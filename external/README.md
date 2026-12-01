# external：第三方模型與本隊特徵的下載、重新產生與特徵抽取（只有程式，不含任何權重）

| 資料夾 | 內容 | 用在 |
|---|---|---|
| `katago/download.sh` | 從 KataGo 官方 release 下載 v1.18.2（CUDA 13.2）與 HumanSL 模型 `b18c384nbt-humanv0.bin.gz`，核對 sha256（`configs/weights_source.json`） | `retrain.sh` S4；重新產生 HumanSL shard |
| `humansl/` | `download_team_shards.py`（本隊 HF dataset 的 HumanSL shard；需要資料集權限）、`build_cache.py`（shard → HSL3 快取 `PREFIX_{g,off,t,x}.npy`）、`pool2_games.py` + `annotate_shards.py` + `annotate.py` + `to_shards.py`（我們自己用 KataGo 標註 pool-2 測試棋譜）、`shard_games.py` + `regenerate_team_shards.sh`（從官方資料重新產生訓練棋局的 HumanSL shard，不下載） | S3、S4 |
| `strength_predict/` | 本隊程式庫的 `strength_predict` 套件中產生 LZ35 特徵的程式（`prep`、`annotate`、`aggregate`…）＋ `opponent_cache.py`、`regenerate.sh`：從官方資料重新產生 `ext/lz/{games_meta,v2_f35,v2_f35_opponent}.parquet`。見 [strength_predict/README.md](strength_predict/README.md) | S6 的輸入 |
| `leelazero/build_lz_features.py` | 本隊資料集裡算好的 Leela Zero 35 teacher × 23 統計（parquet）→ 我們的棋局編號 `runs/HSL3/cache/lz*`。本身不執行 Leela Zero 權重（權重只在 `strength_predict/` 重新產生特徵時用到） | LZ 家族（S6） |

- 本隊私有資料（`ext/strength_predict-artifacts/`、`ext/lz/`）只限競賽用途，不可公開或轉傳；由它們算出的快取同樣受限。重新產生的檔由官方資料算出，同樣只限競賽用途。
- `build_lz_features.py` 的主體和比賽時的 `lz_build.py` 完全相同（只改了路徑設定），因為輸入是 7 GB 的本隊 parquet，無法做小型等價測試（見 `tests/README.md`）。

## 從官方資料重新產生本隊資料集的特徵（不下載）

**有本隊資料集的讀取權限時，直接下載算好的檔仍是最快的作法**（`retrain.sh` 的預設）。沒有權限、或要從頭驗證時，下面的步驟只用官方資料與公開的第三方權重；`TEAM_FEATURES=generate bash scripts/retrain.sh` 會在 S3、S6 自動改走這條路。

| 順序 | 產生的檔（相對於 `AICUP_GO_ROOT`） | 指令 | 輸入 | 第三方權重（來源） | 資源 |
|---|---|---|---|---|---|
| 1 | `ext/strength_predict-artifacts/humansl10_target/shard{0..3}/part_*.npz`（本隊資料集的排法：32 盤一個 chunk、chunk 編號 mod 4 = shard） | `bash external/humansl/regenerate_team_shards.sh [0 1 2 3]`（`shard_games` → `annotate_shards train … --side label` → `to_shards --src train --team-layout`） | `data/proc/{moves,offs,meta}`（S1） | KataGo v1.18.2 ＋ `b18c384nbt-humanv0.bin.gz`（KataGo 官方 release；`external/katago/download.sh` 核對 sha256） | GPU；約 1.1×10⁹ 次 HumanSL 評估，以 pool-2 標註的速度（Colab L4 約 1,580 次／秒）推算約 190 L4 小時；可續跑 |
| 2 | `runs/HSL3/cache/shard{0..3}_{g,off,t,x}.npy` | `python -m external.humansl.build_cache ext/strength_predict-artifacts/humansl10_target/shard<k> runs/HSL3/cache/shard<k>`（S3 的後半，和下載時相同） | 第 1 步 | — | CPU |
| 3 | `ext/lz/games_meta.parquet`、`ext/lz/v2_f35.parquet`、`ext/lz/v2_f35_opponent.parquet` | `bash external/strength_predict/regenerate.sh`（`prep` → `assets fetch` → `annotate --set base35` → `aggregate --teachers-set f35`，對手方再跑一次；指令全文見 [strength_predict/README.md](strength_predict/README.md)） | `data/raw/training/train_*.csv`、`data/tests/rank_prediction_test_{public,private}.csv`（S1） | 35 個 Leela Zero 網路（zero.sjeng.org；id、hash 見 `strength_predict/assets/teachers.json` 與該 README 的表） | GPU（FP32）＋ CPU；原始執行每一方的標注約 45 GB，GPU 時間沒有紀錄 |
| 4 | `ext/lz/test_base35_joint1610.npz`（pool-2 的 14,200 盤） | v13 G4 階段的 `annotate_test_base35.py`，指令見 [train/team_v13/UPSTREAM.md](../train/team_v13/UPSTREAM.md) §1 | `data/proc/test.pkl`、第 3 步的權重 | 同上 | GPU；比賽時 RTX 5060 Laptop 約 87.5 分鐘 |
| 5 | `runs/HSL3/cache/lz_*.npy`、`lzt_*.npy` | `python -m external.leelazero.build_lz_features`（S6，和下載時相同） | 第 3、4 步 | — | CPU、大量 RAM |

- 第 1 步的設定和本隊資料集 shard 的 `config.json` 相同：10 個 profile `preaz_10k`…`preaz_9d`、1 visit、原始 policy、日本規則、貼目 6.5、輪走方勝率、上下鏡像棋盤；標註「SGF 標記的那一方」的所有手，讓子 ≥2 的棋局也標（不擺讓子石）。原本寫出這些 shard 的程式不在我們的備份裡；`annotate.py` 是我們依同一設定寫的，2026-12-01 在 20 盤訓練棋局（含 4 盤讓子 ≥2）上和存檔的 shard 快取比對：每盤標註的手完全相同，30 維特徵的最大絕對差 `log p` 0.031、`log(p/max)` 0.039、勝率 0.0024（平均 0.0019／0.0020／0.0001），屬於 FP16 與 float16 存檔的誤差。
- 和下載版的差別：本隊資料集的 `shard0` 另外重複收了 20,096 盤（它們也在其他 shard 裡）；重新產生的版本沒有這些重複。棋手辨識只用訓練棋局，不需要棋力測試棋局的 shard 列。
- 第 3 步沒有在真實權重上驗證（備份裡沒有 Leela Zero 權重）；驗證內容與限制見 [strength_predict/README.md](strength_predict/README.md#驗證2026-12-01)。

## 改動紀錄（2026-12-01：加入重新產生本隊資料集特徵的程式）

| 檔案 | 改動 |
|---|---|
| `humansl/annotate.py` | 新增 `--side {scol,label}`（預設 `scol` = 原本的行為：被標記棋手在著手序列中的顏色、跳過讓子 ≥2；`label` = SGF 標記的那一方、讓子 ≥2 也標，即本隊資料集 shard 的作法）；docstring 同步 |
| `humansl/to_shards.py` | 新增 `--src train`（以 `data/proc` 核對覆蓋）、`--side`（核對用）、`--team-layout`（每 32 盤一個 part、寫到 `shard<chunk mod 4>/`）；預設行為（`--src test`、一個輸入檔一個 part）不變 |
| `humansl/shard_games.py`、`humansl/regenerate_team_shards.sh` | 新增（我們寫的） |
| `strength_predict/` | 新增：本隊程式庫的套件（刪減與改動見 [strength_predict/README.md](strength_predict/README.md#改動紀錄相對於原檔原檔-sha256-在-sha256sums_originaltxt)）＋我們寫的 `opponent_cache.py`、`regenerate.sh` |
| `../scripts/retrain.sh` | 新增 `TEAM_FEATURES=generate`（S3、S6 改成重新產生）；預設行為不變 |
