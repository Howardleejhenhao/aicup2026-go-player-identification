# external：第三方模型與本隊特徵的下載／特徵抽取（只有程式，不含任何權重）

| 資料夾 | 內容 | 用在 |
|---|---|---|
| `katago/download.sh` | 從 KataGo 官方 release 下載 v1.18.2（CUDA 13.2）與 HumanSL 模型 `b18c384nbt-humanv0.bin.gz`，核對 sha256（`configs/weights_source.json`） | `retrain.sh` S4 |
| `humansl/` | `download_team_shards.py`（本隊 HF dataset 的 HumanSL shard；需要資料集權限）、`build_cache.py`（shard → HSL3 快取 `PREFIX_{g,off,t,x}.npy`）、`pool2_games.py` + `annotate_shards.py` + `annotate.py` + `to_shards.py`（我們自己用 KataGo 標註 pool-2 測試棋譜） | S3、S4 |
| `leelazero/build_lz_features.py` | 本隊資料集裡算好的 Leela Zero 35 teacher × 23 統計（parquet）→ 我們的棋局編號 `runs/HSL3/cache/lz*`。我們沒有直接執行 Leela Zero 權重 | LZ 家族（S6） |

- 本隊私有資料（`ext/strength_predict-artifacts/`、`ext/lz/`）只限競賽用途，不可公開或轉傳；由它們算出的快取同樣受限。
- `build_lz_features.py` 的主體和比賽時的 `lz_build.py` 完全相同（只改了路徑設定），因為輸入是 7 GB 的本隊 parquet，無法做小型等價測試（見 `tests/README.md`）。
