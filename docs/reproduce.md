# 重現步驟

> 回到 [README](../README.md)。兩條路：
> (a) **下載權重與中間檔，逐位元組重現上傳檔**（CPU、數十秒，已驗證）；
> (b) **從官方資料完整重新訓練**（GPU、數百 GPU 小時；結果接近但不會逐位元組相同）。
> 所有指令都在 repo 根目錄執行；所有資料、快取、模型與輸出都在 `AICUP_GO_ROOT`（預設 `<repo>/workdir`），程式不寫入 repo。

## 0. 共同準備

```bash
git clone https://github.com/Howardleejhenhao/aicup2026-go-player-identification.git aicup2026-go-player-identification
cd aicup2026-go-player-identification
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt                    # 完整環境（訓練用；torch 請裝符合驅動的 CUDA 版）
# 只做 (a) 逐位元組重現時，只需要：
#   pip install numpy==2.3.5 scipy==1.17.1 "pandas>=2.3" huggingface_hub
export AICUP_GO_ROOT=$PWD/workdir                  # 可改到任何有足夠空間的位置
```

`scripts/env.sh`（每支腳本都會 `source`）讀的環境變數：

| 變數 | 預設 | 意義 |
|---|---|---|
| `AICUP_GO_ROOT` | `<repo>/workdir` | 資料、快取、模型、輸出的根目錄；結構見 `configs/paths.json` |
| `PY` | `python3` | 使用的 Python 直譯器 |
| `NPROC` | 全部核心 | 多程序步驟的程序數 |

## (a) 下載權重，逐位元組重現

### a.1 取得 Hugging Face 讀取權限

- 權重與中間檔放在私有 model repo `StrengthPredict/aicup2026-go-models`（`configs/weights_source.json` 的 `hf_repo_id`；兩個競賽共用，本競賽的檔案在 `task1/` 底下），repo 內路徑 = `configs/weights_manifest.csv` 的 `hf_path` 欄。
- 必須先被授予這個私有 repo 的讀取權限，再登入：

```bash
huggingface-cli login            # 或 export HF_TOKEN=...（不要把 token 寫進任何檔案或指令列紀錄）
```

### a.2 下載

```bash
# 先看會下載什麼（不需要權限）
python3 scripts/download_weights.py --set task1_reproduce --include-restricted --dry-run

# 9 個檔案（約 0.08 GiB）
python3 scripts/download_weights.py --set task1_reproduce --include-restricted
```

- 檔案先存到 Hugging Face 快取（`HF_HUB_CACHE`，否則 `$HF_HOME/hub`，否則 `$AICUP_GO_ROOT/.hf_cache`），再以 symlink 放到 `AICUP_GO_ROOT` 下的正確位置；每個檔案都會核對 sha256。
- 預設關閉 Xet 傳輸（`HF_HUB_DISABLE_XET=1`）。
- 除了兩個鎖定檔以外，所有檔案都由本隊私有特徵或官方資料衍生（manifest 的 `distributable` 不是 `yes`），所以要加 `--include-restricted`。
- 已在 `AICUP_GO_ROOT` 的檔案只核對、不重下載：`python3 scripts/download_weights.py --verify`。

### a.3 重現

```bash
bash scripts/reproduce.sh      # 最後一行：REPRO_TASK1_OK sha256 b7c3dc6d96dedc442b065d0d4c5e80578e1b54ea7bfd369ff4b6f36d080baaf3
```

| 做什麼 | 輸出（相對於 `AICUP_GO_ROOT`） | 時間 |
|---|---|---|
| 核對 9 個輸入的 sha256 → `inference.task1.assemble_submission`（晚期融合＋軟性互斥）→ `inference.task1.check_submission` → 核對輸出 sha256 | `runs/T1FUSE/routeA/lz12sx_repro/sub_t1fuse_routeA_lz12sx.csv`（= 上傳的 `submission_id_t1fuse_lz12sx.csv`） | CPU 約 10 秒 |

- 驗證紀錄（2026-11-27）：從 Hugging Face 下載到全新的空目錄後執行，9 個檔案 sha256 全對，上傳檔逐位元組相同（上面的 sha256）。
- `SKIP_INPUT_SHA=1` 可跳過輸入核對（不建議）。

### a.4 進階選項

```bash
# 從 89 個逐模型分類頭／嵌入重建 HSL3 欄位，再組上傳檔（約 4 分鐘、約 1.3 GB RAM）
python3 scripts/download_weights.py --set task1_heads --include-restricted
bash scripts/reproduce.sh --from-heads
```

- `--from-heads`：`hd_lz12x_{val,test}.npz`、`hd_lz12_val.npz` 會和存檔逐位元組相同；`hd_lz12_test.npz` 因 CPU 上的 torch 擬合最大差約 2e-6，最終 CSV 仍逐位元組相同。輸出用新標籤 `lz12x_rep`／`lz12_rep`，不覆寫存檔。
- `--team-chain`：另外用原始的最後一步（`train/late_fusion/softex_export.py`，經 v13 檢索鏈）再產生一次並比對。需要 torch、numba 與 `runs/T1FUSE/art` 底下完整的 v13 成果檔；這些成果檔限本隊使用，**沒有**放在 Hugging Face（只放了最終組裝需要的 `stylo_v3_fused_k50a_test_scores.npz`）。

### a.5 只拿模型權重（推論或檢查用）

```bash
python3 scripts/download_weights.py --set task1_models --include-restricted   # 64 個 HSL3 checkpoint（約 6.8 GiB；mu1_s12 / mu2_s12 沒有保留）
```

- 用 checkpoint 重算測試嵌入（例）：`python3 -m train.hsl3_identifier.embed runs/HSL3/out/mu10_s410.pt test runs/HSL3/cache/test_id2 runs/HSL3/out/mu10_s410_test.npz`（需要 pool-2 測試棋局的 HumanSL 快取，見 (b) 的 S4）。

### a.6 測試

```bash
EQ_T1_ROOT=$AICUP_GO_ROOT python3 -m pytest -s -p no:cacheprovider tests/reproduce
```

- 新舊程式的等價測試（`tests/equivalence/`）需要比賽時的參考程式與資料根目錄，環境變數見 `tests/README.md`；2026-11-27 的 14 個測試全部相同。

## (b) 完整重新訓練

### b.1 先決條件

| 需要 | 來源 | 用在 |
|---|---|---|
| 官方訓練集 v1.1 | [AICUP2026Data]；放成 `data/raw/aicup2026_go_training_v1.1.tar.xz` | S1 |
| 官方測試檔 | 競賽平台下載；三個 zip 放成 `data/tests_raw/id1.zip`、`id2.zip`、`rank.zip`（解開後在 `tests/*.csv`：`player_identification_{test,candidates,test2,candidates2}_{public,private}.csv`、`rank_prediction_test_{public,private}.csv`）；平台上 zip 的原始檔名：待查 | S1 |
| KataGo v1.18.2 與 HumanSL 模型 | 官方 release，`external/katago/download.sh` 自動下載並核對 sha256 | S4 |
| **本隊私有資料集的讀取權限** | `configs/weights_source.json` 的 `team_dataset`；限競賽用途、不可轉傳 | 訓練棋局的 HumanSL shard（S3）、LZ35 parquet（S6） |
| LZ35 檔 | 手動放到 `ext/lz/`：資料集的 `features/v2_f35.parquet`、`features/v2_f35_opponent.parquet`、`cache/games_meta.parquet`，以及 v13 套件的 `test_base35_joint1610.npz` | S6 |
| v13 成果檔 | 放到 `runs/T1FUSE/art/`（限本隊使用，不在 Hugging Face） | S11–S13 |
| 固定輸入（沒有任何步驟產生） | `runs/HSL3/val_pools_s31_s32.pkl`、19 個 `hd_a19` 分類頭與 `hd_a19_{summary,test}`、`runs/T1FUSE/routeA/hd19/excl_lock.json`（`tau`）；都在 Hugging Face（前兩項在 `task1_heads`，`excl_lock.json` 在 `task1_reproduce`） | S9–S13 |
| 硬體 | 一張 CUDA GPU（8 GB 即可，每個程序可用 `--vram` 限制）；磁碟：資料與快取數十 GB | — |

### b.2 步驟（`scripts/retrain.sh`）

```bash
bash scripts/retrain.sh                       # 依序跑全部步驟：S1 S3 S4 S5 S6 S8 S9 S10 S11 S12 S13
bash scripts/retrain.sh S8 S9                 # 只跑指定步驟；已存在的輸出會跳過
```

| 步驟 | 內容 | 資源 |
|---|---|---|
| S1 | 解開官方資料 → `data/proc`（`aicup_go.prepare.train_arrays`、`test_bundle`、`val_split`） | CPU |
| S3 | 下載訓練棋局的 HumanSL shard → `runs/HSL3/cache/shard{0..3}`（`external.humansl.download_team_shards`、`build_cache`；`KEEP_PARTS=1` 保留原始 part 檔） | CPU；需資料集權限 |
| S4 | 自行以 KataGo 標註 14,200 盤 pool-2 測試棋局 → `runs/HSL3/cache/test_id2`（`ANN_ARGS` 傳額外參數給 `annotate_shards`） | GPU |
| S5 | 每手棋形碼 → `runs/HSL3/extra_{train,test}.npz` | CPU |
| S6 | 不含 HumanSL 的單方著手快取 `nh_own`／`nh_opp`；LZ35 每盤向量 `runs/HSL3/cache/lz*` | CPU；需 `ext/lz/` |
| S8 | 66 個 HSL3 模型＋測試嵌入（`train.hsl3_identifier.task1_models all`，依 `configs/task1_models.csv`） | GPU；每個約 2–2.5 小時（RTX 5060 Laptop） |
| S9 | 39 個驗證模型的候選人分類頭（`train.candidate_head.fit_model_heads`；`THREADS` 預設 6） | CPU |
| S10 | 欄位 `hd_lz12x`（只用驗證模型）與 `hd_lz12`（加全體棋手模型）（`train.candidate_head.build_column`） | CPU |
| S11 | 建 v13 檢索鏈的目錄結構（`train/team_v13/make_root.py`、`check_artifacts.py`） | CPU；需 v13 成果檔 |
| S12 | 只在 s31 鎖定 w／溫度 → s32 看一次 → v13 匯出（`train/late_fusion/run_lock.sh lz12x`；`WORKERS` 預設 4、`CPUSET` 預設全部核心） | CPU；s31 鎖定約 20 分鐘 |
| S13 | 以新的鎖定值組上傳檔（`inference.task1.assemble_submission --from-lock lz12x`）→ `runs/T1FUSE/routeA/lz12sx_retrain/sub_t1fuse_routeA_lz12sx_retrain.csv` | CPU |

### b.3 重新訓練的結果與限制

- GPU 訓練不是逐位元組可重現的，所以重新訓練的上傳檔會接近、但不會和上傳檔逐位元組相同；要比對最終檔，請用 (a)。
- 沒有保留權重的模型（`mu1_s12`、`mu2_s12`）重新訓練時會用相同設定重練，結果不會和比賽時相同。
- 測試棋譜 KataGo 標註的實際指令沒有留存，S4 用的是腳本預設值。

### b.4 快速測試（smoke test）

在真實資料的小子集上確認每個訓練步驟都跑得通（1–2 epoch；分數沒有意義）：

```bash
PYTHONPATH=$PWD python3 tests/smoke/make_subset.py $AICUP_GO_ROOT <子集目錄> --players 2000   # 由完整根目錄建子集
SMOKE_T1_SUBSET=<子集目錄> SMOKE_ROOT=<空目錄> VRAM_GB=2.3 bash scripts/smoke_test.sh
```

- 結果：12／12 步驟 PASS（RTX 5060 Laptop，每個 GPU 程序上限 2.3 GB；含 `FUSE=1`）。
- `FUSE=1` 另跑融合鎖定（需 `SMOKE_T1_FULL` 指到含 v13 成果檔的完整根目錄）。
