# 重現步驟

> 回到 [README](../README.md)。兩條路：
> (a) **下載權重與中間檔，逐位元組重現上傳檔**（CPU、數十秒，已驗證）；
> (b) **固定 v13 產物下重新訓練 HSL3**（GPU、數百 GPU 小時；結果接近但不會逐位元組相同）。v13 檢索鏈的成果檔是固定輸入、上游沒有重跑，缺少的模型與上游資料列在 [b.3](#b3-重新訓練的結果與限制缺少的模型與上游資料)。
> 所有指令都在 repo 根目錄執行；所有資料、快取、模型與輸出都在 `AICUP_GO_ROOT`（預設 `<repo>/workdir`），程式不寫入 repo。

## 0. 共同準備

### 0.1 存取權限

| 資源 | 位置 | 需要的權限 | 取得方式 |
|---|---|---|---|
| 程式碼 | GitHub `Howardleejhenhao/aicup2026-go-player-identification`（私有） | 讀取 | 由 repo 擁有者加入為 collaborator |
| 權重與重現用中間檔 | Hugging Face model repo `StrengthPredict/aicup2026-go-models`（私有；`configs/weights_source.json` 的 `hf_repo_id`） | 讀取 | 由 Hugging Face 組織 `StrengthPredict` 授予；見 [a.1](#a1-取得-hugging-face-讀取權限) |
| 本隊私有資料集（HumanSL shard、LZ35） | Hugging Face `StrengthPredict/strength_predict-artifacts`（`team_dataset`） | 限本隊、競賽用途 | 不對外提供；改用 [b.5](#b5-從官方資料重新產生本隊資料集的特徵不下載) 從官方資料重新產生 |
| v13 成果檔（`runs/T1FUSE/art/`） | 不在 GitHub／Hugging Face | 限本隊 | 不對外提供；(a) 只需要其中已放在 Hugging Face 的 `stylo_v3_fused_k50a_test_scores.npz` |
| 官方訓練集與測試檔 | 競賽平台／[AICUP2026Data] | 只限本競賽 | 向主辦單位取得 |

- 申請權限的聯絡窗口：待補（由本隊 TEAM_11488 填寫）。

### 0.2 已驗證的版本與平台

- (a) 的驗證紀錄（2026-11-27）對應當日的初版 commit `7f5c510`（沒有另外記錄驗證時的 commit hash）；`1632997` 相對它在重現路徑用到的 `scripts/`、`inference/`、`aicup_go/`、`configs/`、`train/candidate_head/` 沒有改動。2026-12-03 的整理 commit 只改了文件、`configs/weights_source.json` 的授權說明欄位，以及兩處不影響數值的程式（`check_submission.py` 的格式檢查更嚴格、`env.sh` 的替代指令），之後沒有在真實資料上重跑 (a)。
- 平台：只在 Linux（WSL2 Ubuntu 24.04 LTS）上驗證；腳本依賴 GNU `nproc` 與 `sha256sum`，缺少時 `scripts/env.sh` 改用 `getconf _NPROCESSORS_ONLN` 與 `shasum -a 256`（未跑過完整流程）。

### 0.3 安裝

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

## (b) 固定 v13 產物下重新訓練 HSL3

這不是從零開始的完整重新訓練：v13 檢索鏈的成果檔（`runs/T1FUSE/art/`）是固定輸入，產生它們的上游階段沒有在本 repo 重跑（b.6）。

### b.1 先決條件

| 需要 | 來源 | 用在 |
|---|---|---|
| 官方訓練集 v1.1 | [AICUP2026Data]；放成 `data/raw/aicup2026_go_training_v1.1.tar.xz` | S1 |
| 官方測試檔 | 競賽平台下載；三個 zip 放成 `data/tests_raw/id1.zip`、`id2.zip`、`rank.zip`（解開後在 `tests/*.csv`：`player_identification_{test,candidates,test2,candidates2}_{public,private}.csv`、`rank_prediction_test_{public,private}.csv`）；平台上 zip 的原始檔名：待查 | S1 |
| KataGo v1.18.2 與 HumanSL 模型 | 官方 release，`external/katago/download.sh` 自動下載並核對 sha256 | S4 |
| **本隊私有資料集的讀取權限** | `configs/weights_source.json` 的 `team_dataset`；限競賽用途、不可轉傳。沒有權限時改用 `TEAM_FEATURES=generate`，從官方資料重新產生（[b.5](#b5-從官方資料重新產生本隊資料集的特徵不下載)） | 訓練棋局的 HumanSL shard（S3）、LZ35 parquet（S6） |
| LZ35 檔 | 手動放到 `ext/lz/`：資料集的 `features/v2_f35.parquet`、`features/v2_f35_opponent.parquet`、`cache/games_meta.parquet`，以及 v13 套件的 `test_base35_joint1610.npz`；或依 b.5 重新產生 | S6 |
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

### 各階段的輸入／輸出與驗證

路徑相對於 `AICUP_GO_ROOT`；指令在 repo 根目錄執行。先定義一個比對比賽存檔 sha256 的小函式（`configs/sha256/task1_inputs.tsv` 的欄位：路徑、大小、sha256、種類、限制、步驟）：

```bash
vstep() { awk -F'\t' -v s="$1" 'NR>1 && $6==s {print $3"  "$1}' configs/sha256/task1_inputs.tsv | (cd "$AICUP_GO_ROOT" && sha256sum -c -); }
```

| 階段 | 輸入 | 輸出 | 驗證指令 |
|---|---|---|---|
| (a) 重現 | `configs/sha256/task1_reproduce_inputs.sha256` 列出的 9 個檔 | `runs/T1FUSE/routeA/lz12sx_repro/sub_t1fuse_routeA_lz12sx.csv` | `bash scripts/reproduce.sh`（內含輸入 `sha256sum -c`、`check_submission`、輸出 sha256 比對；最後一行 `REPRO_TASK1_OK`） |
| (a) `--from-heads` | `configs/sha256/task1_head_column_inputs.sha256` 的 89 個檔 | `runs/HSL3/scores/hd_lz12x_rep_*`、`hd_lz12_rep_*` | `bash scripts/reproduce.sh --from-heads`（和 `configs/sha256/task1_expected_outputs.sha256` 比對） |
| S1 | `data/raw/aicup2026_go_training_v1.1.tar.xz`、`data/tests_raw/{id1,id2,rank}.zip` | `data/proc/{moves.npy,offs.npy,meta.npz,test.pkl,val.pkl}` | `vstep S1-S2` |
| S3 | 本隊 shard（下載）或 `TEAM_FEATURES=generate` 重新產生 | `runs/HSL3/cache/shard{0..3}_*` | `vstep S3`（下載的 shard；重新產生的只會接近） |
| S4 | `data/proc/test.pkl`、KataGo v1.18.2、`b18c384nbt-humanv0.bin.gz` | `runs/HSL3/cache/test_id2_*` | `vstep S4`（KataGo 檔一定相同；GPU 標註不是逐位元組可重現，快取只會接近） |
| S5 | `data/proc` | `runs/HSL3/extra_{train,test}.npz` | `vstep S5` |
| S6 | `data/proc`、`ext/lz/*.parquet`、`ext/lz/test_base35_joint1610.npz` | `runs/HSL3/cache/{nh_own,nh_opp}_*`、`runs/HSL3/cache/lz*` | `vstep S6` |
| S8 | S3–S6 的快取、`configs/task1_models.csv` | `runs/HSL3/out/NAME.pt`、`NAME.npz`、`NAME_test.npz` | 沒有逐位元組的比對（GPU）；看 `runs/HSL3/log/` 的 loss，以及 S9 log 裡每個模型的 s31／s32 分數 |
| S9 | S8 的嵌入、`runs/HSL3/val_pools_s31_s32.pkl`、`data/proc/{meta.npz,test.pkl}` | `runs/HSL3/scores/hdm/NAME.npz` | `runs/HSL3/log/fit_model_heads.log` 的每模型 s31／s32 分數 |
| S10 | S9 的分類頭、全體棋手模型的 `NAME_test.npz`、`hd_a19` 系列 | `runs/HSL3/scores/hd_lz12x_{val,test}.npz`、`hd_lz12_{val,test}.npz` | `runs/T1FUSE/log_write_lz12x.txt` 的 `val s31/s32 head-only` 分數、每個全體棋手模型的 `added`／`DROPPED` |
| S11 | v13 成果檔 `runs/T1FUSE/art/` | `runs/T1FUSE/root/` | `train/team_v13/check_artifacts.py`（`retrain.sh` 會印出最後 12 行） |
| S12 | S10 的欄位、S11 的目錄 | `runs/T1FUSE/routeA/lz12x/lock_s31.json`、`sub_t1fuse_routeA_lz12x.csv` | log 中的 s31 鎖定值與 s32 一次驗證分數 |
| S13 | S12 的鎖定、S10 的欄位、`excl_lock.json` | `runs/T1FUSE/routeA/lz12sx_retrain/sub_t1fuse_routeA_lz12sx_retrain.csv` | `python3 -m inference.task1.check_submission runs/T1FUSE/routeA/lz12sx_retrain/sub_t1fuse_routeA_lz12sx_retrain.csv`（只驗格式；分數只會接近上傳檔） |

### b.3 重新訓練的結果與限制；缺少的模型與上游資料

- GPU 訓練不是逐位元組可重現的，所以重新訓練的上傳檔會接近、但不會和上傳檔逐位元組相同；要比對最終檔，請用 (a)。
- 沒有保留權重的模型（`mu1_s12`、`mu2_s12`）重新訓練時會用相同設定重練，結果不會和比賽時相同。
- 測試棋譜 KataGo 標註的實際指令沒有留存，S4 用的是腳本預設值。
- 缺少、因而無法重新產生的模型與上游資料：
  - v13 檢索鏈的上游階段沒有重跑（b.6）；v13 G2-A S2 的 21 個模型權重與 v13 從零重跑需要的 7 個中間檔沒有保留（[models.md §4](models.md#4-沒有保留的權重對重現的影響)）。
  - v13 成果檔限本隊使用，不在 Hugging Face；沒有它就不能跑 S11–S13。
  - 47 個 AdamW 模型只保留部分權重；最終版只用到 19 個 `hd_a19` 的分類頭分數（固定輸入）。
  - 固定輸入 `val_pools_s31_s32.pkl`、`hd_a19` 系列、`excl_lock.json` 沒有任何步驟產生，只能下載。
  - `ext/lz/test_base35_joint1610.npz` 只能下載（限本隊）或依 UPSTREAM.md 的 G4 階段另外產生。
  - 重新產生 LZ35 的 Leela Zero 標注與聚合沒有在真實權重上驗證（b.5）。

### b.4 快速測試（smoke test）

在真實資料的小子集上確認每個訓練步驟都跑得通（1–2 epoch；分數沒有意義）：

```bash
PYTHONPATH=$PWD python3 tests/smoke/make_subset.py $AICUP_GO_ROOT <子集目錄> --players 2000   # 由完整根目錄建子集
SMOKE_T1_SUBSET=<子集目錄> SMOKE_ROOT=<空目錄> VRAM_GB=2.3 bash scripts/smoke_test.sh
```

- 結果：12／12 步驟 PASS（RTX 5060 Laptop，每個 GPU 程序上限 2.3 GB；含 `FUSE=1`）。
- `FUSE=1` 另跑融合鎖定（需 `SMOKE_T1_FULL` 指到含 v13 成果檔的完整根目錄）。

### b.5 從官方資料重新產生本隊資料集的特徵（不下載）

**有本隊資料集的讀取權限時，直接下載算好的檔仍是最快的作法**（`retrain.sh` 的預設）。重新產生需要數百 GPU 小時，而且結果不會和下載的檔逐位元組相同（GPU 浮點誤差），重新訓練的結果因此也只會接近。

```bash
TEAM_FEATURES=generate bash scripts/retrain.sh            # S3、S6 改成重新產生；其他步驟不變
```

| 步驟 | 產生 | 程式 | 需要的第三方權重 | 資源 |
|---|---|---|---|---|
| S3 | `ext/strength_predict-artifacts/humansl10_target/shard{0..3}/part_*.npz`（本隊資料集的檔案排法）→ 快取 `runs/HSL3/cache/shard{0..3}_*` | `external/humansl/regenerate_team_shards.sh`（`shard_games` → `annotate_shards train … --side label` → `to_shards --team-layout`）→ `build_cache` | KataGo v1.18.2、`b18c384nbt-humanv0.bin.gz`（KataGo 官方 release，sha256 見 `configs/weights_source.json`） | GPU；約 1.1×10⁹ 次評估，推算約 190 L4 小時 |
| S6 | `ext/lz/{games_meta,v2_f35,v2_f35_opponent}.parquet` → `runs/HSL3/cache/lz*` | `external/strength_predict/regenerate.sh`（`prep` → `assets fetch` → `annotate --set base35` → `aggregate`，對手方再一次）→ `build_lz_features` | 35 個 Leela Zero 網路（zero.sjeng.org；`external/strength_predict/assets/teachers.json`） | GPU＋CPU；原始執行每一方的標注約 45 GB |
| S6 前 | `ext/lz/test_base35_joint1610.npz`（pool-2 的 14,200 盤） | v13 G4 階段的 `annotate_test_base35.py`（指令見 [train/team_v13/UPSTREAM.md](../train/team_v13/UPSTREAM.md) §1）；`retrain.sh` 不會自動跑，缺檔時 S6 會停下 | 同上 | GPU；比賽時 RTX 5060 Laptop 約 87.5 分鐘 |

- 每一步的輸入、輸出、指令全文與注意事項：[external/README.md](../external/README.md#從官方資料重新產生本隊資料集的特徵不下載)、[external/strength_predict/README.md](../external/strength_predict/README.md)。
- 驗證（2026-12-01）：HumanSL 在 20 盤訓練棋局上和存檔快取比對，每盤標註的手完全相同、特徵差在 FP16 誤差內；`prep` 在 390 盤上和本隊資料集逐位元組相同；`strength_predict` 的原測試與本 repo 的測試（CPU、合成資料）全部通過。Leela Zero 標注與聚合**沒有**在真實權重上驗證（備份裡沒有權重）。

### b.6 v13 成果檔的上游產生程式（沒有重跑）

- v13 檢索鏈的成果檔（`runs/T1FUSE/art/`）在重現與重新訓練時都是固定輸入。產生它們的程式（只收最終版用到的路徑）在 `train/team_v13/upstream/`，每個成果檔 → 產生程式 → 指令 → 輸入 → 硬體的對照表在 [train/team_v13/UPSTREAM.md](../train/team_v13/UPSTREAM.md)。
- 這些上游階段**都沒有在本 repo 重跑**；指令取自原本的腳本與紀錄，沒有紀錄的標「推定」，查不到的標「待查」（例如 `plda_val.npz` 的產生程式）。
