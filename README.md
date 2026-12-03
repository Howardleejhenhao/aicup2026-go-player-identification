# AI CUP 2026 圍棋棋力與風格預測：競賽一（棋手辨識，TEAM_11488）

本 repo 是競賽一（棋手辨識）的完整程式：資料前處理、HSL3 逐手 Transformer 棋手編碼器、每池候選人分類頭、晚期融合與軟性互斥分配。程式、設定與 sha256 都在 repo 內；權重與中間檔在 Hugging Face（私有）。競賽二（棋力預測）在另一個 repo `aicup2026-go-rank-prediction`。

| 競賽 | 最終上傳檔 | 公榜 | 上傳當時名次 | 私榜 | sha256 |
|---|---|---|---|---|---|
| 競賽一 棋手辨識 | `submission_id_t1fuse_lz12sx.csv`（lz12sx） | 0.9049776 | 7／136 | 0.9009915（第 9 名／136） | `b7c3dc6d96dedc442b065d0d4c5e80578e1b54ea7bfd369ff4b6f36d080baaf3` |

## 概要

- **方法**：v13 檢索鏈（多支柱檢索＋平滑重排）的 Stage 3 前分數，晚期融合 66 個 HSL3 模型的「每池候選人分類頭」欄位（Muon 家族與 LZ35 家族各半），再以軟性互斥分配取前 5 名。
- **重現**：從 Hugging Face 下載的檔案可逐位元組重現上傳檔（2026-11-27 驗證，見[重現（下載權重）](#重現下載權重)）；新舊程式的 14 個等價測試全部相同（2026-11-27）；smoke test 12／12 通過（RTX 5060 Laptop，每程序 VRAM 上限 2.3 GB）。

詳細文件（`docs/`）：

| 文件 | 內容 |
|---|---|
| [docs/task1_method.md](docs/task1_method.md) | 架構圖、HSL3 輸入與訓練、分類頭、twofam、晚期融合、軟性互斥 |
| [docs/data_processing.md](docs/data_processing.md) | SGF 解析、讓子棋顏色與本人方標記、驗證切分、HumanSL 查詢、棋形碼、LZ35 |
| [docs/models.md](docs/models.md) | 外部模型與授權、自行訓練的模型（數量、機器、時間、保留與否）、Hugging Face 檔案集合 |
| [docs/experiments.md](docs/experiments.md) | 所有版本：改動、驗證、公榜、是否上傳、保留／放棄原因 |
| [docs/innovation.md](docs/innovation.md) | 創新性與「修改了外部資源的哪一部分」 |
| [docs/reproduce.md](docs/reproduce.md) | 重現的完整步驟：(a) 下載權重逐位元組重現、(b) 固定 v13 產物下重新訓練 HSL3；各階段的輸入／輸出／驗證指令 |
| [docs/references.md](docs/references.md) | 參考文獻（APA 7）與核對狀態 |

repo 結構（每個資料夾都有自己的 README）：

```
aicup_go/     library: paths, official scoring, SGF parsing, board replay, shape codes, prepare/ CLIs
external/     KataGo download + HumanSL annotation, team HumanSL shard download or regeneration, Leela Zero (LZ35) features
              and their generator (strength_predict/)
train/        one folder per trainable method (hsl3_identifier, candidate_head, late_fusion, team_v13)
inference/    final assembly of the upload (task1/)
configs/      the only configuration source: paths, model lists, locked values, weights manifest, sha256
scripts/      env.sh, download_weights.py, reproduce.sh, retrain.sh, smoke_test.sh
tests/        reproduce/, equivalence/ (old vs new code), smoke/
docs/         detailed documentation (this README links every page)
```

## 環境

| 項目 | 比賽時 | 本 repo 的重現驗證 |
|---|---|---|
| 作業系統 | WSL2 Ubuntu 24.04 LTS（筆電）；Google Colab；租用雲端 GPU 主機 | WSL2 Ubuntu 24.04 LTS |
| GPU | RTX 5060 Laptop 8 GB、Colab L4、租用 2× RTX 4090 | 重現只用 CPU；smoke test 用 RTX 5060 Laptop（每程序上限 2.3 GB） |
| CPU | Intel Core i9-14900HX（筆電） | 同左 |
| Python | 筆電 CPython 3.11；租用機 Python 3.12 | CPython 3.11 |
| 主要套件 | torch 2.14.1（cu130／cu132）、numpy 1.26.4（筆電）／2.x（租用機）、scipy 1.17.1、pandas 3.0.6、numba 0.68.1 | numpy 2.3.5、pandas 2.3.3、torch 2.12.1（CPU）、numba 0.68.1 |

安裝與設定（在 repo 根目錄執行）：

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt     # torch 請裝符合驅動的 CUDA 版本（download.pytorch.org）
export AICUP_GO_ROOT=$PWD/workdir   # 資料、快取、模型、輸出的根目錄（可省略，預設即此）
```

- 只做逐位元組重現時，只需要 `numpy`、`scipy`、`pandas`、`huggingface_hub`（見 [docs/reproduce.md](docs/reproduce.md#0-共同準備)）。
- 每支 shell 腳本都會 `source scripts/env.sh`，它讀 `AICUP_GO_ROOT`（預設 `<repo>/workdir`）、`PY`（預設 `python3`）、`NPROC`（預設全部核心），並把 repo 加進 `PYTHONPATH`。
- 平台：整個流程只在 Linux（WSL2 Ubuntu 24.04 LTS）上驗證過。腳本依賴 GNU coreutils 的 `nproc` 與 `sha256sum`；沒有這兩個指令的系統（例如 macOS）由 `scripts/env.sh` 改用 `getconf _NPROCESSORS_ONLN` 與 `shasum -a 256`（雜湊值與 `-c` 格式相同），這個替代路徑沒有跑過完整流程。KataGo 下載的是 Linux x64 CUDA 版，GPU 步驟需要 Linux／WSL。
- 外部模型：KataGo v1.18.2 與 HumanSL 模型 `b18c384nbt-humanv0`（`external/katago/download.sh` 從官方 release 下載並核對 sha256）。網址與 sha256 在 `configs/weights_source.json`。
- 生成式 AI：見[生成式 AI 使用聲明](#生成式-ai-使用聲明)。

## 資料放置

所有資料、快取、模型與輸出都在一個根目錄 `AICUP_GO_ROOT`（預設 `<repo>/workdir`；結構只寫在 `configs/paths.json`，和比賽時的工作目錄相同）。程式不會寫入 repo，也拒絕寫進 symlink 的資料夾。

```
$AICUP_GO_ROOT/
  data/raw/aicup2026_go_training_v1.1.tar.xz     official training set v1.1 (retrain only)
  data/tests_raw/{id1,id2,rank}.zip              official test files (retrain only; CSVs inside tests/)
  data/proc/                                     moves.npy, offs.npy, meta.npz, test.pkl, val.pkl
  ext/katago/                                    KataGo + HumanSL model (external/katago/download.sh)
  ext/strength_predict-artifacts/                team dataset HumanSL shards (team-restricted), or the regenerated ones + Leela Zero weights (models/)
  ext/lz/                                        LZ35 parquet + test_base35_joint1610.npz (team-restricted, or regenerated)
  ext/strength_predict_work/                     work dir of the LZ35 regeneration (TEAM_FEATURES=generate)
  runs/HSL3/{cache,out,scores}/                  HSL3 caches, checkpoints, embeddings, head scores
  runs/T1FUSE/{art,root,routeA}/                 v13 artifacts, shadow root, fusion locks and outputs
```

- 官方資料（訓練集 v1.1 [AICUP2026Data] 與測試檔）只限本競賽使用，repo 不附資料。
- 本隊私有資料集（訓練棋局的 HumanSL shard、LZ35）與 v13 成果檔限競賽用途、不可公開或轉傳，不在 repo 內；由它們衍生的快取與模型也比照辦理。
- HumanSL shard 與 LZ35 也可以從官方資料重新產生（產生程式在 `external/humansl/`、`external/strength_predict/`，需要 GPU 與公開的 KataGo／Leela Zero 權重；見 [docs/reproduce.md b.5](docs/reproduce.md#b5-從官方資料重新產生本隊資料集的特徵不下載)）；有資料集權限時，直接下載仍是最快的作法。

## 存取權限與已驗證的版本

本 repo、權重與部分中間檔都是私有的。審查者需要的權限與取得方式：

| 資源 | 位置 | 需要的權限 | 取得方式 |
|---|---|---|---|
| 程式碼（本 repo） | GitHub `Howardleejhenhao/aicup2026-go-player-identification`（私有） | 讀取 | 由 repo 擁有者加入為 collaborator |
| 權重與重現用中間檔 | Hugging Face model repo `StrengthPredict/aicup2026-go-models`（私有；本競賽的檔案在 `task1/`） | 讀取 | 由 Hugging Face 組織 `StrengthPredict` 授予讀取權限，再 `huggingface-cli login`（或 `HF_TOKEN`） |
| 本隊私有資料集（訓練棋局的 HumanSL shard、LZ35） | Hugging Face `StrengthPredict/strength_predict-artifacts`（`configs/weights_source.json` 的 `team_dataset`） | 限本隊、競賽用途，不可轉傳 | 不對外提供；可用 `TEAM_FEATURES=generate` 從官方資料重新產生（[docs/reproduce.md b.5](docs/reproduce.md#b5-從官方資料重新產生本隊資料集的特徵不下載)） |
| v13 成果檔（`runs/T1FUSE/art/`） | 不在 GitHub／Hugging Face | 限本隊 | 不對外提供；逐位元組重現只需要其中的 `stylo_v3_fused_k50a_test_scores.npz`（已在 Hugging Face） |
| 官方訓練集與測試檔 | 競賽平台／[AICUP2026Data] | 只限本競賽 | 向主辦單位取得；repo 不附 |

- 申請權限的聯絡窗口：待補（由本隊 TEAM_11488 填寫）。
- 已驗證的版本：逐位元組重現的驗證紀錄（2026-11-27）對應當日的初版 commit `7f5c510`（repo 沒有另外記錄驗證時的 commit hash）。`1632997` 相對 `7f5c510`，重現路徑用到的 `scripts/`、`inference/`、`aicup_go/`、`configs/`、`train/candidate_head/` 沒有任何改動。
- 之後的整理 commit（2026-12-03）只改了文件、`configs/weights_source.json` 的授權說明欄位（腳本只讀原有欄位），以及兩處不影響數值的程式：`inference/task1/check_submission.py` 改成更嚴格的格式檢查（只在合成資料上測過有效與無效輸入，沒有在真實輸出上重跑）、`scripts/env.sh` 在缺少 `nproc`／`sha256sum` 時改用替代指令（Linux 上行為不變）。

## 快速開始

```bash
git clone https://github.com/Howardleejhenhao/aicup2026-go-player-identification.git aicup2026-go-player-identification && cd aicup2026-go-player-identification
pip install numpy==2.3.5 scipy==1.17.1 "pandas>=2.3" huggingface_hub
huggingface-cli login                                                  # 需被授予私有 repo 讀取權限
python3 scripts/download_weights.py --set task1_reproduce --include-restricted
bash scripts/reproduce.sh     # -> REPRO_TASK1_OK sha256 b7c3dc6d...
```

## 重要模組的輸入／輸出

路徑都相對於 `AICUP_GO_ROOT`；完整的步驟與驗證指令見 [docs/reproduce.md](docs/reproduce.md#各階段的輸入輸出與驗證)。

| 階段 | 模組（指令） | 輸入 | 輸出 | 驗證 |
|---|---|---|---|---|
| 重現 (a) | `inference.task1.assemble_submission`（`scripts/reproduce.sh`） | 9 個檔（`configs/sha256/task1_reproduce_inputs.sha256`）：`hd_lz12_*`、v13 的 `stylo_v3_fused_k50a_test_scores.npz`、鎖定檔、`test.pkl` 等 | `runs/T1FUSE/routeA/lz12sx_repro/sub_t1fuse_routeA_lz12sx.csv` | 腳本內 `sha256sum -c` 輸入；`inference.task1.check_submission`；輸出 sha256 = `configs/sha256/task1_final_submission.sha256`，最後一行 `REPRO_TASK1_OK` |
| S1 前處理 | `aicup_go.prepare.{train_arrays,test_bundle,val_split}` | `data/raw/aicup2026_go_training_v1.1.tar.xz`、`data/tests_raw/{id1,id2,rank}.zip` | `data/proc/{moves.npy,offs.npy,meta.npz,test.pkl,val.pkl}` | 和比賽存檔的 sha256 比對（`task1_inputs.tsv` 的 `S1-S2` 列） |
| S3／S4 HumanSL 特徵 | `external.humansl.*`、`external/katago/download.sh` | 本隊 shard（或重新產生）；KataGo v1.18.2 ＋ `b18c384nbt-humanv0.bin.gz` | `runs/HSL3/cache/shard{0..3}_*`、`runs/HSL3/cache/test_id2_*` | `task1_inputs.tsv` 的 `S3`、`S4` 列（GPU 標註不是逐位元組可重現，重新產生時只會接近） |
| S5／S6 棋形碼、單方快取、LZ35 | `aicup_go.prepare.{shape_codes,move_caches}`、`external.leelazero.build_lz_features` | `data/proc`、`ext/lz/*.parquet`、`test_base35_joint1610.npz` | `runs/HSL3/extra_{train,test}.npz`、`runs/HSL3/cache/{nh_own,nh_opp,lz}*` | `task1_inputs.tsv` 的 `S5`、`S6` 列 |
| S8 HSL3 模型 | `train.hsl3_identifier.task1_models` | S3–S6 的快取、`configs/task1_models.csv` | `runs/HSL3/out/NAME.pt`、`NAME.npz`（驗證嵌入）、`NAME_test.npz`（測試嵌入） | GPU 不是逐位元組可重現；看訓練 log 的 loss 與 S9 的驗證分數 |
| S9／S10 候選人分類頭、欄位 | `train.candidate_head.{fit_model_heads,build_column}` | S8 的嵌入、`runs/HSL3/val_pools_s31_s32.pkl`、`hd_a19` 系列 | `runs/HSL3/scores/hdm/NAME.npz`、`runs/HSL3/scores/hd_lz12x_*`、`hd_lz12_*` | 用下載的嵌入時：`reproduce.sh --from-heads`（和存檔比 sha256）；重新訓練時看 log 的 s31／s32 分數 |
| S11–S13 融合、軟性互斥、組檔 | `train/late_fusion/run_lock.sh`、`inference.task1.assemble_submission --from-lock` | S10 的欄位、v13 成果檔、`excl_lock.json` | `runs/T1FUSE/routeA/lz12sx_retrain/sub_t1fuse_routeA_lz12sx_retrain.csv` | `inference.task1.check_submission`（格式）；分數只會接近上傳檔 |

## 重現（下載權重）

- 權重與重現用的中間檔放在 Hugging Face 私有 model repo `StrengthPredict/aicup2026-go-models`（兩個競賽共用這個 HF repo，本競賽的檔案都在 `task1/` 底下）；repo 內的路徑 = `configs/weights_manifest.csv` 的 `hf_path` 欄。必須先被授予這個私有 repo 的讀取權限。
- manifest 共 163 列；`mu1_s12`、`mu2_s12` 兩個模型的權重比賽時沒有保留（這兩列沒有 sha256），但它們的嵌入與分類頭分數都在，不影響重現。
- 由本隊私有特徵或官方資料衍生的檔案（`distributable` 不是 `yes`）要加 `--include-restricted`；只有兩個鎖定檔（`lock_s31.json`、`excl_lock.json`）不需要。

| 集合（`--set`） | 檔案數 | 大小（約） | 用途 |
|---|---|---|---|
| `task1_reproduce` | 9 | 0.08 GiB | `reproduce.sh` |
| `task1_heads` | 89 | 0.98 GiB | `reproduce.sh --from-heads`（從逐模型分類頭重建欄位） |
| `task1_models` | 66（64 個可下載） | 6.78 GiB | HSL3 checkpoint |

```bash
python3 scripts/download_weights.py --set task1_reproduce --include-restricted --dry-run   # 列出會下載的檔案
python3 scripts/download_weights.py --set task1_reproduce --include-restricted
python3 scripts/download_weights.py --verify                                              # 只核對已存在檔案的 sha256
bash scripts/reproduce.sh [--from-heads] [--team-chain]
```

- 核對 9 個輸入的 sha256 → 晚期融合＋軟性互斥（`inference.task1.assemble_submission`，常數在 `configs/task1_fusion.json`）→ 輸出 `runs/T1FUSE/routeA/lz12sx_repro/sub_t1fuse_routeA_lz12sx.csv`，sha256 必須等於 `b7c3dc6d…baaf3`。CPU 約 10 秒。
- 2026-11-27 驗證：從 Hugging Face 下載到全新的空目錄後執行，上傳檔逐位元組相同。
- `--team-chain` 需要完整的 v13 成果檔（限本隊使用，不在 Hugging Face）。完整說明見 [docs/reproduce.md (a)](docs/reproduce.md#a-下載權重逐位元組重現)。

## 固定 v13 產物下重新訓練 HSL3

這**不是**從零開始的完整重新訓練：v13 檢索鏈的成果檔（Stage 3 前分數 `S_pre_stage3` 等）在這裡是固定輸入，只重新訓練 HSL3 模型、分類頭、晚期融合與軟性互斥。依相依順序：

```bash
bash scripts/retrain.sh                 # S1 S3 S4 S5 S6 S8 S9 S10 S11 S12 S13（可只指定部分步驟，例如 "S8 S9"）
```

- 每一步都會跳過已存在的輸出，可中斷後續跑。
- 先決條件：官方資料、KataGo（自動下載）、**本隊私有資料集的讀取權限**（訓練棋局的 HumanSL shard、LZ35）、v13 成果檔，以及幾個沒有任何步驟產生的固定輸入（`val_pools_s31_s32.pkl`、`hd_a19` 系列、`excl_lock.json`，都在 Hugging Face）。
- 沒有資料集權限時：`TEAM_FEATURES=generate bash scripts/retrain.sh` 讓 S3、S6 從官方資料重新產生 HumanSL shard 與 LZ35（KataGo HumanSL 約 1.1×10⁹ 次評估、推算約 190 L4 小時，另加 35 個 Leela Zero 網路的標注；pool-2 的 `test_base35_joint1610.npz` 要先依 UPSTREAM.md 產生）。步驟、權重來源與驗證見 [docs/reproduce.md b.5](docs/reproduce.md#b5-從官方資料重新產生本隊資料集的特徵不下載)、[external/README.md](external/README.md)。
- 計算量：66 個 HSL3 模型，每個在 RTX 5060 Laptop 上約 2–2.5 小時。
- GPU 訓練不是逐位元組可重現的：重新訓練的結果會接近、但不會等於上傳檔；要比對最終檔請用上一節。
- smoke test（小子集、1–2 epoch，只驗證每個訓練步驟能跑）：`scripts/smoke_test.sh`。
- 每一步的指令、資源與環境變數（`THREADS`、`WORKERS`、`CPUSET`、`KEEP_PARTS`、`ANN_ARGS`）見 [docs/reproduce.md (b)](docs/reproduce.md#b-固定-v13-產物下重新訓練-hsl3)。

**缺少的模型與上游資料**（重新訓練因此無法完全還原比賽時的狀態）：

| 缺什麼 | 影響 |
|---|---|
| v13 檢索鏈的上游階段 | 產生程式在 `train/team_v13/upstream/`、對照表在 [train/team_v13/UPSTREAM.md](train/team_v13/UPSTREAM.md)，但**沒有**在本 repo 重跑；部分指令標「推定」，`plda_val.npz` 等的產生程式「待查」（[docs/reproduce.md b.6](docs/reproduce.md#b6-v13-成果檔的上游產生程式沒有重跑)） |
| v13 G2-A S2 的 21 個模型權重、v13 從零重跑需要的 7 個中間檔 | 沒有保留；只剩分數與嵌入，無法從零重跑 v13（[docs/models.md §4](docs/models.md#4-沒有保留的權重對重現的影響)） |
| v13 成果檔本身 | 限本隊使用，不在 Hugging Face；沒有它就不能跑 S11–S13（逐位元組重現不受影響） |
| HSL3 `mu1_s12`、`mu2_s12` 的權重 | 比賽時沒有保留；重新訓練會用相同設定重練，結果不會相同（嵌入與分類頭分數在 Hugging Face） |
| 部分 AdamW 模型的權重 | 47 個 AdamW 模型只保留部分；最終版只用到 19 個 `hd_a19` 的分類頭分數（固定輸入，在 Hugging Face） |
| 固定輸入 `val_pools_s31_s32.pkl`、`hd_a19` 系列、`excl_lock.json` | 沒有任何步驟產生它們，只能下載 |
| `ext/lz/test_base35_joint1610.npz`（pool-2 的 LZ35） | 只能下載（限本隊）或依 UPSTREAM.md 的 G4 階段另外產生；`retrain.sh` 不會自動產生 |
| 測試棋譜 KataGo 標註（S4）的實際指令 | 沒有留存，S4 用腳本預設值 |
| Leela Zero 權重上的標注與聚合 | 重新產生 LZ35 的程式**沒有**在真實權重上驗證過 |
| 官方資料 | repo 不附，需向主辦單位取得 |

## 方法

### HSL3 逐手 Transformer 棋手編碼器

- 每一手一個 token：落點、手數、3×3 與半徑 2 棋形碼、戰術碼（氣、提子、叫吃、接上）、與前兩手的位移、顏色、讓子，以及 10 個 KataGo HumanSL profile 的每手 30 維（`log p`、`log(p/max)`、勝率）；LZ 家族另加每盤 805 維 LZ35 向量（零初始化的兩層 MLP）。
- pre-norm Transformer [Vaswani2017; Xiong2020]（6 層、寬 256），遮罩平均 → L2 正規化棋局向量；cosine-softmax 棋手分類 [Wang2017NormFace] ＋ 0.2 × 段位交叉熵。
- 最佳化：Muon [Jordan2024]（自行實作）負責 Transformer 區塊的二維矩陣，AdamW [Loshchilov2019] 負責其餘參數，OneCycle [Smith2019]。

### 競賽一（棋手辨識）

```
v13 chain (Stage 1 retrieval + Stage 2 rerank) ------------> S_pre_stage3 --+
                                                                            |
66 HSL3 models -> per-pool cosine candidate head -> H = twofam(Muon, LZ35) -+-> S' = S_pre_stage3 + w_abs*zrow(H)
                                                                                 |
soft exclusivity (tau by question size, eps 0.05) <------------------------------+
   -> top 5 for pub2 / priv2 (+ pool-1 rows of the v12 answers) -> 1,600 rows
```

1. **HSL3 模型**：66 個（Muon 27 驗證 ＋ 25 全體棋手；LZ35 12 ＋ 2）。驗證模型完全不看 800 位驗證棋手；全體棋手模型只用在測試池，加入前要通過一致度門檻。
2. **每池候選人分類頭**：每個模型在每個候選池上擬合一個 cosine 分類器（以候選人向量初始化 [Qi2018]，Adam [Kingma2015] 150 步），輸出 400 × 600 的分數表。
3. **twofam**：Muon、LZ35 兩家族各自等權平均，各佔一半。
4. **晚期融合**：只在 s31 上鎖定 `w_abs 1.3394`、`temp_scale 0.85`，s32 只看一次。
5. **軟性互斥（softex）**：平均場迭代 [Pearl1988]，一位候選人被別題拿走的機率越高，這題選他就打折；取代 v13 的 QA-ebBP。嚴格一對一（Sinkhorn＋Hungarian [Cuturi2013; Kuhn1955]）試過但較差。
6. pool 1（`pub`、`priv`）沿用 v12 版的答案；只改 pool 2。

詳見 [docs/task1_method.md](docs/task1_method.md)。

### 資料處理重點

- **本人方標記**：讓子 ≥2 的棋譜黑白標記相反，被標記棋手在著手序列中的顏色 `scol = color XOR (hd ≥ 2)`；「本人方」= 該顏色的手。HSL3 只用本人方，訓練時排除讓子 ≥2 的棋局。LZ35 特徵在讓子 ≥2 的棋局要兩方對調（對調前 41% 相符、對調後 100%）。
- **向外部模型查詢每手機率**：KataGo HumanSL `b18c384nbt-humanv0` [KataGo2024]，10 個 `humanSLProfile`（`preaz_10k` … `preaz_9d`），每手 1 visit、`includePolicy`。每個 profile 實際計算 3 個數：實際落子的 `log p`（截 [−14, 0]）、`log(p / 最大 policy 機率)`（截 [−14, 2]）、一次評估的勝率。HSL3 沒有使用落子名次或熵。多棋力 profile 的標註作法依 [Kuboki2025]。
- **驗證切分**：800 位驗證棋手（種子 20261116）；s31 調參／鎖定、s32 只看一次。
- 只做格式轉換，沒有刪改任何棋譜；沒有做旋轉／鏡像增強。

詳見 [docs/data_processing.md](docs/data_processing.md)。

## 實驗結果

完整表格（含沒有上傳的版本與單項實驗）見 [docs/experiments.md](docs/experiments.md)。下表只列上傳過的版本；驗證是自己的切分（融合後 sing83 s31／s32），公榜是上傳當時的分數；私榜只計算最後一次上傳（最終版 0.9009915，第 9 名／136）。選版依驗證，公榜雜訊約 ±0.002–0.008；唯一例外是 lz12sx 與 lzqsx 在驗證上分不出時，另參考了測試候選人參考棋譜的 7／3 拆分檢查（只用測試檔附帶的候選人標籤，不用題目答案；見 [docs/experiments.md](docs/experiments.md)）。

| 版本 | 改動 | 驗證 | 公榜 | 保留／放棄 |
|---|---|---|---|---|
| v13_stylov3 | 多支柱檢索＋平滑重排＋QA-ebBP | s32 0.8012 | 0.8794691 | 當固定輸入 |
| m0 | ＋ HSL3 小模型晚期融合 | s32 0.8165 | 0.8858 | 保留 |
| m01sep | ＋ HSL3 大模型 | s32 0.8213 | 0.8901 | 保留 |
| m0ens | m0 ＋ 7 個模型 z 平均 | s32 0.8234 | 0.8939121 | 保留 |
| hd19 | 每池候選人分類頭（19 個 AdamW 模型） | 0.8394／0.8414 | 0.8993833 | 保留 |
| hd19sx | ＋ 軟性互斥 | 0.8405／0.8462 | 0.8994073 | 保留 |
| mx8sx | Muon 家族 8＋4 | 0.8426／0.8500 | 0.9070221 | 保留 |
| mx24sx | Muon 家族 24＋22 | 0.8435／0.8530 | 0.9072474 | 模型數已飽和 |
| **lz12sx（最終）** | Muon（27＋25）與 LZ35（12＋2）各半 | 0.8462／0.8550 | 0.9049776 | 最終版 |
| lzqsx | Muon 29＋27 ＋ LZ35 佔 1/4 | 0.8459／0.8556 | 0.9072807 | 與 lz12sx 驗證分不出（+0.0002，sd 0.0011）；未選 |

## 外部資源

### 外部模型與資料（細節與授權見 [docs/models.md](docs/models.md)）

| 資源 | 用途 | 是否修改 | 授權 |
|---|---|---|---|
| 官方訓練集 v1.1 與測試檔 [AICUP2026Data] | 全部 | 只做格式轉換，未刪改棋譜 | 只限本競賽使用；repo 不附 |
| KataGo v1.18.2 引擎 [Wu2019; KataGo2026] | 以 analysis engine 查詢 HumanSL 每手特徵 | 未修改 | KataGo repo LICENSE（MIT 式） |
| KataGo HumanSL `b18c384nbt-humanv0.bin.gz`（v1.15.0）[KataGo2024] | S4 每手 HumanSL 特徵；`TEAM_FEATURES=generate` 時 S3 重新產生訓練 shard | 未修改 | [KataGo 神經網路授權](https://katagotraining.org/network_license/)（明列涵蓋 KataGo Human SL Network） |
| KataGo HumanSL `b18c384nbt-humanv0.ckpt`（v1.15.0，PyTorch 版） | 只用在 v13 的 G2-A 上游階段（trunk 特徵；本 repo 沒有重跑） | 未修改 | 同上 |
| Leela Zero 網路 35 個（LZ35）[LeelaZero] | 只用算好的每盤統計；`TEAM_FEATURES=generate` 時才下載標注 | 未修改 | **授權未核驗**；來源 URL 與 sha256 見 [external/strength_predict/assets/teachers.json](external/strength_predict/assets/teachers.json) |
| Leela Zero 程式（`src/Network.cpp`） | `external/strength_predict/strength_predict/lz_policy.py` 以 PyTorch 重寫其前向計算與權重格式 | 衍生程式 | GPL-3.0-or-later（見 [third_party/README.md](external/strength_predict/third_party/README.md)） |
| Muon [Jordan2024] | HSL3 最佳化 | 依方法自行重寫 | 方法引用 |
| PyTorch、NumPy、SciPy、pandas、Numba [Paszke2019; Harris2020; Virtanen2020; McKinney2010; Lam2015] | 訓練與資料處理 | 未修改 | 各自的開源授權 |
| Google Colab [GoogleColab]、Hugging Face Hub [HFHub] | 算力；權重下載 | — | — |

- 第三方權重一律不轉存，只記錄官方下載網址與 sha256（`configs/weights_source.json`、`teachers.json`）。
- 本 repo 根目錄沒有 LICENSE：授權方式需由權利人決定，尚未選定。

### 自行訓練的模型

| 家族 | 練完 | 進最終版 | 權重 |
|---|---|---|---|
| HSL3 AdamW | 47（驗證 32、全體棋手 15） | 0（3 個另用於競賽二的分身搜尋） | 部分保留；分身用的 3 個在 Hugging Face（競賽二 repo 的 `task2_models` 集合） |
| HSL3 Muon | 52（27＋25） | 52 | 50 個在 Hugging Face；`mu1_s12`、`mu2_s12` 沒有保留 |
| HSL3 Muon＋LZ35 | 驗證 16、全體棋手至少 22（確切總數待查） | 14（12＋2） | 14 個都在 Hugging Face |

訓練機器：RTX 5060 Laptop 8 GB、Colab L4、租用 2× RTX 4090。

## 創新性

摘要如下，證據與「修改了外部資源的哪一部分」見 [docs/innovation.md](docs/innovation.md)。

1. **每池候選人分類頭**。在每個測試候選池上擬合 cosine 分類器，取代直接比平均向量（s31 0.7788 → 0.8158；融合後公榜 0.8939 → 0.8994）。
2. **軟性互斥分配**。允許約 11% 的共用答案、依題目盤數校準溫度的平均場迭代，取代 QA-ebBP（s32 +0.0048）。
3. **兩家族平均**。依最佳化器／輸入分家族各自平均再各半，而非所有模型一票；測試池有答案檢查 +0.0063（sd 0.0019）。
4. **Muon 用於棋手辨識 Transformer**（自行實作與參數分工）：分類頭 s31 0.7495 → 0.7825；公榜 0.8994 → 0.9070（mx8sx）。
5. **LZ35 每盤向量零初始化注入每手 Transformer**：單模型沒有增益，當獨立家族才有。

## 生成式 AI 使用聲明

- 本隊在比賽期間與賽後整理時使用了 Claude Code [Anthropic2025] 等 AI 程式代理（AI coding agents）協助：
  - 競賽程式：撰寫與修改資料處理、模型訓練、融合與組檔的程式；
  - 實驗：排程、監看與執行實驗，整理實驗紀錄與數字；
  - 文件與報告：整理本程式庫與文件（README、`docs/`），以及協助撰寫競賽報告。
- 實驗設計、數字與取捨都有紀錄可查（[docs/experiments.md](docs/experiments.md)）；與 [docs/innovation.md §5](docs/innovation.md#5-生成式-ai-的使用) 一致。具體分工與人工審核方式：待查（由報告補充）。
- 最終上傳檔由本 repo 的程式產生，可依 [重現（下載權重）](#重現下載權重) 逐位元組驗證。

## 參考文獻

內文以方括號鍵引用（例如 [Jordan2024] = Jordan et al., 2024）；各鍵與核對狀態見 [docs/references.md](docs/references.md)。APA 7：

AILAB-NDHU. (2026). *2026 AI CUP 圍棋競賽訓練資料集* (Version 1.1) [Data set]. GitHub. https://github.com/AILAB-NDHU/aicup2026-go-dataset

Anthropic. (2025). *Claude Code* [Computer software]. https://code.claude.com/docs

Cuturi, M. (2013). Sinkhorn distances: Lightspeed computation of optimal transport. In *Advances in Neural Information Processing Systems 26* (pp. 2292–2300).

Google. (n.d.). *Google Colaboratory* [Computing platform]. https://colab.research.google.com/

Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., Wieser, E., Taylor, J., Berg, S., Smith, N. J., Kern, R., Picus, M., Hoyer, S., van Kerkwijk, M. H., Brett, M., Haldane, A., del Río, J. F., Wiebe, M., Peterson, P., … Oliphant, T. E. (2020). Array programming with NumPy. *Nature, 585*(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2

Hugging Face. (n.d.). *Hugging Face Hub* [Computing platform]. https://huggingface.co/

Ioffe, S. (2006). Probabilistic linear discriminant analysis. In A. Leonardis, H. Bischof, & A. Pinz (Eds.), *Computer Vision – ECCV 2006* (Lecture Notes in Computer Science, Vol. 3954, pp. 531–542). Springer. https://doi.org/10.1007/11744085_41

Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., & Bernstein, J. (2024, December 8). *Muon: An optimizer for hidden layers in neural networks*. https://kellerjordan.github.io/posts/muon/

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In *3rd International Conference on Learning Representations (ICLR 2015)*. https://arxiv.org/abs/1412.6980

Kuboki, K., Ogawa, T., Hsueh, C.-H., Yen, S.-J., & Ikeda, K. (2025). *Policies of multiple skill levels for better strength estimation in games* (arXiv:2505.00279). arXiv. https://doi.org/10.48550/arXiv.2505.00279

Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly, 2*(1–2), 83–97. https://doi.org/10.1002/nav.3800020109

Lam, S. K., Pitrou, A., & Seibert, S. (2015). Numba: A LLVM-based Python JIT compiler. In *Proceedings of the Second Workshop on the LLVM Compiler Infrastructure in HPC* (Article 7). https://doi.org/10.1145/2833157.2833162

Lee, J., Lee, Y., Kim, J., Kosiorek, A., Choi, S., & Teh, Y. W. (2019). Set Transformer: A framework for attention-based permutation-invariant neural networks. In *Proceedings of the 36th International Conference on Machine Learning* (PMLR 97, pp. 3744–3753). https://proceedings.mlr.press/v97/lee19d.html

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. In *International Conference on Learning Representations (ICLR 2019)*. https://arxiv.org/abs/1711.05101

McKinney, W. (2010). Data structures for statistical computing in Python. In S. van der Walt & J. Millman (Eds.), *Proceedings of the 9th Python in Science Conference* (pp. 56–61). https://doi.org/10.25080/Majora-92bf1922-00a

Pascutto, G., & Leela Zero contributors. (2017). *Leela Zero* [Computer software]. GitHub. https://github.com/leela-zero/leela-zero

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., … Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. In *Advances in Neural Information Processing Systems 32* (pp. 8024–8035).

Pearl, J. (1988). *Probabilistic reasoning in intelligent systems: Networks of plausible inference*. Morgan Kaufmann. https://doi.org/10.1016/C2009-0-27609-4

Qi, H., Brown, M., & Lowe, D. G. (2018). Low-shot learning with imprinted weights. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 5822–5830).

Smith, L. N., & Topin, N. (2019). Super-convergence: Very fast training of neural networks using large learning rates. In *Proceedings of SPIE 11006, Artificial Intelligence and Machine Learning for Multi-Domain Operations Applications* (Article 1100612). https://doi.org/10.1117/12.2520589

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. In *Advances in Neural Information Processing Systems 30* (pp. 5998–6008).

Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., Reddy, T., Cournapeau, D., Burovski, E., Peterson, P., Weckesser, W., Bright, J., van der Walt, S. J., Brett, M., Wilson, J., Millman, K. J., Mayorov, N., Nelson, A. R. J., Jones, E., Kern, R., Larson, E., … SciPy 1.0 Contributors. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods, 17*(3), 261–272. https://doi.org/10.1038/s41592-019-0686-2

Wang, F., Xiang, X., Cheng, J., & Yuille, A. L. (2017). NormFace: L2 hypersphere embedding for face verification. In *Proceedings of the 25th ACM International Conference on Multimedia* (pp. 1041–1049). https://doi.org/10.1145/3123266.3123359

Wang, H., Wang, Y., Zhou, Z., Ji, X., Gong, D., Zhou, J., Li, Z., & Liu, W. (2018). CosFace: Large margin cosine loss for deep face recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 5265–5274). https://doi.org/10.1109/CVPR.2018.00552

Wu, D. J. (2019). *Accelerating self-play learning in Go* (arXiv:1902.10565). arXiv. https://doi.org/10.48550/arXiv.1902.10565

Wu, D. J. (2024). *KataGo v1.15.0: New human-like play and analysis* [Computer software]. GitHub. https://github.com/lightvector/KataGo/releases/tag/v1.15.0

Wu, D. J. (2026). *KataGo v1.18.2* [Computer software]. GitHub. https://github.com/lightvector/KataGo/releases/tag/v1.18.2

Xiong, R., Yang, Y., He, D., Zheng, K., Zheng, S., Xing, C., Zhang, H., Lan, Y., Wang, L., & Liu, T.-Y. (2020). On layer normalization in the Transformer architecture. In *Proceedings of the 37th International Conference on Machine Learning* (PMLR 119, pp. 10524–10533). https://proceedings.mlr.press/v119/xiong20b.html
