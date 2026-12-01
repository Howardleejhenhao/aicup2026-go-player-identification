# 資料處理

> 回到 [README](../README.md)。路徑都相對於 `AICUP_GO_ROOT`（見 `configs/paths.json`）；程式在 `aicup_go/prepare/`、`external/`。

## 1. 官方資料

- 訓練集 v1.1 [AICUP2026Data]：`train_{D,C,B,A,1D,…,6D}.csv` 共 10 檔，每檔 10 萬盤，合計 1,000,000 盤；欄位 `player_id, game_id, rank, color, sgf_content`；8,007 個有段位的棋手 ID，每盤只標記其中一方（`color` = 被標記棋手執的顏色）。
- SGF 內只有棋盤大小、讓子數 `HD` 與著手，沒有其他資訊。
- 測試：棋手辨識 `pub`、`priv` 各 45,000 盤（候選人每人 100 盤），`pub2`、`priv2` 各 7,100 盤（400 題、600 位候選人、每人 10 盤）；所有測試棋局的讓子都是 0 或 1。

![圖 1-1　官方資料的組成](figs/dp_1_1_official_data.png)


## 2. SGF 解析（`aicup_go/sgf.py`、`prepare/train_arrays.py`、`prepare/test_bundle.py`）

- 以正規表示式 `;\s*([BW])\[([a-z]{0,2})\]` 取出著手；座標 `point = y·19 + x`，空座標或 `tt` 視為 pass（361）；每手存成 `color·512 + point`（uint16）。
- 所有棋局串接成 `data/proc/moves.npy`（443,788,144 B）、`offs.npy`（每盤起點，8,000,136 B）、`meta.npz`（player 索引、rank 0–9、color、hd、ID 字串、game_id；43,513,924 B）。
- 測試檔合併成一個 `data/proc/test.pkl`（52,934,183 B；`test_bundle.py` 同時讀入兩個競賽的測試檔，格式與比賽時相同）：所有測試棋局共用同一種陣列格式，另記每題的棋局索引與每個候選池的候選人清單。測試棋局之間沒有完全相同的著手序列。

![圖 2-1　SGF 解析與儲存格式](figs/dp_2_1_sgf_parsing.png)

- 前處理只做格式轉換，**沒有刪改任何棋譜**；也沒有做旋轉／鏡像增強（棋局沒有被旋轉過：讓子 0 的棋局有 86% 的第一手落在同一個象限）。

![圖 2-2　第一手位置的分布：棋譜沒有被旋轉](figs/dp_2_2_first_move_quadrant.png)


## 3. 讓子棋的顏色與「本人方」標記

- 主辦單位說明：讓子 ≥2 的棋譜（1）沒有記錄讓子石；（2）著手的黑白標記和實際相反，第一手標成 B 的其實是白棋；（3）勝負欄位不用對調。
- 換算：被標記棋手在 SGF 著手序列中的顏色 `scol = color XOR (hd ≥ 2)`（`aicup_go/games.py` 的 `sgf_color`）。以兩種方法驗證：補上讓子石後能否合法重播；同一棋手的棋風比對（讓子 ≥2 的棋局只有顏色對調後才對得上同一人）。

![圖 3-1　讓子 ≥2 的棋譜：SGF 的黑白標記和實際相反](figs/dp_3_1_handicap_colour.png)

- **本人方** = 著手顏色等於 `scol` 的手；**對手方** = 另一方。HSL3 只用本人方。
  - 每盤都檢查「快取第一列的著手顏色 = 預期的一方」（`side_ok`）。

![圖 3-2　本人方與對手方](figs/dp_3_2_own_vs_opponent.png)

- 讓子 ≥2 共 36,421 盤（3.6%）；讓子 0／1／2／…／9 = 792,610／170,969／15,371／9,887／3,393／3,220／1,221／748／441／2,140。各處的處理：

| 地方 | 處理 |
|---|---|
| HSL3 訓練 | 排除讓子 ≥2 且要求 `side_ok`（963,579 盤），再去掉少於 3 盤的類別：963,529 盤；驗證模型另外排除 800 位驗證棋手 |
| 驗證池 | 41,347 盤中 1,435 盤（3.47%）是讓子 ≥2，它們的 HumanSL 特徵其實屬於對手（shard 依 SGF 標記取方）；所有方法同樣受影響，不影響比較 |
| LZ35 特徵 | 資料集的「本人方」是 SGF 標記方；讓子 ≥2 的棋局要把兩方對調。以每方手數逐盤核對：不對調只有 41% 相符，對調後 100% |

![圖 3-3　讓子數分布與讓子 ≥2 棋局的處理](figs/dp_3_3_handicap_handling.png)


## 4. 驗證資料

### 4.1 驗證棋手（`aicup_go/prepare/val_split.py`，種子 20261116）

- 每個段位抽 40 位重度（≥125 盤）＋ 40 位輕度（15–124 盤）棋手，共 800 位；並依官方題型做模擬測試集（id1、id2、rank 題），寫入 `data/proc/val.pkl`（7,843,721 B）。
- 這 800 位驗證棋手用來建 s31／s32 驗證池；HSL3 的驗證模型完全不用他們的棋局訓練。

![圖 4-1　驗證棋手](figs/dp_4_1_validation_players.png)


### 4.2 驗證池（s31／s32）

- `runs/HSL3/val_pools_s31_s32.pkl`（1,275,652 B）：在 800 位驗證棋手於 HumanSL `shard0` 中的 41,347 盤上（建池只用其中至少 15 盤的 527 位棋手、39,033 盤；s31／s32 實際用到 22,975／22,659 盤），以種子 31、32 各建 8 個池；每池最多 400 位候選人（每人 10 盤）、500 題（1／2／3／5 盤），題目和候選資料不重疊；每個種子 4,000 題。結構模仿 `pub2`／`priv2`（每人 10 盤、題目 1／2／3／5 盤、候選人不在訓練集）。
- 量尺（`train/team_v13/.../val_clean600/benchmark.py`）：從 s31／s32 各抽 32 個子池（280 題 × 400 位候選人）：`sing83`（83.21% 的答案只出現一次，對應 pub2）、`sing78`（77.86%，對應 priv2）、`sing100`（全部不重複，壓力測試）；`clean_max`（約 445 題，38.5% 不重複）。以 sing83 為主。
- 使用規則：s31 用來調參數與鎖定融合；s32 凍結，每個方法只看一次。

![圖 4-2　s31／s32 驗證池與量尺](figs/dp_4_2_validation_pools.png)


## 5. 每手的 HumanSL 特徵（向外部模型查詢）

- 模型：KataGo [Wu2019; KataGo2024; KataGo2026] analysis engine ＋ HumanSL 模型 `b18c384nbt-humanv0.bin.gz`；10 個 `humanSLProfile`：`preaz_10k`、`8k`、`6k`、`4k`、`2k`、`1d`、`3d`、`5d`、`7d`、`9d`。
- 查詢（`external/humansl/annotate.py`）：每個 (棋局, profile) 一個查詢，`maxVisits 1`、`includePolicy true`、規則 japanese、貼目 6.5；`analyzeTurns` = 被標記棋手下的所有手。自行標註測試棋局時（預設 `--side scol`）跳過讓子 ≥2 的棋局；訓練 shard（`--side label`）則保留，見下方「覆蓋」。
- 座標慣例：訓練 shard 是在上下鏡像的棋盤上產生（SGF 第 a 列 = GTP 第 1 列），policy 索引為 `(18 − y)·19 + x`；測試池標註沿用同一慣例，確保特徵一致。
- **每手實際計算的 3 個數**（`external/humansl/build_cache.py`），每個 profile 一組：
  - `actual`：實際落子在該 profile 下的 policy 機率 p → `log p`，截在 [−14, 0]；
  - `maximum`：該 profile 合法點中最大的 policy 機率 → `log(p / max)`，截在 [−14, 2]（= 0 表示實際落子就是該 profile 的第一選擇）；
  - `value`：該 profile 一次評估（1 visit）的落子方勝率；
  - 合計 10 × 3 = 30 維，float16；依 (棋局, 手數) 排序、去重，存成 `runs/HSL3/cache/PREFIX_{g,off,t,x}.npy`。
- HSL3 模型**沒有**使用「實際落子的名次」或 policy 熵這類逐手特徵。
- 覆蓋：
  - 訓練棋局：本隊私有資料集的 `humansl10_target/shard0..3`（`external/humansl/download_team_shards.py` 下載、`build_cache.py` 建快取；每個 shard 的 `_x` 1.68–1.82 GB）。
    - 這些 shard 的排法（各 shard 的 `config.json`，並和快取核對過）：選取 = strength_predict 前處理順序的全部 1,010,000 盤（訓練棋局 0–999,999 與我們的 `data/proc` 順序相同，接著 10,000 盤棋力測試棋局），每 32 盤一個 chunk，chunk 編號 mod 4 = shard 編號；標註「SGF 標記的那一方」的所有手，讓子 ≥2 的棋局也標（不擺讓子石；HSL3 訓練本來就排除它們）；`shard0` 另外重複收了 20,096 盤。
    - 寫出這些 shard 的原程式不在我們的備份裡。`external/humansl/regenerate_team_shards.sh` 用同一組設定（`annotate.py --side label`）從官方資料重新產生，輸出和本隊資料集同樣的檔案排法；在 20 盤訓練棋局（含 4 盤讓子 ≥2）上和存檔快取比對：每盤標註的手完全相同，30 維特徵最大絕對差 0.039（`log` 值）／0.0024（勝率），屬於 FP16 誤差。指令與時間見 [external/README.md](../external/README.md#從官方資料重新產生本隊資料集的特徵不下載)。
  - pool-2 的 14,200 盤測試棋局：以同一模型自行標註（71 個 shard，`runs/HSL3/cache/test_id2_*`，`_x` 93,240,308 B；`external/humansl/pool2_games.py` → `annotate_shards.py` → `to_shards.py` → `build_cache.py`）。
  - 一致性：資料集另一版標註 `humansl10_player_id_v2` 與自行標註的測試特徵逐手相關 1.000。

![圖 A　HumanSL 每手 30 維特徵](figs/A_humansl_30.png)

![圖 5-1　HumanSL 特徵的取得方式](figs/dp_5_1_humansl_query.png)


## 6. 局部棋形與戰術碼（`aicup_go/shapes.py`、`prepare/shape_codes.py`，numba 重播）

對每盤每一手（兩方都算），在落子**之前**的盤面上，以落子方為準（0 空、1 己、2 敵、3 盤外）：

| 欄位 | 內容 |
|---|---|
| `pat3` | 3×3 八鄰點的編碼，8 種對稱合併後的密集編號 |
| `pat12` | 半徑 2 的 12 點菱形，乘法雜湊到 8,192 桶 |
| `pat24` | 5×5（24 點）雜湊到 16,384 桶（只有第 2 級棋形用，最終版沒用） |
| `tact` | 落子後：該塊氣數 min(氣, 4) − 1（2 位元）、提子數 min(提, 3)（2 位元）、是否叫吃對方、是否接上既有的塊 |

![圖 B　3×3 棋形（pat3）：8 種對稱合併成同一個編號](figs/B_pat3_symmetry.png)

![圖 C　半徑 2 的菱形棋形（pat12）](figs/C_pat12_diamond.png)

![圖 D　落子後的戰術碼（tact）：四個例子](figs/D_tact_examples.png)

![圖 F　5×5 棋形（pat24）：試過、未採用](figs/F_pat24_not_used.png)

- 輸出 `runs/HSL3/extra_train.npz`（1,553,259,292 B）、`extra_test.npz`（176,971,491 B）。
- 每個 token 再加上：和對手上一手、自己上一手的位移 (dy, dx)（37×37 類＋「無」）、對手上一手的 `tact`（`train/hsl3_identifier/data.py` 的 `row_feats`）。

![圖 E　與對手上一手（d1）、自己上一手（d2）的相對位移](figs/E_displacement.png)

![圖 G　HSL3 模型中「一手棋」的輸入組成](figs/G_move_token.png)

## 7. LZ35 每盤特徵（`external/leelazero/build_lz_features.py`）

- 來源：本隊私有資料集 `features/v2_f35.parquet`、`v2_f35_opponent.parquet`（35 個 Leela Zero [LeelaZero] teacher 網路 × 23 個統計 = 805 維，每盤每方一列，101 萬列 = 100 萬訓練＋1 萬棋力測試），以及 v13 套件中的 `test_base35_joint1610.npz`（pool-2 的 14,200 盤，兩方各 805 維）。重現與重新訓練預設只用算好的統計，不執行這些網路。
- 產生方式（[external/strength_predict/](../external/strength_predict/README.md)，本隊程式庫的 `strength_predict` 套件）：`prep`（官方 CSV → 1,010,000 盤的著手與 `games_meta.parquet`）→ `annotate --set base35`（對目標方每一手，在落子前的局面算 35 個網路的實際落子機率、最大機率、勝率；FP32）→ `aggregate --teachers-set f35`（每盤 23 個統計；公式見 [features.md](../external/strength_predict/docs/features.md)）。`v2_f35_opponent` 是同一種標注用在另一個顏色上（原檔 1,010,000 盤的 `nply` 100% 等於另一個顏色的手數；寫出它的腳本不在備份裡，`opponent_cache.py` 依此重建）。`test_base35_joint1610.npz` 由 v13 的 G4 階段產生（[train/team_v13/UPSTREAM.md](../train/team_v13/UPSTREAM.md)）。
- `external/strength_predict/regenerate.sh` 可從官方資料重新產生 `ext/lz/` 的三個 parquet（要下載 35 個網路、要 GPU）；`prep` 在 390 盤真實資料上和本隊資料集逐位元組相同，標注與聚合沒有在真實權重上驗證（備份裡沒有權重）。
- 處理：讓子 ≥2 兩方對調（§3）；以訓練棋局每 4 盤取 1 盤、兩方合併後的平均與標準差做 z 標準化，NaN（約 1%）補 0，截在 ±6，存 float16：`lz_own.npy`、`lz_opp.npy`（[1e6, 805]，各 1,610,000,128 B）、`lzt_own.npy`、`lzt_opp.npy`（[114,200, 805]）、`lz_stats.npz`。pool-1 的 90,000 盤沒有特徵，全為 0（pool 1 不用 LZ35）。
- 對齊與分布檢查：棋局編號、讓子數、手數、段位逐盤相同；棋力測試 1 萬盤依題號與題內順序對應，手數 100% 相同；pool-2 的 14,200 盤棋局編號一致、本人方手數 100% 相同。棋力測試棋局對訓練棋局的標準化平均差 |SMD| 中位數 0.03–0.04、p90 0.07–0.08。只用這 805 維做線性迴歸預測段位，相關 0.32。
- 用法：讀誰的棋就給誰的特徵；HSL3 只讀本人方（訓練 `lz_own`、測試 `lzt_own`；`train.hsl3_identifier.embed` 依 `--side` 選檔）。

![圖 7-1　LZ35 每盤特徵的對齊與標準化](figs/dp_7_1_lz35_alignment.png)


## 8. 主要快取

| 檔案 | 大小 | 用途 |
|---|---|---|
| `data/proc/{moves,offs,meta}`、`test.pkl`、`val.pkl` | 0.44 GB／8 MB／44 MB／53 MB／7.8 MB | 前處理結果 |
| `runs/HSL3/cache/shard{0..3}_{g,off,t,x}.npy` | `_x` 各 1.68–1.82 GB | 訓練棋局 HumanSL |
| `runs/HSL3/cache/test_id2_*` | `_x` 93 MB | pool-2 測試 HumanSL |
| `runs/HSL3/cache/nh_{own,opp}_*` | 各約 222 MB | 不含 HumanSL 的單方著手列（`retrain.sh` S6） |
| `runs/HSL3/extra_{train,test}.npz` | 1.55 GB／177 MB | 棋形與戰術碼 |
| `runs/HSL3/cache/lz_*.npy`、`lzt_*.npy` | 各 1.61 GB／184 MB | LZ35 |

![圖 8-1　主要快取的來源與產生程式](figs/dp_8_1_caches.png)


## 9. 資料的刪減、更正、增補

- 刪減：HSL3 訓練排除讓子 ≥2 與方向不符的棋局、少於 3 盤的類別。
- 更正：讓子 ≥2 棋局的顏色換算（`sgf_color`）；LZ35 特徵兩方對調。
- 增補：KataGo HumanSL 每手特徵（pool-2 測試棋局自行標註）；LZ35 每盤特徵；訓練時每盤隨機遮掉 10% 的手。
- 沒做：棋盤對稱增強、補讓子石重播（缺讓子石只影響 3.6% 的訓練棋局）。

![圖 9-1　資料的刪減、更正、增補](figs/dp_9_1_data_changes.png)

