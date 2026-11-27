# 資料處理

> 回到 [README](../README.md)。路徑都相對於 `AICUP_GO_ROOT`（見 `configs/paths.json`）；程式在 `aicup_go/prepare/`、`external/`。

## 1. 官方資料

- 訓練集 v1.1 [AICUP2026Data]：`train_{D,C,B,A,1D,…,6D}.csv` 共 10 檔，每檔 10 萬盤，合計 1,000,000 盤；欄位 `player_id, rank, color, sgf_content, game_id`；8,007 個有段位的棋手 ID，每盤只標記其中一方（`color` = 被標記棋手執的顏色）。
- SGF 內只有棋盤大小、讓子數 `HD` 與著手，沒有其他資訊。
- 測試：棋手辨識 `pub`、`priv` 各 45,000 盤（候選人每人 100 盤），`pub2`、`priv2` 各 7,100 盤（400 題、600 位候選人、每人 10 盤）；所有測試棋局的讓子都是 0 或 1。

## 2. SGF 解析（`aicup_go/sgf.py`、`prepare/train_arrays.py`、`prepare/test_bundle.py`）

- 以正規表示式 `;\s*([BW])\[([a-z]{0,2})\]` 取出著手；座標 `point = y·19 + x`，空座標或 `tt` 視為 pass（361）；每手存成 `color·512 + point`（uint16）。
- 所有棋局串接成 `data/proc/moves.npy`（443,788,144 B）、`offs.npy`（每盤起點，8,000,136 B）、`meta.npz`（player 索引、rank 0–9、color、hd、ID 字串、game_id；43,513,924 B）。
- 測試檔合併成一個 `data/proc/test.pkl`（52,934,183 B；`test_bundle.py` 同時讀入兩個競賽的測試檔，格式與比賽時相同）：所有測試棋局共用同一種陣列格式，另記每題的棋局索引與每個候選池的候選人清單。測試棋局之間沒有完全相同的著手序列。
- 前處理只做格式轉換，**沒有刪改任何棋譜**；也沒有做旋轉／鏡像增強（棋局沒有被旋轉過：86% 的第一手落在同一個象限）。

## 3. 讓子棋的顏色與「本人方」標記

- 主辦單位說明：讓子 ≥2 的棋譜（1）沒有記錄讓子石；（2）著手的黑白標記和實際相反，第一手標成 B 的其實是白棋；（3）勝負欄位不用對調。
- 換算：被標記棋手在 SGF 著手序列中的顏色 `scol = color XOR (hd ≥ 2)`（`aicup_go/games.py` 的 `sgf_color`）。以兩種方法驗證：補上讓子石後能否合法重播；同一棋手的棋風比對（讓子 ≥2 的棋局只有顏色對調後才對得上同一人）。
- **本人方** = 著手顏色等於 `scol` 的手；**對手方** = 另一方。HSL3 只用本人方。
  - 每盤都檢查「快取第一列的著手顏色 = 預期的一方」（`side_ok`）。
- 讓子 ≥2 共 36,421 盤（3.6%）；讓子 0／1／2／…／9 = 792,610／170,969／15,371／9,887／3,393／3,220／1,221／748／441／2,140。各處的處理：

| 地方 | 處理 |
|---|---|
| HSL3 訓練 | 排除讓子 ≥2，且要求 `side_ok`：963,529 盤 |
| 驗證池 | 41,347 盤中 1,435 盤（3.47%）是讓子 ≥2，它們的 HumanSL 特徵其實屬於對手（shard 依 SGF 標記取方）；所有方法同樣受影響，不影響比較 |
| LZ35 特徵 | 資料集的「本人方」是 SGF 標記方；讓子 ≥2 的棋局要把兩方對調。以每方手數逐盤核對：不對調只有 41% 相符，對調後 100% |

## 4. 驗證資料

### 4.1 驗證棋手（`aicup_go/prepare/val_split.py`，種子 20261116）

- 每個段位抽 40 位重度（≥125 盤）＋ 40 位輕度（15–124 盤）棋手，共 800 位；並依官方題型做模擬測試集（id1、id2、rank 題），寫入 `data/proc/val.pkl`（7,843,721 B）。
- 這 800 位驗證棋手用來建 s31／s32 驗證池；HSL3 的驗證模型完全不用他們的棋局訓練。

### 4.2 驗證池（s31／s32）

- `runs/HSL3/val_pools_s31_s32.pkl`（1,275,652 B）：在驗證棋手的 41,347 盤上，以種子 31、32 各建 8 個池；每池最多 400 位候選人（每人 10 盤）、500 題（1／2／3／5 盤），題目和候選資料不重疊；每個種子 4,000 題。結構模仿 `pub2`／`priv2`（每人 10 盤、題目 1／2／3／5 盤、候選人不在訓練集）。
- 量尺（`train/team_v13/.../val_clean600/benchmark.py`）：從 s31／s32 各抽 32 個子池（280 題 × 400 位候選人）：`sing83`（83.21% 的答案只出現一次，對應 pub2）、`sing78`（77.86%，對應 priv2）、`sing100`（全部不重複，壓力測試）；`clean_max`（約 445 題，38.5% 不重複）。以 sing83 為主。
- 使用規則：s31 用來調參數與鎖定融合；s32 凍結，每個方法只看一次。

## 5. 每手的 HumanSL 特徵（向外部模型查詢）

- 模型：KataGo [Wu2019; KataGo2024; KataGo2026] analysis engine ＋ HumanSL 模型 `b18c384nbt-humanv0.bin.gz`；10 個 `humanSLProfile`：`preaz_10k`、`8k`、`6k`、`4k`、`2k`、`1d`、`3d`、`5d`、`7d`、`9d`。
- 查詢（`external/humansl/annotate.py`）：每個 (棋局, profile) 一個查詢，`maxVisits 1`、`includePolicy true`、規則 japanese、貼目 6.5；`analyzeTurns` = 被標記棋手下的所有手。讓子 ≥2 的棋局跳過。
- 座標慣例：訓練 shard 是在上下鏡像的棋盤上產生（SGF 第 a 列 = GTP 第 1 列），policy 索引為 `(18 − y)·19 + x`；測試池標註沿用同一慣例，確保特徵一致。
- **每手實際計算的 3 個數**（`external/humansl/build_cache.py`），每個 profile 一組：
  - `actual`：實際落子在該 profile 下的 policy 機率 p → `log p`，截在 [−14, 0]；
  - `maximum`：該 profile 合法點中最大的 policy 機率 → `log(p / max)`，截在 [−14, 2]（= 0 表示實際落子就是該 profile 的第一選擇）；
  - `value`：該 profile 一次評估（1 visit）的落子方勝率；
  - 合計 10 × 3 = 30 維，float16；依 (棋局, 手數) 排序、去重，存成 `runs/HSL3/cache/PREFIX_{g,off,t,x}.npy`。
- HSL3 模型**沒有**使用「實際落子的名次」或 policy 熵這類逐手特徵。
- 覆蓋：
  - 訓練棋局：本隊私有資料集的 `humansl10_target/shard0..3`（`external/humansl/download_team_shards.py` 下載、`build_cache.py` 建快取；每個 shard 的 `_x` 1.68–1.82 GB）。
  - pool-2 的 14,200 盤測試棋局：以同一模型自行標註（71 個 shard，`runs/HSL3/cache/test_id2_*`，`_x` 93,240,308 B；`external/humansl/pool2_games.py` → `annotate_shards.py` → `to_shards.py` → `build_cache.py`）。
  - 一致性：資料集另一版標註 `humansl10_player_id_v2` 與自行標註的測試特徵逐手相關 1.000。

## 6. 局部棋形與戰術碼（`aicup_go/shapes.py`、`prepare/shape_codes.py`，numba 重播）

對每盤每一手（兩方都算），在落子**之前**的盤面上，以落子方為準（0 空、1 己、2 敵、3 盤外）：

| 欄位 | 內容 |
|---|---|
| `pat3` | 3×3 八鄰點的編碼，8 種對稱合併後的密集編號 |
| `pat12` | 半徑 2 的 12 點菱形，乘法雜湊到 8,192 桶 |
| `pat24` | 5×5（24 點）雜湊到 16,384 桶（只有第 2 級棋形用，最終版沒用） |
| `tact` | 落子後：該塊氣數 min(氣, 4) − 1（2 位元）、提子數 min(提, 3)（2 位元）、是否叫吃對方、是否接上既有的塊 |

- 輸出 `runs/HSL3/extra_train.npz`（1,553,259,292 B）、`extra_test.npz`（176,971,491 B）。
- 每個 token 再加上：和對手上一手、自己上一手的位移 (dy, dx)（37×37 類＋「無」）、對手上一手的 `tact`（`train/hsl3_identifier/data.py` 的 `row_feats`）。

## 7. LZ35 每盤特徵（`external/leelazero/build_lz_features.py`）

- 來源：本隊私有資料集 `features/v2_f35.parquet`、`v2_f35_opponent.parquet`（35 個 Leela Zero [LeelaZero] teacher 網路 × 23 個統計 = 805 維，每盤每方一列，101 萬列 = 100 萬訓練＋1 萬棋力測試），以及 v13 套件中的 `test_base35_joint1610.npz`（pool-2 的 14,200 盤，兩方各 805 維）。這些網路本身沒有在本 repo 執行，只用算好的統計。
- 處理：讓子 ≥2 兩方對調（§3）；以訓練棋局兩方合併的平均、標準差做 z 標準化，NaN（約 1%）補 0，截在 ±6，存 float16：`lz_own.npy`、`lz_opp.npy`（[1e6, 805]，各 1,610,000,128 B）、`lzt_own.npy`、`lzt_opp.npy`（[114,200, 805]）、`lz_stats.npz`。pool-1 的 90,000 盤沒有特徵，全為 0（pool 1 不用 LZ35）。
- 對齊與分布檢查：棋局編號、讓子數、手數、段位逐盤相同；棋力測試 1 萬盤依題號與題內順序對應，手數 100% 相同；pool-2 的 14,200 盤棋局編號一致、本人方手數 100% 相同。棋力測試棋局對訓練棋局的標準化平均差 |SMD| 中位數 0.03–0.04、p90 0.07–0.08。只用這 805 維做線性迴歸預測段位，相關 0.32。
- 用法：讀誰的棋就給誰的特徵；HSL3 只讀本人方（訓練 `lz_own`、測試 `lzt_own`；`train.hsl3_identifier.embed` 依 `--side` 選檔）。

## 8. 主要快取

| 檔案 | 大小 | 用途 |
|---|---|---|
| `data/proc/{moves,offs,meta}`、`test.pkl`、`val.pkl` | 0.44 GB／8 MB／44 MB／53 MB／7.8 MB | 前處理結果 |
| `runs/HSL3/cache/shard{0..3}_{g,off,t,x}.npy` | `_x` 各 1.68–1.82 GB | 訓練棋局 HumanSL |
| `runs/HSL3/cache/test_id2_*` | `_x` 93 MB | pool-2 測試 HumanSL |
| `runs/HSL3/cache/nh_{own,opp}_*` | 各約 222 MB | 不含 HumanSL 的單方著手列（`retrain.sh` S6） |
| `runs/HSL3/extra_{train,test}.npz` | 1.55 GB／177 MB | 棋形與戰術碼 |
| `runs/HSL3/cache/lz_*.npy`、`lzt_*.npy` | 各 1.61 GB／184 MB | LZ35 |

## 9. 資料的刪減、更正、增補

- 刪減：HSL3 訓練排除讓子 ≥2 與方向不符的棋局、少於 3 盤的類別。
- 更正：讓子 ≥2 棋局的顏色換算（`sgf_color`）；LZ35 特徵兩方對調。
- 增補：KataGo HumanSL 每手特徵（pool-2 測試棋局自行標註）；LZ35 每盤特徵；訓練時每盤隨機遮掉 10% 的手。
- 沒做：棋盤對稱增強、補讓子石重播（缺讓子石只影響 3.6% 的訓練棋局）。
