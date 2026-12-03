# 競賽一（棋手辨識）：方法、架構與流程

> 回到 [README](../README.md)。資料前處理細節見 [data_processing.md](data_processing.md)，實驗與版本見 [experiments.md](experiments.md)，模型清單見 [models.md](models.md)。
> 方括號內是引用鍵，完整書目見 [references.md](references.md)。

## 1. 任務與評分

- 共 1,600 題，分成 4 個互不混用的候選池：
  - `pub`、`priv`（原測試集；每位候選人 100 盤）；
  - `pub2`、`priv2`（新增測試集；每池 400 題、600 位候選人、每人 10 盤；每題是同一位棋手的 1、2、3 或 5 盤）。
- 每題交出前 5 名候選人；正確答案排第 r 名得 e^−(r−1) 分，不在前 5 名得 0 分。
- 原測試集（pool 1：`pub`、`priv`）早期就已解完：一個獨立訓練的模型經一對一配對後，答案和 v12 版的答案 100% 相同。所以最終流程只改 pool 2（`pub2`、`priv2`）的答案；pool 1 的 800 列與列順序沿用 v12 版（經 v13 檢索鏈的匯出檔 `sub_t1fuse_routeA_lz12x.csv` 帶入）。

## 2. 整體架構

最終上傳檔 `submission_id_t1fuse_lz12sx.csv`（sha256 `b7c3dc6d96dedc442b065d0d4c5e80578e1b54ea7bfd369ff4b6f36d080baaf3`；公榜 0.9049776，上傳當時第 7 名／136；私榜 0.9009915，第 9 名／136）由三層組成：

1. **v13 檢索鏈**（Stage 1 多支柱檢索 ＋ Stage 2 平滑重排）：輸出 Stage 3 之前的分數矩陣 `S_pre_stage3`。最終版把它當固定輸入，不重新訓練。
2. **HSL3 候選人分類頭欄位 H**：66 個 HSL3 Transformer 模型；每個模型在每個候選池上擬合一個 cosine 分類頭，分 Muon、LZ35 兩個家族各自平均、各佔一半（`twofam`）。
3. **晚期融合 ＋ 軟性互斥分配（softex）**：`S' = S_pre_stage3 + w_abs·zrow(H)`，再以軟性互斥取代 v13 的 Stage 3（QA-ebBP），取前 5 名。

```mermaid
flowchart TD
  A["official SGF CSV<br/>train 1,000,000 games + test pools"] --> B["aicup_go.prepare<br/>moves / offs / meta / test.pkl"]
  A --> C["KataGo HumanSL per-move features<br/>b18c384nbt-humanv0, 10 profiles, 1 visit"]
  B --> D["shape / tactic codes<br/>extra_train / extra_test"]
  A --> E["LZ35 per-game 805-d<br/>LZ family only"]
  C --> F["HSL3 Transformer encoders x 66<br/>Muon 27 + 25, LZ35 12 + 2"]
  D --> F
  E --> F
  F --> G["per model, per pool:<br/>cosine candidate head, 150 Adam steps"]
  G --> H["H = zrow 0.5 zrow mean Muon + 0.5 zrow mean LZ"]
  V["v13 chain: Stage 1 retrieval<br/>+ Stage 2 rerank -> S_pre_stage3"] --> I
  H --> I["late fusion<br/>S' = S_pre_stage3 + w_abs * zrow H<br/>w_abs 1.3394, locked on s31"]
  I --> J["soft exclusivity<br/>softex 1.5 * S' / tau n, eps 0.05, 60 iters"]
  J --> K["top 5 for pub2 / priv2<br/>+ pool-1 rows of the v12 answers<br/>-> 1,600-row CSV"]
```

同一流程的文字版：

```
official SGF CSV (train 1,000,000 games; test pools)
   |
   +--> aicup_go.prepare.train_arrays / test_bundle ---> data/proc/{moves,offs,meta,test.pkl}
   +--> HumanSL per-move features (KataGo b18c384nbt-humanv0, 10 profiles, 1 visit)
   |      train games: runs/HSL3/cache/shard{0..3}_*     test pool 2: runs/HSL3/cache/test_id2_*
   +--> shape / tactic codes (aicup_go.prepare.shape_codes) -> runs/HSL3/extra_{train,test}.npz
   +--> LZ35 per-game 805-d (external.leelazero)           -> runs/HSL3/cache/lz*.npy (LZ family only)
   |
   v
HSL3 Transformer encoders: 66 models
   Muon: 27 validated + 25 all-player   |   LZ35: 12 validated + 2 all-player
   |
   v
per model, per pool: cosine candidate head (150 Adam steps) -> 400 x 600 score table
   |
   v
H = zrow( 0.5*zrow(mean Muon) + 0.5*zrow(mean LZ) )            (build_column.py, twofam)
   |
   |    v13 chain: Stage-1 retrieval + Stage-2 rerank -> S_pre_stage3
   v                                  |
S' = S_pre_stage3 + w_abs * zrow(H) <-+    (w_abs 1.3394, locked on s31)
   |
   v
soft exclusivity: softex(1.5 * S' / tau[n]), eps 0.05, 60 iters -> top 5
   |
   v
pub2 / priv2 rows + pub / priv rows of the v12 answers -> CSV (1,600 rows)
```

## 3. HSL3 主幹（每手一個 token 的 Transformer 棋手編碼器）

程式：`train/hsl3_identifier/`（`model.py` 的 `HSL3Net`、`data.py` 的 `row_feats`、`train.py`、`muon.py`）。

### 3.1 輸入（每一手一個 token，只取被標記棋手自己下的手）

| 輸入 | 內容 |
|---|---|
| HumanSL 30 維 | 10 個 HumanSL profile（`preaz_10k`、`8k`、`6k`、`4k`、`2k`、`1d`、`3d`、`5d`、`7d`、`9d`）各 3 個數：實際落子的對數機率 `log p`（截在 −14～0）、`log(p / 該 profile 最大機率)`（截在 −14～2）、該 profile 一次評估的勝率；以訓練棋局估的平均、標準差標準化（細節見 [data_processing.md §5](data_processing.md#5-每手的-humansl-特徵向外部模型查詢)） |
| 落點 | 0–360，pass = 361 |
| 手數 | min(手數, 400) |
| 3×3 棋形 | 落子前 8 鄰點（以落子方為準：空、己、敵、盤外），8 種對稱合併後的密集編號 |
| 半徑 2 棋形雜湊 | 12 點菱形的雜湊，8,192 桶 |
| 戰術碼 | 落子後該塊氣數（1–4）、提子數（0–3）、是否叫吃、是否接上已有的塊 |
| 對手上一手的戰術碼 | 同上 |
| 位移 | 和對手上一手、自己上一手的 (dy, dx)，37×37＋1 類 |
| 顏色、讓子 | 被標記棋手在 SGF 中的顏色、min(讓子, 2) |
| LZ35 每盤向量（只有 LZ 家族） | 下棋那一方的 805 維（35 個 Leela Zero 網路 × 23 個統計），標準化、截在 ±6，經 805→d→d 的兩層 MLP 後加到每個 token；最後一層初始化為 0 |

- 每盤只取前 L 個本人著手（L = 160–240，依模型）。
- 5×5 棋形與「對手上一手的棋形」（第 2 級棋形）試過但較差（單模型 0.6183 對第 1 級 0.6407），最終模型都只用第 1 級。

### 3.2 網路

- 各輸入各自嵌入後相加 → LayerNorm → pre-norm Transformer [Vaswani2017; Xiong2020]：6 層、寬 256、8 個注意力頭、前饋 2 倍（GELU）、dropout 0.1 → LayerNorm → 遮罩平均池化 → 線性投影到 256 維並 L2 正規化（棋局向量）；另有 10 類段位輔助頭。
- 參數量：Muon 負責的 25 個矩陣共 321 萬個參數、AdamW 負責的其餘部分 717 萬個（含棋手分類矩陣 W）；合計約 1,038 萬（兩數相加，未直接量測）。checkpoint 約 110–115 MB（含最佳化器狀態）。

### 3.3 訓練

| 項目 | 設定（最終 66 個模型共通） |
|---|---|
| 目標 | cosine-softmax 棋手分類（尺度 24，無 margin）[Wang2017NormFace] ＋ 0.2 × 段位交叉熵 |
| 資料 | 訓練棋局的 HumanSL shard0–3；只用讓子 0／1、且 HumanSL 標註方確實是被標記棋手的棋局（`side_ok`），共 963,579 盤，再要求每個類別至少 3 盤（`--minp 3`）後為 963,529 盤 |
| 驗證模型 | `--all_players 0`：800 位驗證棋手完全不進訓練 |
| 全體棋手模型 | `--all_players 1`：驗證棋手也當類別（棋手數多約 11%），只用在測試池 |
| 增強 | 每盤隨機遮掉 10% 的手（保留第一手；`--moves_drop 0.1`） |
| 批次、輪數 | batch 256、18 epoch |
| 最佳化 | Muon [Jordan2024] 負責 Transformer 區塊內的 q／k／v（拆成 3 個矩陣分別正交化）、輸出投影、前饋兩層與最後的嵌入投影；AdamW [Loshchilov2019]（lr 1e-3、wd 0.01）負責嵌入、輸入層、LayerNorm、偏差、段位頭與 W；兩者都用 OneCycle [Smith2019]（前 8% 暖身）；梯度裁剪 1.0；bfloat16 autocast |
| Muon 細節 | Nesterov 動量 0.95，5 次五次多項式 Newton–Schulz（係數 3.4445、−4.7750、2.0315，bfloat16），更新乘 √max(1, 列/行)，權重衰減換算成和 AdamW 相同的每步衰減 |
| 各模型不同之處 | `--muon_lr` 0.02 或 0.005（輪流）、`--L` 160–240、`--seed`、`--all_players`、有無 `--gfeat`（LZ35）；逐模型設定在 `configs/task1_models.csv` |

### 3.4 最終用到的 66 個模型

| 家族 | 驗證模型 | 全體棋手模型 |
|---|---|---|
| Muon（沒有 LZ35 輸入） | 27（`mu1_s12` … `mu72_s472`） | 25（`u11a_s311` … `u98a_s398`） |
| LZ35（Muon ＋ LZ35 輸入） | 12（`mz1_s601` … `mz12_s612`） | 2（`uz2a_s702`、`uz4a_s704`） |

- 清單與順序在 `configs/task1_head_column.json`（順序會影響浮點平均，不要改）。
- 47 個 AdamW 模型沒有進最終欄位；其中 19 個（`hd_a19`）只用來決定全體棋手模型的一致度門檻 0.667，以及提供題號／候選人編號。

## 4. 候選人分類頭（per-pool candidate head）

程式：`train/candidate_head/heads.py`、`fit_model_heads.py`（驗證模型）、`build_column.py`（全體棋手模型與欄位合成）。

1. 每個模型的棋局向量先 L2 正規化，減去驗證棋局向量的平均後再正規化。
2. 每個候選池（驗證池或測試池）各擬合一個 cosine 分類器：
   - 類別 = 池內候選人；驗證模型另加 400 位背景類（從該模型的驗證嵌入中、不在此池的驗證棋手隨機取 400 人、每人隨機 10 盤）；全體棋手模型沒有背景類。
   - 權重初始化為每位候選人 10 盤向量和的正規化（weight imprinting [Qi2018]）；Adam [Kingma2015]（lr 0.02）150 步、尺度 20、交叉熵。
3. 題目向量 = 題目各盤向量和的正規化；分數 = cos(題目向量, 學到的候選人代表向量)，逐列 z 標準化（`zrow`），得到 400 × 600（測試池）的分數表。
4. 全體棋手模型沒有驗證分數：加入前先算它的第 1 名答案和 19 模型集成的一致度，低於門檻 0.667（19 個 AdamW 模型一致度第 4 低者 − 0.05）就丟掉；最終的 27 個全體棋手模型全部通過。

### 4.1 中心化平均與一致度門檻：驗證模型與全體棋手模型的差別

上面第 1、4 點在兩類模型上的實際作法不同（程式即準；數值與 sha256 見 `configs/sha256/`）：

| | 39 個驗證模型（Muon 27、LZ35 12） | 27 個全體棋手模型（Muon 25、LZ35 2） |
|---|---|---|
| 中心化用的平均向量 | 該模型驗證棋手棋局嵌入（`runs/HSL3/out/NAME.npz`）的平均；測試嵌入也減同一個驗證平均（`fit_model_heads.py`） | 沒有驗證嵌入，改用該模型 pool-2 測試嵌入（`NAME_test.npz`：pub2 與 priv2 的候選人與題目棋局合在一起，即 S4 標註的 14,200 盤）的平均（`build_column.py` 的 `centred_unit`） |
| 分類頭的類別 | 池內 600 位候選人 ＋ 400 位背景類 | 只有池內 600 位候選人 |
| 是否加入欄位 | 全部加入 | Top-1 一致度 ≥ 共用門檻才加入 |

- **一致度**：模型在 pub2、priv2 各 400 題的第 1 名，和 19 個 AdamW 參考模型（`hd_a19`）集成的第 1 名相同的比例，兩池取平均。
- **共用門檻**：把 19 個參考模型各自的一致度排序，取第 4 低者（`configs/task1_head_column.json` 的 `agreement_rank 3`）減 `agreement_margin 0.05`，得 0.667；27 個全體棋手模型、兩個池都用同一個門檻，一致度 `>=` 門檻即接受（`build_column.py`：`ag >= thr`）。
- **不使用標籤**：中心化平均只用嵌入本身；一致度只比較模型之間的第 1 名，不用題目答案。
- **計分範圍**：平均向量雖然把 pub2 與 priv2 的測試嵌入合併計算（無標籤的測試資料統計），每題的計分仍只在該題所屬池自己的 600 位候選人之內：分類頭在各池分開擬合，輸出每池 400 × 600 的分數表。

## 5. 兩家族合成（twofam）

- 欄位：`H = zrow(0.5·zrow(mean Muon 分數) + 0.5·zrow(mean LZ 分數))`。
- 驗證欄位只用驗證模型（27 ＋ 12）；測試欄位另加通過一致度檢查的全體棋手模型（25 ＋ 2）。驗證欄位 `hd_lz12_val.npz` 與鎖定時用的 `hd_lz12x_val.npz` 逐位元組相同。
- 家族內等權、不搜尋個別模型權重。「兩家族各半」是事先列出的兩個候選（pooled／twofam）之一，在 s31 分類頭分數上選出：twofam s31 0.8314／s32 0.8230；同期只用 Muon 24 個模型為 0.8255／0.8185。

## 6. 晚期融合（Route A）

程式：`train/late_fusion/`（`run_lock.sh`、`late_fuse_hsl3.py`）；最終算式的獨立可讀版：`inference/task1/assemble_submission.py`。

- 融合：`S' = S_pre_stage3 + w_abs · zrow(zrow(H))`。
- 鎖定：只在 s31 上對固定網格（13 個 w × 8 個溫度，共 104 次評估）做決定性評估、同分取較小的 w，選出 `w_rel 1.25`（`w_abs 1.3394209742546082`）、`temp_scale 0.85`；s31 sing83 0.844060。
- s32 只看一次：sing83 0.849405（v13 為 0.801452），判定 GO。
- 鎖定值逐字存在 `configs/task1_fusion.json`。

## 7. 軟性互斥分配（softex，取代 v13 的 Stage 3）

- 動機：測試池約 11% 的題目和另一題共用答案，所以不能做嚴格一對一（Sinkhorn＋Hungarian [Cuturi2013; Kuhn1955] 在 sing83 −0.030）；但若某位候選人很可能已是別題的答案，這題選他時應該打折。
- 作法：對每列 `L = 1.5 · S' / τ[n]`（n = 題目盤數），反覆 60 次（阻尼 0.5）：
  - `p_qc = softmax_c(L + adj)`；
  - `P0_qc = Π_{q'≠q} (1 − p_q'c)`（「沒有其他題目拿走 c」的機率）；
  - `adj_qc ← 0.5·adj_qc + 0.5·log(P0_qc + (1 − P0_qc)·0.05)`；
  - 最終分數 `L + adj`，以 mergesort 取前 5 名。
- 依題目盤數的溫度 τ = 0.5836／0.4784／0.4332／0.3922（1／2／3／5 盤），11/22 在 hd19 融合分數上以 s31 的負對數似然擬合（`train/late_fusion/fit_size_temperatures.py`），最終版沿用、沒有對 lz12x 重新擬合。g = 1.5、ε = 0.05 由 s31 網格選出。
- 效果：首次採用時（hd19）s32 sing83 0.8414 → 0.8462（+0.0048）、sing78 +0.0042、sing100 +0.0057；最終版 s31／s32 sing83 0.8462／0.8550（同一欄位改用 QA-ebBP 為 0.8441／0.8494）。

## 8. v13 檢索鏈（固定輸入）

最終版只取 v13 的 `*_pre_stage3` 矩陣（程式原樣放在 `train/team_v13/`）：

- Stage 1：G2-A S2（KataGo `b18c384nbt-humanv0` 的空間 trunk 特徵，擴到 845,946 盤、5 個家族 21 個模型）、StyloV3-846k 風格特徵（5×5 應手轉移、7×7 局部戰形、執白條件開局 Trie、官子桶）等多支柱嵌入的聯立檢索，以及候選人之間的相似度 `S_qq`。
- Stage 2：G3-T2 骨幹與 5 家族平滑神經重排器（含 Set Transformer 變體 [Lee2019]）；跨色條件門控與 Top-50 擴容（`k50a`）。
- Stage 3（QA-ebBP，信念傳播 [Pearl1988] 型的後處理）：最終版改用第 7 節的 softex。
- v13 單獨的公榜是 0.8794691。

## 9. 最終設定與分數

| 項目 | 值 |
|---|---|
| 最終檔 | `submission_id_t1fuse_lz12sx.csv`，sha256 `b7c3dc6d96dedc442b065d0d4c5e80578e1b54ea7bfd369ff4b6f36d080baaf3` |
| 公榜 | 0.9049776（11/24 14:28 首傳；22:48 重傳同一檔，分數相同）；上傳頁名次 7／136 |
| 私榜 | 0.9009915（第 9 名／136） |
| 驗證（融合＋softex，sing83） | s31 0.8462／s32 0.8550 |
| 與前一版 mx24sx 的差異 | pool 1 完全相同；pool 2 第一名改了 pub2 22 題、priv2 27 題 |
| 從存檔逐位元組重現 | `scripts/reproduce.sh`，CPU 約 10 秒（見 [reproduce.md](reproduce.md)） |

## 10. 已知限制

- `mu1_s12`、`mu2_s12` 兩個模型的權重沒有保留，只剩嵌入與分類頭分數（不影響逐位元組重現，但無法重新產生這兩個模型的嵌入）。
- 測試棋譜 KataGo 標註的實際指令沒有留存，只能由腳本預設值推定。
- 全體棋手模型的分類頭是 CPU 上的 torch Adam 擬合，換執行緒數可能有約 1e-6 的浮點差（`--from-heads` 重建的 `hd_lz12_test.npz` 最大差 1.9e-6，最終 CSV 仍相同）。
- 驗證池檔 `val_pools_s31_s32.pkl` 的產生程式沒有找到（推定是依 `build_pools` 的種子 31、32 重建），重新訓練時當固定輸入。
