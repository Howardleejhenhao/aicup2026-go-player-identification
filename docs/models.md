# 模型：外部模型與自行訓練的模型

> 回到 [README](../README.md)。下載方式見 [reproduce.md](reproduce.md)；每個檔案的路徑、大小、sha256 見 `configs/weights_manifest.csv`。授權欄只寫查得到的；沒有核驗到授權條款的標「授權未核驗」（網路核對日期 2026-11-26；KataGo 網路授權 2026-12-03 再核對）。

## 1. 外部模型與軟體

| 名稱 | 版本／檔案 | 來源 | 授權 | 用途 |
|---|---|---|---|---|
| KataGo 引擎 [Wu2019; KataGo2026] | v1.18.2，`katago-v1.18.2-cuda13.2-cudnn9.24.0-linux-x64.zip`（sha256 `f75ad848…bb169`） | https://github.com/lightvector/KataGo/releases/tag/v1.18.2 | KataGo repo 的 [LICENSE](https://github.com/lightvector/KataGo/blob/master/LICENSE)：MIT 式授權；內附的第三方程式庫各依其授權 | analysis engine：算 pool-2 測試棋局的 HumanSL 每手特徵 |
| KataGo HumanSL 模型 [KataGo2024] | 見下方 1.1（`.bin.gz` 與 `.ckpt` 分開列） | KataGo v1.15.0 release | [KataGo 神經網路授權](https://katagotraining.org/network_license/) | 見 1.1 |
| Leela Zero 網路（35 個 teacher「LZ35」） [LeelaZero] | 見下方 1.2 | zero.sjeng.org | **授權未核驗**（見 1.3） | 見 1.2 |
| HumanSL 多棋力標註作法 [Kuboki2025] | — | 論文 | — | 訓練 shard 的「多個棋力 profile」標註作法依此 |
| Muon 最佳化器 [Jordan2024] | 自行重寫（`train/hsl3_identifier/muon.py`），沒有複製原始碼 | https://kellerjordan.github.io/posts/muon/ | 方法引用 | HSL3 模型 Transformer 區塊的二維矩陣 |
| PyTorch [Paszke2019] | 2.14.1+cu130（筆電）、2.14.1+cu132（租用機） | PyPI／download.pytorch.org | BSD-3-Clause（待逐字核對） | 所有神經網路 |
| NumPy、SciPy、pandas、Numba [Harris2020; Virtanen2020; McKinney2010; Lam2015] | 見 `requirements.txt` | PyPI | 各自的開源授權 | 資料處理、棋盤重播（numba）、評估 |

### 1.1 KataGo HumanSL 權重（兩個檔案分開列）

| 檔案 | 來源（官方 release） | 大小 | sha256 | 授權 | 本 repo 的用途 |
|---|---|---|---|---|---|
| `b18c384nbt-humanv0.bin.gz` | https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz | 99,066,230 B | `637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5` | KataGo 神經網路授權 | `external/katago/download.sh` 下載並核對；S4 以 KataGo analysis engine 查詢 10 個 `humanSLProfile`（每手 1 visit，取 policy 與勝率）；`TEAM_FEATURES=generate` 時 S3 也用它重新產生訓練 shard |
| `b18c384nbt-humanv0.ckpt`（PyTorch 版） | https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.ckpt | 323,752,318 B | `84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27`（取自 [train/team_v13/UPSTREAM.md](../train/team_v13/UPSTREAM.md)） | KataGo 神經網路授權 | 只用在 v13 的 G2-A 上游階段（從 trunk 抽空間特徵）；本 repo 的重現與重新訓練流程不會下載它（v13 上游沒有在本 repo 重跑） |

- 授權依據：KataGo 官方的神經網路授權 https://katagotraining.org/network_license/ 涵蓋 katagotraining.org 的官方網路，並明列額外網路頁上標為 KataGo 的網路，包括「KataGo Human SL Network」。條款為 MIT 式：可使用、複製、修改、散布，條件是所有副本都要附上著作權與授權聲明；不提供任何擔保。該頁沒有逐字寫出檔名 `b18c384nbt-humanv0`，此檔即 KataGo v1.15.0 release 發布的 Human SL 網路。
- repo 仍只放下載網址與 sha256（`configs/weights_source.json`、`external/katago/download.sh`），不轉存權重；若要轉存，必須附上上述授權聲明。

### 1.2 Leela Zero 網路（LZ35）

- 35 個網路的清單、順序與每個網路的來源 URL（`https://zero.sjeng.org/networks/<hash>.gz`）、壓縮檔 sha256（`sha256_compressed`）、權重 hash（`sha256_weights`）都在 [external/strength_predict/assets/teachers.json](../external/strength_predict/assets/teachers.json)（`feature_sets.f35` 是特徵欄順序）；人類可讀的表格在 [external/strength_predict/README.md](../external/strength_predict/README.md)。
- 用途：本隊私有資料集的 LZ35 每盤統計（35 × 23 = 805 維／方）由這些網路標注而來；本 repo 的重現流程只讀算好的統計，不執行網路。只有 `TEAM_FEATURES=generate` 重新產生 LZ35 時，`strength_predict.assets fetch` 才會下載並核對 sha256。
- Leela Zero 的**程式**是 GPL-3.0；由它衍生的 `lz_policy.py` 見 [external/strength_predict/third_party/README.md](../external/strength_predict/third_party/README.md)。

### 1.3 授權未核驗的權重

| 權重 | 狀況 |
|---|---|
| 35 個 Leela Zero 網路（zero.sjeng.org，清單見 `teachers.json`） | 2026-11-26 核對時沒有找到針對網路權重的明確授權條款（Leela Zero 程式本身是 GPL-3.0，不等於權重的授權）；未核驗。repo 不附權重，只記錄 URL 與 hash |

- 本隊私有資料集（HumanSL shard、LZ35 特徵）限競賽用途、不可公開或轉傳；由它衍生的快取與模型也比照辦理（manifest 的 `distributable` 欄）。

## 2. 自行訓練的模型

### 2.1 HSL3 棋手辨識模型

| 類型 | 練完 | 進最終版 lz12sx | 權重保留 | 訓練機器 |
|---|---|---|---|---|
| AdamW（11/21–11/23） | 47（驗證 32、全體棋手 15） | 0 | 部分 | RTX 5060 Laptop 8 GB、Colab L4、另一台 GPU 機器 |
| Muon（11/23 起） | 52（驗證 27、全體棋手 25） | 52（全部） | 50；`mu1_s12`、`mu2_s12` 沒有保留 | RTX 5060 Laptop、Colab L4、租用 2× RTX 4090 |
| Muon ＋ LZ35 | 驗證 16（`mz1`–`mz12`、`mz21`、`mz22`、`mz31`、`mz32`）、全體棋手至少 22（確切總數待查） | 14（12 驗證 ＋ `uz2a`、`uz4a`） | 最終用到的 14 個都有 | 租用 2× RTX 4090、Colab L4 |

- 每個模型約 110–115 MB（checkpoint）。最終 66 個模型的訓練時間：RTX 5060 每個約 2.0–2.2 小時（全體棋手約 2.5 小時）；RTX 4090（兩個模型共用一張）Muon 1.0–1.6 小時、LZ 1.6–2.4 小時；Colab L4 約 4.3–4.9 小時。VRAM 峰值 2.1–2.9 GB。逐模型的硬體與時數在 `configs/task1_models.csv`。
- 每個模型另外輸出驗證嵌入（約 83 MB）、測試嵌入（約 7.7 MB）與分類頭分數 `runs/HSL3/scores/hdm/NAME.npz`（約 13.6 MB）。
- 3 個 AdamW 模型 `m10_rw05`、`m4_s3L224`、`m13_s21` 另用於競賽二的分身搜尋（權重放在競賽二 repo 的 `task2_models` 集合）。

## 3. Hugging Face 上的檔案

- 私有 model repo `StrengthPredict/aicup2026-go-models`（需被授予讀取權限；兩個競賽共用，本競賽的檔案在 `task1/` 底下，其下與 `AICUP_GO_ROOT` 的結構相同）；repo 內路徑 = `configs/weights_manifest.csv` 的 `hf_path` 欄。
- manifest 共 163 列，其中 `mu1_s12.pt`、`mu2_s12.pt` 沒有 sha256（比賽時沒有保留），不在 Hugging Face 上。
- 集合（`scripts/download_weights.py --set`）：

| 集合 | 檔案數 | 大小（約） | 內容 |
|---|---|---|---|
| `task1_reproduce` | 9 | 0.08 GiB | 欄位 `hd_lz12*`、v13 的 `stylo_v3_fused_k50a_test_scores.npz`、鎖定檔、lz12x 匯出 CSV、`test.pkl` |
| `task1_heads` | 89 | 0.98 GiB | 58 個分類頭分數 `hdm/*.npz`、27 個全體棋手模型測試嵌入、`hd_a19` 等欄位輸入（`--from-heads` 用） |
| `task1_models` | 66（64 個可下載） | 6.78 GiB | 66 個 HSL3 checkpoint |

- 除了兩個鎖定檔（`lock_s31.json`、`excl_lock.json`），其餘列的 `distributable` 都不是 `yes`（由本隊私有特徵或官方資料衍生），下載時要加 `--include-restricted`。

## 4. 沒有保留的權重（對重現的影響）

| 缺的權重 | 影響 |
|---|---|
| `mu1_s12.pt`、`mu2_s12.pt` | 嵌入與分類頭分數都在，逐位元組重現不受影響；無法重新產生這兩個模型的嵌入 |
| v13 的 G2-A S2 21 個模型 | 只剩分數與嵌入；只有從零重跑 v13 才需要 |
| v13 從零重跑需要的 7 個中間檔 | 同上 |
