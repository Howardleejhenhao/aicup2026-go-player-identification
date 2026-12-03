# external/strength_predict：LZ35 每盤特徵的產生程式（本隊程式庫的 `strength_predict` 套件）

> 回到 [external/README.md](../README.md)。

本資料夾是本隊程式庫裡 `strength_predict` 套件中、**產生本競賽最終版用到的 LZ35 特徵**的那幾支程式，加上我們自己寫的兩支小工具。
本隊私有資料集裡的 `cache/games_meta.parquet`、`features/v2_f35.parquet`（`ext/lz/`，S6 的 `external/leelazero/build_lz_features.py` 讀的檔）就是這套程式算的（套件整理自原本的實驗腳本；原程式庫的紀錄：前處理與聚合和實驗腳本逐位元組相同，標注只差浮點捨入）；`features/v2_f35_opponent.parquet` 是同一種標注＋聚合用在另一個顏色上（寫出它的那支腳本不在我們的備份裡，依據見「驗證」）。

用 `regenerate.sh` 可以從官方 SGF 重新產生這三個檔，不需要資料集權限（但要自己下載 35 個 Leela Zero 網路，並且要 GPU）。
**有資料集讀取權限時，直接下載算好的檔仍是最快的作法**（[docs/reproduce.md b.5](../../docs/reproduce.md#b5-從官方資料重新產生本隊資料集的特徵不下載)）。

## 內容

| 檔案 | 來源 | 用途 |
|---|---|---|
| `strength_predict/prep.py`、`gofeat.py`、`questions.py` | 原程式，未改 | 官方 CSV → `games_acts.npy`、`games_off.npy`、`games_meta.parquet`（1,010,000 盤；訓練棋局依段位 D…6D、各 CSV 原順序，接著棋力測試 public、private） |
| `strength_predict/annotate.py`、`lz_policy.py`、`teachers.py` | 原程式，未改 | 每手 teacher 標注：35 個 Leela Zero 網路對目標方每一手算 `actual`（實際落子機率）、`maximum`（最大機率）、`value`（勝率）；FP32、關閉 TF32 |
| `strength_predict/aggregate.py` | 原程式，未改 | 每盤 23 個統計 × 35 teacher = 805 維（公式見 [docs/features.md](docs/features.md)） |
| `strength_predict/assets.py` | 原程式，**刪掉**不屬於產生流程的子命令（見改動紀錄） | 下載 teacher 權重並核對 sha256 |
| `strength_predict/__init__.py` | 原程式，未改 | |
| `assets/teachers.json` | 原登錄檔，**只留 base35**（35 個 teacher 的 id、檔名、URL、sha256；順序 = 特徵欄順序） | |
| `assets/assets.json` | 原清單，**只留官方資料的 sha256**（`assets check` 用） | |
| `docs/features.md` | 原文件，刪掉本 repo 沒用到的章節 | 標注與 23 個統計量的定義 |
| `tests/` | 原測試，刪掉沒用到的部分；`test_opponent_cache.py` 是我們加的 | CPU、合成資料 |
| `third_party/README.md`、`third_party/licenses/GPL-3.0-or-later.txt` | 原文件；`third_party/README.md` 於 2026-12 補充授權說明（見下方改動紀錄），GPL 全文未改 | `lz_policy.py` 依 Leela Zero（GPL-3.0-or-later）的網路格式與前向計算重寫 |
| `opponent_cache.py` | **我們寫的** | 對手方特徵用：把 `games_meta.parquet` 的 `color` 取反，其餘不變 |
| `regenerate.sh` | **我們寫的** | 依序執行全部步驟，輸出到 `ext/lz/` |
| `SHA256SUMS_original.txt` | | 複製進來的原檔（改動前）的 sha256 |

- 沒有複製：訓練／評估／預測（`train.py`、`evaluate.py`、`predict.py`）、SE（`se_score.py`、`se_features.py`）、額外 10 個 teacher、只用於測試棋局的 32 個 teacher、上傳本隊資料集的子命令——本 repo 的最終版沒有用到它們。
- 程式不寫死任何路徑，所有輸入輸出都由命令列參數指定；`regenerate.sh` 把它們放在 `$AICUP_GO_ROOT` 底下。所以除了上面註明的刪減外，沒有改任何程式碼。

## 指令（`regenerate.sh` 的內容，依序）

工作目錄 `W=$AICUP_GO_ROOT/ext/strength_predict_work`，權重放在 `$AICUP_GO_ROOT/ext/strength_predict-artifacts/models/`（和本隊資料集的 `models/` 同一個排法）。

```bash
export PYTHONPATH=$PWD/external/strength_predict          # 在 repo 根目錄
cd $AICUP_GO_ROOT
python -m strength_predict.prep --train-dir data/raw/training --test-dir data/tests --out $W/cache                       # CPU
python -m strength_predict.assets fetch --dest ext/strength_predict-artifacts/models --only base35                        # 下載 35 個網路
python -m strength_predict.annotate --cache $W/cache --models-dir ext/strength_predict-artifacts/models --set base35 \
       --out $W/annotations/base35 --device cuda:0                                                                         # GPU
python -m strength_predict.aggregate --ann $W/annotations/base35 --teachers-set f35 --out $W/features/v2_f35.parquet --procs 8
python external/strength_predict/opponent_cache.py $W/cache $W/cache_opp                                                   # 對手方
python -m strength_predict.annotate --cache $W/cache_opp --models-dir ext/strength_predict-artifacts/models --set base35 \
       --out $W/annotations/base35_opp --device cuda:0                                                                     # GPU
python -m strength_predict.aggregate --ann $W/annotations/base35_opp --teachers-set f35 --out $W/features/v2_f35_opponent.parquet --procs 8
cp $W/cache/games_meta.parquet $W/features/v2_f35.parquet $W/features/v2_f35_opponent.parquet ext/lz/
```

- 或者：`bash external/strength_predict/regenerate.sh [prep fetch ann agg oppann oppagg place]`；`TEAM_FEATURES=generate bash scripts/retrain.sh S6` 會自動呼叫它。
- 標注可續跑（已寫出的 chunk 會跳過）；多張 GPU 時每張跑一個程序，加 `--shards N --shard i`（`ANN_ARGS` 環境變數）。
- 規模（原始執行的紀錄）：每一方的標注 31,568 個 chunk、約 45 GB；`v2_f35.parquet` 約 3.4 GB。原始執行分散在多張 GPU 上，GPU 時間沒有紀錄。
- 第四個 LZ35 輸入 `ext/lz/test_base35_joint1610.npz`（pool-2 的 14,200 盤）由 v13 的 G4 階段產生，指令見 [train/team_v13/UPSTREAM.md](../../train/team_v13/UPSTREAM.md)；它讀同一個權重資料夾與 `assets/teachers.json`。

## 需要的第三方權重

35 個 Leela Zero 網路 [LeelaZero]，`assets fetch` 從 zero.sjeng.org 下載並核對 sha256（完整 URL 與 sha256 在 `assets/teachers.json`）。權重的授權未核驗（沒有找到明確的授權條款；Leela Zero 程式的 GPL-3.0 不等於權重授權），所以本 repo 不附權重，只記錄 URL 與 hash。分組與名稱來自 GoAIRatings 排行榜。

| # | id（欄名） | 集合 | GoAIRatings 分組 | 名稱 | 網路 hash（zero.sjeng.org 檔名，前 16 碼） | `.gz` sha256（前 12 碼） | 推論精度 |
|---|---|---|---|---|---|---|---|
| 1 | `D/model1` | base35 | D | LZ 012 0.1k | `eebb910dc02d5043` | `5f4e3173eba8` | fp32 |
| 2 | `D/model2` | base35 | D | LZ 013 0.1k | `1607dbea9c6f8f8e` | `de7e96e87ca0` | fp32 |
| 3 | `D/model3` | base35 | D | LZ 014 0.1k | `96bf20e75aeb80ff` | `d3f1efc198cf` | fp32 |
| 4 | `D/model4` | base35 | D | LZ 015 0.1k | `a0d3531fc3b7bb91` | `a6807bff4a9e` | fp32 |
| 5 | `D/model5` | base35 | D | LZ 016 0.1k | `fe7a6c2885c22dd0` | `c975fffd8209` | fp32 |
| 6 | `C/model1` | base35 | C | LZ 017 0.1k | `5bcb392e58191563` | `eb3d1a137935` | fp32 |
| 7 | `C/model2` | base35 | C | LZ 018 0.1k | `4701bb9fe03a8bda` | `b1a531e4869d` | fp32 |
| 8 | `C/model3` | base35 | C | LZ 019 0.1k | `e671af6f29f0acce` | `3daaf7fda71c` | fp32 |
| 9 | `C/model4` | base35 | C | LZ 020 0.1k | `251b7ca85b3fae0e` | `f83de51f87ad` | fp32 |
| 10 | `C/model5` | base35 | C | LZ 021 0.1k | `d11131e343aa37b3` | `0d339511f683` | fp32 |
| 11 | `B/model2` | base35 | B | LZ 026 | `0eb8b23b53daba4b` | `21e1cfc9a9e9` | fp32 |
| 12 | `B/model3` | base35 | B | LZ 031 | `6140dc2e8327c509` | `d60821271a47` | fp32 |
| 13 | `B/model4` | base35 | B | LZ 033 | `aaa33e89d06aeeb2` | `2cc6327b5722` | fp32 |
| 14 | `A/model1` | base35 | A | LZ 036 | `c99f1ae0531adc89` | `ebbf1fcdc253` | fp32 |
| 15 | `A/model2` | base35 | A | LZ 038 | `0c09415114c40d4d` | `cbd7e4e67734` | fp32 |
| 16 | `A/model3` | base35 | A | LZ 039 | `509e52021b827fcd` | `80a608dd4e14` | fp32 |
| 17 | `A/model4` | base35 | A | LZ 041 | `097deeb9da7eece3` | `b6ba5a3ec899` | fp32 |
| 18 | `A/model5` | base35 | A | LZ17 043 0.1k | `7fcf3c160712c9b8` | `2a95a8166551` | fp32 |
| 19 | `1D/model1` | base35 | 1D | LZ17 045 0.1k | `40b94cfed4f5387c` | `426c71c18611` | fp32 |
| 20 | `1D/model2` | base35 | 1D | LZ17 046 0.1k | `58da61769a5fb12f` | `79e47f7c2986` | fp32 |
| 21 | `1D/model3` | base35 | 1D | LZ17 047 0.1k | `830158693c473f9a` | `c0c99567a0f7` | fp32 |
| 22 | `1D/model4` | base35 | 1D | LZ17 051 0.1k | `fca07541ac1c113d` | `afad5b954c0a` | fp32 |
| 23 | `1D/model5` | base35 | 1D | LZ17 058 0.1k | `ed002cf36a2e3335` | `a67369f66d24` | fp32 |
| 24 | `2D/model1` | base35 | 2D | LZ17 057 0.1k | `c83e1b6e0ffbf8e6` | `0d021b331ab6` | fp32 |
| 25 | `2D/model3` | base35 | 2D | LZ17 062 0.1k | `0f54f73a7178683f` | `dd33317c401c` | fp32 |
| 26 | `2D/model4` | base35 | 2D | LZ17 066 0.1k | `714a9e64174a70e8` | `c8c5ed553ef3` | fp32 |
| 27 | `3D/model3` | base35 | 3D | LZ17 091 0.1k | `b3b00c6d75b4e749` | `605d86180636` | fp32 |
| 28 | `4D/model1` | base35 | 4D | LZ 071 | `257aeeb863dc51bf` | `ae884765f9fd` | fp32 |
| 29 | `4D/model2` | base35 | 4D | LZ 076 | `cde9c8d49612bb1a` | `12a6d200c084` | fp32 |
| 30 | `5D/model1` | base35 | 5D | LZ 081 | `5e8f3a94dd83e11a` | `28f16c1770a8` | fp32 |
| 31 | `5D/model2` | base35 | 5D | LZ 084 | `566f5276a42c166d` | `10d189109ae7` | fp32 |
| 32 | `6D/model1` | base35 | 6D | LZ 092 | `ae205d8b957e560c` | `923c76d0e15c` | fp32 |
| 33 | `6D/model2` | base35 | 6D | LZ 095 | `5b90bd32ccc835d8` | `ae442f258ef9` | fp32 |
| 34 | `6D/model3` | base35 | 6D | LZ 117 0.1k | `ba748d402af1bdd1` | `ef6c96bf750e` | fp32 |
| 35 | `6D/model4` | base35 | 6D | LZ 157 0.025k | `d351f06e446ba106` | `5fd5801221cf` | fp32 |

## 驗證（2026-12-01）

| 項目 | 結果 |
|---|---|
| 原測試（未刪減的原程式與原測試，在暫存目錄） | `tests/test_features.py` 4／4 OK；`tests/test_pipeline.py` OK（2,330 盤合成資料，含訓練、評估、預測），CPU |
| 本資料夾的測試（repo 內，CPU） | `python tests/test_features.py` 3／3 OK；`python tests/test_pipeline.py` OK；`python tests/test_opponent_cache.py` OK |
| `prep` 對真實資料 | 每個段位 CSV 前 25 盤、兩個棋力測試 CSV 各前 5 題（共 390 盤）：`games_meta` 的 11 個欄位與每盤著手，和本隊資料集的 `games_meta.parquet`、`games_acts.npy` 逐盤完全相同 |
| 對手方的定義 | 本隊資料集的 `v2_f35_opponent.parquet`：1,010,000 盤的 `nply` 100% 等於「另一個顏色的手數」，欄名與 `v2_f35.parquet` 相同，所以它是另一個顏色的同一種標注＋聚合；`opponent_cache.py` 依此重建（產生那個檔的原腳本不在我們的備份裡） |
| `annotate`／`aggregate` 對真實權重 | **沒有驗證**：備份裡沒有 Leela Zero 權重，這次也不能連網下載。原程式庫的紀錄（真實權重、真實資料小量比對）：`annotate --set base35` 在 CPU FP32 與原實驗 GPU FP32 的最大絕對差 7.1e-6；`aggregate` 在 160 盤真實標注上與實驗用特徵檔逐位元組相同 |

## 改動紀錄（相對於原檔；原檔 sha256 在 `SHA256SUMS_original.txt`）

| 檔案 | 改動 |
|---|---|
| `strength_predict/assets.py` | 刪掉 `artifacts-fetch`／`artifacts-check`／`artifacts-upload` 三個子命令與它們的輔助函式（`ARTIFACTS`、`_hf`、`_artifacts`、`cmd_artifacts_*`；本隊資料集的上傳下載，不是產生流程）；`--only` 的選項只留 `base35`、`teachers`、`data`；docstring 的 GROUP 與 usage 同步 |
| `assets/teachers.json` | 只留 `base35` 的 35 筆（內容與順序不變）與 `feature_sets.f35`；`_doc` 末尾加註「Trimmed copy」 |
| `assets/assets.json` | 只留 13 筆官方資料（刪掉 `se_go.pt`）；`_doc` 末尾加註 |
| `docs/features.md` | 刪掉 §3（SE）、§4（`train` 的輸入維度）與開頭清單裡 SE、`train.py` 兩行；其餘文字不變 |
| `tests/test_pipeline.py` | 只留 prep → base 標注（含續跑、設定不同時拒絕續跑）→ f35 聚合 → 權重缺少／損壞、`assets check`、`prep` 找不到檔的錯誤路徑；刪掉 extra／m45、SE、訓練／評估／預測的部分與因此不用的 import；docstring 加註 |
| `tests/test_features.py` | 刪掉 `test_se_features_rules` 與 `se_features` 的 import；docstring 加註 |
| `tests/synthetic.py` | 刪掉 SE 替身（`_SEStub`、`write_se_stub`）與 `torch` import；docstring 加註 |
| `third_party/README.md` | 2026-12 改寫成三節：GPL 衍生程式（`lz_policy.py`）／外部權重與資料（各自授權、LZ 權重授權未核驗、KataGo Human SL 網路授權）／本 repo 授權待權利人決定；原檔 sha256 仍以 `SHA256SUMS_original.txt` 為準 |
| 其他 `strength_predict/*.py`、`third_party/licenses/*` | 未改（逐位元組相同） |
| `opponent_cache.py`、`regenerate.sh`、`tests/test_opponent_cache.py`、本 README | 我們新寫的 |

- 原檔的 docstring 與註解沒有個人資訊，所以沒有改。
- 原程式庫的 README、`AGENTS.md`、`docs/assets.md`、`docs/status.md` 等沒有複製（含本隊內部的取得方式說明）；需要的內容已寫在本 README。
