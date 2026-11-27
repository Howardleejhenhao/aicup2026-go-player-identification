# hsl3_identifier：HSL3 棋手辨識模型

- `model.py`：`HSL3Net`。每一手的 token = 位置＋落點＋手數＋（HumanSL 30 維）＋棋形／戰術碼＋執色／讓子＋（每盤 LZ35 向量），pre-norm Transformer，遮罩平均 → L2 正規化嵌入＋10 級棋力頭。參數名稱和比賽時的 checkpoint 相同，舊 checkpoint 可直接載入。
- `muon.py`：Muon 最佳化器（依 K. Jordan et al. 2024 自行實作）與 `Both`（兩個 optimizer／scheduler 合成一個介面）。
- `data.py`：快取讀取、每列整數特徵 `row_feats`、`GameRows`（批次 padding）、嵌入函式。
- `train.py`：唯一的訓練程式。比賽時的 `hsl3_train.py`（AdamW）、`hsl3_train_mu.py`（`--optim muon`）、`hsl3_train_ps.py`（`--pseudo`）、`hsl3_train_lz.py`（`--gfeat`）是用字串替換產生的四個變體，這裡合成一支（與棋力預測 repo 的 `train.py` 是同一份程式）；本競賽用到的組合（Muon、Muon＋LZ）在 CPU 上和原程式逐 tensor 比對相同（`tests/equivalence/test_hsl3_identifier.py`）。
- `embed.py`：唯一的嵌入程式（原 `hsl3_embed.py`、`hsl3_embed_lz.py`）；`--side`、`--classes`、`--gamefold` 是棋力預測（另一個 repo）產生投票檔用的選項，本競賽只用預設的本人方嵌入。
- `task1_models.py`：依 `configs/task1_models.csv` 依序訓練＋嵌入競賽一的 66 個模型。

拿掉的旗標（最終版沒有用到）：`--margin`、`--holdout`、`--frac`、`--embed_all`、`--time_limit`、`--gdrop`、`--muon_wd`、`--extras`、`--colin`（最終模型全是 extras 1、colin 1，程式只實作這一種並在載入時檢查）。
已知差異：`cls_players` 一律存成 int64（原 AdamW／Muon 腳本存 int32，數值相同）。GPU 訓練本來就不是逐位元組可重現；`--device cpu` 時是決定性的。
