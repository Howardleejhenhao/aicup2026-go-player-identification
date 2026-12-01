# team_v13 上游：最終上傳檔讀到的 v13 成果檔是怎麼產生的

> 回到 [team_v13 README](README.md)。程式在 [`upstream/`](upstream/)；原檔 sha256 在 [`upstream/SHA256SUMS_original.txt`](upstream/SHA256SUMS_original.txt)。

## 0. 範圍與重跑狀態

- **只收最終上傳檔（lz12sx）實際用到的那條路徑。** 從最終流程讀的每個檔案往回追：
  - Route A（[`../late_fusion/`](../late_fusion/)、[`../../inference/task1/assemble_submission.py`](../../inference/task1/assemble_submission.py)）直接讀的 v13 成果檔；
  - 產生這些成果檔的 v12／v13 步驟（[`worktrees/`](worktrees/) 裡的 45 個模組）讀的檔案，以及再往上一層的產生程式；
  - [`../../external/leelazero/build_lz_features.py`](../../external/leelazero/build_lz_features.py) 讀的 `test_base35_joint1610.npz`（LZ35 家族的 pool-2 特徵）。
- **沒收**：BoardPatch、G3 Tier-3、G2 試驗版（exp-g2-katago-rich）、exp-stage3-uot-bp 的輸出（`sub_v11_plus_slot4.csv` 只用來算翻轉統計）、各種 gate／pilot／sweep／parity 腳本，以及最終流程沒有讀到輸出的階段。只被讀來做稽核或報告的檔案列在 §4，不收它們的產生程式。
- **本 repo 沒有重跑任何上游階段。** v13 成果檔在重現與重新訓練時都當固定輸入（[docs/reproduce.md](../../docs/reproduce.md)）。這裡的程式是為了讓每個輸入都查得到產生方式；指令取自原本的 shell 腳本、紀錄檔、docstring，沒有紀錄的標「推定」，查不到的標「待查」。
- 程式內容和比賽時相同，只改了路徑與個人資訊（§8）；改動前的 sha256 在 `upstream/SHA256SUMS_original.txt`。

### 目錄

| 位置 | 原本的位置 | 內容 |
|---|---|---|
| `upstream/<worktree>/player_id/...` | 程式庫的 `.worktrees/<worktree>/player_id/...` | 各實驗分支的產生程式（排法和 [`worktrees/`](worktrees/) 相同；已在 `worktrees/` 的檔案不重複放） |
| `upstream/player_id_base/player_id/` | 程式庫主目錄的 `player_id/` | 多個分支共用的模組（`testdata.py`、`prep.py`、`idkit.py`、`model_a_fast.py`、`humansl/seqx_eval.py`；31 個 worktree 的副本逐位元組相同） |
| `upstream/exp-bp-grid/build_cache.py` | 實驗資料夾 `.bot/artifacts/exp-bp-grid/` | `cache_sqq.npz` 的產生程式 |
| `upstream/our_early/{src,runs}/` | 我們自己的早期工作目錄 | 早期 HumanSL 序列模型、A_large、D 指紋模型、偽測試快取的程式；它們的輸出就是 v13 的 `.cache_data` 輸入 |

### 環境變數（路徑改成環境變數後）

| 變數 | 意義 |
|---|---|
| `TEAM_CODE_ROOT` | v12／v13 程式庫的根目錄（底下有 `.worktrees/`、`.bot/artifacts/`、`.cache_data/`、`work/.cache/`）。本 repo 由 [`make_root.py`](make_root.py) 在 `$AICUP_GO_ROOT/runs/T1FUSE/root` 建同樣的結構 |
| `AICUP_GO_ROOT` | 我們的工作根目錄（`data/proc`、`runs/`、`ext/`），和 repo 其他部分相同 |
| `COLAB_BIN` | Colab 命令列工具（G2-A S2 的分片上傳／同步；預設 `colab`） |
| `PLAYER_ID_SRC`、`HSL_CODE`、`HSL_DIR`、`PILOT_CODE`、`PYLIB` | 原腳本本來就有的模組搜尋路徑：分別指到 `upstream/our_early/src`、`upstream/player_id_base/player_id/humansl`（或 `our_early/runs/HSL_v5/code`）、`upstream/g4-base35-deploy/player_id/teachers_pilot` |

## 1. 最終流程直接讀的檔案

路徑相對於 `TEAM_CODE_ROOT`（`ext/`、`data/` 開頭的相對於 `AICUP_GO_ROOT`）。

| 成果檔 | 最終流程誰讀 | 產生程式 | 指令 | 主要輸入 | 硬體／時間 |
|---|---|---|---|---|---|
| `.bot/artifacts/exp-stylov3-846k/stylo_v3_fused_k50a_test_scores.npz`（`pub2/priv2_pre_stage3`、qids、cand_ids） | `inference/task1/assemble_submission.py`、`train/late_fusion/softex_export.py` | [`worktrees/exp-stylov3-846k/player_id/stylov3/step_fuse_s31.py`](worktrees/exp-stylov3-846k/player_id/stylov3/step_fuse_s31.py)（已在 `worktrees/`） | `python -u player_id/stylov3/step_fuse_s31.py --stage stage1_2`，再 `--stage features`、`--stage compare_k`、`--stage rerank --kmode k50a`（順序依實驗資料夾的 state.json；參數推定） | §2 的 `stylo_v3_846k_*`、v12 Stage-1／Stage-2 的所有支柱（§3）、`s31_locked_qa_ebbp.json` | Mac CPU 4 執行緒；rerank 1,009 s（`rerank_k50a.log`），其他階段待查 |
| 同上 `stylo_v3_fused_k50a_val_scores.npz`（`s31/s32_pre_stage3`） | `train/late_fusion/late_fuse_hsl3.py --stage lock_s31`（鎖定 `w_abs`） | 同上 | 同上 | 同上 | 同上 |
| 同上 `rerank_s31_locked_k50a.json` | `late_fuse_hsl3.py`（s31 parity 參考） | 同上 | 同上 | 同上 | 同上 |
| `.bot/artifacts/exp-bp-grid/cache_sqq.npz` | `train/late_fusion/run_lock.sh`（`--sqq npz:`：s31 鎖定時 QA-ebBP 用的候選間相似度） | [`upstream/exp-bp-grid/build_cache.py`](upstream/exp-bp-grid/build_cache.py) | `python build_cache.py`（放在 `.bot/artifacts/exp-bp-grid/` 下執行，沒有參數；`build_cache.log`） | `cache_sqq.npz`：joint-emb 支柱嵌入（`ValAssets`）、`exp-stylometry-v2/stylo_v2_embs.npz`；同一支程式另寫 `cache_scores.npz`（讀 `stylo_v2_val_scores.npz`、GBDT 重排分數、`s3{1,2}_v11_s1_stage1_score.npy`），最終流程沒有用到 | CPU 2 執行緒，56 s |
| `.bot/artifacts/exp-query-aware-ebbp/s31_locked_qa_ebbp.json` | `late_fuse_hsl3.py`（鎖定時的 Stage-3 設定）；v12 step3–5、v13 | [`upstream/exp-query-aware-ebbp/.../step1_build_and_audit_sqq.py`](upstream/exp-query-aware-ebbp/player_id/query_aware_ebbp/step1_build_and_audit_sqq.py) → [`step2_s31_lock.py`](upstream/exp-query-aware-ebbp/player_id/query_aware_ebbp/step2_s31_lock.py)（模組 `common_qa.py`、`qa_ebbp.py` 在 `worktrees/`） | `python -u player_id/query_aware_ebbp/step1_build_and_audit_sqq.py`；`python -u player_id/query_aware_ebbp/step2_s31_lock.py`（都沒有參數；推定） | s31 的 smooth 矩陣（`smooth_rerank_val_logits.npz`）與 king 矩陣（`gbdt_rerank_val_logits.npz`）、`stylo_v2_val_scores.npz`、v11 Stage-1 分數、clean_sub 驗證池 | CPU 2 執行緒（實驗報告）；時間待查 |
| `.bot/artifacts/exp-v12-ultra/sub_v12_ultra_slot5.csv` | `late_fuse_hsl3.py` 匯出（pool 1 的 800 列與列順序原樣複製） | [`worktrees/exp-v12-ultra/player_id/v12_ultra/step5_export_and_audit_csv.py`](worktrees/exp-v12-ultra/player_id/v12_ultra/step5_export_and_audit_csv.py)（step1–4 也在 `worktrees/`） | `python -u player_id/v12_ultra/step{1..5}_*.py`（推定） | pool 1：`exp-v11-fusion/submission_player_d3_hsl_v11_s1.csv`（§3，必須逐列相同）；pool 2：v12 Stage-1／2／3 | 待查 |
| `work/.cache/val_clean600/clean_sub_s31.npz`、`clean_sub_s32.npz` | `late_fuse_hsl3.py` 的評估器（s31 鎖定、s32 檢查） | [`worktrees/exp-val-clean600/player_id/val_clean600/evaluator.py`](worktrees/exp-val-clean600/player_id/val_clean600/evaluator.py)（缺檔時自動重建，數秒） | 不需另外執行 | `.worktrees/exp-rerank/.cache_data/cache31.npz`、`cache32.npz`（§5） | CPU |
| `ext/lz/test_base35_joint1610.npz`（`gids`、`F_tgt`／`F_opp` [14,200 × 805]、`nply_t`、`nply_o`） | [`external/leelazero/build_lz_features.py`](../../external/leelazero/build_lz_features.py) → `runs/HSL3/cache/lzt_{own,opp}.npy` → 14 個 LZ35 家族 HSL3 模型 | [`upstream/g4-base35-deploy/player_id/teachers_deploy/annotate_test_base35.py`](upstream/g4-base35-deploy/player_id/teachers_deploy/annotate_test_base35.py)（呼叫 [`base35_extractor.py`](upstream/g4-base35-deploy/player_id/teachers_deploy/base35_extractor.py)：逐位元重寫 strength_predict 的 annotate＋aggregate，不 import [`external/strength_predict/`](../../external/strength_predict/)；只用它的 teacher 登錄檔） | 見表下 | `data/proc/test.pkl`（pool 2 的 14,200 盤，兩方都標注）、35 個 Leela Zero teacher 權重（`ext/strength_predict-artifacts/models/<teachers.json 的 file 欄>`）、teacher 登錄檔 | RTX 5060 Laptop；602.6 局面/s，15 個分片合計 5,248 s（87.5 分鐘），torch 峰值 VRAM 1.5 GB（G4 實驗報告） |

`test_base35_joint1610.npz` 的指令（`run_g4_pipeline.sh` 的 STEP 3；合併檔在評分前寫出，評分那段需要 STEP 2 的模型，只要這個檔案時可以在合併後停下）：

```bash
U=train/team_v13/upstream
AICUP_GO_ROOT=<工作根目錄> \
PLAYER_ID_SRC=$U/our_early/src HSL_CODE=$U/player_id_base/player_id/humansl PILOT_CODE=$U/g4-base35-deploy/player_id/teachers_pilot \
TEACHERS_JSON=external/strength_predict/assets/teachers.json G4_OUT_DIR=<工作根目錄>/runs/G4_deploy \
G4_THREADS=2 G4_TEST_FP16=1 G4_TEST_BATCH=512 G4_SHARD_GAMES=1000 G4_CHUNK_GAMES=50 \
python -u $U/g4-base35-deploy/player_id/teachers_deploy/annotate_test_base35.py
# -> runs/G4_deploy/test_base35_joint1610.npz（比賽時再放到 ext/lz/）
```

## 2. v13 讀的檔案（產生 `stylo_v3_fused_k50a_*`）

| 成果檔 | 誰讀 | 產生程式 | 指令 | 主要輸入 | 硬體／時間 |
|---|---|---|---|---|---|
| `.bot/artifacts/exp-stylov3-846k/stylo_v3_846k_{val,test}_scores.npz`、`stylo_v3_846k_embs.npz` | v13 `step_fuse_s31.py` | [`upstream/exp-stylov3-846k/player_id/stylov3/pipeline_v3.py`](upstream/exp-stylov3-846k/player_id/stylov3/pipeline_v3.py)、[`engine_v3.py`](upstream/exp-stylov3-846k/player_id/stylov3/engine_v3.py) | `python -u player_id/stylov3/pipeline_v3.py --mode full_846k`（`full_846k.log`） | `work/.cache/exp-stylometry/data/proc`（= 我們的 `data/proc`）、v12 Stage-1 | Mac CPU 4 個 worker，1,049 s |
| v12 Stage-1／2 的支柱與設定 | v13 透過 `common_v12` 重算 | 見 §3 | | | |

## 3. v12（與 v13 共用）Stage-1／Stage-2 讀的支柱

「誰讀」：v12 step1–3 與 v13 `step_fuse_s31.py` 都透過 [`worktrees/exp-v12-ultra/player_id/v12_ultra/common_v12.py`](worktrees/exp-v12-ultra/player_id/v12_ultra/common_v12.py)（再經 `common_v11`、`common_v10`、`common_joint`、`features_v11p`）讀這些檔案；有不同讀者的另外註明。

| 成果檔（`.bot/artifacts/` 底下） | 產生程式（`upstream/` 底下） | 指令 | 主要輸入 | 硬體／時間 |
|---|---|---|---|---|
| `exp-g2a-scale-s1/g2a_s1_{val,test}_{scores,embs}.npz`（KataGo b18 trunk 特徵的 4 個家族，Stage 1：200k 盤） | `exp-g2a-scale-s1/player_id/katago_rich/`：`prepare_g2a_s1_data.py` → `run_colab_g2a_s1.sh`（`fast_katago.c` 編譯、`build_fast_kgpy.py`、`extract_g2a_s1.py --mode extract`）→ `watch_and_train.sh`（`train_g2a_s1.py`）→ `score_g2a_s1.py`（用 `eval_v6_paired.py` 的函式） | `python prepare_g2a_s1_data.py`；Colab 上 `bash run_colab_g2a_s1.sh`、`bash watch_and_train.sh <PID>`（腳本內參數）；`python score_g2a_s1.py`（推定） | `data/proc` 的著手、KataGo v1.15.0 的 Python 程式（`python/`）與 `humanv0_config.json`、`b18c384nbt-humanv0.ckpt`（sha256 `84b23476…8b27`，KataGo v1.15.0 release） | Colab L4，182.2 分鐘（5.80–5.89 CCU）；評分在 Mac |
| `exp-g2a-scale-s2/g2a_s2_{val,test}_{embs,scores}.npz`（845,946 盤、5 家族 21 個模型） | `exp-g2a-scale-s2/player_id/katago_rich/`：`prepare_g2a_s2_data.py`、`preupload_s1_shards.py`、`run_colab_g2a_s2.sh`、`watch_and_train_s2.sh`（`train_g2a_s2.py --epochs 32 --steps_per_ep 450 --full_seeds 5 --mp_seeds 5 --inv_seeds 5 --pglu_seeds 3`）、`sync_and_verify_s2_shards.py`、`score_g2a_s2.py`；共用 S1 的 `extract_g2a_s1.py`、`build_fast_kgpy.py`、`fast_katago.c`、`score_g2a_s1.py`、`eval_v6_paired.py`（兩個分支的副本逐位元組相同，只放在 S1） | 同上，Colab 腳本內參數 | S1 分片＋65 個 S2 分片 | Colab L4，463.1 分鐘（14.97 CCU） |
| `exp-seqnet3/seqnet3_{val,test}_{scores,embs}.npz` | `exp-seqnet3/player_id/seqnet3/`：`run_all_seq3.sh`（`tests_seq3.py` 自檢 → `train_seq3.py` ×3：`ecapa_conf`／`colorinv_grl`／`bigru_attn`）→ `eval_seq3.py`；`features_seq3.py`、`models_seq3.py` | `AICUP_GO_ROOT=… bash run_all_seq3.sh`（腳本內參數：`--L 176 --epochs 16 --phase1_ep 3 --steps_per_ep 450 --P 64 --K 4 --lr 1.3e-3 …`）；`python eval_seq3.py --raw_dir …`（推定） | HumanSL 序列快取（§5） | RTX 5060 Laptop；時間待查 |
| `exp-tactical-seq/tactical_seq_{scores,embs}_f32.npz` | `exp-tactical-seq/player_id/tactical_seq/`：`extract_seq.py` → `train_tactical_seq.py`（`model_tactical_seq.py`）→ `eval_tactical_seq.py --embs …` | 推定（argparse 預設值） | `data/proc` 的著手；棋盤重播用 `worktrees/.../stylometry/board_engine.py` | Mac M4 CPU／MPS；測試 14,200 盤萃取 3.1 s，訓練時間待查 |
| `exp-g4-deploy/g4_{val,test}_{scores,embs}.npz`（LZ35 支柱） | `g4-base35-deploy/player_id/teachers_deploy/`：`run_g4_pipeline.sh` STEP 2 `train_g4_models.py`、STEP 3 `annotate_test_base35.py`（同 §1）；import `teachers_pilot/run_pilot.py`、`run_color_pilot.py` | `AICUP_GO_ROOT=… bash run_g4_pipeline.sh`（腳本把程式放在暫存目錄 `/tmp/g4_deploy/` 執行；`G4_EPOCHS=30`、`G4_SEEDS=0,1,2`） | 本隊資料集 `features/v2_f35.parquet`、`v2_f35_opponent.parquet`、`seqH_big_v2.npz`、`f_s*.npz`（§5）、35 個 teacher 權重 | RTX 5060 Laptop；測試標注 87.5 分鐘，訓練時間待查 |
| `work/.cache/exp-stylometry-full/stylo_embs_full.npz`、`scores_{sparse,tac,svd_local,svd_midinv,svd_joseki,mlp}_full.npz`；`exp-stylometry-full/v8_stylo_results.json` | [`worktrees/scale-stylometry-v8/player_id/stylometry/scale_full.py`](worktrees/scale-stylometry-v8/player_id/stylometry/scale_full.py)、`fuse_v8_stylo.py`（都已在 `worktrees/`）；前置 pilot 特徵 [`upstream/exp-stylometry/player_id/stylometry/extract_features.py`](upstream/exp-stylometry/player_id/stylometry/extract_features.py) | `extract_features.py --cache_root work/.cache/exp-stylometry --out_dir work/.cache/exp-stylometry/stylo_feats`（docstring）；`scale_full.py --stage extract1`、`extract2`、`sparse`、`tac`、`svd --block local|midinv|joseki`、`mlp_train --mlp_kind full|inv`、`mlp_score`；`fuse_v8_stylo.py` | `data/proc`、`test_assets/test.pkl`（= 我們的 `test.pkl`）、`test_assets/mlp_f2_v2.pt`（§5 的 HumanSL MLP） | Mac CPU＋MPS；時間待查 |
| `exp-stylometry-v2/stylo_v2_embs.npz`、`stylo_v2_{val,test}_scores.npz`、`s31_selected_recipe.json` | `exp-stylometry-v2/player_id/stylometry_v2/`：`run_extract_and_score.py --stage all`（`dna_engine.py`、`common_v2.py`）→ `run_eval_s31_s32.py --phase s31`（配方）→ `run_test_export_and_audit.py` | 推定（argparse 選項） | `data/proc`、Stage-1 支柱（R1_6P） | Mac CPU 2 執行緒；時間待查 |
| `exp-joint-emb/joint_emb_test_scores.npz`（只讀 ids 與 `joint_bc`）、`joint_emb_val_scores.npz`（smooth 重排的輸入） | `exp-joint-emb/player_id/joint_emb/`：`run_step1_s31_lock.py`（`selected_recipe.json`）→ `run_step2_exact_parity.py`（val 分數）→ `run_step3_test_and_export.py` | `python -u run_step{1,2,3}_*.py`（沒有參數；推定） | 支柱嵌入、v11 Stage-1 分數；step1／step3 另讀 GBDT 重排分數做參考比較 | Mac CPU 2 執行緒；時間待查 |
| `exp-v9-fusion/g3_modeB_val_logits.npz`、`test_g3_logits_v6_and_v8hub.npz`（G3 Tier-1 重排器分數） | `fuse-v9-stylo-g3/player_id/fusion_v9/`：`step3_modeB_extract.py --split s31|s32|merge`、`step5_parity_and_test_infer.py --stage test`、`g3_mac_infer.py`；被 import 的 `step1_parity_and_modeA.py`、`step4_eval_all_modes.py` | 推定（argparse 選項） | G3 Tier-1 模型 `tier1_set2set_5seed.pt`（下一列）、v8 支柱 | Mac MPS／CPU；時間待查 |
| G3 Tier-1 模型 `.bot/artifacts/exp-g3-cross-rerank/tier1_set2set_5seed.pt` | `exp-g3-cross-rerank/player_id/cross_rerank/`：`train_oof_encoders.py`（OOF 編碼器）→ `chain_tier1.sh`（`run_tier1_pipeline.py --pools_per_fold 16 --epochs 18 --vram_gb 3.8 --threads 4`）；`episode_builder.py`、`reranker_model.py`、`v6_baseline.py` | `AICUP_GO_ROOT=… bash chain_tier1.sh <OOF_PID>`；`train_oof_encoders.py` 的參數待查 | HumanSL 序列模型、A／D（§5） | RTX 5060 Laptop；每個 seed 約 83 s（實驗報告） |
| `exp-v10-fusion/v10_selected_recipe.json`、`s31_stage1_summary.json`、`s31_stage1_cache.npz`、`s32_v10_score.npy` | `exp-fuse-v10-mega/player_id/fusion_v10/`：`step1a_stage1_cache.py` → `step1e_final_s31_selection.py`（import `step1b_stage2_stage3_s31.py`）→ `step2_frozen_s32_deploy_and_csv.py --stage val` | `python -u step1a_stage1_cache.py`；`python -u step1e_final_s31_selection.py`；`python -u step2_frozen_s32_deploy_and_csv.py --stage val`（實驗報告） | stylometry full、G4、tactical-seq、v9 G3 logits、G3-T2 logits | Mac M4 CPU 2 執行緒；時間待查 |
| `exp-g3-tier2/g3_t2_{val,test}_logits.npz`、`shortlists_v8_v10.npz` | `exp-g3-tier2/player_id/cross_rerank_t2/`：`prep_pack_for_remote.py`（打包 stylometry 特徵）、`build_shortlists_v8_v10.py` → `run_step1_oof.sh`（`train_oof_v6.py`、`train_oof_stylo_and_g4.py`）→ `chain_tier2.sh`（`run_tier2_pipeline.py --K 30 --pools_per_fold 16 --epochs 18 --seeds 0,1,2,3,4 --bs 48 --vram_gb 4.5 --threads 2`）；`episode_builder_t2.py`、`reranker_model_t2.py`；import v9 的 `step1`／`step4` | 腳本內參數 | stylometry full、G4、v8／v10 分數、HumanSL 序列模型 | RTX 5060 Laptop；時間待查 |
| `exp-v11-fusion/v11_s1_selected_recipe.json`、`{s31,s32,pub2,priv2}_v11_s1_stage1_score.npy`、`{s31,s32,pub2,priv2}_v11_s1_score.npy`、`submission_player_d3_hsl_v11_s1.csv` | `exp-fuse-v11/player_id/fusion_v11/`：`step0_and_step1_s31.py` → `step2_stage2_stage3_s31.py` → `step3a_layer2_v11_eval.py`（結果只寫進報告，但 step3b 會讀它的 JSON）→ `step3b_frozen_l1_test_csv.py` | `python -u step0_and_step1_s31.py`、`step2_…`、`step3a_…`、`step3b_…`（推定） | v10、G4、tactical-seq、G2-A S1、v9／G3-T2 logits、`.cache_data`（§5）；**pool 1 答案** = `sub_d3_alarge_{pub,priv}_score.npy` 上的一對一匈牙利指派（與 v9、v10 逐列相同） | Mac CPU 2 執行緒；時間待查 |
| `exp-gbdt-rerank/gbdt_rerank_val_logits.npz`（king 矩陣） | QA-ebBP 鎖定（`common_qa.load_val_score_matrices`）、smooth 重排的輸入；`exp-gbdt-rerank/player_id/gbdt_rerank/`：`step1_build_and_audit.py` → `lgbm_runner.py --mode ablation|models`、`torch_runner.py` → `eval_s31.py --mode ablation|select` → `step3_frozen_eval.py`；`features.py`、`common_rerank.py` | 推定（argparse 選項） | v11 Stage-1／2、v9／G3-T2 logits、支柱分數 | 待查 |
| `exp-set-transformer-rerank/smooth_rerank_val_logits.npz`（smooth 矩陣） | QA-ebBP 鎖定；`exp-set-transformer-rerank/player_id/set_transformer_rerank/`：`step0_build_pack.py` → `step1_train_families.py` → `step1b_s31_simplex_lock.py` → `step2_frozen_s32_eval.py`；`common_str.py`（`models.py`、`trainer.py`、`simplex_blend.py` 在 `worktrees/`） | 推定 | `exp-v11-plus-rerank/feature_parity_audit.json`（下一列）、joint-emb val 分數、StyloV2、GBDT、v9／G3-T2 logits | Mac CPU；兩次執行 1,043 s、1,239 s（實驗 state.json） |
| `exp-v11-plus-rerank/feature_parity_audit.json`（Top-30 特徵的漂移篩選） | smooth 重排 `step0_build_pack.py`；`exp-v11-plus-rerank/player_id/v11_plus_rerank/step0_step1_build_and_audit.py`（`common_v11p.py`、`features_v11p.py` 在 `worktrees/`） | 推定 | v11 Stage-1／2、支柱分數 | 待查 |
| `.worktrees/exp-rerank/.cache_data/track2_feats.npz` | v12 step1–2、評估器 | [`worktrees/exp-rerank/player_id/rerank/exp2_set2set_color.py`](worktrees/exp-rerank/player_id/rerank/exp2_set2set_color.py)（已在 `worktrees/`） | 推定 | `.cache_data`（§5） | 待查 |

## 4. 只用於稽核或報告的檔案（沒收產生程式）

| 檔案 | 用途 |
|---|---|
| `exp-stylov3-846k/v13_s31_temp_calibration.json`、`sub_v13_stylov3_slot1.csv`、`v13_frozen_s32_acceptance.json`、`_tmp_v3_sqq.npz` | Route A 的選用比對（產生程式 `step_v13_calibrate_and_export.py`、`step_accept_s32.py` 已在 `worktrees/`） |
| `exp-stage3-uot-bp/sub_v11_plus_slot4.csv`、`exp-v11-fusion/{pub2,priv2}_v11_s1_final.npy` | 翻轉統計、分布健康檢查 |
| `exp-stylometry/data/proc/meta.npz`（= 我們的 `data/proc/meta.npz`） | v13 的診斷切面（段位） |
| `work/.cache/val_clean600/clean_full600*`、`clean_full520_g4*`、`l2_s31_fit_params.json` 與其輸入 `dbg.npz`、`dbg_Xval.npz`、`D_fuse_weights.pkl`、`vec_*.npz` | Layer-2 報告數字（評估器在缺檔時自動重建；`D_fuse_weights.pkl` 由 `our_early/src/fuse_d.py` 產生） |

## 5. `.cache_data`：我們自己的早期程式（`upstream/our_early/`）

v13 的 `.worktrees/exp-rerank/.cache_data/` 與 `.worktrees/v7-submit/.cache_data/test/` 是這些程式的輸出（比賽時用我們機器上的檔案替代，見 `LOCAL_SUBSTITUTES.json` 的做法，[make_root.py](make_root.py) `--local-fill`）。

| 檔案 | 產生程式 | 指令 | 主要輸入 | 硬體／時間 |
|---|---|---|---|---|
| `meta.npz`、`offs.npy`、`val.pkl`、`test.pkl` | 等價程式在 [`aicup_go/prepare/`](../../aicup_go/prepare/)（`train_arrays`、`val_split`、`test_bundle`；原 `src/prep.py`、`make_val.py`、`testdata.py`，等價測試見 `tests/README.md`） | `retrain.sh` S1 | 官方資料 | CPU |
| `emb/seqH_big_v2.npz`、`test_assets/mlp_f2_v2.pt`、`emb/mlp_f2_v2.npz` | `our_early/runs/HSL_final/train_models.sh`（`seq_h.py`、`mlp_emb.py`） | `seq_h.py runs/HSL_final/seqH_big_v2.npz --d 192 --layers 6 --heads 6 --emb 192 --epochs 20 --save …`；`mlp_emb.py gf2_target.npz runs/HSL_final/mlp_f2_v2.npz --save …`（腳本內） | `gf2_target.npz`、訓練棋局的 HumanSL shard | RTX 5060 Laptop；時間待查 |
| `test/gf2_target.npz`、`test/test_gf2.npz` | `our_early/runs/HSL_final/gfeat2.py`（import `gfeat.py`）；測試盤用 `worktrees/v7-submit/player_id/humansl/hsl_infer.py --mode gf` | `gfeat2.py target gf2_target.npz`（docstring）；測試盤推定 | 本隊資料集 `humansl10_target`（產生方式見 [external/README.md](../../external/README.md)）；pool-2 測試盤的 HumanSL 標注（`external/humansl/`） | CPU |
| `emb/f_s0.npz`、`f_s1.npz`、`f_s2.npz`、`f_s3mn.npz`（v5 序列模型）與 `.pt` | `our_early/runs/HSL_v5/code/v5_final.sh`（`seq_h2.py`；`seq_net.py` 在 `worktrees/v7-submit/`） | `bash v5_final.sh f_s0 "<args>" …`；每個模型的參數待查（log 沒有記錄指令） | HumanSL 序列快取 | RTX 5060 Laptop；時間待查 |
| `test/seq_emb/f_s*_test_fp32.npz` | [`worktrees/v7-submit/player_id/humansl/hsl_submit_v7.py`](worktrees/v7-submit/player_id/humansl/hsl_submit_v7.py)（已在 `worktrees/`） | 推定 | `f_s*.pt`、測試盤 HumanSL 標注 | GPU |
| `emb/valemb_A_large.npz` | `our_early/runs/HSL_env/embed_val.py` | `embed_val.py A_large runs/HSL_feats/valemb_A_large.npz`（推定，依 usage） | A_large 模型 | CUDA |
| A_large 模型 `runs/A_large/`、`test/test_out.npz` | `our_early/src/run_a_large.sh`（`train_a2.py`、`model_a.py`）；step 97,958 起改用 `run_a_large_fast.sh`（`train_a3.py`、`model_a_fast.py`，同樣超參數，`log/A_large.log`）；`infer_a.py A_large` → `test_out.npz` | 腳本內參數（`--d 384 --layers 10 --bs 72 --lr 5e-4 --minutes 600`） | `data/proc` | RTX 5060 Laptop；訓練預算 600 分鐘 |
| `sub/sub_d1_{pub,priv,pub2,priv2}_score.npy`（D 指紋） | `our_early/src/d_submit.py d1`；前置 `feat_d.py 24`（在 [`worktrees/exp-rerank/player_id/feat_d.py`](worktrees/exp-rerank/player_id/feat_d.py)）、`fuse_d.py`、`rank_d.py` | 依程式庫 `docs/player-id.md` 的命令（推定） | `data/proc`、官方測試 CSV | CPU |
| `sub/sub_d3_alarge_{pub,priv,pub2,priv2}_score.npy`（= z(D) + z(A_large)；**pool 1 最終答案的來源**） | `our_early/src/make_sub_id.py` | `make_sub_id.py d3_alarge A_large 1.0 1.0`（推定：程式庫文件寫 `d3`，檔名是 `d3_alarge`） | `sub_d1_*`、`A_large/test_out.npz` | CPU |
| `cache31.npz`、`cache32.npz`（偽測試池的 D、A、PLDA、MLP 分數矩陣；`ans`、`sizes`） | `our_early/runs/HSL_fuse/fuse_prep.py`，題目傾印由 `our_early/runs/HSL_env/protocol2.py` 產生；題庫由 `player_id_base/player_id/humansl/seqx_eval.py` 的 `build_pools`（種子 31／32） | `fuse_prep.py runs/HSL_fuse/cache31.npz 31`；seed 32 先 `protocol2.py --seed 32` 再 `fuse_prep.py … 32 <dump>`（docstring） | 上面各模型的嵌入與分數 | CPU |
| `plda_val.npz`（`ZG`、`Sw`、`Sb`、`mu0`） | **找不到** | — | — | — |
| `split_seed{31,32}.npz` | `worktrees/exp-rerank/player_id/rerank/harness.py`（缺檔時自動重建） | 不需另外執行 | `cache3x.npz`、`emb/f_s*.npz` | CPU 數分鐘 |

## 6. 找不到、不確定、沒有重跑

- **沒有重跑**：上面所有階段都沒有在本 repo 重跑；也沒有做新舊程式的等價測試（輸入是數十 GB 的中間檔，而且多數訓練在 GPU 上，不會逐位元組相同）。
- **找不到**：`plda_val.npz` 的產生程式；`train_oof_encoders.py`（G3 Tier-1）與 v5 序列模型（`f_s*`）的實際參數。
- **推定**：表中標「推定」的指令來自 argparse 選項、docstring 或程式庫文件，不是執行紀錄。
- `A_large` 的 checkpoint：前段由 `train_a2.py`、step 97,958 之後由 `train_a3.py` 續跑（`log/A_large.log`）。
- `exp-g2a-scale-s2` 的 `parity100_g2a_s2.py`（Colab 腳本的 STEP 0 閘門）沒有收：它只比對 100 盤，輸出不被讀；要照原腳本跑時，`run_colab_g2a_s2.sh` 的 STEP 0 需要它（在程式庫的同一個資料夾）。`chain_tier1.sh` 最後呼叫的 `verify_test_ready.py`（只量時間）也沒有收。
- Colab／遠端腳本裡的 `/tmp/...` 是遠端 VM 的暫存目錄，原樣保留。

## 7. 上游程式需要、但 `requirements.txt` 沒列的套件

| 套件／模組 | 用在 |
|---|---|
| `scikit-learn` | G3 Tier-1／Tier-2 的 `episode_builder*.py`、`player_id_base/player_id/idkit.py`、`our_early/src/fuse_d.py`、`rank_d.py` |
| `lightgbm` | `our_early/src/rank_d.py`；`exp-gbdt-rerank/lgbm_runner.py` |
| `Cython`、`setuptools` | `exp-g2a-scale-s1/.../build_fast_kgpy.py`（編譯 KataGo Python 棋盤） |
| KataGo v1.15.0 原始碼的 `python/` 模組（`board`、`features`、`gamestate`、`load_model`、`sgfmetadata`）與 `humanv0_config.json` | G2-A 萃取（不是 pip 套件；來源 KataGo v1.15.0 release 的原始碼） |
| C 編譯器（`gcc`） | `fast_katago.c`（`gcc -O3 -march=native -shared -fPIC`） |
| `pyarrow`、`numba`、`torch`、`scipy`、`pandas` | 已在 `requirements.txt` |

## 8. 改動紀錄（只改路徑與個人資訊）

行號是改動後檔案的行號（改動沒有增減行數）。原檔 sha256 見 `upstream/SHA256SUMS_original.txt`。

| 檔案（`upstream/` 底下） | 行 | 改動 |
|---|---|---|
| `exp-g2a-scale-s1/player_id/katago_rich/prepare_g2a_s1_data.py` | 4 | docstring 的主機名稱 → 「the RTX 5060 workstation」 |
| 同上 | 133、134 | `--repo_root`、`--out_dir` 預設值：個人電腦的絕對路徑 → `TEAM_CODE_ROOT`（預設 `.`）、`$TEAM_CODE_ROOT/.cache_data/g2a_full` |
| `exp-g2a-scale-s2/player_id/katago_rich/preupload_s1_shards.py` | 4 | docstring 的絕對路徑 → `$TEAM_CODE_ROOT/.cache_data/g2a_full/shards/` |
| 同上 | 40、41 | `--colab_bin` 預設值：家目錄下的執行檔路徑 → `COLAB_BIN`（預設 `colab`）；`--local_s1_dir` → `$TEAM_CODE_ROOT/.cache_data/g2a_full/shards` |
| `exp-g2a-scale-s2/player_id/katago_rich/sync_and_verify_s2_shards.py` | 6 | docstring 的絕對路徑 → `$TEAM_CODE_ROOT/...` |
| 同上 | 78、80–83 | `--colab_bin` → `COLAB_BIN`；`--local_dir`、`--manifest`、`--rem_gids`、`--val_pkl` 預設值 → `TEAM_CODE_ROOT` 底下同樣的相對路徑 |
| `exp-g2a-scale-s2/player_id/katago_rich/prepare_g2a_s2_data.py` | 6、42、43 | docstring 與 `--repo_root`、`--g2a_root` 預設值 → `TEAM_CODE_ROOT` |
| `exp-g3-cross-rerank/player_id/cross_rerank/chain_tier1.sh` | 2 | 註解的主機名稱 → 「the RTX 5060 workstation」 |
| 同上 | 31–35 | `AICUP_GO_ROOT` 由寫死的家目錄路徑改成必須由外部給定（`${AICUP_GO_ROOT:?}`）；`PLAYER_ID_SRC`、`HSL_DIR`、`HSL_FINAL_DIR`、`PY` 改成 `$AICUP_GO_ROOT/...` |
| `exp-g3-tier2/player_id/cross_rerank_t2/chain_tier2.sh` | 2、10–13、15 | 同上（註解主機名稱；`AICUP_GO_ROOT`、`PLAYER_ID_SRC`、`HSL_DIR`、`HSL_FINAL_DIR`、`PY`） |
| `exp-g3-tier2/player_id/cross_rerank_t2/run_step1_oof.sh` | 6–10、12 | 同上（另含 `PYLIB`） |
| `exp-g3-tier2/player_id/cross_rerank_t2/run_step2_tier2.sh` | 6–9、11 | 同上 |
| `exp-g3-tier2/player_id/cross_rerank_t2/run_tier2_pipeline.py`、`train_oof_v6.py`、`train_oof_stylo_and_g4.py` | 2 | docstring 的主機名稱 → 「RTX 5060 workstation」 |
| `exp-g3-tier2/player_id/cross_rerank_t2/prep_pack_for_remote.py` | — | **改了檔名**：原檔名以 `prep_pack_for_` 開頭、後接主機名稱，改成 `prep_pack_for_remote.py`（沒有其他程式 import 它） |
| 同上 | 3、6、65 | docstring／註解的主機名稱 → 「the RTX 5060 workstation」 |
| 同上 | 18 | `REPO`：個人電腦的絕對路徑 → `TEAM_CODE_ROOT`（預設 `.`） |
| `exp-seqnet3/player_id/seqnet3/features_seq3.py` | 5 | docstring 的主機名稱 → 「the RTX 5060 workstation」 |
| `exp-seqnet3/player_id/seqnet3/run_all_seq3.sh` | 7、13 | `PY`、`--check_data_root` 的家目錄絕對路徑 → `$AICUP_GO_ROOT`（必須由外部給定） |
| `exp-seqnet3/player_id/seqnet3/train_seq3.py` | 240 | `--root` 預設值：家目錄絕對路徑 → `AICUP_GO_ROOT`（預設 `.`） |
| `fuse-v9-stylo-g3/player_id/fusion_v9/step3_modeB_extract.py` | 4 | docstring 的主機名稱 → 「the RTX 5060 workstation」 |
| `fuse-v9-stylo-g3/player_id/fusion_v9/step5_parity_and_test_infer.py` | 219 | 記錄訊息裡的主機名稱 → 「remote GPU」（只影響印出的文字） |
| `fuse-v9-stylo-g3/player_id/fusion_v9/g3_mac_infer.py` | 2、9 | docstring 的主機名稱 → 「remote GPU」／「the RTX 5060 workstation」 |
| `fuse-v9-stylo-g3/player_id/fusion_v9/step1_parity_and_modeA.py` | 3 | docstring 的主機名稱 → 「remote GPU」 |
| `g4-base35-deploy/player_id/teachers_deploy/run_g4_pipeline.sh` | 4–6、10、22 | `AICUP_GO_ROOT` 必須由外部給定；`PYLIB`、`PLAYER_ID_SRC`、`G4_OUT_DIR`、`PY` 由家目錄絕對路徑改成 `$AICUP_GO_ROOT/...` |
| `g4-base35-deploy/player_id/teachers_deploy/train_g4_models.py` | 306 | `G4_OUT_DIR` 的預設值 → `$AICUP_GO_ROOT/runs/G4_deploy`（`AICUP_GO_ROOT` 預設 `.`） |
| `g4-base35-deploy/player_id/teachers_deploy/annotate_test_base35.py` | 209、212 | `AICUP_GO_ROOT` 預設值 → `.`；`G4_OUT_DIR` 預設值 → `$AICUP_GO_ROOT/runs/G4_deploy` |
| `g4-base35-deploy/player_id/teachers_pilot/run_pilot.py` | 6 | docstring 的主機名稱 → 「the RTX 5060 workstation」 |
| `g4-base35-deploy/player_id/teachers_pilot/run_color_pilot.py` | 11 | 同上 |
| `our_early/runs/HSL_final/train_models.sh` | 3 | `cd` 家目錄下的工作目錄 → `cd "$AICUP_GO_ROOT"`（必須由外部給定） |
| `our_early/src/run_a_large.sh` | 4 | 同上 |
| `our_early/src/run_a_large_fast.sh` | 5 | 同上 |
| `our_early/src/common.py` | 5 | `ROOT`：家目錄下的工作目錄 → `AICUP_GO_ROOT`（預設 `.`） |
| `our_early/src/prep.py` | 14 | 同上 |

其他檔案逐位元組等於原檔（sha256 相同）。
