#!/usr/bin/env bash
# Full retrain (player identification), steps in dependency order.  GPU training is not bit-reproducible: the result is close to,
# not identical with, the uploaded file (README 固定 v13 產物下重新訓練 HSL3).  Each step skips outputs that exist.
#   S1   official data -> data/proc (aicup_go.prepare: train_arrays, test_bundle, val_split)                                        CPU
#   S3   team HumanSL shards of the training games -> runs/HSL3/cache/shard{0..3} (TEAM-RESTRICTED download, or regenerated; external/humansl) CPU
#   S4   our KataGo HumanSL annotation of the 14,200 pool-2 test games -> runs/HSL3/cache/test_id2 (external/katago + external/humansl) GPU
#   S5   per-move shape codes -> runs/HSL3/extra_{train,test}.npz (aicup_go.prepare.shape_codes)                                      CPU
#   S6   move-only side caches nh_own / nh_opp + Leela Zero per-game vectors runs/HSL3/cache/lz* (external/leelazero; team files)     CPU
#   S8   66 HSL3 models (configs/task1_models.csv; train.hsl3_identifier.task1_models)                                                  GPU
#   S9   candidate heads of the 39 validated models (train.candidate_head.fit_model_heads)                                            CPU
#   S10  head columns hd_lz12x (validated) and hd_lz12 (+ all-player models) (train.candidate_head.build_column)                     CPU
#   S11  shadow root of the v13 chain (train/team_v13/make_root.py; v13 artifacts under runs/T1FUSE/art)              CPU
#   S12  fusion lock on s31, one s32 look, v13 export (train/late_fusion/run_lock.sh lz12x)                                     CPU
#   S13  final assembly with the NEW lock (inference.task1.assemble_submission --from-lock lz12x)                                    CPU
# Fixed inputs that no step here produces (docs/reproduce.md b.1): runs/HSL3/val_pools_s31_s32.pkl, the 19 hd_a19 heads + hd_a19_{summary,test},
# runs/T1FUSE/routeA/hd19/excl_lock.json (tau), the v13 artifacts, ext/lz/test_base35_joint1610.npz.
# TEAM_FEATURES=generate: S3 and S6 regenerate the team-dataset inputs from the official data instead of downloading them
#   (S3: external/humansl/regenerate_team_shards.sh, KataGo HumanSL, GPU; S6: external/strength_predict/regenerate.sh, Leela Zero, GPU;
#   S6 then also needs ext/lz/test_base35_joint1610.npz from the G4 producer, train/team_v13/UPSTREAM.md).  Default: download.
# usage: AICUP_GO_ROOT=/path/to/workdir bash scripts/retrain.sh [STEP ...]      (default: all steps; e.g. "S8 S9")
set -euo pipefail; source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; cd "$AICUP_GO_ROOT"
STEPS="${*:-S1 S3 S4 S5 S6 S8 S9 S10 S11 S12 S13}"; on() { [[ " $STEPS " == *" $1 "* ]]; }
mkdir -p runs/HSL3/log runs/HSL3/cache runs/T1FUSE
if on S1; then
  [ -f data/raw/training/train_6D.csv ] || tar -xJf data/raw/aicup2026_go_training_v1.1.tar.xz -C data/raw
  for z in id1 id2 rank; do [ -d data/tests_raw/x_$z ] || unzip -oq data/tests_raw/$z.zip -d data/tests_raw/x_$z; done
  mkdir -p data/tests; cp -n data/tests_raw/x_*/tests/*.csv data/tests/
  [ -f data/proc/meta.npz ] || $PY -m aicup_go.prepare.train_arrays --nproc $NPROC > runs/log_prep.txt 2>&1
  [ -f data/proc/test.pkl ] || $PY -m aicup_go.prepare.test_bundle > runs/log_test_bundle.txt 2>&1
  [ -f data/proc/val.pkl ] || $PY -m aicup_go.prepare.val_split > runs/log_val_split.txt 2>&1
fi
GEN=$([ "${TEAM_FEATURES:-download}" = generate ] && echo 1 || echo 0)
if on S3; then for s in shard0 shard1 shard2 shard3; do
  [ -f runs/HSL3/cache/${s}_x.npy ] && continue
  if [ $GEN = 1 ]; then bash "$REPO/external/humansl/regenerate_team_shards.sh" ${s#shard} > runs/HSL3/log/regenerate_$s.log 2>&1
  else $PY -m external.humansl.download_team_shards humansl10_target/$s/ > runs/HSL3/log/download_$s.log 2>&1; fi
  $PY -m external.humansl.build_cache ext/strength_predict-artifacts/humansl10_target/$s runs/HSL3/cache/$s --nproc $NPROC > runs/HSL3/log/build_$s.log 2>&1
  [ "${KEEP_PARTS:-0}" = 1 ] || [ $GEN = 1 ] || rm -rf ext/strength_predict-artifacts/humansl10_target/$s
done; fi
if on S4 && [ ! -f runs/HSL3/cache/test_id2_x.npy ]; then
  bash "$REPO/external/katago/download.sh"
  $PY -m external.humansl.pool2_games runs/HSL_final/test_id2_games.npy
  $PY -m external.humansl.annotate_shards test runs/HSL_final/test_id2_games.npy runs/HSL_final/test_raw ${ANN_ARGS:-}
  $PY -m external.humansl.to_shards runs/HSL_final/test_raw runs/HSL_final/test_parts --src test --games runs/HSL_final/test_id2_games.npy
  $PY -m external.humansl.build_cache runs/HSL_final/test_parts runs/HSL3/cache/test_id2 --nproc $NPROC
fi
if on S5; then for s in train test; do [ -f runs/HSL3/extra_$s.npz ] || $PY -m aicup_go.prepare.shape_codes $s --nproc $NPROC > runs/HSL3/log/extra_$s.log 2>&1; done; fi
if on S6; then
  for side in own opp; do [ -f runs/HSL3/cache/nh_${side}_t.npy ] || $PY -m aicup_go.prepare.move_caches train $side runs/HSL3/cache/nh_$side; done
  if [ $GEN = 1 ] && [ ! -f runs/HSL3/cache/lzt_opp.npy ]; then
    [ -f ext/lz/v2_f35_opponent.parquet ] || bash "$REPO/external/strength_predict/regenerate.sh" > runs/HSL3/log/lz_regenerate.log 2>&1
    [ -f ext/lz/test_base35_joint1610.npz ] || { echo "missing ext/lz/test_base35_joint1610.npz (G4 producer, train/team_v13/UPSTREAM.md)"; exit 1; }
  fi
  [ -f runs/HSL3/cache/lzt_opp.npy ] || $PY -m external.leelazero.build_lz_features > runs/HSL3/log/lz_build.log 2>&1
fi
on S8 && $PY -m train.hsl3_identifier.task1_models all
if on S9; then
  names=$(cfg task1_head_column.json '",".join(d["MUV"] + d["LZV"])')
  $PY -m train.candidate_head.fit_model_heads ${names//,/ } --threads ${THREADS:-6} > runs/HSL3/log/fit_model_heads.log 2>&1
fi
if on S10; then
  $PY -m train.candidate_head.build_column lz12x --validated-only > runs/T1FUSE/log_write_lz12x.txt 2>&1
  $PY -m train.candidate_head.build_column lz12 --val-from lz12x > runs/T1FUSE/log_write_lz12.txt 2>&1
fi
if on S11; then
  $PY "$REPO/train/team_v13/make_root.py" --code "$REPO/train/team_v13" --root runs/T1FUSE/root --art runs/T1FUSE/art --local-fill
  $PY "$REPO/train/team_v13/check_artifacts.py" --root runs/T1FUSE/root --route A | tail -n 12 || true
fi
on S12 && bash "$REPO/train/late_fusion/run_lock.sh" lz12x ${WORKERS:-4} ${CPUSET:-0-$((NPROC - 1))}
if on S13; then
  OUT=runs/T1FUSE/routeA/lz12sx_retrain/sub_t1fuse_routeA_lz12sx_retrain.csv
  $PY -m inference.task1.assemble_submission --from-lock lz12x --out $OUT
  $PY -m inference.task1.check_submission $OUT
fi
log "retrain done: $STEPS"
