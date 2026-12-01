#!/usr/bin/env bash
# Regenerate the Leela Zero (LZ35) per-game features of the team dataset from the official data, instead of downloading them
# (input of step S6, external/leelazero/build_lz_features.py):
#   $AICUP_GO_ROOT/ext/lz/games_meta.parquet       game order / meta of the strength_predict package (1,010,000 games)
#   $AICUP_GO_ROOT/ext/lz/v2_f35.parquet           35 teachers x 23 statistics of the labelled player's moves (SGF colour label)
#   $AICUP_GO_ROOT/ext/lz/v2_f35_opponent.parquet  the same for the other colour
# with the strength_predict package of external/strength_predict (team code; README.md there):
#   prep     official CSVs -> work/cache/{games_acts.npy, games_off.npy, games_meta.parquet}                  CPU
#   fetch    the 35 Leela Zero networks (base35) from zero.sjeng.org, sha256 checked (assets/teachers.json)          network
#   (weights go to ext/strength_predict-artifacts/models/, the layout of the team dataset's models/ folder; the G4 producer of
#   test_base35_joint1610.npz reads them there too)
#   ann      annotate base35, labelled side (FP32, TF32 off) -> work/annotations/base35                         GPU
#   agg      aggregate f35 -> work/features/v2_f35.parquet                                                       CPU
#   oppann   opponent view of the cache (opponent_cache.py) + annotate base35 -> work/annotations/base35_opp        GPU
#   oppagg   aggregate f35 -> work/features/v2_f35_opponent.parquet                                              CPU
#   place    copy the three files to ext/lz/
# The fourth LZ35 input, ext/lz/test_base35_joint1610.npz (the same 805 numbers for the 14,200 pool-2 identification games), comes from
# the v13 G4 stage: see train/team_v13/UPSTREAM.md.
# Size of the original run (team notes): annotations 31,568 chunks / 45 GB per side, v2_f35 about 3.4 GB; it was spread over several GPUs
# and its GPU time was not recorded.  Annotation is resumable (existing chunks are skipped) and can be split over GPUs with
# ANN_ARGS="--shards N --shard i" (one process per GPU, same --out).
# usage: AICUP_GO_ROOT=/path/to/workdir [DEVICE=cuda:0] [ANN_ARGS=...] [AGG_PROCS=8] bash external/strength_predict/regenerate.sh [STEP ...]
#        (default: all steps in the order above; the official CSVs are expected where scripts/retrain.sh S1 puts them)
set -euo pipefail; source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"; cd "$AICUP_GO_ROOT"
STEPS="${*:-prep fetch ann agg oppann oppagg place}"; on() { [[ " $STEPS " == *" $1 "* ]]; }
SP="$REPO/external/strength_predict"; export PYTHONPATH="$SP${PYTHONPATH:+:$PYTHONPATH}"
W=ext/strength_predict_work; M=ext/strength_predict-artifacts/models; DEV="${DEVICE:-cuda:0}"; real_dir $W; real_dir ext/lz
on prep && { [ -f $W/cache/games_meta.parquet ] || $PY -m strength_predict.prep --train-dir data/raw/training --test-dir data/tests --out $W/cache; }
on fetch && $PY -m strength_predict.assets fetch --dest $M --only base35
on ann && $PY -m strength_predict.annotate --cache $W/cache --models-dir $M --set base35 --out $W/annotations/base35 --device $DEV ${ANN_ARGS:-}
on agg && { [ -f $W/features/v2_f35.parquet ] || $PY -m strength_predict.aggregate --ann $W/annotations/base35 --teachers-set f35 --out $W/features/v2_f35.parquet --procs ${AGG_PROCS:-8}; }
if on oppann; then
  [ -f $W/cache_opp/games_meta.parquet ] || $PY "$SP/opponent_cache.py" $W/cache $W/cache_opp
  $PY -m strength_predict.annotate --cache $W/cache_opp --models-dir $M --set base35 --out $W/annotations/base35_opp --device $DEV ${ANN_ARGS:-}
fi
on oppagg && { [ -f $W/features/v2_f35_opponent.parquet ] || $PY -m strength_predict.aggregate --ann $W/annotations/base35_opp --teachers-set f35 --out $W/features/v2_f35_opponent.parquet --procs ${AGG_PROCS:-8}; }
if on place; then
  cp $W/cache/games_meta.parquet ext/lz/games_meta.parquet
  cp $W/features/v2_f35.parquet $W/features/v2_f35_opponent.parquet ext/lz/
  ls -l ext/lz/
fi
log "strength_predict regenerate done: $STEPS"
