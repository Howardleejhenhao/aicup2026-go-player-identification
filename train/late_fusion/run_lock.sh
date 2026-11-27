#!/usr/bin/env bash
# Task 1 step S12: late fusion of an HSL3 head column into the v13 chain just before its Stage 3 (late_fuse_hsl3.py, CPU).
#   lock_s31    grid of 13 w x 8 temperatures on s31 only (v13 objective; ~20 min with 4 workers)  -> routeA/TAG/lock_s31.json
#   accept_s32  one frozen look at s32 (refuses to run twice for a TAG)                                 -> routeA/TAG/accept_s32.json
#   export      v13 QA-ebBP export (pool-1 rows + row order of the final file come from here)  -> routeA/TAG/sub_t1fuse_routeA_TAG.csv
#   check       soft-exclusivity scores on s31 / s32 (softex_check.py; log only)
# Inputs: runs/HSL3/scores/hd_TAG_{val,test}.npz, the shadow root runs/T1FUSE/root (train/team_v13/make_root.py) with the v13
# artifacts, runs/T1FUSE/art/.bot/artifacts/exp-bp-grid/cache_sqq.npz.  Logs: runs/T1FUSE/log_{lock,s32,export,softex}_TAG*.txt
# usage: bash train/late_fusion/run_lock.sh TAG [NWORKERS=4] [CPUSET=0-5]
#   LOCK_ARGS / S32_ARGS: extra late_fuse_hsl3.py arguments (smoke test: LOCK_ARGS="--w-grid 0.5,1.25 --passes 1" S32_ARGS=--export-on-nogo)
set -euo pipefail; source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"
TAG=$1; NW=${2:-4}; CS=${3:-0-5}; H="$AICUP_GO_ROOT/runs/HSL3/scores"; V=$H/hd_${TAG}_val.npz; T=$H/hd_${TAG}_test.npz
F="$REPO/train/late_fusion"; SQQ="npz:$AICUP_GO_ROOT/runs/T1FUSE/art/.bot/artifacts/exp-bp-grid/cache_sqq.npz"
mkdir -p "$AICUP_GO_ROOT/runs/T1FUSE"; cd "$AICUP_GO_ROOT/runs/T1FUSE"; export CUDA_VISIBLE_DEVICES=
FUSE_WORKERS=$NW taskset -c $CS $PY "$F/late_fuse_hsl3.py" --stage lock_s31 --tag $TAG --sqq "$SQQ" --hsl3-val $V --hsl3-test $T ${LOCK_ARGS:-} > log_lock_$TAG.txt 2>&1
$PY "$F/late_fuse_hsl3.py" --stage accept_s32 --tag $TAG --sqq "$SQQ" --hsl3-val $V --hsl3-test $T ${S32_ARGS:-} > log_s32_$TAG.txt 2>&1
$PY "$F/late_fuse_hsl3.py" --stage export --tag $TAG --sqq rebuild --hsl3-val $V --hsl3-test $T ${S32_ARGS:-} > log_export_$TAG.txt 2>&1
for s in 31 32; do LOCK_TAG=$TAG taskset -c $CS $PY "$F/softex_check.py" $s '[[1.5, 0.05, 1.0]]' > log_softex_${TAG}_s$s.txt 2>&1; done
tail -n 1 log_lock_$TAG.txt log_s32_$TAG.txt log_export_$TAG.txt log_softex_${TAG}_s31.txt log_softex_${TAG}_s32.txt
