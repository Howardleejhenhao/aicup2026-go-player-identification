#!/usr/bin/env bash
# Smoke test ("does every training step run") of the player-identification pipeline on a small subset of the real data.  NOT a retrain:
# 1-2 epochs; the printed scores mean nothing.  One GPU job at a time; every GPU process is capped at VRAM_GB.
#   HSL3 Muon / LZ (validated + all-player) train + test embedding -> candidate heads -> head column [-> fusion lock, FUSE=1]
# Roots (read only; the test works in a symlink overlay $SMOKE_ROOT/t1):
#   SMOKE_T1_SUBSET   subset root made by tests/smoke/make_subset.py from a full AICUP_GO_ROOT
#   SMOKE_T1_FULL     (FUSE=1 only) the full root with the v13 artifacts runs/T1FUSE/art
# usage: SMOKE_T1_SUBSET=... SMOKE_ROOT=/empty/dir [FUSE=1 SMOKE_T1_FULL=...] [VRAM_GB=2.3] [THREADS=6] [CPUSET=0-5] bash scripts/smoke_test.sh
set -euo pipefail; source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
VRAM=${VRAM_GB:-2.3}; THR=${THREADS:-6}; CS=${CPUSET:-0-5}; SM=${SMOKE_ROOT:?set SMOKE_ROOT}; mkdir -p "$SM/logs"
LOG=$SM/logs; RES=$LOG/summary.tsv; fails=0; export OMP_NUM_THREADS=$THR MKL_NUM_THREADS=$THR PYTHONDONTWRITEBYTECODE=1
step() {  # step NAME CMD...   (log $LOG/NAME.log; one line per step in summary.tsv)
  local n=$1 t=$SECONDS rc=0; shift; echo "$(date -u +%T) >>> $n"
  taskset -c $CS "$@" > "$LOG/$n.log" 2>&1 || rc=$?
  printf "%s\t%s\t%ss\t%s\n" "$n" "$([ $rc = 0 ] && echo PASS || echo "FAIL rc=$rc")" $((SECONDS - t)) "$(tail -n 1 "$LOG/$n.log" | cut -c1-150)" | tee -a "$RES"
  [ $rc = 0 ] || fails=$((fails + 1)); return 0; }
M="$PY -m"

W=$SM/t1; [ -d $W ] || $PY "$REPO/tests/smoke/overlay.py" "${SMOKE_T1_SUBSET:?}" $W; export AICUP_GO_ROOT=$W; cd $W
O=runs/HSL3/out; C=runs/HSL3/cache; rm -f $O/*_smk* runs/HSL3/scores/hdm/*_smk.npz runs/HSL3/scores/hd_smk_*
COM="--shards shard0,shard1,shard2,shard3 --d 256 --layers 6 --heads 8 --emb 256 --optim muon --L 160 --vram $VRAM --threads $THR"
#                 name    epochs seed lr     extra                                   (seeds / lr of mu10_s410, mz12_s612, u11a_s311, uz2a_s702)
for spec in "mu_smk 2 410 0.005 -" "mz_smk 2 612 0.02 --gfeat=runs/HSL3/cache/lz" "u_smk 1 311 0.02 --all_players=1" "uz_smk 1 702 0.005 --all_players=1,--gfeat=runs/HSL3/cache/lz"; do
  set -- $spec; x=""; [ "$5" = - ] || x=$(echo "$5" | tr ',=' '  ')
  step t1_train_$1 $M train.hsl3_identifier.train $O/$1.npz $COM --epochs $2 --seed $3 --muon_lr $4 $x --save $O/$1.pt
  step t1_embed_$1 $M train.hsl3_identifier.embed $O/$1.pt test $C/test_id2 $O/$1_test.npz --vram $VRAM
done
step t1_fit_model_heads $M train.candidate_head.fit_model_heads mu_smk mz_smk --threads $THR
step t1_build_column $M train.candidate_head.build_column smk --muv mu_smk --lzv mz_smk --mut u_smk --lzt uz_smk
if [ "${FUSE:-0}" = 1 ]; then   # fusion lock on a 2-point w grid with the smoke column (needs the v13 artifacts of the full root)
  F=$SM/t1fuse; [ -d $F ] || $PY "$REPO/tests/smoke/overlay.py" "${SMOKE_T1_FULL:?}" $F; export AICUP_GO_ROOT=$F; cd $F
  mkdir -p runs/HSL3/scores
  for f in hd_smk_val.npz hd_smk_test.npz hd_smk_summary.json; do ln -sfn $W/runs/HSL3/scores/$f runs/HSL3/scores/$f; done; rm -rf runs/T1FUSE/routeA/smk
  step t1_team_root $PY "$REPO/train/team_v13/make_root.py" --code "$REPO/train/team_v13" --root runs/T1FUSE/root --art runs/T1FUSE/art --local-fill
  step t1_fusion_lock env LOCK_ARGS="--w-grid 0.5,1.25 --passes 1" S32_ARGS=--export-on-nogo bash "$REPO/train/late_fusion/run_lock.sh" smk 4 $CS
  cat runs/T1FUSE/log_lock_smk.txt runs/T1FUSE/log_s32_smk.txt runs/T1FUSE/log_export_smk.txt >> $LOG/t1_fusion_lock.log
fi

echo "--- summary ($RES)"; cat "$RES"
[ $fails = 0 ] && echo SMOKE_OK || { echo "SMOKE_FAILED ($fails step(s))"; exit 1; }
