#!/usr/bin/env bash
# Byte-exact reproduction of the Task 1 upload (submission_id_t1fuse_lz12sx.csv) from the saved intermediates.  CPU only, ~10 s.
#   1. sha256 of the 9 inputs (configs/sha256/task1_reproduce_inputs.sha256; SKIP_INPUT_SHA=1 skips)
#   2. inference/task1/assemble_submission.py  (late fusion + soft exclusivity; constants in configs/task1_fusion.json)
#   3. sha256 of the CSV = configs/task1_final_submission.sha256
# Options:
#   --from-heads   first rebuild the HSL3 head columns hd_lz12x_{val,test}.npz and hd_lz12_test.npz from the 89 files of
#                  configs/sha256/task1_head_column_inputs.sha256 (train/candidate_head/build_column.py, ~4 min, ~1.3 GB RAM);
#                  hd_lz12_test.npz then differs from the saved one by <= 2e-6 (torch CPU fit), the final CSV is still identical
#   --team-chain   additionally run the original last stage through the v13 chain (train/late_fusion/softex_export.py; needs
#                  torch + numba and the v13 artifacts under runs/T1FUSE/art) and check that its CSV is identical too
# usage: AICUP_GO_ROOT=/path/to/workdir bash scripts/reproduce.sh [--from-heads] [--team-chain]
# Verified on Linux / WSL2 Ubuntu 24.04 (GNU sha256sum); scripts/env.sh falls back to `shasum -a 256` where sha256sum is missing.
set -euo pipefail; source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; cd "$AICUP_GO_ROOT"
FROM_HEADS=0; TEAM=0
for o in "$@"; do case $o in --from-heads) FROM_HEADS=1;; --team-chain) TEAM=1;; *) echo "unknown option $o"; exit 2;; esac; done
EXPECT=$(cut -d' ' -f1 "$REPO/configs/sha256/task1_final_submission.sha256")
if [ "${SKIP_INPUT_SHA:-0}" != 1 ]; then
  log "input sha256"
  if [ $FROM_HEADS = 1 ]; then sha256sum --quiet -c "$REPO/configs/sha256/task1_head_column_inputs.sha256"
       grep -v 'runs/HSL3/scores/hd_lz12' "$REPO/configs/sha256/task1_reproduce_inputs.sha256" | sha256sum --quiet -c -
  else sha256sum --quiet -c "$REPO/configs/sha256/task1_reproduce_inputs.sha256"; fi
  log "inputs OK"
fi
HEAD_TAG=lz12
if [ $FROM_HEADS = 1 ]; then   # new tags lz12x_rep / lz12_rep: the saved columns are never overwritten
  log "head columns from the per-model heads (build_column.py)"; HEAD_TAG=lz12_rep; H=runs/HSL3/scores
  $PY -m train.candidate_head.build_column lz12x_rep --validated-only > runs/HSL3/log_build_column_lz12x_rep.txt 2>&1
  $PY -m train.candidate_head.build_column lz12_rep --val-from lz12x_rep > runs/HSL3/log_build_column_lz12_rep.txt 2>&1
  for k in lz12x_val lz12x_test lz12_val; do want=$(grep "scores/hd_${k}.npz" "$REPO/configs/sha256/task1_expected_outputs.sha256" | cut -d' ' -f1)
    f=$H/hd_${k%_*}_rep_${k##*_}.npz; got=$(sha256sum $f | cut -d' ' -f1)
    [ "$got" = "$want" ] && log "OK   $f = saved hd_$k.npz" || { log "FAIL $f differs from the saved hd_$k.npz"; exit 1; }; done
  $PY -c "import numpy as np, sys; a, b = np.load(sys.argv[1]), np.load(sys.argv[2]); print('hd_lz12_rep_test vs saved hd_lz12_test: max |diff|', max(float(np.abs(a[k] - b[k]).max()) for k in a.files if k.endswith('bal_blend')))" $H/hd_lz12_rep_test.npz $H/hd_lz12_test.npz
fi
OUT=runs/T1FUSE/routeA/lz12sx_repro/sub_t1fuse_routeA_lz12sx.csv; real_dir "$(dirname "$OUT")"
$PY -m inference.task1.assemble_submission --out "$OUT" --head-tag $HEAD_TAG
$PY -m inference.task1.check_submission "$OUT" > /dev/null
rc=0; got=$(sha256sum "$OUT" | cut -d' ' -f1); [ "$got" = "$EXPECT" ] && log "OK   $got  $OUT" || { log "FAIL $got (expected $EXPECT)"; rc=1; }
if [ $TEAM = 1 ]; then
  log "v13-chain stage (original softex_export.py)"
  $PY "$REPO/train/team_v13/make_root.py" --code "$REPO/train/team_v13" --root runs/T1FUSE/root --art runs/T1FUSE/art --local-fill | tail -n 1
  real_dir runs/T1FUSE/routeA/lz12sx_chain
  (cd runs/T1FUSE && HD_TAG=lz12 CUDA_VISIBLE_DEVICES= $PY "$REPO/train/late_fusion/softex_export.py" lz12x lz12sx_chain > log_softex_export_lz12sx_chain.txt 2>&1)
  got=$(sha256sum runs/T1FUSE/routeA/lz12sx_chain/sub_t1fuse_routeA_lz12sx_chain.csv | cut -d' ' -f1)
  [ "$got" = "$EXPECT" ] && log "OK   $got  (v13 chain)" || { log "FAIL $got (v13 chain)"; rc=1; }
fi
[ $rc = 0 ] && echo "REPRO_TASK1_OK sha256 $EXPECT"; exit $rc
