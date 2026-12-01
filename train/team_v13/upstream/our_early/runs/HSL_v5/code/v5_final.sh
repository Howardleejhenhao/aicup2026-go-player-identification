#!/usr/bin/env bash
# v5: train the final sequence models on ALL non-validation players (no --dev), saving checkpoints (for hsl_submit2.py) and validation-player embeddings (for seqx_eval.py val / id1).
# Usage: AICUP_GO_ROOT=<work_dir> PLAYER_ID_SRC=<repo>/player_id bash v5_final.sh NAME "seq_h2 args" [NAME "args" ...]   -> runs/HSL_v5/final/NAME.{npz,pt}, log in runs/HSL_v5/log/final_NAME.log
set -u; cd "${AICUP_GO_ROOT:?}"; C=runs/HSL_v5/code; PY=${PY:-.venv/bin/python}; mkdir -p runs/HSL_v5/{final,log}
while [ $# -ge 2 ]; do
  n=$1; args=$2; shift 2
  [ -f runs/HSL_v5/final/$n.npz ] && continue
  $PY -I $C/seq_h2.py runs/HSL_v5/final/$n.npz --vram 2.0 --save runs/HSL_v5/final/$n.pt $args > runs/HSL_v5/log/final_$n.log 2>&1
done
