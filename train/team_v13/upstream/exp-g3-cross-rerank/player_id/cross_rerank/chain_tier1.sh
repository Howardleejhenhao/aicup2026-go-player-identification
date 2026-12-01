#!/usr/bin/env bash
# Detached pipeline chainer on the RTX 5060 workstation:
#   1) Wait for train_oof_encoders.py PID to finish and verify oof_A.npz exists.
#   2) Run run_tier1_pipeline.py (builds OOF + val episodes in RAM, runs ablations + 5-seed Tier-1 ensemble).
#   3) Run verify_test_ready.py --ckpt to time end-to-end pub2+priv2 dry-run inference.
#   4) Write status marker to /dev/shm/g3_out/PIPELINE_DONE.
set -euo pipefail
OOF_PID="${1:?Usage: chain_tier1.sh <OOF_PID>}"
CACHE="/dev/shm/g3_cache"
OUT="/dev/shm/g3_out"
CODE="/dev/shm/g3_code"
mkdir -p "$OUT"

echo "[chain $(date -u +%H:%M:%S)] Waiting for OOF PID=$OOF_PID ..."
while kill -0 "$OOF_PID" 2>/dev/null; do
  sleep 15
done
echo "[chain $(date -u +%H:%M:%S)] OOF PID=$OOF_PID exited. Checking OOF artifacts..."

for f in oof_folds.npz oof_plda.npz oof_mlp.npz oof_seq_s0.npz oof_seq_s3mn.npz oof_A.npz; do
  if [ ! -f "$CACHE/$f" ]; then
    echo "[chain ERROR] Missing $CACHE/$f" | tee "$OUT/PIPELINE_FAILED"
    exit 1
  fi
done
echo "[chain $(date -u +%H:%M:%S)] All OOF artifacts verified! Starting run_tier1_pipeline.py..."

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export AICUP_GO_ROOT="${AICUP_GO_ROOT:?set AICUP_GO_ROOT}"
export PLAYER_ID_SRC="$AICUP_GO_ROOT/src"
export HSL_DIR="$AICUP_GO_ROOT/runs/HSL_v5/code"
export HSL_FINAL_DIR="$AICUP_GO_ROOT/runs/HSL_final"
PY="$AICUP_GO_ROOT/.venv/bin/python"

"$PY" -u "$CODE/run_tier1_pipeline.py" \
  --cache_dir "$CACHE" \
  --out_dir "$OUT" \
  --pools_per_fold 16 \
  --epochs 18 \
  --vram_gb 3.8 \
  --threads 4

echo "[chain $(date -u +%H:%M:%S)] Starting verify_test_ready.py --ckpt dry-run..."
"$PY" -u "$CODE/verify_test_ready.py" --ckpt "$OUT/tier1_set2set_5seed.pt"

echo "OK $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/PIPELINE_DONE"
echo "[chain $(date -u +%H:%M:%S)] ALL DONE!"
