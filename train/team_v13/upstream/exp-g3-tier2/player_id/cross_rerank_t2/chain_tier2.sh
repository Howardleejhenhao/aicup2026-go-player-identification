#!/usr/bin/env bash
# Auto-chainer on the RTX 5060 workstation: waits for Step 1 OOF PID to finish, validates all OOF files
# (0 NaN/Inf, OOF_ALL_DONE present), then immediately launches Step 2 (run_tier2_pipeline.py).
set -euo pipefail

OOF_PID="${1:?Usage: chain_tier2.sh <OOF_PID>}"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export AICUP_GO_ROOT="${AICUP_GO_ROOT:?set AICUP_GO_ROOT}"
export PLAYER_ID_SRC="$AICUP_GO_ROOT/src"
export HSL_DIR="$AICUP_GO_ROOT/runs/HSL_v5/code"
export HSL_FINAL_DIR="$AICUP_GO_ROOT/runs/HSL_final"

PY="$AICUP_GO_ROOT/.venv/bin/python"
CODE="/tmp/g3_t2/code"
CACHE="/tmp/g3_t2/oof_cache"
DATA="/tmp/g3_t2/data"
OUT="/tmp/g3_t2/out"
mkdir -p "$OUT"

echo "[chain_t2 $(date -u +%Y-%m-%dT%H:%M:%SZ)] Waiting for Step 1 OOF PID=$OOF_PID ..."
while kill -0 "$OOF_PID" 2>/dev/null; do
  sleep 15
done
echo "[chain_t2 $(date -u +%Y-%m-%dT%H:%M:%SZ)] Step 1 OOF PID=$OOF_PID exited. Validating OOF artifacts..."

if [ ! -f "$CACHE/OOF_ALL_DONE" ]; then
  echo "[chain_t2 ERROR] Missing $CACHE/OOF_ALL_DONE!" | tee "$OUT/PIPELINE_FAILED"
  exit 1
fi

"$PY" -u -c '
import os, numpy as np
cache = "/tmp/g3_t2/oof_cache"
req = ["oof_folds.npz", "oof_plda.npz", "oof_mlp.npz", "oof_seq_s0.npz", "oof_seq_s3mn.npz", "oof_A.npz", "oof_stylo.npz", "oof_g4.npz"]
for fn in req:
    p = os.path.join(cache, fn)
    assert os.path.exists(p), f"Missing {p}"
    z = np.load(p)
    for k in z.files:
        arr = z[k]
        if np.issubdtype(arr.dtype, np.floating):
            assert np.isfinite(arr).all(), f"Non-finite in {fn}:{k}"
    print(f"  [VERIFIED] {fn} ({os.path.getsize(p)/1e6:.1f} MB) OK", flush=True)
'

echo "[chain_t2 $(date -u +%Y-%m-%dT%H:%M:%SZ)] All 8 OOF files verified finite! Starting run_tier2_pipeline.py..."
"$PY" -u "$CODE/run_tier2_pipeline.py" \
  --oof_dir "$CACHE" \
  --data_dir "$DATA" \
  --out_dir "$OUT" \
  --K 30 \
  --pools_per_fold 16 \
  --epochs 18 \
  --seeds 0,1,2,3,4 \
  --bs 48 \
  --vram_gb 4.5 \
  --threads 2

echo "OK $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/TIER2_ALL_DONE"
echo "[chain_t2 $(date -u +%Y-%m-%dT%H:%M:%SZ)] ALL TIER-2 COMPLETE!"
