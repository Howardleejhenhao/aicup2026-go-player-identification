#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export AICUP_GO_ROOT="${AICUP_GO_ROOT:?set AICUP_GO_ROOT}"
export PLAYER_ID_SRC="$AICUP_GO_ROOT/src"
export HSL_DIR="$AICUP_GO_ROOT/runs/HSL_v5/code"
export HSL_FINAL_DIR="$AICUP_GO_ROOT/runs/HSL_final"

PY="$AICUP_GO_ROOT/.venv/bin/python"
mkdir -p /tmp/g3_t2/out
echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] START STEP 2 TIER-2 COMPACT-RAM (PID=$$) ==="
"$PY" -u /tmp/g3_t2/code/run_tier2_pipeline.py \
  --oof_dir /tmp/g3_t2/oof_cache \
  --data_dir /tmp/g3_t2/data \
  --out_dir /tmp/g3_t2/out \
  --K 30 \
  --pools_per_fold 16 \
  --epochs 12 \
  --seeds 0,1,2,3,4 \
  --bs 48 \
  --vram_gb 4.5 \
  --threads 2
echo "OK $(date -u +%Y-%m-%dT%H:%M:%SZ)" > /tmp/g3_t2/out/TIER2_ALL_DONE
echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] ALL STEP 2 TIER-2 COMPLETE! ==="
