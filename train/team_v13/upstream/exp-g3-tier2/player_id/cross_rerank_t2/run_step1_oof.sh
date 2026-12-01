#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export AICUP_GO_ROOT="${AICUP_GO_ROOT:?set AICUP_GO_ROOT}"
export PLAYER_ID_SRC="$AICUP_GO_ROOT/src"
export HSL_DIR="$AICUP_GO_ROOT/runs/HSL_v5/code"
export HSL_FINAL_DIR="$AICUP_GO_ROOT/runs/HSL_final"
export PYLIB="$AICUP_GO_ROOT/runs/HSL_env/pylib"

PY="$AICUP_GO_ROOT/.venv/bin/python"
CODE="/tmp/g3_t2/code"
CACHE="/tmp/g3_t2/oof_cache"
DATA="/tmp/g3_t2/data"

echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] START STEP 1 OOF MULTIMODAL (PID=$$) ==="
"$PY" -u "$CODE/train_oof_v6.py" \
  --stylo_tr_pack "$DATA/stylo_tr_pack.npz" \
  --out_dir "$CACHE" \
  --vram_gb 3.8 \
  --seq_epochs 18 \
  --a_minutes 7.5 \
  --threads 2

echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] STEP 1A DONE -> STARTING STEP 1B (STYLO + G4) ==="
"$PY" -u "$CODE/train_oof_stylo_and_g4.py" \
  --stylo_tr_pack "$DATA/stylo_tr_pack.npz" \
  --out_dir "$CACHE" \
  --vram_gb 3.8 \
  --g4_epochs 22 \
  --threads 2

echo "OK $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$CACHE/OOF_ALL_DONE"
echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] ALL STEP 1 OOF COMPLETE! ==="
