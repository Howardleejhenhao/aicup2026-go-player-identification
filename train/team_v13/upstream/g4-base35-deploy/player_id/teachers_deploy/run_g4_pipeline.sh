#!/usr/bin/env bash
set -euo pipefail

export AICUP_GO_ROOT="${AICUP_GO_ROOT:?set AICUP_GO_ROOT}"
export PYLIB="$AICUP_GO_ROOT/runs/HSL_env/pylib"
export PLAYER_ID_SRC="$AICUP_GO_ROOT/src"
export HSL_CODE="${HSL_CODE:-/tmp/g4_deploy/hsl}"
export PILOT_CODE=/tmp/g4_deploy/pilot
export TEACHERS_JSON=/tmp/g4_deploy/teachers.json
export G4_OUT_DIR="$AICUP_GO_ROOT/runs/G4_deploy"
export G4_THREADS=2
export G4_EPOCHS=30
export G4_SEEDS=0,1,2
export G4_TEST_FP16=1
export G4_TEST_BATCH=512
export G4_SHARD_GAMES=1000
export G4_CHUNK_GAMES=50
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2

PY="$AICUP_GO_ROOT/.venv/bin/python"
mkdir -p "$G4_OUT_DIR"

echo "=== [$(date -Iseconds)] START G4 DEPLOY PIPELINE (PID=$$) ==="
if [ ! -f "$G4_OUT_DIR/val_results.json" ]; then
  echo "=== [$(date -Iseconds)] STEP 2: train_g4_models.py ==="
  "$PY" -u /tmp/g4_deploy/train_g4_models.py
  echo "=== [$(date -Iseconds)] STEP 2 DONE ==="
else
  echo "=== [$(date -Iseconds)] STEP 2 ALREADY DONE (val_results.json exists) ==="
fi

echo "=== [$(date -Iseconds)] STEP 3: annotate_test_base35.py ==="
"$PY" -u /tmp/g4_deploy/annotate_test_base35.py
echo "=== [$(date -Iseconds)] ALL DONE ==="
