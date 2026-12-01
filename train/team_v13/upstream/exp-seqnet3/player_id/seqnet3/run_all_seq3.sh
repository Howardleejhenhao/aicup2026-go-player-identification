#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="${AICUP_GO_ROOT:?set AICUP_GO_ROOT}/.venv/bin/python"
CODE=/tmp/seqnet3/code
OUT=/tmp/seqnet3/out
mkdir -p "$OUT"

echo "=== [1/4] Unit tests on CUDA ==="
$PY "$CODE/tests_seq3.py" --device cuda --check_data_root "$AICUP_GO_ROOT"

EPOCHS=${EPOCHS:-16}
STEPS=${STEPS:-450}
P1=${P1:-3}

run_model() {
  local arch=$1
  local tag=$2
  local seed=$3
  local adv_w=$4
  if [ -f "$OUT/${tag}_test_emb.npz" ]; then
    echo "=== SKIP $tag (already exported) ==="
    return 0
  fi
  echo "=== START $tag ($arch) at $(date -u '+%F %T UTC') ==="
  $PY "$CODE/train_seq3.py" \
    --arch "$arch" --tag "$tag" --out_dir "$OUT" \
    --L 176 --epochs "$EPOCHS" --phase1_ep "$P1" --steps_per_ep "$STEPS" \
    --P 64 --K 4 --lr 1.3e-3 --margin 0.18 --cross_w 2.0 --adv_w "$adv_w" \
    --seed "$seed" --vram_gb 5.5 --nproc 16
  echo "=== FINISHED $tag at $(date -u '+%F %T UTC') ==="
}

echo "=== [2/4] Model 1: SeqNet3-ECAPA-Conformer ==="
run_model ecapa_conf seq3_ecapa_conf 0 0.0

echo "=== [3/4] Model 2: SeqNet3-ColorInv-GRL ==="
run_model colorinv_grl seq3_colorinv_grl 1 0.30

echo "=== [4/4] Model 3: SeqNet3-BiGRU-Attn ==="
run_model bigru_attn seq3_bigru_attn 2 0.15

echo "ALL_SEQNET3_DONE $(date -u '+%F %T UTC')"
ls -lh "$OUT"
