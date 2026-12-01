#!/usr/bin/env bash
# Detached zero-idle-gap auto-chainer for Track G2-A Stage 2 (full 845,946 games).
# Waits for:
#   1. /tmp/g2a_s2/STAGE2_EXTRACT_DONE.flag AND extractor process exit
#   2. All 65 Stage 2 shards in /tmp/g2a_s2/shards_s2/ (tr_s2_00..64.npz)
#   3. All 27 Stage 1 shards in /tmp/g2a_s2/s1_shards/ (val_00..04, test_00..01, tr_s1_00..19)
#      AND /tmp/g2a_s2/S1_SHARDS_READY.flag
# Then immediately launches train_g2a_s2.py on the same Colab L4 with zero GPU idle gap!
set -euo pipefail

WORK=/tmp/g2a_s2
CODE=$WORK/code
S1_SHARDS=$WORK/s1_shards
S2_SHARDS=$WORK/shards_s2
TRAIN_OUT=$WORK/train_out
EXTRACTOR_PID="${1:-1899}"

echo "=== [$(date -u +%FT%TZ)] WATCH_AND_TRAIN_S2 STARTED (watching runner pid=$EXTRACTOR_PID) ==="

if [ -f "$WORK/TRAIN_S2_DONE.flag" ]; then
    echo "TRAIN_S2_DONE.flag already exists; exiting."
    exit 0
fi

while true; do
    if [ -f "$WORK/STAGE2_EXTRACT_DONE.flag" ] && ! kill -0 "$EXTRACTOR_PID" 2>/dev/null; then
        break
    fi
    sleep 15
done

echo "=== [$(date -u +%FT%TZ)] STAGE2_EXTRACT_DONE.flag detected and runner exited ==="
sleep 3

# Wait for Stage 1 shards pre-upload flag (if still finishing upload)
while [ ! -f "$WORK/S1_SHARDS_READY.flag" ]; do
    echo "=== [$(date -u +%FT%TZ)] Waiting for S1_SHARDS_READY.flag... ==="
    sleep 15
done

N_VAL=$(ls "$S1_SHARDS"/val_*.npz 2>/dev/null | wc -l)
N_TEST=$(ls "$S1_SHARDS"/test_*.npz 2>/dev/null | wc -l)
N_TR1=$(ls "$S1_SHARDS"/tr_s1_*.npz 2>/dev/null | wc -l)
N_TR2=$(ls "$S2_SHARDS"/tr_s2_*.npz 2>/dev/null | wc -l)
echo "Shard counts: val=$N_VAL (expect 5), test=$N_TEST (expect 2), tr_s1=$N_TR1 (expect 20), tr_s2=$N_TR2 (expect 65)"

if [ "$N_VAL" -ne 5 ] || [ "$N_TEST" -ne 2 ] || [ "$N_TR1" -ne 20 ] || [ "$N_TR2" -ne 65 ]; then
    echo "ERROR: Incomplete shard set! Aborting auto-train."
    exit 1
fi

df -h /tmp
free -h
mkdir -p "$TRAIN_OUT"

echo "=== [$(date -u +%FT%TZ)] LAUNCHING train_g2a_s2.py (845,946 games, 5 families) ==="
python3 -u "$CODE/train_g2a_s2.py" \
    --s1_shards_dir "$S1_SHARDS" \
    --s2_shards_dir "$S2_SHARDS" \
    --out_dir "$TRAIN_OUT" \
    --epochs 32 \
    --steps_per_ep 450 \
    --full_seeds 5 \
    --mp_seeds 5 \
    --inv_seeds 5 \
    --pglu_seeds 3 \
    > "$WORK/train_s2.log" 2>&1

touch "$WORK/TRAIN_S2_DONE.flag"
echo "=== [$(date -u +%FT%TZ)] TRAIN_S2_DONE.flag CREATED ==="
ls -lh "$TRAIN_OUT"
