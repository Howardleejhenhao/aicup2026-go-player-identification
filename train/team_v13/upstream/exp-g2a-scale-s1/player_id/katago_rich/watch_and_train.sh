#!/usr/bin/env bash
# Detached zero-idle-gap auto-chainer: waits for Stage 1 extraction (PID + ALL_SHARDS_DONE.flag)
# to finish all 27 shards, then immediately launches train_g2a_s1.py on the same L4.
set -euo pipefail

WORK=/tmp/g2a_run
CODE=$WORK/code
SHARDS=$WORK/shards
TRAIN_OUT=$WORK/train_out
EXTRACTOR_PID="${1:-39157}"

echo "=== [$(date -u +%FT%TZ)] WATCH_AND_TRAIN STARTED (watching pid=$EXTRACTOR_PID) ==="

if [ -f "$WORK/TRAIN_DONE.flag" ]; then
    echo "TRAIN_DONE.flag already exists; exiting."
    exit 0
fi

while true; do
    if [ -f "$WORK/ALL_SHARDS_DONE.flag" ] && ! kill -0 "$EXTRACTOR_PID" 2>/dev/null; then
        break
    fi
    sleep 15
done

echo "=== [$(date -u +%FT%TZ)] ALL_SHARDS_DONE.flag detected and extractor exited ==="
sleep 3

N_VAL=$(ls "$SHARDS"/val_*.npz 2>/dev/null | wc -l)
N_TEST=$(ls "$SHARDS"/test_*.npz 2>/dev/null | wc -l)
N_TR=$(ls "$SHARDS"/tr_s1_*.npz 2>/dev/null | wc -l)
echo "Shard counts: val=$N_VAL (expect 5), test=$N_TEST (expect 2), train_s1=$N_TR (expect 20)"

if [ "$N_VAL" -ne 5 ] || [ "$N_TEST" -ne 2 ] || [ "$N_TR" -ne 20 ]; then
    echo "ERROR: Incomplete shard set! Aborting auto-train."
    exit 1
fi

mkdir -p "$TRAIN_OUT"
echo "=== [$(date -u +%FT%TZ)] LAUNCHING train_g2a_s1.py ==="
python3 -u "$CODE/train_g2a_s1.py" \
    --shards_dir "$SHARDS" \
    --out_dir "$TRAIN_OUT" \
    > "$WORK/train.log" 2>&1

touch "$WORK/TRAIN_DONE.flag"
echo "=== [$(date -u +%FT%TZ)] TRAIN_DONE.flag CREATED ==="
