#!/usr/bin/env bash
# Detached Colab L4 Stage 2 extractor (100-game parity vs Stage 1 tr_s1_00 + 65 shards tr_s2_00..64).
set -euo pipefail

WORK=/tmp/g2a_s2
DATA=$WORK/data
CODE=$WORK/code
MODELS=$WORK/models
OUT=$WORK/shards_s2
mkdir -p "$DATA" "$CODE" "$MODELS" "$OUT"

echo "=== [$(date -u +%FT%TZ)] STAGE 2 RUNNER START ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /tmp /content

# 1. Download official KataGo b18c384nbt-humanv0.ckpt if missing & verify SHA256
CKPT="$MODELS/b18c384nbt-humanv0.ckpt"
EXP_SHA="84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27"
if [ ! -f "$CKPT" ]; then
    echo "=== [$(date -u +%FT%TZ)] Downloading b18c384nbt-humanv0.ckpt ==="
    curl -sL --fail --retry 5 -o "$CKPT.tmp" https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.ckpt
    mv "$CKPT.tmp" "$CKPT"
fi
ACT_SHA=$(sha256sum "$CKPT" | awk '{print $1}')
echo "CKPT SHA256: $ACT_SHA"
if [ "$ACT_SHA" != "$EXP_SHA" ]; then
    echo "ERROR: SHA256 mismatch! expected $EXP_SHA" >&2
    exit 1
fi

# 2. Unpack KataGo-1.15.0 python code
if [ ! -d "$WORK/kgpy/KataGo-1.15.0/python" ]; then
    mkdir -p "$WORK/kgpy"
    tar -xzf "$DATA/kgpy_code.tar.gz" -C "$WORK/kgpy"
fi

# 3. Compile bit-exact C99 KataGo replay + ladder engine (-O3 -march=native)
gcc -O3 -march=native -shared -fPIC "$CODE/fast_katago.c" -o "$CODE/libfast_katago.so"
ls -lh "$CODE/libfast_katago.so"

# 4. Step 0: 100-game Parity Gate vs Stage 1 tr_s1_00.npz[:100]
if [ ! -f "$WORK/PARITY100_PASSED.flag" ]; then
    echo "=== [$(date -u +%FT%TZ)] STEP 0: 100-GAME PARITY GATE VS STAGE 1 ==="
    python3 -u "$CODE/parity100_g2a_s2.py" \
        --moves_npz "$DATA/moves_parity100_tr_s1_00.npz" \
        --ref_npz "$DATA/parity100_ref_tr_s1_00.npz" \
        --kgpy_dir "$WORK/kgpy/KataGo-1.15.0/python" \
        --ckpt "$CKPT" \
        --fast_lib "$CODE/libfast_katago.so" \
        --out_json "$WORK/parity100_check.json" \
        --engine compile_ro_amp \
        --batch 256
    touch "$WORK/PARITY100_PASSED.flag"
    echo "=== [$(date -u +%FT%TZ)] PARITY100 GATE PASSED! ==="
fi

# 5. Step 1: Extract ALL 65 Stage 2 shards (tr_s2_00 .. tr_s2_64 = 645,946 games)
echo "=== [$(date -u +%FT%TZ)] STEP 1: EXTRACT 65 STAGE 2 SHARDS (645,946 GAMES) ==="
python3 -u "$CODE/extract_g2a_s1.py" \
    --mode extract \
    --manifest "$DATA/shard_manifest_s2.json" \
    --inputs_dir "$DATA" \
    --splits "train_s2" \
    --kgpy_dir "$WORK/kgpy/KataGo-1.15.0/python" \
    --ckpt "$CKPT" \
    --config "$WORK/kgpy/humanv0_config.json" \
    --fast_lib "$CODE/libfast_katago.so" \
    --out_dir "$OUT" \
    --engine compile_ro_amp \
    --batch 256

touch "$WORK/STAGE2_EXTRACT_DONE.flag"
echo "=== [$(date -u +%FT%TZ)] ALL 65 STAGE 2 SHARDS COMPLETE ==="
