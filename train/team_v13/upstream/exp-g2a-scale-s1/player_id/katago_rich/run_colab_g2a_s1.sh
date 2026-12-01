#!/usr/bin/env bash
# Detached Colab L4 Stage 1 runner v2 (C99 bit-exact replay + compiled TrunkPolicyOnly FP16).
set -euo pipefail

WORK=/tmp/g2a_run
DATA=$WORK/data
CODE=$WORK/code
MODELS=$WORK/models
OUT=$WORK/shards
mkdir -p "$DATA" "$CODE" "$MODELS" "$OUT"

echo "=== [$(date -u +%FT%TZ)] V2 OPTIMIZED RUNNER START ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# 1. Compile bit-exact C99 KataGo replay + ladder engine (-O3 -march=native)
gcc -O3 -march=native -shared -fPIC "$CODE/fast_katago.c" -o "$CODE/libfast_katago.so"
ls -lh "$CODE/libfast_katago.so"

# 2. Step 0 v2: 50-game Parity & Throughput Gate (C99 vs Python + Compiled GPU vs Pilot/FP32)
echo "=== [$(date -u +%FT%TZ)] STEP 0 V2: PARITY & COMPILED THROUGHPUT GATE ==="
python3 -u "$CODE/extract_g2a_s1.py" \
    --mode bench_v2 \
    --moves_npz "$DATA/moves_parity50.npz" \
    --kgpy_dir "$WORK/kgpy/KataGo-1.15.0/python" \
    --ckpt "$MODELS/b18c384nbt-humanv0.ckpt" \
    --config "$WORK/kgpy/humanv0_config.json" \
    --fast_lib "$CODE/libfast_katago.so" \
    --out_dir "$WORK"

BEST_ENGINE=$(python3 -c 'import json; d=json.load(open("/tmp/g2a_run/parity_check_v2.json")); assert d["best_engine"]; print(d["best_engine"])')
BEST_BATCH=$(python3 -c 'import json; d=json.load(open("/tmp/g2a_run/parity_check_v2.json")); print(d["best_batch"])')
echo "=== V2 PARITY GATE PASSED! Selected engine=$BEST_ENGINE batch=$BEST_BATCH ==="
touch "$WORK/PARITY_V2_PASSED.flag"

# 3. Step 1: Extract remaining VAL + TEST shards (auto-skips already completed val_00.npz!)
echo "=== [$(date -u +%FT%TZ)] STEP 1 V2: EXTRACT REMAINING VAL + TEST SHARDS ==="
python3 -u "$CODE/extract_g2a_s1.py" \
    --mode extract \
    --manifest "$DATA/shard_manifest.json" \
    --inputs_dir "$DATA" \
    --splits "val,test" \
    --kgpy_dir "$WORK/kgpy/KataGo-1.15.0/python" \
    --ckpt "$MODELS/b18c384nbt-humanv0.ckpt" \
    --config "$WORK/kgpy/humanv0_config.json" \
    --fast_lib "$CODE/libfast_katago.so" \
    --out_dir "$OUT" \
    --engine "$BEST_ENGINE" \
    --batch "$BEST_BATCH"
touch "$WORK/VAL_TEST_DONE.flag"

# 4. Step 2: Test vs Val_HD0 distribution parity audit immediately
echo "=== [$(date -u +%FT%TZ)] STEP 2: TEST VS VAL_HD0 DISTRIBUTION AUDIT ==="
python3 -u -c '
import glob, json, numpy as np
v_sh = sorted(glob.glob("/tmp/g2a_run/shards/val_*.npz"))
t_sh = sorted(glob.glob("/tmp/g2a_run/shards/test_*.npz"))
v_full = np.concatenate([np.load(f)["full_1536"].astype(np.float32) for f in v_sh], 0)
v_hd = np.concatenate([np.load(f)["hd"] for f in v_sh], 0)
t_full = np.concatenate([np.load(f)["full_1536"].astype(np.float32) for f in t_sh], 0)
v0 = v_full[v_hd == 0]
mu_v, sd_v = v0.mean(0), v0.std(0) + 1e-6
mu_t, sd_t = t_full.mean(0), t_full.std(0) + 1e-6
dmean = np.abs(mu_t - mu_v) / sd_v
srat = sd_t / sd_v
res = dict(
    val_games=int(len(v_full)),
    val_hd0_games=int(len(v0)),
    test_games=int(len(t_full)),
    val_nan_inf=int((~np.isfinite(v_full)).sum()),
    test_nan_inf=int((~np.isfinite(t_full)).sum()),
    std_mean_abs_shift_median=round(float(np.median(dmean)), 5),
    std_mean_abs_shift_p95=round(float(np.percentile(dmean, 95)), 5),
    std_ratio_p05=round(float(np.percentile(srat, 5)), 5),
    std_ratio_median=round(float(np.median(srat)), 5),
    std_ratio_p95=round(float(np.percentile(srat, 95)), 5),
)
json.dump(res, open("/tmp/g2a_run/test_dist_parity.json", "w"), indent=2)
print("TEST_DIST_PARITY:", json.dumps(res))
assert res["val_nan_inf"] == 0 and res["test_nan_inf"] == 0
'

# 5. Step 3: Extract 200K TRAIN_S1 shards (tr_s1_00..19)
echo "=== [$(date -u +%FT%TZ)] STEP 3 V2: EXTRACT 200K TRAIN_S1 SHARDS ==="
python3 -u "$CODE/extract_g2a_s1.py" \
    --mode extract \
    --manifest "$DATA/shard_manifest.json" \
    --inputs_dir "$DATA" \
    --splits "train_s1" \
    --kgpy_dir "$WORK/kgpy/KataGo-1.15.0/python" \
    --ckpt "$MODELS/b18c384nbt-humanv0.ckpt" \
    --config "$WORK/kgpy/humanv0_config.json" \
    --fast_lib "$CODE/libfast_katago.so" \
    --out_dir "$OUT" \
    --engine "$BEST_ENGINE" \
    --batch "$BEST_BATCH"
touch "$WORK/ALL_SHARDS_DONE.flag"
echo "=== [$(date -u +%FT%TZ)] ALL STAGE 1 EXTRACTION COMPLETE ==="
