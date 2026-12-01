#!/usr/bin/env bash
# Same job as run_a_large.sh (run A_large, same ckpt/log, same hyper-parameters) but with the throughput-optimised
# train_a3.py (torch.compile + fused AdamW + no per-step host sync).  CPU is capped at 22 of 32 cores (~69 %) with taskset;
# torch intra-op threads 16, inductor compile workers 8.  Restarts from the last checkpoint if interrupted; stops on DONE.
cd "${AICUP_GO_ROOT:?set AICUP_GO_ROOT}"
export TORCHINDUCTOR_COMPILE_THREADS=8 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
while true; do
  PYTHONUNBUFFERED=1 taskset -c 0-21 .venv/bin/python src/train_a3.py --run A_large --minutes 600 --d 384 --layers 10 --bs 72 \
      --vram_gb 4.2 --lr 5e-4 --eval_every 30 --compile 1 --fused 1 --threads 16 2>&1 | grep --line-buffered -v Warn | tee -a log/A_large.log
  if tail -3 log/A_large.log | grep -q "^DONE"; then break; fi
  echo "$(date "+%m-%d %H:%M") interrupted, restarting in 90 s" | tee -a log/A_large.log
  sleep 90
done
