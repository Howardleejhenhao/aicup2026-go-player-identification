#!/usr/bin/env bash
# Large-scale training of architecture A (player identification).  Restarts from the last checkpoint if the job is
# interrupted (e.g. killed by the VRAM watchdog); stops when the script prints DONE.
cd "${AICUP_GO_ROOT:?set AICUP_GO_ROOT}"
while true; do
  PYTHONUNBUFFERED=1 .venv/bin/python src/train_a2.py --run A_large --minutes 600 --d 384 --layers 10 --bs 72 --vram_gb 4.2 \
      --lr 5e-4 --eval_every 30 2>&1 | grep --line-buffered -v Warn | tee -a log/A_large.log
  if tail -3 log/A_large.log | grep -q "^DONE"; then break; fi
  echo "$(date '+%m-%d %H:%M') interrupted, restarting in 90 s" | tee -a log/A_large.log
  sleep 90
done
