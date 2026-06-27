#!/bin/bash
# Run every config in its own process (clean torch.compile state per config).
cd ~/un0_repo
OUT=~/bench_clean.out
: > "$OUT"
echo "# $(nvidia-smi --query-gpu=name --format=csv,noheader)" | tee -a "$OUT"
for batch in 256 1024; do
  for kind in dense monarch_d2 monarch_d3_lr64; do
    for mode in stock optimized; do
      python3 ~/un0_bench_one.py --kind "$kind" --mode "$mode" --batch "$batch" --iters 20 2>/dev/null \
        | grep RESULT | tee -a "$OUT"
    done
  done
done
echo "# DONE" | tee -a "$OUT"
