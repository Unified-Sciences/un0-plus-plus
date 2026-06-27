#!/bin/bash
# Multi-seed FID re-eval of depth-3+lr64's converged-region checkpoints,
# identical methodology to the depth-2 sweep (denoise the single-draw FID).
cd ~/un0_repo
OUT=~/reeval_d3.out; : > "$OUT"
echo "# multi-seed re-eval, depth-3+lr64 (monarch n4096)" | tee -a "$OUT"
for ck in 0800 0900 1000 1100 1200; do
  for seed in 42 123; do
    python3 ~/eval_monarch.py --checkpoint ~/ckpt_monarch_depth3/epoch_${ck}.pt \
      --num-samples 50000 --batch-size 512 --seed "$seed" 2>/dev/null | grep EVAL | tee -a "$OUT"
  done
done
echo "# DONE" | tee -a "$OUT"
