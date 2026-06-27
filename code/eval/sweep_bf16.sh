#!/bin/bash
# bf16-path FID parity check: depth-2 (ep1100) + released dense, both seeds,
# under the optimized inference path. Compare to fp32: d2 8.93/9.05, dense 8.88/8.92.
cd ~/un0_repo
OUT=~/reeval_bf16.out; : > "$OUT"
echo "# bf16-autocast (TF32+bf16) clean-FID, optimized inference path" | tee -a "$OUT"
for seed in 42 123; do
  python3 ~/eval_bf16.py --checkpoint ~/ckpt_monarch_n4096/epoch_1100.pt \
    --num-samples 50000 --batch-size 512 --seed "$seed" 2>/dev/null | grep BF16 | tee -a "$OUT"
done
for seed in 42 123; do
  python3 ~/eval_bf16.py --name cifar10/n4096 \
    --num-samples 50000 --batch-size 512 --seed "$seed" 2>/dev/null | grep BF16 | tee -a "$OUT"
done
echo "# DONE" | tee -a "$OUT"
