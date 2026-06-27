#!/bin/bash
# Reproduce the full latency investigation (see OPTIMIZATION.md).
# Assumes the patched upstream Un-0 lives at ~/un0_repo (same convention as code/eval).
# Each script is standalone; logs land in ./logs and mirror results/*.out in this repo.
set -e
cd "$(dirname "$0")"
mkdir -p logs
echo "# $(nvidia-smi --query-gpu=name --format=csv,noheader)"

echo "### 1. profile: where the e2e time actually goes (decode + per-step ODE)"
python3 profile_monarch.py        2>&1 | tee logs/profile_breakdown.out

echo "### 2. custom coupling kernel vs torch.compile (Triton, tensor-core, fused transpose)"
python3 monarch_triton.py         2>&1 | tee logs/kernel_coupling_microbench.out

echo "### 3. widen the kernel to the whole velocity step (sin/cos + both factors + recombine)"
python3 fused_velocity.py         2>&1 | tee logs/kernel_velocity_microbench.out

echo "### 4. attack the host-loop idle: manual CUDA-graph capture of the full sample()"
python3 e2e_levers.py             2>&1 | tee logs/e2e_cudagraph.out

echo "### 5. attack the host-loop idle: recompile the RHS with mode=reduce-overhead"
python3 e2e_levers2.py            2>&1 | tee logs/e2e_reduce_overhead.out

echo "# DONE"
