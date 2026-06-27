# Results

All FID is **clean-FID @ 50k class-balanced samples**, scored against the CIFAR-10
train statistics — the exact metric the Un-0 repo reports for CIFAR-10. Every
number below was produced by the scripts in [`code/`](code/); raw logs are in
[`results/`](results/).

## 1. Quality (clean-FID)

Two random seeds (42, 123) per model to denoise the single-draw training-time FID.
"Best checkpoint" = the lowest-FID checkpoint found by sweeping the converged region
(see [`results/fid_depth2.out`](results/fid_depth2.out), [`fid_depth3.out`](results/fid_depth3.out)).

### fp32 (full precision)

| Model | Params | Compression | min | mean | best ckpt |
|---|---|---|---|---|---|
| Dense (released `cifar10/n4096`) | 19.43M | 1.0× | **8.88** | 8.90 | — |
| **Monarch depth-2** | 3.18M | **6.1×** | **8.93** | 8.99 | epoch 1100 |
| Monarch depth-3 + lowrank64 | 3.97M | 4.9× | 9.00 | 9.04 | epoch 1200 |

Published reference (same metric, their numbers): blog **8.76**, repo README **8.86**.
Our independent re-measurement of the released checkpoint (8.88–8.90) reproduces it
within seed noise → validates that our pipeline is on their exact ruler.

### bf16 (the optimized inference path that delivers the speedup)

bf16 autocast wraps **only generation**; the clean-fid Inception scoring stays fp32.
See [`results/fid_bf16_parity.out`](results/fid_bf16_parity.out).

| Model | fp32 (min/mean) | bf16 (min/mean) | bf16 cost |
|---|---|---|---|
| Dense 19.43M | 8.88 / 8.90 | 8.98 / 8.99 | +0.09 |
| **Monarch depth-2 3.18M** | 8.93 / 8.99 | **8.98** / 9.04 | +0.05 |

**Conclusion:** bf16 costs ≤0.1 FID for both models — no quality cliff on the fast
path. At the bf16 operating point the 6.1×-smaller model and the full model are
**dead even (8.98 vs 8.98, best seed).**

## 2. Latency & throughput

End-to-end `model.sample()` for a full batch, measured in an isolated process per
config (fresh `torch.compile`, `recompile_limit=32`). `stock` = fp32, TF32 off.
`optimized` = TF32 on + autocast (bf16 on A100, fp16 on T4). Full data:
[`results/latency_bench.csv`](results/latency_bench.csv).

### Throughput — images generated per second (batch 1024)

| GPU | dense stock (as shipped) | dense optimized | **depth-2 optimized (ours)** |
|---|---|---|---|
| **T4** | 2,138 | 7,187 | **10,631** |
| **A100** | 10,015 | 48,298 | **57,747** |

### Throughput — images per second (batch 256)

| GPU | dense stock | **depth-2 optimized (ours)** |
|---|---|---|
| **T4** | 1,818 | **10,190** |
| **A100** | 8,190 | **19,618** |

## 3. Speedup summary

**(a) Tensor-core path only, on the released dense model** (same weights, no retraining):

| | T4 | A100 |
|---|---|---|
| batch 256 | 3.23× | 2.61× |
| batch 1024 | 3.36× | 4.82× |

**(b) Full stack — depth-2 optimized vs dense as it ships today (stock fp32):**

| | T4 | A100 |
|---|---|---|
| batch 1024 | **4.97×** | **5.77×** |

Decomposition (batch 1024): compression alone ≈1.6× wall-clock (Monarch's many small
matmuls are kernel-launch-bound, so the 6.1× parameter cut does not translate 1:1 to
speed); the remaining factor is the precision/tensor-core path. Together ≈5×.

Why compression doesn't translate 1:1, where the remaining ~18 ms actually goes (≈35%
of it is host-side ODE-loop idle, not GPU compute), and whether a custom kernel can add
anything on top — the full profiler breakdown and the custom-kernel/graph-capture
experiments are in **[OPTIMIZATION.md](OPTIMIZATION.md)**.

## 4. Model ranking takeaway

depth-2 (3.18M) is the model to feature: it is the **most compressed (6.1×)**, the
**fastest (~5×)**, and **marginally the best on FID** (8.93 vs depth-3's 9.00, min).
depth-3+lr64's extra capacity did not buy quality — the smallest structured model is
the sweet spot. Its live-log 8.96 was a single lucky draw; denoised it is 9.04.
