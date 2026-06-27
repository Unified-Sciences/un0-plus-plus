# un0++: 6.1× smaller, 5–6× faster

[Un-0](https://github.com/unconv-ai/Un-0) is image generation with coupled Kuramoto
oscillators. **un0++** takes its released CIFAR-10 model — **`cifar10/n4096`** (19.4M
params) — and makes it **smaller and faster without losing quality**, two independent
ways that stack:

1. **A tensor-core inference path** — `cifar10/n4096` as released, same weights, no retraining.
   Switching generation to TF32 + mixed precision (bf16 on A100, fp16 on T4) routes the
   work onto the GPU's tensor-core units: **3.2–3.4× faster on a T4, up to 4.8× on an
   A100.** (No hand-written kernels — see [OPTIMIZATION.md](OPTIMIZATION.md) for why a
   custom kernel adds little here.)
2. **Model compression** — replace the dense O(n²) coupling matrix with a sub-quadratic
   **Monarch-structured** operator, trained from scratch: **6.1× fewer parameters at
   matched FID.** Stacked on the tensor-core path, that is **5–6× faster end-to-end** than
   the model as it ships today.

## TL;DR

We take Un-0's released CIFAR-10 model **`cifar10/n4096`** and make it **6.1× smaller and
up to 5.8× faster at the same clean-FID**:

| Metric | Released `cifar10/n4096` (dense) | **Ours** (depth-2 Monarch) |
|---|---|---|
| Parameters | 19.43M | **3.18M → 6.1× smaller** |
| clean-FID @ 50k (fp32 / bf16) | 8.86 / 8.98 | **8.93 / 8.98 → on par** |
| Throughput, T4 @ batch 1024 | 2,138 img/s | **10,631 img/s → ~5×** |
| Throughput, A100 @ batch 1024 | 10,015 img/s | **57,747 img/s → ~5.8×** |

Full numbers and methodology: **[RESULTS.md](RESULTS.md)**.

![dense vs depth-2, bf16 path, both clean-FID 8.98](figures/un0_compare_bf16.png)

*CIFAR-10 class-conditional samples, both models on the bf16 deployment path, same
seed, no cherry-picking. Left: released dense (19.4M). Right: ours (3.2M, 6.1×
smaller). Both clean-FID 8.98.*

## The idea

Un-0's dynamics are `dθ/dt = ω + Σⱼ Kᵢⱼ sin(θⱼ − θᵢ)`, where the coupling **K** is a
dense `n × n` learned matrix — **16.8M of the 19.4M params** at n=4096, and an O(n²)
cost every solver step. But the velocity only ever uses K through `x @ Kᵀ` (x = sin/cos
of the phases), so **K can be any learnable linear operator** — and a structured one
with a fast matvec makes the dominant cost sub-quadratic.

We replace K with **`MonarchCoupling`** (see [`patches/structured.py`](patches/structured.py)):
a depth-D product of square [Monarch](https://arxiv.org/abs/2204.00595) factors
(block-diagonal matmul + block↔element transpose), O(D·n^1.5) params and MACs, plus an
optional low-rank residual `(x·V)·Uᵀ` (U zero-init, so it starts as pure Monarch). The
dense code path is left byte-identical, so the change is opt-in via config.

### The change, in diffs

Two edits to `un0/model.py` carry the whole contribution (full patch:
[`patches/monarch_coupling.patch`](patches/monarch_coupling.patch); the new operator:
[`patches/structured.py`](patches/structured.py)).

**1. Construction — swap the dense `n × n` parameter for the sub-quadratic operator.**
This is where the **16.8M coupling params collapse to 0.5M**:

```diff
-        K_init = init_k_scale * k_init_scale * torch.randn(self.n, self.n)
-        K_init.fill_diagonal_(0.0)
-        self.K = nn.Parameter(K_init)
+        if self.coupling_type == "dense":
+            K_init = init_k_scale * k_init_scale * torch.randn(self.n, self.n)
+            K_init.fill_diagonal_(0.0)
+            self.K = nn.Parameter(K_init)
+        elif self.coupling_type == "monarch":
+            # sub-quadratic O(depth * n^1.5) coupling
+            self.coupling = MonarchCoupling(
+                self.n, depth=self.coupling_depth,
+                init_scale=init_k_scale, lowrank=self.coupling_lowrank,
+            )
```

**2. Forward — route sin/cos through the fast operator instead of the dense matmul.**
This is where the per-step cost drops from **O(n²) to O(n^1.5)**; the Kuramoto
angle-difference identity means there is no dense `K` to materialize:

```diff
-        K = (self.K - torch.diag_embed(self.K.diagonal())) * self._K_scale
-        main_vel = _kuramoto_velocity(theta_main, self.omega, K)
+        if self.coupling_type == "dense":
+            K = (self.K - torch.diag_embed(self.K.diagonal())) * self._K_scale
+            main_vel = _kuramoto_velocity(theta_main, self.omega, K)
+        else:
+            # structured coupling: sin/cos through the fast operator, then the
+            # standard Kuramoto angle-difference combination (self-term cancels).
+            sin_m, cos_m = torch.sin(theta_main), torch.cos(theta_main)
+            weighted_sin = self.coupling(sin_m) * self._K_scale
+            weighted_cos = self.coupling(cos_m) * self._K_scale
+            main_vel = self.omega + cos_m * weighted_sin - sin_m * weighted_cos
```

The dense branch is untouched, so `--coupling-type dense` reproduces the original
model exactly; `--coupling-type monarch` opts into the structured operator.

We trained the **depth-2** model from scratch on CIFAR-10 (n=4096, 1200 epochs): 0.52M
coupling params, **3.18M total (6.1× smaller)**, best **clean-FID 8.93** — on par with the
released dense baseline. Per-seed numbers and the bf16-path parity check are in
[RESULTS.md](RESULTS.md).

## How far can it be pushed?

Concretely, the two levers above take the A100 batch-1024 sample from **102 ms as it
ships today down to 17.7 ms** — the 5.8× headline. Can a custom kernel push it further? We
profiled the full sample end-to-end: **~35% of that runtime is host-side idle in the
Python ODE loop** (not GPU compute), and the GPU-busy time is already well-fused by
`torch.compile`. So the model sits close to its floor — a hand-written coupling kernel
buys only ~1.1× end-to-end, and a wider kernel loses to the compiler outright.

The full profiler breakdown, the custom Triton kernels, and the CUDA-graph / solver-step
experiments — with raw logs, reproducible via `bash code/kernels/run_kernels.sh` — are in
**[OPTIMIZATION.md](OPTIMIZATION.md)**.

## Reproduce

**Models are included** ([`checkpoints/`](checkpoints/)), so you can reproduce every
FID number without retraining. The dense baseline downloads automatically from
Hugging Face (`un-ai/Un-0`).

```bash
# 0. environment. For the EXACT versions that produced these numbers (torch 2.9.1+cu129,
#    triton 3.5.1, driver 580.159.03, ...) follow ENVIRONMENT.md — upstream's pyproject
#    only sets minimums and a plain `uv sync` installs a different torch.
git clone https://github.com/unconv-ai/Un-0 && cd Un-0
git checkout fec45baa1ba95f65d1190588606d653760c7293f
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu129
pip install -e . --no-deps && pip install -r /path/to/un0-plus-plus/requirements-lock.txt

# 1. apply the structured-coupling change
cp /path/to/un0-plus-plus/patches/structured.py un0/structured.py
git apply /path/to/un0-plus-plus/patches/monarch_coupling.patch

# 2. reproduce FID (uses the included checkpoints)
python code/eval/eval_monarch.py --checkpoint checkpoints/depth2_ep1100.pt --seed 42
python code/eval/eval_bf16.py    --checkpoint checkpoints/depth2_ep1100.pt --seed 42   # bf16 path
python code/eval/dense_eval.py   --name cifar10/n4096 --seed 42                        # dense baseline
#   or the full multi-seed sweeps: bash code/eval/sweep_eval.sh  /  sweep_bf16.sh

# 3. reproduce the latency/throughput benchmark (one process per config)
bash code/bench/run_bench.sh        # writes per-config RESULT lines

# 4. regenerate the comparison figures
python code/figures/sample_compare_bf16.py     # dense vs depth-2, bf16 path

# 5. reproduce the latency anatomy + custom-kernel investigation (OPTIMIZATION.md)
bash code/kernels/run_kernels.sh    # profiler breakdown, Triton kernels, graph levers

# 6. (optional) retrain from scratch
python -m un0.train_cifar10 --n-oscillators 4096 --num-steps 10 --solver euler \
  --epochs 1200 --batch-size 2048 --coupling-type monarch --coupling-depth 2 \
  --fid-every-epochs 50 --fid-num-samples 50000
```

## Repo map

```
README.md            this file
LICENSE              MIT
RESULTS.md           full FID / latency / throughput tables + speedup breakdown
OPTIMIZATION.md      latency anatomy + custom-kernel investigation (profile, Triton, graphs)
ENVIRONMENT.md       exact hardware/driver/CUDA + pinned library versions to reproduce
requirements-lock.txt  machine-usable version pins (the stack we actually ran)
patches/
  structured.py            MonarchCoupling — the new operator (drop into un0/)
  monarch_coupling.patch   model.py + train_cifar10.py wiring (apply to upstream fec45ba)
code/
  eval/    eval_monarch.py, eval_bf16.py, dense_eval.py + sweep_*.sh (config-faithful FID)
  bench/   un0_bench_one.py + run_bench.sh (per-config e2e latency)
  figures/ sample_compare*.py (the comparison grids)
  kernels/ monarch_triton.py, fused_velocity.py (custom kernels), profile_monarch.py,
           e2e_levers*.py (graph capture/reduce-overhead) + run_kernels.sh
checkpoints/
  depth2_ep1100.pt   the depth-2 model (clean-FID 8.93) — featured
  depth3_ep1200.pt   depth-3 variant (extra; see RESULTS.md)
results/   raw FID logs (.out) + latency_bench.csv + profile_breakdown.out,
           kernel_*_microbench.out, e2e_*.out (the OPTIMIZATION.md artifacts)
figures/   rendered comparison PNGs
```

## Hardware

Trained on GCP A100-80GB. Latency benchmarked on fresh T4 (n1-standard-8 +
nvidia-tesla-t4) and A100-80 (a2-ultragpu-1g) instances. FID re-eval, figures, and the
[OPTIMIZATION.md](OPTIMIZATION.md) kernel investigation on A100-80. Upstream Un-0 pinned
at commit `fec45ba`. **Full machine + pinned software stack (driver, CUDA, torch/triton,
every library version): [ENVIRONMENT.md](ENVIRONMENT.md).**

## Built on

[Un-0](https://github.com/unconv-ai/Un-0) by Unconventional AI (MIT). The released
dense CIFAR-10 weights (`un-ai/Un-0` on Hugging Face) are the baseline and are
downloaded automatically by the eval scripts. This repo contributes the
structured-coupling operator, the compressed models, and the eval/benchmark harness.
