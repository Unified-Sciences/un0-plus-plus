# Optimization & latency anatomy

The headline result (compression + the tensor-core inference path) lands the
compressed model at **~18 ms / batch-1024 sample on an A100, ~5.8× faster than the
released dense model as it ships** ([RESULTS.md](RESULTS.md)). This document answers
the next question a careful reader asks: **is there more on the table — a custom
kernel, a graph capture — and where do those remaining 18 ms actually go?**

We profiled the model end-to-end, wrote two custom Triton kernels, and tried two
whole-rollout graph levers. The conclusion up front: **the compressed model is already
close to its floor for reasonable engineering effort.** A custom kernel buys at most
~1.1× end-to-end and, once widened past the coupling, *loses* to `torch.compile`. The
remaining slack is host-side loop overhead — not kernel compute. Every number below is
reproducible with
[`code/kernels/run_kernels.sh`](code/kernels/run_kernels.sh); raw logs are in
[`results/`](results/) (A100-80GB, torch 2.9.1+cu129, Triton 3.5.1, bf16 path, batch 1024).

### Two things called "kernels" — keep them separate

* **The tensor-core path** is what delivers the banked speedup in RESULTS.md: turning
  on TF32 + bf16/fp16 autocast so PyTorch *dispatches to* the optimized cuBLAS/cuDNN
  tensor-core kernels and `torch.compile` (Inductor) fuses the elementwise glue. No
  hand-written kernels — we route the work to the right library kernels and let the
  compiler fuse.
* **Custom kernels** are hand-written Triton/CUDA we author *on top of* that path. This
  document is the investigation into whether they add anything. They do not, materially —
  and the reason is instructive: the compiler is already a strong baseline here.

## 1. Where the 18 ms actually go

`torch.profiler` over the bf16 sampling path, batch 1024, 10 iterations
([`results/profile_breakdown.out`](results/profile_breakdown.out)):

```
e2e sample() B=1024: 18.41 ms        (wall clock, per sample call)
Self CUDA time total: 118.570 ms     -> 11.86 ms/iter actually on the GPU
```

So **~11.9 ms of the 18.4 ms is GPU-busy; the other ~6.5 ms (≈35%) is host-side idle** —
the Python ODE rollout loop (`torchdiffeq`) launching kernels one step at a time, with
the GPU waiting between launches. That 35% is the single largest block, and no per-step
kernel can touch it.

Of the GPU-busy time, the top kernels:

| Kernel | % of GPU time | What it is |
|---|---|---|
| `internal::gemvx` | **23.2%** | the coupling matmul — lowered to an inefficient **GEMV**, not a GEMM |
| `triton_..._to_copy_mul` | 12.6% | bf16 cast + the `× K_scale` multiply |
| `sm80_xmma` + `cutlass` GEMMs/convs | ~30% | the image decoder (phases → 32×32 image) |
| `triton_..._cos_mul` recombine | 6.0% | the `ω + cos·ws − sin·wc` velocity assembly |
| `triton_..._clone_permute_transpose` | 1.2% | the Monarch block↔element transpose |
| remainder | ~27% | sin/cos, indexing, gathers, casts, memcpy |

Two findings drive everything that follows:

1. **The coupling is still the single biggest compute slice (~23%) even after
   compression** — because Monarch's small per-block matmuls lower to a memory-bound
   **GEMV**, leaving tensor cores idle. That is exactly what a custom kernel can fix.
2. **A third of wall-time is host-side orchestration**, not GPU math. That is *not*
   something a kernel can fix — it needs the rollout loop itself to change.

## 2. Custom coupling kernel — wins the coupling, ~1.1× end-to-end ceiling

[`code/kernels/monarch_triton.py`](code/kernels/monarch_triton.py) fuses each depth-2
Monarch factor into **one Triton launch**: a tensor-core block matmul (`tl.dot`) whose
*output index folds the block↔element transpose*, so the whole coupling is 2 launches
with no transpose/clone materialization and no GEMV — instead of the ~6 launches
(GEMV + transpose + casts) the compiled path emits.

It is correct and it is faster than `torch.compile` *on the coupling in isolation*
([`results/kernel_coupling_microbench.out`](results/kernel_coupling_microbench.out)):

```
[correctness] true-fp32 dot: max_rel=0.000e+00 (bit-exact)   |   tf32 dot: 1.36e-3
[fp32  B=1024] eager=0.264  compiled=0.246  triton=0.229 ms   (1.07× vs compiled)
[bf16  B=1024] compiled=0.301  triton=0.224 ms               (1.34× vs compiled)
```

So the kernel does its job: **1.34× on the coupling in bf16.** But the coupling matmul
is ~23% of end-to-end compute, so by Amdahl this is worth **~1.1× end-to-end at best** —
and that ceiling ignores the 35% host idle, which the kernel leaves untouched. A real
win, but a small one, and not where the time is.

## 3. Widening the kernel to the whole velocity step — `torch.compile` wins

The natural next move is to *not* stop at the coupling: fuse the entire per-step
right-hand side — sin/cos, both Monarch factors, the `× K_scale`, and the
`ω + cos·ws − sin·wc` recombine — into one path
([`code/kernels/fused_velocity.py`](code/kernels/fused_velocity.py)). This collapses
~10 launches/step to ~5 and removes the cast traffic the profile flagged.

It is correct — and it is **slower than `torch.compile`**
([`results/kernel_velocity_microbench.out`](results/kernel_velocity_microbench.out)):

```
[velocity correctness] true-fp32 max_rel=1.70e-7  (OK)
[fp32 B=1024] compiled=0.486  fused-kernel=0.585 ms   (0.83× — slower)
[bf16 B=1024] compiled=0.356  fused-kernel=0.512 ms   (0.69× — slower)
```

This is the key negative result of the investigation. The moment the kernel widens to
the whole step, **Inductor beats it** — because the compiler is already doing the fusion
well: it computes sin/cos **once** and reuses them, folds the recombine into the matmul
epilogues, and picks good matmul kernels. The hand-written version recomputes trig for
the sin and cos paths and its fixed 64×64 tiles don't match what Inductor selects. The
coupling-only win in §2 exists precisely *because* it attacks the one primitive
(GEMV→GEMM) the compiler lowers badly; give the compiler back the surrounding
elementwise work and it wins.

**Lesson:** on this model, `torch.compile` is a strong baseline for everything except
the isolated structured matmul. Hand-writing a wider kernel competes with the compiler
and loses.

## 4. The bigger target: the 35% host idle

The largest block isn't compute — it's the ~6.5 ms of host-side idle in the Python ODE
loop (§1). Eliminating it means replaying the whole 10-step rollout as one captured
sequence so the GPU never waits on Python between steps. Two attempts:

**(a) `torch.compile(mode="reduce-overhead")`** — torch's managed CUDA graphs
([`results/e2e_reduce_overhead.out`](results/e2e_reduce_overhead.out)):

```
baseline (default compile)   e2e B=1024: 17.82 ms
reduce-overhead (cudagraphs) e2e B=1024: 18.61 ms   ->  0.96× (no help)
```

**(b) Manual `torch.cuda.CUDAGraph()` capture of the entire `sample()`**
([`results/e2e_cudagraph.out`](results/e2e_cudagraph.out)):

```
baseline e2e B=1024: 17.95 ms
cudagraph capture failed: cudaErrorStreamCaptureInvalidated
```

Neither lands, for the same underlying reason: the model already runs `torch.compile`
internally, and its compiled regions manage their *own* CUDA-graph trees. You cannot
wrap an outer manual capture around them (stream capture is invalidated), and the
managed-cudagraph mode can't graph across the Python solver loop that sits *between* the
compiled regions. Recovering this 35% requires re-plumbing the rollout itself — a single
fixed-step, static-shape, graph-safe loop that owns the whole capture — which is a
solver/integration rewrite, not a kernel.

## Bottom line

| Lever | Measured effect | Verdict |
|---|---|---|
| Compression + tensor-core path (RESULTS.md) | **~5.8× e2e** | banked, shipping |
| Custom coupling kernel (Triton, tensor-core) | 1.34× on coupling → **~1.1× e2e** | real but small; correct (bit-exact fp32) |
| Custom whole-velocity kernel | **0.69× — slower than `torch.compile`** | dead end; the compiler already fuses |
| Managed cudagraphs (`reduce-overhead`) | 0.96× | no help |
| Manual full-rollout CUDA-graph capture | capture fails (nested graph trees) | needs a rollout rewrite, not a kernel |
| Fewer solver steps (10 → 6–7) | ~1.4–1.6× (algorithmic) | not measured; would need an FID re-check |

The compressed model is near its practical floor: the banked ~5.8× stands, a custom
kernel adds at most ~1.1× and only by attacking the one GEMV the compiler lowers badly,
and the largest remaining block — the 35% host-loop idle — is an integration-loop
problem, not a kernel. The one lever left untouched is algorithmic rather than a kernel:
fewer solver steps (10 → 6–7), ~1.4–1.6× if an FID re-check confirms quality holds.

## Reproduce

```bash
# upstream Un-0 patched and at ~/un0_repo (see README "Reproduce"); then:
bash code/kernels/run_kernels.sh        # writes logs/, mirrors results/*.out
```

| Script | Produces | Log |
|---|---|---|
| [`profile_monarch.py`](code/kernels/profile_monarch.py) | per-kernel + idle breakdown | [`profile_breakdown.out`](results/profile_breakdown.out) |
| [`monarch_triton.py`](code/kernels/monarch_triton.py) | coupling kernel vs compiled | [`kernel_coupling_microbench.out`](results/kernel_coupling_microbench.out) |
| [`fused_velocity.py`](code/kernels/fused_velocity.py) | whole-step kernel vs compiled | [`kernel_velocity_microbench.out`](results/kernel_velocity_microbench.out) |
| [`e2e_levers.py`](code/kernels/e2e_levers.py) | manual CUDA-graph capture | [`e2e_cudagraph.out`](results/e2e_cudagraph.out) |
| [`e2e_levers2.py`](code/kernels/e2e_levers2.py) | `reduce-overhead` recompile | [`e2e_reduce_overhead.out`](results/e2e_reduce_overhead.out) |
