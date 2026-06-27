# Environment

The exact machine and software stack that produced every number in this repo (FID,
latency/throughput, the profiler breakdown, and the custom-kernel microbenchmarks).
Pinned so the experiments can be rerun byte-for-byte after the GPU boxes are gone.

## Hardware

| | |
|---|---|
| GPU | **NVIDIA A100-SXM4-80GB** (80 GB HBM2e) |
| GCP machine type | `a2-ultragpu-1g`, zone `us-central1-a` |
| NVIDIA driver | **580.159.03** |
| CUDA (driver max, `nvidia-smi`) | 13.0 |
| CUDA (torch runtime) | **12.9** (`torch.version.cuda`) |
| cuDNN | 9.10.2 (`torch.backends.cudnn.version() == 91002`) |
| OS | Ubuntu 22.04.5 LTS |
| Kernel | 6.8.0-1060-gcp |

The latency/throughput **T4** column in [RESULTS.md](RESULTS.md) was measured on an
ephemeral `n1-standard-8` + 1× `nvidia-tesla-t4` instance (fp16 autocast path instead of
the A100's bf16), provisioned fresh with the same install recipe below and torn down
after the run. The A100 above produced all FID numbers, the A100 latency column, and the
entire [OPTIMIZATION.md](OPTIMIZATION.md) investigation.

## Software

Python **3.10.12**. The reproduction-critical packages (exact versions we ran):

| Package | Version |
|---|---|
| torch | **2.9.1+cu129** |
| triton | **3.5.1** |
| torchvision | 0.24.1+cu129 |
| torchdiffeq | 0.2.5 |
| numpy | 2.2.6 |
| scipy | 1.15.3 |
| clean-fid | 0.1.35 |
| Pillow | 12.1.1 |
| einops | 0.8.2 |
| matplotlib | 3.10.9 |
| safetensors | 0.7.0 |
| huggingface_hub | 1.13.0 |

Machine-usable pins: [`requirements-lock.txt`](requirements-lock.txt).

### Why pin, and a caveat

Upstream Un-0's `pyproject.toml` only declares *minimums* (`torch>=2.11.0`,
`torchvision>=0.26.0`, `requires-python>=3.11`). We actually ran **below** those
minimums (torch 2.9.1, Python 3.10.12) — a fresh `uv sync` would therefore install a
*different* torch and could shift the latency numbers (kernel selection and Inductor
fusion both depend on the torch/triton version). **Reproduce the reported numbers with
the pins above, not the upstream defaults.** The model code itself runs fine under either.

## Full reproduction recipe

```bash
# 1. a CUDA GPU + matching NVIDIA driver (we used 580.159.03; any driver exposing
#    CUDA >= 12.9 works, since torch ships its own 12.9 runtime).

# 2. python 3.10/3.11 venv, then the exact stack:
pip install torch==2.9.1 torchvision==0.24.1 \
    --index-url https://download.pytorch.org/whl/cu129     # brings triton 3.5.1
pip install -r requirements-lock.txt

# 3. upstream Un-0 at the pinned commit + our patch (see README "Reproduce"):
git clone https://github.com/unconv-ai/Un-0 && cd Un-0
git checkout fec45baa1ba95f65d1190588606d653760c7293f
pip install -e . --no-deps          # --no-deps so step 2's pins are NOT overridden
cp /path/to/un0-plus-plus/patches/structured.py un0/structured.py
git apply /path/to/un0-plus-plus/patches/monarch_coupling.patch

# 4. run any experiment (checkpoints are committed in this repo):
python code/eval/eval_monarch.py --checkpoint checkpoints/depth2_ep1100.pt --seed 42
bash code/bench/run_bench.sh
bash code/kernels/run_kernels.sh
```

`--no-deps` on the editable install is the load-bearing detail: it keeps the pinned
torch/triton from step 2 instead of letting Un-0's `>=2.11` minimum pull a newer torch.

Upstream Un-0 commit: **`fec45baa1ba95f65d1190588606d653760c7293f`**.
