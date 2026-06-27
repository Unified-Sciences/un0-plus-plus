"""Lever for the ~34% launch-gap idle: recompile the dynamics RHS with
mode='reduce-overhead' (torch's managed CUDA graphs). No custom kernel; just kills
per-step launch overhead inside the ODE loop. Measure e2e vs baseline."""
import sys, os, time, torch
sys.path.insert(0, os.path.expanduser("~/un0_repo"))
from un0.model import build_cifar10_model

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dev, dt, B = "cuda", torch.bfloat16, 1024

def build():
    return build_cifar10_model(coupling_type="monarch", coupling_depth=2,
                               n_oscillators=4096, num_steps=10, solver="euler").to(dev).eval()

cids = torch.randint(0, 10, (B,), device=dev)
def timed(m, iters=30, warm=8):
    def run():
        with torch.no_grad(), torch.autocast("cuda", dtype=dt):
            return m.sample(cids)
    for _ in range(warm):
        run()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        run()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters * 1000

m = build()
base = timed(m)
print(f"baseline (default compile)   e2e B={B}: {base:.2f} ms")

# recompile the dynamics RHS with reduce-overhead (managed cudagraphs)
try:
    dyn_mod = m.dynamics._orig_mod if hasattr(m.dynamics, "_orig_mod") else m.dynamics
    import torch._dynamo as _d; _d.reset()
    m.dynamics = torch.compile(dyn_mod, mode="reduce-overhead")
    ro = timed(m, iters=50, warm=15)
    print(f"reduce-overhead (cudagraphs) e2e B={B}: {ro:.2f} ms   ->  {base/ro:.2f}x vs baseline")
except Exception as e:
    print(f"reduce-overhead failed: {type(e).__name__}: {str(e)[:200]}")
