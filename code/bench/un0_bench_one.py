"""Single-config e2e latency measurement, run in its own process so torch.compile
state never leaks between configs (the multi-config version hit dynamo's recompile
limit and fell back to eager, understating later configs)."""
import sys, os, time, argparse, torch
sys.path.insert(0, os.path.expanduser("~/un0_repo"))
import torch._dynamo
torch._dynamo.config.recompile_limit = 32   # headroom for sample()'s few shape variants
from un0.model import build_cifar10_model

def build(kind):
    common = dict(n_oscillators=4096, num_steps=10, solver="euler")
    if kind == "dense":
        return build_cifar10_model(coupling_type="dense", **common)
    if kind == "monarch_d2":
        return build_cifar10_model(coupling_type="monarch", coupling_depth=2, **common)
    if kind == "monarch_d3_lr64":
        return build_cifar10_model(coupling_type="monarch", coupling_depth=3, coupling_lowrank=64, **common)
    raise ValueError(kind)

ap = argparse.ArgumentParser()
ap.add_argument("--kind", required=True)
ap.add_argument("--mode", required=True)        # stock | optimized
ap.add_argument("--batch", type=int, required=True)
ap.add_argument("--iters", type=int, default=20)
a = ap.parse_args()

cap = torch.cuda.get_device_capability(0)
opt_dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16   # Ampere+ bf16, Turing fp16
on = a.mode == "optimized"
torch.backends.cuda.matmul.allow_tf32 = on
torch.backends.cudnn.allow_tf32 = on

m = build(a.kind).to("cuda").eval()
p = sum(x.numel() for x in m.parameters())
cids = torch.randint(0, 10, (a.batch,), device="cuda")
g = torch.Generator(device="cuda")
def run():
    g.manual_seed(0)
    if on:
        with torch.no_grad(), torch.autocast("cuda", dtype=opt_dtype):
            return m.sample(cids, generator=g)
    with torch.no_grad():
        return m.sample(cids, generator=g)

for _ in range(5):       # warmup + compile
    out = run()
torch.cuda.synchronize()
t0 = time.time()
for _ in range(a.iters):
    out = run()
torch.cuda.synchronize()
dt = (time.time() - t0) / a.iters
prec = str(opt_dtype).replace("torch.", "") if on else "fp32"
print(f"RESULT kind={a.kind} mode={a.mode} batch={a.batch} params={p} "
      f"lat_ms={dt*1000:.3f} thr={a.batch/dt:.1f} prec={prec} "
      f"finite={bool(torch.isfinite(out).all().item())}", flush=True)
