"""Measure the bigger e2e lever the profile pointed at: the ~34% launch-gap idle.
CUDA-graph capture of the whole sample() replays the kernel sequence with ~zero
launch overhead -- no custom kernel needed. Compare baseline vs cudagraph e2e."""
import sys, os, time, torch
sys.path.insert(0, os.path.expanduser("~/un0_repo"))
from un0.model import build_cifar10_model

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dev, dt, B = "cuda", torch.bfloat16, 1024

m = build_cifar10_model(coupling_type="monarch", coupling_depth=2,
                        n_oscillators=4096, num_steps=10, solver="euler").to(dev).eval()
cids = torch.randint(0, 10, (B,), device=dev)

def run():
    with torch.no_grad(), torch.autocast("cuda", dtype=dt):
        return m.sample(cids)

# ---- baseline ----
for _ in range(8):
    run()
torch.cuda.synchronize()
t0 = time.time()
for _ in range(30):
    run()
torch.cuda.synchronize()
base = (time.time() - t0) / 30 * 1000
print(f"baseline e2e B={B}: {base:.2f} ms")

# ---- CUDA-graph capture of the full sample() ----
try:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_out = run()

    for _ in range(8):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()
    cg = (time.time() - t0) / 50 * 1000
    print(f"cudagraph e2e B={B}: {cg:.2f} ms   ->  {base/cg:.2f}x vs baseline")
    print(f"output finite: {bool(torch.isfinite(static_out).all().item())}")
except Exception as e:
    print(f"cudagraph capture failed: {type(e).__name__}: {e}")
