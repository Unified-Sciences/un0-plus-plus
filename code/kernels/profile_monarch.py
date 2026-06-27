"""Where does the depth-2 model's inference time actually go? Decide if a fused
Monarch kernel is worth writing (is the coupling still a real slice post-compression,
and is it launch-bound?). Runs in the bf16 deploy path."""
import sys, os, time, torch
sys.path.insert(0, os.path.expanduser("~/un0_repo"))
from un0.model import build_cifar10_model
from un0.structured import MonarchCoupling
from torch.profiler import profile, ProfilerActivity

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dev, dt, B = "cuda", torch.bfloat16, 1024

m = build_cifar10_model(coupling_type="monarch", coupling_depth=2,
                        n_oscillators=4096, num_steps=10, solver="euler").to(dev).eval()
cids = torch.randint(0, 10, (B,), device=dev)
def run():
    with torch.no_grad(), torch.autocast("cuda", dtype=dt):
        return m.sample(cids)

for _ in range(5):
    run()
torch.cuda.synchronize()

t0 = time.time()
for _ in range(20):
    run()
torch.cuda.synchronize()
print(f"=== e2e sample() B={B}: {(time.time()-t0)/20*1000:.2f} ms ===\n")

with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(10):
        run()
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=22))

# standalone MonarchCoupling cost at the per-step shape
mc = MonarchCoupling(4096, depth=2).to(dev).eval()
x = torch.randn(B, 4096, device=dev)
def mcrun():
    with torch.no_grad(), torch.autocast("cuda", dtype=dt):
        return mc(x)
for _ in range(20):
    mcrun()
torch.cuda.synchronize()
t0 = time.time(); N = 300
for _ in range(N):
    mcrun()
torch.cuda.synchronize()
per = (time.time()-t0)/N*1000
print(f"\n=== standalone MonarchCoupling fwd B={B}: {per:.4f} ms/call ===")
print(f"~coupling calls/sample = num_steps*2 = 20  ->  est coupling share ~ {per*20:.2f} ms")
