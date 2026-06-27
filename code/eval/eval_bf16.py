"""clean-FID under the OPTIMIZED inference path (TF32 + bf16 autocast), identical
to un0_bench_one.py's 'optimized' mode -- to confirm the ~5x-faster bf16 path
preserves FID, so 'FID X at ~5x speed' is one claim, not two. Autocast wraps ONLY
generation (model.sample); the clean-fid Inception scoring stays fp32."""
import sys, os, argparse, torch
sys.path.insert(0, os.path.expanduser("~/un0_repo"))
from un0.data import NUM_CLASSES
from un0.metrics import compute_fid
from un0.model import build_cifar10_model, ConditionalImplicitKuramotoGenerator
from un0.common import seed_everything

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", default=None)   # monarch checkpoint
ap.add_argument("--name", default=None)         # dense via from_pretrained
ap.add_argument("--num-samples", type=int, default=50000)
ap.add_argument("--batch-size", type=int, default=512)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

seed_everything(int(a.seed))
dev = "cuda"
# optimized precision path, identical to un0_bench_one.py
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16

if a.name:
    model = ConditionalImplicitKuramotoGenerator.from_pretrained(a.name, device=dev).eval()
    tag = a.name
else:
    s = torch.load(a.checkpoint, map_location=dev, weights_only=True)
    c = s.get("config") or {}
    dic = c.get("decoder_in_channels")
    model = build_cifar10_model(
        n_oscillators=int(c.get("n_oscillators", 4096)),
        n_conditional_oscillators=int(c.get("n_conditional_oscillators", 8)),
        class_dropout_prob=float(c.get("class_dropout_prob", 0.1)),
        num_steps=int(c.get("num_steps", 10)),
        decoder_in_channels=(None if dic is None else int(dic)),
        parameterization=str(c.get("parameterization", "standard")),
        relativization=str(c.get("relativization", "mean_relative")),
        encoding=str(c.get("encoding", "sin_cos")),
        solver=str(c.get("solver", "euler")),
        coupling_type=str(c.get("coupling_type", "dense")),
        coupling_depth=int(c.get("coupling_depth", 2)),
        coupling_lowrank=int(c.get("coupling_lowrank", 0)),
    ).to(dev)
    model.load_state_dict(s["model"]); model.eval()
    tag = os.path.basename(a.checkpoint)

# autocast wraps ONLY generation; scoring (clean-fid Inception) runs fp32
_orig = model.sample
def _ac_sample(*args, **kwargs):
    with torch.autocast("cuda", dtype=dtype):
        return _orig(*args, **kwargs)
model.sample = _ac_sample

fid = compute_fid(model, num_samples=int(a.num_samples), num_classes=NUM_CLASSES,
                  batch_size=int(a.batch_size), device=dev)
print(f"BF16 tag={tag} prec={str(dtype).replace('torch.','')} seed={a.seed} "
      f"n={a.num_samples} FID={fid:.4f}", flush=True)
