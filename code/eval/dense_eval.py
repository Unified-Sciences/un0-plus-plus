"""Compute the RELEASED dense Un-0 model's FID on OUR exact clean-fid pipeline,
so the compressed-model number is comparable on the same ruler (the blog's 8.76
is the ADM suite; this is clean-fid, matching how we score our Monarch runs)."""
import sys, os, argparse, torch
sys.path.insert(0, os.path.expanduser("~/un0_repo"))
from un0.data import NUM_CLASSES
from un0.metrics import compute_fid
from un0.model import ConditionalImplicitKuramotoGenerator
from un0.common import seed_everything

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="cifar10/n4096")
ap.add_argument("--num-samples", type=int, default=50000)
ap.add_argument("--batch-size", type=int, default=512)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

seed_everything(int(a.seed))
model = ConditionalImplicitKuramotoGenerator.from_pretrained(a.name, device="cuda").eval()
nsteps = getattr(model, "num_steps", "?")
fid = compute_fid(model, num_samples=int(a.num_samples), num_classes=NUM_CLASSES,
                  batch_size=int(a.batch_size), device="cuda")
print(f"DENSE name={a.name} num_steps={nsteps} seed={a.seed} n={a.num_samples} FID={fid:.4f}", flush=True)
