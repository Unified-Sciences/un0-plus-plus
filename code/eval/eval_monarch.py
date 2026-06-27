"""Config-faithful FID re-evaluation of a saved checkpoint. Rebuilds the EXACT
architecture from the checkpoint's stored config (coupling_type/depth/lowrank,
relativization, etc. -- which the stock eval.py ignores), then computes clean-FID
for a given seed. Run across seeds to denoise the single-draw training-time FID."""
import sys, os, argparse, torch
sys.path.insert(0, os.path.expanduser("~/un0_repo"))
from un0.data import NUM_CLASSES
from un0.metrics import compute_fid
from un0.model import build_cifar10_model
from un0.common import seed_everything

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--num-samples", type=int, default=50000)
ap.add_argument("--batch-size", type=int, default=512)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

seed_everything(int(a.seed))
dev = "cuda"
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
model.load_state_dict(s["model"])
model.eval()
fid = compute_fid(model, num_samples=int(a.num_samples), num_classes=NUM_CLASSES,
                  batch_size=int(a.batch_size), device=dev)
print(f"EVAL ckpt={os.path.basename(a.checkpoint)} epoch={s.get('epoch')} "
      f"seed={a.seed} n={a.num_samples} FID={fid:.4f}", flush=True)
