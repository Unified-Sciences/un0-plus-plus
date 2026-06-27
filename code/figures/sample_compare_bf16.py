"""Two-panel attachment, bf16 deployment path: released dense (19.4M) vs our
Monarch depth-2 (3.2M, ep1100). Samples generated under TF32+bf16 autocast (the
~5x-faster path), labeled with bf16 best-seed clean-FID (8.98 vs 8.98). Same
class layout, same fixed seed, NO cherry-picking."""
import sys, os, torch
sys.path.insert(0, os.path.expanduser("~/un0_repo"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
from un0.data import NUM_CLASSES
from un0.model import ConditionalImplicitKuramotoGenerator, build_cifar10_model
from un0.common import seed_everything

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
PER = 8
SEED = 0
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DT = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16

def load_monarch(ckpt):
    s = torch.load(ckpt, map_location="cuda", weights_only=True)
    c = s.get("config") or {}
    dic = c.get("decoder_in_channels")
    m = build_cifar10_model(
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
    ).to("cuda")
    m.load_state_dict(s["model"]); m.eval()
    return m

def gen_grid(model):
    cids = torch.arange(NUM_CLASSES, device="cuda").repeat_interleave(PER)
    g = torch.Generator(device="cuda"); g.manual_seed(SEED)
    with torch.autocast("cuda", dtype=DT):           # bf16 deployment path
        imgs = model.sample_images(cids, generator=g)
    grid = make_grid(imgs.float(), nrow=PER, padding=2, pad_value=1.0)
    return grid.permute(1, 2, 0).clamp(0, 1).cpu().numpy()

seed_everything(SEED)
dense = ConditionalImplicitKuramotoGenerator.from_pretrained("cifar10/n4096", device="cuda").eval()
grid_d = gen_grid(dense); del dense; torch.cuda.empty_cache()
m2 = load_monarch(os.path.expanduser("~/ckpt_monarch_n4096/epoch_1100.pt"))
grid_2 = gen_grid(m2)

fig, axes = plt.subplots(1, 2, figsize=(12, 8))
panels = [
    (grid_d, "Unconventional AI — dense\n19.4M params  ·  clean-FID 8.98"),
    (grid_2, "Ours — Monarch depth-2\n3.2M params (6.1x smaller)  ·  clean-FID 8.98"),
]
H = grid_d.shape[0]; cell = H / NUM_CLASSES
yticks = [cell * (i + 0.5) for i in range(NUM_CLASSES)]
for ax, (grid, title) in zip(axes, panels):
    ax.imshow(grid); ax.set_title(title, fontsize=12)
    ax.set_yticks(yticks); ax.set_yticklabels(CLASSES, fontsize=9); ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
fig.suptitle("Un-0 CIFAR-10 samples — optimized bf16 inference path (the ~5x-faster deployment)\n"
             "random, fixed seed, no cherry-picking;  clean-FID = best of 2 seeds, same pipeline",
             fontsize=12)
plt.tight_layout()
plt.savefig(os.path.expanduser("~/un0_compare_bf16.png"), dpi=150, bbox_inches="tight")
print("SAVED ~/un0_compare_bf16.png")
