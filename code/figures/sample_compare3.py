"""Three-way CIFAR-10 sample grids: released dense (19.4M) vs our Monarch
depth-2 (3.2M, ep1100) vs Monarch depth-3+lr64 (4.0M, ep1200). Same class
layout, same fixed seed, NO cherry-picking. Labels show min (best-seed) clean-FID."""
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
    imgs = model.sample_images(cids, generator=g)
    grid = make_grid(imgs, nrow=PER, padding=2, pad_value=1.0)
    return grid.permute(1, 2, 0).clamp(0, 1).cpu().numpy()

seed_everything(SEED)
dense = ConditionalImplicitKuramotoGenerator.from_pretrained("cifar10/n4096", device="cuda").eval()
grid_d = gen_grid(dense); del dense; torch.cuda.empty_cache()

m2 = load_monarch(os.path.expanduser("~/ckpt_monarch_n4096/epoch_1100.pt"))
grid_2 = gen_grid(m2); del m2; torch.cuda.empty_cache()

m3 = load_monarch(os.path.expanduser("~/d3_epoch_1200.pt"))
grid_3 = gen_grid(m3); del m3; torch.cuda.empty_cache()

for name, grid in [("dense", grid_d), ("d2", grid_2), ("d3", grid_3)]:
    plt.imsave(os.path.expanduser(f"~/un0_{name}.png"), grid)

fig, axes = plt.subplots(1, 3, figsize=(16, 8))
panels = [
    (grid_d, "Unconventional AI — dense\n19.4M params  ·  clean-FID 8.88"),
    (grid_2, "Ours — Monarch depth-2\n3.2M params (6.1x smaller)  ·  clean-FID 8.93"),
    (grid_3, "Ours — Monarch depth-3+lr64\n4.0M params (4.9x smaller)  ·  clean-FID 9.00"),
]
H = grid_d.shape[0]
cell = H / NUM_CLASSES
yticks = [cell * (i + 0.5) for i in range(NUM_CLASSES)]
for j, (ax, (grid, title)) in enumerate(zip(axes, panels)):
    ax.imshow(grid)
    ax.set_title(title, fontsize=11)
    if j == 0:
        ax.set_yticks(yticks); ax.set_yticklabels(CLASSES, fontsize=9)
    else:
        ax.set_yticks([])
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
fig.suptitle("Un-0 CIFAR-10 class-conditional samples  (random, fixed seed, no cherry-picking of images;  FID = best of 2 seeds, same pipeline)",
             fontsize=12)
plt.tight_layout()
plt.savefig(os.path.expanduser("~/un0_compare3.png"), dpi=150, bbox_inches="tight")
print("SAVED ~/un0_compare3.png + per-model panels")
