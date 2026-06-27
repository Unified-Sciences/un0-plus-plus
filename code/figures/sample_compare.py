"""Side-by-side CIFAR-10 sample grids: released dense (19.4M) vs our Monarch
depth-2 (3.2M). Same class layout, same fixed seed, NO cherry-picking -- the
visual companion to the matched clean-FID numbers (8.90 vs 8.99)."""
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
PER = 8          # samples per class (columns)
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
    imgs = model.sample_images(cids, generator=g)          # (80,3,32,32) in [0,1]
    grid = make_grid(imgs, nrow=PER, padding=2, pad_value=1.0)
    return grid.permute(1, 2, 0).clamp(0, 1).cpu().numpy()

seed_everything(SEED)
dense = ConditionalImplicitKuramotoGenerator.from_pretrained("cifar10/n4096", device="cuda").eval()
grid_d = gen_grid(dense)
del dense; torch.cuda.empty_cache()

mon = load_monarch(os.path.expanduser("~/ckpt_monarch_n4096/epoch_1100.pt"))
grid_m = gen_grid(mon)

# individual panels (in case they're wanted separately)
plt.imsave(os.path.expanduser("~/un0_dense.png"), grid_d)
plt.imsave(os.path.expanduser("~/un0_ours.png"), grid_m)

fig, axes = plt.subplots(1, 2, figsize=(12, 8))
panels = [
    (grid_d, "Unconventional AI — dense\n19.4M params  ·  clean-FID 8.90"),
    (grid_m, "Ours — Monarch depth-2\n3.2M params (6.1x smaller)  ·  clean-FID 8.99"),
]
H = grid_d.shape[0]
cell = H / NUM_CLASSES
yticks = [cell * (i + 0.5) for i in range(NUM_CLASSES)]
for ax, (grid, title) in zip(axes, panels):
    ax.imshow(grid)
    ax.set_title(title, fontsize=12)
    ax.set_yticks(yticks); ax.set_yticklabels(CLASSES, fontsize=9)
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
fig.suptitle("Un-0 CIFAR-10 class-conditional samples  (random, fixed seed, no cherry-picking)",
             fontsize=13)
plt.tight_layout()
plt.savefig(os.path.expanduser("~/un0_compare.png"), dpi=150, bbox_inches="tight")
print("SAVED ~/un0_compare.png ~/un0_dense.png ~/un0_ours.png")
