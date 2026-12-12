# train_3d.py: the 3D study from paper/plan_3d.md.
# Trains a 3D model 5 times, each time hiding one fifth of the 197 training patients, then scores the hidden ones.
# Run: python scripts/train_3d.py        (needs data/volumes from make_volumes.py)
# Saves: models/cv3d_foldK.pt and outputs/paper/cv3d_foldK.csv. A finished fold is skipped if you run it again.

import os
import sys
import csv
import json
import time
import random
import numpy as np
import torch
import torch.nn.functional as F
import SimpleITK as sitk
from monai.networks.nets import UNet
from monai.losses import DiceCELoss
from monai.inferers import sliding_window_inference

STEPS, BATCH, PATCH = 4000, 4, (48, 96, 96)     # Patch is slices, rows, columns.
TEST = len(sys.argv) > 1 and sys.argv[1] == "test"    # A quick check: few steps, two patients, nothing saved.
folder = "data/Task07_Pancreas"
device = "mps" if torch.backends.mps.is_available() else "cpu"

# The same five groups as the 2D study.
names = sorted(json.load(open("splits.json"))["train"])
random.Random(42).shuffle(names)
folds = [names[k::5] for k in range(5)]

# Load every volume once. They fit in memory.
volumes = {}
for name in names:
    d = np.load("data/volumes/" + name.replace(".nii.gz", ".npz"))
    volumes[name] = (d["image"], d["mask"] > 0)    # Pancreas and mass count as one thing.

# Cut one cube out of a volume. Pad first if the volume is too small.
def cube(image, mask, rng, on_pancreas):
    pad = [(0, max(0, p - s)) for p, s in zip(PATCH, image.shape)]
    image, mask = np.pad(image, pad), np.pad(mask, pad)
    if on_pancreas:
        middle = np.argwhere(mask)[rng.integers(mask.sum())]    # A random pancreas voxel is the middle.
    else:
        middle = [rng.integers(s) for s in image.shape]          # Anywhere in the scan.
    start = [int(np.clip(m - p // 2, 0, s - p)) for m, p, s in zip(middle, PATCH, image.shape)]
    cut = tuple(slice(a, a + p) for a, p in zip(start, PATCH))
    return image[cut], mask[cut]

# Train on every patient except the hidden ones. The weights after the last step are kept.
def train(hidden):
    use = [n for n in names if n not in hidden]
    assert not set(use) & set(hidden)    # No hidden patient may leak in.
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = UNet(spatial_dims=3, in_channels=1, out_channels=1, channels=(16, 32, 64, 128, 256),
                 strides=(2, 2, 2, 2), num_res_units=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = DiceCELoss(sigmoid=True)
    start, total = time.time(), 0
    for step in range(1, (20 if TEST else STEPS) + 1):
        pairs = [cube(*volumes[use[rng.integers(len(use))]], rng, on_pancreas=i % 2 == 0) for i in range(BATCH)]
        x = torch.from_numpy(np.stack([p[0] for p in pairs])[:, None].astype(np.float32) / 255).to(device)
        y = torch.from_numpy(np.stack([p[1] for p in pairs])[:, None].astype(np.float32)).to(device)
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
        if step % 200 == 0 or TEST and step == 20:
            print(f"   step {step} loss {total / (200 if step % 200 == 0 else step):.3f} minutes {(time.time() - start) / 60:.1f}", flush=True)
            total = 0
    return model.eval()

# Score one hidden patient on the same grid as the 2D study.
def score(model, name):
    image = torch.from_numpy(volumes[name][0][None, None].astype(np.float32) / 255).to(device)
    with torch.no_grad():
        prob = torch.sigmoid(sliding_window_inference(image, PATCH, 4, model, overlap=0.25))
    label = sitk.GetArrayFromImage(sitk.ReadImage(folder + "/labelsTr/" + name))[:, ::2, ::2]
    # Put the slices back where they were in the original scan.
    prob = F.interpolate(prob.cpu(), size=label.shape, mode="trilinear", align_corners=True)[0, 0].numpy()
    outline = prob > 0.5
    truth, organ, mass = label > 0, label == 1, label == 2
    return [2 * (outline & truth).sum() / (outline.sum() + truth.sum()), (outline & organ).sum() / organ.sum(), (outline & mass).sum() / mass.sum()]

for k, hidden in enumerate(folds):
    path = f"outputs/paper/cv3d_fold{k}.csv"
    if os.path.exists(path) and not TEST:
        print("fold", k, "already done")
        continue
    print("fold", k, "hidden patients:", len(hidden), flush=True)
    model = train(hidden)
    start = time.time()
    rows = [[n.replace(".nii.gz", ""), k] + [round(float(v), 4) for v in score(model, n)] for n in (hidden[:2] if TEST else hidden)]
    print("   scored in", round((time.time() - start) / 60, 1), "minutes", flush=True)
    if TEST:
        print("test run worked. Its scores mean nothing and are not saved.")
        break
    torch.save(model.state_dict(), f"models/cv3d_fold{k}.pt")
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([["patient", "fold", "dice", "pancreas_found", "mass_found"]] + rows)
