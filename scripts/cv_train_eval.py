# cv_train_eval.py: the confirmatory study from paper/analysis_plan.md.
# Trains a model 5 times, each time hiding one fifth of the 197 training patients, then scores the hidden ones.
# Run: python scripts/cv_train_eval.py 1    (small model)
#      python scripts/cv_train_eval.py 3    (3-slice model)
# Saves: outputs/paper/cv_SLICES_foldN.csv. A finished fold is skipped if you run it again.

import os
import sys
import csv
import json
import time
import random
import numpy as np
import torch
import SimpleITK as sitk
from scipy import ndimage
from unet import UNet

SLICES = int(sys.argv[1])
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 0    # Only for a quick test: use few batches and patients.
EPOCHS, BATCH, FOLDS = 5, 16, 5
BOX_MM = [0, 10, 20, 30]       # How far the box is grown.
GROW_MM = [0, 5, 10, 20]       # How far the outline itself is grown.
folder = "data/Task07_Pancreas"
device = "mps" if torch.backends.mps.is_available() else "cpu"

# Put the 197 patients in five groups, always the same way.
names = sorted(json.load(open("splits.json"))["train"])
random.Random(42).shuffle(names)
folds = [names[k::FOLDS] for k in range(FOLDS)]

# Load the slices and remember which patient each one came from.
data = np.load("data/slices/train" + ("" if SLICES == 1 else "3") + ".npz")
images, masks, owner = torch.from_numpy(data["images"]), torch.from_numpy(data["masks"]), data["patients"]
bce = torch.nn.BCEWithLogitsLoss()

# The same loss as train.py.
def loss_fn(guess, truth):
    sure = torch.sigmoid(guess)
    overlap = (sure * truth).sum()
    return bce(guess, truth) + 1 - (2 * overlap + 1) / (sure.sum() + truth.sum() + 1)

# Train on every slice except those of the hidden patients. The weights after the last epoch are kept.
def train(hidden):
    use = torch.from_numpy(np.where(~np.isin(owner, hidden))[0])
    assert not set(owner[use.numpy()]) & set(hidden)    # No hidden patient may leak in.
    torch.manual_seed(0)
    model = UNet(width=16, slices=SLICES).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(EPOCHS):
        start, model_loss = time.time(), 0
        model.train()
        order = use[torch.randperm(len(use))]
        batches = LIMIT or len(order) // BATCH
        for n in range(batches):
            pick = order[n * BATCH:(n + 1) * BATCH]
            x = images[pick]
            x = (x.unsqueeze(1) if SLICES == 1 else x).float().div(255).to(device)
            y = masks[pick].unsqueeze(1).float().to(device)
            loss = loss_fn(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model_loss += loss.item()
        print("   epoch", epoch + 1, "loss", round(model_loss / batches, 3), "minutes", round((time.time() - start) / 60, 1), flush=True)
    return model.eval()

# Share of the mass inside the box around a shape, for each margin, and the box volume in cm3.
def box_scores(shape, mass, spacing):
    out = []
    for mm in BOX_MM:
        if not shape.any():
            out += [0.0, 0.0]
            continue
        cut = []
        for axis, where in enumerate(np.where(shape)):
            grow = int(np.ceil(mm / spacing[axis]))
            cut.append(slice(max(where.min() - grow, 0), min(where.max() + grow + 1, shape.shape[axis])))
        box = mass[tuple(cut)]
        out += [box.sum() / mass.sum(), box.size * np.prod(spacing) / 1000]
    return out

header = ["patient", "fold", "dice", "pancreas_found", "mass_found", "mass_cm3", "mass_hu", "pancreas_hu", "thickness_mm"]
for kind in ["largest", "all"]:
    for mm in BOX_MM:
        header += [f"{kind}_box{mm}_mass", f"{kind}_box{mm}_cm3"]
for mm in GROW_MM:
    header += [f"grow{mm}_mass", f"grow{mm}_cm3"]

# Score one hidden patient on the whole scan.
def score(model, name):
    scan = sitk.ReadImage(folder + "/imagesTr/" + name)
    hu = sitk.GetArrayFromImage(scan)
    label_full = sitk.GetArrayFromImage(sitk.ReadImage(folder + "/labelsTr/" + name))
    sx, sy, sz = scan.GetSpacing()
    spacing = (sz, sy * 2, sx * 2)                       # Every second pixel is kept, so pixels are twice as wide.
    small = (((hu.clip(-100, 240) + 100) / 340)[:, ::2, ::2] * 255).astype(np.uint8)    # Same rounding as training.
    one = torch.from_numpy(small.astype(np.float32) / 255).unsqueeze(1)
    x = one if SLICES == 1 else torch.cat([torch.cat([one[:1], one[:-1]]), one, torch.cat([one[1:], one[-1:]])], dim=1)
    with torch.no_grad():
        outline = np.concatenate([(torch.sigmoid(model(x[i:i + 16].to(device))[:, 0]) > 0.5).cpu().numpy() for i in range(0, len(x), 16)])
    label = label_full[:, ::2, ::2]
    truth, organ, mass = label > 0, label == 1, label == 2
    row = [2 * (outline & truth).sum() / (outline.sum() + truth.sum()), (outline & organ).sum() / organ.sum(), (outline & mass).sum() / mass.sum(),
           (label_full == 2).sum() * sx * sy * sz / 1000, hu[label_full == 2].mean(), hu[label_full == 1].mean(), sz]
    pieces, count = ndimage.label(outline)
    largest = pieces == (np.bincount(pieces.ravel())[1:].argmax() + 1) if count else outline
    row += box_scores(largest, mass, spacing) + box_scores(outline, mass, spacing)
    # How far every voxel is from the outline, in mm.
    far = ndimage.distance_transform_edt(~outline, sampling=spacing) if count else np.full(outline.shape, np.inf)
    for mm in GROW_MM:
        row += [(far[mass] <= mm).mean(), (far <= mm).sum() * np.prod(spacing) / 1000]
    return [round(float(v), 4) for v in row]

for k, hidden in enumerate(folds):
    path = f"outputs/paper/cv_{SLICES}_fold{k}.csv" if not LIMIT else f"/tmp/cv_test_{SLICES}_{k}.csv"
    if os.path.exists(path) and not LIMIT:
        print("fold", k, "already done")
        continue
    print("fold", k, "hidden patients:", len(hidden), flush=True)
    model = train(hidden)
    if not LIMIT:
        torch.save(model.state_dict(), f"models/cv_{SLICES}_fold{k}.pt")
    start = time.time()
    rows = [[n.replace(".nii.gz", ""), k] + score(model, n) for n in (hidden[:2] if LIMIT else hidden)]
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    print("   scored in", round((time.time() - start) / 60, 1), "minutes", flush=True)
    if LIMIT:
        assert len(rows[0]) == len(header)
        break
