# cv3d_explore.py: looks for the reason the 3D model draws too little. Exploratory: written after the 3D result was seen.
# Run: python scripts/cv3d_explore.py
# Saves: outputs/paper/cv3d_explore.md and outputs/paper/fig_3d_examples.png

import json
import random
import numpy as np
import torch
import torch.nn.functional as F
import SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from monai.networks.nets import UNet
from monai.inferers import sliding_window_inference

PATCH = (48, 96, 96)
device = "mps" if torch.backends.mps.is_available() else "cpu"
names = sorted(json.load(open("splits.json"))["train"])
random.Random(42).shuffle(names)
folds = [names[k::5] for k in range(5)]

# The model's probability map on the original slices, as in train_3d.py.
def predict(model, name):
    d = np.load("data/volumes/" + name.replace(".nii.gz", ".npz"))
    image = torch.from_numpy(d["image"][None, None].astype(np.float32) / 255).to(device)
    with torch.no_grad():
        prob = torch.sigmoid(sliding_window_inference(image, PATCH, 4, model, overlap=0.25))
    label = sitk.GetArrayFromImage(sitk.ReadImage("data/Task07_Pancreas/labelsTr/" + name))[:, ::2, ::2]
    return F.interpolate(prob.cpu(), size=label.shape, mode="trilinear", align_corners=True)[0, 0].numpy(), label, d["image"]

# Numbers for one patient: drawn size against true size, and the share of mass inside at two cutoffs.
def measure(prob, label):
    truth, mass = label > 0, label == 2
    out = [(prob > 0.5).sum() / truth.sum()]
    for cut in [0.5, 0.3, 0.1]:
        o = prob > cut
        out += [2 * (o & truth).sum() / (o.sum() + truth.sum()), (o & mass).sum() / mass.sum()]
    return out

rows, seen, examples = {"hidden": [], "trained on": []}, [], []
for k in range(5):
    model = UNet(spatial_dims=3, in_channels=1, out_channels=1, channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2), num_res_units=2).to(device)
    model.load_state_dict(torch.load(f"models/cv3d_fold{k}.pt", map_location=device))
    model.eval()
    # Every hidden patient, and 8 patients this model trained on.
    trained = [n for n in names if n not in folds[k]][:8]
    for group, people in [("hidden", folds[k]), ("trained on", trained)]:
        for name in people:
            prob, label, image = predict(model, name)
            rows[group].append(measure(prob, label))
            if group == "hidden" and len(examples) < 4 and k == 3:
                examples.append((name, prob, label))
    print("fold", k, "done", flush=True)

out = ["# Why the 3D model draws too little. Exploratory, written after the 3D result was seen.\n",
       "| Patients | n | Drawn size / true size, median | Dice at 0.5 / 0.3 / 0.1 | Share of mass inside at 0.5 / 0.3 / 0.1 |", "|---|---|---|---|---|"]
for group, r in rows.items():
    r = np.array(r)
    out.append(f"| {group} | {len(r)} | {np.median(r[:, 0]):.2f} | {r[:, 1].mean():.3f} / {r[:, 3].mean():.3f} / {r[:, 5].mean():.3f} | "
               f"{r[:, 2].mean():.3f} / {r[:, 4].mean():.3f} / {r[:, 6].mean():.3f} |")
out.append("\nThe 2D model on the same hidden patients: Dice 0.666, share of mass inside 0.793 (cutoff 0.5).")
open("outputs/paper/cv3d_explore.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))

# Four hidden patients from fold 3, in the slice with the most pancreas.
fig, panels = plt.subplots(1, 4, figsize=(18, 5))
for panel, (name, prob, label) in zip(panels, examples):
    hu = sitk.GetArrayFromImage(sitk.ReadImage("data/Task07_Pancreas/imagesTr/" + name))[:, ::2, ::2]
    z = int((label > 0).sum(axis=(1, 2)).argmax())
    y, x = np.where(label[z] > 0)
    cut = np.s_[max(y.min() - 40, 0):y.max() + 40, max(x.min() - 40, 0):x.max() + 40]
    panel.imshow(hu[z][cut][::-1, ::-1], cmap="gray", vmin=-100, vmax=240)
    panel.imshow(prob[z][cut][::-1, ::-1], cmap="magma", alpha=0.35, vmin=0, vmax=1)
    for grid, color, style in [(label[z] == 1, "cyan", "--"), (label[z] == 2, "yellow", "-"), (prob[z] > 0.5, "magenta", "-")]:
        if grid[cut].any():
            panel.contour(grid[cut][::-1, ::-1], levels=[0.5], colors=color, linewidths=1.2, linestyles=style)
    panel.set_title(name.replace(".nii.gz", ""))
    panel.axis("off")
fig.suptitle("3D model, fold 3. Dashed cyan: expert pancreas. Yellow: expert mass. Magenta: 3D outline. Glow: 3D probability")
fig.tight_layout()
fig.savefig("outputs/paper/fig_3d_examples.png", dpi=90, facecolor="white")
