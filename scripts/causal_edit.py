# causal_edit.py: changes the brightness of a mass in a scan and asks the model again (see paper/causal_plan.md).
# Run: python scripts/causal_edit.py test    (checks the code on made-up scans, uses no patient)
#      python scripts/causal_edit.py run     (needs models/cv_1_fold0..4.pt)
# Saves: outputs/paper/causal_1.csv, one row per patient and edit

import os
import sys
import csv
import json
import random
import numpy as np
import torch
from scipy import ndimage
from unet import UNet

device = "mps" if torch.backends.mps.is_available() else "cpu"
STEPS = [-60, -40, -20, 0, 20, 40, 60, 80]
folder = "data/Task07_Pancreas"

# How strong the edit is at each voxel: 0 at the rim of the mask, 1 from 2 mm inwards.
def fade(mask, spacing):
    return np.clip(ndimage.distance_transform_edt(mask, sampling=spacing) / 2, 0, 1)

# Add a constant inside a mask. The scan itself is left alone.
def shift(hu, weight, by):
    return hu + np.round(by * weight).astype(np.int32)

# The probability map, prepared the same way as in training.
def ask(model, hu):
    small = (((hu.clip(-100, 240) + 100) / 340)[:, ::2, ::2] * 255).astype(np.uint8)
    x = torch.from_numpy(small.astype(np.float32) / 255).unsqueeze(1)
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(model(x[i:i + 16].to(device))[:, 0]).cpu().numpy() for i in range(0, len(x), 16)])

# Control B: a compact piece of normal pancreas with as many voxels as the mass.
def pancreas_piece(organ, count):
    if organ.sum() < 2 * count:
        return None
    spots = np.argwhere(organ)
    middle = spots[np.linalg.norm(spots - spots.mean(0), axis=1).argmin()]
    near = spots[np.argsort(np.linalg.norm(spots - middle, axis=1))[:count]]
    piece = np.zeros_like(organ)
    piece[tuple(near.T)] = True
    return piece

# Control C: the mass shape, moved sideways into soft tissue outside the pancreas.
def moved_shape(mass, label, hu, spacing):
    banned = ndimage.distance_transform_edt(label == 0, sampling=spacing) < 5
    z, y, x = np.where(mass)
    options = [(dy, dx) for dy in range(-160, 161, 8) for dx in range(-160, 161, 8)]
    for dy, dx in sorted(options, key=lambda o: o[0] ** 2 + o[1] ** 2):
        if (dy, dx) == (0, 0) or (y + dy).min() < 0 or (x + dx).min() < 0 or (y + dy).max() >= mass.shape[1] or (x + dx).max() >= mass.shape[2]:
            continue
        there = (z, y + dy, x + dx)
        if not banned[there].any() and 0 < hu[there].mean() < 150 and ((hu[there] > -50) & (hu[there] < 200)).mean() > 0.95:
            spot = np.zeros_like(mass)
            spot[there] = True
            return spot
    return None

# Share of a region inside the outline, and its mean probability.
def read(prob, region):
    small = region[:, ::2, ::2]
    return (prob[small] > 0.5).mean(), prob[small].mean()

# Every edit for one patient. Returns rows of (edit, achieved shift, share, probability, voxels).
def patient(model, hu, label, spacing):
    hu = hu.astype(np.int32)
    mass, organ = label == 2, label == 1
    wm, wo = fade(mass, spacing), fade(organ, spacing)
    m, o = hu[mass].mean(), hu[organ].mean()
    rows = []
    def add(name, edited, region):
        share, prob = read(ask(model, edited), region)
        rows.append([name, float((edited - hu)[region].mean()), float(share), float(prob), int(region.sum())])
    for by in STEPS:
        add(f"mass{by:+d}", shift(hu, wm, by), mass)
    add("mass_match", shift(hu, wm, o - m), mass)
    add("mass_to20", shift(hu, wm, min(0, 20 - m)), mass)
    add("pancreas_to_mass", shift(hu, wo, m - o), mass)
    for by in [-40, 40]:
        add(f"both{by:+d}", shift(shift(hu, wm, by), wo, by), mass)
    piece = pancreas_piece(organ, int(mass.sum()))
    if piece is not None:
        add("piece_before", hu, piece)
        add("piece_to_mass", shift(hu, fade(piece, spacing), m - o), piece)
    spot = moved_shape(mass, label, hu, spacing)
    if spot is not None:
        add("spot_before", hu, spot)
        add("spot_to_pancreas", shift(hu, fade(spot, spacing), o - hu[spot].mean()), spot)
    return rows

# Check the machinery on a made-up scan with a made-up model. No patient is used.
def test():
    rng = np.random.default_rng(0)
    hu = rng.normal(40, 10, (8, 128, 128)).astype(np.int16)
    label = np.zeros_like(hu, dtype=np.uint8)
    label[2:6, 40:70, 40:80] = 1
    label[3:6, 70:84, 60:74] = 2
    hu[label == 1] += 60
    hu[label == 2] -= 20
    spacing = (2.5, 0.8, 0.8)
    class Bright(torch.nn.Module):    # A pretend model: anything brighter than 70 HU is pancreas.
        def forward(self, x):
            return (x - (70 + 100) / 340) * 400
    model = Bright().to(device)
    rows = {r[0]: r for r in patient(model, hu, label, spacing)}
    original = read(ask(model, hu.astype(np.int32)), label == 2)
    assert rows["mass+0"][2] == original[0] and rows["mass+0"][1] == 0, "control A must reproduce the original"
    assert rows["mass+80"][2] > rows["mass+0"][2] + 0.5, "a brightness model must react to brightness"
    assert abs(rows["mass+20"][1]) > 5, "the edit must reach the voxels"
    assert "spot_before" in rows and "piece_before" in rows, "both controls must exist here"
    assert rows["spot_to_pancreas"][2] > rows["spot_before"][2] + 0.3, "this pretend model adds any bright blob, and control C must catch it"
    e = shift(hu.astype(np.int32), fade(label == 2, spacing), 60)
    assert ((e != hu) & (label != 2)).sum() == 0, "the edit must not leak outside the mass"
    assert hu.std() > 5 and np.ptp((e - hu)[label == 2]) <= 60, "texture must be kept"
    print("all checks passed")
    for r in rows.values():
        print(f"  {r[0]:18s} shift {r[1]:6.1f}  share {r[2]:.2f}  prob {r[3]:.2f}")

def run():
    import SimpleITK as sitk
    names = sorted(json.load(open("splits.json"))["train"])
    random.Random(42).shuffle(names)
    for k in range(5):
        path = f"outputs/paper/causal_1_fold{k}.csv"
        if os.path.exists(path):
            continue
        model = UNet(width=16).to(device)
        model.load_state_dict(torch.load(f"models/cv_1_fold{k}.pt", map_location=device))
        model.eval()
        lines = []
        for name in names[k::5]:
            scan = sitk.ReadImage(folder + "/imagesTr/" + name)
            label = sitk.GetArrayFromImage(sitk.ReadImage(folder + "/labelsTr/" + name))
            hu = sitk.GetArrayFromImage(scan)
            sx, sy, sz = scan.GetSpacing()
            z = np.where((label > 0).any(axis=(1, 2)))[0]     # The slices with pancreas or mass are enough.
            keep = slice(max(z.min() - 1, 0), z.max() + 2)
            for r in patient(model, hu[keep], label[keep], (sz, sy, sx)):
                lines.append([name.replace(".nii.gz", ""), k, round(float(hu[label == 2].mean()), 2), round(float(hu[label == 1].mean()), 2)] + r)
            print(name, flush=True)
        with open(path, "w", newline="") as f:
            csv.writer(f).writerows([["patient", "fold", "mass_hu", "pancreas_hu", "edit", "achieved_shift", "share", "prob", "voxels"]] + lines)

if __name__ == "__main__":
    test() if sys.argv[1] == "test" else run()
