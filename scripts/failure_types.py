# failure_types.py: sorts every mostly missed mass by written rules (see paper/causal_plan.md). Brightness is never used for sorting.
# Run: python scripts/failure_types.py test   or   python scripts/failure_types.py run
# Saves: outputs/paper/failure_types.csv (one row per patient, missed or not)

import sys
import csv
import json
import random
import numpy as np
import torch
from scipy import ndimage

# The rules. Only shares, places and probabilities go in.
def sort_case(pancreas_found, mass_found, same_slices, gap_mm):
    if pancreas_found < 0.10:
        return "1 not found"
    if not same_slices:
        return "2 elsewhere"
    if gap_mm <= 3:
        return "3 cut at the edge" if mass_found >= 0.10 else "4 blocked out"
    return "5 separate"

# Everything about one patient. prob is the model's map, label has the same shape.
def describe(prob, label, spacing):
    outline, mass, organ = prob > 0.5, label == 2, label == 1
    pf, mf = (outline & organ).sum() / organ.sum(), (outline & mass).sum() / mass.sum()
    same = bool(outline[mass.any(axis=(1, 2))].any())
    gap = float(ndimage.distance_transform_edt(~outline, sampling=spacing)[mass].min()) if outline.any() else 999.0
    lost = mass & ~outline
    lost_prob = float(prob[lost].mean()) if lost.any() else 0.0
    unsure = abs(pf - .10) <= .02 or abs(mf - .10) <= .02 or abs(mf - .50) <= .02
    # Shape and place, from the labels alone.
    d = ndimage.distance_transform_edt(~organ, sampling=spacing)
    voxel = np.prod(spacing)
    surface = mass & ~ndimage.binary_erosion(mass)
    compact = float((36 * np.pi * (mass.sum() * voxel) ** 2) ** (1 / 3) / (surface.sum() * voxel ** (2 / 3)))
    mid = lambda m: np.array(ndimage.center_of_mass(m)) * spacing
    return [sort_case(pf, mf, same, gap) if mf < 0.5 else "0 found", unsure, pf, mf, gap,
            "confident" if lost_prob < 0.1 else "faint", lost_prob, float((d[mass] > 5).mean()), compact, float(np.linalg.norm(mid(mass) - mid(organ)))]

header = ["patient", "fold", "type", "unsure", "pancreas_found", "mass_found", "gap_mm", "confidence", "lost_prob", "bulge_share", "compactness", "centre_distance_mm"]

def test():
    shape, sp = (6, 40, 40), np.array([2.5, 1.5, 1.5])
    label = np.zeros(shape, np.uint8)
    label[1:5, 10:20, 5:20] = 1
    label[2:5, 10:20, 20:30] = 2
    def case(*boxes, p=0.02):
        prob = np.full(shape, p)
        for b in boxes:
            prob[b] = 0.9
        return describe(prob, label, sp)
    organ, half = np.s_[1:5, 10:20, 5:20], np.s_[2:5, 10:20, 20:23]
    assert case()[0] == "1 not found"
    assert case(np.s_[0:2, 10:20, 5:20])[0] == "2 elsewhere"
    assert case(organ)[0] == "4 blocked out"
    assert case(organ, half)[0] == "3 cut at the edge"
    assert case(np.s_[1:5, 10:20, 5:14])[0] == "5 separate"
    assert case(np.s_[1:5, 10:20, 5:30])[0] == "0 found"
    assert case(organ, p=0.3)[5] == "faint" and case(organ)[5] == "confident"
    print("all checks passed")

def run():
    import SimpleITK as sitk
    from unet import UNet
    from causal_edit import ask, device, folder
    names = sorted(json.load(open("splits.json"))["train"])
    random.Random(42).shuffle(names)
    rows = []
    for k in range(5):
        model = UNet(width=16).to(device)
        model.load_state_dict(torch.load(f"models/cv_1_fold{k}.pt", map_location=device))
        model.eval()
        for name in names[k::5]:
            scan = sitk.ReadImage(folder + "/imagesTr/" + name)
            label = sitk.GetArrayFromImage(sitk.ReadImage(folder + "/labelsTr/" + name))[:, ::2, ::2]
            sx, sy, sz = scan.GetSpacing()
            rows.append([name.replace(".nii.gz", ""), k] + describe(ask(model, sitk.GetArrayFromImage(scan)), label, np.array([sz, 2 * sy, 2 * sx])))
        print("fold", k, "sorted", flush=True)
    with open("outputs/paper/failure_types.csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)

if __name__ == "__main__":
    test() if sys.argv[1] == "test" else run()
