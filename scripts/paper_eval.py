# paper_eval.py: scores all four models on one patient group, for the research paper.
# Run: python scripts/paper_eval.py val    (the practice test)
#      python scripts/paper_eval.py test   (the locked final test: run it only once, at the very end)
# Saves: outputs/paper/results_GROUP.csv

import os
import csv
import sys
import json
import numpy as np
import torch
import SimpleITK as sitk
from unet import UNet

GROUP = sys.argv[1]    # "val" or "test".

# The four models: name, width, slices it sees, and classes it answers with.
MODELS = [("unet_small", 16, 1, 1),
          ("unet_big", 32, 1, 1),
          ("unet_3slice", 16, 3, 1),
          ("unet_mass", 16, 3, 3)]

folder = "data/Task07_Pancreas"
device = "mps" if torch.backends.mps.is_available() else "cpu"

# Load every model once.
nets = {}
for name, width, slices, classes in MODELS:
    model = UNet(width=width, slices=slices, classes=classes).to(device)
    model.load_state_dict(torch.load("models/" + name + ".pt", map_location=device))
    model.eval()
    nets[name] = (model, slices, classes)

# The mass volume of each patient, measured earlier by dataset_stats.py.
with open("outputs/dataset_stats.csv") as f:
    mass_mm3 = {row["name"]: float(row["tumor_mm3"]) for row in csv.DictReader(f)}

with open("splits.json") as f:
    splits = json.load(f)

rows = []
for patient in splits[GROUP]:
    scan_grid = sitk.GetArrayFromImage(sitk.ReadImage(folder + "/imagesTr/" + patient))
    mask_grid = sitk.GetArrayFromImage(sitk.ReadImage(folder + "/labelsTr/" + patient))

    # How bright the mass is on average. Dark masses are often fluid, like cysts.
    mass_hu = float(scan_grid[mask_grid == 2].mean())

    # Get every slice ready, the same way as in training, plus the 3-slice version.
    one = (scan_grid.clip(-100, 240) + 100) / 340
    one = torch.from_numpy(one[:, ::2, ::2].astype(np.float32)).unsqueeze(1)
    three = torch.cat([torch.cat([one[:1], one[:-1]]), one, torch.cat([one[1:], one[-1:]])], dim=1)

    labels = mask_grid[:, ::2, ::2]    # 0 nothing, 1 pancreas, 2 mass.
    truth = labels > 0                 # The full outline: pancreas and mass together.
    empty = ~truth.any(axis=(1, 2))    # Slices with no pancreas at all.

    for name, (model, slices, classes) in nets.items():
        x = three if slices == 3 else one

        # Ask the model for its answer, 16 slices at a time.
        answer = []
        with torch.no_grad():
            for i in range(0, len(x), 16):
                out = model(x[i:i + 16].to(device))
                if classes == 1:
                    answer.append((torch.sigmoid(out[:, 0]) > 0.5).cpu().numpy().astype(np.uint8))
                else:
                    answer.append(out.argmax(dim=1).cpu().numpy().astype(np.uint8))    # 0, 1 or 2.
        answer = np.concatenate(answer)
        outline = answer > 0    # Everything the model called pancreas or mass.

        # The outline score, the same Dice as in evaluate.py.
        dice = 2 * (outline & truth).sum() / (outline.sum() + truth.sum())

        # How much of the normal pancreas, and how much of the mass, the outline covers.
        pancreas_found = (outline & (labels == 1)).sum() / (labels == 1).sum()
        mass_found = (outline & (labels == 2)).sum() / (labels == 2).sum()

        # Only the mass model can point at the mass itself, so only it gets a mass score.
        mass_dice = ""
        if classes == 3:
            guess_mass, true_mass = answer == 2, labels == 2
            mass_dice = round(float(2 * (guess_mass & true_mass).sum() / (guess_mass.sum() + true_mass.sum())), 4)

        rows.append([name, patient.replace(".nii.gz", ""), round(float(dice), 4), round(float(pancreas_found), 4),
                     round(float(mass_found), 4), mass_dice, int(outline[empty].sum()),
                     round(mass_mm3[patient] / 1000, 2), round(mass_hu, 1)])
    print(patient, flush=True)

# Save one row per model per patient.
os.makedirs("outputs/paper", exist_ok=True)
with open("outputs/paper/results_" + GROUP + ".csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["model", "patient", "dice", "pancreas_found", "mass_found", "mass_dice",
                     "false_alarm_voxels", "mass_cm3", "mass_hu"])
    writer.writerows(rows)

# A short summary per model.
for name, *_ in MODELS:
    scores = [r[2] for r in rows if r[0] == name]
    found = [r[4] for r in rows if r[0] == name]
    print(name, " average Dice", round(sum(scores) / len(scores), 3),
          " below 0.5:", sum(1 for s in scores if s < 0.5),
          " median mass found", round(float(np.median(found)), 2))
