# save_outlines.py: saves the 2D pancreas outline of each of the 197 patients, drawn by the model that did not train on them.
# Run: python scripts/save_outlines.py FOLD    (0 to 4, on the processor, so it can run beside a training)
# Saves: data/outlines/NAME.npz

import os
import sys
import csv
import numpy as np
import torch
import SimpleITK as sitk
from unet import UNet

k = int(sys.argv[1])
folder = "data/Task07_Pancreas"
os.makedirs("data/outlines", exist_ok=True)
torch.set_num_threads(2)
model = UNet(width=16)
model.load_state_dict(torch.load(f"models/cv_1_fold{k}.pt", map_location="cpu"))
model.eval()
for row in csv.DictReader(open(f"outputs/paper/cv_1_fold{k}.csv")):
    path = f"data/outlines/{row['patient']}.npz"
    if os.path.exists(path):
        continue
    hu = sitk.GetArrayFromImage(sitk.ReadImage(f"{folder}/imagesTr/{row['patient']}.nii.gz"))
    small = (((hu.clip(-100, 240) + 100) / 340)[:, ::2, ::2] * 255).astype(np.uint8)    # The same rounding as in training.
    x = torch.from_numpy(small.astype(np.float32) / 255).unsqueeze(1)
    with torch.no_grad():
        outline = np.concatenate([(torch.sigmoid(model(x[i:i + 16])[:, 0]) > 0.5).numpy() for i in range(0, len(x), 16)])
    # The outline must give the share of the mass that the study reported.
    mass = sitk.GetArrayFromImage(sitk.ReadImage(f"{folder}/labelsTr/{row['patient']}.nii.gz"))[:, ::2, ::2] == 2
    assert abs((outline & mass).sum() / mass.sum() - float(row["mass_found"])) < 0.005, row["patient"]
    np.savez_compressed(path, outline=outline)
print("fold", k, "done")
