# make_volumes.py: turns each training scan into a small 3D volume for the 3D model.
# Run: python scripts/make_volumes.py
# Saves: data/volumes/NAME.npz (one file per patient: image and mask)

import os
import json
import numpy as np
import SimpleITK as sitk
from scipy import ndimage

folder = "data/Task07_Pancreas"
os.makedirs("data/volumes", exist_ok=True)
names = sorted(json.load(open("splits.json"))["train"])    # Only the 197 training patients.

for name in names:
    scan = sitk.ReadImage(folder + "/imagesTr/" + name)
    hu = sitk.GetArrayFromImage(scan)
    label = sitk.GetArrayFromImage(sitk.ReadImage(folder + "/labelsTr/" + name))
    sz = scan.GetSpacing()[2]
    # Keep every second pixel across, the same as the 2D models.
    hu, label = hu[:, ::2, ::2], label[:, ::2, ::2]
    # Stretch or squeeze the slices so they are always 2.5 mm apart.
    factor = sz / 2.5
    hu = ndimage.zoom(hu.astype(np.float32), (factor, 1, 1), order=1)
    label = ndimage.zoom(label, (factor, 1, 1), order=0)
    # The same window as before: -100 to 240 HU becomes 0 to 255.
    image = ((hu.clip(-100, 240) + 100) / 340 * 255).round().astype(np.uint8)
    np.savez_compressed("data/volumes/" + name.replace(".nii.gz", ".npz"), image=image, mask=label.astype(np.uint8))
    print(name, image.shape, flush=True)
print("done:", len(names), "patients")
