# pack_kaggle.py: packs what the Kaggle GPU needs into one zip file.
# Run: python scripts/pack_kaggle.py
# Saves: kaggle_upload/pancreaai_3d.zip (volumes, the 197 training masks, splits.json, train_3d.py)

import os
import json
import zipfile

os.makedirs("kaggle_upload", exist_ok=True)
names = json.load(open("splits.json"))["train"]
with zipfile.ZipFile("kaggle_upload/pancreaai_3d.zip", "w") as z:
    z.write("splits.json")
    z.write("scripts/train_3d.py")
    for name in names:
        z.write("data/volumes/" + name.replace(".nii.gz", ".npz"))    # Already compressed, so stored as it is.
        z.write("data/Task07_Pancreas/labelsTr/" + name)              # The masks, for scoring on the original slices.
print("packed", len(names), "patients:", round(os.path.getsize("kaggle_upload/pancreaai_3d.zip") / 1e6), "MB")
