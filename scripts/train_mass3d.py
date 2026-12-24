# train_mass3d.py: trains the 3D mass model from paper/plan_mass.md, five times, each time hiding one fifth of the patients.
# Run: python scripts/train_mass3d.py test    (a quick check, nothing saved)
#      python scripts/train_mass3d.py         (all folds, continues where it stopped)
#      python scripts/train_mass3d.py check   (scores the 1,000-step weights of fold 0 on the validation patients)
# Saves: models/mass3d_foldK.pt and data/mass_probs/NAME.npz (the mass probability of each hidden patient, 0 to 255)

import os
import sys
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

PATCH, STEPS, SAVE_EVERY = (48, 96, 96), 6000, 500    # Patch is slices, rows, columns.
MODE = sys.argv[1] if len(sys.argv) > 1 else "run"
folder = "data/Task07_Pancreas"
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

split = json.load(open("splits.json"))
names = sorted(split["train"])
random.Random(42).shuffle(names)
folds = [names[k::5] for k in range(5)]

def load(name):
    d = np.load("data/volumes/" + name.replace(".nii.gz", ".npz"))
    image, mask = d["image"], d["mask"]
    # Remember where the mass and the pancreas are, so a cube can be centred on them.
    return image, mask, np.flatnonzero(mask == 2), np.flatnonzero(mask > 0)

# Cut one cube. Kind 0 is centred on the mass, 1 on pancreas or mass, 2 anywhere.
def cube(volume, rng, kind):
    image, mask, mass, organ = volume
    if kind == 2:
        middle = [rng.integers(s) for s in image.shape]
    else:
        spots = mass if kind == 0 else organ
        middle = np.unravel_index(spots[rng.integers(len(spots))], image.shape)
    start = [int(np.clip(m - p // 2, 0, max(0, s - p))) for m, p, s in zip(middle, PATCH, image.shape)]
    cut = tuple(slice(a, a + p) for a, p in zip(start, PATCH))
    x, y = image[cut], mask[cut] == 2
    pad = [(0, p - s) for p, s in zip(PATCH, x.shape)]    # Only needed if the scan is smaller than a cube.
    return np.pad(x, pad), np.pad(y, pad)

def new_model():
    return UNet(spatial_dims=3, in_channels=1, out_channels=1, channels=(16, 32, 64, 128, 256),
                strides=(2, 2, 2, 2), num_res_units=2).to(device)

def train(k, volumes, steps):
    use = [n for n in names if n not in folds[k]]
    assert not set(use) & set(folds[k])    # No hidden patient may leak in.
    torch.manual_seed(0)
    model, rng, first, total, start = new_model(), np.random.default_rng(0), 1, 0, time.time()
    optimizer, loss_fn = torch.optim.Adam(model.parameters(), lr=0.001), DiceCELoss(sigmoid=True)
    path = f"models/mass3d_fold{k}_part.pt"
    if os.path.exists(path) and MODE == "run":
        part = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(part["model"])
        optimizer.load_state_dict(part["optimizer"])
        rng.bit_generator.state, first = part["rng"], part["step"] + 1
        print("   continues after step", part["step"], flush=True)
    else:
        model.load_state_dict(torch.load(f"models/cv3d_fold{k}.pt", map_location=device))    # The short pancreas model of the same fold.
    for step in range(first, steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = 0.001 * (1 - (step - 1) / STEPS) ** 0.9
        pairs = [cube(volumes[use[rng.integers(len(use))]], rng, kind) for kind in (0, 0, 1, 2)]
        x = torch.from_numpy(np.stack([p[0] for p in pairs])[:, None].astype(np.float32) / 255).to(device)
        y = torch.from_numpy(np.stack([p[1] for p in pairs])[:, None].astype(np.float32)).to(device)
        loss = loss_fn(model(x), y)
        assert torch.isfinite(loss), "the loss is broken"
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
        if step % 100 == 0 or step == steps:
            print(f"   step {step} loss {total / ((step - 1) % 100 + 1):.3f} minutes {(time.time() - start) / 60:.1f}", flush=True)
            total = 0
        if MODE == "run" and step % SAVE_EVERY == 0:
            part = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng.bit_generator.state, "step": step}
            torch.save(part, path + ".tmp")
            os.replace(path + ".tmp", path)
            if k == 0 and step == 1000:
                torch.save(model.state_dict(), "models/mass3d_check.pt")
    return model.eval()

# The probability of mass in every voxel of the original slices (every second pixel across), as 0 to 255.
def predict(model, name):
    image = np.load("data/volumes/" + name.replace(".nii.gz", ".npz"))["image"]
    x = torch.from_numpy(image[None, None].astype(np.float32) / 255)
    with torch.no_grad():
        prob = torch.sigmoid(sliding_window_inference(x, PATCH, 4, model, overlap=0.25, sw_device=device, device="cpu"))
    reader = sitk.ImageFileReader()
    reader.SetFileName(folder + "/labelsTr/" + name)
    reader.ReadImageInformation()
    columns, rows, slices = reader.GetSize()
    prob = F.interpolate(prob, size=(slices, (rows + 1) // 2, (columns + 1) // 2), mode="trilinear", align_corners=True)
    return (prob[0, 0].numpy() * 255).round().astype(np.uint8)

if __name__ == "__main__":
    os.makedirs("data/mass_probs", exist_ok=True)
    if MODE == "check":
        model = new_model()
        model.load_state_dict(torch.load("models/mass3d_check.pt", map_location=device))
        for name in split["val"]:
            np.savez_compressed("data/mass_probs/" + name.replace(".nii.gz", "_check.npz"), prob=predict(model.eval(), name))
        print("scored", len(split["val"]), "validation patients")
    elif MODE == "test":
        volumes = {n: load(n) for n in names[:12]}
        names = names[:12]
        folds = [names[k::5] for k in range(5)]
        prob = predict(train(0, volumes, 5), folds[0][0])
        print("test run worked", prob.shape, prob.max())
    else:
        volumes = {n: load(n) for n in names}
        for k in range(5):
            if os.path.exists(f"models/mass3d_fold{k}.pt"):
                print("fold", k, "already done")
                continue
            print("fold", k, "hidden patients:", len(folds[k]), flush=True)
            model, start = train(k, volumes, STEPS), time.time()
            for name in folds[k]:
                np.savez_compressed("data/mass_probs/" + name.replace(".nii.gz", ".npz"), prob=predict(model, name))
            torch.save(model.state_dict(), f"models/mass3d_fold{k}.pt")    # Saved last, so a finished file means a finished fold.
            print("   scored in", round((time.time() - start) / 60, 1), "minutes", flush=True)
