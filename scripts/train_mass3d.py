# train_mass3d.py: trains the 3D mass model from paper/plan_mass.md, five times, each time hiding one fifth of the patients.
# Run: python scripts/train_mass3d.py test    (a quick check, nothing saved)
#      python scripts/train_mass3d.py         (all folds, continues where it stopped)
#      python scripts/train_mass3d.py check   (scores the 1,000-step weights of fold 0 on the validation patients)
#      python scripts/train_mass3d.py aug     (all folds with augmentation, paper/plan_mass_aug.md. Files are named mass3daug)
#      python scripts/train_mass3d.py augtest (a quick check of the augmentation, nothing saved)
#      python scripts/train_mass3d.py more    (all folds with the extra patients of paper/plan_more_patients.md. Files are named mass3dmore)
#      python scripts/train_mass3d.py moretest (a quick check with the extra patients that are already there, nothing saved)
#      python scripts/train_mass3d.py newtest (old and new models on the 180 new test patients, after more has finished)
# Saves: models/mass3d_foldK.pt and data/mass_probs/NAME.npz (the mass probability of each hidden patient, 0 to 255)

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

PATCH, STEPS, SAVE_EVERY = (48, 96, 96), 6000, 500    # Patch is slices, rows, columns.
EXTRA = 24                                            # Extra pixels on each side, so a turned cube has no empty corners.
MODE = sys.argv[1] if len(sys.argv) > 1 else "run"
AUG = MODE.startswith("aug")
MORE = MODE.startswith("more")
TAG, PROBS = ("mass3daug", "data/mass_probs_aug") if AUG else ("mass3dmore", "data/mass_probs_more") if MORE else ("mass3d", "data/mass_probs")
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

# The extra patients of one group, without any scan that turned out to be one of ours.
def panorama(group):
    same = {r["study"]: r["same_as"] for r in csv.DictReader(open("data/panorama/overlap.csv"))}
    return sorted(r["study"] for r in csv.DictReader(open("outputs/paper/panorama_patients.csv")) if r["group"] == group and same.get(r["study"]) == "")

# Extra patients stay on the disk and only the cubes are read, because all of them together do not fit in memory.
def load_extra(study):
    path = "data/panorama/open/" + study
    if not os.path.exists(path + "_mask.npy"):
        os.makedirs("data/panorama/open", exist_ok=True)
        d = np.load(f"data/panorama/volumes/{study}.npz")
        for key in ("image", "mask"):
            np.save(path + "_part.npy", d[key])
            os.replace(path + "_part.npy", f"{path}_{key}.npy")
    image, mask = [np.load(f"{path}_{key}.npy", mmap_mode="r") for key in ("image", "mask")]
    return image, mask, np.flatnonzero(mask == 2), np.flatnonzero(mask > 0)

# The same cube with extra pixels on each side in the slice. Outside the scan it is filled with 0.
def wide_cut(volume, start):
    out = np.zeros((PATCH[0], PATCH[1] + 2 * EXTRA, PATCH[2] + 2 * EXTRA), volume.dtype)
    a = (start[0], start[1] - EXTRA, start[2] - EXTRA)
    inside = [(max(0, i), min(s, i + n)) for i, s, n in zip(a, volume.shape, out.shape)]
    out[tuple(slice(lo - i, hi - i) for (lo, hi), i in zip(inside, a))] = volume[tuple(slice(lo, hi) for lo, hi in inside)]
    return out

# Turn, resize and change the brightness of each cube at random, then keep the middle. x is 0 to 1, and 1 is 340 HU wide.
def augment(x, y, rng):
    n, wide, small = len(x), x.shape[-1], PATCH[2]
    line = (torch.arange(small, device=x.device) - (small - 1) / 2) * 2 / wide
    rows, columns = torch.meshgrid(line, line, indexing="ij")
    new_x, new_y = [], []
    for i in range(n):
        angle, size = (np.deg2rad(rng.uniform(-15, 15)), rng.uniform(0.85, 1.15)) if rng.random() < 0.5 else (0.0, 1.0)
        c, s = float(np.cos(angle) / size), float(np.sin(angle) / size)
        grid = torch.stack([c * columns - s * rows, s * columns + c * rows], dim=-1).expand(PATCH[0], -1, -1, -1)
        a = F.grid_sample(x[i].transpose(0, 1), grid, mode="bilinear", align_corners=False).transpose(0, 1)
        b = F.grid_sample(y[i].transpose(0, 1), grid, mode="nearest", align_corners=False).transpose(0, 1)
        if rng.random() < 0.5:
            contrast, shift, noise = rng.uniform(0.85, 1.15), rng.uniform(-20, 20) / 340, rng.uniform(0, 10) / 340
            a = (a - a.mean()) * contrast + a.mean() + shift + noise * torch.randn_like(a)
            a = a.clamp(0, 1)
        new_x.append(a)
        new_y.append(b)
    return torch.stack(new_x), torch.stack(new_y)

# Cut one cube. Kind 0 is centred on the mass, 1 on pancreas or mass, 2 anywhere.
def cube(volume, rng, kind):
    image, mask, mass, organ = volume
    if kind == 2:
        middle = [rng.integers(s) for s in image.shape]
    else:
        spots = mass if kind == 0 else organ
        middle = np.unravel_index(spots[rng.integers(len(spots))], image.shape)
    start = [int(np.clip(m - p // 2, 0, max(0, s - p))) for m, p, s in zip(middle, PATCH, image.shape)]
    if AUG:
        return wide_cut(image, start), wide_cut(mask == 2, start)
    cut = tuple(slice(a, a + p) for a, p in zip(start, PATCH))
    x, y = image[cut], mask[cut] == 2
    pad = [(0, p - s) for p, s in zip(PATCH, x.shape)]    # Only needed if the scan is smaller than a cube.
    return np.pad(x, pad), np.pad(y, pad)

def new_model():
    return UNet(spatial_dims=3, in_channels=1, out_channels=1, channels=(16, 32, 64, 128, 256),
                strides=(2, 2, 2, 2), num_res_units=2).to(device)

def train(k, volumes, steps):
    use = [n for n in names if n not in folds[k]] + extra
    assert not set(use) & set(folds[k])    # No hidden patient may leak in.
    torch.manual_seed(0)
    model, rng, first, total, start = new_model(), np.random.default_rng(0), 1, 0, time.time()
    aug_rng = np.random.default_rng(1)    # Its own random numbers, so the cubes are the same as without augmentation.
    optimizer, loss_fn = torch.optim.Adam(model.parameters(), lr=0.001), DiceCELoss(sigmoid=True)
    path = f"models/{TAG}_fold{k}_part.pt"
    if os.path.exists(path) and MODE in ("run", "aug", "more"):
        part = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(part["model"])
        optimizer.load_state_dict(part["optimizer"])
        rng.bit_generator.state, first = part["rng"], part["step"] + 1
        if AUG:
            aug_rng.bit_generator.state = part["aug_rng"]
        print("   continues after step", part["step"], flush=True)
    else:
        model.load_state_dict(torch.load(f"models/cv3d_fold{k}.pt", map_location=device))    # The short pancreas model of the same fold.
    for step in range(first, steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = 0.001 * (1 - (step - 1) / STEPS) ** 0.9
        pairs = [cube(volumes[use[rng.integers(len(use))]], rng, kind) for kind in (0, 0, 1, 2)]
        x = torch.from_numpy(np.stack([p[0] for p in pairs])[:, None].astype(np.float32) / 255).to(device)
        y = torch.from_numpy(np.stack([p[1] for p in pairs])[:, None].astype(np.float32)).to(device)
        if AUG:
            x, y = augment(x, y, aug_rng)
        loss = loss_fn(model(x), y)
        assert torch.isfinite(loss), "the loss is broken"
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
        if step % 100 == 0 or step == steps:
            print(f"   step {step} loss {total / ((step - 1) % 100 + 1):.3f} minutes {(time.time() - start) / 60:.1f}", flush=True)
            total = 0
        if MODE in ("run", "aug", "more") and step % SAVE_EVERY == 0:
            part = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng.bit_generator.state, "aug_rng": aug_rng.bit_generator.state, "step": step}
            torch.save(part, path + ".tmp")
            os.replace(path + ".tmp", path)
            if MODE == "run" and k == 0 and step == 1000:
                torch.save(model.state_dict(), "models/mass3d_check.pt")
    return model.eval()

# The probability of mass in every voxel of the original slices (every second pixel across), as 0 to 255.
def probability(model, image):
    x = torch.from_numpy(image[None, None].astype(np.float32) / 255)
    with torch.no_grad():
        return torch.sigmoid(sliding_window_inference(x, PATCH, 4, model, overlap=0.25, sw_device=device, device="cpu"))

def predict(model, name):
    image = np.load("data/volumes/" + name.replace(".nii.gz", ".npz"))["image"]
    prob = probability(model, image)
    reader = sitk.ImageFileReader()
    reader.SetFileName(folder + "/labelsTr/" + name)
    reader.ReadImageInformation()
    columns, rows, slices = reader.GetSize()
    prob = F.interpolate(prob, size=(slices, (rows + 1) // 2, (columns + 1) // 2), mode="trilinear", align_corners=True)
    return (prob[0, 0].numpy() * 255).round().astype(np.uint8)

# The new test patients: the average probability of the five fold models, on the original slices.
def new_patients(tag):
    models = []
    for k in range(5):
        model = new_model()
        model.load_state_dict(torch.load(f"models/{tag}_fold{k}.pt", map_location=device))
        models.append(model.eval())
    place = f"data/panorama/probs_{tag}"
    os.makedirs(place, exist_ok=True)
    for study in panorama("test_cancer") + panorama("test_no_cancer"):
        if os.path.exists(f"{place}/{study}.npz"):
            continue
        d = np.load(f"data/panorama/volumes/{study}.npz")
        prob = sum(probability(m, d["image"]) for m in models) / len(models)
        prob = F.interpolate(prob, size=d["truth"].shape, mode="trilinear", align_corners=True)
        np.savez_compressed(f"{place}/part.npz", prob=(prob[0, 0].numpy() * 255).round().astype(np.uint8))
        os.replace(f"{place}/part.npz", f"{place}/{study}.npz")
        print(tag, study, flush=True)

extra = []

if __name__ == "__main__":
    os.makedirs(PROBS, exist_ok=True)
    if MODE == "check":
        model = new_model()
        model.load_state_dict(torch.load("models/mass3d_check.pt", map_location=device))
        for name in split["val"]:
            np.savez_compressed("data/mass_probs/" + name.replace(".nii.gz", "_check.npz"), prob=predict(model.eval(), name))
        print("scored", len(split["val"]), "validation patients")
    elif MODE == "newtest":
        assert all(os.path.exists(f"models/mass3dmore_fold{k}.pt") for k in range(5)), "the training has not finished"
        for tag in ("mass3d", "mass3dmore"):
            new_patients(tag)
    elif MODE in ("test", "augtest", "moretest"):
        volumes = {n: load(n) for n in names[:12]}
        names = names[:12]
        if MORE:
            extra = panorama("extra")[:8]
            volumes.update({n: load_extra(n) for n in extra})
        folds = [names[k::5] for k in range(5)]
        prob = predict(train(0, volumes, 5), folds[0][0])
        print("test run worked", prob.shape, prob.max())
    else:
        volumes = {n: load(n) for n in names}
        if MORE:
            extra = panorama("extra")
            assert 200 <= len(extra) <= 280 and not set(extra) & set(panorama("test_cancer") + panorama("test_no_cancer"))
            volumes.update({n: load_extra(n) for n in extra})
            print("extra training patients:", len(extra), flush=True)
        for k in range(5):
            if os.path.exists(f"models/{TAG}_fold{k}.pt"):
                print("fold", k, "already done")
                continue
            print("fold", k, "hidden patients:", len(folds[k]), flush=True)
            model, start = train(k, volumes, STEPS), time.time()
            for name in folds[k]:
                np.savez_compressed(f"{PROBS}/" + name.replace(".nii.gz", ".npz"), prob=predict(model, name))
            torch.save(model.state_dict(), f"models/{TAG}_fold{k}.pt")    # Saved last, so a finished file means a finished fold.
            print("   scored in", round((time.time() - start) / 60, 1), "minutes", flush=True)
