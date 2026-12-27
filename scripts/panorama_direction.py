# panorama_direction.py: finds the PANORAMA scans whose slices are stored upside down, and turns them over.
# Run: python scripts/panorama_direction.py headers   (reads which files hold a full position record)
#      python scripts/panorama_direction.py learn     (trains a small model on our own scans to tell the direction)
#      python scripts/panorama_direction.py judge     (tests it on scans with a known direction, then judges all of them)
#      python scripts/panorama_direction.py turn      (turns the upside-down volumes over, once)
# Saves: data/panorama/headers.csv, models/direction.pt and outputs/paper/panorama_direction.csv

import os
import csv
import sys
import json
import glob
import time
import zlib
import struct
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn as nn

PLACE, OUT, DEPTH = "data/panorama", "outputs/paper/panorama_direction.csv", 32
device = "mps" if torch.backends.mps.is_available() else "cpu"
rows = lambda path: list(csv.DictReader(open(path)))

def headers():
    import panorama_data as p
    where = p.contents()
    def one(study):
        url, entry = where[study]
        first = p.get(url, entry.header_offset, entry.header_offset + 29)
        start = entry.header_offset + 30 + sum(struct.unpack("<HH", first[26:30]))
        raw = p.get(url, start, start + 8191)
        raw = zlib.decompressobj(-15).decompress(raw) if entry.compress_type == 8 else raw
        head = zlib.decompressobj(31).decompress(raw)[:352]
        return study, struct.unpack("<h", head[254:256])[0]                 # The code of the full position record. 0 means missing.
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(one, [r["study"] for r in rows(PLACE + "/overlap.csv")]))
    csv.writer(open(PLACE + "/headers.csv", "w", newline="")).writerows([["study", "sform"]] + found)
    print({c: sum(f[1] == c for f in found) for c in {f[1] for f in found}})

# A small copy of the scan: 64 by 64 pixels in each slice.
def small(path):
    image = np.load(path)["image"].astype(np.float32) / 255
    return image.reshape(len(image), 64, 4, 64, 4).mean(axis=(2, 4))

def net():
    layers, before = [], 1
    for size in (16, 32, 64, 64):
        layers += [nn.Conv3d(before, size, 3, stride=2, padding=1), nn.BatchNorm3d(size), nn.ReLU()]
        before = size
    return nn.Sequential(*layers, nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(before, 1)).to(device)

def learn():
    names = sorted(json.load(open("splits.json"))["train"])
    with ThreadPoolExecutor(6) as pool:
        scans = list(pool.map(lambda n: small("data/volumes/" + n.replace(".nii.gz", ".npz")), names))
    torch.manual_seed(0)
    rng, model, start = np.random.default_rng(0), net(), time.time()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for step in range(1, 1501):
        x, y = [], []
        for _ in range(16):
            s = scans[rng.integers(len(scans))]
            a = rng.integers(max(1, len(s) - DEPTH + 1))
            s = np.pad(s[a:a + DEPTH], ((0, max(0, DEPTH - len(s))), (0, 0), (0, 0)))
            s = np.roll(s, tuple(rng.integers(-6, 7, 2)), (1, 2)) * rng.uniform(0.8, 1.2) + rng.uniform(-0.1, 0.1)
            down = rng.random() < 0.5
            x.append(s[::-1].copy() if down else s)
            y.append(down)
        x, y = [torch.tensor(np.array(v), dtype=torch.float32, device=device) for v in (x, y)]
        loss = nn.functional.binary_cross_entropy_with_logits(model(x[:, None])[:, 0], y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 300 == 0:
            print("step", step, "loss", round(loss.item(), 3), "minutes", round((time.time() - start) / 60, 1), flush=True)
    torch.save(model.state_dict(), "models/direction.pt")

# Above 0 means upside down. The scan is judged both ways, so the answer for a turned scan is exactly the opposite.
def judge_one(model, scan):
    scan = np.pad(scan, ((0, max(0, DEPTH - len(scan))), (0, 0), (0, 0)))
    blocks = np.stack([scan[a:a + DEPTH] for a in range(0, len(scan) - DEPTH + 1, 8)])
    with torch.no_grad():
        f = lambda b: model(torch.tensor(b.copy(), device=device)[:, None])[:, 0].cpu().numpy()
        return float((f(blocks) - f(blocks[:, ::-1])).mean() / 2)

def judge():
    model = net()
    model.load_state_dict(torch.load("models/direction.pt", map_location=device))
    model.eval()
    val = [judge_one(model, small("data/volumes/" + n.replace(".nii.gz", ".npz"))) for n in json.load(open("splits.json"))["val"]]
    print("our 42 validation scans, all the right way up: judged right", sum(v < 0 for v in val), "closest to 0:", round(max(val), 2))
    sform, group = {r["study"]: r["sform"] for r in rows(PLACE + "/headers.csv")}, {r["study"]: r["group"] for r in rows(PLACE + "/overlap.csv")}
    studies = sorted(group)
    with ThreadPoolExecutor(4) as pool:
        scores = [judge_one(model, s) for s in pool.map(lambda s: small(f"{PLACE}/volumes/{s}.npz"), studies)]
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["study", "group", "sform", "score", "upside_down"])
        w.writerows([s, group[s], sform[s], round(v, 3), int(v > 0)] for s, v in zip(studies, scores))
    for g in ("extra", "test_cancer", "test_no_cancer"):
        for c in ("1", "0"):
            v = np.array([x for s, x in zip(studies, scores) if group[s] == g and (sform[s] != "0") == (c == "1")])
            if len(v):
                print(g, "position record", "yes" if c == "1" else "missing", "| scans", len(v), "upside down", (v > 0).sum(), "unsure (within 1 of 0)", (abs(v) < 1).sum(), "| closest to 0:", round(float(abs(v).min()), 2))

# The word "turned" is saved in each volume, so nothing is turned twice.
def turn():
    assert not glob.glob(PLACE + "/open/*"), "remove data/panorama/open first, it holds the old direction"
    def one(study):
        path = f"{PLACE}/volumes/{study}.npz"
        d = dict(np.load(path))
        if "turned" in d:
            return 0
        for key in ("image", "mask", "truth"):
            if key in d:
                d[key] = d[key][::-1]
        np.savez_compressed(path + ".tmp.npz", turned=True, **d)
        os.replace(path + ".tmp.npz", path)
        return 1
    with ThreadPoolExecutor(5) as pool:
        print("turned over", sum(pool.map(one, [r["study"] for r in rows(OUT) if r["upside_down"] == "1"])), "scans")

if __name__ == "__main__":
    {"headers": headers, "learn": learn, "judge": judge, "turn": turn}[sys.argv[1]]()
