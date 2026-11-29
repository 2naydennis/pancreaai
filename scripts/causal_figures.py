# causal_figures.py: draws the failure types, the edited scans and the dose-response curves.
# Run: python scripts/causal_figures.py
# Saves: outputs/paper/fig_failure_types.png, fig_edits.png, fig_dose.png

import csv
import numpy as np
import torch
import SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from unet import UNet
from causal_edit import ask, device, fade, shift, folder
from causal_stats import load

people = load()
cases = list(csv.DictReader(open("outputs/paper/failure_types.csv")))
models = {}
for k in range(5):
    models[k] = UNet(width=16).to(device)
    models[k].load_state_dict(torch.load(f"models/cv_1_fold{k}.pt", map_location=device))
    models[k].eval()

def read(name):
    scan = sitk.ReadImage(f"{folder}/imagesTr/{name}.nii.gz")
    label = sitk.GetArrayFromImage(sitk.ReadImage(f"{folder}/labelsTr/{name}.nii.gz"))
    sx, sy, sz = scan.GetSpacing()
    return sitk.GetArrayFromImage(scan).astype(np.int32), label, (sz, sy, sx)

# One slice, cut around the labels. Dashed cyan = expert pancreas, yellow = expert mass, magenta = model.
def draw(panel, hu, label, prob, z):
    y, x = np.where(label[z] > 0)
    half = max(90, (y.max() - y.min()) // 2 + 25, (x.max() - x.min()) // 2 + 25)
    cy, cx = np.clip((y.min() + y.max()) // 2, half, 512 - half), np.clip((x.min() + x.max()) // 2, half, 512 - half)
    cut = np.s_[cy - half:cy + half, cx - half:cx + half]
    flip = lambda a: a[cut][::-1, ::-1]
    panel.imshow(flip(hu[z]), cmap="gray", vmin=-100, vmax=240)
    outline = np.kron(prob[z] > 0.5, np.ones((2, 2)))
    for grid, color, style in [(label[z] == 1, "cyan", "--"), (label[z] == 2, "yellow", "-"), (outline, "magenta", "-")]:
        if flip(grid).any():
            panel.contour(flip(grid), levels=[0.5], colors=color, linewidths=1, linestyles=style)
    panel.axis("off")

key = "Dashed cyan: expert pancreas. Yellow: expert mass. Magenta: model."

# Figure 1: all 32 mostly missed masses, in the slice with the most mass.
lost = sorted((c for c in cases if c["type"] != "0 found"), key=lambda c: (c["type"], c["patient"]))
fig, panels = plt.subplots(4, 8, figsize=(20, 13))
for panel, c in zip(panels.flat, lost):
    hu, label, spacing = read(c["patient"])
    z = int((label == 2).sum(axis=(1, 2)).argmax())
    draw(panel, hu, label, ask(models[int(c["fold"])], hu), z)
    panel.set_title(f"{c['patient'][9:]}: {c['type'][2:]}{' (unsure)' if c['unsure'] == 'True' else ''}\n{100 * float(c['mass_found']):.0f}% mass, {100 * float(c['pancreas_found']):.0f}% pancreas inside", fontsize=9)
fig.suptitle("All 32 mostly missed masses, sorted by written rules that do not use brightness. " + key, y=0.99)
fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=2)
fig.savefig("outputs/paper/fig_failure_types.png", dpi=85, facecolor="white")
plt.close(fig)

# Figure 2: the edit, before and after, for the three biggest and the three smallest changes in the E1 group.
e1 = [p for p, v in people.items() if v["mass+0"][1] < .5 and v["pan"] - v["hu"] >= 20]
order = sorted(e1, key=lambda p: people[p]["mass_match"][1] - people[p]["mass+0"][1])
fig, panels = plt.subplots(2, 6, figsize=(20, 8.6))
for column, name in enumerate(order[::-1][:3] + order[:3]):
    hu, label, spacing = read(name)
    mass = label == 2
    z = int(mass.sum(axis=(1, 2)).argmax())
    edited = shift(hu, fade(mass, spacing), people[name]["pan"] - people[name]["hu"])
    model = models[people[name]["fold"]]
    draw(panels[0, column], hu, label, ask(model, hu), z)
    draw(panels[1, column], edited, label, ask(model, edited), z)
    panels[0, column].set_title(f"{name[9:]} original\nmass {people[name]['hu']:.0f} HU, {100 * people[name]['mass+0'][1]:.0f}% inside", fontsize=10)
    panels[1, column].set_title(f"mass matched to pancreas ({people[name]['pan']:.0f} HU)\nshift reached {people[name]['mass_match'][0]:+.0f}, {100 * people[name]['mass_match'][1]:.0f}% inside", fontsize=10)
fig.suptitle("E1 group: three biggest gains (left) and three smallest (right). " + key, y=0.99)
fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=3)
fig.savefig("outputs/paper/fig_edits.png", dpi=85, facecolor="white")
plt.close(fig)

# Figure 3: dose-response. Grey = one patient, blue = average with a 95% range.
steps = [-60, -40, -20, 0, 20, 40, 60, 80]
e2 = [p for p, v in people.items() if v["mass+0"][1] >= .5 and v["hu"] > 20]
rng = np.random.default_rng(0)
fig, panels = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for panel, group, title in [(panels[0], e1, f"Missed, at least 20 HU darker than pancreas (n={len(e1)})"), (panels[1], e2, f"Found, mass above 20 HU (n={len(e2)})")]:
    y = np.array([[people[p][f"mass{s:+d}"][1] for s in steps] for p in group])
    b = np.array([y[rng.integers(0, len(y), len(y))].mean(axis=0) for _ in range(10000)])
    for i, row in enumerate(y):
        panel.plot(steps, row, color="#8a8984", linewidth=0.8, alpha=0.6 if len(y) < 50 else 0.15, label="One patient" if i == 0 else None)
    panel.fill_between(steps, *np.percentile(b, [2.5, 97.5], axis=0), color="#2a78d6", alpha=0.2, linewidth=0)
    panel.plot(steps, y.mean(axis=0), color="#2a78d6", linewidth=2, marker="o", markersize=8, label="Average, with 95% range")
    panel.set_title(title, fontsize=11)
    panel.set_xlabel("Asked change in mass brightness (HU)")
    panel.spines[["top", "right"]].set_visible(False)
    panel.grid(axis="y", color="#e5e4e0", linewidth=0.8)
    panel.set_axisbelow(True)
panels[0].set_ylabel("Share of the mass inside the outline")
panels[0].legend(loc="upper left", frameon=False)
fig.tight_layout()
fig.savefig("outputs/paper/fig_dose.png", dpi=120, facecolor="white")
print("E1 masses that went from under to at least half inside:", sum(people[p]["mass_match"][1] >= .5 for p in e1), "of", len(e1))
