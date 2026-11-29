# paper_stats.py: turns the paper results into tables, statistics and figures.
# Run: python scripts/paper_stats.py   (after paper_eval.py val and paper_eval.py test)
# Saves: outputs/paper/tables.md, outputs/paper/fig_mass_size.png, outputs/paper/fig_example.png

import csv
import json
import numpy as np
import torch
import SimpleITK as sitk
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, wilcoxon
from unet import UNet

MODELS = ["unet_small", "unet_big", "unet_3slice", "unet_mass"]
NICE = {"unet_small": "2D U-Net (small)", "unet_big": "2D U-Net (big)",
        "unet_3slice": "3-slice U-Net", "unet_mass": "3-slice U-Net, mass-aware"}
rng = np.random.default_rng(0)    # Same random draws every run.

# Load the results of both patient groups.
results = {}
for group in ["val", "test"]:
    with open("outputs/paper/results_" + group + ".csv") as f:
        for row in csv.DictReader(f):
            row["group"] = group
            results.setdefault(group, []).append(row)
results["both"] = results["val"] + results["test"]

def column(group, model, key):
    # One number per patient, in a fixed patient order, for one model.
    rows = sorted((r for r in results[group] if r["model"] == model), key=lambda r: r["patient"])
    return np.array([float(r[key]) for r in rows])

def boot_ci(values):
    # A 95% range for the average: redo the average 10,000 times on reshuffled patients.
    means = [rng.choice(values, len(values)).mean() for _ in range(10000)]
    return np.percentile(means, 2.5), np.percentile(means, 97.5)

lines = []

# Table 1: the main scores for every model in every group.
lines.append("## Table 1. Outline score (Dice) per patient\n")
lines.append("| Group | Model | Mean Dice [95% CI] | Median | Patients below 0.5 | Median pancreas found | Median mass found | Masses mostly missed (<50% found) |")
lines.append("|---|---|---|---|---|---|---|---|")
for group in ["val", "test", "both"]:
    for m in MODELS:
        d = column(group, m, "dice")
        p = column(group, m, "pancreas_found")
        f = column(group, m, "mass_found")
        lo, hi = boot_ci(d)
        lines.append(f"| {group} (n={len(d)}) | {NICE[m]} | {d.mean():.3f} [{lo:.3f}, {hi:.3f}] | {np.median(d):.3f} | {(d < 0.5).sum()} | "
                     f"{np.median(p):.2f} | {np.median(f):.2f} | {(f < 0.5).sum()} |")

# Table 2: how much of the mass the outline covers, by mass size.
size = column("both", "unet_small", "mass_cm3")
groups = [("smaller than a 2 cm ball (<4.2 cm3)", size < 4.189),
          ("medium (4.2 to 20 cm3)", (size >= 4.189) & (size <= 20)),
          ("large (>20 cm3)", size > 20)]
lines.append("\n## Table 2. Share of the mass inside the outline, by mass size (val + test)\n")
lines.append("| Mass size | Patients | " + " | ".join(NICE[m] for m in MODELS) + " |")
lines.append("|---|---|" + "---|" * len(MODELS))
for label, pick in groups:
    cells = [f"{np.median(column('both', m, 'mass_found')[pick]):.2f}" for m in MODELS]
    lines.append(f"| {label} | {pick.sum()} | " + " | ".join(cells) + " |")
lines.append("\nValues are medians.")

# Table 3: does mass size or brightness go with missing the mass? (Spearman rank correlation)
hu = column("both", "unet_small", "mass_hu")
lines.append("\n## Table 3. Spearman correlation with the share of the mass found (val + test, n=84)\n")
lines.append("| Model | with mass volume | with mass brightness (HU) |")
lines.append("|---|---|---|")
for m in MODELS:
    f = column("both", m, "mass_found")
    r1, p1 = spearmanr(size, f)
    r2, p2 = spearmanr(hu, f)
    lines.append(f"| {NICE[m]} | rho = {r1:.2f} (p = {p1:.4f}) | rho = {r2:.2f} (p = {p2:.4f}) |")

# Table 4: paired comparisons between models (same patients, so a paired test).
lines.append("\n## Table 4. Paired comparisons (Wilcoxon signed-rank test, two-sided)\n")
lines.append("| Group | Comparison | Measure | Mean difference [95% CI] | Better / worse patients | p |")
lines.append("|---|---|---|---|---|---|")
for group in ["val", "test", "both"]:
    for a, b, key in [("unet_3slice", "unet_small", "dice"), ("unet_mass", "unet_3slice", "dice"),
                      ("unet_mass", "unet_3slice", "mass_found"), ("unet_mass", "unet_3slice", "pancreas_found")]:
        diff = column(group, a, key) - column(group, b, key)
        lo, hi = boot_ci(diff)
        p = wilcoxon(column(group, a, key), column(group, b, key)).pvalue
        lines.append(f"| {group} | {NICE[a]} vs {NICE[b]} | {key} | {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                     f"{(diff > 0.02).sum()} / {(diff < -0.02).sum()} | {p:.4f} |")

# The mass-aware model can also outline the mass alone.
md = column("both", "unet_mass", "mass_dice")
lines.append(f"\nMass-alone Dice of the mass-aware model: val mean {column('val', 'unet_mass', 'mass_dice').mean():.3f}, "
             f"test mean {column('test', 'unet_mass', 'mass_dice').mean():.3f}, median (both) {np.median(md):.3f}.")

# Table 5: how many masses are mostly missed, by mass size. A median can hide these.
lines.append("\n## Table 5. Masses mostly missed (<50% found), by mass size (val + test)\n")
lines.append("| Mass size | " + " | ".join(NICE[m] for m in MODELS) + " |")
lines.append("|---|" + "---|" * len(MODELS))
for label, pick in groups:
    cells = [f"{(column('both', m, 'mass_found')[pick] < 0.5).sum()} of {pick.sum()}" for m in MODELS]
    lines.append(f"| {label} | " + " | ".join(cells) + " |")

# Table 6: the same correlations as Table 3, but for each group alone. A real link should show up in both.
lines.append("\n## Table 6. Spearman correlation with the share of the mass found, per group\n")
lines.append("| Group | Model | with mass volume | with mass brightness (HU) |")
lines.append("|---|---|---|---|")
for group in ["val", "test"]:
    for m in MODELS:
        f = column(group, m, "mass_found")
        r1, p1 = spearmanr(column(group, m, "mass_cm3"), f)
        r2, p2 = spearmanr(column(group, m, "mass_hu"), f)
        lines.append(f"| {group} | {NICE[m]} | rho = {r1:.2f} (p = {p1:.4f}) | rho = {r2:.2f} (p = {p2:.4f}) |")

# Extra counts for the small model that the paper quotes.
found = column("both", "unet_small", "mass_found")
missed = found < 0.5
organ_ok = column("both", "unet_small", "pancreas_found") >= 0.5
dark = hu < 40
lines.append(f"\nSmall model: {missed.sum()} of {len(missed)} masses mostly missed. In {(missed & organ_ok).sum()} of them at least half of the normal pancreas was found.")
lines.append(f"\nSmall model, masses below 40 HU: {missed[dark].sum()} of {dark.sum()} mostly missed. Other masses: {missed[~dark].sum()} of {(~dark).sum()}. The 40 HU line was picked after seeing the data.")

with open("outputs/paper/tables.md", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))

# Figure 1: mass size and brightness against how much of the mass the small model covers. Each group has its own marker.
fig, panels = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for group, label, color, marker in [("val", "Validation", "#444444", "o"), ("test", "Test", "#c0392b", "^")]:
    f = column(group, "unet_small", "mass_found")
    panels[0].scatter(column(group, "unet_small", "mass_cm3"), f, s=24, color=color, marker=marker, label=label)
    panels[1].scatter(column(group, "unet_small", "mass_hu"), f, s=24, color=color, marker=marker, label=label)
panels[0].set_xscale("log")
panels[0].axvline(4.189, color="#999999", linestyle="--", linewidth=1)
panels[0].set_xlabel("Mass volume (cm³, log scale). Dashed line: 2 cm ball")
panels[0].set_title("A. Mass volume")
panels[1].set_xlabel("Mean mass attenuation (Hounsfield units). Lower = darker")
panels[1].set_title("B. Mass attenuation")
panels[0].set_ylabel("Share of the mass inside the outline")
panels[1].legend(loc="lower right")
plt.savefig("outputs/paper/fig_mass_size.png", dpi=120, bbox_inches="tight")

# Figure 2: the validation patient with the largest mass.
volumes = column("val", "unet_mass", "mass_cm3")
names = sorted(r["patient"] for r in results["val"] if r["model"] == "unet_mass")
patient = names[int(volumes.argmax())]
scan_grid = sitk.GetArrayFromImage(sitk.ReadImage("data/Task07_Pancreas/imagesTr/" + patient + ".nii.gz"))
mask_grid = sitk.GetArrayFromImage(sitk.ReadImage("data/Task07_Pancreas/labelsTr/" + patient + ".nii.gz"))
best = int((mask_grid == 2).sum(axis=(1, 2)).argmax())    # The slice with the most mass.
one = torch.from_numpy(((scan_grid.clip(-100, 240) + 100) / 340)[:, ::2, ::2].astype(np.float32)).unsqueeze(1)
i0, i1 = max(best - 1, 0), min(best + 1, len(one) - 1)
x = torch.cat([one[i0:i0 + 1], one[best:best + 1], one[i1:i1 + 1]], dim=1)    # Below, itself, above.
labels = mask_grid[best, ::2, ::2]

fig, panels = plt.subplots(1, 2, figsize=(12, 6))
for panel, (m, classes) in zip(panels, [("unet_3slice", 1), ("unet_mass", 3)]):
    model = UNet(width=16, slices=3, classes=classes)
    model.load_state_dict(torch.load("models/" + m + ".pt", map_location="cpu"))
    model.eval()
    with torch.no_grad():
        out = model(x)
    outline = (torch.sigmoid(out[0, 0]) > 0.5).numpy() if classes == 1 else (out[0].argmax(dim=0) > 0).numpy()
    panel.imshow(one[best, 0].numpy()[::-1, ::-1], cmap="gray")
    panel.contour((labels == 1)[::-1, ::-1], colors="lime", linewidths=1.5)
    panel.contour((labels == 2)[::-1, ::-1], colors="yellow", linewidths=1.5)
    if outline.any():
        panel.contour(outline[::-1, ::-1], colors="red", linewidths=1.5)
    panel.set_title(NICE[m])
    panel.axis("off")
fig.suptitle(patient + ": green = doctor's pancreas, yellow = doctor's mass, red = model's outline")
plt.savefig("outputs/paper/fig_example.png", dpi=120, bbox_inches="tight")
print("Saved tables and figures. Example patient:", patient)
