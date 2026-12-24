# cv3d_long_explore.py: exploratory look at the 20,000-step 3D result, written after the result was seen.
# Run: python scripts/cv3d_long_explore.py   (needs data/volumes from make_volumes.py)
# Saves: outputs/paper/cv3d_long_explore.md and fig_3d_vs_2d.png

import csv
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

def load(name):
    return {r["patient"]: r for path in sorted(glob.glob(f"outputs/paper/{name}_fold*.csv")) for r in csv.DictReader(open(path))}

long3d, flat = load("cv3d_long"), load("cv_1")
names = sorted(flat)
assert sorted(long3d) == names and len(names) == 197
get = lambda d, key: np.array([float(d[n][key]) for n in names])

# True size of the normal pancreas (1) and the mass (2), counted on the 3D grid.
masks = [np.load(f"data/volumes/{n}.npz")["mask"] for n in names]
pancreas = np.array([(m == 1).sum() for m in masks])
mass = np.array([(m == 2).sum() for m in masks])

out = ["# Long 3D against 2D. Exploratory, written after the result was seen.\n",
       "Drawn size and the correct share are worked out from Dice and the shares inside, so they are close estimates, not direct counts.\n",
       "| Model | Drawn size / true size, median | Share of the drawing that is correct, mean | Patients with Dice below 0.5 | Mass volume against share inside, Spearman | Mass brightness against share inside, Spearman |",
       "|---|---|---|---|---|---|"]
for label, d in [("3D, 20,000 steps", long3d), ("2D", flat)]:
    dice = get(d, "dice")
    found = (get(d, "pancreas_found") * pancreas + get(d, "mass_found") * mass) / (pancreas + mass)
    drawn = 2 * found / dice - 1    # Dice = 2 x correct / (drawn + true), solved for drawn.
    rho = [spearmanr(get(flat, key), get(d, "mass_found"))[0] for key in ("mass_cm3", "mass_hu")]
    out.append(f"| {label} | {np.median(drawn):.2f} | {(found / drawn).mean():.2f} | {(dice < .5).sum()} | {rho[0]:+.2f} | {rho[1]:+.2f} |")
a, b = get(long3d, "mass_found") < .5, get(flat, "mass_found") < .5
out.append(f"\nMasses mostly missed: 3D {a.sum()}, 2D {b.sum()}, both {(a & b).sum()}. If the two were unrelated, about {a.sum() * b.sum() / len(names):.0f} would be shared.")
# Did a better Dice go with more of the mass inside?
dice3, dice2 = get(long3d, "dice"), get(flat, "dice")
change = (get(long3d, "mass_found") - get(flat, "mass_found"))[dice3 > dice2]
out.append(f"\nDice was higher with 3D in {len(change)} of {len(names)} patients. Among those, the share of mass inside rose in {(change > 0).sum()}, fell in {(change < 0).sum()} and stayed the same in {(change == 0).sum()}.")
out.append(f"\nIn the {a.sum()} masses mostly missed by 3D, the median Dice was {np.median(dice3[a]):.2f}, and at least half of the normal pancreas was found in {(get(long3d, 'pancreas_found')[a] >= .5).sum()}. For the {b.sum()} missed by 2D: {np.median(dice2[b]):.2f} and {(get(flat, 'pancreas_found')[b] >= .5).sum()}.")
size = get(flat, "mass_cm3")
out.append("\n| Mass size | Patients | Mostly missed by 3D | Mostly missed by 2D |\n|---|---|---|---|")
for label, pick in [("Small (<4.189 cm³)", size < 4.189), ("Medium", (size >= 4.189) & (size <= 20)), ("Large (>20 cm³)", size > 20)]:
    out.append(f"| {label} | {pick.sum()} | {(a & pick).sum()} | {(b & pick).sum()} |")

# One dot per patient. Above the line, 3D is higher.
fig, panels = plt.subplots(1, 2, figsize=(10, 5.2), facecolor="white")
for panel, key, title in [(panels[0], "dice", "A. Dice"), (panels[1], "mass_found", "B. Share of the mass inside")]:
    x, y = get(flat, key), get(long3d, key)
    panel.plot([0, 1], [0, 1], color="#8a8984", linewidth=1, zorder=1)
    panel.scatter(x, y, s=42, color="#257de0", alpha=.75, edgecolors="white", linewidths=.8, zorder=2, clip_on=False)
    panel.set_title(f"{title}\nmean {x.mean():.3f} with 2D, {y.mean():.3f} with 3D", loc="left", fontsize=11)
    panel.set_xlabel("2D model")
    panel.set_ylabel("3D model, 20,000 steps")
    panel.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    panel.grid(color="#e6e5e0", linewidth=.6)
    panel.set_axisbelow(True)
    panel.spines[["top", "right"]].set_visible(False)
    panel.text(.04, .62, "3D higher", color="#52514e", fontsize=9)
    panel.text(.96, .04, "2D higher", color="#52514e", fontsize=9, ha="right")
fig.tight_layout(w_pad=3)
fig.savefig("outputs/paper/fig_3d_vs_2d.png", dpi=150)

open("outputs/paper/cv3d_long_explore.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
