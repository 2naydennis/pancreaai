# mass3d_explore.py: exploratory look at the 3D mass model, written after the planned result was seen.
# Run: python scripts/mass3d_explore.py fit   (reads 40 patients with a model that DID train on them, about 2 minutes)
#      python scripts/mass3d_explore.py       (tables and figures)
# Saves: outputs/paper/mass3d_fit.csv, mass3d_explore.md, fig_mass3d.png and fig_mass3d_examples.png

import csv
import glob
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from scipy.stats import spearmanr, binomtest
from mass3d_stats import candidates, summary, ci, HIT, CUT

folder, BLUE, INK, GREY = "data/Task07_Pancreas", "#257de0", "#52514e", "#8a8984"

def read(path, key="patient"):
    return {r[key]: r for f in sorted(glob.glob(path)) for r in csv.DictReader(open(f))}

def expert(name):
    label = sitk.ReadImage(f"{folder}/labelsTr/{name}.nii.gz")
    sx, sy, sz = label.GetSpacing()
    return sitk.GetArrayFromImage(label)[:, ::2, ::2], (sz, sy * 2, sx * 2)

# How a mass was lost: is any of it drawn, and how high does the probability get inside it?
def inside(name):
    mass, prob = expert(name)[0] == 2, np.load(f"data/mass_probs/{name}.npz")["prob"]
    return float((prob[mass] / 255 > CUT).mean()), prob[mass].max() / 255

# The same patients twice: read by a model that trained on them, and by the one that did not.
def fit():
    import torch
    import train_mass3d as t
    rows = []
    for k in range(5):
        model = t.new_model()
        model.load_state_dict(torch.load(f"models/mass3d_fold{k}.pt", map_location=t.device))
        for file in t.folds[(k + 1) % 5][:8]:
            name = file.replace(".nii.gz", "")
            (label, spacing), prob = expert(name), t.predict(model.eval(), file).astype(np.float32) / 255
            mass, drawn = label == 2, prob > CUT
            s = summary(candidates(prob, mass, None, spacing))
            rows.append([name, k, round(2 * (drawn & mass).sum() / (drawn.sum() + mass.sum()), 4), int(s["found"]), s["false"], round(drawn.sum() / mass.sum(), 3)])
    with open("outputs/paper/mass3d_fit.csv", "w", newline="") as f:
        csv.writer(f).writerows([["patient", "model_fold", "dice", "found", "false", "drawn_over_true"]] + rows)

def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mine, flat, solid, seen = read("outputs/paper/mass3d_patients.csv"), read("outputs/paper/cv_1_fold*.csv"), read("outputs/paper/cv3d_long_fold*.csv"), read("outputs/paper/mass3d_fit.csv")
    names = sorted(mine)
    assert len(names) == 197 and sorted(flat) == names and sorted(solid) == names
    get = lambda d, key: np.array([float(d[n][key]) for n in names])
    found, dice, volume = get(mine, "found") == 1, get(mine, "dice"), get(flat, "mass_cm3")
    missed2, missed3 = get(flat, "mass_found") < .5, get(solid, "mass_found") < .5
    pieces = list(csv.DictReader(open("outputs/paper/mass3d_candidates.csv")))
    false = [c for c in pieces if float(c["overlap"]) < HIT]
    with ProcessPoolExecutor(4) as pool:
        drawn_share, peak = map(np.array, zip(*pool.map(inside, names, chunksize=8)))
    sizes = [("Small (<4.2 cm³)", volume < 4.189), ("Medium (4.2 to 20 cm³)", (volume >= 4.189) & (volume <= 20)), ("Large (>20 cm³)", volume > 20)]
    part = lambda g: f"{(found & g).sum()} of {g.sum()}"
    ratio = get(mine, "hit_cm3") / get(mine, "true_cm3")
    out = ["# 3D mass model. Exploratory, written after the planned result was seen.\n",
           "| Mass size | Found | Found, outline mostly misses it | Found, the others | Mean Dice | Drawn / true volume, found masses, median |", "|---|---|---|---|---|---|"]
    for label, g in sizes:
        out.append(f"| {label} | {part(g)} | {part(g & missed2)} | {part(g & ~missed2)} | {dice[g].mean():.3f} | {np.median(ratio[g & found]):.2f} |")
    lost = ~found
    hu, gap = get(flat, "mass_hu"), get(flat, "mass_hu") - get(flat, "pancreas_hu")
    out += [f"\n- Found by fold: {', '.join(part(get(mine, 'fold') == k) for k in range(5))}.",
            f"- Not found: {lost.sum()}. Part of the mass was drawn but the overlap was too small: {(lost & (drawn_share > 0)).sum()}. Nothing was drawn inside it: {(lost & (drawn_share == 0)).sum()}, and in {(lost & (peak < .1)).sum()} of those the probability stayed below 0.1 everywhere in the mass.",
            f"- Patients with no candidate at all: {sum(1 for n in names if n not in {c['patient'] for c in pieces})}. Patients with no false candidate: {(get(mine, 'false') == 0).sum()}.",
            f"- False candidates: {len(false)}. Centre within 10 mm of the 2D outline: {sum(float(c['mm_from_outline']) <= 10 for c in false)}. Touching the mass: {sum(float(c['overlap']) > 0 for c in false)}. Median volume {np.median([float(c['cm3']) for c in false]):.2f} cm³.",
            f"- Outline mostly misses the mass in 3D (long run): found {part(missed3)}. In both 2D and 3D: {part(missed2 & missed3)}. In neither: {part(~missed2 & ~missed3)}.",
            f"- Found against mass brightness: Spearman {spearmanr(found, hu)[0]:.2f}. Against mass minus pancreas brightness: {spearmanr(found, gap)[0]:.2f}. Against slice thickness: {spearmanr(found, get(flat, 'thickness_mm'))[0]:.2f}."]
    both = list(seen)
    a, b = [np.array([float(d[n]["dice"]) for n in both]) for d in (seen, mine)]
    out += [f"\n| The same {len(both)} patients | Model trained on them | Model did not |", "|---|---|---|",
            f"| Mean mass Dice | {ci(a)} | {ci(b)} |",
            f"| Found | {sum(int(seen[n]['found']) for n in both)} | {sum(int(mine[n]['found']) for n in both)} |",
            f"| False candidates per patient | {np.mean([int(seen[n]['false']) for n in both]):.2f} | {np.mean([int(mine[n]['false']) for n in both]):.2f} |"]
    open("outputs/paper/mass3d_explore.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))

    # Figure: share found per group, and drawn volume against true volume.
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.6), facecolor="white", gridspec_kw={"width_ratios": [1.15, 1]})
    groups = [("All masses", found | lost), ("Outline mostly misses the mass", missed2), ("Outline holds at least half", ~missed2)] + sizes
    for y, (label, g) in zip([6, 4.8, 4, 2.8, 2, 1.2], groups):
        span = binomtest(int((found & g).sum()), int(g.sum())).proportion_ci(method="wilson")
        left.plot([span.low, span.high], [y, y], color=BLUE, linewidth=2)
        left.plot(found[g].mean(), y, "o", color=BLUE, markersize=9, markeredgecolor="white")
        left.text(1.02, y, part(g), va="center", color=INK, fontsize=9)
    left.set_yticks([6, 4.8, 4, 2.8, 2, 1.2], [g[0] for g in groups])
    left.set(xlim=(0, 1), ylim=(.7, 6.5), xlabel="Share of masses found (95% range)")
    left.set_title("A. Which masses are found", loc="left", fontsize=11)
    limits = [.05, 900]
    right.plot(limits, limits, color=GREY, linewidth=1)
    right.scatter(get(mine, "true_cm3")[found], get(mine, "hit_cm3")[found], s=42, color=BLUE, alpha=.75, edgecolors="white", linewidths=.8)
    right.set(xscale="log", yscale="log", xlim=(.4, 900), ylim=(.05, 900), xlabel="True volume (cm³)", ylabel="Drawn volume (cm³)")
    right.text(150, 330, "equal", color=INK, fontsize=9, ha="right")
    right.set_title(f"B. Volume of the {found.sum()} found masses", loc="left", fontsize=11)
    for panel in (left, right):
        panel.grid(color="#e6e5e0", linewidth=.6)
        panel.set_axisbelow(True)
        panel.tick_params(which="both", colors=INK, labelsize=9, length=0)
        for side in panel.spines.values():
            side.set_visible(False)
    fig.tight_layout()
    fig.savefig("outputs/paper/fig_mass3d.png", dpi=170)

    # Examples chosen by rank of Dice, not by eye.
    order = np.argsort(dice, kind="stable")
    fig, panels = plt.subplots(2, 3, figsize=(10, 7.2), facecolor="white")
    for panel, percent in zip(panels.flat, (10, 40, 55, 70, 85, 97)):
        name = names[order[int(percent / 100 * 196)]]
        label, spacing = expert(name)
        mass, prob = label == 2, np.load(f"data/mass_probs/{name}.npz")["prob"] / 255
        z = mass.sum(axis=(1, 2)).argmax()
        r, c = map(int, ndimage.center_of_mass(mass[z]))
        r, c = np.clip(r, 55, mass.shape[1] - 55), np.clip(c, 55, mass.shape[2] - 55)
        cut = (z, slice(r - 55, r + 55), slice(c - 55, c + 55))
        hu = sitk.GetArrayFromImage(sitk.ReadImage(f"{folder}/imagesTr/{name}.nii.gz"))[:, ::2, ::2][cut]
        turn = lambda m: m[::-1, ::-1]
        panel.imshow(turn(hu), cmap="gray", vmin=-100, vmax=240)
        for mask, colour in ((mass[cut], "#ffdc00"), (prob[cut] > CUT, "#ff46c8")):
            if mask.any():
                panel.contour(turn(mask).astype(float), [.5], colors=colour, linewidths=1.5)
        panel.set_title(f"{name}  Dice {float(mine[name]['dice']):.2f}\n{'found' if mine[name]['found'] == '1' else 'not found'}, {float(flat[name]['mass_cm3']):.1f} cm³", fontsize=9, color=INK)
        panel.axis("off")
    fig.tight_layout()
    fig.savefig("outputs/paper/fig_mass3d_examples.png", dpi=170)

if __name__ == "__main__":
    fit() if sys.argv[1:] == ["fit"] else main()
