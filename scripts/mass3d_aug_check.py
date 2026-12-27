# mass3d_aug_check.py: counts the results of paper/plan_mass_aug.md again with separate code, then adds exploratory numbers.
# Run: python scripts/mass3d_aug_check.py    (after mass3d_aug_stats.py run)
# Saves: outputs/paper/mass3d_aug_check.md

import re
import csv
import glob
from math import comb
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import SimpleITK as sitk

def rows(path):
    return {r["patient"]: r for f in sorted(glob.glob(path)) for r in csv.DictReader(open(f))}

flat, saved = rows("outputs/paper/cv_1_fold*.csv"), rows("outputs/paper/mass3d_aug_patients.csv")
names = sorted(flat)

# Found or not, false candidates, Dice and true volume of one patient. The pieces come from SimpleITK, not scipy.
def one(name, place):
    label = sitk.ReadImage(f"data/Task07_Pancreas/labelsTr/{name}.nii.gz")
    cm3 = np.prod(label.GetSpacing()) * 4 / 1000
    mass = sitk.GetArrayFromImage(label)[:, ::2, ::2] == 2
    drawn = np.load(f"{place}/{name}.npz")["prob"] >= 128                # 128 of 255 is the first saved level above 0.5.
    pieces = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(drawn.astype(np.uint8)), True)).ravel()
    size = np.bincount(pieces)
    inside = np.bincount(pieces[mass.ravel()], minlength=len(size))
    big = [i for i in range(1, len(size)) if size[i] * cm3 >= 0.1]
    hits = sum(inside[i] / (size[i] + mass.sum() - inside[i]) >= 0.1 for i in big)
    return hits > 0, len(big) - hits, 2 * (drawn & mass).sum() / (drawn.sum() + mass.sum()), mass.sum() * cm3

def ci(v):
    v = np.asarray(v, float)
    draws = v[np.random.default_rng(7).integers(0, len(v), (10000, len(v)))].mean(axis=1)
    return f"{v.mean():.3f} [{np.percentile(draws, 2.5):.3f}, {np.percentile(draws, 97.5):.3f}]"

def last_loss(path):
    return np.mean([float(x) for x in re.findall(r"step (?:5[5-9]00|6000) loss ([\d.]+)", open(path).read())])

with ThreadPoolExecutor(6) as pool:
    old, new = [list(pool.map(lambda n: one(n, place), names)) for place in ("data/mass_probs", "data/mass_probs_aug")]
a, b = [np.array([p[0] for p in group]) for group in (old, new)]
da, db = [np.array([p[2] for p in group]) for group in (old, new)]
volume = np.array([p[3] for p in new])
wrong = sum(int(p[0]) != int(saved[n]["found"]) or p[1] != int(saved[n]["false"]) or abs(p[2] - float(saved[n]["dice"])) > 1e-4 for p, n in zip(new, names))

gain, loss = int((b & ~a).sum()), int((a & ~b).sum())
mcnemar = min(1, 2 * sum(comb(gain + loss, k) for k in range(min(gain, loss) + 1)) / 2 ** (gain + loss))
missed = np.array([float(flat[n]["mass_found"]) < .5 for n in names])
total, group, hit = int(b.sum()), int(missed.sum()), int((b & missed).sum())
chance = [comb(group, k) * comb(len(names) - group, total - k) / comb(len(names), total) for k in range(group + 1)]
fisher = sum(p for p in chance if p <= chance[hit] * (1 + 1e-9))

first, second = rows("outputs/paper/mass3d_fit.csv"), rows("outputs/paper/mass3d_aug_fit.csv")
where = [names.index(n) for n in first]
sa, sb = [np.array([float(f[n]["dice"]) for n in first]) for f in (first, second)]
part = lambda f, g: f"{(f & g).sum()} of {g.sum()}"
out = ["Written after the result was seen. The first part checks the planned numbers with separate code. The second part is exploratory.\n",
       f"- Patients whose result differs from `mass3d_aug_patients.csv`: {wrong} of {len(names)}",
       f"- Found: {b.sum()} new, {a.sum()} old, gained {gain}, lost {loss}, McNemar p = {mcnemar:.2g}",
       f"- Found among masses the outline mostly misses: {part(b, missed)}, the rest {part(b, ~missed)}, Fisher p = {fisher:.2g}\n",
       "Exploratory:\n",
       f"- Found by both models: {(a & b).sum()}. By neither: {(~a & ~b).sum()}. By at least one: {(a | b).sum()}",
       f"- Change in mass Dice, the 40 patients the models trained on: {ci(sb - sa)}",
       f"- Change in the gap between seen and hidden: {ci((sb - db[where]) - (sa - da[where]))}",
       f"- Found among the 40 when hidden: {b[where].sum()} new, {a[where].sum()} old",
       f"- Mean training loss from step 5,500 on: {last_loss('outputs/train_log_mass3d_aug.txt'):.3f} new, {last_loss('outputs/train_log_mass3d.txt'):.3f} old\n",
       "| Mass size | Old | New |", "|---|---|---|"]
for label, size in (("Under 4.189 cm³", volume < 4.189), ("4.189 to 20 cm³", (volume >= 4.189) & (volume <= 20)), ("Over 20 cm³", volume > 20)):
    out.append(f"| {label} | {part(a, size)} | {part(b, size)} |")
open("outputs/paper/mass3d_aug_check.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
