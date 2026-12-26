# mass3d_aug_stats.py: applies the rules of paper/plan_mass_aug.md. It compares the mass model with and without augmentation.
# Run: python scripts/mass3d_aug_stats.py test   (made-up cases where the right answer is known)
#      python scripts/mass3d_aug_stats.py seen   (the 40 patients of mass3d_fit.csv, read by the new models that trained on them)
#      python scripts/mass3d_aug_stats.py run    (needs data/mass_probs_aug from train_mass3d.py aug)
# Saves: outputs/paper/mass3d_aug_fit.csv, mass3d_aug_patients.csv and mass3d_aug_tables.md

import sys
import csv
import glob
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import SimpleITK as sitk
from scipy.stats import fisher_exact, binomtest
from mass3d_stats import candidates, summary, holm, ci, found_at, folder, CUT

def rows(path):
    return {r["patient"]: r for f in sorted(glob.glob(path)) for r in csv.DictReader(open(f))}

def score(prob, name):
    label = sitk.ReadImage(f"{folder}/labelsTr/{name}.nii.gz")
    sx, sy, sz = label.GetSpacing()
    mass, drawn = sitk.GetArrayFromImage(label)[:, ::2, ::2] == 2, prob > CUT
    return float(2 * (drawn & mass).sum() / (drawn.sum() + mass.sum())), candidates(prob, mass, None, (sz, sy * 2, sx * 2))

def both(name):
    return [score(np.load(f"{place}/{name}.npz")["prob"].astype(np.float32) / 255, name) for place in ("data/mass_probs", "data/mass_probs_aug")]

# old and new are lists of (Dice, candidates), one per patient, in the same order.
def analyse(old, new, missed):
    a, b = [np.array([summary(p[1])["found"] for p in group]) for group in (old, new)]
    fa, fb = [np.array([summary(p[1])["false"] for p in group]) for group in (old, new)]
    da, db = [np.array([p[0] for p in group]) for group in (old, new)]
    gain, loss = int((b & ~a).sum()), int((a & ~b).sum())
    p1 = binomtest(gain, gain + loss).pvalue if gain + loss else 1.0
    p2 = fisher_exact([[(b & missed).sum(), (~b & missed).sum()], [(b & ~missed).sum(), (~b & ~missed).sum()]])[1]
    p = holm([p1, p2])
    draws = (fb - fa)[np.random.default_rng(0).integers(0, len(a), (10000, len(a)))].mean(axis=1)
    verdict = "no clear difference"
    if p[0] < 0.05:
        verdict = "finds more masses" if gain > loss else "finds fewer masses"
        if gain > loss and np.percentile(draws, 2.5) > 0:
            verdict += ", at the cost of more false candidates"
    part = lambda f, g: f"{(f & g).sum()} of {g.sum()}"
    out = [f"The mass model with augmentation (new) against without (old), {len(a)} hidden patients. Rules: `paper/plan_mass_aug.md`.\n", f"**Main result: {verdict}.**\n",
           "| Planned test | Result | p | Holm p |", "|---|---|---|---|",
           f"| 1. Masses found, new against old | {b.sum()} against {a.sum()} (gained {gain}, lost {loss}) | {p1:.2g} | {p[0]:.2g} |",
           f"| 2. New model: masses the outline mostly misses against the rest | {part(b, missed)} against {part(b, ~missed)} | {p2:.2g} | {p[1]:.2g} |",
           "\n| Estimate | Old | New | New minus old [95% CI] |", "|---|---|---|---|",
           f"| Share of masses found | {a.mean():.3f} | {b.mean():.3f} | {ci(b.astype(int) - a.astype(int))} |",
           f"| False candidates per patient | {fa.mean():.3f} | {fb.mean():.3f} | {ci(fb - fa)} |",
           f"| Mean mass Dice | {da.mean():.3f} | {db.mean():.3f} | {ci(db - da)} |",
           f"| Found among the masses the outline mostly misses | {part(a, missed)} | {part(b, missed)} | |"]
    for allowed in (0.5, 1, 2):
        out.append(f"| Found at up to {allowed} false per patient | {found_at([x[1] for x in old], allowed):.3f} | {found_at([x[1] for x in new], allowed):.3f} | |")
    return verdict, p, out

def test():
    hit, wrong = {"cm3": 1.0, "score": .9, "overlap": .5, "mm_from_outline": 0.0}, {"cm3": 1.0, "score": .8, "overlap": 0.0, "mm_from_outline": 0.0}
    miss, yes, noisy = (0.0, []), (.6, [hit]), (.6, [hit, wrong])
    group = np.arange(100) < 20
    half = [yes if i % 2 else miss for i in range(100)]
    assert analyse(half, half, group)[0] == "no clear difference"
    assert analyse(half, [yes] * 100, group)[0] == "finds more masses"
    assert analyse(half, [noisy] * 100, group)[0] == "finds more masses, at the cost of more false candidates"
    assert analyse(half, [miss] * 100, group)[0] == "finds fewer masses"
    few = [yes if i % 2 or i < 6 else miss for i in range(100)]           # Three gained, none lost: too few to claim anything.
    assert analyse(half, few, group)[0] == "no clear difference"
    assert analyse(half, [miss if g else yes for g in group], group)[1][1] < 1e-6
    print("all checks passed")

# The same check as mass3d_explore.py fit, with the new weights.
def seen():
    import torch
    import train_mass3d as t
    with open("outputs/paper/mass3d_aug_fit.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient", "model_fold", "dice", "found", "false"])
        loaded = None
        for name, r in rows("outputs/paper/mass3d_fit.csv").items():
            k = int(r["model_fold"])
            assert name + ".nii.gz" not in t.folds[k]                      # These patients must be ones the model trained on.
            if loaded != k:
                model, loaded = t.new_model(), k
                model.load_state_dict(torch.load(f"models/mass3daug_fold{k}.pt", map_location=t.device))
            dice, found = score(t.predict(model.eval(), name + ".nii.gz").astype(np.float32) / 255, name)
            s = summary(found)
            w.writerow([name, k, round(dice, 4), int(s["found"]), s["false"]])

def run():
    flat, before = rows("outputs/paper/cv_1_fold*.csv"), rows("outputs/paper/mass3d_patients.csv")
    names = sorted(flat)
    with ProcessPoolExecutor(4) as pool:
        old, new = zip(*pool.map(both, names, chunksize=4))
    assert len(names) == 197
    for n, (dice, found) in zip(names, old):                              # The old model must give its published numbers again.
        assert abs(dice - float(before[n]["dice"])) < 1e-3 and summary(found)["found"] == (before[n]["found"] == "1")
    out = analyse(old, new, np.array([float(flat[n]["mass_found"]) < .5 for n in names]))[2]
    first, second = rows("outputs/paper/mass3d_fit.csv"), rows("outputs/paper/mass3d_aug_fit.csv")
    assert list(first) == list(second) and len(first) == 40
    where = [names.index(n) for n in first]
    out += ["\n| Memorising: mean mass Dice of the same 40 patients | Old | New |", "|---|---|---|"]
    a, b = [np.array([float(r["dice"]) for r in d.values()]) for d in (first, second)]
    c, d = [np.array([group[i][0] for i in where]) for group in (old, new)]
    out += [f"| Models that trained on them | {ci(a)} | {ci(b)} |", f"| Models that did not | {ci(c)} | {ci(d)} |", f"| Gap | {ci(a - c)} | {ci(b - d)} |",
            f"| Found by models that trained on them | {sum(int(r['found']) for r in first.values())} | {sum(int(r['found']) for r in second.values())} |"]
    with open("outputs/paper/mass3d_aug_patients.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient", "fold", "dice", "found", "false"])
        w.writerows([n, flat[n]["fold"], round(p[0], 4), int(summary(p[1])["found"]), summary(p[1])["false"]] for n, p in zip(names, new))
    open("outputs/paper/mass3d_aug_tables.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))

if __name__ == "__main__":
    {"test": test, "seen": seen, "run": run}[sys.argv[1]]()
