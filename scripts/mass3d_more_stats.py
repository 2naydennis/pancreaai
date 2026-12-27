# mass3d_more_stats.py: applies the rules of paper/plan_more_patients.md. It compares the mass model with and without the extra patients.
# Run: python scripts/mass3d_more_stats.py test   (made-up cases where the right answer is known)
#      python scripts/mass3d_more_stats.py safe   (the safety check before training, on 20 extra training patients)
#      python scripts/mass3d_more_stats.py seen   (the 40 patients of mass3d_fit.csv, read by the new models that trained on them)
#      python scripts/mass3d_more_stats.py run    (after train_mass3d.py more and newtest)
# Saves: outputs/paper/mass3d_more_fit.csv, mass3d_more_patients.csv and mass3d_more_tables.md

import sys
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import binomtest
from mass3d_stats import candidates, summary, holm, ci, CUT
from mass3d_aug_stats import rows, score

LIST = "outputs/paper/panorama_patients.csv"

def ours(name):
    return [score(np.load(f"{place}/{name}.npz")["prob"].astype(np.float32) / 255, name) for place in ("data/mass_probs", "data/mass_probs_more")]

def theirs(study):
    d, out = np.load(f"data/panorama/volumes/{study}.npz"), []
    for tag in ("mass3d", "mass3dmore"):
        prob, mass = np.load(f"data/panorama/probs_{tag}/{study}.npz")["prob"].astype(np.float32) / 255, d["truth"]
        drawn = prob > CUT
        out.append((float(2 * (drawn & mass).sum() / max(1, drawn.sum() + mass.sum())), candidates(prob, mass, None, tuple(d["spacing"]))))
    return out

def found_false(group):
    s = [summary(p[1]) for p in group]
    return np.array([x["found"] for x in s]), np.array([x["false"] for x in s])

# Each group is a pair (old, new) of lists of (Dice, candidates), one per patient, in the same order.
def analyse(groups):
    counts, raw = [], []
    for old, new in groups:
        (a, fa), (b, fb) = found_false(old), found_false(new)
        gain, loss = int((b & ~a).sum()), int((a & ~b).sum())
        raw.append(binomtest(gain, gain + loss).pvalue if gain + loss else 1.0)
        counts.append((a, b, fa, fb, gain, loss))
    verdicts = []
    for (a, b, fa, fb, gain, loss), p in zip(counts, holm(raw)):
        word = "no clear difference"
        if p < 0.05:
            word = "finds more masses" if gain > loss else "finds fewer masses"
            draws = (fb - fa)[np.random.default_rng(0).integers(0, len(a), (10000, len(a)))].mean(axis=1)
            if gain > loss and np.percentile(draws, 2.5) > 0:
                word += ", at the cost of more false candidates"
        verdicts.append((word, p))
    return verdicts, raw, counts

def test():
    hit, wrong = {"cm3": 1.0, "score": .9, "overlap": .5, "mm_from_outline": 0.0}, {"cm3": 1.0, "score": .8, "overlap": 0.0, "mm_from_outline": 0.0}
    miss, yes, noisy = (0.0, []), (.6, [hit]), (.6, [hit, wrong])
    half = [yes if i % 2 else miss for i in range(100)]
    words = lambda *groups: [v[0] for v in analyse(groups)[0]]
    assert words((half, half), (half, half)) == ["no clear difference"] * 2
    assert words((half, [yes] * 100), (half, half)) == ["finds more masses", "no clear difference"]
    assert words((half, half), (half, [noisy] * 100)) == ["no clear difference", "finds more masses, at the cost of more false candidates"]
    assert words((half, [miss] * 100), (half, [yes] * 100)) == ["finds fewer masses", "finds more masses"]
    six = [yes if i % 2 or i < 12 else miss for i in range(100)]          # Six gained, none lost: p = 0.031, and Holm makes it 0.062.
    assert words((half, six), (half, half)) == ["no clear difference"] * 2
    assert abs(analyse([(half, six), (half, half)])[1][0] - 0.03125) < 1e-9
    print("all checks passed")

# A flipped or wrongly converted scan would give a very low Dice here.
def safe():
    import torch
    import train_mass3d as t
    model = t.new_model()
    model.load_state_dict(torch.load("models/cv3d_fold0.pt", map_location=t.device))
    dice = []
    for study in t.panorama("extra")[:20]:
        d = np.load(f"data/panorama/volumes/{study}.npz")
        drawn, organ = t.probability(model.eval(), d["image"])[0, 0].numpy() > 0.5, d["mask"] > 0
        dice.append(2 * (drawn & organ).sum() / (drawn.sum() + organ.sum()))
    print("pancreas Dice of", len(dice), "extra patients: median", round(float(np.median(dice)), 3), "lowest", round(float(min(dice)), 3), "highest", round(float(max(dice)), 3))
    print("SAFE" if len(dice) == 20 and np.median(dice) >= 0.4 else "NOT SAFE, do not train")

def seen():
    import torch
    import train_mass3d as t
    with open("outputs/paper/mass3d_more_fit.csv", "w", newline="") as f:
        w, loaded = csv.writer(f), None
        w.writerow(["patient", "model_fold", "dice", "found", "false"])
        for name, r in rows("outputs/paper/mass3d_fit.csv").items():
            k = int(r["model_fold"])
            assert name + ".nii.gz" not in t.folds[k]                      # These patients must be ones the model trained on.
            if loaded != k:
                model, loaded = t.new_model(), k
                model.load_state_dict(torch.load(f"models/mass3dmore_fold{k}.pt", map_location=t.device))
            dice, found = score(t.predict(model.eval(), name + ".nii.gz").astype(np.float32) / 255, name)
            s = summary(found)
            w.writerow([name, k, round(dice, 4), int(s["found"]), s["false"]])

def run():
    import train_mass3d as t
    flat, before = rows("outputs/paper/cv_1_fold*.csv"), rows("outputs/paper/mass3d_patients.csv")
    names, cancer, none = sorted(flat), t.panorama("test_cancer"), t.panorama("test_no_cancer")
    with ProcessPoolExecutor(4) as pool:
        groups = [tuple(zip(*pool.map(f, who, chunksize=4))) for f, who in ((ours, names), (theirs, cancer), (theirs, none))]
    assert len(names) == 197
    for n, (dice, found) in zip(names, groups[0][0]):                     # The old model must give its published numbers again.
        assert abs(dice - float(before[n]["dice"])) < 1e-3 and summary(found)["found"] == (before[n]["found"] == "1")
    verdicts, raw, counts = analyse(groups[:2])
    titles = ["1. Our hidden patients (main)", "2. New test patients with cancer"]
    out = [f"The mass model with extra patients (new) against without (old). Rules: `paper/plan_more_patients.md`. Extra training patients: {len(t.panorama('extra'))}.\n",
           "| Planned test | Result | Found, new against old | Gained, lost | p | Holm p |", "|---|---|---|---|---|---|"]
    for title, (word, p), q, (a, b, fa, fb, gain, loss) in zip(titles, verdicts, raw, counts):
        out.append(f"| {title} | **{word}** | {b.sum()} against {a.sum()} of {len(a)} | {gain}, {loss} | {q:.2g} | {p:.2g} |")
    for title, (old, new), (a, b, fa, fb, _, _) in zip(titles, groups, counts):
        da, db = [np.array([p[0] for p in g]) for g in (old, new)]
        out += [f"\n| {title[3:]} | Old | New | New minus old [95% CI] |", "|---|---|---|---|",
                f"| Share of masses found | {a.mean():.3f} | {b.mean():.3f} | {ci(b.astype(int) - a.astype(int))} |",
                f"| False candidates per patient | {fa.mean():.3f} | {fb.mean():.3f} | {ci(fb - fa)} |",
                f"| Mean mass Dice | {da.mean():.3f} | {db.mean():.3f} | {ci(db - da)} |"]
    missed = np.array([float(flat[n]["mass_found"]) < .5 for n in names])
    out.append(f"\nFound among the {missed.sum()} masses the 2D outline mostly misses: old {(counts[0][0] & missed).sum()}, new {(counts[0][1] & missed).sum()}.")
    fa, fb = [found_false(g)[1] for g in groups[2]]
    out += [f"\n| {len(none)} patients without pancreatic cancer | Old | New | New minus old [95% CI] |", "|---|---|---|---|",
            f"| Share with at least one false alarm | {ci(fa > 0)} | {ci(fb > 0)} | {ci((fb > 0).astype(int) - (fa > 0).astype(int))} |",
            f"| False candidates per patient | {fa.mean():.3f} | {fb.mean():.3f} | {ci(fb - fa)} |"]
    first, second = rows("outputs/paper/mass3d_fit.csv"), rows("outputs/paper/mass3d_more_fit.csv")
    assert list(first) == list(second) and len(first) == 40
    where = [names.index(n) for n in first]
    a, b = [np.array([float(r["dice"]) for r in d.values()]) for d in (first, second)]
    c, d = [np.array([g[i][0] for i in where]) for g in groups[0]]
    out += ["\n| Mean mass Dice of the same 40 patients | Old | New |", "|---|---|---|", f"| Models that trained on them | {ci(a)} | {ci(b)} |",
            f"| Models that did not | {ci(c)} | {ci(d)} |", f"| Gap | {ci(a - c)} | {ci(b - d)} |"]
    with open("outputs/paper/mass3d_more_patients.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient", "group", "old_dice", "old_found", "old_false", "new_dice", "new_found", "new_false"])
        for who, label, pair in zip((names, cancer, none), ("msd_hidden", "test_cancer", "test_no_cancer"), groups):
            for n, *both in zip(who, *pair):
                w.writerow([n, label] + [v for p in both for v in (round(p[0], 4), int(summary(p[1])["found"]), summary(p[1])["false"])])
    open("outputs/paper/mass3d_more_tables.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))

if __name__ == "__main__":
    {"test": test, "safe": safe, "seen": seen, "run": run}[sys.argv[1]]()
