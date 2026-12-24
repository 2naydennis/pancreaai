# cv3d_stats.py: applies the rules of paper/plan_3d.md to the 3D and 2D results.
# Run: python scripts/cv3d_stats.py test   or   python scripts/cv3d_stats.py run   (add cv3d_long for the longer run)
# Saves: outputs/paper/NAME_tables.md, NAME is cv3d or cv3d_long

import sys
import csv
import glob
import numpy as np
from scipy.stats import binomtest

# Average with a 95% range from redrawing patients.
def mean_ci(v):
    rng = np.random.default_rng(0)
    b = v[rng.integers(0, len(v), (10000, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)

# The plan's words for the main result.
def verdict(low, high):
    if low > 0:
        return "3D keeps more of the mass inside"
    if high < 0:
        return "3D keeps less of the mass inside"
    return "no clear difference"

# a and b are {patient: {"dice":, "pancreas_found":, "mass_found":, "fold":}}, 3D first.
def analyse(a, b):
    names = sorted(a)
    assert sorted(b) == names, "both models must score the same patients"
    get = lambda d, key: np.array([float(d[n][key]) for n in names])
    f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
    main = mean_ci(get(a, "mass_found") - get(b, "mass_found"))
    out = [f"3D against 2D, the same {len(names)} patients, each scored by a model that did not train on them.\n",
           "| Result | 3D | 2D | 3D minus 2D [95% CI] |", "|---|---|---|---|"]
    for key, label in [("mass_found", "Main: share of mass inside"), ("pancreas_found", "Third: share of normal pancreas inside"), ("dice", "Dice")]:
        out.append(f"| {label} | {get(a, key).mean():.3f} | {get(b, key).mean():.3f} | {f(mean_ci(get(a, key) - get(b, key)))} |")
    miss_a, miss_b = get(a, "mass_found") < 0.5, get(b, "mass_found") < 0.5
    only_a, only_b = int((miss_a & ~miss_b).sum()), int((~miss_a & miss_b).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    out.append(f"\nSecond: mostly missed by 3D {miss_a.sum()}, by 2D {miss_b.sum()}. Missed only by 3D {only_a}, only by 2D {only_b}. Exact McNemar p = {p:.4f}.")
    out.append("\n| Fold | Patients | Share of mass inside, 3D minus 2D | Dice, 3D minus 2D |")
    out.append("|---|---|---|---|")
    for k in sorted({int(a[n]["fold"]) for n in names}):
        pick = np.array([int(a[n]["fold"]) == k for n in names])
        out.append(f"| {k} | {pick.sum()} | {(get(a, 'mass_found') - get(b, 'mass_found'))[pick].mean():+.3f} | {(get(a, 'dice') - get(b, 'dice'))[pick].mean():+.3f} |")
    said = verdict(main[1], main[2])
    out.append(f"\nVerdict by the written rule: **{said}**")
    return said, out

def load(pattern):
    return {r["patient"]: r for path in sorted(glob.glob(pattern)) for r in csv.DictReader(open(path))}

# Three made-up worlds where the right verdict is known.
def test():
    rng = np.random.default_rng(1)
    def world(gain):
        b = {str(i): {"fold": i % 5, "dice": .6, "pancreas_found": .7, "mass_found": rng.uniform(.2, .9)} for i in range(100)}
        a = {k: dict(v, mass_found=v["mass_found"] + gain + rng.normal(0, .02)) for k, v in b.items()}
        return analyse(a, b)[0]
    assert world(.1) == "3D keeps more of the mass inside"
    assert world(-.1) == "3D keeps less of the mass inside"
    assert world(0) == "no clear difference"
    print("all checks passed")

if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        name = sys.argv[2] if len(sys.argv) > 2 else "cv3d"
        a, b = load(f"outputs/paper/{name}_fold*.csv"), load("outputs/paper/cv_1_fold*.csv")
        assert len(a) == 197, "all five 3D folds must be finished"
        lines = analyse(a, b)[1]
        if name != "cv3d":    # The longer run is also compared with the short one, with no rule.
            lines += ["\n## Long 3D against short 3D (no rule)\n"] + [t.replace("3D", "long").replace("2D", "short") for t in analyse(a, load("outputs/paper/cv3d_fold*.csv"))[1][1:-1]]
        open(f"outputs/paper/{name}_tables.md", "w").write("\n".join(lines) + "\n")
        print("\n".join(lines))
