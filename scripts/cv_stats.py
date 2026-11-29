# cv_stats.py: the planned analysis of the confirmatory study (see paper/analysis_plan.md).
# Run: python scripts/cv_stats.py 1    (small model)     or 3 (3-slice model)
# Saves: outputs/paper/cv_tables_SLICES.md

import csv
import sys
import glob
import numpy as np
from scipy.stats import spearmanr, fisher_exact
from sklearn.linear_model import LogisticRegression

SLICES = sys.argv[1]
place = sys.argv[2] if len(sys.argv) > 2 else "outputs/paper"    # Another folder is only used for testing.
rows = [r for path in sorted(glob.glob(f"{place}/cv_{SLICES}_fold*.csv")) for r in csv.DictReader(open(path))]
assert len(rows) == 197 and len({r["patient"] for r in rows}) == 197    # Every patient once.
col = lambda k: np.array([float(r[k]) for r in rows])
found, size, hu = col("mass_found"), col("mass_cm3"), col("mass_hu")
contrast, missed = hu - col("pancreas_hu"), found < 0.5
rng = np.random.default_rng(0)
resamples = [rng.integers(0, 197, 197) for _ in range(2000)]    # The same redrawn patients for every range.
out = []
say = out.append

# A 95% range from redrawing patients.
def ci(fn):
    values = [fn(i) for i in resamples]
    return np.nanpercentile(values, 2.5), np.nanpercentile(values, 97.5)

# The Wilson range for "k out of n".
def wilson(k, n):
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return f"{k} of {n} ({100 * p:.0f}%, {100 * (mid - half) / (1 + z * z / n):.0f} to {100 * (mid + half) / (1 + z * z / n):.0f})"

d, p = col("dice"), col("pancreas_found")
say(f"Mean Dice {d.mean():.3f} [{ci(lambda i: d[i].mean())[0]:.3f}, {ci(lambda i: d[i].mean())[1]:.3f}], below 0.5: {(d < .5).sum()} of 197, median pancreas found {np.median(p):.2f}, median mass found {np.median(found):.2f}\n")
say(f"Mostly missed: {wilson(missed.sum(), 197)}. Of these, {(missed & (p >= .5)).sum()} had at least half of the normal pancreas found.\n")

# The three planned tests, with Holm's correction.
small, mid, big = size < 4.189, (size >= 4.189) & (size <= 20), size > 20
r1, p1 = spearmanr(hu, found)
r2, p2 = spearmanr(size, found)
odds, p3 = fisher_exact([[missed[big].sum(), (~missed[big]).sum()], [missed[small].sum(), (~missed[small]).sum()]])
raw = [p1, p2, p3]
holm, worst = [0] * 3, 0
for rank, k in enumerate(np.argsort(raw)):
    worst = max(worst, min(1, (3 - rank) * raw[k]))
    holm[k] = worst
say("| Test | Result | p | Holm p |\n|---|---|---|---|")
for label, x, r, k in [("H1 HU vs share found", hu, r1, 0), ("H2 volume vs share found", size, r2, 1)]:
    lo, hi = ci(lambda i: spearmanr(x[i], found[i])[0])
    say(f"| {label} | rho {r:.2f} [{lo:.2f}, {hi:.2f}] | {raw[k]:.2g} | {holm[k]:.2g} |")
say(f"| H3 large vs small mostly missed | odds ratio {odds:.2f} | {p3:.2g} | {holm[2]:.2g} |\n")
for label, g in [("small <4.189", small), ("medium", mid), ("large >20", big)]:
    say(f"- {label}: mostly missed {wilson(missed[g].sum(), g.sum())}, median share {np.median(found[g]):.2f}")

# Size and darkness together. Each number is the odds ratio for one standard step up.
say("\n| Logistic model | Factor | Odds ratio of mostly missed, per SD [95% CI] |\n|---|---|---|")
for label, third in [("volume + HU", hu), ("volume + contrast", contrast)]:
    X = np.column_stack([np.log(size), third])
    X = (X - X.mean(0)) / X.std(0)
    fit = lambda i: np.exp(LogisticRegression(C=np.inf, max_iter=500).fit(X[i], missed[i]).coef_[0])
    best, boot = fit(np.arange(197)), np.array([fit(i) for i in resamples])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    for j, name in enumerate(["log volume", label.split(" + ")[1]]):
        say(f"| {label} | {name} | {best[j]:.2f} [{lo[j]:.2f}, {hi[j]:.2f}] |")

# Would a second stage still see the mass?
say("\n| Region | Mass at least 95% inside, all | Mass under 50% inside, all | At least 95% inside, mostly missed only | Median region, cm3 |\n|---|---|---|---|---|")
regions = [(f"box around {k}, +{mm} mm", f"{k}_box{mm}") for k in ["largest", "all"] for mm in [0, 10, 20, 30]]
for label, key in regions + [(f"outline grown {mm} mm", f"grow{mm}") for mm in [0, 5, 10, 20]]:
    s = col(key + "_mass")
    say(f"| {label} | {wilson((s >= .95).sum(), 197)} | {wilson((s < .5).sum(), 197)} | {wilson((s[missed] >= .95).sum(), missed.sum())} | {np.median(col(key + '_cm3')):.0f} |")

text = "\n".join(out) + "\n"
if place == "outputs/paper":
    open(f"outputs/paper/cv_tables_{SLICES}.md", "w").write("Cross-validation over the 197 training patients. Planned analysis.\n\n" + text)
print(text)
