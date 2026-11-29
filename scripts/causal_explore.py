# causal_explore.py: extra looks at the causal result. Everything here is exploratory: it was written after the result was seen.
# Run: python scripts/causal_explore.py
# Saves: outputs/paper/causal_explore.md

import csv
import glob
import numpy as np
from scipy.stats import rankdata
from causal_stats import load, mean_ci

people = load()
shape = {r["patient"]: r for r in csv.DictReader(open("outputs/paper/failure_types.csv"))}
size = {r["patient"]: float(r["mass_cm3"]) for f in glob.glob("outputs/paper/cv_1_fold*.csv") for r in csv.DictReader(open(f))}
names = sorted(people)
get = lambda p, e, k=1: people[p][e][k]
base = np.array([get(p, "mass+0") for p in names])
hu = np.array([people[p]["hu"] for p in names])
pan = np.array([people[p]["pan"] for p in names])
gap = pan - hu                              # How much darker the mass is than the pancreas.
missed = base < 0.5
rng = np.random.default_rng(0)
out = ["# Exploratory results. Written after the causal result was seen.\n"]

# 1. What goes with the share inside, alone and with the other five held fixed.
factors = {"HU": hu, "contrast (pancreas minus mass)": gap, "volume": np.array([size[p] for p in names])}
for label, key in [("compactness", "compactness"), ("bulge share", "bulge_share"), ("centre distance", "centre_distance_mm")]:
    factors[label] = np.array([float(shape[p][key]) for p in names])
grid = np.column_stack(list(factors.values()))

def partial(x, y, others):
    r = lambda v: rankdata(v)
    if others is None:
        return np.corrcoef(r(x), r(y))[0, 1]
    a = np.column_stack([np.ones(len(x))] + [r(o) for o in others.T])
    left = lambda v: r(v) - a @ np.linalg.lstsq(a, r(v), rcond=None)[0]
    return np.corrcoef(left(x), left(y))[0, 1]

def interval(i, others):
    draws = []
    for _ in range(10000):
        k = rng.integers(0, len(base), len(base))
        draws.append(partial(grid[k, i], base[k], None if others is None else grid[k][:, others]))
    return np.percentile(draws, 2.5), np.percentile(draws, 97.5)

out += ["| Factor | Spearman with share inside | Spearman with the other five held fixed |", "|---|---|---|"]
for i, label in enumerate(factors):
    rest = [j for j in range(grid.shape[1]) if j != i]
    a, b = partial(grid[:, i], base, None), partial(grid[:, i], base, grid[:, rest])
    (a0, a1), (b0, b1) = interval(i, None), interval(i, rest)
    out.append(f"| {label} | {a:+.2f} [{a0:+.2f}, {a1:+.2f}] | {b:+.2f} [{b0:+.2f}, {b1:+.2f}] |")

# 2. How many misses a dark mass could explain at all.
out += ["\n| Mass compared with the pancreas | Patients | Mostly missed | Change in share after matching, missed ones |", "|---|---|---|---|"]
change = np.array([get(p, "mass_match") - get(p, "mass+0") for p in names])
for label, pick in [("darker by 40 HU or more", gap >= 40), ("darker by 20 to 40", (gap >= 20) & (gap < 40)), ("within 20", abs(gap) < 20),
                    ("brighter by 20 or more", gap <= -20)]:
    v = change[pick & missed]
    out.append(f"| {label} | {pick.sum()} | {(pick & missed).sum()} | {v.mean():+.3f} (n={len(v)}) |" if len(v) else f"| {label} | {pick.sum()} | 0 | none |")

out.append(f"\nMissed masses that are neither 20 HU darker than the pancreas nor below 40 HU: {(missed & (gap < 20) & (hu >= 40)).sum()} of {missed.sum()}.")

# 3. Did control C test anything? Its spot must really have been made brighter.
spots = [p for p in names if "spot_before" in people[p]]
up = [p for p in spots if get(p, "spot_to_pancreas", 0) >= 20]
e1 = [p for i, p in enumerate(names) if missed[i] and gap[i] >= 20]
out.append(f"\nControl C existed for {len(spots)} patients. In the E1 group, {sum(p in up for p in e1)} of {sum(p in spots for p in e1)} spots were made at least 20 HU brighter.")
m = mean_ci([get(p, "spot_to_pancreas") - get(p, "spot_before") for p in up], rng)
out.append(f"Over all patients, {len(up)} spots were made at least 20 HU brighter. Change in share: {m[0]:+.4f} [{m[1]:+.4f}, {m[2]:+.4f}].")

# 4. The same edit size for mass only and for both, per patient, in the E1 group.
d = np.array([get(p, "both+40") - get(p, "mass+40") for p in e1])
m = mean_ci(d, rng)
out.append(f"\nE1 group, both+40 minus mass+40, per patient: {m[0]:+.3f} [{m[1]:+.3f}, {m[2]:+.3f}].")
ratio = []
for _ in range(10000):
    k = rng.integers(0, len(e1), len(e1))
    b = np.mean([get(e1[j], "both+40") - get(e1[j], "mass+0") for j in k])
    a = np.mean([get(e1[j], "mass+40") - get(e1[j], "mass+0") for j in k])
    ratio.append(abs(b) < 0.5 * abs(a))
out.append(f"In {100 * np.mean(ratio):.0f}% of redraws the contrast rule (both less than half of mass only) is met, so the 14 patients cannot say which it is.")

# 5. Are the edited masses as bright as real masses are? Real range: 5th to 95th percentile of the 197 masses.
low, high = np.percentile(hu, [5, 95])
out += [f"\nReal masses: 5th to 95th percentile of mean HU is {low:.0f} to {high:.0f}.", "\n| Edit | Edited masses outside the real range, of 197 |", "|---|---|"]
for e in ["mass-60", "mass-40", "mass-20", "mass+20", "mass+40", "mass+60", "mass+80", "mass_match", "mass_to20"]:
    new = hu + np.array([get(p, e, 0) for p in names])
    out.append(f"| {e} | {((new < low) | (new > high)).sum()} |")
new = np.array([people[p]["hu"] + get(p, "mass_match", 0) for p in e1])
out.append(f"\nE1 matched masses outside the real range: {((new < low) | (new > high)).sum()} of {len(e1)}.")
# 6. E2 by requested size of the darkening.
e2 = [i for i, p in enumerate(names) if base[i] >= 0.5 and hu[i] > 20]
need = hu[e2] - 20
loss = np.array([get(names[i], "mass_to20") - base[i] for i in e2])
out += ["\n| E2, drop in HU asked for | Patients | Change in share |", "|---|---|---|"]
for a, b in [(0, 40), (40, 60), (60, 80), (80, 300)]:
    v = loss[(need > a) & (need <= b)]
    out.append(f"| {a} to {b} | {len(v)} | {v.mean():+.3f} |" if len(v) else f"| {a} to {b} | 0 | none |")
out.append(f"\nE2 patients who fell below 50% inside: {(base[e2] + loss < 0.5).sum()} of {len(e2)}. Lost less than 0.05: {(loss > -0.05).sum()}.")
text = "\n".join(out)
open("outputs/paper/causal_explore.md", "w").write(text + "\n")
print(text)
