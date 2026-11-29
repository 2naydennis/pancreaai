# causal_stats.py: applies the decision rules of paper/causal_plan.md, word for word.
# Run: python scripts/causal_stats.py test   or   python scripts/causal_stats.py run
# Saves: outputs/paper/causal_tables.md

import sys
import csv
import glob
import numpy as np

# Average with a 95% range from redrawing patients.
def mean_ci(v, rng):
    v = np.asarray(v, float)
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    b = v[rng.integers(0, len(v), (10000, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)

# The rules. Each value is (mean, low, high).
def decide(n1, e1, e2, e1_same, c, both40, mass40):
    said = []
    if n1 < 20:
        return ["unresolved: fewer than 20 patients qualify for E1"]
    if (e1[0] < .10 and e1[2] < .20) or (e2[0] > -.10 and e2[1] > -.20):
        said.append("drop the claim")
    if abs(both40) < 0.5 * abs(mass40):
        said.append("contrast, not brightness")
    if c >= 0.5 * e1_same:
        said.append("any bright blob")
    if not said and e1[0] >= .20 and e1[1] > .10 and e2[0] <= -.20 and e2[2] < -.10 and e1_same > 2 * c:
        said.append("supported, for this model")
    return said or ["unresolved"]

# people: {patient: {"hu":, "pan":, "fold":, edit: (shift, share, prob)}}
def analyse(people, only=None):
    rng, out = np.random.default_rng(0), []
    if only:
        people = {k: v for k, v in people.items() if k in only}
    base = lambda p: p["mass+0"][1]
    g1 = [p for p in people.values() if base(p) < .5 and p["pan"] - p["hu"] >= 20]
    g2 = [p for p in people.values() if base(p) >= .5 and p["hu"] > 20]
    gain = lambda ps, e, col=1: [p[e][col] - p["mass+0"][col] for p in ps]
    e1, e2 = mean_ci(gain(g1, "mass_match"), rng), mean_ci(gain(g2, "mass_to20"), rng)
    with_c = [p for p in g1 if "spot_before" in p]
    cg = [p["spot_to_pancreas"][1] - p["spot_before"][1] for p in with_c]
    e1_same = np.mean(gain(with_c, "mass_match")) if with_c else np.nan
    c = np.mean(cg) if cg else np.nan
    both40, mass40 = np.mean(gain(g1, "both+40")) if g1 else np.nan, np.mean(gain(g1, "mass+40")) if g1 else np.nan
    f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
    out += ["| Result | Patients | Change in share | Change in mean probability | Mean shift reached, HU |", "|---|---|---|---|---|"]
    def line(label, ps, e, start="mass+0"):
        ps = [p for p in ps if e in p and start in p]
        if ps:
            out.append(f"| {label} | {len(ps)} | {f(mean_ci([p[e][1] - p[start][1] for p in ps], rng))} | {f(mean_ci([p[e][2] - p[start][2] for p in ps], rng))} | {np.mean([p[e][0] for p in ps]):+.1f} |")
    line("E1 missed dark mass matched to pancreas", g1, "mass_match")
    line("E1, only patients with control C", with_c, "mass_match")
    line("Control C: moved shape matched to pancreas", g1, "spot_to_pancreas", "spot_before")
    line("Pancreas darkened to the mass", g1, "pancreas_to_mass")
    for e in ["mass-60", "mass-40", "mass-20", "mass+20", "mass+40", "mass+60", "mass+80", "both-40", "both+40"]:
        line("E1 group, " + e, g1, e)
    line("E2 found mass moved to 20 HU", g2, "mass_to20")
    line("Control B: normal pancreas piece moved to the mass mean, E1 group", g1, "piece_to_mass", "piece_before")
    for e in ["mass-60", "mass-40", "mass-20", "mass+20", "mass+40", "mass+60", "mass+80", "both-40", "both+40"]:
        line("E2 group, " + e, g2, e)
    verdict = decide(len(g1), e1, e2, e1_same, c, both40, mass40)
    out.append("\nVerdict by the written rules: **" + "; ".join(verdict) + "**")
    if len(g1) > 1:
        v = np.array(gain(g1, "mass_match"))
        loo = (v.sum() - v) / (len(v) - 1)
        out.append(f"\nE1 leaving out one patient: {loo.min():+.3f} to {loo.max():+.3f}. Per fold: " +
                   ", ".join(f"{k}: {np.mean(gain([p for p in g1 if p['fold'] == k], 'mass_match')):+.2f} (n={sum(p['fold'] == k for p in g1)})" for k in sorted({p["fold"] for p in g1})))
    return verdict, out

def load():
    people = {}
    for path in sorted(glob.glob("outputs/paper/causal_1_fold*.csv")):
        for r in csv.DictReader(open(path)):
            p = people.setdefault(r["patient"], {"hu": float(r["mass_hu"]), "pan": float(r["pancreas_hu"]), "fold": int(r["fold"])})
            p[r["edit"]] = (float(r["achieved_shift"]), float(r["share"]), float(r["prob"]))
    return people

# Five made-up worlds where the right verdict is known.
def test():
    rng = np.random.default_rng(1)
    def world(n, match, to20, spot, both, step):
        people = {}
        for i in range(n):
            miss = i % 2 == 0
            b = .2 if miss else .9
            p = {"hu": 50., "pan": 100., "fold": i % 5, "mass+0": (0, b, b)}
            put = lambda e, d: p.__setitem__(e, (10., b + d + rng.normal(0, .01), b))
            put("mass_match", match if miss else 0); put("mass_to20", to20); put("pancreas_to_mass", 0)
            for e in ["mass-60", "mass-40", "mass-20", "mass+20", "mass+40", "mass+60", "mass+80"]:
                put(e, step)
            put("both-40", both); put("both+40", both)
            p["spot_before"], p["spot_to_pancreas"] = (0, .0, .0), (10., spot, spot)
            people[str(i)] = p
        return analyse(people)[0]
    assert world(80, .5, -.5, .02, .3, .3) == ["supported, for this model"]
    assert "drop the claim" in world(80, .02, -.5, .0, .3, .3)
    assert "drop the claim" in world(80, .5, -.02, .0, .3, .3)
    assert "any bright blob" in world(80, .5, -.5, .4, .3, .3)
    assert "contrast, not brightness" in world(80, .5, -.5, .02, .05, .3)
    assert world(80, .15, -.5, .02, .3, .3) == ["unresolved"]
    assert "fewer than 20" in world(30, .5, -.5, .02, .3, .3)[0]
    print("all checks passed")

if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        people = load()
        assert len(people) == 197
        verdict, lines = analyse(people)
        open("outputs/paper/causal_tables.md", "w").write("\n".join(lines) + "\n")
        print("\n".join(lines))
