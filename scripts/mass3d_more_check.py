# mass3d_more_check.py: counts the results of paper/plan_more_patients.md again with separate code, then adds exploratory numbers.
# Run: python scripts/mass3d_more_check.py    (after mass3d_more_stats.py run)
# Saves: outputs/paper/mass3d_more_check.md

import csv
import glob
from math import comb
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import SimpleITK as sitk

def rows(path):
    return {r["patient"]: r for f in sorted(glob.glob(path)) for r in csv.DictReader(open(f))}

flat, saved = rows("outputs/paper/cv_1_fold*.csv"), rows("outputs/paper/mass3d_more_patients.csv")

# The true mass and the volume of one point in cm3.
def truth(name, group):
    if group == "msd_hidden":
        label = sitk.ReadImage(f"data/Task07_Pancreas/labelsTr/{name}.nii.gz")
        return sitk.GetArrayFromImage(label)[:, ::2, ::2] == 2, np.prod(label.GetSpacing()) * 4 / 1000
    d = np.load(f"data/panorama/volumes/{name}.npz")
    return d["truth"] > 0, np.prod(d["spacing"]) / 1000

# Found or not, false candidates, Dice, and the score of every candidate that hits or misses. The pieces come from SimpleITK, not scipy.
def count(path, mass, cm3):
    prob = np.load(path)["prob"]
    drawn = prob >= 128                                                  # 128 of 255 is the first saved level above 0.5.
    pieces = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(drawn.astype(np.uint8)), True)).ravel()
    size = np.bincount(pieces)
    inside = np.bincount(pieces[mass.ravel()], minlength=len(size))
    big = [i for i in range(1, len(size)) if size[i] * cm3 >= 0.1]
    score = np.bincount(pieces, prob.ravel()) / 255 / np.maximum(size, 1)
    hit = [score[i] for i in big if inside[i] / (size[i] + mass.sum() - inside[i]) >= 0.1]
    wrong = [score[i] for i in big if inside[i] / (size[i] + mass.sum() - inside[i]) < 0.1]
    return len(hit) > 0, len(wrong), 2 * (drawn & mass).sum() / max(1, drawn.sum() + mass.sum()), hit, wrong

def one(name):
    group = saved[name]["group"]
    mass, cm3 = truth(name, group)
    places = ("data/mass_probs", "data/mass_probs_more") if group == "msd_hidden" else ("data/panorama/probs_mass3d", "data/panorama/probs_mass3dmore")
    old, new = [count(f"{p}/{name}.npz", mass, cm3) for p in places]
    r = saved[name]
    same = all(int(v[0]) == int(r[t + "_found"]) and v[1] == int(r[t + "_false"]) and abs(v[2] - float(r[t + "_dice"])) < 1e-4 for v, t in ((old, "old"), (new, "new")))
    return group, old, new, mass.sum() * cm3, same

def mcnemar(gain, loss):
    return min(1, 2 * sum(comb(gain + loss, k) for k in range(min(gain, loss) + 1)) / 2 ** (gain + loss)) if gain + loss else 1.0

# Share of masses found when the score cutoff is raised until the false alarms are at most the allowed number.
# Alarms come from the same patients (false candidates per patient) or from the patients without cancer (share with an alarm).
def found_when(cancer, alarms, allowed, share):
    best = 0.0
    for cut in sorted({s for d in cancer + alarms for s in d[3] + d[4]}):
        level = np.mean([(any if share else sum)(s >= cut for s in d[4]) for d in alarms])
        if level <= allowed:
            best = max(best, np.mean([any(s >= cut for s in d[3]) for d in cancer]))
    return best

part = lambda f, g: f"{(f & g).sum()} of {g.sum()}"

if __name__ == "__main__":
    names = list(saved)
    with ThreadPoolExecutor(6) as pool:
        done = list(pool.map(one, names))
    out = ["The first part checks the planned numbers with separate code. It was written before the result was seen. The second part is exploratory.\n",
           f"- Patients whose result differs from `mass3d_more_patients.csv`: {sum(not d[4] for d in done)} of {len(done)}"]
    tables = []
    for group in ("msd_hidden", "test_cancer", "test_no_cancer"):
        who = [i for i, d in enumerate(done) if d[0] == group]
        a, b = [np.array([done[i][k][0] for i in who]) for k in (1, 2)]
        fa, fb = [np.array([done[i][k][1] for i in who]) for k in (1, 2)]
        volume = np.array([done[i][3] for i in who])
        if group == "test_no_cancer":
            out.append(f"- {group}: false alarm in {(fa > 0).sum()} old, {(fb > 0).sum()} new, of {len(who)}. False candidates {fa.mean():.3f} old, {fb.mean():.3f} new")
            continue
        gain, loss = int((b & ~a).sum()), int((a & ~b).sum())
        out.append(f"- {group}: found {b.sum()} new, {a.sum()} old, of {len(who)}, gained {gain}, lost {loss}, McNemar p = {mcnemar(gain, loss):.2g}. False candidates {fa.mean():.3f} old, {fb.mean():.3f} new")
        if group == "msd_hidden":
            missed = np.array([float(flat[names[i]]["mass_found"]) < .5 for i in who])
            out.append(f"- Of the masses the outline mostly misses: {part(a, missed)} old, {part(b, missed)} new. The rest: {part(a, ~missed)} old, {part(b, ~missed)} new")
        tables += [f"\n| {group}, mass size | Old | New |", "|---|---|---|"]
        for label, size in (("Under 4.189 cm³", volume < 4.189), ("4.189 to 20 cm³", (volume >= 4.189) & (volume <= 20)), ("Over 20 cm³", volume > 20)):
            tables.append(f"| {label} | {part(a, size)} | {part(b, size)} |")
    out += ["\nExploratory:"] + tables
    pick = lambda group, k: [d[k] for d in done if d[0] == group]
    out += ["\nShare found when both models may make equally many false alarms (added after the result was seen):\n",
            "| Patients | False alarms allowed | Old | New |", "|---|---|---|---|"]
    for group in ("msd_hidden", "test_cancer"):
        for allowed in (0.25, 0.5, 0.75):
            out.append(f"| {group} | {allowed} false candidates per patient | " + " | ".join(f"{found_when(pick(group, k), pick(group, k), allowed, False):.3f}" for k in (1, 2)) + " |")
    for allowed in (0.1, 0.225):
        out.append(f"| test_cancer | an alarm in {allowed:.1%} of the patients without cancer | " + " | ".join(f"{found_when(pick('test_cancer', k), pick('test_no_cancer', k), allowed, True):.3f}" for k in (1, 2)) + " |")
    seen = rows("outputs/paper/mass3d_fit.csv"), rows("outputs/paper/mass3d_more_fit.csv")
    out.append(f"\nOf the 40 patients read twice, found when the model had trained on them: {sum(r['found'] == '1' for r in seen[0].values())} old, {sum(r['found'] == '1' for r in seen[1].values())} new. "
               f"Found when it had not: {sum(int(saved[n]['old_found']) for n in seen[0])} old, {sum(int(saved[n]['new_found']) for n in seen[0])} new.")
    open("outputs/paper/mass3d_more_check.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))
