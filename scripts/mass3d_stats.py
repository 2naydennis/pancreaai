# mass3d_stats.py: applies the rules of paper/plan_mass.md to the 3D mass model.
# Run: python scripts/mass3d_stats.py test    (made-up cases where the right answer is known)
#      python scripts/mass3d_stats.py check   (the safety check on the validation patients)
#      python scripts/mass3d_stats.py run     (needs data/mass_probs from train_mass3d.py and data/outlines from save_outlines.py)
# Saves: outputs/paper/mass3d_patients.csv, mass3d_candidates.csv and mass3d_tables.md

import sys
import csv
import glob
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from scipy.stats import fisher_exact, binomtest, spearmanr

folder, CUT, SMALLEST, HIT, NEAR = "data/Task07_Pancreas", 0.5, 0.1, 0.1, 10    # cm3, overlap, mm

# Every connected piece above the cut: volume, score, overlap with the mass, distance of its centre from the outline.
def candidates(prob, mass, outline, spacing):
    cm3 = np.prod(spacing) / 1000
    pieces, count = ndimage.label(prob > CUT, np.ones((3, 3, 3)))
    far = ndimage.distance_transform_edt(~outline, sampling=spacing) if outline is not None and outline.any() else np.full(mass.shape, np.inf)
    out = []
    for i, box in enumerate(ndimage.find_objects(pieces), 1):
        piece = pieces[box] == i
        if piece.sum() * cm3 < SMALLEST:
            continue
        both = (piece & mass[box]).sum()
        centre = tuple(int(round(b.start + c)) for b, c in zip(box, ndimage.center_of_mass(piece)))
        out.append({"cm3": piece.sum() * cm3, "score": float(prob[box][piece].mean()), "overlap": both / (piece.sum() + mass.sum() - both), "mm_from_outline": float(far[centre])})
    return out

def one_patient(name, tail=""):
    label = sitk.ReadImage(f"{folder}/labelsTr/{name}.nii.gz")
    sx, sy, sz = label.GetSpacing()
    mass = sitk.GetArrayFromImage(label)[:, ::2, ::2] == 2
    prob = np.load(f"data/mass_probs/{name}{tail}.npz")["prob"].astype(np.float32) / 255
    outline = None if tail else np.load(f"data/outlines/{name}.npz")["outline"]
    drawn = prob > CUT
    dice = 2 * (drawn & mass).sum() / (drawn.sum() + mass.sum())
    return name, float(dice), float(mass.sum() * sx * sy * 4 * sz / 1000), candidates(prob, mass, outline, (sz, sy * 2, sx * 2))

# What the plan needs to know about one patient.
def summary(found_list):
    hits = [c for c in found_list if c["overlap"] >= HIT]
    near = [c for c in found_list if c["mm_from_outline"] <= NEAR]
    best = lambda cs: max(cs, key=lambda c: c["score"])["overlap"] >= HIT if cs else False
    return {"found": bool(hits), "found_near": any(c in near for c in hits), "best": best(found_list), "best_near": best(near),
            "false": len(found_list) - len(hits), "false_near": sum(c["overlap"] < HIT for c in near), "hit_cm3": sum(c["cm3"] for c in hits)}

def holm(raw):
    out, worst = [0.0] * len(raw), 0
    for rank, k in enumerate(np.argsort(raw)):
        worst = max(worst, min(1, (len(raw) - rank) * raw[k]))
        out[k] = worst
    return out

def ci(v, middle=np.mean):
    v = np.asarray(v, float)
    draws = middle(v[np.random.default_rng(0).integers(0, len(v), (10000, len(v)))], axis=1)
    return f"{middle(v):.3f} [{np.percentile(draws, 2.5):.3f}, {np.percentile(draws, 97.5):.3f}]"

# Share of masses found when at most this many false candidates per patient are allowed, by raising the score cutoff.
def found_at(lists, allowed):
    best = 0.0
    for cutoff in sorted({c["score"] for cs in lists for c in cs}):
        kept = [[c for c in cs if c["score"] >= cutoff] for cs in lists]
        if sum(c["overlap"] < HIT for cs in kept for c in cs) / len(lists) <= allowed:
            best = max(best, np.mean([any(c["overlap"] >= HIT for c in cs) for cs in kept]))
    return best

def analyse(lists, dice, true_cm3, label_cm3, outline_share):
    s = [summary(cs) for cs in lists]
    get = lambda key: np.array([x[key] for x in s])
    found, missed_by_outline, small = get("found"), outline_share < 0.5, label_cm3 < 4.189
    table = lambda g: [[(found & g).sum(), (~found & g).sum()], [(found & ~g).sum(), (~found & ~g).sum()]]
    t1, t2 = table(missed_by_outline), table(small)
    gain, loss = int((get("best_near") & ~get("best")).sum()), int((get("best") & ~get("best_near")).sum())
    raw = [fisher_exact(t1)[1], fisher_exact(t2)[1], binomtest(gain, gain + loss).pvalue if gain + loss else 1.0]
    p = holm(raw)
    part = lambda row: f"{row[0]} of {sum(row)} ({row[0] / max(1, sum(row)):.0%})"
    out = [f"The 3D mass model on {len(s)} patients, each scored by a model that did not train on them. Rules: `paper/plan_mass.md`.\n",
           "| Planned test | Result | p | Holm p |", "|---|---|---|---|",
           f"| 1. Found: masses the outline mostly misses against the rest | {part(t1[0])} against {part(t1[1])} | {raw[0]:.2g} | {p[0]:.2g} |",
           f"| 2. Found: small masses against the rest | {part(t2[0])} against {part(t2[1])} | {raw[1]:.2g} | {p[1]:.2g} |",
           f"| 3. Best candidate hits: near the outline against whole scan | {get('best_near').sum()} against {get('best').sum()} of {len(s)} (gained {gain}, lost {loss}) | {raw[2]:.2g} | {p[2]:.2g} |",
           "\n| Estimate [95% CI] | Whole scan | Within 10 mm of the outline |", "|---|---|---|",
           f"| Share of masses found | {ci(found)} | {ci(get('found_near'))} |",
           f"| Best candidate hits | {ci(get('best'))} | {ci(get('best_near'))} |",
           f"| False candidates per patient | {ci(get('false'))} | {ci(get('false_near'))} |"]
    near = [[c for c in cs if c["mm_from_outline"] <= NEAR] for cs in lists]
    for allowed in (0.5, 1, 2):
        out.append(f"| Found at up to {allowed} false per patient | {found_at(lists, allowed):.3f} | {found_at(near, allowed):.3f} |")
    ratio = get("hit_cm3")[found] / true_cm3[found]
    out += ["\n| Stage 5: outline and volume | Result |", "|---|---|",
            f"| Mass Dice, all patients | {ci(dice)} |", f"| Mass Dice, found masses ({found.sum()}) | {ci(dice[found])} |",
            f"| Volume, found masses: Spearman with the true volume | {spearmanr(get('hit_cm3')[found], true_cm3[found])[0]:.2f} |",
            f"| Volume, found masses: drawn / true, median | {ci(ratio, np.median)} |",
            f"| Volume, found masses: within 30% of the true volume | {ci(abs(ratio - 1) <= 0.3)} |"]
    return s, p, out

def test():
    mass = np.zeros((20, 60, 60), bool)
    mass[8:12, 20:30, 20:30] = True
    prob, outline = np.zeros(mass.shape), np.zeros(mass.shape, bool)
    prob[8:12, 20:30, 20:30], prob[2:6, 45:55, 45:55], prob[15, 5, 5] = .8, .9, 1    # A hit, a false one, and a speck.
    outline[8:12, 20:30, 28:36] = True
    cs = candidates(prob, mass, outline, (2.5, 1.6, 1.6))
    s = summary(cs)
    assert len(cs) == 2 and s["found"] and s["found_near"] and s["false"] == 1 and s["false_near"] == 0
    assert not s["best"] and s["best_near"]                                          # The false one has the better score.
    assert abs(s["hit_cm3"] - 400 * 2.5 * 1.6 * 1.6 / 1000) < 1e-6
    assert found_at([cs], 0) == 0 and found_at([cs], 1) == 1
    assert summary([])["found"] is False
    assert np.allclose(holm([.01, .04, .03]), [.03, .06, .06])
    # 30 masses missed by the outline and never found, 70 others always found: test 1 must be clear.
    miss = np.arange(100) < 30
    p = analyse([[] if m else cs for m in miss], np.ones(100), np.ones(100), np.where(np.arange(100) % 2, 1.0, 9.0), np.where(miss, .1, .9))[1]
    assert p[0] < 1e-6 and p[1] > .5
    print("all checks passed")

if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
        sys.exit()
    check = sys.argv[1] == "check"
    if check:
        names, tail = [n.replace(".nii.gz", "") for n in json.load(open("splits.json"))["val"]], "_check"
    else:
        old = {r["patient"]: r for f in glob.glob("outputs/paper/cv_1_fold*.csv") for r in csv.DictReader(open(f))}
        names, tail = sorted(old), ""
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(one_patient, names, [tail] * len(names)))
    if check:
        hit = sum(any(c["overlap"] >= HIT for c in r[3]) for r in results)
        print(f"safety check: a candidate hits the mass in {hit} of {len(results)} validation patients. {'Continue' if hit >= 10 else 'STOP'}")
        sys.exit()
    assert len(results) == 197
    dice, true_cm3 = np.array([r[1] for r in results]), np.array([r[2] for r in results])
    s, _, lines = analyse([r[3] for r in results], dice, true_cm3, np.array([float(old[n]["mass_cm3"]) for n in names]), np.array([float(old[n]["mass_found"]) for n in names]))
    with open("outputs/paper/mass3d_patients.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient", "fold", "dice", "true_cm3"] + list(s[0]))
        w.writerows([n, old[n]["fold"], round(d, 4), round(t, 3)] + [round(v, 3) if isinstance(v, float) else int(v) for v in x.values()] for n, d, t, x in zip(names, dice, true_cm3, s))
    with open("outputs/paper/mass3d_candidates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient", "cm3", "score", "overlap", "mm_from_outline"])
        w.writerows([r[0]] + [round(float(v), 4) for v in c.values()] for r in results for c in r[3])
    open("outputs/paper/mass3d_tables.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
