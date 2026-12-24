# Plan: finding and measuring the mass (Stages 4 and 5)

Written 2026-12-24, before any 3D mass model was trained. The plan and code were proposed by an AI assistant (Claude), which also runs them overnight on the author's computer with the author's permission. This plan is committed on that computer before training. It becomes public only when the author pushes it, so its commit time is the only proof of the order.

## Questions

The paper shows that a pancreas outline can leave out the mass, and that a wide search region around the outline usually still holds it. It does not show that a detector would find the mass there. One new model answers three questions:

1. Are the masses that the pancreas outline mostly misses also harder to find for a model trained only on masses?
2. Are small masses harder to find?
3. Does searching only near the pancreas outline help?

## Patients and folds

The 197 training patients with the same five folds as before (names sorted, `random.Random(42).shuffle`, fold k = `names[k::5]`). Each patient is scored by a model that did not train on them. The 42 test patients are not used. The 42 validation patients are used once, for the safety check below.

## Model and training

- The same MONAI 3D `UNet` as in `paper/plan_3d.md` (4,805,534 weights), the same volumes, and patches of 96 × 96 × 48.
- The target is the mass alone.
- Fold k starts from the weights of the short 3D pancreas model of fold k (`models/cv3d_foldK.pt`). That model did not see the hidden patients of fold k.
- 6,000 steps of 4 patches: two centred on the mass, one on the pancreas or the mass, one anywhere. Dice plus cross-entropy, Adam, seed 0. The learning rate falls from 0.001 to 0 as (1 − step / 6,000)^0.9. The weights after the last step are used.
- 6,000 is what one night on the laptop allows. It is not tuned.

**Safety check:** the weights of fold 0 after 1,000 steps are scored on the validation patients. If no candidate hits the mass in at least 10 of 42 patients, training stops and a new plan is written. Otherwise nothing changes, whatever the number is.

## From probabilities to candidates

The probability map is put back on the original slices (every second pixel across) and cut at 0.5. Each connected piece (26 neighbours) of at least 0.1 cm³ is a candidate. Its score is its mean probability. A candidate **hits** if its overlap with the mass (intersection over union) is at least 0.1. A mass is **found** if any candidate hits it.

## Results, decided now

Three tests with Holm correction, two-sided, 0.05:

- **Test 1 (main):** found or not, in the 32 masses mostly missed by the 2D pancreas outline (`outputs/paper/cv_1_fold*.csv`) against the other 165. Fisher.
- **Test 2:** found or not, in masses under 4.189 cm³ (82) against the rest (115). Fisher.
- **Test 3:** whether the best-scoring candidate hits, in the whole scan against only candidates whose centre lies within 10 mm of the 2D pancreas outline of the same patient. McNemar.

Reported as estimates with 95% bootstrap intervals (10,000 redraws of patients, seed 0) and no test:

- Share of masses found, and false candidates per patient, in the whole scan and near the outline. Share found at 0.5, 1 and 2 false candidates per patient, by raising the score cutoff.
- **Stage 5:** Dice of the whole mass outline against the expert mass (0 if nothing is drawn). For found masses, the volume of the hitting candidates against the true volume: Spearman, median ratio, and the share of patients within 30% of the true volume.

## Known limits, stated now

- Every patient has a mass. The model is never tested on a healthy pancreas, so it cannot say how often it would raise a false alarm in a healthy person, and a patient-level "cancer or not" result is impossible here.
- The label is "mass (cyst or tumour)". This is not cancer detection.
- Test 1 has 32 patients in its smaller group, so only a large difference can be seen.
- The 197 patients were already used to study the outline, so test 1 uses a group defined by earlier results on the same scans.
- One run per fold, one seed, a short training.
- Anything not listed here is labelled exploratory.
