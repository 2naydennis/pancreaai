# Plan: the mass model again, with augmentation

Written 2026-12-25, before any augmented model was trained. The plan and code were proposed by an AI assistant (Claude). Training starts only after this file is public on GitHub.

## Why

The mass model of `paper/plan_mass.md` found 102 of 197 masses. An exploratory check then read 40 patients twice. The models that had trained on them found 39 of the 40 masses, and the models that had not found 20. The model seems to memorise its training patients.

Augmentation changes each training block a little at random, so the model never sees exactly the same block twice. **Question: does augmentation help the model find more masses in hidden patients?**

## The one change

Everything stays as in `paper/plan_mass.md`: patients, folds, network, starting weights, 6,000 steps, learning rate, loss, seed 0, last weights, the same laptop, the same order of blocks. Only this is added, for training blocks only:

- **Shape, for half of the blocks:** turned by up to 15 degrees within the slice, and made up to 15% larger or smaller within the slice. The mask gets the same change. The block is cut from a wider piece of the scan, so no empty corners appear unless the scan ends there.
- **Brightness, for half of the blocks (drawn separately):** contrast changed by up to 15%, brightness shifted by up to 20 HU, and noise added with a standard deviation of up to 10 HU.

There is no mirroring, because the body is not the same on the left and the right. These sizes were chosen by judgement and are not tuned.

## Results, decided now

Candidates, hits and "found" are defined exactly as in `paper/plan_mass.md`. Every comparison is between the old and the new model on the same 197 hidden patients.

Two tests with Holm correction, two-sided, 0.05:

- **Test 1 (main):** masses found, new against old. Exact McNemar.
- **Test 2:** in the new model, masses found among the 32 that the 2D outline mostly misses, against the other 165. Fisher. This repeats the main test of the first plan.

Wording of the main result:

- Holm p below 0.05 and more masses found: "finds more masses".
- Holm p below 0.05 and fewer masses found: "finds fewer masses".
- Anything else: "no clear difference".
- If it finds more, but the 95% interval of the change in false candidates per patient lies wholly above 0, the sentence must add "at the cost of more false candidates".

Estimates with 95% bootstrap intervals (10,000 redraws of patients, seed 0) and no test:

- Paired change in share found, in false candidates per patient, and in mass Dice.
- Share found at up to 0.5, 1 and 2 false candidates per patient, old and new.
- Masses found among the 32 that the outline mostly misses, old and new.
- **Memorising:** the 40 patients of `outputs/paper/mass3d_fit.csv`, read again by the new models that trained on them. The gap in mass Dice between seen and hidden, old and new.

## What each outcome would mean

- **More found, smaller gap:** memorising was part of the problem.
- **No clear difference, smaller gap, lower Dice on seen patients:** the new model probably needs longer training. That would need a new plan.
- **No clear difference, same gap:** these augmentations are too weak or are not the answer.

No second set of augmentation sizes and no other number of steps will be tried under this plan.

## Known limits, stated now

- The idea came from looking at these same 197 patients. Each one is still scored by a model that did not train on them, but a gain here would need new patients to confirm it.
- Only patients whose result changes count in the main test. If 50 patients change, at least 34 of them must change for the better to be sure of passing (p = 0.015 before the Holm correction). A small gain can be missed.
- One seed. Two runs of the same code would also differ a little, and that difference is not measured.
- Every patient has a mass, and the label is "cyst or tumour". The limits of `paper/plan_mass.md` still hold.
- The 42 test patients and the 42 validation patients are not used.
- Anything not listed here is labelled exploratory.
