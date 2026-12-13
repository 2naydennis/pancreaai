# Plan: the same 3D model, trained five times longer

Written 2026-12-12, after the 4,000-step 3D result (README row 10) and before any longer training. The plan and code were proposed by an AI assistant (Claude). The author decides whether to accept them.

## Why

With 4,000 steps the 3D model kept less of the mass inside than the 2D model (0.559 against 0.793). An exploratory check found that it drew only about 0.6 of the true size even on patients it had trained on, and its loss was still falling. So that run tested a short training, not 3D itself. This plan changes one thing: the number of steps.

## What changes and what stays

- **Changes:** 20,000 steps instead of 4,000. Training runs on a Kaggle GPU instead of the Mac, so the arithmetic is done by different hardware.
- **Stays:** everything else in `paper/plan_3d.md`: the 197 training patients, the same five folds, the data, the model, patches of 96 × 96 × 48, batch 4, half the patches on pancreas, Dice plus cross-entropy, Adam 0.001, seed 0, the weights after the last step, the scoring and the 2D results compared against.
- 20,000 steps of 4 patches is 80,000 patches. The 2D model saw about 61,000 slices (5 epochs of 12,285).

## Results, decided now

- **Main, the same rule as before:** mean paired difference in share of mass inside (long 3D minus 2D) over 197 patients, 95% bootstrap interval. "3D keeps more of the mass inside" only if the lower limit is above 0. "3D keeps less" only if the upper limit is below 0. Otherwise "no clear difference".
- **Second and third, as before:** masses mostly missed with an exact McNemar test, and the paired difference in share of normal pancreas inside.
- **Also reported, with no rule:** long 3D against short 3D, the same measures.

## Known limits, stated now

- Everything in `paper/plan_3d.md` still applies: 3D changes more than one thing compared with 2D, one run per fold, one seed.
- The number 20,000 is a guess at "long enough", made before seeing any longer run. It is not tuned. If the model still draws much less than the true size, the paper says that 20,000 steps were not enough, and no third length is tried without a new plan.
- Anything not listed here is labelled exploratory.
