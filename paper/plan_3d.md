# Plan: does a 3D model keep more of the mass inside the outline?

Written 2026-12-11, before any 3D model was trained. The plan and code were proposed by an AI assistant (Claude). The author decides whether to accept them.

## Question

The 2D models see one slice at a time. Two earlier observations suggest that this matters: the outline often covers one piece of a long pancreas and misses the rest (README row 4), and 32 of 197 masses were mostly left out (paper Section 5.5). A 3D model sees many slices at once. Does it keep more of the mass inside the outline?

## Patients and folds

The 197 training patients with the same five folds as the planned 2D study (names sorted, `random.Random(42).shuffle`, fold k = `names[k::5]`). Each patient is scored by the 3D model that did not train on them. The 2D results for the same patients already exist (`outputs/paper/cv_1_fold*.csv`), so every comparison is paired. The 84 validation and test patients are not used.

## Data

Every second pixel across (1.6 mm pixels at the median, as in 2D). Slices resampled to 2.5 mm apart (linear for the scan, nearest for the mask). Window −100 to 240 HU, scaled to 0 to 1. Pancreas and mass merged as one class, as in 2D.

## Model and training

MONAI `UNet`, 3D, channels 16, 32, 64, 128, 256, strides 2, two residual units per level (4,805,534 weights). Patches of 96 × 96 × 48 voxels, half centred on pancreas or mass and half anywhere, batch 4. Dice plus cross-entropy loss, Adam 0.001, seed 0, 4,000 steps. The weights after the last step are used. No step is picked with the scored patients.

## Scoring

Sliding window with the same patch size and 25% overlap. The probability map is resampled back to the original slice positions (linear), cut at 0.5, and scored on the same grid and with the same code as the 2D study: Dice, share of normal pancreas inside, share of mass inside.

## Results, decided now

- **Main:** mean paired difference in share of mass inside (3D minus 2D) over 197 patients, 95% bootstrap interval (10,000 redraws of patients, seed 0). "3D keeps more of the mass inside" only if the lower limit is above 0. "3D keeps less" only if the upper limit is below 0. Otherwise "no clear difference".
- **Second:** masses mostly missed (less than half inside) by 3D against 32 by 2D, with an exact McNemar test.
- **Third:** mean paired difference in share of normal pancreas inside, which tests the "one piece of a long pancreas" idea from README row 4.
- **Also reported:** mean Dice of both, and per fold.

## Known limits, stated now

- 3D changes more than one thing: the model, its size (4.8 million weights against 0.48 million), the patch sampling, the loss and the training length. A difference shows that this 3D package does better or worse, not which part caused it.
- One training run per fold, one seed.
- Anything not listed here is labelled exploratory.
