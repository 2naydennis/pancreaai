# Analysis plan for the confirmatory study

Written 2026-11-29, before any model in this study was trained or scored. It has not been registered anywhere public.

## Why

Earlier work on 84 patients (42 validation, 42 test) suggested that dark masses are left outside the pancreas outline, and that large ones may be. The size link did not repeat on the test group. Those 84 patients produced the questions, so they cannot also settle them. The test group is used up.

## Data

The 197 training patients. Nobody has looked at how well any model covers their masses. Only their volumes have been seen. Five-fold cross-validation, split by patient, so every patient is scored by a model that never saw them. The 84 earlier patients are not used.

## Model

The small 2D U-Net with the same settings as before: 5 epochs, Adam 0.001, batch 16, seed 0. The weights after epoch 5 are used. No epoch is picked with the scored patients. Secondary: the 3-slice U-Net with the same folds, if time allows.

## Measures per patient

Dice, share of normal pancreas inside the outline, share of mass inside the outline, mass volume, mean mass HU, mean normal pancreas HU, contrast (mass HU minus pancreas HU), slice thickness.
A mass is "mostly missed" when less than 50% of it is inside.

## Planned tests (small model, two-sided, Holm correction over the three, alpha 0.05)

- H1: share of mass inside goes up with mass HU (Spearman).
- H2: share of mass inside goes down with mass volume (Spearman).
- H3: masses above 20 cm3 are mostly missed more often than masses below 4.189 cm3 (Fisher).

## Planned estimates (95% CI, no test)

- Miss rate per size group, with Wilson intervals.
- Logistic model of mostly missed on log volume and HU together (both standardised), with bootstrap intervals over patients. Second version with contrast in place of HU.
- Does a real second stage lose these masses? Box around the largest connected piece of the outline, grown by 0, 10, 20 and 30 mm. Report the share of patients whose mass is at least 95% inside, and less than 50% inside, over all patients and over the mostly missed ones. Same for the outline itself grown by 0, 5, 10 and 20 mm. Report the box volume as the cost.
  As a check, repeat with all pieces of the outline and not only the largest.

## Rules

Any analysis not listed here is labelled exploratory. Results that go against the earlier paper are reported the same way as results that support it.
