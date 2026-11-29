# Causal plan: does low brightness make the model leave a mass out?

Written 2026-11-29, before any out-of-fold result was opened and before any edited scan was given to a model. The question, the plan and the code were proposed and written by an AI assistant (Claude). The author decides whether to accept them.

## What was already known when this was written

On 84 earlier patients (42 validation, 42 test), darker masses were left out more often (Spearman 0.51 and 0.47, small model). Larger masses were left out more often on validation and not on test. These 84 patients are not used here. For the 197 patients used here, only volumes, slice counts and slice thickness have been seen. One code check trained a throwaway model on 40 batches per epoch and scored two of these patients. Its scores were deleted without being read.

## Claim

Holding everything else in the scan fixed, making a left-out dark mass as bright as the patient's pancreas makes the small 2D U-Net include more of it, and making an included mass dark makes the model include less of it.

This is about the model's response to an edited image. It says nothing about biology.

## Rival explanations

| Rival | What it predicts | How it is tested |
|---|---|---|
| Contrast with the pancreas matters, and not brightness itself | Shifting mass and pancreas together changes nothing. Shifting only the pancreas changes the share | Edit (both together, pancreas only) |
| The model adds any pancreas-bright blob | A blob outside the pancreas, brightened the same way, is added too | Edit (control C) |
| Shape or size | Share depends on volume and compactness at the same brightness | Observed only |
| Bulging out of the gland | Share depends on the part of the mass far from normal pancreas | Observed only |
| Position | Share depends on where the mass is | Observed only |
| Label error | The finding changes under other people's labels, or where experts disagree | Outside people only |

Shape, bulge and position cannot be edited realistically, so this study can describe them but cannot rule them out as causes.

## Models and patients

The five small models from paper/analysis_plan.md (seed 0, epoch 5). Each patient is scored only by the model that did not train on them. No new model. 197 patients. The outline is probability above 0.5.

## Edits

Edits are made on the full-resolution scan in HU, then the scan goes through the usual preparation. A constant is added to every voxel, so texture is kept. Inside the mass the constant is faded in over the first 2 mm from the edge, so that the rim does not become a hard step. The achieved mean shift is recorded.

- Mass only, in steps: -60, -40, -20, 0, +20, +40, +60, +80 HU
- Mass matched to the pancreas mean of that patient
- Mass moved to a mean of 20 HU (if it is brighter than 20)
- Pancreas only: normal pancreas shifted to the mass mean
- Both together: -40 and +40 HU
- Control A: zero change. It must reproduce the original share exactly
- Control B: an equal-sized piece of normal pancreas (pancreas must be at least 2 times the mass) moved to the mass mean. Measured: share of that piece in the outline
- Control C: the mass shape moved to soft tissue at least 5 mm away from the labelled pancreas, in the same slices, shifted to the pancreas mean. Measured: share of the moved shape in the outline

Probabilities before the 0.5 cutoff are averaged over the mass and reported with every share, because a mass at 0.45 and a mass at 0.00 look the same after the cutoff.

## Main results and decision rules

- E1 (restoration). Patients: mass mostly missed (less than 50% inside) and at least 20 HU darker than the pancreas. Value: share inside after matching minus before, average over patients.
- E2 (removal). Patients: mass at least 50% inside and mean HU above 20. Value: share inside after moving to 20 HU minus before, average.

95% intervals come from a bootstrap over patients (10,000, seed 0). Each result is also reported minus its control, for patients where the control exists.

- Drop the claim if E1 is below +0.10 with an upper limit below +0.20, or E2 is above -0.10 with a lower limit above -0.20. A cause that moves the share less than that is not worth calling one.
- Drop "brightness" and say "contrast" if shifting both together by 40 HU changes the share by less than half of what the mass-only shift of the same size changes it.
- Call it "any bright blob" if control C gains at least half as much as E1.
- Say "supported, for this model" only if E1 is at least +0.20 with a lower limit above +0.10, E2 is at most -0.20 with an upper limit below -0.10, and E1 exceeds twice control C.
- Anything else is "unresolved".
- If fewer than 20 patients qualify for E1, it is "unresolved" whatever the number says.

E1 has no regression to the mean from reruns, because the same model on the same scan gives the same answer. But patients were selected for a bad result, so E1 is compared with control C and never read alone.

## Failure types, decided before brightness is looked at

The rules use only labels, the outline and probabilities. No CT brightness. Applied to every mostly missed mass, first match wins:

1. Not found: less than 10% of the normal pancreas is inside the outline
2. Elsewhere: at least 10% of the normal pancreas is inside, but no outline voxel lies in the slices that contain the mass
3. Cut at the edge: the outline touches the mass (within 3 mm) and at least 10% of the mass is inside
4. Blocked out: the outline touches the mass and less than 10% of it is inside
5. Separate: the outline is in the same slices but more than 3 mm away
Marked unsure: a case within 2 percentage points of a cutoff

Each case also gets the mean probability inside the missed part: "faint" (0.1 to 0.5) or "confident" (below 0.1). Whether a miss is bowel, fluid or vessel cannot be judged without a radiologist and is not claimed.

## Observed-only checks

Partial Spearman of share inside against: HU, contrast, volume, compactness, share of the mass more than 5 mm from normal pancreas, and distance of the mass centre from the normal pancreas centre. All labelled exploratory. Intervals from the bootstrap above.

## Outside checks

- PANORAMA labels (GitHub DIAGNijmegen/panorama_labels, CC BY-NC 4.0) cover 194 MSD cases. Their README says the pancreas outlines are made automatically by a model from the same group, and 194 lesion outlines are too. It does not say clearly which. So they are not an independent check of our pancreas or mass outlines. What may be used is the PDAC or not-PDAC status, if case numbers can be matched. No such file is opened before the main results exist. If used, E1 and E2 are reported for PDAC and for other cases.
- A radiologist reads 20 cases without the results. Only then may a miss be called fluid, bowel, duct or bulge.
- A second person runs one command on their own machine and compares the output tables.

## Known limits, stated now

- The fade at the rim means small and thin masses get a smaller shift than the one asked for. Every result is reported with the shift reached.
- Edited scans are not real patients. An edit changes brightness but cannot make a cyst look like a solid tumour.
- One model family, trained 5 epochs. A finding holds for this model, and not for "AI".
- The labels are one set of outlines. They cannot be checked from here.
- If the result depends on one fold or one odd patient, the paper says so (a leave-one-out range is reported).
