# The pancreas outline that leaves out the mass: a hidden failure of 2D pancreas segmentation in patients with pancreatic masses

**Author:** [your name], independent student project, 11th grade
**Code, data splits and every result:** https://github.com/2naydennis/pancreaai
**Status:** educational research project. Not a medical device and not for diagnosis.

**Correction, 2026-11-29.** The first public version of this paper (2026-11-28) said that small masses were almost always inside the outline, that size predicted the miss in general, that every model missed the same five large masses, and that a mass outside the outline is lost to a second stage. The first three were wrong or overstated, and the last was not supported by its source. This version corrects them and adds two planned studies on 197 other patients (Sections 5.5 and 5.6).

**Update, 2026-12-24.** This version adds a planned comparison with a 3D model (Sections 4.6 and 5.8). No earlier number changed.

**Update, 2026-12-25.** This version adds a planned study of a 3D model trained to find the mass itself (Sections 4.7 and 5.9). No earlier number changed.

**Update, 2026-12-27.** This version adds a planned test of augmentation for the mass model (Sections 4.8 and 5.10). No earlier number changed.

**Update, 2026-12-28.** This version adds a planned test of the mass model with more patients from a second public dataset (Sections 4.9 and 5.11). No earlier number changed.

## Abstract

Pancreas segmentation is usually judged with one overlap score (Dice), which hides *which* tissue is missing. Using the public Medical Segmentation Decathlon pancreas dataset (281 patients with a pancreatic mass, split by patient into 197 training, 42 validation and 42 test patients), I trained four small 2D U-Net variants on a laptop and measured separately how much of the normal pancreas and how much of the mass each outline covered. In 19 of 84 evaluated patients (23%), the baseline outline contained less than half of the mass. Darker masses were missed more often on validation and on test (Spearman ρ = 0.51 and 0.47). The link with size appeared on validation (ρ = −0.59) and not on test (−0.15, p = 0.36). Those 84 patients produced the questions, so I wrote a plan and tested the answers on the 197 training patients with five-fold cross-validation, each patient scored by a model that had not seen them. There, 32 of 197 masses (16%) were mostly missed. All three planned tests were significant: share inside against brightness (ρ = 0.23), against volume (ρ = −0.30), and large against small masses (9 of 20 against 13 of 82 mostly missed). Brightness and volume could not be separated in a joint model. A second plan asked whether low brightness *causes* the miss, by changing only the brightness of the mass in the scan. The verdict under rules written beforehand is **unresolved**. Only 14 patients qualified for the main test and 20 were required. Matching the mass to the pancreas raised the share inside by 19 percentage points (95% CI 9 to 30), and darkening found masses lowered it by 12 (9 to 15). Both changes were smaller than the plan required. Only 14 of the 32 missed masses were at least 20 HU darker than the pancreas, and 16 of the 32 were neither that much darker nor below 40 HU, so darkness cannot be the whole explanation for this model. Two further plans asked whether a 3D model keeps more of the mass inside on the same 197 patients. A first 3D run of 4,000 steps was undertrained and kept less (0.559 against 0.793). A second run of 20,000 steps reached a higher Dice than 2D (0.764 against 0.666) and found more of the normal pancreas, but the share of the mass inside showed **no clear difference** (0.803 against 0.793, difference +0.010, 95% CI −0.020 to +0.040), and 34 masses were mostly missed against 32. A clear gain in Dice came without a clear gain on the mass. A fifth plan asked whether a 3D model trained only on the mass can find it. It found 102 of 197 masses (52%), with 1.75 false candidates per patient. It found 6 of the 32 masses that the 2D outline mostly misses, against 96 of the other 165 (19% against 58%, Holm p = 0.0001), so in this project the masses that the outline leaves out are also the ones that a dedicated model tends to miss. Small masses were not found less often than the rest (50% against 53%). The outlines were poor (mean mass Dice 0.232), and the model did far better on patients it had trained on, so it is a weak detector and not a clinical one. A sixth plan trained the same model again with augmentation (random turns, sizes, brightness and noise). There was **no clear difference**: 99 masses found against 102 (p = 0.70), and the gap between seen and hidden patients stayed about the same. A seventh plan added 279 patients with pancreatic cancer from a second public dataset to the training. On the 197 patients there was again **no clear difference** (107 masses found against 102, p = 0.53). On 99 new cancer patients from the second dataset, the new model found 68 against 36 (Holm p = 1.3 × 10⁻⁷), **at the cost of more false candidates**, and it raised a false alarm in 46% of 80 people without pancreatic cancer, against 23% before. More patients helped on patients like the added ones, and that gain did not carry over to the original dataset.

## 1. Introduction

Pancreatic cancer is often found late. On CT, the imaging test most used to look for it, small tumours are easy to miss: a large Taiwanese study of a deep learning detector reported a sensitivity of 75% for cancers smaller than 2 cm [4]. Many automatic systems therefore start by finding the pancreas and then look for a tumour inside it, a "coarse-to-fine" design [5].

Pancreas segmentation is usually reported as one average Dice score per model [2, 3], which says how well the outline matches overall but not *which part* of the organ is missing. Whether a mass left out of the outline is lost to the next step depends on how the region is built. Zhu et al. [5], for example, take "the smallest box covering all pancreas and tumor voxels", padded by 32 voxels, so a mass can lie outside the outline and still lie inside the box. Section 5.5 measures how often that happens here.

This project asks a narrow question that a single Dice score hides:

> In patients with a pancreatic mass, does a pancreas segmentation model include the mass inside its outline, and does that depend on the size and brightness of the mass?

The contributions are:

1. An error analysis of four 2D U-Net variants on the public Medical Segmentation Decathlon (MSD) pancreas dataset, measuring separately how much of the normal pancreas and how much of the mass each outline covers.
2. A planned test of the resulting questions on 197 other patients.
3. A planned causal test: the brightness of the mass is changed in the scan, and the same model is asked again. Its result is unresolved and is reported that way.
4. A planned comparison with a 3D model on the same 197 patients: Dice rose, and the share of the mass inside did not clearly change.
5. A planned test of a 3D model trained to find the mass: it finds about half of the masses, and few of those that the pancreas outline mostly misses.
6. A planned test of augmentation for that mass model, which made no clear difference.
7. A planned test of the same mass model with 279 more training patients from a second dataset: it found many more cancers in new patients from that dataset, and no clear difference in the original patients.
8. A one-change fix, "mass-aware" training, which did not work.

## 2. Related work

**Datasets and benchmarks.** The MSD pancreas task contains portal-venous CT scans of patients undergoing resection of a pancreatic mass, labelled as pancreatic parenchyma and pancreatic mass (cyst or tumour) [1, 2]. In the MSD challenge, nnU-Net, a self-configuring U-Net pipeline [3], reached a mean test Dice of 0.795 for the pancreas and 0.523 for the mass [6]. Those scores use 3D networks, full resolution and long training. The models in this paper are much smaller, so their absolute scores are not comparable. The comparison of interest here is between models trained in the same way.

**Small tumours.** Detection of small tumours is the clinical gap that motivates this work. Chen et al. reported 90% sensitivity overall but 75% for cancers under 2 cm [4]. Zhu et al. screened for pancreatic ductal adenocarcinoma with multi-scale coarse-to-fine volumetric segmentation, whose first stage outlines pancreas and tumour together, and reported 94.1% sensitivity at 98.5% specificity [5].

**Architecture.** All models here, 2D and 3D, are U-Nets [7], an encoder-decoder network with skip connections. Overlap is measured with the Dice coefficient [8].

## 3. Data

The MSD Task07 pancreas training set provides 281 labelled CT scans [1, 2]. Every patient has a mass, so there are no healthy controls. The 281 patients were split once, at patient level, with a fixed random seed (42): 197 for training, 42 for validation and 42 for testing. No patient appears in more than one group. The test group was locked: it was not used for any training, model choice or tuning, and was scored once, after all four models were final. The studies in Sections 5.5, 5.6 and 5.8 to 5.10 use only the 197 training patients, with new models. Section 5.11 adds patients from a second dataset, described in Section 4.9.

| Group | Patients | Mass volume, median (range) | Masses smaller than a 2 cm ball (<4.2 cm³) | Masses larger than 20 cm³ |
|---|---|---|---|---|
| Train | 197 | 5.4 cm³ (0.8 to 732.4) | 82 | 20 |
| Validation | 42 | 7.1 cm³ (0.4 to 91.5) | 12 | 4 |
| Test | 42 | 5.8 cm³ (0.6 to 140.6) | 16 | 2 |

Slice thickness ranged from 0.7 to 7.5 mm. Each slice was windowed to −100 to 240 Hounsfield units, scaled to 0 to 1, and downsampled from 512×512 to 256×256 pixels by keeping every second pixel. For training, every slice containing pancreas was kept together with an equal number of randomly chosen slices without pancreas (12,285 training and 2,557 validation slices).

## 4. Methods

### 4.1 The four 2D models

All four models are 2D U-Nets [7] with four resolution levels, written by hand in PyTorch. They differ in one thing at a time:

| Model | Input | Output | Weights |
|---|---|---|---|
| 2D U-Net (small) | 1 slice | pancreas + mass as one class | 483,153 |
| 2D U-Net (big) | 1 slice | pancreas + mass as one class | 1,927,841 |
| 3-slice U-Net | slice with its neighbour above and below | pancreas + mass as one class | 483,441 |
| 3-slice U-Net, mass-aware | slice with its neighbour above and below | background, pancreas, mass (3 classes) | 483,475 |

The one-class models were trained with binary cross-entropy plus soft Dice loss. The mass-aware model was trained with cross-entropy plus the mean soft Dice of the pancreas and mass classes. Its outline is every pixel it labels pancreas *or* mass, so it is scored on exactly the same target as the other models.

The mass-aware model was trained twice. In the first version (v1) the mass class collapsed during training (Section 5.4). The second version (v2), the one reported in the main tables, changes one thing: in the cross-entropy, a mass pixel counts 6 times as much as a background or pancreas pixel, because the training slices contain 6.1 times more pancreas pixels than mass pixels. This weight came from the training data, not from tuning.

All models used the same settings: Adam optimizer, learning rate 0.001, batch size 16, 5 epochs, the same random seed (0), on an Apple M3 laptop GPU. After each epoch the model was scored on the validation slices, and the epoch with the best validation Dice was kept.

### 4.2 Evaluation

Every model was run on every slice of each patient's scan, and the slice outputs were stacked back into a 3D outline. For each patient we measured:

- **Dice** of the outline against the doctor's pancreas-plus-mass mask.
- **Pancreas found:** the share of the doctor's normal-pancreas voxels inside the outline.
- **Mass found:** the share of the doctor's mass voxels inside the outline.
- **Mass Dice** (mass-aware model only): Dice of the model's mass class against the doctor's mass.

Mass size was the mass volume from the labels. Mass brightness was the mean Hounsfield value of the mass voxels at full resolution. We report means with 95% bootstrap confidence intervals (10,000 resamples of patients), Spearman rank correlations, and two-sided Wilcoxon signed-rank tests for paired comparisons on the same patients.

### 4.3 How the question came up

The question was not chosen in advance. Earlier experiments (logged in the repository README) found that making the model bigger and changing its decision threshold did not help, and that mostly the same patients failed: six of the seven validation patients below 0.5 Dice were shared by the small and big models, and five of those six also failed with the 3-slice model. Pictures of those patients showed the outline covering one part of the pancreas and skipping the rest, which led to measuring *which* tissue was missing.

### 4.4 Planned study on the 197 training patients

The 84 evaluated patients cannot both suggest a question and settle it. `paper/analysis_plan.md` was written before the new models were trained. It names three tests with Holm correction: share of mass inside against mass brightness (Spearman), against mass volume (Spearman), and large (>20 cm³) against small (<4.189 cm³) masses (Fisher). The small U-Net was trained five times with the settings above, each time without one fifth of the patients, and the hidden fifth was scored with the weights after epoch 5. No epoch was chosen with the scored patients. As planned estimates without a test, a logistic model related "mostly missed" (less than half inside) to volume and brightness together, and the outline was turned into search regions: a box around it, or the outline itself, grown by fixed margins.

One thing changed from the plan: the optional 3-slice run was cancelled to save computing time, before any result was seen.

### 4.5 Planned causal test

`paper/causal_plan.md` fixes the claim, the rival explanations, the edits and the decision rules. A constant was added to every mass voxel, faded in over 2 mm from the rim, so texture is kept. Each patient was scored by the model that had not trained on them.

- **E1 (restoration):** masses mostly missed and at least 20 HU darker than the pancreas, moved to the patient's pancreas mean.
- **E2 (removal):** masses at least half inside with a mean above 20 HU, moved to 20 HU.
- **Controls:** zero change (A), an equal-sized piece of normal pancreas moved to the mass mean (B), and the mass shape moved to soft tissue outside the pancreas and shifted to the pancreas mean (C).
- **Rules:** "supported" required E1 of at least +0.20 with a lower limit above +0.10, E2 of at most −0.20 with an upper limit below −0.10, and E1 more than twice control C. Fewer than 20 qualifying patients for E1 meant "unresolved" whatever the numbers said.

Every mostly missed mass was also sorted into a failure type by rules that use the labels, the outline and the probabilities, and never the brightness.

The two plans and the training, editing and planned-statistics code were committed at 14:43 on 2026-11-29, while the first of the five models was training. The sorting and decision code was committed at 14:48. The first result file was written at 14:50. Commit times come from the author's computer.

### 4.6 Planned 3D comparison

The 2D models see one slice at a time. `paper/plan_3d.md` asks whether a model that sees many slices at once keeps more of the mass inside. It uses the same 197 patients and the same five folds as Section 4.4, so every patient has a 2D and a 3D score, both from models that had not seen them.

- **Data:** the same pixels across as in 2D, slices resampled to 2.5 mm apart, the same brightness window, pancreas and mass as one class.
- **Model:** the 3D `UNet` from MONAI with 4,805,534 weights, trained on blocks of 96 × 96 × 48 voxels, four per step, half of them centred on the pancreas or the mass. Dice plus cross-entropy loss, Adam, learning rate 0.001, seed 0. The weights after the last step are used.
- **Scoring:** the output is put back on the original slices and cut at 0.5, then scored with the same formulas as in 2D. The formulas are in a new script. The plan had said "the same code".
- **Main result:** the mean paired difference in share of mass inside, with a 95% bootstrap interval. "3D keeps more" needs a lower limit above 0, "3D keeps less" needs an upper limit below 0, and anything else is "no clear difference".
- **Second and third results:** masses mostly missed (exact McNemar test) and the paired difference in share of normal pancreas inside. Mean Dice is also reported.

The first run had 4,000 steps. After its result was known, a second plan (`paper/plan_3d_long.md`) changed one setting, the number of steps, to 20,000, and kept the rule. The second plan also ruled out trying a third length without a new plan. The longer run used a Kaggle GPU instead of the laptop.

Both plans were pushed to GitHub before the training they describe, but the repository may not have been visible to others at that time (Section 7). The script that applies the rule was pushed after three of the five short folds had finished, before their scores were opened. A first attempt at the long run stopped partway. It was restarted from the beginning, and none of its scores were used. After the long result, only the column labels of one table were changed in that script.

### 4.7 Planned study: finding the mass itself

Section 5.5 shows that a wide region around the outline usually still holds the mass. It does not show that a model would find the mass there. `paper/plan_mass.md` tests that with a 3D model whose only target is the mass.

- **Model and data:** the same 3D `UNet`, volumes, blocks and folds as in Section 4.6. Each fold starts from the short 3D pancreas model of the same fold, which had not seen the hidden patients either. Training took 6,000 steps, with half of the blocks centred on the mass and a learning rate that falls from 0.001 to 0. The number of steps was what one night on the laptop allows.
- **Candidates:** the probability is cut at 0.5, and every connected piece of at least 0.1 cm³ is a candidate. Its score is its mean probability. A mass is **found** if a candidate overlaps it with an intersection over union of at least 0.1. That is a low bar.
- **Three tests with Holm correction:** (1, main) found or not in the 32 masses that the 2D outline mostly misses, against the other 165; (2) found or not in masses under 4.189 cm³, against the rest; (3) whether the best-scoring candidate hits, in the whole scan against only the candidates whose centre is within 10 mm of the 2D outline.
- **Estimates without a test:** share found, false candidates per patient, mass Dice, and drawn against true volume.
- **Safety check:** after 1,000 steps of the first fold, the model had to hit the mass in at least 10 of the 42 validation patients, or training would stop. It hit 20.

The plan, the training code and the scoring code were committed on the author's computer on 2026-12-24 at 21:24 and 21:25, before the training they describe. They were not public at that moment, so those commit times are the only proof of the order. While the demo app was being tested, the candidates of three hidden patients of the first fold were seen before the other folds had finished. Nothing was changed after that.

### 4.8 Planned study: the mass model with augmentation

The mass model did far better on patients it had trained on (Section 5.9). Augmentation changes each training block a little at random, so the model never sees exactly the same block twice. `paper/plan_mass_aug.md` tests whether that helps it find more masses in hidden patients.

- **The one change:** half of the training blocks were turned by up to 15 degrees and resized by up to 15% within the slice. Half, drawn separately, had their contrast changed by up to 15%, their brightness shifted by up to 20 HU, and noise added with a standard deviation of up to 10 HU. Patients, folds, starting weights, steps, seed and the order of blocks stayed the same. The sizes were chosen by judgement and were not tuned.
- **Two tests with Holm correction:** (1, main) masses found, new model against old, on the same 197 hidden patients (exact McNemar); (2) in the new model, found or not in the 32 masses that the 2D outline mostly misses, against the other 165 (Fisher).
- **Estimates without a test:** the paired change in share found, false candidates and mass Dice, and the gap in mass Dice between seen and hidden patients.

The plan, the training code and the scoring code were public on GitHub before the training started on 2026-12-26. That was checked by opening the plan without a login.

### 4.9 Planned study: the mass model with more patients

Each fold of the mass model trained on about 158 patients. `paper/plan_more_patients.md` tests whether more patients, from other hospitals, help it find more masses in hidden patients.

- **Second dataset:** the public training set of PANORAMA [9], with 2,238 portal-venous CT scans. It contains 194 scans of the MSD dataset and 80 scans of the NIH Pancreas-CT collection [10]. All scans marked as MSD were removed, and every scan used was also compared with all 420 MSD scans by size and brightness histogram. That check recognised five known MSD scans, and it matched none of the scans used here.
- **Groups:** patients with pancreatic ductal adenocarcinoma (PDAC) and a manual outline were shuffled with seed 42 into 279 extra training patients and 99 new test patients. The 80 NIH scans, from people chosen because they had no pancreatic cancer lesion and no major abdominal disease, are a new test group without cancer. PANORAMA outlines only PDAC. The MSD label also includes cysts.
- **The one change:** the 279 patients were added to the training patients of every fold, about 438 in place of 158. Folds, network, starting weights, 6,000 steps and seed stayed the same, without augmentation. Every patient was equally likely to be drawn, so each was seen about a third as often as before.
- **Two tests with Holm correction, exact McNemar:** (1, main) masses found in the 197 hidden MSD patients, new model against old; (2) cancers found in the 99 new test patients. If more were found and the 95% interval of the change in false candidates lay wholly above 0, the plan required the words "at the cost of more false candidates". On the new test patients, the probabilities of the five fold models were averaged, for old and new alike.
- **Estimates without a test:** false candidates, mass Dice, false alarms in the 80 people without pancreatic cancer, and the gap between seen and hidden patients.

**Changes after the plan was published and before training.** Two of the 460 chosen scans were left out because the scan and its outline gave different slice thickness. The safety check, a pancreas Dice of at least 0.4 on 20 extra training patients, first failed (median 0.183). The cause was that 96 scans were stored upside down and their files did not say so. A small model trained on the 197 MSD patients to tell the direction was right on all 42 validation patients and on all 314 new scans with a known direction. The 96 scans were turned over, and the check then passed (median 0.624). The first five converted scans, all from the new cancer test group, were looked at with their outlines to check the conversion, before any model read them.

The plan, these changes, the training code and the scoring code were public on GitHub before the training started on 2026-12-27. A short test of the training code had read eight of the extra training patients before that, and nothing from it was kept.

## 5. Results

All numbers in Sections 5.1 to 5.4 are per patient, from the full 3D outline. "Val" is the validation group, "test" is the locked test group scored once, and "both" pools the 84 patients. Full tables, including confidence intervals and p-values for every comparison, are in `outputs/paper/tables.md`. Sections 5.5 to 5.10 use the 197 training patients.

### 5.1 Overall scores

| Model | Val mean Dice [95% CI] | Test mean Dice [95% CI] | Patients below 0.5 (val + test) |
|---|---|---|---|
| 2D U-Net (small) | 0.639 [0.588, 0.688] | 0.642 [0.591, 0.689] | 16 of 84 |
| 2D U-Net (big) | 0.633 [0.573, 0.686] | 0.628 [0.575, 0.677] | 16 of 84 |
| 3-slice U-Net | 0.657 [0.608, 0.701] | 0.641 [0.592, 0.687] | 13 of 84 |
| 3-slice U-Net, mass-aware (v2) | 0.589 [0.520, 0.648] | 0.614 [0.556, 0.668] | 16 of 84 |

Four times more weights gave no gain. The 3-slice model was better than the small model on the validation group (+0.018 Dice, 95% CI +0.002 to +0.035, Wilcoxon p = 0.09), but **this did not repeat on the test group** (−0.001, CI −0.019 to +0.019, p = 0.70). The validation gain, which earlier experiments had treated as progress, was within noise.

These scores are well below the 0.795 pancreas Dice that nnU-Net reached in the MSD challenge [6]. That gap is expected, because nnU-Net uses 3D networks, full resolution and far longer training, and the scores are measured on different test sets and targets.

### 5.2 The mass is often left outside the outline

The doctors' masks let us split each outline's coverage into normal pancreas and mass. For the baseline small model, **in 19 of 84 patients (23%) less than half of the mass was inside the outline.** In 9 of those 19, the outline still covered at least half of the normal pancreas: the model found the organ but cut out the mass. The 3-slice model left most of the mass out in 23 of 84 patients. For the small model the count was 8 of 42 on validation and 11 of 42 on test.

![Figure 1](../outputs/paper/fig_mass_size.png)

*Figure 1. For each of the 84 validation and test patients, the share of the mass inside the baseline model's outline, against mass size (A) and mean mass brightness (B). Validation and test patients have different markers.*

### 5.3 Brightness repeats, size does not

| Mass size | Patients | Mostly missed (small / big / 3-slice / mass-aware) | Median share inside (same order) |
|---|---|---|---|
| Smaller than a 2 cm ball (<4.2 cm³) | 28 | 5 / 6 / 5 / 4 | 0.99 / 1.00 / 0.98 / 0.96 |
| Medium (4.2 to 20 cm³) | 50 | 9 / 11 / 13 / 14 | 0.92 / 0.94 / 0.95 / 0.79 |
| Large (>20 cm³) | 6 | 5 / 3 / 5 / 5 | 0.20 / 0.28 / 0.20 / 0.09 |

The medians hide the small masses that are missed: five of 28 for the small model. Five of the six large masses were mostly missed by the small model and three by the big model.

| Small model | Validation (42) | Test (42) |
|---|---|---|
| Share inside against volume | ρ = −0.59 (p < 0.0001) | ρ = −0.15 (p = 0.36) |
| Share inside against brightness | ρ = 0.51 (p = 0.0006) | ρ = 0.47 (p = 0.0015) |

The link with brightness appears in both groups. The link with volume does not repeat on test. For the mass-aware model the brightness link was weaker on validation (ρ = 0.29, p = 0.065). Of the 19 masses darker than 40 HU, 9 were mostly missed, against 10 of the 65 others. The 40 HU split was chosen after looking at the data and is only descriptive.

![Figure 2](../outputs/paper/fig_example.png)

*Figure 2. Validation patient pancreas_414, the largest mass in the validation group (91 cm³). Both models outline the normal pancreas (green) and leave the whole mass (yellow) outside.*

### 5.4 The fix: mass-aware training did not work

The hypothesis was that merging pancreas and mass into one label forces the model to treat a dark, round mass as "pancreas", which conflicts with what pancreas normally looks like. Teaching the mass as its own class should let the model learn what masses look like and keep them inside the outline.

It did not work:

- **v1 collapsed.** The validation mass Dice rose to 0.29 after epoch 3, then dropped to 0.00. The checkpoint kept by the selection rule (epoch 4) predicted no mass in any of the 42 validation patients. In effect, it became a one-class model again.
- **v2 (mass pixels weighted 6×) was unstable and worse.** Its validation Dice fell to 0.013 after epoch 3 and recovered by epoch 5. Compared with the 3-slice model on all 84 patients, it lowered Dice by 0.048 (CI −0.070 to −0.028, p < 0.0001) and found *less* of the mass, not more (−0.064, p = 0.002). Its mass-alone Dice was 0.198 on validation and 0.204 on test. For comparison, nnU-Net reached 0.523 in the challenge [6].

### 5.5 Planned study on 197 patients

Mean Dice was 0.666 (95% CI 0.646 to 0.684). In 32 of 197 patients (16%, CI 12 to 22) the mass was mostly missed, and in 21 of those at least half of the normal pancreas was found.

| Planned test | Result | Holm p |
|---|---|---|
| Share inside against mass brightness | ρ = 0.23 [0.08, 0.36] | 0.0023 |
| Share inside against mass volume | ρ = −0.30 [−0.42, −0.16] | 0.00007 |
| Large against small, mostly missed | 9 of 20 against 13 of 82, odds ratio 4.3 | 0.012 |

All three are significant. The brightness link is about half as strong as on the 84 earlier patients, and the volume link, absent on test, is present here. Medium masses were mostly missed in 10 of 95 patients, less often than small ones, so the miss rate does not simply rise with size. In the joint model neither factor was clear: odds ratio of a mostly missed mass per standard deviation was 1.52 (0.87 to 2.36) for log volume and 0.74 (0.44 to 1.17) for brightness.

A missed mass is often still inside a search region built from the outline:

| Region | Mass at least 95% inside, all 197 | Same, the 32 mostly missed | Median region |
|---|---|---|---|
| Outline itself | 101 (51%) | 0 | 90 cm³ |
| Outline grown 10 mm | 180 (91%) | 16 | 419 cm³ |
| Box around the largest piece, +10 mm | 175 (89%) | 16 | 1,288 cm³ |
| Box around every piece, +10 mm | 194 (98%) | 29 | 3,401 cm³ |

The cost is a large region. This does not show that a detector would find the mass there. It shows that leaving the outline is not the same as leaving the search region.

### 5.6 Planned causal test: unresolved

| Test | Patients | Change in share inside [95% CI] | Required for "supported" |
|---|---|---|---|
| E1, missed dark mass matched to the pancreas | 14 | +0.190 [+0.091, +0.304] | at least +0.20, lower limit above +0.10 |
| E2, found mass moved to 20 HU | 160 | −0.121 [−0.149, −0.093] | at most −0.20, upper limit below −0.10 |

The zero-change control was exact for every patient. Fourteen patients qualified for E1, and the plan required 20, so **the verdict is unresolved**. With more patients, the same averages would still not have met the "supported" rule.

Six of the 14 masses in E1 went from mostly missed to at least half inside. The response varied: one mass rose from 6% to 78% inside, others did not move. Leaving out any one patient, E1 ranges from +0.149 to +0.206. By fold it ranges from +0.02 (3 patients) to +0.39 (2 patients).

Shifting mass and pancreas together by +40 HU changed the share by +0.054, and the mass alone by +0.118. The plan's contrast rule ("less than half") would have been met, narrowly, if enough patients had qualified. Control B, normal pancreas moved to the mass mean, lost 0.111 (0.055 to 0.174). Control C showed no change, but it tested little: in the E1 group only 5 of its 13 moved shapes were made at least 20 HU brighter, and the other eight were changed by less or made darker.

![Figure 3](../outputs/paper/fig_dose.png)

*Figure 3. Share of the mass inside the outline after changing only its brightness. Grey: one patient. Blue: average with a 95% bootstrap range.*

All 32 missed masses touch the outline: 23 are cut at the edge and 9 are blocked out (6 of the 32 lie close to a cutoff and are marked unsure). In every one, the mean probability in the missed part was below 0.1.

![Figure 4](../outputs/paper/fig_failure_types.png)

*Figure 4. The 32 mostly missed masses by type, in the slice with the most mass. Dashed cyan: expert pancreas. Yellow: expert mass. Magenta: model.*

![Figure 5](../outputs/paper/fig_edits.png)

*Figure 5. Before and after the E1 edit: the three biggest gains (left) and the three smallest (right). The rim stays dark and the texture is kept.*

### 5.7 Exploratory, written after the causal result was seen

These are in `outputs/paper/causal_explore.md` and need a new study to be trusted.

- Of the 32 missed masses, 14 were at least 20 HU darker than the pancreas, 13 were within 20 HU, and 5 were at least 20 HU brighter. Sixteen were neither 20 HU darker than the pancreas nor below 40 HU.
- Making found masses *brighter* also removed them: −0.286 (−0.336 to −0.237) at +80 HU. At that step 140 of the 197 edited masses are outside the 5th to 95th percentile of real mass brightness (18 to 127 HU), so this partly tests unrealistic scans.
- The share of the mass more than 5 mm from normal pancreas had the largest link with the share inside (ρ = −0.36, CI −0.49 to −0.22). With brightness, contrast, volume, compactness and centre distance held fixed it was −0.19 (−0.33 to −0.04). With the other five held fixed, volume was +0.08 (−0.09 to +0.22) and brightness +0.11 (−0.03 to +0.25).
- Over all 197 patients, 52 control C shapes were made at least 20 HU brighter. The model added almost none of them (change −0.0000, −0.0014 to +0.0015).

### 5.8 Planned 3D comparison: better Dice, no clear difference on the mass

| 197 patients | 2D | 3D, 4,000 steps | 3D, 20,000 steps | 20,000 steps minus 2D [95% CI] |
|---|---|---|---|---|
| **Share of mass inside (main result)** | 0.793 | 0.559 | 0.803 | +0.010 [−0.020, +0.040] |
| Mostly missed masses | 32 | 81 | 34 | McNemar p = 0.82 |
| Share of normal pancreas inside | 0.708 | 0.513 | 0.756 | +0.048 [+0.030, +0.066] |
| Mean Dice | 0.666 | 0.602 | 0.764 | +0.098 [+0.085, +0.111] |

**The short run kept less of the mass inside** by the rule (−0.234, CI −0.279 to −0.189). An exploratory check found that it drew only 0.62 of the true size on hidden patients (median) and 0.64 on patients it had trained on, so it had not learned enough.

**The long run shows no clear difference** by the same rule. Eleven masses were mostly missed only by 3D and nine only by 2D. By fold, the difference in share of mass inside ranged from −0.063 to +0.052, while Dice was higher with 3D in all five folds. The interval still allows a gain of up to 4 percentage points or a loss of up to 2, so this result does not show that the two models are equal.

![Figure 6](../outputs/paper/fig_3d_vs_2d.png)

*Figure 6. Each dot is one of the 197 patients, scored by the 2D model (across) and by the 3D model after 20,000 steps (up). A: Dice. B: share of the mass inside the outline. Above the line, 3D is higher.*

The rest is exploratory, written after the long result was seen (`outputs/paper/cv3d_long_explore.md`):

- Dice was higher with 3D in 175 of 197 patients. Among those 175, the share of mass inside rose in 65, fell in 72 and stayed the same in 38.
- The Dice gain goes with a cleaner outline: about 82% of what the 3D model draws is pancreas or mass, against 67% for 2D. These shares are worked out from the saved scores.
- Twenty-three masses were mostly missed by both models. About 6 would be shared if the two sets of misses were unrelated.
- In the 34 patients whose mass was mostly missed by 3D, the median Dice was 0.65, and in 26 of them at least half of the normal pancreas was found.
- 3D mostly missed 8 of 82 small masses (2D: 13), 14 of 95 medium (10) and 12 of 20 large (9).

### 5.9 Planned study: a model trained on the mass finds about half of the masses

| Planned test | Result | Holm p |
|---|---|---|
| **1. Found: masses the outline mostly misses against the rest (main)** | 6 of 32 (19%) against 96 of 165 (58%) | 0.0001 |
| 2. Found: small masses against the rest | 41 of 82 (50%) against 61 of 115 (53%) | 0.77 |
| 3. Best candidate hits: near the outline against the whole scan | 93 against 89 of 197 | 0.58 |

**The masses that the outline leaves out are also harder to find** for a model trained only on masses. The tests show no clear effect of small size, and no clear gain in the best candidate from searching only near the outline.

| Estimate [95% CI] | Whole scan | Within 10 mm of the outline |
|---|---|---|
| Share of masses found | 0.518 [0.447, 0.589] | 0.508 [0.437, 0.579] |
| False candidates per patient | 1.75 [1.53, 1.99] | 0.66 [0.55, 0.78] |
| Best candidate hits | 0.452 [0.381, 0.523] | 0.472 [0.401, 0.543] |

Staying near the outline removed about 60% of the false candidates and lost 2 of the 102 found masses. This is an estimate and was not one of the tests.

**Outline and volume.** Mean mass Dice was 0.232 (0.199 to 0.266) over all patients and 0.424 (0.389 to 0.459) in the 102 found masses. The drawn volume was too small, with a median of 0.62 of the true volume (0.51 to 0.73), and was within 30% of the true volume in 23% of the found masses. Its rank correlation with the true volume was 0.54. This is not accurate enough to measure a mass.

![Figure 7](../outputs/paper/fig_mass3d.png)

*Figure 7. A: share of masses found, with 95% Wilson intervals. The split into three sizes is exploratory. B: drawn against true volume for the 102 found masses.*

![Figure 8](../outputs/paper/fig_mass3d_examples.png)

*Figure 8. Six patients chosen by rank of mass Dice (10th, 40th, 55th, 70th, 85th and 97th percentile), not by eye, in the slice with the most mass. Yellow: expert. Magenta: model.*

The rest is exploratory, written after the result was seen (`outputs/paper/mass3d_explore.md`):

- **The model learned its training patients and not the general rule.** For 40 patients read twice, the model that had trained on them found 39 masses with a mean Dice of 0.623. The model that had not found 20, with a mean Dice of 0.207.
- Among small masses, 0 of the 13 that the outline mostly misses were found, against 41 of the other 69. The gap in test 1 is therefore not only an effect of size.
- Large masses (over 20 cm³) were found in 8 of 20 patients, and the drawn part of those was small (median 0.15 of the true volume).
- Of the 95 masses not found, 32 were partly drawn with too little overlap. In 63 nothing was drawn inside the mass, and in 53 of those the probability stayed below 0.1 everywhere in it, so a lower cut would not have found them.
- Using the long 3D outline instead of the 2D outline gives a similar picture: 7 of the 34 masses it mostly misses were found.
- Whether a mass was found was hardly linked to its brightness (ρ = 0.06) or to its difference from the pancreas (ρ = −0.09).

### 5.10 Planned study: augmentation makes no clear difference

| Planned test | Result | Holm p |
|---|---|---|
| **1. Masses found, with augmentation against without (main)** | 99 against 102 of 197 (gained 12, lost 15) | 0.70 |
| 2. With augmentation: masses the outline mostly misses against the rest | 5 of 32 (16%) against 94 of 165 (57%) | 0.00003 |

**There is no clear difference** in the number of masses found, by the rule written before training. The second test repeats the main result of Section 5.9: the masses that the outline leaves out are again the harder ones to find.

| Estimate | Without | With | Change [95% CI] |
|---|---|---|---|
| Share of masses found | 0.518 | 0.503 | −0.015 [−0.066, +0.036] |
| False candidates per patient | 1.75 | 1.82 | +0.07 [−0.16, +0.29] |
| Mean mass Dice | 0.232 | 0.223 | −0.008 [−0.027, +0.010] |

| Mean mass Dice of the same 40 patients [95% CI] | Without | With |
|---|---|---|
| Read by models that trained on them | 0.623 [0.551, 0.688] | 0.607 [0.542, 0.667] |
| Read by models that did not | 0.207 [0.141, 0.281] | 0.208 [0.138, 0.285] |
| Gap | 0.416 [0.338, 0.492] | 0.398 [0.314, 0.480] |

The gap between seen and hidden patients stayed about the same. The plan said in advance what that would mean: these augmentations are too weak, or they are not the answer.

Exploratory, written after the result was seen (`outputs/paper/mass3d_aug_check.md`): both models found the same 87 masses, 83 were found by neither, and 27 changed sides. The change in Dice on the 40 seen patients was −0.016 (−0.050 to +0.019), so there is no clear sign that augmentation made the training patients harder to memorise.

### 5.11 Planned study: more patients help on patients like them, and not clearly on the original ones

| Planned test | Result | Holm p |
|---|---|---|
| **1. Masses found in the 197 hidden MSD patients, new against old (main)** | 107 against 102 (gained 23, lost 18) | 0.53 |
| 2. Cancers found in the 99 new test patients, new against old | 68 against 36 (gained 35, lost 3) | 1.3 × 10⁻⁷ |

By the rules written before training, there is **no clear difference** on the 197 MSD patients. On the new cancer patients, the model with more training patients **finds more masses, at the cost of more false candidates**.

| Estimate | Old | New | Change [95% CI] |
|---|---|---|---|
| **197 MSD patients:** share of masses found | 0.518 | 0.543 | +0.025 [−0.041, +0.086] |
| False candidates per patient | 1.75 | 2.31 | +0.56 [+0.31, +0.82] |
| Mean mass Dice | 0.232 | 0.243 | +0.011 [−0.014, +0.037] |
| **99 new cancer patients:** share of masses found | 0.364 | 0.687 | +0.323 [+0.222, +0.424] |
| False candidates per patient | 0.82 | 1.53 | +0.71 [+0.40, +1.03] |
| Mean mass Dice | 0.174 | 0.359 | +0.185 [+0.133, +0.237] |
| **80 people without pancreatic cancer:** share with a false alarm | 0.225 | 0.463 | +0.237 [+0.113, +0.362] |
| False candidates per person | 0.26 | 0.63 | +0.36 [+0.18, +0.56] |

Of the 32 masses that the 2D outline mostly misses, the new model found 6, the same number as the old one.

| Mean mass Dice of the same 40 patients [95% CI] | Old | New |
|---|---|---|
| Read by models that trained on them | 0.623 [0.551, 0.688] | 0.436 [0.358, 0.512] |
| Read by models that did not | 0.207 [0.141, 0.281] | 0.211 [0.143, 0.284] |
| Gap | 0.416 [0.338, 0.492] | 0.225 [0.154, 0.297] |

The gap between seen and hidden patients became smaller. That is not a gain: the score on hidden patients stayed about the same, and the score on seen patients fell. The new model saw each patient about a third as often, so it had less chance to memorise them.

The plan said in advance what a gain in test 2 alone would mean: the model learned cancers or scans like the new ones, and that did not carry over to the 197 patients.

The rest is exploratory, written after the result was seen (`outputs/paper/mass3d_more_check.md`):

- **The gain on the new patients is not only the effect of drawing more.** When the score cutoff of each model was raised until both made at most 0.25 false candidates per patient, the new model found 60% of the new cancers and the old model 30%. When both could raise an alarm in at most 22.5% of the people without pancreatic cancer, it was 67% against 36%. These cutoffs were chosen on the same patients they were scored on, so the shares are optimistic for both models.
- **On the 197 MSD patients the new model has no such advantage.** At 0.25 false candidates per patient it found 35% against 40%, and at 0.5 it found 44% against 46%.
- Most of the change on the new patients is in masses over 20 cm³: 22 of 24 found against 5 of 24. In the MSD patients that number was 9 of 20 against 8 of 20.

## 6. Discussion

**The gap.** A single average Dice hides which tissue is missing. Between 16% (197 patients) and 23% (84 patients) of masses were mostly outside the outline of the small 2D model, often while the normal pancreas was found. The 3D comparison gives a direct example: mean Dice rose by 0.098 and the number of mostly missed masses went from 32 to 34. A reader shown only the Dice scores would not learn that.

**What goes with the miss.** Brightness was linked to the share inside in all three groups, weakly in the largest. Volume was linked in two of three. The two could not be separated in the joint model, and the exploratory analysis points to bulging out of the gland, which cannot be edited realistically.

**Is low brightness the cause?** Changing only brightness changes the outline, in both directions, so this model does respond to it. That is a weaker statement than "brightness causes the misses". More than half of the missed masses were not clearly darker than the pancreas, the planned test was too small, and the result does not separate brightness from contrast. The statement concerns five copies of one small model and edited scans.

**Does seeing many slices help?** It helped with the organ. The long 3D run found more of the normal pancreas and drew less outside it. It did not clearly help with the mass, and most of the masses it missed were also missed in 2D, so the difficulty may lie in those masses or their labels more than in the number of slices the model sees. That reading is exploratory. The 3D model also differs from the 2D model in size, sampling, loss and training length, so the gain in Dice cannot be credited to the third dimension alone.

**Does leaving the outline mean the mass is lost?** The first version of this paper said so. The source it cited [5] uses a padded box, and in Section 5.5 a box around every piece of the outline, grown by 10 mm, held at least 95% of the mass in 194 of 197 patients. The concern stands only for systems that search inside the outline itself.

**Can a second model rescue the masses that the outline leaves out?** Not this one. It found 6 of 32, and still 6 of 32 after training on 279 more patients. The mass model started from a 3D pancreas model and was trained on the same patients, so the two may share the same weaknesses, and a different or stronger detector could behave differently. The result does not say *why* these masses are hard. It does mean that a wide search region alone is not a proven answer: the mass can be inside the region and still not be found.

**Small tumours.** The outline mostly missed 13 of 82 small masses, and the mass model found 41 of 82. The planned test showed no clear difference between small masses and the rest. These numbers cannot be compared with the sensitivity of Chen et al. [4], which is per patient, for cancer, and tested with healthy controls.

**Why the mass model is weak.** The gap between patients it trained on and hidden patients is large. The first explanation tried was a lack of variety in training. Mild augmentation did not close the gap or find more masses (Section 5.10). Adding 279 patients from other hospitals did not clearly help on the MSD patients either (Section 5.11). Stronger augmentation, a different network or longer training could still help, and none of them was tested. With more patients and the same number of steps, each patient was seen less often, so longer training is an open question. nnU-Net, which augments heavily [3], reached a mass Dice of 0.523 on the challenge test set [6].

**What more patients did.** They nearly doubled the number of cancers found in new patients from the same source, and changed little for the MSD patients. A model can therefore look much better or no better depending on which hospital's patients it is tested on. This study cannot say why the gain did not carry over. The two datasets differ in hospitals, scanners, selection of patients and labels: the added patients all have PDAC, and an MSD mass can also be a cyst. The new model also raised a false alarm in almost half of the people without pancreatic cancer, which rules out any practical use as it stands.

**Why the fix failed.** Under a budget of 5 epochs at a constant learning rate, the mass class was hard to learn: it collapsed in v1 and made training unstable in v2. Only 20 of the 197 training patients have a mass larger than 20 cm³, so the model sees few examples of the size group with the highest miss rate. The result does not show that mass-aware training cannot work. nnU-Net learns the mass class with longer training, 3D context and careful scheduling [3, 6]. It shows that this simple change, at this scale, is not enough.

**What the earlier experiments mean now.** The 3-slice model's validation gain did not survive the test group. This is a lesson in method: a +0.018 improvement on 42 patients, from one training run, should not have been read as progress. The test group was used only once.

## 7. Limitations

- **One training run per model.** Differences between runs with different random seeds were not measured, so small differences between models may be noise.
- **Short, low-resolution training.** 5 epochs at 256×256 pixels in 2D, and at most 20,000 steps in 3D, far from current practice [3].
- **The 3D comparison changes several things at once,** and the longer run was planned after the short one had failed. Its length was a guess and was not tuned. The two 3D runs also used different hardware and software versions.
- **The mass model was trained only on patients with a mass.** It was not built to answer "cancer or not". It had one short training per fold and one seed in each of its three versions.
- **"More patients" changed several things at once:** number, hospitals, scanners, diagnosis and labels. The study cannot say which of them mattered.
- **The second test of Section 5.11 favours the new model,** because it had trained on patients from the same source as the test.
- **The false alarm share is not a real-world rate.** It comes from 80 selected people, scanned at another hospital. They include healthy kidney donors, and people with a major abdominal disease were left out.
- **The augmentation test could miss a small gain.** The 95% interval for the change in share found runs from −6.6 to +3.6 percentage points. One set of augmentation sizes was tried, for the same 6,000 steps, and the idea came from the same 197 patients.
- **The main test of the mass model uses a group defined by earlier results on the same patients,** and that group has only 32 patients. The plan and code of Section 4.7 were proposed and run by an AI assistant, and were not public before the result.
- **Few large masses.** Only 6 of the 84 evaluated patients have a mass larger than 20 cm³, so the size result there rests on few cases. The planned study has 20.
- **No cyst or tumour label.** MSD labels a "mass (cyst or tumour)" [2]. Dark masses may often be cysts, but the data cannot confirm this, so the paper does not claim it.
- **Too few patients for the causal test.** Fourteen qualified and 20 were required.
- **A weak control.** Control C rarely changed the brightness of the shape it moved (Section 5.6).
- **Edited scans are not real patients.** An edit changes brightness but cannot turn a cyst into a solid tumour, and the fade at the rim gives small and thin masses a smaller shift than asked for.
- **Shape, bulging and position were only observed,** so they cannot be ruled out as causes.
- **Nobody has checked the labels.** No radiologist has read these cases, and whether a miss is fluid, bowel or a bulge is not claimed.
- **The plans were not registered with a registry.** Their only timestamps are the commits and pushes in the repository. It was created as a public repository on 2026-11-14, was found to be private on 2026-12-26, and was made public again that day. When it became private is not known. An earlier version of this paper said that the two 3D plans were public before training, which cannot be confirmed.
- **Mostly one dataset, one hospital.** Outside Section 5.11, all scans come from one centre [1], and the patients all had resection of a mass, so there are no healthy pancreases.
- **The validation group was used to choose between experiments,** so validation numbers are slightly optimistic. The test numbers are not. The validation patients were used once more to check the direction of the new scans (Section 4.9).

## 8. Conclusion and next steps

Measured tissue by tissue, a small 2D model left most of the mass outside the pancreas outline in 16% to 23% of patients, which one Dice score hides. A 3D model with a clearly higher Dice mostly missed about as many masses (34 against 32 of 197). In 2D, darker masses were left out more often in every group, and larger ones in two of three. Whether low brightness is the cause is unresolved. The model responds to brightness, but only 14 of the 32 missed masses in the planned study were at least 20 HU darker than the pancreas. A first fix, learning the mass as its own class, did not close the gap. A 3D model trained only on the mass found about half of all masses, and only 6 of the 32 that the 2D outline mostly misses. Adding augmentation to its training made no clear difference. Adding 279 patients from a second dataset made no clear difference on the original patients, and found many more cancers in new patients from that second dataset, with more false alarms.

Next steps:

1. A radiologist reads 20 cases without seeing the results, to say what the masses are and whether the outlines are right.
2. A second person repeats the planned studies with one command (`python scripts/reproduce.py full`).
3. A new plan on new patients for what the exploratory analysis suggested: whether masses unlike the pancreas in *either* direction, or masses that bulge out of it, are left out. It needs a control that really changes brightness.
4. A new plan that trains the larger group of patients for longer, and includes people without a mass in training. The first part would test whether the unchanged number of steps held the model back. The second is aimed at the false alarms.

## Use of AI tools

This project was carried out with an AI assistant (Claude, by Anthropic). The assistant acted as a mentor, proposed the research question and the seven plans, wrote most of the code and all of the planned-study code, designed and ran the statistics, drew the figures, searched for the references and read them where they were open, and drafted this paper. The author made the project decisions, ran the earlier experiments and the 3D pancreas training, accepted the first four plans and published them. The fifth plan (`paper/plan_mass.md`) was written, run and scored by the assistant overnight, after the author had given it a free hand and before the author had read the plan. The author asked for the sixth plan (`paper/plan_mass_aug.md`) and published it before training. The assistant wrote it, and ran and scored the training. The same holds for the seventh plan (`paper/plan_more_patients.md`): the author asked for it, approved the download and published it and its changes, and the assistant wrote it, prepared the scans, and ran and scored the training. The first version of this paper said that the author had checked the results. That was not accurate: the recalculation that found the errors listed at the top was done by the assistant. No person other than the author has reviewed this work.

## Reproducibility

- Quick check from the saved per-patient results: `python scripts/reproduce.py`. It redoes the tables of Sections 5.5 to 5.7 and compares them with the saved ones. `python scripts/reproduce.py full` also retrains the five models. The full mode has not been run yet.
- 3D comparison: `scripts/make_volumes.py`, then `scripts/train_3d.py` (add `long` for 20,000 steps), then `scripts/cv3d_stats.py run` (add `cv3d_long`). `reproduce.py` does not cover it. The same seed gave slightly different training losses in two runs on the Kaggle GPU, so a repeat will be close and not identical. Tables: `outputs/paper/cv3d_tables.md`, `cv3d_long_tables.md`. Exploratory: `cv3d_explore.md`, `cv3d_long_explore.md`.
- Mass model: `scripts/make_volumes.py`, `scripts/train_3d.py`, `scripts/save_outlines.py` (once per fold), `scripts/train_mass3d.py`, then `scripts/mass3d_stats.py run`. Tables: `outputs/paper/mass3d_tables.md`. Exploratory: `scripts/mass3d_explore.py`, `outputs/paper/mass3d_explore.md`. `reproduce.py` does not cover it.
- Mass model with augmentation: `scripts/train_mass3d.py aug`, then `scripts/mass3d_aug_stats.py seen` and `run`. Tables: `outputs/paper/mass3d_aug_tables.md`. Separate recount and exploratory numbers: `scripts/mass3d_aug_check.py`, `outputs/paper/mass3d_aug_check.md`. `reproduce.py` does not cover it.
- Mass model with more patients: `scripts/panorama_data.py` (`pick`, `known`, `fetch`), `scripts/panorama_direction.py` (`headers`, `learn`, `judge`, `turn`), `scripts/train_mass3d.py more` and `newtest`, then `scripts/mass3d_more_stats.py seen` and `run`. Tables: `outputs/paper/mass3d_more_tables.md`. Separate recount and exploratory numbers: `scripts/mass3d_more_check.py`, `outputs/paper/mass3d_more_check.md`. Chosen scans: `outputs/paper/panorama_patients.csv`. The PANORAMA scans are not in the repository. `reproduce.py` does not cover it.
- Plans: `paper/analysis_plan.md`, `paper/causal_plan.md`, `paper/plan_3d.md`, `paper/plan_3d_long.md`, `paper/plan_mass.md`, `paper/plan_mass_aug.md`, `paper/plan_more_patients.md`. Tables: `outputs/paper/cv_tables_1.md`, `causal_tables.md`, `causal_explore.md`. Sections 5.1 to 5.4: `scripts/paper_eval.py`, `scripts/paper_stats.py`, `outputs/paper/tables.md`.
- Split: `splits.json` (seed 42). Training seed 0 for every model.
- Per-patient results: `outputs/paper/results_val.csv`, `outputs/paper/results_test.csv`, and `outputs/paper/results_val_mass_v1.csv` for the collapsed first attempt.
- Training logs: `outputs/train_log_*.csv`, `outputs/train_log_mass3d.txt`, `outputs/train_log_mass3d_aug.txt` and `outputs/train_log_mass3d_more.txt`.
- Hardware: Apple M3 laptop GPU (MPS), PyTorch 2.15, MONAI 1.6.1. The 20,000-step 3D run: Kaggle, Tesla T4 GPU, PyTorch 2.11, MONAI 1.6.1.

## References

1. Simpson AL, Antonelli M, Bakas S, et al. A large annotated medical image dataset for the development and evaluation of segmentation algorithms. arXiv:1902.09063, 2019.
2. Antonelli M, Reinke A, Bakas S, et al. The Medical Segmentation Decathlon. *Nature Communications* 13, 4128 (2022). doi:10.1038/s41467-022-30695-9
3. Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods* 18, 203–211 (2021).
4. Chen PT, Wu T, Wang P, et al. Pancreatic cancer detection on CT scans with deep learning: a nationwide population-based study. *Radiology* (2022, published online). doi:10.1148/radiol.220152
5. Zhu Z, Xia Y, Xie L, Fishman EK, Yuille AL. Multi-scale coarse-to-fine segmentation for screening pancreatic ductal adenocarcinoma. *MICCAI 2019*, LNCS 11769, pp. 3–12. arXiv:1807.02941
6. Isensee F, Petersen J, Klein A, et al. nnU-Net: self-adapting framework for U-Net-based medical image segmentation. arXiv:1809.10486, 2018 (Table 2, test-set row).
7. Ronneberger O, Fischer P, Brox T. U-Net: convolutional networks for biomedical image segmentation. *MICCAI 2015*. arXiv:1505.04597
8. Dice LR. Measures of the amount of ecologic association between species. *Ecology* 26(3), 297–302 (1945).
9. Alves N, et al. The PANORAMA Study Protocol: Pancreatic Cancer Diagnosis - Radiologists Meet AI. Zenodo, 2024. doi:10.5281/zenodo.10599559
10. Roth H, et al. Data From Pancreas-CT (Version 2). The Cancer Imaging Archive, 2016. doi:10.7937/K9/TCIA.2016.tNB1kqBU
