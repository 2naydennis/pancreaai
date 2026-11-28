# The pancreas outline that leaves out the mass: a hidden failure of 2D pancreas segmentation in patients with pancreatic masses

**Author:** [your name], independent student project, 11th grade
**Code, data splits and every result:** https://github.com/2naydennis/pancreaai
**Status:** educational research project. Not a medical device and not for diagnosis.

## Abstract

Many automatic systems for pancreatic cancer first outline the pancreas on CT and then look for a tumour inside that outline. If the outline leaves out the tumour, the second step cannot find it. Pancreas segmentation is usually judged with a single overlap score (Dice), which hides *which* tissue is missing. Using the public Medical Segmentation Decathlon pancreas dataset (281 patients with a pancreatic mass, split by patient into 197 training, 42 validation and 42 locked test patients), I trained four small 2D U-Net variants on a laptop and measured separately how much of the normal pancreas and how much of the mass each outline covered. The three one-class models reached a mean Dice of 0.63 to 0.65. In 19 of 84 evaluated patients (23%), the baseline outline contained less than half of the mass. The miss depended on the mass: masses smaller than a 2 cm ball were almost always included (median 99% inside), while 5 of 6 masses larger than 20 cm³ were mostly left out, and darker masses were missed more often (Spearman ρ = 0.48 between mass brightness and share found, p < 0.0001). A bigger model and a 3-slice input did not change this, and a validation gain of the 3-slice model did not repeat on the test set. A fix that taught the model the mass as its own class did not work: one version stopped predicting masses, and a weighted version was unstable and found less of the mass. Reporting the share of the mass inside the outline, split by mass size and brightness, exposes a blind spot that a single Dice score hides.

## 1. Introduction

Pancreatic cancer is often found late. On CT, the imaging test most used to look for it, small tumours are easy to miss: a large Taiwanese study of a deep learning detector reported a sensitivity of 75% for cancers smaller than 2 cm [4]. Many automatic systems therefore start by finding the pancreas and then look for a tumour inside it, a "coarse-to-fine" design [5].

That design has a weak point. If the first step outlines the pancreas but leaves out the abnormal part, the second step never sees the tumour. Pancreas segmentation is usually reported as one average Dice score per model [2, 3], which says how well the outline matches overall but not *which part* of the organ is missing.

This project asks a narrow question that a single Dice score hides:

> In patients with a pancreatic mass, does a pancreas segmentation model include the mass inside its outline, and does that depend on the size and brightness of the mass?

The contributions are:

1. An error analysis of three 2D U-Net variants on the public Medical Segmentation Decathlon (MSD) pancreas dataset, measuring separately how much of the normal pancreas and how much of the mass each outline covers.
2. Evidence that large and dark (low-attenuation) masses fall outside the outline, while small masses are almost always included.
3. A one-change fix, "mass-aware" training, where the model learns the mass as its own class instead of merging it with the pancreas, tested on a held-out test set that was used only once.

## 2. Related work

**Datasets and benchmarks.** The MSD pancreas task contains portal-venous CT scans of patients undergoing resection of a pancreatic mass, labelled as pancreatic parenchyma and pancreatic mass (cyst or tumour) [1, 2]. In the MSD challenge, nnU-Net, a self-configuring U-Net pipeline [3], reached a mean test Dice of 0.795 for the pancreas and 0.523 for the mass [6]. Those scores use 3D networks, full resolution and long training. The models in this paper are much smaller, so their absolute scores are not comparable. The comparison of interest here is between models trained in the same way.

**Small tumours.** Detection of small tumours is the clinical gap that motivates this work. Chen et al. reported 90% sensitivity overall but 75% for cancers under 2 cm [4]. Zhu et al. screened for pancreatic ductal adenocarcinoma with multi-scale coarse-to-fine volumetric segmentation and reported 94.1% sensitivity at 98.5% specificity [5].

**Architecture.** All models here are U-Nets [7], an encoder-decoder network with skip connections. Overlap is measured with the Dice coefficient [8].

## 3. Data

The MSD Task07 pancreas training set provides 281 labelled CT scans [1, 2]. Every patient has a mass, so there are no healthy controls. The 281 patients were split once, at patient level, with a fixed random seed (42): 197 for training, 42 for validation and 42 for testing. No patient appears in more than one group. The test group was locked: it was not used for any training, model choice or tuning, and was scored once, after all models were final.

| Group | Patients | Mass volume, median (range) | Masses smaller than a 2 cm ball (<4.2 cm³) | Masses larger than 20 cm³ |
|---|---|---|---|---|
| Train | 197 | 5.4 cm³ (0.8 to 732.4) | 82 | 20 |
| Validation | 42 | 7.1 cm³ (0.4 to 91.5) | 12 | 4 |
| Test | 42 | 5.8 cm³ (0.6 to 140.6) | 16 | 2 |

Slice thickness ranged from 0.7 to 7.5 mm. Each slice was windowed to −100 to 240 Hounsfield units, scaled to 0 to 1, and downsampled from 512×512 to 256×256 pixels by keeping every second pixel. For training, every slice containing pancreas was kept together with an equal number of randomly chosen slices without pancreas (12,285 training and 2,557 validation slices).

## 4. Methods

### 4.1 Models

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

The question was not chosen in advance. Earlier experiments (logged in the repository README) found that making the model bigger and changing its decision threshold did not help, and that the same patients failed with every model. Pictures of those patients showed the outline covering one part of the pancreas and skipping the rest, which led to measuring *which* tissue was missing.

## 5. Results

All numbers below are per patient, from the full 3D outline. "Val" is the validation group, "test" is the locked test group scored once, and "both" pools the 84 patients. Full tables, including confidence intervals and p-values for every comparison, are in `outputs/paper/tables.md`.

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

The doctors' masks let us split each outline's coverage into normal pancreas and mass. For the baseline small model, **in 19 of 84 patients (23%) less than half of the mass was inside the outline.** In 9 of those 19, the outline still covered at least half of the normal pancreas: the model found the organ but cut out the mass. The 3-slice model left most of the mass out in 23 of 84 patients.

![Figure 1](../outputs/paper/fig_mass_size.png)

*Figure 1. For each of the 84 validation and test patients, the share of the mass inside the baseline model's outline, against mass size (A) and mean mass brightness (B).*

### 5.3 Size and brightness predict the miss

| Mass size | Patients | Median share of mass inside the outline (small / big / 3-slice / mass-aware) |
|---|---|---|
| Smaller than a 2 cm ball (<4.2 cm³) | 28 | 0.99 / 1.00 / 0.98 / 0.96 |
| Medium (4.2 to 20 cm³) | 50 | 0.92 / 0.94 / 0.95 / 0.79 |
| Large (>20 cm³) | 6 | 0.20 / 0.28 / 0.20 / 0.09 |

Small masses were almost always inside the outline. Five of the six large masses were mostly left out by every model. Across all 84 patients, the share of the mass found fell with mass volume (Spearman ρ = −0.34, p = 0.001, small model) and rose with mass brightness (ρ = 0.48, p < 0.0001). Brightness was the stronger signal: of the 19 masses darker than 40 HU, 47% were mostly left out, against 15% of brighter masses. The 40 HU split was chosen after looking at the data and is only descriptive. The correlations are the main result. The same pattern held for all four models (`tables.md`, Table 3).

![Figure 2](../outputs/paper/fig_example.png)

*Figure 2. Validation patient pancreas_414, the largest mass in the validation group (91 cm³). Both models outline the normal pancreas (green) and leave the whole mass (yellow) outside.*

### 5.4 The fix: mass-aware training did not work

The hypothesis was that merging pancreas and mass into one label forces the model to treat a dark, round mass as "pancreas", which conflicts with what pancreas normally looks like. Teaching the mass as its own class should let the model learn what masses look like and keep them inside the outline.

It did not work:

- **v1 collapsed.** The validation mass Dice rose to 0.29 after epoch 3, then dropped to 0.00. The checkpoint kept by the selection rule (epoch 4) predicted no mass in any of the 42 validation patients. In effect, it became a one-class model again.
- **v2 (mass pixels weighted 6×) was unstable and worse.** Its validation Dice fell to 0.013 after epoch 3 and recovered by epoch 5. Compared with the 3-slice model on all 84 patients, it lowered Dice by 0.048 (CI −0.070 to −0.028, p < 0.0001) and found *less* of the mass, not more (−0.064, p = 0.002). Its mass-alone Dice was 0.198 on validation and 0.204 on test. For comparison, nnU-Net reached 0.523 in the challenge [6].

## 6. Discussion

**The gap.** A single average Dice hides a failure that matters for any system that finds the pancreas first and looks for a tumour second [5]. In about a quarter of these patients, most of the mass sat outside the pancreas outline, so a second-stage detector looking inside that outline would not see it. The misses were not random. They followed the mass's size and, more strongly, its brightness: large and dark masses, closer to fluid in Hounsfield units, were the ones left out.

**A surprise about small tumours.** The project began with the worry that small tumours would be missed, since that is where detection is weakest [4]. For *segmentation inclusion*, the opposite held: masses smaller than a 2 cm ball were almost always inside the outline, probably because a small mass looks like a slightly unusual part of the pancreas. Large, dark masses look like something else, such as fluid or bowel, and the model leaves them out. Whether small tumours are *detected* is a separate question, and this project has not tested it yet (Stage 4 of the roadmap).

**Why the fix failed.** Under a budget of 5 epochs at a constant learning rate, the mass class was hard to learn: it collapsed in v1 and made training unstable in v2. Only 20 of the 197 training patients have a mass larger than 20 cm³, so the model sees very few examples of the masses it misses most. The result does not show that mass-aware training cannot work. nnU-Net learns the mass class with longer training, 3D context and careful scheduling [3, 6]. It shows that this simple change, at this scale, is not enough.

**What the earlier experiments mean now.** The 3-slice model's validation gain did not survive the test group. This is a lesson in method: a +0.018 improvement on 42 patients, from one training run, should not have been read as progress. Every result in this paper therefore comes with a confidence interval, and the test group was used only once.

## 7. Limitations

- **One training run per model.** Differences between runs with different random seeds were not measured, so small differences between models may be noise.
- **Short, low-resolution training.** 5 epochs, 256×256 pixels and 2D or 2.5D input, far from current practice [3].
- **Few large masses.** Only 6 of the 84 evaluated patients have a mass larger than 20 cm³, so the size result rests on few cases. The brightness correlation uses all 84.
- **No cyst or tumour label.** MSD labels a "mass (cyst or tumour)" [2]. Dark masses may often be cysts, but the data cannot confirm this, so the paper does not claim it.
- **One dataset, one hospital.** All scans come from one centre [1]. The patients all had resection of a mass, so there are no healthy pancreases.
- **The validation group was used to choose between experiments,** so validation numbers are slightly optimistic. The test numbers are not.

## 8. Conclusion and next steps

Measured with a single Dice score, the three 2D models looked similar and moderately good. Measured tissue by tissue, they shared a specific blind spot: large and dark pancreatic masses are left outside the pancreas outline, in about one patient in four here. A first fix, learning the mass as its own class, did not close the gap under a small training budget.

The next steps follow directly:

1. A 3D model (MONAI) with longer training and a learning-rate schedule, to test whether full volume context keeps large masses inside the outline.
2. Several random seeds per model, so differences come with run-to-run uncertainty.
3. Reporting "share of mass inside the outline", split by mass size and brightness, next to Dice. This is cheap, and it shows the blind spot that Dice hides.

## Use of AI tools

This project was carried out with an AI assistant (Claude, by Anthropic) acting as a mentor. The assistant explained concepts, wrote or reviewed parts of the code, ran experiments on the author's computer, searched for and checked references, and drafted this paper from the experiment logs. The author ran the earlier experiments, made the project decisions, and checked the results. All numbers in this paper come from scripts in the repository and can be reproduced (`scripts/paper_eval.py`, `scripts/paper_stats.py`).

## Reproducibility

- Split: `splits.json` (seed 42). Training seed 0 for every model.
- Per-patient results: `outputs/paper/results_val.csv`, `outputs/paper/results_test.csv`, and `outputs/paper/results_val_mass_v1.csv` for the collapsed first attempt.
- Training logs: `outputs/train_log_*.csv`.
- Hardware: Apple M3 laptop GPU (MPS), PyTorch 2.15, MONAI 1.6.1.

## References

1. Simpson AL, Antonelli M, Bakas S, et al. A large annotated medical image dataset for the development and evaluation of segmentation algorithms. arXiv:1902.09063, 2019.
2. Antonelli M, Reinke A, Bakas S, et al. The Medical Segmentation Decathlon. *Nature Communications* 13, 4128 (2022). doi:10.1038/s41467-022-30695-9
3. Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods* 18, 203–211 (2021).
4. Chen PT, Wu T, Wang P, et al. Pancreatic cancer detection on CT scans with deep learning: a nationwide population-based study. *Radiology* (2022, published online). doi:10.1148/radiol.220152
5. Zhu Z, Xia Y, Xie L, Fishman EK, Yuille AL. Multi-scale coarse-to-fine segmentation for screening pancreatic ductal adenocarcinoma. *MICCAI 2019*, LNCS 11769, pp. 3–12. arXiv:1807.02941
6. Isensee F, Petersen J, Klein A, et al. nnU-Net: self-adapting framework for U-Net-based medical image segmentation. arXiv:1809.10486, 2018 (Table 2, test-set row).
7. Ronneberger O, Fischer P, Brox T. U-Net: convolutional networks for biomedical image segmentation. *MICCAI 2015*. arXiv:1505.04597
8. Dice LR. Measures of the amount of ecologic association between species. *Ecology* 26(3), 297–302 (1945).
