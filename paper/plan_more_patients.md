# Plan: the mass model again, with more patients

Written 2026-12-27, before any scan of the new dataset was downloaded. The patient table was read first. The plan was proposed by an AI assistant (Claude). Training starts only after this file and the code for it are public on GitHub.

## Why

The mass model of `paper/plan_mass.md` found 102 of 197 masses. It found 39 of 40 masses in patients it had trained on, and 20 of the same 40 when they were hidden. Augmentation did not change that (`paper/plan_mass_aug.md`: 99 of 197, no clear difference). Each fold trained on about 158 patients.

**Question: does training on more patients, from other hospitals, help the model find more masses in hidden patients?**

## The new dataset

PANORAMA, public training set: 2,238 portal-venous CT scans under CC BY-NC 4.0 (scans on Zenodo, labels at github.com/DIAGNijmegen/panorama_labels). Read from its pages and file lists on 2026-12-27:

- It **contains 194 scans of our own dataset** (Medical Segmentation Decathlon, MSD) and 80 scans from the National Institutes of Health (NIH).
- By file name, the 2,238 scans come from 2,224 patients.
- 676 scans show pancreatic ductal adenocarcinoma (PDAC, the most common pancreatic cancer). 482 of them have a lesion outline made by a trained person under an expert radiologist. The other 194 were outlined by a model.
- **Only PDAC is outlined.** Cysts and other lesions are not. In our dataset the label is "cyst or tumour".
- The patient table (`clinical_information.xlsx`, read on 2026-12-27) says only "PDAC" or "non-PDAC". It does not say who has a healthy pancreas and who has another lesion.
- The 80 NIH scans are the Pancreas-CT collection: 17 healthy kidney donors and other patients chosen by a radiologist because they had neither a major abdominal disease nor a pancreatic cancer lesion.

## Which patients are used

One scan per patient, the first by file name. All scans marked as MSD are removed. PDAC patients with a manual outline are sorted by name and shuffled with seed 42. The table leaves 381 of them.

| Group | Who | How many | Used for |
|---|---|---|---|
| Extra training | PDAC with a manual outline | up to 280 | added to the training patients of every fold |
| New test, cancer | PDAC with a manual outline | 100 | scored once, at the end |
| New test, no cancer | all NIH scans | 80 | scored once, at the end |

The new test groups are filled first. If fewer than 200 patients are left for training, the study stops. PDAC scans outlined by a model and all other non-PDAC scans are not used.

**Overlap check.** The dataset's own marks are not trusted alone. Every downloaded scan is compared with all 420 MSD scans by number of slices, pixel size and brightness histogram. The check must first recognise 5 scans that are marked as MSD. A scan that matches is removed and the next one in the shuffled order takes its place.

**Download.** The full set is about 194 GB. Only the needed scans are fetched, one at a time: about 460 scans, about 43 GB in total. Each is turned into a small volume, as in `scripts/make_volumes.py`, and the original is deleted. The lesion becomes "mass". Pancreas tissue and pancreatic duct become "pancreas". Everything else is background.

**Safety check before training.** Five extra training patients are drawn and looked at. The short 3D pancreas model of fold 0 must reach a median pancreas Dice of at least 0.4 on 20 extra training patients. If it does not, the conversion is probably wrong (for example a flipped scan) and nothing is trained until that is found.

**Done before this plan was published (2026-12-27):** the overlap check recognised all 5 scans marked as MSD, each with an identical histogram. The download was started. The first five converted scans were looked at with their outlines, to check the conversion. They belong to the new cancer test group. No model had been run on them, and nothing in the plan was changed because of them.

**Changes after publication, before any training (2026-12-27).** The published version is commit d736180. No mass model had read a PANORAMA scan when these were made.

1. *Two scans are left out and not replaced.* For 100936_00001 (new test, cancer) and 100028_00001 (extra training), the scan file and the outline file give different slice thickness, so the true size of the mass is unknown. That leaves 279 extra training patients and 99 new test patients with cancer. No scan matched one of ours.
2. *The safety check failed the first time* (median pancreas Dice 0.183). Many scans were stored upside down: their slices ran from head to foot and not from foot to head, and the file did not say so. `scripts/panorama_direction.py` trains a small model on our own 197 patients to tell the direction. It was right on all 42 of our validation scans, which were used only for this, and on all 314 new scans whose file holds a full position record. It found 96 upside-down scans (77 extra training, 19 new test with cancer, 0 without cancer), all among the 144 without that record. They were turned over. The list is in `outputs/paper/panorama_direction.csv`. The safety check then passed (median 0.624).

## The one change

Everything stays as in `paper/plan_mass.md`: the 197 patients and five folds, network, starting weights, 6,000 steps, learning rate, loss, seed 0, last weights, no augmentation. Only the list of training patients grows, from about 158 to about 438 per fold. Each patient in the list is equally likely to be drawn.

## Results, decided now

Candidates, hits and "found" are defined exactly as in `paper/plan_mass.md`. "Old" is the model of that plan. On the 180 new test patients, the probabilities of the five fold models are averaged, for old and new alike.

Two tests with Holm correction, two-sided, 0.05, both exact McNemar:

- **Test 1 (main):** masses found in the 197 hidden MSD patients, new against old.
- **Test 2:** cancers found in the 100 new test patients with PDAC, new against old.

Wording for each test:

- Holm p below 0.05 and more found: "finds more masses".
- Holm p below 0.05 and fewer found: "finds fewer masses".
- Anything else: "no clear difference".
- If it finds more, but the 95% interval of the change in false candidates per patient in the same group lies wholly above 0, the sentence must add "at the cost of more false candidates".

Estimates with 95% bootstrap intervals (10,000 redraws of patients, seed 0) and no test:

- Paired change in share found, false candidates per patient and mass Dice, in both groups.
- **False alarms:** the share of the 80 NIH patients with at least one candidate, old and new.
- Masses found among the 32 that the 2D outline mostly misses, old and new.
- The gap in mass Dice between seen and hidden, on the 40 patients of `outputs/paper/mass3d_fit.csv`, old and new.

## What each outcome would mean

- **More found in test 1:** the number or variety of patients was part of the limit.
- **More found only in test 2:** the model learned cancers or scans like the new ones, and that did not carry over to our 197 patients.
- **No clear difference in both:** more patients do not help this network at this training length. Each patient is also seen about a third as often as before, so longer training could still matter. That would need a new plan.
- **Fewer found in test 1:** the new scans or their different labels pull the model away from our dataset.

No other number of patients, mix of patients or number of steps will be tried under this plan.

## Known limits, stated now

- "More patients" also means other hospitals, other scanners and cancer only. If the result changes, this study cannot say which of these did it.
- The labels differ. Our masses include cysts, and the extra training patients teach only PDAC.
- Test 2 favours the new model, because it trained on scans from the same source as the test.
- The 197 patients have now been used for several studies. The 180 new test patients have not.
- Only patients whose result changes count in a McNemar test. A small gain can be missed.
- The false alarm share comes from 80 selected patients of another hospital, scanned on other machines and younger than most cancer patients. It is not a real-world rate.
- One seed.
- The licence does not allow commercial use, and the dataset must be cited. No PANORAMA scan or picture will be put in this repository.
- The 42 test patients of MSD are not used. The 42 validation patients are used only to check the scan direction (see the changes above).
- Anything not listed here is labelled exploratory.

## Source

Alves et al., "The PANORAMA Study Protocol: Pancreatic Cancer Diagnosis - Radiologists Meet AI", Zenodo 2024, https://doi.org/10.5281/zenodo.10599559

Roth et al., "Data From Pancreas-CT (Version 2)", The Cancer Imaging Archive 2016, https://doi.org/10.7937/K9/TCIA.2016.tNB1kqBU
