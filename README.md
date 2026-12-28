# PancreaAI

A student research project: deep learning models that find and outline the pancreas and pancreatic tumors in abdominal CT scans.

**This is an educational project. It is not a medical device and must not be used for diagnosis.**

## Status

| Stage | What | State |
|---|---|---|
| 1 | Foundations: environment, CT basics, how a model learns | Done |
| 2 | Data: download, patient-level split, dataset statistics | Done |
| 3 | Pancreas segmentation with a U-Net | In progress. The 2D and 3D results and the planned studies are written up in [paper/paper.md](paper/paper.md) |
| 4 | Tumor detection | Three studies done: about half of the masses are found. Augmentation and more patients made no clear difference on our patients. More patients did help on new patients from the second dataset (rows 12 to 14). Plans: [paper/plan_mass.md](paper/plan_mass.md), [paper/plan_mass_aug.md](paper/plan_mass_aug.md), [paper/plan_more_patients.md](paper/plan_more_patients.md) |
| 5 | Tumor segmentation and volume | First study done, same model: outlines and volumes are not accurate yet (row 12) |
| 6 | Research: small tumors, error analysis, comparison with papers | In progress. Small masses and errors of the mass model are in Section 5.9 of the paper |
| 7 | Streamlit app | First version works on this computer: `streamlit run scripts/app.py`. Not a medical device |

## Experiment log

Rows 1 to 6 are scored on the 42 validation patients. Row 7 used the 42 locked test patients, once, for the research paper. Rows 8 to 14 use the 197 training patients, each scored by a model that had not seen them. Row 14 also uses patients of a second dataset.

| # | Date | What was tried | Result | Conclusion |
|---|---|---|---|---|
| 1 | 2026-11-13 | Baseline: hand-written 2D U-Net (483,153 weights), 5 epochs, 256×256 slices | Average Dice per patient in 3D: 0.639. Best 0.876, worst 0.209. 7 of 42 patients below 0.5 | Works on most patients. The failures are misses: in 5 of the 7 failing patients the model coloured under 40% of the true pancreas |
| 2 | 2026-11-13 | Hypothesis: the model is too cautious. Lowered the decision bar from 0.5 down to 0.1 | Average Dice 0.640 at 0.1 against 0.639 at 0.5. Still 7 failing patients | Hypothesis rejected. The model is confident where it is wrong, so changing the bar cannot fix it. The model itself has to improve |
| 3 | 2026-11-13 | Hypothesis: the model is too small. Trained the same U-Net with twice the filters per level (1,927,841 weights, four times as many). Same data, 5 epochs, same settings | Average Dice 0.633 against 0.639. Middle 0.695 against 0.658. Worst 0.064 against 0.209. Still 7 failing patients, and 6 of them are the same patients | Hypothesis rejected. A bigger model does not help, and the same patients fail in both, so the problem is in those scans and in what a 2D slice model can see. One training run each, so a gap of 0.006 is too small to call either model the winner |
| 4 | 2026-11-13 | Error analysis: why do the same six patients fail with both models? Compared slice thickness, pancreas volume, tumor volume, pixel size and pancreas brightness, then drew the six scans (`outputs/failures.png`) | None of the five measurements separates the six failures from the other 36 patients. In the pictures the model outlines one piece of the pancreas and misses the rest of a long, stretched shape | The failure is "one piece only". New hypothesis: a model that reads one slice at a time cannot follow the pancreas along its length. To be tested with a 3D model. Based on one slice per patient, so this is an observation, not a measurement |
| 5 | 2026-11-14 | Testing row 4's hypothesis cheaply: the same small U-Net (483,441 weights), but each example holds 3 slices (the one below, the slice itself, the one above). Same slices, same settings, 5 epochs | Average Dice 0.657 against 0.639. Middle 0.687 against 0.658. 5 patients below 0.5 instead of 7 (261 and 357 now pass). 16 patients improved by more than 0.02, 9 got worse | Best model so far, and it supports the hypothesis: seeing neighbouring slices helps. But the gain is small, each model was trained once, and five of the six hard patients still fail (037, 058, 099, 347, 414). Next: a full 3D model that sees the whole scan |
| 6 | 2026-11-28 | Where are the misses? Measured, per patient, the share of the normal pancreas and the share of the mass (tumor or cyst) inside each model's outline | **Corrected 2026-11-29.** The numbers here are for the small model on validation and test together (84 patients). Mostly missed: 5 of 28 small, 9 of 50 medium and 5 of 6 large masses. Darker masses are missed more (Spearman 0.51 on validation, 0.47 on test). The size link is −0.59 on validation and did not repeat on test (−0.15, p = 0.36). An earlier version of this row said small masses were "almost always inside", which was wrong | The gap: a single Dice score hides which tissue is missing. Tested a fix, a "mass-aware" model that learns the mass as its own class (`train_mass.py`). v1 stopped predicting masses, v2 (mass pixels weighted 6×) was unstable and worse (val Dice 0.589). Fix rejected |
| 7 | 2026-11-28 | Final check on the locked test group (used once) for all four models (`paper_eval.py`, `paper_stats.py`) | Test mean Dice: small 0.642, big 0.628, 3-slice 0.641, mass-aware 0.614 | The 3-slice gain on validation (+0.018) did not repeat on test (−0.001), so it was noise. Masses were mostly missed in 8 of 42 (validation) and 11 of 42 (test) patients with the small model. Written up in [paper/paper.md](paper/paper.md) |
| 8 | 2026-11-29 | Planned study (`paper/analysis_plan.md`): five-fold cross-validation over the 197 training patients, small model, three tests chosen in advance | Mostly missed: 32 of 197. Share inside against brightness ρ = 0.23 (Holm p = 0.002), against volume ρ = −0.30 (p = 0.00007), large against small 9 of 20 against 13 of 82 (p = 0.012) | All three links are real here, but weak, and a joint model cannot separate size from brightness. A box around every piece of the outline, grown by 10 mm, holds at least 95% of the mass in 194 of 197 patients, so leaving the outline is not the same as leaving the search region |
| 9 | 2026-11-29 | Planned causal test (`paper/causal_plan.md`): change only the brightness of the mass in the scan and ask the same model again | Missed dark masses matched to the pancreas: +0.190 share inside (n = 14). Found masses darkened to 20 HU: −0.121 (n = 160) | **Unresolved** by the rules written beforehand: 14 patients qualified and 20 were needed, and both effects were smaller than required. Only 14 of the 32 missed masses were at least 20 HU darker than the pancreas, and 16 of the 32 were neither that much darker nor below 40 HU, so darkness cannot be the whole explanation |
| 10 | 2026-12-12 | Planned 3D study (`paper/plan_3d.md`): MONAI 3D U-Net (4.8 million weights), 4,000 steps of 96×96×48 cubes, on the same five folds of the 197 training patients, compared patient by patient with the 2D small model | Share of mass inside: 3D 0.559, 2D 0.793, difference −0.234 [−0.279, −0.189]. Normal pancreas inside: 0.513 against 0.708. Dice 0.602 against 0.666. Mostly missed: 81 against 32 | **3D keeps less of the mass inside**, by the rule written before training. Exploratory check (`cv3d_explore.py`): the 3D model draws about 0.6 of the true size, even on patients it trained on, so it is undertrained, not broken; the outlines line up with the scan. A lower cutoff helps a little (share of mass inside 0.665 at 0.1) but does not reach 2D. This tests this short 3D training, not whether 3D can help. Two notes: `cv3d_stats.py` was pushed after three folds had finished, unopened, and it matches the copy written before training; the scores use the same formulas as the 2D study in a new file, not the same code |
| 11 | 2026-12-24 | Planned longer 3D run (`paper/plan_3d_long.md`): the same 3D model and folds as row 10, 20,000 steps instead of 4,000, on a Kaggle GPU | Share of mass inside: 3D 0.803, 2D 0.793, difference +0.010 [−0.020, +0.040]. Mostly missed: 34 against 32 (McNemar p = 0.82). Normal pancreas inside: 0.756 against 0.708, difference +0.048 [+0.030, +0.066]. Dice 0.764 against 0.666, difference +0.098 [+0.085, +0.111] | **No clear difference** in how much of the mass is kept inside, by the rule written before training. The 3D model does outline the organ better, so a better Dice did not mean fewer missed masses. Row 10's poor result came from too little training. Exploratory check (`cv3d_long_explore.py`): 3D draws about 0.95 of the true size, and about 82% of its drawing is correct against 67% for 2D. 23 masses are mostly missed by both models. Limits: one run per fold, one seed, and 3D and 2D differ in more than one way. Three notes: a first run stopped partway and was restarted from the beginning, and none of its scores were used; the same seed gave slightly different losses in the two runs, so a repeat would not match exactly; after the result, only the column labels of the long-against-short table were changed in `cv3d_stats.py` |
| 12 | 2026-12-25 | Planned study (`paper/plan_mass.md`): a 3D U-Net trained only on the mass, 6,000 steps, same five folds of the 197 training patients. Can it find the mass? | Found 102 of 197 masses (52%), with 1.75 false candidates per patient. Masses the 2D outline mostly misses: 6 of 32 found, against 96 of 165 (Holm p = 0.0001). Small against the rest: 41 of 82 against 61 of 115 (p = 0.77). Mass Dice 0.232. Drawn volume 0.62 of the true volume (median, found masses) | The masses the outline leaves out are also the ones this model tends to miss. It is a weak detector. Exploratory: it found 39 of 40 masses in patients it trained on and 20 of the same 40 when they were hidden, so it needs more variety in training (augmentation), not only more steps |
| 13 | 2026-12-27 | Planned study (`paper/plan_mass_aug.md`): the model of row 12 trained again with augmentation (random turns, sizes, brightness and noise). Nothing else changed | Found 99 of 197 masses against 102 without it (gained 12, lost 15, p = 0.70). False candidates per patient 1.82 against 1.75. Mass Dice 0.223 against 0.232. Masses the outline mostly misses: 5 of 32 found | **No clear difference**, by the rule written before training. The gap in Dice between seen and hidden patients also stayed about the same (0.398 against 0.416). The idea in row 12, that more variety would fix it, was not supported: this augmentation is too weak or is not the answer. Not tested here: stronger augmentation, more patients (row 14) |
| 14 | 2026-12-28 | Planned study (`paper/plan_more_patients.md`): the model of row 12 trained again with 279 more patients with pancreatic cancer from the PANORAMA dataset. Nothing else changed | Our 197 hidden patients: 107 masses found against 102 (gained 23, lost 18, p = 0.53). 99 new cancer patients: 68 against 36 (gained 35, lost 3, Holm p = 0.0000001). False candidates per patient rose in both groups (1.75 to 2.31, and 0.82 to 1.53). False alarm in 80 people without pancreatic cancer: 46% against 23% | On our patients **no clear difference**. On the new patients it **finds more masses, at the cost of more false candidates**. The model learned patients like the added ones, and that did not carry over to ours. Before training, 96 of the 458 new scans turned out to be stored upside down and were turned over. The safety check of the plan caught it. Exploratory (`mass3d_more_check.py`): with equally many false alarms allowed, the new model still finds about twice as many of the new cancers, and no more of ours. Not tested: longer training with the larger group |

Files: `outputs/train_log_unet_small.csv`, `outputs/val_results_unet_small.csv`, `outputs/threshold_results.csv`, `outputs/train_log_unet_big.csv`, `outputs/val_results_unet_big.csv`, `outputs/train_log_unet_3slice.csv`, `outputs/val_results_unet_3slice.csv`, `outputs/train_log_unet_mass_v1.csv`, `outputs/train_log_unet_mass.csv`, and everything in `outputs/paper/`.

## Folder layout

| Path | Contents |
|---|---|
| `scripts/` | All Python code |
| `outputs/` | Pictures and tables the scripts produce |
| `splits.json` | Which patient is in the training, validation, or test group. Fixed, never reshuffled |
| `data/` | The CT scans. Not uploaded to GitHub |
| `.venv/` | The Python environment. Not uploaded to GitHub |

## Scripts

Run every script from the project folder, not from inside `scripts/`:

```bash
cd ~/pancreaai
source .venv/bin/activate
python scripts/view_scan.py
```

| Script | What it does |
|---|---|
| `check_setup.py` | Confirms PyTorch and MONAI work and a 3D convolution runs on the Mac's GPU |
| `view_scan.py` | Opens one CT scan and draws the doctor's pancreas and tumor outlines. Saves `outputs/first_scan.png` |
| `learn_demo.py` | The smallest possible model: one weight learns the rule "multiply by 3" |
| `make_split.py` | Splits the 281 patients into training (197), validation (42), and test (42). Saves `splits.json` |
| `dataset_stats.py` | Measures pancreas and tumor volume for every patient. Saves `outputs/dataset_stats.csv` |
| `preprocess_demo.py` | Shows one slice before and after preparation: window, normalise, shrink |
| `make_slices.py` | Turns the 3D scans into a 2D slice dataset for training and validation. Saves `data/slices/` |
| `make_slices_3.py` | Same slices as `make_slices.py`, but each example also holds the slice below and the slice above. Saves `data/slices/train3.npz` and `val3.npz` |
| `unet.py` | The 2D U-Net model, written by hand. `width` sets its size: 16 = small, 32 = big. `slices` sets how many CT slices it sees at once: 1 or 3 |
| `train.py` | Trains the U-Net. Run as `python scripts/train.py NAME WIDTH` or, for a 3-slice model, `python scripts/train.py NAME WIDTH 3`. Saves the best model to `models/NAME.pt` and a log to `outputs/train_log_NAME.csv` |
| `show_predictions.py` | Draws the model's outline next to the doctor's on four validation patients |
| `evaluate.py` | Run as `python scripts/evaluate.py NAME WIDTH` (add ` 3` for a 3-slice model). Scores every validation patient in full 3D. Saves `outputs/val_results_NAME.csv` |
| `threshold_test.py` | Experiment 2: scores the model at seven different decision bars |
| `show_failures.py` | Experiment 4: draws the six patients that fail with both models. Saves `outputs/failures.png` |
| `make_slices_mass.py` | Same as `make_slices_3.py`, but the mask keeps pancreas (1) and mass (2) apart. Saves `data/slices/train3m.npz` and `val3m.npz` |
| `train_mass.py` | Experiment 6: trains the mass-aware model. Run as `python scripts/train_mass.py unet_mass` (or add `v1` for the first try) |
| `paper_eval.py` | Scores all four models per patient. Run as `python scripts/paper_eval.py val` or `test`. Saves `outputs/paper/results_GROUP.csv` |
| `paper_stats.py` | Turns those results into the paper's tables and figures in `outputs/paper/` |
| `cv_train_eval.py` | Planned study: trains the small model five times and scores the hidden patients. Run as `python scripts/cv_train_eval.py 1` |
| `cv_stats.py` | Planned study: tables. Run as `python scripts/cv_stats.py 1` |
| `failure_types.py` | Sorts the mostly missed masses by written rules. Run with `test` or `run` |
| `causal_edit.py` | Changes the brightness of the mass and asks the model again. Run with `test` or `run` |
| `causal_stats.py` | Applies the decision rules of the causal plan. Run with `test` or `run` |
| `causal_explore.py` | Exploratory tables, written after the causal result was seen |
| `causal_figures.py` | Draws the failure types, the edited scans and the dose-response curves |
| `make_volumes.py` | Turns each training scan into a 3D volume with slices 2.5 mm apart. Saves `data/volumes/` |
| `train_3d.py` | The 3D study: trains a MONAI 3D U-Net five times and scores the hidden patients. `long` trains for 20,000 steps |
| `cv3d_stats.py` | Applies the rules of `paper/plan_3d.md`. Run with `test`, `run` or `run cv3d_long` |
| `cv3d_explore.py` | Exploratory: why the short 3D run draws too little |
| `cv3d_long_explore.py` | Exploratory: drawn size, shared misses and the 2D against 3D figure for the long run |
| `pack_kaggle.py` | Packs the volumes and scripts for the Kaggle run |
| `train_mass3d.py` | Stages 4 and 5: trains a 3D model that looks only for the mass, on the same five folds. Continues from the last save if it was stopped. Add `aug` for the run with augmentation, or `more` for the run with extra patients |
| `save_outlines.py` | Saves the 2D model's pancreas outline of each hidden patient. Run as `python scripts/save_outlines.py FOLD` |
| `mass3d_stats.py` | Applies the rules of `paper/plan_mass.md`. Run with `test`, `check` or `run` |
| `mass3d_aug_stats.py` | Applies the rules of `paper/plan_mass_aug.md`. Run with `test`, `seen` or `run` |
| `panorama_data.py` | Picks the extra patients of `paper/plan_more_patients.md`, downloads and converts them, and checks that none is already in our dataset. Run with `pick`, `known` or `fetch` |
| `panorama_direction.py` | Finds the PANORAMA scans stored upside down and turns them over. Run with `headers`, `learn`, `judge`, then `turn` |
| `mass3d_more_stats.py` | Applies the rules of `paper/plan_more_patients.md`. Run with `test`, `safe`, `seen` or `run` |
| `mass3d_more_check.py` | Counts the result with more patients again with separate code, and adds exploratory numbers |
| `mass3d_aug_check.py` | Counts the augmentation result again with separate code, and adds exploratory numbers |
| `mass3d_explore.py` | Exploratory: which masses are lost, seen against hidden patients, and the two figures. Run with `fit` first |
| `app.py` | Demo: shows the pancreas outline and the mass candidates on a scan. Run as `streamlit run scripts/app.py`. Needs the dataset and the trained models, which are not in this repository |
| `reproduce.py` | One command that redoes the tables of the planned studies and compares them with the saved ones |

## Dataset

Medical Segmentation Decathlon, Task07 Pancreas: 420 portal-venous CT scans from Memorial Sloan Kettering Cancer Center, with expert masks for pancreas and tumor on 281 of them. Licensed CC-BY-SA 4.0.

The pictures in `outputs/` show slices from this dataset, so they are shared under the same CC-BY-SA 4.0 licence. The scans themselves are not in this repository.

Measured in this project (`outputs/dataset_stats.csv`):

- All 281 labelled patients have a tumor. There are no healthy cases.
- Tumor volume ranges from 413 mm³ to 732,388 mm³. The middle value is 5,778 mm³.
- 110 tumors are smaller than a 2 cm ball (4,189 mm³): 82 in training, 12 in validation, 16 in test.

Download (12.3 GB):

```bash
mkdir -p data
curl -L -C - -o data/Task07_Pancreas.tar https://msd-for-monai.s3-us-west-2.amazonaws.com/Task07_Pancreas.tar
tar -xf data/Task07_Pancreas.tar -C data
```

Citation: Simpson et al., "A large annotated medical image dataset for the development and evaluation of segmentation algorithms", arXiv:1902.09063.

### Extra patients

The study in `paper/plan_more_patients.md` also uses part of the PANORAMA public training set (CC BY-NC 4.0, non-commercial). No PANORAMA scan or picture is in this repository. Citation: Alves et al., "The PANORAMA Study Protocol: Pancreatic Cancer Diagnosis - Radiologists Meet AI", https://doi.org/10.5281/zenodo.10599559. Its 80 scans without pancreatic cancer come from Roth et al., "Data From Pancreas-CT", https://doi.org/10.7937/K9/TCIA.2016.tNB1kqBU.

## Setup

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install torch monai numpy SimpleITK scikit-learn matplotlib streamlit requests
```
