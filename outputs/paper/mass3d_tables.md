The 3D mass model on 197 patients, each scored by a model that did not train on them. Rules: `paper/plan_mass.md`.

| Planned test | Result | p | Holm p |
|---|---|---|---|
| 1. Found: masses the outline mostly misses against the rest | 6 of 32 (19%) against 96 of 165 (58%) | 3.9e-05 | 0.00012 |
| 2. Found: small masses against the rest | 41 of 82 (50%) against 61 of 115 (53%) | 0.77 | 0.77 |
| 3. Best candidate hits: near the outline against whole scan | 93 against 89 of 197 (gained 6, lost 2) | 0.29 | 0.58 |

| Estimate [95% CI] | Whole scan | Within 10 mm of the outline |
|---|---|---|
| Share of masses found | 0.518 [0.447, 0.589] | 0.508 [0.437, 0.579] |
| Best candidate hits | 0.452 [0.381, 0.523] | 0.472 [0.401, 0.543] |
| False candidates per patient | 1.751 [1.528, 1.990] | 0.660 [0.548, 0.777] |
| Found at up to 0.5 false per patient | 0.457 | 0.497 |
| Found at up to 1 false per patient | 0.508 | 0.508 |
| Found at up to 2 false per patient | 0.518 | 0.508 |

| Stage 5: outline and volume | Result |
|---|---|
| Mass Dice, all patients | 0.232 [0.199, 0.266] |
| Mass Dice, found masses (102) | 0.424 [0.389, 0.459] |
| Volume, found masses: Spearman with the true volume | 0.54 |
| Volume, found masses: drawn / true, median | 0.615 [0.506, 0.730] |
| Volume, found masses: within 30% of the true volume | 0.225 [0.147, 0.304] |
