# 3D mass model. Exploratory, written after the planned result was seen.

| Mass size | Found | Found, outline mostly misses it | Found, the others | Mean Dice | Drawn / true volume, found masses, median |
|---|---|---|---|---|---|
| Small (<4.2 cm³) | 41 of 82 | 0 of 13 | 41 of 69 | 0.204 | 0.76 |
| Medium (4.2 to 20 cm³) | 53 of 95 | 3 of 10 | 50 of 85 | 0.272 | 0.61 |
| Large (>20 cm³) | 8 of 20 | 3 of 9 | 5 of 11 | 0.154 | 0.15 |

- Found by fold: 22 of 40, 20 of 40, 21 of 39, 21 of 39, 18 of 39.
- Not found: 95. Part of the mass was drawn but the overlap was too small: 32. Nothing was drawn inside it: 63, and in 53 of those the probability stayed below 0.1 everywhere in the mass.
- Patients with no candidate at all: 15. Patients with no false candidate: 50.
- False candidates: 345. Centre within 10 mm of the 2D outline: 130. Touching the mass: 26. Median volume 0.50 cm³.
- Outline mostly misses the mass in 3D (long run): found 7 of 34. In both 2D and 3D: 4 of 23. In neither: 93 of 154.
- Found against mass brightness: Spearman 0.06. Against mass minus pancreas brightness: -0.09. Against slice thickness: -0.15.

| The same 40 patients | Model trained on them | Model did not |
|---|---|---|
| Mean mass Dice | 0.623 [0.551, 0.688] | 0.207 [0.141, 0.281] |
| Found | 39 | 20 |
| False candidates per patient | 1.05 | 1.93 |
