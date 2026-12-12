# Why the 3D model draws too little. Exploratory, written after the 3D result was seen.

| Patients | n | Drawn size / true size, median | Dice at 0.5 / 0.3 / 0.1 | Share of mass inside at 0.5 / 0.3 / 0.1 |
|---|---|---|---|---|
| hidden | 197 | 0.62 | 0.602 / 0.630 / 0.664 | 0.559 / 0.601 / 0.665 |
| trained on | 40 | 0.64 | 0.654 / 0.682 / 0.715 | 0.688 / 0.730 / 0.790 |

The 2D model on the same hidden patients: Dice 0.666, share of mass inside 0.793 (cutoff 0.5).
