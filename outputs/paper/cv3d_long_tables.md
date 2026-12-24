3D against 2D, the same 197 patients, each scored by a model that did not train on them.

| Result | 3D | 2D | 3D minus 2D [95% CI] |
|---|---|---|---|
| Main: share of mass inside | 0.803 | 0.793 | +0.010 [-0.020, +0.040] |
| Third: share of normal pancreas inside | 0.756 | 0.708 | +0.048 [+0.030, +0.066] |
| Dice | 0.764 | 0.666 | +0.098 [+0.085, +0.111] |

Second: mostly missed by 3D 34, by 2D 32. Missed only by 3D 11, only by 2D 9. Exact McNemar p = 0.8238.

| Fold | Patients | Share of mass inside, 3D minus 2D | Dice, 3D minus 2D |
|---|---|---|---|
| 0 | 40 | +0.020 | +0.142 |
| 1 | 40 | +0.042 | +0.099 |
| 2 | 39 | -0.063 | +0.090 |
| 3 | 39 | -0.005 | +0.072 |
| 4 | 39 | +0.052 | +0.085 |

Verdict by the written rule: **no clear difference**

## Long 3D against short 3D (no rule)

| Result | long | short | long minus short [95% CI] |
|---|---|---|---|
| Main: share of mass inside | 0.803 | 0.559 | +0.244 [+0.202, +0.287] |
| Third: share of normal pancreas inside | 0.756 | 0.513 | +0.243 [+0.221, +0.266] |
| Dice | 0.764 | 0.602 | +0.162 [+0.142, +0.184] |

Second: mostly missed by long 34, by short 81. Missed only by long 1, only by short 48. Exact McNemar p = 0.0000.

| Fold | Patients | Share of mass inside, long minus short | Dice, long minus short |
|---|---|---|---|
| 0 | 40 | +0.151 | +0.087 |
| 1 | 40 | +0.301 | +0.194 |
| 2 | 39 | +0.100 | +0.115 |
| 3 | 39 | +0.329 | +0.244 |
| 4 | 39 | +0.338 | +0.172 |
