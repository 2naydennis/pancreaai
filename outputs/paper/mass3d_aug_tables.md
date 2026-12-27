The mass model with augmentation (new) against without (old), 197 hidden patients. Rules: `paper/plan_mass_aug.md`.

**Main result: no clear difference.**

| Planned test | Result | p | Holm p |
|---|---|---|---|
| 1. Masses found, new against old | 99 against 102 (gained 12, lost 15) | 0.7 | 0.7 |
| 2. New model: masses the outline mostly misses against the rest | 5 of 32 against 94 of 165 | 1.4e-05 | 2.8e-05 |

| Estimate | Old | New | New minus old [95% CI] |
|---|---|---|---|
| Share of masses found | 0.518 | 0.503 | -0.015 [-0.066, 0.036] |
| False candidates per patient | 1.751 | 1.817 | 0.066 [-0.157, 0.294] |
| Mean mass Dice | 0.232 | 0.223 | -0.008 [-0.027, 0.010] |
| Found among the masses the outline mostly misses | 6 of 32 | 5 of 32 | |
| Found at up to 0.5 false per patient | 0.457 | 0.457 | |
| Found at up to 1 false per patient | 0.508 | 0.492 | |
| Found at up to 2 false per patient | 0.518 | 0.503 | |

| Memorising: mean mass Dice of the same 40 patients | Old | New |
|---|---|---|
| Models that trained on them | 0.623 [0.551, 0.688] | 0.607 [0.542, 0.667] |
| Models that did not | 0.207 [0.141, 0.281] | 0.208 [0.138, 0.285] |
| Gap | 0.416 [0.338, 0.492] | 0.398 [0.314, 0.480] |
| Found by models that trained on them | 39 | 39 |
