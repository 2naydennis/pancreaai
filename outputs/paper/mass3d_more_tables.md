The mass model with extra patients (new) against without (old). Rules: `paper/plan_more_patients.md`. Extra training patients: 279.

| Planned test | Result | Found, new against old | Gained, lost | p | Holm p |
|---|---|---|---|---|---|
| 1. Our hidden patients (main) | **no clear difference** | 107 against 102 of 197 | 23, 18 | 0.53 | 0.53 |
| 2. New test patients with cancer | **finds more masses, at the cost of more false candidates** | 68 against 36 of 99 | 35, 3 | 6.7e-08 | 1.3e-07 |

| Our hidden patients (main) | Old | New | New minus old [95% CI] |
|---|---|---|---|
| Share of masses found | 0.518 | 0.543 | 0.025 [-0.041, 0.086] |
| False candidates per patient | 1.751 | 2.315 | 0.563 [0.310, 0.822] |
| Mean mass Dice | 0.232 | 0.243 | 0.011 [-0.014, 0.037] |

| New test patients with cancer | Old | New | New minus old [95% CI] |
|---|---|---|---|
| Share of masses found | 0.364 | 0.687 | 0.323 [0.222, 0.424] |
| False candidates per patient | 0.818 | 1.525 | 0.707 [0.404, 1.030] |
| Mean mass Dice | 0.174 | 0.359 | 0.185 [0.133, 0.237] |

Found among the 32 masses the 2D outline mostly misses: old 6, new 6.

| 80 patients without pancreatic cancer | Old | New | New minus old [95% CI] |
|---|---|---|---|
| Share with at least one false alarm | 0.225 [0.138, 0.312] | 0.463 [0.362, 0.575] | 0.237 [0.113, 0.362] |
| False candidates per patient | 0.263 | 0.625 | 0.362 [0.175, 0.562] |

| Mean mass Dice of the same 40 patients | Old | New |
|---|---|---|
| Models that trained on them | 0.623 [0.551, 0.688] | 0.436 [0.358, 0.512] |
| Models that did not | 0.207 [0.141, 0.281] | 0.211 [0.143, 0.284] |
| Gap | 0.416 [0.338, 0.492] | 0.225 [0.154, 0.297] |
