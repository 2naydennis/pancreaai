## Table 1. Outline score (Dice) per patient

| Group | Model | Mean Dice [95% CI] | Median | Patients below 0.5 | Median pancreas found | Median mass found | Masses mostly missed (<50% found) |
|---|---|---|---|---|---|---|---|
| val (n=42) | 2D U-Net (small) | 0.639 [0.588, 0.688] | 0.654 | 7 | 0.70 | 0.92 | 8 |
| val (n=42) | 2D U-Net (big) | 0.633 [0.573, 0.686] | 0.695 | 7 | 0.73 | 0.98 | 9 |
| val (n=42) | 3-slice U-Net | 0.657 [0.608, 0.701] | 0.682 | 5 | 0.72 | 0.95 | 10 |
| val (n=42) | 3-slice U-Net, mass-aware | 0.589 [0.520, 0.648] | 0.661 | 8 | 0.65 | 0.80 | 12 |
| test (n=42) | 2D U-Net (small) | 0.642 [0.591, 0.689] | 0.707 | 9 | 0.68 | 0.97 | 11 |
| test (n=42) | 2D U-Net (big) | 0.628 [0.575, 0.677] | 0.672 | 9 | 0.68 | 0.99 | 11 |
| test (n=42) | 3-slice U-Net | 0.641 [0.592, 0.687] | 0.694 | 8 | 0.69 | 0.96 | 13 |
| test (n=42) | 3-slice U-Net, mass-aware | 0.614 [0.556, 0.668] | 0.664 | 8 | 0.69 | 0.88 | 11 |
| both (n=84) | 2D U-Net (small) | 0.640 [0.605, 0.674] | 0.678 | 16 | 0.69 | 0.95 | 19 |
| both (n=84) | 2D U-Net (big) | 0.631 [0.592, 0.667] | 0.683 | 16 | 0.70 | 0.99 | 20 |
| both (n=84) | 3-slice U-Net | 0.649 [0.614, 0.681] | 0.689 | 13 | 0.70 | 0.95 | 23 |
| both (n=84) | 3-slice U-Net, mass-aware | 0.601 [0.557, 0.644] | 0.661 | 16 | 0.67 | 0.83 | 23 |

## Table 2. Share of the mass inside the outline, by mass size (val + test)

| Mass size | Patients | 2D U-Net (small) | 2D U-Net (big) | 3-slice U-Net | 3-slice U-Net, mass-aware |
|---|---|---|---|---|---|
| smaller than a 2 cm ball (<4.2 cm3) | 28 | 0.99 | 1.00 | 0.98 | 0.96 |
| medium (4.2 to 20 cm3) | 50 | 0.92 | 0.94 | 0.95 | 0.79 |
| large (>20 cm3) | 6 | 0.20 | 0.28 | 0.20 | 0.09 |

Values are medians.

## Table 3. Spearman correlation with the share of the mass found (val + test, n=84)

| Model | with mass volume | with mass brightness (HU) |
|---|---|---|
| 2D U-Net (small) | rho = -0.34 (p = 0.0013) | rho = 0.48 (p = 0.0000) |
| 2D U-Net (big) | rho = -0.38 (p = 0.0003) | rho = 0.48 (p = 0.0000) |
| 3-slice U-Net | rho = -0.33 (p = 0.0019) | rho = 0.45 (p = 0.0000) |
| 3-slice U-Net, mass-aware | rho = -0.28 (p = 0.0107) | rho = 0.36 (p = 0.0007) |

## Table 4. Paired comparisons (Wilcoxon signed-rank test, two-sided)

| Group | Comparison | Measure | Mean difference [95% CI] | Better / worse patients | p |
|---|---|---|---|---|---|
| val | 3-slice U-Net vs 2D U-Net (small) | dice | +0.018 [+0.002, +0.035] | 17 / 10 | 0.0916 |
| val | 3-slice U-Net, mass-aware vs 3-slice U-Net | dice | -0.068 [-0.103, -0.039] | 6 / 33 | 0.0000 |
| val | 3-slice U-Net, mass-aware vs 3-slice U-Net | mass_found | -0.099 [-0.164, -0.039] | 6 / 22 | 0.0023 |
| val | 3-slice U-Net, mass-aware vs 3-slice U-Net | pancreas_found | -0.059 [-0.092, -0.028] | 9 / 26 | 0.0007 |
| test | 3-slice U-Net vs 2D U-Net (small) | dice | -0.001 [-0.019, +0.019] | 14 / 18 | 0.7029 |
| test | 3-slice U-Net, mass-aware vs 3-slice U-Net | dice | -0.027 [-0.053, -0.001] | 12 / 22 | 0.0560 |
| test | 3-slice U-Net, mass-aware vs 3-slice U-Net | mass_found | -0.029 [-0.091, +0.036] | 9 / 13 | 0.3090 |
| test | 3-slice U-Net, mass-aware vs 3-slice U-Net | pancreas_found | -0.024 [-0.061, +0.010] | 13 / 21 | 0.1158 |
| both | 3-slice U-Net vs 2D U-Net (small) | dice | +0.009 [-0.004, +0.022] | 31 / 28 | 0.3833 |
| both | 3-slice U-Net, mass-aware vs 3-slice U-Net | dice | -0.048 [-0.070, -0.028] | 18 / 55 | 0.0000 |
| both | 3-slice U-Net, mass-aware vs 3-slice U-Net | mass_found | -0.064 [-0.109, -0.020] | 15 / 35 | 0.0022 |
| both | 3-slice U-Net, mass-aware vs 3-slice U-Net | pancreas_found | -0.042 [-0.066, -0.018] | 22 / 47 | 0.0005 |

Mass-alone Dice of the mass-aware model: val mean 0.198, test mean 0.204, median (both) 0.076.

## Table 5. Masses mostly missed (<50% found), by mass size (val + test)

| Mass size | 2D U-Net (small) | 2D U-Net (big) | 3-slice U-Net | 3-slice U-Net, mass-aware |
|---|---|---|---|---|
| smaller than a 2 cm ball (<4.2 cm3) | 5 of 28 | 6 of 28 | 5 of 28 | 4 of 28 |
| medium (4.2 to 20 cm3) | 9 of 50 | 11 of 50 | 13 of 50 | 14 of 50 |
| large (>20 cm3) | 5 of 6 | 3 of 6 | 5 of 6 | 5 of 6 |

## Table 6. Spearman correlation with the share of the mass found, per group

| Group | Model | with mass volume | with mass brightness (HU) |
|---|---|---|---|
| val | 2D U-Net (small) | rho = -0.59 (p = 0.0000) | rho = 0.51 (p = 0.0006) |
| val | 2D U-Net (big) | rho = -0.62 (p = 0.0000) | rho = 0.55 (p = 0.0002) |
| val | 3-slice U-Net | rho = -0.60 (p = 0.0000) | rho = 0.42 (p = 0.0053) |
| val | 3-slice U-Net, mass-aware | rho = -0.44 (p = 0.0039) | rho = 0.29 (p = 0.0650) |
| test | 2D U-Net (small) | rho = -0.15 (p = 0.3578) | rho = 0.47 (p = 0.0015) |
| test | 2D U-Net (big) | rho = -0.16 (p = 0.3089) | rho = 0.43 (p = 0.0049) |
| test | 3-slice U-Net | rho = -0.06 (p = 0.7292) | rho = 0.49 (p = 0.0009) |
| test | 3-slice U-Net, mass-aware | rho = -0.12 (p = 0.4413) | rho = 0.42 (p = 0.0053) |

Small model: 19 of 84 masses mostly missed. In 9 of them at least half of the normal pancreas was found.

Small model, masses below 40 HU: 9 of 19 mostly missed. Other masses: 10 of 65. The 40 HU line was picked after seeing the data.
