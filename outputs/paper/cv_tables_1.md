Cross-validation over the 197 training patients. Planned analysis.

Mean Dice 0.666 [0.646, 0.684], below 0.5: 23 of 197, median pancreas found 0.75, median mass found 0.95

Mostly missed: 32 of 197 (16%, 12 to 22). Of these, 21 had at least half of the normal pancreas found.

| Test | Result | p | Holm p |
|---|---|---|---|
| H1 HU vs share found | rho 0.23 [0.08, 0.36] | 0.0012 | 0.0023 |
| H2 volume vs share found | rho -0.30 [-0.42, -0.16] | 2.3e-05 | 7e-05 |
| H3 large vs small mostly missed | odds ratio 4.34 | 0.012 | 0.012 |

- small <4.189: mostly missed 13 of 82 (16%, 10 to 25), median share 0.99
- medium: mostly missed 10 of 95 (11%, 6 to 18), median share 0.95
- large >20: mostly missed 9 of 20 (45%, 26 to 66), median share 0.51

| Logistic model | Factor | Odds ratio of mostly missed, per SD [95% CI] |
|---|---|---|
| volume + HU | log volume | 1.52 [0.87, 2.36] |
| volume + HU | HU | 0.74 [0.44, 1.17] |
| volume + contrast | log volume | 1.64 [0.97, 2.65] |
| volume + contrast | contrast | 0.64 [0.37, 1.05] |

| Region | Mass at least 95% inside, all | Mass under 50% inside, all | At least 95% inside, mostly missed only | Median region, cm3 |
|---|---|---|---|---|
| box around largest, +0 mm | 159 of 197 (81%, 75 to 86) | 24 of 197 (12%, 8 to 17) | 7 of 32 (22%, 11 to 39) | 660 |
| box around largest, +10 mm | 175 of 197 (89%, 84 to 93) | 15 of 197 (8%, 5 to 12) | 16 of 32 (50%, 34 to 66) | 1288 |
| box around largest, +20 mm | 179 of 197 (91%, 86 to 94) | 6 of 197 (3%, 1 to 6) | 20 of 32 (62%, 45 to 77) | 2146 |
| box around largest, +30 mm | 189 of 197 (96%, 92 to 98) | 5 of 197 (3%, 1 to 6) | 25 of 32 (78%, 61 to 89) | 3380 |
| box around all, +0 mm | 182 of 197 (92%, 88 to 95) | 1 of 197 (1%, 0 to 3) | 21 of 32 (66%, 48 to 80) | 2074 |
| box around all, +10 mm | 194 of 197 (98%, 96 to 99) | 0 of 197 (0%, 0 to 2) | 29 of 32 (91%, 76 to 97) | 3401 |
| box around all, +20 mm | 195 of 197 (99%, 96 to 100) | 0 of 197 (0%, 0 to 2) | 30 of 32 (94%, 80 to 98) | 4793 |
| box around all, +30 mm | 196 of 197 (99%, 97 to 100) | 0 of 197 (0%, 0 to 2) | 31 of 32 (97%, 84 to 99) | 6483 |
| outline grown 0 mm | 101 of 197 (51%, 44 to 58) | 32 of 197 (16%, 12 to 22) | 0 of 32 (0%, 0 to 11) | 90 |
| outline grown 5 mm | 153 of 197 (78%, 71 to 83) | 14 of 197 (7%, 4 to 12) | 4 of 32 (12%, 5 to 28) | 219 |
| outline grown 10 mm | 180 of 197 (91%, 87 to 95) | 11 of 197 (6%, 3 to 10) | 16 of 32 (50%, 34 to 66) | 419 |
| outline grown 20 mm | 188 of 197 (95%, 92 to 98) | 3 of 197 (2%, 1 to 4) | 23 of 32 (72%, 55 to 84) | 1007 |
