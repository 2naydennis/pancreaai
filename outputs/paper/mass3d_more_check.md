The first part checks the planned numbers with separate code. It was written before the result was seen. The second part is exploratory.

- Patients whose result differs from `mass3d_more_patients.csv`: 0 of 376
- msd_hidden: found 107 new, 102 old, of 197, gained 23, lost 18, McNemar p = 0.53. False candidates 1.751 old, 2.315 new
- Of the masses the outline mostly misses: 6 of 32 old, 6 of 32 new. The rest: 96 of 165 old, 101 of 165 new
- test_cancer: found 68 new, 36 old, of 99, gained 35, lost 3, McNemar p = 6.7e-08. False candidates 0.818 old, 1.525 new
- test_no_cancer: false alarm in 18 old, 37 new, of 80. False candidates 0.263 old, 0.625 new

Exploratory:

| msd_hidden, mass size | Old | New |
|---|---|---|
| Under 4.189 cm³ | 41 of 82 | 35 of 82 |
| 4.189 to 20 cm³ | 53 of 95 | 63 of 95 |
| Over 20 cm³ | 8 of 20 | 9 of 20 |

| test_cancer, mass size | Old | New |
|---|---|---|
| Under 4.189 cm³ | 13 of 38 | 20 of 38 |
| 4.189 to 20 cm³ | 18 of 37 | 26 of 37 |
| Over 20 cm³ | 5 of 24 | 22 of 24 |

Share found when both models may make equally many false alarms (added after the result was seen):

| Patients | False alarms allowed | Old | New |
|---|---|---|---|
| msd_hidden | 0.25 false candidates per patient | 0.396 | 0.350 |
| msd_hidden | 0.5 false candidates per patient | 0.457 | 0.442 |
| msd_hidden | 0.75 false candidates per patient | 0.487 | 0.472 |
| test_cancer | 0.25 false candidates per patient | 0.303 | 0.596 |
| test_cancer | 0.5 false candidates per patient | 0.354 | 0.667 |
| test_cancer | 0.75 false candidates per patient | 0.364 | 0.667 |
| test_cancer | an alarm in 10.0% of the patients without cancer | 0.323 | 0.606 |
| test_cancer | an alarm in 22.5% of the patients without cancer | 0.364 | 0.667 |

Of the 40 patients read twice, found when the model had trained on them: 39 old, 34 new. Found when it had not: 20 old, 22 new.
