Written after the result was seen. The first part checks the planned numbers with separate code. The second part is exploratory.

- Patients whose result differs from `mass3d_aug_patients.csv`: 0 of 197
- Found: 99 new, 102 old, gained 12, lost 15, McNemar p = 0.7
- Found among masses the outline mostly misses: 5 of 32, the rest 94 of 165, Fisher p = 1.4e-05

Exploratory:

- Found by both models: 87. By neither: 83. By at least one: 114
- Change in mass Dice, the 40 patients the models trained on: -0.016 [-0.050, 0.019]
- Change in the gap between seen and hidden: -0.017 [-0.073, 0.039]
- Found among the 40 when hidden: 19 new, 20 old
- Mean training loss from step 5,500 on: 0.427 new, 0.409 old

| Mass size | Old | New |
|---|---|---|
| Under 4.189 cm³ | 41 of 82 | 36 of 82 |
| 4.189 to 20 cm³ | 53 of 95 | 58 of 95 |
| Over 20 cm³ | 8 of 20 | 5 of 20 |
