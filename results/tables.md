# Results


## px_aupro, k0=2, kd=0, subset=all (x100, per category)

| category   |   baseline |   baseline+pos |   fusion |   fusion+pos |   linear |   linear+pos |   mlp |   mlp+pos |
|:-----------|-----------:|---------------:|---------:|-------------:|---------:|-------------:|------:|----------:|
| bottle     |       96.5 |           96.5 |     96.5 |         96.5 |     96.6 |         96.5 |  96.6 |      96.6 |
| cable      |       88.8 |           88.8 |     88.7 |         88.7 |     88.8 |         88.8 |  88.7 |      88.7 |
| capsule    |       96.8 |           96.4 |     96.6 |         96.2 |     96.7 |         96.4 |  96.6 |      96.4 |
| carpet     |       97.8 |           97.8 |     97.9 |         97.9 |     98.1 |         98.1 |  98.2 |      98.2 |
| grid       |       96.4 |           96.4 |     96.5 |         96.5 |     96.5 |         96.5 |  95.7 |      95.7 |
| hazelnut   |       97.9 |           97.7 |     98   |         97.8 |     98.1 |         97.9 |  98.1 |      98   |
| leather    |       97.4 |           98.1 |     97.6 |         98.3 |     98.1 |         98.5 |  98.4 |      98.7 |
| metal_nut  |       94.7 |           93.9 |     94.4 |         93.6 |     94.6 |         94   |  94.3 |      93.8 |
| pill       |       96.9 |           96.8 |     96.5 |         96.4 |     96.6 |         96.5 |  96.9 |      96.8 |
| screw      |       91.6 |           91.6 |     90.5 |         90.5 |     90.9 |         90.9 |  81.8 |      81.8 |
| tile       |       87.8 |           88   |     88   |         88.2 |     89.4 |         89.5 |  90.2 |      90.3 |
| toothbrush |       94.7 |           94.6 |     94.9 |         94.7 |     95.2 |         95   |  95.1 |      95   |
| transistor |       66.2 |           66.2 |     64.8 |         64.8 |     65.6 |         65.6 |  65.3 |      65.3 |
| wood       |       93.6 |           93.9 |     93.8 |         94.1 |     94.7 |         94.8 |  95.6 |      95.6 |
| zipper     |       84.9 |           84.9 |     83.1 |         83.1 |     84.6 |         84.6 |  85.1 |      85.1 |


Mean: baseline 92.1, baseline+pos 92.1, fusion 91.9, fusion+pos 91.8, linear 92.3, linear+pos 92.2, mlp 91.8, mlp+pos 91.7


## px_aupro, k0=2, kd=1, subset=all (x100, per category)

| category   |   baseline |   baseline+pos |   fixed_bank |   fixed_bank+pos |   fusion |   fusion+pos |   linear |   linear+pos |   mlp |   mlp+pos |   random_control |
|:-----------|-----------:|---------------:|-------------:|-----------------:|---------:|-------------:|---------:|-------------:|------:|----------:|-----------------:|
| bottle     |       96.6 |           96.6 |         96.4 |             96.5 |     96.3 |         96.3 |     96.2 |         96.2 |  96.5 |      96.5 |             95.3 |
| cable      |       89.1 |           89.1 |         89.4 |             89.4 |     89.4 |         89.4 |     89.6 |         89.6 |  89.5 |      89.5 |             88.7 |
| capsule    |       96.9 |           96.5 |         96.8 |             96.4 |     96.6 |         96.3 |     96.7 |         96.4 |  96.9 |      96.7 |             96.6 |
| carpet     |       97.8 |           97.8 |         97.9 |             97.9 |     98.1 |         98.1 |     98.2 |         98.2 |  98.2 |      98.2 |             97.9 |
| grid       |       96.2 |           96.2 |         96.4 |             96.4 |     96.6 |         96.6 |     96.5 |         96.5 |  95.8 |      95.8 |             96.1 |
| hazelnut   |       97.7 |           97.3 |         97.8 |             97.4 |     97.9 |         97.5 |     98   |         97.7 |  98.1 |      97.9 |             97.4 |
| leather    |       97.3 |           98.1 |         97.5 |             98.2 |     97.7 |         98.3 |     98.1 |         98.4 |  98.4 |      98.6 |             97.1 |
| metal_nut  |       94.1 |           92.5 |         94.4 |             93.1 |     94.2 |         92.8 |     94.4 |         93.3 |  94.2 |      93.3 |             93.6 |
| pill       |       97   |           96.9 |         96.8 |             96.8 |     96.4 |         96.4 |     96.4 |         96.4 |  97   |      96.9 |             96.3 |
| screw      |       91.1 |           91.1 |         92.7 |             92.7 |     92.3 |         92.3 |     92.7 |         92.7 |  89.1 |      89.1 |             88   |
| tile       |       88   |           88.3 |         88.3 |             88.6 |     88.7 |         88.9 |     89.9 |         90   |  90.6 |      90.7 |             87.6 |
| toothbrush |       94.7 |           94.6 |         94.8 |             94.7 |     94.9 |         94.8 |     95.3 |         95.1 |  95.3 |      95.2 |             94.7 |
| transistor |       66.7 |           66.7 |         73.7 |             73.7 |     72.4 |         72.4 |     72.3 |         72.3 |  70.3 |      70.3 |             67.6 |
| wood       |       94.2 |           94.4 |         94.5 |             94.8 |     94.8 |         94.9 |     95.3 |         95.4 |  96.1 |      96.1 |             94   |
| zipper     |       84.3 |           84.3 |         90.6 |             90.6 |     91.1 |         91.1 |     91.3 |         91.3 |  91.6 |      91.6 |             84.6 |


Mean: baseline 92.1, baseline+pos 92.0, fixed_bank 93.2, fixed_bank+pos 93.1, fusion 93.2, fusion+pos 93.1, linear 93.4, linear+pos 93.3, mlp 93.2, mlp+pos 93.1, random_control 91.7


## px_aupro, k0=2, kd=1, subset=seen (x100, per category)

| category   |   baseline |   baseline+pos |   fixed_bank |   fixed_bank+pos |   fusion |   fusion+pos |   linear |   linear+pos |   mlp |   mlp+pos |   random_control |
|:-----------|-----------:|---------------:|-------------:|-----------------:|---------:|-------------:|---------:|-------------:|------:|----------:|-----------------:|
| bottle     |       97.9 |           97.8 |         98.2 |             98.2 |     98.2 |         98.1 |     98.1 |         98.1 |  98.2 |      98.1 |             97.1 |
| cable      |       90.6 |           90.6 |         93.2 |             93.2 |     93.8 |         93.8 |     93.4 |         93.4 |  93.4 |      93.4 |             90.1 |
| capsule    |       97.4 |           97   |         97.5 |             97.1 |     97.3 |         97   |     97.4 |         97.1 |  97.5 |      97.3 |             97.2 |
| carpet     |       99.2 |           99.2 |         99.3 |             99.3 |     99.3 |         99.3 |     99.4 |         99.4 |  99.4 |      99.4 |             99.2 |
| grid       |       98.1 |           98.1 |         98.4 |             98.4 |     98.5 |         98.5 |     98.5 |         98.5 |  98.3 |      98.3 |             97.8 |
| hazelnut   |       98.5 |           98.3 |         98.8 |             98.7 |     98.9 |         98.7 |     99   |         98.9 |  99.1 |      99   |             98.1 |
| leather    |       98.8 |           99.2 |         99   |             99.3 |     99.1 |         99.4 |     99.2 |         99.4 |  99.4 |      99.5 |             98.7 |
| metal_nut  |       93.9 |           92   |         96.7 |             95.9 |     96.9 |         96.2 |     96.9 |         96.4 |  96.9 |      96.5 |             93.2 |
| pill       |       96.5 |           96.4 |         98.1 |             98   |     98.1 |         98   |     98.1 |         98   |  98.2 |      98.2 |             95.6 |
| screw      |       92.4 |           92.4 |         96.7 |             96.7 |     96.6 |         96.6 |     97.2 |         97.2 |  95.3 |      95.3 |             89.2 |
| tile       |       97.3 |           97.3 |         97.6 |             97.6 |     97.7 |         97.7 |     97.8 |         97.8 |  97.9 |      97.9 |             97.1 |
| toothbrush |       94.7 |           94.6 |         94.8 |             94.7 |     94.9 |         94.8 |     95.3 |         95.1 |  95.3 |      95.2 |             94.7 |
| transistor |       68.9 |           68.9 |         86   |             86   |     85.4 |         85.4 |     84.9 |         84.9 |  82.1 |      82.1 |             70.2 |
| wood       |       97.8 |           97.8 |         98.2 |             98.2 |     98.3 |         98.3 |     98.4 |         98.4 |  98.5 |      98.5 |             97.6 |
| zipper     |       88.9 |           88.9 |         97   |             97   |     97.6 |         97.6 |     97.6 |         97.6 |  97.7 |      97.7 |             88.8 |


Mean: baseline 94.1, baseline+pos 93.9, fixed_bank 96.6, fixed_bank+pos 96.5, fusion 96.7, fusion+pos 96.6, linear 96.7, linear+pos 96.7, mlp 96.5, mlp+pos 96.4, random_control 93.6


## px_aupro, k0=2, kd=1, subset=heldout (x100, per category)

| category   |   baseline |   baseline+pos |   fixed_bank |   fixed_bank+pos |   fusion |   fusion+pos |   linear |   linear+pos |   mlp |   mlp+pos |   random_control |
|:-----------|-----------:|---------------:|-------------:|-----------------:|---------:|-------------:|---------:|-------------:|------:|----------:|-----------------:|
| bottle     |       96.9 |           96.9 |         96.5 |             96.6 |     96.4 |         96.4 |     96.3 |         96.3 |  96.6 |      96.6 |             95.5 |
| cable      |       89.2 |           89.2 |         89.4 |             89.4 |     89.2 |         89.2 |     89.4 |         89.4 |  89.3 |      89.3 |             88.9 |
| capsule    |       96.9 |           96.5 |         96.8 |             96.4 |     96.6 |         96.3 |     96.7 |         96.4 |  96.9 |      96.7 |             96.7 |
| carpet     |       98   |           98   |         98   |             98   |     98.2 |         98.2 |     98.3 |         98.3 |  98.3 |      98.3 |             98   |
| grid       |       96.5 |           96.5 |         96.6 |             96.6 |     96.7 |         96.7 |     96.7 |         96.7 |  96   |      96   |             96.4 |
| hazelnut   |       97.9 |           97.5 |         97.9 |             97.4 |     98   |         97.5 |     98.1 |         97.7 |  98.2 |      98   |             97.7 |
| leather    |       97.5 |           98.2 |         97.7 |             98.3 |     97.8 |         98.4 |     98.1 |         98.5 |  98.5 |      98.7 |             97.3 |
| metal_nut  |       94.1 |           92.4 |         93.9 |             92.3 |     93.6 |         91.9 |     93.8 |         92.5 |  93.5 |      92.4 |             93.6 |
| pill       |       97   |           96.9 |         96.7 |             96.7 |     96.3 |         96.3 |     96.3 |         96.2 |  96.9 |      96.8 |             96.3 |
| screw      |       91.2 |           91.2 |         92   |             92   |     91.5 |         91.5 |     91.9 |         91.9 |  88   |      88   |             88.1 |
| tile       |       89.1 |           89.3 |         89.2 |             89.4 |     89.5 |         89.6 |     90.6 |         90.7 |  91.3 |      91.4 |             88.7 |
| transistor |       67.1 |           67.1 |         71.4 |             71.4 |     69.9 |         69.9 |     69.6 |         69.6 |  67.5 |      67.5 |             68.5 |
| wood       |       94.5 |           94.7 |         94.7 |             94.9 |     94.9 |         95.1 |     95.5 |         95.5 |  96.2 |      96.3 |             94.3 |
| zipper     |       84.5 |           84.5 |         90.3 |             90.3 |     90.6 |         90.6 |     90.9 |         90.9 |  91.2 |      91.2 |             84.8 |


Mean: baseline 92.2, baseline+pos 92.1, fixed_bank 92.9, fixed_bank+pos 92.8, fusion 92.8, fusion+pos 92.7, linear 93.0, linear+pos 92.9, mlp 92.8, mlp+pos 92.7, random_control 91.8


## Comparisons (subset = all, deltas x100)

| primary   | metric    |   k0 |   kd | subset   | method         | ref        |   n_categories |   mean_delta |   median_delta |   ci_low |   ci_high |   wins |   losses |     p_value |    p_holm |
|:----------|:----------|-----:|-----:|:---------|:---------------|:-----------|---------------:|-------------:|---------------:|---------:|----------:|-------:|---------:|------------:|----------:|
| True      | px_aupro  |    2 |    1 | all      | linear         | fixed_bank |             15 |         0.18 |           0.12 |    -0.13 |      0.49 |      9 |        6 | 0.187622    | 0.187622  |
| False     | img_ap    |    2 |    0 | all      | fusion         | baseline   |             15 |        -0.07 |           0    |    -0.2  |      0.03 |      5 |        7 | 0.432768    | 1         |
| False     | img_ap    |    2 |    0 | all      | linear         | fusion     |             15 |        -0    |           0.02 |    -0.29 |      0.19 |     10 |        3 | 0.151956    | 1         |
| False     | img_ap    |    2 |    0 | all      | linear         | baseline   |             15 |        -0.07 |           0    |    -0.48 |      0.21 |      7 |        6 | 0.700703    | 1         |
| False     | img_ap    |    2 |    0 | all      | mlp            | baseline   |             15 |        -1.36 |           0    |    -4.41 |      0.25 |      6 |        4 | 0.798859    | 1         |
| False     | img_ap    |    2 |    0 | all      | mlp            | linear     |             15 |        -1.29 |           0    |    -3.93 |      0.06 |      7 |        6 | 0.972125    | 1         |
| False     | img_ap    |    2 |    0 | all      | baseline+pos   | baseline   |             15 |        -0.13 |           0    |    -0.36 |     -0.01 |      2 |        6 | 0.0687036   | 1         |
| False     | img_ap    |    2 |    0 | all      | fusion+pos     | fusion     |             15 |        -0.15 |           0    |    -0.38 |     -0.01 |      2 |        6 | 0.123485    | 1         |
| False     | img_ap    |    2 |    0 | all      | linear+pos     | linear     |             15 |        -0.12 |           0    |    -0.3  |     -0.01 |      2 |        6 | 0.0687036   | 1         |
| False     | img_ap    |    2 |    0 | all      | mlp+pos        | mlp        |             15 |        -0.11 |           0    |    -0.26 |     -0.01 |      2 |        6 | 0.0687036   | 1         |
| False     | img_ap    |    2 |    0 | all      | mlp+pos        | baseline   |             15 |        -1.47 |          -0    |    -4.51 |      0.13 |      5 |        8 | 0.463071    | 1         |
| False     | img_ap    |    2 |    1 | all      | linear         | fixed_bank |             15 |        -0.05 |           0    |    -0.36 |      0.15 |      7 |        5 | 0.432768    | 1         |
| False     | img_ap    |    2 |    1 | all      | fusion         | fixed_bank |             15 |        -0.02 |           0    |    -0.08 |      0.04 |      6 |        6 | 0.694887    | 1         |
| False     | img_ap    |    2 |    1 | all      | fusion         | baseline   |             15 |         0.17 |           0.02 |     0.02 |      0.38 |      9 |        4 | 0.0546239   | 1         |
| False     | img_ap    |    2 |    1 | all      | linear         | fusion     |             15 |        -0.03 |           0.01 |    -0.28 |      0.12 |     10 |        3 | 0.100525    | 1         |
| False     | img_ap    |    2 |    1 | all      | mlp            | fixed_bank |             15 |        -0.91 |           0    |    -2.97 |      0.17 |      7 |        6 | 0.463071    | 1         |
| False     | img_ap    |    2 |    1 | all      | linear         | baseline   |             15 |         0.14 |           0.01 |    -0    |      0.33 |      9 |        3 | 0.059739    | 1         |
| False     | img_ap    |    2 |    1 | all      | mlp            | baseline   |             15 |        -0.72 |           0.01 |    -2.61 |      0.31 |      8 |        5 | 0.172955    | 1         |
| False     | img_ap    |    2 |    1 | all      | fixed_bank     | baseline   |             15 |         0.19 |           0.03 |     0.04 |      0.43 |     10 |        3 | 0.0107468   | 1         |
| False     | img_ap    |    2 |    1 | all      | random_control | baseline   |             15 |        -0.05 |           0    |    -0.2  |      0.04 |      6 |        6 | 0.813945    | 1         |
| False     | img_ap    |    2 |    1 | all      | mlp            | linear     |             15 |        -0.86 |           0    |    -2.62 |      0.04 |      6 |        7 | 0.916512    | 1         |
| False     | img_ap    |    2 |    1 | all      | baseline+pos   | baseline   |             15 |        -0.16 |           0    |    -0.38 |     -0.02 |      0 |        7 | 0.0179605   | 1         |
| False     | img_ap    |    2 |    1 | all      | fixed_bank+pos | fixed_bank |             15 |        -0.15 |          -0.02 |    -0.38 |     -0.02 |      0 |        8 | 0.0117187   | 1         |
| False     | img_ap    |    2 |    1 | all      | fusion+pos     | fusion     |             15 |        -0.16 |          -0.02 |    -0.38 |     -0.02 |      0 |        8 | 0.0117187   | 1         |
| False     | img_ap    |    2 |    1 | all      | linear+pos     | linear     |             15 |        -0.11 |          -0.01 |    -0.27 |     -0.01 |      0 |        8 | 0.0117187   | 1         |
| False     | img_ap    |    2 |    1 | all      | mlp+pos        | mlp        |             15 |        -0.09 |          -0    |    -0.23 |     -0.01 |      0 |        8 | 0.0117187   | 1         |
| False     | img_ap    |    2 |    1 | all      | mlp+pos        | fixed_bank |             15 |        -1    |           0    |    -3.05 |      0.08 |      6 |        7 | 0.600179    | 1         |
| False     | img_ap    |    2 |    1 | all      | mlp+pos        | baseline   |             15 |        -0.81 |           0    |    -2.68 |      0.22 |      7 |        6 | 0.972125    | 1         |
| False     | img_ap    |    2 |    1 | all      | fixed_bank+pos | baseline   |             15 |         0.04 |           0    |    -0.24 |      0.34 |      6 |        6 | 0.813945    | 1         |
| False     | img_auroc |    2 |    0 | all      | fusion         | baseline   |             15 |        -0.09 |           0    |    -0.26 |      0.06 |      5 |        7 | 0.388186    | 1         |
| False     | img_auroc |    2 |    0 | all      | linear         | fusion     |             15 |         0.2  |           0.07 |    -0.12 |      0.5  |     10 |        3 | 0.100525    | 1         |
| False     | img_auroc |    2 |    0 | all      | linear         | baseline   |             15 |         0.1  |           0    |    -0.31 |      0.48 |      7 |        5 | 0.694887    | 1         |
| False     | img_auroc |    2 |    0 | all      | mlp            | baseline   |             15 |        -0.63 |           0    |    -2.75 |      0.64 |      6 |        4 | 0.646462    | 1         |
| False     | img_auroc |    2 |    0 | all      | mlp            | linear     |             15 |        -0.73 |           0    |    -2.44 |      0.2  |      7 |        5 | 0.753684    | 1         |
| False     | img_auroc |    2 |    0 | all      | baseline+pos   | baseline   |             15 |        -0.38 |           0    |    -1.02 |     -0.01 |      2 |        6 | 0.0928919   | 1         |
| False     | img_auroc |    2 |    0 | all      | fusion+pos     | fusion     |             15 |        -0.41 |           0    |    -1.09 |     -0.02 |      2 |        6 | 0.123485    | 1         |
| False     | img_auroc |    2 |    0 | all      | linear+pos     | linear     |             15 |        -0.36 |           0    |    -0.94 |     -0.01 |      2 |        6 | 0.0928919   | 1         |
| False     | img_auroc |    2 |    0 | all      | mlp+pos        | mlp        |             15 |        -0.33 |           0    |    -0.82 |     -0.02 |      2 |        6 | 0.123485    | 1         |
| False     | img_auroc |    2 |    0 | all      | mlp+pos        | baseline   |             15 |        -0.96 |          -0.01 |    -3.05 |      0.3  |      5 |        8 | 0.649644    | 1         |
| False     | img_auroc |    2 |    1 | all      | linear         | fixed_bank |             15 |         0.07 |           0    |    -0.27 |      0.36 |      7 |        5 | 0.432768    | 1         |
| False     | img_auroc |    2 |    1 | all      | fusion         | fixed_bank |             15 |        -0.02 |           0    |    -0.14 |      0.09 |      6 |        6 | 0.813945    | 1         |
| False     | img_auroc |    2 |    1 | all      | fusion         | baseline   |             15 |         0.27 |           0.04 |     0.06 |      0.53 |      9 |        4 | 0.0546239   | 1         |
| False     | img_auroc |    2 |    1 | all      | linear         | fusion     |             15 |         0.09 |           0.04 |    -0.17 |      0.29 |     10 |        3 | 0.100525    | 1         |
| False     | img_auroc |    2 |    1 | all      | mlp            | fixed_bank |             15 |        -0.42 |           0    |    -1.83 |      0.41 |      8 |        5 | 0.310897    | 1         |
| False     | img_auroc |    2 |    1 | all      | linear         | baseline   |             15 |         0.35 |           0.04 |     0.01 |      0.74 |      9 |        4 | 0.0546239   | 1         |
| False     | img_auroc |    2 |    1 | all      | mlp            | baseline   |             15 |        -0.14 |           0.08 |    -1.52 |      0.75 |      9 |        4 | 0.100525    | 1         |
| False     | img_auroc |    2 |    1 | all      | fixed_bank     | baseline   |             15 |         0.28 |           0.1  |     0.12 |      0.48 |     10 |        2 | 0.00474177  | 1         |
| False     | img_auroc |    2 |    1 | all      | random_control | baseline   |             15 |        -0.17 |           0    |    -0.55 |      0.04 |      5 |        6 | 0.593712    | 1         |
| False     | img_auroc |    2 |    1 | all      | mlp            | linear     |             15 |        -0.49 |           0    |    -1.58 |      0.1  |      7 |        6 | 0.649644    | 1         |
| False     | img_auroc |    2 |    1 | all      | baseline+pos   | baseline   |             15 |        -0.43 |          -0    |    -1.06 |     -0.06 |      0 |        8 | 0.0117187   | 1         |
| False     | img_auroc |    2 |    1 | all      | fixed_bank+pos | fixed_bank |             15 |        -0.45 |          -0.05 |    -1.1  |     -0.07 |      0 |        8 | 0.0117187   | 1         |
| False     | img_auroc |    2 |    1 | all      | fusion+pos     | fusion     |             15 |        -0.47 |          -0.06 |    -1.14 |     -0.08 |      0 |        8 | 0.0117187   | 1         |
| False     | img_auroc |    2 |    1 | all      | linear+pos     | linear     |             15 |        -0.34 |          -0.03 |    -0.86 |     -0.04 |      0 |        8 | 0.0117187   | 1         |
| False     | img_auroc |    2 |    1 | all      | mlp+pos        | mlp        |             15 |        -0.29 |          -0.01 |    -0.75 |     -0.02 |      0 |        8 | 0.0117187   | 1         |
| False     | img_auroc |    2 |    1 | all      | mlp+pos        | fixed_bank |             15 |        -0.71 |           0    |    -2.13 |      0.15 |      7 |        6 | 0.700703    | 1         |
| False     | img_auroc |    2 |    1 | all      | mlp+pos        | baseline   |             15 |        -0.43 |           0    |    -1.78 |      0.43 |      7 |        6 | 0.972125    | 1         |
| False     | img_auroc |    2 |    1 | all      | fixed_bank+pos | baseline   |             15 |        -0.16 |           0    |    -0.81 |      0.29 |      6 |        7 | 0.916512    | 1         |
| False     | img_f1max |    2 |    0 | all      | fusion         | baseline   |             15 |        -0.12 |          -0.01 |    -0.22 |     -0.03 |      2 |        8 | 0.0468533   | 1         |
| False     | img_f1max |    2 |    0 | all      | linear         | fusion     |             15 |         0.06 |           0    |    -0.3  |      0.42 |      7 |        4 | 0.476907    | 1         |
| False     | img_f1max |    2 |    0 | all      | linear         | baseline   |             15 |        -0.06 |           0    |    -0.44 |      0.27 |      5 |        6 | 0.722108    | 1         |
| False     | img_f1max |    2 |    0 | all      | mlp            | baseline   |             15 |        -0.58 |           0    |    -2.3  |      0.5  |      4 |        5 | 0.767097    | 1         |
| False     | img_f1max |    2 |    0 | all      | mlp            | linear     |             15 |        -0.52 |           0    |    -1.88 |      0.3  |      6 |        5 | 0.789675    | 1         |
| False     | img_f1max |    2 |    0 | all      | baseline+pos   | baseline   |             15 |        -0.13 |           0    |    -0.24 |     -0.03 |      2 |        6 | 0.04995     | 1         |
| False     | img_f1max |    2 |    0 | all      | fusion+pos     | fusion     |             15 |        -0.14 |           0    |    -0.27 |     -0.04 |      2 |        6 | 0.0356919   | 1         |
| False     | img_f1max |    2 |    0 | all      | linear+pos     | linear     |             15 |        -0.1  |          -0.01 |    -0.16 |     -0.04 |      0 |        8 | 0.0117187   | 1         |
| False     | img_f1max |    2 |    0 | all      | mlp+pos        | mlp        |             15 |        -0.07 |           0    |    -0.15 |     -0    |      1 |        6 | 0.0909689   | 1         |
| False     | img_f1max |    2 |    0 | all      | mlp+pos        | baseline   |             15 |        -0.65 |          -0.01 |    -2.37 |      0.47 |      3 |        8 | 0.247746    | 1         |
| False     | img_f1max |    2 |    1 | all      | linear         | fixed_bank |             15 |        -0.1  |           0    |    -0.49 |      0.17 |      6 |        6 | 0.875329    | 1         |
| False     | img_f1max |    2 |    1 | all      | fusion         | fixed_bank |             15 |        -0.07 |           0    |    -0.15 |      0.01 |      3 |        7 | 0.0926007   | 1         |
| False     | img_f1max |    2 |    1 | all      | fusion         | baseline   |             15 |         0.21 |           0.07 |     0.07 |      0.38 |      8 |        4 | 0.0341705   | 1         |
| False     | img_f1max |    2 |    1 | all      | linear         | fusion     |             15 |        -0.03 |           0.05 |    -0.38 |      0.22 |      9 |        4 | 0.196051    | 1         |
| False     | img_f1max |    2 |    1 | all      | mlp            | fixed_bank |             15 |        -0.49 |           0    |    -1.76 |      0.28 |      7 |        5 | 0.937473    | 1         |
| False     | img_f1max |    2 |    1 | all      | linear         | baseline   |             15 |         0.18 |           0.03 |    -0.09 |      0.45 |      9 |        3 | 0.0994809   | 1         |
| False     | img_f1max |    2 |    1 | all      | mlp            | baseline   |             15 |        -0.2  |           0.07 |    -1.37 |      0.54 |      8 |        4 | 0.209427    | 1         |
| False     | img_f1max |    2 |    1 | all      | fixed_bank     | baseline   |             15 |         0.28 |           0.26 |     0.14 |      0.47 |     11 |        1 | 0.00287341  | 1         |
| False     | img_f1max |    2 |    1 | all      | random_control | baseline   |             15 |        -0.06 |           0    |    -0.27 |      0.1  |      7 |        5 | 0.63787     | 1         |
| False     | img_f1max |    2 |    1 | all      | mlp            | linear     |             15 |        -0.38 |           0    |    -1.29 |      0.14 |      7 |        4 | 1           | 1         |
| False     | img_f1max |    2 |    1 | all      | baseline+pos   | baseline   |             15 |        -0.23 |           0    |    -0.43 |     -0.07 |      0 |        7 | 0.0179605   | 1         |
| False     | img_f1max |    2 |    1 | all      | fixed_bank+pos | fixed_bank |             15 |        -0.27 |          -0.19 |    -0.45 |     -0.12 |      0 |        8 | 0.0117187   | 1         |
| False     | img_f1max |    2 |    1 | all      | fusion+pos     | fusion     |             15 |        -0.29 |          -0.26 |    -0.48 |     -0.13 |      0 |        8 | 0.0117187   | 1         |
| False     | img_f1max |    2 |    1 | all      | linear+pos     | linear     |             15 |        -0.2  |           0    |    -0.32 |     -0.08 |      0 |        7 | 0.0179605   | 1         |
| False     | img_f1max |    2 |    1 | all      | mlp+pos        | mlp        |             15 |        -0.15 |          -0.13 |    -0.24 |     -0.07 |      0 |        8 | 0.0117187   | 1         |
| False     | img_f1max |    2 |    1 | all      | mlp+pos        | fixed_bank |             15 |        -0.64 |          -0.08 |    -1.9  |      0.12 |      5 |        8 | 0.172955    | 1         |
| False     | img_f1max |    2 |    1 | all      | mlp+pos        | baseline   |             15 |        -0.36 |           0    |    -1.5  |      0.38 |      7 |        6 | 0.972125    | 1         |
| False     | img_f1max |    2 |    1 | all      | fixed_bank+pos | baseline   |             15 |         0.01 |           0    |    -0.24 |      0.28 |      6 |        6 | 0.694887    | 1         |
| False     | px_ap     |    2 |    0 | all      | fusion         | baseline   |             15 |        -0.24 |          -0.02 |    -0.68 |      0.18 |      6 |        9 | 0.421204    | 1         |
| False     | px_ap     |    2 |    0 | all      | linear         | fusion     |             15 |         0.13 |           0.11 |    -0.74 |      1.04 |      8 |        7 | 0.803955    | 1         |
| False     | px_ap     |    2 |    0 | all      | linear         | baseline   |             15 |        -0.1  |          -0.09 |    -1.25 |      1.08 |      7 |        8 | 1           | 1         |
| False     | px_ap     |    2 |    0 | all      | mlp            | baseline   |             15 |        -1.24 |          -0.79 |    -3.6  |      1.07 |      5 |       10 | 0.302795    | 1         |
| False     | px_ap     |    2 |    0 | all      | mlp            | linear     |             15 |        -1.13 |          -0.92 |    -2.53 |      0.22 |      5 |       10 | 0.151428    | 1         |
| False     | px_ap     |    2 |    0 | all      | baseline+pos   | baseline   |             15 |        -0.68 |           0    |    -1.99 |      0.64 |      2 |        7 | 0.213524    | 1         |
| False     | px_ap     |    2 |    0 | all      | fusion+pos     | fusion     |             15 |        -0.73 |           0    |    -2.03 |      0.57 |      2 |        7 | 0.138641    | 1         |
| False     | px_ap     |    2 |    0 | all      | linear+pos     | linear     |             15 |        -0.63 |           0    |    -1.68 |      0.39 |      2 |        7 | 0.138641    | 1         |
| False     | px_ap     |    2 |    0 | all      | mlp+pos        | mlp        |             15 |        -0.57 |           0    |    -1.45 |      0.22 |      2 |        7 | 0.138641    | 1         |
| False     | px_ap     |    2 |    0 | all      | mlp+pos        | baseline   |             15 |        -1.81 |          -0.82 |    -4.58 |      1.07 |      5 |       10 | 0.207764    | 1         |
| False     | px_ap     |    2 |    1 | all      | linear         | fixed_bank |             15 |         0.01 |          -0.29 |    -1.13 |      1.19 |      5 |       10 | 0.719727    | 1         |
| False     | px_ap     |    2 |    1 | all      | fusion         | fixed_bank |             15 |         0.23 |          -0.09 |    -0.29 |      0.83 |      7 |        8 | 0.678772    | 1         |
| False     | px_ap     |    2 |    1 | all      | fusion         | baseline   |             15 |         1.34 |           0.78 |     0.14 |      2.81 |     10 |        5 | 0.072998    | 1         |
| False     | px_ap     |    2 |    1 | all      | linear         | fusion     |             15 |        -0.22 |          -0.23 |    -0.9  |      0.5  |      6 |        9 | 0.524475    | 1         |
| False     | px_ap     |    2 |    1 | all      | mlp            | fixed_bank |             15 |        -0.94 |          -0.88 |    -3.47 |      1.43 |      6 |        9 | 0.561401    | 1         |
| False     | px_ap     |    2 |    1 | all      | linear         | baseline   |             15 |         1.12 |           0.29 |    -0.54 |      3.02 |      9 |        6 | 0.359131    | 1         |
| False     | px_ap     |    2 |    1 | all      | mlp            | baseline   |             15 |         0.17 |          -0.34 |    -2.7  |      3.09 |      6 |        9 | 0.890381    | 1         |
| False     | px_ap     |    2 |    1 | all      | fixed_bank     | baseline   |             15 |         1.11 |           0.53 |     0.29 |      2.11 |     13 |        2 | 0.0102539   | 1         |
| False     | px_ap     |    2 |    1 | all      | random_control | baseline   |             15 |        -0.66 |          -0.46 |    -1.07 |     -0.33 |      2 |       13 | 0.00152588  | 0.642395  |
| False     | px_ap     |    2 |    1 | all      | mlp            | linear     |             15 |        -0.95 |          -0.63 |    -2.46 |      0.39 |      6 |        9 | 0.359131    | 1         |
| False     | px_ap     |    2 |    1 | all      | baseline+pos   | baseline   |             15 |        -0.87 |           0    |    -2.28 |      0.55 |      2 |        7 | 0.138641    | 1         |
| False     | px_ap     |    2 |    1 | all      | fixed_bank+pos | fixed_bank |             15 |        -0.8  |           0    |    -2.14 |      0.52 |      2 |        7 | 0.173071    | 1         |
| False     | px_ap     |    2 |    1 | all      | fusion+pos     | fusion     |             15 |        -0.82 |           0    |    -2.12 |      0.46 |      2 |        7 | 0.173071    | 1         |
| False     | px_ap     |    2 |    1 | all      | linear+pos     | linear     |             15 |        -0.71 |           0    |    -1.79 |      0.29 |      2 |        7 | 0.109745    | 1         |
| False     | px_ap     |    2 |    1 | all      | mlp+pos        | mlp        |             15 |        -0.68 |           0    |    -1.6  |      0.12 |      3 |        6 | 0.109745    | 1         |
| False     | px_ap     |    2 |    1 | all      | mlp+pos        | fixed_bank |             15 |        -1.62 |          -1.47 |    -4.55 |      1.26 |      6 |        9 | 0.330261    | 1         |
| False     | px_ap     |    2 |    1 | all      | mlp+pos        | baseline   |             15 |        -0.51 |          -1.19 |    -3.76 |      2.8  |      6 |        9 | 0.719727    | 1         |
| False     | px_ap     |    2 |    1 | all      | fixed_bank+pos | baseline   |             15 |         0.31 |           0.28 |    -1.26 |      1.91 |      9 |        6 | 0.719727    | 1         |
| False     | px_aupro  |    2 |    0 | all      | fusion         | baseline   |             15 |        -0.27 |           0.02 |    -0.61 |      0.01 |      8 |        7 | 0.421204    | 1         |
| False     | px_aupro  |    2 |    0 | all      | linear         | fusion     |             15 |         0.44 |           0.22 |     0.23 |      0.7  |     15 |        0 | 6.10352e-05 | 0.0272827 |
| False     | px_aupro  |    2 |    0 | all      | linear         | baseline   |             15 |         0.17 |           0.13 |    -0.11 |      0.48 |      8 |        7 | 0.454285    | 1         |
| False     | px_aupro  |    2 |    0 | all      | mlp            | baseline   |             15 |        -0.35 |           0.13 |    -1.9  |      0.67 |      8 |        7 | 0.638672    | 1         |
| False     | px_aupro  |    2 |    0 | all      | mlp            | linear     |             15 |        -0.52 |           0    |    -1.84 |      0.26 |      8 |        7 | 0.977966    | 1         |
| False     | px_aupro  |    2 |    0 | all      | baseline+pos   | baseline   |             15 |        -0.01 |           0    |    -0.18 |      0.15 |      4 |        5 | 0.858955    | 1         |
| False     | px_aupro  |    2 |    0 | all      | fusion+pos     | fusion     |             15 |        -0.04 |           0    |    -0.2  |      0.1  |      3 |        6 | 0.51467     | 1         |
| False     | px_aupro  |    2 |    0 | all      | linear+pos     | linear     |             15 |        -0.05 |           0    |    -0.16 |      0.05 |      3 |        6 | 0.260393    | 1         |
| False     | px_aupro  |    2 |    0 | all      | mlp+pos        | mlp        |             15 |        -0.05 |           0    |    -0.13 |      0.02 |      3 |        6 | 0.260393    | 1         |
| False     | px_aupro  |    2 |    0 | all      | mlp+pos        | baseline   |             15 |        -0.4  |           0.08 |    -1.96 |      0.65 |      8 |        7 | 0.977966    | 1         |
| False     | px_aupro  |    2 |    1 | all      | fusion         | fixed_bank |             15 |        -0.06 |           0.05 |    -0.29 |      0.13 |      8 |        7 | 0.977966    | 1         |
| False     | px_aupro  |    2 |    1 | all      | fusion         | baseline   |             15 |         1.04 |           0.27 |     0.15 |      2.24 |     12 |        3 | 0.0301514   | 1         |
| False     | px_aupro  |    2 |    1 | all      | linear         | fusion     |             15 |         0.24 |           0.21 |     0.11 |      0.4  |     11 |        4 | 0.00262451  | 1         |
| False     | px_aupro  |    2 |    1 | all      | mlp            | fixed_bank |             15 |        -0.04 |           0.13 |    -0.88 |      0.67 |     11 |        4 | 0.359131    | 1         |
| False     | px_aupro  |    2 |    1 | all      | linear         | baseline   |             15 |         1.28 |           0.47 |     0.37 |      2.46 |     12 |        3 | 0.00836182  | 1         |
| False     | px_aupro  |    2 |    1 | all      | mlp            | baseline   |             15 |         1.07 |           0.4  |     0.12 |      2.22 |     11 |        4 | 0.0479126   | 1         |
| False     | px_aupro  |    2 |    1 | all      | fixed_bank     | baseline   |             15 |         1.1  |           0.23 |     0.16 |      2.37 |     12 |        3 | 0.00537109  | 1         |
| False     | px_aupro  |    2 |    1 | all      | random_control | baseline   |             15 |        -0.41 |          -0.25 |    -0.88 |     -0.04 |      3 |       12 | 0.0353394   | 1         |
| False     | px_aupro  |    2 |    1 | all      | mlp            | linear     |             15 |        -0.22 |           0.12 |    -0.86 |      0.26 |     10 |        5 | 0.638672    | 1         |
| False     | px_aupro  |    2 |    1 | all      | baseline+pos   | baseline   |             15 |        -0.09 |           0    |    -0.36 |      0.13 |      4 |        5 | 0.593955    | 1         |
| False     | px_aupro  |    2 |    1 | all      | fixed_bank+pos | fixed_bank |             15 |        -0.07 |           0    |    -0.31 |      0.12 |      4 |        5 | 0.767097    | 1         |
| False     | px_aupro  |    2 |    1 | all      | fusion+pos     | fusion     |             15 |        -0.09 |           0    |    -0.32 |      0.08 |      4 |        5 | 0.678402    | 1         |
| False     | px_aupro  |    2 |    1 | all      | linear+pos     | linear     |             15 |        -0.08 |           0    |    -0.26 |      0.05 |      4 |        5 | 0.441268    | 1         |
| False     | px_aupro  |    2 |    1 | all      | mlp+pos        | mlp        |             15 |        -0.08 |           0    |    -0.22 |      0.02 |      4 |        5 | 0.260393    | 1         |
| False     | px_aupro  |    2 |    1 | all      | mlp+pos        | fixed_bank |             15 |        -0.12 |           0.06 |    -0.96 |      0.62 |     10 |        5 | 0.678772    | 1         |
| False     | px_aupro  |    2 |    1 | all      | mlp+pos        | baseline   |             15 |         0.99 |           0.37 |    -0    |      2.18 |      9 |        6 | 0.168823    | 1         |
| False     | px_aupro  |    2 |    1 | all      | fixed_bank+pos | baseline   |             15 |         1.03 |           0.22 |     0.03 |      2.32 |      9 |        6 | 0.151428    | 1         |
| False     | px_auroc  |    2 |    0 | all      | fusion         | baseline   |             15 |        -0.45 |          -0.04 |    -0.9  |     -0.1  |      6 |        9 | 0.072998    | 1         |
| False     | px_auroc  |    2 |    0 | all      | linear         | fusion     |             15 |         0.1  |           0.04 |    -0.03 |      0.26 |      9 |        6 | 0.229309    | 1         |
| False     | px_auroc  |    2 |    0 | all      | linear         | baseline   |             15 |        -0.35 |          -0.01 |    -0.79 |     -0    |      6 |        9 | 0.302795    | 1         |
| False     | px_auroc  |    2 |    0 | all      | mlp            | baseline   |             15 |        -1.11 |          -0.07 |    -2.48 |     -0.06 |      6 |        9 | 0.187622    | 1         |
| False     | px_auroc  |    2 |    0 | all      | mlp            | linear     |             15 |        -0.76 |          -0.02 |    -1.9  |      0.01 |      6 |        9 | 0.25238     | 1         |
| False     | px_auroc  |    2 |    0 | all      | baseline+pos   | baseline   |             15 |        -0.04 |           0    |    -0.13 |      0.03 |      3 |        6 | 0.260393    | 1         |
| False     | px_auroc  |    2 |    0 | all      | fusion+pos     | fusion     |             15 |        -0.05 |           0    |    -0.14 |      0.02 |      3 |        6 | 0.173071    | 1         |
| False     | px_auroc  |    2 |    0 | all      | linear+pos     | linear     |             15 |        -0.04 |           0    |    -0.12 |      0.01 |      2 |        7 | 0.138641    | 1         |
| False     | px_auroc  |    2 |    0 | all      | mlp+pos        | mlp        |             15 |        -0.03 |           0    |    -0.1  |      0.02 |      2 |        7 | 0.374259    | 1         |
| False     | px_auroc  |    2 |    0 | all      | mlp+pos        | baseline   |             15 |        -1.14 |          -0.09 |    -2.5  |     -0.09 |      5 |       10 | 0.151428    | 1         |
| False     | px_auroc  |    2 |    1 | all      | linear         | fixed_bank |             15 |        -0.23 |           0    |    -0.66 |      0.06 |      8 |        7 | 0.638672    | 1         |
| False     | px_auroc  |    2 |    1 | all      | fusion         | fixed_bank |             15 |        -0.19 |          -0    |    -0.47 |     -0.01 |      7 |        8 | 0.25238     | 1         |
| False     | px_auroc  |    2 |    1 | all      | fusion         | baseline   |             15 |        -0    |           0.08 |    -0.67 |      0.64 |     11 |        4 | 0.454285    | 1         |
| False     | px_auroc  |    2 |    1 | all      | linear         | fusion     |             15 |        -0.03 |           0.01 |    -0.2  |      0.08 |      8 |        7 | 0.890381    | 1         |
| False     | px_auroc  |    2 |    1 | all      | mlp            | fixed_bank |             15 |        -0.76 |          -0.02 |    -1.85 |      0.04 |      5 |       10 | 0.25238     | 1         |
| False     | px_auroc  |    2 |    1 | all      | linear         | baseline   |             15 |        -0.03 |           0.06 |    -0.87 |      0.68 |     11 |        4 | 0.389404    | 1         |
| False     | px_auroc  |    2 |    1 | all      | mlp            | baseline   |             15 |        -0.57 |          -0.01 |    -2    |      0.54 |      6 |        9 | 0.599487    | 1         |
| False     | px_auroc  |    2 |    1 | all      | fixed_bank     | baseline   |             15 |         0.19 |           0.05 |    -0.24 |      0.71 |     11 |        4 | 0.187622    | 1         |
| False     | px_auroc  |    2 |    1 | all      | random_control | baseline   |             15 |        -0.34 |          -0.19 |    -0.58 |     -0.16 |      2 |       13 | 0.000610352 | 0.26123   |
| False     | px_auroc  |    2 |    1 | all      | mlp            | linear     |             15 |        -0.53 |          -0.01 |    -1.26 |      0.02 |      6 |        9 | 0.276855    | 1         |
| False     | px_auroc  |    2 |    1 | all      | baseline+pos   | baseline   |             15 |        -0.09 |           0    |    -0.28 |      0.03 |      3 |        6 | 0.173071    | 1         |
| False     | px_auroc  |    2 |    1 | all      | fixed_bank+pos | fixed_bank |             15 |        -0.07 |           0    |    -0.21 |      0.02 |      3 |        6 | 0.173071    | 1         |
| False     | px_auroc  |    2 |    1 | all      | fusion+pos     | fusion     |             15 |        -0.08 |           0    |    -0.22 |      0.02 |      2 |        7 | 0.109745    | 1         |
| False     | px_auroc  |    2 |    1 | all      | linear+pos     | linear     |             15 |        -0.06 |          -0    |    -0.18 |      0.01 |      1 |        8 | 0.085831    | 1         |
| False     | px_auroc  |    2 |    1 | all      | mlp+pos        | mlp        |             15 |        -0.06 |          -0.02 |    -0.17 |      0.01 |      1 |        8 | 0.085831    | 1         |
| False     | px_auroc  |    2 |    1 | all      | mlp+pos        | fixed_bank |             15 |        -0.82 |          -0.08 |    -1.93 |      0    |      5 |       10 | 0.276855    | 1         |
| False     | px_auroc  |    2 |    1 | all      | mlp+pos        | baseline   |             15 |        -0.63 |          -0.06 |    -2.06 |      0.48 |      6 |        9 | 0.599487    | 1         |
| False     | px_auroc  |    2 |    1 | all      | fixed_bank+pos | baseline   |             15 |         0.12 |           0.05 |    -0.31 |      0.65 |      8 |        7 | 0.678772    | 1         |
| False     | px_f1max  |    2 |    0 | all      | fusion         | baseline   |             15 |        -0.08 |           0.03 |    -0.4  |      0.21 |      8 |        7 | 1           | 1         |
| False     | px_f1max  |    2 |    0 | all      | linear         | fusion     |             15 |        -0.04 |          -0.33 |    -0.57 |      0.49 |      6 |        9 | 0.803955    | 1         |
| False     | px_f1max  |    2 |    0 | all      | linear         | baseline   |             15 |        -0.12 |          -0.47 |    -0.79 |      0.53 |      7 |        8 | 0.803955    | 1         |
| False     | px_f1max  |    2 |    0 | all      | mlp            | baseline   |             15 |        -0.67 |          -0.94 |    -2.32 |      0.95 |      6 |        9 | 0.638672    | 1         |
| False     | px_f1max  |    2 |    0 | all      | mlp            | linear     |             15 |        -0.55 |          -0.46 |    -1.6  |      0.6  |      5 |       10 | 0.187622    | 1         |
| False     | px_f1max  |    2 |    0 | all      | baseline+pos   | baseline   |             15 |        -0.25 |           0    |    -1.27 |      0.98 |      3 |        6 | 0.260393    | 1         |
| False     | px_f1max  |    2 |    0 | all      | fusion+pos     | fusion     |             15 |        -0.33 |           0    |    -1.33 |      0.88 |      3 |        6 | 0.213524    | 1         |
| False     | px_f1max  |    2 |    0 | all      | linear+pos     | linear     |             15 |        -0.38 |           0    |    -1.19 |      0.5  |      2 |        7 | 0.109745    | 1         |
| False     | px_f1max  |    2 |    0 | all      | mlp+pos        | mlp        |             15 |        -0.47 |           0    |    -1.06 |      0.02 |      3 |        6 | 0.138641    | 1         |
| False     | px_f1max  |    2 |    0 | all      | mlp+pos        | baseline   |             15 |        -1.14 |          -1.31 |    -3.05 |      0.82 |      6 |        9 | 0.302795    | 1         |
| False     | px_f1max  |    2 |    1 | all      | linear         | fixed_bank |             15 |         0.1  |          -0.36 |    -0.65 |      0.85 |      7 |        8 | 0.977966    | 1         |
| False     | px_f1max  |    2 |    1 | all      | fusion         | fixed_bank |             15 |         0.26 |           0.12 |    -0.22 |      0.86 |     10 |        5 | 0.421204    | 1         |
| False     | px_f1max  |    2 |    1 | all      | fusion         | baseline   |             15 |         1.19 |           0.53 |     0.34 |      2.39 |     12 |        3 | 0.0150757   | 1         |
| False     | px_f1max  |    2 |    1 | all      | linear         | fusion     |             15 |        -0.17 |          -0.41 |    -0.6  |      0.3  |      6 |        9 | 0.389404    | 1         |
| False     | px_f1max  |    2 |    1 | all      | mlp            | fixed_bank |             15 |        -0.51 |          -0.75 |    -2.47 |      1.33 |      5 |       10 | 0.599487    | 1         |
| False     | px_f1max  |    2 |    1 | all      | linear         | baseline   |             15 |         1.02 |           0.21 |    -0.03 |      2.28 |     10 |        5 | 0.151428    | 1         |
| False     | px_f1max  |    2 |    1 | all      | mlp            | baseline   |             15 |         0.41 |          -0.4  |    -1.72 |      2.56 |      6 |        9 | 0.977966    | 1         |
| False     | px_f1max  |    2 |    1 | all      | fixed_bank     | baseline   |             15 |         0.93 |           0.44 |     0.36 |      1.63 |     14 |        1 | 0.000427246 | 0.183289  |
| False     | px_f1max  |    2 |    1 | all      | random_control | baseline   |             15 |        -0.44 |          -0.41 |    -0.66 |     -0.22 |      1 |       14 | 0.00115967  | 0.491699  |
| False     | px_f1max  |    2 |    1 | all      | mlp            | linear     |             15 |        -0.61 |          -0.43 |    -1.89 |      0.57 |      5 |       10 | 0.330261    | 1         |
| False     | px_f1max  |    2 |    1 | all      | baseline+pos   | baseline   |             15 |        -0.43 |           0    |    -1.62 |      0.86 |      3 |        6 | 0.213524    | 1         |
| False     | px_f1max  |    2 |    1 | all      | fixed_bank+pos | fixed_bank |             15 |        -0.41 |           0    |    -1.48 |      0.77 |      3 |        6 | 0.213524    | 1         |
| False     | px_f1max  |    2 |    1 | all      | fusion+pos     | fusion     |             15 |        -0.45 |           0    |    -1.48 |      0.69 |      3 |        6 | 0.213524    | 1         |
| False     | px_f1max  |    2 |    1 | all      | linear+pos     | linear     |             15 |        -0.49 |           0    |    -1.3  |      0.3  |      2 |        7 | 0.109745    | 1         |
| False     | px_f1max  |    2 |    1 | all      | mlp+pos        | mlp        |             15 |        -0.56 |           0    |    -1.2  |     -0.04 |      3 |        6 | 0.085831    | 1         |
| False     | px_f1max  |    2 |    1 | all      | mlp+pos        | fixed_bank |             15 |        -1.07 |          -0.87 |    -3.31 |      1.07 |      6 |        9 | 0.359131    | 1         |
| False     | px_f1max  |    2 |    1 | all      | mlp+pos        | baseline   |             15 |        -0.14 |          -0.57 |    -2.49 |      2.3  |      6 |        9 | 0.761536    | 1         |
| False     | px_f1max  |    2 |    1 | all      | fixed_bank+pos | baseline   |             15 |         0.52 |           0.3  |    -0.64 |      1.83 |      9 |        6 | 0.719727    | 1         |