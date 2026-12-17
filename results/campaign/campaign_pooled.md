# Unseen capture campaign vs clean split, on the same vessels

Each timed vessel is scored once, by the model trained without its capture campaign (leave-one-campaign-out), and compared with how the clean block splits did on the SAME vessel (mean correctness over the seeds in which it was a test vessel). Differences are unseen-campaign minus clean, in points; 95% CIs by block bootstrap (2000 replicates).

## 1 Vessels held out, by class and campaign

| Class | 20170103-0105 | 20170818-0822 | 20171012-1012 | total | in both comparisons |
| --- | --- | --- | --- | --- | --- |
| bulk cargo carrier | 480 | 973 | 95 | 1548 | 934 |
| container ship | 289 | 416 | 31 | 736 | 488 |
| fishing boat | 131 | 1872 | 47 | 2050 | 1107 |
| general cargo ship | 162 | 803 | 304 | 1269 | 716 |
| ore carrier | 646 | 893 | 305 | 1844 | 1163 |
| passenger ship | 46 | 322 | 55 | 423 | 256 |
| **all** | 1754 | 5279 | 837 | 7870 | 4664 |

## 2 Recall per class: unseen campaign vs clean split (same vessels)

| Class | vessels | unseen campaign | clean split | difference (95% CI) |
| --- | --- | --- | --- | --- |
| bulk cargo carrier | 934 | 60.0 | 74.2 | -14.3 (-20.0 to -7.1) |
| container ship | 488 | 81.4 | 86.8 | -5.4 (-6.2 to -5.2) |
| fishing boat | 1107 | 73.3 | 92.8 | -19.5 (-25.0 to -11.7) |
| general cargo ship | 716 | 80.3 | 77.2 | +3.1 (-1.5 to +9.6) |
| ore carrier | 1163 | 91.1 | 87.6 | +3.5 (+0.6 to +5.9) |
| passenger ship | 256 | 68.8 | 62.4 | +6.3 (-6.8 to +19.6) |

\* fewer than 100 vessels: read with care.

| All vessels | vessels | unseen campaign | clean split | difference (95% CI) |
| --- | --- | --- | --- | --- |
| accuracy | 4664 | 76.7 | 83.1 | -6.4 (-8.8 to -2.8) |
| macro recall (each class weighted equally) | 4664 | 75.8 | 80.2 | -4.4 (-7.4 to -0.7) |

## 3 Evidence properties on unseen campaigns (all held-out vessels pooled)

| Measure | value |
| --- | --- |
| accuracy (FIDES) / repair only | 77.1 / 80.8 |
| tier A share; tier A / tier B accuracy | 76.3; 85.0 / 52.0 |
| deletion: cited / matched control (vessels) | 55.4 / 6.6 (5356) |
| operator correction (annotated vessels) | 76.2 -> 81.8 (560) |
