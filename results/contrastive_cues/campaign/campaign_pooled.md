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
| bulk cargo carrier | 934 | 62.8 | 70.3 | -7.5 (-12.8 to -0.2) |
| container ship | 488 | 94.3 | 98.0 | -3.7 (-11.7 to -1.7) |
| fishing boat | 1107 | 74.3 | 92.5 | -18.2 (-25.0 to -13.6) |
| general cargo ship | 716 | 74.3 | 79.7 | -5.4 (-12.2 to -1.0) |
| ore carrier | 1163 | 89.2 | 86.0 | +3.1 (+0.3 to +6.3) |
| passenger ship | 256 | 72.3 | 73.6 | -1.3 (-18.2 to +14.8) |

\* fewer than 100 vessels: read with care.

| All vessels | vessels | unseen campaign | clean split | difference (95% CI) |
| --- | --- | --- | --- | --- |
| accuracy | 4664 | 77.7 | 84.0 | -6.3 (-8.8 to -4.1) |
| macro recall (each class weighted equally) | 4664 | 77.9 | 83.4 | -5.5 (-9.8 to -2.3) |

## 3 Evidence properties on unseen campaigns (all held-out vessels pooled)

| Measure | value |
| --- | --- |
| accuracy (FIDES) / repair only | 77.6 / 81.0 |
| tier A share; tier A / tier B accuracy | 71.2; 81.9 / 66.9 |
| deletion: cited / matched control (vessels) | 37.2 / 5.4 (5368) |
| operator correction (annotated vessels) | 77.3 -> 66.1 (560) |
