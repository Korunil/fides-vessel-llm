# Unseen capture campaign vs clean split, on the same vessels

Each timed vessel is scored once, by the model trained without its capture campaign (leave-one-campaign-out), and compared with how the clean block splits did on the SAME vessel (mean correctness over the seeds in which it was a test vessel). Differences are unseen-campaign minus clean, in points; 95% CIs by block bootstrap (2000 replicates).

## 1 Vessels held out, by class and campaign

| Class | HJ005 | HQ002 | HQ010_HQ011 | HQ211 | total | in both comparisons |
| --- | --- | --- | --- | --- | --- | --- |
| bulk cargo carrier | 331 | 180 | 409 | 992 | 1912 | 941 |
| container ship | 165 | 31 | 287 | 416 | 899 | 488 |
| fishing boat | 55 | 47 | 84 | 1815 | 2001 | 1101 |
| general cargo ship | 245 | 304 | 102 | 829 | 1480 | 742 |
| ore carrier | 402 | 437 | 393 | 908 | 2140 | 1143 |
| passenger ship | 58 | 55 | 0 | 327 | 440 | 261 |
| **all** | 1256 | 1054 | 1275 | 5287 | 8872 | 4676 |

## 2 Recall per class: unseen campaign vs clean split (same vessels)

| Class | vessels | unseen campaign | clean split | difference (95% CI) |
| --- | --- | --- | --- | --- |
| bulk cargo carrier | 941 | 60.0 | 70.7 | -10.7 (-17.5 to -1.7) |
| container ship | 488 | 98.4 | 98.0 | +0.4 (+0.3 to +0.8) |
| fishing boat | 1101 | 86.0 | 92.4 | -6.4 (-9.1 to -2.0) |
| general cargo ship | 742 | 78.7 | 80.2 | -1.5 (-6.6 to +3.8) |
| ore carrier | 1143 | 91.2 | 85.8 | +5.4 (+2.6 to +8.8) |
| passenger ship | 261 | 70.9 | 74.1 | -3.2 (-12.1 to +4.7) |

\* fewer than 100 vessels: read with care.

| All vessels | vessels | unseen campaign | clean split | difference (95% CI) |
| --- | --- | --- | --- | --- |
| accuracy | 4676 | 81.3 | 84.0 | -2.7 (-4.5 to -0.0) |
| macro recall (each class weighted equally) | 4676 | 80.9 | 83.5 | -2.7 (-4.7 to -0.1) |

## 3 Evidence properties on unseen campaigns (all held-out vessels pooled)

| Measure | value |
| --- | --- |
| accuracy (FIDES) / repair only | 84.3 / 84.9 |
| tier A share; tier A / tier B accuracy | 70.9; 88.8 / 73.5 |
| deletion: cited / matched control (vessels) | 13.5 / 2.5 (6032) |
| operator correction (annotated vessels) | 84.3 -> 84.5 (573) |
