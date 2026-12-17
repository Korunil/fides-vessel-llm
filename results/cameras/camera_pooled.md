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
| bulk cargo carrier | 941 | 69.3 | 74.8 | -5.5 (-9.6 to -0.2) |
| container ship | 488 | 88.9 | 86.8 | +2.2 (+0.0 to +2.7) |
| fishing boat | 1101 | 76.1 | 91.9 | -15.8 (-22.3 to -6.2) |
| general cargo ship | 742 | 81.9 | 77.5 | +4.4 (-0.5 to +11.4) |
| ore carrier | 1143 | 91.5 | 87.3 | +4.2 (+1.9 to +6.9) |
| passenger ship | 261 | 47.5 | 63.1 | -15.6 (-24.6 to -6.3) |

\* fewer than 100 vessels: read with care.

| All vessels | vessels | unseen campaign | clean split | difference (95% CI) |
| --- | --- | --- | --- | --- |
| accuracy | 4676 | 79.2 | 82.9 | -3.7 (-6.1 to -0.4) |
| macro recall (each class weighted equally) | 4676 | 75.9 | 80.2 | -4.4 (-6.8 to -1.3) |

## 3 Evidence properties on unseen campaigns (all held-out vessels pooled)

| Measure | value |
| --- | --- |
| accuracy (FIDES) / repair only | 82.4 / 83.6 |
| tier A share; tier A / tier B accuracy | 78.3; 86.4 / 68.2 |
| deletion: cited / matched control (vessels) | 39.8 / 3.2 (6201) |
| operator correction (annotated vessels) | 80.1 -> 85.3 (573) |
