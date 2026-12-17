# Confidence intervals and paired tests

5 clean splits (seed0, seed1, seed2, seed3, seed4); test crops only; block bootstrap by capture block, 2000 replicates. Rates and differences in percentage points; AURC as a fraction. Pooled = mean over splits with the interval of that mean (splits share images, so read it together with the per-split intervals).

| Statistic | pooled mean | pooled 95% CI | per split (95% CI) | sign over splits |
| --- | --- | --- | --- | --- |
| acc | 84.2 | 80.5 to 86.3 | 83.2 (76.0 to 88.1); 83.8 (76.0 to 89.1); 84.1 (76.5 to 89.0); 85.1 (78.0 to 89.7); 84.9 (78.1 to 89.4) | 5+ / 0- |
| repair - FIDES | -0.6 | -1.2 to -0.2 | -0.0 (-1.6 to 1.1); -0.7 (-1.9 to 0.4); -1.2 (-2.7 to -0.1); -0.5 (-1.4 to 0.4); -0.6 (-1.8 to 0.3) | 0+ / 5- |
| tier A - tier B | 13.3 | 10.8 to 16.4 | 16.3 (10.1 to 25.3); 13.3 (8.0 to 19.9); 14.4 (9.0 to 20.5); 9.2 (4.4 to 16.5); 13.5 (8.0 to 19.5) | 5+ / 0- |
| tier A share | 76.9 | 75.2 to 78.1 | 81.5 (78.6 to 83.9); 76.2 (72.1 to 78.8); 75.5 (71.1 to 78.1); 75.0 (71.8 to 77.4); 76.4 (72.4 to 78.9) | 5+ / 0- |
| deletion: cited - control | 13.6 | 12.1 to 15.4 | 16.3 (12.9 to 21.6); 14.1 (11.1 to 18.1); 12.9 (9.8 to 16.7); 12.1 (8.8 to 16.0); 12.5 (9.4 to 16.6) | 5+ / 0- |
| ablation: cited - control | 11.6 | 10.1 to 13.0 | 13.6 (10.1 to 17.0); 11.8 (8.3 to 15.2); 11.0 (7.8 to 14.0); 10.9 (7.6 to 14.1); 10.8 (7.4 to 14.0) | 5+ / 0- |
| correction gain | 1.3 | -0.1 to 3.4 | 2.3 (-1.5 to 8.0); 2.8 (-0.8 to 7.9); 2.2 (-1.3 to 7.3); -0.3 (-3.0 to 3.2); -0.3 (-3.0 to 3.5) | 3+ / 2- |
| acc @ 80% coverage | 91.6 | 88.0 to 93.4 | 90.4 (83.2 to 94.5); 91.2 (83.5 to 95.5); 91.4 (83.4 to 95.6); 92.6 (85.9 to 96.1); 92.5 (85.8 to 96.0) | 5+ / 0- |
| AURC | 0.043 | 0.034 to 0.061 | 0.049 (0.030 to 0.086); 0.044 (0.025 to 0.084); 0.043 (0.024 to 0.083); 0.039 (0.022 to 0.074); 0.040 (0.023 to 0.075) | 5+ / 0- |

## Paired tests per split (exact McNemar)

| Split | test crops | blocks | FIDES vs repair only: only FIDES right / only repair right, p | annotated | correction: fixed / broken, p |
| --- | --- | --- | --- | --- | --- |
| seed0 | 4600 | 197 | 192 / 190, p = 0.96 | 300 | 20 / 13, p = 0.3 |
| seed1 | 4599 | 184 | 157 / 126, p = 0.074 | 318 | 19 / 10, p = 0.14 |
| seed2 | 4606 | 188 | 162 / 107, p = 0.00096 | 325 | 16 / 9, p = 0.23 |
| seed3 | 4606 | 186 | 140 / 119, p = 0.21 | 329 | 9 / 10, p = 1 |
| seed4 | 4603 | 183 | 156 / 128, p = 0.11 | 325 | 10 / 11, p = 1 |

McNemar treats crops as independent, which overstates certainty for crops of one block; the block-bootstrap intervals above are the primary measure of uncertainty.
