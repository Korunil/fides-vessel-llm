# Confidence intervals and paired tests

5 clean splits (seed0, seed1, seed2, seed3, seed4); test crops only; block bootstrap by capture block, 2000 replicates. Rates and differences in percentage points; AURC as a fraction. Pooled = mean over splits with the interval of that mean (splits share images, so read it together with the per-split intervals).

| Statistic | pooled mean | pooled 95% CI | per split (95% CI) | sign over splits |
| --- | --- | --- | --- | --- |
| acc | 83.3 | 80.6 to 84.7 | 82.7 (76.9 to 86.2); 82.7 (76.5 to 86.5); 82.3 (76.4 to 86.0); 84.7 (80.0 to 87.4); 83.9 (79.5 to 86.7) | 5+ / 0- |
| repair - FIDES | 2.1 | 1.2 to 2.6 | 2.0 (0.1 to 3.3); 1.9 (0.4 to 2.9); 2.1 (0.5 to 3.2); 1.9 (0.1 to 3.1); 2.3 (0.4 to 3.6) | 5+ / 0- |
| tier A - tier B | 11.4 | 8.6 to 13.8 | 14.8 (9.6 to 21.9); 12.4 (6.9 to 18.5); 14.6 (9.2 to 21.1); 6.3 (0.1 to 10.8); 8.8 (1.6 to 13.6) | 5+ / 0- |
| tier A share | 80.9 | 79.6 to 82.0 | 80.2 (77.0 to 82.4); 80.1 (77.2 to 82.4); 81.3 (78.5 to 83.3); 81.1 (78.5 to 84.0); 81.7 (78.7 to 84.4) | 5+ / 0- |
| deletion: cited - control | 35.3 | 31.8 to 37.3 | 28.2 (22.2 to 32.3); 29.8 (22.5 to 34.6); 32.5 (24.2 to 38.4); 42.3 (35.0 to 46.9); 43.6 (36.4 to 48.1) | 5+ / 0- |
| ablation: cited - control | 18.0 | 14.9 to 20.0 | 12.8 (8.3 to 16.0); 13.8 (9.0 to 17.1); 16.8 (10.3 to 21.6); 23.2 (15.5 to 28.6); 23.6 (15.3 to 29.6) | 5+ / 0- |
| correction gain | 5.2 | 3.3 to 7.1 | 8.3 (3.1 to 12.9); 6.3 (1.6 to 10.2); 8.0 (3.9 to 13.9); 1.5 (-2.0 to 4.1); 1.8 (-0.8 to 6.1) | 5+ / 0- |
| acc @ 80% coverage | 90.4 | 87.7 to 91.8 | 90.3 (84.3 to 93.6); 90.4 (84.3 to 93.7); 89.9 (84.1 to 93.2); 90.7 (85.9 to 93.7); 90.6 (85.9 to 93.6) | 5+ / 0- |
| AURC | 0.049 | 0.041 to 0.062 | 0.048 (0.033 to 0.077); 0.049 (0.032 to 0.079); 0.049 (0.034 to 0.077); 0.048 (0.032 to 0.074); 0.049 (0.033 to 0.074) | 5+ / 0- |
| occluded - not occluded (within class) | -13.6 | -15.9 to -10.9 | -14.0 (-19.6 to -7.5); -13.2 (-18.7 to -7.0); -12.8 (-18.0 to -7.0); -14.2 (-19.6 to -7.8); -13.7 (-19.1 to -7.8) | 0+ / 5- |
| low contrast - not (within class) | -24.3 | -31.0 to -17.9 | -25.6 (-39.5 to -13.3); -26.6 (-41.9 to -14.7); -23.7 (-38.4 to -11.1); -23.3 (-40.6 to -6.7); -22.3 (-37.3 to -2.9) | 0+ / 5- |

## Paired tests per split (exact McNemar)

| Split | test crops | blocks | FIDES vs repair only: only FIDES right / only repair right, p | annotated | correction: fixed / broken, p |
| --- | --- | --- | --- | --- | --- |
| seed0 | 4600 | 197 | 73 / 164, p = 3.3e-09 | 300 | 31 / 6, p = 4.1e-05 |
| seed1 | 4599 | 184 | 69 / 158, p = 3.3e-09 | 318 | 29 / 9, p = 0.0017 |
| seed2 | 4606 | 188 | 81 / 179, p = 1.1e-09 | 325 | 32 / 6, p = 2.4e-05 |
| seed3 | 4606 | 186 | 99 / 187, p = 2.2e-07 | 329 | 18 / 13, p = 0.47 |
| seed4 | 4603 | 183 | 98 / 204, p = 1e-09 | 325 | 20 / 14, p = 0.39 |

McNemar treats crops as independent, which overstates certainty for crops of one block; the block-bootstrap intervals above are the primary measure of uncertainty.
