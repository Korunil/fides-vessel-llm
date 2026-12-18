# Step 46 - selective review, wrong edits and citation shares (annotated test vessels; residual held fixed)

Pooled over the runs of each variant (vessel-runs), with mean ± SD over runs in brackets where useful.

## FIDES (5 runs, 1597 annotated test vessel-runs)

Before correction: 82.1% (82.0 ± 2.5). Tier B answers: 17.1% of these vessels; below the 80%-coverage threshold: 17.8%.

| Vessels reviewed | edit | share reviewed | accuracy after | gain (points) | errors fixed / correct answers broken | cues edited per reviewed vessel | gain per 100 reviewed vessels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | full | 100.0% | 87.2% | +5.1 | 130 / 48 | 12.8 | 5.1 |
| all | misread | 100.0% | 85.9% | +3.8 | 110 / 49 | 1.5 | 3.8 |
| tierB | full | 17.1% | 83.3% | +1.3 | 39 / 19 | 12.5 | 7.3 |
| tierB | misread | 17.1% | 82.5% | +0.4 | 25 / 18 | 2.0 | 2.6 |
| lowconf | full | 17.8% | 84.7% | +2.6 | 75 / 33 | 11.8 | 14.8 |
| lowconf | misread | 17.8% | 83.8% | +1.8 | 63 / 35 | 1.8 | 9.9 |
| tierB+low | full | 25.2% | 84.9% | +2.8 | 82 / 37 | 12.1 | 11.2 |
| tierB+low | misread | 25.2% | 84.0% | +1.9 | 69 / 38 | 1.9 | 7.7 |

Wrong edits (all vessels reviewed, full edits; each decidable cue set to the opposite of its annotation with probability p; mean of 200 draws, 5th percentile in brackets):

| p | accuracy after | gain (points) |
| --- | --- | --- |
| 0 | 87.2% | +5.1 |
| 0.05 | 81.9% (79.5%) | -0.2 |
| 0.10 | 76.5% (73.5%) | -5.6 |
| 0.15 | 71.5% (68.2%) | -10.6 |
| 0.20 | 66.5% (62.7%) | -15.6 |

Citations on these vessels: 2374; supported 83.4%, absent 11.0%, not visible 5.6%; absent among decidable citations, A / (P + A): 11.7%.

## LLM cues, DINOv2-only residual (5 runs, 1597 annotated test vessel-runs)

Before correction: 83.0% (83.0 ± 3.5). Tier B answers: 17.0% of these vessels; below the 80%-coverage threshold: 18.3%.

| Vessels reviewed | edit | share reviewed | accuracy after | gain (points) | errors fixed / correct answers broken | cues edited per reviewed vessel | gain per 100 reviewed vessels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | full | 100.0% | 86.3% | +3.3 | 107 / 54 | 12.8 | 3.3 |
| all | misread | 100.0% | 87.2% | +4.1 | 104 / 38 | 1.5 | 4.1 |
| tierB | full | 17.0% | 83.3% | +0.3 | 18 / 14 | 12.5 | 1.5 |
| tierB | misread | 17.0% | 83.5% | +0.4 | 21 / 14 | 2.0 | 2.6 |
| lowconf | full | 18.3% | 86.7% | +3.6 | 88 / 30 | 12.0 | 19.8 |
| lowconf | misread | 18.3% | 87.8% | +4.8 | 87 / 11 | 1.8 | 25.9 |
| tierB+low | full | 27.1% | 86.1% | +3.1 | 88 / 39 | 12.4 | 11.3 |
| tierB+low | misread | 27.1% | 87.2% | +4.2 | 88 / 21 | 1.9 | 15.5 |

Wrong edits (all vessels reviewed, full edits; each decidable cue set to the opposite of its annotation with probability p; mean of 200 draws, 5th percentile in brackets):

| p | accuracy after | gain (points) |
| --- | --- | --- |
| 0 | 86.3% | +3.3 |
| 0.05 | 81.7% (79.4%) | -1.3 |
| 0.10 | 76.8% (73.8%) | -6.3 |
| 0.15 | 71.9% (68.7%) | -11.2 |
| 0.20 | 66.8% (63.2%) | -16.2 |

Citations on these vessels: 2394; supported 83.2%, absent 11.5%, not visible 5.3%; absent among decidable citations, A / (P + A): 12.1%.

## Contrastive cues, full residual (5 runs, 1597 annotated test vessel-runs)

Before correction: 84.8% (84.7 ± 2.5). Tier B answers: 21.8% of these vessels; below the 80%-coverage threshold: 19.2%.

| Vessels reviewed | edit | share reviewed | accuracy after | gain (points) | errors fixed / correct answers broken | cues edited per reviewed vessel | gain per 100 reviewed vessels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | full | 100.0% | 85.7% | +0.9 | 74 / 59 | 12.8 | 0.9 |
| all | misread | 100.0% | 84.7% | -0.1 | 67 / 68 | 1.7 | -0.1 |
| tierB | full | 21.8% | 84.8% | +0.0 | 21 / 21 | 12.0 | 0.0 |
| tierB | misread | 21.8% | 84.5% | -0.3 | 21 / 25 | 1.9 | -1.1 |
| lowconf | full | 19.2% | 86.1% | +1.3 | 61 / 40 | 11.7 | 6.9 |
| lowconf | misread | 19.2% | 86.0% | +1.3 | 56 / 36 | 1.8 | 6.5 |
| tierB+low | full | 29.4% | 86.0% | +1.2 | 61 / 42 | 12.2 | 4.1 |
| tierB+low | misread | 29.4% | 85.6% | +0.8 | 56 / 43 | 1.8 | 2.8 |

Wrong edits (all vessels reviewed, full edits; each decidable cue set to the opposite of its annotation with probability p; mean of 200 draws, 5th percentile in brackets):

| p | accuracy after | gain (points) |
| --- | --- | --- |
| 0 | 85.7% | +0.9 |
| 0.05 | 79.9% (77.4%) | -4.9 |
| 0.10 | 74.1% (70.7%) | -10.7 |
| 0.15 | 68.3% (64.6%) | -16.4 |
| 0.20 | 63.0% (59.4%) | -21.8 |

Citations on these vessels: 1731; supported 81.8%, absent 14.0%, not visible 4.2%; absent among decidable citations, A / (P + A): 14.6%.

## Contrastive cues, DINOv2-only residual (5 runs, 1597 annotated test vessel-runs)

Before correction: 84.9% (84.8 ± 2.5). Tier B answers: 22.4% of these vessels; below the 80%-coverage threshold: 18.3%.

| Vessels reviewed | edit | share reviewed | accuracy after | gain (points) | errors fixed / correct answers broken | cues edited per reviewed vessel | gain per 100 reviewed vessels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | full | 100.0% | 86.2% | +1.3 | 74 / 53 | 12.8 | 1.3 |
| all | misread | 100.0% | 84.3% | -0.6 | 61 / 71 | 1.7 | -0.6 |
| tierB | full | 22.4% | 86.0% | +1.1 | 26 / 9 | 12.1 | 4.8 |
| tierB | misread | 22.4% | 85.5% | +0.6 | 20 / 10 | 1.8 | 2.8 |
| lowconf | full | 18.3% | 86.6% | +1.7 | 58 / 31 | 12.0 | 9.2 |
| lowconf | misread | 18.3% | 86.0% | +1.1 | 50 / 32 | 1.9 | 6.1 |
| tierB+low | full | 30.9% | 86.6% | +1.7 | 61 / 34 | 12.3 | 5.5 |
| tierB+low | misread | 30.9% | 85.8% | +0.9 | 52 / 37 | 1.9 | 3.0 |

Wrong edits (all vessels reviewed, full edits; each decidable cue set to the opposite of its annotation with probability p; mean of 200 draws, 5th percentile in brackets):

| p | accuracy after | gain (points) |
| --- | --- | --- |
| 0 | 86.2% | +1.3 |
| 0.05 | 80.5% (78.2%) | -4.4 |
| 0.10 | 74.8% (71.8%) | -10.1 |
| 0.15 | 69.1% (65.9%) | -15.8 |
| 0.20 | 63.8% (59.9%) | -21.1 |

Citations on these vessels: 1767; supported 82.6%, absent 12.6%, not visible 4.8%; absent among decidable citations, A / (P + A): 13.3%.

