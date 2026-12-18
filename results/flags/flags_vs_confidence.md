# Step 50 - tier B flags against a confidence flag of the same size

Confidence flag: in each run, the lowest-confidence answers, as many as that run's tier B answers. Shares of errors are of all errors of the set; intervals: block bootstrap, flags fixed.

| Set | runs | answers | accuracy | flagged | errors in tier B | errors in confidence flag | difference (confidence - tier B) | error rate: tier B / confidence flag / tier A | overlap | errors in either | errors only tier B / only confidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FIDES, block splits | 5 | 23014 | 83.3% | 19.1% | 29.7% (27.0-32.2) | 52.3% (48.0-55.8) | +22.7 points (+19.4 to +25.6) | 26.0% / 45.8% / 14.6% | 49.0% | 60.1% at 28.9% flagged | 7.7% / 30.4% |
| FIDES, unseen campaigns | 3 | 7870 | 77.1% | 23.7% | 49.9% (43.3-56.3) | 53.9% (47.7-58.8) | +4.1 points (-3.7 to +10.9) | 48.0% / 51.9% / 15.0% | 49.9% | 70.8% at 35.6% flagged | 16.9% / 21.0% |
| FIDES, unseen cameras | 4 | 8872 | 82.4% | 21.7% | 39.2% (34.4-44.2) | 61.3% (55.5-66.6) | +22.1 points (+15.5 to +27.1) | 31.8% / 49.7% / 13.6% | 49.9% | 69.9% at 32.5% flagged | 8.6% / 30.7% |
| Contrastive cues, block splits | 5 | 23014 | 84.2% | 23.1% | 37.8% (34.9-40.8) | 63.2% (60.3-65.9) | +25.3 points (+21.3 to +29.0) | 25.9% / 43.2% / 12.8% | 49.4% | 70.0% at 34.8% flagged | 6.8% / 32.1% |
| Contrastive cues, unseen campaigns | 3 | 7870 | 77.6% | 28.8% | 42.6% (36.0-49.1) | 61.0% (54.4-66.9) | +18.4 points (+11.6 to +25.4) | 33.1% / 47.5% / 18.1% | 51.7% | 70.7% at 42.7% flagged | 9.6% / 28.1% |
| Contrastive cues, unseen cameras | 4 | 8872 | 84.3% | 29.1% | 49.3% (42.6-55.7) | 70.7% (64.1-76.3) | +21.4 points (+14.7 to +28.3) | 26.5% / 38.0% / 11.2% | 57.6% | 79.1% at 41.4% flagged | 8.4% / 29.8% |

Reading: if the confidence flag holds clearly more errors at the same coverage, tier B is not the better deferral flag on its own; its value is then the reason it gives (the evidence route was overruled) and the errors it adds to a confidence flag (errors only tier B).
