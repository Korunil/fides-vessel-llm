# FIDES variants

Mean over the splits found (number in brackets); +- SD where more than one.

| Measure | FIDES (5) | without DINOv2 (5) | 0/1 teacher targets (5) | no annotations (5) | no annotations, 0/1 targets (5) |
| --- | --- | --- | --- | --- | --- |
| Accuracy | 83.3 +- 1.0 | 81.0 +- 0.8 | 84.4 +- 0.5 | 83.8 +- 0.8 | 84.8 +- 0.6 |
| Repair only (same features) | 85.3 +- 1.0 | 83.3 +- 0.7 | 85.3 +- 1.0 | 85.3 +- 1.0 | 85.3 +- 1.0 |
| Evidence route alone | 71.8 +- 0.3 | 71.8 +- 0.3 | 73.7 +- 0.9 | 72.9 +- 0.6 | 72.4 +- 0.6 |
| Tier A share | 80.9 +- 0.7 | 83.6 +- 0.4 | 80.8 +- 0.8 | 79.5 +- 0.9 | 78.8 +- 0.9 |
| Tier A accuracy | 85.4 +- 0.3 | 83.0 +- 0.6 | 87.4 +- 0.8 | 87.0 +- 0.3 | 87.8 +- 0.3 |
| Tier B accuracy | 74.1 +- 4.0 | 71.1 +- 2.5 | 72.0 +- 5.2 | 71.6 +- 4.4 | 73.9 +- 3.5 |
| Deletion: cited | 36.9 +- 7.5 | 45.2 +- 4.5 | 39.4 +- 2.6 | 52.4 +- 3.9 | 42.4 +- 7.4 |
| Deletion: control | 1.6 +- 0.4 | 1.9 +- 0.3 | 1.6 +- 0.4 | 2.4 +- 0.3 | 2.6 +- 0.2 |
| Sufficiency | 96.1 +- 1.3 | 94.3 +- 1.4 | 96.5 +- 0.9 | 93.8 +- 2.4 | 93.8 +- 0.9 |
| Correction: before | 82.0 +- 2.5 | 80.5 +- 3.3 | 83.1 +- 0.8 | 84.0 +- 1.3 | 85.3 +- 1.0 |
| Correction: after | 87.2 +- 1.3 | 85.6 +- 0.8 | 86.5 +- 1.8 | 81.4 +- 0.7 | 81.9 +- 1.0 |
| Accuracy at 80% coverage | 90.4 +- 0.3 | 87.9 +- 1.0 | 91.9 +- 0.4 | 90.9 +- 0.4 | 91.9 +- 0.6 |
| Leakage: cue-only on teacher | 75.1 +- 0.5 | 75.1 +- 0.5 | 75.1 +- 0.5 | 68.9 +- 0.5 | 68.9 +- 0.5 |
| Leakage: teacher 0/1 | 66.5 +- 0.6 | 66.5 +- 0.6 | 66.5 +- 0.6 | 67.5 +- 0.5 | 67.5 +- 0.5 |
| Leakage: cue-only on distilled | 76.0 +- 0.2 | 76.0 +- 0.2 | 77.8 +- 1.2 | 74.7 +- 0.6 | 74.9 +- 1.2 |
| Leakage: distilled 0/1 | 70.2 +- 0.4 | 70.2 +- 0.4 | 71.1 +- 0.8 | 66.3 +- 1.1 | 69.0 +- 0.9 |
| Citations supported / hallucinated (pooled) | 83.3% / 11.0% | 83.6% / 10.9% | 85.5% / 9.4% | 90.2% / 9.8% | 89.3% / 10.7% |
| Residual features | hidden + emb_giant_224_cls | hidden | hidden + emb_giant_224_cls | hidden + emb_giant_224_cls | hidden + emb_giant_224_cls |