# FIDES variants

Mean over the splits found (number in brackets); +- SD where more than one.

| Measure | FIDES (5) | SigLIP cues + DINOv2 (5) |
| --- | --- | --- |
| Accuracy | 83.3 +- 1.0 | 84.2 +- 0.8 |
| Repair only (same features) | 85.3 +- 1.0 | 83.6 +- 0.8 |
| Evidence route alone | 71.8 +- 0.3 | 71.0 +- 1.7 |
| Tier A share | 80.9 +- 0.7 | 76.9 +- 2.6 |
| Tier A accuracy | 85.4 +- 0.3 | 87.3 +- 0.7 |
| Tier B accuracy | 74.1 +- 4.0 | 73.9 +- 3.0 |
| Deletion: cited | 36.9 +- 7.5 | 14.8 +- 1.8 |
| Deletion: control | 1.6 +- 0.4 | 1.2 +- 0.3 |
| Sufficiency | 96.1 +- 1.3 | 94.2 +- 1.2 |
| Correction: before | 82.0 +- 2.5 | 84.8 +- 2.5 |
| Correction: after | 87.2 +- 1.3 | 86.2 +- 1.4 |
| Accuracy at 80% coverage | 90.4 +- 0.3 | 91.6 +- 0.9 |
| Leakage: cue-only on teacher | 75.1 +- 0.5 | 71.0 +- 0.8 |
| Leakage: teacher 0/1 | 66.5 +- 0.6 | 58.5 +- 1.3 |
| Leakage: cue-only on distilled | 76.0 +- 0.2 | 71.0 +- 0.8 |
| Leakage: distilled 0/1 | 70.2 +- 0.4 | 58.5 +- 1.3 |
| Citations supported / hallucinated (pooled) | 83.3% / 11.0% | 82.5% / 12.6% |
| Residual features | hidden + emb_giant_224_cls | emb_giant_224_cls |