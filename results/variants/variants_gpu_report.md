# FIDES variants

Mean over the splits found (number in brackets); +- SD where more than one.

| Measure | FIDES (Qwen3-VL-2B) (5) | InternVL3-2B (5) | target in context (5) |
| --- | --- | --- | --- |
| Accuracy | 83.3 +- 1.0 | 83.1 +- 0.8 | 82.9 +- 1.2 |
| Repair only (same features) | 85.3 +- 1.0 | 83.0 +- 0.8 | 83.1 +- 1.3 |
| Evidence route alone | 71.8 +- 0.3 | 70.8 +- 0.3 | 76.0 +- 0.4 |
| Tier A share | 80.9 +- 0.7 | 77.1 +- 0.6 | 84.6 +- 0.6 |
| Tier A accuracy | 85.4 +- 0.3 | 87.0 +- 0.1 | 86.1 +- 0.8 |
| Tier B accuracy | 74.1 +- 4.0 | 70.3 +- 3.3 | 65.3 +- 4.6 |
| Deletion: cited | 36.9 +- 7.5 | 19.6 +- 1.6 | 34.9 +- 1.4 |
| Deletion: control | 1.6 +- 0.4 | 2.2 +- 0.1 | 2.4 +- 0.7 |
| Sufficiency | 96.1 +- 1.3 | 95.8 +- 0.2 | 94.1 +- 0.5 |
| Correction: before | 82.0 +- 2.5 | 84.7 +- 1.2 | 82.2 +- 2.0 |
| Correction: after | 87.2 +- 1.3 | 86.1 +- 0.6 | 86.8 +- 1.1 |
| Accuracy at 80% coverage | 90.4 +- 0.3 | 90.3 +- 0.6 | 89.1 +- 1.4 |
| Leakage: cue-only on teacher | 75.1 +- 0.5 | 74.4 +- 1.2 | 75.1 +- 0.5 |
| Leakage: teacher 0/1 | 66.5 +- 0.6 | 62.4 +- 1.3 | 66.5 +- 0.6 |
| Leakage: cue-only on distilled | 76.0 +- 0.2 | 75.4 +- 0.4 | 79.6 +- 0.5 |
| Leakage: distilled 0/1 | 70.2 +- 0.4 | 65.2 +- 0.8 | 75.7 +- 1.5 |
| Citations supported / hallucinated (pooled) | 83.3% / 11.0% | 82.7% / 11.3% | 83.1% / 10.2% |
| Residual features | hidden + emb_giant_224_cls | hidden + emb_giant_224_cls | hidden + emb_giant_224_cls |