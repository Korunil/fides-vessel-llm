# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed1: train 2342, val 2280, test 4599 crops (600-sample 600); annotated val crops 140, annotated test crops 318. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.844). Usable cues (14): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1; citable (11): H1 H2 H4 S3 S4 G3 G4 C1 C2 C3 L1. Not usable: F1 (0P/133A), F2 (0P/134A).
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 92.2%, test 84.6%, 600 83.5%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| soft | 73.9% | 1e-05 | 90.4% | 81.8% | 77.7% | 0.791 | 81.2% | 88.6% -> 57.9% | 78.9% -> 61.0% | 74.8% -> 50.9% |
| hard | 67.3% | 1e-05 | 91.3% | 82.6% | 78.8% | 0.799 | 74.7% | 86.4% -> 77.1% | 79.6% -> 86.2% | 68.9% -> 69.5% |
| intervention-aware 25% | 72.2% | 1e-05 | 91.1% | 82.4% | 78.7% | 0.803 | 79.9% | 87.1% -> 82.9% | 81.8% -> 84.9% | 74.2% -> 80.2% |
| intervention-aware 50% **(chosen)** | 71.3% | 1e-05 | 91.3% | 82.6% | 78.7% | 0.803 | 79.5% | 88.6% -> 83.6% | 80.5% -> 85.5% | 72.3% -> 78.3% |

3963 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| soft | 32.1% / 0.293 | 35.7% / 0.309 | 2767 | 19.6% / 0.187 | 2.1% / 0.006 | 3901 | 96.0% | 84% / 10% (495) |
| hard | 36.4% / 0.331 | 26.4% / 0.218 | 3441 | 16.3% / 0.147 | 1.3% / 0.001 | 4342 | 96.7% | 84% / 10% (534) |
| intervention-aware 25% | 39.6% / 0.349 | 1.4% / -0.012 | 3014 | 16.5% / 0.154 | 1.1% / 0.000 | 3878 | 97.4% | 84% / 10% (471) |
| intervention-aware 50% | 39.5% / 0.348 | 0.9% / -0.014 | 3052 | 16.0% / 0.149 | 1.1% / 0.000 | 3887 | 97.2% | 84% / 10% (474) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| soft | 81.2% | 86.1% | 63.2% | ore carrier (26.4%) |
| hard | 74.7% | 85.8% | 73.0% | ore carrier (25.2%) |
| intervention-aware 25% | 79.9% | 85.9% | 68.7% | ore carrier (26.6%) |
| intervention-aware 50% | 79.5% | 85.6% | 70.9% | ore carrier (26.6%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 91.6% | 83.3% | 80.3% | 78.4% | 86.6% | 71.1% | 82.1% -> 84.3% |
| 1e-06 | 91.8% | 83.0% | 79.5% | 78.5% | 86.4% | 70.5% | 81.4% -> 84.3% |
| 1e-05 **(op)** | 91.3% | 82.6% | 78.7% | 79.5% | 85.6% | 70.9% | 80.5% -> 85.5% |
| 0.0001 | 90.4% | 82.0% | 77.3% | 81.5% | 84.2% | 72.3% | 78.6% -> 84.3% |
| 0.001 | 87.6% | 80.1% | 75.5% | 85.2% | 81.4% | 72.4% | 77.0% -> 85.2% |
| 0.01 | 81.8% | 75.8% | 71.8% | 92.3% | 76.4% | 68.1% | 76.1% -> 85.8% |
| 0.1 | 78.4% | 73.1% | 70.8% | 96.0% | 73.7% | 58.7% | 75.2% -> 80.8% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 63 / 156, p = 2.8e-10.
Per-class recall (test): ore carrier 85.5%, bulk cargo carrier 74.5%, general cargo ship 77.2%, container ship 89.3%, fishing boat 94.9%, passenger ship 47.9%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.049 | 86.5% | 90.2% | 93.2% |
| combined | 0.049 | 86.5% | 90.2% | 93.2% |

Hard crops (Step 19, 345): tier A 70.1%; abstained at 90% coverage 21.7%, at 80% 43.8%.

Leakage check (cue-only, 1989 test crops with teacher answers): teacher 75.3%, distilled 75.3%, distilled 0/1 69.1%.
Pre-registered H-A among ore/bulk answers (2020): heap cue agrees with the answer 85.9%.
