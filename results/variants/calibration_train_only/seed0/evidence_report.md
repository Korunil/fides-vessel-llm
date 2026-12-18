# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed0: train 2342, val 2279, test 4600 crops (600-sample 600); annotated val crops 153, annotated test crops 300. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.850). Usable cues (14): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1; citable (10): H1 H2 H4 S3 S4 G3 G4 C1 C2 L1. Not usable: F1 (0P/138A), F2 (0P/139A).
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 92.3%, test 84.7%, 600 82.0%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| soft | 73.6% | 1e-05 | 90.6% | 82.2% | 78.0% | 0.796 | 81.5% | 87.6% -> 66.7% | 78.7% -> 65.7% | 73.7% -> 55.7% |
| hard | 67.9% | 0.0001 | 90.6% | 81.8% | 76.7% | 0.792 | 76.8% | 86.3% -> 85.0% | 77.7% -> 85.7% | 70.3% -> 82.0% |
| intervention-aware 25% | 71.1% | 0.0001 | 91.2% | 82.3% | 77.2% | 0.798 | 80.3% | 86.3% -> 85.0% | 78.3% -> 87.0% | 72.3% -> 82.3% |
| intervention-aware 50% **(chosen)** | 70.5% | 1e-05 | 92.0% | 82.8% | 78.2% | 0.805 | 79.0% | 88.2% -> 85.0% | 79.0% -> 86.3% | 69.7% -> 82.0% |

3717 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| soft | 34.4% / 0.312 | 20.4% / 0.162 | 2938 | 19.2% / 0.181 | 2.1% / 0.005 | 3944 | 96.6% | 83% / 11% (479) |
| hard | 37.7% / 0.328 | 3.1% / -0.017 | 3462 | 18.3% / 0.167 | 1.2% / -0.000 | 4395 | 95.2% | 84% / 10% (517) |
| intervention-aware 25% | 38.5% / 0.321 | 1.4% / -0.015 | 3010 | 18.7% / 0.176 | 1.1% / -0.000 | 3894 | 96.6% | 81% / 12% (451) |
| intervention-aware 50% | 36.2% / 0.321 | 1.1% / -0.012 | 3189 | 14.7% / 0.139 | 1.1% / 0.000 | 3985 | 97.7% | 83% / 11% (472) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| soft | 81.5% | 85.8% | 66.0% | ore carrier (26.7%) |
| hard | 76.8% | 84.2% | 73.8% | ore carrier (25.1%) |
| intervention-aware 25% | 80.3% | 84.8% | 72.3% | ore carrier (26.3%) |
| intervention-aware 50% | 79.0% | 85.3% | 73.5% | ore carrier (26.8%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 91.8% | 83.7% | 79.5% | 77.7% | 86.6% | 73.4% | 80.7% -> 85.0% |
| 1e-06 | 92.0% | 83.3% | 78.8% | 78.0% | 86.1% | 73.3% | 80.0% -> 85.3% |
| 1e-05 **(op)** | 92.0% | 82.8% | 78.2% | 79.0% | 85.3% | 73.5% | 79.0% -> 86.3% |
| 0.0001 | 90.8% | 82.1% | 76.5% | 80.9% | 83.9% | 74.3% | 77.0% -> 86.0% |
| 0.001 | 88.8% | 80.1% | 75.3% | 84.7% | 81.0% | 75.1% | 75.7% -> 86.0% |
| 0.01 | 84.5% | 75.6% | 72.7% | 91.6% | 76.1% | 69.8% | 74.3% -> 89.0% |
| 0.1 | 80.2% | 72.3% | 71.0% | 96.1% | 72.9% | 55.8% | 73.7% -> 82.3% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 82 / 166, p = 1e-07.
Per-class recall (test): ore carrier 86.0%, bulk cargo carrier 75.2%, general cargo ship 78.6%, container ship 85.7%, fishing boat 95.2%, passenger ship 49.0%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.049 | 86.6% | 90.1% | 93.3% |
| combined | 0.049 | 86.6% | 90.1% | 93.3% |

Hard crops (Step 19, 349): tier A 69.3%; abstained at 90% coverage 24.1%, at 80% 42.4%.

Leakage check (cue-only, 1967 test crops with teacher answers): teacher 74.9%, distilled 75.0%, distilled 0/1 69.3%.
Pre-registered H-A among ore/bulk answers (2023): heap cue agrees with the answer 86.0%.
