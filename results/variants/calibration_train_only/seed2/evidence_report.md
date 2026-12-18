# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed2: train 2344, val 2271, test 4606 crops (600-sample 600); annotated val crops 135, annotated test crops 325. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.844). Usable cues (14): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1; citable (11): H1 H2 H4 S3 S4 G3 G4 C1 C2 C3 L1. Not usable: F1 (0P/129A), F2 (0P/130A).
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 92.4%, test 84.5%, 600 82.7%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| soft | 74.3% | 1e-05 | 90.4% | 81.6% | 77.3% | 0.793 | 81.8% | 85.9% -> 63.7% | 81.2% -> 65.8% | 77.5% -> 58.2% |
| hard | 67.8% | 0.0001 | 90.8% | 81.5% | 77.8% | 0.789 | 77.6% | 84.4% -> 77.8% | 80.0% -> 82.2% | 71.7% -> 71.1% |
| intervention-aware 25% **(chosen)** | 72.2% | 1e-05 | 91.8% | 82.5% | 79.5% | 0.809 | 79.3% | 86.7% -> 82.2% | 82.2% -> 86.8% | 75.7% -> 81.2% |
| intervention-aware 50% | 71.8% | 1e-05 | 91.7% | 82.5% | 78.2% | 0.803 | 79.6% | 86.7% -> 82.2% | 81.8% -> 87.1% | 75.1% -> 79.1% |

4073 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| soft | 34.4% / 0.312 | 25.3% / 0.202 | 2735 | 19.5% / 0.186 | 2.4% / 0.007 | 3889 | 95.6% | 84% / 9% (501) |
| hard | 46.9% / 0.405 | 32.3% / 0.253 | 3461 | 23.7% / 0.211 | 1.8% / 0.002 | 4360 | 95.2% | 84% / 10% (557) |
| intervention-aware 25% | 30.0% / 0.258 | 1.1% / -0.013 | 3045 | 12.6% / 0.113 | 0.9% / -0.001 | 3904 | 97.5% | 84% / 10% (481) |
| intervention-aware 50% | 38.8% / 0.338 | 1.2% / -0.013 | 3060 | 15.7% / 0.144 | 1.1% / 0.000 | 3916 | 97.3% | 84% / 10% (488) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| soft | 81.8% | 86.0% | 61.9% | ore carrier (26.1%) |
| hard | 77.6% | 83.6% | 74.0% | ore carrier (24.8%) |
| intervention-aware 25% | 79.3% | 86.4% | 67.6% | ore carrier (26.0%) |
| intervention-aware 50% | 79.6% | 85.9% | 69.0% | ore carrier (27.1%) |

## 3b Accuracy vs evidence dial (intervention-aware 25%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 91.8% | 83.6% | 81.3% | 78.4% | 87.6% | 69.0% | 82.8% -> 85.2% |
| 1e-06 | 91.9% | 83.2% | 80.5% | 78.4% | 87.3% | 68.2% | 81.8% -> 85.5% |
| 1e-05 **(op)** | 91.8% | 82.5% | 79.5% | 79.3% | 86.4% | 67.6% | 82.2% -> 86.8% |
| 0.0001 | 90.9% | 82.3% | 78.2% | 81.3% | 85.2% | 69.5% | 80.6% -> 87.7% |
| 0.001 | 88.0% | 80.7% | 76.5% | 85.1% | 82.5% | 70.6% | 80.3% -> 88.0% |
| 0.01 | 81.9% | 76.8% | 72.5% | 92.4% | 77.3% | 70.4% | 79.1% -> 87.4% |
| 0.1 | 77.7% | 74.0% | 70.3% | 96.0% | 74.6% | 60.1% | 78.2% -> 81.8% |

## 4 Chosen mode: intervention-aware 25%

McNemar on test vs repair only: 53 / 142, p = 1.4e-10.
Per-class recall (test): ore carrier 85.2%, bulk cargo carrier 74.9%, general cargo ship 75.4%, container ship 88.7%, fishing boat 94.5%, passenger ship 54.2%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.046 | 87.0% | 90.8% | 93.6% |
| combined | 0.046 | 87.0% | 90.8% | 93.6% |

Hard crops (Step 19, 339): tier A 67.3%; abstained at 90% coverage 23.9%, at 80% 45.1%.

Leakage check (cue-only, 2004 test crops with teacher answers): teacher 75.5%, distilled 75.3%, distilled 0/1 69.0%.
Pre-registered H-A among ore/bulk answers (2024): heap cue agrees with the answer 85.1%.
