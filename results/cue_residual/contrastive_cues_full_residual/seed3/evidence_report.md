# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed3: train 2346, val 2269, test 4606 crops (600-sample 600); annotated val crops 138, annotated test crops 329. Every choice on training CV or VAL.

Cue heads: **direct (--verify scores)**, ridge 1000.0 (CV r with the teacher 0.806). Usable cues (14): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1; citable (10): H1 H4 S4 G3 G4 C1 C2 C3 C4 L1. Not usable: F1 (4P/250A), F2 (2P/253A).
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 90.1%, test 86.6%, 600 84.8%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 68.8% | 0.0001 | 89.2% | 85.6% | 85.3% | 0.855 | 76.9% | 84.1% -> 77.5% | 86.6% -> 86.6% | 70.5% -> 61.4% |

4105 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 13.7% / 0.122 | 1.4% / -0.003 | 2913 | 11.6% / 0.120 | 1.0% / 0.002 | 3270 | 93.0% | 84% / 12% (379) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 76.9% | 86.8% | 81.6% | ore carrier (25.6%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 89.7% | 86.3% | 85.2% | 74.9% | 88.4% | 80.2% | 85.7% -> 87.2% |
| 1e-06 | 89.8% | 86.3% | 85.5% | 75.0% | 88.4% | 80.2% | 86.0% -> 87.2% |
| 1e-05 | 89.7% | 86.3% | 85.2% | 75.4% | 88.0% | 80.9% | 87.2% -> 86.6% |
| 0.0001 **(op)** | 89.2% | 85.6% | 85.3% | 76.9% | 86.8% | 81.6% | 86.6% -> 86.6% |
| 0.001 | 87.7% | 84.1% | 84.3% | 79.8% | 84.3% | 83.3% | 85.7% -> 85.7% |
| 0.01 | 84.0% | 81.6% | 81.8% | 82.8% | 81.6% | 81.5% | 83.9% -> 83.9% |
| 0.1 | 75.4% | 74.4% | 76.0% | 89.3% | 75.1% | 68.4% | 79.0% -> 67.8% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 93 / 139, p = 0.003.
Per-class recall (test): ore carrier 90.3%, bulk cargo carrier 75.6%, general cargo ship 78.8%, container ship 96.9%, fishing boat 90.4%, passenger ship 78.7%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.039 | 89.2% | 92.0% | 94.5% |
| combined | 0.039 | 89.2% | 92.0% | 94.5% |

Hard crops (Step 19, 343): tier A 66.2%; abstained at 90% coverage 28.9%, at 80% 52.8%.

Leakage check (cue-only, 4606 test crops with teacher answers): teacher 71.5%, distilled 71.5%, distilled 0/1 58.4%.
Pre-registered H-A among ore/bulk answers (2071): heap cue agrees with the answer 82.6%.
