# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed3: train 2346, val 2269, test 4606 crops (600-sample 600); annotated val crops 138, annotated test crops 329. Every choice on training CV or VAL.

Cue heads: **direct (--verify scores)**, ridge 1000.0 (CV r with the teacher 0.806). Usable cues (14): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1; citable (10): H1 H4 S4 G3 G4 C1 C2 C3 C4 L1. Not usable: F1 (4P/250A), F2 (2P/253A).
Residual features: **emb_giant_224_cls** (VAL). Repair only: val 90.6%, test 84.7%, 600 84.3%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 68.8% | 1e-05 | 90.1% | 85.1% | 85.2% | 0.851 | 75.0% | 90.6% -> 80.4% | 86.6% -> 86.3% | 70.5% -> 61.4% |

4105 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 13.3% / 0.114 | 1.2% / -0.004 | 2908 | 11.7% / 0.107 | 0.8% / 0.002 | 3278 | 94.0% | 84% / 12% (393) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 75.0% | 87.4% | 78.2% | ore carrier (25.6%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 90.2% | 85.3% | 85.7% | 74.1% | 88.1% | 77.2% | 86.3% -> 87.5% |
| 1e-06 | 90.2% | 85.3% | 85.5% | 74.3% | 88.0% | 77.4% | 86.3% -> 87.5% |
| 1e-05 **(op)** | 90.1% | 85.1% | 85.2% | 75.0% | 87.4% | 78.2% | 86.6% -> 86.3% |
| 0.0001 | 88.5% | 84.2% | 83.8% | 77.2% | 85.7% | 79.0% | 84.5% -> 86.3% |
| 0.001 | 86.1% | 81.5% | 81.5% | 80.7% | 82.2% | 78.6% | 82.1% -> 86.9% |
| 0.01 | 78.4% | 76.2% | 76.8% | 85.5% | 77.4% | 69.4% | 78.4% -> 75.4% |
| 0.1 | 72.6% | 70.7% | 72.5% | 90.6% | 72.5% | 53.0% | 74.5% -> 63.5% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 140 / 119, p = 0.21.
Per-class recall (test): ore carrier 88.2%, bulk cargo carrier 71.1%, general cargo ship 81.3%, container ship 98.4%, fishing boat 92.4%, passenger ship 77.8%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.039 | 89.2% | 92.6% | 94.9% |
| combined | 0.039 | 89.2% | 92.6% | 94.9% |

Hard crops (Step 19, 343): tier A 62.7%; abstained at 90% coverage 30.9%, at 80% 54.5%.

Leakage check (cue-only, 4606 test crops with teacher answers): teacher 71.5%, distilled 71.5%, distilled 0/1 58.4%.
Pre-registered H-A among ore/bulk answers (1999): heap cue agrees with the answer 80.5%.
