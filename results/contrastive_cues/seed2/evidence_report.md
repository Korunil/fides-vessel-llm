# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed2: train 2344, val 2271, test 4606 crops (600-sample 600); annotated val crops 135, annotated test crops 325. Every choice on training CV or VAL.

Cue heads: **direct (--verify scores)**, ridge 1000.0 (CV r with the teacher 0.797). Usable cues (14): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1; citable (8): H1 H4 S4 G3 C1 C2 C4 L1. Not usable: F1 (4P/250A), F2 (2P/253A).
Residual features: **emb_giant_224_cls** (VAL). Repair only: val 92.1%, test 82.9%, 600 83.0%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 70.9% | 1e-05 | 90.8% | 84.1% | 83.8% | 0.838 | 75.5% | 88.1% -> 80.7% | 84.6% -> 86.8% | 73.8% -> 56.6% |

4073 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 14.3% / 0.124 | 1.4% / -0.001 | 2820 | 11.7% / 0.115 | 0.7% / 0.002 | 3137 | 95.1% | 86% / 10% (347) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 75.5% | 87.6% | 73.2% | fishing boat (28.9%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 91.3% | 84.2% | 84.2% | 74.9% | 88.1% | 72.9% | 85.8% -> 86.2% |
| 1e-06 | 91.3% | 84.3% | 84.3% | 74.9% | 88.1% | 73.1% | 86.2% -> 86.8% |
| 1e-05 **(op)** | 90.8% | 84.1% | 83.8% | 75.5% | 87.6% | 73.2% | 84.6% -> 86.8% |
| 0.0001 | 90.0% | 83.7% | 83.3% | 77.2% | 86.4% | 74.3% | 83.7% -> 82.2% |
| 0.001 | 87.1% | 81.3% | 81.8% | 79.3% | 83.9% | 71.2% | 84.0% -> 84.6% |
| 0.01 | 79.6% | 76.7% | 77.7% | 81.2% | 80.5% | 60.2% | 80.9% -> 67.1% |
| 0.1 | 72.9% | 71.4% | 72.2% | 84.7% | 76.2% | 44.8% | 77.5% -> 54.2% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 162 / 107, p = 0.00096.
Per-class recall (test): ore carrier 83.6%, bulk cargo carrier 71.3%, general cargo ship 80.5%, container ship 98.0%, fishing boat 94.8%, passenger ship 70.6%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.043 | 87.9% | 91.4% | 94.3% |
| combined | 0.043 | 87.9% | 91.4% | 94.3% |

Hard crops (Step 19, 339): tier A 61.1%; abstained at 90% coverage 28.0%, at 80% 48.1%.

Leakage check (cue-only, 4606 test crops with teacher answers): teacher 70.2%, distilled 70.2%, distilled 0/1 58.0%.
Pre-registered H-A among ore/bulk answers (1924): heap cue agrees with the answer 80.7%.
