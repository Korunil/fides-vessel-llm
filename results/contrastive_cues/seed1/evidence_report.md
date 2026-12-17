# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed1: train 2342, val 2280, test 4599 crops (600-sample 600); annotated val crops 140, annotated test crops 318. Every choice on training CV or VAL.

Cue heads: **direct (--verify scores)**, ridge 1000.0 (CV r with the teacher 0.798). Usable cues (14): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1; citable (9): H1 H4 S4 G3 G4 C1 C2 C4 L1. Not usable: F1 (4P/261A), F2 (2P/264A).
Residual features: **emb_giant_224_cls** (VAL). Repair only: val 91.9%, test 83.1%, 600 81.7%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 70.6% | 1e-05 | 91.1% | 83.8% | 82.2% | 0.834 | 76.2% | 88.6% -> 78.6% | 83.3% -> 86.2% | 71.4% -> 57.2% |

3963 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 14.8% / 0.139 | 0.7% / -0.004 | 3089 | 12.6% / 0.122 | 0.8% / 0.001 | 3130 | 95.6% | 81% / 14% (320) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 76.2% | 86.9% | 73.6% | fishing boat (29.0%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 91.8% | 84.2% | 83.2% | 75.6% | 87.5% | 73.9% | 84.6% -> 85.8% |
| 1e-06 | 91.5% | 84.1% | 82.8% | 75.6% | 87.5% | 73.7% | 84.3% -> 86.5% |
| 1e-05 **(op)** | 91.1% | 83.8% | 82.2% | 76.2% | 86.9% | 73.6% | 83.3% -> 86.2% |
| 0.0001 | 89.9% | 83.4% | 82.0% | 78.3% | 85.6% | 75.4% | 82.7% -> 83.3% |
| 0.001 | 86.7% | 81.3% | 82.0% | 80.1% | 83.3% | 73.1% | 82.4% -> 82.4% |
| 0.01 | 78.1% | 76.5% | 79.0% | 82.5% | 79.7% | 61.4% | 80.2% -> 70.1% |
| 0.1 | 72.1% | 70.1% | 73.5% | 86.7% | 74.6% | 40.8% | 76.1% -> 53.8% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 157 / 126, p = 0.074.
Per-class recall (test): ore carrier 83.7%, bulk cargo carrier 70.6%, general cargo ship 80.3%, container ship 98.0%, fishing boat 94.4%, passenger ship 68.5%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.044 | 87.7% | 91.2% | 94.3% |
| combined | 0.044 | 87.7% | 91.2% | 94.3% |

Hard crops (Step 19, 345): tier A 64.3%; abstained at 90% coverage 28.1%, at 80% 49.6%.

Leakage check (cue-only, 4599 test crops with teacher answers): teacher 70.2%, distilled 70.2%, distilled 0/1 57.7%.
Pre-registered H-A among ore/bulk answers (1930): heap cue agrees with the answer 80.8%.
