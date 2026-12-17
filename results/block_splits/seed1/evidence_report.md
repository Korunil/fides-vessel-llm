# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed1: train 2342, val 2280, test 4599 crops (600-sample 600); annotated val crops 140, annotated test crops 318. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.844). Usable cues (14): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1; citable (10): H1 H2 H4 S3 S4 G3 G4 C1 C2 L1. Not usable: F1 (4P/261A), F2 (2P/264A).
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 92.2%, test 84.6%, 600 83.5%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 71.4% | 1e-05 | 91.5% | 82.7% | 78.8% | 0.807 | 80.1% | 89.3% -> 82.1% | 80.8% -> 87.1% | 72.0% -> 82.1% |

3963 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 30.9% / 0.273 | 1.1% / -0.011 | 3207 | 14.9% / 0.138 | 1.1% / 0.000 | 3966 | 96.9% | 83% / 12% (483) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 80.1% | 85.2% | 72.8% | fishing boat (27.1%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 91.6% | 83.3% | 80.0% | 79.0% | 86.2% | 72.4% | 80.5% -> 84.6% |
| 1e-06 | 91.8% | 83.1% | 79.7% | 79.1% | 86.1% | 71.9% | 80.8% -> 86.2% |
| 1e-05 **(op)** | 91.5% | 82.7% | 78.8% | 80.1% | 85.2% | 72.8% | 80.8% -> 87.1% |
| 0.0001 | 90.7% | 82.0% | 77.2% | 82.2% | 83.8% | 73.5% | 78.3% -> 86.8% |
| 0.001 | 88.2% | 80.4% | 75.7% | 85.1% | 81.5% | 74.2% | 77.4% -> 86.8% |
| 0.01 | 82.8% | 76.6% | 71.8% | 90.8% | 77.5% | 68.2% | 76.4% -> 86.5% |
| 0.1 | 79.6% | 73.3% | 69.5% | 95.2% | 74.2% | 54.1% | 73.6% -> 82.7% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 69 / 158, p = 3.3e-09.
Per-class recall (test): ore carrier 85.8%, bulk cargo carrier 73.6%, general cargo ship 78.8%, container ship 87.1%, fishing boat 94.8%, passenger ship 51.7%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.048 | 86.5% | 90.4% | 93.2% |
| combined | 0.048 | 86.5% | 90.4% | 93.2% |

Hard crops (Step 19, 345): tier A 69.9%; abstained at 90% coverage 24.1%, at 80% 44.9%.

Leakage check (cue-only, 1989 test crops with teacher answers): teacher 75.6%, distilled 75.6%, distilled 0/1 70.1%.
Pre-registered H-A among ore/bulk answers (2005): heap cue agrees with the answer 86.5%.
