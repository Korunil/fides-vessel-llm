# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed1: train 2342, val 2280, test 4599 crops (600-sample 600); annotated val crops 140, annotated test crops 318. Every choice on training CV or VAL.

Cue heads: **direct (--verify scores)**, ridge 1000.0 (CV r with the teacher 0.798). Usable cues (14): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1; citable (9): H1 H4 S4 G3 G4 C1 C2 C4 L1. Not usable: F1 (4P/261A), F2 (2P/264A).
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 92.2%, test 84.6%, 600 83.5%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 70.6% | 0.0001 | 90.6% | 84.2% | 82.8% | 0.836 | 79.1% | 83.6% -> 83.6% | 83.3% -> 84.6% | 71.4% -> 57.2% |

3963 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 17.1% / 0.170 | 1.3% / -0.004 | 3099 | 15.3% / 0.149 | 1.0% / 0.001 | 3125 | 94.5% | 79% / 17% (311) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 79.1% | 85.6% | 78.7% | fishing boat (29.0%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 91.1% | 84.7% | 83.8% | 76.8% | 87.2% | 76.5% | 83.0% -> 84.6% |
| 1e-06 | 91.1% | 84.8% | 84.2% | 77.0% | 87.2% | 76.8% | 83.6% -> 84.6% |
| 1e-05 | 91.2% | 84.6% | 84.0% | 77.7% | 86.6% | 77.4% | 84.3% -> 84.9% |
| 0.0001 **(op)** | 90.6% | 84.2% | 82.8% | 79.1% | 85.6% | 78.7% | 83.3% -> 84.6% |
| 0.001 | 89.1% | 82.7% | 81.0% | 81.4% | 83.6% | 78.7% | 80.8% -> 83.0% |
| 0.01 | 84.7% | 81.0% | 81.8% | 83.9% | 81.5% | 78.5% | 84.0% -> 80.8% |
| 0.1 | 74.9% | 74.1% | 76.3% | 85.3% | 77.5% | 54.8% | 78.0% -> 61.9% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 120 / 140, p = 0.24.
Per-class recall (test): ore carrier 86.7%, bulk cargo carrier 72.7%, general cargo ship 80.1%, container ship 96.5%, fishing boat 92.4%, passenger ship 67.6%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.044 | 87.6% | 90.7% | 93.3% |
| combined | 0.044 | 87.6% | 90.7% | 93.3% |

Hard crops (Step 19, 345): tier A 67.0%; abstained at 90% coverage 24.3%, at 80% 46.7%.

Leakage check (cue-only, 4599 test crops with teacher answers): teacher 70.2%, distilled 70.2%, distilled 0/1 57.7%.
Pre-registered H-A among ore/bulk answers (1969): heap cue agrees with the answer 83.4%.
