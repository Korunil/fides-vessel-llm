# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed4: train 2346, val 2272, test 4603 crops (600-sample 600); annotated val crops 142, annotated test crops 325. Every choice on training CV or VAL.

Cue heads: **direct (--verify scores)**, ridge 1000.0 (CV r with the teacher 0.809). Usable cues (14): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1; citable (10): H1 H4 S4 G3 G4 C1 C2 C3 C4 L1. Not usable: F1 (4P/254A), F2 (2P/257A).
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 89.9%, test 86.2%, 600 86.5%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 71.3% | 0.0001 | 88.9% | 85.1% | 86.0% | 0.853 | 78.2% | 81.7% -> 76.1% | 87.4% -> 87.4% | 74.8% -> 61.5% |

4043 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 14.0% / 0.125 | 1.3% / -0.003 | 2949 | 12.0% / 0.123 | 1.1% / 0.003 | 3297 | 92.1% | 82% / 14% (385) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 78.2% | 87.3% | 77.1% | fishing boat (27.9%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 89.4% | 85.9% | 86.8% | 76.5% | 88.7% | 76.6% | 87.7% -> 88.3% |
| 1e-06 | 89.5% | 86.0% | 86.5% | 76.5% | 88.7% | 76.9% | 87.7% -> 88.3% |
| 1e-05 | 89.4% | 85.7% | 86.0% | 77.0% | 88.3% | 76.8% | 87.7% -> 88.0% |
| 0.0001 **(op)** | 88.9% | 85.1% | 86.0% | 78.2% | 87.3% | 77.1% | 87.4% -> 87.4% |
| 0.001 | 87.5% | 83.7% | 85.0% | 80.8% | 85.1% | 78.0% | 86.8% -> 85.5% |
| 0.01 | 84.1% | 81.5% | 82.8% | 84.7% | 82.1% | 77.9% | 84.3% -> 81.8% |
| 0.1 | 75.0% | 74.4% | 77.8% | 86.9% | 77.4% | 54.5% | 79.7% -> 63.1% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 97 / 149, p = 0.0011.
Per-class recall (test): ore carrier 89.6%, bulk cargo carrier 75.3%, general cargo ship 78.7%, container ship 96.5%, fishing boat 88.6%, passenger ship 83.5%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.041 | 88.7% | 91.9% | 94.4% |
| combined | 0.041 | 88.7% | 91.9% | 94.4% |

Hard crops (Step 19, 342): tier A 64.0%; abstained at 90% coverage 27.8%, at 80% 50.6%.

Leakage check (cue-only, 4603 test crops with teacher answers): teacher 71.0%, distilled 71.0%, distilled 0/1 57.8%.
Pre-registered H-A among ore/bulk answers (2074): heap cue agrees with the answer 82.1%.
