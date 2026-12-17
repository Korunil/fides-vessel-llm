# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed2: train 2344, val 2271, test 4606 crops (600-sample 600); annotated val crops 135, annotated test crops 325. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.844). Usable cues (14): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1; citable (10): H1 H2 H4 S3 S4 G3 G4 C1 C2 L1. Not usable: F1 (4P/250A), F2 (2P/253A).
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 92.4%, test 84.5%, 600 82.7%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 72.0% | 0.0001 | 91.5% | 82.3% | 77.8% | 0.802 | 81.3% | 85.9% -> 81.5% | 81.2% -> 89.2% | 73.8% -> 82.2% |

4073 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 34.4% / 0.293 | 1.9% / -0.011 | 3045 | 17.6% / 0.168 | 0.8% / -0.000 | 3916 | 96.9% | 83% / 11% (491) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 81.3% | 85.1% | 70.5% | fishing boat (27.1%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 92.0% | 83.7% | 81.7% | 78.5% | 87.3% | 70.3% | 83.1% -> 85.8% |
| 1e-06 | 92.3% | 83.4% | 80.5% | 78.7% | 87.1% | 69.7% | 82.5% -> 86.2% |
| 1e-05 | 92.0% | 82.9% | 79.3% | 79.4% | 86.4% | 69.5% | 82.2% -> 88.6% |
| 0.0001 **(op)** | 91.5% | 82.3% | 77.8% | 81.3% | 85.1% | 70.5% | 81.2% -> 89.2% |
| 0.001 | 89.0% | 80.7% | 76.8% | 84.5% | 82.6% | 70.5% | 79.7% -> 90.2% |
| 0.01 | 84.3% | 77.5% | 73.2% | 90.3% | 78.6% | 66.4% | 78.2% -> 87.7% |
| 0.1 | 79.5% | 74.2% | 70.0% | 94.1% | 75.6% | 52.2% | 77.8% -> 82.2% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 81 / 179, p = 1.1e-09.
Per-class recall (test): ore carrier 86.1%, bulk cargo carrier 73.2%, general cargo ship 77.7%, container ship 87.9%, fishing boat 94.1%, passenger ship 50.0%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.049 | 86.1% | 89.9% | 93.0% |
| combined | 0.049 | 86.1% | 89.9% | 93.0% |

Hard crops (Step 19, 339): tier A 70.2%; abstained at 90% coverage 23.0%, at 80% 46.0%.

Leakage check (cue-only, 2004 test crops with teacher answers): teacher 75.6%, distilled 75.9%, distilled 0/1 69.7%.
Pre-registered H-A among ore/bulk answers (2011): heap cue agrees with the answer 87.7%.
