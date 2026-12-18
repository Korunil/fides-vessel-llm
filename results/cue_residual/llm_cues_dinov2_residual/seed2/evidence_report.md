# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed2: train 2344, val 2271, test 4606 crops (600-sample 600); annotated val crops 135, annotated test crops 325. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.844). Usable cues (14): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1; citable (10): H1 H2 H4 S3 S4 G3 G4 C1 C2 L1. Not usable: F1 (4P/250A), F2 (2P/253A).
Residual features: **emb_giant_224_cls** (VAL). Repair only: val 92.1%, test 82.9%, 600 83.0%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 72.0% | 1e-05 | 92.6% | 82.5% | 80.2% | 0.812 | 78.3% | 89.6% -> 80.0% | 82.2% -> 88.0% | 73.8% -> 82.2% |

4073 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 28.8% / 0.249 | 1.4% / -0.012 | 3023 | 14.6% / 0.136 | 0.8% / -0.000 | 3887 | 96.7% | 84% / 10% (484) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 78.3% | 86.7% | 67.3% | fishing boat (27.1%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 93.0% | 83.2% | 81.5% | 76.7% | 88.0% | 67.2% | 83.1% -> 86.5% |
| 1e-06 | 93.0% | 82.8% | 80.8% | 77.0% | 87.7% | 66.3% | 82.8% -> 86.8% |
| 1e-05 **(op)** | 92.6% | 82.5% | 80.2% | 78.3% | 86.7% | 67.3% | 82.2% -> 88.0% |
| 0.0001 | 91.1% | 81.7% | 78.5% | 81.2% | 84.6% | 69.3% | 80.6% -> 89.5% |
| 0.001 | 87.9% | 79.3% | 75.3% | 86.7% | 81.1% | 67.5% | 78.5% -> 90.2% |
| 0.01 | 82.1% | 75.8% | 71.0% | 92.3% | 77.0% | 62.3% | 77.8% -> 84.9% |
| 0.1 | 78.4% | 73.3% | 68.7% | 95.6% | 74.3% | 50.7% | 76.9% -> 82.2% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 159 / 178, p = 0.33.
Per-class recall (test): ore carrier 82.2%, bulk cargo carrier 73.9%, general cargo ship 78.4%, container ship 88.1%, fishing boat 95.7%, passenger ship 58.0%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.048 | 86.7% | 90.8% | 93.6% |
| combined | 0.048 | 86.7% | 90.8% | 93.6% |

Hard crops (Step 19, 339): tier A 64.3%; abstained at 90% coverage 27.1%, at 80% 47.8%.

Leakage check (cue-only, 2004 test crops with teacher answers): teacher 75.6%, distilled 75.9%, distilled 0/1 69.7%.
Pre-registered H-A among ore/bulk answers (1980): heap cue agrees with the answer 85.1%.
