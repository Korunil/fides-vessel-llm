# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed2: train 2344, val 2271, test 4606 crops (600-sample 600); annotated val crops 135, annotated test crops 325. Every choice on training CV or VAL.

Cue heads: **direct (--verify scores)**, ridge 1000.0 (CV r with the teacher 0.797). Usable cues (14): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1; citable (8): H1 H4 S4 G3 C1 C2 C4 L1. Not usable: F1 (4P/250A), F2 (2P/253A).
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 92.4%, test 84.5%, 600 82.7%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 70.9% | 0.0001 | 90.9% | 84.5% | 84.0% | 0.841 | 78.5% | 81.5% -> 81.5% | 84.9% -> 85.5% | 73.8% -> 56.6% |

4073 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 15.8% / 0.142 | 2.0% / -0.000 | 2820 | 13.7% / 0.139 | 0.9% / 0.002 | 3135 | 94.5% | 84% / 12% (343) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 78.5% | 86.3% | 78.1% | fishing boat (28.9%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 91.3% | 84.8% | 82.5% | 76.6% | 87.6% | 75.7% | 84.0% -> 85.8% |
| 1e-06 | 91.5% | 84.7% | 83.3% | 76.5% | 87.6% | 75.4% | 84.0% -> 85.8% |
| 1e-05 | 91.4% | 84.4% | 84.0% | 77.1% | 87.0% | 75.8% | 85.2% -> 85.5% |
| 0.0001 **(op)** | 90.9% | 84.5% | 84.0% | 78.5% | 86.3% | 78.1% | 84.9% -> 85.5% |
| 0.001 | 89.2% | 83.0% | 81.0% | 80.7% | 84.3% | 77.9% | 83.1% -> 84.6% |
| 0.01 | 84.8% | 81.3% | 81.8% | 83.2% | 82.2% | 76.8% | 85.8% -> 81.8% |
| 0.1 | 76.8% | 75.3% | 76.0% | 85.2% | 78.1% | 59.0% | 80.6% -> 59.7% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 127 / 125, p = 0.95.
Per-class recall (test): ore carrier 87.1%, bulk cargo carrier 72.6%, general cargo ship 79.5%, container ship 96.7%, fishing boat 93.1%, passenger ship 70.6%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.043 | 87.7% | 90.9% | 93.8% |
| combined | 0.043 | 87.7% | 90.9% | 93.8% |

Hard crops (Step 19, 339): tier A 66.1%; abstained at 90% coverage 24.5%, at 80% 45.7%.

Leakage check (cue-only, 4606 test crops with teacher answers): teacher 70.2%, distilled 70.2%, distilled 0/1 58.0%.
Pre-registered H-A among ore/bulk answers (1966): heap cue agrees with the answer 83.4%.
