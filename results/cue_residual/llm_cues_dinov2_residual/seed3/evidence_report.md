# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed3: train 2346, val 2269, test 4606 crops (600-sample 600); annotated val crops 138, annotated test crops 329. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.857). Usable cues (14): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1; citable (10): H1 H2 H4 S3 S4 G3 G4 C1 C2 L1. Not usable: F1 (4P/250A), F2 (2P/253A).
Residual features: **emb_giant_224_cls** (VAL). Repair only: val 90.6%, test 84.7%, 600 84.3%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 71.5% | 1e-05 | 89.9% | 84.6% | 81.7% | 0.845 | 78.6% | 84.1% -> 80.4% | 86.0% -> 84.8% | 70.8% -> 76.9% |

4105 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 37.9% / 0.325 | 1.6% / -0.011 | 3109 | 18.8% / 0.176 | 1.2% / 0.002 | 3925 | 95.2% | 84% / 11% (488) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 78.6% | 87.2% | 74.9% | ore carrier (27.4%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 90.4% | 84.5% | 81.5% | 77.6% | 87.5% | 74.2% | 86.0% -> 85.1% |
| 1e-06 | 90.3% | 84.7% | 81.3% | 77.7% | 87.6% | 74.5% | 85.7% -> 85.1% |
| 1e-05 **(op)** | 89.9% | 84.6% | 81.7% | 78.6% | 87.2% | 74.9% | 86.0% -> 84.8% |
| 0.0001 | 88.0% | 83.2% | 81.0% | 81.4% | 85.1% | 74.6% | 84.8% -> 85.7% |
| 0.001 | 84.8% | 79.5% | 76.7% | 87.4% | 80.3% | 74.1% | 80.2% -> 84.2% |
| 0.01 | 81.2% | 74.5% | 70.0% | 93.8% | 75.2% | 62.7% | 74.5% -> 79.0% |
| 0.1 | 78.9% | 72.3% | 68.3% | 96.7% | 73.1% | 49.3% | 72.0% -> 76.9% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 200 / 202, p = 0.96.
Per-class recall (test): ore carrier 87.9%, bulk cargo carrier 75.6%, general cargo ship 79.6%, container ship 88.5%, fishing boat 92.3%, passenger ship 77.4%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.045 | 88.3% | 91.5% | 93.8% |
| combined | 0.045 | 88.3% | 91.5% | 93.8% |

Hard crops (Step 19, 343): tier A 60.3%; abstained at 90% coverage 28.6%, at 80% 50.1%.

Leakage check (cue-only, 1997 test crops with teacher answers): teacher 74.6%, distilled 76.1%, distilled 0/1 70.1%.
Pre-registered H-A among ore/bulk answers (2080): heap cue agrees with the answer 86.8%.
