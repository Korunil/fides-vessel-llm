# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed3: train 2346, val 2269, test 4606 crops (600-sample 600); annotated val crops 138, annotated test crops 329. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.857). Usable cues (14): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1; citable (10): H1 H2 H4 S3 S4 G3 G4 C1 C2 L1. Not usable: F1 (4P/250A), F2 (2P/253A).
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 90.1%, test 86.6%, 600 84.8%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 71.5% | 0.0001 | 88.8% | 84.7% | 82.0% | 0.846 | 81.1% | 81.9% -> 81.2% | 84.2% -> 85.7% | 70.8% -> 76.9% |

4105 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 44.1% / 0.380 | 1.8% / -0.010 | 3102 | 24.6% / 0.235 | 1.4% / 0.002 | 3949 | 94.7% | 84% / 11% (481) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 81.1% | 85.9% | 79.6% | ore carrier (27.4%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 89.2% | 85.5% | 82.7% | 78.7% | 87.5% | 78.3% | 84.5% -> 87.2% |
| 1e-06 | 89.5% | 85.6% | 82.8% | 79.2% | 87.3% | 79.1% | 84.5% -> 86.9% |
| 1e-05 | 89.7% | 85.4% | 82.7% | 79.7% | 86.9% | 79.6% | 84.8% -> 87.2% |
| 0.0001 **(op)** | 88.8% | 84.7% | 82.0% | 81.1% | 85.9% | 79.6% | 84.2% -> 85.7% |
| 0.001 | 86.4% | 81.1% | 78.0% | 85.4% | 81.9% | 76.5% | 81.8% -> 84.8% |
| 0.01 | 82.6% | 75.9% | 72.7% | 92.0% | 76.6% | 68.4% | 76.6% -> 80.9% |
| 0.1 | 79.6% | 72.7% | 69.0% | 96.5% | 73.4% | 52.2% | 72.3% -> 76.6% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 99 / 187, p = 2.2e-07.
Per-class recall (test): ore carrier 88.6%, bulk cargo carrier 77.0%, general cargo ship 79.2%, container ship 86.7%, fishing boat 91.7%, passenger ship 77.4%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.048 | 88.2% | 90.7% | 93.3% |
| combined | 0.048 | 88.2% | 90.7% | 93.3% |

Hard crops (Step 19, 343): tier A 68.2%; abstained at 90% coverage 29.2%, at 80% 51.3%.

Leakage check (cue-only, 1997 test crops with teacher answers): teacher 74.6%, distilled 76.1%, distilled 0/1 70.1%.
Pre-registered H-A among ore/bulk answers (2107): heap cue agrees with the answer 89.2%.
