# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_campaign\hold_20170103-0105: train 2466, val 3707, test 1754 crops (600-sample 546); annotated val crops 265, annotated test crops 88. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.858). Usable cues (16): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2; citable (12): H1 H2 H4 S3 S4 G3 G4 C1 C2 C4 L1 F1. Not usable: none.
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 87.4%, test 81.1%, 600 84.8%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 72.6% | 0.0001 | 86.1% | 80.6% | 84.1% | 0.782 | 80.4% | 82.3% -> 79.2% | 75.0% -> 77.3% | 70.5% -> 73.9% |

1281 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 64.9% / 0.522 | 1.5% / -0.037 | 1292 | 42.0% / 0.370 | 2.1% / -0.002 | 1653 | 94.0% | 85% / 9% (157) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 80.4% | 85.3% | 61.5% | ore carrier (32.3%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 86.9% | 80.2% | 83.5% | 77.5% | 86.5% | 58.5% | 76.1% -> 78.4% |
| 1e-06 | 87.0% | 79.8% | 83.2% | 77.4% | 86.4% | 57.1% | 77.3% -> 76.1% |
| 1e-05 | 86.8% | 80.9% | 84.4% | 78.8% | 86.3% | 60.9% | 76.1% -> 75.0% |
| 0.0001 **(op)** | 86.1% | 80.6% | 84.1% | 80.4% | 85.3% | 61.5% | 75.0% -> 77.3% |
| 0.001 | 84.9% | 79.6% | 83.2% | 86.0% | 81.7% | 67.1% | 77.3% -> 78.4% |
| 0.01 | 81.0% | 77.8% | 81.7% | 91.1% | 78.5% | 69.9% | 71.6% -> 81.8% |
| 0.1 | 77.7% | 76.4% | 80.4% | 93.7% | 76.9% | 69.1% | 71.6% -> 81.8% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 48 / 57, p = 0.44.
Per-class recall (test): ore carrier 88.5%, bulk cargo carrier 55.6%, general cargo ship 96.9%, container ship 90.0%, fishing boat 93.1%, passenger ship 78.3%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.051 | 85.1% | 89.0% | 92.8% |
| combined | 0.051 | 85.1% | 89.0% | 92.8% |

Leakage check (cue-only, 536 test crops with teacher answers): teacher 76.7%, distilled 78.7%, distilled 0/1 74.8%.
Pre-registered H-A among ore/bulk answers (908): heap cue agrees with the answer 93.2%.
