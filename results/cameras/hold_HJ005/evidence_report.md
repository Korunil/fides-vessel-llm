# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_loco\hold_HJ005: train 3898, val 3850, test 1256 crops (600-sample 513); annotated val crops 271, annotated test crops 41. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.852). Usable cues (16): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2; citable (12): H1 H2 H4 S3 S4 G3 G4 C1 C2 C4 L1 F1. Not usable: none.
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 90.2%, test 86.5%, 600 87.1%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 74.0% | 0.0001 | 89.4% | 84.6% | 85.6% | 0.798 | 83.7% | 88.6% -> 84.5% | 82.9% -> 80.5% | 80.5% -> 70.7% |

601 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 35.2% / 0.348 | 1.8% / -0.006 | 878 | 23.2% / 0.216 | 1.4% / 0.000 | 1101 | 94.6% | 81% / 11% (63) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 83.7% | 86.5% | 75.1% | ore carrier (28.1%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 90.0% | 84.6% | 85.4% | 80.6% | 88.3% | 69.3% | 82.9% -> 85.4% |
| 1e-06 | 90.1% | 84.6% | 85.0% | 80.7% | 88.4% | 69.1% | 80.5% -> 87.8% |
| 1e-05 | 89.8% | 83.8% | 83.8% | 81.3% | 87.7% | 67.2% | 80.5% -> 82.9% |
| 0.0001 **(op)** | 89.4% | 84.6% | 85.6% | 83.7% | 86.5% | 75.1% | 82.9% -> 80.5% |
| 0.001 | 87.7% | 82.8% | 83.8% | 86.9% | 83.7% | 77.0% | 80.5% -> 82.9% |
| 0.01 | 83.7% | 77.4% | 79.1% | 91.8% | 79.0% | 59.2% | 80.5% -> 75.6% |
| 0.1 | 80.7% | 74.8% | 76.2% | 93.9% | 77.2% | 36.8% | 80.5% -> 70.7% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 23 / 47, p = 0.0056.
Per-class recall (test): ore carrier 98.8%, bulk cargo carrier 58.0%, general cargo ship 91.0%, container ship 94.5%, fishing boat 90.9%, passenger ship 77.6%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.044 | 88.3% | 91.9% | 94.2% |
| combined | 0.044 | 88.3% | 91.9% | 94.2% |

Leakage check (cue-only, 641 test crops with teacher answers): teacher 76.9%, distilled 79.7%, distilled 0/1 75.2%.
Pre-registered H-A among ore/bulk answers (603): heap cue agrees with the answer 89.4%.
