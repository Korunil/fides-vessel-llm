# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_loco\hold_HJ005: train 3898, val 3850, test 1256 crops (600-sample 513); annotated val crops 271, annotated test crops 41. Every choice on training CV or VAL.

Cue heads: **direct (--verify scores)**, ridge 1000.0 (CV r with the teacher 0.848). Usable cues (16): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2; citable (12): H1 H4 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2. Not usable: none.
Residual features: **emb_giant_224_cls** (VAL). Repair only: val 89.1%, test 89.3%, 600 90.1%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 73.3% | 1e-05 | 89.4% | 88.7% | 87.7% | 0.843 | 76.9% | 90.0% -> 83.0% | 87.8% -> 82.9% | 82.9% -> 63.4% |

601 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 15.0% / 0.148 | 1.7% / -0.003 | 937 | 11.1% / 0.112 | 1.2% / 0.003 | 1022 | 94.6% | 78% / 22% (40) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 76.9% | 91.6% | 79.0% | ore carrier (26.4%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 89.5% | 89.8% | 89.1% | 75.6% | 92.9% | 80.1% | 87.8% -> 82.9% |
| 1e-06 | 89.5% | 89.6% | 88.9% | 75.7% | 92.7% | 80.0% | 87.8% -> 82.9% |
| 1e-05 **(op)** | 89.4% | 88.7% | 87.7% | 76.9% | 91.6% | 79.0% | 87.8% -> 82.9% |
| 0.0001 | 88.1% | 87.0% | 85.6% | 79.0% | 89.3% | 78.4% | 82.9% -> 85.4% |
| 0.001 | 84.4% | 83.0% | 83.4% | 82.2% | 85.0% | 74.0% | 85.4% -> 80.5% |
| 0.01 | 79.7% | 76.4% | 78.6% | 88.9% | 78.5% | 59.3% | 82.9% -> 63.4% |
| 0.1 | 75.5% | 71.4% | 74.9% | 89.6% | 75.4% | 36.9% | 80.5% -> 61.0% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 21 / 28, p = 0.39.
Per-class recall (test): ore carrier 96.5%, bulk cargo carrier 80.7%, general cargo ship 88.6%, container ship 92.1%, fishing boat 85.5%, passenger ship 74.1%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.023 | 93.7% | 96.1% | 97.5% |
| combined | 0.023 | 93.7% | 96.1% | 97.5% |

Leakage check (cue-only, 1256 test crops with teacher answers): teacher 65.8%, distilled 65.8%, distilled 0/1 58.0%.
Pre-registered H-A among ore/bulk answers (704): heap cue agrees with the answer 83.5%.
