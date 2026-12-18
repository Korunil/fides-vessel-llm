# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_loco\hold_HQ010_HQ011: train 4049, val 3876, test 1275 crops (600-sample 484); annotated val crops 251, annotated test crops 49. Every choice on training CV or VAL.

Cue heads: **direct (--verify scores)**, ridge 1000.0 (CV r with the teacher 0.848). Usable cues (16): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2; citable (12): H1 H4 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2. Not usable: none.
Residual features: **emb_giant_224_cls** (VAL). Repair only: val 87.8%, test 92.5%, 600 92.8%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 70.0% | 0.0001 | 88.3% | 90.2% | 90.7% | 0.725 | 74.6% | 85.3% -> 80.5% | 87.8% -> 87.8% | 77.6% -> 59.2% |

705 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 12.1% / 0.143 | 2.2% / -0.007 | 904 | 9.1% / 0.123 | 1.5% / 0.004 | 945 | 92.5% | 82% / 9% (67) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 74.6% | 91.0% | 88.0% | bulk cargo carrier (33.6%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 88.4% | 91.6% | 92.6% | 71.3% | 94.6% | 84.2% | 87.8% -> 93.9% |
| 1e-06 | 88.5% | 91.8% | 92.6% | 71.7% | 94.3% | 85.6% | 89.8% -> 91.8% |
| 1e-05 | 88.6% | 91.3% | 91.7% | 72.6% | 93.2% | 86.2% | 89.8% -> 87.8% |
| 0.0001 **(op)** | 88.3% | 90.2% | 90.7% | 74.6% | 91.0% | 88.0% | 87.8% -> 87.8% |
| 0.001 | 85.7% | 84.0% | 86.8% | 78.9% | 84.8% | 81.0% | 77.6% -> 83.7% |
| 0.01 | 81.2% | 74.1% | 77.7% | 87.2% | 75.9% | 62.0% | 71.4% -> 75.5% |
| 0.1 | 76.3% | 70.3% | 71.9% | 91.7% | 72.6% | 44.3% | 73.5% -> 51.0% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 20 / 50, p = 0.00044.
Per-class recall (test): ore carrier 94.9%, bulk cargo carrier 82.4%, general cargo ship 82.4%, container ship 96.2%, fishing boat 95.2%, passenger ship -

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.019 | 93.6% | 96.5% | 98.0% |
| combined | 0.019 | 93.6% | 96.5% | 98.0% |

Leakage check (cue-only, 1275 test crops with teacher answers): teacher 67.5%, distilled 67.5%, distilled 0/1 58.8%.
Pre-registered H-A among ore/bulk answers (756): heap cue agrees with the answer 76.5%.
