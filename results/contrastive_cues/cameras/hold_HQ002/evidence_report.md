# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_loco\hold_HQ002: train 3675, val 3589, test 1054 crops (600-sample 433); annotated val crops 230, annotated test crops 62. Every choice on training CV or VAL.

Cue heads: **direct (--verify scores)**, ridge 1000.0 (CV r with the teacher 0.844). Usable cues (16): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2; citable (12): H1 H4 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2. Not usable: none.
Residual features: **emb_giant_224_cls** (VAL). Repair only: val 85.7%, test 92.1%, 600 91.7%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 79.0% | 1e-05 | 85.4% | 93.1% | 92.6% | 0.943 | 80.4% | 85.2% -> 79.6% | 90.3% -> 87.1% | 85.5% -> 62.9% |

905 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 6.2% / 0.073 | 1.0% / -0.002 | 881 | 4.5% / 0.051 | 0.6% / 0.001 | 928 | 95.9% | 73% / 20% (86) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 80.4% | 95.7% | 82.1% | ore carrier (38.4%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 85.6% | 93.0% | 93.1% | 79.5% | 96.4% | 79.6% | 90.3% -> 83.9% |
| 1e-06 | 85.6% | 93.2% | 93.3% | 79.8% | 96.3% | 80.8% | 90.3% -> 85.5% |
| 1e-05 **(op)** | 85.4% | 93.1% | 92.6% | 80.4% | 95.7% | 82.1% | 90.3% -> 87.1% |
| 0.0001 | 84.5% | 93.5% | 93.1% | 81.3% | 95.1% | 86.3% | 90.3% -> 87.1% |
| 0.001 | 82.2% | 92.0% | 91.7% | 83.8% | 92.9% | 87.7% | 91.9% -> 82.3% |
| 0.01 | 78.1% | 87.9% | 87.1% | 88.8% | 87.8% | 88.1% | 91.9% -> 75.8% |
| 0.1 | 73.8% | 82.7% | 80.4% | 92.0% | 83.8% | 70.2% | 95.2% -> 71.0% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 23 / 13, p = 0.13.
Per-class recall (test): ore carrier 97.7%, bulk cargo carrier 86.1%, general cargo ship 88.2%, container ship 100.0%, fishing boat 95.7%, passenger ship 100.0%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.009 | 96.6% | 98.8% | 99.5% |
| combined | 0.009 | 96.6% | 98.8% | 99.5% |

Leakage check (cue-only, 1054 test crops with teacher answers): teacher 79.8%, distilled 79.8%, distilled 0/1 69.9%.
Pre-registered H-A among ore/bulk answers (631): heap cue agrees with the answer 84.3%.
