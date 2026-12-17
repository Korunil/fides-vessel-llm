# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_loco\hold_HQ002: train 3675, val 3589, test 1054 crops (600-sample 433); annotated val crops 230, annotated test crops 62. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.850). Usable cues (16): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2; citable (12): H1 H2 H4 S3 S4 G3 G4 C1 C2 C4 L1 F1. Not usable: none.
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 87.1%, test 93.7%, 600 92.1%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 80.5% | 1e-05 | 86.8% | 92.6% | 91.5% | 0.917 | 80.6% | 82.2% -> 81.3% | 87.1% -> 83.9% | 87.1% -> 69.4% |

905 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 12.6% / 0.123 | 0.1% / -0.009 | 628 | 4.1% / 0.054 | 0.6% / 0.001 | 967 | 97.2% | 79% / 8% (114) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 80.6% | 96.2% | 77.5% | general cargo ship (40.8%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 87.1% | 91.5% | 88.7% | 79.7% | 96.2% | 72.9% | 82.3% -> 82.3% |
| 1e-06 | 87.2% | 92.1% | 89.8% | 80.0% | 96.3% | 75.4% | 85.5% -> 83.9% |
| 1e-05 **(op)** | 86.8% | 92.6% | 91.5% | 80.6% | 96.2% | 77.5% | 87.1% -> 83.9% |
| 0.0001 | 86.1% | 93.0% | 91.9% | 81.1% | 96.3% | 78.9% | 87.1% -> 82.3% |
| 0.001 | 84.6% | 92.2% | 90.5% | 82.5% | 95.1% | 78.8% | 87.1% -> 79.0% |
| 0.01 | 81.5% | 89.7% | 85.9% | 86.1% | 91.8% | 76.2% | 88.7% -> 72.6% |
| 0.1 | 78.6% | 87.3% | 83.4% | 89.1% | 88.7% | 75.7% | 85.5% -> 64.5% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 6 / 18, p = 0.023.
Per-class recall (test): ore carrier 97.5%, bulk cargo carrier 87.8%, general cargo ship 88.8%, container ship 100.0%, fishing boat 85.1%, passenger ship 92.7%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.010 | 96.4% | 98.7% | 99.5% |
| combined | 0.010 | 96.4% | 98.7% | 99.5% |

Leakage check (cue-only, 493 test crops with teacher answers): teacher 85.8%, distilled 91.5%, distilled 0/1 81.9%.
Pre-registered H-A among ore/bulk answers (632): heap cue agrees with the answer 93.5%.
