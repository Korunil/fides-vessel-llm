# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_loco\hold_HQ010_HQ011: train 4049, val 3876, test 1275 crops (600-sample 484); annotated val crops 251, annotated test crops 49. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.852). Usable cues (16): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2; citable (11): H1 H2 H4 S3 S4 G3 G4 C1 C2 L1 F1. Not usable: none.
Residual features: **hidden + crop_embeddings** (VAL). Repair only: val 88.5%, test 89.0%, 600 91.7%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 80.1% | 0.0001 | 87.5% | 89.2% | 91.3% | 0.719 | 83.8% | 85.3% -> 84.9% | 87.8% -> 91.8% | 85.7% -> 81.6% |

705 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 54.4% / 0.530 | 1.2% / -0.010 | 879 | 19.0% / 0.246 | 1.0% / -0.000 | 1010 | 97.2% | 88% / 5% (64) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 83.8% | 92.3% | 72.9% | ore carrier (27.6%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 87.7% | 88.9% | 91.5% | 82.4% | 93.0% | 70.2% | 85.7% -> 89.8% |
| 1e-06 | 87.8% | 89.3% | 91.9% | 82.6% | 93.0% | 71.6% | 85.7% -> 91.8% |
| 1e-05 | 87.9% | 89.9% | 93.0% | 83.1% | 92.9% | 74.9% | 85.7% -> 91.8% |
| 0.0001 **(op)** | 87.5% | 89.2% | 91.3% | 83.8% | 92.3% | 72.9% | 87.8% -> 91.8% |
| 0.001 | 85.6% | 88.8% | 90.1% | 85.7% | 90.9% | 75.8% | 85.7% -> 91.8% |
| 0.01 | 82.0% | 86.4% | 87.4% | 89.3% | 88.0% | 72.8% | 83.7% -> 85.7% |
| 0.1 | 78.7% | 83.4% | 85.1% | 93.6% | 84.6% | 65.4% | 81.6% -> 81.6% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 17 / 15, p = 0.86.
Per-class recall (test): ore carrier 92.4%, bulk cargo carrier 75.8%, general cargo ship 93.1%, container ship 100.0%, fishing boat 97.6%, passenger ship -

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.022 | 94.2% | 96.8% | 97.5% |
| combined | 0.022 | 94.2% | 96.8% | 97.5% |

Leakage check (cue-only, 338 test crops with teacher answers): teacher 76.0%, distilled 86.4%, distilled 0/1 68.9%.
Pre-registered H-A among ore/bulk answers (712): heap cue agrees with the answer 89.6%.
