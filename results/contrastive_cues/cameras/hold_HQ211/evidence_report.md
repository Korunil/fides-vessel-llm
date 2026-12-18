# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_loco\hold_HQ211: train 1897, val 1989, test 5287 crops (600-sample 600); annotated val crops 98, annotated test crops 421. Every choice on training CV or VAL.

Cue heads: **direct (--verify scores)**, ridge 1000.0 (CV r with the teacher 0.767). Usable cues (13): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C4 L1; citable (8): H1 H4 S4 G3 C1 C2 C4 L1. Not usable: C3 (0P/126A), F1 (0P/174A), F2 (0P/174A).
Residual features: **emb_giant_224_cls** (VAL). Repair only: val 91.4%, test 80.5%, 600 81.8%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 62.6% | 1e-05 | 91.0% | 80.2% | 81.0% | 0.798 | 66.7% | 91.8% -> 92.9% | 82.7% -> 83.8% | 63.9% -> 66.3% |

4861 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 15.3% / 0.124 | 3.2% / 0.004 | 3310 | 9.4% / 0.086 | 1.4% / 0.002 | 3340 | 94.0% | 77% / 15% (353) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 66.7% | 85.8% | 68.9% | fishing boat (26.6%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 92.0% | 79.3% | 80.8% | 65.3% | 86.0% | 66.8% | 82.4% -> 82.9% |
| 1e-06 | 91.7% | 79.6% | 81.2% | 65.5% | 86.1% | 67.4% | 82.7% -> 82.9% |
| 1e-05 **(op)** | 91.0% | 80.2% | 81.0% | 66.7% | 85.8% | 68.9% | 82.7% -> 83.8% |
| 0.0001 | 90.1% | 80.1% | 81.0% | 68.6% | 84.3% | 70.8% | 81.7% -> 82.4% |
| 0.001 | 88.1% | 78.6% | 80.2% | 73.1% | 80.8% | 72.6% | 77.9% -> 81.7% |
| 0.01 | 79.0% | 72.6% | 75.2% | 84.3% | 72.1% | 75.7% | 72.9% -> 77.9% |
| 0.1 | 72.1% | 64.8% | 68.3% | 94.1% | 65.1% | 61.0% | 64.4% -> 67.2% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 176 / 194, p = 0.38.
Per-class recall (test): ore carrier 89.9%, bulk cargo carrier 53.8%, general cargo ship 79.1%, container ship 94.7%, fishing boat 87.8%, passenger ship 74.9%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.070 | 84.3% | 87.5% | 89.8% |
| combined | 0.070 | 84.3% | 87.5% | 89.8% |

Leakage check (cue-only, 5287 test crops with teacher answers): teacher 61.5%, distilled 61.5%, distilled 0/1 49.2%.
Pre-registered H-A among ore/bulk answers (1806): heap cue agrees with the answer 75.1%.
