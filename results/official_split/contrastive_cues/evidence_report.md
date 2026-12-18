# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\SeaShips7000\SeaShips29\ImageSets\Main: train 2279, val 2259, test 4683 crops (600-sample 600); annotated val crops 152, annotated test crops 300. Every choice on training CV or VAL.

Cue heads: **direct (--verify scores)**, ridge 1000.0 (CV r with the teacher 0.849). Usable cues (15): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F2; citable (10): H1 H4 S4 G3 G4 C1 C2 C4 L1 F2. Not usable: F1 (4P/278A).
Residual features: **emb_giant_224_cls** (VAL). Repair only: val 96.1%, test 95.7%, 600 96.5%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 74.1% | 1e-05 | 95.9% | 95.3% | 95.5% | 0.952 | 75.4% | 96.1% -> 92.1% | 94.3% -> 88.0% | 73.7% -> 55.0% |

4032 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 6.2% / 0.066 | 0.8% / -0.000 | 3049 | 4.8% / 0.050 | 0.5% / 0.001 | 3228 | 97.4% | 80% / 12% (266) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 75.4% | 96.6% | 91.4% | fishing boat (28.3%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 96.3% | 95.8% | 95.8% | 75.0% | 97.1% | 92.0% | 95.7% -> 90.7% |
| 1e-06 | 96.1% | 95.8% | 95.7% | 75.1% | 97.0% | 92.0% | 95.7% -> 89.7% |
| 1e-05 **(op)** | 95.9% | 95.3% | 95.5% | 75.4% | 96.6% | 91.4% | 94.3% -> 88.0% |
| 0.0001 | 93.9% | 93.8% | 94.3% | 76.5% | 95.0% | 89.7% | 91.0% -> 85.3% |
| 0.001 | 90.7% | 89.9% | 91.3% | 80.0% | 90.6% | 86.8% | 87.0% -> 77.7% |
| 0.01 | 83.2% | 82.9% | 85.5% | 86.9% | 83.6% | 78.4% | 80.0% -> 66.0% |
| 0.1 | 76.8% | 76.0% | 79.2% | 92.1% | 77.9% | 53.8% | 75.7% -> 47.7% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 47 / 67, p = 0.075.
Per-class recall (test): ore carrier 96.2%, bulk cargo carrier 91.8%, general cargo ship 94.6%, container ship 99.3%, fishing boat 96.3%, passenger ship 96.0%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.005 | 98.4% | 99.3% | 99.6% |
| combined | 0.005 | 98.4% | 99.3% | 99.6% |

Hard crops (Step 19, 159): tier A 43.4%; abstained at 90% coverage 51.6%, at 80% 71.1%.

Leakage check (cue-only, 4683 test crops with teacher answers): teacher 76.5%, distilled 76.5%, distilled 0/1 56.4%.
Pre-registered H-A among ore/bulk answers (2040): heap cue agrees with the answer 82.2%.
