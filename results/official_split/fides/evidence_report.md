# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\SeaShips7000\SeaShips29\ImageSets\Main: train 2279, val 2259, test 4683 crops (600-sample 600); annotated val crops 152, annotated test crops 300. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.865). Usable cues (15): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F2; citable (11): H1 H2 H4 S3 S4 G3 G4 C1 C2 C4 L1. Not usable: F1 (4P/278A).
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 96.6%, test 96.4%, 600 95.5%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 77.8% | 1e-05 | 96.8% | 96.2% | 95.3% | 0.961 | 79.6% | 96.7% -> 94.7% | 95.0% -> 91.3% | 77.7% -> 66.7% |

4032 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 11.1% / 0.115 | 0.3% / -0.007 | 3413 | 4.1% / 0.050 | 0.4% / -0.000 | 4119 | 98.1% | 80% / 11% (435) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 79.6% | 97.0% | 93.2% | fishing boat (25.9%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 96.9% | 96.5% | 95.2% | 79.2% | 97.4% | 92.9% | 95.0% -> 92.7% |
| 1e-06 | 96.9% | 96.5% | 95.2% | 79.3% | 97.4% | 93.0% | 95.3% -> 92.0% |
| 1e-05 **(op)** | 96.8% | 96.2% | 95.3% | 79.6% | 97.0% | 93.2% | 95.0% -> 91.3% |
| 0.0001 | 95.6% | 95.5% | 95.0% | 80.4% | 96.1% | 92.8% | 94.3% -> 90.3% |
| 0.001 | 93.3% | 92.4% | 93.2% | 83.2% | 92.6% | 91.0% | 89.7% -> 83.7% |
| 0.01 | 87.1% | 86.2% | 88.8% | 88.5% | 86.8% | 81.4% | 82.7% -> 74.3% |
| 0.1 | 82.2% | 80.2% | 83.5% | 93.3% | 81.9% | 57.0% | 75.0% -> 67.7% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 27 / 35, p = 0.37.
Per-class recall (test): ore carrier 97.1%, bulk cargo carrier 93.4%, general cargo ship 95.4%, container ship 98.9%, fishing boat 97.6%, passenger ship 94.8%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.003 | 99.0% | 99.5% | 99.8% |
| combined | 0.003 | 99.0% | 99.5% | 99.8% |

Hard crops (Step 19, 159): tier A 40.3%; abstained at 90% coverage 54.7%, at 80% 79.2%.

Leakage check (cue-only, 2014 test crops with teacher answers): teacher 79.0%, distilled 83.2%, distilled 0/1 74.1%.
Pre-registered H-A among ore/bulk answers (2041): heap cue agrees with the answer 85.7%.
