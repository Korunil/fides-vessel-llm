# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_campaign\hold_20170818-0822: train 1690, val 958, test 5279 crops (600-sample 600); annotated val crops 71, annotated test crops 416. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 100.0 (CV r with the teacher 0.750). Usable cues (13): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C4 L1; citable (12): H1 H2 H4 S2 S3 S4 G3 G4 C1 C2 C4 L1. Not usable: C3 (0P/102A), F1 (0P/146A), F2 (0P/146A).
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 92.9%, test 79.1%, 600 80.8%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 69.4% | 0.0001 | 90.9% | 73.9% | 75.0% | 0.757 | 73.2% | 90.1% -> 94.4% | 75.5% -> 82.5% | 69.5% -> 72.6% |

4796 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 57.9% / 0.483 | 9.4% / 0.030 | 3502 | 15.9% / 0.124 | 3.3% / 0.006 | 4043 | 89.7% | 71% / 15% (565) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 73.2% | 83.3% | 48.3% | fishing boat (40.2%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 91.5% | 74.8% | 76.8% | 70.1% | 85.3% | 50.3% | 75.5% -> 82.5% |
| 1e-06 | 91.9% | 74.7% | 76.5% | 71.4% | 84.4% | 50.3% | 75.5% -> 82.5% |
| 1e-05 | 91.6% | 74.3% | 76.2% | 72.1% | 83.9% | 49.6% | 76.2% -> 82.9% |
| 0.0001 **(op)** | 90.9% | 73.9% | 75.0% | 73.2% | 83.3% | 48.3% | 75.5% -> 82.5% |
| 0.001 | 90.3% | 73.9% | 73.7% | 76.3% | 81.9% | 48.1% | 75.5% -> 82.0% |
| 0.01 | 87.9% | 73.4% | 72.5% | 82.5% | 78.8% | 48.2% | 74.8% -> 79.6% |
| 0.1 | 83.1% | 69.0% | 65.7% | 88.4% | 73.6% | 33.4% | 71.4% -> 77.2% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 234 / 509, p = 2.7e-24.
Per-class recall (test): ore carrier 90.4%, bulk cargo carrier 63.7%, general cargo ship 78.0%, container ship 75.7%, fishing boat 70.1%, passenger ship 68.9%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.107 | 77.3% | 81.3% | 84.6% |
| combined | 0.107 | 77.3% | 81.3% | 84.6% |

Leakage check (cue-only, 2504 test crops with teacher answers): teacher 66.7%, distilled 60.5%, distilled 0/1 60.1%.
Pre-registered H-A among ore/bulk answers (2427): heap cue agrees with the answer 81.1%.
