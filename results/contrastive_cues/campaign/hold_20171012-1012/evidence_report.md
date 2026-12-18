# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_campaign\hold_20171012-1012: train 4805, val 2285, test 837 crops (600-sample 428); annotated val crops 204, annotated test crops 56. Every choice on training CV or VAL.

Cue heads: **direct (--verify scores)**, ridge 1000.0 (CV r with the teacher 0.846). Usable cues (16): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2; citable (12): H1 H4 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2. Not usable: none.
Residual features: **emb_giant_224_cls** (VAL). Repair only: val 86.1%, test 91.4%, 600 85.7%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 82.0% | 1e-05 | 86.7% | 92.2% | 87.6% | 0.874 | 83.6% | 83.8% -> 76.5% | 89.3% -> 85.7% | 92.9% -> 82.1% |

810 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 4.0% / 0.060 | 1.0% / 0.002 | 724 | 2.4% / 0.036 | 0.5% / 0.001 | 762 | 96.2% | 71% / 21% (77) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 83.6% | 95.1% | 77.4% | general cargo ship (35.1%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 87.2% | 90.7% | 85.7% | 82.2% | 95.1% | 70.5% | 85.7% -> 85.7% |
| 1e-06 | 87.1% | 91.4% | 86.9% | 82.7% | 95.2% | 73.1% | 87.5% -> 85.7% |
| 1e-05 **(op)** | 86.7% | 92.2% | 87.6% | 83.6% | 95.1% | 77.4% | 89.3% -> 85.7% |
| 0.0001 | 86.1% | 93.4% | 90.2% | 85.1% | 94.9% | 84.8% | 96.4% -> 85.7% |
| 0.001 | 81.4% | 91.6% | 88.8% | 86.7% | 93.1% | 82.0% | 94.6% -> 83.9% |
| 0.01 | 75.6% | 87.7% | 85.0% | 92.4% | 88.0% | 84.4% | 92.9% -> 80.4% |
| 0.1 | 68.2% | 85.4% | 80.6% | 94.7% | 85.8% | 79.5% | 94.6% -> 80.4% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 17 / 10, p = 0.25.
Per-class recall (test): ore carrier 99.0%, bulk cargo carrier 78.9%, general cargo ship 95.1%, container ship 100.0%, fishing boat 55.3%, passenger ship 89.1%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.014 | 95.5% | 97.0% | 98.3% |
| combined | 0.014 | 95.5% | 97.0% | 98.3% |

Leakage check (cue-only, 837 test crops with teacher answers): teacher 82.9%, distilled 82.9%, distilled 0/1 78.3%.
Pre-registered H-A among ore/bulk answers (409): heap cue agrees with the answer 87.8%.
