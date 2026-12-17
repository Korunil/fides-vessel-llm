# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_campaign\hold_20171012-1012: train 4805, val 2285, test 837 crops (600-sample 428); annotated val crops 204, annotated test crops 56. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.867). Usable cues (16): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2; citable (12): H1 H2 H4 S3 S4 G3 G4 C1 C2 C4 L1 F1. Not usable: none.
Residual features: **hidden + crop_embeddings** (VAL). Repair only: val 88.8%, test 90.4%, 600 85.5%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 84.2% | 0.0001 | 88.6% | 90.2% | 85.0% | 0.837 | 86.6% | 81.9% -> 81.4% | 83.9% -> 83.9% | 87.5% -> 71.4% |

810 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 18.1% / 0.222 | 0.5% / -0.013 | 562 | 5.7% / 0.093 | 0.4% / 0.004 | 788 | 96.1% | 81% / 9% (116) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 86.6% | 93.4% | 69.6% | general cargo ship (43.2%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 88.8% | 89.0% | 84.1% | 85.3% | 93.4% | 63.4% | 83.9% -> 82.1% |
| 1e-06 | 88.8% | 89.8% | 84.8% | 86.0% | 93.5% | 67.5% | 83.9% -> 82.1% |
| 1e-05 | 89.2% | 90.3% | 85.0% | 86.7% | 93.4% | 70.3% | 83.9% -> 82.1% |
| 0.0001 **(op)** | 88.6% | 90.2% | 85.0% | 86.6% | 93.4% | 69.6% | 83.9% -> 83.9% |
| 0.001 | 86.3% | 89.8% | 84.6% | 86.7% | 93.3% | 67.6% | 85.7% -> 80.4% |
| 0.01 | 80.7% | 88.3% | 83.2% | 89.1% | 91.2% | 64.8% | 85.7% -> 73.2% |
| 0.1 | 76.7% | 87.0% | 82.2% | 91.6% | 89.2% | 62.9% | 87.5% -> 66.1% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 4 / 6, p = 0.75.
Per-class recall (test): ore carrier 99.7%, bulk cargo carrier 78.9%, general cargo ship 91.4%, container ship 100.0%, fishing boat 38.3%, passenger ship 89.1%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.017 | 93.5% | 96.3% | 98.0% |
| combined | 0.017 | 93.5% | 96.3% | 98.0% |

Leakage check (cue-only, 353 test crops with teacher answers): teacher 89.0%, distilled 91.8%, distilled 0/1 90.1%.
Pre-registered H-A among ore/bulk answers (432): heap cue agrees with the answer 92.6%.
