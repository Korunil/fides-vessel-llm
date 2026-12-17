# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed4: train 2346, val 2272, test 4603 crops (600-sample 600); annotated val crops 142, annotated test crops 325. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.857). Usable cues (14): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1; citable (10): H1 H2 H4 S3 S4 G3 G4 C1 C2 L1. Not usable: F1 (4P/254A), F2 (2P/257A).
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 89.9%, test 86.2%, 600 86.5%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 71.9% | 0.0001 | 88.4% | 83.9% | 83.2% | 0.841 | 81.7% | 78.2% -> 77.5% | 84.9% -> 86.8% | 72.6% -> 77.5% |

4043 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 45.6% / 0.384 | 2.1% / -0.009 | 3094 | 25.1% / 0.234 | 1.5% / 0.003 | 3920 | 94.6% | 84% / 10% (474) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 81.7% | 85.5% | 76.7% | ore carrier (26.5%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 89.0% | 85.2% | 84.0% | 78.8% | 87.6% | 76.3% | 85.5% -> 89.2% |
| 1e-06 | 89.3% | 85.2% | 84.5% | 79.2% | 87.4% | 77.1% | 85.5% -> 88.0% |
| 1e-05 | 89.4% | 84.9% | 84.2% | 79.8% | 86.9% | 77.2% | 85.8% -> 88.0% |
| 0.0001 **(op)** | 88.4% | 83.9% | 83.2% | 81.7% | 85.5% | 76.7% | 84.9% -> 86.8% |
| 0.001 | 86.1% | 81.5% | 80.0% | 85.4% | 82.4% | 76.5% | 82.8% -> 85.5% |
| 0.01 | 82.5% | 76.3% | 75.8% | 91.6% | 77.3% | 64.8% | 77.2% -> 82.5% |
| 0.1 | 79.9% | 73.1% | 71.3% | 96.1% | 74.0% | 49.4% | 72.9% -> 77.5% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 98 / 204, p = 1e-09.
Per-class recall (test): ore carrier 87.8%, bulk cargo carrier 76.6%, general cargo ship 79.4%, container ship 86.5%, fishing boat 88.7%, passenger ship 82.3%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.049 | 87.9% | 90.6% | 93.2% |
| combined | 0.049 | 87.9% | 90.6% | 93.2% |

Hard crops (Step 19, 342): tier A 67.5%; abstained at 90% coverage 26.9%, at 80% 50.3%.

Leakage check (cue-only, 2006 test crops with teacher answers): teacher 74.5%, distilled 76.2%, distilled 0/1 70.8%.
Pre-registered H-A among ore/bulk answers (2096): heap cue agrees with the answer 88.8%.
