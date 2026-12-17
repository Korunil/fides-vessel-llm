# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed4: train 2346, val 2272, test 4603 crops (600-sample 600); annotated val crops 142, annotated test crops 325. Every choice on training CV or VAL.

Cue heads: **direct (--verify scores)**, ridge 1000.0 (CV r with the teacher 0.809). Usable cues (14): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1; citable (10): H1 H4 S4 G3 G4 C1 C2 C3 C4 L1. Not usable: F1 (4P/254A), F2 (2P/257A).
Residual features: **emb_giant_224_cls** (VAL). Repair only: val 90.5%, test 84.3%, 600 86.2%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 71.3% | 1e-05 | 89.5% | 84.9% | 86.3% | 0.851 | 76.4% | 87.3% -> 76.8% | 88.0% -> 87.7% | 74.8% -> 61.5% |

4043 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 13.7% / 0.117 | 1.2% / -0.005 | 2937 | 11.9% / 0.110 | 1.1% / 0.002 | 3297 | 92.7% | 83% / 12% (394) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 76.4% | 88.1% | 74.6% | fishing boat (27.9%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 89.8% | 84.9% | 86.5% | 75.3% | 88.7% | 73.1% | 87.4% -> 88.3% |
| 1e-06 | 89.7% | 84.9% | 86.5% | 75.6% | 88.6% | 73.7% | 87.4% -> 88.0% |
| 1e-05 **(op)** | 89.5% | 84.9% | 86.3% | 76.4% | 88.1% | 74.6% | 88.0% -> 87.7% |
| 0.0001 | 88.0% | 83.8% | 85.0% | 78.1% | 86.5% | 74.3% | 84.3% -> 87.7% |
| 0.001 | 85.7% | 81.4% | 82.3% | 80.5% | 83.6% | 72.1% | 82.8% -> 85.8% |
| 0.01 | 77.7% | 76.0% | 78.2% | 83.6% | 79.5% | 58.1% | 79.1% -> 69.8% |
| 0.1 | 72.5% | 71.1% | 74.2% | 87.7% | 75.2% | 41.9% | 75.4% -> 56.0% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 156 / 128, p = 0.11.
Per-class recall (test): ore carrier 87.6%, bulk cargo carrier 71.8%, general cargo ship 81.1%, container ship 98.0%, fishing boat 91.0%, passenger ship 81.9%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.040 | 88.8% | 92.5% | 94.5% |
| combined | 0.040 | 88.8% | 92.5% | 94.5% |

Hard crops (Step 19, 342): tier A 61.7%; abstained at 90% coverage 31.9%, at 80% 53.2%.

Leakage check (cue-only, 4603 test crops with teacher answers): teacher 71.0%, distilled 71.0%, distilled 0/1 57.8%.
Pre-registered H-A among ore/bulk answers (2004): heap cue agrees with the answer 80.1%.
