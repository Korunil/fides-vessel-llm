# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed4: train 2346, val 2272, test 4603 crops (600-sample 600); annotated val crops 142, annotated test crops 325. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.857). Usable cues (14): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1; citable (10): H1 H2 H4 S3 S4 G3 G4 C1 C2 L1. Not usable: F1 (4P/254A), F2 (2P/257A).
Residual features: **emb_giant_224_cls** (VAL). Repair only: val 90.5%, test 84.3%, 600 86.2%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 71.9% | 1e-05 | 89.7% | 84.2% | 83.2% | 0.845 | 79.2% | 81.0% -> 76.1% | 87.1% -> 85.8% | 72.6% -> 77.5% |

4043 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 39.2% / 0.332 | 1.8% / -0.010 | 3079 | 19.1% / 0.177 | 1.2% / 0.002 | 3893 | 94.9% | 84% / 11% (481) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 79.2% | 87.0% | 73.4% | ore carrier (26.5%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 90.1% | 84.2% | 83.3% | 77.8% | 87.6% | 72.4% | 87.1% -> 86.8% |
| 1e-06 | 90.0% | 84.4% | 83.3% | 78.0% | 87.6% | 72.7% | 87.1% -> 86.2% |
| 1e-05 **(op)** | 89.7% | 84.2% | 83.2% | 79.2% | 87.0% | 73.4% | 87.1% -> 85.8% |
| 0.0001 | 87.5% | 82.9% | 82.8% | 81.9% | 85.1% | 73.2% | 85.8% -> 86.5% |
| 0.001 | 84.8% | 79.7% | 78.7% | 87.4% | 80.7% | 72.7% | 81.5% -> 85.8% |
| 0.01 | 81.2% | 75.0% | 72.0% | 93.7% | 75.9% | 61.9% | 74.8% -> 78.8% |
| 0.1 | 78.7% | 72.7% | 70.5% | 96.4% | 73.6% | 47.3% | 72.6% -> 77.8% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 210 / 216, p = 0.81.
Per-class recall (test): ore carrier 87.0%, bulk cargo carrier 75.3%, general cargo ship 79.8%, container ship 88.1%, fishing boat 90.4%, passenger ship 83.5%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.046 | 88.2% | 91.6% | 94.0% |
| combined | 0.046 | 88.2% | 91.6% | 94.0% |

Hard crops (Step 19, 342): tier A 60.5%; abstained at 90% coverage 26.6%, at 80% 49.7%.

Leakage check (cue-only, 2006 test crops with teacher answers): teacher 74.5%, distilled 76.2%, distilled 0/1 70.8%.
Pre-registered H-A among ore/bulk answers (2077): heap cue agrees with the answer 86.8%.
