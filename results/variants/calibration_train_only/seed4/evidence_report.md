# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed4: train 2346, val 2272, test 4603 crops (600-sample 600); annotated val crops 142, annotated test crops 325. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.857). Usable cues (13): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C4 L1; citable (10): H1 H2 H4 S3 S4 G3 G4 C1 C2 L1. Not usable: C3 (0P/94A), F1 (3P/120A), F2 (1P/123A).
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 89.9%, test 86.2%, 600 86.5%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| soft | 74.4% | 0.0001 | 88.2% | 84.3% | 84.3% | 0.846 | 82.8% | 78.9% -> 15.5% | 85.2% -> 27.1% | 76.9% -> 22.5% |
| hard **(chosen)** | 70.3% | 0.0001 | 88.2% | 83.7% | 83.2% | 0.832 | 79.9% | 80.3% -> 73.9% | 84.6% -> 85.8% | 72.9% -> 72.0% |
| intervention-aware 25% | 72.0% | 0.0001 | 88.7% | 84.6% | 83.7% | 0.848 | 80.2% | 81.7% -> 73.2% | 85.8% -> 86.8% | 72.6% -> 74.8% |
| intervention-aware 50% | 71.6% | 0.0001 | 88.6% | 84.4% | 83.7% | 0.846 | 80.7% | 79.6% -> 73.2% | 85.8% -> 87.7% | 72.6% -> 76.0% |

3808 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| soft | 42.2% / 0.350 | 57.8% / 0.506 | 3102 | 20.7% / 0.195 | 1.7% / 0.003 | 3898 | 95.8% | 84% / 10% (470) |
| hard | 40.8% / 0.351 | 14.7% / 0.100 | 3161 | 20.8% / 0.181 | 1.4% / 0.001 | 4255 | 94.9% | 85% / 10% (551) |
| intervention-aware 25% | 39.2% / 0.327 | 2.4% / -0.008 | 3093 | 19.9% / 0.185 | 1.1% / 0.001 | 3924 | 96.1% | 84% / 10% (487) |
| intervention-aware 50% | 46.3% / 0.390 | 1.8% / -0.011 | 3109 | 24.4% / 0.224 | 1.6% / 0.003 | 3929 | 95.2% | 84% / 10% (481) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| soft | 82.8% | 87.0% | 71.6% | fishing boat (25.9%) |
| hard | 79.9% | 85.6% | 76.2% | fishing boat (24.6%) |
| intervention-aware 25% | 80.2% | 86.9% | 75.1% | fishing boat (26.7%) |
| intervention-aware 50% | 80.7% | 86.2% | 76.9% | ore carrier (26.2%) |

## 3b Accuracy vs evidence dial (hard; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 88.5% | 85.5% | 85.0% | 77.0% | 88.2% | 76.4% | 86.5% -> 87.7% |
| 1e-06 | 88.6% | 85.2% | 84.3% | 77.3% | 87.9% | 76.1% | 86.2% -> 87.4% |
| 1e-05 | 88.8% | 85.0% | 84.3% | 77.9% | 87.5% | 76.2% | 86.2% -> 87.4% |
| 0.0001 **(op)** | 88.2% | 83.7% | 83.2% | 79.9% | 85.6% | 76.2% | 84.6% -> 85.8% |
| 0.001 | 85.1% | 80.2% | 79.0% | 85.1% | 81.1% | 75.1% | 82.2% -> 80.9% |
| 0.01 | 79.7% | 74.8% | 72.5% | 93.1% | 75.0% | 72.2% | 77.5% -> 74.2% |
| 0.1 | 76.6% | 71.5% | 69.8% | 98.4% | 71.4% | 80.8% | 73.8% -> 73.2% |

## 4 Chosen mode: hard

McNemar on test vs repair only: 103 / 218, p = 1.3e-10.
Per-class recall (test): ore carrier 88.5%, bulk cargo carrier 77.4%, general cargo ship 77.7%, container ship 90.0%, fishing boat 87.1%, passenger ship 77.2%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.047 | 87.6% | 90.6% | 93.4% |
| combined | 0.047 | 87.6% | 90.6% | 93.4% |

Hard crops (Step 19, 342): tier A 73.1%; abstained at 90% coverage 25.1%, at 80% 44.7%.

Leakage check (cue-only, 2006 test crops with teacher answers): teacher 74.8%, distilled 75.9%, distilled 0/1 72.6%.
Pre-registered H-A among ore/bulk answers (2106): heap cue agrees with the answer 88.7%.
