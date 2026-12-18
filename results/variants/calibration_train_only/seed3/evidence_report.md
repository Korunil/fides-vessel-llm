# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed3: train 2346, val 2269, test 4606 crops (600-sample 600); annotated val crops 138, annotated test crops 329. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.857). Usable cues (13): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C4 L1; citable (10): H1 H2 H4 S3 S4 G3 G4 C1 C2 L1. Not usable: C3 (0P/94A), F1 (3P/120A), F2 (1P/123A).
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 90.1%, test 86.6%, 600 84.8%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| soft | 73.9% | 0.0001 | 88.5% | 84.6% | 82.2% | 0.846 | 82.6% | 81.2% -> 36.2% | 83.9% -> 37.4% | 76.3% -> 22.2% |
| hard | 70.0% | 0.0001 | 88.8% | 83.8% | 79.5% | 0.827 | 80.2% | 84.1% -> 73.9% | 83.6% -> 86.3% | 72.0% -> 71.1% |
| intervention-aware 25% | 71.5% | 1e-05 | 89.8% | 85.5% | 82.3% | 0.854 | 78.9% | 87.0% -> 76.8% | 84.8% -> 86.3% | 71.4% -> 74.5% |
| intervention-aware 50% **(chosen)** | 70.9% | 0.0001 | 89.1% | 85.2% | 82.2% | 0.851 | 79.1% | 85.5% -> 77.5% | 84.8% -> 85.1% | 72.0% -> 75.7% |

3866 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| soft | 41.4% / 0.346 | 38.9% / 0.311 | 3136 | 20.1% / 0.194 | 1.6% / 0.003 | 3948 | 95.9% | 84% / 11% (488) |
| hard | 41.5% / 0.357 | 14.8% / 0.100 | 3168 | 21.2% / 0.185 | 1.4% / 0.002 | 4285 | 94.9% | 84% / 11% (556) |
| intervention-aware 25% | 29.1% / 0.248 | 0.9% / -0.011 | 3023 | 12.9% / 0.119 | 0.7% / 0.000 | 3950 | 97.2% | 85% / 10% (499) |
| intervention-aware 50% | 35.5% / 0.300 | 1.3% / -0.010 | 3084 | 18.4% / 0.174 | 0.9% / 0.001 | 3934 | 96.4% | 83% / 12% (491) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| soft | 82.6% | 86.9% | 73.8% | fishing boat (26.0%) |
| hard | 80.2% | 85.3% | 77.9% | ore carrier (24.7%) |
| intervention-aware 25% | 78.9% | 87.6% | 77.7% | fishing boat (26.4%) |
| intervention-aware 50% | 79.1% | 87.0% | 78.1% | fishing boat (26.4%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 89.7% | 85.7% | 83.2% | 77.6% | 88.1% | 77.5% | 84.8% -> 86.0% |
| 1e-06 | 89.9% | 85.7% | 82.8% | 77.6% | 88.0% | 77.5% | 84.5% -> 86.0% |
| 1e-05 | 90.0% | 85.5% | 82.3% | 78.1% | 87.6% | 77.9% | 84.8% -> 86.0% |
| 0.0001 **(op)** | 89.1% | 85.2% | 82.2% | 79.1% | 87.0% | 78.1% | 84.8% -> 85.1% |
| 0.001 | 87.0% | 82.4% | 80.0% | 82.8% | 83.5% | 76.8% | 83.3% -> 83.6% |
| 0.01 | 83.1% | 76.8% | 74.3% | 89.6% | 77.9% | 67.8% | 77.5% -> 80.2% |
| 0.1 | 79.3% | 72.8% | 69.0% | 94.5% | 74.0% | 52.9% | 73.6% -> 76.3% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 85 / 150, p = 2.7e-05.
Per-class recall (test): ore carrier 89.0%, bulk cargo carrier 77.8%, general cargo ship 80.1%, container ship 88.3%, fishing boat 91.6%, passenger ship 76.6%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.042 | 88.8% | 91.6% | 94.1% |
| combined | 0.042 | 88.8% | 91.6% | 94.1% |

Hard crops (Step 19, 343): tier A 65.9%; abstained at 90% coverage 30.3%, at 80% 51.9%.

Leakage check (cue-only, 1997 test crops with teacher answers): teacher 74.7%, distilled 75.6%, distilled 0/1 71.8%.
Pre-registered H-A among ore/bulk answers (2098): heap cue agrees with the answer 88.4%.
