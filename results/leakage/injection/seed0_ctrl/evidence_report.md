# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits\injection\seed0_ctrl: train 2342, val 2279, test 3775 crops (600-sample 600); annotated val crops 153, annotated test crops 300. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.850). Usable cues (16): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2; citable (11): H1 H2 H4 S3 S4 G3 G4 C1 C2 L1 F1. Not usable: none.
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 92.3%, test 84.5%, 600 79.0%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 72.0% | 1e-05 | 91.8% | 82.8% | 74.7% | 0.808 | 80.3% | 89.5% -> 84.3% | 79.0% -> 87.3% | 73.3% -> 83.0% |

4281 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 29.7% / 0.262 | 1.3% / -0.010 | 2591 | 13.3% / 0.124 | 0.9% / -0.000 | 3255 | 97.5% | 83% / 12% (449) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 80.3% | 85.6% | 71.1% | ore carrier (26.7%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 91.7% | 83.6% | 76.5% | 79.2% | 86.7% | 71.7% | 80.7% -> 85.3% |
| 1e-06 | 92.0% | 83.5% | 75.8% | 79.5% | 86.5% | 71.7% | 79.3% -> 85.3% |
| 1e-05 **(op)** | 91.8% | 82.8% | 74.7% | 80.3% | 85.6% | 71.1% | 79.0% -> 87.3% |
| 0.0001 | 90.8% | 82.4% | 73.5% | 82.3% | 84.3% | 73.2% | 78.0% -> 86.7% |
| 0.001 | 88.9% | 79.9% | 71.0% | 86.1% | 81.2% | 71.9% | 75.3% -> 89.7% |
| 0.01 | 84.0% | 76.2% | 70.2% | 92.5% | 76.9% | 67.7% | 75.3% -> 84.7% |
| 0.1 | 81.1% | 73.4% | 68.5% | 95.2% | 74.5% | 52.2% | 73.0% -> 82.7% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 59 / 125, p = 1.3e-06.
Per-class recall (test): ore carrier 86.3%, bulk cargo carrier 74.1%, general cargo ship 78.6%, container ship 87.0%, fishing boat 94.9%, passenger ship 50.7%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.048 | 86.9% | 90.4% | 93.3% |
| combined | 0.048 | 86.9% | 90.4% | 93.3% |

Hard crops (Step 19, 286): tier A 68.5%; abstained at 90% coverage 26.9%, at 80% 46.5%.

Leakage check (cue-only, 1658 test crops with teacher answers): teacher 74.8%, distilled 75.2%, distilled 0/1 69.8%.
Pre-registered H-A among ore/bulk answers (1651): heap cue agrees with the answer 85.9%.
