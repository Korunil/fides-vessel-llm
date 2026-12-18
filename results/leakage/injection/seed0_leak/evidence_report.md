# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits\injection\seed0_leak: train 3167, val 2279, test 3775 crops (600-sample 600); annotated val crops 153, annotated test crops 300. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.865). Usable cues (16): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2; citable (11): H1 H2 H4 S3 S4 G3 G4 C1 C2 L1 F1. Not usable: none.
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 92.6%, test 95.0%, 600 92.7%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 75.7% | 0.0001 | 92.4% | 93.2% | 91.0% | 0.932 | 79.7% | 86.9% -> 81.0% | 94.0% -> 94.0% | 76.7% -> 81.0% |

4281 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 27.8% / 0.265 | 0.5% / -0.011 | 2754 | 15.2% / 0.166 | 0.7% / -0.000 | 3267 | 96.4% | 85% / 11% (439) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 79.7% | 94.0% | 90.1% | fishing boat (26.8%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 92.5% | 95.3% | 93.0% | 77.7% | 96.4% | 91.4% | 95.7% -> 95.0% |
| 1e-06 | 92.7% | 95.2% | 92.3% | 77.8% | 96.3% | 91.4% | 96.0% -> 95.0% |
| 1e-05 | 92.7% | 94.8% | 92.3% | 78.3% | 95.8% | 91.4% | 95.3% -> 94.7% |
| 0.0001 **(op)** | 92.4% | 93.2% | 91.0% | 79.7% | 94.0% | 90.1% | 94.0% -> 94.0% |
| 0.001 | 89.0% | 89.0% | 85.3% | 83.7% | 89.5% | 86.0% | 89.3% -> 92.0% |
| 0.01 | 84.4% | 82.8% | 81.3% | 89.7% | 83.5% | 76.5% | 84.0% -> 88.7% |
| 0.1 | 80.7% | 78.0% | 77.2% | 94.0% | 79.4% | 55.8% | 80.3% -> 76.7% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 24 / 93, p = 8.9e-11.
Per-class recall (test): ore carrier 90.4%, bulk cargo carrier 91.1%, general cargo ship 93.2%, container ship 98.0%, fishing boat 97.9%, passenger ship 83.9%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.009 | 96.9% | 98.6% | 99.3% |
| combined | 0.009 | 96.9% | 98.6% | 99.3% |

Hard crops (Step 19, 286): tier A 57.0%; abstained at 90% coverage 50.7%, at 80% 79.7%.

Leakage check (cue-only, 1658 test crops with teacher answers): teacher 76.8%, distilled 80.1%, distilled 0/1 69.7%.
Pre-registered H-A among ore/bulk answers (1660): heap cue agrees with the answer 85.1%.
