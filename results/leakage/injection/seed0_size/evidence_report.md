# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits\injection\seed0_size: train 3135, val 1486, test 3775 crops (600-sample 600); annotated val crops 93, annotated test crops 300. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.867). Usable cues (16): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2; citable (12): H1 H2 H4 S3 S4 G3 G4 C1 C2 L1 F1 F2. Not usable: none.
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 98.0%, test 84.1%, 600 76.7%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 72.0% | 0.0001 | 97.3% | 82.0% | 73.0% | 0.795 | 80.5% | 98.9% -> 89.2% | 76.0% -> 86.3% | 72.7% -> 82.0% |

4281 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 42.0% / 0.365 | 1.1% / -0.016 | 2639 | 22.2% / 0.210 | 1.3% / 0.001 | 3261 | 95.0% | 83% / 12% (449) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 80.5% | 85.0% | 69.8% | fishing boat (27.7%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 98.2% | 82.9% | 74.7% | 77.6% | 87.2% | 67.8% | 78.0% -> 85.0% |
| 1e-06 | 98.3% | 82.6% | 74.3% | 78.0% | 86.9% | 67.5% | 78.0% -> 86.0% |
| 1e-05 | 98.1% | 82.5% | 73.8% | 78.5% | 86.4% | 68.4% | 78.3% -> 86.0% |
| 0.0001 **(op)** | 97.3% | 82.0% | 73.0% | 80.5% | 85.0% | 69.8% | 76.0% -> 86.3% |
| 0.001 | 94.2% | 80.3% | 73.5% | 84.7% | 82.1% | 69.8% | 76.3% -> 88.7% |
| 0.01 | 86.8% | 76.0% | 69.8% | 91.8% | 77.0% | 65.0% | 75.7% -> 88.3% |
| 0.1 | 82.2% | 73.0% | 67.2% | 96.6% | 73.8% | 50.8% | 73.7% -> 82.0% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 64 / 143, p = 4.1e-08.
Per-class recall (test): ore carrier 84.5%, bulk cargo carrier 74.0%, general cargo ship 81.2%, container ship 82.8%, fishing boat 94.8%, passenger ship 46.3%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.054 | 85.7% | 89.2% | 92.3% |
| combined | 0.054 | 85.7% | 89.2% | 92.3% |

Hard crops (Step 19, 286): tier A 67.8%; abstained at 90% coverage 23.8%, at 80% 43.7%.

Leakage check (cue-only, 1658 test crops with teacher answers): teacher 75.8%, distilled 74.7%, distilled 0/1 69.2%.
Pre-registered H-A among ore/bulk answers (1612): heap cue agrees with the answer 87.6%.
