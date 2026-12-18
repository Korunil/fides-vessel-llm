# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed0: train 2342, val 2279, test 4600 crops (600-sample 600); annotated val crops 153, annotated test crops 300. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.850). Usable cues (16): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2; citable (11): H1 H2 H4 S3 S4 G3 G4 C1 C2 L1 F1. Not usable: none.
Residual features: **emb_giant_224_cls** (VAL). Repair only: val 92.1%, test 83.2%, 600 81.5%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 72.1% | 1e-05 | 92.4% | 82.0% | 77.5% | 0.797 | 79.8% | 91.5% -> 81.7% | 79.0% -> 86.7% | 73.3% -> 83.0% |

4281 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 32.9% / 0.284 | 1.4% / -0.012 | 3175 | 16.0% / 0.155 | 1.0% / 0.001 | 4012 | 96.0% | 82% / 13% (461) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 79.8% | 85.6% | 67.8% | ore carrier (26.9%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 92.6% | 83.0% | 79.8% | 77.8% | 87.2% | 68.3% | 82.0% -> 85.7% |
| 1e-06 | 92.6% | 82.6% | 79.0% | 78.1% | 86.8% | 67.7% | 81.3% -> 85.7% |
| 1e-05 **(op)** | 92.4% | 82.0% | 77.5% | 79.8% | 85.6% | 67.8% | 79.0% -> 86.7% |
| 0.0001 | 90.7% | 81.2% | 76.0% | 82.6% | 83.6% | 69.8% | 77.7% -> 88.3% |
| 0.001 | 87.3% | 78.7% | 74.7% | 87.9% | 80.1% | 68.6% | 76.0% -> 90.3% |
| 0.01 | 82.6% | 74.9% | 72.7% | 94.2% | 75.7% | 61.7% | 74.0% -> 83.7% |
| 0.1 | 80.2% | 73.0% | 70.7% | 95.9% | 74.0% | 49.2% | 72.3% -> 82.3% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 175 / 232, p = 0.0054.
Per-class recall (test): ore carrier 83.6%, bulk cargo carrier 73.1%, general cargo ship 80.1%, container ship 85.5%, fishing boat 95.1%, passenger ship 48.1%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.050 | 86.5% | 90.5% | 93.3% |
| combined | 0.050 | 86.5% | 90.5% | 93.3% |

Hard crops (Step 19, 349): tier A 67.0%; abstained at 90% coverage 28.4%, at 80% 50.1%.

Leakage check (cue-only, 1967 test crops with teacher answers): teacher 75.4%, distilled 75.9%, distilled 0/1 70.5%.
Pre-registered H-A among ore/bulk answers (1980): heap cue agrees with the answer 85.6%.
