# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_campaign\hold_20170103-0105: train 2466, val 3707, test 1754 crops (600-sample 546); annotated val crops 265, annotated test crops 88. Every choice on training CV or VAL.

Cue heads: **direct (--verify scores)**, ridge 1000.0 (CV r with the teacher 0.849). Usable cues (16): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2; citable (12): H1 H4 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2. Not usable: none.
Residual features: **emb_giant_224_cls** (VAL). Repair only: val 85.8%, test 86.1%, 600 88.5%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 64.6% | 0.0001 | 86.2% | 82.0% | 85.0% | 0.785 | 66.9% | 83.8% -> 81.9% | 79.5% -> 81.8% | 79.5% -> 76.1% |

1281 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 24.4% / 0.205 | 2.7% / -0.005 | 1250 | 25.9% / 0.214 | 1.2% / 0.001 | 1335 | 92.3% | 87% / 10% (99) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 66.9% | 87.5% | 71.0% | bulk cargo carrier (31.6%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 86.8% | 84.4% | 86.8% | 63.5% | 91.7% | 71.9% | 79.5% -> 81.8% |
| 1e-06 | 86.8% | 84.6% | 87.0% | 63.7% | 91.5% | 72.5% | 79.5% -> 81.8% |
| 1e-05 | 86.6% | 84.5% | 87.9% | 65.3% | 90.5% | 73.2% | 80.7% -> 81.8% |
| 0.0001 **(op)** | 86.2% | 82.0% | 85.0% | 66.9% | 87.5% | 71.0% | 79.5% -> 81.8% |
| 0.001 | 84.7% | 78.1% | 82.4% | 71.9% | 82.1% | 67.7% | 81.8% -> 73.9% |
| 0.01 | 79.7% | 70.6% | 73.6% | 81.6% | 72.6% | 61.8% | 77.3% -> 72.7% |
| 0.1 | 71.5% | 67.5% | 66.7% | 89.4% | 68.8% | 57.0% | 76.1% -> 69.3% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 45 / 116, p = 2.1e-08.
Per-class recall (test): ore carrier 88.1%, bulk cargo carrier 65.4%, general cargo ship 96.3%, container ship 86.9%, fishing boat 86.3%, passenger ship 78.3%

Abstention score = confidence - 0.0 x (tier B) - 0.1 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.050 | 86.3% | 90.5% | 93.5% |
| combined | 0.064 | 86.0% | 89.9% | 92.4% |

Leakage check (cue-only, 1754 test crops with teacher answers): teacher 61.2%, distilled 61.2%, distilled 0/1 55.9%.
Pre-registered H-A among ore/bulk answers (937): heap cue agrees with the answer 80.3%.
