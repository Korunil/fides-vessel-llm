# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_campaign\hold_20170818-0822: train 1690, val 958, test 5279 crops (600-sample 600); annotated val crops 71, annotated test crops 416. Every choice on training CV or VAL.

Cue heads: **direct (--verify scores)**, ridge 1000.0 (CV r with the teacher 0.772). Usable cues (13): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C4 L1; citable (8): H1 H4 S4 G3 C1 C2 C4 L1. Not usable: C3 (0P/102A), F1 (0P/146A), F2 (0P/146A).
Residual features: **emb_giant_224_cls** (VAL). Repair only: val 91.5%, test 77.7%, 600 77.7%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 61.3% | 0.001 | 87.1% | 73.8% | 73.3% | 0.743 | 70.7% | 83.1% -> 84.5% | 75.2% -> 60.1% | 63.2% -> 43.0% |

4796 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 49.0% / 0.359 | 7.3% / 0.021 | 3394 | 16.2% / 0.148 | 4.0% / 0.014 | 3472 | 74.1% | 71% / 22% (381) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 70.7% | 77.7% | 64.4% | fishing boat (31.3%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 87.5% | 75.7% | 75.5% | 62.9% | 84.1% | 61.6% | 76.0% -> 78.1% |
| 1e-06 | 87.2% | 75.6% | 75.3% | 63.1% | 83.8% | 61.7% | 75.2% -> 77.6% |
| 1e-05 | 87.4% | 75.2% | 75.7% | 63.6% | 83.2% | 61.1% | 75.5% -> 76.7% |
| 0.0001 | 87.8% | 74.4% | 75.0% | 65.1% | 81.8% | 60.6% | 74.5% -> 70.9% |
| 0.001 **(op)** | 87.1% | 73.8% | 73.3% | 70.7% | 77.7% | 64.4% | 75.2% -> 60.1% |
| 0.01 | 82.6% | 70.9% | 71.0% | 81.8% | 70.9% | 71.1% | 71.9% -> 52.9% |
| 0.1 | 76.7% | 62.3% | 64.3% | 88.3% | 64.4% | 46.6% | 60.8% -> 42.8% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 385 / 589, p = 6.7e-11.
Per-class recall (test): ore carrier 87.6%, bulk cargo carrier 65.1%, general cargo ship 67.7%, container ship 92.3%, fishing boat 71.3%, passenger ship 68.0%

Abstention score = confidence - 0.0 x (tier B) - 0.1 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.126 | 77.6% | 81.2% | 84.5% |
| combined | 0.119 | 77.7% | 81.2% | 84.2% |

Leakage check (cue-only, 5279 test crops with teacher answers): teacher 61.4%, distilled 61.4%, distilled 0/1 46.6%.
Pre-registered H-A among ore/bulk answers (2282): heap cue agrees with the answer 82.9%.
