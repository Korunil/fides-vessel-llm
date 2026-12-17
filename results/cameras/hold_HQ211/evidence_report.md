# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_loco\hold_HQ211: train 1897, val 1989, test 5287 crops (600-sample 600); annotated val crops 98, annotated test crops 421. Every choice on training CV or VAL.

Cue heads: **img_L16**, ridge 1000.0 (CV r with the teacher 0.823). Usable cues (13): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C4 L1; citable (10): H1 H2 H4 S3 S4 G3 G4 C1 C2 L1. Not usable: C3 (0P/126A), F1 (0P/174A), F2 (0P/174A).
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 92.0%, test 79.5%, 600 78.2%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 66.0% | 1e-05 | 91.9% | 78.2% | 74.8% | 0.774 | 75.3% | 92.9% -> 84.7% | 77.9% -> 85.3% | 68.2% -> 64.4% |

4861 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 42.1% / 0.364 | 4.5% / 0.015 | 3816 | 14.3% / 0.123 | 1.4% / 0.002 | 3980 | 95.5% | 80% / 11% (503) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 75.3% | 82.6% | 64.9% | fishing boat (26.5%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 92.3% | 78.1% | 73.2% | 73.3% | 83.5% | 63.0% | 78.6% -> 85.7% |
| 1e-06 | 92.2% | 78.2% | 74.2% | 73.6% | 83.5% | 63.4% | 78.6% -> 86.0% |
| 1e-05 **(op)** | 91.9% | 78.2% | 74.8% | 75.3% | 82.6% | 64.9% | 77.9% -> 85.3% |
| 0.0001 | 90.8% | 77.3% | 74.2% | 76.9% | 81.2% | 64.3% | 76.7% -> 84.8% |
| 0.001 | 88.4% | 75.3% | 73.2% | 80.7% | 78.6% | 61.4% | 75.3% -> 83.1% |
| 0.01 | 84.8% | 72.3% | 71.5% | 85.2% | 75.3% | 54.7% | 74.1% -> 75.5% |
| 0.1 | 82.8% | 68.9% | 68.8% | 89.6% | 71.9% | 42.9% | 72.2% -> 67.2% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 167 / 235, p = 0.00081.
Per-class recall (test): ore carrier 90.3%, bulk cargo carrier 69.6%, general cargo ship 84.1%, container ship 83.4%, fishing boat 77.2%, passenger ship 55.4%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.062 | 82.4% | 86.6% | 90.7% |
| combined | 0.062 | 82.4% | 86.6% | 90.7% |

Leakage check (cue-only, 2498 test crops with teacher answers): teacher 70.7%, distilled 67.4%, distilled 0/1 61.9%.
Pre-registered H-A among ore/bulk answers (2059): heap cue agrees with the answer 83.0%.
