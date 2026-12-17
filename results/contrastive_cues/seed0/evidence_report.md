# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed0: train 2342, val 2279, test 4600 crops (600-sample 600); annotated val crops 153, annotated test crops 300. Every choice on training CV or VAL.

Cue heads: **direct (--verify scores)**, ridge 1000.0 (CV r with the teacher 0.796). Usable cues (16): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2; citable (11): H1 H4 S4 G3 G4 C1 C2 C4 L1 F1 F2. Not usable: none.
Residual features: **emb_giant_224_cls** (VAL). Repair only: val 92.1%, test 83.2%, 600 81.5%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 73.7% | 0.0001 | 91.4% | 83.2% | 82.5% | 0.830 | 81.5% | 88.9% -> 83.0% | 81.7% -> 84.0% | 76.0% -> 62.0% |

4281 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 17.8% / 0.168 | 1.4% / -0.004 | 3164 | 15.1% / 0.148 | 1.6% / 0.003 | 3194 | 93.6% | 79% / 15% (315) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 81.5% | 86.3% | 70.0% | fishing boat (28.3%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 92.2% | 84.4% | 83.5% | 78.7% | 88.4% | 69.6% | 84.3% -> 85.7% |
| 1e-06 | 92.3% | 84.2% | 83.3% | 78.8% | 88.2% | 69.3% | 83.7% -> 85.3% |
| 1e-05 | 92.1% | 84.0% | 83.5% | 79.5% | 87.8% | 69.1% | 83.3% -> 85.3% |
| 0.0001 **(op)** | 91.4% | 83.2% | 82.5% | 81.5% | 86.3% | 70.0% | 81.7% -> 84.0% |
| 0.001 | 88.8% | 81.3% | 82.5% | 84.5% | 83.5% | 69.4% | 82.7% -> 86.3% |
| 0.01 | 81.1% | 76.3% | 80.0% | 87.0% | 79.9% | 52.3% | 80.7% -> 62.7% |
| 0.1 | 74.2% | 70.4% | 76.2% | 89.1% | 75.9% | 25.0% | 76.7% -> 55.0% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 192 / 190, p = 0.96.
Per-class recall (test): ore carrier 84.3%, bulk cargo carrier 68.5%, general cargo ship 79.4%, container ship 97.5%, fishing boat 93.7%, passenger ship 71.5%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.049 | 87.2% | 90.4% | 93.4% |
| combined | 0.049 | 87.2% | 90.4% | 93.4% |

Hard crops (Step 19, 349): tier A 73.4%; abstained at 90% coverage 28.4%, at 80% 48.1%.

Leakage check (cue-only, 4600 test crops with teacher answers): teacher 72.0%, distilled 72.0%, distilled 0/1 60.8%.
Pre-registered H-A among ore/bulk answers (1912): heap cue agrees with the answer 81.8%.
