# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers

Routing: **sequential**. Split D:\FIDES\data\splits_F_t60\clean\seed0: train 2342, val 2279, test 4600 crops (600-sample 600); annotated val crops 153, annotated test crops 300. Every choice on training CV or VAL.

Cue heads: **direct (--verify scores)**, ridge 1000.0 (CV r with the teacher 0.796). Usable cues (16): H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2; citable (11): H1 H4 S4 G3 G4 C1 C2 C4 L1 F1 F2. Not usable: none.
Residual features: **hidden + emb_giant_224_cls** (VAL). Repair only: val 92.3%, test 84.7%, 600 82.0%.

## 1 Evidence-route training modes

Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation intervention) .

| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% **(chosen)** | 73.7% | 0.0001 | 91.7% | 83.8% | 82.2% | 0.835 | 81.7% | 88.2% -> 84.3% | 81.3% -> 84.3% | 76.0% -> 62.0% |

4281 test cue answers replaced by annotations (P -> 1, A -> 0; N kept).

## 2 Faithfulness (test split)

Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).

| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intervention-aware 50% | 15.8% / 0.149 | 1.1% / -0.003 | 3158 | 14.2% / 0.135 | 1.1% / 0.003 | 3191 | 94.5% | 79% / 16% (316) |

## 3 Evidence tiers (test)

Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.

| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |
| --- | --- | --- | --- | --- |
| intervention-aware 50% | 81.7% | 86.5% | 71.9% | fishing boat (28.3%) |

## 3b Accuracy vs evidence dial (intervention-aware 50%; residual penalty, test)

| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 92.0% | 84.8% | 83.0% | 79.5% | 88.2% | 71.3% | 83.0% -> 84.7% |
| 1e-06 | 92.1% | 84.6% | 82.8% | 79.8% | 88.0% | 71.0% | 82.7% -> 84.7% |
| 1e-05 | 92.1% | 84.4% | 83.3% | 80.5% | 87.4% | 72.0% | 83.0% -> 84.0% |
| 0.0001 **(op)** | 91.7% | 83.8% | 82.2% | 81.7% | 86.5% | 71.9% | 81.3% -> 84.3% |
| 0.001 | 90.3% | 82.8% | 80.8% | 84.2% | 84.6% | 73.1% | 80.3% -> 85.7% |
| 0.01 | 86.4% | 80.8% | 81.8% | 87.3% | 82.2% | 70.7% | 81.7% -> 82.7% |
| 0.1 | 77.0% | 73.8% | 78.8% | 88.3% | 78.3% | 40.2% | 79.3% -> 61.7% |

## 4 Chosen mode: intervention-aware 50%

McNemar on test vs repair only: 108 / 145, p = 0.023.
Per-class recall (test): ore carrier 87.5%, bulk cargo carrier 71.4%, general cargo ship 77.3%, container ship 95.5%, fishing boat 93.5%, passenger ship 68.2%

Abstention score = confidence - 0.0 x (tier B) - 0.0 x (present citable cues against the answer); weights on VAL.

| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |
| --- | --- | --- | --- | --- |
| confidence only | 0.045 | 87.5% | 90.6% | 93.4% |
| combined | 0.045 | 87.5% | 90.6% | 93.4% |

Hard crops (Step 19, 349): tier A 70.5%; abstained at 90% coverage 24.4%, at 80% 45.0%.

Leakage check (cue-only, 4600 test crops with teacher answers): teacher 72.0%, distilled 72.0%, distilled 0/1 60.8%.
Pre-registered H-A among ore/bulk answers (1985): heap cue agrees with the answer 81.7%.
