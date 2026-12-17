# Accuracy and abstention by image condition (FIDES)

Splits: seed0, seed1, seed2, seed3, seed4 (mean over splits). Abstained = below each split's 80%-coverage threshold (base rate 20%). Hard = wrong for DINOv2, linear and best repair (Step 19, first split only).

## truncated (box at frame edge)

| Value | n (first split) | share of test | accuracy | macro-recall | abstained | tier A | hard | class mix (first split) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yes | 2493 | 54.2% | 78.9% | 78.1% | 23% | 83% | 8.6% | ore 35%, bulk 26%, general 21%, container 10%, fishing 6%, passenger 3% |
| no | 2107 | 45.8% | 87.6% | 82.6% | 17% | 87% | 6.4% | ore 11%, bulk 15%, general 10%, container 11%, fishing 45%, passenger 8% |

## size (box area)

| Value | n (first split) | share of test | accuracy | macro-recall | abstained | tier A | hard | class mix (first split) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tiny < 5k px2 | 262 | 5.6% | 96.0% | 78.3% | 24% | 93% | 2.3% | ore 0%, bulk 1%, general 1%, fishing 98%, passenger 0% |
| small 5-20k | 477 | 10.6% | 93.0% | 81.6% | 16% | 88% | 5.9% | ore 8%, bulk 9%, general 1%, container 0%, fishing 78%, passenger 4% |
| medium 20-80k | 1150 | 24.7% | 76.8% | 75.4% | 25% | 83% | 10.9% | ore 15%, bulk 23%, general 10%, container 10%, fishing 31%, passenger 10% |
| large > 80k | 2711 | 59.2% | 82.4% | 79.3% | 18% | 84% | 7.0% | ore 32%, bulk 23%, general 23%, container 14%, fishing 4%, passenger 4% |

## occluded (>= 10% covered by another box)

| Value | n (first split) | share of test | accuracy | macro-recall | abstained | tier A | hard | class mix (first split) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yes | 1065 | 23.2% | 69.0% | 62.2% | 26% | 82% | 14.5% | ore 38%, bulk 27%, general 10%, container 0%, fishing 20%, passenger 4% |
| no | 3535 | 76.8% | 87.1% | 83.6% | 18% | 86% | 5.5% | ore 19%, bulk 19%, general 18%, container 14%, fishing 25%, passenger 6% |

## crop luminance

| Value | n (first split) | share of test | accuracy | macro-recall | abstained | tier A | hard | class mix (first split) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dark < 60 | 251 | 5.4% | 94.7% | 81.0% | 19% | 88% | 3.6% | ore 23%, bulk 3%, general 35%, container 26%, fishing 10%, passenger 2% |
| dim 60-100 | 917 | 19.9% | 80.8% | 76.0% | 21% | 84% | 9.4% | ore 18%, bulk 36%, general 19%, container 11%, fishing 13%, passenger 2% |
| normal 100-160 | 2938 | 64.1% | 81.2% | 77.5% | 21% | 84% | 8.1% | ore 27%, bulk 20%, general 16%, container 11%, fishing 22%, passenger 4% |
| bright >= 160 | 494 | 10.7% | 91.1% | 87.3% | 14% | 89% | 3.4% | ore 14%, bulk 3%, general 1%, container 1%, fishing 64%, passenger 17% |

## night (frame mean < 60)

| Value | n (first split) | share of test | accuracy | macro-recall | abstained | tier A | hard | class mix (first split) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yes | 11 | 0.2% | 66.1% | 65.0% | 36% | 71% | 54.5% | ore 55%, passenger 45% |
| no | 4589 | 99.8% | 82.9% | 80.1% | 20% | 85% | 7.5% | ore 24%, bulk 21%, general 16%, container 11%, fishing 24%, passenger 5% |

## low contrast (crop SD < 25)

| Value | n (first split) | share of test | accuracy | macro-recall | abstained | tier A | hard | class mix (first split) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yes | 146 | 2.9% | 69.4% | 70.4% | 44% | 82% | 17.1% | ore 4%, bulk 10%, general 8%, container 1%, fishing 57%, passenger 21% |
| no | 4454 | 97.1% | 83.3% | 80.9% | 19% | 85% | 7.3% | ore 24%, bulk 21%, general 16%, container 11%, fishing 23%, passenger 5% |

## crowded (>= 3 vessels in frame)

| Value | n (first split) | share of test | accuracy | macro-recall | abstained | tier A | hard | class mix (first split) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yes | 521 | 11.8% | 86.3% | 78.2% | 26% | 87% | 7.5% | ore 21%, bulk 10%, general 8%, container 3%, fishing 55%, passenger 2% |
| no | 4079 | 88.2% | 82.4% | 80.2% | 19% | 84% | 7.6% | ore 24%, bulk 22%, general 17%, container 12%, fishing 20%, passenger 6% |

## any of: truncated, tiny, occluded, dark, low contrast

| Value | n (first split) | share of test | accuracy | macro-recall | abstained | tier A | hard | class mix (first split) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yes | 3226 | 70.0% | 80.3% | 77.5% | 22% | 84% | 8.6% | ore 29%, bulk 22%, general 18%, container 10%, fishing 18%, passenger 4% |
| no | 1374 | 30.0% | 88.9% | 86.4% | 14% | 86% | 5.1% | ore 11%, bulk 18%, general 11%, container 13%, fishing 38%, passenger 8% |

## Condition vs class: within-class accuracy differences (mean over splits)

For each class with >= 20 test crops in both groups: accuracy(condition) - accuracy(reference); averaged over classes weighted by the condition's crops. Removes the class-mix effect.

| Condition | value vs reference | raw difference | within-class difference | classes used |
| --- | --- | --- | --- | --- |
| truncated (box at frame edge) | yes vs no | -8.6% | -5.9% | 6 |
| size (box area) | tiny < 5k px2 vs large > 80k | +13.6% | +8.6% | 1 |
| size (box area) | small 5-20k vs large > 80k | +10.7% | +8.1% | 4 |
| size (box area) | medium 20-80k vs large > 80k | -5.6% | -3.5% | 6 |
| occluded (>= 10% covered by another box) | yes vs no | -18.0% | -16.0% | 5 |
| crop luminance | dark < 60 vs normal 100-160 | +13.6% | +10.6% | 4 |
| crop luminance | dim 60-100 vs normal 100-160 | -0.4% | +4.1% | 6 |
| crop luminance | bright >= 160 vs normal 100-160 | +9.9% | +7.2% | 3 |
| night (frame mean < 60) | yes vs no | -16.9% | +nan% | 0 |
| low contrast (crop SD < 25) | yes vs no | -13.9% | -15.9% | 2 |
| crowded (>= 3 vessels in frame) | yes vs no | +3.8% | -2.3% | 4 |
| any of: truncated, tiny, occluded, dark, low contrast | yes vs no | -8.7% | -8.8% | 6 |

## Condition-aware abstention (logistic model of 'answer correct', fitted on VAL, scored on TEST)

| Abstention score | AURC | acc @ 90% | acc @ 80% | acc @ 70% | occluded abstained @ 80% | low contrast abstained @ 80% |
| --- | --- | --- | --- | --- | --- | --- |
| confidence only (as in FIDES) | 0.065 | 86.5% | 89.1% | 91.1% | 26% | 44% |
| confidence + tier | 0.075 | 86.4% | 89.0% | 91.0% | 26% | 45% |
| confidence + tier + image conditions | 0.078 | 86.4% | 89.2% | 91.0% | 29% | 32% |

Standardised coefficients (mean over splits; positive = more likely correct): confidence +1.05, tier B +0.18, overlap -0.01, truncated -0.16, log area -0.38, contrast -0.01, luminance +0.10, frame luminance +0.18, vessels in frame -0.10
Box geometry is available at deployment from the detector; only VAL was used to fit this score.

## Why does occlusion cost accuracy on TEST but carry no signal on VAL?

| | VAL | TEST |
| --- | --- | --- |
| share of crops occluded >= 10% | 11.7% | 23.2% |
| accuracy occluded / not | 88.7% / 88.8% | 69.0% / 87.1% |
| within-class difference | +3.4% | -16.0% |
| capture blocks contributing occluded crops | 11 | 48 |
| occluder of a DIFFERENT class (share of occluded) | 27% | 81% |
| accuracy: occluder same class / different class | 95.7% / 70.3% | 82.2% / 65.9% |
| errors under a different-class occluder that name the OCCLUDER's class | 80% | 77% |

Accuracy by covered fraction (share of crops, accuracy; mean over splits):

| Covered by another box | VAL | TEST |
| --- | --- | --- |
| none | 84.6%, 88.8% | 71.6%, 87.5% |
| < 10% | 3.7%, 88.4% | 5.1%, 81.2% |
| 10-30% | 2.8%, 87.3% | 7.2%, 74.9% |
| 30-60% | 6.1%, 89.6% | 8.0%, 71.5% |
| >= 60% | 2.8%, 88.1% | 8.0%, 61.2% |

Reading: if errors under a different-class occluder mostly name the occluder's class, the crop mixes two vessels (ownership confusion). Few VAL blocks with occlusion = the VAL signal is too thin to learn from.

## Pre-declared check: the 'reading the other vessel' signature

Rule fixed before seeing results: flag a crop when another vessel's box covers >= t of its box AND the model predicts the same class for both. Primary t = 30%; two secondary variants. Mean over splits.

### TEST

| Rule | flagged | acc flagged / not | errors caught | different-class-overlap errors caught | AURC (conf only -> + flag) | acc @ 80% (conf -> + flag) | acc @ 90% (conf -> + flag) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| primary: cover >= 30%, same predicted class | 9.2% | 55.5% / 85.7% | 24% | 81% | 0.065 -> 0.054 | 89.1% -> 90.0% | 86.5% -> 86.1% |
| secondary: cover >= 10%, same predicted class | 13.3% | 59.4% / 86.5% | 32% | 79% | 0.065 -> 0.054 | 89.1% -> 89.5% | 86.5% -> 86.6% |
| secondary: cover >= 30%, same predicted class, other box larger | 6.1% | 52.6% / 84.8% | 17% | 58% | 0.065 -> 0.056 | 89.1% -> 90.0% | 86.5% -> 86.6% |

Same-class convoys vs different-class overlaps (overlap >= the rule's t, by TRUE labels):

| Rule | convoy: share / accuracy | convoy crops flagged (cost) | accuracy of flagged convoy crops | different-class: share / accuracy | different-class flagged | accuracy of flagged different-class crops |
| --- | --- | --- | --- | --- | --- | --- |
| primary: cover >= 30%, same predicted class | 2.7% / 78.7% | 79% | 89.6% | 13.4% / 64.3% | 53% | 45.8% |
| secondary: cover >= 10%, same predicted class | 4.8% / 81.8% | 80% | 89.5% | 18.9% / 66.1% | 52% | 48.4% |
| secondary: cover >= 30%, same predicted class, other box larger | 2.7% / 78.7% | 64% | 92.7% | 13.4% / 64.3% | 33% | 37.9% |

### VAL

| Rule | flagged | acc flagged / not | errors caught | different-class-overlap errors caught | AURC (conf only -> + flag) | acc @ 80% (conf -> + flag) | acc @ 90% (conf -> + flag) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| primary: cover >= 30%, same predicted class | 7.2% | 93.1% / 88.4% | 5% | 71% | 0.026 -> 0.033 | 95.4% -> 93.8% | 93.0% -> 90.1% |
| secondary: cover >= 10%, same predicted class | 9.5% | 91.7% / 88.4% | 7% | 80% | 0.026 -> 0.035 | 95.4% -> 93.5% | 93.0% -> 88.7% |
| secondary: cover >= 30%, same predicted class, other box larger | 4.5% | 92.8% / 88.5% | 3% | 45% | 0.026 -> 0.030 | 95.4% -> 94.5% | 93.0% -> 91.4% |

Same-class convoys vs different-class overlaps (overlap >= the rule's t, by TRUE labels):

| Rule | convoy: share / accuracy | convoy crops flagged (cost) | accuracy of flagged convoy crops | different-class: share / accuracy | different-class flagged | accuracy of flagged different-class crops |
| --- | --- | --- | --- | --- | --- | --- |
| primary: cover >= 30%, same predicted class | 6.7% / 95.4% | 94% | 99.4% | 2.2% / 70.3% | 42% | 51.7% |
| secondary: cover >= 10%, same predicted class | 8.5% / 95.7% | 94% | 99.5% | 3.2% / 70.4% | 46% | 49.9% |
| secondary: cover >= 30%, same predicted class, other box larger | 6.7% / 95.4% | 58% | 99.5% | 2.2% / 70.3% | 26% | 49.4% |

Reading: the rule helps if flagged crops are much less accurate than the rest and abstaining on them raises accuracy at fixed coverage; its cost is the share of correctly classified same-class convoy crops it flags.

## Blind review (Step 27) by condition

| Condition | value | gold items | 'cannot tell' | vessel-type pages: 'not one of the six' |
| --- | --- | --- | --- | --- |
| truncated (box at frame edge) | yes | 142 | 13% | 6% (47) |
| truncated (box at frame edge) | no | 143 | 11% | 34% (35) |
| size (box area) | tiny < 5k px2 | 13 | 31% | 0% (1) |
| size (box area) | small 5-20k | 24 | 25% | 0% (2) |
| size (box area) | medium 20-80k | 80 | 15% | 38% (24) |
| size (box area) | large > 80k | 168 | 7% | 11% (55) |
| occluded (>= 10% covered by another box) | yes | 65 | 17% | 19% (16) |
| occluded (>= 10% covered by another box) | no | 220 | 10% | 18% (66) |
| crop luminance | dark < 60 | 22 | 14% | 20% (5) |
| crop luminance | dim 60-100 | 41 | 5% | 6% (18) |
| crop luminance | normal 100-160 | 186 | 13% | 18% (55) |
| crop luminance | bright >= 160 | 36 | 14% | 75% (4) |
| night (frame mean < 60) | yes | 2 | 100% | nan% (0) |
| night (frame mean < 60) | no | 283 | 11% | 18% (82) |
| low contrast (crop SD < 25) | yes | 9 | 33% | 0% (1) |
| low contrast (crop SD < 25) | no | 276 | 11% | 19% (81) |
| crowded (>= 3 vessels in frame) | yes | 27 | 7% | 0% (5) |
| crowded (>= 3 vessels in frame) | no | 258 | 12% | 19% (77) |
| any of: truncated, tiny, occluded, dark, low contrast | yes | 201 | 13% | 12% (60) |
| any of: truncated, tiny, occluded, dark, low contrast | no | 84 | 10% | 36% (22) |
