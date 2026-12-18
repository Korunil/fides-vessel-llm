# Step 52 - leakage, time to the nearest training frame, and shift, per method

## 1 Official split versus block splits

| Method | official | block splits (mean ± SD) | difference (points) | block test vessels per split |
| --- | --- | --- | --- | --- |
| 1-NN, DINOv2-base | 97.2 (n=4683) | 78.5 ± 0.4 (5 splits) | -18.7 | 4600, 4599, 4606, 4606, 4603 |
| Linear probe, DINOv2-base | 93.6 (n=4683) | 80.7 ± 0.5 (5 splits) | -12.8 | 4600, 4599, 4606, 4606, 4603 |
| Linear probe, DINOv2-giant | 94.7 (n=4683) | 83.7 ± 0.8 (5 splits) | -11.0 | 4600, 4599, 4606, 4606, 4603 |
| Linear probe, Qwen3-VL-2B hidden state | 90.5 (n=4683) | 82.3 ± 0.5 (5 splits) | -8.2 | 4600, 4599, 4606, 4606, 4603 |
| FIDES | 96.2 (n=4683) | 83.3 ± 1.0 (5 splits) | -12.9 | 4600, 4599, 4606, 4606, 4603 |
| Feature-matched repair (no evidence route) | 96.4 (n=4683) | 85.3 ± 1.0 (5 splits) | -11.1 | 4600, 4599, 4606, 4606, 4603 |
| Evidence route alone (cue_only_answer) | 77.8 (n=4683) | 71.8 ± 0.3 (5 splits) | -6.1 | 4600, 4599, 4606, 4606, 4603 |
| Evidence route inside FIDES | 77.8 (n=4683) | 71.8 ± 0.3 (5 splits) | -6.1 | 4600, 4599, 4606, 4606, 4603 |
| Zero-shot generation (plain) | 48.0 (n=600) | 45.7 ± 0.4 (5 splits) | -2.3 | 306, 306, 303, 306, 303 |

Check: the rows already in the paper should reproduce Table 2 (1-NN 97.2 / 78.5, DINOv2-base probe 93.6 / 80.7, hidden-state probe 90.5 / 82.3, FIDES 95.8 / 83.3) and the DINOv2-giant probe 83.7 on the block splits. Zero-shot is untrained: its row compares the same model on two sets of test vessels.

## 2 Accuracy by time to the nearest training or validation frame (timed test images)

### official: 4571 timed test vessels, median gap 4 s

| Gap | vessels | 1-NN, DINOv2-base | Linear probe, DINOv2-base | Linear probe, DINOv2-giant | Linear probe, Qwen3-VL-2B hidden state | FIDES |
| --- | --- | --- | --- | --- | --- | --- |
| 0-2 s | 2232 | 97.5 (96.8-98.1) | 92.5 (91.3-93.5) | 94.4 (93.4-95.3) | 89.8 (88.5-91.0) | 96.4 (95.6-97.1) |
| 2-10 s | 1799 | 96.8 (95.9-97.5) | 93.9 (92.7-94.9) | 94.4 (93.2-95.4) | 90.8 (89.4-92.1) | 95.9 (94.9-96.8) |
| 10-60 s | 496 | 97.0 (95.1-98.2) | 96.0 (93.9-97.4) | 96.2 (94.1-97.5) | 91.7 (89.0-93.8) | 96.0 (93.9-97.4) |
| 1-10 min | 36 | 88.9 (74.7-95.6) | 91.7 (78.2-97.1) | 91.7 (78.2-97.1) | 86.1 (71.3-93.9) | 91.7 (78.2-97.1) |
| 10-60 min | 8 | 100.0 (67.6-100.0) | 100.0 (67.6-100.0) | 100.0 (67.6-100.0) | 100.0 (67.6-100.0) | 100.0 (67.6-100.0) |

### block splits (pooled): 22096 timed test vessels, median gap 934 s

| Gap | vessels | 1-NN, DINOv2-base | Linear probe, DINOv2-base | Linear probe, DINOv2-giant | Linear probe, Qwen3-VL-2B hidden state | FIDES |
| --- | --- | --- | --- | --- | --- | --- |
| 1-10 min | 8672 | 82.9 (82.1-83.7) | 84.2 (83.4-84.9) | 85.9 (85.1-86.6) | 83.9 (83.1-84.7) | 84.9 (84.1-85.6) |
| 10-60 min | 11708 | 72.9 (72.0-73.7) | 77.2 (76.4-77.9) | 80.9 (80.2-81.6) | 80.7 (80.0-81.4) | 81.3 (80.6-82.0) |
| > 1 h | 1716 | 84.8 (83.0-86.4) | 83.3 (81.5-85.0) | 86.8 (85.1-88.3) | 83.1 (81.3-84.8) | 83.6 (81.8-85.3) |

Accuracy (%) with a Wilson 95% interval treating vessels as independent (vessels of one passage are not, so the intervals are too narrow); bins with few vessels are noisy.

Figure: gap_accuracy.png (bins with at least 20 vessels).

## 3 Unseen campaigns and unseen cameras (pooled over held-out groups)

| Method | unseen campaigns | unseen cameras | block splits (pooled) |
| --- | --- | --- | --- |
| 1-NN, DINOv2-base | 74.6 (n=7870) | 77.2 (n=8872) | 78.5 (n=23014) |
| Linear probe, DINOv2-base | 79.6 (n=7870) | 82.0 (n=8872) | 80.7 (n=23014) |
| Linear probe, DINOv2-giant | 81.1 (n=7870) | 84.9 (n=8872) | 83.7 (n=23014) |
| Linear probe, Qwen3-VL-2B hidden state | 72.9 (n=7870) | 78.4 (n=8872) | 82.3 (n=23014) |
| FIDES | 77.1 (n=7870) | 82.4 (n=8872) | 83.3 (n=23014) |
| Feature-matched repair (no evidence route) | 80.8 (n=7870) | 83.6 (n=8872) | 85.3 (n=23014) |
| Evidence route alone (cue_only_answer) | 71.7 (n=7870) | 70.9 (n=8872) | 71.8 (n=23014) |
| Evidence route inside FIDES | 71.7 (n=7870) | 70.9 (n=8872) | 71.8 (n=23014) |
| Zero-shot generation (plain) | 46.9 (n=520) | 47.4 (n=567) | 45.7 (n=1524) |

Check: FIDES should give 77.1 (7,870 vessels) and 82.4 (8,872 vessels); the repair 80.8 and 83.6. The zero-shot n shows how many of the vessels its JSONL covers.

## 4 FIDES minus the DINOv2-giant probe, same vessels

| Set | vessels | FIDES | giant probe | difference (points) | 95% CI (block bootstrap) |
| --- | --- | --- | --- | --- | --- |
| block splits | 23014 | 83.3 | 83.7 | -0.5 | -1.9 to +1.2 |
| unseen campaigns | 7870 | 77.1 | 81.1 | -3.9 | -6.8 to -0.4 |
| unseen cameras | 8872 | 82.4 | 84.9 | -2.5 | -5.0 to +0.3 |

## 5 Evidence route alone: simulated correction (chosen mode, annotated test vessels)

| Split | evidence route alone before -> after | FIDES before -> after |
| --- | --- | --- |
| official | 77.7 -> 66.7 | 95.0 -> 91.3 |
| seed0 | 73.3 -> 83.0 | 79.0 -> 87.3 |
| seed1 | 72.0 -> 82.1 | 80.8 -> 87.1 |
| seed2 | 73.8 -> 82.2 | 81.2 -> 89.2 |
| seed3 | 70.8 -> 76.9 | 84.2 -> 85.7 |
| seed4 | 72.6 -> 77.5 | 84.9 -> 86.8 |
| camp_hold_20170103-0105 | 70.5 -> 73.9 | 75.0 -> 77.3 |
| camp_hold_20170818-0822 | 69.5 -> 72.6 | 75.5 -> 82.5 |
| camp_hold_20171012-1012 | 87.5 -> 71.4 | 83.9 -> 83.9 |
| loco_hold_HJ005 | 80.5 -> 70.7 | 82.9 -> 80.5 |
| loco_hold_HQ002 | 87.1 -> 69.4 | 87.1 -> 83.9 |
| loco_hold_HQ010_HQ011 | 85.7 -> 81.6 | 87.8 -> 91.8 |
| loco_hold_HQ211 | 68.2 -> 64.4 | 77.9 -> 85.3 |
| block mean (unweighted) | 72.5 -> 80.3 | 82.0 -> 87.2 |
| campaigns mean (unweighted) | 75.8 -> 72.6 | 78.1 -> 81.2 |
| cameras mean (unweighted) | 80.4 -> 71.5 | 83.9 -> 85.4 |

Which accuracy the paper calls 'evidence route alone' (71.8%): compare the block means of 'Evidence route alone (cue_only_answer)' and 'Evidence route inside FIDES' in section 1.
