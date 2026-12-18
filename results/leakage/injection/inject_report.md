# Step 54 - leakage put back: same test images, near-duplicate frames added to training

| Split | test blocks | images moved to training | test images left | within 60 s of a training/validation frame: ctrl / leak |
| --- | --- | --- | --- | --- |
| seed0 | 197 | 635 | 2839 | 0.0% / 95.5% |
| seed1 | 184 | 627 | 2826 | 0.0% / 95.0% |
| seed2 | 188 | 627 | 2829 | 0.0% / 95.4% |
| seed3 | 186 | 624 | 2838 | 0.0% / 95.0% |
| seed4 | 183 | 623 | 2820 | 0.0% / 95.2% |

| Method | splits | ctrl | size (same training size, no leakage) | leak | leak - ctrl (points; per split) | size - ctrl |
| --- | --- | --- | --- | --- | --- | --- |
| 1-NN, DINOv2-base | 5 | 78.6 | 78.6 | 94.4 | +15.7 (+15.5, +16.1, +15.9, +15.6, +15.6) | +0.0 |
| Linear probe, DINOv2-base | 5 | 80.6 | 82.1 | 89.8 | +9.2 (+9.2, +9.6, +10.1, +8.3, +8.7) | +1.5 |
| Linear probe, DINOv2-giant | 5 | 83.8 | 84.2 | 92.3 | +8.6 (+9.5, +8.9, +9.4, +7.6, +7.3) | +0.5 |
| Linear probe, Qwen3-VL-2B hidden state | 5 | 82.2 | 82.7 | 88.7 | +6.4 (+6.8, +6.6, +6.8, +6.1, +6.0) | +0.5 |
| FIDES | 1 | 82.8 | 82.0 | 93.2 | +10.4 (+10.4) | -0.8 |
| Feature-matched repair | 1 | 84.5 | 84.1 | 95.0 | +10.5 (+10.5) | -0.4 |
| Evidence route alone | 1 | 72.0 | 72.0 | 75.7 | +3.6 (+3.6) | -0.0 |

Official-split accuracy for reference (Table 2): 1-NN 97.2, DINOv2-base probe 93.6, DINOv2-giant probe 94.7, hidden-state probe 90.5, FIDES 95.8. Only one image in every few of each test passage is put back, so 'leak' is expected to move towards these values, not to reach them.
