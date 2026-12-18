# Layer-by-layer linear probe of the VLM's hidden states

Features: D:\FIDES\outputs\layers_qwen3vl2b (9221 crops). Split: D:\FIDES\data\splits_F_t60\clean\seed0. Same probe as Steps 02/08 (train split, weight decay chosen on val); hidden states z-scored on train, then L2-normalised.
img = mean over image tokens; last = final prompt token (state before the answer). Layer 0 = visual tokens as they enter the language model.

| Features | Layer | Test accuracy | Macro-F1 | 600-crop accuracy | weight decay |
| --- | --- | --- | --- | --- | --- |
| DINOv2 probe (reference) | - | 80.5% | 0.808 | - | - |
| img | 0 | 80.1% | 0.778 | - | 0.0 |
| img | 4 | 81.8% | 0.799 | - | 0.0001 |
| img | 8 | 80.6% | 0.777 | - | 0.0 |
| img | 12 | 80.2% | 0.780 | - | 0.0 |
| img | 16 | 80.5% | 0.787 | - | 0.0001 |
| img | 20 | 81.7% | 0.803 | - | 0.0001 |
| img | 24 | 80.9% | 0.803 | - | 0.0001 |
| img | 28 | 80.6% | 0.798 | - | 0.0 |
| last | 0 | 23.8% | 0.064 | - | 0.0 |
| last | 4 | 61.0% | 0.572 | - | 0.0 |
| last | 8 | 67.9% | 0.643 | - | 0.0 |
| last | 12 | 72.8% | 0.691 | - | 0.0 |
| last | 16 | 81.9% | 0.814 | - | 0.0 |
| last | 20 | 81.3% | 0.801 | - | 0.0 |
| last | 24 | 81.2% | 0.797 | - | 0.0 |
| last | 28 | 80.8% | 0.800 | - | 0.0 |
