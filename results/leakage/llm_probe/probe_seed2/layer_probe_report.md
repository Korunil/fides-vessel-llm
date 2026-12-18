# Layer-by-layer linear probe of the VLM's hidden states

Features: D:\FIDES\outputs\layers_qwen3vl2b (9221 crops). Split: D:\FIDES\data\splits_F_t60\clean\seed2. Same probe as Steps 02/08 (train split, weight decay chosen on val); hidden states z-scored on train, then L2-normalised.
img = mean over image tokens; last = final prompt token (state before the answer). Layer 0 = visual tokens as they enter the language model.

| Features | Layer | Test accuracy | Macro-F1 | 600-crop accuracy | weight decay |
| --- | --- | --- | --- | --- | --- |
| DINOv2 probe (reference) | - | 80.1% | 0.809 | - | - |
| img | 0 | 81.1% | 0.801 | - | 0.0001 |
| img | 4 | 81.4% | 0.802 | - | 0.0001 |
| img | 8 | 80.3% | 0.780 | - | 0.0 |
| img | 12 | 80.9% | 0.796 | - | 0.0001 |
| img | 16 | 79.8% | 0.777 | - | 0.0 |
| img | 20 | 81.5% | 0.804 | - | 0.0001 |
| img | 24 | 80.7% | 0.804 | - | 0.0001 |
| img | 28 | 80.4% | 0.800 | - | 0.0 |
| last | 0 | 23.8% | 0.064 | - | 0.0 |
| last | 4 | 62.5% | 0.588 | - | 0.0 |
| last | 8 | 69.0% | 0.656 | - | 0.0 |
| last | 12 | 73.7% | 0.701 | - | 0.0 |
| last | 16 | 82.0% | 0.817 | - | 0.0 |
| last | 20 | 81.2% | 0.802 | - | 0.0 |
| last | 24 | 81.4% | 0.801 | - | 0.0 |
| last | 28 | 81.2% | 0.807 | - | 0.0 |
