# Layer-by-layer linear probe of the VLM's hidden states

Features: D:\FIDES\outputs\layers_qwen3vl2b (9221 crops). Split: D:\FIDES\data\splits_F_t60\clean\seed4. Same probe as Steps 02/08 (train split, weight decay chosen on val); hidden states z-scored on train, then L2-normalised.
img = mean over image tokens; last = final prompt token (state before the answer). Layer 0 = visual tokens as they enter the language model.

| Features | Layer | Test accuracy | Macro-F1 | 600-crop accuracy | weight decay |
| --- | --- | --- | --- | --- | --- |
| DINOv2 probe (reference) | - | 81.0% | 0.818 | - | - |
| img | 0 | 82.0% | 0.822 | - | 0.0001 |
| img | 4 | 83.1% | 0.831 | - | 0.0001 |
| img | 8 | 82.6% | 0.823 | - | 0.0001 |
| img | 12 | 81.9% | 0.816 | - | 0.0001 |
| img | 16 | 80.9% | 0.805 | - | 0.0 |
| img | 20 | 82.0% | 0.819 | - | 0.0001 |
| img | 24 | 80.1% | 0.798 | - | 0.0 |
| img | 28 | 80.4% | 0.803 | - | 0.0001 |
| last | 0 | 15.9% | 0.046 | - | 0.0 |
| last | 4 | 63.9% | 0.606 | - | 0.0 |
| last | 8 | 71.0% | 0.681 | - | 0.0 |
| last | 12 | 76.0% | 0.737 | - | 0.0 |
| last | 16 | 82.9% | 0.833 | - | 0.0001 |
| last | 20 | 81.3% | 0.811 | - | 0.0 |
| last | 24 | 81.4% | 0.815 | - | 0.0 |
| last | 28 | 81.0% | 0.811 | - | 0.0 |
