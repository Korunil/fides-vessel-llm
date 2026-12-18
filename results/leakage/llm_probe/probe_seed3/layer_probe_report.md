# Layer-by-layer linear probe of the VLM's hidden states

Features: D:\FIDES\outputs\layers_qwen3vl2b (9221 crops). Split: D:\FIDES\data\splits_F_t60\clean\seed3. Same probe as Steps 02/08 (train split, weight decay chosen on val); hidden states z-scored on train, then L2-normalised.
img = mean over image tokens; last = final prompt token (state before the answer). Layer 0 = visual tokens as they enter the language model.

| Features | Layer | Test accuracy | Macro-F1 | 600-crop accuracy | weight decay |
| --- | --- | --- | --- | --- | --- |
| DINOv2 probe (reference) | - | 81.5% | 0.819 | - | - |
| img | 0 | 80.5% | 0.797 | - | 0.0 |
| img | 4 | 83.2% | 0.830 | - | 0.0 |
| img | 8 | 82.4% | 0.818 | - | 0.0 |
| img | 12 | 82.2% | 0.818 | - | 0.0001 |
| img | 16 | 81.5% | 0.810 | - | 0.0 |
| img | 20 | 82.3% | 0.821 | - | 0.0 |
| img | 24 | 80.9% | 0.807 | - | 0.0 |
| img | 28 | 80.9% | 0.809 | - | 0.0001 |
| last | 0 | 15.9% | 0.046 | - | 0.0 |
| last | 4 | 64.1% | 0.607 | - | 0.0 |
| last | 8 | 71.1% | 0.682 | - | 0.0 |
| last | 12 | 76.0% | 0.734 | - | 0.0 |
| last | 16 | 82.8% | 0.828 | - | 0.0001 |
| last | 20 | 81.4% | 0.810 | - | 0.0 |
| last | 24 | 81.5% | 0.812 | - | 0.0 |
| last | 28 | 81.2% | 0.809 | - | 0.0 |
