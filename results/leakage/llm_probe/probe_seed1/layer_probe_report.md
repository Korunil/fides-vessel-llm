# Layer-by-layer linear probe of the VLM's hidden states

Features: D:\FIDES\outputs\layers_qwen3vl2b (9221 crops). Split: D:\FIDES\data\splits_F_t60\clean\seed1. Same probe as Steps 02/08 (train split, weight decay chosen on val); hidden states z-scored on train, then L2-normalised.
img = mean over image tokens; last = final prompt token (state before the answer). Layer 0 = visual tokens as they enter the language model.

| Features | Layer | Test accuracy | Macro-F1 | 600-crop accuracy | weight decay |
| --- | --- | --- | --- | --- | --- |
| DINOv2 probe (reference) | - | 80.5% | 0.810 | - | - |
| img | 0 | 80.2% | 0.781 | - | 0.0 |
| img | 4 | 81.5% | 0.797 | - | 0.0001 |
| img | 8 | 80.1% | 0.773 | - | 0.0 |
| img | 12 | 81.0% | 0.793 | - | 0.0001 |
| img | 16 | 80.6% | 0.788 | - | 0.0001 |
| img | 20 | 81.5% | 0.800 | - | 0.0001 |
| img | 24 | 80.7% | 0.801 | - | 0.0001 |
| img | 28 | 80.3% | 0.794 | - | 0.0 |
| last | 0 | 23.8% | 0.064 | - | 0.0 |
| last | 4 | 60.4% | 0.566 | - | 0.0 |
| last | 8 | 68.6% | 0.648 | - | 0.0 |
| last | 12 | 73.1% | 0.692 | - | 0.0 |
| last | 16 | 82.1% | 0.815 | - | 0.0001 |
| last | 20 | 81.4% | 0.803 | - | 0.0 |
| last | 24 | 81.0% | 0.794 | - | 0.0 |
| last | 28 | 81.1% | 0.805 | - | 0.0 |
