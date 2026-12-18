# Layer-by-layer linear probe of the VLM's hidden states

Features: D:\FIDES\outputs\layers_qwen3vl2b (9221 crops). Split: D:\FIDES\data\SeaShips7000\SeaShips29\ImageSets\Main. Same probe as Steps 02/08 (train split, weight decay chosen on val); hidden states z-scored on train, then L2-normalised.
img = mean over image tokens; last = final prompt token (state before the answer). Layer 0 = visual tokens as they enter the language model.

| Features | Layer | Test accuracy | Macro-F1 | 600-crop accuracy | weight decay |
| --- | --- | --- | --- | --- | --- |
| DINOv2 probe (reference) | - | 93.6% | 0.936 | - | - |
| img | 0 | 93.6% | 0.938 | - | 0.0 |
| img | 4 | 95.0% | 0.951 | - | 0.0 |
| img | 8 | 94.2% | 0.943 | - | 0.0 |
| img | 12 | 94.0% | 0.941 | - | 0.0 |
| img | 16 | 93.8% | 0.938 | - | 0.0 |
| img | 20 | 93.3% | 0.936 | - | 0.0 |
| img | 24 | 93.7% | 0.937 | - | 0.0 |
| img | 28 | 93.8% | 0.938 | - | 0.0 |
| last | 0 | 22.9% | 0.062 | - | 0.0 |
| last | 4 | 85.8% | 0.857 | - | 0.0 |
| last | 8 | 86.2% | 0.861 | - | 0.0 |
| last | 12 | 88.3% | 0.886 | - | 0.0 |
| last | 16 | 90.5% | 0.907 | - | 0.0 |
| last | 20 | 90.5% | 0.906 | - | 0.0 |
| last | 24 | 89.3% | 0.893 | - | 0.0 |
| last | 28 | 88.3% | 0.882 | - | 0.0 |
