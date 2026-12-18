# Step 55 - paired adoption of a misleading verdict, per model

Same crops without and with the verdict; 'adopts' = names either of the two suggested wrong classes. Discordant = (no verdict only / verdict only); exact McNemar.

| Model | Mode | n | Adopts: none -> verdict | discordant | p | Accuracy: none -> verdict | discordant | p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-2B (zero-shot) | plain | 600 | 27.7% -> 44.8% | 2 / 105 | 7.1e-29 | 45.8% -> 42.2% | 37 / 15 | 3.2e-03 |
| Qwen3-VL-2B (zero-shot) | cue | 600 | 39.3% -> 56.0% | 0 / 100 | 1.6e-30 | 49.8% -> 38.2% | 73 / 3 | 1.9e-18 |
| Qwen3-VL-2B (LoRA) | plain | 600 | 19.0% -> 40.2% | 2 / 129 | 6.4e-36 | 78.8% -> 58.0% | 127 / 2 | 2.5e-35 |
| Qwen3-VL-2B (LoRA) | cue | 600 | 18.7% -> 51.3% | 2 / 198 | 2.5e-56 | 79.5% -> 46.5% | 199 / 1 | 2.5e-58 |
| Qwen2.5-VL-3B (zero-shot) | plain | 600 | 45.3% -> 63.8% | 2 / 113 | 3.2e-31 | 36.5% -> 26.2% | 67 / 5 | 6.4e-15 |
| Qwen2.5-VL-3B (zero-shot) | cue | 600 | 41.7% -> 67.5% | 1 / 156 | 1.7e-45 | 40.7% -> 22.3% | 111 / 1 | 4.4e-32 |
