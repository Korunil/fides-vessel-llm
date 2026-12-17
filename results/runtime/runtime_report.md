# Runtime and GPU memory

NVIDIA GeForce RTX 3060 (12.0 GB); Qwen/Qwen3-VL-2B-Instruct bf16; DINOv2 facebook/dinov2-giant fp16; torch 2.5.1+cu121, transformers 5.8.0. 100 test crops timed after 5 warm-up crops, batch size 1, crops resized to fit 448 px. Times include image loading and preprocessing.

Model weights in GPU memory: VLM 3.96 GB, DINOv2 2.12 GB.

| Pipeline | median per crop | 90th percentile | crops / s | peak GPU memory | new tokens |
| --- | --- | --- | --- | --- | --- |
| FIDES, decision + cited cues (one pass) | 146 ms | 154 ms | 6.8 | 6.20 GB |  |
| FIDES core without the DINOv2 image features | 96 ms | 103 ms | 10.2 | 6.19 GB |  |
| FIDES, with the answer written | 333 ms | 384 ms | 3.0 | 6.23 GB |  |
| Free generation, class name | 236 ms | 275 ms | 4.3 | 6.13 GB | 4 |
| 16 label-free yes/no questions (one pass each) | 1651 ms | 1765 ms | 0.6 | 6.16 GB |  |
| Free generation, JSON with cues + explanation | 4294 ms | 9986 ms | 0.2 | 6.22 GB | 115 |

FIDES (decision + cues) takes 9% of the time needed to ask the 16 cue questions one by one.
