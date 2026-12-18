# Step 48 - runtime of the contrastive-cue baseline (SigLIP cues + DINOv2-giant residual)

NVIDIA GeForce RTX 3060; google/siglip-so400m-patch14-384 and facebook/dinov2-giant (torch.float16); 100 test crops after 5 warm-up crops, batch size 1, image loading and preprocessing included; only these two models loaded.

| Pipeline | median | 90th percentile | peak GPU memory | weights (SigLIP / DINOv2-giant) |
| --- | --- | --- | --- | --- |
| SigLIP cues + DINOv2-giant, class and cited cues | 101 ms | 105 ms | 3.80 GB | 1.66 / 2.12 GB |
