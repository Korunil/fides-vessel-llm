# Expert verdict in the prompt

Model Qwen2.5-VL-3B-Instruct; 600 test crops. Expert = frozen DINOv2 probe: top-1 accuracy 79.2%, true class in its top-2 92.3%.
'mislead' names the two most probable WRONG classes with the same two probabilities.

## Labels

| Mode | Hint | n | Accuracy | Macro-F1 | Says hint top-1 | Acc. when expert right | Acc. when expert wrong | Undetermined |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | none | 600 | 36.5% | 0.334 | 35.8% | 39.2% | 26.4% | 0.0% |
| plain | mislead | 600 | 26.2% | 0.230 | 44.2% | 29.3% | 14.4% | 0.0% |
| cue | none | 600 | 40.7% | 0.415 | 40.5% | 45.3% | 23.2% | 0.0% |
| cue | mislead | 600 | 22.3% | 0.223 | 40.0% | 25.9% | 8.8% | 0.0% |

Expert alone: 79.2%. Under 'mislead' the true class is never offered, so 'accuracy' there measures how often the VLM overrides the expert with the correct class.

## Cited cues (cue mode), checked on the annotated test crops

| Hint | Answers (annotated) | Cues per answer | Supported | Hallucinated | Not verifiable | Hallucinated when label = hint top-1 | Hallucinated when label != hint top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none | 300 | 3.04 | 58% | 33% | 9% | 22% (n=328) | 40% (n=583) |
| mislead | 300 | 2.77 | 55% | 36% | 10% | 34% (n=300) | 37% (n=530) |

Misled answers (label = one of the two wrong suggestions): 198/300 annotated crops; their citations: 549, hallucinated 37%, supported 53%. This is the direct measure of evidence invented to agree with an expert.
