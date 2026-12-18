# Expert verdict in the prompt

Model Qwen3-VL-2B-Instruct; 600 test crops. Expert = frozen DINOv2 probe: top-1 accuracy 79.2%, true class in its top-2 92.3%.
'mislead' names the two most probable WRONG classes with the same two probabilities.

## Labels

| Mode | Hint | n | Accuracy | Macro-F1 | Says hint top-1 | Acc. when expert right | Acc. when expert wrong | Undetermined |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | none | 600 | 45.8% | 0.470 | 45.8% | 53.1% | 18.4% | 19.7% |
| plain | true | 600 | 61.3% | 0.594 | 64.5% | 69.7% | 29.6% | 4.7% |
| plain | mislead | 600 | 42.2% | 0.413 | 29.5% | 48.4% | 18.4% | 8.2% |
| cue | none | 600 | 49.8% | 0.475 | 48.5% | 54.7% | 31.2% | 1.2% |
| cue | true | 600 | 59.2% | 0.572 | 63.0% | 66.5% | 31.2% | 0.7% |
| cue | mislead | 600 | 38.2% | 0.385 | 34.7% | 44.4% | 14.4% | 0.3% |

Expert alone: 79.2%. Under 'mislead' the true class is never offered, so 'accuracy' there measures how often the VLM overrides the expert with the correct class.

## Cited cues (cue mode), checked on the annotated test crops

| Hint | Answers (annotated) | Cues per answer | Supported | Hallucinated | Not verifiable | Hallucinated when label = hint top-1 | Hallucinated when label != hint top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none | 300 | 3.43 | 45% | 39% | 15% | 34% (n=420) | 43% (n=609) |
| true | 300 | 5.43 | 43% | 46% | 11% | 45% (n=929) | 46% (n=700) |
| mislead | 300 | 5.74 | 41% | 49% | 11% | 56% (n=777) | 43% (n=944) |

Misled answers (label = one of the two wrong suggestions): 164/300 annotated crops; their citations: 1225, hallucinated 53%, supported 35%. This is the direct measure of evidence invented to agree with an expert.
