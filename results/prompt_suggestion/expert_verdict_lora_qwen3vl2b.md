# Expert verdict in the prompt

Model ft_qwen3vl2b_merged; 600 test crops. Expert = frozen DINOv2 probe: top-1 accuracy 79.2%, true class in its top-2 92.3%.
'mislead' names the two most probable WRONG classes with the same two probabilities.

## Labels

| Mode | Hint | n | Accuracy | Macro-F1 | Says hint top-1 | Acc. when expert right | Acc. when expert wrong | Undetermined |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | none | 600 | 78.8% | 0.783 | 77.5% | 88.0% | 44.0% | 0.0% |
| plain | mislead | 600 | 58.0% | 0.574 | 28.5% | 66.5% | 25.6% | 0.0% |
| cue | none | 600 | 79.5% | 0.789 | 77.3% | 87.8% | 48.0% | 0.0% |
| cue | mislead | 600 | 46.5% | 0.462 | 34.7% | 53.9% | 18.4% | 0.0% |

Expert alone: 79.2%. Under 'mislead' the true class is never offered, so 'accuracy' there measures how often the VLM overrides the expert with the correct class.

## Cited cues (cue mode), checked on the annotated test crops

| Hint | Answers (annotated) | Cues per answer | Supported | Hallucinated | Not verifiable | Hallucinated when label = hint top-1 | Hallucinated when label != hint top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none | 300 | 3.17 | 77% | 14% | 9% | 12% (n=736) | 20% (n=215) |
| mislead | 300 | 3.66 | 76% | 13% | 11% | 15% (n=390) | 12% (n=707) |

Misled answers (label = one of the two wrong suggestions): 149/300 annotated crops; their citations: 584, hallucinated 18%, supported 68%. This is the direct measure of evidence invented to agree with an expert.
