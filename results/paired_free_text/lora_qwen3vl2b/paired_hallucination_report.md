# Hallucinated citations on the same annotated test crops (seed 0)

Annotated test crops: 296; with a free-text answer and a FIDES answer: **296**.
Hallucinated = cited cue annotated absent (A); shares are of all citations of annotated cues (P, A, N).

## all cues

| | Free text (zero-shot) | FIDES |
| --- | --- | --- |
| Citations of annotated cues | 939 | 448 |
| Hallucinated (A) | 14.0% | 11.6% |

- Difference in citation-level rate: 2.3 points (block-bootstrap 95% CI -1.8 to 5.9).
- Paired per crop (255 crops where both cite at least one annotated cue): mean hallucinated share 12.7% (free text) vs 11.7% (FIDES); difference 1.0 points (CI -2.3 to 5.8); free text higher on 55 crops, FIDES higher on 38, exact sign test p = 0.097.
- At least one hallucinated citation: free text 31.0%, FIDES 18.4%; only free text 52, only FIDES 20, exact McNemar p = 0.00021.

## without H2

| | Free text (zero-shot) | FIDES |
| --- | --- | --- |
| Citations of annotated cues | 801 | 314 |
| Hallucinated (A) | 13.4% | 11.5% |

- Difference in citation-level rate: 1.9 points (block-bootstrap 95% CI -3.6 to 6.0).
- Paired per crop (231 crops where both cite at least one annotated cue): mean hallucinated share 13.5% (free text) vs 11.1% (FIDES); difference 2.4 points (CI -2.4 to 7.9); free text higher on 43 crops, FIDES higher on 26, exact sign test p = 0.053.
- At least one hallucinated citation: free text 26.0%, FIDES 15.6%; only free text 41, only FIDES 17, exact McNemar p = 0.0022.
