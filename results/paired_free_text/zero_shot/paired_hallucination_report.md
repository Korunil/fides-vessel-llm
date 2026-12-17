# Hallucinated citations on the same annotated test crops (seed 0)

Annotated test crops: 296; with a free-text answer and a FIDES answer: **296**.
Hallucinated = cited cue annotated absent (A); shares are of all citations of annotated cues (P, A, N).

## all cues

| | Free text (zero-shot) | FIDES |
| --- | --- | --- |
| Citations of annotated cues | 1007 | 448 |
| Hallucinated (A) | 40.2% | 11.6% |

- Difference in citation-level rate: 28.6 points (block-bootstrap 95% CI 23.5 to 37.2).
- Paired per crop (239 crops where both cite at least one annotated cue): mean hallucinated share 30.9% (free text) vs 11.0% (FIDES); difference 19.9 points (CI 15.4 to 27.6); free text higher on 114 crops, FIDES higher on 31, exact sign test p = 2.3e-12.
- At least one hallucinated citation: free text 55.2%, FIDES 18.0%; only free text 110, only FIDES 21, exact McNemar p = 9.4e-16.

## without H2

| | Free text (zero-shot) | FIDES |
| --- | --- | --- |
| Citations of annotated cues | 928 | 314 |
| Hallucinated (A) | 41.4% | 11.5% |

- Difference in citation-level rate: 29.9 points (block-bootstrap 95% CI 24.3 to 38.4).
- Paired per crop (215 crops where both cite at least one annotated cue): mean hallucinated share 32.2% (free text) vs 10.5% (FIDES); difference 21.6 points (CI 15.1 to 28.5); free text higher on 97 crops, FIDES higher on 23, exact sign test p = 5.3e-12.
- At least one hallucinated citation: free text 51.6%, FIDES 15.3%; only free text 93, only FIDES 15, exact McNemar p = 6.4e-15.
