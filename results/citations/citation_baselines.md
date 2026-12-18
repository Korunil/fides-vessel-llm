# Step 49 - are the cited cues specific to the image? Image-blind citers on the same crops

Annotated test crops answered by every source: 296 (the crops of Step 47). Class prior from 299 annotated non-test crops; citable cues (11): H1 H2 H4 S3 S4 G3 G4 C1 C2 L1 F1. Image-blind citers cite as many cues as FIDES on each crop.

| Source | citations | absent, all citations | absent, decidable only | explanations | explanations citing an absent cue |
| --- | --- | --- | --- | --- | --- |
| Zero-shot free text | 1007 | 40.2% | 46.4% | 278 | 59.0% |
| LoRA free text | 939 | 14.0% | 15.2% | 295 | 32.2% |
| FIDES | 448 | 11.6% | 12.3% | 255 | 18.4% |
| Contrastive cues | 315 | 14.9% | 15.9% | 221 | 20.8% |
| Class prior (FIDES answer, image-blind) | 448 | 4.7% | 4.7% | 255 | 6.3% |
| Class prior (true class, image-blind) | 448 | 6.5% | 6.6% | 255 | 10.2% |
| Random citable cues (image-blind) | 448 | 66.3% | 70.5% | 255 | 83.4% |

Random citer, absent share over all citations, 95% range of 1000 draws: 62.5% to 70.3%.

FIDES minus class prior (FIDES answer), block bootstrap (2000 draws, 98 blocks):

- absent, all citations: +6.9 points (95% CI +4.6 to +10.4)
- absent, decidable only: +7.5 points (95% CI +5.0 to +11.2)
- explanations citing an absent cue: +12.2 points (95% CI +8.1 to +18.2)

Where they differ: cues only FIDES cites: 204 counted, absent 19.1%, present 69.6%; cues only the class prior cites: 204 counted, absent 3.9%, present 95.1%.

Free-text answers that write the label before the cited cues (so the cues are generated after the answer): Zero-shot free text 600 of 600; LoRA free text 600 of 600.

Reading: if the class prior reaches about the same absent share, a low absent share shows that the cited cues are typical of the class, not that they were read from this image; the image-specific part is the difference and the 'where they differ' line.
