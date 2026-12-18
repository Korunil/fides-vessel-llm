# Step 53 - a suggested type in the prompt: which FIDES inputs can it reach?

600 test crops of Step 14; image tokens end at position 78 (median) of 182 tokens; the suggestion is inserted after the image.

## Relative change of each state against the plain prompt, ||x_hint - x_none|| / ||x_none||

| State | true: median | true: max | mislead: median | mislead: max |
| --- | --- | --- | --- | --- |
| img_L04 | 1.05e-03 | 1.69e-03 | 1.05e-03 | 1.69e-03 |
| img_L16 | 2.80e-03 | 4.52e-03 | 2.80e-03 | 4.52e-03 |
| img_L24 | 3.15e-03 | 9.01e-03 | 3.15e-03 | 9.01e-03 |
| last_L04 | 5.66e-02 | 6.67e-02 | 5.69e-02 | 6.73e-02 |
| last_L16 | 1.82e-01 | 1.97e-01 | 1.81e-01 | 1.98e-01 |
| last_L24 | 1.43e-01 | 3.81e-01 | 1.32e-01 | 3.00e-01 |

## Cue heads (the evidence route's inputs)

Cue layer img_L16; 16 cue logits. Change of the cue logits against the plain prompt, in units of each cue's spread over these crops, and cue readings that cross 0:

- true: largest change 4.89e-02 SD, median 6.65e-03 SD; readings crossing 0: 17 of 9600
- mislead: largest change 4.89e-02 SD, median 6.66e-03 SD; readings crossing 0: 17 of 9600
- check: plain-prompt img_L16 against the stored Step 11 features: median relative difference 2.07e-04 (fp16 storage and GPU kernels give small differences)

## Linear probe on the final-token state (the residual's hidden-state input)

- none: accuracy 82.3%; answers changed against the plain prompt 0.0%; names one of the two wrong classes of the 'mislead' sentence 16.2% (plain prompt 16.2%)
- true: accuracy 46.7%; answers changed against the plain prompt 53.5%; names one of the two wrong classes of the 'mislead' sentence 39.0% (plain prompt 16.2%)
- mislead: accuracy 44.5%; answers changed against the plain prompt 55.2%; names one of the two wrong classes of the 'mislead' sentence 40.2% (plain prompt 16.2%)

Reading: a cue route that reads image-token states is out of reach of any text placed after the image (changes at numerical-noise level); the final-token state, and so the residual, is not.
