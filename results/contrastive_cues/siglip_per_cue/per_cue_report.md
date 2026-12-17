# Per-cue diagnostics over splits

Splits: seed0, seed1, seed2, seed3, seed4. Usable: at least 5 present and 5 absent calibration annotations; citable: usable and non-test AUROC >= 0.75. AUROC against the annotations (non-test = calibration crops; test = annotated test crops); r = 5-fold block-CV correlation of the distilled head with the teacher. Values: mean (min–max) over splits.

| Cue | Usable (splits) | Citable (splits) | Calibration P/A (seed 0) | AUROC non-test | AUROC test | Distillation r |
| --- | --- | --- | --- | --- | --- | --- |
| H1 | 5/5 | 5/5 | 147P/124A | 0.82 (0.80–0.83) | 0.86 (0.86–0.87) | 0.80 (0.78–0.82) |
| H2 | 5/5 | 0/5 | 217P/54A | 0.59 (0.58–0.63) | 0.56 (0.53–0.57) | 0.79 (0.78–0.79) |
| H4 | 5/5 | 5/5 | 115P/177A | 0.82 (0.80–0.83) | 0.81 (0.79–0.83) | 0.76 (0.76–0.77) |
| S1 | 5/5 | 0/5 | 177P/65A | 0.63 (0.61–0.65) | 0.65 (0.64–0.67) | 0.82 (0.81–0.83) |
| S2 | 5/5 | 0/5 | 65P/223A | 0.56 (0.53–0.59) | 0.66 (0.62–0.69) | 0.81 (0.80–0.81) |
| S3 | 5/5 | 0/5 | 15P/258A | 0.72 (0.70–0.73) | 0.61 (0.61–0.62) | 0.79 (0.78–0.81) |
| S4 | 5/5 | 5/5 | 22P/251A | 0.98 (0.95–0.99) | 0.94 (0.93–0.97) | 0.67 (0.66–0.68) |
| G3 | 5/5 | 5/5 | 40P/221A | 0.84 (0.83–0.86) | 0.84 (0.82–0.86) | 0.90 (0.90–0.91) |
| G4 | 5/5 | 4/5 | 64P/177A | 0.76 (0.75–0.78) | 0.80 (0.79–0.82) | 0.83 (0.82–0.84) |
| C1 | 5/5 | 5/5 | 18P/266A | 0.90 (0.90–0.91) | 0.99 (0.99–0.99) | 0.84 (0.83–0.85) |
| C2 | 5/5 | 5/5 | 15P/266A | 0.98 (0.97–0.98) | 0.99 (0.99–0.99) | 0.84 (0.83–0.85) |
| C3 | 5/5 | 2/5 | 9P/218A | 0.75 (0.72–0.77) | 1.00 (1.00–1.00) | 0.78 (0.77–0.79) |
| C4 | 5/5 | 5/5 | 77P/150A | 0.83 (0.82–0.84) | 0.84 (0.83–0.84) | 0.78 (0.77–0.79) |
| L1 | 5/5 | 5/5 | 46P/233A | 0.99 (0.99–0.99) | 0.94 (0.94–0.94) | 0.87 (0.86–0.88) |
| F1 | 1/5 | 1/5 | 6P/277A | 0.99 (0.98–0.99) | 0.99 (0.98–0.99) | 0.81 (0.79–0.82) |
| F2 | 1/5 | 1/5 | 8P/276A | 0.80 (0.77–0.87) | 0.91 (0.89–0.92) | 0.75 (0.74–0.77) |

## Per split

| Split | Cue layer, ridge | Usable | Citable |
| --- | --- | --- | --- |
| seed0 | direct (--verify scores), 1000.0 | H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2 (16) | H1 H4 S4 G3 G4 C1 C2 C4 L1 F1 F2 (11) |
| seed1 | direct (--verify scores), 1000.0 | H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 (14) | H1 H4 S4 G3 G4 C1 C2 C4 L1 (9) |
| seed2 | direct (--verify scores), 1000.0 | H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 (14) | H1 H4 S4 G3 C1 C2 C4 L1 (8) |
| seed3 | direct (--verify scores), 1000.0 | H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 (14) | H1 H4 S4 G3 G4 C1 C2 C3 C4 L1 (10) |
| seed4 | direct (--verify scores), 1000.0 | H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 (14) | H1 H4 S4 G3 G4 C1 C2 C3 C4 L1 (10) |